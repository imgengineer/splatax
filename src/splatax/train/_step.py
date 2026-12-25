# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compiled `@jax.jit` training step builder for :class:`splatax.training.Trainer`."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import Array

from .._src.ops.adam import adam as _selective_adam_op
from ..densify._ops_mcmc import DEFAULT_MCMC_OPACITY_K, DEFAULT_MCMC_OPACITY_T, _inject_noise_means
from ..nn._image_modules import apply_pose_deltas_to_viewmats
from ._loss import LossConfig, image_loss, regularize_splats
from ._step_types import (
    AuxState,
    LossInputs,
    StepInputs,
    StepOutput,
    StepSpec,
    StepState,
    TrainBatch,
)


def _intersection_stats(info: dict[str, Any], loss: Array, pending: Array | None) -> Array:
    required = info["max_isects_required"].astype(jnp.int32)
    overflow = info["isect_overflow"].astype(jnp.int32)
    if pending is not None:
        # Keep transient overflows until the next scheduled host read, even across views.
        required = jnp.maximum(required, jnp.where(pending[1], pending[0], 0))
        overflow = overflow | pending[1]
    # Transfer the count, overflow flag and loss in a single 12B device-to-host read.
    loss_bits = jax.lax.bitcast_convert_type(
        jax.lax.stop_gradient(loss).astype(jnp.float32), jnp.int32
    )
    return jnp.stack([required, overflow, loss_bits])


_CANON_6 = ("means", "scales", "quats", "opacities", "sh0", "shN")


class _FusedInputs(NamedTuple):
    """Differentiable inputs to the fused rendering loss and its matching gradients."""

    params: dict[str, Array]
    scales: Array
    opacities: Array
    means2d: Array | None
    gradient_2dgs: Array | None
    means_sh: Array | None
    post_params: Any
    projection: tuple[Array, ...] | None


def build_compiled_train_step(
    *,
    spec: StepSpec,
    render_splats_fn: Callable[..., Any],
    is_2dgs: bool,
    loss_cfg: LossConfig,
    fused6_backend: Literal["none", "cute", "pallas"],
    pose_tx: optax.GradientTransformation | None = None,
    post_tx: optax.GradientTransformation | None = None,
    tile_size: int = 16,
    fuse_projection_activations: bool = False,
    antialiased: bool = False,
    absgrad: bool = False,
):
    """Trace the render, loss, gradients, optimizer and strategy statistics as one JIT."""
    cap, c, height, width = spec.cap, spec.cameras, spec.height, spec.width
    sh_degree, opt_hparams, max_isects = spec.sh_degree, spec.opt_hparams, spec.max_isects
    update_default_stats, need_radii_stat = spec.update_default_stats, spec.need_radii_stat
    use_g2d_grad = is_2dgs and update_default_stats
    is_bucketed, has_aux = spec.is_bucketed, spec.has_aux
    enable_mcmc_noise = spec.mcmc_noise is not None
    mcmc_noise_t, mcmc_noise_k = spec.mcmc_noise or (DEFAULT_MCMC_OPACITY_T, DEFAULT_MCMC_OPACITY_K)
    shn_moment_mode = spec.shn_moment_mode
    dynamic_sh_degree = spec.dynamic_sh_degree
    enable_tile_bwd_sampling, enable_shn_v_gate = spec.tile_sampling, spec.shn_gate
    use_pose_opt = pose_tx is not None
    post_mode = loss_cfg.post_mode
    opacity_reg, scale_reg = loss_cfg.opacity_reg, loss_cfg.scale_reg
    depth_m = spec.depth_samples
    update_post = post_tx is not None

    scale_x = float(width) / 2.0 * float(c)
    scale_y = float(height) / 2.0 * float(c)
    inv_max_wh = 1.0 / float(max(width, height))
    names_6 = tuple(name for name, _, _, _ in opt_hparams)
    shared_b1, shared_b2, shared_eps = (
        (opt_hparams[0][1], opt_hparams[0][2], opt_hparams[0][3])
        if opt_hparams
        else (0.9, 0.999, 1e-15)
    )
    shn_compressed = shn_moment_mode != "float32"
    can_fuse_tail = (
        (fused6_backend == "pallas" if shn_compressed else fused6_backend in ("cute", "pallas"))
        and not use_pose_opt
        and c == 1
        and cap > 0
        and set(names_6) == set(_CANON_6)
        and 0 <= sh_degree <= 4
    )
    need_2d_geom = is_2dgs and spec.use_2d_geometry
    use_2d_dist = need_2d_geom
    if depth_m > 0:
        render_mode_override: str | None = "RGB+ED"
    elif is_2dgs:
        render_mode_override = loss_cfg.geometry_render_mode if need_2d_geom else "RGB"
    else:
        render_mode_override = None

    def _apply_mcmc_noise(
        new_params: dict[str, Array],
        active_mask: Array | None,
        n_active: Array,
        mcmc_noise_scale: Array,
        mcmc_rng_key: Array,
    ) -> tuple[dict[str, Array], Array]:
        m_cur = new_params["means"]
        if fused6_backend in ("pallas", "cute") and m_cur.dtype == jnp.float32:
            if fused6_backend == "pallas":
                from .._src.pallas._mcmc_noise import mcmc_inject_noise_pallas as _noise_fn
            else:
                from .._src.cute._adam_tail import mcmc_inject_noise_cute as _noise_fn

            next_key, subkey = jax.random.split(mcmc_rng_key)
            seed_u32 = jax.random.bits(subkey, shape=(2,), dtype=jnp.uint32)
            # Early-exit inside the kernel when noise_scale <= 0 so XLA aliases `means`
            # in place without inserting a lax.cond copy buffer.
            new_params["means"] = _noise_fn(
                m_cur,
                new_params["scales"].astype(jnp.float32),
                new_params["quats"].astype(jnp.float32),
                new_params["opacities"].astype(jnp.float32),
                seed_u32,
                mcmc_noise_scale.astype(jnp.float32),
                n_active if is_bucketed else None,
                t=mcmc_noise_t,
                k=mcmc_noise_k,
            )
            new_key = jax.lax.cond(mcmc_noise_scale > 0.0, lambda: next_key, lambda: mcmc_rng_key)
            return new_params, new_key

        def _do_noise(operand):
            m_op, key_cur = operand
            next_key, subkey = jax.random.split(key_cur)
            m_noisy = _inject_noise_means(
                m_op,
                new_params["scales"],
                new_params["quats"],
                new_params["opacities"],
                subkey,
                mcmc_noise_scale,
                t=mcmc_noise_t,
                k=mcmc_noise_k,
                active_mask=active_mask,
            )
            return m_noisy, next_key

        def _skip_noise(operand):
            return operand

        new_means, new_key = jax.lax.cond(
            mcmc_noise_scale > 0.0,
            _do_noise,
            _skip_noise,
            (m_cur, mcmc_rng_key),
        )
        new_params["means"] = new_means
        return new_params, new_key

    @functools.partial(jax.jit, donate_argnums=(0,))
    def _compiled_step(state: StepState, batch: TrainBatch, inputs: StepInputs) -> StepOutput:
        params, exp_avgs, exp_avg_sqs = state.params, state.exp_avgs, state.exp_avg_sqs
        grad2d, count, radii_stat = state.grad2d, state.count, state.radii
        viewmats, Ks, target_rgb = batch.viewmats, batch.Ks, batch.target_rgb
        n_active = inputs.n_active
        lrs = inputs.lrs
        if not isinstance(lrs, dict):
            # Optimizer order may differ from the fused tail's canonical order.
            lrs = dict(zip(names_6, lrs, strict=True))
        mcmc_noise_scale, mcmc_rng_key = inputs.mcmc_noise_scale, inputs.mcmc_rng_key
        dyn_sh_deg, shn_sr_seed = inputs.sh_degree, inputs.shn_sr_seed
        tile_bwd_keep, tile_bwd_seed = inputs.tile_bwd_keep, inputs.tile_bwd_seed
        shn_v_thr = inputs.shn_v_thr
        aux = inputs.aux or AuxState()
        pose_embeds, post_params = aux.pose_embeds, aux.post_params
        extra_render_kw: dict[str, Any] = {}
        if has_aux:
            extra_render_kw.update(
                camera_model=spec.camera_model,
                radial_coeffs=batch.radial_coeffs,
                tangential_coeffs=batch.tangential_coeffs,
            )

        from .._src.backend import use_cute, use_pallas

        use_fused_2dgs_geom = (
            is_2dgs
            and need_2d_geom
            and (not use_pose_opt)
            and c == 1
            and depth_m == 0
            and (
                (fused6_backend == "pallas" and use_pallas(jnp.float32))
                or (fused6_backend == "cute" and use_cute(jnp.float32))
            )
        )
        if is_2dgs:
            extra_render_kw["_skip_median"] = True
            if not use_pose_opt:
                extra_render_kw["_camera_space_normals"] = True
            if use_fused_2dgs_geom:
                extra_render_kw["_skip_depth_normal"] = True
            if not need_2d_geom and depth_m == 0:
                extra_render_kw["_skip_aux_outputs"] = True

        def _base_loss(out: tuple[Any, ...], pp: Any) -> Array:
            can_pass_rgbd = (
                post_mode == "none"
                and not (
                    enable_tile_bwd_sampling
                    and tile_bwd_keep is not None
                    and tile_bwd_seed is not None
                )
                and out[0].shape[-1] == 4
                and target_rgb.shape[-1] == 3
                and abs(loss_cfg.ssim_lambda - 0.2) < 1e-7
                and fused6_backend == "pallas"
                and use_pallas(jnp.float32)
            )
            return image_loss(
                out,
                batch,
                loss_cfg,
                post_params=pp,
                geometry_weights=inputs.geometry_weights,
                geometry_backend=fused6_backend if use_fused_2dgs_geom else None,
                allow_rgbd=can_pass_rgbd,
                tile_sampling=(tile_bwd_keep, tile_bwd_seed, tile_size)
                if enable_tile_bwd_sampling
                and tile_bwd_keep is not None
                and tile_bwd_seed is not None
                else None,
            )

        def _finish(
            loss: Array,
            updated: StepState,
            isect_stat: Array,
            *,
            pose_grad: Any = None,
            post_grad: Any = None,
        ) -> StepOutput:
            aux_out = (
                aux.apply_gradients(pose_grad, post_grad, pose_tx=pose_tx, post_tx=post_tx)
                if has_aux
                else None
            )
            new_rng_key = None
            if enable_mcmc_noise:
                assert mcmc_noise_scale is not None and mcmc_rng_key is not None
                _, new_rng_key = _apply_mcmc_noise(
                    updated.params, active_mask, n_active, mcmc_noise_scale, mcmc_rng_key
                )
            return StepOutput(loss, updated, new_rng_key, isect_stat, aux_out)

        carrier = None if is_2dgs else jnp.zeros((c, cap, 2), dtype=jnp.float32)
        grad2d_carrier = jnp.zeros((c, cap, 2), dtype=jnp.float32) if is_2dgs else None
        active_mask = (jnp.arange(cap, dtype=jnp.int32) < n_active) if is_bucketed else None

        shN_dim = int(params["shN"].size) // max(cap, 1) if "shN" in params else 0
        sh0_dim = int(params["sh0"].size) // max(cap, 1) if "sh0" in params else 0
        use_fused_tail = (
            can_fuse_tail
            and sh0_dim == 3
            and shN_dim <= 72
            and shN_dim % 3 == 0
            and ((sh_degree + 1) ** 2 - 1) * 3 <= shN_dim
        )

        if use_fused_tail:
            if fused6_backend == "cute":
                from .._src.cute._adam_tail import selective_adam_trainer_tail_cute as _tail_fn
                from .._src.cute.selective_adam import prep_scales_opacities_cute as _prep_fn
            else:
                from .._src.pallas._adam_tail import selective_adam_trainer_tail_pallas as _tail_fn
                from .._src.pallas.selective_adam import prep_scales_opacities_pallas as _prep_fn

            # The classic single-camera Pallas projection can activate raw inputs itself
            # (including antialiased compensation and inline scale/opacity regularization).
            fuse_activations = (
                fuse_projection_activations
                and (fused6_backend == "pallas" or (fused6_backend == "cute" and not is_2dgs))
                and all(params[k].dtype == jnp.float32 for k in ("means", "scales", "opacities"))
            )
            scales_in, opacities_in = params["scales"], params["opacities"]
            if not fuse_activations:
                scales_in, opacities_in = _prep_fn(scales_in, opacities_in)
            fuse_shN = shN_dim > 0
            # The CuTe and Pallas tails load every shN coefficient they update, so they can also
            # do the SH backward pass. The SH op then only hands dL/dcolors through, and the
            # separate backward kernel, which reads shN once more, is not launched.
            fuse_sh_bwd = (
                fuse_shN
                and fused6_backend in ("cute", "pallas")
                and all(params[k].dtype == jnp.float32 for k in ("means", "sh0", "shN"))
            )
            split_means_sh = sh_degree > 0 and not fuse_sh_bwd
            p_sub = {
                "means": params["means"],
                "quats": params["quats"],
                "sh0": params["sh0"],
                "shN": params["shN"],
            }

            def _loss_fn_fused(args: _FusedInputs):
                p_dict, sc_in, op_in = args.params, args.scales, args.opacities
                c_m2d, c_g2d = args.means2d, args.gradient_2dgs
                m_sh, pp, proj_carriers = args.means_sh, args.post_params, args.projection
                out = render_splats_fn(
                    splats=p_dict,
                    viewmats=viewmats,
                    Ks=Ks,
                    width=width,
                    height=height,
                    sh_degree=sh_degree,
                    means2d_grad_carrier=c_m2d,
                    gradient_2dgs_carrier=c_g2d,
                    **(
                        {
                            "_raw_scales_opacities": (sc_in, op_in),
                            "_projection_grad_carriers": proj_carriers,
                        }
                        if fuse_activations
                        else {"scales_activated": sc_in, "opacities_activated": op_in}
                    ),
                    render_mode_override=render_mode_override,
                    distloss_override=use_2d_dist if is_2dgs else None,
                    max_isects=max_isects,
                    _skip_shN_grad=fuse_shN,
                    _compute_cam_grad=False,
                    _has_alpha_grad=False,
                    _means_sh=m_sh,
                    _skip_isect_tail=True,
                    _defer_sh_bwd=fuse_sh_bwd,
                    **(
                        {"_active_sh_degree": dyn_sh_deg}
                        if (dynamic_sh_degree and fuse_sh_bwd and dyn_sh_deg is not None)
                        else {}
                    ),
                    **(
                        {"_shn_v_gate": (exp_avg_sqs["shN"], shn_v_thr)}
                        if (
                            enable_shn_v_gate
                            and fuse_sh_bwd
                            and fused6_backend == "pallas"
                            and shn_v_thr is not None
                        )
                        else {}
                    ),
                    **extra_render_kw,
                )
                info = out[-1]
                loss = _base_loss(out, pp)
                loss = regularize_splats(
                    loss,
                    loss_cfg,
                    sc_in,
                    op_in,
                    activated=not fuse_activations,
                    fused_adam=True,
                    active_mask=active_mask,
                    n_active=n_active,
                )
                isect_stat = _intersection_stats(info, loss, inputs.pending_isects)
                return loss, (
                    info["radii"],
                    isect_stat,
                    info["sh_colors"] if fuse_sh_bwd else None,
                    info.get("_projection_conics"),
                    info.get("_projection_2dgs_state"),
                    info.get("_vis_words"),
                )

            proj_carriers_arg: tuple[Array, ...] | None = None
            # The renderer accepts these zero carriers only on its compact RGB path.
            # Keep optimizer state out of the VJP and leave ordinary projection AD intact.
            if (
                (fused6_backend == "pallas" or (fused6_backend == "cute" and not is_2dgs))
                and fuse_activations
                and fuse_sh_bwd
                and not has_aux
                and all(
                    state[k].dtype == jnp.float32
                    for state in (params, exp_avgs, exp_avg_sqs)
                    for k in ("quats", "scales")
                )
            ):
                if is_2dgs:
                    proj_carriers_arg = (
                        jnp.zeros((1, cap, 2), dtype=jnp.float32),
                        jnp.zeros((1, cap, 3, 3), dtype=jnp.float32),
                        jnp.zeros((1, cap), dtype=jnp.float32),
                        jnp.zeros((1, cap), dtype=jnp.float32),
                        jnp.zeros((1, cap, 3), dtype=jnp.float32),
                    )
                else:
                    proj_carriers_arg = (
                        jnp.zeros((1, cap, 3), dtype=jnp.float32),
                        jnp.zeros((1, cap), dtype=jnp.float32),
                    )
                    if absgrad:
                        proj_carriers_arg = (
                            *proj_carriers_arg,
                            jnp.zeros((1, cap, 2), dtype=jnp.float32),
                        )
            diff_args = _FusedInputs(
                params=p_sub,
                scales=scales_in,
                opacities=opacities_in,
                means2d=carrier,
                gradient_2dgs=grad2d_carrier,
                means_sh=params["means"] if split_means_sh else None,
                post_params=post_params if update_post else None,
                projection=proj_carriers_arg,
            )
            (loss, (radii, isect_stat, sh_colors, conics, proj_2d_state, vis_words)), grads = (
                jax.value_and_grad(_loss_fn_fused, has_aux=True)(diff_args)
            )
            sub_grads, g_scales_act, g_opacities_act = grads.params, grads.scales, grads.opacities
            m2d_grad, g2d_grad = grads.means2d, grads.gradient_2dgs
            g_means_extra = grads.means_sh.astype(params["means"].dtype) if split_means_sh else None
            post_grad = grads.post_params

            vm0 = viewmats.reshape(-1, 4, 4)[0]
            o_cam_plus = jnp.einsum(
                "ji,j->i", vm0[:3, :3], vm0[:3, 3], precision=jax.lax.Precision.HIGHEST
            ).astype(jnp.float32)
            raw_2d = (
                (g2d_grad if (use_g2d_grad and g2d_grad is not None) else m2d_grad)
                if update_default_stats
                else jnp.zeros((1,), dtype=jnp.float32)
            )
            lr_vec = jnp.stack([lrs[k] for k in _CANON_6])
            if conics is not None:
                if fused6_backend == "pallas":
                    from .._src.pallas.projection import _projection_adam_pallas as _proj_adam_fn
                else:
                    from .._src.cute.projection import _projection_adam_cute as _proj_adam_fn

                proj_grads = grads.projection
                g_conics, g_opacities_act = proj_grads[0], proj_grads[1]
                g_m2d_proj = proj_grads[2] if absgrad else m2d_grad
                (
                    sub_grads["means"],
                    g_op_proj,
                    params,
                    exp_avgs,
                    exp_avg_sqs,
                ) = _proj_adam_fn(
                    params,
                    exp_avgs,
                    exp_avg_sqs,
                    viewmats,
                    Ks,
                    radii,
                    conics,
                    g_m2d_proj,
                    g_conics,
                    g_opacities=g_opacities_act,
                    width=width,
                    height=height,
                    n_active=n_active if is_bucketed else jnp.int32(cap),
                    lrs=lr_vec,
                    b1=shared_b1,
                    b2=shared_b2,
                    eps=shared_eps,
                    calc_comp=antialiased,
                    scale_reg=scale_reg,
                    vis_words=vis_words,
                )
                assert g_op_proj is not None
                g_opacities_act = g_op_proj
            elif proj_2d_state is not None:
                from .._src.pallas.projection_2dgs import _projection_2dgs_adam_pallas

                rt_2d, m2d_2d = proj_2d_state
                g_m2d_2d, g_rt_2d, g_op_2d, g_dep_2d, g_nor_2d = grads.projection
                has_dep_2d = render_mode_override in ("RGB+D", "RGB+ED", "D", "ED")
                has_nor_2d = not extra_render_kw.get("_skip_aux_outputs", False)
                (
                    sub_grads["means"],
                    params,
                    exp_avgs,
                    exp_avg_sqs,
                ) = _projection_2dgs_adam_pallas(
                    params,
                    exp_avgs,
                    exp_avg_sqs,
                    viewmats,
                    Ks,
                    radii,
                    rt_2d,
                    m2d_2d,
                    g_m2d_2d,
                    g_dep_2d,
                    g_rt_2d,
                    g_nor_2d,
                    n_active=n_active if is_bucketed else jnp.int32(cap),
                    lrs=lr_vec,
                    b1=shared_b1,
                    b2=shared_b2,
                    eps=shared_eps,
                    scale_reg=scale_reg,
                    vis_words=vis_words,
                    has_dep_grad=has_dep_2d,
                    has_nor_grad=has_nor_2d,
                )
                g_opacities_act = g_op_2d
            proj_updated = (conics is not None) or (proj_2d_state is not None)
            p_tup = tuple(params[k] for k in _CANON_6)
            g_tup = (
                sub_grads["means"].astype(params["means"].dtype),
                g_scales_act.astype(params["scales"].dtype),
                sub_grads["quats"].astype(params["quats"].dtype),
                g_opacities_act.astype(params["opacities"].dtype),
                sub_grads["sh0"].astype(params["sh0"].dtype),
                sub_grads["shN"].astype(params["shN"].dtype),
            )
            m_tup = tuple(exp_avgs[k] for k in _CANON_6)
            v_tup = tuple(exp_avg_sqs[k] for k in _CANON_6)
            p_out, m_out, v_out, new_grad2d, new_count, new_radii_stat = _tail_fn(
                p_tup,  # type: ignore[arg-type]
                g_tup,
                m_tup,  # type: ignore[arg-type]
                v_tup,  # type: ignore[arg-type]
                scales_act=None if fuse_activations else scales_in,  # type: ignore[arg-type]
                opacities_act=None if fuse_activations else opacities_in,  # type: ignore[arg-type]
                radii=radii,
                o_cam_plus=o_cam_plus,
                raw_2d=raw_2d,
                grad2d=grad2d,
                count=count,
                radii_stat=radii_stat,
                n_active=n_active,
                lrs=lr_vec,
                sh_degree=sh_degree,
                b1=shared_b1,
                b2=shared_b2,
                eps=shared_eps,
                scale_x=scale_x,
                scale_y=scale_y,
                inv_max_wh=inv_max_wh,
                apply_exp_sigmoid=True,
                fuse_shN=fuse_shN,
                fuse_stats=update_default_stats,
                need_radii_stat=need_radii_stat,
                is_bucketed=is_bucketed,
                g_means_extra=g_means_extra,
                dense_scales=(scale_reg > 0.0 and not proj_updated),
                dense_opacities=(opacity_reg > 0.0),
                **(
                    {
                        "scale_reg": 0.0 if proj_updated else scale_reg,
                        "opacity_reg": opacity_reg,
                        "sh_grad_masked": fuse_sh_bwd and sh_colors is None,
                        "vis_words": vis_words,
                        "projection_updated": proj_updated,
                    }
                    if fused6_backend in ("pallas", "cute")
                    else {}
                ),
                # Deferred SH: sh0 carries dL/dcolors, masked upstream if sh_colors is None.
                **({"sh_colors": sh_colors} if fuse_sh_bwd else {}),
                **(
                    {"active_sh_degree": dyn_sh_deg}
                    if (dynamic_sh_degree and fuse_sh_bwd and dyn_sh_deg is not None)
                    else {}
                ),
                **(
                    {"sr_seed": shn_sr_seed}
                    if (
                        fused6_backend == "pallas"
                        and shn_moment_mode == "bfloat16"
                        and shn_sr_seed is not None
                    )
                    else {}
                ),
                **(
                    {"shn_v_thr": shn_v_thr}
                    if (
                        enable_shn_v_gate
                        and fuse_sh_bwd
                        and fused6_backend == "pallas"
                        and shn_v_thr is not None
                    )
                    else {}
                ),
            )
            new_params = dict(params)
            new_exp_avgs = dict(exp_avgs)
            new_exp_avg_sqs = dict(exp_avg_sqs)
            for idx_k, k_name in enumerate(_CANON_6):
                new_params[k_name] = p_out[idx_k]
                new_exp_avgs[k_name] = m_out[idx_k]
                new_exp_avg_sqs[k_name] = v_out[idx_k]
            return _finish(
                loss,
                StepState(
                    new_params, new_exp_avgs, new_exp_avg_sqs, new_grad2d, new_count, new_radii_stat
                ),
                isect_stat,
                post_grad=post_grad,
            )

        def _loss_fn(args: LossInputs):
            p_dict, c_m2d, c_g2d = args.params, args.means2d, args.gradient_2dgs
            pe, pp = args.pose_embeds, args.post_params
            vm_eff = (
                apply_pose_deltas_to_viewmats(pe, viewmats, batch.image_ids)
                if use_pose_opt
                else viewmats
            )
            out = render_splats_fn(
                splats=p_dict,
                viewmats=vm_eff,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree,
                means2d_grad_carrier=c_m2d,
                gradient_2dgs_carrier=c_g2d,
                render_mode_override=render_mode_override,
                distloss_override=use_2d_dist if is_2dgs else None,
                max_isects=max_isects,
                _compute_cam_grad=use_pose_opt,
                _has_alpha_grad=False,
                _skip_isect_tail=True,
                **extra_render_kw,
            )
            info = out[-1]
            loss = regularize_splats(
                _base_loss(out, pp),
                loss_cfg,
                p_dict["scales"],
                p_dict["opacities"],
                active_mask=active_mask,
                n_active=n_active,
            )
            return loss, (info["radii"], _intersection_stats(info, loss, inputs.pending_isects))

        values = LossInputs(
            params=params,
            means2d=carrier,
            gradient_2dgs=grad2d_carrier,
            pose_embeds=pose_embeds,
            post_params=post_params,
        )
        (loss, (radii, isect_stat)), gradients = jax.value_and_grad(_loss_fn, has_aux=True)(values)
        param_grads = gradients.params
        m2d_grad, g2d_grad = gradients.means2d, gradients.gradient_2dgs
        pose_grad, post_grad = gradients.pose_embeds, gradients.post_params

        radii_f = jnp.asarray(radii, dtype=jnp.float32)
        sel_2d = jnp.all(radii_f > 0.0, axis=-1).reshape(-1, cap)
        if active_mask is not None:
            sel_2d = sel_2d & active_mask[None, :]
        vis = jnp.any(sel_2d, axis=0)

        new_params = dict(params)
        new_exp_avgs = dict(exp_avgs)
        new_exp_avg_sqs = dict(exp_avg_sqs)
        has_dense_reg = (scale_reg > 0.0) or (opacity_reg > 0.0)
        if fused6_backend != "none" and not has_dense_reg and not shn_compressed:
            if fused6_backend == "cute":
                from .._src.cute.selective_adam import selective_adam_fused6_cute as _fused6_fn
            else:
                from .._src.pallas.selective_adam import selective_adam_fused6_pallas as _fused6_fn

            p_tup = tuple(params[k] for k in names_6)
            g_tup = tuple(param_grads[k].astype(params[k].dtype) for k in names_6)
            m_tup = tuple(exp_avgs[k] for k in names_6)
            v_tup = tuple(exp_avg_sqs[k] for k in names_6)
            lr_vec = jnp.stack([lrs[k] for k in names_6])
            p_out, m_out, v_out = _fused6_fn(
                p_tup, g_tup, m_tup, v_tup, vis, lr_vec, shared_b1, shared_b2, shared_eps
            )
            for idx_k, k_name in enumerate(names_6):
                new_params[k_name] = p_out[idx_k]
                new_exp_avgs[k_name] = m_out[idx_k]
                new_exp_avg_sqs[k_name] = v_out[idx_k]
        else:
            for name, b1, b2, eps in opt_hparams:
                vis_k = (
                    active_mask
                    if (
                        (name == "scales" and scale_reg > 0.0)
                        or (name == "opacities" and opacity_reg > 0.0)
                    )
                    else vis
                )
                p_cur = params[name]
                m_cur = exp_avgs[name]
                v_cur = exp_avg_sqs[name]
                is_row_v = (
                    v_cur.ndim == p_cur.ndim
                    and p_cur.ndim > 1
                    and math.prod(v_cur.shape[1:]) == 1
                    and math.prod(p_cur.shape[1:]) > 1
                )
                if is_row_v:
                    from ..optim._selective_adam import _selective_adam_row_v_jax

                    act_elems_arg: int | Array | None = None
                    if name == "shN":
                        eff_deg = (
                            jnp.maximum(dyn_sh_deg, jnp.int32(0))
                            if (dynamic_sh_degree and dyn_sh_deg is not None)
                            else sh_degree
                        )
                        num_bands = math.prod(p_cur.shape[1:]) // 3
                        act_bands = jnp.minimum((eff_deg + 1) ** 2 - 1, num_bands)
                        act_elems_arg = jnp.maximum(act_bands * 3, 1)
                    p_new, m_new, v_new = _selective_adam_row_v_jax(
                        p_cur,
                        param_grads[name],
                        m_cur,
                        v_cur,
                        vis_k,
                        lrs[name],
                        b1,
                        b2,
                        eps,
                        active_elems=act_elems_arg,
                    )
                else:
                    cast_m = m_cur.dtype != p_cur.dtype or v_cur.dtype != p_cur.dtype
                    p_new, m_new, v_new = _selective_adam_op(
                        p_cur,
                        param_grads[name].astype(p_cur.dtype),
                        m_cur.astype(p_cur.dtype) if cast_m else m_cur,
                        v_cur.astype(p_cur.dtype) if cast_m else v_cur,
                        vis_k,
                        lrs[name],
                        b1,
                        b2,
                        eps,
                    )
                    if m_cur.dtype != m_new.dtype:
                        m_new = m_new.astype(m_cur.dtype)
                    if v_cur.dtype == jnp.bfloat16 and p_cur.dtype == jnp.float32:
                        from ..optim._selective_adam import _f32_to_bf16_sr

                        seed_v = (
                            shn_sr_seed
                            if shn_sr_seed is not None
                            else jnp.asarray(0, dtype=jnp.int32)
                        )
                        v_new = _f32_to_bf16_sr(v_new, seed_v)
                    elif v_cur.dtype != v_new.dtype:
                        v_new = v_new.astype(v_cur.dtype)
                new_params[name] = p_new
                new_exp_avgs[name] = m_new
                new_exp_avg_sqs[name] = v_new

        new_grad2d = grad2d
        new_count = count
        new_radii_stat = radii_stat
        if update_default_stats:
            raw_2d = g2d_grad if (use_g2d_grad and g2d_grad is not None) else m2d_grad
            scale_xy = jnp.array([scale_x, scale_y], dtype=jnp.float32)
            g2d_scaled = raw_2d.reshape(-1, cap, 2) * scale_xy
            grad_norm_2d = jnp.where(sel_2d, jnp.linalg.norm(g2d_scaled, axis=-1), 0.0)
            new_grad2d = grad2d + jnp.sum(grad_norm_2d, axis=0)
            new_count = count + jnp.sum(sel_2d.astype(jnp.float32), axis=0)
            if need_radii_stat:
                rad_2d = jnp.where(sel_2d, jnp.max(radii_f.reshape(-1, cap, 2), axis=-1), 0.0)
                new_radii_stat = jnp.maximum(radii_stat, jnp.max(rad_2d, axis=0) * inv_max_wh)

        return _finish(
            loss,
            StepState(
                new_params, new_exp_avgs, new_exp_avg_sqs, new_grad2d, new_count, new_radii_stat
            ),
            isect_stat,
            pose_grad=pose_grad,
            post_grad=post_grad,
        )

    return _compiled_step
