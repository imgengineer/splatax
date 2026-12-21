# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compiled `@jax.jit` training step builder for :class:`splatax.training.Trainer`."""

from __future__ import annotations

import functools
import math
from collections.abc import Callable
from typing import Any, Literal

import jax
import jax.numpy as jnp
import optax
from jax import Array

from .._ops import adam as _selective_adam_op
from ..losses import (
    _mask_tile_gradients_unbiased,
    fused_l1_ssim_loss,
    opacity_reg_loss,
    scale_reg_loss,
    total_variation_loss,
)
from ..strategy.ops import (
    DEFAULT_MCMC_OPACITY_K,
    DEFAULT_MCMC_OPACITY_T,
    _inject_noise_means,
)
from .modules import (
    apply_bilateral_grid,
    apply_pose_deltas_to_viewmats,
    apply_ppisp,
    ppisp_regularization_loss,
)

_CANON_6 = ("means", "scales", "quats", "opacities", "sh0", "shN")


def build_compiled_train_step(
    *,
    render_splats_fn: Callable[..., Any],
    is_2dgs: bool,
    cap: int,
    c: int,
    height: int,
    width: int,
    sh_degree: int,
    ssim_lambda: float,
    opacity_reg: float,
    scale_reg: float,
    normal_loss_weight: float = 0.0,
    dist_loss_weight: float = 0.0,
    dynamic_2d_weights: bool = False,
    dynamic_sh_degree: bool = False,
    update_default_stats: bool,
    need_radii_stat: bool,
    use_g2d_grad: bool,
    is_bucketed: bool,
    fused6_backend: Literal["none", "cute", "pallas"],
    opt_hparams: tuple[tuple[str, float, float, float], ...],
    max_isects: int | None = None,
    enable_mcmc_noise: bool = False,
    mcmc_noise_t: float = DEFAULT_MCMC_OPACITY_T,
    mcmc_noise_k: float = DEFAULT_MCMC_OPACITY_K,
    aux_config: dict[str, Any] | None = None,
    shn_moment_mode: Literal["float32", "bfloat16", "bfloat16_row", "rmsprop_row"] = "float32",
    enable_tile_bwd_sampling: bool = False,
    tile_size: int = 16,
    enable_shn_v_gate: bool = False,
    fuse_projection_activations: bool = False,
    antialiased: bool = False,
    absgrad: bool = False,
):
    """Build a `@jax.jit` render + loss + SelectiveAdam + stats/MCMC-noise training step.

    When ``aux_config`` is provided, pose optimization, bilateral-grid / PPISP post-processing,
    depth supervision, and non-pinhole camera parameters (including the Optax updates for pose
    and post-processing states) are fused into the same compiled step.
    """
    has_aux = aux_config is not None
    aux_camera_model: str = str(aux_config["camera_model"]) if aux_config is not None else "pinhole"
    has_radial = bool(aux_config["has_radial"]) if aux_config is not None else False
    has_tangential = bool(aux_config["has_tangential"]) if aux_config is not None else False
    use_pose_opt = bool(aux_config["use_pose_opt"]) if aux_config is not None else False
    post_mode: Literal["none", "bilateral_grid", "ppisp"] = (
        aux_config["post_mode"] if aux_config is not None else "none"
    )
    depth_m = int(aux_config["depth_m"]) if aux_config is not None else 0
    depth_w = float(aux_config["depth_lambda"]) if aux_config is not None else 0.0
    depth_loss_fn = aux_config["depth_loss_fn"] if aux_config is not None else None
    bg_tv_w = float(aux_config["bilateral_grid_tv_weight"]) if aux_config is not None else 0.0
    ppisp_reg_w = float(aux_config["ppisp_reg_weight"]) if aux_config is not None else 0.0
    ppisp_cfg = aux_config["ppisp_cfg"] if aux_config is not None else None
    pose_tx = aux_config["pose_tx"] if aux_config is not None else None
    post_tx = aux_config["post_tx"] if aux_config is not None else None
    update_pose = use_pose_opt and pose_tx is not None
    update_post = post_mode != "none" and post_tx is not None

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
    need_2d_geom = is_2dgs and (
        dynamic_2d_weights or normal_loss_weight > 0.0 or dist_loss_weight > 0.0
    )
    use_2d_dist = is_2dgs and (dynamic_2d_weights or dist_loss_weight > 0.0)
    if depth_m > 0:
        render_mode_override: str | None = "RGB+ED"
    elif is_2dgs:
        render_mode_override = "RGB+ED" if need_2d_geom else "RGB"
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
                from ..pallas.selective_adam import mcmc_inject_noise_pallas as _noise_fn
            else:
                from ..kernels.selective_adam import mcmc_inject_noise_cute as _noise_fn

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

    def _step_body(
        params: dict[str, Array],
        exp_avgs: dict[str, Array],
        exp_avg_sqs: dict[str, Array],
        lrs: dict[str, Array],
        viewmats: Array,
        Ks: Array,
        target_rgb: Array,
        grad2d: Array,
        count: Array,
        radii_stat: Array,
        n_active: Array,
        mcmc_noise_scale: Array | None = None,
        mcmc_rng_key: Array | None = None,
        aux_in: tuple[Any, ...] | None = None,
        dyn_normal_w: Array | None = None,
        dyn_dist_w: Array | None = None,
        dyn_sh_deg: Array | None = None,
        shn_sr_seed: Array | None = None,
        tile_bwd_keep: Array | None = None,
        tile_bwd_seed: Array | None = None,
        shn_v_thr: Array | None = None,
    ):
        if has_aux:
            assert aux_in is not None
            (
                pose_embeds,
                pose_opt_state,
                post_params,
                post_opt_state,
                image_ids,
                camera_ids,
                radial_coeffs,
                tangential_coeffs,
                depth_points,
                depth_values,
            ) = aux_in
            extra_render_kw: dict[str, Any] = {
                "camera_model": aux_camera_model,
                "radial_coeffs": radial_coeffs if has_radial else None,
                "tangential_coeffs": tangential_coeffs if has_tangential else None,
            }
        else:
            pose_embeds = pose_opt_state = post_params = post_opt_state = None
            image_ids = camera_ids = depth_points = depth_values = None
            extra_render_kw = {}

        from .._ops import _use_cute, _use_pallas

        use_fused_2dgs_geom = (
            is_2dgs
            and need_2d_geom
            and (not use_pose_opt)
            and c == 1
            and depth_m == 0
            and (
                (fused6_backend == "pallas" and _use_pallas(jnp.float32))
                or (fused6_backend == "cute" and _use_cute(jnp.float32))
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
                and abs(ssim_lambda - 0.2) < 1e-7
                and fused6_backend == "pallas"
                and _use_pallas(jnp.float32)
            )
            renders = out[0] if can_pass_rgbd else out[0][..., :3]
            if post_mode == "bilateral_grid":
                renders = apply_bilateral_grid(pp, renders, image_ids)
            elif post_mode == "ppisp":
                renders = apply_ppisp(pp, renders, image_ids, camera_ids)
            if enable_tile_bwd_sampling and tile_bwd_keep is not None and tile_bwd_seed is not None:
                renders = _mask_tile_gradients_unbiased(
                    renders, tile_bwd_keep, tile_bwd_seed, tile_size=tile_size, reweight=False
                )
            loss = fused_l1_ssim_loss(renders, target_rgb, ssim_lambda=ssim_lambda)
            if is_2dgs:
                if use_fused_2dgs_geom:
                    if fused6_backend == "cute":
                        from ..kernels.fused_loss import (
                            fused_2dgs_geom_loss_cute as _geom_loss_fn,
                        )
                    else:
                        from ..pallas.fused_loss import (
                            fused_2dgs_geom_loss_pallas as _geom_loss_fn,
                        )

                    wn_arg = dyn_normal_w if dynamic_2d_weights else jnp.float32(normal_loss_weight)
                    wd_arg = dyn_dist_w if dynamic_2d_weights else jnp.float32(dist_loss_weight)
                    assert wn_arg is not None and wd_arg is not None
                    loss = loss + _geom_loss_fn(
                        jax.lax.stop_gradient(out[0]),
                        jax.lax.stop_gradient(out[1]),
                        out[2],
                        out[4],
                        Ks,
                        wn_arg,
                        wd_arg,
                    )
                elif dynamic_2d_weights:
                    assert dyn_normal_w is not None and dyn_dist_w is not None
                    if out[3] is not None:
                        n_depth = out[3] * out[1][0] if out[3].ndim == 3 else out[3] * out[1]
                        n_dot = jnp.sum(out[2] * jax.lax.stop_gradient(n_depth), axis=-1)
                        n_term = jnp.mean(1.0 - n_dot)
                        n_on = dyn_normal_w > 0.0
                        loss = loss + jnp.where(n_on, dyn_normal_w, jnp.float32(0.0)) * jnp.where(
                            n_on, n_term, jnp.float32(0.0)
                        )
                    if out[4] is not None:
                        d_term = jnp.mean(out[4])
                        d_on = dyn_dist_w > 0.0
                        loss = loss + jnp.where(d_on, dyn_dist_w, jnp.float32(0.0)) * jnp.where(
                            d_on, d_term, jnp.float32(0.0)
                        )
                else:
                    if normal_loss_weight > 0.0 and out[3] is not None:
                        n_depth = out[3] * out[1][0] if out[3].ndim == 3 else out[3] * out[1]
                        n_dot = jnp.sum(out[2] * jax.lax.stop_gradient(n_depth), axis=-1)
                        loss = loss + normal_loss_weight * jnp.mean(1.0 - n_dot)
                    if dist_loss_weight > 0.0 and out[4] is not None:
                        loss = loss + dist_loss_weight * jnp.mean(out[4])
            if depth_m > 0:
                assert depth_loss_fn is not None
                loss = loss + depth_w * depth_loss_fn(out[0][0, ..., 3], depth_points, depth_values)
            if post_mode == "bilateral_grid" and bg_tv_w > 0.0:
                loss = loss + bg_tv_w * total_variation_loss(pp)
            elif post_mode == "ppisp" and ppisp_reg_w > 0.0:
                assert ppisp_cfg is not None
                loss = loss + ppisp_reg_w * ppisp_regularization_loss(pp, ppisp_cfg)
            return loss

        def _update_aux(pose_grad: Any, post_grad: Any) -> tuple[Any, Any, Any, Any]:
            new_pe, new_pe_st = pose_embeds, pose_opt_state
            new_pp, new_pp_st = post_params, post_opt_state
            if update_pose and pose_tx is not None:
                updates, new_pe_st = pose_tx.update(pose_grad, pose_opt_state, pose_embeds)
                new_pe = optax.apply_updates(pose_embeds, updates)
            if update_post and post_tx is not None:
                updates, new_pp_st = post_tx.update(post_grad, post_opt_state, post_params)
                new_pp = optax.apply_updates(post_params, updates)
            return (new_pe, new_pe_st, new_pp, new_pp_st)

        def _finish(
            loss: Array,
            new_params: dict[str, Array],
            new_exp_avgs: dict[str, Array],
            new_exp_avg_sqs: dict[str, Array],
            new_grad2d: Array,
            new_count: Array,
            new_radii_stat: Array,
            isect_stat: Array,
            aux_out: tuple[Any, Any, Any, Any] | None,
        ) -> tuple[Any, ...]:
            items: list[Any] = [
                loss,
                new_params,
                new_exp_avgs,
                new_exp_avg_sqs,
                new_grad2d,
                new_count,
                new_radii_stat,
            ]
            if enable_mcmc_noise:
                assert mcmc_noise_scale is not None and mcmc_rng_key is not None
                new_params, new_rng_key = _apply_mcmc_noise(
                    new_params, active_mask, n_active, mcmc_noise_scale, mcmc_rng_key
                )
                items[1] = new_params
                items.append(new_rng_key)
            items.append(isect_stat)
            if has_aux:
                items.append(aux_out)
            return tuple(items)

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
                from ..kernels.selective_adam import (
                    prep_scales_opacities_cute as _prep_fn,
                    selective_adam_trainer_tail_cute as _tail_fn,
                )
            else:
                from ..pallas.selective_adam import (
                    prep_scales_opacities_pallas as _prep_fn,
                    selective_adam_trainer_tail_pallas as _tail_fn,
                )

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

            def _loss_fn_fused(
                p_dict, sc_in, op_in, c_m2d, c_g2d, m_sh=None, pp=None, proj_carriers=None
            ):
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
                inline_tail_reg = fused6_backend in ("pallas", "cute")
                if opacity_reg > 0.0:
                    op_for_loss = jax.lax.stop_gradient(op_in) if inline_tail_reg else op_in
                    if fuse_activations:
                        op_for_loss = jax.nn.sigmoid(op_for_loss)
                    if active_mask is not None:
                        op_sum = jnp.sum(jnp.where(active_mask, op_for_loss, 0.0))
                        loss = loss + opacity_reg * (
                            op_sum / jnp.maximum(n_active.astype(jnp.float32), 1.0)
                        )
                    else:
                        loss = loss + opacity_reg * jnp.mean(op_for_loss)
                if scale_reg > 0.0:
                    sc_for_loss = jax.lax.stop_gradient(sc_in) if inline_tail_reg else sc_in
                    if fuse_activations:
                        sc_for_loss = jnp.exp(sc_for_loss)
                    if active_mask is not None:
                        sc_sum = jnp.sum(jnp.where(active_mask[:, None], sc_for_loss, 0.0))
                        loss = loss + scale_reg * (
                            sc_sum / jnp.maximum(3.0 * n_active.astype(jnp.float32), 1.0)
                        )
                    else:
                        loss = loss + scale_reg * jnp.mean(sc_for_loss)
                # [pairs required, overflowed, loss_f32_bits]: single 12B D2H readout.
                loss_bits = jax.lax.bitcast_convert_type(
                    jax.lax.stop_gradient(loss).astype(jnp.float32), jnp.int32
                )
                isect_stat = jnp.stack(
                    [
                        info["max_isects_required"].astype(jnp.int32),
                        info["isect_overflow"].astype(jnp.int32),
                        loss_bits,
                    ]
                )
                return loss, (
                    info["radii"],
                    isect_stat,
                    info["sh_colors"] if fuse_sh_bwd else None,
                    info.get("_projection_conics"),
                    info.get("_projection_2dgs_state"),
                    info.get("_vis_words"),
                )

            post_grad = None
            diff_args: list[Any] = [p_sub, scales_in, opacities_in, carrier, grad2d_carrier]
            diff_nums = [0, 1, 2, 3, 4]
            if split_means_sh:
                diff_args.append(params["means"])
                diff_nums.append(5)
            else:
                diff_args.append(None)
            diff_args.append(post_params)
            if update_post:
                diff_nums.append(6)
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
                diff_nums.append(7)
                if is_2dgs:
                    proj_carriers_arg: tuple[Array, ...] = (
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
                diff_args.append(proj_carriers_arg)
            (
                (
                    loss,
                    (radii, isect_stat, sh_colors, conics, proj_2d_state, vis_words),
                ),
                grads_t,
            ) = jax.value_and_grad(_loss_fn_fused, argnums=tuple(diff_nums), has_aux=True)(
                *diff_args
            )
            sub_grads, g_scales_act, g_opacities_act, m2d_grad, g2d_grad = grads_t[:5]
            g_idx = 5
            if split_means_sh:
                g_means_extra = grads_t[g_idx].astype(params["means"].dtype)
                g_idx += 1
            else:
                g_means_extra = None
            if update_post:
                post_grad = grads_t[g_idx]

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
                    from ..pallas.projection import _projection_adam_pallas as _proj_adam_fn
                else:
                    from ..kernels.projection import _projection_adam_cute as _proj_adam_fn

                proj_grads = grads_t[-1]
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
                from ..pallas.projection_2dgs import _projection_2dgs_adam_pallas

                rt_2d, m2d_2d = proj_2d_state
                g_m2d_2d, g_rt_2d, g_op_2d, g_dep_2d, g_nor_2d = grads_t[-1]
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
            aux_out = _update_aux(None, post_grad) if has_aux else None
            return _finish(
                loss,
                new_params,
                new_exp_avgs,
                new_exp_avg_sqs,
                new_grad2d,
                new_count,
                new_radii_stat,
                isect_stat,
                aux_out,
            )

        def _loss_fn(p_dict, c_m2d, c_g2d, pe=None, pp=None):
            vm_eff = (
                apply_pose_deltas_to_viewmats(pe, viewmats, image_ids) if use_pose_opt else viewmats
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
            loss = _base_loss(out, pp)
            if opacity_reg > 0.0:
                if active_mask is not None:
                    op_sum = jnp.sum(
                        jnp.where(active_mask, jax.nn.sigmoid(p_dict["opacities"]), 0.0)
                    )
                    loss = loss + opacity_reg * (
                        op_sum / jnp.maximum(n_active.astype(jnp.float32), 1.0)
                    )
                else:
                    loss = loss + opacity_reg * opacity_reg_loss(p_dict["opacities"])
            if scale_reg > 0.0:
                if active_mask is not None:
                    sc_sum = jnp.sum(
                        jnp.where(active_mask[:, None], jnp.exp(p_dict["scales"]), 0.0)
                    )
                    loss = loss + scale_reg * (
                        sc_sum / jnp.maximum(3.0 * n_active.astype(jnp.float32), 1.0)
                    )
                else:
                    loss = loss + scale_reg * scale_reg_loss(p_dict["scales"])
            # [pairs required, overflowed, loss_f32_bits]: single 12B D2H readout.
            loss_bits = jax.lax.bitcast_convert_type(
                jax.lax.stop_gradient(loss).astype(jnp.float32), jnp.int32
            )
            isect_stat = jnp.stack(
                [
                    info["max_isects_required"].astype(jnp.int32),
                    info["isect_overflow"].astype(jnp.int32),
                    loss_bits,
                ]
            )
            return loss, (info["radii"], isect_stat)

        pose_grad = None
        post_grad = None
        if has_aux:
            (
                (loss, (radii, isect_stat)),
                (
                    param_grads,
                    m2d_grad,
                    g2d_grad,
                    pose_grad,
                    post_grad,
                ),
            ) = jax.value_and_grad(_loss_fn, argnums=(0, 1, 2, 3, 4), has_aux=True)(
                params, carrier, grad2d_carrier, pose_embeds, post_params
            )
        else:
            (loss, (radii, isect_stat)), (param_grads, m2d_grad, g2d_grad) = jax.value_and_grad(
                _loss_fn, argnums=(0, 1, 2), has_aux=True
            )(params, carrier, grad2d_carrier)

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
                from ..kernels.selective_adam import selective_adam_fused6_cute as _fused6_fn
            else:
                from ..pallas.selective_adam import selective_adam_fused6_pallas as _fused6_fn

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
                    from ..optimizers.selective_adam import _selective_adam_row_v_jax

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
                        from ..optimizers.selective_adam import _f32_to_bf16_sr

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

        aux_out = _update_aux(pose_grad, post_grad) if has_aux else None
        return _finish(
            loss,
            new_params,
            new_exp_avgs,
            new_exp_avg_sqs,
            new_grad2d,
            new_count,
            new_radii_stat,
            isect_stat,
            aux_out,
        )

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2, 7, 8, 9))
    def _compiled_step(
        params: dict[str, Array],
        exp_avgs: dict[str, Array],
        exp_avg_sqs: dict[str, Array],
        lrs: dict[str, Array] | Array,
        viewmats: Array,
        Ks: Array,
        target_rgb: Array,
        grad2d: Array,
        count: Array,
        radii_stat: Array,
        n_active: Array,
        *extra: Any,
    ):
        if not isinstance(lrs, dict):
            # Optimizer order may differ from the fused tail's canonical order.
            lrs = dict(zip(names_6, lrs, strict=True))
        idx = 0
        mcmc_noise_scale = mcmc_rng_key = aux_in = dyn_normal_w = dyn_dist_w = dyn_sh_deg = None
        shn_sr_seed = tile_bwd_keep = tile_bwd_seed = None
        if enable_mcmc_noise:
            mcmc_noise_scale, mcmc_rng_key = extra[0], extra[1]
            idx = 2
        if has_aux:
            aux_in = extra[idx]
            idx += 1
        if is_2dgs and dynamic_2d_weights:
            dyn_normal_w, dyn_dist_w = extra[idx], extra[idx + 1]
            idx += 2
        if dynamic_sh_degree:
            dyn_sh_deg = extra[idx]
            idx += 1
        if shn_moment_mode == "bfloat16":
            shn_sr_seed = extra[idx]
            idx += 1
        if enable_tile_bwd_sampling:
            tile_bwd_keep, tile_bwd_seed = extra[idx], extra[idx + 1]
            idx += 2
        shn_v_thr = extra[idx] if enable_shn_v_gate else None
        return _step_body(
            params,
            exp_avgs,
            exp_avg_sqs,
            lrs,
            viewmats,
            Ks,
            target_rgb,
            grad2d,
            count,
            radii_stat,
            n_active,
            mcmc_noise_scale,
            mcmc_rng_key,
            aux_in,
            dyn_normal_w,
            dyn_dist_w,
            dyn_sh_deg,
            shn_sr_seed,
            tile_bwd_keep,
            tile_bwd_seed,
            shn_v_thr,
        )

    return _compiled_step


__all__ = ["build_compiled_train_step"]
