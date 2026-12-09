# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compiled `@jax.jit` training step builder for :class:`splatax.training.Trainer`."""

from __future__ import annotations

import functools
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
from jax import Array

from .._ops import adam as _selective_adam_op
from ..losses import fused_l1_ssim_loss, opacity_reg_loss, scale_reg_loss
from ..strategy.ops import (
    DEFAULT_MCMC_OPACITY_K,
    DEFAULT_MCMC_OPACITY_T,
    _inject_noise_means,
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
):
    """Build a `@jax.jit` render + loss + SelectiveAdam + stats/MCMC-noise training step."""
    scale_x = float(width) / 2.0 * float(c)
    scale_y = float(height) / 2.0 * float(c)
    inv_max_wh = 1.0 / float(max(width, height))
    names_6 = tuple(name for name, _, _, _ in opt_hparams)
    shared_b1, shared_b2, shared_eps = (
        (opt_hparams[0][1], opt_hparams[0][2], opt_hparams[0][3])
        if opt_hparams
        else (0.9, 0.999, 1e-15)
    )
    can_fuse_tail = (
        fused6_backend in ("cute", "pallas")
        and c == 1
        and cap > 0
        and set(names_6) == set(_CANON_6)
        and 0 <= sh_degree <= 4
    )

    def _apply_mcmc_noise(
        new_params: dict[str, Array],
        active_mask: Array | None,
        mcmc_noise_scale: Array,
        mcmc_rng_key: Array,
    ) -> tuple[dict[str, Array], Array]:
        def _do_noise(operand):
            m_cur, key_cur = operand
            next_key, subkey = jax.random.split(key_cur)
            m_noisy = _inject_noise_means(
                m_cur,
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
            (new_params["means"], mcmc_rng_key),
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
    ):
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
                )
                from ..kernels.selective_adam import (
                    selective_adam_trainer_tail_cute as _tail_fn,
                )
            else:
                from ..pallas.selective_adam import (
                    prep_scales_opacities_pallas as _prep_fn,
                )
                from ..pallas.selective_adam import (
                    selective_adam_trainer_tail_pallas as _tail_fn,
                )

            scales_act, opacities_act = _prep_fn(params["scales"], params["opacities"])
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

            def _loss_fn_fused(p_dict, sc_act, op_act, c_m2d, c_g2d, m_sh=None):
                need_2d_geom = is_2dgs and (normal_loss_weight > 0.0 or dist_loss_weight > 0.0)
                out = render_splats_fn(
                    splats=p_dict,
                    viewmats=viewmats,
                    Ks=Ks,
                    width=width,
                    height=height,
                    sh_degree=sh_degree,
                    means2d_grad_carrier=c_m2d,
                    gradient_2dgs_carrier=c_g2d,
                    scales_activated=sc_act,
                    opacities_activated=op_act,
                    render_mode_override=("RGB+ED" if need_2d_geom else "RGB") if is_2dgs else None,
                    distloss_override=(dist_loss_weight > 0.0) if is_2dgs else None,
                    max_isects=max_isects,
                    _skip_shN_grad=fuse_shN,
                    _compute_cam_grad=False,
                    _has_alpha_grad=False,
                    _means_sh=m_sh,
                    _skip_isect_tail=True,
                    _defer_sh_bwd=fuse_sh_bwd,
                )
                renders = out[0][..., :3]
                info = out[-1]
                loss = fused_l1_ssim_loss(renders, target_rgb, ssim_lambda=ssim_lambda)
                if is_2dgs:
                    if normal_loss_weight > 0.0 and out[3] is not None:
                        n_depth = out[3] * out[1][0] if out[3].ndim == 3 else out[3] * out[1]
                        n_dot = jnp.sum(out[2] * jax.lax.stop_gradient(n_depth), axis=-1)
                        loss = loss + normal_loss_weight * jnp.mean(1.0 - n_dot)
                    if dist_loss_weight > 0.0 and out[4] is not None:
                        loss = loss + dist_loss_weight * jnp.mean(out[4])
                if opacity_reg > 0.0:
                    if active_mask is not None:
                        op_sum = jnp.sum(jnp.where(active_mask, op_act, 0.0))
                        loss = loss + opacity_reg * (
                            op_sum / jnp.maximum(n_active.astype(jnp.float32), 1.0)
                        )
                    else:
                        loss = loss + opacity_reg * jnp.mean(op_act)
                if scale_reg > 0.0:
                    if active_mask is not None:
                        sc_sum = jnp.sum(jnp.where(active_mask[:, None], sc_act, 0.0))
                        loss = loss + scale_reg * (
                            sc_sum / jnp.maximum(3.0 * n_active.astype(jnp.float32), 1.0)
                        )
                    else:
                        loss = loss + scale_reg * jnp.mean(sc_act)
                # [pairs required, overflowed]: the Trainer sizes the pair arena from these.
                isect_stat = jnp.stack(
                    [info["max_isects_required"], info["isect_overflow"]]
                ).astype(jnp.int32)
                return loss, (info["radii"], isect_stat, info["sh_colors"] if fuse_sh_bwd else None)

            if split_means_sh:
                (
                    (loss, (radii, isect_stat, sh_colors)),
                    (sub_grads, g_scales_act, g_opacities_act, m2d_grad, g2d_grad, g_means_sh),
                ) = jax.value_and_grad(_loss_fn_fused, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
                    p_sub, scales_act, opacities_act, carrier, grad2d_carrier, params["means"]
                )
                g_means_extra = g_means_sh.astype(params["means"].dtype)
            else:
                (
                    (loss, (radii, isect_stat, sh_colors)),
                    (sub_grads, g_scales_act, g_opacities_act, m2d_grad, g2d_grad),
                ) = jax.value_and_grad(_loss_fn_fused, argnums=(0, 1, 2, 3, 4), has_aux=True)(
                    p_sub, scales_act, opacities_act, carrier, grad2d_carrier
                )
                g_means_extra = None

            vm0 = viewmats.reshape(-1, 4, 4)[0]
            o_cam_plus = jnp.einsum(
                "ji,j->i", vm0[:3, :3], vm0[:3, 3], precision=jax.lax.Precision.HIGHEST
            ).astype(jnp.float32)
            raw_2d = (
                (g2d_grad if (use_g2d_grad and g2d_grad is not None) else m2d_grad)
                if update_default_stats
                else jnp.zeros((1,), dtype=jnp.float32)
            )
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
            lr_vec = jnp.stack([lrs[k] for k in _CANON_6])
            p_out, m_out, v_out, new_grad2d, new_count, new_radii_stat = _tail_fn(
                p_tup,  # type: ignore[arg-type]
                g_tup,
                m_tup,  # type: ignore[arg-type]
                v_tup,  # type: ignore[arg-type]
                scales_act=scales_act,
                opacities_act=opacities_act,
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
                dense_scales=(scale_reg > 0.0),
                dense_opacities=(opacity_reg > 0.0),
                # With fuse_sh_bwd, sub_grads["sh0"] above is dL/dcolors.
                **({"sh_colors": sh_colors} if fuse_sh_bwd else {}),
            )
            new_params = dict(params)
            new_exp_avgs = dict(exp_avgs)
            new_exp_avg_sqs = dict(exp_avg_sqs)
            for idx_k, k_name in enumerate(_CANON_6):
                new_params[k_name] = p_out[idx_k]
                new_exp_avgs[k_name] = m_out[idx_k]
                new_exp_avg_sqs[k_name] = v_out[idx_k]
            if enable_mcmc_noise:
                assert mcmc_noise_scale is not None and mcmc_rng_key is not None
                new_params, new_rng_key = _apply_mcmc_noise(
                    new_params, active_mask, mcmc_noise_scale, mcmc_rng_key
                )
                return (
                    loss,
                    new_params,
                    new_exp_avgs,
                    new_exp_avg_sqs,
                    new_grad2d,
                    new_count,
                    new_radii_stat,
                    new_rng_key,
                    isect_stat,
                )
            return (
                loss,
                new_params,
                new_exp_avgs,
                new_exp_avg_sqs,
                new_grad2d,
                new_count,
                new_radii_stat,
                isect_stat,
            )

        def _loss_fn(p_dict, c_m2d, c_g2d):
            need_2d_geom = is_2dgs and (normal_loss_weight > 0.0 or dist_loss_weight > 0.0)
            out = render_splats_fn(
                splats=p_dict,
                viewmats=viewmats,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree,
                means2d_grad_carrier=c_m2d,
                gradient_2dgs_carrier=c_g2d,
                render_mode_override=("RGB+ED" if need_2d_geom else "RGB") if is_2dgs else None,
                distloss_override=(dist_loss_weight > 0.0) if is_2dgs else None,
                max_isects=max_isects,
                _compute_cam_grad=False,
                _has_alpha_grad=False,
                _skip_isect_tail=True,
            )
            renders = out[0][..., :3]
            info = out[-1]
            loss = fused_l1_ssim_loss(renders, target_rgb, ssim_lambda=ssim_lambda)
            if is_2dgs:
                if normal_loss_weight > 0.0 and out[3] is not None:
                    n_depth = out[3] * out[1][0] if out[3].ndim == 3 else out[3] * out[1]
                    n_dot = jnp.sum(out[2] * jax.lax.stop_gradient(n_depth), axis=-1)
                    loss = loss + normal_loss_weight * jnp.mean(1.0 - n_dot)
                if dist_loss_weight > 0.0 and out[4] is not None:
                    loss = loss + dist_loss_weight * jnp.mean(out[4])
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
            # [pairs required, overflowed]: the Trainer sizes the pair arena from these.
            isect_stat = jnp.stack([info["max_isects_required"], info["isect_overflow"]]).astype(
                jnp.int32
            )
            return loss, (info["radii"], isect_stat)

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
        if fused6_backend != "none" and not has_dense_reg:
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
                p_new, m_new, v_new = _selective_adam_op(
                    params[name],
                    param_grads[name].astype(params[name].dtype),
                    exp_avgs[name],
                    exp_avg_sqs[name],
                    vis_k,
                    lrs[name],
                    b1,
                    b2,
                    eps,
                )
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

        if enable_mcmc_noise:
            assert mcmc_noise_scale is not None and mcmc_rng_key is not None
            new_params, new_rng_key = _apply_mcmc_noise(
                new_params, active_mask, mcmc_noise_scale, mcmc_rng_key
            )
            return (
                loss,
                new_params,
                new_exp_avgs,
                new_exp_avg_sqs,
                new_grad2d,
                new_count,
                new_radii_stat,
                new_rng_key,
                isect_stat,
            )

        return (
            loss,
            new_params,
            new_exp_avgs,
            new_exp_avg_sqs,
            new_grad2d,
            new_count,
            new_radii_stat,
            isect_stat,
        )

    if enable_mcmc_noise:

        @functools.partial(jax.jit, donate_argnums=(0, 1, 2, 7, 8, 9))
        def _compiled_step_mcmc(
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
            mcmc_noise_scale: Array,
            mcmc_rng_key: Array,
        ):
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
            )

        return _compiled_step_mcmc

    @functools.partial(jax.jit, donate_argnums=(0, 1, 2, 7, 8, 9))
    def _compiled_step(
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
    ):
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
        )

    return _compiled_step


__all__ = ["build_compiled_train_step"]
