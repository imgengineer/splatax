"""Compiled `@jax.jit` training step builder for :class:`splatax.training.Trainer`."""

from __future__ import annotations

import functools
from typing import Any, Callable, Literal

import jax
import jax.numpy as jnp
from jax import Array

from .._ops import adam as _selective_adam_op
from ..losses import fused_l1_ssim_loss, opacity_reg_loss, scale_reg_loss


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
    update_default_stats: bool,
    need_radii_stat: bool,
    use_g2d_grad: bool,
    is_bucketed: bool,
    fused6_backend: Literal["none", "cute", "pallas"],
    opt_hparams: tuple[tuple[str, float, float, float], ...],
):
    """Build a `@jax.jit` render + loss + SelectiveAdam + stats training step."""
    scale_x = float(width) / 2.0 * float(c)
    scale_y = float(height) / 2.0 * float(c)
    inv_max_wh = 1.0 / float(max(width, height))
    names_6 = tuple(name for name, _, _, _ in opt_hparams)
    shared_b1, shared_b2, shared_eps = (
        (opt_hparams[0][1], opt_hparams[0][2], opt_hparams[0][3])
        if opt_hparams
        else (0.9, 0.999, 1e-15)
    )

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
        carrier = None if is_2dgs else jnp.zeros((c, cap, 2), dtype=jnp.float32)
        grad2d_carrier = jnp.zeros((c, cap, 2), dtype=jnp.float32) if is_2dgs else None
        active_mask = (jnp.arange(cap, dtype=jnp.int32) < n_active) if is_bucketed else None

        def _loss_fn(p_dict, c_m2d, c_g2d):
            out = render_splats_fn(
                splats=p_dict,
                viewmats=viewmats,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree,
                means2d_grad_carrier=c_m2d,
                gradient_2dgs_carrier=c_g2d,
            )
            renders = out[0]
            info = out[-1]
            loss = fused_l1_ssim_loss(renders, target_rgb, ssim_lambda=ssim_lambda)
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
            return loss, info["radii"]

        (loss, radii), (param_grads, m2d_grad, g2d_grad) = jax.value_and_grad(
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
        if fused6_backend != "none":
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
                p_new, m_new, v_new = _selective_adam_op(
                    params[name],
                    param_grads[name].astype(params[name].dtype),
                    exp_avgs[name],
                    exp_avg_sqs[name],
                    vis,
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

        return (
            loss,
            new_params,
            new_exp_avgs,
            new_exp_avg_sqs,
            new_grad2d,
            new_count,
            new_radii_stat,
        )

    return _compiled_step


__all__ = ["build_compiled_train_step"]
