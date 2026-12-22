# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared training objective for dense, packed and eager rendering."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ..losses import (
    _mask_tile_gradients_unbiased,
    depth_l1_loss,
    fused_l1_ssim_loss,
    total_variation_loss,
)
from ._config import _sample_depth_at_points
from ._step_types import TrainBatch
from .modules import PPISPConfig, apply_bilateral_grid, apply_ppisp, ppisp_regularization_loss


@dataclass(frozen=True)
class LossConfig:
    ssim_lambda: float
    opacity_reg: float
    scale_reg: float
    post_mode: str = "none"
    depth_lambda: float = 0.0
    scene_scale: float = 1.0
    bilateral_grid_tv_weight: float = 0.0
    ppisp_reg_weight: float = 0.0
    ppisp_cfg: PPISPConfig | None = None

    @classmethod
    def from_trainer(cls, trainer: Any) -> LossConfig:
        cfg = trainer.cfg
        return cls(
            ssim_lambda=cfg.ssim_lambda,
            opacity_reg=cfg.opacity_reg,
            scale_reg=cfg.scale_reg,
            post_mode=cfg.post_processing,
            depth_lambda=cfg.depth_lambda,
            scene_scale=trainer.scene_scale,
            bilateral_grid_tv_weight=cfg.bilateral_grid_tv_weight,
            ppisp_reg_weight=cfg.ppisp_reg_weight,
            ppisp_cfg=trainer.ppisp.config if trainer.ppisp is not None else None,
        )


def _weighted_term(weight: float | Array, term: Array) -> Array:
    if isinstance(weight, float):
        return weight * term if weight > 0 else jnp.float32(0)
    # A disabled term may be non-finite. Mask both factors for dynamic JIT weights.
    enabled = weight > 0
    return jnp.where(enabled, weight, 0.0) * jnp.where(enabled, term, 0.0)


def image_loss(
    out: tuple[Any, ...],
    batch: TrainBatch,
    cfg: LossConfig,
    *,
    post_params: Any,
    geometry_weights: tuple[float | Array, float | Array] | None,
    geometry_backend: str | None = None,
    allow_rgbd: bool = False,
    tile_sampling: tuple[Array, Array, int] | None = None,
) -> Array:
    """Apply appearance corrections, then image, geometry and auxiliary losses."""
    rgb = out[0] if allow_rgbd else out[0][..., :3]
    if cfg.post_mode == "bilateral_grid":
        assert batch.image_ids is not None
        rgb = apply_bilateral_grid(post_params, rgb, batch.image_ids)
    elif cfg.post_mode == "ppisp":
        assert batch.image_ids is not None and batch.camera_ids is not None
        rgb = apply_ppisp(post_params, rgb, batch.image_ids, batch.camera_ids)
    if tile_sampling is not None:
        keep, seed, tile_size = tile_sampling
        rgb = _mask_tile_gradients_unbiased(rgb, keep, seed, tile_size=tile_size, reweight=False)
    loss = fused_l1_ssim_loss(rgb, batch.target_rgb, ssim_lambda=cfg.ssim_lambda)
    if geometry_weights is not None:
        normal_w, dist_w = geometry_weights
        if geometry_backend is not None:
            if geometry_backend == "cute":
                from ..kernels.fused_loss import fused_2dgs_geom_loss_cute as geom_loss
            else:
                from ..pallas.fused_loss import fused_2dgs_geom_loss_pallas as geom_loss
            loss = loss + geom_loss(
                jax.lax.stop_gradient(out[0]),
                jax.lax.stop_gradient(out[1]),
                out[2],
                out[4],
                batch.Ks,
                jnp.float32(normal_w),
                jnp.float32(dist_w),
            )
        else:
            if out[3] is not None:
                alpha = out[1][0] if out[3].ndim == 3 else out[1]
                n_depth = jax.lax.stop_gradient(out[3] * alpha)
                n_dot = jnp.sum(out[2] * n_depth, axis=-1)
                loss = loss + _weighted_term(normal_w, jnp.mean(1.0 - n_dot))
            if out[4] is not None:
                loss = loss + _weighted_term(dist_w, jnp.mean(out[4]))
    if batch.depth_points is not None:
        assert batch.depth_values is not None
        sampled = _sample_depth_at_points(out[0][0, ..., 3], batch.depth_points)
        loss = loss + cfg.depth_lambda * depth_l1_loss(
            sampled, batch.depth_values, scene_scale=cfg.scene_scale
        )
    if cfg.post_mode == "bilateral_grid" and cfg.bilateral_grid_tv_weight > 0:
        loss = loss + cfg.bilateral_grid_tv_weight * total_variation_loss(post_params)
    elif cfg.post_mode == "ppisp" and cfg.ppisp_reg_weight > 0:
        assert cfg.ppisp_cfg is not None
        loss = loss + cfg.ppisp_reg_weight * ppisp_regularization_loss(post_params, cfg.ppisp_cfg)
    return loss


def regularize_splats(
    loss: Array,
    cfg: LossConfig,
    scales: Array,
    opacities: Array,
    *,
    activated: bool = False,
    fused_adam: bool = False,
    active_mask: Array | None = None,
    n_active: Array | None = None,
) -> Array:
    """Exclude bucket padding from both the sums and their denominators."""
    # The fused Adam tail already adds these derivatives during the parameter update.
    if cfg.opacity_reg > 0:
        if fused_adam:
            opacities = jax.lax.stop_gradient(opacities)
        op = opacities if activated else jax.nn.sigmoid(opacities)
        if active_mask is None:
            mean_op = jnp.mean(op)
        else:
            assert n_active is not None
            mean_op = jnp.sum(jnp.where(active_mask, op, 0.0)) / jnp.maximum(
                n_active.astype(jnp.float32), 1.0
            )
        loss = loss + cfg.opacity_reg * mean_op
    if cfg.scale_reg > 0:
        if fused_adam:
            scales = jax.lax.stop_gradient(scales)
        sc = scales if activated else jnp.exp(scales)
        if active_mask is None:
            mean_sc = jnp.mean(sc)
        else:
            assert n_active is not None
            mean_sc = jnp.sum(jnp.where(active_mask[:, None], sc, 0.0)) / jnp.maximum(
                3.0 * n_active.astype(jnp.float32), 1.0
            )
        loss = loss + cfg.scale_reg * mean_sc
    return loss
