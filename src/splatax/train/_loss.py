# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared training objective for dense, packed and eager rendering."""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax import Array

from ..losses._losses import (
    _mask_tile_gradients_unbiased,
    depth_l1_loss,
    fused_l1_ssim_loss,
    total_variation_loss,
)
from ..nn._image_modules import (
    PPISPConfig,
    apply_bilateral_grid,
    apply_ppisp,
    ppisp_regularization_loss,
)
from ._config import _sample_depth_at_points
from ._step_types import TrainBatch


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
    normal_loss_depth: Literal["expected", "accumulated"] = "expected"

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
            normal_loss_depth=cfg.normal_loss_depth,
        )

    @property
    def geometry_render_mode(self) -> str:
        """2DGS render mode whose depth gives the normals of the normal loss."""
        return "RGB+ED" if self.normal_loss_depth == "expected" else "RGB+D"


def _weighted_term(weight: float | Array, term: Array) -> Array:
    if isinstance(weight, float):
        return weight * term if weight > 0 else jnp.float32(0)
    # A disabled term may be non-finite. Mask both factors for dynamic JIT weights.
    enabled = weight > 0
    return jnp.where(enabled, weight, 0.0) * jnp.where(enabled, term, 0.0)


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7))
def fused_geometry_loss(
    raw_colors: Array,
    alphas: Array,
    normals: Array,
    distort: Array,
    Ks: Array,
    weights: Array,
    expected: bool,
    backend: str,
) -> Array:
    """2DGS normal consistency + distortion loss of one image in a single kernel.

    Channel 3 of ``raw_colors`` is the accumulated depth. The depth normals come from it, divided
    by ``alphas`` if ``expected``. ``weights`` holds the normal and the distortion weight.
    """
    return _fused_geometry_loss_fwd(
        raw_colors, alphas, normals, distort, Ks, weights, expected, backend
    )[0]


def _fused_geometry_loss_fwd(
    raw_colors, alphas, normals, distort, Ks, weights, expected: bool, backend: str
):
    if backend == "cute":
        from .._src.cute.fused_loss import fused_2dgs_geom_loss_and_grad_cute as kernel
    else:
        from .._src.pallas.fused_loss import fused_2dgs_geom_loss_and_grad_pallas as kernel
    loss, g_normals, g_depth, g_alphas = kernel(
        raw_colors, alphas, normals, distort, Ks, weights, expected=expected
    )
    no_pad = [(0, 0)] * (raw_colors.ndim - 1)
    return loss, (
        jnp.pad(g_depth.reshape(alphas.shape), [*no_pad, (3, raw_colors.shape[-1] - 4)]),
        g_alphas.reshape(alphas.shape) if expected else None,
        g_normals.reshape(normals.shape),
        jnp.full(distort.shape, jnp.maximum(weights[1], 0.0) / alphas.size),
        None,
        None,
    )


def _fused_geometry_loss_bwd(expected: bool, backend: str, grads, g: Array):
    del expected, backend
    return jax.tree.map(lambda x: x * g, grads)


fused_geometry_loss.defvjp(_fused_geometry_loss_fwd, _fused_geometry_loss_bwd)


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
    target = batch.target_rgb
    if batch.mask is not None:
        rgb = jnp.where(batch.mask[..., None], rgb, 0)
        target = jnp.where(batch.mask[..., None], target, 0)
    loss = fused_l1_ssim_loss(rgb, target, ssim_lambda=cfg.ssim_lambda)
    if geometry_weights is not None:
        normal_w, dist_w = geometry_weights
        if geometry_backend is not None:
            # The alpha that weights the depth normals is a constant, so alpha only has a gradient
            # where the expected depth divides by it.
            expected = cfg.normal_loss_depth == "expected"
            loss = loss + fused_geometry_loss(
                out[0],
                out[1] if expected else jax.lax.stop_gradient(out[1]),
                out[2],
                out[4],
                batch.Ks,
                jnp.stack([jnp.float32(normal_w), jnp.float32(dist_w)]),
                expected,
                geometry_backend,
            )
        else:
            if out[3] is not None:
                alpha = out[1][0] if out[3].ndim == 3 else out[1]
                n_depth = out[3] * jax.lax.stop_gradient(alpha)
                n_dot = jnp.sum(out[2] * n_depth, axis=-1)
                loss = loss + _weighted_term(normal_w, jnp.mean(1.0 - n_dot))
            if out[4] is not None:
                loss = loss + _weighted_term(dist_w, jnp.mean(out[4]))
    if batch.depth_points is not None:
        assert batch.depth_values is not None
        depth = out[0][..., 3]
        points = batch.depth_points.reshape(depth.shape[0], -1, 2)
        sampled = jax.vmap(_sample_depth_at_points)(depth, points)
        values = batch.depth_values.reshape(sampled.shape)
        # Samples without a depth only pad the arrays. They add 0 to the sum of the mean, and
        # the last factor takes them out of its denominator.
        valid = values > 0
        num_valid = jnp.maximum(jnp.sum(valid, dtype=sampled.dtype), 1)
        depth_loss = depth_l1_loss(
            jnp.where(valid, sampled, 0.0), values, scene_scale=cfg.scene_scale
        )
        loss = loss + cfg.depth_lambda * depth_loss * (valid.size / num_valid)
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
