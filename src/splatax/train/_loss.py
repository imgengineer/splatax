# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Objective of the training."""

from __future__ import annotations

import functools
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ..losses._losses import (
    _mask_tile_gradients_unbiased,
    depth_l1_loss,
    fused_l1_ssim_loss,
    total_variation_loss,
)
from ..nn import PPISPConfig, apply_bilateral_grid, apply_ppisp, ppisp_regularization_loss
from ..rendering._common import Rendered
from ..rendering._config import DepthMode
from ._batch import Batch
from ._config import PostProcessing, TrainConfig


class LossConfig(NamedTuple):
    """Settings of the loss that a step is compiled for."""

    ssim_lambda: float
    ssim_window: int
    l2_lambda: float
    opacity_reg: float
    scale_reg: float
    normal_loss_depth: DepthMode
    post_processing: PostProcessing
    post_reg: float
    depth_weight: float
    depth_scale: float


def loss_config(config: TrainConfig, scene_scale: float, *, has_depth: bool) -> LossConfig:
    """Settings of ``config``. Those of a term that is off have a fixed value."""
    post_reg = {
        "none": 0.0,
        "bilateral_grid": config.bilateral_grid_tv_weight,
        "ppisp": config.ppisp_reg_weight,
    }[config.post_processing]
    return LossConfig(
        ssim_lambda=config.ssim_lambda,
        ssim_window=config.ssim_window,
        l2_lambda=config.l2_lambda,
        opacity_reg=config.opacity_reg,
        scale_reg=config.scale_reg,
        normal_loss_depth=config.normal_loss_depth,
        post_processing=config.post_processing,
        post_reg=post_reg,
        depth_weight=config.depth_lambda if has_depth else 0.0,
        depth_scale=scene_scale if has_depth else 1.0,
    )


def _sample_depth_at_points(depth_map: Array, points_2d: Array) -> Array:
    """Differentiable bilinear sampling of ``depth_map [H, W]`` at ``points_2d [M, 2]`` ``(u, v)``."""
    h, w = int(depth_map.shape[0]), int(depth_map.shape[1])
    u = jnp.clip(points_2d[:, 0], 0.0, float(max(w - 1, 0)))
    v = jnp.clip(points_2d[:, 1], 0.0, float(max(h - 1, 0)))
    u0 = jnp.floor(u).astype(jnp.int32)
    v0 = jnp.floor(v).astype(jnp.int32)
    u1 = jnp.minimum(u0 + 1, w - 1)
    v1 = jnp.minimum(v0 + 1, h - 1)
    wu = u - u0.astype(jnp.float32)
    wv = v - v0.astype(jnp.float32)
    d00 = depth_map[v0, u0]
    d01 = depth_map[v0, u1]
    d10 = depth_map[v1, u0]
    d11 = depth_map[v1, u1]
    return (1.0 - wv) * ((1.0 - wu) * d00 + wu * d01) + wv * ((1.0 - wu) * d10 + wu * d11)


def _weighted(weight: Array, term: Array) -> Array:
    """``weight * term``, or 0 for the weight 0 even if ``term`` is not finite."""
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
    out: Rendered,
    batch: Batch,
    config: LossConfig,
    *,
    post_params: Any = None,
    geometry_weights: tuple[Array, Array] | None = None,
    geometry_backend: str | None = None,
    accepts_depth: bool = False,
    tile_sampling: tuple[Array, Array, int] | None = None,
) -> Array:
    """Loss of the rendered images after the color corrections.

    Args:
        out: Rendered images.
        batch: Training images.
        config: Settings.
        post_params: Parameters of the color corrections.
        geometry_weights: Weights of the normal and the distortion loss of 2DGS.
        geometry_backend: Back end whose kernel computes these two losses.
        accepts_depth: The kernel of the image loss skips a fourth channel of the rendered images.
        tile_sampling: Fraction of the tiles that pass on their gradient, seed and tile size.
    """
    rgb = out.image if accepts_depth else out.image[..., :3]
    if config.post_processing == "bilateral_grid":
        assert batch.image_ids is not None
        rgb = apply_bilateral_grid(post_params, rgb, batch.image_ids)
    elif config.post_processing == "ppisp":
        assert batch.image_ids is not None and batch.camera_ids is not None
        rgb = apply_ppisp(post_params, rgb, batch.image_ids, batch.camera_ids)
    if tile_sampling is not None:
        keep_ratio, seed, tile_size = tile_sampling
        rgb = _mask_tile_gradients_unbiased(
            rgb, keep_ratio, seed, tile_size=tile_size, reweight=False
        )
    target = batch.target_rgb
    if batch.mask is not None:
        target = jnp.concatenate(target) if isinstance(target, tuple) else target
        rgb = jnp.where(batch.mask[..., None], rgb, 0)
        target = jnp.where(batch.mask[..., None], target, 0)
    loss = fused_l1_ssim_loss(
        rgb,
        target,
        ssim_lambda=config.ssim_lambda,
        l2_lambda=config.l2_lambda,
        window_size=config.ssim_window,
    )
    if geometry_weights is not None:
        normal_weight, dist_weight = geometry_weights
        if geometry_backend is not None:
            # The alpha that weights the depth normals is a constant, so alpha only has a gradient
            # where the expected depth divides by it.
            expected = config.normal_loss_depth == "expected"
            loss = loss + fused_geometry_loss(
                out.image,
                out.alpha if expected else jax.lax.stop_gradient(out.alpha),
                out.normals,
                out.distortion,
                batch.cameras.Ks,
                jnp.stack([normal_weight, dist_weight]),
                expected,
                geometry_backend,
            )
        else:
            assert out.normals is not None and out.depth_normals is not None
            assert out.distortion is not None
            n_depth = out.depth_normals * jax.lax.stop_gradient(out.alpha)
            n_dot = jnp.sum(out.normals * n_depth, axis=-1)
            loss = loss + _weighted(normal_weight, jnp.mean(1.0 - n_dot))
            loss = loss + _weighted(dist_weight, jnp.mean(out.distortion))
    if batch.depth_points is not None:
        assert batch.depth_values is not None
        values = batch.depth_values
        sampled = jax.vmap(_sample_depth_at_points)(out.image[..., 3], batch.depth_points)
        # Samples without a depth only pad the arrays. They add 0 to the sum of the mean, and
        # the last factor takes them out of its denominator.
        valid = values > 0
        num_valid = jnp.maximum(jnp.sum(valid, dtype=sampled.dtype), 1)
        depth_loss = depth_l1_loss(
            jnp.where(valid, sampled, 0.0), values, scene_scale=config.depth_scale
        )
        loss = loss + config.depth_weight * depth_loss * (valid.size / num_valid)
    if config.post_processing == "bilateral_grid" and config.post_reg > 0:
        loss = loss + config.post_reg * total_variation_loss(post_params)
    elif config.post_processing == "ppisp" and config.post_reg > 0:
        loss = loss + config.post_reg * ppisp_regularization_loss(post_params, PPISPConfig())
    return loss


def regularization(
    loss: Array,
    config: LossConfig,
    scales: Array,
    opacities: Array,
    *,
    activated: bool,
    is_active: Array | None,
    num_gaussians: Array,
) -> Array:
    """Add the weighted mean opacity and scale to ``loss``.

    ``activated`` tells whether ``scales`` and ``opacities`` are those values, or their logarithms
    and logits. ``is_active`` marks the rows that are not padding.
    """
    if config.opacity_reg > 0:
        opacities = opacities if activated else jax.nn.sigmoid(opacities)
        if is_active is None:
            mean = jnp.mean(opacities)
        else:
            total = jnp.sum(jnp.where(is_active, opacities, 0.0))
            mean = total / jnp.maximum(num_gaussians.astype(jnp.float32), 1.0)
        loss = loss + config.opacity_reg * mean
    if config.scale_reg > 0:
        scales = scales if activated else jnp.exp(scales)
        if is_active is None:
            mean = jnp.mean(scales)
        else:
            total = jnp.sum(jnp.where(is_active[:, None], scales, 0.0))
            mean = total / jnp.maximum(3.0 * num_gaussians.astype(jnp.float32), 1.0)
        loss = loss + config.scale_reg * mean
    return loss
