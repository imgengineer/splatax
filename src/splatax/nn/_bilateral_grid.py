# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Learned color transforms that vary over the image and with the luminance."""

from __future__ import annotations

import math

import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from .._src.backend import use_pallas
from ..losses._losses import total_variation_loss

_RGB2GRAY_WEIGHT = np.array([0.299, 0.587, 0.114], dtype=np.float32)


def _trilinear_grid_sample_border(grids: Array, grid_xyz: Array) -> Array:
    """Batched 3D trilinear ``grid_sample(align_corners=True, padding_mode='border')``."""
    N, C, D, H, W = grids.shape
    spatial_shape = grid_xyz.shape[1:-1]
    M = int(math.prod(spatial_shape)) if spatial_shape else 1
    coords = grid_xyz.reshape(N, M, 3)

    x, y, z = coords[..., 0], coords[..., 1], coords[..., 2]
    ix = jnp.clip((x + 1.0) * 0.5 * float(max(W - 1, 0)), 0.0, float(max(W - 1, 0)))
    iy = jnp.clip((y + 1.0) * 0.5 * float(max(H - 1, 0)), 0.0, float(max(H - 1, 0)))
    iz = jnp.clip((z + 1.0) * 0.5 * float(max(D - 1, 0)), 0.0, float(max(D - 1, 0)))

    ix0 = jnp.floor(ix).astype(jnp.int32)
    iy0 = jnp.floor(iy).astype(jnp.int32)
    iz0 = jnp.floor(iz).astype(jnp.int32)
    ix1 = jnp.minimum(ix0 + 1, W - 1)
    iy1 = jnp.minimum(iy0 + 1, H - 1)
    iz1 = jnp.minimum(iz0 + 1, D - 1)

    wx = (ix - ix0.astype(ix.dtype))[..., None]
    wy = (iy - iy0.astype(iy.dtype))[..., None]
    wz = (iz - iz0.astype(iz.dtype))[..., None]

    vol = jnp.transpose(grids, (0, 2, 3, 4, 1))  # (N, D, H, W, C)
    n_idx = jnp.arange(N, dtype=jnp.int32)[:, None]

    c000 = vol[n_idx, iz0, iy0, ix0]
    c001 = vol[n_idx, iz0, iy0, ix1]
    c010 = vol[n_idx, iz0, iy1, ix0]
    c011 = vol[n_idx, iz0, iy1, ix1]
    c100 = vol[n_idx, iz1, iy0, ix0]
    c101 = vol[n_idx, iz1, iy0, ix1]
    c110 = vol[n_idx, iz1, iy1, ix0]
    c111 = vol[n_idx, iz1, iy1, ix1]

    c00 = c000 * (1.0 - wx) + c001 * wx
    c01 = c010 * (1.0 - wx) + c011 * wx
    c10 = c100 * (1.0 - wx) + c101 * wx
    c11 = c110 * (1.0 - wx) + c111 * wx
    c0 = c00 * (1.0 - wy) + c01 * wy
    c1 = c10 * (1.0 - wy) + c11 * wy
    out = c0 * (1.0 - wz) + c1 * wz
    return out.reshape(N, *spatial_shape, C)


def apply_bilateral_grid(
    grids: Array,
    rgb: Array,
    view_ids: Array,
) -> Array:
    """Apply per-view 3D bilateral grid ``grids [V, 12, L, Y, X]`` to ``rgb [B, H, W, 3]``."""
    rgb = jnp.asarray(rgb, dtype=jnp.float32)
    if use_pallas(grids.dtype):
        from .._src.pallas._post_process_bg import (
            apply_bilateral_grid_pallas,
            bilateral_grid_pallas_supported,
        )

        if bilateral_grid_pallas_supported(grids, rgb):
            return apply_bilateral_grid_pallas(grids, rgb, view_ids)
    B, H, W, _ = rgb.shape
    idx = jnp.asarray(view_ids, dtype=jnp.int32).reshape(B)
    sel_grids = grids[idx]

    xs = (jnp.arange(W, dtype=jnp.float32) + 0.5) / float(W)
    ys = (jnp.arange(H, dtype=jnp.float32) + 0.5) / float(H)
    gx, gy = jnp.meshgrid(xs, ys, indexing="xy")
    xy = jnp.broadcast_to(jnp.stack([gx, gy], axis=-1)[None], (B, H, W, 2))
    xy_norm = (xy - 0.5) * 2.0
    z_norm = jnp.sum(rgb * _RGB2GRAY_WEIGHT, axis=-1, keepdims=True) * 2.0 - 1.0
    grid_xyz = jnp.concatenate([xy_norm, z_norm], axis=-1)
    affine = _trilinear_grid_sample_border(sel_grids, grid_xyz).reshape(B, H, W, 3, 4)
    return jnp.einsum("...ij,...j->...i", affine[..., :3], rgb) + affine[..., 3]


class BilateralGrid(nnx.Module):
    """A color transform of each view that varies with the position and the luminance of a pixel.

    Args:
        num_views: Number of views.
        shape: Number of grid points along the width, the height and the luminance.

    Attributes:
        grids: Affine transforms, ``(num_views, 12, L, Y, X)``. The initial ones are the identity.
    """

    def __init__(self, num_views: int, shape: tuple[int, int, int] = (16, 16, 8)) -> None:
        width, height, luminance = shape
        identity = jnp.eye(3, 4, dtype=jnp.float32).reshape(1, 12, 1, 1, 1)
        self.grids = nnx.Param(jnp.tile(identity, (num_views, 1, luminance, height, width)))

    def __call__(self, rgb: Array, view_ids: Array) -> Array:
        """Transform images ``(B, H, W, 3)`` of the views ``view_ids``, ``(B,)``."""
        return apply_bilateral_grid(self.grids.get_value(), rgb, view_ids)

    def regularization_loss(self) -> Array:
        """Total variation of the grids, see :func:`~splatax.losses.total_variation_loss`."""
        return total_variation_loss(self.grids.get_value())


__all__ = ["BilateralGrid", "apply_bilateral_grid"]
