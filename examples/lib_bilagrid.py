# SPDX-FileCopyrightText: Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Standalone Flax NNX implementation of 3D and CP-decomposed 4D Bilateral Grids.

Faithful JAX / Flax NNX port of upstream ``gsplat/examples/lib_bilagrid.py``
(Bilateral Guided Radiance Field Processing), using pure-JAX trilinear / 1D
interpolation with zero PyTorch or TensorLy dependencies.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

_RGB2GRAY_WEIGHT = jnp.array([0.299, 0.587, 0.114], dtype=jnp.float32)


def color_affine_transform(affine_mats: Array, rgb: Array) -> Array:
    """Apply per-pixel 3x4 color affine transforms ``affine_mats (..., 3, 4)`` to ``rgb (..., 3)``."""
    return jnp.einsum("...ij,...j->...i", affine_mats[..., :3], rgb) + affine_mats[..., 3]


def total_variation_loss(x: Array) -> Array:
    """Total variation loss on ``(B, C, ...)`` tensors matching upstream ``lib_bilagrid``."""
    if isinstance(x, nnx.Variable):
        x = x.get_value()
    x = jnp.asarray(x, dtype=jnp.float32)
    batch_size = max(int(x.shape[0]), 1)
    tv = jnp.zeros((), dtype=x.dtype)
    for axis in range(2, x.ndim):
        n_res = int(x.shape[axis])
        if n_res <= 1:
            continue
        sl1 = [builtins_slice(None)] * x.ndim
        sl2 = [builtins_slice(None)] * x.ndim
        sl1[axis] = builtins_slice(1, n_res)
        sl2[axis] = builtins_slice(0, n_res - 1)
        x1 = x[tuple(sl1)]
        x2 = x[tuple(sl2)]
        count = max(float(math.prod(x1.shape[1:])), 1.0)
        tv = tv + jnp.sum((x1 - x2) ** 2) / count
    return tv / float(batch_size)


builtins_slice = slice


def bilateral_grid_tv_loss(model: Any, config: Any) -> Array:
    """Compute weighted total variation across ``model.bil_grids``."""
    total_loss = jnp.zeros((), dtype=jnp.float32)
    for bil_grids in model.bil_grids:
        total_loss = total_loss + config.bilgrid_tv_loss_mult * total_variation_loss(
            bil_grids.grids.get_value()
        )
    return total_loss


def _trilinear_grid_sample_border(grids: Array, grid_xyz: Array) -> Array:
    """Batched 3D trilinear ``grid_sample(align_corners=True, padding_mode='border')``.

    Args:
        grids: ``(N, C, D, H, W)`` where ``D=L (guidance)``, ``H=grid_Y``, ``W=grid_X``.
        grid_xyz: ``(N, ..., 3)`` with ``(x, y, z)`` in ``[-1, 1]``.

    Returns:
        ``(N, ..., C)`` interpolated features.
    """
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


def _linear_sample_1d_border(table: Array, coords: Array) -> Array:
    """1D linear sample with ``align_corners=True, padding_mode='border'``.

    Args:
        table: ``(R, G)`` rank × grid size.
        coords: ``(N,)`` in ``[-1, 1]``.

    Returns:
        ``(N, R)`` sampled values.
    """
    G = int(table.shape[1])
    ix = jnp.clip((coords + 1.0) * 0.5 * float(max(G - 1, 0)), 0.0, float(max(G - 1, 0)))
    i0 = jnp.floor(ix).astype(jnp.int32)
    i1 = jnp.minimum(i0 + 1, G - 1)
    w = (ix - i0.astype(ix.dtype))[:, None]
    t = table.T  # (G, R)
    return t[i0] * (1.0 - w) + t[i1] * w


class BilateralGrid(nnx.Module):
    """3D bilateral grid module holding ``num`` per-view ``(12, L, H, W)`` affine grids."""

    def __init__(self, num: int, grid_X: int = 16, grid_Y: int = 16, grid_W: int = 8) -> None:
        self.grid_width = int(grid_X)
        self.grid_height = int(grid_Y)
        self.grid_guidance = int(grid_W)

        identity = self._init_identity_grid()
        self.grids = nnx.Param(jnp.tile(identity, (int(num), 1, 1, 1, 1)))

    def _init_identity_grid(self) -> Array:
        eye = jnp.array(
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            dtype=jnp.float32,
        )
        grid = jnp.broadcast_to(
            eye[:, None, None, None],
            (1, 12, self.grid_guidance, self.grid_height, self.grid_width),
        )
        return jnp.array(grid)

    @staticmethod
    def rgb2gray(rgb: Array) -> Array:
        return jnp.sum(rgb * _RGB2GRAY_WEIGHT, axis=-1, keepdims=True) * 2.0 - 1.0

    def tv_loss(self) -> Array:
        return total_variation_loss(self.grids.get_value())

    def __call__(self, grid_xy: Array, rgb: Array, idx: Array | None = None) -> Array:
        """Slice affine matrices ``(..., 3, 4)`` at normalized ``grid_xy`` and ``rgb``."""
        grid_xy = jnp.asarray(grid_xy, dtype=jnp.float32)
        rgb = jnp.asarray(rgb, dtype=jnp.float32)
        input_ndims = grid_xy.ndim
        if rgb.ndim != input_ndims:
            raise ValueError(f"grid_xy ndim {input_ndims} != rgb ndim {rgb.ndim}")
        if not (2 <= input_ndims <= 5):
            raise ValueError("Bilateral grid slicing only takes 2D, 3D, 4D, or 5D inputs")

        grids = self.grids.get_value()
        if idx is not None:
            idx_arr = jnp.asarray(idx, dtype=jnp.int32)
            grids = grids[idx_arr]
            if grids.ndim == 4:
                grids = grids[None]

        if grid_xy.shape[0] != grids.shape[0]:
            raise ValueError(
                f"Batch size mismatch: grids {grids.shape[0]} vs grid_xy {grid_xy.shape[0]}"
            )

        xy_norm = (grid_xy - 0.5) * 2.0
        z_norm = self.rgb2gray(rgb)
        grid_xyz = jnp.concatenate([xy_norm, z_norm], axis=-1)
        affine = _trilinear_grid_sample_border(grids, grid_xyz)
        return affine.reshape(*affine.shape[:-1], 3, 4)


def slice(bil_grids: BilateralGrid, xy: Array, rgb: Array, grid_idx: Array) -> dict[str, Array]:
    """Slice ``BilateralGrid`` and apply the affine color transform (matching upstream API)."""
    xy = jnp.asarray(xy, dtype=jnp.float32)
    rgb = jnp.asarray(rgb, dtype=jnp.float32)
    grid_idx = jnp.asarray(grid_idx, dtype=jnp.int32)
    orig_shape = rgb.shape

    if grid_idx.ndim == 0 or (grid_idx.ndim == 1 and grid_idx.shape[0] == 1):
        idx_1d = grid_idx.reshape(1)
        affine_mats = bil_grids(xy[None], rgb[None], idx_1d)[0]
    elif xy.ndim == 3 and grid_idx.ndim == 3:
        # Image shape (H, W, 2) with uniform per-pixel view index (H, W, 1)
        idx_1d = grid_idx[0, 0, 0:1]
        affine_mats = bil_grids(xy[None], rgb[None], idx_1d)[0]
    elif xy.ndim == 4:
        idx_1d = grid_idx[:, 0, 0, 0] if grid_idx.ndim == 4 else grid_idx.reshape(-1)
        affine_mats = bil_grids(xy, rgb, idx_1d)
    elif xy.ndim == 3:
        idx_1d = grid_idx[:, 0, 0] if grid_idx.ndim == 3 else grid_idx.reshape(-1)
        affine_mats = bil_grids(xy, rgb, idx_1d)
    else:
        idx_1d = grid_idx[:, 0] if grid_idx.ndim >= 2 else grid_idx
        affine_mats = bil_grids(xy, rgb, idx_1d)

    rgb_out = color_affine_transform(affine_mats, rgb)
    return {
        "rgb": rgb_out.reshape(*orig_shape),
        "rgb_affine_mats": affine_mats.reshape(*orig_shape[:-1], 3, 4),
    }


class BilateralGridCP4D(nnx.Module):
    """Low-rank CP-decomposed 4D bilateral grid ``(x, y, z, guidance) -> (3, 4)``."""

    def __init__(
        self,
        grid_X: int = 16,
        grid_Y: int = 16,
        grid_Z: int = 16,
        grid_W: int = 8,
        rank: int = 5,
        learn_gray: bool = True,
        gray_mlp_width: int = 8,
        gray_mlp_depth: int = 2,
        init_noise_scale: float = 1e-4,
        bound: float = 2.0,
        *,
        rngs: nnx.Rngs | None = None,
    ) -> None:
        if rngs is None:
            rngs = nnx.Rngs(0)
        self.grid_X = int(grid_X)
        self.grid_Y = int(grid_Y)
        self.grid_Z = int(grid_Z)
        self.grid_W = int(grid_W)
        self.rank = int(rank)
        self.learn_gray = bool(learn_gray)
        self.bound = float(bound)

        # Rank-1 exact identity initialization + small noise on extra ranks
        eye = jnp.array(
            [1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
            dtype=jnp.float32,
        )
        w0 = jnp.zeros((12, self.rank), dtype=jnp.float32).at[:, 0].set(eye)
        if self.rank > 1:
            w0 = w0.at[:, 1:].set(
                jax.random.normal(rngs.params(), (12, self.rank - 1)) * init_noise_scale
            )
        self.fac_0 = nnx.Param(w0)

        sizes = [self.grid_X, self.grid_Y, self.grid_Z, self.grid_W]
        inits = []
        resids = []
        for sz in sizes:
            base = jnp.zeros((self.rank, sz), dtype=jnp.float32).at[0, :].set(1.0)
            if self.rank > 1:
                base = base.at[1:, :].set(
                    jax.random.normal(rngs.params(), (self.rank - 1, sz)) * init_noise_scale
                )
            inits.append(base)
            resids.append(nnx.Param(jnp.zeros((self.rank, sz), dtype=jnp.float32)))
        self.fac_inits = nnx.data(inits)
        self.facs = nnx.List(resids)

        if self.learn_gray:
            layers: list[nnx.Linear] = [nnx.Linear(3, gray_mlp_width, rngs=rngs)]
            for layer in range(1, gray_mlp_depth):
                out_dim = gray_mlp_width if layer < gray_mlp_depth - 1 else 1
                layers.append(nnx.Linear(gray_mlp_width, out_dim, rngs=rngs))
            self.gray_layers = nnx.List(layers)
        else:
            self.gray_layers = None

    def _rgb2gray(self, rgb: Array) -> Array:
        if self.gray_layers is None:
            return jnp.sum(rgb * _RGB2GRAY_WEIGHT, axis=-1, keepdims=True) * 2.0 - 1.0
        h = rgb
        for idx, layer in enumerate(self.gray_layers):
            h = layer(h)
            if idx < len(self.gray_layers) - 1:
                h = nnx.relu(h)
        return jnp.tanh(2.0 * h)

    def tv_loss(self) -> Array:
        total = jnp.zeros((), dtype=jnp.float32)
        for fac in self.facs:
            arr = fac.get_value()[None, :, :, None]
            total = total + total_variation_loss(arr)
        return total

    def __call__(self, xyz: Array, rgb: Array) -> Array:
        xyz = jnp.asarray(xyz, dtype=jnp.float32)
        rgb = jnp.asarray(rgb, dtype=jnp.float32)
        orig_shape = xyz.shape[:-1]
        xyz_flat = xyz.reshape(-1, 3) / self.bound
        rgb_flat = rgb.reshape(-1, 3)
        gray = self._rgb2gray(rgb_flat)
        xyzw = jnp.concatenate([xyz_flat, gray], axis=-1)  # (N, 4)

        coef = jnp.ones((xyzw.shape[0], self.rank), dtype=jnp.float32)
        for i in range(4):
            table = self.facs[i].get_value() + self.fac_inits[i]
            coef = coef * _linear_sample_1d_border(table, xyzw[:, i])

        mat = coef @ self.fac_0.get_value().T  # (N, 12)
        return mat.reshape(*orig_shape, 3, 4)


def slice4d(bil_grid4d: BilateralGridCP4D, xyz: Array, rgb: Array) -> dict[str, Array]:
    """Slice a 4D CP bilateral grid and apply the color affine transform."""
    affine_mats = bil_grid4d(xyz, rgb)
    rgb_out = color_affine_transform(affine_mats, rgb)
    return {"rgb": rgb_out, "rgb_affine_mats": affine_mats}


__all__ = [
    "BilateralGrid",
    "BilateralGridCP4D",
    "bilateral_grid_tv_loss",
    "color_affine_transform",
    "slice",
    "slice4d",
    "total_variation_loss",
]
