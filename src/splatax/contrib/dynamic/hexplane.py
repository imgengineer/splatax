# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""HexPlane spatio-temporal feature field (4DGS / K-Planes)."""

from __future__ import annotations

import itertools
from typing import Optional, Sequence, Tuple

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

__all__ = ["HexPlaneField"]


def _normalize_aabb(pts: Array, aabb: Array) -> Array:
    """Linear remap of *pts* into ``[-1, 1]`` using the AABB (matching upstream)."""
    return (pts - aabb[0]) * (2.0 / (aabb[1] - aabb[0])) - 1.0


def _grid_sample_2d_border(grid: Array, coords: Array, align_corners: bool = True) -> Array:
    """Exact differentiable bilinear grid_sample with ``padding_mode='border'``.

    Args:
        grid: ``(1, C, H, W)`` feature plane.
        coords: ``(N, 2)`` normalized coordinates ``(x, y)`` in ``[-1, 1]``
            where ``x`` indexes ``W`` and ``y`` indexes ``H`` (PyTorch convention).

    Returns:
        ``(N, C)`` interpolated features.
    """
    _, C, H, W = grid.shape
    plane = grid[0]  # (C, H, W)
    x = coords[..., 0]
    y = coords[..., 1]

    if align_corners:
        ix = ((x + 1.0) * 0.5) * float(max(W - 1, 0))
        iy = ((y + 1.0) * 0.5) * float(max(H - 1, 0))
    else:
        ix = ((x + 1.0) * float(W) - 1.0) * 0.5
        iy = ((y + 1.0) * float(H) - 1.0) * 0.5

    ix = jnp.clip(ix, 0.0, float(max(W - 1, 0)))
    iy = jnp.clip(iy, 0.0, float(max(H - 1, 0)))

    ix0 = jnp.floor(ix).astype(jnp.int32)
    iy0 = jnp.floor(iy).astype(jnp.int32)
    ix1 = jnp.minimum(ix0 + 1, W - 1)
    iy1 = jnp.minimum(iy0 + 1, H - 1)

    wx = (ix - ix0.astype(ix.dtype))[..., None]
    wy = (iy - iy0.astype(iy.dtype))[..., None]

    # Gather (N, C) at 4 corners
    p = jnp.transpose(plane, (1, 2, 0))  # (H, W, C)
    v00 = p[iy0, ix0]
    v01 = p[iy0, ix1]
    v10 = p[iy1, ix0]
    v11 = p[iy1, ix1]

    top = v00 * (1.0 - wx) + v01 * wx
    bot = v10 * (1.0 - wx) + v11 * wx
    return top * (1.0 - wy) + bot * wy


def _grid_sample_3d_border(grid: Array, coords: Array, align_corners: bool = True) -> Array:
    """Exact differentiable trilinear grid_sample with ``padding_mode='border'``."""
    _, C, D, H, W = grid.shape
    vol = jnp.transpose(grid[0], (1, 2, 3, 0))  # (D, H, W, C)
    x, y, z = coords[..., 0], coords[..., 1], coords[..., 2]
    if align_corners:
        ix = ((x + 1.0) * 0.5) * float(max(W - 1, 0))
        iy = ((y + 1.0) * 0.5) * float(max(H - 1, 0))
        iz = ((z + 1.0) * 0.5) * float(max(D - 1, 0))
    else:
        ix = ((x + 1.0) * float(W) - 1.0) * 0.5
        iy = ((y + 1.0) * float(H) - 1.0) * 0.5
        iz = ((z + 1.0) * float(D) - 1.0) * 0.5

    ix = jnp.clip(ix, 0.0, float(max(W - 1, 0)))
    iy = jnp.clip(iy, 0.0, float(max(H - 1, 0)))
    iz = jnp.clip(iz, 0.0, float(max(D - 1, 0)))

    ix0, iy0, iz0 = (
        jnp.floor(ix).astype(jnp.int32),
        jnp.floor(iy).astype(jnp.int32),
        jnp.floor(iz).astype(jnp.int32),
    )
    ix1 = jnp.minimum(ix0 + 1, W - 1)
    iy1 = jnp.minimum(iy0 + 1, H - 1)
    iz1 = jnp.minimum(iz0 + 1, D - 1)

    wx = (ix - ix0.astype(ix.dtype))[..., None]
    wy = (iy - iy0.astype(iy.dtype))[..., None]
    wz = (iz - iz0.astype(iz.dtype))[..., None]

    c000 = vol[iz0, iy0, ix0]
    c001 = vol[iz0, iy0, ix1]
    c010 = vol[iz0, iy1, ix0]
    c011 = vol[iz0, iy1, ix1]
    c100 = vol[iz1, iy0, ix0]
    c101 = vol[iz1, iy0, ix1]
    c110 = vol[iz1, iy1, ix0]
    c111 = vol[iz1, iy1, ix1]

    c00 = c000 * (1.0 - wx) + c001 * wx
    c01 = c010 * (1.0 - wx) + c011 * wx
    c10 = c100 * (1.0 - wx) + c101 * wx
    c11 = c110 * (1.0 - wx) + c111 * wx
    c0 = c00 * (1.0 - wy) + c01 * wy
    c1 = c10 * (1.0 - wy) + c11 * wy
    return c0 * (1.0 - wz) + c1 * wz


def _grid_sample_wrapper(grid: Array, coords: Array, align_corners: bool = True) -> Array:
    grid_dim = coords.shape[-1]
    if grid.ndim == grid_dim + 1:
        grid = grid[None]
    coords_2d = coords.reshape(-1, grid_dim)
    if grid_dim == 2:
        return _grid_sample_2d_border(grid, coords_2d, align_corners=align_corners)
    if grid_dim == 3:
        return _grid_sample_3d_border(grid, coords_2d, align_corners=align_corners)
    raise NotImplementedError(
        f"_grid_sample_wrapper supports 2D / 3D coords only; got {grid_dim}D."
    )


def _init_grid_param(
    grid_nd: int,
    in_dim: int,
    out_dim: int,
    reso: Sequence[int],
    rngs: nnx.Rngs,
    a: float = 0.1,
    b: float = 0.5,
) -> nnx.List[nnx.Param]:
    if in_dim != len(reso):
        raise ValueError(f"_init_grid_param: in_dim={in_dim} != len(reso)={len(reso)}.")
    if grid_nd > in_dim:
        raise ValueError(f"_init_grid_param: grid_nd={grid_nd} > in_dim={in_dim}.")
    has_time_planes = in_dim == 4
    coo_combs = list(itertools.combinations(range(in_dim), grid_nd))
    grid_coefs: list[nnx.Param] = []
    for coo_comb in coo_combs:
        shape = [1, out_dim] + [reso[cc] for cc in coo_comb[::-1]]
        if has_time_planes and 3 in coo_comb:
            arr = jnp.ones(shape, dtype=jnp.float32)
        else:
            arr = jax.random.uniform(
                rngs.params(), shape=shape, dtype=jnp.float32, minval=a, maxval=b
            )
        grid_coefs.append(nnx.Param(arr))
    return nnx.List(grid_coefs)


_DEFAULT_PLANE_CONFIG: dict = {
    "grid_dimensions": 2,
    "input_coordinate_dim": 4,
    "output_coordinate_dim": 32,
    "resolution": [64, 64, 64, 25],
}
_DEFAULT_MULTIRES: tuple[int, ...] = (1, 2)


class HexPlaneField(nnx.Module):
    """Multi-resolution 6-plane decomposition of a 4D ``(x, y, z, t)`` feature field."""

    _SPATIAL_PLANE_IDXS: Tuple[int, ...] = (0, 1, 3)  # xy, xz, yz
    _TEMPORAL_PLANE_IDXS: Tuple[int, ...] = (2, 4, 5)  # xt, yt, zt

    def __init__(
        self,
        bounds: float = 1.6,
        planes_config: Optional[dict] = None,
        multires: Optional[Sequence[int]] = None,
        *,
        rngs: Optional[nnx.Rngs] = None,
    ) -> None:
        if rngs is None:
            rngs = nnx.Rngs(0)
        config = dict(planes_config) if planes_config is not None else dict(_DEFAULT_PLANE_CONFIG)
        multires_seq = list(multires) if multires is not None else list(_DEFAULT_MULTIRES)

        self.bounds = float(bounds)
        self.aabb = jnp.asarray(
            [[bounds, bounds, bounds], [-bounds, -bounds, -bounds]],
            dtype=jnp.float32,
        )
        self.grid_config = config
        self.multires = multires_seq
        self.concat_features = True

        scale_lists: list[nnx.List[nnx.Param]] = []
        self.feat_dim = 0
        for res in self.multires:
            scale_config = dict(config)
            base_reso = list(scale_config["resolution"])
            scale_config["resolution"] = [r * res for r in base_reso[:3]] + base_reso[3:]
            gp = _init_grid_param(
                grid_nd=scale_config["grid_dimensions"],
                in_dim=scale_config["input_coordinate_dim"],
                out_dim=scale_config["output_coordinate_dim"],
                reso=scale_config["resolution"],
                rngs=rngs,
            )
            if self.concat_features:
                self.feat_dim += int(gp[-1].get_value().shape[1])
            else:
                self.feat_dim = int(gp[-1].get_value().shape[1])
            scale_lists.append(gp)
        self.grids = nnx.List(scale_lists)

    def forward(self, xyzt: Array) -> Array:
        """Sample the multi-resolution HexPlane at 4D points ``(..., 4)``."""
        xyzt_arr = jnp.asarray(xyzt, dtype=jnp.float32)
        if xyzt_arr.shape[-1] != 4:
            raise ValueError(
                f"HexPlaneField.forward: xyzt last dim must be 4, "
                f"got shape {tuple(xyzt_arr.shape)}."
            )
        xyz = xyzt_arr[..., :3]
        t = xyzt_arr[..., 3:]
        xyz_norm = _normalize_aabb(xyz, self.aabb)
        pts = jnp.concatenate([xyz_norm, t], axis=-1).reshape(-1, 4)

        grid_dim = int(self.grid_config["grid_dimensions"])
        coo_combs = list(itertools.combinations(range(pts.shape[-1]), grid_dim))
        multi_scale: list[Array] = []
        for scale_grids in self.grids:
            interp_space: Array | float = 1.0
            for ci, coo_comb in enumerate(coo_combs):
                grid_val = scale_grids[ci].get_value()
                interp_plane = _grid_sample_wrapper(grid_val, pts[..., list(coo_comb)])
                interp_space = interp_space * interp_plane
            multi_scale.append(jnp.asarray(interp_space))
        return jnp.concatenate(multi_scale, axis=-1)

    def __call__(self, xyzt: Array) -> Array:
        return self.forward(xyzt)

    def spatial_planes(self) -> list[Array]:
        """Return the ``xy``, ``xz`` and ``yz`` feature planes of every resolution level.

        The planes are ordered by resolution level and then as ``xy``, ``xz``, ``yz``; each has
        shape ``(1, C, H, W)``. :func:`~splatax.contrib.dynamic.hexplane_regularization`
        applies its spatial smoothness term to them.
        """
        out: list[Array] = []
        for scale_grids in self.grids:
            for i in self._SPATIAL_PLANE_IDXS:
                out.append(scale_grids[i].get_value())
        return out

    def temporal_planes(self) -> list[Array]:
        """Return the ``xt``, ``yt`` and ``zt`` feature planes of every resolution level.

        The planes are ordered by resolution level and then as ``xt``, ``yt``, ``zt``; each has
        shape ``(1, C, T, S)``, with the time axis ``T`` before the spatial axis ``S``. They
        are initialized to ones. :func:`~splatax.contrib.dynamic.hexplane_regularization`
        applies its temporal smoothness and time L1 terms to them.
        """
        out: list[Array] = []
        for scale_grids in self.grids:
            for i in self._TEMPORAL_PLANE_IDXS:
                out.append(scale_grids[i].get_value())
        return out
