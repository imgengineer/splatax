# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tile layout and intersections of projected Gaussians with tiles."""

from __future__ import annotations

import math
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._src.backend import use_cute, use_pallas
from .._src.cameras import Cameras
from .._src.lidar import SpinningLidar
from .._src.ops.intersection import encode_tile_offsets, intersect_tiles, intersect_tiles_lidar
from ..ops._tiles import TileIntersections


def tile_backend(values: Array, other: Array | None = None) -> Literal["pallas", "cute"] | None:
    """Only matching GPU paths can consume compact indices and unmasked padding."""
    if use_pallas(values.dtype) and (other is None or use_pallas(other.dtype)):
        return None if jax.config.jax_enable_x64 else "pallas"
    if use_cute(values.dtype) and (other is None or use_cute(other.dtype)):
        return None if jax.config.jax_enable_x64 else "cute"
    return None


class TileGrid(NamedTuple):
    size: int
    cols: int
    rows: int

    @classmethod
    def of(cls, cameras: Cameras, tile_size: int) -> TileGrid:
        if cameras.lidar is not None:
            tiling = cameras.lidar.tiling
            return cls(tile_size, tiling.n_bins_azimuth, tiling.n_bins_elevation)
        return cls(
            tile_size,
            math.ceil(cameras.width / tile_size),
            math.ceil(cameras.height / tile_size),
        )

    def visible_only(
        self,
        backend: str | None,
        means: Array,
        coeffs: tuple[Array, Array] | None,
        max_isects: int | None,
    ) -> bool:
        """Skipping projection writes requires compact visible IDs in both sort and packing."""
        if not (
            backend is not None
            and means.ndim == 2
            and self.size == 16
            and coeffs is not None
            and coeffs[0].shape[-1] == 3
            and max_isects is not None
            and max_isects > 0
            and self.cols * self.rows <= 1 << 24
        ):
            return False
        if backend == "pallas":
            from .._src.pallas.isect import _COMPACT_VIS_IDS_MIN
        else:
            from .._src.cute.isect import _COMPACT_VIS_IDS_MIN
        return means.shape[-2] >= _COMPACT_VIS_IDS_MIN

    def projection_counts(
        self,
        means: Array,
        viewmats: Array,
        n_images: int,
        *,
        pallas: bool,
        max_isects: int | None,
        compact: bool,
        deterministic: bool = False,
        low_pass: bool = False,
    ) -> tuple[int, int, int, bool]:
        """Choose the same count encoding for fused projection and tile emission."""
        entries = n_images * int(means.shape[-2])
        if pallas:
            from .._src.pallas.isect import should_use_inline_meta_3dgs

            padded = (
                max_isects is not None
                or isinstance(means, jax.core.Tracer)
                or isinstance(viewmats, jax.core.Tracer)
            )
            inline = should_use_inline_meta_3dgs(
                entries,
                n_images,
                self.cols,
                self.rows,
                has_lp=low_pass,
                is_padded_call=padded,
                return_det_perm=deterministic,
                return_compact_vis=compact and (padded or not low_pass),
            )
        else:
            from .._src.cute.isect import should_use_inline_meta_3dgs_cute

            inline = should_use_inline_meta_3dgs_cute(entries, n_images, self.cols, self.rows)
        return self.size, self.cols, self.rows, inline


class RawTiles(NamedTuple):
    """Tile lists in the form that the rasterizers read."""

    tiles_per_gauss: Array
    isect_ids: Array
    flatten_ids: Array
    pair_count: Array
    required: Array
    overflow: Array
    offsets: Array
    det_perm: Any
    compact_vis: tuple[Array, Array] | None

    def public(
        self, width: int, height: int, tile_size: int, *, tail_unfilled: bool
    ) -> TileIntersections:
        """Fill the padding and undo the numbering by visible Gaussians."""
        ids, flat = self.isect_ids, self.flatten_ids
        n_slots = int(flat.shape[0])
        if n_slots > 0 and (tail_unfilled or self.compact_vis is not None):
            used = jnp.arange(n_slots, dtype=jnp.int32) < self.pair_count
            if tail_unfilled:
                ids = jnp.where(used, ids.astype(jnp.uint32), jnp.uint32(0xFFFFFFFF))
            if self.compact_vis is not None:
                last = max(int(self.tiles_per_gauss.size) - 1, 0)
                flat = self.compact_vis[0][jnp.clip(flat, 0, last)]
            flat = jnp.where(used, flat, jnp.int32(-1))
        return TileIntersections(
            gaussian_ids=flat,
            tile_ids=ids,
            offsets=self.offsets,
            counts=self.tiles_per_gauss,
            num_pairs=self.pair_count[0],
            required=self.required[0],
            overflow=self.overflow[0],
            width=width,
            height=height,
            tile_size=tile_size,
        )


def intersect_grid(
    grid: TileGrid,
    means2d: Array,
    radii: Array | None,
    depths: Array,
    *,
    max_isects: int | None,
    skip_tail: bool = False,
    deterministic: bool = False,
    compact: bool = False,
    conics: Array | None = None,
    opacities: Array | None = None,
    ellipse_means: Array | None = None,
    low_pass_inv_sq: float | None = None,
    tile_counts: Array | None = None,
    count_spec: tuple[int, int, int, bool] | None = None,
    tile_words: Array | None = None,
    near: float = 0.0,
    lidar: SpinningLidar | None = None,
) -> RawTiles:
    """Intersect Gaussians projected to ``[..., C, N]`` with the tiles of their images.

    ``near`` is the smallest depth of a visible Gaussian, or 0 if it is not known.
    """
    image_shape = depths.shape[:-1]
    n_images = math.prod(image_shape)
    xy = jax.lax.stop_gradient(means2d)
    z = jax.lax.stop_gradient(depths)
    det_perm = compact_vis = None
    if lidar is not None:
        assert radii is not None
        result = intersect_tiles_lidar(
            lidar,
            xy,
            radii,
            z,
            sort=True,
            max_isects=max_isects,
            _return_pair_count=True,
            _return_overflow=True,
        )
    else:
        result = intersect_tiles(
            xy,
            radii,
            z,
            grid.size,
            grid.cols,
            grid.rows,
            sort=True,
            conics=conics,
            opacities=opacities,
            max_isects=max_isects,
            _skip_tail=skip_tail,
            _return_pair_count=True,
            _return_overflow=True,
            _return_det_perm=deterministic,
            _return_compact_vis=compact,
            _ell_means2d=ellipse_means,
            _lp_filter_inv_sq=low_pass_inv_sq,
            _precomputed_counts=(tile_counts, count_spec[3])
            if tile_counts is not None and count_spec is not None
            else None,
            _tile_words=tile_words,
            _min_depth=near if near >= 1e-30 else None,
        )
        if compact:
            *result, compact_vis = result
        if deterministic:
            *result, det_perm = result
    per_gauss, ids, flat, count, required, overflow = result
    offsets = encode_tile_offsets(ids, n_images, grid.cols, grid.rows, _pair_count=count)
    return RawTiles(
        per_gauss,
        ids,
        flat,
        count,
        required,
        overflow,
        offsets.reshape(*image_shape, grid.rows, grid.cols),
        det_perm,
        compact_vis,
    )
