# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Static tile layout and shared intersection handling for camera and LiDAR renders."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from ._lidar import RowOffsetStructuredSpinningLidarModelParametersExt
from ._ops import _use_cute, _use_pallas, isect_offset_encode, isect_tiles, isect_tiles_lidar
from ._rendering_common import _ProjectionLayout


def _render_with_retry(
    render: Callable[..., tuple[Array, Array | None, Array | None]],
    *args: Any,
    max_isects: int | None,
    metadata: dict[str, Any] | None = None,
) -> tuple[Array, int | None]:
    """Retry a truncated frame once and retain its larger static capacity for later views."""
    image, required, overflow = render(*args, max_isects=max_isects)
    if metadata is not None and isinstance(overflow, jax.core.Tracer):
        # An enclosing JIT must decide when to grow its static capacity.
        metadata.update(max_isects_required=required, isect_overflow=overflow)
        return image, max_isects
    if overflow is not None and bool(overflow):
        assert required is not None
        max_isects = 1 << (int(required) - 1).bit_length()
        image, required, overflow = render(*args, max_isects=max_isects)
        if overflow is not None and bool(overflow):
            assert required is not None
            raise RuntimeError(
                f"Rendering still overflowed {max_isects=} ({int(required)} required)"
            )
    return image, max_isects


def _tile_backend(values: Array, other: Array | None = None) -> Literal["pallas", "cute"] | None:
    """Only matching GPU paths can consume compact indices and unmasked padding."""
    if _use_pallas(values.dtype) and (other is None or _use_pallas(other.dtype)):
        return None if jax.config.jax_enable_x64 else "pallas"
    if _use_cute(values.dtype) and (other is None or _use_cute(other.dtype)):
        return None if jax.config.jax_enable_x64 else "cute"
    return None


class _TileGrid(NamedTuple):
    size: int
    cols: int
    rows: int

    @classmethod
    def for_image(cls, width: int, height: int, tile_size: int) -> _TileGrid:
        return cls(tile_size, math.ceil(width / tile_size), math.ceil(height / tile_size))

    def visible_only(
        self,
        backend: str | None,
        means: Array,
        colors: Array | tuple[Array, Array] | None,
        sh_degree: int | None,
        max_isects: int | None,
    ) -> bool:
        """Skipping projection writes requires compact visible IDs in both sort and packing."""
        if not (
            backend is not None
            and means.ndim == 2
            and self.size == 16
            and sh_degree is not None
            and isinstance(colors, tuple)
            and colors[0].shape[-1] == 3
            and max_isects is not None
            and max_isects > 0
            and self.cols * self.rows <= 1 << 24
        ):
            return False
        if backend == "pallas":
            from .pallas.isect import _COMPACT_VIS_IDS_MIN
        else:
            from .kernels.isect import _COMPACT_VIS_IDS_MIN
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
            from .pallas.isect import should_use_inline_meta_3dgs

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
            from .kernels.isect import should_use_inline_meta_3dgs_cute

            inline = should_use_inline_meta_3dgs_cute(entries, n_images, self.cols, self.rows)
        return self.size, self.cols, self.rows, inline


class _TileIntersections(NamedTuple):
    """Raw rasterizer inputs. Public IDs are materialized only when building metadata."""

    tiles_per_gauss: Array
    isect_ids: Array
    flatten_ids: Array
    pair_count: Array
    required: Array
    overflow: Array
    offsets: Array
    det_perm: Any
    compact_vis: tuple[Array, Array] | None

    def add_metadata(self, meta: dict[str, Any], *, lazy_tail_mask: bool, n_entries: int) -> None:
        ids, flat = _finalize_isect_meta(
            self.isect_ids,
            self.flatten_ids,
            self.pair_count,
            lazy_tail_mask=lazy_tail_mask,
            compact_vis=self.compact_vis,
            n_entries=n_entries,
        )
        meta.update(
            tile_width=int(self.offsets.shape[-1]),
            tile_height=int(self.offsets.shape[-2]),
            tiles_per_gauss=self.tiles_per_gauss,
            isect_ids=ids,
            flatten_ids=flat,
            isect_offsets=self.offsets,
        )

    def add_counts(self, meta: dict[str, Any]) -> None:
        meta["pair_count"] = self.pair_count
        meta["max_isects_required"] = self.required[0]
        meta["isect_overflow"] = self.overflow[0]


def _intersect_tiles(
    grid: _TileGrid,
    means2d: Array,
    radii: Array,
    depths: Array,
    *,
    layout: _ProjectionLayout,
    max_isects: int | None,
    segmented: bool = False,
    skip_tail: bool = False,
    deterministic: bool = False,
    compact: bool = False,
    conics: Array | None = None,
    opacities: Array | None = None,
    ellipse_means: Array | None = None,
    low_pass_inv_sq: float | None = None,
    tile_counts: Array | None = None,
    count_spec: tuple[int, int, int, bool] | None = None,
    lidar: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
) -> _TileIntersections:
    """Intersect projected primitives and encode offsets in the local camera layout."""
    cameras, packed = layout.cameras, layout.packed
    batch_ids, camera_ids, gaussian_ids = layout.batch_ids, layout.camera_ids, layout.gaussian_ids
    n_images = math.prod(layout.batch_shape) * cameras
    xy = jax.lax.stop_gradient(means2d)
    z = jax.lax.stop_gradient(depths)
    image_ids = (
        (batch_ids * cameras + camera_ids)
        if packed and batch_ids is not None and camera_ids is not None
        else None
    )
    det_perm = compact_vis = None
    if lidar is not None:
        result = isect_tiles_lidar(
            lidar,
            xy,
            radii,
            z,
            sort=True,
            segmented=segmented,
            packed=packed,
            n_images=n_images if packed else None,
            image_ids=image_ids,
            gaussian_ids=gaussian_ids,
            max_isects=max_isects,
            _return_pair_count=True,
            _return_overflow=True,
        )
    else:
        result = isect_tiles(
            xy,
            radii,
            z,
            grid.size,
            grid.cols,
            grid.rows,
            sort=True,
            segmented=segmented,
            packed=packed,
            n_images=n_images if packed else None,
            image_ids=image_ids,
            gaussian_ids=gaussian_ids,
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
        )
        if compact:
            *result, compact_vis = result
        if deterministic:
            *result, det_perm = result
    per_gauss, ids, flat, count, required, overflow = result
    offsets = isect_offset_encode(ids, n_images, grid.cols, grid.rows, _pair_count=count)
    return _TileIntersections(
        per_gauss,
        ids,
        flat,
        count,
        required,
        overflow,
        offsets.reshape(*layout.batch_shape, cameras, grid.rows, grid.cols),
        det_perm,
        compact_vis,
    )


def _finalize_isect_meta(
    isect_ids: Array,
    flatten_ids: Array,
    pair_count: Array,
    *,
    lazy_tail_mask: bool,
    compact_vis: tuple[Array, Array] | None,
    n_entries: int,
) -> tuple[Array, Array]:
    """Lazily restore public ``uint32`` / ``-1`` padding and uncompacted ids in ``meta``.

    Under ``jax.jit``, XLA eliminates these elementwise masks whenever callers ignore
    ``meta["isect_ids"]`` and ``meta["flatten_ids"]``.
    """
    n_slots = int(flatten_ids.shape[0])
    pair_in_range: Array | None = None
    if lazy_tail_mask and n_slots > 0:
        pair_in_range = jnp.arange(n_slots, dtype=jnp.int32) < pair_count
        meta_isect_ids = jnp.where(
            pair_in_range, isect_ids.astype(jnp.uint32), jnp.uint32(0xFFFFFFFF)
        )
    elif lazy_tail_mask and isect_ids.dtype != jnp.uint32:
        meta_isect_ids = isect_ids.astype(jnp.uint32)
    else:
        meta_isect_ids = isect_ids
    if compact_vis is not None and n_slots > 0:
        in_range = (
            pair_in_range
            if pair_in_range is not None
            else (jnp.arange(n_slots, dtype=jnp.int32) < pair_count)
        )
        meta_flatten_ids = jnp.where(
            in_range,
            compact_vis[0][jnp.clip(flatten_ids, 0, max(n_entries - 1, 0))],
            jnp.int32(-1),
        )
    elif pair_in_range is not None:
        meta_flatten_ids = jnp.where(pair_in_range, flatten_ids, jnp.int32(-1))
    else:
        meta_flatten_ids = flatten_ids
    return meta_isect_ids, meta_flatten_ids
