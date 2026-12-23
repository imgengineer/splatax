# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tile intersection, sparse layout, and offset-encoding primitive dispatchers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from .._backend_utils import _check_isects, _isect_end_offsets
from .._impl import (
    _build_sparse_tile_layout,
    _isect_offset_encode,
    _isect_tiles,
    _isect_tiles_lidar,
    _isect_tiles_sparse,
)
from .._lidar import RowOffsetStructuredSpinningLidarModelParametersExt
from ._backend import _use_cute, _use_pallas


def isect_tiles(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    sort: bool = True,
    segmented: bool = False,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    conics: Array | None = None,
    opacities: Array | None = None,
    *,
    max_isects: int | None = None,
    _skip_tail: bool = False,
    _return_pair_count: bool = False,
    _return_overflow: bool = False,
    _coalesced_emit: bool | None = None,
    _return_det_perm: bool = False,
    _return_compact_vis: bool = False,
    _ell_means2d: Array | None = None,
    _lp_filter_inv_sq: float | None = None,
    _precomputed_counts: tuple[Array, bool] | None = None,
    _packed_aos: Array | None = None,
):
    """Find the tiles overlapped by each projected Gaussian and sort the intersections.

    Every Gaussian with nonzero radii is paired with the tiles covered by its bounding box; when
    ``conics`` and ``opacities`` are both given, a pair is kept only if the Gaussian's alpha
    reaches ``1/255`` inside the tile. The sorted pairs feed :func:`isect_offset_encode` and the
    rasterizers. Non-array arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` when
            ``packed=True``.
        radii: ``int32`` radii in pixels, ``(..., C, N, 2)`` or ``(nnz, 2)``; Gaussians with a
            zero radius are skipped.
        depths: Depths that order the intersections within a tile, ``(..., C, N)`` or
            ``(nnz,)``.
        tile_size: Tile edge length in pixels.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.
        sort: When ``True``, sort the intersections by image, tile and depth; when ``False``,
            they are returned unsorted.
        segmented: Accepted for API compatibility; it has no effect.
        packed: When ``True``, the inputs use the packed layout of
            :func:`fully_fused_projection`.
        n_images: Number of images; required when ``packed=True`` and ignored otherwise.
        image_ids: Image index of each packed entry, ``(nnz,)``, for example
            ``batch_ids * C + camera_ids``; required when ``packed=True``.
        gaussian_ids: Gaussian index of each packed entry, ``(nnz,)``; required by the pure
            JAX backend when ``packed=True``, although the outputs do not depend on it.
        conics: Optional conics, ``(..., C, N, 3)`` or ``(nnz, 3)``; together with
            ``opacities``, enables the per-tile alpha test.
        opacities: Optional opacities, ``(..., C, N)`` or ``(nnz,)``; together with
            ``conics``, enables the per-tile alpha test.
        max_isects: Capacity of ``isect_ids`` and ``flatten_ids``. When given, both have
            exactly this length, intersections beyond it are dropped and unused slots are
            padding. When ``None``, the length is exact in eager mode, and under ``jax.jit`` a
            backend-specific capacity derived from the numbers of Gaussians and tiles is used.
        _skip_tail: Internal. When ``True``, the Pallas and CuTe backends may leave the padding
            unfilled, so readers must stop at the pair count; the pure JAX backend ignores it.
        _return_pair_count: Internal. When ``True``, append the number of stored intersections
            as a ``(1,)`` ``int32`` array.
        _return_overflow: Internal. When ``True``, append ``pair_count``, ``required`` and
            ``overflow``, each of shape ``(1,)``: the number of stored intersections, the
            ``max_isects`` that holds every intersection on the active backend, and whether
            intersections were dropped. It takes precedence over ``_return_pair_count``.
        _coalesced_emit: Internal tuning switch of the Pallas and CuTe kernels; ``None``
            selects the default, and the pure JAX backend ignores it.
        _return_det_perm: Internal. When ``True``, append the row layout that
            ``rasterize_to_pixels(..., deterministic=True)`` accepts as ``_det_perm``, or
            ``None`` when the active backend does not provide one.
        _return_compact_vis: Internal. When ``True`` on eligible Pallas depth-first calls, emit
            ascending compact visible indices in ``flatten_ids`` and append
            ``(vis_ids, vis_count)``, or ``None`` when compaction is inactive.
        _ell_means2d: Internal. Optional shifted ellipse center array matching ``means2d`` shape
            for Pallas AccuTile bounds clipped to the ``(means2d, radii)`` projection AABB.

    Returns:
        The tuple ``(tiles_per_gauss, isect_ids, flatten_ids)``, extended as requested by the
        internal options.

        - ``tiles_per_gauss``: ``int32`` number of tiles intersected by each Gaussian, with
          the shape of ``depths``.
        - ``isect_ids``: Intersection keys, ``(n_isects,)``. With ``jax_enable_x64``, they are
          ``int64`` with ``image_id << tile_bits | tile_id`` in the upper 32 bits and a depth
          key in the lower 32 bits; otherwise they are ``uint32`` and hold only
          ``image_id << tile_bits | tile_id``. Here ``tile_id = ty * tile_width + tx`` and
          ``tile_bits`` is the number of bits needed for ``tile_width * tile_height`` tiles.
        - ``flatten_ids``: ``int32`` index of the Gaussian of each intersection into the
          flattened ``(..., C, N)`` arrays, or into the packed entries, ``(n_isects,)``;
          padding slots hold ``-1``.
    """
    # ``_return_overflow=True`` returns ``(tiles_per_gauss, isect_ids, flatten_ids, pair_count,
    # required, overflow)``: ``required`` is the ``max_isects`` that holds every intersection of
    # this input on the active backend (``MAX_ISECTS + 1`` if that is too large), ``overflow``
    # whether the arena in use was smaller.
    # ``_return_det_perm=True`` appends the ``DetPerm`` row layout for
    # ``rasterize_to_pixels(deterministic=True)``, or ``None`` when the backend has none.
    _check_isects(max_isects or 0)
    means2d = jnp.asarray(means2d)
    radii = jnp.asarray(radii)
    depths = jnp.asarray(depths)
    # The outputs are integers, and the GPU kernels have no differentiation rule.
    means2d, depths, conics, opacities, _ell_means2d = jax.lax.stop_gradient(
        (means2d, depths, conics, opacities, _ell_means2d)
    )
    if _use_pallas(depths.dtype):
        from ..pallas.isect import isect_tiles_pallas

        res = isect_tiles_pallas(
            means2d,
            radii,
            depths,
            tile_size,
            tile_width,
            tile_height,
            sort=sort,
            packed=packed,
            n_images=n_images,
            image_ids=image_ids,
            conics=conics,
            opacities=opacities,
            max_isects=max_isects,
            skip_tail=_skip_tail,
            return_pair_count=_return_pair_count,
            return_required=_return_overflow,
            coalesced_emit=_coalesced_emit,
            return_det_perm=_return_det_perm,
            return_compact_vis=_return_compact_vis,
            ell_means2d=_ell_means2d,
            lp_filter_inv_sq=_lp_filter_inv_sq,
            precomputed_counts=_precomputed_counts,
            packed_aos=_packed_aos,
        )
        comp = None
        if _return_compact_vis:
            *res, comp = res
        if _return_det_perm:
            *res, perm = res
        out = (*res, res[4] > res[3]) if _return_overflow else tuple(res)
        if _return_det_perm:
            out = (*out, perm)
        return (*out, comp) if _return_compact_vis else out
    if _use_cute(depths.dtype):
        from ..kernels.isect import isect_tiles_cute

        res = isect_tiles_cute(
            means2d,
            radii,
            depths,
            tile_size,
            tile_width,
            tile_height,
            sort=sort,
            packed=packed,
            n_images=n_images,
            image_ids=image_ids,
            conics=conics,
            opacities=opacities,
            max_isects=max_isects,
            skip_tail=_skip_tail,
            return_pair_count=_return_pair_count,
            return_required=_return_overflow,
            coalesced_emit=_coalesced_emit,
            return_compact_vis=_return_compact_vis,
            ell_means2d=_ell_means2d,
            lp_filter_inv_sq=_lp_filter_inv_sq,
            precomputed_counts=_precomputed_counts,
            packed_aos=_packed_aos,
        )
        comp = None
        if _return_compact_vis:
            *res, comp = res
        out = (*res, res[4] > res[3]) if _return_overflow else tuple(res)
        if _return_det_perm:
            out = (*out, None)
        return (*out, comp) if _return_compact_vis else out
    res = _isect_tiles(
        means2d,
        radii,
        depths,
        tile_size,
        tile_width,
        tile_height,
        sort=sort,
        segmented=segmented,
        packed=packed,
        n_images=n_images,
        image_ids=image_ids,
        gaussian_ids=gaussian_ids,
        conics=conics,
        opacities=opacities,
        max_isects=max_isects,
        return_required=_return_overflow,
    )
    if _return_overflow:
        pair_count = jnp.sum(res[2] >= 0, dtype=jnp.int32).reshape(1)
        out = (*res[:3], pair_count, res[3].reshape(1), res[4].reshape(1))
    elif _return_pair_count:
        pair_count = jnp.sum(res[2] >= 0, dtype=jnp.int32).reshape(1)
        out = (*res, pair_count)
    else:
        out = res
    if _return_det_perm:
        out = (*out, None)
    return (*out, None) if _return_compact_vis else out


def isect_tiles_lidar(
    lidar: RowOffsetStructuredSpinningLidarModelParametersExt,
    means2d: Array,
    radii: Array,
    depths: Array,
    sort: bool = True,
    segmented: bool = False,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    *,
    max_isects: int | None = None,
    _skip_tail: bool = False,
    _return_pair_count: bool = False,
    _return_overflow: bool = False,
):
    """Find the angular LiDAR tiles overlapped by each projected Gaussian.

    The spinning-LiDAR counterpart of :func:`isect_tiles`: the tiles are the elevation and
    azimuth bins of ``lidar.tiling``, azimuth wrap-around is handled, and footprints that
    contain no LiDAR rays are skipped. Tile ``ty * n_bins_azimuth + tx`` covers elevation bin
    ``ty`` and azimuth bin ``tx``, so :func:`isect_offset_encode` takes
    ``tile_width=lidar.tiling.n_bins_azimuth`` and
    ``tile_height=lidar.tiling.n_bins_elevation``. Outputs, padding and the internal options
    follow :func:`isect_tiles`. Non-array arguments are static.

    Args:
        lidar: Spinning LiDAR model; its ``tiling`` defines the tile grid.
        means2d: Projected (azimuth, elevation) angles in radians multiplied by ``1024``,
            ``(..., C, N, 2)`` or ``(nnz, 2)``, as returned by
            :func:`fully_fused_projection_with_ut` with ``camera_model="lidar"``.
        radii: ``int32`` angular radii in the same units, ``(..., C, N, 2)`` or ``(nnz, 2)``.
        depths: Depths that order the intersections within a tile, ``(..., C, N)`` or
            ``(nnz,)``.
        sort: When ``True``, sort the intersections by image, tile and depth.
        segmented: Accepted for API compatibility; it has no effect.
        packed: When ``True``, the inputs use the packed layout of
            :func:`fully_fused_projection`.
        n_images: Number of images; required when ``packed=True`` and ignored otherwise.
        image_ids: Image index of each packed entry, ``(nnz,)``; required when ``packed=True``.
        gaussian_ids: Gaussian index of each packed entry, ``(nnz,)``; required by the pure
            JAX backend when ``packed=True``, although the outputs do not depend on it.
        max_isects: Capacity of the intersection arrays, as in :func:`isect_tiles`.
        _skip_tail: Internal; see :func:`isect_tiles`.
        _return_pair_count: Internal; see :func:`isect_tiles`.
        _return_overflow: Internal; see :func:`isect_tiles`.

    Returns:
        ``(tiles_per_gauss, isect_ids, flatten_ids)`` as described in :func:`isect_tiles`,
        extended as requested by the internal options.
    """
    _check_isects(max_isects or 0)
    depths = jnp.asarray(depths)
    means2d, depths = jax.lax.stop_gradient((means2d, depths))
    if _use_pallas(depths.dtype):
        from ..pallas.lidar import isect_tiles_lidar_pallas

        res = isect_tiles_lidar_pallas(
            lidar,
            means2d,
            radii,
            depths,
            sort=sort,
            packed=packed,
            n_images=n_images,
            image_ids=image_ids,
            max_isects=max_isects,
            skip_tail=_skip_tail,
            return_pair_count=_return_pair_count,
            return_required=_return_overflow,
        )
        return (*res, res[4] > res[3]) if _return_overflow else res
    if _use_cute(depths.dtype):
        from ..kernels.lidar import isect_tiles_lidar_cute

        res = isect_tiles_lidar_cute(
            lidar,
            means2d,
            radii,
            depths,
            sort=sort,
            packed=packed,
            n_images=n_images,
            image_ids=image_ids,
            max_isects=max_isects,
            skip_tail=_skip_tail,
            return_pair_count=_return_pair_count,
            return_required=_return_overflow,
        )
        return (*res, res[4] > res[3]) if _return_overflow else res
    res = _isect_tiles_lidar(
        lidar,
        means2d,
        radii,
        depths,
        sort=sort,
        segmented=segmented,
        packed=packed,
        n_images=n_images,
        image_ids=image_ids,
        gaussian_ids=gaussian_ids,
        max_isects=max_isects,
    )
    if _return_overflow:
        pair_count = jnp.sum(res[2] >= 0, dtype=jnp.int32).reshape(1)
        # tiles_per_gauss is exact (never truncated) here, so its sum is the required arena.
        num_tiles = lidar.tiling.n_bins_elevation * lidar.tiling.n_bins_azimuth
        required = jnp.max(
            _isect_end_offsets(res[0].reshape(-1), num_tiles), initial=0, keepdims=True
        )
        return (*res, pair_count, required, required > pair_count)
    if _return_pair_count:
        pair_count = jnp.sum(res[2] >= 0, dtype=jnp.int32).reshape(1)
        return (*res, pair_count)
    return res


def isect_offset_encode(
    isect_ids: Array,
    n_images: int,
    tile_width: int,
    tile_height: int,
    *,
    _pair_count: Array | None = None,
) -> Array:
    """Encode sorted intersection keys as the start offset of every tile.

    The offset of a tile is the index of its first intersection in the sorted ``isect_ids`` and
    ``flatten_ids``; its intersections end where those of the next tile begin, and those of the
    last tile at the end of the valid entries. Integer arguments are static.

    Args:
        isect_ids: Sorted intersection keys from :func:`isect_tiles` or
            :func:`isect_tiles_lidar`, ``(n_isects,)``.
        n_images: Number of images, that is, the product of the image batch dimensions
            ``(..., C)``.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.
        _pair_count: Internal. Optional ``(1,)`` number of valid keys at the front of a padded
            ``isect_ids``, as returned by ``isect_tiles(..., _return_pair_count=True)``; the
            Pallas and CuTe backends search only that prefix, and the pure JAX backend ignores
            it.

    Returns:
        Offsets of shape ``(n_images, tile_height, tile_width)``, ``int64`` when
        ``jax_enable_x64`` is enabled and ``int32`` otherwise.
    """
    isect_ids = jnp.asarray(isect_ids)
    if _use_pallas(jnp.float32):
        from ..pallas.isect import isect_offset_encode_pallas

        return isect_offset_encode_pallas(
            isect_ids, n_images, tile_width, tile_height, pair_count=_pair_count
        )
    if _use_cute(jnp.float32):
        from ..kernels.isect import isect_offset_encode_cute

        return isect_offset_encode_cute(
            isect_ids, n_images, tile_width, tile_height, pair_count=_pair_count
        )
    return _isect_offset_encode(isect_ids, n_images, tile_width, tile_height)


def build_sparse_tile_layout(
    pixels: Array,
    image_ids: Array,
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Build the active-tile layout for rendering a sparse set of pixels.

    Groups the requested pixels by tile and records, for each tile that contains at least one
    of them, a bitmask of the requested pixels. The outputs drive :func:`isect_tiles_sparse`
    and the sparse rasterization functions. The layout is computed in pure JAX on every
    backend, and the integer arguments are static.

    Args:
        pixels: Integer pixel coordinates ``(row, col)``, ``(P, 2)``; a pixel of an image must
            not appear twice.
        image_ids: Image index of each pixel, ``(P,)``.
        n_images: Number of images.
        tile_size: Tile edge length in pixels.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.

    Returns:
        Five arrays, in this order.

        - ``active_tiles``: ``int32`` ids ``(image * tile_height + ty) * tile_width + tx`` of
          the tiles that contain requested pixels, in ascending order, ``(AT,)``. Under
          ``jax.jit``, ``AT`` is ``min(P, n_images * tile_height * tile_width)`` and unused
          entries are ``-1``.
        - ``active_tile_mask``: Boolean tile mask, ``(n_images, tile_height, tile_width)``.
        - ``tile_pixel_mask``: Bitmask of the requested pixels of each active tile in raster
          order, least significant bit first, ``(AT, words)``. The words are ``uint64`` when
          ``jax_enable_x64`` is enabled and ``uint32`` otherwise, and ``words`` is the number
          of them needed for ``tile_size * tile_size`` bits.
        - ``tile_pixel_cumsum``: ``int32`` inclusive prefix sum of the number of requested
          pixels per active tile, ``(AT,)``; a single zero when ``P`` is zero.
        - ``pixel_map``: ``int32`` permutation of the pixels, ``(P,)``; entry ``k`` is the
          index in ``pixels`` of the ``k``-th pixel ordered by tile and by raster position
          within the tile.
    """
    return _build_sparse_tile_layout(
        pixels, image_ids, n_images, tile_size, tile_width, tile_height
    )


def isect_tiles_sparse(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_mask: Array,
    active_tiles: Array,
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    image_ids: Array | None = None,
    *,
    max_isects: int | None = None,
) -> tuple[Array, Array]:
    """Find tile intersections restricted to the active tiles of a sparse layout.

    The sparse counterpart of :func:`isect_tiles` followed by :func:`isect_offset_encode`: only
    intersections with the tiles in ``active_tiles`` are kept, grouped by active tile and
    sorted by depth within each tile. Integer arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., N, 2)`` with leading dimensions that
            flatten to ``n_images`` images, or ``(nnz, 2)`` when ``image_ids`` is given.
        radii: ``int32`` radii in pixels, ``(..., N, 2)`` or ``(nnz, 2)``.
        depths: Depths, ``(..., N)`` or ``(nnz,)``.
        tile_mask: Boolean tile mask, ``(n_images, tile_height, tile_width)``; accepted for API
            compatibility and not read, since ``active_tiles`` defines the active tiles.
        active_tiles: Ascending ids of the active tiles from
            :func:`build_sparse_tile_layout`, ``(AT,)``; negative entries receive no
            intersections.
        n_images: Number of images.
        tile_size: Tile edge length in pixels.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.
        image_ids: Image index of each packed entry, ``(nnz,)``; when given, the inputs use
            the packed layout.
        max_isects: Capacity of ``flatten_ids``. When given, it has exactly this length,
            intersections beyond it are dropped and unused slots hold ``-1``. When ``None``,
            the length is exact in eager mode and backend-specific under ``jax.jit``.

    Returns:
        ``(tile_offsets, flatten_ids)``. ``tile_offsets`` of shape ``(AT + 1,)`` holds the
        start of the intersections of each active tile in ``flatten_ids``, followed by their
        total number. ``flatten_ids`` of shape ``(n_isects,)`` holds the ``int32`` index of the
        Gaussian of each intersection into the flattened inputs.
    """
    means2d = jnp.asarray(means2d)
    radii = jnp.asarray(radii)
    depths = jnp.asarray(depths)
    means2d, depths = jax.lax.stop_gradient((means2d, depths))
    if _use_pallas(depths.dtype):
        from ..pallas.sparse import isect_tiles_sparse_pallas

        return isect_tiles_sparse_pallas(
            means2d,
            radii,
            depths,
            tile_mask,
            active_tiles,
            n_images,
            tile_size,
            tile_width,
            tile_height,
            image_ids=image_ids,
            max_isects=max_isects,
        )
    if _use_cute(depths.dtype):
        from ..kernels.sparse import isect_tiles_sparse_cute

        return isect_tiles_sparse_cute(
            means2d,
            radii,
            depths,
            tile_mask,
            active_tiles,
            n_images,
            tile_size,
            tile_width,
            tile_height,
            image_ids=image_ids,
            max_isects=max_isects,
        )
    return _isect_tiles_sparse(
        means2d,
        radii,
        depths,
        tile_mask,
        active_tiles,
        n_images,
        tile_size,
        tile_width,
        tile_height,
        image_ids=image_ids,
        max_isects=max_isects,
    )
