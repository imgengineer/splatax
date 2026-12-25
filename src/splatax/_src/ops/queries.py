# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Index-range and contributing-Gaussian query primitive dispatchers."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..backend import use_cute, use_pallas
from ..pure_jax.rasterize import _rasterize_to_indices_in_range
from ..pure_jax.rasterize_2dgs import _rasterize_to_indices_in_range_2dgs
from ..pure_jax.sparse import (
    _rasterize_contributing_gaussian_ids,
    _rasterize_contributing_gaussian_ids_sparse,
    _rasterize_num_contributing_gaussians,
    _rasterize_num_contributing_gaussians_sparse,
    _rasterize_top_contributing_gaussian_ids,
    _rasterize_top_contributing_gaussian_ids_sparse,
)


def indices_in_range_3dgs(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    """List the (Gaussian, pixel, image) triples that contribute within a range of batches.

    Supports iterative rasterization. The intersections of each tile are taken in batches of
    ``tile_size * tile_size`` entries, and batches ``range_start`` to ``range_end - 1`` are
    replayed from the given per-pixel transmittances with the compositing rules of
    :func:`rasterize_3dgs`, recording every contributing Gaussian. The output length
    depends on the data, so this function cannot be traced under ``jax.jit``. Integer
    arguments are static.

    Args:
        range_start: First batch to process (inclusive), ``>= 0``.
        range_end: End of the batch range (exclusive). It may be arbitrarily large, so a
            value such as ``2**31 - 1`` processes every batch from ``range_start`` on.
        transmittances: Transmittance of each pixel before batch ``range_start``,
            ``(..., C, image_height, image_width)``.
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)``.
        opacities: Opacities, ``(..., C, N)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        isect_offsets: Per-tile start offsets from :func:`encode_tile_offsets`,
            ``(..., C, tile_height, tile_width)``.
        flatten_ids: Sorted intersections from :func:`intersect_tiles`, ``(n_isects,)``.

    Returns:
        ``(gaussian_ids, pixel_ids, image_ids)``, three ``int32`` arrays of length ``M``.
        ``gaussian_ids`` index the flattened ``(..., C, N)`` arrays, ``pixel_ids`` are
        ``row * image_width + col`` and ``image_ids`` index the flattened image dimensions.

    Raises:
        ValueError: If ``range_start`` is negative.
    """
    if range_start < 0:
        raise ValueError(f"range_start must be >= 0, got {range_start}")
    means2d = jnp.asarray(means2d)
    if use_pallas(means2d.dtype) and tile_size <= 16:
        from ..pallas._sparse_indices import rasterize_to_indices_in_range_pallas

        return rasterize_to_indices_in_range_pallas(
            range_start,
            range_end,
            transmittances,
            means2d,
            conics,
            opacities,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
        )
    if use_cute(means2d.dtype) and tile_size <= 16:
        from ..cute._sparse_indices import rasterize_to_indices_in_range_cute

        return rasterize_to_indices_in_range_cute(
            range_start,
            range_end,
            transmittances,
            means2d,
            conics,
            opacities,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
        )
    return _rasterize_to_indices_in_range(
        range_start,
        range_end,
        transmittances,
        means2d,
        conics,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
    )


def indices_in_range_2dgs(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    ray_transforms: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    """List the (surfel, pixel, image) triples that contribute within a range of batches (2DGS).

    The 2DGS counterpart of :func:`indices_in_range_3dgs`, evaluating surfels as in
    :func:`rasterize_2dgs`. The output length depends on the data, so this function
    cannot be traced under ``jax.jit``. Integer arguments are static.

    Args:
        range_start: First batch to process (inclusive), ``>= 0``.
        range_end: End of the batch range (exclusive). It may be arbitrarily large, as in
            :func:`indices_in_range_3dgs`.
        transmittances: Transmittance of each pixel before batch ``range_start``,
            ``(..., C, image_height, image_width)``.
        means2d: Projected centers in pixels, ``(..., C, N, 2)``.
        ray_transforms: Ray-to-splat transforms from :func:`project_2dgs`,
            ``(..., C, N, 3, 3)``.
        opacities: Opacities, ``(..., C, N)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        isect_offsets: Per-tile start offsets from :func:`encode_tile_offsets`,
            ``(..., C, tile_height, tile_width)``.
        flatten_ids: Sorted intersections from :func:`intersect_tiles`, ``(n_isects,)``.

    Returns:
        ``(gaussian_ids, pixel_ids, image_ids)`` as described in
        :func:`indices_in_range_3dgs`.

    Raises:
        ValueError: If ``range_start`` is negative.
    """
    if range_start < 0:
        raise ValueError(f"range_start must be >= 0, got {range_start}")
    means2d = jnp.asarray(means2d)
    if use_pallas(means2d.dtype) and tile_size <= 16:
        from ..pallas._sparse_indices import rasterize_to_indices_in_range_2dgs_pallas

        return rasterize_to_indices_in_range_2dgs_pallas(
            range_start,
            range_end,
            transmittances,
            means2d,
            ray_transforms,
            opacities,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
        )
    if use_cute(means2d.dtype) and tile_size <= 16:
        from ..cute._sparse_indices import rasterize_to_indices_in_range_2dgs_cute

        return rasterize_to_indices_in_range_2dgs_cute(
            range_start,
            range_end,
            transmittances,
            means2d,
            ray_transforms,
            opacities,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
        )
    return _rasterize_to_indices_in_range_2dgs(
        range_start,
        range_end,
        transmittances,
        means2d,
        ray_transforms,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
    )


def count_contributing_gaussians(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Count the Gaussians that contribute to each pixel and accumulate their alpha.

    A Gaussian contributes to a pixel when it is composited under the rules of
    :func:`rasterize_3dgs`. Integer and boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        tile_offsets: Per-tile start offsets from :func:`encode_tile_offsets`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections from :func:`intersect_tiles`, ``(n_isects,)``.
        packed: Accepted for API compatibility; it has no effect.

    Returns:
        ``(num_contributing_gaussians, alphas)``, the ``int32`` count and the ``float32``
        accumulated alpha of each pixel, both of shape ``(..., C, image_height, image_width)``.
    """
    means2d = jnp.asarray(means2d)
    if use_pallas(means2d.dtype) and tile_size <= 16:
        from ..pallas._sparse_contrib_dense import rasterize_num_contributing_gaussians_pallas

        return rasterize_num_contributing_gaussians_pallas(
            means2d,
            conics,
            opacities,
            image_width,
            image_height,
            tile_size,
            tile_offsets,
            flatten_ids,
            packed=packed,
        )
    if use_cute(means2d.dtype) and tile_size <= 16:
        from ..cute._sparse_contrib import rasterize_num_contributing_gaussians_cute

        return rasterize_num_contributing_gaussians_cute(
            means2d,
            conics,
            opacities,
            image_width,
            image_height,
            tile_size,
            tile_offsets,
            flatten_ids,
            packed=packed,
        )
    return _rasterize_num_contributing_gaussians(
        means2d,
        conics,
        opacities,
        image_width,
        image_height,
        tile_size,
        tile_offsets,
        flatten_ids,
        packed=packed,
    )


def count_contributing_gaussians_sparse(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Count the contributing Gaussians and accumulate their alpha at a sparse set of pixels.

    The sparse counterpart of :func:`count_contributing_gaussians`, using the layout of
    :func:`sparse_tile_layout` and the intersections of :func:`intersect_tiles_sparse`. The
    outputs follow the order of the ``pixels`` given to :func:`sparse_tile_layout`.
    Integer and boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        active_tiles: Active tile ids from :func:`sparse_tile_layout`, ``(AT,)``.
        tile_offsets: Per-active-tile offsets from :func:`intersect_tiles_sparse`, ``(AT + 1,)``.
        flatten_ids: Intersections from :func:`intersect_tiles_sparse`, ``(n_isects,)``.
        tile_pixel_mask: Requested-pixel bitmask of each active tile, ``(AT, words)``.
        tile_pixel_cumsum: Inclusive prefix sum of the requested pixels per active tile,
            ``(AT,)``.
        pixel_map: Pixel permutation from :func:`sparse_tile_layout`, ``(P,)``.
        image_width: Accepted for API compatibility; not read.
        image_height: Accepted for API compatibility; not read.
        tile_size: Tile edge length in pixels.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.
        packed: Accepted for API compatibility; it has no effect.

    Returns:
        ``(num_contributing_gaussians, alphas)``, the ``int32`` count and the ``float32``
        accumulated alpha of each pixel, both of shape ``(P,)``.
    """
    means2d = jnp.asarray(means2d)
    if use_pallas(means2d.dtype) and tile_size <= 16:
        from ..pallas._sparse_contrib_sparse import (
            rasterize_num_contributing_gaussians_sparse_pallas,
        )

        return rasterize_num_contributing_gaussians_sparse_pallas(
            means2d,
            conics,
            opacities,
            active_tiles,
            tile_offsets,
            flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            packed=packed,
        )
    if use_cute(means2d.dtype) and tile_size <= 16:
        from ..cute._sparse_contrib import rasterize_num_contributing_gaussians_sparse_cute

        return rasterize_num_contributing_gaussians_sparse_cute(
            means2d,
            conics,
            opacities,
            active_tiles,
            tile_offsets,
            flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            packed=packed,
        )
    return _rasterize_num_contributing_gaussians_sparse(
        means2d,
        conics,
        opacities,
        active_tiles,
        tile_offsets,
        flatten_ids,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        image_width,
        image_height,
        tile_size,
        tile_width,
        tile_height,
        packed=packed,
    )


def contributing_gaussian_ids(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_contributing_gaussians: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    """List the contributing Gaussians of each pixel with their blending weights.

    Contributions are found as in :func:`count_contributing_gaussians` and stored front
    to back. The number ``K`` of slots per pixel is the maximum of
    ``num_contributing_gaussians`` in eager mode; under ``jax.jit``, it is the smaller of
    ``N`` (``nnz`` when packed) and ``n_isects``. Unused slots hold the id ``-1`` and the
    weight ``0``. Integer and boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        tile_offsets: Per-tile start offsets from :func:`encode_tile_offsets`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections from :func:`intersect_tiles`, ``(n_isects,)``.
        num_contributing_gaussians: Per-pixel counts from
            :func:`count_contributing_gaussians`; only used to choose ``K``.
        packed: When ``False``, the ids are Gaussian indices in ``[0, N)``; when ``True``,
            they index the packed entries.

    Returns:
        ``(ids, weights)``, the ``int32`` Gaussian ids and their ``float32`` blending weights
        ``alpha * T``, both of shape ``(..., C, image_height, image_width, K)``.
    """
    means2d = jnp.asarray(means2d)
    if use_pallas(means2d.dtype) and tile_size <= 16:
        from ..pallas._sparse_contrib_dense import rasterize_contributing_gaussian_ids_pallas

        return rasterize_contributing_gaussian_ids_pallas(
            means2d,
            conics,
            opacities,
            image_width,
            image_height,
            tile_size,
            tile_offsets,
            flatten_ids,
            num_contributing_gaussians,
            packed=packed,
        )
    if use_cute(means2d.dtype) and tile_size <= 16:
        from ..cute._sparse_contrib import rasterize_contributing_gaussian_ids_cute

        return rasterize_contributing_gaussian_ids_cute(
            means2d,
            conics,
            opacities,
            image_width,
            image_height,
            tile_size,
            tile_offsets,
            flatten_ids,
            num_contributing_gaussians,
            packed=packed,
        )
    return _rasterize_contributing_gaussian_ids(
        means2d,
        conics,
        opacities,
        image_width,
        image_height,
        tile_size,
        tile_offsets,
        flatten_ids,
        num_contributing_gaussians,
        packed=packed,
    )


def contributing_gaussian_ids_sparse(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_contributing_gaussians: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """List the contributing Gaussians and their blending weights at a sparse set of pixels.

    The sparse counterpart of :func:`contributing_gaussian_ids`, using the layout of
    :func:`sparse_tile_layout` and the intersections of :func:`intersect_tiles_sparse`. The
    rows follow the order of the ``pixels`` given to :func:`sparse_tile_layout`, and
    ``K`` is chosen as in :func:`contributing_gaussian_ids`. Integer and boolean
    arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        active_tiles: Active tile ids from :func:`sparse_tile_layout`, ``(AT,)``.
        tile_offsets: Per-active-tile offsets from :func:`intersect_tiles_sparse`, ``(AT + 1,)``.
        flatten_ids: Intersections from :func:`intersect_tiles_sparse`, ``(n_isects,)``.
        tile_pixel_mask: Requested-pixel bitmask of each active tile, ``(AT, words)``.
        tile_pixel_cumsum: Inclusive prefix sum of the requested pixels per active tile,
            ``(AT,)``.
        pixel_map: Pixel permutation from :func:`sparse_tile_layout`, ``(P,)``.
        num_contributing_gaussians: Per-pixel counts from
            :func:`count_contributing_gaussians_sparse`; only used to choose ``K``.
        image_width: Accepted for API compatibility; not read.
        image_height: Accepted for API compatibility; not read.
        tile_size: Tile edge length in pixels.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.
        packed: When ``False``, the ids are Gaussian indices in ``[0, N)``; when ``True``,
            they index the packed entries.

    Returns:
        ``(ids, weights)``, the ``int32`` Gaussian ids and their ``float32`` blending weights
        ``alpha * T``, both of shape ``(P, K)``.
    """
    means2d = jnp.asarray(means2d)
    if use_pallas(means2d.dtype) and tile_size <= 16:
        from ..pallas._sparse_contrib_sparse import (
            rasterize_contributing_gaussian_ids_sparse_pallas,
        )

        return rasterize_contributing_gaussian_ids_sparse_pallas(
            means2d,
            conics,
            opacities,
            active_tiles,
            tile_offsets,
            flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            num_contributing_gaussians,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            packed=packed,
        )
    if use_cute(means2d.dtype) and tile_size <= 16:
        from ..cute._sparse_contrib import rasterize_contributing_gaussian_ids_sparse_cute

        return rasterize_contributing_gaussian_ids_sparse_cute(
            means2d,
            conics,
            opacities,
            active_tiles,
            tile_offsets,
            flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            num_contributing_gaussians,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            packed=packed,
        )
    return _rasterize_contributing_gaussian_ids_sparse(
        means2d,
        conics,
        opacities,
        active_tiles,
        tile_offsets,
        flatten_ids,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        num_contributing_gaussians,
        image_width,
        image_height,
        tile_size,
        tile_width,
        tile_height,
        packed=packed,
    )


def top_contributing_gaussian_ids(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_depth_samples: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """List the ``num_depth_samples`` contributing Gaussians with the largest weights per pixel.

    Among the Gaussians that contribute to each pixel (see
    :func:`count_contributing_gaussians`), keeps the ``num_depth_samples`` with the
    largest blending weights ``alpha * T`` and returns them in front-to-back order. Unused
    slots hold the id ``-1`` and the weight ``0``. Integer and boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        tile_offsets: Per-tile start offsets from :func:`encode_tile_offsets`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections from :func:`intersect_tiles`, ``(n_isects,)``.
        num_depth_samples: Number ``S`` of Gaussians kept per pixel.
        packed: When ``False``, the ids are Gaussian indices in ``[0, N)``; when ``True``,
            they index the packed entries.

    Returns:
        ``(ids, weights)``, the ``int32`` Gaussian ids and their ``float32`` blending weights,
        both of shape ``(..., C, image_height, image_width, S)``.
    """
    means2d = jnp.asarray(means2d)
    if use_pallas(means2d.dtype) and tile_size <= 16:
        from ..pallas._sparse_contrib_dense import rasterize_top_contributing_gaussian_ids_pallas

        return rasterize_top_contributing_gaussian_ids_pallas(
            means2d,
            conics,
            opacities,
            image_width,
            image_height,
            tile_size,
            tile_offsets,
            flatten_ids,
            num_depth_samples,
            packed=packed,
        )
    if use_cute(means2d.dtype) and tile_size <= 16 and num_depth_samples <= 32:
        from ..cute._sparse_contrib import rasterize_top_contributing_gaussian_ids_cute

        return rasterize_top_contributing_gaussian_ids_cute(
            means2d,
            conics,
            opacities,
            image_width,
            image_height,
            tile_size,
            tile_offsets,
            flatten_ids,
            num_depth_samples,
            packed=packed,
        )
    return _rasterize_top_contributing_gaussian_ids(
        means2d,
        conics,
        opacities,
        image_width,
        image_height,
        tile_size,
        tile_offsets,
        flatten_ids,
        num_depth_samples,
        packed=packed,
    )


def top_contributing_gaussian_ids_sparse(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_depth_samples: int,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """List the contributing Gaussians with the largest weights at a sparse set of pixels.

    The sparse counterpart of :func:`top_contributing_gaussian_ids`, using the
    layout of :func:`sparse_tile_layout` and the intersections of
    :func:`intersect_tiles_sparse`. The rows follow the order of the ``pixels`` given to
    :func:`sparse_tile_layout`. Integer and boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        active_tiles: Active tile ids from :func:`sparse_tile_layout`, ``(AT,)``.
        tile_offsets: Per-active-tile offsets from :func:`intersect_tiles_sparse`, ``(AT + 1,)``.
        flatten_ids: Intersections from :func:`intersect_tiles_sparse`, ``(n_isects,)``.
        tile_pixel_mask: Requested-pixel bitmask of each active tile, ``(AT, words)``.
        tile_pixel_cumsum: Inclusive prefix sum of the requested pixels per active tile,
            ``(AT,)``.
        pixel_map: Pixel permutation from :func:`sparse_tile_layout`, ``(P,)``.
        num_depth_samples: Number ``S`` of Gaussians kept per pixel.
        image_width: Accepted for API compatibility; not read.
        image_height: Accepted for API compatibility; not read.
        tile_size: Tile edge length in pixels.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.
        packed: When ``False``, the ids are Gaussian indices in ``[0, N)``; when ``True``,
            they index the packed entries.

    Returns:
        ``(ids, weights)``, the ``int32`` Gaussian ids and their ``float32`` blending weights,
        both of shape ``(P, S)``.
    """
    means2d = jnp.asarray(means2d)
    if use_pallas(means2d.dtype) and tile_size <= 16:
        from ..pallas._sparse_contrib_sparse import (
            rasterize_top_contributing_gaussian_ids_sparse_pallas,
        )

        return rasterize_top_contributing_gaussian_ids_sparse_pallas(
            means2d,
            conics,
            opacities,
            active_tiles,
            tile_offsets,
            flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            num_depth_samples,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            packed=packed,
        )
    if use_cute(means2d.dtype) and tile_size <= 16 and num_depth_samples <= 32:
        from ..cute._sparse_contrib import rasterize_top_contributing_gaussian_ids_sparse_cute

        return rasterize_top_contributing_gaussian_ids_sparse_cute(
            means2d,
            conics,
            opacities,
            active_tiles,
            tile_offsets,
            flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            num_depth_samples,
            image_width,
            image_height,
            tile_size,
            tile_width,
            tile_height,
            packed=packed,
        )
    return _rasterize_top_contributing_gaussian_ids_sparse(
        means2d,
        conics,
        opacities,
        active_tiles,
        tile_offsets,
        flatten_ids,
        tile_pixel_mask,
        tile_pixel_cumsum,
        pixel_map,
        num_depth_samples,
        image_width,
        image_height,
        tile_size,
        tile_width,
        tile_height,
        packed=packed,
    )
