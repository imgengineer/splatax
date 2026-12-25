# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Queries of the Gaussians that contribute to each pixel."""

from __future__ import annotations

from typing import Any

import jax.numpy as jnp
from jax import Array

from .._src.backend import use_cute, use_pallas
from .._src.pure_jax import sparse as _pure_jax
from .._src.pure_jax.rasterize import _rasterize_to_indices_in_range, accumulate as _accumulate
from .._src.pure_jax.rasterize_2dgs import (
    _rasterize_to_indices_in_range_2dgs,
    accumulate_2dgs as _accumulate_2dgs,
)
from ._tiles import SparseTileIntersections, TileIntersections, _grid


def _pixel_args(
    tiles: TileIntersections | SparseTileIntersections, *slots: int
) -> tuple[Array | int, ...]:
    """Arguments of a query after the Gaussians, for whole images or for selected pixels."""
    if isinstance(tiles, TileIntersections):
        size = (tiles.width, tiles.height, tiles.tile_size)
        return (*size, tiles.offsets, tiles.gaussian_ids, *slots)
    pixels = tiles.pixels
    return (
        pixels.tile_ids,
        tiles.offsets,
        tiles.gaussian_ids,
        pixels.pixel_masks,
        pixels.last_pixels,
        pixels.order,
        *slots,
        pixels.tile_size,
        *_grid(pixels.width, pixels.height, pixels.tile_size),
    )


def count_contributing(
    means2d: Array,
    conics: Array,
    opacities: Array,
    tiles: TileIntersections | SparseTileIntersections,
) -> tuple[Array, Array]:
    """Count the Gaussians that :func:`rasterize_3dgs` composites to each pixel.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)``.
        opacities: Opacities, ``(..., C, N)``.
        tiles: Gaussians of each tile, of whole images or of selected pixels.

    Returns:
        ``int32`` counts and accumulated alphas, ``(..., C, H, W)``, or ``(P,)`` for selected
        pixels.
    """
    means2d, conics, opacities = map(jnp.asarray, (means2d, conics, opacities))
    sparse = isinstance(tiles, SparseTileIntersections)
    query: Any
    if use_pallas(means2d.dtype) and _tile_size(tiles) <= 16:
        from .._src.pallas import _sparse_contrib_dense, _sparse_contrib_sparse

        query = (
            _sparse_contrib_sparse.rasterize_num_contributing_gaussians_sparse_pallas
            if sparse
            else _sparse_contrib_dense.rasterize_num_contributing_gaussians_pallas
        )
    elif use_cute(means2d.dtype) and _tile_size(tiles) <= 16:
        from .._src.cute import _sparse_contrib

        query = (
            _sparse_contrib.rasterize_num_contributing_gaussians_sparse_cute
            if sparse
            else _sparse_contrib.rasterize_num_contributing_gaussians_cute
        )
    else:
        query = (
            _pure_jax._rasterize_num_contributing_gaussians_sparse
            if sparse
            else _pure_jax._rasterize_num_contributing_gaussians
        )
    return query(means2d, conics, opacities, *_pixel_args(tiles))


def contributing_gaussians(
    means2d: Array,
    conics: Array,
    opacities: Array,
    tiles: TileIntersections | SparseTileIntersections,
    *,
    max_per_pixel: int | None = None,
) -> tuple[Array, Array]:
    """List the Gaussians of each pixel from front to back, with their weights in its color.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)``.
        opacities: Opacities, ``(..., C, N)``.
        tiles: Gaussians of each tile, of whole images or of selected pixels.
        max_per_pixel: Number ``K`` of entries for each pixel, which receive the first ``K``
            Gaussians. ``None`` counts them and makes room for all, which needs concrete arrays
            and does not work under ``jax.jit``.

    Returns:
        ``int32`` indices in ``[0, N)`` and weights ``alpha * transmittance``,
        ``(..., C, H, W, K)``, or ``(P, K)`` for selected pixels. Unused entries are ``-1`` and
        zero.
    """
    means2d, conics, opacities = map(jnp.asarray, (means2d, conics, opacities))
    if max_per_pixel is None:
        counts, _ = count_contributing(means2d, conics, opacities, tiles)
        max_per_pixel = int(jnp.max(counts, initial=0))
    sparse = isinstance(tiles, SparseTileIntersections)
    query: Any
    if use_pallas(means2d.dtype) and _tile_size(tiles) <= 16:
        from .._src.pallas import _sparse_contrib_dense, _sparse_contrib_sparse

        query = (
            _sparse_contrib_sparse.rasterize_contributing_gaussian_ids_sparse_pallas
            if sparse
            else _sparse_contrib_dense.rasterize_contributing_gaussian_ids_pallas
        )
    elif use_cute(means2d.dtype) and _tile_size(tiles) <= 16:
        from .._src.cute import _sparse_contrib

        query = (
            _sparse_contrib.rasterize_contributing_gaussian_ids_sparse_cute
            if sparse
            else _sparse_contrib.rasterize_contributing_gaussian_ids_cute
        )
    else:
        query = (
            _pure_jax._rasterize_contributing_gaussian_ids_sparse
            if sparse
            else _pure_jax._rasterize_contributing_gaussian_ids
        )
    return query(means2d, conics, opacities, *_pixel_args(tiles, max_per_pixel))


def top_contributing_gaussians(
    means2d: Array,
    conics: Array,
    opacities: Array,
    tiles: TileIntersections | SparseTileIntersections,
    k: int,
) -> tuple[Array, Array]:
    """List the ``k`` Gaussians with the largest weights in the color of each pixel.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)``.
        opacities: Opacities, ``(..., C, N)``.
        tiles: Gaussians of each tile, of whole images or of selected pixels.
        k: Number of Gaussians for each pixel.

    Returns:
        ``int32`` indices in ``[0, N)`` and weights ``alpha * transmittance`` from front to back,
        ``(..., C, H, W, k)``, or ``(P, k)`` for selected pixels. Unused entries are ``-1`` and
        zero.
    """
    means2d, conics, opacities = map(jnp.asarray, (means2d, conics, opacities))
    sparse = isinstance(tiles, SparseTileIntersections)
    query: Any
    if use_pallas(means2d.dtype) and _tile_size(tiles) <= 16:
        from .._src.pallas import _sparse_contrib_dense, _sparse_contrib_sparse

        query = (
            _sparse_contrib_sparse.rasterize_top_contributing_gaussian_ids_sparse_pallas
            if sparse
            else _sparse_contrib_dense.rasterize_top_contributing_gaussian_ids_pallas
        )
    elif use_cute(means2d.dtype) and _tile_size(tiles) <= 16 and k <= 32:
        from .._src.cute import _sparse_contrib

        query = (
            _sparse_contrib.rasterize_top_contributing_gaussian_ids_sparse_cute
            if sparse
            else _sparse_contrib.rasterize_top_contributing_gaussian_ids_cute
        )
    else:
        query = (
            _pure_jax._rasterize_top_contributing_gaussian_ids_sparse
            if sparse
            else _pure_jax._rasterize_top_contributing_gaussian_ids
        )
    return query(means2d, conics, opacities, *_pixel_args(tiles, k))


def _tile_size(tiles: TileIntersections | SparseTileIntersections) -> int:
    return tiles.tile_size if isinstance(tiles, TileIntersections) else tiles.pixels.tile_size


def contributions_3dgs(
    means2d: Array,
    conics: Array,
    opacities: Array,
    tiles: TileIntersections,
    transmittances: Array,
    start: int = 0,
    stop: int = 2**31 - 1,
) -> tuple[Array, Array, Array]:
    """List all contributions of Gaussians to pixels, whose number depends on the data.

    Together with :func:`composite_3dgs`, this renders with custom code for each contribution. To
    bound the memory, the entries of each tile can be taken in batches of ``tile_size**2``, with
    the transmittances that the batches before have left. Does not work under ``jax.jit``.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)``.
        opacities: Opacities, ``(..., C, N)``.
        tiles: Gaussians of each tile.
        transmittances: Transmittance of each pixel before the batch ``start``,
            ``(..., C, H, W)``. Ones at the beginning.
        start: First batch.
        stop: End of the batches.

    Returns:
        ``int32`` indices of each contribution, ``(M,)``: that of the Gaussian in the flattened
        ``(..., C, N)`` arrays, that of the pixel, ``row * width + column``, and that of the image.
    """
    return _contributions(
        (means2d, conics, opacities), tiles, transmittances, start, stop, flat=False
    )


def contributions_2dgs(
    means2d: Array,
    ray_transforms: Array,
    opacities: Array,
    tiles: TileIntersections,
    transmittances: Array,
    start: int = 0,
    stop: int = 2**31 - 1,
) -> tuple[Array, Array, Array]:
    """List all contributions of flat Gaussians to pixels, like :func:`contributions_3dgs`.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        ray_transforms: Transforms from :func:`project_2dgs`, ``(..., C, N, 3, 3)``.
        opacities: Opacities, ``(..., C, N)``.
        tiles: Gaussians of each tile.
        transmittances: Transmittance of each pixel before the batch ``start``,
            ``(..., C, H, W)``.
        start: First batch.
        stop: End of the batches.

    Returns:
        ``int32`` indices of the Gaussian, the pixel and the image of each contribution, ``(M,)``.
    """
    return _contributions(
        (means2d, ray_transforms, opacities), tiles, transmittances, start, stop, flat=True
    )


def _contributions(
    gaussians: tuple[Array, Array, Array],
    tiles: TileIntersections,
    transmittances: Array,
    start: int,
    stop: int,
    *,
    flat: bool,
) -> tuple[Array, Array, Array]:
    if start < 0:
        raise ValueError(f"start must not be negative, got {start}")
    means2d, shapes, opacities = map(jnp.asarray, gaussians)
    query: Any
    if use_pallas(means2d.dtype) and tiles.tile_size <= 16:
        from .._src.pallas import _sparse_indices as pallas

        query = (
            pallas.rasterize_to_indices_in_range_2dgs_pallas
            if flat
            else pallas.rasterize_to_indices_in_range_pallas
        )
    elif use_cute(means2d.dtype) and tiles.tile_size <= 16:
        from .._src.cute import _sparse_indices as cute

        query = (
            cute.rasterize_to_indices_in_range_2dgs_cute
            if flat
            else cute.rasterize_to_indices_in_range_cute
        )
    else:
        query = _rasterize_to_indices_in_range_2dgs if flat else _rasterize_to_indices_in_range
    return query(
        start,
        stop,
        transmittances,
        means2d,
        shapes,
        opacities,
        tiles.width,
        tiles.height,
        tiles.tile_size,
        tiles.offsets,
        tiles.gaussian_ids,
    )


def composite_3dgs(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    gaussian_ids: Array,
    pixel_ids: Array,
    image_ids: Array,
    width: int,
    height: int,
) -> tuple[Array, Array]:
    """Composite listed contributions of 2D Gaussians, in pure JAX.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)``.
        colors: Colors or features, ``(..., C, N, D)``.
        opacities: Opacities, ``(..., C, N)``.
        gaussian_ids: Indices of the Gaussians from :func:`contributions_3dgs`, ``(M,)``. Those of
            one pixel are blended in the given order.
        pixel_ids: Indices of the pixels, ``(M,)``.
        image_ids: Indices of the images, ``(M,)``.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        Colors ``(..., C, H, W, D)`` and alphas ``(..., C, H, W, 1)``.
    """
    return _accumulate(
        means2d, conics, opacities, colors, gaussian_ids, pixel_ids, image_ids, width, height
    )


def composite_2dgs(
    means2d: Array,
    ray_transforms: Array,
    colors: Array,
    opacities: Array,
    normals: Array,
    gaussian_ids: Array,
    pixel_ids: Array,
    image_ids: Array,
    width: int,
    height: int,
) -> tuple[Array, Array, Array]:
    """Composite listed contributions of flat Gaussians, in pure JAX.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        ray_transforms: Transforms from :func:`project_2dgs`, ``(..., C, N, 3, 3)``.
        colors: Colors or features, ``(..., C, N, D)``.
        opacities: Opacities, ``(..., C, N)``.
        normals: Normals, ``(..., C, N, 3)``.
        gaussian_ids: Indices of the Gaussians from :func:`contributions_2dgs`, ``(M,)``.
        pixel_ids: Indices of the pixels, ``(M,)``.
        image_ids: Indices of the images, ``(M,)``.
        width: Image width in pixels.
        height: Image height in pixels.

    Returns:
        Colors ``(..., C, H, W, D)``, alphas ``(..., C, H, W, 1)`` and normals
        ``(..., C, H, W, 3)``.
    """
    return _accumulate_2dgs(
        means2d,
        ray_transforms,
        opacities,
        colors,
        normals,
        gaussian_ids,
        pixel_ids,
        image_ids,
        width,
        height,
    )
