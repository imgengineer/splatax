# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Lists of the Gaussians that each image tile composites."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from jax import Array

from .._src import ops
from .._src.backend import use_cute, use_pallas
from .._src.lidar import SpinningLidar
from .._src.pure_jax.isect import _build_sparse_tile_layout, _isect_tiles_sparse


class TileIntersections(struct.PyTreeNode):
    """The Gaussians that each tile composites, from front to back.

    Attributes:
        gaussian_ids: ``int32`` indices into the flattened ``(..., C, N)`` Gaussians, sorted by
            image, tile and depth, ``(n_pairs,)``. Unused entries at the end are ``-1``.
        tile_ids: ``image << b | tile`` of each entry, where ``b`` is the number of bits that the
            tiles of one image need, ``(n_pairs,)``. With ``jax_enable_x64``, the lower 32 bits
            of an ``int64`` hold a depth key.
        offsets: Index of the first entry of each tile, ``(..., C, rows, columns)``.
        counts: Number of tiles that each Gaussian touches, ``(..., C, N)``.
        num_pairs: Number of used entries, ``int32`` scalar.
        required: The ``max_intersections`` that holds all pairs, ``int32`` scalar.
        overflow: Whether pairs were dropped because there was no room, ``bool`` scalar.
        width: Image width in pixels.
        height: Image height in pixels.
        tile_size: Edge length of a tile in pixels. A LiDAR has the tiles of its ``tiling``.
    """

    gaussian_ids: Array
    tile_ids: Array
    offsets: Array
    counts: Array
    num_pairs: Array
    required: Array
    overflow: Array
    width: int = struct.field(pytree_node=False)
    height: int = struct.field(pytree_node=False)
    tile_size: int = struct.field(pytree_node=False)


class PixelSubset(struct.PyTreeNode):
    """Selected pixels of ``n_images`` images, grouped by tile.

    Attributes:
        tile_ids: Ascending ``int32`` indices ``(image * rows + row) * columns + column`` of the
            tiles with selected pixels, ``(n_tiles,)``. Unused entries at the end are ``-1``.
        pixel_masks: Bit masks of the selected pixels of each tile in raster order,
            ``(n_tiles, n_words)``.
        last_pixels: Number of selected pixels up to and including each tile, ``(n_tiles,)``.
        order: Index of each pixel, ordered by tile and raster position, in the arguments of
            :meth:`create`, ``(P,)``.
        n_images: Number of images.
        width: Image width in pixels.
        height: Image height in pixels.
        tile_size: Edge length of a tile in pixels.
    """

    tile_ids: Array
    pixel_masks: Array
    last_pixels: Array
    order: Array
    n_images: int = struct.field(pytree_node=False)
    width: int = struct.field(pytree_node=False)
    height: int = struct.field(pytree_node=False)
    tile_size: int = struct.field(pytree_node=False)

    @classmethod
    def create(
        cls,
        pixels: Array,
        image_ids: Array,
        n_images: int,
        width: int,
        height: int,
        *,
        tile_size: int = 16,
    ) -> PixelSubset:
        """Group pixels by tile.

        Under ``jax.jit``, room is reserved for as many tiles as there can be.

        Args:
            pixels: ``(row, column)`` of each pixel, ``(P, 2)``. No pixel may occur twice.
            image_ids: Index of the image of each pixel, ``(P,)``.
            n_images: Number of images.
            width: Image width in pixels.
            height: Image height in pixels.
            tile_size: Edge length of a tile in pixels.
        """
        tile_ids, _, masks, last_pixels, order = _build_sparse_tile_layout(
            pixels, image_ids, n_images, tile_size, *_grid(width, height, tile_size)
        )
        return cls(tile_ids, masks, last_pixels, order, n_images, width, height, tile_size)


class SparseTileIntersections(struct.PyTreeNode):
    """The Gaussians that each tile of a :class:`PixelSubset` composites, from front to back.

    Attributes:
        gaussian_ids: ``int32`` indices into the flattened ``(..., C, N)`` Gaussians, sorted by
            tile and depth, ``(n_pairs,)``. Unused entries at the end are ``-1``.
        offsets: Index of the first entry of each tile, followed by the number of used entries,
            ``(n_tiles + 1,)``.
        pixels: The selected pixels.
    """

    gaussian_ids: Array
    offsets: Array
    pixels: PixelSubset


def _grid(width: int, height: int, tile_size: int) -> tuple[int, int]:
    """Numbers of tile columns and rows."""
    return math.ceil(width / tile_size), math.ceil(height / tile_size)


def intersect_tiles(
    means2d: Array,
    radii: Array,
    depths: Array,
    width: int,
    height: int,
    *,
    tile_size: int = 16,
    conics: Array | None = None,
    opacities: Array | None = None,
    max_intersections: int | None = None,
    lidar: SpinningLidar | None = None,
) -> TileIntersections:
    """List the Gaussians of each tile in the order of their depths.

    A Gaussian belongs to the tiles that its bounding box touches. With ``conics`` and
    ``opacities``, tiles where its alpha stays below ``1/255`` are left out. The result has no
    gradient.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        radii: ``int32`` half extents in pixels, ``(..., C, N, 2)``. Gaussians with a zero radius
            are left out.
        depths: Depths, ``(..., C, N)``.
        width: Image width in pixels.
        height: Image height in pixels.
        tile_size: Edge length of a tile in pixels.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)``.
        opacities: Opacities, ``(..., C, N)``.
        max_intersections: Number of pairs that memory is reserved for. Pairs beyond it are
            dropped. ``None`` reserves what is needed, or under ``jax.jit`` an amount that follows
            from the numbers of Gaussians and tiles.
        lidar: LiDAR whose tiling is used instead of square tiles. ``conics`` and ``opacities``
            then have no effect.
    """
    depths = jnp.asarray(depths)
    image_shape = depths.shape[:-1]
    options: dict[str, Any] = {"max_isects": max_intersections, "_return_overflow": True}
    if lidar is None:
        cols, rows = _grid(width, height, tile_size)
        result = ops.intersect_tiles(
            means2d,
            radii,
            depths,
            tile_size,
            cols,
            rows,
            conics=conics,
            opacities=opacities,
            **options,
        )
    else:
        cols, rows = lidar.tiling.n_bins_azimuth, lidar.tiling.n_bins_elevation
        result = ops.intersect_tiles_lidar(lidar, means2d, radii, depths, **options)
    counts, tile_ids, gaussian_ids, num_pairs, required, overflow = result
    offsets = ops.encode_tile_offsets(
        tile_ids, math.prod(image_shape), cols, rows, _pair_count=num_pairs
    )
    return TileIntersections(
        gaussian_ids=gaussian_ids,
        tile_ids=tile_ids,
        offsets=offsets.reshape(*image_shape, rows, cols),
        counts=counts,
        num_pairs=num_pairs[0],
        required=required[0],
        overflow=overflow[0],
        width=width,
        height=height,
        tile_size=tile_size,
    )


def intersect_tiles_sparse(
    means2d: Array,
    radii: Array,
    depths: Array,
    pixels: PixelSubset,
    *,
    max_intersections: int | None = None,
) -> SparseTileIntersections:
    """List the Gaussians of the tiles that contain selected pixels.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        radii: ``int32`` half extents in pixels, ``(..., C, N, 2)``.
        depths: Depths, ``(..., C, N)``.
        pixels: The selected pixels.
        max_intersections: As in :func:`intersect_tiles`.
    """
    means2d, radii, depths = jnp.asarray(means2d), jnp.asarray(radii), jnp.asarray(depths)
    means2d, depths = jax.lax.stop_gradient((means2d, depths))
    cols, rows = _grid(pixels.width, pixels.height, pixels.tile_size)
    intersect: Any = _isect_tiles_sparse
    if use_pallas(depths.dtype):
        from .._src.pallas._sparse_isect import isect_tiles_sparse_pallas as intersect
    elif use_cute(depths.dtype):
        from .._src.cute.sparse import isect_tiles_sparse_cute as intersect
    offsets, gaussian_ids = intersect(
        means2d,
        radii,
        depths,
        pixels.tile_ids,
        pixels.n_images,
        pixels.tile_size,
        cols,
        rows,
        max_isects=max_intersections,
    )
    return SparseTileIntersections(gaussian_ids, offsets, pixels)
