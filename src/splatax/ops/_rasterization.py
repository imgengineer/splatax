# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Rasterizers: composite the Gaussians of each tile to pixels."""

from __future__ import annotations

from typing import Any, NamedTuple

import jax.numpy as jnp
from jax import Array

from .._src import ops
from .._src.backend import use_cute, use_pallas
from .._src.cameras import Cameras
from .._src.pure_jax.sparse import _rasterize_to_pixels_sparse
from ._tiles import SparseTileIntersections, TileIntersections, _grid


class RasterizedSurfels(NamedTuple):
    """Images of :func:`rasterize_2dgs`.

    Attributes:
        colors: Composited ``colors``, ``(..., C, H, W, D)``.
        alpha: Accumulated opacities, ``(..., C, H, W, 1)``.
        normals: Accumulated normals, ``(..., C, H, W, 3)``.
        distortion: Depth distortion, ``(..., C, H, W, 1)``. Zero unless asked for.
        median_depth: Median depth, ``(..., C, H, W, 1)``. It has no gradient.
    """

    colors: Array
    alpha: Array
    normals: Array
    distortion: Array
    median_depth: Array


class RasterizedRays(NamedTuple):
    """Images of :func:`rasterize_3dgut`. Those that were not asked for are ``None``.

    Attributes:
        colors: Composited ``colors``, ``(..., C, H, W, D)``.
        alpha: Accumulated opacities, ``(..., C, H, W, 1)``.
        normals: Accumulated normals in world space, ``(..., C, H, W, 3)``.
        last_ids: ``int32`` index of the last Gaussian composited to each pixel,
            ``(..., C, H, W)``. ``-1`` if there is none.
        sample_counts: ``int32`` number of Gaussians composited to each pixel,
            ``(..., C, H, W)``.
    """

    colors: Array
    alpha: Array
    normals: Array | None
    last_ids: Array | None
    sample_counts: Array | None


def rasterize_3dgs(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    tiles: TileIntersections | SparseTileIntersections,
    *,
    background: Array | None = None,
    tile_mask: Array | None = None,
    abs_perturbation: Array | None = None,
    deterministic: bool = False,
) -> tuple[Array, Array]:
    """Composite 2D Gaussians to images.

    Each pixel blends the Gaussians of its tile from front to back, with
    ``alpha = min(0.99, opacity * exp(-d @ conic @ d / 2))`` at the distance ``d`` of its center
    from the mean. Gaussians with ``alpha < 1/255`` are skipped, and blending ends before the
    transmittance would fall to ``1e-4``.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        conics: Upper triangles ``(xx, xy, yy)`` of the inverse 2D covariances,
            ``(..., C, N, 3)``.
        colors: Colors or features, ``(..., C, N, D)``.
        opacities: Opacities, ``(..., C, N)``.
        tiles: Gaussians of each tile, from :func:`intersect_tiles` for whole images or from
            :func:`intersect_tiles_sparse` for selected pixels.
        background: Color behind the Gaussians, ``(..., C, D)``. ``None`` is zero.
        tile_mask: ``bool`` ``(..., C, rows, columns)``. Tiles where it is ``False`` show the
            background.
        abs_perturbation: Zeros with the shape of ``means2d``, whose gradient adds up the absolute
            values of the gradients of ``means2d`` over the pixels. Not for selected pixels.
        deterministic: Whether gradients are bitwise reproducible. Only on the Pallas back end,
            for tiles of 16 pixels and up to 8 channels, and on the CPU.

    Returns:
        Colors ``(..., C, H, W, D)`` and alphas ``(..., C, H, W, 1)``, or ``(P, D)`` and
        ``(P, 1)`` for selected pixels.
    """
    if isinstance(tiles, TileIntersections):
        return ops.rasterize_3dgs(
            means2d,
            conics,
            colors,
            opacities,
            tiles.width,
            tiles.height,
            tiles.tile_size,
            tiles.offsets,
            tiles.gaussian_ids,
            backgrounds=background,
            masks=tile_mask,
            absgrad=abs_perturbation is not None,
            absgrad_carrier=abs_perturbation,
            deterministic=deterministic,
            _pair_count=tiles.num_pairs.reshape(1),
        )
    if abs_perturbation is not None or deterministic:
        raise ValueError("Selected pixels take neither abs_perturbation nor deterministic=True")
    means2d, conics, colors, opacities = map(jnp.asarray, (means2d, conics, colors, opacities))
    pixels = tiles.pixels
    rasterize: Any = _rasterize_to_pixels_sparse
    if pixels.tile_size <= 16 and colors.shape[-1] <= 64:
        if use_pallas(colors.dtype):
            from .._src.pallas.sparse import rasterize_to_pixels_sparse_pallas as rasterize
        elif use_cute(colors.dtype):
            from .._src.cute.sparse import rasterize_to_pixels_sparse_cute as rasterize
    return rasterize(
        means2d,
        conics,
        colors,
        opacities,
        pixels.tile_ids,
        tiles.offsets,
        tiles.gaussian_ids,
        pixels.pixel_masks,
        pixels.last_pixels,
        pixels.order,
        pixels.tile_size,
        *_grid(pixels.width, pixels.height, pixels.tile_size),
        backgrounds=background,
        masks=tile_mask,
    )


def rasterize_3dgut(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    cameras: Cameras,
    tiles: TileIntersections,
    *,
    background: Array | None = None,
    tile_mask: Array | None = None,
    ray_depth: bool = False,
    normals: bool = False,
    last_ids: bool = False,
    sample_counts: bool = False,
) -> RasterizedRays:
    """Composite 3D Gaussians, each evaluated at its point of highest density along the ray.

    Blending follows :func:`rasterize_3dgs`. Gaussians whose point lies behind the origin of the
    ray are skipped.

    Args:
        means: Means in world space, ``(..., N, 3)``.
        quats: Rotations as ``(w, x, y, z)`` quaternions of any length, ``(..., N, 4)``.
        scales: Standard deviations along the principal axes, ``(..., N, 3)``.
        colors: Colors or features, ``(..., C, N, D)``.
        opacities: Opacities, ``(..., C, N)``.
        cameras: Cameras of any model, which give the rays unless ``cameras.rays`` does.
        tiles: Gaussians of each tile.
        background: Color behind the Gaussians, ``(..., C, D)``. ``None`` is zero.
        tile_mask: ``bool`` ``(..., C, rows, columns)``. Tiles where it is ``False`` show the
            background.
        ray_depth: Whether to replace the last channel of ``colors`` by the distance along the
            ray to the point of highest density.
        normals: Whether to render normals. That of a Gaussian is its third principal axis, turned
            towards the origin of the ray.
        last_ids: Whether to return ``last_ids``.
        sample_counts: Whether to return ``sample_counts``.
    """
    image, alpha, ids, counts, normal = ops.rasterize_3dgut(
        means,
        quats,
        scales,
        colors,
        opacities,
        cameras,
        tiles.tile_size,
        tiles.offsets,
        tiles.gaussian_ids,
        backgrounds=background,
        masks=tile_mask,
        use_hit_distance=ray_depth,
        return_normals=normals,
        return_last_ids=last_ids,
        return_sample_counts=sample_counts,
        _pair_count=tiles.num_pairs.reshape(1),
    )
    return RasterizedRays(image, alpha, normal, ids, counts)


def rasterize_2dgs(
    means2d: Array,
    ray_transforms: Array,
    colors: Array,
    opacities: Array,
    normals: Array,
    tiles: TileIntersections,
    *,
    background: Array | None = None,
    tile_mask: Array | None = None,
    means2d_perturbation: Array | None = None,
    absgrad: bool = False,
    distortion: bool = False,
) -> RasterizedSurfels:
    """Composite flat Gaussians, each evaluated where the ray of the pixel meets its plane.

    A Gaussian is not evaluated smaller than about a pixel around ``means2d``. Blending follows
    :func:`rasterize_3dgs`.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        ray_transforms: Transforms from :func:`project_2dgs`, ``(..., C, N, 3, 3)``.
        colors: Colors or features, ``(..., C, N, D)``. The last channel is the depth for
            ``distortion`` and ``median_depth``.
        opacities: Opacities, ``(..., C, N)``.
        normals: Normals, ``(..., C, N, 3)``.
        tiles: Gaussians of each tile.
        background: Color behind the Gaussians, ``(..., C, D)``. ``None`` is zero.
        tile_mask: ``bool`` ``(..., C, rows, columns)``. Tiles where it is ``False`` show the
            background.
        means2d_perturbation: Zeros with the shape of ``means2d``, whose gradient is that of the
            projected means, which densification needs.
        absgrad: Whether the gradient of ``means2d_perturbation`` adds up absolute values.
        distortion: Whether to render the depth distortion.
    """
    if means2d_perturbation is None:
        means2d_perturbation = jnp.zeros_like(means2d)
    return RasterizedSurfels(
        *ops.rasterize_2dgs(
            means2d,
            ray_transforms,
            colors,
            opacities,
            normals,
            means2d_perturbation,
            tiles.width,
            tiles.height,
            tiles.tile_size,
            tiles.offsets,
            tiles.gaussian_ids,
            backgrounds=background,
            masks=tile_mask,
            absgrad=absgrad,
            distloss=distortion,
            _pair_count=tiles.num_pairs.reshape(1),
        )
    )
