# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Renderer of flat Gaussians (2DGS)."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._src.backend import use_pallas
from .._src.cameras import Cameras
from .._src.constants import FILTER_INV_SQUARE_2DGS
from .._src.ops.depth import depth_to_normal, depth_to_normal_cam, invert_poses
from .._src.ops.projection import project_2dgs
from .._src.ops.rasterization import rasterize_2dgs
from .._src.vma import vary_outputs, vma_bwd, vma_fwd
from ..gaussians import ActivatedGaussians
from ._common import (
    Rendered,
    StepOptions,
    evaluate_colors,
    pack_sh3_inputs,
    pad_background,
    per_camera,
    sh_coefficients,
    sh_degree_of,
)
from ._config import RenderConfig, RenderInfo
from ._tiles import RawTiles, TileGrid, intersect_grid, tile_backend


@jax.custom_vjp
@vary_outputs
def _median_of_depths(median: Array, depths: Array) -> Array:
    """Median depth of the pixels ``[I, P]`` as a function of the surfel depths ``[I, N]``.

    The median depth of a pixel is the depth of one surfel, which receives its gradient.
    """
    del depths
    return median


def _median_of_depths_fwd(median: Array, depths: Array):
    return median, (median, depths)


def _median_of_depths_bwd(res, g: Array):
    def image_grad(median: Array, depths: Array, g: Array) -> Array:
        order = jnp.argsort(depths)
        rank = jnp.searchsorted(depths, median, sorter=order)
        surfel = order[jnp.minimum(rank, depths.size - 1)]
        return jnp.zeros_like(depths).at[surfel].add(jnp.where(depths[surfel] == median, g, 0.0))

    median, depths = res
    return None, jax.vmap(image_grad)(median, depths, g)


_median_of_depths.defvjp(vma_fwd(_median_of_depths_fwd), vma_bwd(_median_of_depths_bwd))


class Projected2D(NamedTuple):
    """Inputs of the rasterizer."""

    radii: Array | None
    means2d: Array
    depths: Array
    ray_transforms: Array
    normals: Array
    opacities: Array
    perturbation: Array
    features: Array
    depth_feature: Array | None
    tiles: RawTiles
    tail_unfilled: bool
    pallas: bool
    vis_words: Array | None
    is_projection_carried: bool
    mask_sh_grad: bool
    pack_sh3: tuple[Array, Array, Array, Array] | None
    rows: Array | None


def _needs_depth(config: RenderConfig) -> bool:
    """Whether the rasterizer has to render the depth, for itself or for what follows from it."""
    return config.depth is not None or config.distortion or config.median_depth or not config.color


def project_2d(
    splats: ActivatedGaussians,
    cameras: Cameras,
    config: RenderConfig,
    *,
    colors: Array | None = None,
    means2d_perturbation: Array | None = None,
    options: StepOptions = StepOptions(),
) -> Projected2D:
    """Project and shade the Gaussians, and sort them into tiles."""
    means, quats = splats.means, splats.quats
    scales, opacities = splats.scales, splats.opacities
    viewmats, Ks = cameras.viewmats, cameras.Ks
    width, height = cameras.width, cameras.height
    max_isects = config.max_intersections
    has_color, has_depth = config.color, _needs_depth(config)
    coeffs = sh_degree = None
    if has_color and colors is None:
        coeffs, sh_degree = sh_coefficients(splats), sh_degree_of(splats, config)

    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = cameras.num_cameras
    grid = TileGrid.of(cameras, config.tile_size_for(width, height))

    projection_backend = tile_backend(means, opacities) if N > 0 else None
    fuse_ellipses = (
        projection_backend is not None
        and means.shape[:-2] == viewmats.shape[:-3] == Ks.shape[:-3]
        and quats.shape[:-2] == means.shape[:-2]
        and scales.shape[:-2] == means.shape[:-2]
        and opacities.shape == (*batch_shape, N)
    )
    visible_only = (
        options.visible_only
        and fuse_ellipses
        and options.color_carrier is not None
        and C == 1
        and not options.camera_grad
        and has_color
        and not config.info
        and grid.visible_only(projection_backend, means, coeffs, max_isects)
    )
    raw_activations = bool(
        options.raw_activations
        and fuse_ellipses
        and C == 1
        and not batch_shape
        and projection_backend == "pallas"
    )
    tile_count_spec: tuple[int, int, int, bool] | None = None
    if fuse_ellipses and projection_backend == "pallas" and grid.size <= 16:
        tile_count_spec = grid.projection_counts(means, B * C, pallas=True)
    mask_sh_grad = (
        visible_only
        and coeffs is not None
        and projection_backend == "pallas"
        and use_pallas(means.dtype)
    )
    pack_sh3 = None
    if mask_sh_grad and options.shN_gate is None:
        pack_sh3 = pack_sh3_inputs(
            means,
            viewmats,
            coeffs,
            sh_degree,
            options.active_sh_degree,
            pallas=True,
        )
    # The projection kernel of such a step writes the rows of the rasterizer, and all other kernels
    # read the visibility words instead of the radii.
    carriers = options.projection_carriers if visible_only and raw_activations else None
    assert carriers is None or len(carriers) == 5
    vis_words = tile_words = tile_counts = ellipse_means = ellipse_conics = None
    rows = ellipses = None
    radii: Array | None
    if (
        carriers is not None
        and pack_sh3 is not None
        and tile_count_spec is not None
        and options.num_gaussians is not None
    ):
        from .._src.pallas.projection_2dgs import project_rows_2dgs_pallas

        assert coeffs is not None and options.color_carrier is not None
        rows, depths, tile_counts, ellipses, vis_words, tile_words = project_rows_2dgs_pallas(
            means,
            quats,
            scales,
            opacities,
            *coeffs,
            pack_sh3[3],
            viewmats,
            Ks,
            width,
            height,
            num_gaussians=options.num_gaussians,
            tile_count_spec=tile_count_spec,
            near_plane=config.near,
            far_plane=config.far,
            radius_clip=config.radius_clip,
            has_depth=has_depth,
        )
        radii = pack_sh3 = None
        # The rasterizer reads the rows. Its other inputs only carry the gradients.
        means2d, ray_transforms, proj_opacities, feature_depths, normals = carriers
        features = options.color_carrier
    else:
        projected = project_2dgs(
            means,
            quats,
            scales,
            viewmats,
            Ks,
            width,
            height,
            near_plane=config.near,
            far_plane=config.far,
            radius_clip=config.radius_clip,
            _compute_cam_grad=options.camera_grad,
            _ell_opacities=(opacities if raw_activations else jax.lax.stop_gradient(opacities))
            if fuse_ellipses
            else None,
            _ell_include_lp_pad=False,
            _visible_only=visible_only,
            _vis_words=visible_only,
            _defer_activation_bwd=raw_activations,
            _tile_count_spec=tile_count_spec,
        )
        if visible_only:
            *projected, vis_words = projected
        if tile_count_spec is not None:
            *projected, tile_counts = projected
        if raw_activations:
            *projected, proj_opacities = projected
        else:
            proj_opacities = jnp.broadcast_to(opacities[..., None, :], (*batch_shape, C, N))
        if fuse_ellipses:
            *projected, ellipse_means, ellipse_conics = projected
        radii, means2d, depths, ray_transforms, normals = projected

        if carriers is not None:
            # End autodiff at the raster inputs. The trainer runs the projection pullback once,
            # with Adam state, outside the differentiated loss.
            means2d = jax.lax.stop_gradient(means2d) + carriers[0]
            ray_transforms = jax.lax.stop_gradient(ray_transforms) + carriers[1]
            proj_opacities = jax.lax.stop_gradient(proj_opacities) + carriers[2]
            depths = jax.lax.stop_gradient(depths)
            if has_depth:
                depths = depths + carriers[3]
            normals = jax.lax.stop_gradient(normals)
            if config.normals or has_depth:
                normals = normals + carriers[4]
        feature_depths = depths

        visible = jnp.all(radii > 0, axis=-1) if coeffs is not None else None
        # The rasterizer renders depth as one more channel after the colors. It takes the depth
        # values separately so the concatenated features (and the split of their gradient) need not
        # be materialized.
        if not has_color:
            features = depths[..., None]
        elif coeffs is None:
            assert colors is not None
            features = per_camera(colors, batch_shape, C, N)
        elif pack_sh3 is not None:
            assert options.color_carrier is not None
            features = jax.lax.stop_gradient(coeffs[0]).reshape(1, N, 3) + options.color_carrier
        else:
            assert sh_degree is not None and visible is not None
            features = evaluate_colors(
                coeffs,
                sh_degree,
                means,
                viewmats,
                None,
                radii,
                visible,
                options,
                options.color_carrier,
            )

    perturbation = means2d_perturbation
    if perturbation is None:
        perturbation = jnp.zeros_like(means2d)
    depth_feature = feature_depths if has_color and has_depth else None

    n_channels = int(features.shape[-1]) + (0 if depth_feature is None else 1)
    backend = tile_backend(features, depths)
    tail_unfilled = backend is not None and grid.size <= 16 and n_channels <= 64
    low_pass: float | None = None
    ellipse_opacities: Array | None = None
    if backend is None:
        ellipse_means = ellipse_conics = None
    elif ellipse_means is not None or ellipses is not None:
        low_pass = float(FILTER_INV_SQUARE_2DGS)
        ellipse_opacities = jax.lax.stop_gradient(proj_opacities)
    compact = tail_unfilled and grid.size == 16 and n_channels in (2, 3, 4)
    assert compact or not visible_only
    # The lists hold the positions of the surfels in the rows, which are all of them.
    compact = compact and rows is None
    tiles = intersect_grid(
        grid,
        means2d,
        radii,
        depths,
        max_isects=max_isects,
        skip_tail=tail_unfilled,
        compact=compact,
        conics=ellipse_conics,
        opacities=ellipse_opacities,
        ellipse_means=ellipse_means,
        low_pass_inv_sq=low_pass,
        tile_counts=tile_counts,
        count_spec=tile_count_spec,
        tile_words=tile_words,
        rows=rows,
        ellipses=ellipses,
        near=config.near,
    )
    return Projected2D(
        radii=radii,
        means2d=means2d,
        depths=depths,
        ray_transforms=ray_transforms,
        normals=normals,
        opacities=proj_opacities,
        perturbation=perturbation,
        features=features,
        depth_feature=depth_feature,
        tiles=tiles,
        tail_unfilled=tail_unfilled,
        pallas=backend == "pallas",
        vis_words=vis_words,
        is_projection_carried=carriers is not None,
        mask_sh_grad=mask_sh_grad,
        pack_sh3=pack_sh3,
        rows=rows,
    )


def render_2d(
    splats: ActivatedGaussians,
    cameras: Cameras,
    config: RenderConfig,
    *,
    colors: Array | None = None,
    background: Array | None = None,
    means2d_perturbation: Array | None = None,
    options: StepOptions = StepOptions(),
) -> Rendered:
    """Render flat Gaussians."""
    p = project_2d(
        splats,
        cameras,
        config,
        colors=colors,
        means2d_perturbation=means2d_perturbation,
        options=options,
    )
    tiles, features = p.tiles, p.features
    width, height = cameras.width, cameras.height
    tile_size = config.tile_size_for(width, height)
    has_depth = _needs_depth(config)
    *image_shape, N = p.depths.shape
    background = pad_background(
        background,
        int(features.shape[-1]) if config.color else 0,
        0,
        p.depth_feature is not None,
        features.dtype,
    )
    image, alpha, normals, distortion, median = rasterize_2dgs(
        p.means2d,
        p.ray_transforms,
        features,
        p.opacities,
        p.normals,
        p.perturbation,
        width,
        height,
        tile_size,
        tiles.offsets,
        tiles.flatten_ids,
        backgrounds=background,
        absgrad=config.absgrad,
        distloss=config.distortion,
        _pair_count=tiles.pair_count,
        _compact_vis=tiles.compact_vis,
        _radii=p.radii,
        _skip_invisible_zero=bool(
            options.color_carrier is not None
            and image_shape == [1]
            and config.color
            and colors is None
        ),
        _skip_aux_outputs=not (config.normals or has_depth),
        _skip_median=not config.median_depth,
        _depth_feature=p.depth_feature,
        _vis_words=p.vis_words,
        _mask_sh_grad=p.mask_sh_grad,
        _pack_sh3=p.pack_sh3,
        _rows=p.rows,
    )
    if config.median_depth and N > 0:
        n_images = math.prod(image_shape)
        median = _median_of_depths(
            median.reshape(n_images, height * width), p.depths.reshape(n_images, N)
        ).reshape(median.shape)

    # The fused geometry loss of the training reads the accumulated depth and computes the normals
    # of the expected depth itself.
    raw_image = image
    if config.depth == "expected" and not options.raw_depth:
        depth = raw_image[..., -1:] / jnp.maximum(alpha, 1e-10)
        image = jnp.concatenate([raw_image[..., :-1], depth], axis=-1) if config.color else depth
    elif config.depth is None and has_depth:
        image = raw_image[..., :-1]

    depth_normals = None
    if options.camera_space_normals:
        # R is orthogonal, so <R n_cam, R n_depth_cam> == <n_cam, n_depth_cam>.
        if options.depth_normals:
            depth_normals = depth_to_normal_cam(image[..., -1:], cameras.Ks)
    elif config.normals or options.depth_normals:
        camtoworlds = invert_poses(cameras.viewmats)
        if options.depth_normals:
            if p.pallas and raw_image.dtype == jnp.float32:
                from .._src.pallas.post_process import depth_to_normal_pallas

                depth_normals = depth_to_normal_pallas(
                    raw_image[..., -1:],
                    camtoworlds,
                    cameras.Ks,
                    alphas=alpha,
                    div_alpha=config.depth == "expected",
                )
            else:
                depth_normals = depth_to_normal(image[..., -1:], camtoworlds, cameras.Ks)
        normals = _rotate(camtoworlds[..., :3, :3], normals)

    info = None
    if config.info:
        info = RenderInfo(
            means2d=p.means2d,
            radii=p.radii,
            depths=p.depths,
            opacities=p.opacities,
            conics=None,
            ray_transforms=p.ray_transforms,
            normals=p.normals,
            tiles=tiles.public(width, height, tile_size, tail_unfilled=p.tail_unfilled),
        )
    return Rendered(
        image=image,
        alpha=alpha,
        radii=p.radii,
        required=tiles.required[0],
        overflow=tiles.overflow[0],
        normals=normals if config.normals else None,
        depth_normals=depth_normals,
        distortion=distortion if config.distortion else None,
        median_depth=median if config.median_depth else None,
        sh_colors=features if options.color_carrier is not None and not p.mask_sh_grad else None,
        projected=() if p.is_projection_carried else None,
        vis_words=p.vis_words,
        info=info,
    )


def _rotate(rot: Array, normals: Array) -> Array:
    """Rotate images of vectors ``[..., H, W, 3]`` by ``[..., 3, 3]``.

    Elementwise, because XLA lowers an einsum to padded matrix products in both passes.
    """
    x, y, z = normals[..., 0], normals[..., 1], normals[..., 2]
    return jnp.stack(
        [
            rot[..., i, 0][..., None, None] * x
            + rot[..., i, 1][..., None, None] * y
            + rot[..., i, 2][..., None, None] * z
            for i in range(3)
        ],
        axis=-1,
    )
