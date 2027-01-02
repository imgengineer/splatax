# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Renderer of 3D Gaussians, evaluated in the image (3DGS) or along rays (3DGUT)."""

from __future__ import annotations

import math
import warnings
from collections.abc import Callable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._src.backend import use_cute, use_pallas
from .._src.cameras import Cameras, mid_exposure_points
from .._src.ops.projection import project_3dgs, project_3dgut, spherical_harmonics
from .._src.ops.rasterization import rasterize_3dgs, rasterize_3dgut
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
def _warn_ut_gradient(x: Array) -> Array:
    """Identity that warns when a gradient with respect to ``x`` is requested."""
    return x


def _warn_ut_gradient_fwd(x: Array) -> tuple[Array, None]:
    warnings.warn(
        "On the GPU, method='3dgs' with projection='ut' has no gradient with respect to means, "
        "rotations and scales. Use method='3dgut' to train them.",
        stacklevel=2,
    )
    return x, None


_warn_ut_gradient.defvjp(_warn_ut_gradient_fwd, lambda _, g: (g,))


class _Projection(NamedTuple):
    """Gaussians projected to ``C`` cameras, ``[..., C, N]``."""

    radii: Array | None
    means2d: Array
    depths: Array
    conics: Array
    opacities: Array
    abs_perturbation: Array | None
    tile_counts: Array | None
    vis_words: Array | None
    tile_words: Array | None
    rows: Array | None


class Projected3D(NamedTuple):
    """Inputs of the rasterizers and the projection they come from.

    ``local`` holds the Gaussians of this device, projected to the cameras of all devices, and
    ``shared`` those of all devices, projected to the cameras of this one. Without
    ``RenderConfig.axis_name``, they are the same.
    """

    local: _Projection
    shared: _Projection
    features: Array
    color_dim: int
    extra_dim: int
    tiles: RawTiles
    tail_unfilled: bool
    visible_only: bool
    ends_autodiff: bool
    grad_rows: Array | None
    pack_sh3: tuple[Array, Array, Array, Array] | None


def _channel_chunk(config: RenderConfig) -> int:
    # Up to 8 channels take the fused backward pass, the only deterministic one.
    return min(config.channel_chunk, 8) if config.deterministic else config.channel_chunk


def _center_depths(means: Array, radii: Array, cameras: Cameras, by_z: bool) -> Array:
    """``depths`` of :func:`project_3dgut`, whose GPU kernels have no gradient."""
    # Gaussians that are not visible may have values that are not finite.
    visible = jnp.any(radii > 0, axis=-1, keepdims=True)
    points = mid_exposure_points(cameras, jnp.where(visible, means[..., None, :, :], 0.0))
    if by_z and cameras.model != "lidar":
        return points[..., 2]
    return jnp.linalg.norm(jnp.where(visible, points, 1.0), axis=-1)


def _map_projections(fn: Callable[..., Array], *projections: _Projection) -> _Projection:
    """``fn`` of each field that is not ``None``."""
    fields: Any = (None if xs[0] is None else fn(*xs) for xs in zip(*projections, strict=True))
    return _Projection(*fields)


def _scatter_to_cameras(arr: Array, world_size: int, cameras: int, axis_name: str) -> Array:
    """Exchange ``[W * C, N, ...]`` for ``[C, W * N, ...]`` over the devices of ``axis_name``."""
    n, tail = arr.shape[1], arr.shape[2:]
    exchanged = jax.lax.all_to_all(
        arr.reshape(world_size, cameras, n, *tail),
        axis_name=axis_name,
        split_axis=0,
        concat_axis=0,
    )
    perm = (1, 0, 2, *range(3, exchanged.ndim))
    return jnp.transpose(exchanged, perm).reshape(cameras, world_size * n, *tail)


def project_3d(
    splats: ActivatedGaussians,
    cameras: Cameras,
    config: RenderConfig,
    *,
    colors: Array | None = None,
    extras: Array | None = None,
    covariances: Array | None = None,
    means2d_perturbation: Array | None = None,
    options: StepOptions = StepOptions(),
) -> Projected3D:
    """Project and shade the Gaussians, and sort them into tiles."""
    means, quats = splats.means, splats.quats
    scales, opacities = splats.scales, splats.opacities
    ut, eval3d = config.uses_ut, config.method == "3dgut"
    if ut and not eval3d and (use_pallas(means.dtype) or use_cute(means.dtype)):
        means, quats, scales = map(_warn_ut_gradient, (means, quats, scales))

    coeffs = sh_degree = None
    if config.color and colors is None:
        coeffs, sh_degree = sh_coefficients(splats), sh_degree_of(splats, config)

    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    local_C = C = cameras.num_cameras
    lidar = cameras.lidar
    width, height = cameras.width, cameras.height
    grid = TileGrid.of(cameras, config.tile_size_for(width, height))
    calc_comp = config.antialiased
    channel_chunk = _channel_chunk(config)
    max_isects = config.max_intersections
    if config.deterministic and B != 1:
        # A batch of scenes accumulates gradients with float atomics outside the rasterizer.
        raise NotImplementedError(
            f"deterministic=True renders one scene per call, got batch shape {batch_shape}"
        )

    # Every device projects its Gaussians to the cameras of all devices.
    axis_name = config.axis_name
    world_size = 1 if axis_name is None else int(jax.lax.axis_size(axis_name))
    if world_size > 1:
        cameras = cameras.replace(
            viewmats=jax.lax.all_gather(cameras.viewmats, axis_name=axis_name, tiled=True),
            Ks=jax.lax.all_gather(cameras.Ks, axis_name=axis_name, tiled=True),
        )
        C = cameras.num_cameras

    compact_layout = grid.size == 16 and not (ut or eval3d)
    projection_backend = tile_backend(means)
    visible_only = (
        options.visible_only
        and options.color_carrier is not None
        and compact_layout
        and (
            C == 1
            or (
                options.projection_carriers is not None and projection_backend in ("pallas", "cute")
            )
        )
        and axis_name is None
        and not (options.camera_grad or options.alpha_grad)
        and config.depth is None
        and not config.info
        and extras is None
        and channel_chunk >= 3
        and lidar is None
        and grid.visible_only(projection_backend, means, coeffs, max_isects)
    )

    can_defer_cute = (
        projection_backend == "cute"
        and not (ut or eval3d)
        and axis_name is None
        and not (options.camera_grad or options.direction_grad or options.alpha_grad)
        and config.depth is None
        and not config.info
        and extras is None
        and covariances is None
        and lidar is None
        and not (config.deterministic and C > 1)
    )
    carriers = options.projection_carriers
    if not (
        (visible_only or can_defer_cute)
        and options.raw_activations
        and means2d_perturbation is not None
        and cameras.model == "pinhole"
    ):
        carriers = None
    # The rasterizer of Pallas writes all gradients of a Gaussian to one row.
    grad_rows = None
    if carriers is not None and projection_backend == "pallas":
        (grad_rows,) = carriers

    # Only the fused trainer can consume dL/dRGB directly through SH0. Defer the
    # SH3 forward until the tile scan has identified the rows needed by the rasterizer.
    pack_sh3 = None
    if (
        visible_only
        and options.shN_gate is None
        and (
            (projection_backend == "cute" and C == 1)
            or (projection_backend == "pallas" and options.active_sh_degree is not None)
        )
    ):
        pack_sh3 = pack_sh3_inputs(
            means,
            cameras.viewmats,
            coeffs,
            sh_degree,
            options.active_sh_degree,
            pallas=projection_backend == "pallas",
        )

    tile_count_spec: tuple[int, int, int, bool] | None = None
    if (
        not ut
        and axis_name is None
        and lidar is None
        and cameras.model in ("pinhole", "ortho")
        and projection_backend is not None
        and B * C * N > 0
        and means.shape[:-2] == cameras.viewmats.shape[:-3] == cameras.Ks.shape[:-3]
    ):
        tile_count_spec = grid.projection_counts(
            means, B * C, pallas=projection_backend == "pallas"
        )

    # The projection kernel of such a step writes the rows of the rasterizer, and all other kernels
    # read the visibility words instead of the radii.
    projects_rows = (
        projection_backend == "pallas"
        and carriers is not None
        and pack_sh3 is not None
        and tile_count_spec is not None
        and options.num_gaussians is not None
    )

    def project(cams: Cameras, perturbation: Array | None) -> _Projection:
        cam_shape = (*batch_shape, cams.num_cameras, N)
        tile_counts = vis_words = tile_words = raster_rows = None
        radii: Array | None
        if projects_rows:
            from .._src.pallas.projection import project_rows_pallas

            assert coeffs is not None and pack_sh3 is not None and tile_count_spec is not None
            assert carriers is not None and options.num_gaussians is not None
            raster_rows, depths, tile_counts, vis_words, tile_words = project_rows_pallas(
                means,
                quats,
                scales,
                opacities,
                *coeffs,
                pack_sh3[3],
                cams.viewmats,
                cams.Ks,
                width,
                height,
                num_gaussians=options.num_gaussians,
                tile_count_spec=tile_count_spec,
                eps2d=config.eps2d,
                near_plane=config.near,
                far_plane=config.far,
                radius_clip=config.radius_clip,
                calc_compensations=calc_comp,
            )
            radii = compensations = None
            # The rasterizer reads the rows. Its other inputs only have a shape.
            conics, proj_opacities = jnp.zeros((*cam_shape, 3)), jnp.zeros(cam_shape)
            means2d = jnp.zeros((*cam_shape, 2))
        elif ut:
            radii, means2d, depths, conics, compensations = project_3dgut(
                means,
                quats,
                scales,
                opacities,
                cams,
                eps2d=config.eps2d,
                near_plane=config.near,
                far_plane=config.far,
                radius_clip=config.radius_clip,
                ut=config.unscented,
                global_z_order=config.depth_order == "z",
            )
            proj_opacities = jnp.broadcast_to(opacities[..., None, :], cam_shape)
        else:
            cov6 = covariances
            if cov6 is not None and cov6.ndim >= 3 and cov6.shape[-2:] == (3, 3):
                rows, cols = (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)
                cov6 = jnp.stack([cov6[..., i, j] for i, j in zip(rows, cols, strict=True)], -1)
            projected = project_3dgs(
                means,
                cov6,
                quats if cov6 is None else None,
                scales if cov6 is None else None,
                cams.viewmats,
                cams.Ks,
                width,
                height,
                eps2d=config.eps2d,
                near_plane=config.near,
                far_plane=config.far,
                radius_clip=config.radius_clip,
                calc_compensations=calc_comp,
                camera_model=cams.model,
                opacities=opacities,
                _compute_cam_grad=options.camera_grad,
                _visible_only=visible_only,
                _defer_activation_bwd=options.raw_activations,
                _tile_count_spec=tile_count_spec,
            )
            if tile_count_spec is not None:
                *projected, tile_counts, vis_words = projected
            radii, means2d, depths, conics, compensations = projected
            if options.raw_activations:
                # The projection kernel has activated and compensated the opacities.
                proj_opacities, compensations = compensations, None
                if carriers is not None:
                    # End autodiff at the raster inputs. The trainer runs the projection
                    # pullback once, with Adam state, outside the differentiated loss.
                    means2d, conics, proj_opacities = jax.lax.stop_gradient(
                        (means2d, conics, proj_opacities)
                    )
                    if grad_rows is None:
                        conics = conics + carriers[0]
                        proj_opacities = proj_opacities + carriers[1]
                        if config.absgrad:
                            means2d = means2d + carriers[2]
            else:
                proj_opacities = jnp.broadcast_to(opacities[..., None, :], cam_shape)

        if compensations is not None:
            proj_opacities = proj_opacities * compensations
        if perturbation is not None and not config.absgrad:
            means2d, perturbation = means2d + perturbation, None
        return _Projection(
            radii,
            means2d,
            depths,
            conics,
            proj_opacities,
            perturbation,
            tile_counts,
            vis_words,
            tile_words,
            raster_rows,
        )

    def shade(
        cams: Cameras,
        proj: _Projection,
        coeffs: tuple[Array, Array] | None,
        colors: Array | None,
        extras: Array | None,
        color_carrier: Array | None,
    ) -> tuple[Array, int, int]:
        """Concatenate color, extras and depth to ``[..., C, N, D]``."""
        if pack_sh3 is not None:
            assert coeffs is not None and color_carrier is not None
            if proj.rows is not None:
                return color_carrier, 3, 0
            return jax.lax.stop_gradient(coeffs[0]).reshape(1, N, 3) + color_carrier, 3, 0
        assert proj.radii is not None
        visible = (
            jnp.all(proj.radii > 0, axis=-1)
            if coeffs is not None or config.extras_sh_degree is not None
            else None
        )
        parts: list[Array] = []
        color_dim = extra_dim = 0
        if config.color:
            if coeffs is not None:
                assert sh_degree is not None and visible is not None
                rgb = evaluate_colors(
                    coeffs,
                    sh_degree,
                    means,
                    cams.viewmats,
                    cams.viewmats_end,
                    proj.radii,
                    visible,
                    options,
                    color_carrier,
                )
            else:
                assert colors is not None
                rgb = per_camera(colors, batch_shape, cams.num_cameras, N)
            color_dim = int(rgb.shape[-1])
            parts.append(rgb)
        if extras is not None:
            if config.extras_sh_degree is not None:
                extras = (
                    spherical_harmonics(
                        config.extras_sh_degree,
                        means,
                        cams.viewmats,
                        extras,
                        masks=visible,
                        viewmats_rs=cams.viewmats_end,
                        _compute_cam_grad=options.camera_grad,
                    )
                    + 0.5
                )
            else:
                extras = per_camera(extras, batch_shape, cams.num_cameras, N)
            extra_dim = int(extras.shape[-1])
            parts.append(extras)
        if config.depth is not None:
            if config.ray_depth:
                # The rasterizer replaces this channel by the distance along each ray.
                z = jnp.zeros_like(proj.depths)
            elif eval3d:
                z = _center_depths(means, proj.radii, cams, config.depth_order == "z")
            else:
                z = proj.depths
            parts.append(z[..., None])
        if not parts:
            raise ValueError("Nothing to render: enable color or depth, or pass extras")
        features = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=-1)
        return features, color_dim, extra_dim

    if config.deterministic and C > 1 and not projects_rows:
        # The projection and SH backward passes add a Gaussian's gradients from the cameras of
        # one call with atomics. Projecting and shading each camera in a call of its own leaves
        # one term per Gaussian there, and autodiff adds the cameras' terms in a fixed order.
        cam_ax = len(batch_shape)

        def one(x: Any, c: int, ndim: int) -> Any:
            """Camera ``c`` of ``x`` when ``x`` has a camera axis, i.e. ``ndim`` dimensions."""
            if x is None or x.ndim != ndim:
                return x
            return jax.lax.slice_in_dim(x, c, c + 1, axis=cam_ax)

        if means2d_perturbation is not None:
            means2d_perturbation = means2d_perturbation.reshape(*batch_shape, C, N, 2)
        extras_ndim = cam_ax + (3 if config.extras_sh_degree is None else 4)
        projections, shaded = [], []
        for c in range(C):
            cams = cameras.replace(
                viewmats=one(cameras.viewmats, c, cam_ax + 3), Ks=one(cameras.Ks, c, cam_ax + 3)
            )
            proj = project(cams, one(means2d_perturbation, c, cam_ax + 3))
            projections.append(proj)
            shaded.append(
                shade(
                    cams,
                    proj,
                    None
                    if coeffs is None
                    else (one(coeffs[0], c, cam_ax + 4), one(coeffs[1], c, cam_ax + 4)),
                    one(colors, c, cam_ax + 3),
                    one(extras, c, extras_ndim),
                    one(options.color_carrier, c, cam_ax + 3),
                )
            )
        local = _map_projections(lambda *xs: jnp.concatenate(xs, axis=cam_ax), *projections)
        features = jnp.concatenate([f for f, _, _ in shaded], axis=cam_ax)
        color_dim, extra_dim = shaded[0][1:]
    else:
        local = project(cameras, means2d_perturbation)
        features, color_dim, extra_dim = shade(
            cameras, local, coeffs, colors, extras, options.color_carrier
        )

    # Every device receives the Gaussians of all devices for its own cameras.
    shared = local
    if world_size > 1:
        assert axis_name is not None

        def scatter(x: Array) -> Array:
            return _scatter_to_cameras(x, world_size, local_C, axis_name)

        shared = _map_projections(scatter, local)
        features = scatter(features)

    # Tile intersection
    total_ch = int(features.shape[-1])
    tail_unfilled = compact = False
    ellipse_means = ellipse_conics = ellipse_opacities = None
    if lidar is None:
        backend = tile_backend(features, shared.depths)
        tail_unfilled = (
            backend is not None
            and grid.size <= 16
            and min(total_ch, channel_chunk) <= 64
            and (not eval3d or N > 0)
        )
        compact = (
            tail_unfilled
            and compact_layout
            and shared.rows is None
            and total_ch <= channel_chunk
            and (
                (backend == "pallas" and total_ch in (1, 3, 5, 6, 7))
                or (backend == "cute" and total_ch in (3, 4))
            )
        )
        if (
            ut
            and eval3d
            and cameras.is_plain_pinhole
            and cameras.rays is None
            and projection_backend == "pallas"
            and use_pallas(shared.depths.dtype)
            and N > 0
        ):
            from .._src.pallas._conics import conics_from_3dgut_pinhole_pallas

            ellipse_means, ellipse_conics = conics_from_3dgut_pinhole_pallas(
                jax.lax.stop_gradient(means),
                jax.lax.stop_gradient(quats),
                jax.lax.stop_gradient(scales),
                jax.lax.stop_gradient(cameras.viewmats),
                jax.lax.stop_gradient(cameras.Ks),
                jax.lax.stop_gradient(shared.means2d),
                shared.radii,
                jax.lax.stop_gradient(shared.opacities),
            )
            ellipse_opacities = jax.lax.stop_gradient(shared.opacities)
        elif not ut and shared.rows is None:
            ellipse_conics = jax.lax.stop_gradient(shared.conics)
            ellipse_opacities = jax.lax.stop_gradient(shared.opacities)
    tiles = intersect_grid(
        grid,
        shared.means2d,
        shared.radii,
        shared.depths,
        max_isects=max_isects,
        lidar=lidar,
        skip_tail=tail_unfilled,
        compact=compact,
        conics=ellipse_conics,
        opacities=ellipse_opacities,
        ellipse_means=ellipse_means,
        tile_counts=local.tile_counts,
        count_spec=tile_count_spec,
        tile_words=local.tile_words,
        rows=shared.rows,
        near=0.0 if ut else config.near,
    )
    return Projected3D(
        local=local,
        shared=shared,
        features=features,
        color_dim=color_dim,
        extra_dim=extra_dim,
        tiles=tiles,
        tail_unfilled=tail_unfilled,
        visible_only=visible_only,
        ends_autodiff=carriers is not None,
        grad_rows=grad_rows,
        pack_sh3=pack_sh3,
    )


def render_3d(
    splats: ActivatedGaussians,
    cameras: Cameras,
    config: RenderConfig,
    *,
    colors: Array | None = None,
    extras: Array | None = None,
    covariances: Array | None = None,
    background: Array | None = None,
    means2d_perturbation: Array | None = None,
    options: StepOptions = StepOptions(),
) -> Rendered:
    """Render 3D Gaussians with ``config.method`` ``"3dgs"`` or ``"3dgut"``."""
    p = project_3d(
        splats,
        cameras,
        config,
        colors=colors,
        extras=extras,
        covariances=covariances,
        means2d_perturbation=means2d_perturbation,
        options=options,
    )
    proj, tiles, features = p.shared, p.tiles, p.features
    width, height = cameras.width, cameras.height
    tile_size = config.tile_size_for(width, height)
    background = pad_background(
        background, p.color_dim, p.extra_dim, config.depth is not None, features.dtype
    )

    total_ch, chunk = int(features.shape[-1]), _channel_chunk(config)
    chunks: list[Array] = []
    alpha = normals = None
    for c0 in range(0, total_ch, chunk):
        c1 = min(c0 + chunk, total_ch)
        first, last = c0 == 0, c1 == total_ch
        f_chunk = features[..., c0:c1]
        bg_chunk = None if background is None else background[..., c0:c1]
        if config.method == "3dgut":
            image, chunk_alpha, _, _, chunk_normals = rasterize_3dgut(
                splats.means,
                splats.quats,
                splats.scales,
                f_chunk,
                proj.opacities,
                cameras,
                tile_size,
                tiles.offsets,
                tiles.flatten_ids,
                backgrounds=bg_chunk,
                use_hit_distance=config.ray_depth and last,
                return_normals=config.normals and first,
                _pair_count=tiles.pair_count,
                _compute_cam_grad=options.camera_grad,
            )
            if first:
                normals = chunk_normals
        else:
            image, chunk_alpha = rasterize_3dgs(
                proj.means2d,
                proj.conics,
                f_chunk,
                proj.opacities,
                width,
                height,
                tile_size,
                tiles.offsets,
                tiles.flatten_ids,
                backgrounds=bg_chunk,
                absgrad=config.absgrad,
                absgrad_carrier=proj.abs_perturbation,
                deterministic=config.deterministic,
                _pair_count=tiles.pair_count,
                _has_alpha_grad=(options.alpha_grad or config.depth == "expected") and first,
                _compact_vis=tiles.compact_vis,
                _radii=proj.radii,
                _vis_words=proj.vis_words,
                _mask_sh_grad=p.visible_only,
                _pack_sh3=None if proj.rows is not None else p.pack_sh3,
                _rows=proj.rows,
                _grad_rows=p.grad_rows,
                _min_transmittance=options.min_transmittance,
                _skip_invisible_zero=bool(
                    options.color_carrier is not None
                    and splats.means.ndim == 2
                    and (proj.depths.shape[0] == 1 or p.visible_only)
                    and config.color
                    and colors is None
                    and first
                    and last
                ),
            )
        chunks.append(image)
        if first:
            alpha = chunk_alpha
    assert alpha is not None
    rendered = chunks[0] if len(chunks) == 1 else jnp.concatenate(chunks, axis=-1)

    # Put the depth, if any, right after the color.
    n_color, n_extra = p.color_dim, p.extra_dim
    parts = [rendered[..., :n_color]] if n_color else []
    extras_out = rendered[..., n_color : n_color + n_extra] if n_extra else None
    if config.depth is not None:
        depth = rendered[..., -1:]
        if config.depth == "expected":
            depth = depth / jnp.maximum(alpha, 1e-10)
        parts.append(depth)
    if not parts:
        parts.append(rendered[..., :0])

    info = None
    if config.info:
        assert p.local.radii is not None
        info = RenderInfo(
            means2d=p.local.means2d,
            radii=p.local.radii,
            depths=p.local.depths,
            opacities=p.local.opacities,
            conics=p.local.conics,
            ray_transforms=None,
            normals=None,
            tiles=tiles.public(width, height, tile_size, tail_unfilled=p.tail_unfilled),
        )
    # Compact RGB training already has the clamped colors in rasterizer shared memory.
    # Apply their derivative there so the dense RGB array can die after packing.
    sh_colors = None
    if options.color_carrier is not None and not p.visible_only:
        sh_colors = features if n_color == total_ch else features[..., :n_color]
    return Rendered(
        image=jnp.concatenate(parts, axis=-1) if len(parts) > 1 else parts[0],
        alpha=alpha,
        radii=p.local.radii,
        required=tiles.required[0],
        overflow=tiles.overflow[0],
        extras=extras_out,
        normals=normals,
        sh_colors=sh_colors,
        projected=(proj.conics,) if p.ends_autodiff else None,
        vis_words=proj.vis_words,
        info=info,
    )
