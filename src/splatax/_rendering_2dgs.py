# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""2D Gaussian Splatting (2DGS) high-level rendering entrypoints."""

from __future__ import annotations

import math
from typing import Any, Literal

import jax
import jax.numpy as jnp
from jax import Array

from ._constants import FILTER_INV_SQUARE_2DGS
from ._ops import (
    _use_pallas,
    fully_fused_projection_2dgs,
    rasterize_to_pixels_2dgs,
)
from ._rendering_common import (
    RenderMode,
    _analytic_inv_4x4,
    _evaluate_colors,
    _pack_sh3_inputs,
    _pad_background,
    _ProjectionLayout,
    _validate_render_mode,
    render_mode_has_color,
    render_mode_has_depth,
    render_mode_has_depth_channel,
    render_mode_has_expected_depth,
)
from ._rendering_tiles import _intersect_tiles, _tile_backend, _TileGrid
from .pallas._vma import vary_outputs, vma_bwd, vma_fwd
from .profile import capture_inputs
from .utils import depth_to_normal, depth_to_normal_cam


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

    return None, jax.vmap(image_grad)(*res, g)


_median_of_depths.defvjp(vma_fwd(_median_of_depths_fwd), vma_bwd(_median_of_depths_bwd))


@capture_inputs(envvar="GSPLAT_INPUT_CAPTURE_RASTERIZATION_2DGS")
def rasterization_2dgs(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array,
    colors: Array,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    sh_degree: int | None = None,
    packed: bool = False,
    tile_size: int = 16,
    backgrounds: Array | None = None,
    render_mode: RenderMode = "RGB",
    sparse_grad: bool = False,
    absgrad: bool = False,
    distloss: bool = False,
    depth_mode: Literal["expected", "median"] = "expected",
    *,
    max_isects: int | None = None,
    gradient_2dgs_carrier: Array | None = None,
    _skip_shN_grad: bool = False,
    _compute_cam_grad: bool = True,
    _means_sh: Array | None = None,
    _skip_isect_tail: bool = False,
    _defer_sh_bwd: bool = False,
    _packed_slots: tuple[Array, int] | None = None,
    _active_sh_degree: Array | None = None,
    _shn_v_gate: tuple[Array, Array] | None = None,
    _skip_aux_outputs: bool = False,
    _skip_median: bool = False,
    _camera_space_normals: bool = False,
    _skip_depth_normal: bool = False,
    _visible_only_projection: bool = False,
    _defer_activation_bwd: bool = False,
    _projection_grad_carriers: tuple[Array, ...] | None = None,
) -> tuple[Array, Array, Array, Array | None, Array, Array, dict[str, Any]]:
    """Differentiable 2D Gaussian Splatting (surfel) rasterization matching gsplat.

    ``backgrounds`` of shape ``[..., C, D]`` hold one value for each color channel, or the depth
    of empty pixels in the depth-only modes. As in gsplat, the hit-distance modes ``"d"``,
    ``"Ed"``, ``"RGB-d"`` and ``"RGB-Ed"`` render the projection depth of ``"D"``, ``"ED"``,
    ``"RGB+D"`` and ``"RGB+ED"``, without normals from depth. The gradient of the median depth
    goes to the surfel whose depth it is.
    """
    means = jnp.asarray(means)
    _means_sh = None if _means_sh is None else jnp.asarray(_means_sh)
    quats = jnp.asarray(quats)
    scales = jnp.asarray(scales)
    opacities = jnp.asarray(opacities)
    if isinstance(colors, tuple):
        colors = (jnp.asarray(colors[0]), jnp.asarray(colors[1]))
    else:
        colors = jnp.asarray(colors)
    viewmats = jnp.asarray(viewmats)
    Ks = jnp.asarray(Ks)

    _validate_render_mode(render_mode)
    has_color = render_mode_has_color(render_mode)
    has_depth = render_mode_has_depth_channel(render_mode)
    if distloss and not has_depth:
        raise ValueError("distloss=True requires a depth render_mode (D, ED, RGB+D, RGB+ED)")

    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    grid = _TileGrid.for_image(width, height, tile_size)

    projection_backend = _tile_backend(means, opacities) if not packed and N > 0 else None
    want_fused_ell_2d = (
        projection_backend is not None
        and means.shape[:-2] == viewmats.shape[:-3] == Ks.shape[:-3]
        and quats.shape[:-2] == means.shape[:-2]
        and scales.shape[:-2] == means.shape[:-2]
        and opacities.shape == (*batch_shape, N)
    )
    vis_only_2d = (
        _visible_only_projection
        and want_fused_ell_2d
        and _defer_sh_bwd
        and C == 1
        and not _compute_cam_grad
        and render_mode in ("RGB", "RGB+D", "RGB+ED")
        and grid.visible_only(projection_backend, means, colors, sh_degree, max_isects)
    )
    defer_act_2d = bool(
        _defer_activation_bwd
        and want_fused_ell_2d
        and C == 1
        and not batch_shape
        and projection_backend == "pallas"
    )
    tile_count_spec_2d: tuple[int, int, int, bool] | None = None
    if want_fused_ell_2d and projection_backend == "pallas" and tile_size <= 16:
        c_dim_2d_est = (
            0
            if not has_color
            else int(colors[0].shape[-1] if isinstance(colors, tuple) else colors.shape[-1])
        )
        feat_cdim_2d_est = c_dim_2d_est + (1 if has_depth else 0)
        tile_count_spec_2d = grid.projection_counts(
            means,
            viewmats,
            B * C,
            pallas=True,
            max_isects=max_isects,
            compact=tile_size == 16 and feat_cdim_2d_est in (2, 3, 4),
            low_pass=True,
        )
    proj_out = fully_fused_projection_2dgs(
        means,
        quats,
        scales,
        viewmats,
        Ks,
        width,
        height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed=packed,
        sparse_grad=sparse_grad,
        _compute_cam_grad=_compute_cam_grad,
        _packed_slots=_packed_slots if packed else None,
        _ell_opacities=(opacities if defer_act_2d else jax.lax.stop_gradient(opacities))
        if want_fused_ell_2d
        else None,
        _ell_include_lp_pad=False,
        _visible_only=vis_only_2d,
        _vis_words=vis_only_2d,
        _defer_activation_bwd=defer_act_2d,
        _tile_count_spec=tile_count_spec_2d,
    )
    vis_words_2d: Array | None = None
    if vis_only_2d:
        *proj_out, vis_words_2d = proj_out
    tile_counts_2d: Array | None = None
    if tile_count_spec_2d is not None:
        *proj_out, tile_counts_2d = proj_out
    # Packed projections prefix their row indices. The dense GPU path can append
    # ellipse data and already activated opacities after the same five outputs.
    if packed:
        batch_ids, camera_ids, gaussian_ids, _indptr, *proj_out = proj_out
    else:
        batch_ids = camera_ids = gaussian_ids = None
    if defer_act_2d:
        *proj_out, proj_opacities = proj_out
    elif packed:
        proj_opacities = opacities.reshape(B, N)[batch_ids, gaussian_ids]
    else:
        proj_opacities = jnp.broadcast_to(opacities[..., None, :], (*batch_shape, C, N))
    if want_fused_ell_2d:
        *proj_out, ellipse_means, ellipse_conics = proj_out
    else:
        ellipse_means = ellipse_conics = None
    radii, means2d, depths, ray_transforms, normals = proj_out

    proj_2d_state: tuple[Array, Array] | None = None
    if (
        _projection_grad_carriers is not None
        and len(_projection_grad_carriers) == 5
        and vis_only_2d
        and defer_act_2d
    ):
        proj_2d_state = (jax.lax.stop_gradient(ray_transforms), jax.lax.stop_gradient(means2d))
        means2d = jax.lax.stop_gradient(means2d) + _projection_grad_carriers[0]
        ray_transforms = jax.lax.stop_gradient(ray_transforms) + _projection_grad_carriers[1]
        proj_opacities = jax.lax.stop_gradient(proj_opacities) + _projection_grad_carriers[2]
        depths = (
            jax.lax.stop_gradient(depths) + _projection_grad_carriers[3]
            if has_depth
            else jax.lax.stop_gradient(depths)
        )
        normals = (
            jax.lax.stop_gradient(normals) + _projection_grad_carriers[4]
            if not _skip_aux_outputs
            else jax.lax.stop_gradient(normals)
        )

    if gradient_2dgs_carrier is None:
        densify = jnp.zeros_like(means2d)
    elif packed:
        densify = gradient_2dgs_carrier.reshape(B, C, N, 2)[batch_ids, camera_ids, gaussian_ids]
    else:
        densify = gradient_2dgs_carrier

    layout = _ProjectionLayout(batch_shape, C, N, packed, batch_ids, camera_ids, gaussian_ids)
    valid_gauss = jnp.all(radii > 0, axis=-1) if sh_degree is not None else None
    mask_sh_grad_2d = (
        vis_only_2d
        and has_color
        and sh_degree is not None
        and projection_backend == "pallas"
        and _use_pallas(depths.dtype)
    )
    pack_sh3_2d = None
    if mask_sh_grad_2d and _shn_v_gate is None and _means_sh is None:
        pack_sh3_2d = _pack_sh3_inputs(
            means,
            viewmats,
            colors,
            sh_degree,
            _active_sh_degree,
            pallas=True,
            is_2dgs=True,
        )
    if pack_sh3_2d is not None:
        assert isinstance(colors, tuple)
        c_eval = colors[0].reshape(1, N, 3)
    else:
        c_eval = _evaluate_colors(
            layout,
            colors,
            sh_degree,
            means if _means_sh is None else _means_sh,
            viewmats,
            radii,
            valid_gauss,
            skip_shN_grad=_skip_shN_grad,
            compute_cam_grad=_compute_cam_grad,
            defer_sh_bwd=_defer_sh_bwd,
            visible_only=vis_only_2d,
            active_sh_degree=_active_sh_degree,
            shn_v_gate=_shn_v_gate,
        )

    # With color and depth, the rasterizer renders depth as one more channel after the colors.
    # It takes the depth values separately so the concatenated features (and the split of their
    # gradient) need not be materialized.
    features = depths[..., None] if has_depth and not has_color else c_eval
    depth_feature = depths if has_color and has_depth else None

    feat_cdim_2d = int(features.shape[-1]) + (0 if depth_feature is None else 1)
    backend = _tile_backend(features, depths)
    can_skip_tail_2d = backend is not None and tile_size <= 16 and feat_cdim_2d <= 64
    lp_inv_sq_2d: float | None = None
    if backend is not None and int(depths.size) > 0:
        lp_inv_sq_2d = float(FILTER_INV_SQUARE_2DGS)
        if ellipse_means is None or ellipse_conics is None:
            if backend == "pallas":
                from .pallas.isect import conics_from_2dgs_pallas as build_conics
            else:
                from .kernels.projection_2dgs import conics_from_2dgs_cute as build_conics
            ellipse_means, ellipse_conics = build_conics(
                jax.lax.stop_gradient(means2d),
                radii,
                jax.lax.stop_gradient(ray_transforms),
                jax.lax.stop_gradient(proj_opacities),
                include_lp_pad=False,
            )
        isect_opa_2d: Array | None = jax.lax.stop_gradient(proj_opacities)
    else:
        ellipse_means = None
        ellipse_conics = None
        isect_opa_2d = None
    can_compact_2d = (
        can_skip_tail_2d and (not packed) and tile_size == 16 and feat_cdim_2d in (2, 3, 4)
    )
    assert can_compact_2d or not vis_only_2d
    tiles = _intersect_tiles(
        grid,
        means2d,
        radii,
        depths,
        layout=layout,
        max_isects=max_isects,
        skip_tail=can_skip_tail_2d,
        compact=can_compact_2d,
        conics=ellipse_conics,
        opacities=isect_opa_2d,
        ellipse_means=ellipse_means,
        low_pass_inv_sq=lp_inv_sq_2d,
        tile_counts=tile_counts_2d,
        count_spec=tile_count_spec_2d,
    )

    skip_median = _skip_median and depth_mode != "median"
    # As in gsplat, the background of a depth-only mode is the depth of empty pixels.
    bg_full = _pad_background(
        backgrounds, int(features.shape[-1]), 0, depth_feature is not None, features.dtype
    )

    (
        render_colors,
        render_alphas,
        render_normals_cam,
        render_distort,
        render_median,
    ) = rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        features,
        proj_opacities,
        normals,
        densify,
        width,
        height,
        tile_size,
        tiles.offsets,
        tiles.flatten_ids,
        backgrounds=bg_full,
        packed=packed,
        absgrad=absgrad,
        distloss=distloss,
        _pair_count=tiles.pair_count,
        _compact_vis=tiles.compact_vis,
        _radii=radii,
        _skip_invisible_zero=bool(
            _defer_sh_bwd
            and (not packed)
            and (not batch_shape)
            and C == 1
            and sh_degree is not None
            and render_mode in ("RGB", "RGB+ED", "RGB+D")
        ),
        _skip_aux_outputs=bool(_skip_aux_outputs and (not has_depth) and render_mode == "RGB"),
        _skip_median=skip_median,
        _depth_feature=depth_feature,
        _vis_words=vis_words_2d,
        _mask_sh_grad=mask_sh_grad_2d,
        _pack_sh3=pack_sh3_2d,
    )
    if has_depth and not skip_median and N > 0:
        if packed:
            image_ids = batch_ids * C + camera_ids
            surfel_depths = jnp.zeros((B * C, N), depths.dtype)
            surfel_depths = surfel_depths.at[image_ids, gaussian_ids].set(depths)
        else:
            surfel_depths = depths.reshape(B * C, N)
        render_median = _median_of_depths(
            render_median.reshape(B * C, height * width), surfel_depths
        ).reshape(render_median.shape)

    render_colors, render_normals, render_normals_from_depth = _finish_geometry(
        render_colors,
        render_alphas,
        render_normals_cam,
        render_median,
        viewmats,
        Ks,
        render_mode=render_mode,
        depth_mode=depth_mode,
        camera_space=_camera_space_normals,
        skip_depth_normal=_skip_depth_normal,
        pallas=backend == "pallas",
    )

    meta: dict[str, Any] = {
        "camera_ids": camera_ids,
        "gaussian_ids": gaussian_ids,
        "radii": radii,
        "means2d": means2d,
        "depths": depths,
        "ray_transforms": ray_transforms,
        "opacities": proj_opacities,
        "normals": normals,
    }
    tiles.add_metadata(
        meta, lazy_tail_mask=not _skip_isect_tail and can_skip_tail_2d, n_entries=int(depths.size)
    )
    meta.update(
        {
            "width": width,
            "height": height,
            "tile_size": tile_size,
            "n_cameras": C,
            "render_distort": render_distort,
            "gradient_2dgs": densify,
        }
    )
    tiles.add_counts(meta)
    if _defer_sh_bwd:
        meta["sh_colors"] = None if mask_sh_grad_2d else c_eval
    if vis_words_2d is not None:
        # Same layout as radii > 0 (one camera): the trainer's Adam tail reads them instead.
        meta["_vis_words"] = vis_words_2d
    if proj_2d_state is not None:
        meta["_projection_2dgs_state"] = proj_2d_state
    return (
        render_colors,
        render_alphas,
        render_normals,
        render_normals_from_depth,
        render_distort,
        render_median,
        meta,
    )


def _finish_geometry(
    render_colors: Array,
    render_alphas: Array,
    render_normals_cam: Array,
    render_median: Array,
    viewmats: Array,
    Ks: Array,
    *,
    render_mode: RenderMode,
    depth_mode: Literal["expected", "median"],
    camera_space: bool,
    skip_depth_normal: bool,
    pallas: bool,
) -> tuple[Array, Array, Array | None]:
    """Normalize depth and return normals in the requested coordinate system."""
    has_depth = render_mode_has_depth(render_mode)
    has_color = render_mode_has_color(render_mode)
    has_exp_depth = render_mode_has_expected_depth(render_mode)
    raw_render_colors = render_colors
    # The Trainer's fused geometry loss reads the raw (alpha-weighted) depth channel and
    # computes the depth normals itself (``skip_depth_normal``).
    if has_exp_depth and not skip_depth_normal:
        depth_ch = raw_render_colors[..., -1:] / jnp.maximum(render_alphas, 1e-10)
        render_colors = (
            jnp.concatenate([raw_render_colors[..., :-1], depth_ch], axis=-1)
            if has_color
            else depth_ch
        )

    render_normals_from_depth = None
    if camera_space:
        # Camera-space mode (the Trainer with fixed viewmats): R is orthogonal, so
        # <R n_cam, R n_depth_cam> == <n_cam, n_depth_cam>; skip the world transforms.
        if has_depth and has_color and not skip_depth_normal:
            depth_for_norm = render_median if depth_mode == "median" else render_colors[..., -1:]
            render_normals_from_depth = depth_to_normal_cam(depth_for_norm, Ks)
            if render_normals_from_depth.ndim > 3 and render_normals_from_depth.shape[0] == 1:
                render_normals_from_depth = render_normals_from_depth[0]
        render_normals = render_normals_cam
    else:
        camtoworlds = _analytic_inv_4x4(viewmats)
        if has_depth and has_color:
            if pallas and raw_render_colors.dtype == jnp.float32:
                from .pallas.post_process import depth_to_normal_pallas

                if depth_mode == "median":
                    render_normals_from_depth = depth_to_normal_pallas(
                        render_median, camtoworlds, Ks
                    )
                else:
                    render_normals_from_depth = depth_to_normal_pallas(
                        raw_render_colors[..., -1:],
                        camtoworlds,
                        Ks,
                        alphas=render_alphas,
                        div_alpha=has_exp_depth,
                    )
            else:
                depth_for_norm = (
                    render_median if depth_mode == "median" else render_colors[..., -1:]
                )
                render_normals_from_depth = depth_to_normal(depth_for_norm, camtoworlds, Ks)
            if render_normals_from_depth.ndim > 3 and render_normals_from_depth.shape[0] == 1:
                render_normals_from_depth = render_normals_from_depth[0]

        # Rotate camera-space rendered normals to world space via elementwise 3x3 matvec
        # (avoids XLA lowering einsum to padded GEMM kernels in both fwd and bwd).
        rot_c2w = camtoworlds[..., :3, :3]
        nx_c = render_normals_cam[..., 0]
        ny_c = render_normals_cam[..., 1]
        nz_c = render_normals_cam[..., 2]
        render_normals = jnp.stack(
            [
                rot_c2w[..., 0, 0][..., None, None] * nx_c
                + rot_c2w[..., 0, 1][..., None, None] * ny_c
                + rot_c2w[..., 0, 2][..., None, None] * nz_c,
                rot_c2w[..., 1, 0][..., None, None] * nx_c
                + rot_c2w[..., 1, 1][..., None, None] * ny_c
                + rot_c2w[..., 1, 2][..., None, None] * nz_c,
                rot_c2w[..., 2, 0][..., None, None] * nx_c
                + rot_c2w[..., 2, 1][..., None, None] * ny_c
                + rot_c2w[..., 2, 2][..., None, None] * nz_c,
            ],
            axis=-1,
        )

    return render_colors, render_normals, render_normals_from_depth


def rasterization_2dgs_inria_wrapper(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array,
    colors: Array,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 100.0,
    eps2d: float = 0.3,
    sh_degree: int | None = None,
    backgrounds: Array | None = None,
    depth_ratio: int = 0,
    packed: bool = False,
    **kwargs: Any,
) -> tuple[Array, Array, Array, Array | None, Array, Array, dict[str, Any]]:
    """API-compatible wrapper delegating to `rasterization_2dgs` (INRIA 2DGS shim)."""
    depth_mode: Literal["expected", "median"] = "median" if depth_ratio >= 0.5 else "expected"
    return rasterization_2dgs(
        means,
        quats,
        scales,
        opacities,
        colors,
        viewmats,
        Ks,
        width,
        height,
        near_plane=near_plane,
        far_plane=far_plane,
        eps2d=eps2d,
        sh_degree=sh_degree,
        backgrounds=backgrounds,
        packed=packed,
        depth_mode=kwargs.pop("depth_mode", depth_mode),
        **kwargs,
    )
