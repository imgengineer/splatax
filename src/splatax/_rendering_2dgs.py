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
    _use_cute,
    _use_pallas,
    fully_fused_projection_2dgs,
    isect_offset_encode,
    isect_tiles,
    rasterize_to_pixels_2dgs,
    spherical_harmonics,
)
from ._rendering_common import (
    RenderMode,
    _analytic_inv_4x4,
    _finalize_isect_meta,
    _gather_packed_sh,
    _normalize_feature_layout,
    render_mode_has_color,
    render_mode_has_depth,
    render_mode_has_expected_depth,
)
from .utils import depth_to_normal, depth_to_normal_cam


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
    """Differentiable 2D Gaussian Splatting (surfel) rasterization matching gsplat."""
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

    has_color = render_mode_has_color(render_mode)
    has_depth = render_mode_has_depth(render_mode)
    has_exp_depth = render_mode_has_expected_depth(render_mode)
    if distloss and not has_depth:
        raise ValueError("distloss=True requires a depth render_mode (D, ED, RGB+D, RGB+ED)")

    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    n_imgs = B * C

    want_fused_ell_2d = (
        (not packed)
        and N > 0
        and (
            (_use_pallas(means.dtype) and _use_pallas(opacities.dtype))
            or (_use_cute(means.dtype) and _use_cute(opacities.dtype))
        )
        and not bool(jax.config.jax_enable_x64)
        and means.shape[:-2] == viewmats.shape[:-3] == Ks.shape[:-3]
        and quats.shape[:-2] == means.shape[:-2]
        and scales.shape[:-2] == means.shape[:-2]
        and opacities.shape == (*batch_shape, N)
    )
    # Fused trainer only. Tile counting gates by radii and, from _COMPACT_VIS_IDS_MIN rows on,
    # depth sorting and AoS packing use compact visible IDs, so the culled rows of the
    # projection and SH outputs (and of their gradients) are never read: skip writing them, and
    # give the zero fill, projection backward and Adam tail 32-row visibility words, not radii.
    vis_only_2d = False
    if _visible_only_projection and want_fused_ell_2d and _defer_sh_bwd:
        if _use_pallas(means.dtype):
            from .pallas.isect import _COMPACT_VIS_IDS_MIN as _vis_min_2d
        else:
            from .kernels.isect import _COMPACT_VIS_IDS_MIN as _vis_min_2d

        vis_only_2d = bool(
            C == 1
            and not batch_shape
            and not _compute_cam_grad
            and tile_size == 16
            and sh_degree is not None
            and render_mode in ("RGB", "RGB+D", "RGB+ED")
            and isinstance(colors, tuple)
            and colors[0].shape[-1] == 3
            and max_isects is not None
            and max_isects > 0
            and N >= _vis_min_2d
            and math.ceil(width / 16) * math.ceil(height / 16) <= 1 << 24
        )
    defer_act_2d = bool(
        _defer_activation_bwd
        and want_fused_ell_2d
        and C == 1
        and not batch_shape
        and _use_pallas(means.dtype)
    )
    tile_count_spec_2d: tuple[int, int, int, bool] | None = None
    if want_fused_ell_2d and _use_pallas(means.dtype) and tile_size <= 16:
        from .pallas.isect import should_use_inline_meta_3dgs

        tw_2d_p = math.ceil(width / tile_size)
        th_2d_p = math.ceil(height / tile_size)
        is_pad_2d_p = (
            max_isects is not None
            or isinstance(means, jax.core.Tracer)
            or isinstance(viewmats, jax.core.Tracer)
        )
        c_dim_2d_est = (
            0
            if not has_color
            else int(colors[0].shape[-1] if isinstance(colors, tuple) else colors.shape[-1])
        )
        feat_cdim_2d_est = c_dim_2d_est + (1 if has_depth else 0)
        can_cmp_2d_est = (
            is_pad_2d_p and (not packed) and tile_size == 16 and feat_cdim_2d_est in (2, 3, 4)
        )
        use_inl_2d = should_use_inline_meta_3dgs(
            B * C * N,
            B * C,
            tw_2d_p,
            th_2d_p,
            sort=True,
            packed=False,
            x64=False,
            use_accutile=True,
            has_lp=True,
            is_padded_call=is_pad_2d_p,
            return_det_perm=False,
            return_compact_vis=can_cmp_2d_est,
        )
        tile_count_spec_2d = (tile_size, tw_2d_p, th_2d_p, use_inl_2d)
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
    fused_ell_m2d_2d: Array | None = None
    fused_ell_con_2d: Array | None = None
    if packed:
        (
            batch_ids,
            camera_ids,
            gaussian_ids,
            _indptr,
            radii,
            means2d,
            depths,
            ray_transforms,
            normals,
        ) = proj_out
        proj_opacities = opacities.reshape(B, N)[batch_ids, gaussian_ids]
    else:
        batch_ids = camera_ids = gaussian_ids = None
        if defer_act_2d:
            (
                radii,
                means2d,
                depths,
                ray_transforms,
                normals,
                fused_ell_m2d_2d,
                fused_ell_con_2d,
                proj_opacities,
            ) = proj_out
        elif want_fused_ell_2d:
            (
                radii,
                means2d,
                depths,
                ray_transforms,
                normals,
                fused_ell_m2d_2d,
                fused_ell_con_2d,
            ) = proj_out
            proj_opacities = jnp.broadcast_to(opacities[..., None, :], (*batch_shape, C, N))
        else:
            radii, means2d, depths, ray_transforms, normals = proj_out
            proj_opacities = jnp.broadcast_to(opacities[..., None, :], (*batch_shape, C, N))

    proj_2d_state: tuple[Array, Array] | None = None
    if (
        _projection_grad_carriers is not None
        and len(_projection_grad_carriers) == 5
        and vis_only_2d
        and defer_act_2d
        and not packed
        and _use_pallas(means.dtype)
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

    if gradient_2dgs_carrier is not None:
        densify = (
            gradient_2dgs_carrier.reshape(B, C, N, 2)[batch_ids, camera_ids, gaussian_ids]
            if (
                packed
                and batch_ids is not None
                and camera_ids is not None
                and gaussian_ids is not None
            )
            else gradient_2dgs_carrier
        )
    else:
        densify = jnp.zeros_like(means2d)

    valid_gauss = jnp.all(radii > 0, axis=-1)
    pack_sh3_2d: tuple[Array, Array, Array, Array] | None = None
    mask_sh_grad_2d = False
    if (
        vis_only_2d
        and has_color
        and sh_degree is not None
        and _use_pallas(means.dtype)
        and _use_pallas(depths.dtype)
        and not bool(jax.config.jax_enable_x64)
    ):
        mask_sh_grad_2d = True
        if (
            sh_degree == 3
            and _shn_v_gate is None
            and _means_sh is None
            and isinstance(colors, tuple)
            and colors[0].shape == (N, 1, 3)
            and colors[1].shape == (N, 15, 3)
            and means.dtype == colors[0].dtype == colors[1].dtype == jnp.float32
        ):
            from .pallas._mgpu import _is_blackwell

            if _is_blackwell():
                act_deg_arr = (
                    jnp.asarray(_active_sh_degree, dtype=jnp.int32).reshape(1)
                    if _active_sh_degree is not None
                    else jnp.full((1,), 3, dtype=jnp.int32)
                )
                pack_sh3_2d = (
                    means.reshape(-1),
                    viewmats.astype(jnp.float32).reshape(-1),
                    colors[1].reshape(-1),
                    act_deg_arr,
                )
    if pack_sh3_2d is not None:
        assert isinstance(colors, tuple)
        c_eval = colors[0].reshape(1, N, 3)
    elif sh_degree is not None:
        sh_coeffs_2d: Any = (
            _gather_packed_sh(colors, batch_shape, C, N, batch_ids, camera_ids, gaussian_ids)
            if (packed and gaussian_ids is not None)
            else colors
        )
        c_eval = spherical_harmonics(
            sh_degree,
            means if _means_sh is None else _means_sh,
            viewmats,
            sh_coeffs_2d,
            masks=valid_gauss,
            batch_ids=batch_ids,
            camera_ids=camera_ids,
            gaussian_ids=gaussian_ids,
            clamp_rgb=True,
            _skip_shN_grad=_skip_shN_grad,
            _compute_cam_grad=_compute_cam_grad,
            _defer_bwd=_defer_sh_bwd,
            _visible_only=vis_only_2d,
            _radii_mask=None if packed else radii,
            _active_sh_degree=_active_sh_degree,
            _shn_v_gate=_shn_v_gate,
        )
    else:
        c_eval = _normalize_feature_layout(
            colors, batch_shape, C, N, packed, batch_ids, camera_ids, gaussian_ids
        )

    # With color and depth, the rasterizer renders depth as one more channel after the colors.
    # It takes the depth values separately so the concatenated features (and the split of their
    # gradient) need not be materialized.
    depth_feature: Array | None = None
    if has_color and has_depth:
        features = c_eval
        depth_feature = depths
    elif has_depth:
        features = depths[..., None]
    else:
        features = c_eval

    tile_width = math.ceil(width / tile_size)
    tile_height = math.ceil(height / tile_size)
    feat_cdim_2d = int(features.shape[-1]) + (0 if depth_feature is None else 1)
    use_pallas_2d = (
        _use_pallas(features.dtype)
        and _use_pallas(depths.dtype)
        and not bool(jax.config.jax_enable_x64)
    )
    use_cute_2d = (
        _use_cute(features.dtype)
        and _use_cute(depths.dtype)
        and not bool(jax.config.jax_enable_x64)
    )
    can_skip_tail_2d = (
        (use_pallas_2d or use_cute_2d)
        and tile_size <= 16
        and feat_cdim_2d <= 64
        and not bool(jax.config.jax_enable_x64)
    )
    lp_inv_sq_2d: float | None = None
    if (use_pallas_2d or use_cute_2d) and int(depths.size) > 0:
        lp_inv_sq_2d = float(FILTER_INV_SQUARE_2DGS)
        if fused_ell_m2d_2d is not None and fused_ell_con_2d is not None:
            isect_ell_m2d_2d, isect_con_2d = fused_ell_m2d_2d, fused_ell_con_2d
        elif use_pallas_2d:
            from .pallas.isect import conics_from_2dgs_pallas

            isect_ell_m2d_2d, isect_con_2d = conics_from_2dgs_pallas(
                jax.lax.stop_gradient(means2d),
                radii,
                jax.lax.stop_gradient(ray_transforms),
                jax.lax.stop_gradient(proj_opacities),
                include_lp_pad=False,
            )
        else:
            from .kernels.projection_2dgs import conics_from_2dgs_cute

            isect_ell_m2d_2d, isect_con_2d = conics_from_2dgs_cute(
                jax.lax.stop_gradient(means2d),
                radii,
                jax.lax.stop_gradient(ray_transforms),
                jax.lax.stop_gradient(proj_opacities),
                include_lp_pad=False,
            )
        isect_opa_2d: Array | None = jax.lax.stop_gradient(proj_opacities)
    else:
        isect_ell_m2d_2d = None
        isect_con_2d = None
        isect_opa_2d = None
    can_compact_2d = (
        can_skip_tail_2d
        and (use_pallas_2d or use_cute_2d)
        and (not packed)
        and tile_size == 16
        and feat_cdim_2d in (2, 3, 4)
    )
    assert can_compact_2d or not vis_only_2d
    isect_res_2d = isect_tiles(
        jax.lax.stop_gradient(means2d),
        radii,
        jax.lax.stop_gradient(depths),
        tile_size,
        tile_width,
        tile_height,
        sort=True,
        packed=packed,
        n_images=n_imgs if packed else None,
        image_ids=(batch_ids * C + camera_ids) if packed else None,
        gaussian_ids=gaussian_ids,
        conics=isect_con_2d,
        opacities=isect_opa_2d,
        max_isects=max_isects,
        _skip_tail=can_skip_tail_2d,
        _return_pair_count=True,
        _return_overflow=True,
        _return_compact_vis=can_compact_2d,
        _ell_means2d=isect_ell_m2d_2d,
        _lp_filter_inv_sq=lp_inv_sq_2d,
        _precomputed_counts=(
            (tile_counts_2d, tile_count_spec_2d[3])
            if (tile_counts_2d is not None and tile_count_spec_2d is not None)
            else None
        ),
    )
    compact_vis_2d = None
    if can_compact_2d:
        *isect_res_2d, compact_vis_2d = isect_res_2d
    (
        tiles_per_gauss,
        isect_ids,
        flatten_ids,
        pair_count_2d,
        isect_required,
        isect_overflow,
    ) = isect_res_2d
    isect_offsets = isect_offset_encode(
        isect_ids, n_imgs, tile_width, tile_height, _pair_count=pair_count_2d
    ).reshape(*batch_shape, C, tile_height, tile_width)

    bg_full = None
    if backgrounds is not None:
        bg_arr = jnp.asarray(backgrounds, dtype=features.dtype)
        if bg_arr.shape[-1] < feat_cdim_2d:
            pad_ch = feat_cdim_2d - bg_arr.shape[-1]
            bg_full = jnp.concatenate(
                [bg_arr, jnp.zeros((*bg_arr.shape[:-1], pad_ch), dtype=bg_arr.dtype)], axis=-1
            )
        else:
            bg_full = bg_arr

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
        isect_offsets,
        flatten_ids,
        backgrounds=bg_full,
        packed=packed,
        absgrad=absgrad,
        distloss=distloss,
        _pair_count=pair_count_2d,
        _compact_vis=compact_vis_2d,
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
        _skip_median=bool(_skip_median and depth_mode != "median"),
        _depth_feature=depth_feature,
        _vis_words=vis_words_2d,
        _mask_sh_grad=mask_sh_grad_2d,
        _pack_sh3=pack_sh3_2d,
    )

    raw_render_colors = render_colors
    # The Trainer's fused geometry loss reads the raw (alpha-weighted) depth channel and
    # computes the depth normals itself (``_skip_depth_normal``).
    if has_exp_depth and not _skip_depth_normal:
        depth_ch = raw_render_colors[..., -1:] / jnp.maximum(render_alphas, 1e-10)
        render_colors = (
            jnp.concatenate([raw_render_colors[..., :-1], depth_ch], axis=-1)
            if has_color
            else depth_ch
        )

    render_normals_from_depth = None
    if _camera_space_normals:
        # Camera-space mode (the Trainer with fixed viewmats): R is orthogonal, so
        # <R n_cam, R n_depth_cam> == <n_cam, n_depth_cam>; skip the world transforms.
        if has_depth and has_color and not _skip_depth_normal:
            depth_for_norm = render_median if depth_mode == "median" else render_colors[..., -1:]
            render_normals_from_depth = depth_to_normal_cam(depth_for_norm, Ks)
            if render_normals_from_depth.ndim > 3 and render_normals_from_depth.shape[0] == 1:
                render_normals_from_depth = render_normals_from_depth[0]
        render_normals = render_normals_cam
    else:
        camtoworlds = _analytic_inv_4x4(viewmats)
        if has_depth and has_color:
            if use_pallas_2d and raw_render_colors.dtype == jnp.float32:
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

    meta_isect_ids, meta_flatten_ids = _finalize_isect_meta(
        isect_ids,
        flatten_ids,
        pair_count_2d,
        lazy_tail_mask=(not _skip_isect_tail) and can_skip_tail_2d,
        compact_vis=compact_vis_2d,
        n_entries=int(depths.size),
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
        "tile_width": tile_width,
        "tile_height": tile_height,
        "tiles_per_gauss": tiles_per_gauss,
        "isect_ids": meta_isect_ids,
        "flatten_ids": meta_flatten_ids,
        "isect_offsets": isect_offsets,
        "width": width,
        "height": height,
        "tile_size": tile_size,
        "n_cameras": C,
        "render_distort": render_distort,
        "gradient_2dgs": densify,
    }
    if pair_count_2d is not None:
        meta["pair_count"] = pair_count_2d
    meta["max_isects_required"] = isect_required[0]
    meta["isect_overflow"] = isect_overflow[0]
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
        packed=False,
        depth_mode=kwargs.pop("depth_mode", depth_mode),
        **kwargs,
    )
