# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""High-level rendering entrypoints matching gsplat.rendering 1:1."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ._cameras import (
    CameraModel,
    ExternalDistortionModelParameters,
    FThetaCameraDistortionParameters,
    RollingShutterType,
    UnscentedTransformParameters,
)
from ._lidar import RowOffsetStructuredSpinningLidarModelParametersExt
from ._ops import (
    _use_cute,
    _use_pallas,
    isect_offset_encode,
    isect_tiles,
    isect_tiles_lidar,
    rasterize_to_pixels,
    rasterize_to_pixels_eval3d_extra,
)
from ._rendering_2dgs import rasterization_2dgs, rasterization_2dgs_inria_wrapper
from ._rendering_common import (
    RasterizeMode,
    RendererConfig,
    RendererConfig_MixedBatch,
    RendererConfig_ParallelBatch,
    RenderMode,
    _assemble_render_features,
    _finalize_isect_meta,
    _gather_packed_sh as _gather_packed_sh,
    _normalize_feature_layout as _normalize_feature_layout,
    _pad_background,
    _project_gaussians,
    _resolve_distributed_axis,
    _scatter_distributed_dense,
    _slice_rendered_outputs,
    _validate_rasterization_args,
    _validate_renderer_config,
    render_mode_has_color,
    render_mode_has_depth,
    render_mode_has_depth_channel,
    render_mode_has_expected_depth,
    render_mode_has_hit_distance,
    render_mode_has_only_color,
    render_mode_has_only_depth_channel,
)
from .profile import capture_inputs
from .trace import trace_function


@trace_function("render")
@capture_inputs(envvar="GSPLAT_INPUT_CAPTURE_RASTERIZATION")
def rasterization(
    means: Array,
    quats: Array | None,
    scales: Array | None,
    opacities: Array,
    colors: Array | None,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    sh_degree: int | None = None,
    packed: bool = True,
    tile_size: int | None = None,
    backgrounds: Array | None = None,
    render_mode: RenderMode = "RGB",
    sparse_grad: bool = False,
    absgrad: bool = False,
    rasterize_mode: RasterizeMode = "classic",
    channel_chunk: int = 32,
    distributed: bool = False,
    camera_model: CameraModel = "pinhole",
    segmented: bool = False,
    covars: Array | None = None,
    with_ut: bool = False,
    with_eval3d: bool = False,
    return_normals: bool = False,
    global_z_order: bool = True,
    rays: Array | None = None,
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    viewmats_rs: Array | None = None,
    ut_params: UnscentedTransformParameters | None = None,
    extra_signals: Array | None = None,
    extra_signals_sh_degree: int | None = None,
    renderer_config: RendererConfig | None = None,
    *,
    max_isects: int | None = None,
    means2d_grad_carrier: Array | None = None,
    distributed_axis_name: str | None = None,
    deterministic: bool = False,
    _skip_shN_grad: bool = False,
    _compute_cam_grad: bool = True,
    _has_alpha_grad: bool = True,
    _visible_only_projection: bool = False,
    _projection_grad_carriers: tuple[Array, ...] | None = None,
    _defer_activation_bwd: bool = False,
    _means_sh: Array | None = None,
    _skip_isect_tail: bool = False,
    _defer_sh_bwd: bool = False,
    _packed_slots: tuple[Array, int] | None = None,
    _active_sh_degree: Array | None = None,
    _shn_v_gate: tuple[Array, Array] | None = None,
) -> tuple[Array, Array, dict[str, Any]]:
    """Differentiable 3D Gaussian Splatting / 3DGUT rasterization matching gsplat.rasterization.

    ``deterministic=True`` (a splatax extension) makes the gradients bitwise reproducible: the
    3DGS backward adds each Gaussian's per-tile gradients in a fixed order instead of with float
    atomics. It renders the cameras of one scene per call and raises ``NotImplementedError`` for
    leading batch dimensions, 3DGUT, sparse gradients and the distributed path.
    """
    means = jnp.asarray(means)
    _means_sh = None if _means_sh is None else jnp.asarray(_means_sh)
    viewmats = jnp.asarray(viewmats)
    Ks = jnp.asarray(Ks)
    opacities = jnp.asarray(opacities)
    quats = None if quats is None else jnp.asarray(quats)
    scales = None if scales is None else jnp.asarray(scales)
    if colors is not None:
        colors = (
            (jnp.asarray(colors[0]), jnp.asarray(colors[1]))
            if isinstance(colors, tuple)
            else jnp.asarray(colors)
        )
    extra_signals = None if extra_signals is None else jnp.asarray(extra_signals)

    if lidar_coeffs is not None:
        width = lidar_coeffs.n_columns
        height = lidar_coeffs.n_rows

    rc = RendererConfig_MixedBatch() if renderer_config is None else renderer_config
    rc_type = _validate_renderer_config(rc)
    resolved_tile_size = _validate_rasterization_args(
        means=means,
        width=width,
        height=height,
        tile_size=tile_size,
        packed=packed,
        sparse_grad=sparse_grad,
        rasterize_mode=rasterize_mode,
        render_mode=render_mode,
        distributed=distributed,
        camera_model=camera_model,
        covars=covars,
        with_ut=with_ut,
        with_eval3d=with_eval3d,
        return_normals=return_normals,
        global_z_order=global_z_order,
        rays=rays,
        radial_coeffs=radial_coeffs,
        tangential_coeffs=tangential_coeffs,
        thin_prism_coeffs=thin_prism_coeffs,
        lidar_coeffs=lidar_coeffs,
        external_distortion_coeffs=external_distortion_coeffs,
        rolling_shutter=rolling_shutter,
        viewmats_rs=viewmats_rs,
        rc=rc,
    )

    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    local_C = int(viewmats.shape[-3])
    C = local_C
    n_imgs = B * local_C
    calc_comp = rasterize_mode == "antialiased"
    if deterministic:
        # A batch of scenes, 3DGUT, sparse gradients and the distributed path accumulate
        # gradients with float atomics outside the 3DGS rasterizer.
        unsupported = [
            name
            for name, on in (
                ("with_ut", with_ut),
                ("with_eval3d", with_eval3d),
                ("sparse_grad", sparse_grad),
                ("distributed", distributed),
            )
            if on
        ]
        if unsupported or B != 1:
            raise NotImplementedError(
                "rasterization(deterministic=True) renders the cameras of one scene per call, "
                "without leading batch dimensions, with_ut, with_eval3d, sparse_grad or "
                f"distributed; got batch shape {tuple(batch_shape)}"
                + (f" and {', '.join(unsupported)}" if unsupported else "")
            )
        channel_chunk = min(channel_chunk, 8)  # every chunk takes the fused 3DGS backward

    # Seam A (distributed): all-gather cameras across ranks
    dist_axis: str | None = None
    world_size = 1
    proj_viewmats, proj_Ks, effective_packed = viewmats, Ks, packed
    if distributed:
        dist_axis, world_size = _resolve_distributed_axis(distributed_axis_name)
        if world_size > 1 and dist_axis is not None:
            proj_viewmats = jax.lax.all_gather(viewmats, axis_name=dist_axis, tiled=True)
            proj_Ks = jax.lax.all_gather(Ks, axis_name=dist_axis, tiled=True)
            C = int(proj_viewmats.shape[-3])
            effective_packed = False

    compact_layout = resolved_tile_size == 16 and not (
        effective_packed or with_ut or with_eval3d or deterministic
    )
    # The fused SH trainer supplies FP32 RGB. Only skip writes when both depth sorting
    # and AoS packing use compact visible IDs; a dense depth sort reads every row.
    visible_only = False
    if _visible_only_projection and _defer_sh_bwd and compact_layout:
        _vis_min: int | None = None
        if _use_pallas(means.dtype):
            from .pallas.isect import _COMPACT_VIS_IDS_MIN as _vis_min
        elif _use_cute(means.dtype):
            from .kernels.isect import _COMPACT_VIS_IDS_MIN as _vis_min

        if _vis_min is not None:
            visible_only = (
                C == 1
                and not (batch_shape or distributed or jax.config.jax_enable_x64)
                and not (_compute_cam_grad or _has_alpha_grad)
                and sh_degree is not None
                and render_mode == "RGB"
                and isinstance(colors, tuple)
                and colors[0].shape[-1] == 3
                and extra_signals is None
                and channel_chunk >= 3
                and lidar_coeffs is None
                and not segmented
                and max_isects is not None
                and max_isects > 0
                and N >= _vis_min
                and math.ceil(width / 16) * math.ceil(height / 16) <= 1 << 24
            )

    if not (
        visible_only
        and _defer_activation_bwd
        and means2d_grad_carrier is not None
        and camera_model == "pinhole"
        and (
            not absgrad
            or (_projection_grad_carriers is not None and len(_projection_grad_carriers) == 3)
        )
    ):
        _projection_grad_carriers = None

    # Only the fused trainer can consume dL/dRGB directly through SH0. Defer the
    # SH3 forward until the tile scan has identified the rows needed by the rasterizer.
    pack_sh3 = None
    if (
        visible_only
        and sh_degree == 3
        and _shn_v_gate is None
        and _means_sh is None
        and isinstance(colors, tuple)
        and colors[0].shape == (N, 1, 3)
        and colors[1].shape == (N, 15, 3)
        and means.dtype == colors[0].dtype == colors[1].dtype == jnp.float32
    ):
        if _use_pallas(means.dtype) and _active_sh_degree is not None:
            from .pallas._mgpu import _is_blackwell

            if _is_blackwell():
                pack_sh3 = (
                    means.reshape(-1),
                    proj_viewmats.astype(jnp.float32).reshape(-1),
                    colors[1].reshape(-1),
                    jnp.asarray(_active_sh_degree, dtype=jnp.int32).reshape(1),
                )
        elif _use_cute(means.dtype):
            act_deg_arr = (
                jnp.asarray(_active_sh_degree, dtype=jnp.int32).reshape(1)
                if _active_sh_degree is not None
                else jnp.full((1,), 3, dtype=jnp.int32)
            )
            pack_sh3 = (
                means.reshape(-1),
                proj_viewmats.astype(jnp.float32).reshape(-1),
                colors[1].reshape(-1),
                act_deg_arr,
            )

    tile_count_spec: tuple[int, int, int, bool] | None = None
    _tc_pallas = _use_pallas(means.dtype)
    _tc_cute = (not _tc_pallas) and _use_cute(means.dtype)
    if (
        not with_ut
        and not effective_packed
        and not distributed
        and lidar_coeffs is None
        and camera_model in ("pinhole", "ortho")
        and (_tc_pallas or _tc_cute)
        and not bool(jax.config.jax_enable_x64)
        and B * C * N > 0
        and means.shape[:-2] == proj_viewmats.shape[:-3] == proj_Ks.shape[:-3]
    ):
        tw_proj = math.ceil(width / resolved_tile_size)
        th_proj = math.ceil(height / resolved_tile_size)
        if _tc_pallas:
            from .pallas.isect import should_use_inline_meta_3dgs

            use_inl_proj = should_use_inline_meta_3dgs(
                B * C * N,
                B * C,
                tw_proj,
                th_proj,
                sort=True,
                packed=False,
                x64=False,
                is_padded_call=(
                    max_isects is not None
                    or isinstance(means, jax.core.Tracer)
                    or isinstance(viewmats, jax.core.Tracer)
                ),
                return_det_perm=deterministic,
                return_compact_vis=compact_layout,
            )
        else:
            from .kernels.isect import should_use_inline_meta_3dgs_cute

            use_inl_proj = should_use_inline_meta_3dgs_cute(
                B * C * N,
                B * C,
                tw_proj,
                th_proj,
                sort=True,
                packed=False,
                x64=False,
            )
        tile_count_spec = (resolved_tile_size, tw_proj, th_proj, use_inl_proj)

    def _project_and_assemble(
        vms,
        ks,
        vms_rs,
        carrier,
        cols,
        extras,
        n_cams: int,
        slots_arg: tuple[Array, int] | None,
    ):
        # 1. Projection
        proj = _project_gaussians(
            means=means,
            quats=quats,
            scales=scales,
            covars=covars,
            opacities=opacities,
            proj_viewmats=vms,
            proj_Ks=ks,
            width=width,
            height=height,
            batch_shape=batch_shape,
            B=B,
            C=n_cams,
            N=N,
            eps2d=eps2d,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            effective_packed=effective_packed,
            sparse_grad=sparse_grad,
            calc_comp=calc_comp,
            camera_model=camera_model,
            with_ut=with_ut,
            ut_params=ut_params,
            radial_coeffs=radial_coeffs,
            tangential_coeffs=tangential_coeffs,
            thin_prism_coeffs=thin_prism_coeffs,
            ftheta_coeffs=ftheta_coeffs,
            lidar_coeffs=lidar_coeffs,
            external_distortion_coeffs=external_distortion_coeffs,
            rolling_shutter=rolling_shutter,
            viewmats_rs=vms_rs,
            global_z_order=global_z_order,
            absgrad=absgrad,
            means2d_grad_carrier=carrier,
            compute_cam_grad=_compute_cam_grad,
            visible_only=visible_only,
            defer_activation_bwd=_defer_activation_bwd,
            projection_grad_carriers=_projection_grad_carriers,
            packed_slots=slots_arg,
            tile_count_spec=tile_count_spec,
        )
        b_ids, c_ids, g_ids, cam_radii, _, cam_depths = proj[:6]

        # 2. Feature assembly
        if pack_sh3 is not None:
            return proj, (cols[0].reshape(1, N, 3), 3, 0)
        feats = _assemble_render_features(
            means=(means if _means_sh is None else _means_sh),
            proj_viewmats=vms,
            viewmats_rs=vms_rs,
            colors=cols,
            sh_degree=sh_degree,
            extra_signals=extras,
            extra_signals_sh_degree=extra_signals_sh_degree,
            depths=cam_depths,
            valid_gauss=jnp.all(cam_radii > 0, axis=-1),
            render_mode=render_mode,
            batch_shape=batch_shape,
            C=n_cams,
            N=N,
            effective_packed=effective_packed,
            batch_ids=b_ids,
            camera_ids=c_ids,
            gaussian_ids=g_ids,
            skip_shN_grad=_skip_shN_grad,
            compute_cam_grad=_compute_cam_grad,
            defer_sh_bwd=_defer_sh_bwd,
            visible_only=visible_only,
            radii=cam_radii,
            active_sh_degree=_active_sh_degree,
            shn_v_gate=_shn_v_gate,
        )
        return proj, feats

    if deterministic and C > 1:
        # The projection and SH backward passes add a Gaussian's gradients from the cameras of
        # one call with atomics. Projecting and shading each camera in a call of its own leaves
        # one term per Gaussian there, and autodiff adds the cameras' terms in a fixed order.
        cam_ax = len(batch_shape)  # camera axis of the dense arrays (one scene: B == 1)

        def _cam(x, c: int, ndim: int):
            """Camera ``c`` of ``x`` when ``x`` has a camera axis, i.e. ``ndim`` dimensions."""
            if x is None:
                return None
            if isinstance(x, tuple):
                return tuple(_cam(e, c, ndim) for e in x)
            return jax.lax.slice_in_dim(x, c, c + 1, axis=cam_ax) if x.ndim == ndim else x

        carrier_all = (
            None
            if means2d_grad_carrier is None
            else jnp.asarray(means2d_grad_carrier).reshape(*batch_shape, C, N, 2)
        )
        col_ndim = cam_ax + (4 if sh_degree is not None else 3)
        ext_ndim = cam_ax + (4 if extra_signals_sh_degree is not None else 3)

        def _cam_slots(c: int) -> tuple[Array, int] | None:
            if _packed_slots is None:
                return None
            slots_all, cap_all = _packed_slots
            base = jnp.int32(0) if c == 0 else slots_all[c * N - 1]
            return (slots_all[c * N : (c + 1) * N] - base, min(int(cap_all), N))

        parts = [
            _project_and_assemble(
                _cam(proj_viewmats, c, cam_ax + 3),
                _cam(proj_Ks, c, cam_ax + 3),
                _cam(viewmats_rs, c, cam_ax + 3),
                _cam(carrier_all, c, cam_ax + 3),
                _cam(colors, c, col_ndim),
                _cam(extra_signals, c, ext_ndim),
                1,
                _cam_slots(c),
            )
            for c in range(C)
        ]
        # Packed outputs list each camera's entries in turn, as one call orders them for B == 1.
        cat_ax = 0 if effective_packed else cam_ax
        proj_out = [
            None if p0 is None else jnp.concatenate([p[i] for p, _ in parts], axis=cat_ax)
            for i, p0 in enumerate(parts[0][0])
        ]
        if effective_packed:
            proj_out[1] = jnp.concatenate([p[1] + c for c, (p, _) in enumerate(parts)])
        features = jnp.concatenate([f[0] for _, f in parts], axis=cat_ax)
        color_dim, extra_dim = parts[0][1][1:]
    else:
        proj_out, (features, color_dim, extra_dim) = _project_and_assemble(
            proj_viewmats,
            proj_Ks,
            viewmats_rs,
            means2d_grad_carrier,
            colors,
            extra_signals,
            C,
            _packed_slots,
        )
    (
        batch_ids,
        camera_ids,
        gaussian_ids,
        radii,
        means2d,
        depths,
        conics,
        proj_opacities,
        abs_carrier,
        tile_counts,
        vis_words,
    ) = proj_out
    total_ch = int(features.shape[-1])
    # Compact RGB training already has the clamped colors in rasterizer shared memory.
    # Apply their derivative there so the dense RGB array can die after packing.
    sh_colors = (
        (features if color_dim == total_ch else features[..., :color_dim])
        if _defer_sh_bwd and not visible_only
        else None
    )

    # Capture rank-local pre-scatter metadata (matches gsplat's Rendering.cpp)
    meta_n_cameras = C
    meta_radii, meta_means2d, meta_depths, meta_conics, meta_opacities = (
        radii,
        means2d,
        depths,
        conics,
        proj_opacities,
    )

    if visible_only:
        # The trainer never requests these fields; XLA drops the masks in a compiled step.
        assert (
            radii is not None
            and means2d is not None
            and depths is not None
            and conics is not None
            and proj_opacities is not None
        )
        visible = (radii[..., 0] > 0) & (radii[..., 1] > 0)
        meta_means2d = jnp.where(visible[..., None], means2d, 0.0)
        meta_depths = jnp.where(visible, depths, 0.0)
        meta_conics = jnp.where(visible[..., None], conics, 0.0)
        if _defer_activation_bwd or calc_comp:
            meta_opacities = jnp.where(visible, proj_opacities, 0.0)

    # Seam B (distributed): all-to-all scatter projected Gaussians to camera-owning ranks
    if distributed and world_size > 1 and dist_axis is not None:
        radii = _scatter_distributed_dense(radii, world_size, local_C, N, dist_axis)
        means2d = _scatter_distributed_dense(means2d, world_size, local_C, N, dist_axis)
        depths = _scatter_distributed_dense(depths, world_size, local_C, N, dist_axis)
        conics = _scatter_distributed_dense(conics, world_size, local_C, N, dist_axis)
        proj_opacities = _scatter_distributed_dense(
            proj_opacities, world_size, local_C, N, dist_axis
        )
        features = _scatter_distributed_dense(features, world_size, local_C, N, dist_axis)
        if abs_carrier is not None:
            abs_carrier = _scatter_distributed_dense(abs_carrier, world_size, local_C, N, dist_axis)
        C = local_C

    assert depths is not None
    bg_full = _pad_background(backgrounds, total_ch, features.dtype)

    # 3. Tile intersection & offset encoding
    pair_count: Array | None = None
    det_perm = None  # deterministic row layout of the pairs, when the isect backend provides it
    compact_vis_3d = None  # optional (vis_order, vis_count) for compacted Pallas rasterization
    if lidar_coeffs is not None:
        tile_width = lidar_coeffs.tiling.n_bins_azimuth
        tile_height = lidar_coeffs.tiling.n_bins_elevation
        (
            tiles_per_gauss,
            isect_ids,
            flatten_ids,
            pair_count,
            isect_required,
            isect_overflow,
        ) = isect_tiles_lidar(
            lidar_coeffs,
            jax.lax.stop_gradient(means2d),
            radii,
            jax.lax.stop_gradient(depths),
            sort=True,
            segmented=segmented,
            packed=effective_packed,
            n_images=n_imgs if effective_packed else None,
            image_ids=(
                (batch_ids * C + camera_ids)
                if (effective_packed and batch_ids is not None and camera_ids is not None)
                else None
            ),
            gaussian_ids=gaussian_ids,
            max_isects=max_isects,
            _return_pair_count=True,
            _return_overflow=True,
        )
        can_skip_tail = False
    else:
        tile_width = math.ceil(width / resolved_tile_size)
        tile_height = math.ceil(height / resolved_tile_size)
        use_pallas_3d = (
            _use_pallas(features.dtype)
            and _use_pallas(depths.dtype)
            and not bool(jax.config.jax_enable_x64)
        )
        use_cute_3d = (
            (not use_pallas_3d)
            and _use_cute(features.dtype)
            and _use_cute(depths.dtype)
            and not bool(jax.config.jax_enable_x64)
        )
        can_skip_tail = (
            (use_pallas_3d or use_cute_3d)
            and resolved_tile_size <= 16
            and min(total_ch, channel_chunk) <= 64
            and not bool(jax.config.jax_enable_x64)
            and (not with_eval3d or N > 0)
        )
        can_compact_3d = (
            can_skip_tail
            and compact_layout
            and total_ch <= channel_chunk
            and (
                (use_pallas_3d and total_ch in (1, 3, 5, 6, 7))
                or (use_cute_3d and total_ch in (3, 4))
            )
        )
        use_ut_pinhole_ell = (
            with_ut
            and with_eval3d
            and not effective_packed
            and not distributed
            and quats is not None
            and scales is not None
            and camera_model == "pinhole"
            and radial_coeffs is None
            and tangential_coeffs is None
            and thin_prism_coeffs is None
            and external_distortion_coeffs is None
            and rolling_shutter == RollingShutterType.GLOBAL
            and viewmats_rs is None
            and rays is None
            and not bool(jax.config.jax_enable_x64)
            and _use_pallas(means.dtype)
            and _use_pallas(depths.dtype)
            and N > 0
        )
        isect_ell_m2d: Array | None = None
        if use_ut_pinhole_ell:
            from .pallas.isect import conics_from_3dgut_pinhole_pallas

            isect_ell_m2d, isect_con = conics_from_3dgut_pinhole_pallas(
                jax.lax.stop_gradient(means),
                jax.lax.stop_gradient(quats),
                jax.lax.stop_gradient(scales),
                jax.lax.stop_gradient(proj_viewmats),
                jax.lax.stop_gradient(proj_Ks),
                jax.lax.stop_gradient(means2d),
                radii,
                jax.lax.stop_gradient(proj_opacities),
            )
            isect_opa: Array | None = jax.lax.stop_gradient(proj_opacities)
        elif with_ut:
            isect_con = None
            isect_opa = None
        else:
            isect_con = jax.lax.stop_gradient(conics)
            isect_opa = jax.lax.stop_gradient(proj_opacities)
        isect_res = isect_tiles(
            jax.lax.stop_gradient(means2d),
            radii,
            jax.lax.stop_gradient(depths),
            resolved_tile_size,
            tile_width,
            tile_height,
            sort=True,
            segmented=segmented,
            packed=effective_packed,
            n_images=n_imgs if effective_packed else None,
            image_ids=(
                (batch_ids * C + camera_ids)
                if (effective_packed and batch_ids is not None and camera_ids is not None)
                else None
            ),
            gaussian_ids=gaussian_ids,
            conics=isect_con,
            opacities=isect_opa,
            max_isects=max_isects,
            _skip_tail=can_skip_tail,
            _return_pair_count=True,
            _return_overflow=True,
            _return_det_perm=deterministic,
            _return_compact_vis=can_compact_3d,
            _ell_means2d=isect_ell_m2d,
            _precomputed_counts=(
                (tile_counts, tile_count_spec[3])
                if (tile_counts is not None and tile_count_spec is not None)
                else None
            ),
        )
        compact_vis_3d = None
        if can_compact_3d:
            *isect_res, compact_vis_3d = isect_res
        if deterministic:
            *isect_res, det_perm = isect_res
        (
            tiles_per_gauss,
            isect_ids,
            flatten_ids,
            pair_count,
            isect_required,
            isect_overflow,
        ) = isect_res

    isect_offsets = isect_offset_encode(
        isect_ids, n_imgs, tile_width, tile_height, _pair_count=pair_count
    ).reshape(*batch_shape, C, tile_height, tile_width)

    # 4. Chunked rasterization
    has_hit = render_mode_has_hit_distance(render_mode)
    rendered_chunks: list[Array] = []
    render_alphas = None
    render_normals = None
    num_chunks = math.ceil(total_ch / channel_chunk)
    for chunk_idx in range(num_chunks):
        c0 = chunk_idx * channel_chunk
        c1 = min(c0 + channel_chunk, total_ch)
        f_chunk = features[..., c0:c1]
        bg_chunk = None if bg_full is None else bg_full[..., c0:c1]
        is_last_chunk = chunk_idx == num_chunks - 1
        if with_eval3d:
            r_c, r_a, _, _, r_n = rasterize_to_pixels_eval3d_extra(
                means,
                quats,
                scales,
                f_chunk,
                proj_opacities,
                viewmats,
                Ks,
                width,
                height,
                resolved_tile_size,
                isect_offsets,
                flatten_ids,
                backgrounds=bg_chunk,
                camera_model=camera_model,
                ut_params=ut_params,
                rays=rays,
                radial_coeffs=radial_coeffs,
                tangential_coeffs=tangential_coeffs,
                thin_prism_coeffs=thin_prism_coeffs,
                ftheta_coeffs=ftheta_coeffs,
                lidar_coeffs=lidar_coeffs,
                external_distortion_coeffs=external_distortion_coeffs,
                rolling_shutter=rolling_shutter,
                viewmats_rs=viewmats_rs,
                use_hit_distance=has_hit and is_last_chunk,
                return_normals=return_normals and (chunk_idx == 0),
                renderer_config=rc_type,
                return_last_ids=False,
                _pair_count=pair_count,
                _compute_cam_grad=_compute_cam_grad,
            )
            if chunk_idx == 0 and return_normals:
                render_normals = r_n
        else:
            eff_alpha_grad = (_has_alpha_grad or render_mode_has_expected_depth(render_mode)) and (
                chunk_idx == 0
            )
            r_c, r_a = rasterize_to_pixels(
                means2d,
                conics,
                f_chunk,
                proj_opacities,
                width,
                height,
                resolved_tile_size,
                isect_offsets,
                flatten_ids,
                backgrounds=bg_chunk,
                packed=effective_packed,
                absgrad=absgrad,
                absgrad_carrier=abs_carrier,
                deterministic=deterministic,
                _pair_count=pair_count,
                _has_alpha_grad=eff_alpha_grad,
                _det_perm=det_perm,
                _compact_vis=compact_vis_3d,
                _radii=radii,
                _vis_words=vis_words,
                _mask_sh_grad=visible_only,
                _pack_sh3=pack_sh3,
                _skip_invisible_zero=bool(
                    _defer_sh_bwd
                    and (not effective_packed)
                    and (not batch_shape)
                    and C == 1
                    and sh_degree is not None
                    and (not deterministic)
                    and num_chunks == 1
                    and render_mode in ("RGB", "RGB+ED", "RGB+D")
                ),
            )
        rendered_chunks.append(r_c)
        if chunk_idx == 0:
            render_alphas = r_a

    assert render_alphas is not None
    rendered_all = (
        rendered_chunks[0]
        if len(rendered_chunks) == 1
        else jnp.concatenate(rendered_chunks, axis=-1)
    )

    # 5. Slice outputs & normalize expected depth
    render_colors, render_extra = _slice_rendered_outputs(
        rendered_all,
        render_alphas,
        render_mode=render_mode,
        color_dim=color_dim,
        extra_dim=extra_dim,
        has_extra=extra_signals is not None,
    )

    meta_isect_ids, meta_flatten_ids = _finalize_isect_meta(
        isect_ids,
        flatten_ids,
        pair_count,
        lazy_tail_mask=(not _skip_isect_tail) and can_skip_tail,
        compact_vis=compact_vis_3d,
        n_entries=int(depths.size),
    )
    meta: dict[str, Any] = {
        "batch_ids": batch_ids,
        "camera_ids": camera_ids,
        "gaussian_ids": gaussian_ids,
        "radii": meta_radii,
        "means2d": meta_means2d,
        "depths": meta_depths,
        "conics": meta_conics,
        "opacities": meta_opacities,
        "tile_width": tile_width,
        "tile_height": tile_height,
        "tiles_per_gauss": tiles_per_gauss,
        "isect_ids": meta_isect_ids,
        "flatten_ids": meta_flatten_ids,
        "isect_offsets": isect_offsets,
        "width": width,
        "height": height,
        "tile_size": resolved_tile_size,
        "n_batches": B,
        "n_cameras": meta_n_cameras,
    }
    if distributed and world_size > 1:
        meta["n_local_cameras"] = local_C
        meta["world_size"] = world_size
    if pair_count is not None:
        meta["pair_count"] = pair_count
    meta["max_isects_required"] = isect_required[0]
    meta["isect_overflow"] = isect_overflow[0]
    if _projection_grad_carriers is not None:
        # The pullback checks radii before reading unmasked conics.
        meta["_projection_conics"] = conics
    if vis_words is not None:
        # The same visibility as radii, one bit per Gaussian (see the projection kernel).
        meta["_vis_words"] = vis_words
    if _defer_sh_bwd:
        meta["sh_colors"] = sh_colors
    if render_extra is not None:
        meta["render_extra_signals"] = render_extra
    if return_normals and render_normals is not None:
        meta["normals"] = render_normals
    return render_colors, render_alphas, meta


def rasterization_inria_wrapper(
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
    **kwargs: Any,
) -> tuple[Array, Array, dict[str, Any]]:
    """API-compatible wrapper delegating to `rasterization` (INRIA comparison shim)."""
    return rasterization(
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
        **kwargs,
    )


__all__ = [
    "RasterizeMode",
    "RenderMode",
    "RendererConfig",
    "RendererConfig_MixedBatch",
    "RendererConfig_ParallelBatch",
    "rasterization",
    "rasterization_2dgs",
    "rasterization_2dgs_inria_wrapper",
    "rasterization_inria_wrapper",
    "render_mode_has_color",
    "render_mode_has_depth",
    "render_mode_has_depth_channel",
    "render_mode_has_expected_depth",
    "render_mode_has_hit_distance",
    "render_mode_has_only_color",
    "render_mode_has_only_depth_channel",
]
