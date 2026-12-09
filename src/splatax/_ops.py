# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Unified public low-level primitive dispatcher matching gsplat.cuda._wrapper."""

from __future__ import annotations

import functools
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ._cameras import (
    BivariateWindshieldModelParameters,
    CameraModel,
    ExternalDistortionModelMeta,
    ExternalDistortionModelParameters,
    ExternalDistortionReferencePolynomial,
    FThetaCameraDistortionParameters,
    FThetaPolynomialType,
    RollingShutterType,
    UnscentedTransformParameters,
    create_camera_model,
)
from ._constants import get_backend
from ._impl import (
    _build_sparse_tile_layout,
    _eval3d_rays,
    _fully_fused_projection,
    _fully_fused_projection_2dgs,
    _fully_fused_projection_with_ut,
    _isect_offset_encode,
    _isect_tiles,
    _isect_tiles_lidar,
    _isect_tiles_sparse,
    _proj,
    _rasterize_contributing_gaussian_ids,
    _rasterize_contributing_gaussian_ids_sparse,
    _rasterize_num_contributing_gaussians,
    _rasterize_num_contributing_gaussians_sparse,
    _rasterize_to_indices_in_range,
    _rasterize_to_indices_in_range_2dgs,
    _rasterize_to_pixels,
    _rasterize_to_pixels_2dgs,
    _rasterize_to_pixels_eval3d_extra,
    _rasterize_to_pixels_sparse,
    _rasterize_top_contributing_gaussian_ids,
    _rasterize_top_contributing_gaussian_ids_sparse,
    _spherical_harmonics,
    _spherical_harmonics_l0,
    _spherical_harmonics_l1_plus,
    _world_to_cam,
    accumulate,
    accumulate_2dgs,
    accumulate_eval3d,
)
from ._lidar import (
    FOV,
    LidarTiling,
    RowOffsetStructuredSpinningLidarModelParameters,
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
)
from ._math import _quat_scale_to_covar_preci


@functools.cache
def _cute_available() -> bool:
    if jax.default_backend() != "gpu":
        return False
    try:
        import cutlass.jax  # noqa: F401
    except ImportError:
        return False
    return True


@functools.cache
def _pallas_available() -> bool:
    if jax.default_backend() != "gpu":
        return False
    try:
        from jax.experimental import pallas as pl  # noqa: F401
        from jax.experimental.pallas import mosaic_gpu as plgpu  # noqa: F401
    except ImportError:
        return False
    # Mosaic GPU requires Hopper (sm_90a, compute capability >= 9.0) or newer
    # (e.g. Blackwell sm_100a / sm_120a); older NVIDIA GPUs fall back to CuTe DSL.
    try:
        devs = jax.devices("gpu")
        if devs:
            cc = getattr(devs[0], "compute_capability", None)
            if cc:
                parts = tuple(int(p) for p in str(cc).split(".")[:2])
                if parts < (9, 0):
                    return False
    except Exception:
        pass
    return True


def _use_pallas(dtype=jnp.float32) -> bool:
    backend = get_backend()
    if backend in ("jax", "cute"):
        return False
    if backend == "pallas":
        if not _pallas_available():
            raise RuntimeError("SPLATAX_BACKEND=pallas requested, but Pallas GPU is unavailable")
        return dtype == jnp.float32
    if backend != "auto":
        raise ValueError(
            f"Unknown SPLATAX_BACKEND={backend!r}; expected one of 'auto', 'pallas', 'cute', 'jax'."
        )
    return _pallas_available() and dtype == jnp.float32


def _require_deterministic_fallback(op: str) -> None:
    """Raise unless a non-Pallas backend of ``op`` is bitwise reproducible (pure JAX on CPU).

    The CuTe kernels and the GPU scatter-adds of the pure JAX backend add floats atomically.
    """
    if _use_cute() or jax.default_backend() != "cpu":
        raise NotImplementedError(
            f"{op}(deterministic=True) needs the Pallas backend (float32 on an sm_90+ GPU) or "
            "the pure JAX backend on CPU"
        )


def _use_cute(dtype=jnp.float32) -> bool:
    backend = get_backend()
    if backend in ("jax", "pallas"):
        return False
    if backend == "cute":
        if not _cute_available():
            raise RuntimeError("SPLATAX_BACKEND=cute requested, but CUDA/CUTLASS is unavailable")
        return dtype == jnp.float32
    if backend != "auto":
        raise ValueError(
            f"Unknown SPLATAX_BACKEND={backend!r}; expected one of 'auto', 'pallas', 'cute', 'jax'."
        )
    # Backend-level mutual exclusion: when Pallas Mosaic GPU is available (Hopper/Blackwell
    # sm_90+), auto selects Pallas exclusively across the entire operator set without per-op
    # fallback to CuTe DSL. CuTe DSL is selected only when Pallas is unavailable (e.g. pre-Hopper
    # GPUs) or when SPLATAX_BACKEND=cute is explicitly requested.
    return (not _pallas_available()) and _cute_available() and dtype == jnp.float32


# Feature availability flags matching gsplat
def has_3dgs() -> bool:
    return True


def has_2dgs() -> bool:
    return True


def has_3dgut() -> bool:
    return True


def has_adam() -> bool:
    return True


def has_reloc() -> bool:
    return True


def has_losses() -> bool:
    return True


def has_camera_wrappers() -> bool:
    return True


def renderer_config_mixed_batch() -> str:
    return "MIXED_BATCH"


def renderer_config_parallel_batch() -> str:
    return "PARALLEL_BATCH"


# ---------------------------------------------------------------------------
# Public Primitive API
# ---------------------------------------------------------------------------


def quat_scale_to_covar_preci(
    quats: Array,
    scales: Array,
    compute_covar: bool = True,
    compute_preci: bool = True,
    triu: bool = False,
) -> tuple[Array | None, Array | None]:
    return _quat_scale_to_covar_preci(
        jnp.asarray(quats),
        jnp.asarray(scales),
        compute_covar=compute_covar,
        compute_preci=compute_preci,
        triu=triu,
    )


def world_to_cam(means: Array, covars: Array, viewmats: Array) -> tuple[Array, Array]:
    return _world_to_cam(jnp.asarray(means), jnp.asarray(covars), jnp.asarray(viewmats))


def proj(
    means: Array,
    covars: Array,
    Ks: Array,
    width: int,
    height: int,
    camera_model: CameraModel = "pinhole",
) -> tuple[Array, Array]:
    return _proj(
        jnp.asarray(means),
        jnp.asarray(covars),
        jnp.asarray(Ks),
        width,
        height,
        camera_model=camera_model,
    )


def persp_proj(
    means: Array,
    covars: Array,
    Ks: Array,
    width: int,
    height: int,
) -> tuple[Array, Array]:
    """Deprecated alias for proj(..., camera_model='pinhole')."""
    return proj(means, covars, Ks, width, height, camera_model="pinhole")


def spherical_harmonics(
    degrees_to_use: int,
    means: Array,
    viewmats: Array,
    coeffs: Array | tuple[Array, Array],
    masks: Array | None = None,
    batch_ids: Array | None = None,
    camera_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    viewmats_rs: Array | None = None,
    *,
    clamp_rgb: bool = False,
    _skip_shN_grad: bool = False,
    _compute_cam_grad: bool = True,
    _defer_bwd: bool = False,
) -> Array:
    means = jnp.asarray(means)
    viewmats = jnp.asarray(viewmats)
    if isinstance(coeffs, tuple):
        sh0 = jnp.asarray(coeffs[0])
        shN = jnp.asarray(coeffs[1])
        coeffs_arg: Array | tuple[Array, Array] = (sh0, shN)
        c_dtype = sh0.dtype
        c_dim = int(sh0.shape[-1])
    else:
        coeffs_arr = jnp.asarray(coeffs)
        coeffs_arg = coeffs_arr
        c_dtype = coeffs_arr.dtype
        c_dim = int(coeffs_arr.shape[-1])
    sh_supported = (
        0 <= degrees_to_use <= 4
        and c_dim <= 16
        and (gaussian_ids is not None or means.shape[:-2] == viewmats.shape[:-3])
    )
    sh_dtype_ok = c_dtype in (jnp.float32, jnp.float16, jnp.bfloat16) and (
        not isinstance(coeffs_arg, tuple) or coeffs_arg[0].dtype == coeffs_arg[1].dtype
    )
    if _use_pallas(means.dtype) and sh_dtype_ok and sh_supported:
        from .pallas.sh import spherical_harmonics_pallas

        return spherical_harmonics_pallas(
            degrees_to_use,
            means,
            viewmats,
            coeffs_arg,
            masks=masks,
            batch_ids=batch_ids,
            camera_ids=camera_ids,
            gaussian_ids=gaussian_ids,
            viewmats_rs=viewmats_rs,
            clamp_rgb=clamp_rgb,
            skip_shN_grad=_skip_shN_grad,
            compute_cam_grad=_compute_cam_grad,
            defer_bwd=_defer_bwd,
        )
    if _use_cute(means.dtype) and sh_dtype_ok and sh_supported:
        from .kernels.sh import spherical_harmonics_cute

        return spherical_harmonics_cute(
            degrees_to_use,
            means,
            viewmats,
            coeffs_arg,
            masks=masks,
            batch_ids=batch_ids,
            camera_ids=camera_ids,
            gaussian_ids=gaussian_ids,
            viewmats_rs=viewmats_rs,
            clamp_rgb=clamp_rgb,
            skip_shN_grad=_skip_shN_grad,
            compute_cam_grad=_compute_cam_grad,
            defer_bwd=_defer_bwd,
        )
    if _defer_bwd:
        raise ValueError("_defer_bwd is only implemented by the CuTe and Pallas backends")
    coeffs_flat = (
        jnp.concatenate([coeffs_arg[0], coeffs_arg[1]], axis=-2)
        if isinstance(coeffs_arg, tuple)
        else coeffs_arg
    )
    vm_fb = viewmats if _compute_cam_grad else jax.lax.stop_gradient(viewmats)
    vm_rs_fb = (
        viewmats_rs
        if (viewmats_rs is None or _compute_cam_grad)
        else jax.lax.stop_gradient(viewmats_rs)
    )
    out = _spherical_harmonics(
        degrees_to_use,
        means,
        vm_fb,
        coeffs_flat,
        masks=masks,
        batch_ids=batch_ids,
        camera_ids=camera_ids,
        gaussian_ids=gaussian_ids,
        viewmats_rs=vm_rs_fb,
    )
    return jnp.maximum(out + 0.5, 0.0) if clamp_rgb else out


def spherical_harmonics_l0(sh0: Array) -> Array:
    return _spherical_harmonics_l0(jnp.asarray(sh0))


def spherical_harmonics_l1_plus(
    degrees_to_use: int,
    means: Array,
    viewmats: Array,
    shN: Array,
    masks: Array | None = None,
    batch_ids: Array | None = None,
    camera_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    viewmats_rs: Array | None = None,
) -> Array:
    return _spherical_harmonics_l1_plus(
        degrees_to_use,
        jnp.asarray(means),
        jnp.asarray(viewmats),
        jnp.asarray(shN),
        masks=masks,
        batch_ids=batch_ids,
        camera_ids=camera_ids,
        gaussian_ids=gaussian_ids,
        viewmats_rs=viewmats_rs,
    )


def fully_fused_projection(
    means: Array,
    covars: Array | None,
    quats: Array | None,
    scales: Array | None,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    packed: bool = False,
    sparse_grad: bool = False,
    calc_compensations: bool = False,
    camera_model: CameraModel = "pinhole",
    opacities: Array | None = None,
    *,
    _compute_cam_grad: bool = True,
):
    means = jnp.asarray(means)
    covars = None if covars is None else jnp.asarray(covars)
    quats = None if quats is None else jnp.asarray(quats)
    scales = None if scales is None else jnp.asarray(scales)
    viewmats = jnp.asarray(viewmats)
    Ks = jnp.asarray(Ks)
    opacities = None if opacities is None else jnp.asarray(opacities)

    proj_base_supported = (
        camera_model in ("pinhole", "ortho")
        and means.shape[:-2] == viewmats.shape[:-3] == Ks.shape[:-3]
        and (
            (covars is not None and covars.shape[: len(means.shape[:-2])] == means.shape[:-2])
            or (
                quats is not None
                and scales is not None
                and quats.shape[:-2] == means.shape[:-2]
                and scales.shape[:-2] == means.shape[:-2]
            )
        )
    )
    if _use_pallas(means.dtype) and proj_base_supported:
        from .pallas.projection import fully_fused_projection_pallas

        return fully_fused_projection_pallas(
            means,
            covars,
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
            calc_compensations=calc_compensations,
            camera_model=camera_model,
            opacities=opacities,
            compute_cam_grad=_compute_cam_grad,
            packed=packed,
        )
    if _use_cute(means.dtype) and proj_base_supported:
        from .kernels.projection import fully_fused_projection_cute

        return fully_fused_projection_cute(
            means,
            covars,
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
            calc_compensations=calc_compensations,
            camera_model=camera_model,
            opacities=opacities,
            compute_cam_grad=_compute_cam_grad,
            packed=packed,
        )

    vm_fb = viewmats if _compute_cam_grad else jax.lax.stop_gradient(viewmats)
    return _fully_fused_projection(
        means,
        covars,
        quats,
        scales,
        vm_fb,
        Ks,
        width,
        height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed=packed,
        sparse_grad=sparse_grad,
        calc_compensations=calc_compensations,
        camera_model=camera_model,
        opacities=opacities,
    )


def fully_fused_projection_with_ut(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array | None,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    calc_compensations: bool = False,
    camera_model: CameraModel = "pinhole",
    ut_params: UnscentedTransformParameters | None = None,
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    viewmats_rs: Array | None = None,
    global_z_order: bool = True,
):
    means = jnp.asarray(means)
    quats = jnp.asarray(quats)
    scales = jnp.asarray(scales)
    opacities = None if opacities is None else jnp.asarray(opacities)
    viewmats = jnp.asarray(viewmats)
    Ks = jnp.asarray(Ks)
    batch_match = (
        means.shape[:-2] == viewmats.shape[:-3] == Ks.shape[:-3]
        and quats.shape[:-2] == means.shape[:-2]
        and scales.shape[:-2] == means.shape[:-2]
        and (opacities is None or opacities.shape[:-1] == means.shape[:-2])
    )
    ut_pinhole_fast = (
        camera_model == "pinhole"
        and radial_coeffs is None
        and tangential_coeffs is None
        and thin_prism_coeffs is None
        and ftheta_coeffs is None
        and lidar_coeffs is None
        and external_distortion_coeffs is None
        and RollingShutterType(rolling_shutter) == RollingShutterType.GLOBAL
        and viewmats_rs is None
        and batch_match
    )
    if _use_pallas(means.dtype) and ut_pinhole_fast:
        from .pallas.projection import fully_fused_projection_ut_pinhole_pallas

        ut = UnscentedTransformParameters() if ut_params is None else ut_params
        return fully_fused_projection_ut_pinhole_pallas(
            means,
            quats,
            scales,
            opacities,
            viewmats,
            Ks,
            width,
            height,
            eps2d=eps2d,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            calc_compensations=calc_compensations,
            ut_alpha=float(ut.alpha),
            ut_beta=float(ut.beta),
            ut_kappa=float(ut.kappa),
            margin_factor=float(ut.in_image_margin_factor),
            require_all_valid=bool(ut.require_all_sigma_points_valid),
            global_z_order=global_z_order,
        )
    if _use_cute(means.dtype) and ut_pinhole_fast:
        from .kernels.projection_ut import fully_fused_projection_ut_pinhole_cute

        ut = UnscentedTransformParameters() if ut_params is None else ut_params
        return fully_fused_projection_ut_pinhole_cute(
            means,
            quats,
            scales,
            opacities,
            viewmats,
            Ks,
            width,
            height,
            eps2d=eps2d,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            calc_compensations=calc_compensations,
            ut_alpha=float(ut.alpha),
            ut_beta=float(ut.beta),
            ut_kappa=float(ut.kappa),
            margin_factor=float(ut.in_image_margin_factor),
            require_all_valid=bool(ut.require_all_sigma_points_valid),
            global_z_order=global_z_order,
        )
    if _use_pallas(means.dtype) and batch_match:
        from .pallas.projection_ut import fully_fused_projection_ut_pallas

        ut = UnscentedTransformParameters() if ut_params is None else ut_params
        return fully_fused_projection_ut_pallas(
            means,
            quats,
            scales,
            opacities,
            viewmats,
            Ks,
            width,
            height,
            eps2d=eps2d,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            calc_compensations=calc_compensations,
            camera_model=camera_model,
            radial_coeffs=radial_coeffs,
            tangential_coeffs=tangential_coeffs,
            thin_prism_coeffs=thin_prism_coeffs,
            ftheta_coeffs=ftheta_coeffs,
            lidar_coeffs=lidar_coeffs,
            external_distortion_coeffs=external_distortion_coeffs,
            rolling_shutter=rolling_shutter,
            viewmats_rs=viewmats_rs,
            ut_alpha=float(ut.alpha),
            ut_beta=float(ut.beta),
            ut_kappa=float(ut.kappa),
            margin_factor=float(ut.in_image_margin_factor),
            require_all_valid=bool(ut.require_all_sigma_points_valid),
            global_z_order=global_z_order,
        )
    if _use_cute(means.dtype) and batch_match:
        from .kernels.projection_ut import fully_fused_projection_ut_cute

        ut = UnscentedTransformParameters() if ut_params is None else ut_params
        return fully_fused_projection_ut_cute(
            means,
            quats,
            scales,
            opacities,
            viewmats,
            Ks,
            width,
            height,
            eps2d=eps2d,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            calc_compensations=calc_compensations,
            camera_model=camera_model,
            radial_coeffs=radial_coeffs,
            tangential_coeffs=tangential_coeffs,
            thin_prism_coeffs=thin_prism_coeffs,
            ftheta_coeffs=ftheta_coeffs,
            lidar_coeffs=lidar_coeffs,
            external_distortion_coeffs=external_distortion_coeffs,
            rolling_shutter=rolling_shutter,
            viewmats_rs=viewmats_rs,
            ut_alpha=float(ut.alpha),
            ut_beta=float(ut.beta),
            ut_kappa=float(ut.kappa),
            margin_factor=float(ut.in_image_margin_factor),
            require_all_valid=bool(ut.require_all_sigma_points_valid),
            global_z_order=global_z_order,
        )

    return _fully_fused_projection_with_ut(
        means,
        quats,
        scales,
        opacities,
        viewmats,
        Ks,
        width,
        height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        calc_compensations=calc_compensations,
        camera_model=camera_model,
        ut_params=ut_params,
        radial_coeffs=radial_coeffs,
        tangential_coeffs=tangential_coeffs,
        thin_prism_coeffs=thin_prism_coeffs,
        ftheta_coeffs=ftheta_coeffs,
        lidar_coeffs=lidar_coeffs,
        external_distortion_coeffs=external_distortion_coeffs,
        rolling_shutter=rolling_shutter,
        viewmats_rs=viewmats_rs,
        global_z_order=global_z_order,
    )


def fully_fused_projection_2dgs(
    means: Array,
    quats: Array,
    scales: Array,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    packed: bool = False,
    sparse_grad: bool = False,
    *,
    _compute_cam_grad: bool = True,
):
    means = jnp.asarray(means)
    quats = jnp.asarray(quats)
    scales = jnp.asarray(scales)
    viewmats = jnp.asarray(viewmats)
    Ks = jnp.asarray(Ks)
    proj2d_base_supported = (
        means.shape[:-2] == viewmats.shape[:-3] == Ks.shape[:-3]
        and quats.shape[:-2] == means.shape[:-2]
        and scales.shape[:-2] == means.shape[:-2]
    )
    if _use_pallas(means.dtype) and proj2d_base_supported:
        from .pallas.projection import fully_fused_projection_2dgs_pallas

        return fully_fused_projection_2dgs_pallas(
            means,
            quats,
            scales,
            viewmats,
            Ks,
            width,
            height,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            compute_cam_grad=_compute_cam_grad,
            packed=packed,
        )
    if _use_cute(means.dtype) and proj2d_base_supported:
        from .kernels.projection_2dgs import fully_fused_projection_2dgs_cute

        return fully_fused_projection_2dgs_cute(
            means,
            quats,
            scales,
            viewmats,
            Ks,
            width,
            height,
            near_plane=near_plane,
            far_plane=far_plane,
            radius_clip=radius_clip,
            compute_cam_grad=_compute_cam_grad,
            packed=packed,
        )
    vm_fb = viewmats if _compute_cam_grad else jax.lax.stop_gradient(viewmats)
    return _fully_fused_projection_2dgs(
        means,
        quats,
        scales,
        vm_fb,
        Ks,
        width,
        height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed=packed,
        sparse_grad=sparse_grad,
    )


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
):
    # ``_return_overflow=True`` returns ``(tiles_per_gauss, isect_ids, flatten_ids, pair_count,
    # required, overflow)``: ``required`` is the ``max_isects`` that holds every intersection of
    # this input on the active backend, ``overflow`` whether the arena in use was smaller.
    # ``_return_det_perm=True`` appends the ``DetPerm`` row layout for
    # ``rasterize_to_pixels(deterministic=True)``, or ``None`` when the backend has none.
    means2d = jnp.asarray(means2d)
    radii = jnp.asarray(radii)
    depths = jnp.asarray(depths)
    if _use_pallas(depths.dtype):
        from .pallas.isect import isect_tiles_pallas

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
        )
        if _return_det_perm:
            *res, perm = res
        out = (*res, res[4] > res[3]) if _return_overflow else tuple(res)
        return (*out, perm) if _return_det_perm else out
    if _use_cute(depths.dtype):
        from .kernels.isect import isect_tiles_cute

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
        )
        out = (*res, res[4] > res[3]) if _return_overflow else res
        return (*out, None) if _return_det_perm else out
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
    return (*out, None) if _return_det_perm else out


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
    depths = jnp.asarray(depths)
    if _use_pallas(depths.dtype):
        from .pallas.lidar import isect_tiles_lidar_pallas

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
        from .kernels.lidar import isect_tiles_lidar_cute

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
        required = jnp.sum(res[0], dtype=jnp.int32).reshape(1)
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
    isect_ids = jnp.asarray(isect_ids)
    if _use_pallas(jnp.float32):
        from .pallas.isect import isect_offset_encode_pallas

        return isect_offset_encode_pallas(
            isect_ids, n_images, tile_width, tile_height, pair_count=_pair_count
        )
    if _use_cute(jnp.float32):
        from .kernels.isect import isect_offset_encode_cute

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
    means2d = jnp.asarray(means2d)
    radii = jnp.asarray(radii)
    depths = jnp.asarray(depths)
    if _use_pallas(depths.dtype):
        from .pallas.sparse import isect_tiles_sparse_pallas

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
        from .kernels.sparse import isect_tiles_sparse_cute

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


def rasterize_to_pixels(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    packed: bool = False,
    absgrad: bool = False,
    *,
    absgrad_carrier: Array | None = None,
    deterministic: bool = False,
    _pair_count: Array | None = None,
    _has_alpha_grad: bool = True,
    _det_perm: Any = None,
) -> tuple[Array, Array]:
    means2d = jnp.asarray(means2d)
    conics = jnp.asarray(conics)
    colors = jnp.asarray(colors)
    opacities = jnp.asarray(opacities)
    cdim = int(colors.shape[-1])
    if _use_pallas(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from .pallas.rasterize import rasterize_3dgs_pallas

        return rasterize_3dgs_pallas(
            means2d,
            conics,
            colors,
            opacities,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            absgrad=absgrad,
            absgrad_carrier=absgrad_carrier,
            pair_count=_pair_count,
            has_alpha_grad=_has_alpha_grad,
            deterministic=deterministic,
            det_perm=_det_perm,
        )
    if deterministic:
        _require_deterministic_fallback("rasterize_to_pixels")
    if _use_cute(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from .kernels.rasterize import rasterize_3dgs_cute

        return rasterize_3dgs_cute(
            means2d,
            conics,
            colors,
            opacities,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            absgrad=absgrad,
            absgrad_carrier=absgrad_carrier,
            pair_count=_pair_count,
            has_alpha_grad=_has_alpha_grad,
        )
    return _rasterize_to_pixels(
        means2d,
        conics,
        colors,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        masks=masks,
        packed=packed,
        absgrad=absgrad,
        absgrad_carrier=absgrad_carrier,
    )


def rasterize_to_pixels_sparse(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_ids: Array,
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
    backgrounds: Array | None = None,
    masks: Array | None = None,
    packed: bool = False,
    absgrad: bool = False,
) -> tuple[Array, Array]:
    means2d = jnp.asarray(means2d)
    conics = jnp.asarray(conics)
    colors = jnp.asarray(colors)
    opacities = jnp.asarray(opacities)
    cdim = int(colors.shape[-1])
    if _use_pallas(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from .pallas.sparse import rasterize_to_pixels_sparse_pallas

        return rasterize_to_pixels_sparse_pallas(
            means2d,
            conics,
            colors,
            opacities,
            image_ids,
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
            backgrounds=backgrounds,
            masks=masks,
            packed=packed,
            absgrad=absgrad,
        )
    if _use_cute(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from .kernels.sparse import rasterize_to_pixels_sparse_cute

        return rasterize_to_pixels_sparse_cute(
            means2d,
            conics,
            colors,
            opacities,
            image_ids,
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
            backgrounds=backgrounds,
            masks=masks,
            packed=packed,
            absgrad=absgrad,
        )
    return _rasterize_to_pixels_sparse(
        means2d,
        conics,
        colors,
        opacities,
        image_ids,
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
        backgrounds=backgrounds,
        masks=masks,
        packed=packed,
        absgrad=absgrad,
    )


def rasterize_to_pixels_eval3d_extra(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    viewmats: Array,
    Ks: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    camera_model: CameraModel = "pinhole",
    ut_params: UnscentedTransformParameters | None = None,
    rays: Array | None = None,
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    viewmats_rs: Array | None = None,
    return_sample_counts: bool = False,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    renderer_config=None,
    return_last_ids: bool = True,
    unsafe_masked_tile_outputs: bool = False,
    *,
    _pair_count: Array | None = None,
    _compute_cam_grad: bool = True,
):
    means = jnp.asarray(means)
    quats = jnp.asarray(quats)
    scales = jnp.asarray(scales)
    colors = jnp.asarray(colors)
    opacities = jnp.asarray(opacities)
    viewmats = jnp.asarray(viewmats)
    Ks = jnp.asarray(Ks)
    cdim = int(colors.shape[-1])
    use_pallas_lidar = (
        _use_pallas(colors.dtype)
        and camera_model == "lidar"
        and lidar_coeffs is not None
        and cdim <= 64
        and int(means.shape[-2]) > 0
    )
    use_cute_lidar = (
        not use_pallas_lidar
        and _use_cute(colors.dtype)
        and camera_model == "lidar"
        and lidar_coeffs is not None
        and cdim <= 64
        and int(means.shape[-2]) > 0
    )
    if use_pallas_lidar or use_cute_lidar:
        if use_pallas_lidar:
            from .pallas.lidar import rasterize_eval3d_lidar_pallas as _lidar_gpu_fn
        else:
            from .kernels.lidar import rasterize_eval3d_lidar_cute as _lidar_gpu_fn

        cam_prefix = (*means.shape[:-2], int(isect_offsets.shape[-3]))
        vm_b = jnp.broadcast_to(viewmats, (*cam_prefix, 4, 4))
        k_b = jnp.broadcast_to(Ks, (*cam_prefix, 3, 3))
        vm_rs_b = (
            None if viewmats_rs is None else jnp.broadcast_to(viewmats_rs, (*cam_prefix, 4, 4))
        )
        ray_o, ray_d, ray_valid = _eval3d_rays(
            vm_b,
            k_b,
            image_width,
            image_height,
            camera_model,
            rays,
            radial_coeffs,
            tangential_coeffs,
            thin_prism_coeffs,
            ftheta_coeffs,
            lidar_coeffs,
            external_distortion_coeffs,
            rolling_shutter,
            vm_rs_b,
        )
        return _lidar_gpu_fn(
            means,
            quats,
            scales,
            colors,
            opacities,
            ray_o,
            ray_d,
            ray_valid,
            lidar_coeffs,
            image_width,
            image_height,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            return_sample_counts=return_sample_counts,
            return_last_ids=return_last_ids,
            pair_count=_pair_count,
            compute_ray_grad=(_compute_cam_grad or rays is not None),
        )
    use_pallas_eval3d = (
        _use_pallas(colors.dtype)
        and tile_size <= 16
        and cdim <= 64
        and camera_model != "lidar"
        and lidar_coeffs is None
        and int(means.shape[-2]) > 0
    )
    use_cute_eval3d = (
        not use_pallas_eval3d
        and _use_cute(colors.dtype)
        and tile_size <= 16
        and cdim <= 64
        and camera_model != "lidar"
        and lidar_coeffs is None
        and int(means.shape[-2]) > 0
    )
    if use_pallas_eval3d or use_cute_eval3d:
        if use_pallas_eval3d:
            from .pallas.rasterize_eval3d import rasterize_eval3d_pallas as _eval3d_gpu_fn
        else:
            from .kernels.rasterize_eval3d import rasterize_eval3d_cute as _eval3d_gpu_fn

        use_pinhole_inline = (
            camera_model == "pinhole"
            and rays is None
            and radial_coeffs is None
            and tangential_coeffs is None
            and thin_prism_coeffs is None
            and ftheta_coeffs is None
            and external_distortion_coeffs is None
            and RollingShutterType(rolling_shutter) == RollingShutterType.GLOBAL
            and viewmats_rs is None
        )
        if use_pinhole_inline:
            cam_prefix = (*means.shape[:-2], int(isect_offsets.shape[-3]))
            vm_f = jnp.broadcast_to(viewmats.astype(jnp.float32), (*cam_prefix, 4, 4))
            k_f = jnp.broadcast_to(Ks.astype(jnp.float32), (*cam_prefix, 3, 3))
            R_wc = jnp.swapaxes(vm_f[..., :3, :3], -1, -2)
            t_cw = vm_f[..., :3, 3]
            o_w = -jnp.einsum("...ij,...j->...i", R_wc, t_cw)
            pinhole_cam = jnp.concatenate(
                [
                    o_w,
                    R_wc.reshape(*cam_prefix, 9),
                    (1.0 / k_f[..., 0, 0])[..., None],
                    (1.0 / k_f[..., 1, 1])[..., None],
                    k_f[..., 0, 2][..., None],
                    k_f[..., 1, 2][..., None],
                ],
                axis=-1,
            )
            return _eval3d_gpu_fn(
                means,
                quats,
                scales,
                colors,
                opacities,
                None,
                None,
                None,
                image_width,
                image_height,
                tile_size,
                isect_offsets,
                flatten_ids,
                backgrounds=backgrounds,
                masks=masks,
                use_hit_distance=use_hit_distance,
                return_normals=return_normals,
                return_sample_counts=return_sample_counts,
                return_last_ids=return_last_ids,
                pinhole_cam=pinhole_cam,
                pair_count=_pair_count,
                compute_ray_grad=bool(_compute_cam_grad),
            )

        cam_prefix = (*means.shape[:-2], int(isect_offsets.shape[-3]))
        vm_b = jnp.broadcast_to(viewmats, (*cam_prefix, 4, 4))
        k_b = jnp.broadcast_to(Ks, (*cam_prefix, 3, 3))
        vm_rs_b = (
            None if viewmats_rs is None else jnp.broadcast_to(viewmats_rs, (*cam_prefix, 4, 4))
        )
        ray_o, ray_d, ray_valid = _eval3d_rays(
            vm_b,
            k_b,
            image_width,
            image_height,
            camera_model,
            rays,
            radial_coeffs,
            tangential_coeffs,
            thin_prism_coeffs,
            ftheta_coeffs,
            lidar_coeffs,
            external_distortion_coeffs,
            rolling_shutter,
            vm_rs_b,
        )
        return _eval3d_gpu_fn(
            means,
            quats,
            scales,
            colors,
            opacities,
            ray_o,
            ray_d,
            ray_valid,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            return_sample_counts=return_sample_counts,
            return_last_ids=return_last_ids,
            pair_count=_pair_count,
            compute_ray_grad=bool(_compute_cam_grad or rays is not None),
        )
    cam_prefix = (*means.shape[:-2], int(isect_offsets.shape[-3]))
    vm_b = jnp.broadcast_to(viewmats, (*cam_prefix, 4, 4))
    k_b = jnp.broadcast_to(Ks, (*cam_prefix, 3, 3))
    vm_rs_b = None if viewmats_rs is None else jnp.broadcast_to(viewmats_rs, (*cam_prefix, 4, 4))
    vm_fb = vm_b if _compute_cam_grad else jax.lax.stop_gradient(vm_b)
    k_fb = k_b if _compute_cam_grad else jax.lax.stop_gradient(k_b)
    vm_rs_fb = vm_rs_b if (vm_rs_b is None or _compute_cam_grad) else jax.lax.stop_gradient(vm_rs_b)
    return _rasterize_to_pixels_eval3d_extra(
        means,
        quats,
        scales,
        colors,
        opacities,
        vm_fb,
        k_fb,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        masks=masks,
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
        viewmats_rs=vm_rs_fb,
        return_sample_counts=return_sample_counts,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        renderer_config=renderer_config,
        return_last_ids=return_last_ids,
        unsafe_masked_tile_outputs=unsafe_masked_tile_outputs,
    )


def rasterize_to_pixels_eval3d(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    viewmats: Array,
    Ks: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    camera_model: CameraModel = "pinhole",
    ut_params: UnscentedTransformParameters | None = None,
    rays: Array | None = None,
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    viewmats_rs: Array | None = None,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    renderer_config=None,
) -> tuple[Array, Array]:
    rgb, alpha, _, _, _ = rasterize_to_pixels_eval3d_extra(
        means,
        quats,
        scales,
        colors,
        opacities,
        viewmats,
        Ks,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        masks=masks,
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
        return_sample_counts=False,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        renderer_config=renderer_config,
        return_last_ids=False,
    )
    return rgb, alpha


def rasterize_to_pixels_2dgs(
    means2d: Array,
    ray_transforms: Array,
    colors: Array,
    opacities: Array,
    normals: Array,
    densify: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    packed: bool = False,
    absgrad: bool = False,
    distloss: bool = False,
    *,
    _pair_count: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    means2d = jnp.asarray(means2d)
    ray_transforms = jnp.asarray(ray_transforms)
    colors = jnp.asarray(colors)
    opacities = jnp.asarray(opacities)
    normals = jnp.asarray(normals)
    densify = jnp.asarray(densify)
    cdim = int(colors.shape[-1])
    if _use_pallas(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from .pallas.rasterize_2dgs import rasterize_2dgs_pallas

        return rasterize_2dgs_pallas(
            means2d,
            ray_transforms,
            colors,
            opacities,
            normals,
            densify,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            absgrad=absgrad,
            distloss=distloss,
            pair_count=_pair_count,
        )
    if _use_cute(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from .kernels.rasterize_2dgs import rasterize_2dgs_cute

        return rasterize_2dgs_cute(
            means2d,
            ray_transforms,
            colors,
            opacities,
            normals,
            densify,
            image_width,
            image_height,
            tile_size,
            isect_offsets,
            flatten_ids,
            backgrounds=backgrounds,
            masks=masks,
            absgrad=absgrad,
            distloss=distloss,
            pair_count=_pair_count,
        )
    return _rasterize_to_pixels_2dgs(
        means2d,
        ray_transforms,
        colors,
        opacities,
        normals,
        densify,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        backgrounds=backgrounds,
        masks=masks,
        packed=packed,
        absgrad=absgrad,
        distloss=distloss,
    )


def rasterize_to_indices_in_range(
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
    means2d = jnp.asarray(means2d)
    if _use_pallas(means2d.dtype) and tile_size <= 16:
        from .pallas.sparse import rasterize_to_indices_in_range_pallas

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
    if _use_cute(means2d.dtype) and tile_size <= 16:
        from .kernels.sparse import rasterize_to_indices_in_range_cute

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


def rasterize_to_indices_in_range_2dgs(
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
    means2d = jnp.asarray(means2d)
    if _use_pallas(means2d.dtype) and tile_size <= 16:
        from .pallas.sparse import rasterize_to_indices_in_range_2dgs_pallas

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
    if _use_cute(means2d.dtype) and tile_size <= 16:
        from .kernels.sparse import rasterize_to_indices_in_range_2dgs_cute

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


def rasterize_num_contributing_gaussians(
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
    means2d = jnp.asarray(means2d)
    if _use_pallas(means2d.dtype) and tile_size <= 16:
        from .pallas.sparse import rasterize_num_contributing_gaussians_pallas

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
    if _use_cute(means2d.dtype) and tile_size <= 16:
        from .kernels.sparse import rasterize_num_contributing_gaussians_cute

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


def rasterize_num_contributing_gaussians_sparse(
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
    means2d = jnp.asarray(means2d)
    if _use_pallas(means2d.dtype) and tile_size <= 16:
        from .pallas.sparse import rasterize_num_contributing_gaussians_sparse_pallas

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
    if _use_cute(means2d.dtype) and tile_size <= 16:
        from .kernels.sparse import rasterize_num_contributing_gaussians_sparse_cute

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


def rasterize_contributing_gaussian_ids(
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
    means2d = jnp.asarray(means2d)
    if _use_pallas(means2d.dtype) and tile_size <= 16:
        from .pallas.sparse import rasterize_contributing_gaussian_ids_pallas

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
    if _use_cute(means2d.dtype) and tile_size <= 16:
        from .kernels.sparse import rasterize_contributing_gaussian_ids_cute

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


def rasterize_contributing_gaussian_ids_sparse(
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
    means2d = jnp.asarray(means2d)
    if _use_pallas(means2d.dtype) and tile_size <= 16:
        from .pallas.sparse import rasterize_contributing_gaussian_ids_sparse_pallas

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
    if _use_cute(means2d.dtype) and tile_size <= 16:
        from .kernels.sparse import rasterize_contributing_gaussian_ids_sparse_cute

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


def rasterize_top_contributing_gaussian_ids(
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
    means2d = jnp.asarray(means2d)
    if _use_pallas(means2d.dtype) and tile_size <= 16:
        from .pallas.sparse import rasterize_top_contributing_gaussian_ids_pallas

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
    if _use_cute(means2d.dtype) and tile_size <= 16 and num_depth_samples <= 32:
        from .kernels.sparse import rasterize_top_contributing_gaussian_ids_cute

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


def rasterize_top_contributing_gaussian_ids_sparse(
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
    means2d = jnp.asarray(means2d)
    if _use_pallas(means2d.dtype) and tile_size <= 16:
        from .pallas.sparse import rasterize_top_contributing_gaussian_ids_sparse_pallas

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
    if _use_cute(means2d.dtype) and tile_size <= 16 and num_depth_samples <= 32:
        from .kernels.sparse import rasterize_top_contributing_gaussian_ids_sparse_cute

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


def adam(
    param: Array,
    param_grad: Array,
    exp_avg: Array,
    exp_avg_sq: Array,
    valid: Array | None,
    lr: float,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[Array, Array, Array]:
    """Functional selective Adam step (returns updated (param, exp_avg, exp_avg_sq)).

    Uses Pallas Mosaic GPU on Hopper/Blackwell (sm_90+), CuTe DSL on pre-Hopper GPUs, or pure JAX.
    """
    param = jnp.asarray(param)
    param_grad = jnp.asarray(param_grad, dtype=param.dtype)
    exp_avg = jnp.asarray(exp_avg, dtype=param.dtype)
    exp_avg_sq = jnp.asarray(exp_avg_sq, dtype=param.dtype)
    if _use_pallas(param.dtype):
        from .pallas.selective_adam import selective_adam_pallas

        return selective_adam_pallas(param, param_grad, exp_avg, exp_avg_sq, valid, lr, b1, b2, eps)
    if _use_cute(param.dtype):
        from .kernels.selective_adam import selective_adam_cute

        return selective_adam_cute(param, param_grad, exp_avg, exp_avg_sq, valid, lr, b1, b2, eps)
    m_new = b1 * exp_avg + (1.0 - b1) * param_grad
    v_new = b2 * exp_avg_sq + (1.0 - b2) * (param_grad * param_grad)
    p_new = param - lr * m_new / (jnp.sqrt(v_new) + eps)
    if valid is not None:
        mask = jnp.asarray(valid, dtype=jnp.bool_).reshape((-1,) + (1,) * (param.ndim - 1))
        return (
            jnp.where(mask, p_new, param),
            jnp.where(mask, m_new, exp_avg),
            jnp.where(mask, v_new, exp_avg_sq),
        )
    return p_new, m_new, v_new


__all__ = [
    "CameraModel",
    "ExternalDistortionModelMeta",
    "ExternalDistortionModelParameters",
    "ExternalDistortionReferencePolynomial",
    "BivariateWindshieldModelParameters",
    "FThetaCameraDistortionParameters",
    "FThetaPolynomialType",
    "RollingShutterType",
    "UnscentedTransformParameters",
    "FOV",
    "LidarTiling",
    "SpinningDirection",
    "RowOffsetStructuredSpinningLidarModelParameters",
    "RowOffsetStructuredSpinningLidarModelParametersExt",
    "create_camera_model",
    "renderer_config_mixed_batch",
    "renderer_config_parallel_batch",
    "has_2dgs",
    "has_3dgs",
    "has_3dgut",
    "has_adam",
    "has_camera_wrappers",
    "has_losses",
    "has_reloc",
    "quat_scale_to_covar_preci",
    "world_to_cam",
    "proj",
    "persp_proj",
    "spherical_harmonics",
    "spherical_harmonics_l0",
    "spherical_harmonics_l1_plus",
    "fully_fused_projection",
    "fully_fused_projection_with_ut",
    "fully_fused_projection_2dgs",
    "isect_tiles",
    "isect_tiles_lidar",
    "isect_offset_encode",
    "build_sparse_tile_layout",
    "isect_tiles_sparse",
    "rasterize_to_pixels",
    "rasterize_to_pixels_sparse",
    "rasterize_to_pixels_eval3d",
    "rasterize_to_pixels_eval3d_extra",
    "rasterize_to_pixels_2dgs",
    "rasterize_to_indices_in_range",
    "rasterize_to_indices_in_range_2dgs",
    "rasterize_num_contributing_gaussians",
    "rasterize_num_contributing_gaussians_sparse",
    "rasterize_contributing_gaussian_ids",
    "rasterize_contributing_gaussian_ids_sparse",
    "rasterize_top_contributing_gaussian_ids",
    "rasterize_top_contributing_gaussian_ids_sparse",
    "accumulate",
    "accumulate_2dgs",
    "accumulate_eval3d",
    "adam",
]
