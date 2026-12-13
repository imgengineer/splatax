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
        from jax.pallas import mosaic_gpu as plgpu  # noqa: F401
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


@functools.cache
def _mosaic_tpu_importable() -> bool:
    try:
        from jax.pallas import tpu as pltpu  # noqa: F401
    except ImportError:
        try:
            from jax.experimental.pallas import tpu as pltpu  # noqa: F401
        except ImportError:
            return False
    return True


def _pallas_tpu_available() -> bool:
    from .pallas.tpu._common import tpu_interpret_enabled

    if jax.default_backend() != "tpu" and not tpu_interpret_enabled():
        return False
    return _mosaic_tpu_importable()


def _use_pallas(dtype=jnp.float32) -> bool:
    backend = get_backend()
    if backend in ("jax", "cute", "pallas_tpu"):
        return False
    if backend == "pallas":
        if _pallas_available():
            return dtype == jnp.float32
        if _pallas_tpu_available():
            return False
        raise RuntimeError(
            "SPLATAX_BACKEND=pallas requested, but neither Pallas GPU nor Pallas TPU is available"
        )
    if backend != "auto":
        raise ValueError(
            f"Unknown SPLATAX_BACKEND={backend!r}; expected one of 'auto', 'pallas', "
            "'pallas_tpu', 'cute', 'jax'."
        )
    return _pallas_available() and dtype == jnp.float32


def _use_pallas_tpu(dtype=jnp.float32) -> bool:
    backend = get_backend()
    if backend in ("jax", "cute"):
        return False
    if backend == "pallas_tpu":
        if not _pallas_tpu_available():
            raise RuntimeError("SPLATAX_BACKEND=pallas_tpu requested, but Pallas TPU is unavailable")
        return dtype == jnp.float32
    if backend == "pallas":
        if _pallas_available():
            return False
        if not _pallas_tpu_available():
            raise RuntimeError(
                "SPLATAX_BACKEND=pallas requested, but neither Pallas GPU nor Pallas TPU is available"
            )
        return dtype == jnp.float32
    if backend != "auto":
        raise ValueError(
            f"Unknown SPLATAX_BACKEND={backend!r}; expected one of 'auto', 'pallas', "
            "'pallas_tpu', 'cute', 'jax'."
        )
    return (not _pallas_available()) and _pallas_tpu_available() and dtype == jnp.float32


def _require_deterministic_fallback(op: str) -> None:
    """Raise unless a non-Pallas backend of ``op`` is bitwise reproducible (pure JAX on CPU).

    The CuTe kernels and the GPU scatter-adds of the pure JAX backend add floats atomically.
    """
    if _use_cute() or jax.default_backend() != "cpu":
        raise NotImplementedError(
            f"{op}(deterministic=True) needs the Pallas backend (float32 on an sm_90+ GPU or TPU) "
            "or the pure JAX backend on CPU"
        )


def _use_cute(dtype=jnp.float32) -> bool:
    backend = get_backend()
    if backend in ("jax", "pallas", "pallas_tpu"):
        return False
    if backend == "cute":
        if not _cute_available():
            raise RuntimeError("SPLATAX_BACKEND=cute requested, but CUDA/CUTLASS is unavailable")
        return dtype == jnp.float32
    if backend != "auto":
        raise ValueError(
            f"Unknown SPLATAX_BACKEND={backend!r}; expected one of 'auto', 'pallas', "
            "'pallas_tpu', 'cute', 'jax'."
        )
    # Backend-level mutual exclusion: when Pallas Mosaic GPU is available (Hopper/Blackwell
    # sm_90+), auto selects Pallas exclusively across the entire operator set without per-op
    # fallback to CuTe DSL. CuTe DSL is selected only when Pallas is unavailable (e.g. pre-Hopper
    # GPUs) or when SPLATAX_BACKEND=cute is explicitly requested.
    return (
        (not _pallas_available())
        and (not _pallas_tpu_available())
        and _cute_available()
        and dtype == jnp.float32
    )


# Feature availability flags matching gsplat
def has_3dgs() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_2dgs() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_3dgut() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_adam() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_reloc() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_losses() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
    return True


def has_camera_wrappers() -> bool:
    """Feature availability flag for gsplat 1.6.0 API compatibility; always returns ``True``."""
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
    """Convert quaternions and scales to 3D covariance and precision matrices.

    With ``R`` the rotation of the normalized quaternion and ``S = diag(scales)``, the covariance
    is ``R S^2 R^T`` and the precision, its inverse, is ``R S^-2 R^T``. The computation runs in
    pure JAX on every backend, and the boolean arguments are static.

    Args:
        quats: Rotations as ``(w, x, y, z)`` quaternions, ``(..., 4)``; they need not be
            normalized.
        scales: Per-axis scales, ``(..., 3)``.
        compute_covar: Whether to compute the covariances; when ``False``, ``None`` is returned
            in their place.
        compute_preci: Whether to compute the precisions; when ``False``, ``None`` is returned
            in their place.
        triu: When ``True``, return each symmetric matrix as its upper triangle
            ``(xx, xy, xz, yy, yz, zz)`` of shape ``(..., 6)`` instead of ``(..., 3, 3)``.

    Returns:
        ``(covars, precis)``, each of shape ``(..., 3, 3)``, or ``(..., 6)`` when ``triu=True``.
    """
    return _quat_scale_to_covar_preci(
        jnp.asarray(quats),
        jnp.asarray(scales),
        compute_covar=compute_covar,
        compute_preci=compute_preci,
        triu=triu,
    )


def world_to_cam(means: Array, covars: Array, viewmats: Array) -> tuple[Array, Array]:
    """Transform Gaussian means and covariances from world to camera coordinates.

    For each view matrix with rotation ``R`` and translation ``t``, the means become
    ``R mu + t`` and the covariances ``R Sigma R^T``. The computation runs in pure JAX on every
    backend.

    Args:
        means: World-space means, ``(..., N, 3)``.
        covars: World-space covariances, ``(..., N, 3, 3)``.
        viewmats: World-to-camera matrices, ``(..., C, 4, 4)``.

    Returns:
        ``(means_c, covars_c)`` of shapes ``(..., C, N, 3)`` and ``(..., C, N, 3, 3)``.
    """
    return _world_to_cam(jnp.asarray(means), jnp.asarray(covars), jnp.asarray(viewmats))


def proj(
    means: Array,
    covars: Array,
    Ks: Array,
    width: int,
    height: int,
    camera_model: CameraModel = "pinhole",
) -> tuple[Array, Array]:
    """Project camera-space Gaussians to 2D means and covariances in pixel coordinates.

    The 2D covariance is ``J Sigma J^T``, where ``J`` is the Jacobian of the camera projection
    at the mean (EWA splatting). For ``"pinhole"``, ``J`` is evaluated with ``x / z`` and
    ``y / z`` clamped to the normalized image extent widened on each side by
    ``0.15 * width / fx`` and ``0.15 * height / fy``. The computation runs in pure JAX on every
    backend.

    Args:
        means: Camera-space means, ``(..., C, N, 3)``.
        covars: Camera-space covariances, ``(..., C, N, 3, 3)``.
        Ks: Camera intrinsics, ``(..., C, 3, 3)``.
        width: Image width in pixels.
        height: Image height in pixels.
        camera_model: ``"pinhole"``, ``"ortho"`` or ``"fisheye"`` (equidistant); other models
            raise ``ValueError``.

    Returns:
        ``(means2d, covars2d)`` of shapes ``(..., C, N, 2)`` and ``(..., C, N, 2, 2)``.
    """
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
    _visible_only: bool = False,
    _radii_mask: Array | None = None,
    _active_sh_degree: Array | None = None,
    _shn_v_gate: tuple[Array, Array] | None = None,
) -> Array:
    """Evaluate spherical harmonics (SH) colors for every camera and Gaussian.

    The view direction is the normalized vector from the camera center to the Gaussian mean,
    where the camera center is recovered from each view matrix as ``-R^T t``; this assumes an
    orthonormal rotation block. Only the first ``(degrees_to_use + 1) ** 2`` coefficients are
    used. The inputs are dense unless ``gaussian_ids`` is given, which selects the packed
    layout of :func:`fully_fused_projection`. ``degrees_to_use`` and the boolean flags are
    static.

    Args:
        degrees_to_use: SH degree to evaluate, from 0 to 4.
        means: World-space means, ``(..., N, 3)``.
        viewmats: World-to-camera matrices, ``(..., C, 4, 4)``.
        coeffs: SH coefficients with ``K`` bases and ``D`` channels, ``(N, K, D)``,
            ``(..., N, K, D)`` or ``(..., C, N, K, D)`` when dense, or ``(nnz, K, D)`` gathered
            per packed entry. A tuple ``(sh0, shN)`` passes the degree-0 coefficients
            ``(..., 1, D)`` and the remaining ``(..., K - 1, D)`` separately.
        masks: Optional boolean mask, ``(..., C, N)`` when dense or ``(nnz,)`` when packed;
            masked-out entries are zero, or ``0.5`` with ``clamp_rgb=True``.
        batch_ids: Batch index of each packed entry, ``(nnz,)``; zero when omitted.
        camera_ids: Camera index of each packed entry, ``(nnz,)``; zero when omitted.
        gaussian_ids: Gaussian index of each packed entry, ``(nnz,)``; selects packed mode.
        viewmats_rs: Optional world-to-camera matrices at the end of a rolling-shutter
            exposure, ``(..., C, 4, 4)``; when given, the camera center is the mean of the
            centers of ``viewmats`` and ``viewmats_rs``.
        clamp_rgb: When ``True``, add ``0.5`` to the result and clamp it below at zero.
        _skip_shN_grad: Internal. When ``True`` and ``coeffs`` is a ``(sh0, shN)`` tuple, the
            Pallas and CuTe backends return a zero gradient for ``shN``; the pure JAX backend
            ignores it.
        _compute_cam_grad: Internal. When ``False``, no gradient is propagated to ``viewmats``
            or ``viewmats_rs``.
        _defer_bwd: Internal. When ``True``, the gradient of ``sh0`` is the incoming cotangent
            of the result and all other gradients are zero, so that the caller can perform the
            SH backward pass itself. Only the Pallas and CuTe backends implement it, for dense
            split ``float32`` coefficients of a single camera; otherwise ``ValueError`` is
            raised.
        _visible_only: Internal. During differentiation let the Pallas trainer leave culled
            SH rows unwritten when rasterization and the deferred backward ignore them.
        _radii_mask: Internal. Optional ``int32`` projected radii ``(..., C, N, 2)`` consumed
            directly by the dense Pallas SH kernel to avoid materializing a boolean mask buffer.
        _active_sh_degree: Internal. Optional runtime ``int32`` scalar masking SH bases above the
            given degree on the deferred-backward coalesced Pallas forward path so progressive SH
            warmup reuses a single compiled step.

    Returns:
        The evaluated colors, ``(..., C, N, D)`` when dense or ``(nnz, D)`` when packed.
    """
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
            visible_only=_visible_only,
            radii_mask=_radii_mask,
            active_degree=_active_sh_degree,
            shn_v_gate=_shn_v_gate,
        )
    if _use_pallas_tpu(means.dtype) and sh_dtype_ok and sh_supported and not _defer_bwd:
        from .pallas.tpu.sh import spherical_harmonics_tpu

        return spherical_harmonics_tpu(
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
    """Evaluate the degree-0 (view-independent) spherical harmonics term.

    Multiplies the coefficients by the constant degree-0 basis value ``0.28209479177387814``.
    Adding :func:`spherical_harmonics_l1_plus` reproduces :func:`spherical_harmonics` without
    ``masks`` and ``clamp_rgb``. The computation runs in pure JAX on every backend.

    Args:
        sh0: Degree-0 coefficients, ``(..., 1, D)``.

    Returns:
        ``float32`` values of shape ``(..., D)``.
    """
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
    """Evaluate the spherical harmonics terms of degree 1 and higher.

    Computes the view-dependent part of :func:`spherical_harmonics` from the coefficients
    without the degree-0 term; view directions, masks and the dense and packed layouts are
    handled as in :func:`spherical_harmonics`. The computation runs in pure JAX on every
    backend, and ``degrees_to_use`` is static.

    Args:
        degrees_to_use: Highest SH degree to evaluate, from 0 to 4; ``0`` returns zeros.
        means: World-space means, ``(..., N, 3)``.
        viewmats: World-to-camera matrices, ``(..., C, 4, 4)``.
        shN: Coefficients of degree 1 and higher, at least ``(degrees_to_use + 1) ** 2 - 1``
            bases: ``(N, K - 1, D)``, ``(..., N, K - 1, D)`` or ``(..., C, N, K - 1, D)`` when
            dense, or ``(nnz, K - 1, D)`` when packed.
        masks: Optional boolean mask, ``(..., C, N)`` or ``(nnz,)``; masked-out entries are
            zero.
        batch_ids: Batch index of each packed entry, ``(nnz,)``; zero when omitted.
        camera_ids: Camera index of each packed entry, ``(nnz,)``; zero when omitted.
        gaussian_ids: Gaussian index of each packed entry, ``(nnz,)``; selects packed mode.
        viewmats_rs: Optional world-to-camera matrices at the end of a rolling-shutter
            exposure, ``(..., C, 4, 4)``; when given, the camera center is the mean of both
            centers.

    Returns:
        Values of shape ``(..., C, N, D)`` when dense or ``(nnz, D)`` when packed.
    """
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
    _packed_slots: tuple[Array, int] | None = None,
    _visible_only: bool = False,
    _defer_activation_bwd: bool = False,
    _tile_count_spec: tuple[int, int, int, bool] | None = None,
):
    """Project 3D Gaussians onto the image plane of every camera (EWA splatting).

    Fuses :func:`quat_scale_to_covar_preci`, :func:`world_to_cam` and :func:`proj`, adds
    ``eps2d`` to the diagonal of each 2D covariance and inverts the result into a conic. A
    Gaussian is culled for a camera when its depth lies outside ``[near_plane, far_plane]``, its
    blurred 2D covariance has a non-positive determinant, its bounding box lies outside the
    image, both radii are at most ``radius_clip`` or, with ``opacities``, it is too transparent;
    culled entries have zero radii and zero outputs. Non-array arguments are static.

    Args:
        means: World-space means, ``(..., N, 3)``.
        covars: World-space covariances, ``(..., N, 3, 3)``, or their upper triangles
            ``(xx, xy, xz, yy, yz, zz)`` of shape ``(..., N, 6)``; when ``None``, they are
            computed from ``quats`` and ``scales``.
        quats: Rotations as ``(w, x, y, z)`` quaternions, ``(..., N, 4)``, used when ``covars``
            is ``None``; they need not be normalized.
        scales: Per-axis scales, ``(..., N, 3)``, used when ``covars`` is ``None``.
        viewmats: World-to-camera matrices, ``(..., C, 4, 4)``.
        Ks: Camera intrinsics, ``(..., C, 3, 3)``.
        width: Image width in pixels.
        height: Image height in pixels.
        eps2d: Value added to the diagonal of each 2D covariance, acting as a low-pass filter.
        near_plane: Near clipping depth.
        far_plane: Far clipping depth.
        radius_clip: Gaussians whose radii are both at most this many pixels are culled.
        packed: When ``True``, return only the visible (camera, Gaussian) pairs in the packed
            layout described below. The output length then depends on the data, so this mode
            cannot be traced under ``jax.jit`` or ``jax.vmap`` and raises ``ValueError`` there.
        sparse_grad: Accepted for API compatibility; it has no effect.
        calc_compensations: When ``True``, also return the anti-aliasing opacity compensation
            ``sqrt(det(Sigma2d) / det(Sigma2d + eps2d I))``, clamped below at ``0.005``.
        camera_model: ``"pinhole"``, ``"ortho"`` or ``"fisheye"``; the Pallas and CuTe
            backends handle ``"pinhole"`` and ``"ortho"``, and ``"fisheye"`` runs in pure JAX.
        opacities: Optional opacities, ``(..., N)``. When given, Gaussians whose opacity, times
            the compensation when it is computed, is below ``1/255`` are culled, and the radii
            shrink to the extent where the alpha falls to ``1/255``.
        _compute_cam_grad: Internal. When ``False``, no gradient is propagated to ``viewmats``.
        _visible_only: Internal fused trainer VJP only. Except for radii, values and gradients
            of invisible rows are unspecified and must not be consumed.
        _defer_activation_bwd: Pallas trainer only. Take raw scales/logits, return opacity in
            the compensation slot and defer both activation derivatives to SelectiveAdam.

    Returns:
        With ``packed=False``, the tuple ``(radii, means2d, depths, conics, compensations)``.

        - ``radii``: ``int32`` radii along x and y in pixels, ``(..., C, N, 2)``.
        - ``means2d``: Projected means in pixels, ``(..., C, N, 2)``.
        - ``depths``: Camera-space depths ``z``, ``(..., C, N)``.
        - ``conics``: Upper triangles ``(xx, xy, yy)`` of the inverse blurred 2D covariances,
          ``(..., C, N, 3)``.
        - ``compensations``: ``(..., C, N)``, or ``None`` when ``calc_compensations=False``.

        With ``packed=True``, the visible pairs are listed in (batch, camera, Gaussian) order
        as ``batch_ids``, ``camera_ids``, ``gaussian_ids`` and ``indptr``, followed by the five
        arrays above with a single leading ``nnz`` dimension. The ids are ``int32`` arrays of
        shape ``(nnz,)``, where ``batch_ids`` indexes the flattened batch dimensions ``...``.
        ``indptr`` of shape ``(B * C + 1,)``, with ``B`` the number of batch elements, holds
        the start of the entries of each (batch, camera) image.
    """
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
            packed_slots=_packed_slots,
            visible_only=_visible_only,
            defer_activation_bwd=_defer_activation_bwd,
            tile_count_spec=_tile_count_spec,
        )
    if _tile_count_spec is not None:
        raise ValueError("_tile_count_spec is only supported on the Pallas backend")
    if _defer_activation_bwd:
        raise ValueError("_defer_activation_bwd is only supported on the Pallas backend")
    if _packed_slots is not None:
        raise ValueError("_packed_slots is only supported on the Pallas backend")
    if _use_pallas_tpu(means.dtype) and proj_base_supported:
        from .pallas.tpu.projection import fully_fused_projection_tpu

        return fully_fused_projection_tpu(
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
    """Project 3D Gaussians with the unscented transform (3DGUT) for general camera models.

    Each Gaussian is represented by seven sigma points that are projected through the full
    camera model, including lens distortion, rolling shutter and external distortion; their
    weighted mean and covariance give the 2D mean and covariance, to which ``eps2d`` is added
    before inversion into a conic. A Gaussian is culled when its sigma points do not project
    validly (see ``ut_params``), its quaternion, scales or 2D covariance are degenerate, its
    depth lies outside ``[near_plane, far_plane]``, its bounding box lies outside the image
    (except for ``"lidar"``), both radii are at most ``radius_clip`` or, with ``opacities``, it
    is too transparent; culled entries have zero radii and zero outputs. The Pallas and CuTe
    backends stop gradients at the inputs. Non-array arguments are static.

    Args:
        means: World-space means, ``(..., N, 3)``.
        quats: Rotations as ``(w, x, y, z)`` quaternions, ``(..., N, 4)``.
        scales: Per-axis scales, ``(..., N, 3)``.
        opacities: Optional opacities, ``(..., N)``, used for culling and tighter radii as in
            :func:`fully_fused_projection`.
        viewmats: World-to-camera matrices, ``(..., C, 4, 4)``; with a rolling shutter, the
            poses at the start of the exposure.
        Ks: Camera intrinsics, ``(..., C, 3, 3)``.
        width: Image width in pixels.
        height: Image height in pixels.
        eps2d: Value added to the diagonal of each 2D covariance.
        near_plane: Near clipping depth.
        far_plane: Far clipping depth.
        radius_clip: Gaussians whose radii are both at most this many pixels are culled.
        calc_compensations: When ``True``, also return the opacity compensation of
            :func:`fully_fused_projection`.
        camera_model: ``"pinhole"``, ``"ortho"``, ``"fisheye"``, ``"ftheta"`` or ``"lidar"``.
        ut_params: Sigma-point parameters and validity rules; ``None`` uses the defaults of
            :class:`UnscentedTransformParameters`.
        radial_coeffs: Optional radial distortion coefficients, ``(..., C, 6)`` for
            ``"pinhole"`` or ``(..., C, 4)`` for ``"fisheye"``.
        tangential_coeffs: Optional tangential distortion coefficients for ``"pinhole"``,
            ``(..., C, 2)``.
        thin_prism_coeffs: Optional thin-prism distortion coefficients for ``"pinhole"``,
            ``(..., C, 4)``.
        ftheta_coeffs: F-theta distortion parameters, required for ``"ftheta"``.
        lidar_coeffs: Spinning LiDAR model, required for ``"lidar"``.
        external_distortion_coeffs: Optional external distortion model applied in addition to
            the camera model.
        rolling_shutter: Readout direction of a rolling shutter;
            ``RollingShutterType.GLOBAL`` projects with ``viewmats`` only.
        viewmats_rs: World-to-camera matrices at the end of the exposure, ``(..., C, 4, 4)``,
            used with a rolling shutter.
        global_z_order: When ``True``, ``depths`` are camera-space ``z``; when ``False``, they
            are Euclidean distances from the camera center, which ``"lidar"`` and ``"ftheta"``
            then also use for near and far culling.

    Returns:
        ``(radii, means2d, depths, conics, compensations)`` with the shapes of the
        ``packed=False`` output of :func:`fully_fused_projection`. For ``"lidar"``,
        ``means2d`` and ``radii`` are (azimuth, elevation) angles in radians multiplied by
        ``1024``.
    """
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
    _packed_slots: tuple[Array, int] | None = None,
    _ell_opacities: Array | None = None,
    _ell_include_lp_pad: bool = True,
):
    """Project 2D Gaussian surfels (2DGS) onto the image plane of every camera.

    For each surfel and camera, computes the ray-to-splat transform used by
    :func:`rasterize_to_pixels_2dgs`, the screen-space center and bounding radii, the depth and
    the camera-space normal. A surfel is culled when its projection is degenerate, its depth
    lies outside the open interval ``(near_plane, far_plane)``, its bounding box lies outside
    the image or both radii are at most ``radius_clip``; culled entries have zero radii and
    zero outputs. Non-array arguments are static.

    Args:
        means: World-space surfel centers, ``(..., N, 3)``.
        quats: Rotations as ``(w, x, y, z)`` quaternions, ``(..., N, 4)``.
        scales: Scales, ``(..., N, 3)``; only the two in-plane components are used.
        viewmats: World-to-camera matrices, ``(..., C, 4, 4)``.
        Ks: Camera intrinsics, ``(..., C, 3, 3)``.
        width: Image width in pixels.
        height: Image height in pixels.
        eps2d: Accepted for API compatibility; it has no effect.
        near_plane: Near clipping depth.
        far_plane: Far clipping depth.
        radius_clip: Surfels whose radii are both at most this many pixels are culled.
        packed: When ``True``, return only the visible (camera, surfel) pairs in the packed
            layout of :func:`fully_fused_projection`; this mode cannot be traced under
            ``jax.jit`` or ``jax.vmap``.
        sparse_grad: Accepted for API compatibility; it has no effect.
        _compute_cam_grad: Internal. When ``False``, no gradient is propagated to ``viewmats``.
        _packed_slots: Internal. Precomputed packed scatter slots and capacity (Pallas only).
        _ell_opacities: Internal. Optional ``(..., N)`` opacities on unpacked Pallas calls to fuse
            conservative enclosing AccuTile ``(ell_means2d, ell_conics)`` emission into projection.

    Returns:
        With ``packed=False``, the tuple ``(radii, means2d, depths, ray_transforms, normals)``.

        - ``radii``: ``int32`` radii along x and y in pixels, ``(..., C, N, 2)``.
        - ``means2d``: Projected centers in pixels, ``(..., C, N, 2)``.
        - ``depths``: Camera-space depths ``z``, ``(..., C, N)``.
        - ``ray_transforms``: ``K`` times the matrix whose columns are the two scaled tangent
          axes and the center of the surfel in camera space, ``(..., C, N, 3, 3)``.
        - ``normals``: Surfel normals in camera space, oriented towards the camera,
          ``(..., C, N, 3)``.

        With ``packed=True``, ``batch_ids``, ``camera_ids``, ``gaussian_ids`` and ``indptr``
        followed by the five arrays above with a single leading ``nnz`` dimension, as in
        :func:`fully_fused_projection`.
    """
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
            packed_slots=_packed_slots,
            ell_opacities=_ell_opacities if not packed else None,
            ell_include_lp_pad=_ell_include_lp_pad,
        )
    if _packed_slots is not None:
        raise ValueError("_packed_slots is only supported on the Pallas backend")
    if _ell_opacities is not None:
        raise ValueError("_ell_opacities is only supported on the unpacked Pallas backend")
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
    _return_compact_vis: bool = False,
    _ell_means2d: Array | None = None,
    _lp_filter_inv_sq: float | None = None,
    _precomputed_counts: tuple[Array, bool] | None = None,
    _return_tpu_chunks: bool = False,
):
    """Find the tiles overlapped by each projected Gaussian and sort the intersections.

    Every Gaussian with nonzero radii is paired with the tiles covered by its bounding box; when
    ``conics`` and ``opacities`` are both given, a pair is kept only if the Gaussian's alpha
    reaches ``1/255`` inside the tile. The sorted pairs feed :func:`isect_offset_encode` and the
    rasterizers. Non-array arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` when
            ``packed=True``.
        radii: ``int32`` radii in pixels, ``(..., C, N, 2)`` or ``(nnz, 2)``; Gaussians with a
            zero radius are skipped.
        depths: Depths that order the intersections within a tile, ``(..., C, N)`` or
            ``(nnz,)``.
        tile_size: Tile edge length in pixels.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.
        sort: When ``True``, sort the intersections by image, tile and depth; when ``False``,
            they are returned unsorted.
        segmented: Accepted for API compatibility; it has no effect.
        packed: When ``True``, the inputs use the packed layout of
            :func:`fully_fused_projection`.
        n_images: Number of images; required when ``packed=True`` and ignored otherwise.
        image_ids: Image index of each packed entry, ``(nnz,)``, for example
            ``batch_ids * C + camera_ids``; required when ``packed=True``.
        gaussian_ids: Gaussian index of each packed entry, ``(nnz,)``; required by the pure
            JAX backend when ``packed=True``, although the outputs do not depend on it.
        conics: Optional conics, ``(..., C, N, 3)`` or ``(nnz, 3)``; together with
            ``opacities``, enables the per-tile alpha test.
        opacities: Optional opacities, ``(..., C, N)`` or ``(nnz,)``; together with
            ``conics``, enables the per-tile alpha test.
        max_isects: Capacity of ``isect_ids`` and ``flatten_ids``. When given, both have
            exactly this length, intersections beyond it are dropped and unused slots are
            padding. When ``None``, the length is exact in eager mode, and under ``jax.jit`` a
            backend-specific capacity derived from the numbers of Gaussians and tiles is used.
        _skip_tail: Internal. When ``True``, the Pallas and CuTe backends may leave the padding
            unfilled, so readers must stop at the pair count; the pure JAX backend ignores it.
        _return_pair_count: Internal. When ``True``, append the number of stored intersections
            as a ``(1,)`` ``int32`` array.
        _return_overflow: Internal. When ``True``, append ``pair_count``, ``required`` and
            ``overflow``, each of shape ``(1,)``: the number of stored intersections, the
            ``max_isects`` that holds every intersection on the active backend, and whether
            intersections were dropped. It takes precedence over ``_return_pair_count``.
        _coalesced_emit: Internal tuning switch of the Pallas and CuTe kernels; ``None``
            selects the default, and the pure JAX backend ignores it.
        _return_det_perm: Internal. When ``True``, append the row layout that
            ``rasterize_to_pixels(..., deterministic=True)`` accepts as ``_det_perm``, or
            ``None`` when the active backend does not provide one.
        _return_compact_vis: Internal. When ``True`` on eligible Pallas depth-first calls, emit
            ascending compact visible indices in ``flatten_ids`` and append
            ``(vis_ids, vis_count)``, or ``None`` when compaction is inactive.
        _ell_means2d: Internal. Optional shifted ellipse center array matching ``means2d`` shape
            for Pallas AccuTile bounds clipped to the ``(means2d, radii)`` projection AABB.

    Returns:
        The tuple ``(tiles_per_gauss, isect_ids, flatten_ids)``, extended as requested by the
        internal options.

        - ``tiles_per_gauss``: ``int32`` number of tiles intersected by each Gaussian, with
          the shape of ``depths``.
        - ``isect_ids``: Intersection keys, ``(n_isects,)``. With ``jax_enable_x64``, they are
          ``int64`` with ``image_id << tile_bits | tile_id`` in the upper 32 bits and a depth
          key in the lower 32 bits; otherwise they are ``uint32`` and hold only
          ``image_id << tile_bits | tile_id``. Here ``tile_id = ty * tile_width + tx`` and
          ``tile_bits`` is the number of bits needed for ``tile_width * tile_height`` tiles.
        - ``flatten_ids``: ``int32`` index of the Gaussian of each intersection into the
          flattened ``(..., C, N)`` arrays, or into the packed entries, ``(n_isects,)``;
          padding slots hold ``-1``.
    """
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
            return_compact_vis=_return_compact_vis,
            ell_means2d=_ell_means2d,
            lp_filter_inv_sq=_lp_filter_inv_sq,
            precomputed_counts=_precomputed_counts,
        )
        comp = None
        if _return_compact_vis:
            *res, comp = res
        if _return_det_perm:
            *res, perm = res
        out = (*res, res[4] > res[3]) if _return_overflow else tuple(res)
        if _return_det_perm:
            out = (*out, perm)
        if _return_compact_vis:
            out = (*out, comp)
        return (*out, None) if _return_tpu_chunks else out
    if _use_pallas_tpu(depths.dtype):
        from .pallas.tpu.isect import isect_tiles_tpu

        res = isect_tiles_tpu(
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
            skip_tail=_skip_tail,
            return_pair_count=_return_pair_count,
            return_overflow=_return_overflow,
            return_packed_chunks=_return_tpu_chunks,
        )
        tpu_chunks = None
        if _return_tpu_chunks:
            *res, tpu_chunks = res
        out = tuple(res)
        if _return_det_perm:
            out = (*out, None)
        if _return_compact_vis:
            out = (*out, None)
        return (*out, tpu_chunks) if _return_tpu_chunks else out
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
        if _return_det_perm:
            out = (*out, None)
        if _return_compact_vis:
            out = (*out, None)
        return (*out, None) if _return_tpu_chunks else out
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
    if _return_det_perm:
        out = (*out, None)
    if _return_compact_vis:
        out = (*out, None)
    return (*out, None) if _return_tpu_chunks else out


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
    """Find the angular LiDAR tiles overlapped by each projected Gaussian.

    The spinning-LiDAR counterpart of :func:`isect_tiles`: the tiles are the elevation and
    azimuth bins of ``lidar.tiling``, azimuth wrap-around is handled, and footprints that
    contain no LiDAR rays are skipped. Tile ``ty * n_bins_azimuth + tx`` covers elevation bin
    ``ty`` and azimuth bin ``tx``, so :func:`isect_offset_encode` takes
    ``tile_width=lidar.tiling.n_bins_azimuth`` and
    ``tile_height=lidar.tiling.n_bins_elevation``. Outputs, padding and the internal options
    follow :func:`isect_tiles`. Non-array arguments are static.

    Args:
        lidar: Spinning LiDAR model; its ``tiling`` defines the tile grid.
        means2d: Projected (azimuth, elevation) angles in radians multiplied by ``1024``,
            ``(..., C, N, 2)`` or ``(nnz, 2)``, as returned by
            :func:`fully_fused_projection_with_ut` with ``camera_model="lidar"``.
        radii: ``int32`` angular radii in the same units, ``(..., C, N, 2)`` or ``(nnz, 2)``.
        depths: Depths that order the intersections within a tile, ``(..., C, N)`` or
            ``(nnz,)``.
        sort: When ``True``, sort the intersections by image, tile and depth.
        segmented: Accepted for API compatibility; it has no effect.
        packed: When ``True``, the inputs use the packed layout of
            :func:`fully_fused_projection`.
        n_images: Number of images; required when ``packed=True`` and ignored otherwise.
        image_ids: Image index of each packed entry, ``(nnz,)``; required when ``packed=True``.
        gaussian_ids: Gaussian index of each packed entry, ``(nnz,)``; required by the pure
            JAX backend when ``packed=True``, although the outputs do not depend on it.
        max_isects: Capacity of the intersection arrays, as in :func:`isect_tiles`.
        _skip_tail: Internal; see :func:`isect_tiles`.
        _return_pair_count: Internal; see :func:`isect_tiles`.
        _return_overflow: Internal; see :func:`isect_tiles`.

    Returns:
        ``(tiles_per_gauss, isect_ids, flatten_ids)`` as described in :func:`isect_tiles`,
        extended as requested by the internal options.
    """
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
    """Encode sorted intersection keys as the start offset of every tile.

    The offset of a tile is the index of its first intersection in the sorted ``isect_ids`` and
    ``flatten_ids``; its intersections end where those of the next tile begin, and those of the
    last tile at the end of the valid entries. Integer arguments are static.

    Args:
        isect_ids: Sorted intersection keys from :func:`isect_tiles` or
            :func:`isect_tiles_lidar`, ``(n_isects,)``.
        n_images: Number of images, that is, the product of the image batch dimensions
            ``(..., C)``.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.
        _pair_count: Internal. Optional ``(1,)`` number of valid keys at the front of a padded
            ``isect_ids``, as returned by ``isect_tiles(..., _return_pair_count=True)``; the
            Pallas and CuTe backends search only that prefix, and the pure JAX backend ignores
            it.

    Returns:
        Offsets of shape ``(n_images, tile_height, tile_width)``, ``int64`` when
        ``jax_enable_x64`` is enabled and ``int32`` otherwise.
    """
    isect_ids = jnp.asarray(isect_ids)
    if _use_pallas(jnp.float32):
        from .pallas.isect import isect_offset_encode_pallas

        return isect_offset_encode_pallas(
            isect_ids, n_images, tile_width, tile_height, pair_count=_pair_count
        )
    if _use_pallas_tpu(jnp.float32):
        from .pallas.tpu.isect import isect_offset_encode_tpu

        return isect_offset_encode_tpu(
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
    """Build the active-tile layout for rendering a sparse set of pixels.

    Groups the requested pixels by tile and records, for each tile that contains at least one
    of them, a bitmask of the requested pixels. The outputs drive :func:`isect_tiles_sparse`
    and the sparse rasterization functions. The layout is computed in pure JAX on every
    backend, and the integer arguments are static.

    Args:
        pixels: Integer pixel coordinates ``(row, col)``, ``(P, 2)``; a pixel of an image must
            not appear twice.
        image_ids: Image index of each pixel, ``(P,)``.
        n_images: Number of images.
        tile_size: Tile edge length in pixels.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.

    Returns:
        Five arrays, in this order.

        - ``active_tiles``: ``int32`` ids ``(image * tile_height + ty) * tile_width + tx`` of
          the tiles that contain requested pixels, in ascending order, ``(AT,)``. Under
          ``jax.jit``, ``AT`` is ``min(P, n_images * tile_height * tile_width)`` and unused
          entries are ``-1``.
        - ``active_tile_mask``: Boolean tile mask, ``(n_images, tile_height, tile_width)``.
        - ``tile_pixel_mask``: Bitmask of the requested pixels of each active tile in raster
          order, least significant bit first, ``(AT, words)``. The words are ``uint64`` when
          ``jax_enable_x64`` is enabled and ``uint32`` otherwise, and ``words`` is the number
          of them needed for ``tile_size * tile_size`` bits.
        - ``tile_pixel_cumsum``: ``int32`` inclusive prefix sum of the number of requested
          pixels per active tile, ``(AT,)``; a single zero when ``P`` is zero.
        - ``pixel_map``: ``int32`` permutation of the pixels, ``(P,)``; entry ``k`` is the
          index in ``pixels`` of the ``k``-th pixel ordered by tile and by raster position
          within the tile.
    """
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
    """Find tile intersections restricted to the active tiles of a sparse layout.

    The sparse counterpart of :func:`isect_tiles` followed by :func:`isect_offset_encode`: only
    intersections with the tiles in ``active_tiles`` are kept, grouped by active tile and
    sorted by depth within each tile. Integer arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., N, 2)`` with leading dimensions that
            flatten to ``n_images`` images, or ``(nnz, 2)`` when ``image_ids`` is given.
        radii: ``int32`` radii in pixels, ``(..., N, 2)`` or ``(nnz, 2)``.
        depths: Depths, ``(..., N)`` or ``(nnz,)``.
        tile_mask: Boolean tile mask, ``(n_images, tile_height, tile_width)``; accepted for API
            compatibility and not read, since ``active_tiles`` defines the active tiles.
        active_tiles: Ascending ids of the active tiles from
            :func:`build_sparse_tile_layout`, ``(AT,)``; negative entries receive no
            intersections.
        n_images: Number of images.
        tile_size: Tile edge length in pixels.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.
        image_ids: Image index of each packed entry, ``(nnz,)``; when given, the inputs use
            the packed layout.
        max_isects: Capacity of ``flatten_ids``. When given, it has exactly this length,
            intersections beyond it are dropped and unused slots hold ``-1``. When ``None``,
            the length is exact in eager mode and backend-specific under ``jax.jit``.

    Returns:
        ``(tile_offsets, flatten_ids)``. ``tile_offsets`` of shape ``(AT + 1,)`` holds the
        start of the intersections of each active tile in ``flatten_ids``, followed by their
        total number. ``flatten_ids`` of shape ``(n_isects,)`` holds the ``int32`` index of the
        Gaussian of each intersection into the flattened inputs.
    """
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
    _compact_vis: tuple[Array, Array] | None = None,
    _radii: Array | None = None,
    _skip_invisible_zero: bool = False,
    _mask_sh_grad: bool = False,
    _pack_sh3: tuple[Array, Array, Array, Array] | None = None,
    _tpu_packed_chunks: tuple[Array, Array, Array] | None = None,
) -> tuple[Array, Array]:
    """Rasterize projected 3D Gaussians into images by tile-based alpha compositing.

    Each pixel composites, front to back, the Gaussians that intersect its tile, with
    ``alpha = min(0.99, opacity * exp(-sigma))`` and ``sigma`` half the conic quadratic form at
    the pixel center. Contributions with ``alpha < 1/255`` are skipped, and compositing stops
    before a contribution would bring the transmittance to ``1e-4`` or below. Integer and
    boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles ``(xx, xy, yy)`` of the inverse 2D covariances,
            ``(..., C, N, 3)`` or ``(nnz, 3)``.
        colors: Colors or features with ``D`` channels, ``(..., C, N, D)`` or ``(nnz, D)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        isect_offsets: Per-tile start offsets from :func:`isect_offset_encode`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections from :func:`isect_tiles`, ``(n_isects,)``; they
            index the flattened Gaussian arrays, and negative entries mark padding.
        backgrounds: Optional background colors, ``(..., C, D)``, weighted by the final
            transmittance; ``None`` means zero.
        masks: Optional boolean tile mask, ``(..., C, tile_height, tile_width)``; pixels of
            masked-out tiles receive only the background and zero alpha.
        packed: Accepted for API compatibility; it has no effect, since ``flatten_ids`` index
            the flattened inputs of either layout.
        absgrad: When ``True`` and ``absgrad_carrier`` is given, the backward pass also
            accumulates absolute ``means2d`` gradients; without a carrier it has no effect.
        absgrad_carrier: Optional array with the shape of ``means2d`` whose values are not
            read. With ``absgrad=True``, its gradient receives, for each Gaussian, the sum
            over pixels of the component-wise absolute values of the ``means2d`` gradients.
        deterministic: When ``True``, make the backward pass bitwise reproducible by summing
            the per-tile gradients of each Gaussian in a fixed order. Supported by the Pallas
            backend for ``tile_size=16`` and at most 8 channels, and by the pure JAX backend on
            CPU; other configurations raise ``NotImplementedError``.
        _pair_count: Internal. Optional ``(1,)`` number of valid entries of a padded
            ``flatten_ids``, as returned by ``isect_tiles(..., _return_pair_count=True)``; the
            Pallas and CuTe backends read no entries past it, and the pure JAX backend ignores
            it.
        _has_alpha_grad: Internal. When ``False``, the Pallas and CuTe backward passes treat
            the cotangent of ``render_alphas`` as zero; the pure JAX backend ignores it.
        _det_perm: Internal. Row layout returned by ``isect_tiles(..., _return_det_perm=True)``
            for these ``flatten_ids``; with ``deterministic=True``, the Pallas backend uses it
            instead of rebuilding it, and the other backends ignore it.
        _compact_vis: Internal. Optional ``(vis_ids, vis_count)`` pair returned by
            ``isect_tiles(..., _return_compact_vis=True)`` on the Pallas backend when
            ``flatten_ids`` stores ascending compact visible indices.
        _radii: Internal. Optional projected radii used on the Pallas backend to skip culled
            entries during uncompacted AoS attribute packing.
        _skip_invisible_zero: Internal. When ``True``, skip zero-initializing wide backward
            gradient buffers on 32-row warps where all entries have ``radii <= 0`` (only safe when
            every downstream consumer masks those buffers on ``radii > 0``).
        _mask_sh_grad: Internal. Apply the deferred SH clamp derivative in the Pallas RGB
            backward pass, before the color gradient atomics.
        _pack_sh3: Internal. In compact Pallas training, evaluate RGB from SH0 in ``colors``
            and the flattened (means, view matrix, SHN, active degree) during AoS packing.

    Returns:
        ``(render_colors, render_alphas)`` of shapes ``(..., C, image_height, image_width, D)``
        and ``(..., C, image_height, image_width, 1)``.
    """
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
            compact_vis=_compact_vis,
            radii=_radii,
            skip_invisible_zero=_skip_invisible_zero,
            mask_sh_grad=_mask_sh_grad,
            sh3=_pack_sh3,
        )
    if _mask_sh_grad or _pack_sh3 is not None:
        raise ValueError("_mask_sh_grad and _pack_sh3 are only supported on the Pallas backend")
    if _use_pallas_tpu(colors.dtype) and tile_size <= 16 and cdim <= 64:
        from .pallas.tpu.rasterize import rasterize_3dgs_tpu

        return rasterize_3dgs_tpu(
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
            prepacked_chunks=_tpu_packed_chunks,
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
    """Rasterize projected 3D Gaussians at a sparse set of pixels.

    Renders only the pixels described by the layout of :func:`build_sparse_tile_layout`, using
    the intersections of :func:`isect_tiles_sparse` and the compositing rules of
    :func:`rasterize_to_pixels`. The outputs follow the order of the ``pixels`` given to
    :func:`build_sparse_tile_layout`. Integer and boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        colors: Colors or features with ``D`` channels, ``(..., C, N, D)`` or ``(nnz, D)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        image_ids: Image index of each pixel, ``(P,)``; accepted for API compatibility and not
            read, since the image of each pixel is decoded from ``active_tiles``.
        active_tiles: Active tile ids from :func:`build_sparse_tile_layout`, ``(AT,)``.
        tile_offsets: Per-active-tile offsets from :func:`isect_tiles_sparse`, ``(AT + 1,)``.
        flatten_ids: Intersections from :func:`isect_tiles_sparse`, ``(n_isects,)``.
        tile_pixel_mask: Requested-pixel bitmask of each active tile, ``(AT, words)``.
        tile_pixel_cumsum: Inclusive prefix sum of the requested pixels per active tile,
            ``(AT,)``.
        pixel_map: Pixel permutation from :func:`build_sparse_tile_layout`, ``(P,)``.
        image_width: Accepted for API compatibility; not read.
        image_height: Accepted for API compatibility; not read.
        tile_size: Tile edge length in pixels.
        tile_width: Number of tiles along the image width.
        tile_height: Number of tiles along the image height.
        backgrounds: Optional background colors weighted by the final transmittance. With
            ``packed=False`` and a camera dimension in ``means2d``, ``(..., C, D)``; otherwise a
            single ``(D,)`` color shared by all images or one per image, ``(n_images, D)``.
            ``None`` means zero.
        masks: Optional boolean tile mask. With ``packed=False`` and a camera dimension in
            ``means2d``, ``(..., C, tile_height, tile_width)``; otherwise a single
            ``(tile_height, tile_width)`` mask or one per image,
            ``(n_images, tile_height, tile_width)``. Pixels of masked-out tiles receive only the
            background.
        packed: Whether the Gaussian arrays use the packed layout; it selects how
            ``backgrounds`` and ``masks`` are interpreted.
        absgrad: Accepted for API compatibility; it has no effect.

    Returns:
        ``(render_colors, render_alphas)`` of shapes ``(P, D)`` and ``(P, 1)``.
    """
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
        assert lidar_coeffs is not None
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
    """Rasterize 3D Gaussians by evaluating them along per-pixel rays (3DGUT Eval3D).

    Unlike :func:`rasterize_to_pixels`, which evaluates projected 2D Gaussians, this function
    generates a world-space ray for every pixel from the camera model, or takes it from
    ``rays``, and evaluates each Gaussian at the point of maximum density along that ray;
    Gaussians whose point of maximum density lies behind the ray origin are skipped. The
    compositing rules are those of :func:`rasterize_to_pixels`. Non-array arguments are static.

    Args:
        means: World-space means, ``(..., N, 3)``.
        quats: Rotations as ``(w, x, y, z)`` quaternions, ``(..., N, 4)``.
        scales: Per-axis scales, ``(..., N, 3)``.
        colors: Colors or features with ``D`` channels, ``(..., C, N, D)``.
        opacities: Opacities, ``(..., C, N)``.
        viewmats: World-to-camera matrices, ``(..., C, 4, 4)``; with a rolling shutter, the
            poses at the start of the exposure.
        Ks: Camera intrinsics, ``(..., C, 3, 3)``.
        image_width: Image width in pixels; for ``"lidar"``, the number of LiDAR columns.
        image_height: Image height in pixels; for ``"lidar"``, the number of LiDAR rows.
        tile_size: Tile edge length in pixels; not used for ``"lidar"``, whose tiles follow
            ``lidar_coeffs.tiling``.
        isect_offsets: Per-tile start offsets from :func:`isect_offset_encode`,
            ``(..., C, tile_height, tile_width)``.
        flatten_ids: Sorted intersections into the flattened ``(..., C, N)`` arrays,
            ``(n_isects,)``.
        backgrounds: Optional background colors, ``(..., C, D)``, weighted by the final
            transmittance; ``None`` means zero.
        masks: Optional boolean tile mask, ``(..., C, tile_height, tile_width)``; pixels of
            masked-out tiles receive only the background.
        camera_model: ``"pinhole"``, ``"ortho"``, ``"fisheye"``, ``"ftheta"`` or ``"lidar"``.
        ut_params: Accepted for API compatibility; it has no effect.
        rays: Optional world-space rays, ``(..., C, image_height, image_width, 6)``, holding
            the origin followed by the direction of each pixel's ray; when given, they replace
            the rays of the camera model, and the directions are normalized internally.
        radial_coeffs: Optional radial distortion coefficients, ``(..., C, 6)`` for
            ``"pinhole"`` or ``(..., C, 4)`` for ``"fisheye"``.
        tangential_coeffs: Optional tangential distortion coefficients for ``"pinhole"``,
            ``(..., C, 2)``.
        thin_prism_coeffs: Optional thin-prism distortion coefficients for ``"pinhole"``,
            ``(..., C, 4)``.
        ftheta_coeffs: F-theta distortion parameters, required for ``"ftheta"``.
        lidar_coeffs: Spinning LiDAR model, required for ``"lidar"``.
        external_distortion_coeffs: Optional external distortion model applied in addition to
            the camera model.
        rolling_shutter: Readout direction of a rolling shutter;
            ``RollingShutterType.GLOBAL`` uses ``viewmats`` only.
        viewmats_rs: World-to-camera matrices at the end of the exposure, ``(..., C, 4, 4)``,
            used with a rolling shutter.
        use_hit_distance: When ``True``, the last channel of ``colors`` is replaced by the
            distance from the ray origin to each Gaussian's point of maximum density.
        return_normals: Accepted for API compatibility; this function does not return
            normals.
        renderer_config: Accepted for API compatibility; it has no effect.

    Returns:
        ``(render_colors, render_alphas)`` of shapes ``(..., C, image_height, image_width, D)``
        and ``(..., C, image_height, image_width, 1)``.
    """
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
    _compact_vis: tuple[Array, Array] | None = None,
    _radii: Array | None = None,
    _skip_invisible_zero: bool = False,
    _skip_aux_outputs: bool = False,
    _skip_median: bool = False,
) -> tuple[Array, Array, Array, Array, Array]:
    """Rasterize 2D Gaussian surfels (2DGS) into images by tile-based alpha compositing.

    Each surfel is evaluated through ``ray_transforms`` at the intersection of the pixel ray
    with its plane; the larger of this response and that of a screen-space filter around
    ``means2d`` is used. Compositing follows :func:`rasterize_to_pixels`. Besides colors and
    alphas, the function renders normals, the depth distortion term and the median depth; the
    latter two take depth from the last channel of ``colors``. Integer and boolean arguments
    are static.

    Args:
        means2d: Projected centers in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        ray_transforms: Ray-to-splat transforms from :func:`fully_fused_projection_2dgs`,
            ``(..., C, N, 3, 3)`` or ``(nnz, 3, 3)``.
        colors: Colors or features with ``D`` channels, ``(..., C, N, D)`` or ``(nnz, D)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        normals: Camera-space normals, ``(..., C, N, 3)`` or ``(nnz, 3)``.
        densify: Array with the shape of ``means2d`` whose values are not read; its gradient
            receives, for each surfel, the accumulated screen-space positional gradient used
            for densification.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        isect_offsets: Per-tile start offsets from :func:`isect_offset_encode`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections into the flattened surfel arrays, ``(n_isects,)``.
        backgrounds: Optional background colors, ``(..., C, D)``, weighted by the final
            transmittance; ``None`` means zero.
        masks: Optional boolean tile mask, ``(..., C, tile_height, tile_width)``; pixels of
            masked-out tiles receive only the background.
        packed: Accepted for API compatibility; it has no effect.
        absgrad: When ``True``, the gradient of ``densify`` accumulates absolute per-pixel
            values.
        distloss: When ``True``, compute the depth distortion term into ``render_distort``;
            otherwise that output is zero.
        _pair_count: Internal; see :func:`rasterize_to_pixels`.
        _compact_vis: Internal; see :func:`rasterize_to_pixels`.
        _radii: Internal; see :func:`rasterize_to_pixels`.
        _skip_invisible_zero: Internal; see :func:`rasterize_to_pixels`.
        _skip_aux_outputs: Internal. When ``True`` on the fused Pallas path, omit accumulating
            rendered normal and median-depth outputs (and normal Split-K checkpoints) to reduce
            forward register pressure when only color/alpha are consumed.
        _skip_median: Internal. When ``True`` on the fused Pallas path, permit sparse Split-K
            forward merging when normals/distortion are computed without exact median depth.

    Returns:
        ``(render_colors, render_alphas, render_normals, render_distort, render_median)`` with
        shapes ``(..., C, H, W, D)``, ``(..., C, H, W, 1)``, ``(..., C, H, W, 3)``,
        ``(..., C, H, W, 1)`` and ``(..., C, H, W, 1)``, where ``H`` is ``image_height`` and
        ``W`` is ``image_width``. ``render_median`` carries no gradient.
    """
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
            compact_vis=_compact_vis,
            radii=_radii,
            skip_invisible_zero=_skip_invisible_zero,
            skip_aux_outputs=_skip_aux_outputs,
            skip_median=_skip_median,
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
    """List the (Gaussian, pixel, image) triples that contribute within a range of batches.

    Supports iterative rasterization. The intersections of each tile are taken in batches of
    ``tile_size * tile_size`` entries, and batches ``range_start`` to ``range_end - 1`` are
    replayed from the given per-pixel transmittances with the compositing rules of
    :func:`rasterize_to_pixels`, recording every contributing Gaussian. The output length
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
        isect_offsets: Per-tile start offsets from :func:`isect_offset_encode`,
            ``(..., C, tile_height, tile_width)``.
        flatten_ids: Sorted intersections from :func:`isect_tiles`, ``(n_isects,)``.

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
    """List the (surfel, pixel, image) triples that contribute within a range of batches (2DGS).

    The 2DGS counterpart of :func:`rasterize_to_indices_in_range`, evaluating surfels as in
    :func:`rasterize_to_pixels_2dgs`. The output length depends on the data, so this function
    cannot be traced under ``jax.jit``. Integer arguments are static.

    Args:
        range_start: First batch to process (inclusive), ``>= 0``.
        range_end: End of the batch range (exclusive). It may be arbitrarily large, as in
            :func:`rasterize_to_indices_in_range`.
        transmittances: Transmittance of each pixel before batch ``range_start``,
            ``(..., C, image_height, image_width)``.
        means2d: Projected centers in pixels, ``(..., C, N, 2)``.
        ray_transforms: Ray-to-splat transforms from :func:`fully_fused_projection_2dgs`,
            ``(..., C, N, 3, 3)``.
        opacities: Opacities, ``(..., C, N)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        isect_offsets: Per-tile start offsets from :func:`isect_offset_encode`,
            ``(..., C, tile_height, tile_width)``.
        flatten_ids: Sorted intersections from :func:`isect_tiles`, ``(n_isects,)``.

    Returns:
        ``(gaussian_ids, pixel_ids, image_ids)`` as described in
        :func:`rasterize_to_indices_in_range`.

    Raises:
        ValueError: If ``range_start`` is negative.
    """
    if range_start < 0:
        raise ValueError(f"range_start must be >= 0, got {range_start}")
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
    """Count the Gaussians that contribute to each pixel and accumulate their alpha.

    A Gaussian contributes to a pixel when it is composited under the rules of
    :func:`rasterize_to_pixels`. Integer and boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        image_width: Image width in pixels.
        image_height: Image height in pixels.
        tile_size: Tile edge length in pixels.
        tile_offsets: Per-tile start offsets from :func:`isect_offset_encode`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections from :func:`isect_tiles`, ``(n_isects,)``.
        packed: Accepted for API compatibility; it has no effect.

    Returns:
        ``(num_contributing_gaussians, alphas)``, the ``int32`` count and the ``float32``
        accumulated alpha of each pixel, both of shape ``(..., C, image_height, image_width)``.
    """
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
    """Count the contributing Gaussians and accumulate their alpha at a sparse set of pixels.

    The sparse counterpart of :func:`rasterize_num_contributing_gaussians`, using the layout of
    :func:`build_sparse_tile_layout` and the intersections of :func:`isect_tiles_sparse`. The
    outputs follow the order of the ``pixels`` given to :func:`build_sparse_tile_layout`.
    Integer and boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        active_tiles: Active tile ids from :func:`build_sparse_tile_layout`, ``(AT,)``.
        tile_offsets: Per-active-tile offsets from :func:`isect_tiles_sparse`, ``(AT + 1,)``.
        flatten_ids: Intersections from :func:`isect_tiles_sparse`, ``(n_isects,)``.
        tile_pixel_mask: Requested-pixel bitmask of each active tile, ``(AT, words)``.
        tile_pixel_cumsum: Inclusive prefix sum of the requested pixels per active tile,
            ``(AT,)``.
        pixel_map: Pixel permutation from :func:`build_sparse_tile_layout`, ``(P,)``.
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
    """List the contributing Gaussians of each pixel with their blending weights.

    Contributions are found as in :func:`rasterize_num_contributing_gaussians` and stored front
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
        tile_offsets: Per-tile start offsets from :func:`isect_offset_encode`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections from :func:`isect_tiles`, ``(n_isects,)``.
        num_contributing_gaussians: Per-pixel counts from
            :func:`rasterize_num_contributing_gaussians`; only used to choose ``K``.
        packed: When ``False``, the ids are Gaussian indices in ``[0, N)``; when ``True``,
            they index the packed entries.

    Returns:
        ``(ids, weights)``, the ``int32`` Gaussian ids and their ``float32`` blending weights
        ``alpha * T``, both of shape ``(..., C, image_height, image_width, K)``.
    """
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
    """List the contributing Gaussians and their blending weights at a sparse set of pixels.

    The sparse counterpart of :func:`rasterize_contributing_gaussian_ids`, using the layout of
    :func:`build_sparse_tile_layout` and the intersections of :func:`isect_tiles_sparse`. The
    rows follow the order of the ``pixels`` given to :func:`build_sparse_tile_layout`, and
    ``K`` is chosen as in :func:`rasterize_contributing_gaussian_ids`. Integer and boolean
    arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        active_tiles: Active tile ids from :func:`build_sparse_tile_layout`, ``(AT,)``.
        tile_offsets: Per-active-tile offsets from :func:`isect_tiles_sparse`, ``(AT + 1,)``.
        flatten_ids: Intersections from :func:`isect_tiles_sparse`, ``(n_isects,)``.
        tile_pixel_mask: Requested-pixel bitmask of each active tile, ``(AT, words)``.
        tile_pixel_cumsum: Inclusive prefix sum of the requested pixels per active tile,
            ``(AT,)``.
        pixel_map: Pixel permutation from :func:`build_sparse_tile_layout`, ``(P,)``.
        num_contributing_gaussians: Per-pixel counts from
            :func:`rasterize_num_contributing_gaussians_sparse`; only used to choose ``K``.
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
    """List the ``num_depth_samples`` contributing Gaussians with the largest weights per pixel.

    Among the Gaussians that contribute to each pixel (see
    :func:`rasterize_num_contributing_gaussians`), keeps the ``num_depth_samples`` with the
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
        tile_offsets: Per-tile start offsets from :func:`isect_offset_encode`,
            ``(..., C, tile_height, tile_width)``; their leading dimensions set the batch
            shape of the outputs.
        flatten_ids: Sorted intersections from :func:`isect_tiles`, ``(n_isects,)``.
        num_depth_samples: Number ``S`` of Gaussians kept per pixel.
        packed: When ``False``, the ids are Gaussian indices in ``[0, N)``; when ``True``,
            they index the packed entries.

    Returns:
        ``(ids, weights)``, the ``int32`` Gaussian ids and their ``float32`` blending weights,
        both of shape ``(..., C, image_height, image_width, S)``.
    """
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
    """List the contributing Gaussians with the largest weights at a sparse set of pixels.

    The sparse counterpart of :func:`rasterize_top_contributing_gaussian_ids`, using the
    layout of :func:`build_sparse_tile_layout` and the intersections of
    :func:`isect_tiles_sparse`. The rows follow the order of the ``pixels`` given to
    :func:`build_sparse_tile_layout`. Integer and boolean arguments are static.

    Args:
        means2d: Projected means in pixels, ``(..., C, N, 2)``, or ``(nnz, 2)`` for packed
            inputs.
        conics: Upper triangles of the inverse 2D covariances, ``(..., C, N, 3)`` or
            ``(nnz, 3)``.
        opacities: Opacities, ``(..., C, N)`` or ``(nnz,)``.
        active_tiles: Active tile ids from :func:`build_sparse_tile_layout`, ``(AT,)``.
        tile_offsets: Per-active-tile offsets from :func:`isect_tiles_sparse`, ``(AT + 1,)``.
        flatten_ids: Intersections from :func:`isect_tiles_sparse`, ``(n_isects,)``.
        tile_pixel_mask: Requested-pixel bitmask of each active tile, ``(AT, words)``.
        tile_pixel_cumsum: Inclusive prefix sum of the requested pixels per active tile,
            ``(AT,)``.
        pixel_map: Pixel permutation from :func:`build_sparse_tile_layout`, ``(P,)``.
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
    if _use_pallas_tpu(param.dtype):
        from .pallas.tpu.selective_adam import selective_adam_tpu

        return selective_adam_tpu(param, param_grad, exp_avg, exp_avg_sq, valid, lr, b1, b2, eps)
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
    "FOV",
    "BivariateWindshieldModelParameters",
    "CameraModel",
    "ExternalDistortionModelMeta",
    "ExternalDistortionModelParameters",
    "ExternalDistortionReferencePolynomial",
    "FThetaCameraDistortionParameters",
    "FThetaPolynomialType",
    "LidarTiling",
    "RollingShutterType",
    "RowOffsetStructuredSpinningLidarModelParameters",
    "RowOffsetStructuredSpinningLidarModelParametersExt",
    "SpinningDirection",
    "UnscentedTransformParameters",
    "accumulate",
    "accumulate_2dgs",
    "accumulate_eval3d",
    "adam",
    "build_sparse_tile_layout",
    "create_camera_model",
    "fully_fused_projection",
    "fully_fused_projection_2dgs",
    "fully_fused_projection_with_ut",
    "has_2dgs",
    "has_3dgs",
    "has_3dgut",
    "has_adam",
    "has_camera_wrappers",
    "has_losses",
    "has_reloc",
    "isect_offset_encode",
    "isect_tiles",
    "isect_tiles_lidar",
    "isect_tiles_sparse",
    "persp_proj",
    "proj",
    "quat_scale_to_covar_preci",
    "rasterize_contributing_gaussian_ids",
    "rasterize_contributing_gaussian_ids_sparse",
    "rasterize_num_contributing_gaussians",
    "rasterize_num_contributing_gaussians_sparse",
    "rasterize_to_indices_in_range",
    "rasterize_to_indices_in_range_2dgs",
    "rasterize_to_pixels",
    "rasterize_to_pixels_2dgs",
    "rasterize_to_pixels_eval3d",
    "rasterize_to_pixels_eval3d_extra",
    "rasterize_to_pixels_sparse",
    "rasterize_top_contributing_gaussian_ids",
    "rasterize_top_contributing_gaussian_ids_sparse",
    "renderer_config_mixed_batch",
    "renderer_config_parallel_batch",
    "spherical_harmonics",
    "spherical_harmonics_l0",
    "spherical_harmonics_l1_plus",
    "world_to_cam",
]
