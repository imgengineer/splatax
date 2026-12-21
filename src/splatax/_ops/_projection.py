# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Spherical harmonics and fused projection primitive dispatchers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from .._cameras import (
    CameraModel,
    ExternalDistortionModelParameters,
    FThetaCameraDistortionParameters,
    RollingShutterType,
    UnscentedTransformParameters,
)
from .._impl import (
    _fully_fused_projection,
    _fully_fused_projection_2dgs,
    _fully_fused_projection_with_ut,
    _spherical_harmonics,
    _spherical_harmonics_l0,
    _spherical_harmonics_l1_plus,
)
from .._lidar import RowOffsetStructuredSpinningLidarModelParametersExt
from ._backend import _use_cute, _use_pallas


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
        from ..pallas.sh import spherical_harmonics_pallas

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
    if _use_cute(means.dtype) and sh_dtype_ok and sh_supported:
        from ..kernels.sh import spherical_harmonics_cute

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
            visible_only=_visible_only,
            radii_mask=_radii_mask,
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
        from ..pallas.projection import fully_fused_projection_pallas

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
    if _packed_slots is not None:
        raise ValueError("_packed_slots is only supported on the Pallas backend")
    if _use_cute(means.dtype) and proj_base_supported:
        from ..kernels.projection import fully_fused_projection_cute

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
            visible_only=_visible_only,
            defer_activation_bwd=_defer_activation_bwd,
            tile_count_spec=_tile_count_spec,
        )
    if _tile_count_spec is not None:
        raise ValueError("_tile_count_spec is only supported on the Pallas and CuTe backends")
    if _defer_activation_bwd:
        raise ValueError("_defer_activation_bwd is only supported on the Pallas and CuTe backends")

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
        from ..pallas.projection_ut import fully_fused_projection_ut_pinhole_pallas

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
        from ..kernels.projection_ut import fully_fused_projection_ut_pinhole_cute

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
        from ..pallas.projection_ut import fully_fused_projection_ut_pallas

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
        from ..kernels.projection_ut import fully_fused_projection_ut_cute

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
    _visible_only: bool = False,
    _vis_words: bool = False,
    _defer_activation_bwd: bool = False,
    _tile_count_spec: tuple[int, int, int] | tuple[int, int, int, bool] | None = None,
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
        _visible_only: Internal, fused trainer only (unpacked Pallas). Leave the outputs of
            culled entries, and with one camera their gradients, unwritten except for radii.
        _vis_words: Internal (unpacked Pallas). Append visibility words, ``int32``
            ``(..., C, ceil(N / 32))``: bit ``j`` of word ``w`` is set when both radii of
            surfel ``32 * w + j`` are positive.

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
        from ..pallas.projection_2dgs import fully_fused_projection_2dgs_pallas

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
            visible_only=_visible_only,
            vis_words=_vis_words,
            defer_activation_bwd=_defer_activation_bwd,
            tile_count_spec=_tile_count_spec,
        )
    if _defer_activation_bwd:
        raise ValueError("_defer_activation_bwd for 2DGS is only supported on the Pallas backend")
    if _tile_count_spec is not None:
        raise ValueError("_tile_count_spec for 2DGS is only supported on the Pallas backend")
    if _packed_slots is not None:
        raise ValueError("_packed_slots is only supported on the Pallas backend")
    if _use_cute(means.dtype) and proj2d_base_supported:
        from ..kernels.projection_2dgs import fully_fused_projection_2dgs_cute

        if packed and (_ell_opacities is not None or _visible_only or _vis_words):
            raise ValueError(
                "_ell_opacities, _visible_only and _vis_words require packed=False on the CuTe or Pallas backend"
            )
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
            ell_opacities=_ell_opacities if not packed else None,
            ell_include_lp_pad=_ell_include_lp_pad,
            visible_only=_visible_only,
            vis_words=_vis_words,
        )
    if _ell_opacities is not None:
        raise ValueError("_ell_opacities is only supported on the unpacked CuTe or Pallas backend")
    if _visible_only or _vis_words:
        raise ValueError(
            "_visible_only and _vis_words are only supported on the CuTe or Pallas backend"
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
