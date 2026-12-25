# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pure-JAX Unscented Transform (3DGUT) projection matching gsplat's _torch_impl_ut.py."""

from __future__ import annotations

import math

import jax.numpy as jnp
from jax import Array

from ..cameras import (
    CameraModel,
    ExternalDistortionModelParameters,
    FThetaCameraDistortionParameters,
    RollingShutterType,
    UnscentedTransformParameters,
    create_camera_model,
    interpolate_pose7,
    viewmat_to_pose7,
    world_point_to_cam_pose7,
)
from ..constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, MIN_COMPENSATION
from ..lidar import RowOffsetStructuredSpinningLidarModelParametersExt
from ..numerics import _mask_nonfinite_rows, _quat_to_rotmat


def _fully_fused_projection_with_ut(
    means: Array,  # [..., N, 3]
    quats: Array,  # [..., N, 4]
    scales: Array,  # [..., N, 3]
    opacities: Array | None,  # [..., N] or None
    viewmats: Array,  # [..., C, 4, 4]
    Ks: Array,  # [..., C, 3, 3]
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
) -> tuple[Array, Array, Array, Array, Array | None]:
    """Non-differentiable Unscented Transform projection for arbitrary distorted/RS/LiDAR cameras."""
    ut = UnscentedTransformParameters() if ut_params is None else ut_params
    dtype = jnp.float32
    means = jnp.asarray(means, dtype=dtype)
    quats = jnp.asarray(quats, dtype=dtype)
    scales = jnp.asarray(scales, dtype=dtype)
    viewmats = jnp.asarray(viewmats, dtype=dtype)
    Ks = jnp.asarray(Ks, dtype=dtype)
    finite, means, quats, scales = _mask_nonfinite_rows(means, quats, scales)

    D = 3.0
    lam = ut.alpha * ut.alpha * (D + ut.kappa) - D
    denom = D + lam
    w0_m = lam / denom
    w0_c = lam / denom + (1.0 - ut.alpha * ut.alpha + ut.beta)
    wi = 1.0 / (2.0 * denom)
    wm = jnp.array([w0_m, wi, wi, wi, wi, wi, wi], dtype=dtype)  # [7]
    wc = jnp.array([w0_c, wi, wi, wi, wi, wi, wi], dtype=dtype)  # [7]

    # 7 world-space sigma points: [..., N, 7, 3]
    R = _quat_to_rotmat(quats)  # [..., N, 3, 3]
    sqrt_d_lam = math.sqrt(denom)
    deltas = sqrt_d_lam * (R * scales[..., None, :])  # columns are delta_0, delta_1, delta_2
    d0, d1, d2 = deltas[..., :, 0], deltas[..., :, 1], deltas[..., :, 2]
    sigma_pts = jnp.stack(
        [means, means + d0, means + d1, means + d2, means - d0, means - d1, means - d2],
        axis=-2,
    )  # [..., N, 7, 3]

    # Expand to [..., C, N, 7, 3]
    C = viewmats.shape[-3]
    sigma_c = jnp.broadcast_to(
        sigma_pts[..., None, :, :, :], (*means.shape[:-2], C, means.shape[-2], 7, 3)
    )
    pose0 = viewmat_to_pose7(viewmats)[..., :, None, None, :]  # [..., C, 1, 1, 7]
    pose1 = (
        None
        if viewmats_rs is None
        else viewmat_to_pose7(jnp.asarray(viewmats_rs, dtype=dtype))[..., :, None, None, :]
    )

    # Expand camera intrinsics & distortion to broadcast over [N, 7]
    Ks_exp = Ks[..., :, None, None, :, :]
    rad_exp = (
        None
        if radial_coeffs is None
        else jnp.asarray(radial_coeffs, dtype=dtype)[..., :, None, None, :]
    )
    tan_exp = (
        None
        if tangential_coeffs is None
        else jnp.asarray(tangential_coeffs, dtype=dtype)[..., :, None, None, :]
    )
    tp_exp = (
        None
        if thin_prism_coeffs is None
        else jnp.asarray(thin_prism_coeffs, dtype=dtype)[..., :, None, None, :]
    )

    cam = create_camera_model(
        Ks_exp,
        width,
        height,
        camera_model=camera_model,
        radial_coeffs=rad_exp,
        tangential_coeffs=tan_exp,
        thin_prism_coeffs=tp_exp,
        ftheta_coeffs=ftheta_coeffs,
        lidar_coeffs=lidar_coeffs,
        external_distortion_coeffs=external_distortion_coeffs,
        rolling_shutter=rolling_shutter,
    )

    proj_pts, valid_pts = cam.world_point_to_image_point_shutter_pose(
        sigma_c, pose0, pose1, margin_factor=ut.in_image_margin_factor
    )  # [..., C, N, 7, 2], [..., C, N, 7]

    if ut.require_all_sigma_points_valid:
        valid_ut = jnp.all(valid_pts, axis=-1)
    else:
        valid_ut = jnp.any(valid_pts, axis=-1)

    # Weighted mean and 2x2 covariance
    means2d = jnp.einsum("s,...cnsi->...cni", wm, proj_pts)  # [..., C, N, 2]
    diff = proj_pts - means2d[..., None, :]  # [..., C, N, 7, 2]
    cov00 = jnp.sum(wc * diff[..., 0] * diff[..., 0], axis=-1)
    cov01 = jnp.sum(wc * diff[..., 0] * diff[..., 1], axis=-1)
    cov11 = jnp.sum(wc * diff[..., 1] * diff[..., 1], axis=-1)

    # Center camera-space coordinates for depth & culling
    pose_mid = (
        viewmat_to_pose7(viewmats)
        if (rolling_shutter == RollingShutterType.GLOBAL or viewmats_rs is None)
        else interpolate_pose7(
            viewmat_to_pose7(viewmats),
            viewmat_to_pose7(jnp.asarray(viewmats_rs, dtype=dtype)),
            jnp.full(viewmats.shape[:-2], 0.5, dtype=dtype),
        )
    )
    means_c = world_point_to_cam_pose7(pose_mid[..., :, None, :], means[..., None, :, :])
    radial_dist = jnp.linalg.norm(means_c, axis=-1)
    use_radial_culling = (not global_z_order) and (camera_model in ("lidar", "ftheta"))
    cull_depth = radial_dist if use_radial_culling else means_c[..., 2]
    depths = means_c[..., 2] if global_z_order else radial_dist

    eps_f32 = float(jnp.finfo(dtype).eps)
    q_ok = jnp.sum(quats * quats, axis=-1) > eps_f32
    s_ok = jnp.all(scales > eps_f32, axis=-1)
    geom_ok = jnp.broadcast_to((finite & q_ok & s_ok)[..., None, :], depths.shape)

    det_orig = cov00 * cov11 - cov01 * cov01
    c00 = cov00 + eps2d
    c01 = cov01
    c11 = cov11 + eps2d
    det_blur = c00 * c11 - c01 * c01
    cov_ok = (det_blur > 0.0) & (c00 > 0.0) & (c11 > 0.0)
    safe_det = jnp.where(cov_ok, det_blur, 1.0)
    inv_det = jnp.where(cov_ok, 1.0 / safe_det, 0.0)
    conics = jnp.stack([c11 * inv_det, -c01 * inv_det, c00 * inv_det], axis=-1)

    compensations = None
    if calc_compensations:
        ratio = jnp.where(cov_ok, det_orig / safe_det, 0.0)
        compensations = jnp.sqrt(jnp.maximum(MIN_COMPENSATION * MIN_COMPENSATION, ratio))

    valid = valid_ut & geom_ok & cov_ok & (cull_depth >= near_plane) & (cull_depth <= far_plane)

    extend = jnp.full_like(depths, GAUSSIAN_EXTEND)
    if opacities is not None:
        eff_opac = jnp.broadcast_to(jnp.asarray(opacities, dtype=dtype)[..., None, :], depths.shape)
        if compensations is not None:
            eff_opac = eff_opac * compensations
        valid = valid & (eff_opac >= ALPHA_THRESHOLD)
        extend = jnp.minimum(
            GAUSSIAN_EXTEND,
            jnp.sqrt(2.0 * jnp.log(jnp.maximum(eff_opac, ALPHA_THRESHOLD) / ALPHA_THRESHOLD)),
        )

    # Eigenvalue-bounded tight radii
    b_half = 0.5 * (c00 + c11)
    disc = jnp.maximum(0.01, b_half * b_half - det_blur)
    lam1 = b_half + jnp.sqrt(disc)
    r1 = extend * jnp.sqrt(jnp.maximum(0.0, lam1))
    rx = jnp.ceil(jnp.minimum(extend * jnp.sqrt(jnp.maximum(0.0, c00)), r1))
    ry = jnp.ceil(jnp.minimum(extend * jnp.sqrt(jnp.maximum(0.0, c11)), r1))

    valid = valid & (jnp.maximum(rx, ry) > radius_clip)
    if camera_model != "lidar":
        valid = (
            valid
            & (means2d[..., 0] + rx > 0.0)
            & (means2d[..., 0] - rx < float(width))
            & (means2d[..., 1] + ry > 0.0)
            & (means2d[..., 1] - ry < float(height))
        )

    radii = jnp.where(valid[..., None], jnp.stack([rx, ry], axis=-1), 0.0).astype(jnp.int32)
    means2d = jnp.where(valid[..., None], means2d, 0.0)
    depths = jnp.where(valid, depths, 0.0)
    conics = jnp.where(valid[..., None], conics, 0.0)
    if compensations is not None:
        compensations = jnp.where(valid, compensations, 0.0)
    return radii, means2d, depths, conics, compensations
