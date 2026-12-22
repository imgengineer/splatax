# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Stateless functional camera projection and back-projection operations (Layer 1).

All operations are implemented in pure JAX with exact autodiff (including
implicit-function-theorem differentiation through iterative distortion and
polynomial Newton inversions) and support CPU and GPU execution.
"""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from splatax.geometry.functional import quaternion as _geom_quat

from ..models.cameras.types import (
    BivariateWindshieldDistortion,
    CameraProjection,
    ExternalDistortion,
    FThetaProjection,
    NoExternalDistortion,
    OpenCVFisheyeProjection,
    OpenCVPinholeProjection,
    ReferencePolynomial,
    ShutterType,
)
from ..models.common.pose import DynamicPose, Pose
from ..models.common.utils import (
    poses_to_matrix,
    valid_flags_to_indices,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)
from .return_types import (
    ImagePointsReturn,
    WorldPointsToImagePointsReturn,
    WorldRaysReturn,
)

_DENOM_EPS = 1e-12
_MIN_RADIAL_DIST = 0.8
_MAX_RADIAL_DIST = 1.2
_FTHETA_NEWTON_EPS = 1e-10
_FTHETA_IFT_DF_EPS = 1e-10
_FISHEYE_RAY_XY_NORM_EPS = 1e-6
_FISHEYE_IFT_DF_EPS = 1e-10
_MAX_ROLLING_SHUTTER_ITERATIONS = 12


def _ts_dtype(*timestamps: int):
    if not jax.config.jax_enable_x64 and any(not -(1 << 31) <= t < 1 << 31 for t in timestamps):
        raise ValueError("Timestamps exceed int32. Enable JAX x64 or use relative microseconds.")
    return jnp.int64 if jax.config.jax_enable_x64 else jnp.int32


def _timestamp_bounds(
    start_timestamp_us: int | None, end_timestamp_us: int | None
) -> tuple[int, int]:
    if start_timestamp_us is None and end_timestamp_us is None:
        return 0, 0
    if start_timestamp_us is None or end_timestamp_us is None:
        raise ValueError("start_timestamp_us and end_timestamp_us must be provided together")
    return int(start_timestamp_us), int(end_timestamp_us)


def _check_pair(projection: object, external_distortion: object) -> None:
    if external_distortion is None:
        raise TypeError(
            "external_distortion=None is not supported; pass NoExternalDistortion() explicitly"
        )
    if not isinstance(
        projection,
        (OpenCVPinholeProjection, FThetaProjection, OpenCVFisheyeProjection),
    ):
        raise TypeError(f"Unsupported camera projection: {type(projection).__name__}")
    if not isinstance(external_distortion, (NoExternalDistortion, BivariateWindshieldDistortion)):
        raise TypeError(f"Unsupported external distortion: {type(external_distortion).__name__}")


def _safe_nonzero(x: Array) -> Array:
    return jnp.where(jnp.abs(x) >= _DENOM_EPS, x, jnp.where(x < 0.0, -_DENOM_EPS, _DENOM_EPS))


def _normalize3(v: Array) -> Array:
    sq = jnp.sum(v * v, axis=-1, keepdims=True)
    safe_sq = jnp.maximum(sq, 1e-20)
    return jnp.where(sq > 0.0, v * jax.lax.rsqrt(safe_sq), jnp.zeros_like(v))


def _interpolate_dynamic_pose(dynamic_pose: DynamicPose, alpha: Array) -> tuple[Array, Array]:
    """Interpolate a DynamicPose at normalized time ``alpha`` -> ``(t (..., 3), q_wxyz (..., 4))``."""
    alpha_arr = jnp.asarray(alpha, dtype=jnp.float32)
    t0 = jnp.asarray(dynamic_pose.start_pose.translation, dtype=jnp.float32).reshape(3)
    t1 = jnp.asarray(dynamic_pose.end_pose.translation, dtype=jnp.float32).reshape(3)
    q0_xyzw = wxyz_to_xyzw(
        jnp.asarray(dynamic_pose.start_pose.rotation, dtype=jnp.float32).reshape(4)
    )
    q1_xyzw = wxyz_to_xyzw(
        jnp.asarray(dynamic_pose.end_pose.rotation, dtype=jnp.float32).reshape(4)
    )

    t = t0 + (t1 - t0) * alpha_arr[..., None]
    q0_b = jnp.broadcast_to(q0_xyzw, (*alpha_arr.shape, 4))
    q1_b = jnp.broadcast_to(q1_xyzw, (*alpha_arr.shape, 4))
    q_xyzw = _geom_quat.quat_slerp(q0_b, q1_b, alpha_arr)
    return t, xyzw_to_wxyz(q_xyzw)


def mean_pose_to_static_pose(dynamic_pose: DynamicPose) -> Pose:
    """Interpolate a :class:`DynamicPose` at mid-frame ``t = 0.5`` into a static :class:`Pose`."""
    t, q_wxyz = _interpolate_dynamic_pose(dynamic_pose, jnp.asarray(0.5, dtype=jnp.float32))
    return Pose(translation=t, rotation=q_wxyz)


def relative_frame_times(
    image_points: Array,
    resolution: tuple[int, int],
    shutter_type: ShutterType | int,
) -> Array:
    """Compute per-point relative shutter time in ``[0, 1]`` from pixel coordinates."""
    pts = jnp.asarray(image_points, dtype=jnp.float32)
    width, height = int(resolution[0]), int(resolution[1])
    safe_w = float(max(width, 2) - 1)
    safe_h = float(max(height, 2) - 1)
    st = ShutterType(int(shutter_type))
    if st == ShutterType.ROLLING_TOP_TO_BOTTOM:
        return jnp.floor(pts[..., 1]) / safe_h
    if st == ShutterType.ROLLING_BOTTOM_TO_TOP:
        return (float(height) - jnp.ceil(pts[..., 1])) / safe_h
    if st == ShutterType.ROLLING_LEFT_TO_RIGHT:
        return jnp.floor(pts[..., 0]) / safe_w
    if st == ShutterType.ROLLING_RIGHT_TO_LEFT:
        return (float(width) - jnp.ceil(pts[..., 0])) / safe_w
    return jnp.zeros(pts.shape[:-1], dtype=pts.dtype)


def _timestamps_from_relative(rel_times: Array, start_us: int, end_us: int) -> Array:
    duration = end_us - start_us
    dtype = _ts_dtype(start_us, end_us, duration)
    # Keep absolute microseconds out of the float32 shutter calculation.
    offset = (rel_times * duration).astype(dtype)
    return jnp.asarray(start_us, dtype=dtype) + offset


# ---------------------------------------------------------------------------
# Bivariate windshield distortion
# ---------------------------------------------------------------------------


def _eval_poly_2d(x: Array, y: Array, c: Array, order: int) -> Array:
    if order == 0:
        return jnp.broadcast_to(c[0], jnp.broadcast_shapes(x.shape, y.shape))
    if order == 1:
        y0 = c[0] + x * c[1]
        y1 = c[2]
        return y0 + y * y1
    if order == 2:
        y0 = c[0] + x * (c[1] + x * c[2])
        y1 = c[3] + x * c[4]
        y2 = c[5]
        return y0 + y * (y1 + y * y2)
    if order == 3:
        y0 = c[0] + x * (c[1] + x * (c[2] + x * c[3]))
        y1 = c[4] + x * (c[5] + x * c[6])
        y2 = c[7] + x * c[8]
        y3 = c[9]
        return y0 + y * (y1 + y * (y2 + y * y3))
    y0 = c[0] + x * (c[1] + x * (c[2] + x * (c[3] + x * c[4])))
    y1 = c[5] + x * (c[6] + x * (c[7] + x * c[8]))
    y2 = c[9] + x * (c[10] + x * c[11])
    y3 = c[12] + x * c[13]
    y4 = c[14]
    return y0 + y * (y1 + y * (y2 + y * (y3 + y * y4)))


def _apply_external_distortion(
    rays: Array,
    external_distortion: ExternalDistortion,
    *,
    is_undistort: bool,
) -> Array:
    if isinstance(external_distortion, NoExternalDistortion):
        return rays
    ref = int(external_distortion.reference_polynomial)
    use_second = (ref == int(ReferencePolynomial.FORWARD)) == is_undistort
    coeffs = jnp.asarray(external_distortion.distortion_coeffs, dtype=rays.dtype)
    base = 21 if use_second else 0
    h_poly = coeffs[base : base + 6]
    v_poly = coeffs[base + 6 : base + 21]

    ray_norm = _normalize3(rays)
    phi = jnp.arcsin(jnp.clip(ray_norm[..., 0], -1.0 + 1e-7, 1.0 - 1e-7))
    theta = jnp.arcsin(jnp.clip(ray_norm[..., 1], -1.0 + 1e-7, 1.0 - 1e-7))
    adj_phi = _eval_poly_2d(phi, theta, h_poly, external_distortion.h_poly_degree)
    adj_theta = _eval_poly_2d(phi, theta, v_poly, external_distortion.v_poly_degree)
    x = jnp.sin(adj_phi)
    y = jnp.sin(adj_theta)
    xy_norm = x * x + y * y
    clamped = jnp.clip(1.0 - xy_norm, 0.0, 1.0)
    z_sign = jnp.where(ray_norm[..., 2] >= 0.0, 1.0, -1.0)
    z = jnp.sqrt(jnp.maximum(clamped, 1e-20)) * jnp.where(clamped > 0.0, 1.0, 0.0) * z_sign
    return jnp.stack([x, y, z], axis=-1)


# ---------------------------------------------------------------------------
# OpenCV pinhole model
# ---------------------------------------------------------------------------


def _opencv_compute_distortion(
    x: Array, y: Array, k: Array, p: Array, s: Array
) -> tuple[Array, Array, Array, Array]:
    r2 = x * x + y * y
    xy_prod = x * y
    a1 = 2.0 * xy_prod
    a2 = r2 + 2.0 * x * x
    a3 = r2 + 2.0 * y * y
    num = 1.0 + r2 * (k[0] + r2 * (k[1] + r2 * k[2]))
    den = _safe_nonzero(1.0 + r2 * (k[3] + r2 * (k[4] + r2 * k[5])))
    icD = num / den
    delta_x = p[0] * a1 + p[1] * a2 + r2 * (s[0] + r2 * s[1])
    delta_y = p[0] * a3 + p[1] * a1 + r2 * (s[2] + r2 * s[3])
    return icD, delta_x, delta_y, r2


def _project_opencv_pinhole(
    rays: Array, proj: OpenCVPinholeProjection, resolution: tuple[int, int] | None = None
) -> tuple[Array, Array]:
    res_w, res_h = proj.resolution if resolution is None else resolution
    res_x, res_y = float(res_w), float(res_h)
    fx = _safe_nonzero(jnp.asarray(proj.focal_length[0], dtype=rays.dtype))
    fy = _safe_nonzero(jnp.asarray(proj.focal_length[1], dtype=rays.dtype))
    cx = jnp.asarray(proj.principal_point[0], dtype=rays.dtype)
    cy = jnp.asarray(proj.principal_point[1], dtype=rays.dtype)
    k = jnp.asarray(proj.radial_coeffs, dtype=rays.dtype)
    p = jnp.asarray(proj.tangential_coeffs, dtype=rays.dtype)
    s = jnp.asarray(proj.thin_prism_coeffs, dtype=rays.dtype)

    in_front = rays[..., 2] > 0.0
    safe_z = jnp.where(in_front, rays[..., 2], 1.0)
    x = rays[..., 0] / safe_z
    y = rays[..., 1] / safe_z
    icD, dx, dy, r2 = _opencv_compute_distortion(x, y, k, p, s)

    out_radial = (icD < _MIN_RADIAL_DIST) | (icD > _MAX_RADIAL_DIST)
    res_len = jnp.sqrt(jnp.asarray(res_x * res_x + res_y * res_y, dtype=rays.dtype))
    inv_sqrt_r2 = jnp.where(r2 > 0.0, jax.lax.rsqrt(jnp.maximum(r2, 1e-20)), 0.0)
    clamped_u = x * res_len * inv_sqrt_r2 + cx
    clamped_v = y * res_len * inv_sqrt_r2 + cy

    normal_u = (x * icD + dx) * fx + cx
    normal_v = (y * icD + dy) * fy + cy

    u = jnp.where(in_front, jnp.where(out_radial, clamped_u, normal_u), 0.0)
    v = jnp.where(in_front, jnp.where(out_radial, clamped_v, normal_v), 0.0)
    img_pts = jnp.stack([u, v], axis=-1)
    valid = (
        in_front
        & jnp.isfinite(u)
        & jnp.isfinite(v)
        & (u >= 0.0)
        & (u < res_x)
        & (v >= 0.0)
        & (v < res_y)
    )
    return img_pts, valid


def _backproject_opencv_pinhole(image_points: Array, proj: OpenCVPinholeProjection) -> Array:
    dtype = image_points.dtype
    fx = _safe_nonzero(jnp.asarray(proj.focal_length[0], dtype=dtype))
    fy = _safe_nonzero(jnp.asarray(proj.focal_length[1], dtype=dtype))
    cx = jnp.asarray(proj.principal_point[0], dtype=dtype)
    cy = jnp.asarray(proj.principal_point[1], dtype=dtype)
    k = jnp.asarray(proj.radial_coeffs, dtype=dtype)
    p = jnp.asarray(proj.tangential_coeffs, dtype=dtype)
    s = jnp.asarray(proj.thin_prism_coeffs, dtype=dtype)

    x0 = (image_points[..., 0] - cx) / fx
    y0 = (image_points[..., 1] - cy) / fy

    # Non-differentiable fixed-point solve to convergence
    x_fp = jax.lax.stop_gradient(x0)
    y_fp = jax.lax.stop_gradient(y0)
    k_sg = jax.lax.stop_gradient(k)
    p_sg = jax.lax.stop_gradient(p)
    s_sg = jax.lax.stop_gradient(s)
    x0_sg = jax.lax.stop_gradient(x0)
    y0_sg = jax.lax.stop_gradient(y0)

    for _ in range(10):
        icD, dx, dy, _ = _opencv_compute_distortion(x_fp, y_fp, k_sg, p_sg, s_sg)
        icD_safe = _safe_nonzero(icD)
        x_fp = (x0_sg - dx) / icD_safe
        y_fp = (y0_sg - dy) / icD_safe

    # One exact IFT step: F(xy_star) = xy0 => xy = xy_star - J^{-1}(F(xy_star) - xy0)
    icD, dx, dy, r2 = _opencv_compute_distortion(x_fp, y_fp, k, p, s)
    Fx = x_fp * icD + dx
    Fy = y_fp * icD + dy
    res_x = Fx - x0
    res_y = Fy - y0

    # Analytic 2x2 Jacobian dF/dxy at frozen xy_star (stop_gradient on J)
    den = _safe_nonzero(1.0 + r2 * (k_sg[3] + r2 * (k_sg[4] + r2 * k_sg[5])))
    inv_den = 1.0 / den
    dnum = k_sg[0] + r2 * (2.0 * k_sg[1] + r2 * 3.0 * k_sg[2])
    dden = k_sg[3] + r2 * (2.0 * k_sg[4] + r2 * 3.0 * k_sg[5])
    icD_sg = jax.lax.stop_gradient(icD)
    dicD_dr2 = (dnum - icD_sg * dden) * inv_den
    dicD_dx = dicD_dr2 * (2.0 * x_fp)
    dicD_dy = dicD_dr2 * (2.0 * y_fp)
    d_dx_dx = (
        p_sg[0] * (2.0 * y_fp)
        + p_sg[1] * (6.0 * x_fp)
        + (s_sg[0] + 2.0 * r2 * s_sg[1]) * (2.0 * x_fp)
    )
    d_dx_dy = (
        p_sg[0] * (2.0 * x_fp)
        + p_sg[1] * (2.0 * y_fp)
        + (s_sg[0] + 2.0 * r2 * s_sg[1]) * (2.0 * y_fp)
    )
    d_dy_dx = (
        p_sg[0] * (2.0 * x_fp)
        + p_sg[1] * (2.0 * y_fp)
        + (s_sg[2] + 2.0 * r2 * s_sg[3]) * (2.0 * x_fp)
    )
    d_dy_dy = (
        p_sg[0] * (6.0 * y_fp)
        + p_sg[1] * (2.0 * x_fp)
        + (s_sg[2] + 2.0 * r2 * s_sg[3]) * (2.0 * y_fp)
    )
    m00 = jax.lax.stop_gradient(icD_sg + x_fp * dicD_dx + d_dx_dx)
    m01 = jax.lax.stop_gradient(x_fp * dicD_dy + d_dx_dy)
    m10 = jax.lax.stop_gradient(y_fp * dicD_dx + d_dy_dx)
    m11 = jax.lax.stop_gradient(icD_sg + y_fp * dicD_dy + d_dy_dy)
    det = m00 * m11 - m01 * m10
    good_det = jnp.abs(det) >= 1e-8
    inv_det = jnp.where(good_det, 1.0 / jnp.where(good_det, det, 1.0), 0.0)
    step_x = inv_det * (m11 * res_x - m01 * res_y)
    step_y = inv_det * (-m10 * res_x + m00 * res_y)
    x = x_fp - step_x
    y = y_fp - step_y

    return _normalize3(jnp.stack([x, y, jnp.ones_like(x)], axis=-1))


# ---------------------------------------------------------------------------
# FTheta model
# ---------------------------------------------------------------------------


def _ftheta_poly_eval(x: Array, c: Array, degree: int) -> Array:
    d = min(degree, c.shape[0] - 1)
    result = jnp.zeros_like(x)
    x_pow = jnp.ones_like(x)
    for i in range(d + 1):
        result = result + c[i] * x_pow
        x_pow = x_pow * x
    return result


def _ftheta_poly_deriv(x: Array, c: Array, degree: int) -> Array:
    d = min(degree, c.shape[0] - 1)
    if d == 0:
        return jnp.zeros_like(x)
    result = jnp.zeros_like(x)
    x_pow = jnp.ones_like(x)
    for i in range(1, d + 1):
        result = result + float(i) * c[i] * x_pow
        x_pow = x_pow * x
    return result


def _ftheta_newton_solve(
    target: Array, initial: Array, poly: Array, degree: int, newton_iters: int
) -> Array:
    sol = jax.lax.stop_gradient(initial)
    tgt = jax.lax.stop_gradient(target)
    p_sg = jax.lax.stop_gradient(poly)
    for _ in range(newton_iters):
        df = _ftheta_poly_deriv(sol, p_sg, degree)
        f = _ftheta_poly_eval(sol, p_sg, degree)
        active = jnp.abs(df) >= _FTHETA_NEWTON_EPS
        safe_df = jnp.where(active, df, 1.0)
        delta = jnp.where(active, (f - tgt) / safe_df, 0.0)
        sol = sol - delta
    return jnp.maximum(sol, 0.0)


def _project_ftheta(
    rays: Array, proj: FThetaProjection, resolution: tuple[int, int] | None = None
) -> tuple[Array, Array]:
    res_w, res_h = proj.resolution if resolution is None else resolution
    dtype = rays.dtype
    pp = jnp.asarray(proj.principal_point, dtype=dtype)
    fw_poly = jnp.asarray(proj.fw_poly, dtype=dtype)
    bw_poly = jnp.asarray(proj.bw_poly, dtype=dtype)
    A = jnp.asarray(proj.A, dtype=dtype)

    in_front = rays[..., 2] > 0.0
    safe_rays = jnp.where(
        in_front[..., None],
        rays,
        jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], dtype=dtype), rays.shape),
    )
    ray_norm = _normalize3(safe_rays)
    cz = jnp.clip(ray_norm[..., 2], -1.0, 1.0)
    # Guard arccos gradient near +/-1
    cz_safe = jnp.clip(cz, -1.0 + 1e-7, 1.0 - 1e-7)
    theta = jnp.where(jnp.abs(cz) < 1.0 - 1e-7, jnp.arccos(cz_safe), jnp.arccos(cz))
    angle_ok = theta <= proj.max_angle

    if int(proj.reference_polynomial) == int(ReferencePolynomial.FORWARD):
        r = _ftheta_poly_eval(theta, fw_poly, proj.fw_poly_degree)
    else:
        init = _ftheta_poly_eval(theta, fw_poly, proj.fw_poly_degree)
        r_star = _ftheta_newton_solve(
            theta, init, bw_poly, proj.bw_poly_degree, proj.newton_iterations
        )
        f_val = _ftheta_poly_eval(r_star, bw_poly, proj.bw_poly_degree)
        df_val = _ftheta_poly_deriv(r_star, bw_poly, proj.bw_poly_degree)
        safe_df = jnp.where(jnp.abs(df_val) > _FTHETA_IFT_DF_EPS, df_val, 1.0)
        r = r_star - (f_val - theta) / safe_df

    xy_sq = ray_norm[..., 0] ** 2 + ray_norm[..., 1] ** 2
    xy_norm = jnp.sqrt(jnp.maximum(xy_sq, 1e-24))
    min2d_clamped = xy_norm <= proj.min_2d_norm
    safe_xy_norm = jnp.where(min2d_clamped, 1.0, xy_norm)
    scale = r / safe_xy_norm
    off_x = ray_norm[..., 0] * scale
    off_y = ray_norm[..., 1] * scale
    xf_x = A[0] * off_x + A[1] * off_y + pp[0]
    xf_y = A[2] * off_x + A[3] * off_y + pp[1]

    u = jnp.where(min2d_clamped, pp[0], xf_x)
    v = jnp.where(min2d_clamped, pp[1], xf_y)
    proj_ok = in_front & angle_ok
    u = jnp.where(proj_ok, u, 0.0)
    v = jnp.where(proj_ok, v, 0.0)
    img_pts = jnp.stack([u, v], axis=-1)
    valid = (
        proj_ok
        & jnp.isfinite(u)
        & jnp.isfinite(v)
        & (u >= 0.0)
        & (u < float(res_w))
        & (v >= 0.0)
        & (v < float(res_h))
    )
    return img_pts, valid


def _backproject_ftheta(image_points: Array, proj: FThetaProjection) -> Array:
    dtype = image_points.dtype
    pp = jnp.asarray(proj.principal_point, dtype=dtype)
    fw_poly = jnp.asarray(proj.fw_poly, dtype=dtype)
    bw_poly = jnp.asarray(proj.bw_poly, dtype=dtype)
    Ainv = jnp.asarray(proj.Ainv, dtype=dtype)

    off_x = image_points[..., 0] - pp[0]
    off_y = image_points[..., 1] - pp[1]
    tx = Ainv[0] * off_x + Ainv[1] * off_y
    ty = Ainv[2] * off_x + Ainv[3] * off_y
    rdist_sq = tx * tx + ty * ty
    rdist = jnp.sqrt(jnp.maximum(rdist_sq, 1e-24))
    min2d_clamped = rdist <= proj.min_2d_norm
    safe_rdist = jnp.where(min2d_clamped, 1.0, rdist)

    if int(proj.reference_polynomial) == int(ReferencePolynomial.BACKWARD):
        theta = _ftheta_poly_eval(safe_rdist, bw_poly, proj.bw_poly_degree)
    else:
        init = _ftheta_poly_eval(safe_rdist, bw_poly, proj.bw_poly_degree)
        theta_star = _ftheta_newton_solve(
            safe_rdist, init, fw_poly, proj.fw_poly_degree, proj.newton_iterations
        )
        f_val = _ftheta_poly_eval(theta_star, fw_poly, proj.fw_poly_degree)
        df_val = _ftheta_poly_deriv(theta_star, fw_poly, proj.fw_poly_degree)
        safe_df = jnp.where(jnp.abs(df_val) > _FTHETA_IFT_DF_EPS, df_val, 1.0)
        theta = theta_star - (f_val - safe_rdist) / safe_df

    scale = jnp.sin(theta) / safe_rdist
    ray_raw = jnp.stack([tx * scale, ty * scale, jnp.cos(theta)], axis=-1)
    ray_unit = _normalize3(ray_raw)
    z_axis = jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], dtype=dtype), ray_unit.shape)
    return jnp.where(min2d_clamped[..., None], z_axis, ray_unit)


# ---------------------------------------------------------------------------
# OpenCV equidistant fisheye model
# ---------------------------------------------------------------------------


def _fisheye_forward_poly(theta: Array, k: Array) -> Array:
    t2 = theta * theta
    return theta * (1.0 + t2 * (k[0] + t2 * (k[1] + t2 * (k[2] + t2 * k[3]))))


def _fisheye_dforward_poly(theta: Array, k: Array) -> Array:
    t2 = theta * theta
    return 1.0 + t2 * (3.0 * k[0] + t2 * (5.0 * k[1] + t2 * (7.0 * k[2] + t2 * (9.0 * k[3]))))


def _project_opencv_fisheye(
    rays: Array,
    proj: OpenCVFisheyeProjection,
    resolution: tuple[int, int] | None = None,
) -> tuple[Array, Array]:
    res_w, res_h = proj.resolution if resolution is None else resolution
    dtype = rays.dtype
    pp = jnp.asarray(proj.principal_point, dtype=dtype)
    fl = jnp.asarray(proj.focal_length, dtype=dtype)
    k = jnp.asarray(proj.forward_poly, dtype=dtype)

    in_front = rays[..., 2] > 0.0
    xy_sq = rays[..., 0] ** 2 + rays[..., 1] ** 2
    raw_xy_norm = jnp.sqrt(jnp.maximum(xy_sq, 1e-24))
    ray_xy_norm = jnp.maximum(raw_xy_norm, _FISHEYE_RAY_XY_NORM_EPS)
    raw_theta = jnp.arctan2(ray_xy_norm, jnp.where(in_front, rays[..., 2], 1.0))
    theta = jnp.minimum(raw_theta, proj.max_angle)
    delta = _fisheye_forward_poly(theta, k)

    u = fl[0] * (delta / ray_xy_norm) * rays[..., 0] + pp[0]
    v = fl[1] * (delta / ray_xy_norm) * rays[..., 1] + pp[1]

    in_bounds = (
        in_front
        & jnp.isfinite(u)
        & jnp.isfinite(v)
        & (u >= 0.0)
        & (u < float(res_w))
        & (v >= 0.0)
        & (v < float(res_h))
    )
    img_pts = jnp.where(in_bounds[..., None], jnp.stack([u, v], axis=-1), 0.0)
    return img_pts, in_bounds


def _backproject_opencv_fisheye(image_points: Array, proj: OpenCVFisheyeProjection) -> Array:
    dtype = image_points.dtype
    pp = jnp.asarray(proj.principal_point, dtype=dtype)
    fl = jnp.asarray(proj.focal_length, dtype=dtype)
    k = jnp.asarray(proj.forward_poly, dtype=dtype)
    ab = jnp.asarray(proj.approx_backward_factor[0], dtype=dtype)

    nx = (image_points[..., 0] - pp[0]) / fl[0]
    ny = (image_points[..., 1] - pp[1]) / fl[1]
    delta_sq = nx * nx + ny * ny
    delta = jnp.sqrt(jnp.maximum(delta_sq, 1e-24))
    min2d_clamped = delta <= proj.min_2d_norm
    safe_delta = jnp.where(min2d_clamped, 1.0, delta)

    # Non-differentiable Newton iterations to x_star
    x = jax.lax.stop_gradient(ab * safe_delta)
    k_sg = jax.lax.stop_gradient(k)
    delta_sg = jax.lax.stop_gradient(safe_delta)
    for _ in range(proj.newton_iterations):
        df_x = _fisheye_dforward_poly(x, k_sg)
        res = _fisheye_forward_poly(x, k_sg) - delta_sg
        x = x - res / jnp.where(jnp.abs(df_x) > 1e-12, df_x, 1.0)

    # Pure IFT one-step correction
    df_val = _fisheye_dforward_poly(x, k_sg)
    f_val = _fisheye_forward_poly(x, k)
    good_df = jnp.abs(df_val) > _FISHEYE_IFT_DF_EPS
    inv_df = jnp.where(good_df, 1.0 / jnp.where(good_df, df_val, 1.0), 0.0)
    theta = x - (f_val - safe_delta) * inv_df

    scale = jnp.sin(theta) / safe_delta
    ray_raw = jnp.stack([nx * scale, ny * scale, jnp.cos(theta)], axis=-1)
    ray_unit = _normalize3(ray_raw)
    z_axis = jnp.broadcast_to(jnp.asarray([0.0, 0.0, 1.0], dtype=dtype), ray_unit.shape)
    return jnp.where(min2d_clamped[..., None], z_axis, ray_unit)


# ---------------------------------------------------------------------------
# Unified dispatch helpers
# ---------------------------------------------------------------------------


def _project_rays_dispatch(
    rays: Array,
    projection: CameraProjection,
    external_distortion: ExternalDistortion,
    resolution: tuple[int, int] | None = None,
) -> tuple[Array, Array]:
    distorted = _apply_external_distortion(rays, external_distortion, is_undistort=False)
    if isinstance(projection, OpenCVPinholeProjection):
        return _project_opencv_pinhole(distorted, projection, resolution)
    if isinstance(projection, FThetaProjection):
        return _project_ftheta(distorted, projection, resolution)
    if isinstance(projection, OpenCVFisheyeProjection):
        return _project_opencv_fisheye(distorted, projection, resolution)
    raise TypeError(f"Unsupported camera projection: {type(projection).__name__}")


def _backproject_points_dispatch(
    image_points: Array,
    projection: CameraProjection,
    external_distortion: ExternalDistortion,
) -> Array:
    if isinstance(projection, OpenCVPinholeProjection):
        rays = _backproject_opencv_pinhole(image_points, projection)
    elif isinstance(projection, FThetaProjection):
        rays = _backproject_ftheta(image_points, projection)
    elif isinstance(projection, OpenCVFisheyeProjection):
        rays = _backproject_opencv_fisheye(image_points, projection)
    else:
        raise TypeError(f"Unsupported camera projection: {type(projection).__name__}")
    return _apply_external_distortion(rays, external_distortion, is_undistort=True)


# ---------------------------------------------------------------------------
# Public Layer 1 functional camera ops
# ---------------------------------------------------------------------------


def camera_rays_to_image_points(
    camera_rays: Array,
    projection: CameraProjection,
    external_distortion: ExternalDistortion,
    *,
    allow_device_transfer: bool = False,
) -> ImagePointsReturn:
    """Project camera-space rays ``(N, 3)`` to image points ``(N, 2)``."""
    del allow_device_transfer
    _check_pair(projection, external_distortion)
    rays = jnp.asarray(camera_rays, dtype=jnp.float32)
    image_points, valid_flag = _project_rays_dispatch(rays, projection, external_distortion)
    return ImagePointsReturn(image_points=image_points, valid_flag=valid_flag)


def image_points_to_camera_rays(
    image_points: Array,
    projection: CameraProjection,
    external_distortion: ExternalDistortion,
    *,
    allow_device_transfer: bool = False,
) -> Array:
    """Back-project image points ``(N, 2)`` to unit camera-space rays ``(N, 3)``."""
    del allow_device_transfer
    _check_pair(projection, external_distortion)
    pts = jnp.asarray(image_points, dtype=jnp.float32)
    return _backproject_points_dispatch(pts, projection, external_distortion)


def project_world_points_mean_pose(
    world_points: Array,
    projection: CameraProjection,
    external_distortion: ExternalDistortion,
    resolution: tuple[int, int],
    dynamic_pose: DynamicPose,
    *,
    start_timestamp_us: int | None = None,
    end_timestamp_us: int | None = None,
    return_T_sensor_world: bool = False,
    return_valid_flag: bool = False,
    return_valid_indices: bool = False,
    return_timestamps: bool = False,
    allow_device_transfer: bool = False,
) -> WorldPointsToImagePointsReturn:
    """Project world points ``(N, 3)`` using the temporally-averaged (mean) sensor pose."""
    del allow_device_transfer
    _check_pair(projection, external_distortion)
    start_us, end_us = _timestamp_bounds(start_timestamp_us, end_timestamp_us)

    pts = jnp.asarray(world_points, dtype=jnp.float32)
    N = pts.shape[0]
    pose_t, pose_r_wxyz = _interpolate_dynamic_pose(
        dynamic_pose, jnp.asarray(0.5, dtype=jnp.float32)
    )
    pose_r_xyzw = wxyz_to_xyzw(pose_r_wxyz)
    q_inv = jnp.concatenate([-pose_r_xyzw[:3], pose_r_xyzw[3:]], axis=-1)

    p_rel = pts - pose_t[None, :]
    cam_pts = _geom_quat.quat_rotate_vector(jnp.broadcast_to(q_inv[None, :], (N, 4)), p_rel)
    in_front = cam_pts[..., 2] > 0.0
    cam_rays = jnp.where(
        in_front[..., None],
        _normalize3(cam_pts),
        jnp.broadcast_to(jnp.asarray([0.0, 0.0, -1.0], dtype=jnp.float32), cam_pts.shape),
    )
    image_points, valid_flag = _project_rays_dispatch(
        cam_rays, projection, external_distortion, resolution=resolution
    )
    valid_flag = valid_flag & in_front
    image_points = jnp.where(in_front[..., None], image_points, 0.0)

    T_sensor_world = None
    if return_T_sensor_world:
        poses_t = jnp.broadcast_to(pose_t[None, :], (N, 3))
        poses_r = jnp.broadcast_to(pose_r_wxyz[None, :], (N, 4))
        T_sensor_world = poses_to_matrix(poses_t, poses_r)

    timestamps_us = None
    if return_timestamps:
        mean_ts = (start_us + end_us) // 2
        timestamps_us = jnp.full((N,), mean_ts, dtype=_ts_dtype(mean_ts))

    return WorldPointsToImagePointsReturn(
        image_points=image_points,
        T_sensor_world=T_sensor_world,
        valid_flag=valid_flag if return_valid_flag else None,
        valid_indices=valid_flags_to_indices(valid_flag) if return_valid_indices else None,
        timestamps_us=timestamps_us,
    )


def project_world_points_shutter_pose(
    world_points: Array,
    projection: CameraProjection,
    external_distortion: ExternalDistortion,
    resolution: tuple[int, int],
    shutter_type: ShutterType,
    dynamic_pose: DynamicPose,
    *,
    start_timestamp_us: int | None = None,
    end_timestamp_us: int | None = None,
    max_iterations: int = 10,
    stop_mean_error_px: float = 0.001,
    stop_delta_mean_error_px: float = 0.00001,
    initial_relative_time: float = 0.5,
    return_T_sensor_world: bool = False,
    return_valid_flag: bool = False,
    return_valid_indices: bool = False,
    return_timestamps: bool = False,
    allow_device_transfer: bool = False,
) -> WorldPointsToImagePointsReturn:
    """Project world points ``(N, 3)`` using iterative rolling-shutter compensation."""
    del allow_device_transfer, stop_mean_error_px, stop_delta_mean_error_px
    _check_pair(projection, external_distortion)
    if max_iterations < 1 or max_iterations > _MAX_ROLLING_SHUTTER_ITERATIONS:
        raise ValueError(
            f"max_iterations must be in [1, {_MAX_ROLLING_SHUTTER_ITERATIONS}], got {max_iterations}"
        )
    st = ShutterType(int(shutter_type))
    start_us, end_us = _timestamp_bounds(start_timestamp_us, end_timestamp_us)
    pts = jnp.asarray(world_points, dtype=jnp.float32)
    N = pts.shape[0]

    # Solve rolling-shutter relative time alpha per point (stop_gradient on solver)
    if st == ShutterType.GLOBAL:
        alpha = jnp.zeros((N,), dtype=jnp.float32)
    else:
        alpha = jnp.full((N,), float(initial_relative_time), dtype=jnp.float32)
        pts_sg = jax.lax.stop_gradient(pts)
        pose_sg = jax.lax.stop_gradient(dynamic_pose)
        proj_sg = jax.lax.stop_gradient(projection)
        ext_sg = jax.lax.stop_gradient(external_distortion)
        for _ in range(int(max_iterations)):
            pose_t_i, pose_r_i = _interpolate_dynamic_pose(pose_sg, alpha)
            q_xyzw_i = wxyz_to_xyzw(pose_r_i)
            q_inv_i = jnp.concatenate([-q_xyzw_i[..., :3], q_xyzw_i[..., 3:]], axis=-1)
            cam_i = _geom_quat.quat_rotate_vector(q_inv_i, pts_sg - pose_t_i)
            in_front_i = cam_i[..., 2] > 0.0
            rays_i = jnp.where(
                in_front_i[..., None],
                _normalize3(cam_i),
                jnp.broadcast_to(jnp.asarray([0.0, 0.0, -1.0], dtype=jnp.float32), cam_i.shape),
            )
            img_i, _ = _project_rays_dispatch(rays_i, proj_sg, ext_sg, resolution=resolution)
            next_alpha = jnp.clip(relative_frame_times(img_i, resolution, st), 0.0, 1.0)
            alpha = jnp.where(in_front_i, next_alpha, alpha)
        alpha = jax.lax.stop_gradient(alpha)

    # Final differentiable projection at converged alpha
    pose_t, pose_r_wxyz = _interpolate_dynamic_pose(dynamic_pose, alpha)
    q_xyzw = wxyz_to_xyzw(pose_r_wxyz)
    q_inv = jnp.concatenate([-q_xyzw[..., :3], q_xyzw[..., 3:]], axis=-1)
    cam_pts = _geom_quat.quat_rotate_vector(q_inv, pts - pose_t)
    in_front = cam_pts[..., 2] > 0.0
    cam_rays = jnp.where(
        in_front[..., None],
        _normalize3(cam_pts),
        jnp.broadcast_to(jnp.asarray([0.0, 0.0, -1.0], dtype=jnp.float32), cam_pts.shape),
    )
    image_points, valid_flag = _project_rays_dispatch(
        cam_rays, projection, external_distortion, resolution=resolution
    )
    valid_flag = valid_flag & in_front
    image_points = jnp.where(in_front[..., None], image_points, 0.0)

    T_sensor_world = poses_to_matrix(pose_t, pose_r_wxyz) if return_T_sensor_world else None
    timestamps_us = (
        _timestamps_from_relative(alpha, start_us, end_us) if return_timestamps else None
    )

    return WorldPointsToImagePointsReturn(
        image_points=image_points,
        T_sensor_world=T_sensor_world,
        valid_flag=valid_flag if return_valid_flag else None,
        valid_indices=valid_flags_to_indices(valid_flag) if return_valid_indices else None,
        timestamps_us=timestamps_us,
    )


def image_points_to_world_rays_static_pose(
    image_points: Array,
    projection: CameraProjection,
    external_distortion: ExternalDistortion,
    pose: Pose,
    *,
    timestamp_us: int | None = None,
    return_T_sensor_world: bool = False,
    return_timestamps: bool = False,
    allow_device_transfer: bool = False,
) -> WorldRaysReturn:
    """Back-project image points ``(N, 2)`` to world rays ``(N, 6)`` using a static pose."""
    del allow_device_transfer
    _check_pair(projection, external_distortion)
    pts = jnp.asarray(image_points, dtype=jnp.float32)
    N = pts.shape[0]
    cam_rays = _backproject_points_dispatch(pts, projection, external_distortion)

    pose_t = jnp.asarray(pose.translation, dtype=jnp.float32).reshape(3)
    pose_r_wxyz = jnp.asarray(pose.rotation, dtype=jnp.float32).reshape(4)
    pose_r_xyzw = _geom_quat.quat_normalize_safe(wxyz_to_xyzw(pose_r_wxyz))

    origins = jnp.broadcast_to(pose_t[None, :], (N, 3))
    directions = _geom_quat.quat_rotate_vector(
        jnp.broadcast_to(pose_r_xyzw[None, :], (N, 4)), cam_rays
    )
    world_rays = jnp.concatenate([origins, directions], axis=-1)

    T_sensor_world = None
    if return_T_sensor_world:
        poses_r = jnp.broadcast_to(pose_r_wxyz[None, :], (N, 4))
        T_sensor_world = poses_to_matrix(origins, poses_r)

    timestamps_us = None
    if return_timestamps:
        ts = 0 if timestamp_us is None else int(timestamp_us)
        timestamps_us = jnp.full((N,), ts, dtype=_ts_dtype(ts))

    return WorldRaysReturn(
        world_rays=world_rays,
        T_sensor_world=T_sensor_world,
        timestamps_us=timestamps_us,
    )


def image_points_to_world_rays_shutter_pose(
    image_points: Array,
    projection: CameraProjection,
    external_distortion: ExternalDistortion,
    resolution: tuple[int, int],
    shutter_type: ShutterType,
    dynamic_pose: DynamicPose,
    *,
    start_timestamp_us: int | None = None,
    end_timestamp_us: int | None = None,
    return_T_sensor_world: bool = False,
    return_timestamps: bool = False,
    allow_device_transfer: bool = False,
) -> WorldRaysReturn:
    """Back-project image points ``(N, 2)`` to world rays ``(N, 6)`` with rolling shutter."""
    del allow_device_transfer
    _check_pair(projection, external_distortion)
    start_us, end_us = _timestamp_bounds(start_timestamp_us, end_timestamp_us)
    pts = jnp.asarray(image_points, dtype=jnp.float32)

    cam_rays = _backproject_points_dispatch(pts, projection, external_distortion)
    alpha = jax.lax.stop_gradient(
        relative_frame_times(pts, resolution, ShutterType(int(shutter_type)))
    )
    pose_t, pose_r_wxyz = _interpolate_dynamic_pose(dynamic_pose, alpha)
    pose_r_xyzw = wxyz_to_xyzw(pose_r_wxyz)
    directions = _geom_quat.quat_rotate_vector(pose_r_xyzw, cam_rays)
    world_rays = jnp.concatenate([pose_t, directions], axis=-1)

    T_sensor_world = poses_to_matrix(pose_t, pose_r_wxyz) if return_T_sensor_world else None
    timestamps_us = (
        _timestamps_from_relative(alpha, start_us, end_us) if return_timestamps else None
    )

    return WorldRaysReturn(
        world_rays=world_rays,
        T_sensor_world=T_sensor_world,
        timestamps_us=timestamps_us,
    )


def generate_image_points(
    resolution: tuple[int, int],
    device: object | None = None,
    *,
    allow_device_transfer: bool = False,
) -> Array:
    """Generate pixel-center ``(H, W, 2)`` float32 grid ``(x + 0.5, y + 0.5)``."""
    del device, allow_device_transfer
    width, height = int(resolution[0]), int(resolution[1])
    if width < 0 or height < 0:
        raise ValueError(f"resolution must be non-negative, got {resolution}")
    xs = jnp.arange(width, dtype=jnp.float32) + 0.5
    ys = jnp.arange(height, dtype=jnp.float32) + 0.5
    grid_x, grid_y = jnp.meshgrid(xs, ys, indexing="xy")
    return jnp.stack([grid_x, grid_y], axis=-1)


def pixel_grid_to_world_rays_shutter_pose(
    projection: CameraProjection,
    external_distortion: ExternalDistortion,
    resolution: tuple[int, int],
    shutter_type: ShutterType,
    dynamic_pose: DynamicPose,
    *,
    start_timestamp_us: int | None = None,
    end_timestamp_us: int | None = None,
    return_T_sensor_world: bool = False,
    return_timestamps: bool = False,
    allow_device_transfer: bool = False,
) -> WorldRaysReturn:
    """Back-project every pixel center in ``resolution`` to world rays ``(H*W, 6)``."""
    pts = generate_image_points(resolution).reshape(-1, 2)
    return image_points_to_world_rays_shutter_pose(
        pts,
        projection,
        external_distortion,
        resolution,
        shutter_type,
        dynamic_pose,
        start_timestamp_us=start_timestamp_us,
        end_timestamp_us=end_timestamp_us,
        return_T_sensor_world=return_T_sensor_world,
        return_timestamps=return_timestamps,
        allow_device_transfer=allow_device_transfer,
    )


__all__ = [
    "camera_rays_to_image_points",
    "generate_image_points",
    "image_points_to_camera_rays",
    "image_points_to_world_rays_shutter_pose",
    "image_points_to_world_rays_static_pose",
    "mean_pose_to_static_pose",
    "pixel_grid_to_world_rays_shutter_pose",
    "project_world_points_mean_pose",
    "project_world_points_shutter_pose",
    "relative_frame_times",
]
