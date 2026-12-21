# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared CuTe DSL camera-model and quaternion math for UT projection."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
import cutlass.cute.math as cmath

from .._constants import ANGLE_TO_PIXEL_SCALING_FACTOR

_TWO_PI = 6.283185307179586


_CAM_PINHOLE = 0


_CAM_OPENCV_PINHOLE = 1


_CAM_ORTHO = 2


_CAM_FISHEYE = 3


_CAM_FTHETA = 4


_CAM_LIDAR = 5


@cute.jit
def _pos_mod_2pi(x):
    two_pi = cute.Float32(_TWO_PI)
    return x - two_pi * cmath.floor(x / two_pi)


@cute.jit
def _quat_rotate_cute(qw, qx, qy, qz, vx, vy, vz):
    # q is unit wxyz; v + 2 * (w * (q_xyz x v) + q_xyz x (q_xyz x v))
    ux = qy * vz - qz * vy
    uy = qz * vx - qx * vz
    uz = qx * vy - qy * vx
    uux = qy * uz - qz * uy
    uuy = qz * ux - qx * uz
    uuz = qx * uy - qy * ux
    two = cute.Float32(2.0)
    return (
        vx + two * (qw * ux + uux),
        vy + two * (qw * uy + uuy),
        vz + two * (qw * uz + uuz),
    )


@cute.jit
def _quat_slerp_cute(w0, x0, y0, z0, w1, x1, y1, z1, tau):
    dot = w0 * w1 + x0 * x1 + y0 * y1 + z0 * z1
    q1w = -w1 if dot < cute.Float32(0.0) else w1
    q1x = -x1 if dot < cute.Float32(0.0) else x1
    q1y = -y1 if dot < cute.Float32(0.0) else y1
    q1z = -z1 if dot < cute.Float32(0.0) else z1
    cos_t = cute.min(cmath.absf(dot), cute.Float32(1.0))
    one = cute.Float32(1.0)
    omt = one - tau
    ow = omt * w0 + tau * q1w
    ox = omt * x0 + tau * q1x
    oy = omt * y0 + tau * q1y
    oz = omt * z0 + tau * q1z
    if cos_t <= cute.Float32(1.0 - 1e-6):
        theta = cmath.acos(cute.min(cos_t, cute.Float32(1.0 - 1e-7)))
        sin_t = cmath.sin(theta)
        inv_s = one / sin_t if sin_t > cute.Float32(1e-7) else one
        a = cmath.sin(omt * theta) * inv_s
        b = cmath.sin(tau * theta) * inv_s
        ow = a * w0 + b * q1w
        ox = a * x0 + b * q1x
        oy = a * y0 + b * q1y
        oz = a * z0 + b * q1z
    inv_n = cute.rsqrt(cute.max(ow * ow + ox * ox + oy * oy + oz * oz, cute.Float32(1e-12)))
    return ow * inv_n, ox * inv_n, oy * inv_n, oz * inv_n


@cute.jit
def _eval_bivariate_poly_cute(
    coeffs: cute.Tensor, offset: cutlass.Constexpr, order: cutlass.Constexpr, x, y
):
    acc = cute.Float32(0.0)
    for step in cutlass.range_constexpr(order + 1):
        k: cutlass.Constexpr = order - step
        # start = sum_{m=0}^{k-1} (order - m + 1)
        start: cutlass.Constexpr = k * (order + 1) - (k * (k - 1)) // 2
        length: cutlass.Constexpr = order - k + 1
        inner = coeffs[offset + start + length - 1]
        for j_step in cutlass.range_constexpr(length - 1):
            j: cutlass.Constexpr = length - 2 - j_step
            inner = inner * x + coeffs[offset + start + j]
        acc = acc * y + inner
    return acc


@cute.jit
def _distort_ext_ray_cute(
    x,
    y,
    z,
    ext_coeffs: cute.Tensor,
    h_order: cutlass.Constexpr,
    v_order: cutlass.Constexpr,
):
    n2 = x * x + y * y + z * z
    norm = cute.sqrt(n2)
    ox = x
    oy = y
    oz = z
    if norm >= cute.Float32(1e-6):
        inv_n = cute.Float32(1.0) / norm
        ux = x * inv_n
        uy = y * inv_n
        uz = z * inv_n
        phi = cmath.asin(cute.max(cute.Float32(-1.0), cute.min(cute.Float32(1.0), ux)))
        theta = cmath.asin(cute.max(cute.Float32(-1.0), cute.min(cute.Float32(1.0), uy)))
        adj_phi = _eval_bivariate_poly_cute(ext_coeffs, 0, h_order, phi, theta)
        adj_theta = _eval_bivariate_poly_cute(ext_coeffs, 21, v_order, phi, theta)
        xp = cmath.sin(adj_phi)
        yp = cmath.sin(adj_theta)
        zp_mag = cute.sqrt(
            cute.max(
                cute.Float32(0.0),
                cute.Float32(1.0) - cute.min(xp * xp + yp * yp, cute.Float32(1.0)),
            )
        )
        ox = xp
        oy = yp
        oz = -zp_mag if uz < cute.Float32(0.0) else zp_mag
    return ox, oy, oz


@cute.jit
def _project_cam_pt_cute(
    px_c,
    py_c,
    pz_c,
    cam_params: cute.Tensor,
    cam_base,
    extra_params: cute.Tensor,
    ext_coeffs: cute.Tensor,
    x_lo,
    x_hi,
    y_lo,
    y_hi,
    margin_factor,
    cam_mode: cutlass.Constexpr,
    has_ext_dist: cutlass.Constexpr,
    ext_h_order: cutlass.Constexpr,
    ext_v_order: cutlass.Constexpr,
    ftheta_ref_poly: cutlass.Constexpr,
    lidar_h_ccw: cutlass.Constexpr,
    lidar_v_ccw: cutlass.Constexpr,
):
    zero = cute.Float32(0.0)
    one = cute.Float32(1.0)
    eps_f = cute.Float32(1.1920929e-7)
    u_out = zero
    v_out = zero
    ok = False

    if cutlass.const_expr(cam_mode == _CAM_PINHOLE):
        dx = px_c
        dy = py_c
        dz = pz_c
        if cutlass.const_expr(has_ext_dist):
            dx, dy, dz = _distort_ext_ray_cute(dx, dy, dz, ext_coeffs, ext_h_order, ext_v_order)
        if dz > zero:
            inv_z = one / dz
            fx = cam_params[cam_base]
            fy = cam_params[cam_base + 1]
            cx = cam_params[cam_base + 2]
            cy = cam_params[cam_base + 3]
            u = dx * inv_z * fx + cx
            v = dy * inv_z * fy + cy
            if u >= x_lo and u < x_hi and v >= y_lo and v < y_hi:
                u_out = u
                v_out = v
                ok = True

    elif cutlass.const_expr(cam_mode == _CAM_OPENCV_PINHOLE):
        dx = px_c
        dy = py_c
        dz = pz_c
        if cutlass.const_expr(has_ext_dist):
            dx, dy, dz = _distort_ext_ray_cute(dx, dy, dz, ext_coeffs, ext_h_order, ext_v_order)
        if dz > zero:
            inv_z = one / dz
            u0 = dx * inv_z
            v0 = dy * inv_z
            r2 = u0 * u0 + v0 * v0
            k1 = cam_params[cam_base + 4]
            k2 = cam_params[cam_base + 5]
            k3 = cam_params[cam_base + 6]
            k4 = cam_params[cam_base + 7]
            k5 = cam_params[cam_base + 8]
            k6 = cam_params[cam_base + 9]
            p1 = cam_params[cam_base + 10]
            p2 = cam_params[cam_base + 11]
            s1 = cam_params[cam_base + 12]
            s2 = cam_params[cam_base + 13]
            s3 = cam_params[cam_base + 14]
            s4 = cam_params[cam_base + 15]
            num = one + r2 * (k1 + r2 * (k2 + r2 * k3))
            den = one + r2 * (k4 + r2 * (k5 + r2 * k6))
            safe_den = den if cmath.absf(den) > cute.Float32(1e-12) else one
            icd = num / safe_den
            if icd > cute.Float32(0.8):
                two = cute.Float32(2.0)
                ddx = two * p1 * u0 * v0 + p2 * (r2 + two * u0 * u0) + r2 * (s1 + r2 * s2)
                ddy = p1 * (r2 + two * v0 * v0) + two * p2 * u0 * v0 + r2 * (s3 + r2 * s4)
                ud = icd * u0 + ddx
                vd = icd * v0 + ddy
                fx = cam_params[cam_base]
                fy = cam_params[cam_base + 1]
                cx = cam_params[cam_base + 2]
                cy = cam_params[cam_base + 3]
                u = ud * fx + cx
                v = vd * fy + cy
                if u >= x_lo and u < x_hi and v >= y_lo and v < y_hi:
                    u_out = u
                    v_out = v
                    ok = True

    elif cutlass.const_expr(cam_mode == _CAM_ORTHO):
        if pz_c > zero:
            ox = px_c
            oy = py_c
            ext_ok = True
            if cutlass.const_expr(has_ext_dist):
                dx, dy, dz = _distort_ext_ray_cute(
                    ox, oy, one, ext_coeffs, ext_h_order, ext_v_order
                )
                if dz > zero:
                    inv_dz = one / dz
                    ox = dx * inv_dz
                    oy = dy * inv_dz
                    ext_ok = cmath.isfinite(ox) and cmath.isfinite(oy)
                else:
                    ext_ok = False
            if ext_ok:
                fx = cam_params[cam_base]
                fy = cam_params[cam_base + 1]
                cx = cam_params[cam_base + 2]
                cy = cam_params[cam_base + 3]
                u = ox * fx + cx
                v = oy * fy + cy
                if u >= x_lo and u < x_hi and v >= y_lo and v < y_hi:
                    u_out = u
                    v_out = v
                    ok = True

    elif cutlass.const_expr(cam_mode == _CAM_FISHEYE):
        dx = px_c
        dy = py_c
        dz = pz_c
        if cutlass.const_expr(has_ext_dist):
            dx, dy, dz = _distort_ext_ray_cute(dx, dy, dz, ext_coeffs, ext_h_order, ext_v_order)
        if dz > zero:
            r_xy = cute.max(cute.sqrt(dx * dx + dy * dy), eps_f)
            theta_full = cmath.atan2(r_xy, dz)
            max_ang = cam_params[cam_base + 8]
            if theta_full < max_ang:
                t2 = theta_full * theta_full
                k1 = cam_params[cam_base + 4]
                k2 = cam_params[cam_base + 5]
                k3 = cam_params[cam_base + 6]
                k4 = cam_params[cam_base + 7]
                poly_val = theta_full * (one + t2 * (k1 + t2 * (k2 + t2 * (k3 + t2 * k4))))
                delta = poly_val / r_xy
                if delta > zero:
                    fx = cam_params[cam_base]
                    fy = cam_params[cam_base + 1]
                    cx = cam_params[cam_base + 2]
                    cy = cam_params[cam_base + 3]
                    u = delta * dx * fx + cx
                    v = delta * dy * fy + cy
                    if u >= x_lo and u < x_hi and v >= y_lo and v < y_hi:
                        u_out = u
                        v_out = v
                        ok = True

    elif cutlass.const_expr(cam_mode == _CAM_FTHETA):
        dx = px_c
        dy = py_c
        dz = pz_c
        if cutlass.const_expr(has_ext_dist):
            dx, dy, dz = _distort_ext_ray_cute(dx, dy, dz, ext_coeffs, ext_h_order, ext_v_order)
        r_xy = cute.max(cute.sqrt(dx * dx + dy * dy), eps_f)
        theta_full = cmath.atan2(r_xy, dz)
        max_ang = extra_params[12]
        if theta_full < max_ang:
            a0 = extra_params[6]
            a1 = extra_params[7]
            a2 = extra_params[8]
            a3 = extra_params[9]
            a4 = extra_params[10]
            a5 = extra_params[11]
            delta = a0 + theta_full * (
                a1 + theta_full * (a2 + theta_full * (a3 + theta_full * (a4 + theta_full * a5)))
            )
            if cutlass.const_expr(ftheta_ref_poly == 0):
                # PIXELDIST_TO_ANGLE: 3-iter Newton inversion starting from a2p(theta)
                p0 = extra_params[0]
                p1 = extra_params[1]
                p2 = extra_params[2]
                p3 = extra_params[3]
                p4 = extra_params[4]
                p5 = extra_params[5]
                conv = False
                for _n_it in cutlass.range_constexpr(3):
                    if not conv:
                        fv = (
                            p0
                            + delta * (p1 + delta * (p2 + delta * (p3 + delta * (p4 + delta * p5))))
                            - theta_full
                        )
                        dfv = p1 + delta * (
                            cute.Float32(2.0) * p2
                            + delta
                            * (
                                cute.Float32(3.0) * p3
                                + delta * (cute.Float32(4.0) * p4 + delta * cute.Float32(5.0) * p5)
                            )
                        )
                        if cmath.absf(dfv) > cute.Float32(1e-12):
                            step_d = fv / dfv
                            delta = delta - step_d
                            if cmath.absf(step_d) < cute.Float32(1e-6):
                                conv = True
                        else:
                            conv = True
            inv_r = one / r_xy
            ox = delta * dx * inv_r
            oy = delta * dy * inv_r
            lin_c = extra_params[13]
            lin_d = extra_params[14]
            lin_e = extra_params[15]
            cx = cam_params[cam_base + 2]
            cy = cam_params[cam_base + 3]
            u = lin_c * ox + lin_d * oy + cx
            v = lin_e * ox + oy + cy
            if u >= x_lo and u < x_hi and v >= y_lo and v < y_hi:
                u_out = u
                v_out = v
                ok = True

    elif cutlass.const_expr(cam_mode == _CAM_LIDAR):
        n2 = px_c * px_c + py_c * py_c + pz_c * pz_c
        r_norm = cute.sqrt(n2)
        if r_norm > cute.Float32(1e-8):
            inv_r = one / r_norm
            ux = px_c * inv_r
            uy = py_c * inv_r
            uz = pz_c * inv_r
            az = cmath.atan2(uy, ux)
            el = cmath.asin(cute.max(cute.Float32(-1.0), cute.min(one, uz)))
            h_start = extra_params[0]
            h_span = extra_params[1]
            v_start = extra_params[2]
            v_span = extra_params[3]
            rel_az = _pos_mod_2pi(az - h_start if cutlass.const_expr(lidar_h_ccw) else h_start - az)
            rel_el = _pos_mod_2pi(el - v_start if cutlass.const_expr(lidar_v_ccw) else v_start - el)
            m_az = h_span * margin_factor
            m_el = v_span * margin_factor
            two_pi = cute.Float32(_TWO_PI)
            az_ok = (rel_az <= h_span + m_az) or (rel_az >= two_pi - m_az)
            el_ok = (rel_el <= v_span + m_el) or (rel_el >= two_pi - m_el)
            if az_ok and el_ok:
                s = cute.Float32(ANGLE_TO_PIXEL_SCALING_FACTOR)
                u_out = az * s
                v_out = el * s
                ok = True

    return u_out, v_out, ok


@cute.jit
def _relative_time_cute(
    u,
    v,
    width: int,
    height: int,
    extra_params: cute.Tensor,
    lidar_a2c: cute.Tensor,
    cam_mode: cutlass.Constexpr,
    rs_mode: cutlass.Constexpr,
    lidar_h_ccw: cutlass.Constexpr,
    lidar_v_ccw: cutlass.Constexpr,
    lidar_h_map: cutlass.Constexpr,
    lidar_w_map: cutlass.Constexpr,
):
    zero = cute.Float32(0.0)
    one = cute.Float32(1.0)
    tau = zero
    if cutlass.const_expr(rs_mode == 4):
        tau = zero
    elif cutlass.const_expr(cam_mode == _CAM_LIDAR):
        n_cols = extra_params[4]
        if n_cols > one:
            inv_s = cute.Float32(1.0 / ANGLE_TO_PIXEL_SCALING_FACTOR)
            az = u * inv_s
            el = v * inv_s
            h_start = extra_params[0]
            h_span = extra_params[1]
            v_start = extra_params[2]
            v_span = extra_params[3]
            rel_az = _pos_mod_2pi(az - h_start if cutlass.const_expr(lidar_h_ccw) else h_start - az)
            rel_el = _pos_mod_2pi(el - v_start if cutlass.const_expr(lidar_v_ccw) else v_start - el)
            d_el = cute.max(v_span / cute.Float32(lidar_h_map), cute.Float32(1e-8))
            d_az = cute.max(h_span / cute.Float32(lidar_w_map), cute.Float32(1e-8))
            i_el = cutlass.Int32(cmath.floor(rel_el / d_el + cute.Float32(0.5)))
            i_az = cutlass.Int32(cmath.floor(rel_az / d_az + cute.Float32(0.5)))
            i_el = cute.max(cutlass.Int32(0), cute.min(cutlass.Int32(lidar_h_map - 1), i_el))
            i_az = cute.max(cutlass.Int32(0), cute.min(cutlass.Int32(lidar_w_map - 1), i_az))
            col_val = cute.Float32(lidar_a2c[i_el * lidar_w_map + i_az])
            tau = cute.max(zero, cute.min(one, col_val / (n_cols - one)))
    else:
        tau = cute.Float32(0.5)
        if cutlass.const_expr(rs_mode == 0):
            if height > 1:
                tau = cmath.floor(v) / cute.Float32(height - 1)
        elif cutlass.const_expr(rs_mode == 1):
            if width > 1:
                tau = cmath.floor(u) / cute.Float32(width - 1)
        elif cutlass.const_expr(rs_mode == 2):
            if height > 1:
                tau = (cute.Float32(height) - cmath.ceil(v)) / cute.Float32(height - 1)
        elif cutlass.const_expr(rs_mode == 3):
            if width > 1:
                tau = (cute.Float32(width) - cmath.ceil(u)) / cute.Float32(width - 1)
        tau = cute.max(zero, cute.min(one, tau))
    return tau
