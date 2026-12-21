# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared MLIR math, camera-model, and sigma-point helpers for Pallas UT projection."""

from __future__ import annotations

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    math as math_d,
    memref as memref_d,
    scf,
)

from .._constants import ANGLE_TO_PIXEL_SCALING_FACTOR
from ._mgpu import _ptx_abs

_LN2: float = 0.6931471805599453


_TWO_PI: float = 6.283185307179586


_INV_TWO_PI: float = 1.0 / _TWO_PI


_EPS_F32: float = 1.1920929e-7


_CAM_PINHOLE: int = 0


_CAM_OPENCV_PINHOLE: int = 1


_CAM_ORTHO: int = 2


_CAM_FISHEYE: int = 3


_CAM_FTHETA: int = 4


_CAM_LIDAR: int = 5


def _f32_min(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.select(arith.cmpf(arith.CmpFPredicate.OLT, a, b), a, b)


def _f32_max(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.select(arith.cmpf(arith.CmpFPredicate.OGT, a, b), a, b)


def _f32_clamp(x: ir.Value, lo: ir.Value, hi: ir.Value) -> ir.Value:
    return _f32_max(lo, _f32_min(hi, x))


def _i32_min(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.select(arith.cmpi(arith.CmpIPredicate.slt, a, b), a, b)


def _i32_max(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.select(arith.cmpi(arith.CmpIPredicate.sgt, a, b), a, b)


def _load_off(ref_ir: ir.Value, base_idx: ir.Value, off: int) -> ir.Value:
    if off == 0:
        return memref_d.load(ref_ir, [base_idx])
    idx_ty = ir.IndexType.get()
    return memref_d.load(ref_ir, [arith.addi(base_idx, arith.constant(idx_ty, off))])


def _load_const_idx(ref_ir: ir.Value, off: int) -> ir.Value:
    return memref_d.load(ref_ir, [arith.constant(ir.IndexType.get(), off)])


def _mlir_pos_mod_2pi(x: ir.Value) -> ir.Value:
    f32 = ir.F32Type.get()
    c_neg_2pi = arith.constant(f32, -_TWO_PI)
    c_inv_2pi = arith.constant(f32, _INV_TWO_PI)
    return math_d.fma(c_neg_2pi, math_d.floor(arith.mulf(x, c_inv_2pi)), x)


def _mlir_quat_rotate(
    qw: ir.Value,
    qx: ir.Value,
    qy: ir.Value,
    qz: ir.Value,
    vx: ir.Value,
    vy: ir.Value,
    vz: ir.Value,
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """Rotate 3D vector v by unit quaternion (w, x, y, z)."""
    c2 = arith.constant(ir.F32Type.get(), 2.0)
    ux = math_d.fma(qy, vz, arith.negf(arith.mulf(qz, vy)))
    uy = math_d.fma(qz, vx, arith.negf(arith.mulf(qx, vz)))
    uz = math_d.fma(qx, vy, arith.negf(arith.mulf(qy, vx)))
    uux = math_d.fma(qy, uz, arith.negf(arith.mulf(qz, uy)))
    uuy = math_d.fma(qz, ux, arith.negf(arith.mulf(qx, uz)))
    uuz = math_d.fma(qx, uy, arith.negf(arith.mulf(qy, ux)))
    return (
        math_d.fma(c2, math_d.fma(qw, ux, uux), vx),
        math_d.fma(c2, math_d.fma(qw, uy, uuy), vy),
        math_d.fma(c2, math_d.fma(qw, uz, uuz), vz),
    )


def _mlir_quat_slerp(
    w0: ir.Value,
    x0: ir.Value,
    y0: ir.Value,
    z0: ir.Value,
    w1: ir.Value,
    x1: ir.Value,
    y1: ir.Value,
    z1: ir.Value,
    tau: ir.Value,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """Spherical linear interpolation between unit wxyz quaternions at tau in [0, 1]."""
    f32 = ir.F32Type.get()
    c0 = arith.constant(f32, 0.0)
    c1 = arith.constant(f32, 1.0)
    dot = arith.addf(
        arith.addf(arith.mulf(w0, w1), arith.mulf(x0, x1)),
        arith.addf(arith.mulf(y0, y1), arith.mulf(z0, z1)),
    )
    neg = arith.cmpf(arith.CmpFPredicate.OLT, dot, c0)
    q1w = arith.select(neg, arith.negf(w1), w1)
    q1x = arith.select(neg, arith.negf(x1), x1)
    q1y = arith.select(neg, arith.negf(y1), y1)
    q1z = arith.select(neg, arith.negf(z1), z1)
    cos_t = _f32_min(_ptx_abs(dot), c1)
    omt = arith.subf(c1, tau)

    use_slerp = arith.cmpf(arith.CmpFPredicate.OLE, cos_t, arith.constant(f32, 1.0 - 1e-6))
    if_sl = scf.IfOp(use_slerp, [f32, f32, f32, f32], has_else=True)
    with ir.InsertionPoint(if_sl.then_block):
        theta = math_d.acos(_f32_min(cos_t, arith.constant(f32, 1.0 - 1e-7)))
        sin_t = math_d.sin(theta)
        s_ok = arith.cmpf(arith.CmpFPredicate.OGT, sin_t, arith.constant(f32, 1e-7))
        inv_s = arith.select(s_ok, arith.divf(c1, arith.select(s_ok, sin_t, c1)), c1)
        a = arith.mulf(math_d.sin(arith.mulf(omt, theta)), inv_s)
        b = arith.mulf(math_d.sin(arith.mulf(tau, theta)), inv_s)
        scf.yield_(
            [
                arith.addf(arith.mulf(a, w0), arith.mulf(b, q1w)),
                arith.addf(arith.mulf(a, x0), arith.mulf(b, q1x)),
                arith.addf(arith.mulf(a, y0), arith.mulf(b, q1y)),
                arith.addf(arith.mulf(a, z0), arith.mulf(b, q1z)),
            ]
        )
    with ir.InsertionPoint(if_sl.else_block):
        scf.yield_(
            [
                arith.addf(arith.mulf(omt, w0), arith.mulf(tau, q1w)),
                arith.addf(arith.mulf(omt, x0), arith.mulf(tau, q1x)),
                arith.addf(arith.mulf(omt, y0), arith.mulf(tau, q1y)),
                arith.addf(arith.mulf(omt, z0), arith.mulf(tau, q1z)),
            ]
        )
    ow, ox, oy, oz = (
        if_sl.results[0],
        if_sl.results[1],
        if_sl.results[2],
        if_sl.results[3],
    )
    n2 = arith.addf(
        arith.addf(arith.mulf(ow, ow), arith.mulf(ox, ox)),
        arith.addf(arith.mulf(oy, oy), arith.mulf(oz, oz)),
    )
    inv_n = math_d.rsqrt(_f32_max(n2, arith.constant(f32, 1e-12)))
    return (
        arith.mulf(ow, inv_n),
        arith.mulf(ox, inv_n),
        arith.mulf(oy, inv_n),
        arith.mulf(oz, inv_n),
    )


def _mlir_eval_bivariate_poly(
    ext_coeffs_ir: ir.Value,
    offset: int,
    order: int,
    x: ir.Value,
    y: ir.Value,
) -> ir.Value:
    """Evaluate triangular bivariate polynomial packed by y^k, inner ascending in x."""
    acc: ir.Value | None = None
    for step in range(order + 1):
        k = order - step
        start = k * (order + 1) - (k * (k - 1)) // 2
        length = order - k + 1
        inner = _load_const_idx(ext_coeffs_ir, offset + start + length - 1)
        for j_step in range(length - 1):
            j = length - 2 - j_step
            inner = math_d.fma(inner, x, _load_const_idx(ext_coeffs_ir, offset + start + j))
        acc = inner if acc is None else math_d.fma(acc, y, inner)
    assert acc is not None
    return acc


def _mlir_distort_ext_ray(
    x: ir.Value,
    y: ir.Value,
    z: ir.Value,
    ext_coeffs_ir: ir.Value,
    h_order: int,
    v_order: int,
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """Apply bivariate windshield external distortion to a camera-space ray."""
    f32 = ir.F32Type.get()
    c0 = arith.constant(f32, 0.0)
    c1 = arith.constant(f32, 1.0)
    cm1 = arith.constant(f32, -1.0)

    n2 = math_d.fma(x, x, math_d.fma(y, y, arith.mulf(z, z)))
    if_ok = scf.IfOp(
        arith.cmpf(arith.CmpFPredicate.OGE, n2, arith.constant(f32, 1e-12)),
        [f32, f32, f32],
        has_else=True,
    )
    with ir.InsertionPoint(if_ok.then_block):
        inv_n = math_d.rsqrt(n2)
        ux = arith.mulf(x, inv_n)
        uy = arith.mulf(y, inv_n)
        uz = arith.mulf(z, inv_n)
        phi = math_d.asin(_f32_clamp(ux, cm1, c1))
        theta = math_d.asin(_f32_clamp(uy, cm1, c1))
        adj_phi = _mlir_eval_bivariate_poly(ext_coeffs_ir, 0, h_order, phi, theta)
        adj_theta = _mlir_eval_bivariate_poly(ext_coeffs_ir, 21, v_order, phi, theta)
        xp = math_d.sin(adj_phi)
        yp = math_d.sin(adj_theta)
        r2_xy = _f32_min(arith.addf(arith.mulf(xp, xp), arith.mulf(yp, yp)), c1)
        zp_mag = math_d.sqrt(_f32_max(c0, arith.subf(c1, r2_xy)))
        oz = arith.select(
            arith.cmpf(arith.CmpFPredicate.OLT, uz, c0),
            arith.negf(zp_mag),
            zp_mag,
        )
        scf.yield_([xp, yp, oz])
    with ir.InsertionPoint(if_ok.else_block):
        scf.yield_([x, y, z])
    return if_ok.results[0], if_ok.results[1], if_ok.results[2]


def _mlir_in_bounds(
    u: ir.Value,
    v: ir.Value,
    x_lo: ir.Value,
    x_hi: ir.Value,
    y_lo: ir.Value,
    y_hi: ir.Value,
) -> ir.Value:
    return arith.andi(
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OGE, u, x_lo),
            arith.cmpf(arith.CmpFPredicate.OLT, u, x_hi),
        ),
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OGE, v, y_lo),
            arith.cmpf(arith.CmpFPredicate.OLT, v, y_hi),
        ),
    )


def _mlir_project_cam_pt(
    px_c: ir.Value,
    py_c: ir.Value,
    pz_c: ir.Value,
    cam_params_ir: ir.Value,
    cam_base_idx: ir.Value,
    extra_params_ir: ir.Value,
    ext_coeffs_ir: ir.Value,
    x_lo: ir.Value,
    x_hi: ir.Value,
    y_lo: ir.Value,
    y_hi: ir.Value,
    margin_factor: float,
    *,
    cam_mode: int,
    has_ext_dist: bool,
    ext_h_order: int,
    ext_v_order: int,
    ftheta_ref_poly: int,
    lidar_h_ccw: bool,
    lidar_v_ccw: bool,
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """Project a single camera-space 3D point to (u, v, valid) for any supported camera model."""
    i1 = ir.IntegerType.get_signless(1)
    f32 = ir.F32Type.get()
    c0_i1 = arith.constant(i1, 0)
    c1_i1 = arith.constant(i1, 1)
    c0 = arith.constant(f32, 0.0)
    c1 = arith.constant(f32, 1.0)
    c_eps = arith.constant(f32, _EPS_F32)

    if cam_mode == _CAM_PINHOLE:
        dx, dy, dz = px_c, py_c, pz_c
        if has_ext_dist:
            dx, dy, dz = _mlir_distort_ext_ray(dx, dy, dz, ext_coeffs_ir, ext_h_order, ext_v_order)
        if_z = scf.IfOp(arith.cmpf(arith.CmpFPredicate.OGT, dz, c0), [f32, f32, i1], has_else=True)
        with ir.InsertionPoint(if_z.then_block):
            inv_z = arith.divf(c1, dz)
            fx = _load_off(cam_params_ir, cam_base_idx, 0)
            fy = _load_off(cam_params_ir, cam_base_idx, 1)
            cx = _load_off(cam_params_ir, cam_base_idx, 2)
            cy = _load_off(cam_params_ir, cam_base_idx, 3)
            u = arith.addf(arith.mulf(arith.mulf(dx, inv_z), fx), cx)
            v = arith.addf(arith.mulf(arith.mulf(dy, inv_z), fy), cy)
            ok = _mlir_in_bounds(u, v, x_lo, x_hi, y_lo, y_hi)
            scf.yield_([arith.select(ok, u, c0), arith.select(ok, v, c0), ok])
        with ir.InsertionPoint(if_z.else_block):
            scf.yield_([c0, c0, c0_i1])
        return if_z.results[0], if_z.results[1], if_z.results[2]

    if cam_mode == _CAM_OPENCV_PINHOLE:
        dx, dy, dz = px_c, py_c, pz_c
        if has_ext_dist:
            dx, dy, dz = _mlir_distort_ext_ray(dx, dy, dz, ext_coeffs_ir, ext_h_order, ext_v_order)
        if_z = scf.IfOp(arith.cmpf(arith.CmpFPredicate.OGT, dz, c0), [f32, f32, i1], has_else=True)
        with ir.InsertionPoint(if_z.then_block):
            inv_z = arith.divf(c1, dz)
            u0 = arith.mulf(dx, inv_z)
            v0 = arith.mulf(dy, inv_z)
            r2 = arith.addf(arith.mulf(u0, u0), arith.mulf(v0, v0))
            k1 = _load_off(cam_params_ir, cam_base_idx, 4)
            k2 = _load_off(cam_params_ir, cam_base_idx, 5)
            k3 = _load_off(cam_params_ir, cam_base_idx, 6)
            k4 = _load_off(cam_params_ir, cam_base_idx, 7)
            k5 = _load_off(cam_params_ir, cam_base_idx, 8)
            k6 = _load_off(cam_params_ir, cam_base_idx, 9)
            num = arith.addf(
                c1,
                arith.mulf(r2, arith.addf(k1, arith.mulf(r2, arith.addf(k2, arith.mulf(r2, k3))))),
            )
            den = arith.addf(
                c1,
                arith.mulf(r2, arith.addf(k4, arith.mulf(r2, arith.addf(k5, arith.mulf(r2, k6))))),
            )
            den_ok = arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(den), arith.constant(f32, 1e-12))
            safe_den = arith.select(den_ok, den, c1)
            icd = arith.divf(num, safe_den)
            if_icd = scf.IfOp(
                arith.cmpf(arith.CmpFPredicate.OGT, icd, arith.constant(f32, 0.8)),
                [f32, f32, i1],
                has_else=True,
            )
            with ir.InsertionPoint(if_icd.then_block):
                p1 = _load_off(cam_params_ir, cam_base_idx, 10)
                p2 = _load_off(cam_params_ir, cam_base_idx, 11)
                s1 = _load_off(cam_params_ir, cam_base_idx, 12)
                s2 = _load_off(cam_params_ir, cam_base_idx, 13)
                s3 = _load_off(cam_params_ir, cam_base_idx, 14)
                s4 = _load_off(cam_params_ir, cam_base_idx, 15)
                c2 = arith.constant(f32, 2.0)
                u0v0_2 = arith.mulf(c2, arith.mulf(u0, v0))
                ddx = arith.addf(
                    arith.addf(
                        arith.mulf(p1, u0v0_2),
                        arith.mulf(p2, arith.addf(r2, arith.mulf(c2, arith.mulf(u0, u0)))),
                    ),
                    arith.mulf(r2, arith.addf(s1, arith.mulf(r2, s2))),
                )
                ddy = arith.addf(
                    arith.addf(
                        arith.mulf(p1, arith.addf(r2, arith.mulf(c2, arith.mulf(v0, v0)))),
                        arith.mulf(p2, u0v0_2),
                    ),
                    arith.mulf(r2, arith.addf(s3, arith.mulf(r2, s4))),
                )
                ud = arith.addf(arith.mulf(icd, u0), ddx)
                vd = arith.addf(arith.mulf(icd, v0), ddy)
                fx = _load_off(cam_params_ir, cam_base_idx, 0)
                fy = _load_off(cam_params_ir, cam_base_idx, 1)
                cx = _load_off(cam_params_ir, cam_base_idx, 2)
                cy = _load_off(cam_params_ir, cam_base_idx, 3)
                u = arith.addf(arith.mulf(ud, fx), cx)
                v = arith.addf(arith.mulf(vd, fy), cy)
                ok = _mlir_in_bounds(u, v, x_lo, x_hi, y_lo, y_hi)
                scf.yield_([arith.select(ok, u, c0), arith.select(ok, v, c0), ok])
            with ir.InsertionPoint(if_icd.else_block):
                scf.yield_([c0, c0, c0_i1])
            scf.yield_([if_icd.results[0], if_icd.results[1], if_icd.results[2]])
        with ir.InsertionPoint(if_z.else_block):
            scf.yield_([c0, c0, c0_i1])
        return if_z.results[0], if_z.results[1], if_z.results[2]

    if cam_mode == _CAM_ORTHO:
        if_z = scf.IfOp(
            arith.cmpf(arith.CmpFPredicate.OGT, pz_c, c0), [f32, f32, i1], has_else=True
        )
        with ir.InsertionPoint(if_z.then_block):
            if has_ext_dist:
                dx, dy, dz = _mlir_distort_ext_ray(
                    px_c, py_c, c1, ext_coeffs_ir, ext_h_order, ext_v_order
                )
                if_dz = scf.IfOp(
                    arith.cmpf(arith.CmpFPredicate.OGT, dz, c0),
                    [f32, f32, i1],
                    has_else=True,
                )
                with ir.InsertionPoint(if_dz.then_block):
                    inv_dz = arith.divf(c1, dz)
                    ox_d = arith.mulf(dx, inv_dz)
                    oy_d = arith.mulf(dy, inv_dz)
                    ext_ok = arith.andi(math_d.isfinite(ox_d), math_d.isfinite(oy_d))
                    scf.yield_([ox_d, oy_d, ext_ok])
                with ir.InsertionPoint(if_dz.else_block):
                    scf.yield_([c0, c0, c0_i1])
                ox, oy, ext_ok = if_dz.results[0], if_dz.results[1], if_dz.results[2]
            else:
                ox, oy, ext_ok = px_c, py_c, c1_i1
            if_eo = scf.IfOp(ext_ok, [f32, f32, i1], has_else=True)
            with ir.InsertionPoint(if_eo.then_block):
                fx = _load_off(cam_params_ir, cam_base_idx, 0)
                fy = _load_off(cam_params_ir, cam_base_idx, 1)
                cx = _load_off(cam_params_ir, cam_base_idx, 2)
                cy = _load_off(cam_params_ir, cam_base_idx, 3)
                u = arith.addf(arith.mulf(ox, fx), cx)
                v = arith.addf(arith.mulf(oy, fy), cy)
                ok = _mlir_in_bounds(u, v, x_lo, x_hi, y_lo, y_hi)
                scf.yield_([arith.select(ok, u, c0), arith.select(ok, v, c0), ok])
            with ir.InsertionPoint(if_eo.else_block):
                scf.yield_([c0, c0, c0_i1])
            scf.yield_([if_eo.results[0], if_eo.results[1], if_eo.results[2]])
        with ir.InsertionPoint(if_z.else_block):
            scf.yield_([c0, c0, c0_i1])
        return if_z.results[0], if_z.results[1], if_z.results[2]

    if cam_mode == _CAM_FISHEYE:
        dx, dy, dz = px_c, py_c, pz_c
        if has_ext_dist:
            dx, dy, dz = _mlir_distort_ext_ray(dx, dy, dz, ext_coeffs_ir, ext_h_order, ext_v_order)
        if_z = scf.IfOp(arith.cmpf(arith.CmpFPredicate.OGT, dz, c0), [f32, f32, i1], has_else=True)
        with ir.InsertionPoint(if_z.then_block):
            r_xy = _f32_max(math_d.sqrt(arith.addf(arith.mulf(dx, dx), arith.mulf(dy, dy))), c_eps)
            theta_full = math_d.atan2(r_xy, dz)
            max_ang = _load_off(cam_params_ir, cam_base_idx, 8)
            if_ang = scf.IfOp(
                arith.cmpf(arith.CmpFPredicate.OLT, theta_full, max_ang),
                [f32, f32, i1],
                has_else=True,
            )
            with ir.InsertionPoint(if_ang.then_block):
                t2 = arith.mulf(theta_full, theta_full)
                k1 = _load_off(cam_params_ir, cam_base_idx, 4)
                k2 = _load_off(cam_params_ir, cam_base_idx, 5)
                k3 = _load_off(cam_params_ir, cam_base_idx, 6)
                k4 = _load_off(cam_params_ir, cam_base_idx, 7)
                poly = arith.mulf(
                    theta_full,
                    arith.addf(
                        c1,
                        arith.mulf(
                            t2,
                            arith.addf(
                                k1,
                                arith.mulf(
                                    t2,
                                    arith.addf(
                                        k2, arith.mulf(t2, arith.addf(k3, arith.mulf(t2, k4)))
                                    ),
                                ),
                            ),
                        ),
                    ),
                )
                delta = arith.divf(poly, r_xy)
                if_del = scf.IfOp(
                    arith.cmpf(arith.CmpFPredicate.OGT, delta, c0),
                    [f32, f32, i1],
                    has_else=True,
                )
                with ir.InsertionPoint(if_del.then_block):
                    fx = _load_off(cam_params_ir, cam_base_idx, 0)
                    fy = _load_off(cam_params_ir, cam_base_idx, 1)
                    cx = _load_off(cam_params_ir, cam_base_idx, 2)
                    cy = _load_off(cam_params_ir, cam_base_idx, 3)
                    u = arith.addf(arith.mulf(arith.mulf(delta, dx), fx), cx)
                    v = arith.addf(arith.mulf(arith.mulf(delta, dy), fy), cy)
                    ok = _mlir_in_bounds(u, v, x_lo, x_hi, y_lo, y_hi)
                    scf.yield_([arith.select(ok, u, c0), arith.select(ok, v, c0), ok])
                with ir.InsertionPoint(if_del.else_block):
                    scf.yield_([c0, c0, c0_i1])
                scf.yield_([if_del.results[0], if_del.results[1], if_del.results[2]])
            with ir.InsertionPoint(if_ang.else_block):
                scf.yield_([c0, c0, c0_i1])
            scf.yield_([if_ang.results[0], if_ang.results[1], if_ang.results[2]])
        with ir.InsertionPoint(if_z.else_block):
            scf.yield_([c0, c0, c0_i1])
        return if_z.results[0], if_z.results[1], if_z.results[2]

    if cam_mode == _CAM_FTHETA:
        dx, dy, dz = px_c, py_c, pz_c
        if has_ext_dist:
            dx, dy, dz = _mlir_distort_ext_ray(dx, dy, dz, ext_coeffs_ir, ext_h_order, ext_v_order)
        r_xy = _f32_max(math_d.sqrt(arith.addf(arith.mulf(dx, dx), arith.mulf(dy, dy))), c_eps)
        theta_full = math_d.atan2(r_xy, dz)
        max_ang = _load_const_idx(extra_params_ir, 12)
        if_ang = scf.IfOp(
            arith.cmpf(arith.CmpFPredicate.OLT, theta_full, max_ang),
            [f32, f32, i1],
            has_else=True,
        )
        with ir.InsertionPoint(if_ang.then_block):
            a0 = _load_const_idx(extra_params_ir, 6)
            a1 = _load_const_idx(extra_params_ir, 7)
            a2 = _load_const_idx(extra_params_ir, 8)
            a3 = _load_const_idx(extra_params_ir, 9)
            a4 = _load_const_idx(extra_params_ir, 10)
            a5 = _load_const_idx(extra_params_ir, 11)
            delta = arith.addf(
                a0,
                arith.mulf(
                    theta_full,
                    arith.addf(
                        a1,
                        arith.mulf(
                            theta_full,
                            arith.addf(
                                a2,
                                arith.mulf(
                                    theta_full,
                                    arith.addf(
                                        a3,
                                        arith.mulf(
                                            theta_full, arith.addf(a4, arith.mulf(theta_full, a5))
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            )
            if ftheta_ref_poly == 0:
                p0 = _load_const_idx(extra_params_ir, 0)
                p1 = _load_const_idx(extra_params_ir, 1)
                p2 = _load_const_idx(extra_params_ir, 2)
                p3 = _load_const_idx(extra_params_ir, 3)
                p4 = _load_const_idx(extra_params_ir, 4)
                p5 = _load_const_idx(extra_params_ir, 5)
                c2 = arith.constant(f32, 2.0)
                c3 = arith.constant(f32, 3.0)
                c4 = arith.constant(f32, 4.0)
                c5 = arith.constant(f32, 5.0)
                c_df_eps = arith.constant(f32, 1e-12)
                c_st_eps = arith.constant(f32, 1e-6)
                conv = c0_i1
                for _ in range(3):
                    if_nc = scf.IfOp(arith.xori(conv, c1_i1), [f32, i1], has_else=True)
                    with ir.InsertionPoint(if_nc.then_block):
                        fv = arith.subf(
                            arith.addf(
                                p0,
                                arith.mulf(
                                    delta,
                                    arith.addf(
                                        p1,
                                        arith.mulf(
                                            delta,
                                            arith.addf(
                                                p2,
                                                arith.mulf(
                                                    delta,
                                                    arith.addf(
                                                        p3,
                                                        arith.mulf(
                                                            delta,
                                                            arith.addf(p4, arith.mulf(delta, p5)),
                                                        ),
                                                    ),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                            theta_full,
                        )
                        dfv = arith.addf(
                            p1,
                            arith.mulf(
                                delta,
                                arith.addf(
                                    arith.mulf(c2, p2),
                                    arith.mulf(
                                        delta,
                                        arith.addf(
                                            arith.mulf(c3, p3),
                                            arith.mulf(
                                                delta,
                                                arith.addf(
                                                    arith.mulf(c4, p4),
                                                    arith.mulf(delta, arith.mulf(c5, p5)),
                                                ),
                                            ),
                                        ),
                                    ),
                                ),
                            ),
                        )
                        if_df = scf.IfOp(
                            arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(dfv), c_df_eps),
                            [f32, i1],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_df.then_block):
                            step_d = arith.divf(fv, dfv)
                            new_d = arith.subf(delta, step_d)
                            new_c = arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(step_d), c_st_eps)
                            scf.yield_([new_d, new_c])
                        with ir.InsertionPoint(if_df.else_block):
                            scf.yield_([delta, c1_i1])
                        scf.yield_([if_df.results[0], if_df.results[1]])
                    with ir.InsertionPoint(if_nc.else_block):
                        scf.yield_([delta, conv])
                    delta, conv = if_nc.results[0], if_nc.results[1]

            inv_r = arith.divf(c1, r_xy)
            ox = arith.mulf(arith.mulf(delta, dx), inv_r)
            oy = arith.mulf(arith.mulf(delta, dy), inv_r)
            lin_c = _load_const_idx(extra_params_ir, 13)
            lin_d = _load_const_idx(extra_params_ir, 14)
            lin_e = _load_const_idx(extra_params_ir, 15)
            cx = _load_off(cam_params_ir, cam_base_idx, 2)
            cy = _load_off(cam_params_ir, cam_base_idx, 3)
            u = arith.addf(arith.addf(arith.mulf(lin_c, ox), arith.mulf(lin_d, oy)), cx)
            v = arith.addf(arith.addf(arith.mulf(lin_e, ox), oy), cy)
            ok = _mlir_in_bounds(u, v, x_lo, x_hi, y_lo, y_hi)
            scf.yield_([arith.select(ok, u, c0), arith.select(ok, v, c0), ok])
        with ir.InsertionPoint(if_ang.else_block):
            scf.yield_([c0, c0, c0_i1])
        return if_ang.results[0], if_ang.results[1], if_ang.results[2]

    # _CAM_LIDAR
    n2 = math_d.fma(px_c, px_c, math_d.fma(py_c, py_c, arith.mulf(pz_c, pz_c)))
    if_rn = scf.IfOp(
        arith.cmpf(arith.CmpFPredicate.OGT, n2, arith.constant(f32, 1e-16)),
        [f32, f32, i1],
        has_else=True,
    )
    with ir.InsertionPoint(if_rn.then_block):
        inv_r = math_d.rsqrt(n2)
        ux = arith.mulf(px_c, inv_r)
        uy = arith.mulf(py_c, inv_r)
        uz = arith.mulf(pz_c, inv_r)
        az = math_d.atan2(uy, ux)
        el = math_d.asin(_f32_clamp(uz, arith.constant(f32, -1.0), c1))
        h_start = _load_const_idx(extra_params_ir, 0)
        h_span = _load_const_idx(extra_params_ir, 1)
        v_start = _load_const_idx(extra_params_ir, 2)
        v_span = _load_const_idx(extra_params_ir, 3)
        rel_az = _mlir_pos_mod_2pi(
            arith.subf(az, h_start) if lidar_h_ccw else arith.subf(h_start, az)
        )
        rel_el = _mlir_pos_mod_2pi(
            arith.subf(el, v_start) if lidar_v_ccw else arith.subf(v_start, el)
        )
        c_mf = arith.constant(f32, float(margin_factor))
        c_2pi = arith.constant(f32, _TWO_PI)
        m_az = arith.mulf(h_span, c_mf)
        m_el = arith.mulf(v_span, c_mf)
        az_ok = arith.ori(
            arith.cmpf(arith.CmpFPredicate.OLE, rel_az, arith.addf(h_span, m_az)),
            arith.cmpf(arith.CmpFPredicate.OGE, rel_az, arith.subf(c_2pi, m_az)),
        )
        el_ok = arith.ori(
            arith.cmpf(arith.CmpFPredicate.OLE, rel_el, arith.addf(v_span, m_el)),
            arith.cmpf(arith.CmpFPredicate.OGE, rel_el, arith.subf(c_2pi, m_el)),
        )
        ok = arith.andi(az_ok, el_ok)
        c_s = arith.constant(f32, float(ANGLE_TO_PIXEL_SCALING_FACTOR))
        u = arith.mulf(az, c_s)
        v = arith.mulf(el, c_s)
        scf.yield_([arith.select(ok, u, c0), arith.select(ok, v, c0), ok])
    with ir.InsertionPoint(if_rn.else_block):
        scf.yield_([c0, c0, c0_i1])
    return if_rn.results[0], if_rn.results[1], if_rn.results[2]


def _mlir_relative_time(
    u: ir.Value,
    v: ir.Value,
    width: int,
    height: int,
    extra_params_ir: ir.Value,
    lidar_a2c_ir: ir.Value,
    *,
    cam_mode: int,
    rs_mode: int,
    lidar_h_ccw: bool,
    lidar_v_ccw: bool,
    lidar_h_map: int,
    lidar_w_map: int,
) -> ir.Value:
    """Compute per-point relative frame time tau in [0, 1] for rolling shutter."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0 = arith.constant(f32, 0.0)
    c1 = arith.constant(f32, 1.0)

    if rs_mode == 4:
        return c0

    if cam_mode == _CAM_LIDAR:
        n_cols = _load_const_idx(extra_params_ir, 4)
        if_nc = scf.IfOp(arith.cmpf(arith.CmpFPredicate.OGT, n_cols, c1), [f32], has_else=True)
        with ir.InsertionPoint(if_nc.then_block):
            c_inv_s = arith.constant(f32, 1.0 / float(ANGLE_TO_PIXEL_SCALING_FACTOR))
            az = arith.mulf(u, c_inv_s)
            el = arith.mulf(v, c_inv_s)
            h_start = _load_const_idx(extra_params_ir, 0)
            h_span = _load_const_idx(extra_params_ir, 1)
            v_start = _load_const_idx(extra_params_ir, 2)
            v_span = _load_const_idx(extra_params_ir, 3)
            rel_az = _mlir_pos_mod_2pi(
                arith.subf(az, h_start) if lidar_h_ccw else arith.subf(h_start, az)
            )
            rel_el = _mlir_pos_mod_2pi(
                arith.subf(el, v_start) if lidar_v_ccw else arith.subf(v_start, el)
            )
            c_eps8 = arith.constant(f32, 1e-8)
            d_el = _f32_max(
                arith.mulf(v_span, arith.constant(f32, 1.0 / float(lidar_h_map))), c_eps8
            )
            d_az = _f32_max(
                arith.mulf(h_span, arith.constant(f32, 1.0 / float(lidar_w_map))), c_eps8
            )
            c05 = arith.constant(f32, 0.5)
            i_el_raw = arith.fptosi(i32, math_d.floor(arith.addf(arith.divf(rel_el, d_el), c05)))
            i_az_raw = arith.fptosi(i32, math_d.floor(arith.addf(arith.divf(rel_az, d_az), c05)))
            c0_i32 = arith.constant(i32, 0)
            i_el = _i32_max(c0_i32, _i32_min(arith.constant(i32, lidar_h_map - 1), i_el_raw))
            i_az = _i32_max(c0_i32, _i32_min(arith.constant(i32, lidar_w_map - 1), i_az_raw))
            tbl_idx = arith.index_cast(
                idx_ty, arith.addi(arith.muli(i_el, arith.constant(i32, lidar_w_map)), i_az)
            )
            col_val = arith.sitofp(f32, memref_d.load(lidar_a2c_ir, [tbl_idx]))
            tau = _f32_clamp(arith.divf(col_val, arith.subf(n_cols, c1)), c0, c1)
            scf.yield_([tau])
        with ir.InsertionPoint(if_nc.else_block):
            scf.yield_([c0])
        return if_nc.results[0]

    tau = arith.constant(f32, 0.5)
    if rs_mode == 0:
        if height > 1:
            tau = arith.mulf(math_d.floor(v), arith.constant(f32, 1.0 / float(height - 1)))
    elif rs_mode == 1:
        if width > 1:
            tau = arith.mulf(math_d.floor(u), arith.constant(f32, 1.0 / float(width - 1)))
    elif rs_mode == 2:
        if height > 1:
            tau = arith.mulf(
                arith.subf(arith.constant(f32, float(height)), math_d.ceil(v)),
                arith.constant(f32, 1.0 / float(height - 1)),
            )
    elif rs_mode == 3:
        if width > 1:
            tau = arith.mulf(
                arith.subf(arith.constant(f32, float(width)), math_d.ceil(u)),
                arith.constant(f32, 1.0 / float(width - 1)),
            )
    return _f32_clamp(tau, c0, c1)


def _select_sigma_point(
    s_idx: ir.Value,
    m0: ir.Value,
    m1: ir.Value,
    m2: ir.Value,
    d0x: ir.Value,
    d0y: ir.Value,
    d0z: ir.Value,
    d1x: ir.Value,
    d1y: ir.Value,
    d1z: ir.Value,
    d2x: ir.Value,
    d2y: ir.Value,
    d2z: ir.Value,
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """Select sigma point s_idx in 0..6: 0=m, 1..3=m+d_{k}, 4..6=m-d_{k}."""
    idx_ty = ir.IndexType.get()
    c0_f = arith.constant(ir.F32Type.get(), 0.0)
    is_1 = arith.cmpi(arith.CmpIPredicate.eq, s_idx, arith.constant(idx_ty, 1))
    is_2 = arith.cmpi(arith.CmpIPredicate.eq, s_idx, arith.constant(idx_ty, 2))
    is_3 = arith.cmpi(arith.CmpIPredicate.eq, s_idx, arith.constant(idx_ty, 3))
    is_4 = arith.cmpi(arith.CmpIPredicate.eq, s_idx, arith.constant(idx_ty, 4))
    is_5 = arith.cmpi(arith.CmpIPredicate.eq, s_idx, arith.constant(idx_ty, 5))
    is_6 = arith.cmpi(arith.CmpIPredicate.eq, s_idx, arith.constant(idx_ty, 6))

    # Pick delta vector (0 for s_idx==0, d0 for 1/4, d1 for 2/5, d2 for 3/6) and sign
    sel_d0 = arith.ori(is_1, is_4)
    sel_d1 = arith.ori(is_2, is_5)
    sel_d2 = arith.ori(is_3, is_6)
    is_neg = arith.ori(is_4, arith.ori(is_5, is_6))

    dx = arith.select(sel_d0, d0x, arith.select(sel_d1, d1x, arith.select(sel_d2, d2x, c0_f)))
    dy = arith.select(sel_d0, d0y, arith.select(sel_d1, d1y, arith.select(sel_d2, d2y, c0_f)))
    dz = arith.select(sel_d0, d0z, arith.select(sel_d1, d1z, arith.select(sel_d2, d2z, c0_f)))

    dx = arith.select(is_neg, arith.negf(dx), dx)
    dy = arith.select(is_neg, arith.negf(dy), dy)
    dz = arith.select(is_neg, arith.negf(dz), dz)
    return arith.addf(m0, dx), arith.addf(m1, dy), arith.addf(m2, dz)
