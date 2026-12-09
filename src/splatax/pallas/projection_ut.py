# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused general Unscented Transform (3DGUT) projection kernel."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import math as math_d
from jaxlib.mlir.dialects import memref as memref_d

from .._cameras import (
    BivariateWindshieldModelParameters,
    CameraModel,
    ExternalDistortionModelParameters,
    ExternalDistortionReferencePolynomial,
    FThetaCameraDistortionParameters,
    FThetaPolynomialType,
    OpenCVFisheyeCameraModel,
    RollingShutterType,
    interpolate_pose7,
    ref_compute_order,
    viewmat_to_pose7,
)
from .._constants import (
    ALPHA_THRESHOLD,
    ANGLE_TO_PIXEL_SCALING_FACTOR,
    GAUSSIAN_EXTEND,
    MIN_COMPENSATION,
)
from .._lidar import RowOffsetStructuredSpinningLidarModelParametersExt, SpinningDirection
from ._mgpu import (
    _REF_RO,
    _REF_WO,
    _extract_splat,
    _ptx_abs,
    _ptx_ld_global_v4_f32,
    _ptx_st_global_v2_f32,
    _ptx_st_global_v2_i32,
    mgpu_call,
    mgpu_program_id,
)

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

_NO_REDUCE = plgpu.CompilerParams(reduction_scratch_bytes=0)


# ---------------------------------------------------------------------------
# MLIR scalar math & geometry helpers
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# Pallas Mosaic GPU kernel launcher
# ---------------------------------------------------------------------------


def _proj_ut_general_pallas(
    means_1d: Array,
    quats_1d: Array,
    scales_1d: Array,
    opacities_1d: Array,
    pose0_1d: Array,
    pose1_1d: Array,
    pose_mid_1d: Array,
    cam_params_1d: Array,
    extra_params_1d: Array,
    ext_coeffs_1d: Array,
    lidar_a2c_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    w0_m: float,
    w0_c: float,
    wi: float,
    sqrt_d_lam: float,
    margin_factor: float,
    cam_mode: int,
    rs_mode: int,
    has_rs: bool,
    has_ext_dist: bool,
    ext_h_order: int,
    ext_v_order: int,
    ftheta_ref_poly: int,
    lidar_h_ccw: bool,
    lidar_v_ccw: bool,
    lidar_h_map: int,
    lidar_w_map: int,
    require_all_valid: bool,
    has_opacities: bool,
    calc_comp: bool,
    global_z_order: bool,
) -> tuple[Array, Array, Array, Array, Array]:
    n_total = B * C * N
    block = 256
    use_2d_grid = B * C <= 65535
    grid: tuple[int, ...] = (
        (pl.cdiv(N, block), B * C) if use_2d_grid else (pl.cdiv(n_total, block),)
    )
    use_radial_cull = (not global_z_order) and (cam_mode in (_CAM_LIDAR, _CAM_FTHETA))
    unroll_non_rs = (not has_rs) and (not has_ext_dist) and (cam_mode in (_CAM_PINHOLE, _CAM_ORTHO))

    def kernel(
        m_ref,
        q_ref,
        s_ref,
        op_ref,
        p0_ref,
        p1_ref,
        pm_ref,
        cp_ref,
        ep_ref,
        ec_ref,
        a2c_ref,
        o_rad,
        o_m2d,
        o_dep,
        o_con,
        o_cmp,
    ):
        g0_arg = mgpu_program_id(0)
        g1_arg = mgpu_program_id(1) if use_2d_grid else g0_arg

        arg_types: tuple[Any, ...] = (
            *((_REF_RO,) * 11),
            *((_REF_WO,) * 5),
            plgpu.Layout.WG_SPLAT,
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_ut(
            ctx,
            m_ir,
            q_ir,
            s_ir,
            op_ir,
            p0_ir,
            p1_ir,
            pm_ir,
            cp_ir,
            ep_ir,
            ec_ir,
            a2c_ir,
            rad_o,
            m2d_o,
            dep_o,
            con_o,
            cmp_o,
            g0_fa,
            g1_fa,
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            g0 = _extract_splat(g0_fa)

            if use_2d_grid:
                bc_i32 = _extract_splat(g1_fa)
                n_i32 = arith.addi(arith.muli(g0, arith.constant(i32, block)), tid_i32)
                in_b = arith.cmpi(arith.CmpIPredicate.slt, n_i32, arith.constant(i32, N))
            else:
                idx_i32_1d = arith.addi(arith.muli(g0, arith.constant(i32, block)), tid_i32)
                in_b = arith.cmpi(arith.CmpIPredicate.slt, idx_i32_1d, arith.constant(i32, n_total))

            if_in = scf.IfOp(in_b)
            with ir.InsertionPoint(if_in.then_block):
                c0_i1 = arith.constant(i1, 0)
                c1_i1 = arith.constant(i1, 1)
                c0_i32 = arith.constant(i32, 0)
                c1_i32 = arith.constant(i32, 1)
                c1_idx = arith.constant(idx_ty, 1)
                c2_idx = arith.constant(idx_ty, 2)
                c3_idx = arith.constant(idx_ty, 3)
                c0_f = arith.constant(f32, 0.0)
                c1_f = arith.constant(f32, 1.0)
                c2_f = arith.constant(f32, 2.0)
                c_eps = arith.constant(f32, _EPS_F32)

                if use_2d_grid:
                    c_N = arith.constant(i32, N)
                    b_i32 = c0_i32 if B == 1 else arith.divui(bc_i32, arith.constant(i32, C))
                    idx_i32 = arith.addi(arith.muli(bc_i32, c_N), n_i32)
                    bn_i32 = n_i32 if B == 1 else arith.addi(arith.muli(b_i32, c_N), n_i32)
                else:
                    c_N = arith.constant(i32, N)
                    idx_i32 = idx_i32_1d
                    bc_i32 = arith.divui(idx_i32, c_N)
                    n_i32 = arith.subi(idx_i32, arith.muli(bc_i32, c_N))
                    b_i32 = c0_i32 if B == 1 else arith.divui(bc_i32, arith.constant(i32, C))
                    bn_i32 = n_i32 if B == 1 else arith.addi(arith.muli(b_i32, c_N), n_i32)

                idx_i = arith.index_cast(idx_ty, idx_i32)
                bn_i = arith.index_cast(idx_ty, bn_i32)
                bc_i = arith.index_cast(idx_ty, bc_i32)

                bn3 = arith.muli(bn_i, c3_idx)
                mx = _load_off(m_ir, bn3, 0)
                my = _load_off(m_ir, bn3, 1)
                mz = _load_off(m_ir, bn3, 2)

                pb = arith.muli(bc_i, arith.constant(idx_ty, 7))
                mt0 = _load_off(pm_ir, pb, 0)
                mt1 = _load_off(pm_ir, pb, 1)
                mt2 = _load_off(pm_ir, pb, 2)
                mqw = _load_off(pm_ir, pb, 3)
                mqx = _load_off(pm_ir, pb, 4)
                mqy = _load_off(pm_ir, pb, 5)
                mqz = _load_off(pm_ir, pb, 6)
                rm0, rm1, rm2 = _mlir_quat_rotate(mqw, mqx, mqy, mqz, mx, my, mz)
                mc0 = arith.addf(rm0, mt0)
                mc1 = arith.addf(rm1, mt1)
                mc2 = arith.addf(rm2, mt2)

                need_radial = (not global_z_order) or use_radial_cull
                radial_dist = (
                    math_d.sqrt(
                        arith.addf(
                            arith.addf(arith.mulf(mc0, mc0), arith.mulf(mc1, mc1)),
                            arith.mulf(mc2, mc2),
                        )
                    )
                    if need_radial
                    else mc2
                )
                cull_depth = radial_dist if use_radial_cull else mc2
                depth_out = mc2 if global_z_order else radial_dist

                in_z = arith.andi(
                    arith.cmpf(
                        arith.CmpFPredicate.OGE, cull_depth, arith.constant(f32, float(near_plane))
                    ),
                    arith.cmpf(
                        arith.CmpFPredicate.OLE, cull_depth, arith.constant(f32, float(far_plane))
                    ),
                )

                # Results: [valid, rx, ry, mx2, my2, con0, con1, con2, comp]
                res_tys = [i1, i32, i32, f32, f32, f32, f32, f32, f32]
                if_z = scf.IfOp(in_z, res_tys, has_else=True)
                with ir.InsertionPoint(if_z.then_block):
                    bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                    qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, bn4_i64)
                    q2 = arith.addf(
                        arith.addf(arith.mulf(qw, qw), arith.mulf(qx, qx)),
                        arith.addf(arith.mulf(qy, qy), arith.mulf(qz, qz)),
                    )
                    sx = _load_off(s_ir, bn3, 0)
                    sy = _load_off(s_ir, bn3, 1)
                    sz = _load_off(s_ir, bn3, 2)
                    geom_ok = arith.andi(
                        arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGT, q2, c_eps),
                            arith.cmpf(arith.CmpFPredicate.OGT, sx, c_eps),
                        ),
                        arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGT, sy, c_eps),
                            arith.cmpf(arith.CmpFPredicate.OGT, sz, c_eps),
                        ),
                    )
                    op_raw_z = memref_d.load(op_ir, [bn_i]) if has_opacities else c1_f
                    if has_opacities and not calc_comp:
                        geom_ok = arith.andi(
                            geom_ok,
                            arith.cmpf(
                                arith.CmpFPredicate.OGE,
                                op_raw_z,
                                arith.constant(f32, float(ALPHA_THRESHOLD)),
                            ),
                        )
                    if_g = scf.IfOp(geom_ok, res_tys, has_else=True)
                    with ir.InsertionPoint(if_g.then_block):
                        q_inv = math_d.rsqrt(q2)
                        w = arith.mulf(qw, q_inv)
                        x = arith.mulf(qx, q_inv)
                        y = arith.mulf(qy, q_inv)
                        z = arith.mulf(qz, q_inv)
                        c_sdl = arith.constant(f32, float(sqrt_d_lam))
                        s0 = arith.mulf(c_sdl, sx)
                        s1 = arith.mulf(c_sdl, sy)
                        s2 = arith.mulf(c_sdl, sz)

                        cam_base = arith.muli(bc_i, arith.constant(idx_ty, 16))
                        wf = arith.constant(f32, float(width))
                        hf = arith.constant(f32, float(height))
                        x_lo = arith.constant(f32, float(-margin_factor * width))
                        x_hi = arith.constant(f32, float((1.0 + margin_factor) * width))
                        y_lo = arith.constant(f32, float(-margin_factor * height))
                        y_hi = arith.constant(f32, float((1.0 + margin_factor) * height))

                        proj_kw = dict(
                            cam_mode=cam_mode,
                            has_ext_dist=has_ext_dist,
                            ext_h_order=ext_h_order,
                            ext_v_order=ext_v_order,
                            ftheta_ref_poly=ftheta_ref_poly,
                            lidar_h_ccw=lidar_h_ccw,
                            lidar_v_ccw=lidar_v_ccw,
                        )

                        if not has_rs:
                            # Compose q_cam = mq * q in 16 FLOPs
                            qcw = arith.subf(
                                arith.subf(
                                    arith.subf(arith.mulf(mqw, w), arith.mulf(mqx, x)),
                                    arith.mulf(mqy, y),
                                ),
                                arith.mulf(mqz, z),
                            )
                            qcx = arith.subf(
                                arith.addf(
                                    arith.addf(arith.mulf(mqw, x), arith.mulf(mqx, w)),
                                    arith.mulf(mqy, z),
                                ),
                                arith.mulf(mqz, y),
                            )
                            qcy = arith.addf(
                                arith.addf(
                                    arith.subf(arith.mulf(mqw, y), arith.mulf(mqx, z)),
                                    arith.mulf(mqy, w),
                                ),
                                arith.mulf(mqz, x),
                            )
                            qcz = arith.addf(
                                arith.subf(
                                    arith.addf(arith.mulf(mqw, z), arith.mulf(mqx, y)),
                                    arith.mulf(mqy, x),
                                ),
                                arith.mulf(mqz, w),
                            )

                            d0x = arith.mulf(
                                arith.subf(
                                    c1_f,
                                    arith.mulf(
                                        c2_f, arith.addf(arith.mulf(qcy, qcy), arith.mulf(qcz, qcz))
                                    ),
                                ),
                                s0,
                            )
                            d0y = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.addf(arith.mulf(qcx, qcy), arith.mulf(qcw, qcz))
                                ),
                                s0,
                            )
                            d0z = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.subf(arith.mulf(qcx, qcz), arith.mulf(qcw, qcy))
                                ),
                                s0,
                            )
                            d1x = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.subf(arith.mulf(qcx, qcy), arith.mulf(qcw, qcz))
                                ),
                                s1,
                            )
                            d1y = arith.mulf(
                                arith.subf(
                                    c1_f,
                                    arith.mulf(
                                        c2_f, arith.addf(arith.mulf(qcx, qcx), arith.mulf(qcz, qcz))
                                    ),
                                ),
                                s1,
                            )
                            d1z = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.addf(arith.mulf(qcy, qcz), arith.mulf(qcw, qcx))
                                ),
                                s1,
                            )
                            d2x = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.addf(arith.mulf(qcx, qcz), arith.mulf(qcw, qcy))
                                ),
                                s2,
                            )
                            d2y = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.subf(arith.mulf(qcy, qcz), arith.mulf(qcw, qcx))
                                ),
                                s2,
                            )
                            d2z = arith.mulf(
                                arith.subf(
                                    c1_f,
                                    arith.mulf(
                                        c2_f, arith.addf(arith.mulf(qcx, qcx), arith.mulf(qcy, qcy))
                                    ),
                                ),
                                s2,
                            )

                            if unroll_non_rs:
                                pts_c = (
                                    (mc0, mc1, mc2),
                                    (
                                        arith.addf(mc0, d0x),
                                        arith.addf(mc1, d0y),
                                        arith.addf(mc2, d0z),
                                    ),
                                    (
                                        arith.addf(mc0, d1x),
                                        arith.addf(mc1, d1y),
                                        arith.addf(mc2, d1z),
                                    ),
                                    (
                                        arith.addf(mc0, d2x),
                                        arith.addf(mc1, d2y),
                                        arith.addf(mc2, d2z),
                                    ),
                                    (
                                        arith.subf(mc0, d0x),
                                        arith.subf(mc1, d0y),
                                        arith.subf(mc2, d0z),
                                    ),
                                    (
                                        arith.subf(mc0, d1x),
                                        arith.subf(mc1, d1y),
                                        arith.subf(mc2, d1z),
                                    ),
                                    (
                                        arith.subf(mc0, d2x),
                                        arith.subf(mc1, d2y),
                                        arith.subf(mc2, d2z),
                                    ),
                                )
                                pu: list[ir.Value] = []
                                pv: list[ir.Value] = []
                                n_valid_pts = c0_i32
                                for px_c, py_c, pz_c in pts_c:
                                    u_s, v_s, ok_s = _mlir_project_cam_pt(
                                        px_c,
                                        py_c,
                                        pz_c,
                                        cp_ir,
                                        cam_base,
                                        ep_ir,
                                        ec_ir,
                                        x_lo,
                                        x_hi,
                                        y_lo,
                                        y_hi,
                                        margin_factor,
                                        **proj_kw,
                                    )
                                    pu.append(arith.select(ok_s, u_s, c0_f))
                                    pv.append(arith.select(ok_s, v_s, c0_f))
                                    n_valid_pts = arith.addi(n_valid_pts, arith.extui(i32, ok_s))
                            else:
                                init_args = [c0_f] * 14 + [c0_i32]
                                for_s = scf.ForOp(
                                    arith.constant(idx_ty, 0),
                                    arith.constant(idx_ty, 7),
                                    c1_idx,
                                    init_args,
                                )
                                with ir.InsertionPoint(for_s.body):
                                    s_iv = for_s.induction_variable
                                    cur_pu = list(for_s.inner_iter_args[:7])
                                    cur_pv = list(for_s.inner_iter_args[7:14])
                                    cur_nv = for_s.inner_iter_args[14]
                                    px_c, py_c, pz_c = _select_sigma_point(
                                        s_iv,
                                        mc0,
                                        mc1,
                                        mc2,
                                        d0x,
                                        d0y,
                                        d0z,
                                        d1x,
                                        d1y,
                                        d1z,
                                        d2x,
                                        d2y,
                                        d2z,
                                    )
                                    u_s, v_s, ok_s = _mlir_project_cam_pt(
                                        px_c,
                                        py_c,
                                        pz_c,
                                        cp_ir,
                                        cam_base,
                                        ep_ir,
                                        ec_ir,
                                        x_lo,
                                        x_hi,
                                        y_lo,
                                        y_hi,
                                        margin_factor,
                                        **proj_kw,
                                    )
                                    u_v = arith.select(ok_s, u_s, c0_f)
                                    v_v = arith.select(ok_s, v_s, c0_f)
                                    nxt_pu: list[ir.Value] = []
                                    nxt_pv: list[ir.Value] = []
                                    for k_s in range(7):
                                        eq_k = arith.cmpi(
                                            arith.CmpIPredicate.eq,
                                            s_iv,
                                            arith.constant(idx_ty, k_s),
                                        )
                                        nxt_pu.append(arith.select(eq_k, u_v, cur_pu[k_s]))
                                        nxt_pv.append(arith.select(eq_k, v_v, cur_pv[k_s]))
                                    nxt_nv = arith.addi(cur_nv, arith.extui(i32, ok_s))
                                    scf.yield_([*nxt_pu, *nxt_pv, nxt_nv])
                                pu = list(for_s.results[:7])
                                pv = list(for_s.results[7:14])
                                n_valid_pts = for_s.results[14]
                        else:
                            # Rolling shutter: world-space sigma points + iterative pose refinement
                            r00 = arith.subf(
                                c1_f,
                                arith.mulf(c2_f, arith.addf(arith.mulf(y, y), arith.mulf(z, z))),
                            )
                            r01 = arith.mulf(c2_f, arith.subf(arith.mulf(x, y), arith.mulf(w, z)))
                            r02 = arith.mulf(c2_f, arith.addf(arith.mulf(x, z), arith.mulf(w, y)))
                            r10 = arith.mulf(c2_f, arith.addf(arith.mulf(x, y), arith.mulf(w, z)))
                            r11 = arith.subf(
                                c1_f,
                                arith.mulf(c2_f, arith.addf(arith.mulf(x, x), arith.mulf(z, z))),
                            )
                            r12 = arith.mulf(c2_f, arith.subf(arith.mulf(y, z), arith.mulf(w, x)))
                            r20 = arith.mulf(c2_f, arith.subf(arith.mulf(x, z), arith.mulf(w, y)))
                            r21 = arith.mulf(c2_f, arith.addf(arith.mulf(y, z), arith.mulf(w, x)))
                            r22 = arith.subf(
                                c1_f,
                                arith.mulf(c2_f, arith.addf(arith.mulf(x, x), arith.mulf(y, y))),
                            )

                            d0x, d0y, d0z = (
                                arith.mulf(r00, s0),
                                arith.mulf(r10, s0),
                                arith.mulf(r20, s0),
                            )
                            d1x, d1y, d1z = (
                                arith.mulf(r01, s1),
                                arith.mulf(r11, s1),
                                arith.mulf(r21, s1),
                            )
                            d2x, d2y, d2z = (
                                arith.mulf(r02, s2),
                                arith.mulf(r12, s2),
                                arith.mulf(r22, s2),
                            )

                            p0t0 = _load_off(p0_ir, pb, 0)
                            p0t1 = _load_off(p0_ir, pb, 1)
                            p0t2 = _load_off(p0_ir, pb, 2)
                            p0qw = _load_off(p0_ir, pb, 3)
                            p0qx = _load_off(p0_ir, pb, 4)
                            p0qy = _load_off(p0_ir, pb, 5)
                            p0qz = _load_off(p0_ir, pb, 6)

                            p1t0 = _load_off(p1_ir, pb, 0)
                            p1t1 = _load_off(p1_ir, pb, 1)
                            p1t2 = _load_off(p1_ir, pb, 2)
                            p1qw = _load_off(p1_ir, pb, 3)
                            p1qx = _load_off(p1_ir, pb, 4)
                            p1qy = _load_off(p1_ir, pb, 5)
                            p1qz = _load_off(p1_ir, pb, 6)

                            # Rotate each sigma point on demand by pose0 (and by pose1 ONLY on
                            # fallback) instead of holding 24 extra c0_*/c1_* floats across for_rs.
                            c10_i32 = arith.constant(i32, 10)
                            cm1_f = arith.constant(f32, -1.0)
                            c_tau_eps = arith.constant(f32, 1e-6)

                            use_online_rs = require_all_valid
                            init_args = (
                                ([c0_f] * 7 + [c0_i32])
                                if use_online_rs
                                else ([c0_f] * 14 + [c0_i32])
                            )
                            for_rs = scf.ForOp(
                                arith.constant(idx_ty, 0),
                                arith.constant(idx_ty, 7),
                                c1_idx,
                                init_args,
                            )
                            with ir.InsertionPoint(for_rs.body):
                                s_iv = for_rs.induction_variable
                                wx, wy, wz = _select_sigma_point(
                                    s_iv, mx, my, mz, d0x, d0y, d0z, d1x, d1y, d1z, d2x, d2y, d2z
                                )
                                r0x, r0y, r0z = _mlir_quat_rotate(
                                    p0qw, p0qx, p0qy, p0qz, wx, wy, wz
                                )
                                c0x = arith.addf(r0x, p0t0)
                                c0y = arith.addf(r0y, p0t1)
                                c0z = arith.addf(r0z, p0t2)

                                u0, v0, ok0 = _mlir_project_cam_pt(
                                    c0x,
                                    c0y,
                                    c0z,
                                    cp_ir,
                                    cam_base,
                                    ep_ir,
                                    ec_ir,
                                    x_lo,
                                    x_hi,
                                    y_lo,
                                    y_hi,
                                    margin_factor,
                                    **proj_kw,
                                )
                                # Only rotate & evaluate pose1 projection when pose0 failed.
                                if_fb = scf.IfOp(ok0, [f32, f32, i1], has_else=True)
                                with ir.InsertionPoint(if_fb.then_block):
                                    scf.yield_([u0, v0, c1_i1])
                                with ir.InsertionPoint(if_fb.else_block):
                                    r1x, r1y, r1z = _mlir_quat_rotate(
                                        p1qw, p1qx, p1qy, p1qz, wx, wy, wz
                                    )
                                    u1, v1, ok1 = _mlir_project_cam_pt(
                                        arith.addf(r1x, p1t0),
                                        arith.addf(r1y, p1t1),
                                        arith.addf(r1z, p1t2),
                                        cp_ir,
                                        cam_base,
                                        ep_ir,
                                        ec_ir,
                                        x_lo,
                                        x_hi,
                                        y_lo,
                                        y_hi,
                                        margin_factor,
                                        **proj_kw,
                                    )
                                    scf.yield_([u1, v1, ok1])

                                u_init, v_init, any_ok = (
                                    if_fb.results[0],
                                    if_fb.results[1],
                                    if_fb.results[2],
                                )

                                if_any = scf.IfOp(any_ok, [f32, f32, i1], has_else=True)
                                with ir.InsertionPoint(if_any.then_block):
                                    # State: [rs_it: i32, rs_done: i1, u: f32, v: f32, prev_tau: f32, last_ok: i1]
                                    wh_tys = [i32, i1, f32, f32, f32, i1]
                                    wh = scf.WhileOp(
                                        wh_tys, [c0_i32, c0_i1, u_init, v_init, cm1_f, c1_i1]
                                    )
                                    b_blk = wh.before.blocks.append(*wh_tys)
                                    with ir.InsertionPoint(b_blk):
                                        w_it, w_done = b_blk.arguments[0], b_blk.arguments[1]
                                        w_cond = arith.andi(
                                            arith.cmpi(arith.CmpIPredicate.slt, w_it, c10_i32),
                                            arith.xori(w_done, c1_i1),
                                        )
                                        scf.ConditionOp(w_cond, list(b_blk.arguments))

                                    a_blk = wh.after.blocks.append(*wh_tys)
                                    with ir.InsertionPoint(a_blk):
                                        w_it, _, w_u, w_v, w_ptau, w_lok = a_blk.arguments
                                        tau = _mlir_relative_time(
                                            w_u,
                                            w_v,
                                            width,
                                            height,
                                            ep_ir,
                                            a2c_ir,
                                            cam_mode=cam_mode,
                                            rs_mode=rs_mode,
                                            lidar_h_ccw=lidar_h_ccw,
                                            lidar_v_ccw=lidar_v_ccw,
                                            lidar_h_map=lidar_h_map,
                                            lidar_w_map=lidar_w_map,
                                        )
                                        conv_tau = arith.andi(
                                            arith.cmpi(arith.CmpIPredicate.sgt, w_it, c0_i32),
                                            arith.cmpf(
                                                arith.CmpFPredicate.OLT,
                                                _ptx_abs(arith.subf(tau, w_ptau)),
                                                c_tau_eps,
                                            ),
                                        )
                                        if_ct = scf.IfOp(
                                            conv_tau, [i1, f32, f32, f32, i1], has_else=True
                                        )
                                        with ir.InsertionPoint(if_ct.then_block):
                                            scf.yield_([c1_i1, w_u, w_v, w_ptau, w_lok])
                                        with ir.InsertionPoint(if_ct.else_block):
                                            omt = arith.subf(c1_f, tau)
                                            tt0 = arith.addf(
                                                arith.mulf(omt, p0t0), arith.mulf(tau, p1t0)
                                            )
                                            tt1 = arith.addf(
                                                arith.mulf(omt, p0t1), arith.mulf(tau, p1t1)
                                            )
                                            tt2 = arith.addf(
                                                arith.mulf(omt, p0t2), arith.mulf(tau, p1t2)
                                            )
                                            tqw, tqx, tqy, tqz = _mlir_quat_slerp(
                                                p0qw, p0qx, p0qy, p0qz, p1qw, p1qx, p1qy, p1qz, tau
                                            )
                                            ctx_r, cty_r, ctz_r = _mlir_quat_rotate(
                                                tqw, tqx, tqy, tqz, wx, wy, wz
                                            )
                                            un, vn, okn = _mlir_project_cam_pt(
                                                arith.addf(ctx_r, tt0),
                                                arith.addf(cty_r, tt1),
                                                arith.addf(ctz_r, tt2),
                                                cp_ir,
                                                cam_base,
                                                ep_ir,
                                                ec_ir,
                                                x_lo,
                                                x_hi,
                                                y_lo,
                                                y_hi,
                                                margin_factor,
                                                **proj_kw,
                                            )
                                            nu = arith.select(okn, un, w_u)
                                            nv = arith.select(okn, vn, w_v)
                                            ndone = arith.xori(okn, c1_i1)
                                            scf.yield_([ndone, nu, nv, tau, okn])
                                        scf.YieldOp(
                                            [
                                                arith.addi(w_it, c1_i32),
                                                if_ct.results[0],
                                                if_ct.results[1],
                                                if_ct.results[2],
                                                if_ct.results[3],
                                                if_ct.results[4],
                                            ]
                                        )
                                    ok_f = wh.results[5]
                                    scf.yield_(
                                        [
                                            arith.select(ok_f, wh.results[2], c0_f),
                                            arith.select(ok_f, wh.results[3], c0_f),
                                            ok_f,
                                        ]
                                    )
                                with ir.InsertionPoint(if_any.else_block):
                                    scf.yield_([c0_f, c0_f, c0_i1])

                                u_v, v_v, ok_s = (
                                    if_any.results[0],
                                    if_any.results[1],
                                    if_any.results[2],
                                )
                                if use_online_rs:
                                    cu0, cv0, csdu, csdv, csdu2, csduv, csdv2, cur_nv = (
                                        for_rs.inner_iter_args
                                    )
                                    is_s0 = arith.cmpi(
                                        arith.CmpIPredicate.eq, s_iv, arith.constant(idx_ty, 0)
                                    )
                                    nu0 = arith.select(is_s0, u_v, cu0)
                                    nv0 = arith.select(is_s0, v_v, cv0)
                                    du = arith.select(is_s0, c0_f, arith.subf(u_v, cu0))
                                    dv = arith.select(is_s0, c0_f, arith.subf(v_v, cv0))
                                    scf.yield_(
                                        [
                                            nu0,
                                            nv0,
                                            arith.addf(csdu, du),
                                            arith.addf(csdv, dv),
                                            math_d.fma(du, du, csdu2),
                                            math_d.fma(du, dv, csduv),
                                            math_d.fma(dv, dv, csdv2),
                                            arith.addi(cur_nv, arith.extui(i32, ok_s)),
                                        ]
                                    )
                                else:
                                    cur_pu = list(for_rs.inner_iter_args[:7])
                                    cur_pv = list(for_rs.inner_iter_args[7:14])
                                    cur_nv = for_rs.inner_iter_args[14]
                                    nxt_pu = []
                                    nxt_pv = []
                                    for k_s in range(7):
                                        eq_k = arith.cmpi(
                                            arith.CmpIPredicate.eq,
                                            s_iv,
                                            arith.constant(idx_ty, k_s),
                                        )
                                        nxt_pu.append(arith.select(eq_k, u_v, cur_pu[k_s]))
                                        nxt_pv.append(arith.select(eq_k, v_v, cur_pv[k_s]))
                                    nxt_nv = arith.addi(cur_nv, arith.extui(i32, ok_s))
                                    scf.yield_([*nxt_pu, *nxt_pv, nxt_nv])

                            if use_online_rs:
                                rs_u0, rs_v0, rs_sdu, rs_sdv, rs_sdu2, rs_sduv, rs_sdv2 = (
                                    for_rs.results[:7]
                                )
                                n_valid_pts = for_rs.results[7]
                                pu = []
                                pv = []
                            else:
                                pu = list(for_rs.results[:7])
                                pv = list(for_rs.results[7:14])
                                n_valid_pts = for_rs.results[14]

                        ut_ok = (
                            arith.cmpi(arith.CmpIPredicate.eq, n_valid_pts, arith.constant(i32, 7))
                            if require_all_valid
                            else arith.cmpi(arith.CmpIPredicate.sgt, n_valid_pts, c0_i32)
                        )
                        if_ut = scf.IfOp(ut_ok, res_tys, has_else=True)
                        with ir.InsertionPoint(if_ut.then_block):
                            c_w0m = arith.constant(f32, float(w0_m))
                            c_w0c = arith.constant(f32, float(w0_c))
                            c_wi = arith.constant(f32, float(wi))

                            if has_rs and require_all_valid:
                                c_dm_w = arith.constant(f32, float(w0_c + 6.0 * wi - 2.0))
                                dmu = arith.mulf(c_wi, rs_sdu)
                                dmv = arith.mulf(c_wi, rs_sdv)
                                mx2 = arith.addf(rs_u0, dmu)
                                my2 = arith.addf(rs_v0, dmv)
                                cov00 = math_d.fma(
                                    c_dm_w, arith.mulf(dmu, dmu), arith.mulf(c_wi, rs_sdu2)
                                )
                                cov01 = math_d.fma(
                                    c_dm_w, arith.mulf(dmu, dmv), arith.mulf(c_wi, rs_sduv)
                                )
                                cov11 = math_d.fma(
                                    c_dm_w, arith.mulf(dmv, dmv), arith.mulf(c_wi, rs_sdv2)
                                )
                            else:
                                sum_u = pu[1]
                                sum_v = pv[1]
                                for k_s in range(2, 7):
                                    sum_u = arith.addf(sum_u, pu[k_s])
                                    sum_v = arith.addf(sum_v, pv[k_s])
                                mx2 = math_d.fma(c_w0m, pu[0], arith.mulf(c_wi, sum_u))
                                my2 = math_d.fma(c_w0m, pv[0], arith.mulf(c_wi, sum_v))

                                du0 = arith.subf(pu[0], mx2)
                                dv0 = arith.subf(pv[0], my2)
                                cov00 = arith.mulf(arith.mulf(c_w0c, du0), du0)
                                cov01 = arith.mulf(arith.mulf(c_w0c, du0), dv0)
                                cov11 = arith.mulf(arith.mulf(c_w0c, dv0), dv0)
                                for k_s in range(1, 7):
                                    dus = arith.subf(pu[k_s], mx2)
                                    dvs = arith.subf(pv[k_s], my2)
                                    cov00 = math_d.fma(arith.mulf(c_wi, dus), dus, cov00)
                                    cov01 = math_d.fma(arith.mulf(c_wi, dus), dvs, cov01)
                                    cov11 = math_d.fma(arith.mulf(c_wi, dvs), dvs, cov11)

                            det_orig = arith.subf(
                                arith.mulf(cov00, cov11), arith.mulf(cov01, cov01)
                            )
                            c_eps2d = arith.constant(f32, float(eps2d))
                            c00 = arith.addf(cov00, c_eps2d)
                            c01 = cov01
                            c11 = arith.addf(cov11, c_eps2d)
                            det_blur = arith.subf(arith.mulf(c00, c11), arith.mulf(c01, c01))
                            cov_ok = arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OGT, det_blur, c0_f),
                                arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OGT, c00, c0_f),
                                    arith.cmpf(arith.CmpFPredicate.OGT, c11, c0_f),
                                ),
                            )

                            if_cov = scf.IfOp(cov_ok, res_tys, has_else=True)
                            with ir.InsertionPoint(if_cov.then_block):
                                inv_det = arith.divf(c1_f, det_blur)
                                con0 = arith.mulf(c11, inv_det)
                                con1 = arith.mulf(arith.negf(c01), inv_det)
                                con2 = arith.mulf(c00, inv_det)
                                if calc_comp:
                                    c_mc2 = arith.constant(
                                        f32, float(MIN_COMPENSATION * MIN_COMPENSATION)
                                    )
                                    comp_val = math_d.sqrt(
                                        _f32_max(c_mc2, arith.mulf(det_orig, inv_det))
                                    )
                                else:
                                    comp_val = c0_f

                                c_ext = arith.constant(f32, float(GAUSSIAN_EXTEND))
                                if has_opacities:
                                    eff_op = (
                                        arith.mulf(op_raw_z, comp_val) if calc_comp else op_raw_z
                                    )
                                    c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
                                    op_ok = arith.cmpf(arith.CmpFPredicate.OGE, eff_op, c_athr)
                                    if_op = scf.IfOp(op_ok, [i1, f32], has_else=True)
                                    with ir.InsertionPoint(if_op.then_block):
                                        lg_term = arith.mulf(
                                            arith.constant(f32, float(2.0 * _LN2)),
                                            math_d.log2(
                                                arith.mulf(
                                                    eff_op,
                                                    arith.constant(
                                                        f32, float(1.0 / ALPHA_THRESHOLD)
                                                    ),
                                                )
                                            ),
                                        )
                                        ext_v = _f32_min(
                                            c_ext, math_d.sqrt(_f32_max(c0_f, lg_term))
                                        )
                                        scf.yield_([c1_i1, ext_v])
                                    with ir.InsertionPoint(if_op.else_block):
                                        scf.yield_([c0_i1, c_ext])
                                    val_op, extend = if_op.results[0], if_op.results[1]
                                else:
                                    val_op, extend = c1_i1, c_ext

                                if_rad = scf.IfOp(val_op, res_tys, has_else=True)
                                with ir.InsertionPoint(if_rad.then_block):
                                    b_half = arith.mulf(
                                        arith.constant(f32, 0.5), arith.addf(c00, c11)
                                    )
                                    disc = _f32_max(
                                        arith.constant(f32, 0.01),
                                        arith.subf(arith.mulf(b_half, b_half), det_blur),
                                    )
                                    lam1 = arith.addf(b_half, math_d.sqrt(disc))
                                    r1 = arith.mulf(extend, math_d.sqrt(_f32_max(c0_f, lam1)))
                                    rxf = math_d.ceil(
                                        _f32_min(
                                            arith.mulf(extend, math_d.sqrt(_f32_max(c0_f, c00))),
                                            r1,
                                        )
                                    )
                                    ryf = math_d.ceil(
                                        _f32_min(
                                            arith.mulf(extend, math_d.sqrt(_f32_max(c0_f, c11))),
                                            r1,
                                        )
                                    )
                                    r_ok = arith.cmpf(
                                        arith.CmpFPredicate.OGT,
                                        _f32_max(rxf, ryf),
                                        arith.constant(f32, float(radius_clip)),
                                    )
                                    if cam_mode != _CAM_LIDAR:
                                        in_scr = arith.andi(
                                            arith.andi(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT,
                                                    arith.addf(mx2, rxf),
                                                    c0_f,
                                                ),
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OLT,
                                                    arith.subf(mx2, rxf),
                                                    wf,
                                                ),
                                            ),
                                            arith.andi(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT,
                                                    arith.addf(my2, ryf),
                                                    c0_f,
                                                ),
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OLT,
                                                    arith.subf(my2, ryf),
                                                    hf,
                                                ),
                                            ),
                                        )
                                        r_ok = arith.andi(r_ok, in_scr)
                                    rx = arith.select(r_ok, arith.fptosi(i32, rxf), c0_i32)
                                    ry = arith.select(r_ok, arith.fptosi(i32, ryf), c0_i32)
                                    scf.yield_([r_ok, rx, ry, mx2, my2, con0, con1, con2, comp_val])
                                with ir.InsertionPoint(if_rad.else_block):
                                    scf.yield_(
                                        [c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f]
                                    )
                                scf.yield_(list(if_rad.results))
                            with ir.InsertionPoint(if_cov.else_block):
                                scf.yield_(
                                    [c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f]
                                )
                            scf.yield_(list(if_cov.results))
                        with ir.InsertionPoint(if_ut.else_block):
                            scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])
                        scf.yield_(list(if_ut.results))
                    with ir.InsertionPoint(if_g.else_block):
                        scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])
                    scf.yield_(list(if_g.results))
                with ir.InsertionPoint(if_z.else_block):
                    scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])

                rv = list(if_z.results)
                v_ok = rv[0]
                i2_i64 = arith.shli(arith.extsi(i64, idx_i32), arith.constant(i64, 1))
                idx3 = arith.muli(idx_i, c3_idx)
                _ptx_st_global_v2_i32(
                    arith.select(v_ok, rv[1], c0_i32),
                    arith.select(v_ok, rv[2], c0_i32),
                    rad_o,
                    i2_i64,
                )
                _ptx_st_global_v2_f32(
                    arith.select(v_ok, rv[3], c0_f),
                    arith.select(v_ok, rv[4], c0_f),
                    m2d_o,
                    i2_i64,
                )
                memref_d.store(arith.select(v_ok, depth_out, c0_f), dep_o, [idx_i])
                memref_d.store(arith.select(v_ok, rv[5], c0_f), con_o, [idx3])
                memref_d.store(arith.select(v_ok, rv[6], c0_f), con_o, [arith.addi(idx3, c1_idx)])
                memref_d.store(arith.select(v_ok, rv[7], c0_f), con_o, [arith.addi(idx3, c2_idx)])
                if calc_comp:
                    memref_d.store(arith.select(v_ok, rv[8], c0_f), cmp_o, [idx_i])
                scf.yield_([])

        _run_ut(
            m_ref,
            q_ref,
            s_ref,
            op_ref,
            p0_ref,
            p1_ref,
            pm_ref,
            cp_ref,
            ep_ref,
            ec_ref,
            a2c_ref,
            o_rad,
            o_m2d,
            o_dep,
            o_con,
            o_cmp,
            g0_arg,
            g1_arg,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_total if calc_comp else 1,), jnp.float32),
        ),
        grid=grid,
        num_threads=2,
        uninit_outputs=True,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(
        means_1d,
        quats_1d,
        scales_1d,
        opacities_1d,
        pose0_1d,
        pose1_1d,
        pose_mid_1d,
        cam_params_1d,
        extra_params_1d,
        ext_coeffs_1d,
        lidar_a2c_1d,
    )


def _pad_last(arr: Array | None, target_len: int, bc_shape: tuple[int, ...]) -> Array:
    if arr is None:
        return jnp.zeros((*bc_shape, target_len), dtype=jnp.float32)
    a = jnp.asarray(arr, dtype=jnp.float32)
    c = jnp.broadcast_to(a, (*bc_shape, a.shape[-1]))
    if c.shape[-1] < target_len:
        pad_w = [(0, 0)] * (c.ndim - 1) + [(0, target_len - c.shape[-1])]
        c = jnp.pad(c, pad_w)
    return c[..., :target_len]


def fully_fused_projection_ut_pallas(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array | None,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    *,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    calc_compensations: bool = False,
    camera_model: CameraModel = "pinhole",
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    viewmats_rs: Array | None = None,
    ut_alpha: float = 0.1,
    ut_beta: float = 2.0,
    ut_kappa: float = 0.0,
    margin_factor: float = 0.1,
    require_all_valid: bool = True,
    global_z_order: bool = True,
) -> tuple[Array, Array, Array, Array, Array | None]:
    """General non-differentiable Pallas Mosaic GPU UT projection for all camera models and LiDAR."""
    means = jnp.asarray(means)
    quats = jnp.asarray(quats)
    scales = jnp.asarray(scales)
    viewmats = jnp.asarray(viewmats)
    Ks = jnp.asarray(Ks)

    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    out_prefix = (*batch_shape, C, N)
    n_total = B * C * N
    if n_total == 0:
        return (
            jnp.zeros((*out_prefix, 2), dtype=jnp.int32),
            jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32) if calc_compensations else None,
        )

    D = 3.0
    lam = ut_alpha * ut_alpha * (D + ut_kappa) - D
    denom = D + lam
    w0_m = float(lam / denom)
    w0_c = float(lam / denom + (1.0 - ut_alpha * ut_alpha + ut_beta))
    wi = float(1.0 / (2.0 * denom))
    sqrt_d_lam = float(math.sqrt(denom))

    rs_enum = RollingShutterType(rolling_shutter)
    has_rs = rs_enum != RollingShutterType.GLOBAL and viewmats_rs is not None
    rs_mode = int(rs_enum)

    bc_shape = (*batch_shape, C)
    vm0 = jnp.broadcast_to(jnp.asarray(viewmats, dtype=jnp.float32), (*bc_shape, 4, 4))
    p0 = viewmat_to_pose7(vm0)
    if has_rs:
        vm1 = jnp.broadcast_to(jnp.asarray(viewmats_rs, dtype=jnp.float32), (*bc_shape, 4, 4))
        p1 = viewmat_to_pose7(vm1)
        p_mid = interpolate_pose7(p0, p1, jnp.full(bc_shape, 0.5, dtype=jnp.float32))
    else:
        p1 = jnp.zeros((1,), dtype=jnp.float32)
        p_mid = p0

    Ks_b = jnp.broadcast_to(jnp.asarray(Ks, dtype=jnp.float32), (*bc_shape, 3, 3))
    fx = Ks_b[..., 0, 0]
    fy = Ks_b[..., 1, 1]
    cx = Ks_b[..., 0, 2]
    cy = Ks_b[..., 1, 2]

    extra_arr = jnp.zeros((16,), dtype=jnp.float32)
    lidar_a2c = jnp.zeros((1,), dtype=jnp.int32)
    ftheta_ref_poly = 0
    lidar_h_ccw = True
    lidar_v_ccw = True
    lidar_h_map = 1
    lidar_w_map = 1

    if camera_model == "pinhole":
        if radial_coeffs is None and tangential_coeffs is None and thin_prism_coeffs is None:
            cam_mode = _CAM_PINHOLE
            cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
            cam_params = (
                cam_params.at[..., 0]
                .set(fx)
                .at[..., 1]
                .set(fy)
                .at[..., 2]
                .set(cx)
                .at[..., 3]
                .set(cy)
            )
        else:
            cam_mode = _CAM_OPENCV_PINHOLE
            rad6 = _pad_last(radial_coeffs, 6, bc_shape)
            tan2 = _pad_last(tangential_coeffs, 2, bc_shape)
            tp4 = _pad_last(thin_prism_coeffs, 4, bc_shape)
            cam_params = jnp.concatenate(
                [fx[..., None], fy[..., None], cx[..., None], cy[..., None], rad6, tan2, tp4],
                axis=-1,
            )
    elif camera_model == "ortho":
        cam_mode = _CAM_ORTHO
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        cam_params = (
            cam_params.at[..., 0].set(fx).at[..., 1].set(fy).at[..., 2].set(cx).at[..., 3].set(cy)
        )
    elif camera_model == "fisheye":
        cam_mode = _CAM_FISHEYE
        rad4 = _pad_last(radial_coeffs, 4, bc_shape)
        max_ang = OpenCVFisheyeCameraModel._compute_max_angle(Ks_b, rad4, width, height)
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        cam_params = (
            cam_params.at[..., 0]
            .set(fx)
            .at[..., 1]
            .set(fy)
            .at[..., 2]
            .set(cx)
            .at[..., 3]
            .set(cy)
            .at[..., 4:8]
            .set(rad4)
            .at[..., 8]
            .set(max_ang)
        )
    elif camera_model == "ftheta":
        if ftheta_coeffs is None:
            raise ValueError("camera_model='ftheta' requires ftheta_coeffs")
        cam_mode = _CAM_FTHETA
        ftheta_ref_poly = (
            1 if ftheta_coeffs.reference_poly == FThetaPolynomialType.ANGLE_TO_PIXELDIST else 0
        )
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        cam_params = cam_params.at[..., 2].set(cx + 0.5).at[..., 3].set(cy + 0.5)
        extra_arr = jnp.asarray(
            list(ftheta_coeffs.pixeldist_to_angle_poly)
            + list(ftheta_coeffs.angle_to_pixeldist_poly)
            + [float(ftheta_coeffs.max_angle)]
            + [float(v) for v in ftheta_coeffs.linear_cde],
            dtype=jnp.float32,
        )
    elif camera_model == "lidar":
        if lidar_coeffs is None:
            raise ValueError("camera_model='lidar' requires lidar_coeffs")
        cam_mode = _CAM_LIDAR
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        lidar_h_ccw = lidar_coeffs.fov_horiz_rad.direction == SpinningDirection.COUNTER_CLOCKWISE
        lidar_v_ccw = lidar_coeffs.fov_vert_rad.direction == SpinningDirection.COUNTER_CLOCKWISE
        extra_arr = (
            jnp.zeros((16,), dtype=jnp.float32)
            .at[:5]
            .set(
                jnp.array(
                    [
                        float(lidar_coeffs.fov_horiz_rad.start),
                        float(lidar_coeffs.fov_horiz_rad.span),
                        float(lidar_coeffs.fov_vert_rad.start),
                        float(lidar_coeffs.fov_vert_rad.span),
                        float(lidar_coeffs.n_columns),
                    ],
                    dtype=jnp.float32,
                )
            )
        )
        if has_rs:
            a2c = jnp.asarray(lidar_coeffs.angles_to_columns_map, dtype=jnp.int32)
            lidar_h_map, lidar_w_map = int(a2c.shape[0]), int(a2c.shape[1])
            lidar_a2c = a2c.reshape(-1)
    else:
        raise ValueError(f"Unsupported camera_model: {camera_model!r}")

    has_ext_dist = external_distortion_coeffs is not None and camera_model != "lidar"
    ext_h_order = 0
    ext_v_order = 0
    ext_coeffs = jnp.zeros((1,), dtype=jnp.float32)
    if has_ext_dist:
        if not isinstance(external_distortion_coeffs, BivariateWindshieldModelParameters):
            raise TypeError(
                f"Unsupported external distortion type: {type(external_distortion_coeffs).__name__}"
            )
        if (
            external_distortion_coeffs.reference_poly
            == ExternalDistortionReferencePolynomial.BACKWARD
        ):
            hp = external_distortion_coeffs.horizontal_poly_inverse
            vp = external_distortion_coeffs.vertical_poly_inverse
        else:
            hp = external_distortion_coeffs.horizontal_poly
            vp = external_distortion_coeffs.vertical_poly
        ext_h_order = ref_compute_order(int(hp.shape[-1]))
        ext_v_order = ref_compute_order(int(vp.shape[-1]))
        hp_pad = jnp.pad(hp.astype(jnp.float32), (0, 21 - int(hp.shape[-1])))
        vp_pad = jnp.pad(vp.astype(jnp.float32), (0, 21 - int(vp.shape[-1])))
        ext_coeffs = jnp.concatenate([hp_pad, vp_pad], axis=0)

    has_op = opacities is not None
    op_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_op
        else jax.lax.stop_gradient(
            jnp.broadcast_to(jnp.asarray(opacities, dtype=jnp.float32), (*batch_shape, N)).reshape(
                -1
            )
        )
    )

    radii, m2d, depths, conics, comp = _proj_ut_general_pallas(
        jax.lax.stop_gradient(
            jnp.broadcast_to(means.astype(jnp.float32), (*batch_shape, N, 3)).reshape(-1)
        ),
        jax.lax.stop_gradient(
            jnp.broadcast_to(quats.astype(jnp.float32), (*batch_shape, N, 4)).reshape(-1)
        ),
        jax.lax.stop_gradient(
            jnp.broadcast_to(scales.astype(jnp.float32), (*batch_shape, N, 3)).reshape(-1)
        ),
        op_arg,
        jax.lax.stop_gradient(p0.reshape(-1)),
        jax.lax.stop_gradient(p1.reshape(-1)),
        jax.lax.stop_gradient(p_mid.reshape(-1)),
        jax.lax.stop_gradient(cam_params.reshape(-1)),
        jax.lax.stop_gradient(extra_arr),
        jax.lax.stop_gradient(ext_coeffs),
        lidar_a2c,
        B=B,
        C=C,
        N=N,
        width=int(width),
        height=int(height),
        eps2d=float(eps2d),
        near_plane=float(near_plane),
        far_plane=float(far_plane),
        radius_clip=float(radius_clip),
        w0_m=w0_m,
        w0_c=w0_c,
        wi=wi,
        sqrt_d_lam=sqrt_d_lam,
        margin_factor=float(margin_factor),
        cam_mode=cam_mode,
        rs_mode=rs_mode,
        has_rs=has_rs,
        has_ext_dist=has_ext_dist,
        ext_h_order=ext_h_order,
        ext_v_order=ext_v_order,
        ftheta_ref_poly=ftheta_ref_poly,
        lidar_h_ccw=lidar_h_ccw,
        lidar_v_ccw=lidar_v_ccw,
        lidar_h_map=lidar_h_map,
        lidar_w_map=lidar_w_map,
        require_all_valid=bool(require_all_valid),
        has_opacities=has_op,
        calc_comp=bool(calc_compensations),
        global_z_order=bool(global_z_order),
    )
    return (
        radii.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        depths.reshape(*out_prefix),
        conics.reshape(*out_prefix, 3),
        comp.reshape(*out_prefix) if calc_compensations else None,
    )


__all__ = ["fully_fused_projection_ut_pallas"]
