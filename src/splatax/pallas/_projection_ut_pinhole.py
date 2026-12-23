# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU pinhole fast-path UT projection kernel."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import (
    cdiv,
    mosaic_gpu as plgpu,
)
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    math as math_d,
    memref as memref_d,
    scf,
)

from .._constants import (
    ALPHA_THRESHOLD,
    GAUSSIAN_EXTEND,
    MIN_COMPENSATION,
)
from ._mgpu import (
    _REF_RO,
    _REF_WO,
    _extract_splat,
    _ptx_ld_global_v4_f32,
    _ptx_st_global_v2_f32,
    _ptx_st_global_v2_i32,
    mgpu_call,
    mgpu_program_id,
)
from ._mlir_math import _mlir_quat_to_rot_unit as _mlir_quat_to_rot
from ._projection_ut_math import _LN2


def fully_fused_projection_ut_pinhole_pallas(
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
    ut_alpha: float = 0.1,
    ut_beta: float = 2.0,
    ut_kappa: float = 0.0,
    margin_factor: float = 0.1,
    require_all_valid: bool = True,
    global_z_order: bool = True,
) -> tuple[Array, Array, Array, Array, Array | None]:
    """Non-differentiable Pallas Mosaic GPU pinhole Unscented Transform projection."""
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
    has_opa = opacities is not None
    op_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_opa
        else jax.lax.stop_gradient(
            jnp.broadcast_to(opacities, (*batch_shape, N)).astype(jnp.float32).reshape(-1)
        )
    )
    block = 128

    def kernel(m_ref, q_ref, s_ref, op_ref, vm_ref, k_ref, o_rad, o_m2d, o_dep, o_con, o_cmp):
        bc_arg = mgpu_program_id(0)
        nb_arg = mgpu_program_id(1)

        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RO,
                _REF_RO,
                _REF_RO,
                _REF_RO,
                _REF_RO,
                _REF_WO,
                _REF_WO,
                _REF_WO,
                _REF_WO,
                _REF_WO,
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_ut_pinhole(
            ctx,
            m_ir,
            q_ir,
            s_ir,
            op_ir,
            vm_ir,
            k_ir,
            rad_o,
            m2d_o,
            dep_o,
            con_o,
            cmp_o,
            bc_fa,
            nb_fa,
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bc = _extract_splat(bc_fa)
            nb = _extract_splat(nb_fa)
            n_i32 = arith.addi(arith.muli(nb, arith.constant(i32, block)), tid_i32)
            in_b = arith.cmpi(arith.CmpIPredicate.slt, n_i32, arith.constant(i32, N))

            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)
            c0_f = arith.constant(f32, 0.0)
            c1_f = arith.constant(f32, 1.0)
            c2_f = arith.constant(f32, 2.0)
            cm2_f = arith.constant(f32, -2.0)

            # CTA-uniform camera matrix & intrinsics hoisted outside per-thread branch.
            vb = arith.muli(arith.index_cast(idx_ty, bc), arith.constant(idx_ty, 16))
            R00 = memref_d.load(vm_ir, [vb])
            R01 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 1))])
            R02 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 2))])
            t0 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 3))])
            R10 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 4))])
            R11 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 5))])
            R12 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 6))])
            t1 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 7))])
            R20 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 8))])
            R21 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 9))])
            R22 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 10))])
            t2 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 11))])
            kb = arith.muli(arith.index_cast(idx_ty, bc), arith.constant(idx_ty, 9))
            fx = memref_d.load(k_ir, [kb])
            fy = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 4))])
            cx = memref_d.load(k_ir, [arith.addi(kb, c2_idx)])
            cy = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 5))])

            x_lo = arith.constant(f32, float(-margin_factor * width))
            x_hi = arith.constant(f32, float((1.0 + margin_factor) * width))
            y_lo = arith.constant(f32, float(-margin_factor * height))
            y_hi = arith.constant(f32, float((1.0 + margin_factor) * height))
            wf = arith.constant(f32, float(width))
            hf = arith.constant(f32, float(height))
            c_near = arith.constant(f32, float(near_plane))
            c_far = arith.constant(f32, float(far_plane))
            c_eps = arith.constant(f32, 1.1920929e-7)
            c_qeps = arith.constant(f32, 1e-12)
            c_sqdl = arith.constant(f32, sqrt_d_lam)
            c_w0m = arith.constant(f32, w0_m)
            c_w0c = arith.constant(f32, w0_c)
            c_wi = arith.constant(f32, wi)
            c_eps2d = arith.constant(f32, float(eps2d))
            c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_ext = arith.constant(f32, float(GAUSSIAN_EXTEND))
            c_rclip = arith.constant(f32, float(radius_clip))

            def _fmax(a: ir.Value, b: ir.Value) -> ir.Value:
                return arith.select(arith.cmpf(arith.CmpFPredicate.OGT, a, b), a, b)

            def _fmin(a: ir.Value, b: ir.Value) -> ir.Value:
                return arith.select(arith.cmpf(arith.CmpFPredicate.OLT, a, b), a, b)

            b_idx = arith.divui(bc, arith.constant(i32, C)) if C > 1 else bc
            res_tys = [i1, i32, i32, f32, f32, f32, f32, f32, f32, f32]
            zeros_res = [c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f]

            if_in = scf.IfOp(in_b)
            with ir.InsertionPoint(if_in.then_block):
                idx_i32 = arith.addi(arith.muli(bc, arith.constant(i32, N)), n_i32)
                bn_i32 = arith.addi(arith.muli(b_idx, arith.constant(i32, N)), n_i32)
                idx_i = arith.index_cast(idx_ty, idx_i32)
                bn_i = arith.index_cast(idx_ty, bn_i32)
                bn3 = arith.muli(bn_i, c3_idx)
                mx = memref_d.load(m_ir, [bn3])
                my = memref_d.load(m_ir, [arith.addi(bn3, c1_idx)])
                mz = memref_d.load(m_ir, [arith.addi(bn3, c2_idx)])
                mc2 = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))
                in_z = arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OGE, mc2, c_near),
                    arith.cmpf(arith.CmpFPredicate.OLE, mc2, c_far),
                )

                if_z = scf.IfOp(in_z, res_tys, has_else=True)
                with ir.InsertionPoint(if_z.then_block):
                    mc0 = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                    mc1 = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))

                    def _proj_pt(px_c: ir.Value, py_c: ir.Value, pz_c: ir.Value):
                        pz_ok = arith.cmpf(arith.CmpFPredicate.OGT, pz_c, c0_f)
                        inv_z = arith.divf(c1_f, arith.select(pz_ok, pz_c, c1_f))
                        u_s = math_d.fma(arith.mulf(px_c, inv_z), fx, cx)
                        v_s = math_d.fma(arith.mulf(py_c, inv_z), fy, cy)
                        p_ok = arith.andi(
                            pz_ok,
                            arith.andi(
                                arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OGE, u_s, x_lo),
                                    arith.cmpf(arith.CmpFPredicate.OLT, u_s, x_hi),
                                ),
                                arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OGE, v_s, y_lo),
                                    arith.cmpf(arith.CmpFPredicate.OLT, v_s, y_hi),
                                ),
                            ),
                        )
                        return (
                            arith.select(pz_ok, u_s, c0_f),
                            arith.select(pz_ok, v_s, c0_f),
                            p_ok,
                        )

                    # Reject off-screen centers and sub-threshold opacities before loading quats/scales.
                    if require_all_valid:
                        u0, v0, ok0 = _proj_pt(mc0, mc1, mc2)
                        pre_ok = ok0
                    else:
                        u0 = v0 = c0_f
                        ok0 = arith.constant(i1, 1)
                        pre_ok = ok0

                    if has_opa and not calc_compensations:
                        if_op0 = scf.IfOp(pre_ok, [i1, f32], has_else=True)
                        with ir.InsertionPoint(if_op0.then_block):
                            op_v = memref_d.load(op_ir, [bn_i])
                            scf.yield_([arith.cmpf(arith.CmpFPredicate.OGE, op_v, c_athr), op_v])
                        with ir.InsertionPoint(if_op0.else_block):
                            scf.yield_([c0_i1, c0_f])
                        pre_ok, op_pre = if_op0.results[0], if_op0.results[1]
                    else:
                        op_pre = c1_f

                    if_pre = scf.IfOp(pre_ok, [i1, *([f32] * 9)], has_else=True)
                    with ir.InsertionPoint(if_pre.then_block):
                        op_l = (
                            memref_d.load(op_ir, [bn_i])
                            if (has_opa and calc_compensations)
                            else op_pre
                        )
                        bn4_i64 = arith.shli(arith.extsi(i64, bn_i32), arith.constant(i64, 2))
                        qw_l, qx_l, qy_l, qz_l = _ptx_ld_global_v4_f32(q_ir, bn4_i64)
                        q2_l = math_d.fma(
                            qw_l,
                            qw_l,
                            math_d.fma(qx_l, qx_l, math_d.fma(qy_l, qy_l, arith.mulf(qz_l, qz_l))),
                        )
                        sx_l = memref_d.load(s_ir, [bn3])
                        sy_l = memref_d.load(s_ir, [arith.addi(bn3, c1_idx)])
                        sz_l = memref_d.load(s_ir, [arith.addi(bn3, c2_idx)])
                        g_ok_l = arith.andi(
                            arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OGT, q2_l, c_eps),
                                arith.cmpf(arith.CmpFPredicate.OGT, sx_l, c_eps),
                            ),
                            arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OGT, sy_l, c_eps),
                                arith.cmpf(arith.CmpFPredicate.OGT, sz_l, c_eps),
                            ),
                        )
                        scf.yield_([g_ok_l, op_l, qw_l, qx_l, qy_l, qz_l, q2_l, sx_l, sy_l, sz_l])
                    with ir.InsertionPoint(if_pre.else_block):
                        scf.yield_([c0_i1, *([c0_f] * 9)])
                    g_ok, op_raw, qw, qx, qy, qz, q2, sx, sy, sz = list(if_pre.results)

                    if_g = scf.IfOp(g_ok, res_tys, has_else=True)
                    with ir.InsertionPoint(if_g.then_block):
                        # Use full-precision rsqrt: UT weights (w0_m=-99, wi=16.7) amplify ~100x.
                        q_inv = math_d.rsqrt(_fmax(q2, c_qeps))
                        w, x, y, z = (
                            arith.mulf(qw, q_inv),
                            arith.mulf(qx, q_inv),
                            arith.mulf(qy, q_inv),
                            arith.mulf(qz, q_inv),
                        )
                        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mlir_quat_to_rot(
                            w, x, y, z, c1_f, c2_f, cm2_f
                        )
                        s0 = arith.mulf(c_sqdl, sx)
                        s1 = arith.mulf(c_sqdl, sy)
                        s2 = arith.mulf(c_sqdl, sz)
                        if not require_all_valid:
                            u0, v0, ok0 = _proj_pt(mc0, mc1, mc2)

                        def _accum_moments():
                            c_dm_w = arith.constant(f32, float(w0_c + 6.0 * wi - 2.0))
                            sdu = sdv = sdu2 = sduv = sdv2 = c0_f
                            nv = arith.select(ok0, c1_i32, c0_i32)
                            cols = (
                                (r00, r10, r20, s0),
                                (r01, r11, r21, s1),
                                (r02, r12, r22, s2),
                            )
                            for c_r0, c_r1, c_r2, sc_k in cols:
                                dx = arith.mulf(
                                    math_d.fma(
                                        R00, c_r0, math_d.fma(R01, c_r1, arith.mulf(R02, c_r2))
                                    ),
                                    sc_k,
                                )
                                dy = arith.mulf(
                                    math_d.fma(
                                        R10, c_r0, math_d.fma(R11, c_r1, arith.mulf(R12, c_r2))
                                    ),
                                    sc_k,
                                )
                                dz = arith.mulf(
                                    math_d.fma(
                                        R20, c_r0, math_d.fma(R21, c_r1, arith.mulf(R22, c_r2))
                                    ),
                                    sc_k,
                                )
                                for sgn_add in (True, False):
                                    px_ = arith.addf(mc0, dx) if sgn_add else arith.subf(mc0, dx)
                                    py_ = arith.addf(mc1, dy) if sgn_add else arith.subf(mc1, dy)
                                    pz_ = arith.addf(mc2, dz) if sgn_add else arith.subf(mc2, dz)
                                    us, vs, oks = _proj_pt(px_, py_, pz_)
                                    nv = arith.addi(nv, arith.select(oks, c1_i32, c0_i32))
                                    du = arith.subf(us, u0)
                                    dv = arith.subf(vs, v0)
                                    sdu = arith.addf(sdu, du)
                                    sdv = arith.addf(sdv, dv)
                                    sdu2 = math_d.fma(du, du, sdu2)
                                    sduv = math_d.fma(du, dv, sduv)
                                    sdv2 = math_d.fma(dv, dv, sdv2)
                            dmu = arith.mulf(c_wi, sdu)
                            dmv = arith.mulf(c_wi, sdv)
                            mx2_ = arith.addf(u0, dmu)
                            my2_ = arith.addf(v0, dmv)
                            cov00_ = math_d.fma(
                                c_dm_w, arith.mulf(dmu, dmu), arith.mulf(c_wi, sdu2)
                            )
                            cov01_ = math_d.fma(
                                c_dm_w, arith.mulf(dmu, dmv), arith.mulf(c_wi, sduv)
                            )
                            cov11_ = math_d.fma(
                                c_dm_w, arith.mulf(dmv, dmv), arith.mulf(c_wi, sdv2)
                            )
                            return nv, mx2_, my2_, cov00_, cov01_, cov11_

                        def _finish_cov(
                            ut_ok: ir.Value,
                            mx2: ir.Value,
                            my2: ir.Value,
                            cov00: ir.Value,
                            cov01: ir.Value,
                            cov11: ir.Value,
                        ):
                            if_ut = scf.IfOp(ut_ok, res_tys, has_else=True)
                            with ir.InsertionPoint(if_ut.then_block):
                                c00 = arith.addf(cov00, c_eps2d)
                                c01 = cov01
                                c11 = arith.addf(cov11, c_eps2d)
                                det_blur = math_d.fma(c00, c11, arith.negf(arith.mulf(c01, c01)))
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
                                    if calc_compensations:
                                        det_orig = math_d.fma(
                                            cov00, cov11, arith.negf(arith.mulf(cov01, cov01))
                                        )
                                        c_mc2 = arith.constant(
                                            f32, float(MIN_COMPENSATION * MIN_COMPENSATION)
                                        )
                                        comp_val = math_d.sqrt(
                                            _fmax(c_mc2, arith.mulf(det_orig, inv_det))
                                        )
                                    else:
                                        comp_val = c1_f

                                    if has_opa:
                                        eff_op = (
                                            arith.mulf(op_raw, comp_val)
                                            if calc_compensations
                                            else op_raw
                                        )
                                        op_ok = (
                                            arith.cmpf(arith.CmpFPredicate.OGE, eff_op, c_athr)
                                            if calc_compensations
                                            else arith.constant(i1, 1)
                                        )
                                        safe_op = _fmax(eff_op, c_athr)
                                        lg_term = arith.mulf(
                                            arith.constant(f32, float(2.0 * _LN2)),
                                            math_d.log2(
                                                arith.mulf(
                                                    safe_op,
                                                    arith.constant(
                                                        f32, float(1.0 / ALPHA_THRESHOLD)
                                                    ),
                                                )
                                            ),
                                        )
                                        extend = _fmin(c_ext, math_d.sqrt(_fmax(c0_f, lg_term)))
                                    else:
                                        op_ok = arith.constant(i1, 1)
                                        extend = c_ext

                                    rxf = math_d.ceil(
                                        arith.mulf(extend, math_d.sqrt(_fmax(c0_f, c00)))
                                    )
                                    ryf = math_d.ceil(
                                        arith.mulf(extend, math_d.sqrt(_fmax(c0_f, c11)))
                                    )
                                    r_ok = arith.andi(
                                        op_ok,
                                        arith.andi(
                                            arith.cmpf(
                                                arith.CmpFPredicate.OGT, _fmax(rxf, ryf), c_rclip
                                            ),
                                            arith.andi(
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
                                            ),
                                        ),
                                    )
                                    depth_out = (
                                        mc2
                                        if global_z_order
                                        else math_d.sqrt(
                                            math_d.fma(
                                                mc0,
                                                mc0,
                                                math_d.fma(mc1, mc1, arith.mulf(mc2, mc2)),
                                            )
                                        )
                                    )
                                    scf.yield_(
                                        [
                                            r_ok,
                                            arith.fptosi(i32, rxf),
                                            arith.fptosi(i32, ryf),
                                            mx2,
                                            my2,
                                            depth_out,
                                            con0,
                                            con1,
                                            con2,
                                            comp_val,
                                        ]
                                    )
                                with ir.InsertionPoint(if_cov.else_block):
                                    scf.yield_(zeros_res)
                                scf.yield_(list(if_cov.results))
                            with ir.InsertionPoint(if_ut.else_block):
                                scf.yield_(zeros_res)
                            return list(if_ut.results)

                        if require_all_valid:
                            nv, mx2, my2, cov00, cov01, cov11 = _accum_moments()
                            ut_ok = arith.cmpi(arith.CmpIPredicate.eq, nv, arith.constant(i32, 7))
                            scf.yield_(_finish_cov(ut_ok, mx2, my2, cov00, cov01, cov11))
                        else:
                            # Exact two-pass when partial sigma points can be zero-masked.
                            d0x = arith.mulf(
                                math_d.fma(R00, r00, math_d.fma(R01, r10, arith.mulf(R02, r20))),
                                s0,
                            )
                            d0y = arith.mulf(
                                math_d.fma(R10, r00, math_d.fma(R11, r10, arith.mulf(R12, r20))),
                                s0,
                            )
                            d0z = arith.mulf(
                                math_d.fma(R20, r00, math_d.fma(R21, r10, arith.mulf(R22, r20))),
                                s0,
                            )
                            d1x = arith.mulf(
                                math_d.fma(R00, r01, math_d.fma(R01, r11, arith.mulf(R02, r21))),
                                s1,
                            )
                            d1y = arith.mulf(
                                math_d.fma(R10, r01, math_d.fma(R11, r11, arith.mulf(R12, r21))),
                                s1,
                            )
                            d1z = arith.mulf(
                                math_d.fma(R20, r01, math_d.fma(R21, r11, arith.mulf(R22, r21))),
                                s1,
                            )
                            d2x = arith.mulf(
                                math_d.fma(R00, r02, math_d.fma(R01, r12, arith.mulf(R02, r22))),
                                s2,
                            )
                            d2y = arith.mulf(
                                math_d.fma(R10, r02, math_d.fma(R11, r12, arith.mulf(R12, r22))),
                                s2,
                            )
                            d2z = arith.mulf(
                                math_d.fma(R20, r02, math_d.fma(R21, r12, arith.mulf(R22, r22))),
                                s2,
                            )
                            pu = [u0]
                            pv = [v0]
                            nv = arith.select(ok0, c1_i32, c0_i32)
                            for px_c, py_c, pz_c in (
                                (arith.addf(mc0, d0x), arith.addf(mc1, d0y), arith.addf(mc2, d0z)),
                                (arith.addf(mc0, d1x), arith.addf(mc1, d1y), arith.addf(mc2, d1z)),
                                (arith.addf(mc0, d2x), arith.addf(mc1, d2y), arith.addf(mc2, d2z)),
                                (arith.subf(mc0, d0x), arith.subf(mc1, d0y), arith.subf(mc2, d0z)),
                                (arith.subf(mc0, d1x), arith.subf(mc1, d1y), arith.subf(mc2, d1z)),
                                (arith.subf(mc0, d2x), arith.subf(mc1, d2y), arith.subf(mc2, d2z)),
                            ):
                                us, vs, oks = _proj_pt(px_c, py_c, pz_c)
                                pu.append(us)
                                pv.append(vs)
                                nv = arith.addi(nv, arith.select(oks, c1_i32, c0_i32))
                            su = arith.addf(
                                arith.addf(arith.addf(pu[1], pu[2]), arith.addf(pu[3], pu[4])),
                                arith.addf(pu[5], pu[6]),
                            )
                            sv = arith.addf(
                                arith.addf(arith.addf(pv[1], pv[2]), arith.addf(pv[3], pv[4])),
                                arith.addf(pv[5], pv[6]),
                            )
                            mx2 = math_d.fma(c_w0m, pu[0], arith.mulf(c_wi, su))
                            my2 = math_d.fma(c_w0m, pv[0], arith.mulf(c_wi, sv))
                            du0 = arith.subf(pu[0], mx2)
                            dv0 = arith.subf(pv[0], my2)
                            w0_du0 = arith.mulf(c_w0c, du0)
                            cov00 = arith.mulf(w0_du0, du0)
                            cov01 = arith.mulf(w0_du0, dv0)
                            cov11 = arith.mulf(arith.mulf(c_w0c, dv0), dv0)
                            for s_idx in range(1, 7):
                                dus = arith.subf(pu[s_idx], mx2)
                                dvs = arith.subf(pv[s_idx], my2)
                                wi_du = arith.mulf(c_wi, dus)
                                cov00 = math_d.fma(wi_du, dus, cov00)
                                cov01 = math_d.fma(wi_du, dvs, cov01)
                                cov11 = math_d.fma(arith.mulf(c_wi, dvs), dvs, cov11)
                            ut_ok = arith.cmpi(arith.CmpIPredicate.sgt, nv, c0_i32)
                            scf.yield_(_finish_cov(ut_ok, mx2, my2, cov00, cov01, cov11))
                    with ir.InsertionPoint(if_g.else_block):
                        scf.yield_(zeros_res)
                    scf.yield_(list(if_g.results))
                with ir.InsertionPoint(if_z.else_block):
                    scf.yield_(zeros_res)

                v_ok, rx_v, ry_v, mx_v, my_v, dep_v, c0_v, c1_v, c2_v, cmp_v = list(if_z.results)
                i2_i64 = arith.shli(arith.extsi(i64, idx_i32), arith.constant(i64, 1))
                idx3 = arith.muli(idx_i, c3_idx)
                _ptx_st_global_v2_i32(
                    arith.select(v_ok, rx_v, c0_i32),
                    arith.select(v_ok, ry_v, c0_i32),
                    rad_o,
                    i2_i64,
                )
                _ptx_st_global_v2_f32(
                    arith.select(v_ok, mx_v, c0_f),
                    arith.select(v_ok, my_v, c0_f),
                    m2d_o,
                    i2_i64,
                )
                memref_d.store(arith.select(v_ok, dep_v, c0_f), dep_o, [idx_i])
                memref_d.store(arith.select(v_ok, c0_v, c0_f), con_o, [idx3])
                memref_d.store(arith.select(v_ok, c1_v, c0_f), con_o, [arith.addi(idx3, c1_idx)])
                memref_d.store(arith.select(v_ok, c2_v, c0_f), con_o, [arith.addi(idx3, c2_idx)])
                if calc_compensations:
                    memref_d.store(arith.select(v_ok, cmp_v, c0_f), cmp_o, [idx_i])
                scf.yield_([])

        _run_ut_pinhole(
            m_ref,
            q_ref,
            s_ref,
            op_ref,
            vm_ref,
            k_ref,
            o_rad,
            o_m2d,
            o_dep,
            o_con,
            o_cmp,
            bc_arg,
            nb_arg,
        )

    rad, m2d, dep, con, cmp_ = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_total if calc_compensations else 1,), jnp.float32),
        ),
        grid=(B * C, cdiv(N, block)),
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(
        jax.lax.stop_gradient(means.astype(jnp.float32).reshape(-1)),
        jax.lax.stop_gradient(quats.astype(jnp.float32).reshape(-1)),
        jax.lax.stop_gradient(scales.astype(jnp.float32).reshape(-1)),
        op_arg,
        jax.lax.stop_gradient(viewmats.astype(jnp.float32).reshape(-1)),
        jax.lax.stop_gradient(Ks.astype(jnp.float32).reshape(-1)),
    )
    return (
        rad.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        dep.reshape(*out_prefix),
        con.reshape(*out_prefix, 3),
        cmp_.reshape(*out_prefix) if calc_compensations else None,
    )
