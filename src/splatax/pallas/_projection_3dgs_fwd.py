# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU 3DGS forward projection kernel."""

from __future__ import annotations

import contextlib
from typing import Any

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
    _mlir_sigmoid,
    _ptx_abs,
    _ptx_ld_global_v4_f32,
    _ptx_lg2_approx,
    _ptx_rcp_rn,
    _ptx_rsqrt_approx,
    _ptx_sqrt_approx,
    _ptx_vote_ballot_masked,
    mgpu_call,
    mgpu_program_id,
)
from ._projection_common import (
    _LN2,
    _mlir_rot_spec2_bound,
)


def _proj_3dgs_fwd_pallas(
    means_1d: Array,
    quats_1d: Array,
    scales_1d: Array,
    covars_1d: Array,
    vm_1d: Array,
    k_1d: Array,
    opa_1d: Array,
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
    use_covars: bool,
    calc_comp: bool,
    has_opa: bool,
    is_ortho: bool,
    visible_only: bool = False,
    fuse_activations: bool = False,
    packed_mode: int = 0,
    slots_1d: Array | None = None,
    nnz: int = 0,
    tile_count_spec: tuple[int, int, int, bool] | None = None,
):
    n_total = B * C * N
    block = 128
    slots_arg = jnp.zeros((1,), dtype=jnp.int32) if slots_1d is None else slots_1d
    has_tc = bool(packed_mode == 0 and has_opa and tile_count_spec is not None)
    # The tile-count (trainer) mode also writes one visibility word per 32 rows of each camera:
    # bit j of word w is ``radii[32 * w + j] > 0`` (both axes), so the backward zero fill,
    # projection pullback and Adam tail read 4 bytes per 32 rows instead of 8 bytes per row.
    n_vis_words = cdiv(N, 32)
    if has_tc:
        from .isect import _mlir_accutile_count_3dgs

    def kernel(*k_args):
        m_ref, q_ref, s_ref, cov_ref, vm_ref, k_ref, op_ref, sl_ref = k_args[:8]
        out_refs = k_args[8:]
        bc_arg = mgpu_program_id(0)
        nb_arg = mgpu_program_id(1)

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * 8),
                *((_REF_WO,) * len(out_refs)),
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_fwd(ctx, *ir_args):
            del ctx
            m_ir, q_ir, s_ir, cov_ir, vm_ir, k_ir, op_ir, sl_ir = ir_args[:8]
            o_irs = ir_args[8:-2]
            bc_fa, nb_fa = ir_args[-2], ir_args[-1]
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i8 = ir.IntegerType.get_signless(8)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bc = _extract_splat(bc_fa)
            nb = _extract_splat(nb_fa)
            n_i32 = arith.addi(arith.muli(nb, arith.constant(i32, block)), tid_i32)

            if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, n_i32, arith.constant(i32, N)))
            with contextlib.ExitStack() as in_stack:
                in_stack.enter_context(ir.InsertionPoint(if_in.then_block))
                in_stack.callback(scf.yield_, [])
                c0_i1 = arith.constant(i1, 0)
                c0_i32 = arith.constant(i32, 0)
                c1_idx = arith.constant(idx_ty, 1)
                c2_idx = arith.constant(idx_ty, 2)
                c3_idx = arith.constant(idx_ty, 3)
                c0_f = arith.constant(f32, 0.0)
                c1_f = arith.constant(f32, 1.0)
                c2_f = arith.constant(f32, 2.0)
                cm2_f = arith.constant(f32, -2.0)

                idx_i32 = arith.addi(arith.muli(bc, arith.constant(i32, N)), n_i32)
                idx_i = arith.index_cast(idx_ty, idx_i32)
                if packed_mode == 2:
                    c0_idx_l = arith.constant(idx_ty, 0)
                    has_prev = arith.cmpi(arith.CmpIPredicate.ugt, idx_i, c0_idx_l)
                    prev_idx = arith.select(has_prev, arith.subi(idx_i, c1_idx), c0_idx_l)
                    cur_slot = memref_d.load(sl_ir, [idx_i])
                    prev_slot = arith.select(has_prev, memref_d.load(sl_ir, [prev_idx]), c0_i32)
                    is_new = arith.cmpi(arith.CmpIPredicate.sgt, cur_slot, prev_slot)
                    if_p = scf.IfOp(is_new)
                    in_stack.enter_context(ir.InsertionPoint(if_p.then_block))
                    in_stack.callback(scf.yield_, [])
                else:
                    cur_slot = c0_i32

                b_idx = arith.divui(bc, arith.constant(i32, C))
                bn_i32 = arith.addi(arith.muli(b_idx, arith.constant(i32, N)), n_i32)
                bn_i = arith.index_cast(idx_ty, bn_i32)

                vb = arith.muli(arith.index_cast(idx_ty, bc), arith.constant(idx_ty, 16))
                R20 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 8))])
                R21 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 9))])
                R22 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 10))])
                t2 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 11))])

                bn3 = arith.muli(bn_i, c3_idx)
                mx = memref_d.load(m_ir, [bn3])
                my = memref_d.load(m_ir, [arith.addi(bn3, c1_idx)])
                mz = memref_d.load(m_ir, [arith.addi(bn3, c2_idx)])
                tz = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))

                in_z = arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OGE, tz, arith.constant(f32, float(near_plane))),
                    arith.cmpf(arith.CmpFPredicate.OLE, tz, arith.constant(f32, float(far_plane))),
                )
                if has_opa:
                    if_op = scf.IfOp(in_z, [i1, f32], has_else=True)
                    with ir.InsertionPoint(if_op.then_block):
                        op_v = memref_d.load(op_ir, [bn_i])
                        if fuse_activations:
                            op_v = _mlir_sigmoid(op_v)
                        if eps2d >= 0.0:
                            ok_op = arith.cmpf(
                                arith.CmpFPredicate.OGE,
                                op_v,
                                arith.constant(f32, float(ALPHA_THRESHOLD)),
                            )
                        else:
                            ok_op = arith.constant(i1, 1)
                        scf.yield_([ok_op, op_v])
                    with ir.InsertionPoint(if_op.else_block):
                        scf.yield_([c0_i1, c0_f])
                    valid0, raw_opac = if_op.results[0], if_op.results[1]
                else:
                    valid0, raw_opac = in_z, c1_f

                res_tys = [i1, i32, i32, f32, f32, f32, f32, f32, f32]
                if_v0 = scf.IfOp(valid0, res_tys, has_else=True)
                with ir.InsertionPoint(if_v0.then_block):
                    R00 = memref_d.load(vm_ir, [vb])
                    R01 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 1))])
                    R02 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 2))])
                    t0 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 3))])
                    R10 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 4))])
                    R11 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 5))])
                    R12 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 6))])
                    t1 = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 7))])
                    tx = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                    ty = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))

                    kb = arith.muli(arith.index_cast(idx_ty, bc), arith.constant(idx_ty, 9))
                    fx = memref_d.load(k_ir, [kb])
                    fy = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 4))])
                    cx = memref_d.load(k_ir, [arith.addi(kb, c2_idx)])
                    cy = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 5))])
                    c_w_f = arith.constant(f32, float(width))
                    c_h_f = arith.constant(f32, float(height))

                    if is_ortho:
                        u2d = math_d.fma(fx, tx, cx)
                        v2d = math_d.fma(fy, ty, cy)
                        j00, j02, j11, j12 = fx, c0_f, fy, c0_f
                    else:
                        safe_tz = arith.select(
                            arith.cmpf(
                                arith.CmpFPredicate.OGT, _ptx_abs(tz), arith.constant(f32, 1e-8)
                            ),
                            tz,
                            c1_f,
                        )
                        rz = _ptx_rcp_rn(safe_tz)
                        rz2 = arith.mulf(rz, rz)
                        inv_fx = _ptx_rcp_rn(fx)
                        inv_fy = _ptx_rcp_rn(fy)
                        tan_fovx = arith.mulf(arith.constant(f32, 0.5 * width), inv_fx)
                        tan_fovy = arith.mulf(arith.constant(f32, 0.5 * height), inv_fy)
                        c03_f = arith.constant(f32, 0.3)
                        lim_xp = math_d.fma(
                            c03_f, tan_fovx, arith.mulf(arith.subf(c_w_f, cx), inv_fx)
                        )
                        lim_xn = math_d.fma(c03_f, tan_fovx, arith.mulf(cx, inv_fx))
                        lim_yp = math_d.fma(
                            c03_f, tan_fovy, arith.mulf(arith.subf(c_h_f, cy), inv_fy)
                        )
                        lim_yn = math_d.fma(c03_f, tan_fovy, arith.mulf(cy, inv_fy))
                        rx_r = arith.mulf(tx, rz)
                        ry_r = arith.mulf(ty, rz)
                        neg_lxn = arith.negf(lim_xn)
                        neg_lyn = arith.negf(lim_yn)
                        cl_x = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, rx_r, neg_lxn), rx_r, neg_lxn
                        )
                        cl_x = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, cl_x, lim_xp), cl_x, lim_xp
                        )
                        cl_y = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, ry_r, neg_lyn), ry_r, neg_lyn
                        )
                        cl_y = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, cl_y, lim_yp), cl_y, lim_yp
                        )
                        tx_c = arith.mulf(tz, cl_x)
                        ty_c = arith.mulf(tz, cl_y)
                        u2d = math_d.fma(fx, rx_r, cx)
                        v2d = math_d.fma(fy, ry_r, cy)
                        j00 = arith.mulf(fx, rz)
                        j02 = arith.negf(arith.mulf(arith.mulf(fx, tx_c), rz2))
                        j11 = arith.mulf(fy, rz)
                        j12 = arith.negf(arith.mulf(arith.mulf(fy, ty_c), rz2))

                    c_eps2d = arith.constant(f32, float(eps2d))
                    c_ext = arith.constant(f32, float(GAUSSIAN_EXTEND))
                    c_rclip = arith.constant(f32, float(radius_clip))
                    # Conservative isotropic bounding-sphere frustum check before loading quats
                    # and evaluating R_cam @ Q diag(s^2) Q^T @ R_cam^T.
                    if not use_covars:
                        sx = memref_d.load(s_ir, [bn3])
                        sy = memref_d.load(s_ir, [arith.addi(bn3, c1_idx)])
                        sz = memref_d.load(s_ir, [arith.addi(bn3, c2_idx)])
                        if fuse_activations:
                            sx, sy, sz = math_d.exp(sx), math_d.exp(sy), math_d.exp(sz)
                        asx, asy, asz = _ptx_abs(sx), _ptx_abs(sy), _ptx_abs(sz)
                        s_max = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, asx, asy), asx, asy
                        )
                        s_max = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, s_max, asz), s_max, asz
                        )
                        spec2 = _mlir_rot_spec2_bound(
                            R00, R01, R02, R10, R11, R12, R20, R21, R22, c1_f
                        )
                        sig2 = arith.mulf(arith.mulf(s_max, s_max), spec2)
                        c_eps_pos = arith.constant(f32, float(max(eps2d, 0.0)))
                        c00_ub = math_d.fma(
                            sig2, math_d.fma(j00, j00, arith.mulf(j02, j02)), c_eps_pos
                        )
                        c11_ub = math_d.fma(
                            sig2, math_d.fma(j11, j11, arith.mulf(j12, j12)), c_eps_pos
                        )
                        if has_opa and eps2d >= 0.0:
                            c_athr_p = arith.constant(f32, float(ALPHA_THRESHOLD))
                            safe_raw = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, raw_opac, c_athr_p),
                                raw_opac,
                                c_athr_p,
                            )
                            lg_raw = math_d.fma(
                                arith.constant(f32, float(2.0 * _LN2)),
                                _ptx_lg2_approx(
                                    arith.mulf(
                                        safe_raw,
                                        arith.constant(f32, float(1.0 / ALPHA_THRESHOLD)),
                                    )
                                ),
                                arith.constant(f32, 1.0e-3),
                            )
                            ext_raw = _ptx_sqrt_approx(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, lg_raw, c0_f), lg_raw, c0_f
                                )
                            )
                            ext_base = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OLT, ext_raw, c_ext), ext_raw, c_ext
                            )
                            c_ext_hi = arith.mulf(ext_base, arith.constant(f32, 1.005))
                        else:
                            c_ext_hi = arith.constant(f32, float(GAUSSIAN_EXTEND * 1.005))
                        rx_ub = math_d.fma(c_ext_hi, _ptx_sqrt_approx(c00_ub), c1_f)
                        ry_ub = math_d.fma(c_ext_hi, _ptx_sqrt_approx(c11_ub), c1_f)
                        in_frustum = arith.andi(
                            arith.ori(
                                arith.cmpf(arith.CmpFPredicate.OGT, rx_ub, c_rclip),
                                arith.cmpf(arith.CmpFPredicate.OGT, ry_ub, c_rclip),
                            ),
                            arith.andi(
                                arith.andi(
                                    arith.cmpf(
                                        arith.CmpFPredicate.OGT, arith.addf(u2d, rx_ub), c0_f
                                    ),
                                    arith.cmpf(
                                        arith.CmpFPredicate.OLT, arith.subf(u2d, rx_ub), c_w_f
                                    ),
                                ),
                                arith.andi(
                                    arith.cmpf(
                                        arith.CmpFPredicate.OGT, arith.addf(v2d, ry_ub), c0_f
                                    ),
                                    arith.cmpf(
                                        arith.CmpFPredicate.OLT, arith.subf(v2d, ry_ub), c_h_f
                                    ),
                                ),
                            ),
                        )
                    else:
                        sx = sy = sz = c0_f
                        in_frustum = arith.constant(i1, 1)

                    if_fr = scf.IfOp(in_frustum, res_tys, has_else=True)
                    with ir.InsertionPoint(if_fr.then_block):
                        # Collapse K_mat = J @ R_cam (2x3) first to halve covariance projection FLOPs.
                        k00 = math_d.fma(j00, R00, arith.mulf(j02, R20))
                        k01 = math_d.fma(j00, R01, arith.mulf(j02, R21))
                        k02 = math_d.fma(j00, R02, arith.mulf(j02, R22))
                        k10 = math_d.fma(j11, R10, arith.mulf(j12, R20))
                        k11 = math_d.fma(j11, R11, arith.mulf(j12, R21))
                        k12 = math_d.fma(j11, R12, arith.mulf(j12, R22))
                        if use_covars:
                            bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                            s00 = memref_d.load(cov_ir, [bn6])
                            s01 = memref_d.load(cov_ir, [arith.addi(bn6, c1_idx)])
                            s02 = memref_d.load(cov_ir, [arith.addi(bn6, c2_idx)])
                            s11 = memref_d.load(cov_ir, [arith.addi(bn6, c3_idx)])
                            s12 = memref_d.load(
                                cov_ir, [arith.addi(bn6, arith.constant(idx_ty, 4))]
                            )
                            s22 = memref_d.load(
                                cov_ir, [arith.addi(bn6, arith.constant(idx_ty, 5))]
                            )
                            b00 = math_d.fma(k00, s00, math_d.fma(k01, s01, arith.mulf(k02, s02)))
                            b01 = math_d.fma(k00, s01, math_d.fma(k01, s11, arith.mulf(k02, s12)))
                            b02 = math_d.fma(k00, s02, math_d.fma(k01, s12, arith.mulf(k02, s22)))
                            b10 = math_d.fma(k10, s00, math_d.fma(k11, s01, arith.mulf(k12, s02)))
                            b11 = math_d.fma(k10, s01, math_d.fma(k11, s11, arith.mulf(k12, s12)))
                            b12 = math_d.fma(k10, s02, math_d.fma(k11, s12, arith.mulf(k12, s22)))
                            v00 = math_d.fma(b00, k00, math_d.fma(b01, k01, arith.mulf(b02, k02)))
                            v01 = math_d.fma(b00, k10, math_d.fma(b01, k11, arith.mulf(b02, k12)))
                            v11 = math_d.fma(b10, k10, math_d.fma(b11, k11, arith.mulf(b12, k12)))
                        else:
                            bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                            qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, bn4_i64)
                            q_n2 = math_d.fma(
                                qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz)))
                            )
                            c_qeps = arith.constant(f32, 1e-12)
                            q_inv = _ptx_rsqrt_approx(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, q_n2, c_qeps), q_n2, c_qeps
                                )
                            )
                            w, x, y, z = (
                                arith.mulf(qw, q_inv),
                                arith.mulf(qx, q_inv),
                                arith.mulf(qy, q_inv),
                                arith.mulf(qz, q_inv),
                            )
                            xx, yy, zz = arith.mulf(x, x), arith.mulf(y, y), arith.mulf(z, z)
                            xy, xz, yz = arith.mulf(x, y), arith.mulf(x, z), arith.mulf(y, z)
                            wx, wy, wz = arith.mulf(w, x), arith.mulf(w, y), arith.mulf(w, z)
                            r00 = math_d.fma(cm2_f, arith.addf(yy, zz), c1_f)
                            r01 = arith.mulf(c2_f, arith.subf(xy, wz))
                            r02 = arith.mulf(c2_f, arith.addf(xz, wy))
                            r10 = arith.mulf(c2_f, arith.addf(xy, wz))
                            r11 = math_d.fma(cm2_f, arith.addf(xx, zz), c1_f)
                            r12 = arith.mulf(c2_f, arith.subf(yz, wx))
                            r20 = arith.mulf(c2_f, arith.subf(xz, wy))
                            r21 = arith.mulf(c2_f, arith.addf(yz, wx))
                            r22 = math_d.fma(cm2_f, arith.addf(xx, yy), c1_f)
                            t00 = arith.mulf(
                                math_d.fma(k00, r00, math_d.fma(k01, r10, arith.mulf(k02, r20))),
                                sx,
                            )
                            t01 = arith.mulf(
                                math_d.fma(k00, r01, math_d.fma(k01, r11, arith.mulf(k02, r21))),
                                sy,
                            )
                            t02 = arith.mulf(
                                math_d.fma(k00, r02, math_d.fma(k01, r12, arith.mulf(k02, r22))),
                                sz,
                            )
                            t10 = arith.mulf(
                                math_d.fma(k10, r00, math_d.fma(k11, r10, arith.mulf(k12, r20))),
                                sx,
                            )
                            t11 = arith.mulf(
                                math_d.fma(k10, r01, math_d.fma(k11, r11, arith.mulf(k12, r21))),
                                sy,
                            )
                            t12 = arith.mulf(
                                math_d.fma(k10, r02, math_d.fma(k11, r12, arith.mulf(k12, r22))),
                                sz,
                            )
                            v00 = math_d.fma(t00, t00, math_d.fma(t01, t01, arith.mulf(t02, t02)))
                            v01 = math_d.fma(t00, t10, math_d.fma(t01, t11, arith.mulf(t02, t12)))
                            v11 = math_d.fma(t10, t10, math_d.fma(t11, t11, arith.mulf(t12, t12)))

                        det_orig = math_d.fma(v00, v11, arith.negf(arith.mulf(v01, v01)))
                        c00 = arith.addf(v00, c_eps2d)
                        c01 = v01
                        c11 = arith.addf(v11, c_eps2d)
                        det_blur = math_d.fma(c00, c11, arith.negf(arith.mulf(c01, c01)))
                        val = arith.cmpf(arith.CmpFPredicate.OGT, det_blur, c0_f)
                        inv_det = arith.select(
                            val, arith.divf(c1_f, arith.select(val, det_blur, c1_f)), c0_f
                        )
                        if calc_comp:
                            ratio = arith.select(val, arith.mulf(det_orig, inv_det), c0_f)
                            c_mc2 = arith.constant(f32, float(MIN_COMPENSATION * MIN_COMPENSATION))
                            comp = math_d.sqrt(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, ratio, c_mc2), ratio, c_mc2
                                )
                            )
                        else:
                            comp = c1_f

                        if has_opa:
                            opac = arith.mulf(raw_opac, comp) if calc_comp else raw_opac
                            c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
                            val = arith.andi(val, arith.cmpf(arith.CmpFPredicate.OGE, opac, c_athr))
                            safe_op = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, opac, c_athr), opac, c_athr
                            )
                            ext_c = math_d.sqrt(
                                arith.mulf(
                                    c2_f,
                                    math_d.log(
                                        arith.mulf(
                                            safe_op,
                                            arith.constant(f32, float(1.0 / ALPHA_THRESHOLD)),
                                        )
                                    ),
                                )
                            )
                            ext = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OLT, ext_c, c_ext), ext_c, c_ext
                            )
                        else:
                            ext = c_ext

                        rx_f = math_d.ceil(
                            arith.mulf(
                                ext,
                                math_d.sqrt(
                                    arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, c00, c0_f), c00, c0_f
                                    )
                                ),
                            )
                        )
                        ry_f = math_d.ceil(
                            arith.mulf(
                                ext,
                                math_d.sqrt(
                                    arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, c11, c0_f), c11, c0_f
                                    )
                                ),
                            )
                        )
                        val = arith.andi(
                            val,
                            arith.andi(
                                arith.ori(
                                    arith.cmpf(arith.CmpFPredicate.OGT, rx_f, c_rclip),
                                    arith.cmpf(arith.CmpFPredicate.OGT, ry_f, c_rclip),
                                ),
                                arith.andi(
                                    arith.andi(
                                        arith.cmpf(
                                            arith.CmpFPredicate.OGT, arith.addf(u2d, rx_f), c0_f
                                        ),
                                        arith.cmpf(
                                            arith.CmpFPredicate.OLT, arith.subf(u2d, rx_f), c_w_f
                                        ),
                                    ),
                                    arith.andi(
                                        arith.cmpf(
                                            arith.CmpFPredicate.OGT, arith.addf(v2d, ry_f), c0_f
                                        ),
                                        arith.cmpf(
                                            arith.CmpFPredicate.OLT, arith.subf(v2d, ry_f), c_h_f
                                        ),
                                    ),
                                ),
                            ),
                        )
                        scf.yield_(
                            [
                                val,
                                arith.fptosi(i32, rx_f),
                                arith.fptosi(i32, ry_f),
                                u2d,
                                v2d,
                                arith.mulf(c11, inv_det),
                                arith.negf(arith.mulf(c01, inv_det)),
                                arith.mulf(c00, inv_det),
                                comp,
                            ]
                        )
                    with ir.InsertionPoint(if_fr.else_block):
                        scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])
                    scf.yield_(list(if_fr.results))
                with ir.InsertionPoint(if_v0.else_block):
                    scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])

                rv = list(if_v0.results)
                v_ok = rv[0]
                if packed_mode == 1:
                    vis_o = o_irs[0]
                    memref_d.store(
                        arith.select(v_ok, arith.constant(i8, 1), arith.constant(i8, 0)),
                        vis_o,
                        [idx_i],
                    )
                elif packed_mode == 2:
                    bids_o, cids_o, gids_o, rad_o, m2d_o, dep_o, con_o, cmp_o = o_irs
                    slot_i32 = arith.subi(cur_slot, arith.constant(i32, 1))
                    slot_i = arith.index_cast(idx_ty, slot_i32)
                    s2 = arith.muli(slot_i, c2_idx)
                    s3 = arith.muli(slot_i, c3_idx)
                    c_idx_i32 = arith.subi(bc, arith.muli(b_idx, arith.constant(i32, C)))
                    memref_d.store(arith.select(v_ok, b_idx, c0_i32), bids_o, [slot_i])
                    memref_d.store(arith.select(v_ok, c_idx_i32, c0_i32), cids_o, [slot_i])
                    memref_d.store(arith.select(v_ok, n_i32, c0_i32), gids_o, [slot_i])
                    memref_d.store(arith.select(v_ok, rv[1], c0_i32), rad_o, [s2])
                    memref_d.store(
                        arith.select(v_ok, rv[2], c0_i32), rad_o, [arith.addi(s2, c1_idx)]
                    )
                    memref_d.store(arith.select(v_ok, rv[3], c0_f), m2d_o, [s2])
                    memref_d.store(arith.select(v_ok, rv[4], c0_f), m2d_o, [arith.addi(s2, c1_idx)])
                    memref_d.store(arith.select(v_ok, tz, c0_f), dep_o, [slot_i])
                    memref_d.store(arith.select(v_ok, rv[5], c0_f), con_o, [s3])
                    memref_d.store(arith.select(v_ok, rv[6], c0_f), con_o, [arith.addi(s3, c1_idx)])
                    memref_d.store(arith.select(v_ok, rv[7], c0_f), con_o, [arith.addi(s3, c2_idx)])
                    if calc_comp:
                        memref_d.store(arith.select(v_ok, rv[8], c0_f), cmp_o, [slot_i])
                else:
                    if has_tc:
                        rad_o, m2d_o, dep_o, con_o, cmp_o, cnt_o, bits_o = o_irs
                    else:
                        rad_o, m2d_o, dep_o, con_o, cmp_o = o_irs
                    idx2 = arith.muli(idx_i, c2_idx)
                    idx3 = arith.muli(idx_i, c3_idx)
                    memref_d.store(arith.select(v_ok, rv[1], c0_i32), rad_o, [idx2])
                    memref_d.store(
                        arith.select(v_ok, rv[2], c0_i32), rad_o, [arith.addi(idx2, c1_idx)]
                    )
                    if has_tc:
                        # Same test the consumers applied to the stored radii. Every lane with
                        # n < N reaches this point (rows are warp-aligned: block % 32 == 0).
                        bit_v = arith.andi(
                            v_ok,
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sgt, rv[1], c0_i32),
                                arith.cmpi(arith.CmpIPredicate.sgt, rv[2], c0_i32),
                            ),
                        )
                        c31_i32 = arith.constant(i32, 31)
                        w_row0 = arith.andi(n_i32, arith.constant(i32, ~31))
                        if N % 32 == 0:
                            member = arith.constant(i32, -1)
                        else:
                            n_valid = arith.subi(arith.constant(i32, N), w_row0)
                            full_w = arith.cmpi(
                                arith.CmpIPredicate.sge, n_valid, arith.constant(i32, 32)
                            )
                            sh_v = arith.select(full_w, c0_i32, n_valid)
                            member = arith.select(
                                full_w,
                                arith.constant(i32, -1),
                                arith.subi(
                                    arith.shli(arith.constant(i32, 1), sh_v),
                                    arith.constant(i32, 1),
                                ),
                            )
                        word = _ptx_vote_ballot_masked(bit_v, member)
                        if_l0 = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, arith.andi(tid_i32, c31_i32), c0_i32)
                        )
                        with ir.InsertionPoint(if_l0.then_block):
                            w_idx = arith.addi(
                                arith.muli(bc, arith.constant(i32, n_vis_words)),
                                arith.shrui(w_row0, arith.constant(i32, 5)),
                            )
                            memref_d.store(word, bits_o, [arith.index_cast(idx_ty, w_idx)])
                            scf.yield_([])
                    if visible_only:
                        # Radii (and fused tile counts) are always initialized, including culled rows.
                        if_vis = scf.IfOp(v_ok, has_else=has_tc)
                        if has_tc:
                            with ir.InsertionPoint(if_vis.else_block):
                                memref_d.store(c0_i32, cnt_o, [idx_i])
                                scf.yield_([])
                        in_stack.enter_context(ir.InsertionPoint(if_vis.then_block))
                        in_stack.callback(scf.yield_, [])
                    memref_d.store(arith.select(v_ok, rv[3], c0_f), m2d_o, [idx2])
                    memref_d.store(
                        arith.select(v_ok, rv[4], c0_f), m2d_o, [arith.addi(idx2, c1_idx)]
                    )
                    memref_d.store(arith.select(v_ok, tz, c0_f), dep_o, [idx_i])
                    memref_d.store(arith.select(v_ok, rv[5], c0_f), con_o, [idx3])
                    memref_d.store(
                        arith.select(v_ok, rv[6], c0_f), con_o, [arith.addi(idx3, c1_idx)]
                    )
                    memref_d.store(
                        arith.select(v_ok, rv[7], c0_f), con_o, [arith.addi(idx3, c2_idx)]
                    )
                    if fuse_activations:
                        # Classic training uses the fifth output for rasterization opacity
                        # (including antialiased compensation when calc_comp=True).
                        out_opac = arith.mulf(raw_opac, rv[8]) if calc_comp else raw_opac
                        memref_d.store(arith.select(v_ok, out_opac, c0_f), cmp_o, [idx_i])
                    elif calc_comp:
                        memref_d.store(arith.select(v_ok, rv[8], c0_f), cmp_o, [idx_i])
                    if has_tc:
                        assert tile_count_spec is not None
                        tc_ts, tc_tw, tc_th, tc_inl = tile_count_spec
                        tc_rad_pos = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sgt, rv[1], c0_i32),
                            arith.cmpi(arith.CmpIPredicate.sgt, rv[2], c0_i32),
                        )
                        tc_vis = tc_rad_pos if visible_only else arith.andi(v_ok, tc_rad_pos)
                        if_tc = scf.IfOp(tc_vis, [i32], has_else=True)
                        with ir.InsertionPoint(if_tc.then_block):
                            tc_opa = (
                                out_opac
                                if fuse_activations
                                else (arith.mulf(raw_opac, rv[8]) if calc_comp else raw_opac)
                            )
                            scf.yield_(
                                [
                                    _mlir_accutile_count_3dgs(
                                        rv[3],
                                        rv[4],
                                        rv[5],
                                        rv[6],
                                        rv[7],
                                        tc_opa,
                                        tile_size=tc_ts,
                                        tile_width=tc_tw,
                                        tile_height=tc_th,
                                        inline_meta=tc_inl,
                                    )
                                ]
                            )
                        with ir.InsertionPoint(if_tc.else_block):
                            scf.yield_([c0_i32])
                        memref_d.store(if_tc.results[0], cnt_o, [idx_i])

        _run_fwd(
            m_ref,
            q_ref,
            s_ref,
            cov_ref,
            vm_ref,
            k_ref,
            op_ref,
            sl_ref,
            *out_refs,
            bc_arg,
            nb_arg,
        )

    if packed_mode == 1:
        out_shape: Any = jax.ShapeDtypeStruct((n_total,), jnp.int8)
    elif packed_mode == 2:
        out_shape = (
            jax.ShapeDtypeStruct((nnz,), jnp.int32),
            jax.ShapeDtypeStruct((nnz,), jnp.int32),
            jax.ShapeDtypeStruct((nnz,), jnp.int32),
            jax.ShapeDtypeStruct((nnz * 2,), jnp.int32),
            jax.ShapeDtypeStruct((nnz * 2,), jnp.float32),
            jax.ShapeDtypeStruct((nnz,), jnp.float32),
            jax.ShapeDtypeStruct((nnz * 3,), jnp.float32),
            jax.ShapeDtypeStruct((nnz if calc_comp else 1,), jnp.float32),
        )
    else:
        out_shape = (
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_total if calc_comp or fuse_activations else 1,), jnp.float32),
        )
        if has_tc:
            out_shape = (
                *out_shape,
                jax.ShapeDtypeStruct((n_total,), jnp.int32),
                jax.ShapeDtypeStruct((B * C * n_vis_words,), jnp.int32),
            )

    return mgpu_call(
        kernel,
        out_shape=out_shape,
        grid=(B * C, cdiv(N, block)),
        num_threads=1,
        pdl_wait=True,
        pdl_launch=True,
    )(means_1d, quats_1d, scales_1d, covars_1d, vm_1d, k_1d, opa_1d, slots_arg)
