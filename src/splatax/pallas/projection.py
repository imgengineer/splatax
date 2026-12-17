# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused 3DGS, 2DGS, and UT pinhole projection forward & backward kernels."""

from __future__ import annotations

import contextlib
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, math as math_d, memref as memref_d, scf

from .._constants import ALPHA_THRESHOLD, FILTER_INV_SQUARE_2DGS, GAUSSIAN_EXTEND, MIN_COMPENSATION
from .._math import _fixed_order_sum
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _emit_atomic_add_elem,
    _extract_splat,
    _mlir_sigmoid,
    _ptx_abs,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v4_f32,
    _ptx_lg2_approx,
    _ptx_rcp_approx,
    _ptx_rcp_rn,
    _ptx_rsqrt_approx,
    _ptx_sqrt_approx,
    _ptx_st_global_v2_f32,
    _ptx_st_global_v2_i32,
    _ptx_st_global_v4_f32,
    _ptx_vote_ballot_masked,
    _shfl_bfly,
    mgpu_call,
    mgpu_program_id,
    mgpu_zero_buffers,
)
from ._mlir_math import _mlir_quat_to_rot_unit as _mlir_quat_to_rot
from ._vma import vary_outputs, vma_bwd, vma_fwd

_LN2: float = 0.6931471805599453


def _mlir_rot_spec2_bound(
    R00: ir.Value,
    R01: ir.Value,
    R02: ir.Value,
    R10: ir.Value,
    R11: ir.Value,
    R12: ir.Value,
    R20: ir.Value,
    R21: ir.Value,
    R22: ir.Value,
    c1_f: ir.Value,
) -> ir.Value:
    """Return a conservative upper bound on the squared spectral norm of a 3x3 matrix."""
    f32 = ir.F32Type.get()

    def _d3(a0, a1, a2, b0, b1, b2):
        return math_d.fma(a0, b0, math_d.fma(a1, b1, arith.mulf(a2, b2)))

    rn0 = _d3(R00, R01, R02, R00, R01, R02)
    rn1 = _d3(R10, R11, R12, R10, R11, R12)
    rn2 = _d3(R20, R21, R22, R20, R21, R22)
    rd01 = _d3(R00, R01, R02, R10, R11, R12)
    rd02 = _d3(R00, R01, R02, R20, R21, R22)
    rd12 = _d3(R10, R11, R12, R20, R21, R22)
    c_otol = arith.constant(f32, 1e-3)
    is_orth = arith.andi(
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(arith.subf(rn0, c1_f)), c_otol),
            arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(arith.subf(rn1, c1_f)), c_otol),
        ),
        arith.andi(
            arith.andi(
                arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(arith.subf(rn2, c1_f)), c_otol),
                arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(rd01), c_otol),
            ),
            arith.andi(
                arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(rd02), c_otol),
                arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(rd12), c_otol),
            ),
        ),
    )
    frob2 = arith.addf(rn0, arith.addf(rn1, rn2))
    return arith.select(is_orth, arith.constant(f32, 1.005), frob2)


def _mlir_cov_from_rot_scale(
    q00: ir.Value,
    q01: ir.Value,
    q02: ir.Value,
    q10: ir.Value,
    q11: ir.Value,
    q12: ir.Value,
    q20: ir.Value,
    q21: ir.Value,
    q22: ir.Value,
    sx: ir.Value,
    sy: ir.Value,
    sz: ir.Value,
) -> tuple[ir.Value, ...]:
    """Compute symmetric 3D covariance ``(s00, s01, s02, s11, s12, s22)`` from ``Q`` and ``s``."""
    m00, m01, m02 = arith.mulf(q00, sx), arith.mulf(q01, sy), arith.mulf(q02, sz)
    m10, m11, m12 = arith.mulf(q10, sx), arith.mulf(q11, sy), arith.mulf(q12, sz)
    m20, m21, m22 = arith.mulf(q20, sx), arith.mulf(q21, sy), arith.mulf(q22, sz)
    return (
        math_d.fma(m00, m00, math_d.fma(m01, m01, arith.mulf(m02, m02))),
        math_d.fma(m00, m10, math_d.fma(m01, m11, arith.mulf(m02, m12))),
        math_d.fma(m00, m20, math_d.fma(m01, m21, arith.mulf(m02, m22))),
        math_d.fma(m10, m10, math_d.fma(m11, m11, arith.mulf(m12, m12))),
        math_d.fma(m10, m20, math_d.fma(m11, m21, arith.mulf(m12, m22))),
        math_d.fma(m20, m20, math_d.fma(m21, m21, arith.mulf(m22, m22))),
    )


# ===========================================================================
# 1. 3DGS Projection (Pinhole & Ortho)
# ===========================================================================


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


def _proj_3dgs_bwd_pallas(
    means_1d: Array,
    quats_1d: Array,
    scales_1d: Array,
    covars_1d: Array,
    vm_1d: Array,
    k_1d: Array,
    radii_1d: Array,
    conics_1d: Array,
    comps_1d: Array,
    v_m2d_1d: Array,
    v_dep_1d: Array,
    v_con_1d: Array,
    v_cmp_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    eps2d: float,
    use_covars: bool,
    calc_comp: bool,
    is_ortho: bool,
    compute_cam_grad: bool = True,
    packed_ids: tuple[Array, Array, Array] | None = None,
    nnz: int = 0,
    has_m2d_grad: bool = True,
    has_dep_grad: bool = True,
    has_con_grad: bool = True,
    has_cmp_grad: bool = True,
    visible_only: bool = False,
    fuse_activations: bool = False,
    adam: tuple[tuple[Array, Array, Array, Array], Array, Array, float, float, float] | None = None,
    opa_1d: Array | None = None,
    scale_reg: float = 0.0,
    vis_words_1d: Array | None = None,
):
    # ``vis_words_1d`` (the projection's visibility words: bit ``n % 32`` of word
    # ``bc * ceil(N / 32) + n // 32``) replaces the radii read; dense layout only.
    vis_words = vis_words_1d is not None
    bn_count = max(B * N, 1)
    bc_count = max(B * C, 1)
    is_packed = packed_ids is not None
    single_cam = (C == 1) and (not is_packed)
    use_smem_cam = compute_cam_grad and (not is_packed)
    block = 256
    nb_count = cdiv(N, block)  # blocks per camera of the non-packed grid

    out_specs: list[tuple[str, int]] = [("gm", bn_count * 3)]
    if use_covars:
        out_specs.append(("gcov", bn_count * 6))
    else:
        out_specs.append(("gq", bn_count * 4))
        out_specs.append(("gs", bn_count * 3))
    if compute_cam_grad:
        # Camera gradients are summed over all Gaussians. Each block (or packed entry) writes its
        # 12 terms to a slot of its own, and the slots are added in a fixed order after the
        # kernel, so the result does not depend on scheduling as atomic adds would.
        cam_slots = max(nnz, 1) if is_packed else bc_count * nb_count
        out_specs.append(("gvm", cam_slots * 12))

    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    b_ids_a, c_ids_a, g_ids_a = packed_ids if packed_ids is not None else (d_i32, d_i32, d_i32)
    fuse_adam = adam is not None
    fuse_comp_opa = bool(calc_comp and fuse_activations and has_cmp_grad)
    if fuse_comp_opa:
        assert opa_1d is not None and single_cam
        out_specs.append(("gop", bn_count))
    opa_inputs = (opa_1d,) if fuse_comp_opa else ()
    if adam is not None:
        assert B == 1 and single_cam and visible_only and fuse_activations
        assert not (compute_cam_grad or use_covars or is_ortho)
        moments, lrs, n_active, b1, b2, eps = adam
        out_specs.extend(
            (name, int(x.size)) for name, x in zip(("mq", "vq", "ms", "vs"), moments, strict=True)
        )
        # One thread owns each row. It consumes d(conic) before writing d(mean)
        # to the same three floats, and d(proj_opac) before writing d(sig_opac) when calc_comp.
        # Read the aliased parameters only via the RW refs.
        state_inputs: tuple[Array, ...] = (
            v_con_1d,
            quats_1d,
            scales_1d,
            *((v_cmp_1d,) if fuse_comp_opa else ()),
            *(x.reshape(-1) for x in moments),
        )
        v_con_1d = quats_1d = scales_1d = jnp.zeros((1,), jnp.float32)
        if fuse_comp_opa:
            v_cmp_1d = jnp.zeros((1,), jnp.float32)
        alias_indices = list(range(len(out_specs)))
        adam_inputs: tuple[Array, ...] = (lrs, n_active.reshape(1))
    else:
        adam_inputs = ()
        # Non-empty dense grids unconditionally overwrite every CTA's 12 gvm slots.
        gvm_needs_zero = is_packed or (B * C == 0) or (N == 0)
        alias_indices = [
            i
            for i, (name, _) in enumerate(out_specs)
            if ((name == "gvm" and gvm_needs_zero) or not single_cam)
        ]
        state_inputs = (
            mgpu_zero_buffers([out_specs[i][1] for i in alias_indices]) if alias_indices else ()
        )
    ro_args = (
        means_1d,
        quats_1d,
        scales_1d,
        covars_1d,
        vm_1d,
        k_1d,
        radii_1d if vis_words_1d is None else vis_words_1d,
        conics_1d,
        comps_1d,
        v_m2d_1d,
        v_dep_1d,
        v_con_1d,
        v_cmp_1d,
        b_ids_a,
        c_ids_a,
        g_ids_a,
        *opa_inputs,
        *adam_inputs,
    )
    n_ro = len(ro_args)
    n_out = len(out_specs)
    n_state = len(state_inputs)
    aliases = {n_ro + k: out_i for k, out_i in enumerate(alias_indices)}
    aliased_out_set = set(alias_indices)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_state : n_ro + n_state + n_out]
        s_cam_refs = k_args[n_ro + n_state + n_out :]
        bc_arg = mgpu_program_id(0)
        nb_arg = mgpu_program_id(1)

        out_arg_types = tuple(_REF_RW if i in aliased_out_set else _REF_WO for i in range(n_out))
        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *out_arg_types,
            *((_REF_RW,) * len(s_cam_refs)),
            plgpu.Layout.WG_SPLAT,
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_bwd(ctx, *ir_args):
            del ctx
            (
                m_ir,
                q_ir,
                s_ir,
                cov_ir,
                vm_ir,
                k_ir,
                rad_ir,
                con_ir,
                cmp_ir,
                vm2d_ir,
                vdep_ir,
                vcon_ir,
                vcmp_ir,
                bids_ir,
                cids_ir,
                gids_ir,
                *extra_ro_refs,
            ) = ir_args[:n_ro]
            opa_ir = extra_ro_refs[0] if fuse_comp_opa else None
            adam_refs = extra_ro_refs[1:] if fuse_comp_opa else extra_ro_refs
            out_irs = ir_args[n_ro : n_ro + n_out]
            out_map = {name: ref for (name, _), ref in zip(out_specs, out_irs, strict=True)}
            gm_ir = out_map["gm"]
            gq_ir = out_map.get("gq")
            gs_ir = out_map.get("gs")
            gop_ir = out_map.get("gop")
            if fuse_adam:
                lr_ir, active_ir = adam_refs
                q_ir, s_ir, vcon_ir = gq_ir, gs_ir, gm_ir
                if fuse_comp_opa:
                    vcmp_ir = gop_ir
            gcov_ir = out_map.get("gcov")
            gvm_ir = out_map.get("gvm")
            s_cam_ir = ir_args[n_ro + n_out] if use_smem_cam else None
            bc_grid = _extract_splat(ir_args[-2])
            nb = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))

            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)
            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c2_f = arith.constant(f32, 2.0)
            cm2_f = arith.constant(f32, -2.0)

            elem_i32 = arith.addi(arith.muli(nb, arith.constant(i32, block)), tid_i32)
            in_b = arith.cmpi(
                arith.CmpIPredicate.slt, elem_i32, arith.constant(i32, nnz if is_packed else N)
            )

            s_reg_c: ir.Value | None = None
            if fuse_adam:
                n_act = memref_d.load(active_ir, [arith.constant(idx_ty, 0)])
                in_b = arith.andi(in_b, arith.cmpi(arith.CmpIPredicate.slt, elem_i32, n_act))
                if scale_reg > 0.0:
                    denom_s = arith.maximumf(
                        arith.mulf(arith.constant(f32, 3.0), arith.sitofp(f32, n_act)),
                        c1_f,
                    )
                    s_reg_c = arith.mulf(
                        arith.constant(f32, float(scale_reg)), _ptx_rcp_approx(denom_s)
                    )

            def _load_cam_rot_f(bc_val: ir.Value):
                vb = arith.muli(arith.index_cast(idx_ty, bc_val), arith.constant(idx_ty, 16))
                R00_ = memref_d.load(vm_ir, [vb])
                R01_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 1))])
                R02_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 2))])
                R10_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 4))])
                R11_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 5))])
                R12_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 6))])
                R20_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 8))])
                R21_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 9))])
                R22_ = memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 10))])
                kb = arith.muli(arith.index_cast(idx_ty, bc_val), arith.constant(idx_ty, 9))
                fx_ = memref_d.load(k_ir, [kb])
                fy_ = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 4))])
                return R00_, R01_, R02_, R10_, R11_, R12_, R20_, R21_, R22_, fx_, fy_

            def _load_cam_t(bc_val: ir.Value):
                vb = arith.muli(arith.index_cast(idx_ty, bc_val), arith.constant(idx_ty, 16))
                return (
                    memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 3))]),
                    memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 7))]),
                    memref_d.load(vm_ir, [arith.addi(vb, arith.constant(idx_ty, 11))]),
                )

            def _load_cam_limits(bc_val: ir.Value, fx_: ir.Value, fy_: ir.Value):
                kb = arith.muli(arith.index_cast(idx_ty, bc_val), arith.constant(idx_ty, 9))
                cx_ = memref_d.load(k_ir, [arith.addi(kb, c2_idx)])
                cy_ = memref_d.load(k_ir, [arith.addi(kb, arith.constant(idx_ty, 5))])
                inv_fx_ = _ptx_rcp_rn(fx_)
                inv_fy_ = _ptx_rcp_rn(fy_)
                c_w_f = arith.constant(f32, float(width))
                c_h_f = arith.constant(f32, float(height))
                tan_fovx = arith.mulf(arith.constant(f32, 0.5 * width), inv_fx_)
                tan_fovy = arith.mulf(arith.constant(f32, 0.5 * height), inv_fy_)
                c03_f = arith.constant(f32, 0.3)
                lxp_ = math_d.fma(c03_f, tan_fovx, arith.mulf(arith.subf(c_w_f, cx_), inv_fx_))
                nlxn_ = arith.negf(math_d.fma(c03_f, tan_fovx, arith.mulf(cx_, inv_fx_)))
                lyp_ = math_d.fma(c03_f, tan_fovy, arith.mulf(arith.subf(c_h_f, cy_), inv_fy_))
                nlyn_ = arith.negf(math_d.fma(c03_f, tan_fovy, arith.mulf(cy_, inv_fy_)))
                return lxp_, nlxn_, lyp_, nlyn_

            # Keep only R (9) + fx, fy (2) hoisted; load t (3) & frustum limits (4) locally to stay <=64 regs.
            u_cam = None if is_packed else _load_cam_rot_f(bc_grid)

            cam_res_tys = [f32] * 12 if use_smem_cam else []
            if_in = scf.IfOp(in_b, cam_res_tys, has_else=use_smem_cam)
            with ir.InsertionPoint(if_in.then_block):
                if is_packed:
                    idx_i32 = elem_i32
                    idx_i = arith.index_cast(idx_ty, idx_i32)
                    b_idx = memref_d.load(bids_ir, [idx_i])
                    c_idx = memref_d.load(cids_ir, [idx_i])
                    n_i32 = memref_d.load(gids_ir, [idx_i])
                    bc = arith.addi(arith.muli(b_idx, arith.constant(i32, C)), c_idx)
                    bn_i32 = arith.addi(arith.muli(b_idx, arith.constant(i32, N)), n_i32)
                else:
                    bc = bc_grid
                    n_i32 = elem_i32
                    b_idx = arith.divui(bc, arith.constant(i32, C))
                    idx_i32 = arith.addi(arith.muli(bc, arith.constant(i32, N)), n_i32)
                    bn_i32 = arith.addi(arith.muli(b_idx, arith.constant(i32, N)), n_i32)
                    idx_i = arith.index_cast(idx_ty, idx_i32)
                bn_i = arith.index_cast(idx_ty, bn_i32)
                if vis_words:
                    assert not is_packed
                    w_idx = arith.addi(
                        arith.muli(bc, arith.constant(i32, cdiv(N, 32))),
                        arith.shrui(n_i32, arith.constant(i32, 5)),
                    )
                    word = memref_d.load(rad_ir, [arith.index_cast(idx_ty, w_idx)])
                    bit = arith.andi(
                        arith.shrui(word, arith.andi(n_i32, arith.constant(i32, 31))),
                        arith.constant(i32, 1),
                    )
                    vis = arith.cmpi(arith.CmpIPredicate.ne, bit, c0_i32)
                else:
                    idx2 = arith.muli(idx_i, c2_idx)
                    rx = memref_d.load(rad_ir, [idx2])
                    ry = memref_d.load(rad_ir, [arith.addi(idx2, c1_idx)])
                    vis = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                    )
                # Only load cotangents for visible Gaussians!
                cot_tys = [i1, f32, f32, f32, f32, f32, f32, f32]
                if_vis = scf.IfOp(vis, cot_tys, has_else=True)
                with ir.InsertionPoint(if_vis.then_block):
                    eff_cmp = calc_comp and has_cmp_grad
                    if has_con_grad:
                        idx3 = arith.muli(idx_i, c3_idx)
                        vc0 = memref_d.load(vcon_ir, [idx3])
                        vc1 = arith.mulf(c05_f, memref_d.load(vcon_ir, [arith.addi(idx3, c1_idx)]))
                        vc2 = memref_d.load(vcon_ir, [arith.addi(idx3, c2_idx)])
                    else:
                        vc0 = vc1 = vc2 = c0_f
                    if has_m2d_grad:
                        idx2_i64 = arith.shli(arith.extsi(i64, idx_i32), arith.constant(i64, 1))
                        vu, vv = _ptx_ld_global_v2_f32(vm2d_ir, idx2_i64)
                    else:
                        vu = vv = c0_f
                    vtz_in = memref_d.load(vdep_ir, [idx_i]) if has_dep_grad else c0_f
                    v_comp = memref_d.load(vcmp_ir, [idx_i]) if eff_cmp else c0_f
                    cmag = c0_f
                    if has_con_grad:
                        cmag = arith.addf(_ptx_abs(vc0), arith.addf(_ptx_abs(vc1), _ptx_abs(vc2)))
                    if has_m2d_grad:
                        cmag = arith.addf(cmag, arith.addf(_ptx_abs(vu), _ptx_abs(vv)))
                    if has_dep_grad:
                        cmag = arith.addf(cmag, _ptx_abs(vtz_in))
                    if eff_cmp:
                        cmag = arith.addf(cmag, _ptx_abs(v_comp))
                    has_g = arith.cmpf(arith.CmpFPredicate.OGT, cmag, c0_f)
                    # Compute v_cov2d = -C @ dC @ C inside if_vis so CFG separates _conic_dot
                    # from the T/J/B math in if_act (cuts peak register overlap).
                    if_con_g = scf.IfOp(has_g, [f32, f32, f32], has_else=True)
                    with ir.InsertionPoint(if_con_g.then_block):
                        idx3_c = arith.muli(idx_i, c3_idx)
                        c0 = memref_d.load(con_ir, [idx3_c])
                        c1 = memref_d.load(con_ir, [arith.addi(idx3_c, c1_idx)])
                        c2 = memref_d.load(con_ir, [arith.addi(idx3_c, c2_idx)])

                        def _conic_dot(a, b, c, d):
                            cd = arith.mulf(c, d)
                            dot = math_d.fma(a, b, cd)
                            if visible_only:
                                dot = arith.addf(dot, math_d.fma(c, d, arith.negf(cd)))
                            return dot

                        t00 = _conic_dot(c0, vc0, c1, vc1)
                        t01 = _conic_dot(c0, vc1, c1, vc2)
                        t10 = _conic_dot(c1, vc0, c2, vc1)
                        t11 = _conic_dot(c1, vc1, c2, vc2)
                        scf.yield_(
                            [
                                arith.negf(_conic_dot(t00, c0, t01, c1)),
                                arith.negf(_conic_dot(t00, c1, t01, c2)),
                                arith.negf(_conic_dot(t10, c1, t11, c2)),
                            ]
                        )
                    with ir.InsertionPoint(if_con_g.else_block):
                        scf.yield_([c0_f, c0_f, c0_f])
                    vc2d0, vc2d1, vc2d2 = list(if_con_g.results)
                    scf.yield_([has_g, vc2d0, vc2d1, vc2d2, vu, vv, vtz_in, v_comp])
                with ir.InsertionPoint(if_vis.else_block):
                    scf.yield_([c0_i1, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])

                act, v_cov2d_00, v_cov2d_01, v_cov2d_11, vu, vv, vtz_in, v_comp = list(
                    if_vis.results
                )
                # Return the seven gradients in registers to a common Adam epilogue.
                act_tys = [f32] * 7 if fuse_adam else cam_res_tys
                if_act = scf.IfOp(act, act_tys, has_else=(single_cam or use_smem_cam))
                with ir.InsertionPoint(if_act.then_block):
                    (
                        R00,
                        R01,
                        R02,
                        R10,
                        R11,
                        R12,
                        R20,
                        R21,
                        R22,
                        fx,
                        fy,
                    ) = _load_cam_rot_f(bc) if u_cam is None else u_cam
                    t0, t1, t2 = _load_cam_t(bc)

                    bn3 = arith.muli(bn_i, c3_idx)
                    mx = memref_d.load(m_ir, [bn3])
                    my = memref_d.load(m_ir, [arith.addi(bn3, c1_idx)])
                    mz = memref_d.load(m_ir, [arith.addi(bn3, c2_idx)])
                    tx = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                    ty = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))
                    tz = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))
                    del t0, t1, t2

                    # Only keep (q_inv, w, x, y, z, sx, sy, sz) across Jacobian/conic math;
                    # drop Q (9), M (9), Sigma (6), and A=R@Sigma (9) to cut register pressure.
                    q_inv = w = x = y = z = sx = sy = sz = c0_f
                    if use_covars:
                        bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                        s00 = memref_d.load(cov_ir, [bn6])
                        s01 = memref_d.load(cov_ir, [arith.addi(bn6, c1_idx)])
                        s02 = memref_d.load(cov_ir, [arith.addi(bn6, c2_idx)])
                        s11 = memref_d.load(cov_ir, [arith.addi(bn6, c3_idx)])
                        s12 = memref_d.load(cov_ir, [arith.addi(bn6, arith.constant(idx_ty, 4))])
                        s22 = memref_d.load(cov_ir, [arith.addi(bn6, arith.constant(idx_ty, 5))])
                        a00 = math_d.fma(R00, s00, math_d.fma(R01, s01, arith.mulf(R02, s02)))
                        a01 = math_d.fma(R00, s01, math_d.fma(R01, s11, arith.mulf(R02, s12)))
                        a02 = math_d.fma(R00, s02, math_d.fma(R01, s12, arith.mulf(R02, s22)))
                        a10 = math_d.fma(R10, s00, math_d.fma(R11, s01, arith.mulf(R12, s02)))
                        a11 = math_d.fma(R10, s01, math_d.fma(R11, s11, arith.mulf(R12, s12)))
                        a12 = math_d.fma(R10, s02, math_d.fma(R11, s12, arith.mulf(R12, s22)))
                        a20 = math_d.fma(R20, s00, math_d.fma(R21, s01, arith.mulf(R22, s02)))
                        a21 = math_d.fma(R20, s01, math_d.fma(R21, s11, arith.mulf(R22, s12)))
                        a22 = math_d.fma(R20, s02, math_d.fma(R21, s12, arith.mulf(R22, s22)))
                        cc00 = math_d.fma(a00, R00, math_d.fma(a01, R01, arith.mulf(a02, R02)))
                        cc01 = math_d.fma(a00, R10, math_d.fma(a01, R11, arith.mulf(a02, R12)))
                        cc02 = math_d.fma(a00, R20, math_d.fma(a01, R21, arith.mulf(a02, R22)))
                        cc11 = math_d.fma(a10, R10, math_d.fma(a11, R11, arith.mulf(a12, R12)))
                        cc12 = math_d.fma(a10, R20, math_d.fma(a11, R21, arith.mulf(a12, R22)))
                        cc22 = math_d.fma(a20, R20, math_d.fma(a21, R21, arith.mulf(a22, R22)))
                        del (
                            a00,
                            a01,
                            a02,
                            a10,
                            a11,
                            a12,
                            a20,
                            a21,
                            a22,
                            s00,
                            s01,
                            s02,
                            s11,
                            s12,
                            s22,
                        )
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
                        sx = memref_d.load(s_ir, [bn3])
                        sy = memref_d.load(s_ir, [arith.addi(bn3, c1_idx)])
                        sz = memref_d.load(s_ir, [arith.addi(bn3, c2_idx)])
                        if fuse_activations:
                            sx, sy, sz = math_d.exp(sx), math_d.exp(sy), math_d.exp(sz)
                        r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mlir_quat_to_rot(
                            w, x, y, z, c1_f, c2_f, cm2_f
                        )
                        # T = R @ Q @ diag(s) -> cov_cam = T @ T^T (saves 6 regs & 18 FMAs vs R @ Sigma @ R^T).
                        t00_m = arith.mulf(
                            math_d.fma(R00, r00, math_d.fma(R01, r10, arith.mulf(R02, r20))), sx
                        )
                        t01_m = arith.mulf(
                            math_d.fma(R00, r01, math_d.fma(R01, r11, arith.mulf(R02, r21))), sy
                        )
                        t02_m = arith.mulf(
                            math_d.fma(R00, r02, math_d.fma(R01, r12, arith.mulf(R02, r22))), sz
                        )
                        t10_m = arith.mulf(
                            math_d.fma(R10, r00, math_d.fma(R11, r10, arith.mulf(R12, r20))), sx
                        )
                        t11_m = arith.mulf(
                            math_d.fma(R10, r01, math_d.fma(R11, r11, arith.mulf(R12, r21))), sy
                        )
                        t12_m = arith.mulf(
                            math_d.fma(R10, r02, math_d.fma(R11, r12, arith.mulf(R12, r22))), sz
                        )
                        t20_m = arith.mulf(
                            math_d.fma(R20, r00, math_d.fma(R21, r10, arith.mulf(R22, r20))), sx
                        )
                        t21_m = arith.mulf(
                            math_d.fma(R20, r01, math_d.fma(R21, r11, arith.mulf(R22, r21))), sy
                        )
                        t22_m = arith.mulf(
                            math_d.fma(R20, r02, math_d.fma(R21, r12, arith.mulf(R22, r22))), sz
                        )
                        cc00 = math_d.fma(
                            t00_m, t00_m, math_d.fma(t01_m, t01_m, arith.mulf(t02_m, t02_m))
                        )
                        cc01 = math_d.fma(
                            t00_m, t10_m, math_d.fma(t01_m, t11_m, arith.mulf(t02_m, t12_m))
                        )
                        cc02 = math_d.fma(
                            t00_m, t20_m, math_d.fma(t01_m, t21_m, arith.mulf(t02_m, t22_m))
                        )
                        cc11 = math_d.fma(
                            t10_m, t10_m, math_d.fma(t11_m, t11_m, arith.mulf(t12_m, t12_m))
                        )
                        cc12 = math_d.fma(
                            t10_m, t20_m, math_d.fma(t11_m, t21_m, arith.mulf(t12_m, t22_m))
                        )
                        cc22 = math_d.fma(
                            t20_m, t20_m, math_d.fma(t21_m, t21_m, arith.mulf(t22_m, t22_m))
                        )
                        del (
                            r00,
                            r01,
                            r02,
                            r10,
                            r11,
                            r12,
                            r20,
                            r21,
                            r22,
                            t00_m,
                            t01_m,
                            t02_m,
                            t10_m,
                            t11_m,
                            t12_m,
                            t20_m,
                            t21_m,
                            t22_m,
                        )

                    rz = rz2 = tx_c = ty_c = c0_f
                    tx_in = ty_in = c0_i1
                    if is_ortho:
                        j00, j02, j11, j12 = fx, c0_f, fy, c0_f
                    else:
                        lim_xp, neg_lxn, lim_yp, neg_lyn = _load_cam_limits(bc, fx, fy)
                        safe_tz = arith.select(
                            arith.cmpf(
                                arith.CmpFPredicate.OGT, _ptx_abs(tz), arith.constant(f32, 1e-8)
                            ),
                            tz,
                            c1_f,
                        )
                        rz = _ptx_rcp_rn(safe_tz)
                        rz2 = arith.mulf(rz, rz)
                        rx_r = arith.mulf(tx, rz)
                        ry_r = arith.mulf(ty, rz)
                        tx_in = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGE, rx_r, neg_lxn),
                            arith.cmpf(arith.CmpFPredicate.OLE, rx_r, lim_xp),
                        )
                        ty_in = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGE, ry_r, neg_lyn),
                            arith.cmpf(arith.CmpFPredicate.OLE, ry_r, lim_yp),
                        )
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
                        j00 = arith.mulf(fx, rz)
                        j02 = arith.negf(arith.mulf(arith.mulf(fx, tx_c), rz2))
                        j11 = arith.mulf(fy, rz)
                        j12 = arith.negf(arith.mulf(arith.mulf(fy, ty_c), rz2))

                    b00 = math_d.fma(j00, cc00, arith.mulf(j02, cc02))
                    b01 = math_d.fma(j00, cc01, arith.mulf(j02, cc12))
                    b02 = math_d.fma(j00, cc02, arith.mulf(j02, cc22))
                    b10 = math_d.fma(j11, cc01, arith.mulf(j12, cc02))
                    b11 = math_d.fma(j11, cc11, arith.mulf(j12, cc12))
                    b12 = math_d.fma(j11, cc12, arith.mulf(j12, cc22))

                    if calc_comp and has_cmp_grad:
                        v00 = math_d.fma(b00, j00, arith.mulf(b02, j02))
                        v01 = math_d.fma(b01, j11, arith.mulf(b02, j12))
                        v11 = math_d.fma(b11, j11, arith.mulf(b12, j12))
                        c_eps2d = arith.constant(f32, float(eps2d))
                        c00_b = arith.addf(v00, c_eps2d)
                        c11_b = arith.addf(v11, c_eps2d)
                        det_b = math_d.fma(c00_b, c11_b, arith.negf(arith.mulf(v01, v01)))
                        det_o = math_d.fma(v00, v11, arith.negf(arith.mulf(v01, v01)))
                        c_de = arith.constant(f32, 1e-12)
                        safe_db = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, det_b, c_de), det_b, c_de
                        )
                        ratio = arith.divf(det_o, safe_db)
                        c_mc2 = arith.constant(f32, float(MIN_COMPENSATION * MIN_COMPENSATION))
                        if fuse_comp_opa:
                            assert opa_ir is not None and gop_ir is not None
                            comp_v = math_d.sqrt(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, ratio, c_mc2), ratio, c_mc2
                                )
                            )
                            sig_op = _mlir_sigmoid(memref_d.load(opa_ir, [bn_i]))
                            v_comp_eff = arith.mulf(v_comp, sig_op)
                            memref_d.store(arith.mulf(v_comp, comp_v), gop_ir, [bn_i])
                        else:
                            comp_v = memref_d.load(cmp_ir, [idx_i])
                            v_comp_eff = v_comp
                        cmp_ok = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGT, ratio, c_mc2),
                            arith.cmpf(arith.CmpFPredicate.OGT, comp_v, c0_f),
                        )
                        v_ratio = arith.select(
                            cmp_ok,
                            arith.divf(
                                arith.mulf(c05_f, v_comp_eff), arith.select(cmp_ok, comp_v, c1_f)
                            ),
                            c0_f,
                        )
                        inv_db = arith.select(
                            cmp_ok, _ptx_rcp_rn(arith.select(cmp_ok, det_b, c1_f)), c0_f
                        )
                        v_do = arith.mulf(v_ratio, inv_db)
                        v_db = arith.negf(
                            arith.mulf(arith.mulf(v_ratio, det_o), arith.mulf(inv_db, inv_db))
                        )
                        v_cov2d_00 = math_d.fma(v_db, c11_b, math_d.fma(v_do, v11, v_cov2d_00))
                        v_cov2d_11 = math_d.fma(v_db, c00_b, math_d.fma(v_do, v00, v_cov2d_11))
                        v_cov2d_01 = math_d.fma(arith.negf(arith.addf(v_do, v_db)), v01, v_cov2d_01)

                    jt00 = arith.mulf(j00, v_cov2d_00)
                    jt01 = arith.mulf(j00, v_cov2d_01)
                    jt10 = arith.mulf(j11, v_cov2d_01)
                    jt11 = arith.mulf(j11, v_cov2d_11)
                    jt20 = math_d.fma(j02, v_cov2d_00, arith.mulf(j12, v_cov2d_01))
                    jt21 = math_d.fma(j02, v_cov2d_01, arith.mulf(j12, v_cov2d_11))
                    vcc00 = arith.mulf(jt00, j00)
                    vcc01 = arith.mulf(jt01, j11)
                    vcc02 = math_d.fma(jt00, j02, arith.mulf(jt01, j12))
                    vcc11 = arith.mulf(jt11, j11)
                    vcc12 = math_d.fma(jt10, j02, arith.mulf(jt11, j12))
                    vcc22 = math_d.fma(jt20, j02, arith.mulf(jt21, j12))

                    vj00 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_00, b00, arith.mulf(v_cov2d_01, b10))
                    )
                    vj02 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_00, b02, arith.mulf(v_cov2d_01, b12))
                    )
                    vj11 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_01, b01, arith.mulf(v_cov2d_11, b11))
                    )
                    vj12 = arith.mulf(
                        c2_f, math_d.fma(v_cov2d_01, b02, arith.mulf(v_cov2d_11, b12))
                    )

                    if is_ortho:
                        vtx = arith.mulf(fx, vu)
                        vty = arith.mulf(fy, vv)
                        vtz = vtz_in
                    else:
                        v_txc = arith.negf(arith.mulf(arith.mulf(fx, rz2), vj02))
                        v_tyc = arith.negf(arith.mulf(arith.mulf(fy, rz2), vj12))
                        vtx = arith.addf(
                            arith.mulf(arith.mulf(fx, rz), vu),
                            arith.select(tx_in, v_txc, c0_f),
                        )
                        vty = arith.addf(
                            arith.mulf(arith.mulf(fy, rz), vv),
                            arith.select(ty_in, v_tyc, c0_f),
                        )
                        t_sub1 = arith.mulf(
                            math_d.fma(fx, arith.mulf(tx, vu), arith.mulf(fy, arith.mulf(ty, vv))),
                            rz2,
                        )
                        t_sub2 = arith.mulf(math_d.fma(fx, vj00, arith.mulf(fy, vj11)), rz2)
                        t_add3 = arith.mulf(
                            arith.mulf(
                                c2_f,
                                math_d.fma(
                                    arith.mulf(fx, tx_c),
                                    vj02,
                                    arith.mulf(arith.mulf(fy, ty_c), vj12),
                                ),
                            ),
                            arith.mulf(rz2, rz),
                        )
                        vtz = arith.addf(
                            arith.subf(arith.subf(vtz_in, t_sub1), t_sub2),
                            arith.addf(
                                t_add3,
                                arith.addf(
                                    arith.select(
                                        tx_in, c0_f, arith.mulf(v_txc, arith.mulf(tx_c, rz))
                                    ),
                                    arith.select(
                                        ty_in, c0_f, arith.mulf(v_tyc, arith.mulf(ty_c, rz))
                                    ),
                                ),
                            ),
                        )

                    vmx = math_d.fma(R00, vtx, math_d.fma(R10, vty, arith.mulf(R20, vtz)))
                    vmy = math_d.fma(R01, vtx, math_d.fma(R11, vty, arith.mulf(R21, vtz)))
                    vmz = math_d.fma(R02, vtx, math_d.fma(R12, vty, arith.mulf(R22, vtz)))
                    if single_cam:
                        memref_d.store(vmx, gm_ir, [bn3])
                        memref_d.store(vmy, gm_ir, [arith.addi(bn3, c1_idx)])
                        memref_d.store(vmz, gm_ir, [arith.addi(bn3, c2_idx)])
                    else:
                        bn3_i32 = arith.muli(bn_i32, arith.constant(i32, 3))
                        _emit_atomic_add_elem(gm_ir, bn3_i32, vmx, True)
                        _emit_atomic_add_elem(gm_ir, arith.addi(bn3_i32, c1_i32), vmy, True)
                        _emit_atomic_add_elem(
                            gm_ir, arith.addi(bn3_i32, arith.constant(i32, 2)), vmz, True
                        )

                    p00 = math_d.fma(R00, vcc00, math_d.fma(R10, vcc01, arith.mulf(R20, vcc02)))
                    p01 = math_d.fma(R00, vcc01, math_d.fma(R10, vcc11, arith.mulf(R20, vcc12)))
                    p02 = math_d.fma(R00, vcc02, math_d.fma(R10, vcc12, arith.mulf(R20, vcc22)))
                    p10 = math_d.fma(R01, vcc00, math_d.fma(R11, vcc01, arith.mulf(R21, vcc02)))
                    p11 = math_d.fma(R01, vcc01, math_d.fma(R11, vcc11, arith.mulf(R21, vcc12)))
                    p12 = math_d.fma(R01, vcc02, math_d.fma(R11, vcc12, arith.mulf(R21, vcc22)))
                    p20 = math_d.fma(R02, vcc00, math_d.fma(R12, vcc01, arith.mulf(R22, vcc02)))
                    p21 = math_d.fma(R02, vcc01, math_d.fma(R12, vcc11, arith.mulf(R22, vcc12)))
                    p22 = math_d.fma(R02, vcc02, math_d.fma(R12, vcc12, arith.mulf(R22, vcc22)))

                    vs00 = math_d.fma(p00, R00, math_d.fma(p01, R10, arith.mulf(p02, R20)))
                    vs01 = math_d.fma(p00, R01, math_d.fma(p01, R11, arith.mulf(p02, R21)))
                    vs02 = math_d.fma(p00, R02, math_d.fma(p01, R12, arith.mulf(p02, R22)))
                    vs11 = math_d.fma(p10, R01, math_d.fma(p11, R11, arith.mulf(p12, R21)))
                    vs12 = math_d.fma(p10, R02, math_d.fma(p11, R12, arith.mulf(p12, R22)))
                    vs22 = math_d.fma(p20, R02, math_d.fma(p21, R12, arith.mulf(p22, R22)))

                    if use_covars:
                        assert gcov_ir is not None
                        gcv = (
                            vs00,
                            arith.mulf(c2_f, vs01),
                            arith.mulf(c2_f, vs02),
                            vs11,
                            arith.mulf(c2_f, vs12),
                            vs22,
                        )
                        if single_cam:
                            bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                            for ki in range(6):
                                memref_d.store(
                                    gcv[ki],
                                    gcov_ir,
                                    [
                                        bn6
                                        if ki == 0
                                        else arith.addi(bn6, arith.constant(idx_ty, ki))
                                    ],
                                )
                        else:
                            bn6_i32 = arith.muli(bn_i32, arith.constant(i32, 6))
                            for ki in range(6):
                                _emit_atomic_add_elem(
                                    gcov_ir,
                                    bn6_i32
                                    if ki == 0
                                    else arith.addi(bn6_i32, arith.constant(i32, ki)),
                                    gcv[ki],
                                    True,
                                )
                    else:
                        assert gs_ir is not None and gq_ir is not None
                        q00, q01, q02, q10, q11, q12, q20, q21, q22 = _mlir_quat_to_rot(
                            w, x, y, z, c1_f, c2_f, cm2_f
                        )
                        # Column-wise wq = vs @ Q avoids holding M (9 regs) alongside Q (9 regs).
                        wq00 = math_d.fma(vs00, q00, math_d.fma(vs01, q10, arith.mulf(vs02, q20)))
                        wq10 = math_d.fma(vs01, q00, math_d.fma(vs11, q10, arith.mulf(vs12, q20)))
                        wq20 = math_d.fma(vs02, q00, math_d.fma(vs12, q10, arith.mulf(vs22, q20)))
                        fuse_log_s = fuse_adam and (s_reg_c is None)
                        s2x = arith.mulf(c2_f, sx)
                        s2x2 = arith.mulf(s2x, sx)
                        dot_x = math_d.fma(wq00, q00, math_d.fma(wq10, q10, arith.mulf(wq20, q20)))
                        gsx = arith.mulf(s2x, dot_x)
                        if fuse_log_s:
                            gsx = arith.mulf(gsx, sx)
                        vr00, vr10, vr20 = (
                            arith.mulf(s2x2, wq00),
                            arith.mulf(s2x2, wq10),
                            arith.mulf(s2x2, wq20),
                        )

                        wq01 = math_d.fma(vs00, q01, math_d.fma(vs01, q11, arith.mulf(vs02, q21)))
                        wq11 = math_d.fma(vs01, q01, math_d.fma(vs11, q11, arith.mulf(vs12, q21)))
                        wq21 = math_d.fma(vs02, q01, math_d.fma(vs12, q11, arith.mulf(vs22, q21)))
                        s2y = arith.mulf(c2_f, sy)
                        s2y2 = arith.mulf(s2y, sy)
                        dot_y = math_d.fma(wq01, q01, math_d.fma(wq11, q11, arith.mulf(wq21, q21)))
                        gsy = arith.mulf(s2y, dot_y)
                        if fuse_log_s:
                            gsy = arith.mulf(gsy, sy)
                        vr01, vr11, vr21 = (
                            arith.mulf(s2y2, wq01),
                            arith.mulf(s2y2, wq11),
                            arith.mulf(s2y2, wq21),
                        )

                        wq02 = math_d.fma(vs00, q02, math_d.fma(vs01, q12, arith.mulf(vs02, q22)))
                        wq12 = math_d.fma(vs01, q02, math_d.fma(vs11, q12, arith.mulf(vs12, q22)))
                        wq22 = math_d.fma(vs02, q02, math_d.fma(vs12, q12, arith.mulf(vs22, q22)))
                        s2z = arith.mulf(c2_f, sz)
                        s2z2 = arith.mulf(s2z, sz)
                        dot_z = math_d.fma(wq02, q02, math_d.fma(wq12, q12, arith.mulf(wq22, q22)))
                        gsz = arith.mulf(s2z, dot_z)
                        if fuse_log_s:
                            gsz = arith.mulf(gsz, sz)
                        vr02, vr12, vr22 = (
                            arith.mulf(s2z2, wq02),
                            arith.mulf(s2z2, wq12),
                            arith.mulf(s2z2, wq22),
                        )
                        vw = arith.mulf(
                            c2_f,
                            math_d.fma(
                                x,
                                arith.subf(vr21, vr12),
                                math_d.fma(
                                    y,
                                    arith.subf(vr02, vr20),
                                    arith.mulf(z, arith.subf(vr10, vr01)),
                                ),
                            ),
                        )
                        vx = arith.mulf(
                            c2_f,
                            math_d.fma(
                                cm2_f,
                                arith.mulf(x, arith.addf(vr11, vr22)),
                                math_d.fma(
                                    y,
                                    arith.addf(vr01, vr10),
                                    math_d.fma(
                                        z,
                                        arith.addf(vr02, vr20),
                                        arith.mulf(w, arith.subf(vr21, vr12)),
                                    ),
                                ),
                            ),
                        )
                        vy = arith.mulf(
                            c2_f,
                            math_d.fma(
                                cm2_f,
                                arith.mulf(y, arith.addf(vr00, vr22)),
                                math_d.fma(
                                    x,
                                    arith.addf(vr01, vr10),
                                    math_d.fma(
                                        z,
                                        arith.addf(vr12, vr21),
                                        arith.mulf(w, arith.subf(vr02, vr20)),
                                    ),
                                ),
                            ),
                        )
                        vz = arith.mulf(
                            c2_f,
                            math_d.fma(
                                cm2_f,
                                arith.mulf(z, arith.addf(vr00, vr11)),
                                math_d.fma(
                                    x,
                                    arith.addf(vr02, vr20),
                                    math_d.fma(
                                        y,
                                        arith.addf(vr12, vr21),
                                        arith.mulf(w, arith.subf(vr10, vr01)),
                                    ),
                                ),
                            ),
                        )
                        dot_q = math_d.fma(
                            vw, w, math_d.fma(vx, x, math_d.fma(vy, y, arith.mulf(vz, z)))
                        )
                        neg_dq = arith.negf(dot_q)
                        gqw = arith.mulf(math_d.fma(neg_dq, w, vw), q_inv)
                        gqx = arith.mulf(math_d.fma(neg_dq, x, vx), q_inv)
                        gqy = arith.mulf(math_d.fma(neg_dq, y, vy), q_inv)
                        gqz = arith.mulf(math_d.fma(neg_dq, z, vz), q_inv)

                        if single_cam and not fuse_adam:
                            memref_d.store(gsx, gs_ir, [bn3])
                            memref_d.store(gsy, gs_ir, [arith.addi(bn3, c1_idx)])
                            memref_d.store(gsz, gs_ir, [arith.addi(bn3, c2_idx)])
                            bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                            _ptx_st_global_v4_f32(gqw, gqx, gqy, gqz, gq_ir, bn4_i64)
                        elif not single_cam:
                            bn3_i32 = arith.muli(bn_i32, arith.constant(i32, 3))
                            _emit_atomic_add_elem(gs_ir, bn3_i32, gsx, True)
                            _emit_atomic_add_elem(gs_ir, arith.addi(bn3_i32, c1_i32), gsy, True)
                            _emit_atomic_add_elem(
                                gs_ir, arith.addi(bn3_i32, arith.constant(i32, 2)), gsz, True
                            )
                            bn4_i32 = arith.muli(bn_i32, arith.constant(i32, 4))
                            _emit_atomic_add_elem(gq_ir, bn4_i32, gqw, True)
                            _emit_atomic_add_elem(gq_ir, arith.addi(bn4_i32, c1_i32), gqx, True)
                            _emit_atomic_add_elem(
                                gq_ir, arith.addi(bn4_i32, arith.constant(i32, 2)), gqy, True
                            )
                            _emit_atomic_add_elem(
                                gq_ir, arith.addi(bn4_i32, arith.constant(i32, 3)), gqz, True
                            )

                    if compute_cam_grad:
                        # vcc @ (R @ Sigma) = (vcc @ R) @ Sigma = P^T @ Sigma (avoids holding A=R@Sigma live).
                        if use_covars:
                            bn6_c = arith.muli(bn_i, arith.constant(idx_ty, 6))
                            cs00 = memref_d.load(cov_ir, [bn6_c])
                            cs01 = memref_d.load(cov_ir, [arith.addi(bn6_c, c1_idx)])
                            cs02 = memref_d.load(cov_ir, [arith.addi(bn6_c, c2_idx)])
                            cs11 = memref_d.load(cov_ir, [arith.addi(bn6_c, c3_idx)])
                            cs12 = memref_d.load(
                                cov_ir, [arith.addi(bn6_c, arith.constant(idx_ty, 4))]
                            )
                            cs22 = memref_d.load(
                                cov_ir, [arith.addi(bn6_c, arith.constant(idx_ty, 5))]
                            )
                        else:
                            cs00, cs01, cs02, cs11, cs12, cs22 = _mlir_cov_from_rot_scale(
                                q00, q01, q02, q10, q11, q12, q20, q21, q22, sx, sy, sz
                            )
                        cmx = memref_d.load(m_ir, [bn3])
                        cmy = memref_d.load(m_ir, [arith.addi(bn3, c1_idx)])
                        cmz = memref_d.load(m_ir, [arith.addi(bn3, c2_idx)])
                        cam12_vals = [
                            math_d.fma(
                                vtx,
                                cmx,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p00,
                                        cs00,
                                        math_d.fma(p10, cs01, arith.mulf(p20, cs02)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtx,
                                cmy,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p00,
                                        cs01,
                                        math_d.fma(p10, cs11, arith.mulf(p20, cs12)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtx,
                                cmz,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p00,
                                        cs02,
                                        math_d.fma(p10, cs12, arith.mulf(p20, cs22)),
                                    ),
                                ),
                            ),
                            vtx,
                            math_d.fma(
                                vty,
                                cmx,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p01,
                                        cs00,
                                        math_d.fma(p11, cs01, arith.mulf(p21, cs02)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vty,
                                cmy,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p01,
                                        cs01,
                                        math_d.fma(p11, cs11, arith.mulf(p21, cs12)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vty,
                                cmz,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p01,
                                        cs02,
                                        math_d.fma(p11, cs12, arith.mulf(p21, cs22)),
                                    ),
                                ),
                            ),
                            vty,
                            math_d.fma(
                                vtz,
                                cmx,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p02,
                                        cs00,
                                        math_d.fma(p12, cs01, arith.mulf(p22, cs02)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtz,
                                cmy,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p02,
                                        cs01,
                                        math_d.fma(p12, cs11, arith.mulf(p22, cs12)),
                                    ),
                                ),
                            ),
                            math_d.fma(
                                vtz,
                                cmz,
                                arith.mulf(
                                    c2_f,
                                    math_d.fma(
                                        p02,
                                        cs02,
                                        math_d.fma(p12, cs12, arith.mulf(p22, cs22)),
                                    ),
                                ),
                            ),
                            vtz,
                        ]
                        if is_packed:
                            assert gvm_ir is not None
                            eb_i32 = arith.muli(elem_i32, arith.constant(i32, 12))
                            for ki in range(12):
                                slot_ki = (
                                    eb_i32
                                    if ki == 0
                                    else arith.addi(eb_i32, arith.constant(i32, ki))
                                )
                                memref_d.store(
                                    cam12_vals[ki], gvm_ir, [arith.index_cast(idx_ty, slot_ki)]
                                )
                            scf.yield_([])
                        else:
                            scf.yield_(cam12_vals)
                    elif fuse_adam:
                        scf.yield_([gqw, gqx, gqy, gqz, gsx, gsy, gsz])
                    else:
                        scf.yield_([])
                if single_cam or use_smem_cam:
                    with contextlib.ExitStack() as zero_stack:
                        zero_stack.enter_context(ir.InsertionPoint(if_act.else_block))
                        zero_stack.callback(scf.yield_, [c0_f] * len(act_tys))
                        if single_cam:
                            if fuse_comp_opa and not fuse_adam:
                                assert gop_ir is not None
                                # Always zero unaliased opacity grad (even invisible rows for opacity_reg).
                                memref_d.store(c0_f, gop_ir, [bn_i])
                            if visible_only:
                                # Visible rows with zero cotangents still need explicit zeros:
                                # SelectiveAdam can update them from historical moments.
                                if_zero = scf.IfOp(vis)
                                zero_stack.enter_context(ir.InsertionPoint(if_zero.then_block))
                                zero_stack.callback(scf.yield_, [])
                            bn3 = arith.muli(bn_i, c3_idx)
                            memref_d.store(c0_f, gm_ir, [bn3])
                            memref_d.store(c0_f, gm_ir, [arith.addi(bn3, c1_idx)])
                            memref_d.store(c0_f, gm_ir, [arith.addi(bn3, c2_idx)])
                            if use_covars:
                                assert gcov_ir is not None
                                bn6 = arith.muli(bn_i, arith.constant(idx_ty, 6))
                                for ki in range(6):
                                    memref_d.store(
                                        c0_f,
                                        gcov_ir,
                                        [
                                            bn6
                                            if ki == 0
                                            else arith.addi(bn6, arith.constant(idx_ty, ki))
                                        ],
                                    )
                            elif not fuse_adam:
                                assert gs_ir is not None and gq_ir is not None
                                memref_d.store(c0_f, gs_ir, [bn3])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3, c1_idx)])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3, c2_idx)])
                                bn4_i64 = arith.muli(
                                    arith.extsi(i64, bn_i32), arith.constant(i64, 4)
                                )
                                _ptx_st_global_v4_f32(c0_f, c0_f, c0_f, c0_f, gq_ir, bn4_i64)
                if fuse_adam:
                    from .selective_adam import _mlir_adam_elem, _mlir_adam_vec

                    coeffs = tuple(
                        arith.constant(f32, x) for x in (b1, 1.0 - b1, b2, 1.0 - b2, eps)
                    )
                    grads = tuple(if_act.results)

                    def _emit_scales_adam() -> None:
                        lr_s = memref_d.load(lr_ir, [c1_idx])
                        bn3 = arith.muli(bn_i, c3_idx)
                        for i, g in enumerate(grads[4:]):
                            idx = arith.addi(bn3, arith.constant(idx_ty, i))
                            if s_reg_c is not None:
                                log_s = memref_d.load(s_ir, [idx])
                                gv_s = arith.mulf(arith.addf(g, s_reg_c), math_d.exp(log_s))
                                _mlir_adam_elem(
                                    s_ir,
                                    out_map["ms"],
                                    out_map["vs"],
                                    idx,
                                    gv_s,
                                    lr_s,
                                    *coeffs,
                                    pv_pre_val=log_s,
                                )
                            else:
                                _mlir_adam_elem(
                                    s_ir,
                                    out_map["ms"],
                                    out_map["vs"],
                                    idx,
                                    g,
                                    lr_s,
                                    *coeffs,
                                )

                    # Even zero cotangents can move visible rows via historical moments.
                    update = scf.IfOp(vis)
                    with ir.InsertionPoint(update.then_block):
                        bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                        _mlir_adam_vec(
                            q_ir,
                            out_map["mq"],
                            out_map["vq"],
                            bn4_i64,
                            grads[:4],
                            memref_d.load(lr_ir, [c2_idx]),
                            *coeffs,
                        )
                        scf.yield_([])
                    if scale_reg > 0.0:
                        # Scale regularization updates every active row (in_b checks elem_i32 < n_act).
                        _emit_scales_adam()
                    else:
                        update_s = scf.IfOp(vis)
                        with ir.InsertionPoint(update_s.then_block):
                            _emit_scales_adam()
                            scf.yield_([])
                scf.yield_(list(if_act.results) if use_smem_cam else [])
            if use_smem_cam:
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c0_f] * 12)
                assert s_cam_ir is not None and gvm_ir is not None
                level: list[ir.Value] = list(if_in.results) + [c0_f] * 4
                for step in range(5):
                    bit = 4 - step
                    delta = 1 << bit
                    if step < 4:
                        half = len(level) // 2
                        shifted = (
                            lane_i32
                            if bit == 0
                            else arith.shrui(lane_i32, arith.constant(i32, bit))
                        )
                        upper = arith.cmpi(
                            arith.CmpIPredicate.ne, arith.andi(shifted, c1_i32), c0_i32
                        )
                        merged: list[ir.Value] = []
                        for j in range(half):
                            a_v, b_v = level[j], level[j + half]
                            keep = arith.select(upper, b_v, a_v)
                            send = arith.select(upper, a_v, b_v)
                            merged.append(arith.addf(keep, _shfl_bfly(send, delta)))
                        level = merged
                    else:
                        level = [arith.addf(level[0], _shfl_bfly(level[0], delta))]
                k_i32 = arith.shrui(lane_i32, c1_i32)
                do_st = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane_i32, c1_i32), c0_i32),
                    arith.cmpi(arith.CmpIPredicate.slt, k_i32, arith.constant(i32, 12)),
                )
                if_st = scf.IfOp(do_st)
                with ir.InsertionPoint(if_st.then_block):
                    s_off = arith.addi(
                        arith.muli(arith.index_cast(idx_ty, warp_i32), arith.constant(idx_ty, 12)),
                        arith.index_cast(idx_ty, k_i32),
                    )
                    memref_d.store(level[0], s_cam_ir, [s_off])
                    scf.yield_([])
                gpu_d.barrier()
                if_fl = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, 12))
                )
                with ir.InsertionPoint(if_fl.then_block):
                    acc = memref_d.load(s_cam_ir, [tid])
                    for w in range(1, 8):
                        acc = arith.addf(
                            acc,
                            memref_d.load(
                                s_cam_ir, [arith.addi(arith.constant(idx_ty, w * 12), tid)]
                            ),
                        )
                    slot = arith.addi(arith.muli(bc_grid, arith.constant(i32, nb_count)), nb)
                    slot_k = arith.addi(arith.muli(slot, arith.constant(i32, 12)), tid_i32)
                    memref_d.store(acc, gvm_ir, [arith.index_cast(idx_ty, slot_k)])
                    scf.yield_([])

        _run_bwd(*ro_refs, *out_refs, *s_cam_refs, bc_arg, nb_arg)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for _, sz in out_specs),
        grid=(1, cdiv(nnz, block)) if is_packed else (B * C, cdiv(N, block)),
        input_output_aliases=aliases,
        scratch_types=(plgpu.SMEM((8 * 12,), jnp.float32),) if use_smem_cam else (),
        num_threads=2,
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(*ro_args, *state_inputs)
    res_t = tuple(res) if isinstance(res, (tuple, list)) else (res,)
    if fuse_adam:
        return res_t
    out_vals = {name: arr for (name, _), arr in zip(out_specs, res_t, strict=True)}
    z1 = jnp.zeros((1,), dtype=jnp.float32)
    gvm = out_vals.get("gvm", z1)
    if compute_cam_grad:
        if is_packed:
            # Entries of one camera are not contiguous in general: add each camera's slots.
            part = gvm.reshape(-1, 12)[:nnz]
            if nnz == 0:
                gvm = jnp.zeros((bc_count, 12), jnp.float32)
            elif bc_count == 1:
                gvm = _fixed_order_sum(part, axis=0)[None]
            else:
                cam = (b_ids_a * C + c_ids_a).astype(jnp.int32)[:nnz]
                gvm = jnp.stack(
                    [
                        _fixed_order_sum(jnp.where((cam == c)[:, None], part, 0.0), axis=0)
                        for c in range(bc_count)
                    ]
                )
        else:
            gvm = _fixed_order_sum(gvm.reshape(bc_count, nb_count, 12), axis=1)
        gvm = jnp.pad(gvm, ((0, 0), (0, 4))).reshape(-1)  # [B * C, 16], as before
    if fuse_comp_opa:
        return (
            out_vals["gm"],
            out_vals.get("gq", z1),
            out_vals.get("gs", z1),
            out_vals.get("gcov", z1),
            gvm,
            out_vals["gop"],
        )
    return (
        out_vals["gm"],
        out_vals.get("gq", z1),
        out_vals.get("gs", z1),
        out_vals.get("gcov", z1),
        gvm,
    )


def _projection_adam_pallas(
    params: dict[str, Array],
    exp_avgs: dict[str, Array],
    exp_avg_sqs: dict[str, Array],
    viewmats: Array,
    Ks: Array,
    radii: Array,
    conics: Array,
    g_means2d: Array,
    g_conics: Array,
    *,
    g_opacities: Array | None = None,
    width: int,
    height: int,
    n_active: Array,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
    calc_comp: bool = False,
    eps2d: float = 0.3,
    scale_reg: float = 0.0,
    vis_words: Array | None = None,
):
    """Trainer-only RGB pullback. Leave means for the SH direction gradient in the tail.

    ``vis_words`` (the projection's visibility words of ``radii``) replaces the radii read.
    """
    n = params["means"].shape[0]
    moments = (exp_avgs["quats"], exp_avg_sqs["quats"], exp_avgs["scales"], exp_avg_sqs["scales"])
    dummy = jnp.zeros((1,), jnp.float32)
    res_t = _proj_3dgs_bwd_pallas(
        params["means"].reshape(-1),
        params["quats"].reshape(-1),
        params["scales"].reshape(-1),
        dummy,
        viewmats.astype(jnp.float32).reshape(-1),
        Ks.astype(jnp.float32).reshape(-1),
        radii.reshape(-1),
        conics.reshape(-1),
        dummy,
        g_means2d.reshape(-1),
        dummy,
        g_conics.reshape(-1),
        g_opacities.reshape(-1) if (calc_comp and g_opacities is not None) else dummy,
        B=1,
        C=1,
        N=n,
        width=width,
        height=height,
        eps2d=eps2d,
        use_covars=False,
        calc_comp=calc_comp,
        is_ortho=False,
        compute_cam_grad=False,
        has_dep_grad=False,
        has_cmp_grad=bool(calc_comp and g_opacities is not None),
        visible_only=True,
        fuse_activations=True,
        adam=(moments, lrs.astype(jnp.float32), jnp.asarray(n_active, jnp.int32), b1, b2, eps),
        opa_1d=params["opacities"].reshape(-1) if calc_comp else None,
        scale_reg=scale_reg,
        vis_words_1d=None if vis_words is None else vis_words.reshape(-1),
    )
    if calc_comp and g_opacities is not None:
        gm, q, s, gop, mq, vq, ms, vs = res_t
        g_op_out: Array | None = gop.reshape(g_opacities.shape)
    else:
        gm, q, s, mq, vq, ms, vs = res_t
        g_op_out = g_opacities
    return (
        gm.reshape(n, 3),
        g_op_out,
        {**params, "quats": q.reshape(n, 4), "scales": s.reshape(n, 3)},
        {**exp_avgs, "quats": mq.reshape(n, 4), "scales": ms.reshape(n, 3)},
        {**exp_avg_sqs, "quats": vq.reshape(n, 4), "scales": vs.reshape(n, 3)},
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23),
)
@vary_outputs
def _proj_3dgs_pallas_op(
    m_f,
    q_f,
    s_f,
    cov_f,
    vm_f,
    k_f,
    op_f,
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
    compute_cam_grad: bool,
    visible_only: bool,
    defer_activation_bwd: bool,
    tile_count_spec: tuple[int, int, int, bool] | None,
):
    del compute_cam_grad, visible_only
    return _proj_3dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
        fuse_activations=defer_activation_bwd,
        tile_count_spec=tile_count_spec,
    )


def _proj_3dgs_pallas_fwd(
    m_f,
    q_f,
    s_f,
    cov_f,
    vm_f,
    k_f,
    op_f,
    B,
    C,
    N,
    width,
    height,
    eps2d,
    near_plane,
    far_plane,
    radius_clip,
    use_covars,
    calc_comp,
    has_opa,
    is_ortho,
    compute_cam_grad,
    visible_only,
    defer_activation_bwd,
    tile_count_spec,
):
    del compute_cam_grad
    m_f, q_f, s_f, cov_f, vm_f, k_f, op_f = (
        m_f.value,
        q_f.value,
        s_f.value,
        cov_f.value,
        vm_f.value,
        k_f.value,
        op_f.value,
    )
    out = _proj_3dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
        visible_only=visible_only,
        fuse_activations=defer_activation_bwd,
        tile_count_spec=tile_count_spec,
    )
    rad, _m2d, _dep, con, cmp_ = out[:5]
    return out, (m_f, q_f, s_f, cov_f, vm_f, k_f, op_f, rad, con, cmp_)


def _unpack_cot_f32(val: Any) -> tuple[bool, Array]:
    if isinstance(val, jax.custom_derivatives.SymbolicZero):
        return False, jnp.zeros((1,), dtype=jnp.float32)
    return True, val.astype(jnp.float32).reshape(-1)


def _proj_3dgs_pallas_bwd(
    B,
    C,
    N,
    width,
    height,
    eps2d,
    near_plane,
    far_plane,
    radius_clip,
    use_covars,
    calc_comp,
    has_opa,
    is_ortho,
    compute_cam_grad,
    visible_only,
    defer_activation_bwd,
    tile_count_spec,
    res,
    cotangents,
):
    del near_plane, far_plane, radius_clip, has_opa, tile_count_spec
    m_f, q_f, s_f, cov_f, vm_f, k_f, op_f, rad, con, cmp_ = res
    _, v_m2d, v_dep, v_con, v_cmp = cotangents[:5]
    hm2d, vm2d_a = _unpack_cot_f32(v_m2d)
    hdep, vdep_a = _unpack_cot_f32(v_dep)
    hcon, vcon_a = _unpack_cot_f32(v_con)
    hcmp, vcmp_a = _unpack_cot_f32(v_cmp)
    # The trainer tail applies exp' and sigmoid'. Without calc_comp, pass dL/d(activated opacity)
    # straight through; with calc_comp, the backward splits dL/d(sig*comp) into v_cov2d and g_op.
    fuse_comp_opa = bool(defer_activation_bwd and calc_comp and hcmp)
    g_op = vcmp_a if (defer_activation_bwd and not calc_comp and hcmp) else None
    if defer_activation_bwd:
        cmp_ = jnp.zeros((1,), dtype=jnp.float32)
        if not calc_comp:
            hcmp = False
            vcmp_a = cmp_
    bwd_out = _proj_3dgs_bwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        rad,
        con,
        cmp_,
        vm2d_a,
        vdep_a,
        vcon_a,
        vcmp_a,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        use_covars=use_covars,
        calc_comp=calc_comp,
        is_ortho=is_ortho,
        compute_cam_grad=compute_cam_grad,
        has_m2d_grad=hm2d,
        has_dep_grad=hdep,
        has_con_grad=hcon,
        has_cmp_grad=hcmp,
        visible_only=visible_only,
        fuse_activations=defer_activation_bwd,
        opa_1d=op_f if fuse_comp_opa else None,
    )
    if fuse_comp_opa:
        gm, gq, gs, gcov, gvm, g_op = bwd_out
    else:
        gm, gq, gs, gcov, gvm = bwd_out
    return (
        gm,
        gq if not use_covars else jnp.broadcast_to(jnp.float32(0.0), q_f.shape),
        gs if not use_covars else jnp.broadcast_to(jnp.float32(0.0), s_f.shape),
        gcov if use_covars else jnp.broadcast_to(jnp.float32(0.0), cov_f.shape),
        gvm if compute_cam_grad else jnp.broadcast_to(jnp.float32(0.0), vm_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), k_f.shape),
        g_op,
    )


_proj_3dgs_pallas_op.defvjp(
    vma_fwd(_proj_3dgs_pallas_fwd), vma_bwd(_proj_3dgs_pallas_bwd), symbolic_zeros=True
)


def _mask_packed_flat(slots: Array, cap: int, items: tuple[Array, ...]) -> tuple[Array, ...]:
    """Zero uninitialized tail slots ``[slots[-1], cap)`` of bucketed packed outputs."""
    valid = jnp.arange(cap, dtype=jnp.int32) < slots[-1]
    masked: list[Array] = []
    for arr in items:
        n_el = int(arr.shape[0])
        z = jnp.zeros((), dtype=arr.dtype)
        if n_el == cap:
            masked.append(jnp.where(valid, arr, z))
        elif n_el > cap and n_el % cap == 0:
            width = n_el // cap
            masked.append(jnp.where(valid[:, None], arr.reshape(cap, width), z).reshape(n_el))
        else:
            masked.append(arr)
    return tuple(masked)


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23),
)
@vary_outputs
def _proj_3dgs_packed_pallas_op(
    m_f,
    q_f,
    s_f,
    cov_f,
    vm_f,
    k_f,
    op_f,
    slots,
    B: int,
    C: int,
    N: int,
    nnz: int,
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
    compute_cam_grad: bool,
    padded: bool,
):
    del compute_cam_grad
    out = _proj_3dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
        packed_mode=2,
        slots_1d=slots,
        nnz=nnz,
    )
    return _mask_packed_flat(slots, nnz, out) if padded else out


def _proj_3dgs_packed_pallas_fwd(
    m_f,
    q_f,
    s_f,
    cov_f,
    vm_f,
    k_f,
    op_f,
    slots,
    B,
    C,
    N,
    nnz,
    width,
    height,
    eps2d,
    near_plane,
    far_plane,
    radius_clip,
    use_covars,
    calc_comp,
    has_opa,
    is_ortho,
    compute_cam_grad,
    padded,
):
    del compute_cam_grad
    m_f, q_f, s_f, cov_f, vm_f, k_f, op_f, slots = (
        m_f.value,
        q_f.value,
        s_f.value,
        cov_f.value,
        vm_f.value,
        k_f.value,
        op_f.value,
        slots.value,
    )
    out = _proj_3dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        use_covars=use_covars,
        calc_comp=calc_comp,
        has_opa=has_opa,
        is_ortho=is_ortho,
        packed_mode=2,
        slots_1d=slots,
        nnz=nnz,
    )
    if padded:
        out = _mask_packed_flat(slots, nnz, out)
    b_ids, c_ids, g_ids, rad, _m2d, _dep, con, cmp_ = out
    return out, (m_f, q_f, s_f, cov_f, vm_f, k_f, b_ids, c_ids, g_ids, rad, con, cmp_)


def _proj_3dgs_packed_pallas_bwd(
    B,
    C,
    N,
    nnz,
    width,
    height,
    eps2d,
    near_plane,
    far_plane,
    radius_clip,
    use_covars,
    calc_comp,
    has_opa,
    is_ortho,
    compute_cam_grad,
    padded,
    res,
    cotangents,
):
    del near_plane, far_plane, radius_clip, padded
    m_f, q_f, s_f, cov_f, vm_f, k_f, b_ids, c_ids, g_ids, rad, con, cmp_ = res
    _, _, _, _, v_m2d, v_dep, v_con, v_cmp = cotangents
    hm2d, vm2d_a = _unpack_cot_f32(v_m2d)
    hdep, vdep_a = _unpack_cot_f32(v_dep)
    hcon, vcon_a = _unpack_cot_f32(v_con)
    hcmp, vcmp_a = _unpack_cot_f32(v_cmp)
    gm, gq, gs, gcov, gvm = _proj_3dgs_bwd_pallas(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        rad,
        con,
        cmp_,
        vm2d_a,
        vdep_a,
        vcon_a,
        vcmp_a,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        eps2d=eps2d,
        use_covars=use_covars,
        calc_comp=calc_comp,
        is_ortho=is_ortho,
        compute_cam_grad=compute_cam_grad,
        packed_ids=(b_ids, c_ids, g_ids),
        nnz=nnz,
        has_m2d_grad=hm2d,
        has_dep_grad=hdep,
        has_con_grad=hcon,
        has_cmp_grad=hcmp,
    )
    return (
        gm,
        gq if not use_covars else jnp.broadcast_to(jnp.float32(0.0), q_f.shape),
        gs if not use_covars else jnp.broadcast_to(jnp.float32(0.0), s_f.shape),
        gcov if use_covars else jnp.broadcast_to(jnp.float32(0.0), cov_f.shape),
        gvm if compute_cam_grad else jnp.broadcast_to(jnp.float32(0.0), vm_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), k_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), (1,))
        if not has_opa
        else jnp.broadcast_to(jnp.float32(0.0), (B * N,)),
        None,
    )


_proj_3dgs_packed_pallas_op.defvjp(
    vma_fwd(_proj_3dgs_packed_pallas_fwd),
    vma_bwd(_proj_3dgs_packed_pallas_bwd),
    symbolic_zeros=True,
)


def fully_fused_projection_pallas(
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
    calc_compensations: bool = False,
    camera_model: str = "pinhole",
    opacities: Array | None = None,
    compute_cam_grad: bool = True,
    packed: bool = False,
    packed_slots: tuple[Array, int] | None = None,
    count_only: bool = False,
    visible_only: bool = False,
    defer_activation_bwd: bool = False,
    tile_count_spec: tuple[int, int, int, bool] | None = None,
):
    """Pallas Mosaic GPU fused 3DGS projection (dense & packed) matching fully_fused_projection_cute.

    ``visible_only`` is reserved for the fused trainer. During differentiation the dense
    kernel leaves culled rows unwritten except for radii. Both forward and backward
    consumers must mask these rows using the radii.

    ``defer_activation_bwd`` is also trainer-only: take log-scales and opacity logits,
    return activated opacity instead of compensation, and leave both activation
    derivatives to the Adam tail.

    ``tile_count_spec`` (optional ``(tile_size, tile_width, tile_height, inline_meta)``)
    fuses 3DGS AccuTile tile counting directly into dense projection with opacities and
    appends ``tile_counts`` (``int32``, shape ``(*batch_shape, C, N)``) to the returned tuple,
    followed by visibility words (``int32``, shape ``(*batch_shape, C, ceil(N / 32))``): bit
    ``j`` of word ``w`` is set when both radii of Gaussian ``32 * w + j`` are positive.
    """
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    out_prefix = (*batch_shape, C, N)
    if tile_count_spec is not None and (packed or opacities is None):
        raise ValueError("tile_count_spec requires dense projection with opacities")
    if defer_activation_bwd and (
        packed
        or covars is not None
        or opacities is None
        or C != 1
        or B * N == 0
        or opacities.shape != (*batch_shape, N)
    ):
        raise ValueError("defer_activation_bwd requires dense single-camera scales and opacities")
    if B * C * N == 0:
        if count_only:
            return jnp.zeros((0,), dtype=jnp.int32)
        if packed:
            return (
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((B * C + 1,), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32),
                jnp.zeros((0, 3), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32) if calc_compensations else None,
            )
        empty_dense = (
            jnp.zeros((*out_prefix, 2), dtype=jnp.int32),
            jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32) if calc_compensations else None,
        )
        if tile_count_spec is not None:
            return (
                *empty_dense,
                jnp.zeros(out_prefix, dtype=jnp.int32),
                jnp.zeros((*out_prefix[:-1], (out_prefix[-1] + 31) // 32), dtype=jnp.int32),
            )
        return empty_dense

    use_covars = covars is not None
    is_ortho = camera_model == "ortho"
    has_opa = opacities is not None
    m_f = means.astype(jnp.float32).reshape(-1)
    vm_f = viewmats.astype(jnp.float32).reshape(-1)
    k_f = Ks.astype(jnp.float32).reshape(-1)
    if use_covars:
        assert covars is not None
        if covars.ndim >= 3 and covars.shape[-2:] == (3, 3):
            cov6 = jnp.stack(
                [
                    covars[..., 0, 0],
                    0.5 * (covars[..., 0, 1] + covars[..., 1, 0]),
                    0.5 * (covars[..., 0, 2] + covars[..., 2, 0]),
                    covars[..., 1, 1],
                    0.5 * (covars[..., 1, 2] + covars[..., 2, 1]),
                    covars[..., 2, 2],
                ],
                axis=-1,
            )
        else:
            cov6 = covars
        cov_f = cov6.astype(jnp.float32).reshape(-1)
        q_f = jnp.zeros((1,), dtype=jnp.float32)
        s_f = jnp.zeros((1,), dtype=jnp.float32)
    else:
        assert quats is not None and scales is not None
        cov_f = jnp.zeros((1,), dtype=jnp.float32)
        q_f = quats.astype(jnp.float32).reshape(-1)
        s_f = scales.astype(jnp.float32).reshape(-1)
    if opacities is None:
        op_f = jnp.zeros((1,), dtype=jnp.float32)
    else:
        op_f = jnp.broadcast_to(opacities, (*batch_shape, N)).astype(jnp.float32).reshape(-1)
        if not defer_activation_bwd:
            op_f = jax.lax.stop_gradient(op_f)

    if packed:
        if packed_slots is not None:
            slots, cap = packed_slots
            slots = jax.lax.stop_gradient(jnp.asarray(slots, dtype=jnp.int32).reshape(-1))
            if int(slots.shape[0]) != B * C * N:
                raise ValueError(
                    f"packed_slots length {int(slots.shape[0])} does not match B*C*N={B * C * N}"
                )
            indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), slots[N - 1 :: N]])
            nnz = int(cap)
            padded = True
        else:
            vis_u8 = _proj_3dgs_fwd_pallas(
                jax.lax.stop_gradient(m_f),
                jax.lax.stop_gradient(q_f),
                jax.lax.stop_gradient(s_f),
                jax.lax.stop_gradient(cov_f),
                jax.lax.stop_gradient(vm_f),
                k_f,
                op_f,
                B=B,
                C=C,
                N=N,
                width=int(width),
                height=int(height),
                eps2d=float(eps2d),
                near_plane=float(near_plane),
                far_plane=float(far_plane),
                radius_clip=float(radius_clip),
                use_covars=use_covars,
                calc_comp=bool(calc_compensations),
                has_opa=has_opa,
                is_ortho=is_ortho,
                packed_mode=1,
            )
            slots = jnp.cumsum(vis_u8.astype(jnp.int32), dtype=jnp.int32)
            if count_only:
                return slots
            indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), slots[N - 1 :: N]])
            if isinstance(slots, jax.core.Tracer):
                raise ValueError(
                    "fully_fused_projection(..., packed=True) has data-dependent output length "
                    "and cannot be traced under jax.jit/vmap; pass packed=False inside @jax.jit."
                )
            nnz = int(slots[-1])
            padded = False
        if nnz == 0:
            return (
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                indptr,
                jnp.zeros((0, 2), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32),
                jnp.zeros((0, 3), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32) if calc_compensations else None,
            )
        b_ids, c_ids, g_ids, rad, m2d, dep, con, cmp_ = _proj_3dgs_packed_pallas_op(
            m_f,
            q_f,
            s_f,
            cov_f,
            vm_f,
            k_f,
            op_f,
            slots,
            B,
            C,
            N,
            nnz,
            int(width),
            int(height),
            float(eps2d),
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            use_covars,
            bool(calc_compensations),
            has_opa,
            is_ortho,
            bool(compute_cam_grad),
            padded,
        )
        return (
            b_ids,
            c_ids,
            g_ids,
            indptr,
            rad.reshape(nnz, 2),
            m2d.reshape(nnz, 2),
            dep.reshape(nnz),
            con.reshape(nnz, 3),
            cmp_.reshape(nnz) if calc_compensations else None,
        )

    op_out = _proj_3dgs_pallas_op(
        m_f,
        q_f,
        s_f,
        cov_f,
        vm_f,
        k_f,
        op_f,
        B,
        C,
        N,
        int(width),
        int(height),
        float(eps2d),
        float(near_plane),
        float(far_plane),
        float(radius_clip),
        use_covars,
        bool(calc_compensations),
        has_opa,
        is_ortho,
        bool(compute_cam_grad),
        visible_only,
        defer_activation_bwd,
        tile_count_spec,
    )
    rad, m2d, dep, con, cmp_ = op_out[:5]
    dense_out = (
        rad.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        dep.reshape(*out_prefix),
        con.reshape(*out_prefix, 3),
        cmp_.reshape(*out_prefix) if calc_compensations or defer_activation_bwd else None,
    )
    if tile_count_spec is not None:
        # (..., tile counts, visibility words): see ``_proj_3dgs_fwd_pallas``.
        return (
            *dense_out,
            op_out[5].reshape(*out_prefix),
            op_out[6].reshape(*out_prefix[:-1], cdiv(N, 32)),
        )
    return dense_out


# ===========================================================================
# 2. 2DGS Surfel Projection
# ===========================================================================


def _proj_2dgs_fwd_pallas(
    m_f: Array,
    q_f: Array,
    s_f: Array,
    vm_f: Array,
    k_f: Array,
    *,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    packed_mode: int = 0,
    slots_1d: Array | None = None,
    nnz: int = 0,
    ell_opa_1d: Array | None = None,
    ell_include_lp_pad: bool = True,
    visible_only: bool = False,
    emit_words: bool = False,
    fuse_activations: bool = False,
    tile_count_spec: tuple[int, int, int] | tuple[int, int, int, bool] | None = None,
):
    """Dense or packed 2DGS projection.

    Dense only: ``visible_only`` leaves culled rows unwritten except for radii (and fused tile
    counts), ``emit_words`` appends one visibility word per 32 rows of each camera as the last
    output, ``fuse_activations`` activates raw log-scales and logit-opacities inline and emits
    the activated opacities, and ``tile_count_spec = (tile_size, tile_width, tile_height)``
    fuses 2DGS AccuTile + low-pass disk tile counting.
    """
    n_total = B * C * N
    block = 128
    assert packed_mode == 0 or not (visible_only or emit_words or fuse_activations)
    assert (not fuse_activations) or (packed_mode == 0 and ell_opa_1d is not None)
    assert (tile_count_spec is None) or (packed_mode == 0 and ell_opa_1d is not None)
    n_vis_words = cdiv(N, 32)
    has_ell_opa = packed_mode == 0 and ell_opa_1d is not None
    has_tc = tile_count_spec is not None
    slots_arg = jnp.zeros((1,), dtype=jnp.int32) if slots_1d is None else slots_1d
    eopa_arg = ell_opa_1d if has_ell_opa else jnp.zeros((1,), dtype=jnp.float32)
    store_ell_fn = None
    if has_ell_opa:
        from .isect import _mlir_store_2dgs_ell_conic as store_ell_fn
    tc_spec_4 = (
        (
            tile_count_spec[0],
            tile_count_spec[1],
            tile_count_spec[2],
            float(FILTER_INV_SQUARE_2DGS),
            bool(tile_count_spec[3]) if len(tile_count_spec) > 3 else False,
        )
        if tile_count_spec is not None
        else None
    )

    def kernel(*k_args):
        m_ref, q_ref, s_ref, vm_ref, k_ref, sl_ref, eop_ref = k_args[:7]
        out_refs = k_args[7:]
        bc_arg = mgpu_program_id(0)
        nb_arg = mgpu_program_id(1)

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * 7),
                *((_REF_WO,) * len(out_refs)),
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_fwd_2dgs_proj(ctx, *ir_args):
            del ctx
            m_ir, q_ir, s_ir, vm_ir, k_ir, sl_ir, eop_ir = ir_args[:7]
            o_irs = ir_args[7:-2]
            bc = _extract_splat(ir_args[-2])
            nb = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i8 = ir.IntegerType.get_signless(8)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            n_i32 = arith.addi(arith.muli(nb, arith.constant(i32, block)), tid_i32)
            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c3_i32 = arith.constant(i32, 3)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c0_f = arith.constant(f32, 0.0)
            c1_f = arith.constant(f32, 1.0)
            cm1_f = arith.constant(f32, -1.0)
            c2_f = arith.constant(f32, 2.0)

            def _dot3(a0, a1, a2, b0, b1, b2):
                return math_d.fma(a0, b0, math_d.fma(a1, b1, arith.mulf(a2, b2)))

            if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, n_i32, arith.constant(i32, N)))
            with contextlib.ExitStack() as in_stack:
                in_stack.enter_context(ir.InsertionPoint(if_in.then_block))
                in_stack.callback(scf.yield_, [])
                c_C = arith.constant(i32, C)
                c_N = arith.constant(i32, N)
                idx_i32 = arith.addi(arith.muli(bc, c_N), n_i32)
                idx_v = arith.index_cast(idx_ty, idx_i32)
                if packed_mode == 2:
                    c0_idx_l = arith.constant(idx_ty, 0)
                    has_prev = arith.cmpi(arith.CmpIPredicate.ugt, idx_v, c0_idx_l)
                    prev_idx = arith.select(has_prev, arith.subi(idx_v, c1_idx), c0_idx_l)
                    cur_slot = memref_d.load(sl_ir, [idx_v])
                    prev_slot = arith.select(has_prev, memref_d.load(sl_ir, [prev_idx]), c0_i32)
                    is_new = arith.cmpi(arith.CmpIPredicate.sgt, cur_slot, prev_slot)
                    if_pv = scf.IfOp(is_new)
                    in_stack.enter_context(ir.InsertionPoint(if_pv.then_block))
                    in_stack.callback(scf.yield_, [])
                else:
                    cur_slot = c0_i32
                b_idx = c0_i32 if B == 1 else arith.divui(bc, c_C)
                bn_i32 = n_i32 if B == 1 else arith.addi(arith.muli(b_idx, c_N), n_i32)

                vb = arith.index_cast(idx_ty, arith.shli(bc, arith.constant(i32, 4)))

                def _lvm(j: int) -> ir.Value:
                    return memref_d.load(
                        vm_ir, [vb if j == 0 else arith.addi(vb, arith.constant(idx_ty, j))]
                    )

                R20, R21, R22, t2 = _lvm(8), _lvm(9), _lvm(10), _lvm(11)

                m_b = arith.index_cast(idx_ty, arith.muli(bn_i32, c3_i32))
                mx = memref_d.load(m_ir, [m_b])
                my = memref_d.load(m_ir, [arith.addi(m_b, c1_idx)])
                mz = memref_d.load(m_ir, [arith.addi(m_b, c2_idx)])
                mc2 = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))
                in_z = arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OGT, mc2, arith.constant(f32, near_plane)),
                    arith.cmpf(arith.CmpFPredicate.OLT, mc2, arith.constant(f32, far_plane)),
                )

                res_tys = [i1, i32, i32, f32, f32, *([f32] * 9), f32, f32, f32, f32]
                if_z = scf.IfOp(in_z, res_tys, has_else=True)
                with ir.InsertionPoint(if_z.then_block):
                    R00, R01, R02, t0 = _lvm(0), _lvm(1), _lvm(2), _lvm(3)
                    R10, R11, R12, t1 = _lvm(4), _lvm(5), _lvm(6), _lvm(7)
                    mc0 = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                    mc1 = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))

                    kb = arith.index_cast(idx_ty, arith.muli(bc, arith.constant(i32, 9)))

                    def _lk(j: int) -> ir.Value:
                        return memref_d.load(
                            k_ir, [kb if j == 0 else arith.addi(kb, arith.constant(idx_ty, j))]
                        )

                    k00, k01, k02 = _lk(0), _lk(1), _lk(2)
                    k10, k11, k12 = _lk(3), _lk(4), _lk(5)
                    k20, k21, k22 = _lk(6), _lk(7), _lk(8)
                    sx = memref_d.load(s_ir, [m_b])
                    sy = memref_d.load(s_ir, [arith.addi(m_b, c1_idx)])
                    if fuse_activations:
                        sx = math_d.exp(sx)
                        sy = math_d.exp(sy)
                        s_max = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, sx, sy), sx, sy)
                    else:
                        asx, asy = _ptx_abs(sx), _ptx_abs(sy)
                        s_max = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, asx, asy), asx, asy
                        )
                    spec2 = _mlir_rot_spec2_bound(R00, R01, R02, R10, R11, R12, R20, R21, R22, c1_f)
                    rs2 = arith.mulf(arith.mulf(s_max, s_max), spec2)
                    mc2_2 = arith.mulf(mc2, mc2)
                    is_pinhole_k = arith.andi(
                        arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OEQ, k01, c0_f),
                            arith.cmpf(arith.CmpFPredicate.OEQ, k10, c0_f),
                        ),
                        arith.andi(
                            arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OEQ, k20, c0_f),
                                arith.cmpf(arith.CmpFPredicate.OEQ, k21, c0_f),
                            ),
                            arith.cmpf(arith.CmpFPredicate.OEQ, k22, c1_f),
                        ),
                    )
                    can_sphere_cull = arith.andi(
                        is_pinhole_k,
                        arith.cmpf(
                            arith.CmpFPredicate.OLT,
                            arith.mulf(rs2, arith.constant(f32, 4.0)),
                            mc2_2,
                        ),
                    )
                    c_hmin = arith.constant(f32, 1e-4)
                    c_ext = arith.constant(f32, float(GAUSSIAN_EXTEND))
                    c_rc = arith.constant(f32, float(radius_clip))
                    if_sc = scf.IfOp(can_sphere_cull, [i1], has_else=True)
                    with ir.InsertionPoint(if_sc.then_block):
                        inv_z = _ptx_rcp_rn(mc2)
                        denom_d = arith.subf(mc2_2, rs2)
                        inv_dd = _ptx_rcp_rn(denom_d)
                        inv_dd2 = arith.mulf(inv_dd, inv_dd)
                        ak00, ak11 = _ptx_abs(k00), _ptx_abs(k11)
                        u0_p = math_d.fma(k00, arith.mulf(mc0, inv_z), k02)
                        v0_p = math_d.fma(k11, arith.mulf(mc1, inv_z), k12)
                        rs2_inv = arith.mulf(rs2, inv_dd)
                        sh_x = arith.mulf(
                            ak00,
                            arith.mulf(rs2_inv, arith.addf(c1_f, arith.mulf(_ptx_abs(mc0), inv_z))),
                        )
                        sh_y = arith.mulf(
                            ak11,
                            arith.mulf(rs2_inv, arith.addf(c1_f, arith.mulf(_ptx_abs(mc1), inv_z))),
                        )
                        hx_ub = arith.mulf(
                            arith.mulf(arith.mulf(k00, k00), rs2),
                            arith.mulf(math_d.fma(mc0, mc0, mc2_2), inv_dd2),
                        )
                        hy_ub = arith.mulf(
                            arith.mulf(arith.mulf(k11, k11), rs2),
                            arith.mulf(math_d.fma(mc1, mc1, mc2_2), inv_dd2),
                        )
                        c_ext_hi = arith.constant(f32, float(GAUSSIAN_EXTEND * 1.005))
                        rx_rad = math_d.fma(
                            c_ext_hi,
                            _ptx_sqrt_approx(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, hx_ub, c_hmin),
                                    hx_ub,
                                    c_hmin,
                                )
                            ),
                            c1_f,
                        )
                        ry_rad = math_d.fma(
                            c_ext_hi,
                            _ptx_sqrt_approx(
                                arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, hy_ub, c_hmin),
                                    hy_ub,
                                    c_hmin,
                                )
                            ),
                            c1_f,
                        )
                        rx_ub = arith.addf(sh_x, rx_rad)
                        ry_ub = arith.addf(sh_y, ry_rad)
                        keep = arith.andi(
                            arith.ori(
                                arith.cmpf(arith.CmpFPredicate.OGT, rx_rad, c_rc),
                                arith.cmpf(arith.CmpFPredicate.OGT, ry_rad, c_rc),
                            ),
                            arith.andi(
                                arith.andi(
                                    arith.cmpf(
                                        arith.CmpFPredicate.OGT, arith.addf(u0_p, rx_ub), c0_f
                                    ),
                                    arith.cmpf(
                                        arith.CmpFPredicate.OLT,
                                        arith.subf(u0_p, rx_ub),
                                        arith.constant(f32, float(width)),
                                    ),
                                ),
                                arith.andi(
                                    arith.cmpf(
                                        arith.CmpFPredicate.OGT, arith.addf(v0_p, ry_ub), c0_f
                                    ),
                                    arith.cmpf(
                                        arith.CmpFPredicate.OLT,
                                        arith.subf(v0_p, ry_ub),
                                        arith.constant(f32, float(height)),
                                    ),
                                ),
                            ),
                        )
                        scf.yield_([keep])
                    with ir.InsertionPoint(if_sc.else_block):
                        scf.yield_([arith.constant(i1, 1)])

                    keep_fr = if_sc.results[0]
                    if has_ell_opa:
                        if_op_chk = scf.IfOp(keep_fr, [i1, f32], has_else=True)
                        with ir.InsertionPoint(if_op_chk.then_block):
                            opa_loaded = memref_d.load(eop_ir, [arith.index_cast(idx_ty, bn_i32)])
                            if fuse_activations:
                                opa_loaded = _mlir_sigmoid(opa_loaded)
                            opa_ok = arith.cmpf(
                                arith.CmpFPredicate.OGE,
                                opa_loaded,
                                arith.constant(f32, float(ALPHA_THRESHOLD)),
                            )
                            scf.yield_([opa_ok, opa_loaded])
                        with ir.InsertionPoint(if_op_chk.else_block):
                            scf.yield_([c0_i1, c0_f])
                        keep_fr, opa_fr = if_op_chk.results[0], if_op_chk.results[1]
                    else:
                        opa_fr = c0_f
                    if_fr2 = scf.IfOp(keep_fr, res_tys, has_else=True)
                    with ir.InsertionPoint(if_fr2.then_block):
                        q_off_i64 = arith.shli(arith.extsi(i64, bn_i32), arith.constant(i64, 2))
                        qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, q_off_i64)
                        qn2 = math_d.fma(
                            qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz)))
                        )
                        c_qeps = arith.constant(f32, 1e-12)
                        q_inv = _ptx_rsqrt_approx(
                            arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, qn2, c_qeps), qn2, c_qeps
                            )
                        )
                        w = arith.mulf(qw, q_inv)
                        x = arith.mulf(qx, q_inv)
                        y = arith.mulf(qy, q_inv)
                        z = arith.mulf(qz, q_inv)
                        cm2_f = arith.constant(f32, -2.0)
                        r00 = math_d.fma(cm2_f, math_d.fma(y, y, arith.mulf(z, z)), c1_f)
                        r01 = arith.mulf(c2_f, math_d.fma(x, y, arith.negf(arith.mulf(w, z))))
                        r02 = arith.mulf(c2_f, math_d.fma(x, z, arith.mulf(w, y)))
                        r10 = arith.mulf(c2_f, math_d.fma(x, y, arith.mulf(w, z)))
                        r11 = math_d.fma(cm2_f, math_d.fma(x, x, arith.mulf(z, z)), c1_f)
                        r12 = arith.mulf(c2_f, math_d.fma(y, z, arith.negf(arith.mulf(w, x))))
                        r20 = arith.mulf(c2_f, math_d.fma(x, z, arith.negf(arith.mulf(w, y))))
                        r21 = arith.mulf(c2_f, math_d.fma(y, z, arith.mulf(w, x)))
                        r22 = math_d.fma(cm2_f, math_d.fma(x, x, arith.mulf(y, y)), c1_f)

                        w00, w01 = arith.mulf(r00, sx), arith.mulf(r01, sy)
                        w10, w11 = arith.mulf(r10, sx), arith.mulf(r11, sy)
                        w20, w21 = arith.mulf(r20, sx), arith.mulf(r21, sy)

                        u0 = _dot3(R00, R01, R02, w00, w10, w20)
                        u1 = _dot3(R10, R11, R12, w00, w10, w20)
                        u2 = _dot3(R20, R21, R22, w00, w10, w20)
                        v0 = _dot3(R00, R01, R02, w01, w11, w21)
                        v1 = _dot3(R10, R11, R12, w01, w11, w21)
                        v2 = _dot3(R20, R21, R22, w01, w11, w21)
                        n0 = _dot3(R00, R01, R02, r02, r12, r22)
                        n1 = _dot3(R10, R11, R12, r02, r12, r22)
                        n2 = _dot3(R20, R21, R22, r02, r12, r22)

                        dot_view = arith.negf(_dot3(n0, n1, n2, mc0, mc1, mc2))
                        sgn = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLE, dot_view, c0_f), cm1_f, c1_f
                        )
                        nor0, nor1, nor2 = (
                            arith.mulf(sgn, n0),
                            arith.mulf(sgn, n1),
                            arith.mulf(sgn, n2),
                        )

                        if_pk_k = scf.IfOp(is_pinhole_k, [f32] * 9, has_else=True)
                        with ir.InsertionPoint(if_pk_k.then_block):
                            scf.yield_(
                                [
                                    math_d.fma(k00, u0, arith.mulf(k02, u2)),
                                    math_d.fma(k00, v0, arith.mulf(k02, v2)),
                                    math_d.fma(k00, mc0, arith.mulf(k02, mc2)),
                                    math_d.fma(k11, u1, arith.mulf(k12, u2)),
                                    math_d.fma(k11, v1, arith.mulf(k12, v2)),
                                    math_d.fma(k11, mc1, arith.mulf(k12, mc2)),
                                    u2,
                                    v2,
                                    mc2,
                                ]
                            )
                        with ir.InsertionPoint(if_pk_k.else_block):
                            scf.yield_(
                                [
                                    _dot3(k00, k01, k02, u0, u1, u2),
                                    _dot3(k00, k01, k02, v0, v1, v2),
                                    _dot3(k00, k01, k02, mc0, mc1, mc2),
                                    _dot3(k10, k11, k12, u0, u1, u2),
                                    _dot3(k10, k11, k12, v0, v1, v2),
                                    _dot3(k10, k11, k12, mc0, mc1, mc2),
                                    _dot3(k20, k21, k22, u0, u1, u2),
                                    _dot3(k20, k21, k22, v0, v1, v2),
                                    _dot3(k20, k21, k22, mc0, mc1, mc2),
                                ]
                            )
                        M00, M01, M02, M10, M11, M12, M20, M21, M22 = list(if_pk_k.results)

                        d = math_d.fma(
                            M20, M20, math_d.fma(M21, M21, arith.negf(arith.mulf(M22, M22)))
                        )
                        d_ok = arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(d), c_qeps)
                        inv_d = arith.select(d_ok, _ptx_rcp_rn(arith.select(d_ok, d, c1_f)), c0_f)
                        mean_x = arith.mulf(
                            inv_d,
                            math_d.fma(
                                M00, M20, math_d.fma(M01, M21, arith.negf(arith.mulf(M02, M22)))
                            ),
                        )
                        mean_y = arith.mulf(
                            inv_d,
                            math_d.fma(
                                M10, M20, math_d.fma(M11, M21, arith.negf(arith.mulf(M12, M22)))
                            ),
                        )
                        qx_v = math_d.fma(
                            M00, M00, math_d.fma(M01, M01, arith.negf(arith.mulf(M02, M02)))
                        )
                        qy_v = math_d.fma(
                            M10, M10, math_d.fma(M11, M11, arith.negf(arith.mulf(M12, M12)))
                        )
                        hx = math_d.fma(mean_x, mean_x, arith.negf(arith.mulf(inv_d, qx_v)))
                        hy = math_d.fma(mean_y, mean_y, arith.negf(arith.mulf(inv_d, qy_v)))
                        rxf = math_d.ceil(
                            arith.mulf(
                                c_ext,
                                math_d.sqrt(
                                    arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, hx, c_hmin), hx, c_hmin
                                    )
                                ),
                            )
                        )
                        ryf = math_d.ceil(
                            arith.mulf(
                                c_ext,
                                math_d.sqrt(
                                    arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, hy, c_hmin), hy, c_hmin
                                    )
                                ),
                            )
                        )
                        valid_z = arith.andi(
                            d_ok,
                            arith.andi(
                                arith.ori(
                                    arith.cmpf(arith.CmpFPredicate.OGT, rxf, c_rc),
                                    arith.cmpf(arith.CmpFPredicate.OGT, ryf, c_rc),
                                ),
                                arith.andi(
                                    arith.andi(
                                        arith.cmpf(
                                            arith.CmpFPredicate.OGT, arith.addf(mean_x, rxf), c0_f
                                        ),
                                        arith.cmpf(
                                            arith.CmpFPredicate.OLT,
                                            arith.subf(mean_x, rxf),
                                            arith.constant(f32, float(width)),
                                        ),
                                    ),
                                    arith.andi(
                                        arith.cmpf(
                                            arith.CmpFPredicate.OGT, arith.addf(mean_y, ryf), c0_f
                                        ),
                                        arith.cmpf(
                                            arith.CmpFPredicate.OLT,
                                            arith.subf(mean_y, ryf),
                                            arith.constant(f32, float(height)),
                                        ),
                                    ),
                                ),
                            ),
                        )
                        scf.yield_(
                            [
                                valid_z,
                                arith.fptosi(i32, rxf),
                                arith.fptosi(i32, ryf),
                                mean_x,
                                mean_y,
                                M00,
                                M01,
                                M02,
                                M10,
                                M11,
                                M12,
                                M20,
                                M21,
                                M22,
                                nor0,
                                nor1,
                                nor2,
                                opa_fr,
                            ]
                        )
                    with ir.InsertionPoint(if_fr2.else_block):
                        scf.yield_([c0_i1, c0_i32, c0_i32, *([c0_f] * 15)])
                    scf.yield_(list(if_fr2.results))
                with ir.InsertionPoint(if_z.else_block):
                    scf.yield_([c0_i1, c0_i32, c0_i32, *([c0_f] * 15)])

                r_vals = list(if_z.results)
                valid_v, rx_i, ry_i, mean_x_v, mean_y_v = r_vals[:5]
                ms_v = r_vals[5:14]
                nor0_v, nor1_v, nor2_v, opa_v = r_vals[14:18]

                if packed_mode == 1:
                    memref_d.store(
                        arith.select(valid_v, arith.constant(i8, 1), arith.constant(i8, 0)),
                        o_irs[0],
                        [idx_v],
                    )
                elif packed_mode == 2:
                    o_bids, o_cids, o_gids, o_rad, o_m2d, o_dep, o_rt, o_nor = o_irs
                    slot_i32 = arith.subi(cur_slot, c1_i32)
                    slot_idx = arith.index_cast(idx_ty, slot_i32)
                    slot2_i64 = arith.shli(arith.extsi(i64, slot_i32), arith.constant(i64, 1))
                    c_idx_v = arith.subi(bc, arith.muli(b_idx, c_C))
                    memref_d.store(arith.select(valid_v, b_idx, c0_i32), o_bids, [slot_idx])
                    memref_d.store(arith.select(valid_v, c_idx_v, c0_i32), o_cids, [slot_idx])
                    memref_d.store(arith.select(valid_v, n_i32, c0_i32), o_gids, [slot_idx])
                    _ptx_st_global_v2_i32(
                        arith.select(valid_v, rx_i, c0_i32),
                        arith.select(valid_v, ry_i, c0_i32),
                        o_rad,
                        slot2_i64,
                    )
                    _ptx_st_global_v2_f32(
                        arith.select(valid_v, mean_x_v, c0_f),
                        arith.select(valid_v, mean_y_v, c0_f),
                        o_m2d,
                        slot2_i64,
                    )
                    memref_d.store(arith.select(valid_v, mc2, c0_f), o_dep, [slot_idx])
                    s9 = arith.index_cast(idx_ty, arith.muli(slot_i32, arith.constant(i32, 9)))
                    for j in range(9):
                        memref_d.store(
                            arith.select(valid_v, ms_v[j], c0_f),
                            o_rt,
                            [s9 if j == 0 else arith.addi(s9, arith.constant(idx_ty, j))],
                        )
                    s3 = arith.index_cast(idx_ty, arith.muli(slot_i32, c3_i32))
                    memref_d.store(arith.select(valid_v, nor0_v, c0_f), o_nor, [s3])
                    memref_d.store(
                        arith.select(valid_v, nor1_v, c0_f), o_nor, [arith.addi(s3, c1_idx)]
                    )
                    memref_d.store(
                        arith.select(valid_v, nor2_v, c0_f), o_nor, [arith.addi(s3, c2_idx)]
                    )
                else:
                    o_dense = o_irs[:-1] if emit_words else o_irs
                    o_rad, o_m2d, o_dep, o_rt, o_nor = o_dense[:5]
                    o_idx = 5
                    if has_ell_opa:
                        o_em2, o_econ = o_dense[o_idx], o_dense[o_idx + 1]
                        o_idx += 2
                    else:
                        o_em2 = o_econ = None
                    if fuse_activations:
                        o_opa = o_dense[o_idx]
                        o_idx += 1
                    else:
                        o_opa = None
                    if has_tc:
                        o_cnt = o_dense[o_idx]
                    else:
                        o_cnt = None
                    if emit_words:
                        # Valid rows have rx, ry >= 1, so the bit is the consumers' radii test.
                        # Every lane with n < N gets here (block % 32 == 0: warps hold one camera).
                        c31_i32 = arith.constant(i32, 31)
                        w_row0 = arith.andi(n_i32, arith.constant(i32, ~31))
                        if N % 32 == 0:
                            member = arith.constant(i32, -1)
                        else:
                            n_valid = arith.subi(c_N, w_row0)
                            full_w = arith.cmpi(
                                arith.CmpIPredicate.sge, n_valid, arith.constant(i32, 32)
                            )
                            sh_v = arith.select(full_w, c0_i32, n_valid)
                            member = arith.select(
                                full_w,
                                arith.constant(i32, -1),
                                arith.subi(arith.shli(c1_i32, sh_v), c1_i32),
                            )
                        word = _ptx_vote_ballot_masked(valid_v, member)
                        if_l0 = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, arith.andi(tid_i32, c31_i32), c0_i32)
                        )
                        with ir.InsertionPoint(if_l0.then_block):
                            w_idx = arith.addi(
                                arith.muli(bc, arith.constant(i32, n_vis_words)),
                                arith.shrui(w_row0, arith.constant(i32, 5)),
                            )
                            memref_d.store(word, o_irs[-1], [arith.index_cast(idx_ty, w_idx)])
                            scf.yield_([])
                    i2_i64 = arith.shli(arith.extsi(i64, idx_i32), arith.constant(i64, 1))
                    i9 = arith.index_cast(idx_ty, arith.muli(idx_i32, arith.constant(i32, 9)))
                    i3 = arith.index_cast(idx_ty, arith.muli(idx_i32, c3_i32))
                    if_st = scf.IfOp(valid_v, has_else=True)
                    with ir.InsertionPoint(if_st.then_block):
                        _ptx_st_global_v2_i32(rx_i, ry_i, o_rad, i2_i64)
                        _ptx_st_global_v2_f32(mean_x_v, mean_y_v, o_m2d, i2_i64)
                        memref_d.store(mc2, o_dep, [idx_v])
                        for j in range(9):
                            memref_d.store(
                                ms_v[j],
                                o_rt,
                                [i9 if j == 0 else arith.addi(i9, arith.constant(idx_ty, j))],
                            )
                        memref_d.store(nor0_v, o_nor, [i3])
                        memref_d.store(nor1_v, o_nor, [arith.addi(i3, c1_idx)])
                        memref_d.store(nor2_v, o_nor, [arith.addi(i3, c2_idx)])
                        if fuse_activations:
                            assert o_opa is not None
                            memref_d.store(opa_v, o_opa, [idx_v])
                        if has_ell_opa:
                            assert (
                                store_ell_fn is not None
                                and o_em2 is not None
                                and o_econ is not None
                            )
                            tc_val = store_ell_fn(
                                mean_x_v,
                                mean_y_v,
                                rx_i,
                                ry_i,
                                ms_v,
                                opa_v,
                                o_em2,
                                o_econ,
                                i2_i64,
                                i3,
                                include_lp_pad=ell_include_lp_pad,
                                tile_count_spec=tc_spec_4,
                            )
                            if has_tc:
                                assert o_cnt is not None and tc_val is not None
                                memref_d.store(tc_val, o_cnt, [idx_v])
                        scf.yield_([])
                    with ir.InsertionPoint(if_st.else_block):
                        _ptx_st_global_v2_i32(c0_i32, c0_i32, o_rad, i2_i64)
                        if has_tc:
                            assert o_cnt is not None
                            memref_d.store(c0_i32, o_cnt, [idx_v])
                        if not visible_only:
                            _ptx_st_global_v2_f32(c0_f, c0_f, o_m2d, i2_i64)
                            memref_d.store(c0_f, o_dep, [idx_v])
                            for j in range(9):
                                memref_d.store(
                                    c0_f,
                                    o_rt,
                                    [i9 if j == 0 else arith.addi(i9, arith.constant(idx_ty, j))],
                                )
                            memref_d.store(c0_f, o_nor, [i3])
                            memref_d.store(c0_f, o_nor, [arith.addi(i3, c1_idx)])
                            memref_d.store(c0_f, o_nor, [arith.addi(i3, c2_idx)])
                            if fuse_activations:
                                assert o_opa is not None
                                memref_d.store(c0_f, o_opa, [idx_v])
                            if has_ell_opa:
                                assert o_em2 is not None and o_econ is not None
                                _ptx_st_global_v2_f32(c0_f, c0_f, o_em2, i2_i64)
                                memref_d.store(c0_f, o_econ, [i3])
                                memref_d.store(c0_f, o_econ, [arith.addi(i3, c1_idx)])
                                memref_d.store(c0_f, o_econ, [arith.addi(i3, c2_idx)])
                        scf.yield_([])

        _run_fwd_2dgs_proj(
            m_ref, q_ref, s_ref, vm_ref, k_ref, sl_ref, eop_ref, *out_refs, bc_arg, nb_arg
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
            jax.ShapeDtypeStruct((nnz * 9,), jnp.float32),
            jax.ShapeDtypeStruct((nnz * 3,), jnp.float32),
        )
    else:
        out_shape = (
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 9,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
        ) + (
            (
                jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
                jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
            )
            if has_ell_opa
            else ()
        )
        if fuse_activations:
            out_shape += (jax.ShapeDtypeStruct((n_total,), jnp.float32),)
        if has_tc:
            out_shape += (jax.ShapeDtypeStruct((n_total,), jnp.int32),)
        if emit_words:
            out_shape += (jax.ShapeDtypeStruct((B * C * n_vis_words,), jnp.int32),)

    return mgpu_call(
        kernel,
        out_shape=out_shape,
        grid=(B * C, cdiv(N, block)),
        pdl_wait=True,
        pdl_launch=True,
    )(m_f, q_f, s_f, vm_f, k_f, slots_arg, eopa_arg)


def _proj_2dgs_bwd_pallas(
    m_f: Array,
    q_f: Array,
    s_f: Array,
    vm_f: Array,
    k_f: Array,
    rad_f: Array,
    rt_f: Array,
    m2d_f: Array,
    v_m2d_f: Array,
    v_dep_f: Array,
    v_rt_f: Array,
    v_nor_f: Array,
    *,
    B: int,
    C: int,
    N: int,
    compute_cam_grad: bool = True,
    packed_ids: tuple[Array, Array, Array] | None = None,
    nnz: int = 0,
    has_m2d_grad: bool = True,
    has_dep_grad: bool = True,
    has_rt_grad: bool = True,
    has_nor_grad: bool = True,
    vis_words_1d: Array | None = None,
    visible_only: bool = False,
    fuse_activations: bool = False,
    adam: tuple[tuple[Array, Array, Array, Array], Array, Array, float, float, float] | None = None,
    scale_reg: float = 0.0,
):
    """2DGS projection pullback to means, quaternions, scales (and optionally the viewmats).

    ``vis_words_1d`` (the dense projection's visibility words) replaces the radii read.
    ``visible_only`` (one dense camera) leaves the gradients of culled rows unwritten, for a
    consumer that reads only visible rows.
    With ``adam = (moments, lrs, n_active, b1, b2, eps)`` (one camera, ``visible_only``,
    ``fuse_activations``), updates ``quats`` and ``scales`` and their moments in place instead
    of writing ``gq`` and ``gs``.
    """
    bn_count = max(B * N, 1)
    bc_count = max(B * C, 1)
    is_packed = packed_ids is not None
    single_cam = (C == 1) and (not is_packed)
    use_smem_cam = compute_cam_grad and (not is_packed)
    use_words = vis_words_1d is not None
    assert not (use_words and is_packed)
    visible_only = visible_only and single_cam
    if use_words:
        assert vis_words_1d is not None
        rad_f = vis_words_1d
    block = 128

    fuse_adam = adam is not None
    out_specs: list[tuple[str, int]] = [
        ("gm", bn_count * 3),
        ("gq", bn_count * 4),
        ("gs", bn_count * 3),
    ]
    if compute_cam_grad:
        out_specs.append(("gvm", bc_count * 16))
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)
    b_ids_a, c_ids_a, g_ids_a = packed_ids if packed_ids is not None else (d_i32, d_i32, d_i32)
    alias_gm_vnor = bool(fuse_adam and has_nor_grad and int(v_nor_f.size) == bn_count * 3)
    if adam is not None:
        assert B == 1 and single_cam and visible_only and fuse_activations and not compute_cam_grad
        moments, lrs, n_active, b1, b2, eps = adam
        out_specs.extend(
            (name, int(x.size)) for name, x in zip(("mq", "vq", "ms", "vs"), moments, strict=True)
        )
        # One thread owns each row. Read aliased parameters/v_nor only via the RW refs.
        if alias_gm_vnor:
            state_inputs: tuple[Array, ...] = (
                v_nor_f,
                q_f,
                s_f,
                *(x.reshape(-1) for x in moments),
            )
            alias_indices = list(range(len(out_specs)))
            v_nor_f = jnp.zeros((1,), dtype=jnp.float32)
        else:
            state_inputs = (
                q_f,
                s_f,
                *(x.reshape(-1) for x in moments),
            )
            alias_indices = list(range(1, len(out_specs)))
        q_f = s_f = jnp.zeros((1,), dtype=jnp.float32)
        adam_inputs: tuple[Array, ...] = (lrs, n_active.reshape(1))
    else:
        adam_inputs = ()
        # Non-empty dense grids unconditionally overwrite every CTA's 12 gvm slots.
        gvm_needs_zero = is_packed or (B * C == 0) or (N == 0)
        alias_indices = [
            i
            for i, (name, _) in enumerate(out_specs)
            if ((name == "gvm" and gvm_needs_zero) or not single_cam)
        ]
        state_inputs = (
            mgpu_zero_buffers([out_specs[i][1] for i in alias_indices]) if alias_indices else ()
        )
    ro_args = (
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        rad_f,
        rt_f,
        m2d_f,
        v_m2d_f,
        v_dep_f,
        v_rt_f,
        v_nor_f,
        b_ids_a,
        c_ids_a,
        g_ids_a,
        *adam_inputs,
    )
    n_ro = len(ro_args)
    n_out = len(out_specs)
    n_state = len(state_inputs)
    aliases = {n_ro + k: out_i for k, out_i in enumerate(alias_indices)} if alias_indices else None

    aliased_out_set = set(alias_indices)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_state : n_ro + n_state + n_out]
        s_cam_refs = k_args[n_ro + n_state + n_out :]
        bc_arg = mgpu_program_id(0)
        nb_arg = mgpu_program_id(1)
        out_arg_types = tuple(_REF_RW if i in aliased_out_set else _REF_WO for i in range(n_out))

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_ro),
                *out_arg_types,
                *((_REF_RW,) * len(s_cam_refs)),
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_bwd_2dgs_proj(ctx, *ir_args):
            del ctx
            (
                m_ir,
                q_ir,
                s_ir,
                vm_ir,
                k_ir,
                rad_ir,
                rt_ir,
                m2d_ir,
                vm2d_ir,
                vdep_ir,
                vrt_ir,
                vnor_ir,
                bids_ir,
                cids_ir,
                gids_ir,
                *adam_refs,
            ) = ir_args[:n_ro]
            o_irs = ir_args[n_ro : n_ro + n_out]
            out_map = {name: ref for (name, _), ref in zip(out_specs, o_irs, strict=True)}
            gm_ir, gq_ir, gs_ir = out_map["gm"], out_map["gq"], out_map["gs"]
            gvm_ir = out_map.get("gvm")
            if fuse_adam:
                lr_ir, active_ir = adam_refs
                q_ir, s_ir = gq_ir, gs_ir
                if alias_gm_vnor:
                    vnor_ir = gm_ir
            scam_ir = ir_args[n_ro + n_out] if use_smem_cam else None
            bc_blk = _extract_splat(ir_args[-2])
            nb_blk = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c3_i32 = arith.constant(i32, 3)
            c4_i32 = arith.constant(i32, 4)
            c9_i32 = arith.constant(i32, 9)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c0_f = arith.constant(f32, 0.0)
            c1_f = arith.constant(f32, 1.0)
            cm1_f = arith.constant(f32, -1.0)
            c2_f = arith.constant(f32, 2.0)
            cm2_f = arith.constant(f32, -2.0)
            c_C = arith.constant(i32, C)
            c_N = arith.constant(i32, N)

            def _dot3(a0, a1, a2, b0, b1, b2):
                return math_d.fma(a0, b0, math_d.fma(a1, b1, arith.mulf(a2, b2)))

            if is_packed:
                idx_i32 = arith.addi(arith.muli(nb_blk, arith.constant(i32, block)), tid_i32)
                in_b = arith.cmpi(arith.CmpIPredicate.slt, idx_i32, arith.constant(i32, nnz))
                idx_v = arith.index_cast(idx_ty, idx_i32)
                if_pk = scf.IfOp(in_b, [i1, i32, i32], has_else=True)
                with ir.InsertionPoint(if_pk.then_block):
                    r_b = arith.index_cast(idx_ty, arith.shli(idx_i32, c1_i32))
                    rx = memref_d.load(rad_ir, [r_b])
                    ry = memref_d.load(rad_ir, [arith.addi(r_b, c1_idx)])
                    ok_r = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                    )
                    bi = memref_d.load(bids_ir, [idx_v])
                    ci = memref_d.load(cids_ir, [idx_v])
                    gi = memref_d.load(gids_ir, [idx_v])
                    scf.yield_(
                        [
                            ok_r,
                            arith.addi(arith.muli(bi, c_C), ci),
                            arith.addi(arith.muli(bi, c_N), gi),
                        ]
                    )
                with ir.InsertionPoint(if_pk.else_block):
                    scf.yield_([c0_i1, c0_i32, c0_i32])
                act_v, bc_v, bn_i32 = if_pk.results[0], if_pk.results[1], if_pk.results[2]
            else:
                n_i32 = arith.addi(arith.muli(nb_blk, arith.constant(i32, block)), tid_i32)
                if fuse_adam:
                    n_act_v = memref_d.load(active_ir, [arith.constant(idx_ty, 0)])
                    n_lim = arith.minsi(n_act_v, c_N)
                    s_reg_c = (
                        arith.mulf(
                            arith.constant(f32, float(scale_reg) / 3.0),
                            _ptx_rcp_rn(
                                arith.sitofp(f32, arith.maxsi(n_act_v, c1_i32)),
                            ),
                        )
                        if scale_reg > 0.0
                        else None
                    )
                else:
                    n_lim = c_N
                    s_reg_c = None
                in_b = arith.cmpi(arith.CmpIPredicate.slt, n_i32, n_lim)
                bc_v = bc_blk
                b_idx = c0_i32 if B == 1 else arith.divui(bc_blk, c_C)
                idx_i32 = arith.addi(arith.muli(bc_blk, c_N), n_i32)
                bn_i32 = n_i32 if B == 1 else arith.addi(arith.muli(b_idx, c_N), n_i32)
                idx_v = arith.index_cast(idx_ty, idx_i32)
                if_chk = scf.IfOp(in_b, [i1], has_else=True)
                with ir.InsertionPoint(if_chk.then_block):
                    if use_words:
                        w_idx = arith.addi(
                            arith.muli(bc_blk, arith.constant(i32, cdiv(N, 32))),
                            arith.shrui(n_i32, arith.constant(i32, 5)),
                        )
                        word = memref_d.load(rad_ir, [arith.index_cast(idx_ty, w_idx)])
                        bit = arith.andi(
                            arith.shrui(word, arith.andi(n_i32, arith.constant(i32, 31))),
                            c1_i32,
                        )
                        scf.yield_([arith.cmpi(arith.CmpIPredicate.ne, bit, c0_i32)])
                    else:
                        r_b = arith.index_cast(idx_ty, arith.shli(idx_i32, c1_i32))
                        rx = memref_d.load(rad_ir, [r_b])
                        ry = memref_d.load(rad_ir, [arith.addi(r_b, c1_idx)])
                        scf.yield_(
                            [
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                                )
                            ]
                        )
                with ir.InsertionPoint(if_chk.else_block):
                    scf.yield_([c0_i1])
                act_v = if_chk.results[0]
            vis_row = act_v

            # Load cotangents first and skip occluded/zero-gradient surfels before heavy math.
            cot2_tys = [i1] + [f32] * 15
            if_c2 = scf.IfOp(act_v, cot2_tys, has_else=True)
            with ir.InsertionPoint(if_c2.then_block):
                if has_rt_grad:
                    rb_c = arith.index_cast(idx_ty, arith.muli(idx_i32, c9_i32))
                    vMs_c = [
                        memref_d.load(
                            vrt_ir,
                            [rb_c if j == 0 else arith.addi(rb_c, arith.constant(idx_ty, j))],
                        )
                        for j in range(9)
                    ]
                else:
                    vMs_c = [c0_f] * 9
                if has_m2d_grad:
                    i2_c = arith.shli(arith.extsi(i64, idx_i32), arith.constant(i64, 1))
                    vmx_c, vmy_c = _ptx_ld_global_v2_f32(vm2d_ir, i2_c)
                else:
                    vmx_c = vmy_c = c0_f
                vdep_c = memref_d.load(vdep_ir, [idx_v]) if has_dep_grad else c0_f
                if has_nor_grad:
                    i3_c = arith.index_cast(idx_ty, arith.muli(idx_i32, c3_i32))
                    vn0_c = memref_d.load(vnor_ir, [i3_c])
                    vn1_c = memref_d.load(vnor_ir, [arith.addi(i3_c, c1_idx)])
                    vn2_c = memref_d.load(vnor_ir, [arith.addi(i3_c, c2_idx)])
                else:
                    vn0_c = vn1_c = vn2_c = c0_f
                cmag2 = c0_f
                if has_rt_grad:
                    for v_el in vMs_c:
                        cmag2 = arith.addf(cmag2, _ptx_abs(v_el))
                if has_m2d_grad:
                    cmag2 = arith.addf(cmag2, arith.addf(_ptx_abs(vmx_c), _ptx_abs(vmy_c)))
                if has_dep_grad:
                    cmag2 = arith.addf(cmag2, _ptx_abs(vdep_c))
                if has_nor_grad:
                    cmag2 = arith.addf(
                        cmag2,
                        arith.addf(_ptx_abs(vn0_c), arith.addf(_ptx_abs(vn1_c), _ptx_abs(vn2_c))),
                    )
                has_g2 = arith.cmpf(arith.CmpFPredicate.OGT, cmag2, c0_f)
                scf.yield_([has_g2, *vMs_c, vmx_c, vmy_c, vdep_c, vn0_c, vn1_c, vn2_c])
            with ir.InsertionPoint(if_c2.else_block):
                scf.yield_([c0_i1] + [c0_f] * 15)
            c2_res = list(if_c2.results)
            act_v = c2_res[0]
            vM00, vM01, vM02, vM10, vM11, vM12, vM20, vM21, vM22 = c2_res[1:10]
            vmx, vmy, vdep_in, vn0_in, vn1_in, vn2_in = c2_res[10:16]

            act_tys = [f32] * 12 if use_smem_cam else ([f32] * 7 if fuse_adam else [])
            if_act = scf.IfOp(act_v, act_tys, has_else=(single_cam or use_smem_cam))
            with ir.InsertionPoint(if_act.then_block):
                vb_i32 = arith.shli(bc_v, c4_i32)
                vb_idx = arith.index_cast(idx_ty, vb_i32)

                def _lvm(j: int) -> ir.Value:
                    return memref_d.load(
                        vm_ir, [vb_idx if j == 0 else arith.addi(vb_idx, arith.constant(idx_ty, j))]
                    )

                R00, R01, R02, t0 = _lvm(0), _lvm(1), _lvm(2), _lvm(3)
                R10, R11, R12, t1 = _lvm(4), _lvm(5), _lvm(6), _lvm(7)
                R20, R21, R22, t2 = _lvm(8), _lvm(9), _lvm(10), _lvm(11)

                bn3_i32 = arith.muli(bn_i32, c3_i32)
                bn3 = arith.index_cast(idx_ty, bn3_i32)
                mx = memref_d.load(m_ir, [bn3])
                my = memref_d.load(m_ir, [arith.addi(bn3, c1_idx)])
                mz = memref_d.load(m_ir, [arith.addi(bn3, c2_idx)])
                mc0 = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                mc1 = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))
                mc2 = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))

                q_off_i64 = arith.shli(arith.extsi(i64, bn_i32), arith.constant(i64, 2))
                qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, q_off_i64)
                qn2 = math_d.fma(qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz))))
                c_eps = arith.constant(f32, 1e-12)
                q_inv = _ptx_rsqrt_approx(
                    arith.select(arith.cmpf(arith.CmpFPredicate.OGT, qn2, c_eps), qn2, c_eps)
                )
                w = arith.mulf(qw, q_inv)
                x = arith.mulf(qx, q_inv)
                y = arith.mulf(qy, q_inv)
                z = arith.mulf(qz, q_inv)
                rq00 = math_d.fma(cm2_f, math_d.fma(y, y, arith.mulf(z, z)), c1_f)
                rq01 = arith.mulf(c2_f, math_d.fma(x, y, arith.negf(arith.mulf(w, z))))
                rq02 = arith.mulf(c2_f, math_d.fma(x, z, arith.mulf(w, y)))
                rq10 = arith.mulf(c2_f, math_d.fma(x, y, arith.mulf(w, z)))
                rq11 = math_d.fma(cm2_f, math_d.fma(x, x, arith.mulf(z, z)), c1_f)
                rq12 = arith.mulf(c2_f, math_d.fma(y, z, arith.negf(arith.mulf(w, x))))
                rq20 = arith.mulf(c2_f, math_d.fma(x, z, arith.negf(arith.mulf(w, y))))
                rq21 = arith.mulf(c2_f, math_d.fma(y, z, arith.mulf(w, x)))
                rq22 = math_d.fma(cm2_f, math_d.fma(x, x, arith.mulf(y, y)), c1_f)

                sx = memref_d.load(s_ir, [bn3])
                sy = memref_d.load(s_ir, [arith.addi(bn3, c1_idx)])
                if fuse_activations:
                    sx = math_d.exp(sx)
                    sy = math_d.exp(sy)
                n0 = _dot3(R00, R01, R02, rq02, rq12, rq22)
                n1 = _dot3(R10, R11, R12, rq02, rq12, rq22)
                n2 = _dot3(R20, R21, R22, rq02, rq12, rq22)
                dot_view = arith.negf(_dot3(n0, n1, n2, mc0, mc1, mc2))
                sgn = arith.select(arith.cmpf(arith.CmpFPredicate.OLE, dot_view, c0_f), cm1_f, c1_f)

                rb = arith.index_cast(idx_ty, arith.muli(idx_i32, c9_i32))
                Ms = [
                    memref_d.load(
                        rt_ir, [rb if j == 0 else arith.addi(rb, arith.constant(idx_ty, j))]
                    )
                    for j in range(9)
                ]
                M00, M01, M02, M10, M11, M12, M20, M21, M22 = Ms

                i2_i64 = arith.shli(arith.extsi(i64, idx_i32), arith.constant(i64, 1))
                mean_x, mean_y = _ptx_ld_global_v2_f32(m2d_ir, i2_i64)

                d = math_d.fma(M20, M20, math_d.fma(M21, M21, arith.negf(arith.mulf(M22, M22))))
                d_ok = arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(d), c_eps)
                inv_d = arith.select(d_ok, _ptx_rcp_rn(arith.select(d_ok, d, c1_f)), c0_f)
                ninv_d = arith.negf(inv_d)
                vmx_id = arith.mulf(vmx, inv_d)
                vmy_id = arith.mulf(vmy, inv_d)
                vM00 = math_d.fma(vmx_id, M20, vM00)
                vM01 = math_d.fma(vmx_id, M21, vM01)
                vM02 = math_d.fma(arith.negf(vmx_id), M22, vM02)
                vM10 = math_d.fma(vmy_id, M20, vM10)
                vM11 = math_d.fma(vmy_id, M21, vM11)
                vM12 = math_d.fma(arith.negf(vmy_id), M22, vM12)
                m2_mx = arith.mulf(cm2_f, mean_x)
                m2_my = arith.mulf(cm2_f, mean_y)
                vM20 = math_d.fma(
                    inv_d,
                    math_d.fma(
                        vmx,
                        math_d.fma(m2_mx, M20, M00),
                        arith.mulf(vmy, math_d.fma(m2_my, M20, M10)),
                    ),
                    vM20,
                )
                vM21 = math_d.fma(
                    inv_d,
                    math_d.fma(
                        vmx,
                        math_d.fma(m2_mx, M21, M01),
                        arith.mulf(vmy, math_d.fma(m2_my, M21, M11)),
                    ),
                    vM21,
                )
                vM22 = math_d.fma(
                    ninv_d,
                    math_d.fma(
                        vmx,
                        math_d.fma(m2_mx, M22, M02),
                        arith.mulf(vmy, math_d.fma(m2_my, M22, M12)),
                    ),
                    vM22,
                )

                kb = arith.index_cast(idx_ty, arith.muli(bc_v, c9_i32))

                def _lk(j: int) -> ir.Value:
                    return memref_d.load(
                        k_ir, [kb if j == 0 else arith.addi(kb, arith.constant(idx_ty, j))]
                    )

                k00, k01, k02 = _lk(0), _lk(1), _lk(2)
                k10, k11, k12 = _lk(3), _lk(4), _lk(5)
                k20, k21, k22 = _lk(6), _lk(7), _lk(8)

                vu0 = _dot3(k00, k10, k20, vM00, vM10, vM20)
                vu1 = _dot3(k01, k11, k21, vM00, vM10, vM20)
                vu2 = _dot3(k02, k12, k22, vM00, vM10, vM20)
                vv0 = _dot3(k00, k10, k20, vM01, vM11, vM21)
                vv1 = _dot3(k01, k11, k21, vM01, vM11, vM21)
                vv2 = _dot3(k02, k12, k22, vM01, vM11, vM21)
                vmc0 = _dot3(k00, k10, k20, vM02, vM12, vM22)
                vmc1 = _dot3(k01, k11, k21, vM02, vM12, vM22)
                vmc2 = (
                    arith.addf(_dot3(k02, k12, k22, vM02, vM12, vM22), vdep_in)
                    if has_dep_grad
                    else _dot3(k02, k12, k22, vM02, vM12, vM22)
                )

                vn0 = arith.mulf(sgn, vn0_in) if has_nor_grad else c0_f
                vn1 = arith.mulf(sgn, vn1_in) if has_nor_grad else c0_f
                vn2 = arith.mulf(sgn, vn2_in) if has_nor_grad else c0_f

                gmx = _dot3(R00, R10, R20, vmc0, vmc1, vmc2)
                gmy = _dot3(R01, R11, R21, vmc0, vmc1, vmc2)
                gmz = _dot3(R02, R12, R22, vmc0, vmc1, vmc2)

                vw00 = _dot3(R00, R10, R20, vu0, vu1, vu2)
                vw10 = _dot3(R01, R11, R21, vu0, vu1, vu2)
                vw20 = _dot3(R02, R12, R22, vu0, vu1, vu2)
                vw01 = _dot3(R00, R10, R20, vv0, vv1, vv2)
                vw11 = _dot3(R01, R11, R21, vv0, vv1, vv2)
                vw21 = _dot3(R02, R12, R22, vv0, vv1, vv2)
                vw02 = _dot3(R00, R10, R20, vn0, vn1, vn2)
                vw12 = _dot3(R01, R11, R21, vn0, vn1, vn2)
                vw22 = _dot3(R02, R12, R22, vn0, vn1, vn2)

                gsx = _dot3(vw00, vw10, vw20, rq00, rq10, rq20)
                gsy = _dot3(vw01, vw11, vw21, rq01, rq11, rq21)

                vr00, vr01, vr02 = arith.mulf(vw00, sx), arith.mulf(vw01, sy), vw02
                vr10, vr11, vr12 = arith.mulf(vw10, sx), arith.mulf(vw11, sy), vw12
                vr20, vr21, vr22 = arith.mulf(vw20, sx), arith.mulf(vw21, sy), vw22
                vw_q = arith.mulf(
                    c2_f,
                    arith.subf(_dot3(y, z, x, vr02, vr10, vr21), _dot3(z, x, y, vr01, vr12, vr20)),
                )
                vx_q = arith.mulf(
                    c2_f,
                    math_d.fma(
                        cm2_f,
                        arith.mulf(x, arith.addf(vr11, vr22)),
                        math_d.fma(
                            y,
                            arith.addf(vr01, vr10),
                            math_d.fma(
                                z,
                                arith.addf(vr02, vr20),
                                arith.mulf(w, arith.subf(vr21, vr12)),
                            ),
                        ),
                    ),
                )
                vy_q = arith.mulf(
                    c2_f,
                    math_d.fma(
                        cm2_f,
                        arith.mulf(y, arith.addf(vr00, vr22)),
                        math_d.fma(
                            x,
                            arith.addf(vr01, vr10),
                            math_d.fma(
                                z,
                                arith.addf(vr12, vr21),
                                arith.mulf(w, arith.subf(vr02, vr20)),
                            ),
                        ),
                    ),
                )
                vz_q = arith.mulf(
                    c2_f,
                    math_d.fma(
                        cm2_f,
                        arith.mulf(z, arith.addf(vr00, vr11)),
                        math_d.fma(
                            x,
                            arith.addf(vr02, vr20),
                            math_d.fma(
                                y,
                                arith.addf(vr12, vr21),
                                arith.mulf(w, arith.subf(vr10, vr01)),
                            ),
                        ),
                    ),
                )
                q_dot = arith.negf(
                    math_d.fma(
                        vw_q, w, math_d.fma(vx_q, x, math_d.fma(vy_q, y, arith.mulf(vz_q, z)))
                    )
                )
                gqw = arith.mulf(math_d.fma(q_dot, w, vw_q), q_inv)
                gqx = arith.mulf(math_d.fma(q_dot, x, vx_q), q_inv)
                gqy = arith.mulf(math_d.fma(q_dot, y, vy_q), q_inv)
                gqz = arith.mulf(math_d.fma(q_dot, z, vz_q), q_inv)

                if single_cam:
                    memref_d.store(gmx, gm_ir, [bn3])
                    memref_d.store(gmy, gm_ir, [arith.addi(bn3, c1_idx)])
                    memref_d.store(gmz, gm_ir, [arith.addi(bn3, c2_idx)])
                    if not fuse_adam:
                        _ptx_st_global_v4_f32(gqw, gqx, gqy, gqz, gq_ir, q_off_i64)
                        memref_d.store(gsx, gs_ir, [bn3])
                        memref_d.store(gsy, gs_ir, [arith.addi(bn3, c1_idx)])
                        memref_d.store(c0_f, gs_ir, [arith.addi(bn3, c2_idx)])
                else:
                    bn4_i32 = arith.shli(bn_i32, arith.constant(i32, 2))
                    _emit_atomic_add_elem(gm_ir, bn3_i32, gmx, True)
                    _emit_atomic_add_elem(gm_ir, arith.addi(bn3_i32, c1_i32), gmy, True)
                    _emit_atomic_add_elem(
                        gm_ir, arith.addi(bn3_i32, arith.constant(i32, 2)), gmz, True
                    )
                    _emit_atomic_add_elem(gq_ir, bn4_i32, gqw, True)
                    _emit_atomic_add_elem(gq_ir, arith.addi(bn4_i32, c1_i32), gqx, True)
                    _emit_atomic_add_elem(
                        gq_ir, arith.addi(bn4_i32, arith.constant(i32, 2)), gqy, True
                    )
                    _emit_atomic_add_elem(gq_ir, arith.addi(bn4_i32, c3_i32), gqz, True)
                    _emit_atomic_add_elem(gs_ir, bn3_i32, gsx, True)
                    _emit_atomic_add_elem(gs_ir, arith.addi(bn3_i32, c1_i32), gsy, True)

                if compute_cam_grad:
                    w00, w01 = arith.mulf(rq00, sx), arith.mulf(rq01, sy)
                    w10, w11 = arith.mulf(rq10, sx), arith.mulf(rq11, sy)
                    w20, w21 = arith.mulf(rq20, sx), arith.mulf(rq21, sy)

                    def _cam_r(vmc_c, vu_c, vv_c, vn_c, m_c, w_c0, w_c1, w_c2):
                        return math_d.fma(
                            vmc_c,
                            m_c,
                            math_d.fma(vu_c, w_c0, math_d.fma(vv_c, w_c1, arith.mulf(vn_c, w_c2))),
                        )

                    vr_vals = [
                        _cam_r(vmc0, vu0, vv0, vn0, mx, w00, w01, rq02),
                        _cam_r(vmc0, vu0, vv0, vn0, my, w10, w11, rq12),
                        _cam_r(vmc0, vu0, vv0, vn0, mz, w20, w21, rq22),
                        vmc0,
                        _cam_r(vmc1, vu1, vv1, vn1, mx, w00, w01, rq02),
                        _cam_r(vmc1, vu1, vv1, vn1, my, w10, w11, rq12),
                        _cam_r(vmc1, vu1, vv1, vn1, mz, w20, w21, rq22),
                        vmc1,
                        _cam_r(vmc2, vu2, vv2, vn2, mx, w00, w01, rq02),
                        _cam_r(vmc2, vu2, vv2, vn2, my, w10, w11, rq12),
                        _cam_r(vmc2, vu2, vv2, vn2, mz, w20, w21, rq22),
                        vmc2,
                    ]
                    if is_packed:
                        assert gvm_ir is not None
                        for ki in range(12):
                            _emit_atomic_add_elem(
                                gvm_ir,
                                vb_i32 if ki == 0 else arith.addi(vb_i32, arith.constant(i32, ki)),
                                vr_vals[ki],
                                True,
                            )
                        scf.yield_([])
                    else:
                        scf.yield_(vr_vals)
                elif fuse_adam:
                    if scale_reg == 0.0:
                        # Pass dL/d(log_s) directly so _emit_scales_adam skips exp(log_s).
                        scf.yield_(
                            [
                                gqw,
                                gqx,
                                gqy,
                                gqz,
                                arith.mulf(gsx, sx),
                                arith.mulf(gsy, sy),
                                c0_f,
                            ]
                        )
                    else:
                        scf.yield_([gqw, gqx, gqy, gqz, gsx, gsy, c0_f])
                else:
                    scf.yield_([])

            if single_cam or use_smem_cam:
                with ir.InsertionPoint(if_act.else_block):
                    if single_cam:
                        # Visible rows without cotangents still need zeros: SelectiveAdam can
                        # update them from historical moments.
                        if_zst = scf.IfOp(vis_row if visible_only else in_b)
                        with ir.InsertionPoint(if_zst.then_block):
                            bn3_z = arith.index_cast(idx_ty, arith.muli(bn_i32, c3_i32))
                            memref_d.store(c0_f, gm_ir, [bn3_z])
                            memref_d.store(c0_f, gm_ir, [arith.addi(bn3_z, c1_idx)])
                            memref_d.store(c0_f, gm_ir, [arith.addi(bn3_z, c2_idx)])
                            if not fuse_adam:
                                q_z_i64 = arith.shli(
                                    arith.extsi(i64, bn_i32), arith.constant(i64, 2)
                                )
                                _ptx_st_global_v4_f32(c0_f, c0_f, c0_f, c0_f, gq_ir, q_z_i64)
                                memref_d.store(c0_f, gs_ir, [bn3_z])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3_z, c1_idx)])
                                memref_d.store(c0_f, gs_ir, [arith.addi(bn3_z, c2_idx)])
                            scf.yield_([])
                    scf.yield_([c0_f] * len(act_tys))

            if fuse_adam:
                from .selective_adam import _mlir_adam_elem, _mlir_adam_vec

                coeffs = tuple(arith.constant(f32, x) for x in (b1, 1.0 - b1, b2, 1.0 - b2, eps))
                grads = tuple(if_act.results)

                def _emit_scales_adam() -> None:
                    lr_s = memref_d.load(lr_ir, [c1_idx])
                    bn3_a = arith.index_cast(idx_ty, arith.muli(bn_i32, c3_i32))
                    for i, g in enumerate(grads[4:]):
                        idx_s = bn3_a if i == 0 else arith.addi(bn3_a, arith.constant(idx_ty, i))
                        if s_reg_c is not None:
                            log_s = memref_d.load(s_ir, [idx_s])
                            gv_s = arith.mulf(arith.addf(g, s_reg_c), math_d.exp(log_s))
                            _mlir_adam_elem(
                                s_ir,
                                out_map["ms"],
                                out_map["vs"],
                                idx_s,
                                gv_s,
                                lr_s,
                                *coeffs,
                                pv_pre_val=log_s,
                            )
                        else:
                            _mlir_adam_elem(
                                s_ir,
                                out_map["ms"],
                                out_map["vs"],
                                idx_s,
                                g,
                                lr_s,
                                *coeffs,
                            )

                if_uq = scf.IfOp(vis_row)
                with ir.InsertionPoint(if_uq.then_block):
                    q_a_i64 = arith.shli(arith.extsi(i64, bn_i32), arith.constant(i64, 2))
                    _mlir_adam_vec(
                        q_ir,
                        out_map["mq"],
                        out_map["vq"],
                        q_a_i64,
                        grads[:4],
                        memref_d.load(lr_ir, [c2_idx]),
                        *coeffs,
                    )
                    if scale_reg == 0.0:
                        _emit_scales_adam()
                    scf.yield_([])
                if scale_reg > 0.0:
                    if_us = scf.IfOp(in_b)
                    with ir.InsertionPoint(if_us.then_block):
                        _emit_scales_adam()
                        scf.yield_([])

            if use_smem_cam:
                assert scam_ir is not None and gvm_ir is not None
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                level: list[ir.Value] = list(if_act.results) + [c0_f] * 4
                for step in range(5):
                    bit = 4 - step
                    delta = 1 << bit
                    if step < 4:
                        half = len(level) // 2
                        sh_l = (
                            lane_i32
                            if bit == 0
                            else arith.shrui(lane_i32, arith.constant(i32, bit))
                        )
                        upper = arith.cmpi(arith.CmpIPredicate.ne, arith.andi(sh_l, c1_i32), c0_i32)
                        merged: list[ir.Value] = []
                        for j in range(half):
                            a_v, b_v = level[j], level[j + half]
                            keep = arith.select(upper, b_v, a_v)
                            send = arith.select(upper, a_v, b_v)
                            merged.append(arith.addf(keep, _shfl_bfly(send, delta)))
                        level = merged
                    else:
                        level = [arith.addf(level[0], _shfl_bfly(level[0], delta))]
                k_i32 = arith.shrui(lane_i32, c1_i32)
                do_st = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane_i32, c1_i32), c0_i32),
                    arith.cmpi(arith.CmpIPredicate.slt, k_i32, arith.constant(i32, 12)),
                )
                if_st_c = scf.IfOp(do_st)
                with ir.InsertionPoint(if_st_c.then_block):
                    s_off = arith.addi(
                        arith.muli(arith.index_cast(idx_ty, warp_i32), arith.constant(idx_ty, 12)),
                        arith.index_cast(idx_ty, k_i32),
                    )
                    memref_d.store(level[0], scam_ir, [s_off])
                    scf.yield_([])
                gpu_d.barrier()
                if_fl = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, 12))
                )
                with ir.InsertionPoint(if_fl.then_block):
                    acc = memref_d.load(scam_ir, [tid])
                    for w_i in range(1, 4):
                        acc = arith.addf(
                            acc,
                            memref_d.load(
                                scam_ir, [arith.addi(arith.constant(idx_ty, w_i * 12), tid)]
                            ),
                        )
                    if_nz = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, acc, c0_f))
                    with ir.InsertionPoint(if_nz.then_block):
                        _emit_atomic_add_elem(
                            gvm_ir, arith.addi(arith.shli(bc_blk, c4_i32), tid_i32), acc, True
                        )
                        scf.yield_([])
                    scf.yield_([])

        _run_bwd_2dgs_proj(*ro_refs, *out_refs, *s_cam_refs, bc_arg, nb_arg)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for _, sz in out_specs),
        grid=(1, cdiv(nnz, block)) if is_packed else (B * C, cdiv(N, block)),
        input_output_aliases=aliases,
        scratch_types=(plgpu.SMEM((4 * 12,), jnp.float32),) if use_smem_cam else (),
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(*ro_args, *state_inputs)
    res_t = tuple(res) if isinstance(res, (tuple, list)) else (res,)
    if fuse_adam:
        return res_t
    out_vals = {name: arr for (name, _), arr in zip(out_specs, res_t, strict=True)}
    return (
        out_vals["gm"],
        out_vals["gq"],
        out_vals["gs"],
        out_vals.get("gvm", jnp.zeros((1,), dtype=jnp.float32)),
    )


def _projection_2dgs_adam_pallas(
    params: dict[str, Array],
    exp_avgs: dict[str, Array],
    exp_avg_sqs: dict[str, Array],
    viewmats: Array,
    Ks: Array,
    radii: Array,
    ray_transforms: Array,
    means2d: Array,
    g_means2d: Array,
    g_depths: Array,
    g_ray_transforms: Array,
    g_normals: Array,
    *,
    n_active: Array,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
    scale_reg: float = 0.0,
    vis_words: Array | None = None,
    has_dep_grad: bool = True,
    has_nor_grad: bool = True,
):
    """Trainer-only 2DGS projection pullback with fused quats/scales Adam."""
    n = params["means"].shape[0]
    moments = (exp_avgs["quats"], exp_avg_sqs["quats"], exp_avgs["scales"], exp_avg_sqs["scales"])
    dummy = jnp.zeros((1,), jnp.float32)
    gm, q, s, mq, vq, ms, vs = _proj_2dgs_bwd_pallas(
        params["means"].reshape(-1),
        params["quats"].reshape(-1),
        params["scales"].reshape(-1),
        viewmats.astype(jnp.float32).reshape(-1),
        Ks.astype(jnp.float32).reshape(-1),
        radii.reshape(-1),
        ray_transforms.reshape(-1),
        means2d.reshape(-1),
        g_means2d.reshape(-1),
        g_depths.reshape(-1) if has_dep_grad else dummy,
        g_ray_transforms.reshape(-1),
        g_normals.reshape(-1) if has_nor_grad else dummy,
        B=1,
        C=1,
        N=n,
        compute_cam_grad=False,
        has_m2d_grad=True,
        has_dep_grad=has_dep_grad,
        has_rt_grad=True,
        has_nor_grad=has_nor_grad,
        vis_words_1d=None if vis_words is None else vis_words.reshape(-1),
        visible_only=True,
        fuse_activations=True,
        adam=(moments, lrs.astype(jnp.float32), jnp.asarray(n_active, jnp.int32), b1, b2, eps),
        scale_reg=scale_reg,
    )
    return (
        gm.reshape(n, 3),
        {**params, "quats": q.reshape(n, 4), "scales": s.reshape(n, 3)},
        {**exp_avgs, "quats": mq.reshape(n, 4), "scales": ms.reshape(n, 3)},
        {**exp_avg_sqs, "quats": vq.reshape(n, 4), "scales": vs.reshape(n, 3)},
    )


@functools.partial(
    jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20)
)
@vary_outputs
def _proj_2dgs_pallas_op(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    op_f,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    compute_cam_grad: bool,
    has_ell_opa: bool,
    ell_include_lp_pad: bool,
    visible_only: bool,
    emit_words: bool,
    defer_activation_bwd: bool,
    tile_count_spec: tuple[int, int, int] | tuple[int, int, int, bool] | None,
):
    del compute_cam_grad
    return _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        ell_opa_1d=op_f if has_ell_opa else None,
        ell_include_lp_pad=ell_include_lp_pad,
        visible_only=visible_only,
        emit_words=emit_words,
        fuse_activations=defer_activation_bwd,
        tile_count_spec=tile_count_spec,
    )


def _proj_2dgs_pallas_fwd(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    op_f,
    B,
    C,
    N,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
    has_ell_opa,
    ell_include_lp_pad,
    visible_only,
    emit_words,
    defer_activation_bwd,
    tile_count_spec,
):
    del compute_cam_grad
    m_f, q_f, s_f, vm_f, k_f, op_f = (
        m_f.value,
        q_f.value,
        s_f.value,
        vm_f.value,
        k_f.value,
        op_f.value,
    )
    out = _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        ell_opa_1d=op_f if has_ell_opa else None,
        ell_include_lp_pad=ell_include_lp_pad,
        visible_only=visible_only,
        emit_words=emit_words,
        fuse_activations=defer_activation_bwd,
        tile_count_spec=tile_count_spec,
    )
    rad, m2d, _dep, rt, _nor = out[:5]
    # With words the backward reads its visibility from them, not from the radii.
    return out, (m_f, q_f, s_f, vm_f, k_f, out[-1] if emit_words else rad, rt, m2d)


def _proj_2dgs_pallas_bwd(
    B,
    C,
    N,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
    has_ell_opa,
    ell_include_lp_pad,
    visible_only,
    emit_words,
    defer_activation_bwd,
    tile_count_spec,
    res,
    cotangents,
):
    del width, height, near_plane, far_plane, radius_clip, ell_include_lp_pad, tile_count_spec
    m_f, q_f, s_f, vm_f, k_f, rad, rt, m2d = res
    _, v_m2d, v_dep, v_rt, v_nor = cotangents[:5]
    hm2d, vm2d_a = _unpack_cot_f32(v_m2d)
    hdep, vdep_a = _unpack_cot_f32(v_dep)
    hrt, vrt_a = _unpack_cot_f32(v_rt)
    hnor, vnor_a = _unpack_cot_f32(v_nor)
    gm, gq, gs, gvm = _proj_2dgs_bwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        rad,
        rt,
        m2d,
        vm2d_a,
        vdep_a,
        vrt_a,
        vnor_a,
        B=B,
        C=C,
        N=N,
        compute_cam_grad=compute_cam_grad,
        has_m2d_grad=hm2d,
        has_dep_grad=hdep,
        has_rt_grad=hrt,
        has_nor_grad=hnor,
        vis_words_1d=rad if emit_words else None,
        visible_only=visible_only,
        fuse_activations=defer_activation_bwd,
    )
    if defer_activation_bwd:
        hop, vop_a = _unpack_cot_f32(cotangents[7])
        g_op = vop_a if hop else jnp.broadcast_to(jnp.float32(0.0), (B * N,))
    else:
        g_op = jnp.broadcast_to(jnp.float32(0.0), (B * N,) if has_ell_opa else (1,))
    return (
        gm,
        gq,
        gs,
        gvm if compute_cam_grad else jnp.broadcast_to(jnp.float32(0.0), vm_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), k_f.shape),
        g_op,
    )


_proj_2dgs_pallas_op.defvjp(
    vma_fwd(_proj_2dgs_pallas_fwd), vma_bwd(_proj_2dgs_pallas_bwd), symbolic_zeros=True
)


@functools.partial(jax.custom_vjp, nondiff_argnums=(6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16))
@vary_outputs
def _proj_2dgs_packed_pallas_op(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    slots,
    B: int,
    C: int,
    N: int,
    nnz: int,
    width: int,
    height: int,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    compute_cam_grad: bool,
    padded: bool,
):
    del compute_cam_grad
    out = _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed_mode=2,
        slots_1d=slots,
        nnz=nnz,
    )
    return _mask_packed_flat(slots, nnz, out) if padded else out


def _proj_2dgs_packed_pallas_fwd(
    m_f,
    q_f,
    s_f,
    vm_f,
    k_f,
    slots,
    B,
    C,
    N,
    nnz,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
    padded,
):
    del compute_cam_grad
    m_f, q_f, s_f, vm_f, k_f, slots = (
        m_f.value,
        q_f.value,
        s_f.value,
        vm_f.value,
        k_f.value,
        slots.value,
    )
    out = _proj_2dgs_fwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        B=B,
        C=C,
        N=N,
        width=width,
        height=height,
        near_plane=near_plane,
        far_plane=far_plane,
        radius_clip=radius_clip,
        packed_mode=2,
        slots_1d=slots,
        nnz=nnz,
    )
    if padded:
        out = _mask_packed_flat(slots, nnz, out)
    b_ids, c_ids, g_ids, rad, m2d, _dep, rt, _nor = out
    return out, (m_f, q_f, s_f, vm_f, k_f, b_ids, c_ids, g_ids, rad, rt, m2d)


def _proj_2dgs_packed_pallas_bwd(
    B,
    C,
    N,
    nnz,
    width,
    height,
    near_plane,
    far_plane,
    radius_clip,
    compute_cam_grad,
    padded,
    res,
    cotangents,
):
    del width, height, near_plane, far_plane, radius_clip, padded
    m_f, q_f, s_f, vm_f, k_f, b_ids, c_ids, g_ids, rad, rt, m2d = res
    _, _, _, _, v_m2d, v_dep, v_rt, v_nor = cotangents
    hm2d, vm2d_a = _unpack_cot_f32(v_m2d)
    hdep, vdep_a = _unpack_cot_f32(v_dep)
    hrt, vrt_a = _unpack_cot_f32(v_rt)
    hnor, vnor_a = _unpack_cot_f32(v_nor)
    gm, gq, gs, gvm = _proj_2dgs_bwd_pallas(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        rad,
        rt,
        m2d,
        vm2d_a,
        vdep_a,
        vrt_a,
        vnor_a,
        B=B,
        C=C,
        N=N,
        compute_cam_grad=compute_cam_grad,
        packed_ids=(b_ids, c_ids, g_ids),
        nnz=nnz,
        has_m2d_grad=hm2d,
        has_dep_grad=hdep,
        has_rt_grad=hrt,
        has_nor_grad=hnor,
    )
    return (
        gm,
        gq,
        gs,
        gvm if compute_cam_grad else jnp.broadcast_to(jnp.float32(0.0), vm_f.shape),
        jnp.broadcast_to(jnp.float32(0.0), k_f.shape),
        None,
    )


_proj_2dgs_packed_pallas_op.defvjp(
    vma_fwd(_proj_2dgs_packed_pallas_fwd),
    vma_bwd(_proj_2dgs_packed_pallas_bwd),
    symbolic_zeros=True,
)


def fully_fused_projection_2dgs_pallas(
    means: Array,
    quats: Array,
    scales: Array,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    compute_cam_grad: bool = True,
    packed: bool = False,
    packed_slots: tuple[Array, int] | None = None,
    count_only: bool = False,
    ell_opacities: Array | None = None,
    ell_include_lp_pad: bool = True,
    visible_only: bool = False,
    vis_words: bool = False,
    defer_activation_bwd: bool = False,
    tile_count_spec: tuple[int, int, int] | tuple[int, int, int, bool] | None = None,
):
    """Pallas Mosaic GPU fused 2DGS projection (dense & packed) matching fully_fused_projection_2dgs_cute.

    Dense only (for the fused trainer): ``visible_only`` leaves the outputs of culled rows
    (and, with one camera, their gradients) unwritten except for radii and fused tile counts.
    ``vis_words`` appends visibility words (``int32``, shape ``(*batch_shape, C, ceil(N / 32))``).
    ``defer_activation_bwd`` fuses ``exp(scales)`` and ``sigmoid(ell_opacities)`` and appends
    the activated opacities; ``tile_count_spec = (tile_size, tile_width, tile_height)`` appends
    inline 2DGS AccuTile tile counts.
    """
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    if packed and (
        visible_only or vis_words or defer_activation_bwd or tile_count_spec is not None
    ):
        raise ValueError(
            "visible_only, vis_words, defer_activation_bwd and tile_count_spec need dense projection"
        )
    if defer_activation_bwd and (ell_opacities is None or C != 1):
        raise ValueError("defer_activation_bwd requires ell_opacities and single camera")
    if tile_count_spec is not None and ell_opacities is None:
        raise ValueError("tile_count_spec for 2DGS requires ell_opacities")
    out_prefix = (*batch_shape, C, N)
    if B * C * N == 0:
        if count_only:
            return jnp.zeros((0,), dtype=jnp.int32)
        if packed:
            return (
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((B * C + 1,), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32),
                jnp.zeros((0, 3, 3), dtype=jnp.float32),
                jnp.zeros((0, 3), dtype=jnp.float32),
            )
        base_empty = (
            jnp.zeros((*out_prefix, 2), dtype=jnp.int32),
            jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3, 3), dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
        )
        if ell_opacities is not None:
            base_empty = (
                *base_empty,
                jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
                jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
            )
        if defer_activation_bwd:
            base_empty = (*base_empty, jnp.zeros(out_prefix, dtype=jnp.float32))
        if tile_count_spec is not None:
            base_empty = (*base_empty, jnp.zeros(out_prefix, dtype=jnp.int32))
        if vis_words:
            base_empty = (*base_empty, jnp.zeros((*out_prefix[:-1], cdiv(N, 32)), jnp.int32))
        return base_empty

    m_f = means.astype(jnp.float32).reshape(-1)
    q_f = quats.astype(jnp.float32).reshape(-1)
    s_f = scales.astype(jnp.float32).reshape(-1)
    vm_f = viewmats.astype(jnp.float32).reshape(-1)
    k_f = Ks.astype(jnp.float32).reshape(-1)

    if packed:
        if packed_slots is not None:
            slots, cap = packed_slots
            slots = jax.lax.stop_gradient(jnp.asarray(slots, dtype=jnp.int32).reshape(-1))
            if int(slots.shape[0]) != B * C * N:
                raise ValueError(
                    f"packed_slots length {int(slots.shape[0])} does not match B*C*N={B * C * N}"
                )
            indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), slots[N - 1 :: N]])
            nnz = int(cap)
            padded = True
        else:
            vis_u8 = _proj_2dgs_fwd_pallas(
                jax.lax.stop_gradient(m_f),
                jax.lax.stop_gradient(q_f),
                jax.lax.stop_gradient(s_f),
                jax.lax.stop_gradient(vm_f),
                k_f,
                B=B,
                C=C,
                N=N,
                width=int(width),
                height=int(height),
                near_plane=float(near_plane),
                far_plane=float(far_plane),
                radius_clip=float(radius_clip),
                packed_mode=1,
            )
            slots = jnp.cumsum(vis_u8.astype(jnp.int32), dtype=jnp.int32)
            if count_only:
                return slots
            indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), slots[N - 1 :: N]])
            if isinstance(slots, jax.core.Tracer):
                raise ValueError(
                    "fully_fused_projection_2dgs(..., packed=True) has data-dependent output length "
                    "and cannot be traced under jax.jit/vmap; pass packed=False inside @jax.jit."
                )
            nnz = int(slots[-1])
            padded = False
        if nnz == 0:
            return (
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.zeros((0,), dtype=jnp.int32),
                indptr,
                jnp.zeros((0, 2), dtype=jnp.int32),
                jnp.zeros((0, 2), dtype=jnp.float32),
                jnp.zeros((0,), dtype=jnp.float32),
                jnp.zeros((0, 3, 3), dtype=jnp.float32),
                jnp.zeros((0, 3), dtype=jnp.float32),
            )
        b_ids, c_ids, g_ids, rad, m2d, dep, rt, nor = _proj_2dgs_packed_pallas_op(
            m_f,
            q_f,
            s_f,
            vm_f,
            k_f,
            slots,
            B,
            C,
            N,
            nnz,
            int(width),
            int(height),
            float(near_plane),
            float(far_plane),
            float(radius_clip),
            bool(compute_cam_grad),
            padded,
        )
        return (
            b_ids,
            c_ids,
            g_ids,
            indptr,
            rad.reshape(nnz, 2),
            m2d.reshape(nnz, 2),
            dep.reshape(nnz),
            rt.reshape(nnz, 3, 3),
            nor.reshape(nnz, 3),
        )

    has_ell_opa = ell_opacities is not None
    op_f = (
        (ell_opacities if defer_activation_bwd else jax.lax.stop_gradient(ell_opacities))
        .astype(jnp.float32)
        .reshape(-1)
        if has_ell_opa
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    out = _proj_2dgs_pallas_op(
        m_f,
        q_f,
        s_f,
        vm_f,
        k_f,
        op_f,
        B,
        C,
        N,
        int(width),
        int(height),
        float(near_plane),
        float(far_plane),
        float(radius_clip),
        bool(compute_cam_grad),
        has_ell_opa,
        bool(ell_include_lp_pad),
        bool(visible_only),
        bool(vis_words),
        bool(defer_activation_bwd),
        tile_count_spec,
    )
    rad, m2d, dep, rt, nor = out[:5]
    base_out = (
        rad.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        dep.reshape(*out_prefix),
        rt.reshape(*out_prefix, 3, 3),
        nor.reshape(*out_prefix, 3),
    )
    o_idx = 5
    if has_ell_opa:
        base_out = (
            *base_out,
            jax.lax.stop_gradient(out[o_idx].reshape(*out_prefix, 2)),
            jax.lax.stop_gradient(out[o_idx + 1].reshape(*out_prefix, 3)),
        )
        o_idx += 2
    if defer_activation_bwd:
        base_out = (*base_out, out[o_idx].reshape(*out_prefix))
        o_idx += 1
    if tile_count_spec is not None:
        base_out = (*base_out, jax.lax.stop_gradient(out[o_idx].reshape(*out_prefix)))
        o_idx += 1
    if vis_words:
        base_out = (*base_out, out[-1].reshape(*out_prefix[:-1], cdiv(N, 32)))
    return base_out


# ===========================================================================
# 3. Unscented Transform (3DGUT) Pinhole Projection
# ===========================================================================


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
                            arith.select(p_ok, u_s, c0_f),
                            arith.select(p_ok, v_s, c0_f),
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


__all__ = [
    "fully_fused_projection_2dgs_pallas",
    "fully_fused_projection_pallas",
    "fully_fused_projection_ut_pinhole_pallas",
]
