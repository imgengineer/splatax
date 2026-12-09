# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU kernels for Spinning LiDAR tile intersection and Eval3D LiDAR rasterization."""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import Array
from jax.experimental import pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, llvm, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import math as math_d
from jaxlib.mlir.dialects import memref as memref_d

from .._constants import (
    ALPHA_THRESHOLD,
    ANGLE_TO_PIXEL_SCALING_FACTOR,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
    bits_for_count,
)
from .._lidar import RowOffsetStructuredSpinningLidarModelParametersExt, SpinningDirection
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _emit_atomic_add_elem,
    _extract_splat,
    _is_blackwell,
    _ptx_bar_red_or_cta,
    _ptx_ex2_approx,
    _ptx_ld_global_v4_f32,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_shfl_bfly_i32,
    _ptx_st_global_v4_f32,
    _ptx_st_global_v8_f32,
    _ptx_vote_any,
    mgpu_call,
    mgpu_program_id,
    mgpu_zero_buffers,
)
from ._vma import vary_outputs, vma_bwd, vma_fwd
from .isect import _bucket_pairs, _fill_tail_pallas, _radix_sort_pairs_pallas

_TWO_PI: float = 6.283185307179586
_NEG_HALF_LOG2E: float = -0.7213475204444817
_NO_REDUCE = plgpu.CompilerParams(reduction_scratch_bytes=0)


# ---------------------------------------------------------------------------
# Shared MLIR / PTX helpers
# ---------------------------------------------------------------------------


def _ptx_st_global_v4_i32(
    v0: ir.Value,
    v1: ir.Value,
    v2: ir.Value,
    v3: ir.Value,
    g_ir: ir.Value,
    g_off_i64: ir.Value,
) -> None:
    """Emit 16-byte aligned ``st.global.v4.u32`` vector store for 4 ``i32`` values."""
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, v0, v1, v2, v3],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
    )


def _ptx_st_global_v8_i32(
    v0: ir.Value,
    v1: ir.Value,
    v2: ir.Value,
    v3: ir.Value,
    v4: ir.Value,
    v5: ir.Value,
    v6: ir.Value,
    v7: ir.Value,
    g_ir: ir.Value,
    g_off_i64: ir.Value,
) -> None:
    """Blackwell ``sm_100+`` 32-byte aligned ``st.global.v8.b32`` store for 8 ``i32`` values."""
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, v0, v1, v2, v3, v4, v5, v6, v7],
        "st.global.v8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "l,r,r,r,r,r,r,r,r",
        has_side_effects=True,
    )


def _mlir_pos_mod_f32(
    x: ir.Value, period: ir.Value, inv_period: ir.Value | None = None
) -> ir.Value:
    q = arith.mulf(x, inv_period) if inv_period is not None else arith.divf(x, period)
    return math_d.fma(arith.negf(period), math_d.floor(q), x)


def _mlir_clamp_i32(v: ir.Value, lo: ir.Value, hi: ir.Value) -> ir.Value:
    return arith.minsi(arith.maxsi(v, lo), hi)


def _mlir_fmax_f32(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.select(arith.cmpf(arith.CmpFPredicate.OGT, a, b), a, b)


def _mlir_fmin_f32(a: ir.Value, b: ir.Value) -> ir.Value:
    return arith.select(arith.cmpf(arith.CmpFPredicate.OLT, a, b), a, b)


def _mlir_warp_sum_f32(val: ir.Value) -> ir.Value:
    for delta in (16, 8, 4, 2, 1):
        val = arith.addf(val, mgpu.utils.shfl_bfly(val, delta))
    return val


def _mlir_warp_max_i32(val: ir.Value) -> ir.Value:
    for delta in (16, 8, 4, 2, 1):
        val = arith.maxsi(val, _ptx_shfl_bfly_i32(val, delta))
    return val


def _mlir_quat_to_rot(
    qw: ir.Value, qx: ir.Value, qy: ir.Value, qz: ir.Value
) -> tuple[ir.Value, ...]:
    """Convert unnormalized quaternion (w, x, y, z) to (q_inv, w, x, y, z, r00..r22)."""
    f32 = ir.F32Type.get()
    c1 = arith.constant(f32, 1.0)
    c2 = arith.constant(f32, 2.0)
    cm2 = arith.constant(f32, -2.0)
    c_eps = arith.constant(f32, 1e-12)
    norm2 = math_d.fma(qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz))))
    q_inv = _ptx_rsqrt_approx(_mlir_fmax_f32(norm2, c_eps))
    w = arith.mulf(qw, q_inv)
    x = arith.mulf(qx, q_inv)
    y = arith.mulf(qy, q_inv)
    z = arith.mulf(qz, q_inv)
    xx = arith.mulf(x, x)
    yy = arith.mulf(y, y)
    zz = arith.mulf(z, z)
    xy = arith.mulf(x, y)
    xz = arith.mulf(x, z)
    yz = arith.mulf(y, z)
    wx = arith.mulf(w, x)
    wy = arith.mulf(w, y)
    wz = arith.mulf(w, z)
    r00 = math_d.fma(cm2, arith.addf(yy, zz), c1)
    r01 = arith.mulf(c2, arith.subf(xy, wz))
    r02 = arith.mulf(c2, arith.addf(xz, wy))
    r10 = arith.mulf(c2, arith.addf(xy, wz))
    r11 = math_d.fma(cm2, arith.addf(xx, zz), c1)
    r12 = arith.mulf(c2, arith.subf(yz, wx))
    r20 = arith.mulf(c2, arith.subf(xz, wy))
    r21 = arith.mulf(c2, arith.addf(yz, wx))
    r22 = math_d.fma(cm2, arith.addf(xx, yy), c1)
    return q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22


def _mlir_gq_from_vr(
    vr00: ir.Value,
    vr01: ir.Value,
    vr02: ir.Value,
    vr10: ir.Value,
    vr11: ir.Value,
    vr12: ir.Value,
    vr20: ir.Value,
    vr21: ir.Value,
    vr22: ir.Value,
    w: ir.Value,
    x: ir.Value,
    y: ir.Value,
    z: ir.Value,
    q_inv: ir.Value,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """Compute unnormalized quaternion gradient (gq0..3) from 3x3 rotation gradient vr."""
    f32 = ir.F32Type.get()
    c2 = arith.constant(f32, 2.0)
    cm2 = arith.constant(f32, -2.0)
    vw = arith.mulf(
        c2,
        math_d.fma(
            x,
            arith.subf(vr21, vr12),
            math_d.fma(y, arith.subf(vr02, vr20), arith.mulf(z, arith.subf(vr10, vr01))),
        ),
    )
    vx = arith.mulf(
        c2,
        math_d.fma(
            cm2,
            arith.mulf(x, arith.addf(vr11, vr22)),
            math_d.fma(
                y,
                arith.addf(vr01, vr10),
                math_d.fma(z, arith.addf(vr02, vr20), arith.mulf(w, arith.subf(vr21, vr12))),
            ),
        ),
    )
    vy = arith.mulf(
        c2,
        math_d.fma(
            cm2,
            arith.mulf(y, arith.addf(vr00, vr22)),
            math_d.fma(
                x,
                arith.addf(vr01, vr10),
                math_d.fma(z, arith.addf(vr12, vr21), arith.mulf(w, arith.subf(vr02, vr20))),
            ),
        ),
    )
    vz = arith.mulf(
        c2,
        math_d.fma(
            cm2,
            arith.mulf(z, arith.addf(vr00, vr11)),
            math_d.fma(
                x,
                arith.addf(vr02, vr20),
                math_d.fma(y, arith.addf(vr12, vr21), arith.mulf(w, arith.subf(vr10, vr01))),
            ),
        ),
    )
    dot_vq = math_d.fma(vw, w, math_d.fma(vx, x, math_d.fma(vy, y, arith.mulf(vz, z))))
    neg_dvq = arith.negf(dot_vq)
    return (
        arith.mulf(math_d.fma(neg_dvq, w, vw), q_inv),
        arith.mulf(math_d.fma(neg_dvq, x, vx), q_inv),
        arith.mulf(math_d.fma(neg_dvq, y, vy), q_inv),
        arith.mulf(math_d.fma(neg_dvq, z, vz), q_inv),
    )


def _mlir_bfly_reduce_11_and_atomic(
    grads: Sequence[ir.Value],
    lane: ir.Value,
    bg_idx: ir.Value,
    flat_g: ir.Value,
    g_m_ir: ir.Value,
    g_q_ir: ir.Value,
    g_s_ir: ir.Value,
    g_opa_ir: ir.Value,
) -> None:
    """Butterfly-packed warp sum of 11 geometric grads (16 shuffles) + parallel relaxed atomics."""
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c1_i32 = arith.constant(i32, 1)
    c3_i32 = arith.constant(i32, 3)
    c4_i32 = arith.constant(i32, 4)
    c7_i32 = arith.constant(i32, 7)
    c10_i32 = arith.constant(i32, 10)
    c0_f32 = arith.constant(f32, 0.0)

    level: list[ir.Value] = list(grads) + [c0_f32] * 5
    for step in range(4):
        bit = 4 - step
        delta = 1 << bit
        half = len(level) // 2
        upper = arith.cmpi(
            arith.CmpIPredicate.ne,
            arith.andi(arith.shrui(lane, arith.constant(i32, bit)), c1_i32),
            c0_i32,
        )
        merged: list[ir.Value] = []
        for j in range(half):
            a_v, b_v = level[j], level[j + half]
            keep = arith.select(upper, b_v, a_v)
            send = arith.select(upper, a_v, b_v)
            merged.append(arith.addf(keep, mgpu.utils.shfl_bfly(send, delta)))
        level = merged
    val = arith.addf(level[0], mgpu.utils.shfl_bfly(level[0], 1))

    is_even = arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane, c1_i32), c0_i32)
    f_i32 = arith.shrui(lane, c1_i32)
    do_emit = arith.andi(
        arith.andi(is_even, arith.cmpi(arith.CmpIPredicate.sle, f_i32, c10_i32)),
        arith.cmpf(arith.CmpFPredicate.ONE, val, c0_f32),
    )
    if_em = scf.IfOp(do_emit)
    with ir.InsertionPoint(if_em.then_block):
        if_m = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, f_i32, c3_i32), has_else=True)
        with ir.InsertionPoint(if_m.then_block):
            _emit_atomic_add_elem(g_m_ir, arith.addi(arith.muli(bg_idx, c3_i32), f_i32), val, True)
            scf.yield_([])
        with ir.InsertionPoint(if_m.else_block):
            if_q = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, f_i32, c7_i32), has_else=True)
            with ir.InsertionPoint(if_q.then_block):
                _emit_atomic_add_elem(
                    g_q_ir,
                    arith.addi(arith.muli(bg_idx, c4_i32), arith.subi(f_i32, c3_i32)),
                    val,
                    True,
                )
                scf.yield_([])
            with ir.InsertionPoint(if_q.else_block):
                if_s = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, f_i32, c10_i32), has_else=True)
                with ir.InsertionPoint(if_s.then_block):
                    _emit_atomic_add_elem(
                        g_s_ir,
                        arith.addi(arith.muli(bg_idx, c3_i32), arith.subi(f_i32, c7_i32)),
                        val,
                        True,
                    )
                    scf.yield_([])
                with ir.InsertionPoint(if_s.else_block):
                    _emit_atomic_add_elem(g_opa_ir, flat_g, val, True)
                    scf.yield_([])
                scf.yield_([])
            scf.yield_([])
        scf.yield_([])


# ---------------------------------------------------------------------------
# Pallas Mosaic GPU Spinning LiDAR Tile Intersection
# ---------------------------------------------------------------------------


def _mlir_region_az_bins(
    rb: ir.Value,
    re: ir.Value,
    full_cover: ir.Value,
    d_el_beg: ir.Value,
    d_el_end: ir.Value,
    cdf_mask_ir: ir.Value,
    inv_span: ir.Value,
    res_az: int,
    n_az: int,
) -> tuple[ir.Value, ir.Value]:
    idx_ty = ir.IndexType.get()
    i1 = ir.IntegerType.get_signless(1)
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c_res_az_i32 = arith.constant(i32, res_az)
    c_n_az_i32 = arith.constant(i32, n_az)
    c_res_az_f = arith.constant(f32, float(res_az))
    c_n_az_f = arith.constant(f32, float(n_az))
    c_stride = arith.constant(i32, res_az + 1)

    if_nonempty = scf.IfOp(arith.cmpf(arith.CmpFPredicate.OGT, re, rb), [i32, i32], has_else=True)
    with ir.InsertionPoint(if_nonempty.then_block):
        d_b = _mlir_clamp_i32(
            arith.fptosi(i32, math_d.floor(arith.mulf(arith.mulf(rb, inv_span), c_res_az_f))),
            c0_i32,
            c_res_az_i32,
        )
        d_e = _mlir_clamp_i32(
            arith.fptosi(i32, math_d.ceil(arith.mulf(arith.mulf(re, inv_span), c_res_az_f))),
            c0_i32,
            c_res_az_i32,
        )
        el_has = arith.cmpi(arith.CmpIPredicate.sgt, d_el_end, d_el_beg)
        if_fc = scf.IfOp(full_cover, [i1], has_else=True)
        with ir.InsertionPoint(if_fc.then_block):
            scf.yield_([el_has])
        with ir.InsertionPoint(if_fc.else_block):
            ok_box = arith.andi(el_has, arith.cmpi(arith.CmpIPredicate.sgt, d_e, d_b))
            if_box = scf.IfOp(ok_box, [i1], has_else=True)
            with ir.InsertionPoint(if_box.then_block):
                row_e = arith.muli(d_el_end, c_stride)
                row_b = arith.muli(d_el_beg, c_stride)
                c_ee = memref_d.load(
                    cdf_mask_ir, [arith.index_cast(idx_ty, arith.addi(row_e, d_e))]
                )
                c_be = memref_d.load(
                    cdf_mask_ir, [arith.index_cast(idx_ty, arith.addi(row_b, d_e))]
                )
                c_eb = memref_d.load(
                    cdf_mask_ir, [arith.index_cast(idx_ty, arith.addi(row_e, d_b))]
                )
                c_bb = memref_d.load(
                    cdf_mask_ir, [arith.index_cast(idx_ty, arith.addi(row_b, d_b))]
                )
                cnt = arith.addi(arith.subi(arith.subi(c_ee, c_be), c_eb), c_bb)
                scf.yield_([arith.cmpi(arith.CmpIPredicate.sgt, cnt, c0_i32)])
            with ir.InsertionPoint(if_box.else_block):
                scf.yield_([arith.constant(i1, 0)])
            scf.yield_([if_box.results[0]])

        if_hr = scf.IfOp(if_fc.results[0], [i32, i32], has_else=True)
        with ir.InsertionPoint(if_hr.then_block):
            bb = _mlir_clamp_i32(
                arith.fptosi(i32, math_d.floor(arith.mulf(arith.mulf(rb, inv_span), c_n_az_f))),
                c0_i32,
                c_n_az_i32,
            )
            be = _mlir_clamp_i32(
                arith.fptosi(i32, math_d.ceil(arith.mulf(arith.mulf(re, inv_span), c_n_az_f))),
                c0_i32,
                c_n_az_i32,
            )
            gt = arith.cmpi(arith.CmpIPredicate.sgt, be, bb)
            scf.yield_([arith.select(gt, bb, c0_i32), arith.select(gt, be, c0_i32)])
        with ir.InsertionPoint(if_hr.else_block):
            scf.yield_([c0_i32, c0_i32])
        scf.yield_([if_hr.results[0], if_hr.results[1]])
    with ir.InsertionPoint(if_nonempty.else_block):
        scf.yield_([c0_i32, c0_i32])
    return if_nonempty.results[0], if_nonempty.results[1]


def _count_lidar_tiles_pallas(
    m2d_1d: Array,
    rad_1d: Array,
    cdf_el: Array,
    cdf_mask: Array,
    *,
    m_entries: int,
    n_el: int,
    n_az: int,
    res_el: int,
    res_az: int,
    fov_az_start_s: float,
    fov_az_span_s: float,
    fov_el_start_s: float,
    fov_el_span_s: float,
    is_ccw: bool,
    el_ccw: bool,
) -> tuple[Array, Array]:
    block = 256

    def kernel(m2d_ref, rad_ref, cdf_el_ref, cdf_mask_ref, out_cnt_ref, out_bnd_ref):
        @plgpu.inline_mgpu(
            arg_types=(_REF_RO, _REF_RO, _REF_RO, _REF_RO, _REF_WO, _REF_WO),
            return_type=(),
        )
        def _run_count(ctx, m2r, radr, celr, cmskr, ocnr, obndr):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            g_i32 = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)

            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c1_i1 = arith.constant(i1, 1)
            c_res_el = arith.constant(i32, res_el)
            c_res_el_m1 = arith.constant(i32, res_el - 1)
            c_n_el = arith.constant(i32, n_el)
            c0_f = arith.constant(f32, 0.0)
            two_pi_s_val = float(_TWO_PI * ANGLE_TO_PIXEL_SCALING_FACTOR)
            c_two_pi_s = arith.constant(f32, two_pi_s_val)
            c_inv_two_pi_s = arith.constant(f32, 1.0 / two_pi_s_val)
            c_fov_az_start = arith.constant(f32, float(fov_az_start_s))
            c_fov_az_span = arith.constant(f32, float(fov_az_span_s))
            c_fov_el_start = arith.constant(f32, float(fov_el_start_s))
            c_fov_el_span = arith.constant(f32, float(fov_el_span_s))
            c_res_el_f = arith.constant(f32, float(res_el))
            inv_el = arith.constant(f32, 1.0 / float(fov_el_span_s))
            inv_az = arith.constant(f32, 1.0 / float(fov_az_span_s))

            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, g_i32, arith.constant(i32, m_entries))
            )
            with ir.InsertionPoint(if_in.then_block):
                g_idx = arith.index_cast(idx_ty, g_i32)
                g2 = arith.muli(g_idx, arith.constant(idx_ty, 2))
                rx_i = memref_d.load(radr, [g2])
                ry_i = memref_d.load(radr, [arith.addi(g2, arith.constant(idx_ty, 1))])
                vis = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, rx_i, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.sgt, ry_i, c0_i32),
                )
                res_tys = [i32] * 7
                if_vis = scf.IfOp(vis, res_tys, has_else=True)
                with ir.InsertionPoint(if_vis.then_block):
                    az_s = memref_d.load(m2r, [g2])
                    el_s = memref_d.load(m2r, [arith.addi(g2, arith.constant(idx_ty, 1))])
                    rx = arith.sitofp(f32, rx_i)
                    ry = arith.sitofp(f32, ry_i)

                    raw_az = (
                        arith.subf(az_s, c_fov_az_start)
                        if is_ccw
                        else arith.subf(c_fov_az_start, az_s)
                    )
                    raw_el = (
                        arith.subf(el_s, c_fov_el_start)
                        if el_ccw
                        else arith.subf(c_fov_el_start, el_s)
                    )
                    rel_az = _mlir_pos_mod_f32(raw_az, c_two_pi_s, c_inv_two_pi_s)
                    rel_el0 = _mlir_pos_mod_f32(raw_el, c_two_pi_s, c_inv_two_pi_s)
                    rel_el = arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, rel_el0, arith.subf(c_two_pi_s, ry)),
                        arith.subf(rel_el0, c_two_pi_s),
                        rel_el0,
                    )

                    el_beg = _mlir_fmax_f32(c0_f, arith.subf(rel_el, ry))
                    el_end = _mlir_fmin_f32(c_fov_el_span, arith.addf(rel_el, ry))
                    d_el_beg = _mlir_clamp_i32(
                        arith.fptosi(
                            i32, math_d.floor(arith.mulf(arith.mulf(el_beg, inv_el), c_res_el_f))
                        ),
                        c0_i32,
                        c_res_el,
                    )
                    d_el_end = _mlir_clamp_i32(
                        arith.fptosi(
                            i32, math_d.ceil(arith.mulf(arith.mulf(el_end, inv_el), c_res_el_f))
                        ),
                        c0_i32,
                        c_res_el,
                    )
                    el_ok = arith.andi(
                        arith.cmpf(arith.CmpFPredicate.OGT, el_end, el_beg),
                        arith.cmpi(arith.CmpIPredicate.sgt, d_el_end, d_el_beg),
                    )
                    if_el = scf.IfOp(el_ok, res_tys, has_else=True)
                    with ir.InsertionPoint(if_el.then_block):
                        el_lo = memref_d.load(
                            celr, [arith.index_cast(idx_ty, arith.minsi(d_el_beg, c_res_el_m1))]
                        )
                        el_hi_raw = memref_d.load(
                            celr,
                            [
                                arith.index_cast(
                                    idx_ty, arith.maxsi(arith.subi(d_el_end, c1_i32), c0_i32)
                                )
                            ],
                        )
                        el_hi = arith.minsi(arith.addi(el_hi_raw, c1_i32), c_n_el)
                        if_eh = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.sgt, el_hi, el_lo),
                            res_tys,
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_eh.then_block):
                            az_beg_raw = arith.subf(rel_az, rx)
                            az_end_raw = arith.addf(rel_az, rx)
                            full_cover = arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OLE, az_beg_raw, c0_f),
                                arith.cmpf(arith.CmpFPredicate.OGE, az_end_raw, c_fov_az_span),
                            )
                            not_fc = arith.xori(full_cover, c1_i1)
                            neg_wrap = arith.andi(
                                not_fc, arith.cmpf(arith.CmpFPredicate.OLT, az_beg_raw, c0_f)
                            )
                            pos_wrap = arith.andi(
                                arith.andi(not_fc, arith.xori(neg_wrap, c1_i1)),
                                arith.cmpf(arith.CmpFPredicate.OGT, az_end_raw, c_two_pi_s),
                            )

                            rb0 = arith.select(
                                arith.ori(full_cover, neg_wrap),
                                c0_f,
                                _mlir_fmax_f32(c0_f, az_beg_raw),
                            )
                            re0_base = _mlir_fmin_f32(c_fov_az_span, az_end_raw)
                            re0_pw = arith.select(
                                pos_wrap, _mlir_fmin_f32(c_fov_az_span, c_two_pi_s), re0_base
                            )
                            re0_nw = arith.select(neg_wrap, re0_base, re0_pw)
                            re0 = arith.select(full_cover, c_fov_az_span, re0_nw)

                            rb1 = arith.select(neg_wrap, arith.addf(az_beg_raw, c_two_pi_s), c0_f)
                            re1_pw = arith.select(
                                pos_wrap,
                                _mlir_fmin_f32(c_fov_az_span, arith.subf(az_end_raw, c_two_pi_s)),
                                c0_f,
                            )
                            re1 = arith.select(neg_wrap, c_fov_az_span, re1_pw)

                            b0_b, b0_e = _mlir_region_az_bins(
                                rb0,
                                re0,
                                full_cover,
                                d_el_beg,
                                d_el_end,
                                cmskr,
                                inv_az,
                                res_az,
                                n_az,
                            )
                            b1_b, b1_e = _mlir_region_az_bins(
                                rb1,
                                re1,
                                full_cover,
                                d_el_beg,
                                d_el_end,
                                cmskr,
                                inv_az,
                                res_az,
                                n_az,
                            )

                            # Canonicalize union [b0_b, b0_e) U [b1_b, b1_e) into <= 2 sorted spans.
                            has0 = arith.cmpi(arith.CmpIPredicate.sgt, b0_e, b0_b)
                            has1 = arith.cmpi(arith.CmpIPredicate.sgt, b1_e, b1_b)
                            both = arith.andi(has0, has1)
                            b0_first = arith.cmpi(arith.CmpIPredicate.sle, b0_b, b1_b)
                            lo_b = arith.select(b0_first, b0_b, b1_b)
                            lo_e = arith.select(b0_first, b0_e, b1_e)
                            hi_b = arith.select(b0_first, b1_b, b0_b)
                            hi_e = arith.select(b0_first, b1_e, b0_e)
                            overlap = arith.cmpi(arith.CmpIPredicate.sle, hi_b, lo_e)
                            both_a0_b = lo_b
                            both_a0_e = arith.select(overlap, arith.maxsi(lo_e, hi_e), lo_e)
                            both_a1_b = arith.select(overlap, c0_i32, hi_b)
                            both_a1_e = arith.select(overlap, c0_i32, hi_e)

                            single_a0_b = arith.select(has0, b0_b, arith.select(has1, b1_b, c0_i32))
                            single_a0_e = arith.select(has0, b0_e, arith.select(has1, b1_e, c0_i32))
                            a0_b = arith.select(both, both_a0_b, single_a0_b)
                            a0_e = arith.select(both, both_a0_e, single_a0_e)
                            a1_b = arith.select(both, both_a1_b, c0_i32)
                            a1_e = arith.select(both, both_a1_e, c0_i32)

                            n_az_hit = arith.addi(arith.subi(a0_e, a0_b), arith.subi(a1_e, a1_b))
                            any_az = arith.cmpi(arith.CmpIPredicate.sgt, n_az_hit, c0_i32)
                            el_b_out = arith.select(any_az, el_lo, c0_i32)
                            el_e_out = arith.select(any_az, el_hi, c0_i32)
                            cnt_out = arith.select(
                                any_az, arith.muli(arith.subi(el_hi, el_lo), n_az_hit), c0_i32
                            )
                            scf.yield_([cnt_out, el_b_out, el_e_out, a0_b, a0_e, a1_b, a1_e])
                        with ir.InsertionPoint(if_eh.else_block):
                            scf.yield_([c0_i32] * 7)
                        scf.yield_(list(if_eh.results))
                    with ir.InsertionPoint(if_el.else_block):
                        scf.yield_([c0_i32] * 7)
                    scf.yield_(list(if_el.results))
                with ir.InsertionPoint(if_vis.else_block):
                    scf.yield_([c0_i32] * 7)

                r = list(if_vis.results)
                memref_d.store(r[0], ocnr, [g_idx])
                bb = arith.muli(g_idx, arith.constant(idx_ty, 6))
                for f in range(6):
                    off = bb if f == 0 else arith.addi(bb, arith.constant(idx_ty, f))
                    memref_d.store(r[1 + f], obndr, [off])
                scf.yield_([])

        _run_count(m2d_ref, rad_ref, cdf_el_ref, cdf_mask_ref, out_cnt_ref, out_bnd_ref)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((m_entries,), jnp.int32),
            jax.ShapeDtypeStruct((m_entries * 6,), jnp.int32),
        ),
        grid=(pl.cdiv(m_entries, block),),
        num_threads=2,
        uninit_outputs=True,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(m2d_1d, rad_1d, cdf_el, cdf_mask)


def _emit_lidar_tiles_pallas(
    bounds: Array,
    img_1d: Array,
    order: Array,
    counts_ord: Array,
    end_offsets_ord: Array,
    *,
    m_entries: int,
    n_gauss_per_img: int,
    n_az: int,
    tile_n_bits: int,
    alloc_pairs: int,
    packed: bool,
    use_radix: bool,
) -> tuple[Array, Array]:
    block = 256

    def kernel(bnd_ref, img_ref, ord_ref, cnt_ref, end_ref, out_keys_ref, out_fids_ref):
        @plgpu.inline_mgpu(
            arg_types=(_REF_RO, _REF_RO, _REF_RO, _REF_RO, _REF_RO, _REF_WO, _REF_WO),
            return_type=(),
        )
        def _run_emit(ctx, bndr, imgr, ordr, cntr, endr, okr, ofr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            ord_i = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)

            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c_n_az = arith.constant(i32, n_az)
            c_alloc = arith.constant(i32, alloc_pairs)

            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, ord_i, arith.constant(i32, m_entries))
            )
            with ir.InsertionPoint(if_in.then_block):
                ord_idx = arith.index_cast(idx_ty, ord_i)
                cnt = memref_d.load(cntr, [ord_idx])
                if_cnt = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, cnt, c0_i32))
                with ir.InsertionPoint(if_cnt.then_block):
                    g = memref_d.load(ordr, [ord_idx]) if use_radix else ord_i
                    g_idx = arith.index_cast(idx_ty, g)
                    if packed:
                        img_id = memref_d.load(imgr, [g_idx])
                    else:
                        img_id = arith.divui(g, arith.constant(i32, n_gauss_per_img))
                    img_prefix = (
                        img_id
                        if tile_n_bits == 0
                        else arith.shli(img_id, arith.constant(i32, tile_n_bits))
                    )
                    bb = arith.muli(g_idx, arith.constant(idx_ty, 6))
                    el_b = memref_d.load(bndr, [bb])
                    el_e = memref_d.load(bndr, [arith.addi(bb, arith.constant(idx_ty, 1))])
                    a0_b = memref_d.load(bndr, [arith.addi(bb, arith.constant(idx_ty, 2))])
                    a0_e = memref_d.load(bndr, [arith.addi(bb, arith.constant(idx_ty, 3))])
                    a1_b = memref_d.load(bndr, [arith.addi(bb, arith.constant(idx_ty, 4))])
                    a1_e = memref_d.load(bndr, [arith.addi(bb, arith.constant(idx_ty, 5))])
                    slot0 = arith.subi(memref_d.load(endr, [ord_idx]), cnt)

                    def _emit_az_span(
                        row_base_v: ir.Value,
                        ab: ir.Value,
                        ae: ir.Value,
                        sl_start: ir.Value,
                    ) -> ir.Value:
                        az_for = scf.ForOp(ab, ae, c1_i32, [sl_start])
                        with ir.InsertionPoint(az_for.body):
                            az_i = az_for.induction_variable
                            sl = az_for.inner_iter_args[0]
                            in_sl = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sge, sl, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.slt, sl, c_alloc),
                            )
                            if_wr = scf.IfOp(in_sl)
                            with ir.InsertionPoint(if_wr.then_block):
                                sl_idx = arith.index_cast(idx_ty, sl)
                                key_v = arith.ori(img_prefix, arith.addi(row_base_v, az_i))
                                memref_d.store(key_v, okr, [sl_idx])
                                memref_d.store(g, ofr, [sl_idx])
                                scf.yield_([])
                            scf.yield_([arith.addi(sl, c1_i32)])
                        return az_for.results[0]

                    el_for = scf.ForOp(el_b, el_e, c1_i32, [slot0])
                    with ir.InsertionPoint(el_for.body):
                        el_i = el_for.induction_variable
                        sl_cur = el_for.inner_iter_args[0]
                        row_base = arith.muli(el_i, c_n_az)
                        sl_mid = _emit_az_span(row_base, a0_b, a0_e, sl_cur)
                        sl_end = _emit_az_span(row_base, a1_b, a1_e, sl_mid)
                        scf.yield_([sl_end])
                    scf.yield_([])
                scf.yield_([])

        _run_emit(bnd_ref, img_ref, ord_ref, cnt_ref, end_ref, out_keys_ref, out_fids_ref)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((alloc_pairs,), jnp.uint32),
            jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
        ),
        grid=(pl.cdiv(m_entries, block),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(bounds, img_1d, order, counts_ord, end_offsets_ord)


def _sortable_depth_u32(d: Array) -> Array:
    raw = jax.lax.bitcast_convert_type(d.astype(jnp.float32), jnp.uint32)
    return raw ^ jnp.where(
        (raw >> jnp.uint32(31)) != jnp.uint32(0),
        jnp.uint32(0xFFFFFFFF),
        jnp.uint32(0x80000000),
    )


def isect_tiles_lidar_pallas(
    lidar: RowOffsetStructuredSpinningLidarModelParametersExt,
    means2d: Array,
    radii: Array,
    depths: Array,
    sort: bool = True,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    *,
    max_isects: int | None = None,
    skip_tail: bool = False,
    return_pair_count: bool = False,
    return_required: bool = False,
):
    """O(M + alloc) Pallas Mosaic GPU Spinning LiDAR tile intersection."""
    x64 = bool(jax.config.jax_enable_x64)
    key_dtype = jnp.int64 if x64 else jnp.uint32
    orig_shape = depths.shape
    tiling = lidar.tiling
    n_az = int(tiling.n_bins_azimuth)
    n_el = int(tiling.n_bins_elevation)
    res_el = int(tiling.cdf_resolution_elevation)
    res_az = int(tiling.cdf_resolution_azimuth)
    cdf_el = jnp.asarray(tiling.cdf_elevation, dtype=jnp.int32).reshape(-1)
    cdf_mask = jnp.asarray(tiling.cdf_dense_ray_mask, dtype=jnp.int32).reshape(-1)

    if packed:
        if n_images is None or image_ids is None:
            raise ValueError("packed=True requires n_images and image_ids")
        n_imgs = int(n_images)
        n_gauss_per_img = 1
        m_entries = int(depths.shape[0])
        img_1d = jnp.asarray(image_ids, dtype=jnp.int32).reshape(-1)
    else:
        n_gauss_per_img = int(depths.shape[-1])
        n_imgs = int(math.prod(depths.shape[:-1])) if depths.ndim > 1 else 1
        m_entries = n_imgs * n_gauss_per_img
        img_1d = jnp.zeros((1,), dtype=jnp.int32)

    if m_entries == 0:
        res_empty = (
            jnp.zeros(orig_shape, dtype=jnp.int32),
            jnp.zeros((0,), dtype=key_dtype),
            jnp.zeros((0,), dtype=jnp.int32),
        )
        if return_required:
            return (*res_empty, jnp.zeros((1,), dtype=jnp.int32), jnp.zeros((1,), dtype=jnp.int32))
        if return_pair_count:
            return (*res_empty, jnp.zeros((1,), dtype=jnp.int32))
        return res_empty

    m2d_1d = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1)
    rad_1d = jnp.asarray(radii, dtype=jnp.int32).reshape(-1)
    dep_1d = jnp.asarray(depths, dtype=jnp.float32).reshape(-1)

    scale = float(ANGLE_TO_PIXEL_SCALING_FACTOR)
    fov_az_start_s = float(lidar.fov_horiz_rad.start) * scale
    fov_az_span_s = max(float(lidar.fov_horiz_rad.span) * scale, 1e-6)
    fov_el_start_s = float(lidar.fov_vert_rad.start) * scale
    fov_el_span_s = max(float(lidar.fov_vert_rad.span) * scale, 1e-6)
    is_ccw = lidar.fov_horiz_rad.direction == SpinningDirection.COUNTER_CLOCKWISE
    el_ccw = lidar.fov_vert_rad.direction == SpinningDirection.COUNTER_CLOCKWISE

    counts, bounds = _count_lidar_tiles_pallas(
        m2d_1d,
        rad_1d,
        cdf_el,
        cdf_mask,
        m_entries=m_entries,
        n_el=n_el,
        n_az=n_az,
        res_el=res_el,
        res_az=res_az,
        fov_az_start_s=fov_az_start_s,
        fov_az_span_s=fov_az_span_s,
        fov_el_start_s=fov_el_start_s,
        fov_el_span_s=fov_el_span_s,
        is_ccw=is_ccw,
        el_ccw=el_ccw,
    )

    num_tiles = n_el * n_az
    tile_n_bits = bits_for_count(num_tiles)
    num_tile_keys = max(n_imgs << tile_n_bits, 1)
    use_radix = bool(sort) and (not x64) and (num_tile_keys <= 16_777_216)

    if use_radix:
        _, order = jax.lax.sort(
            (dep_1d, jnp.arange(m_entries, dtype=jnp.int32)), num_keys=1, is_stable=True
        )
        counts_ord = counts[order]
    else:
        order = jnp.zeros((1,), dtype=jnp.int32)
        counts_ord = counts

    end_offsets_ord = jnp.cumsum(counts_ord, dtype=jnp.int32)
    pair_count = end_offsets_ord[-1]

    slice_exact: int | None = None
    is_padded = max_isects is not None
    if max_isects is None:
        if isinstance(end_offsets_ord, jax.core.Tracer):
            alloc_pairs = min(m_entries * num_tiles, max(m_entries * 64, 8192))
            is_padded = True
        else:
            total = int(pair_count)
            if total == 0:
                res_zero = (
                    counts.reshape(orig_shape),
                    jnp.zeros((0,), dtype=key_dtype),
                    jnp.zeros((0,), dtype=jnp.int32),
                )
                if return_required:
                    return (
                        *res_zero,
                        jnp.zeros((1,), dtype=jnp.int32),
                        jnp.zeros((1,), dtype=jnp.int32),
                    )
                if return_pair_count:
                    return (*res_zero, jnp.zeros((1,), dtype=jnp.int32))
                return res_zero
            alloc_pairs = _bucket_pairs(total)
            slice_exact = total
            is_padded = alloc_pairs > total
    else:
        alloc_pairs = int(max_isects)
        if alloc_pairs <= 0:
            res_zero = (
                counts.reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
            )
            if return_required:
                return (*res_zero, jnp.zeros((1,), dtype=jnp.int32), pair_count.reshape(1))
            if return_pair_count:
                return (*res_zero, jnp.zeros((1,), dtype=jnp.int32))
            return res_zero

    clamped_pair_count = jnp.minimum(pair_count, jnp.int32(alloc_pairs))

    tile_keys, flatten_ids = _emit_lidar_tiles_pallas(
        bounds,
        img_1d,
        order,
        counts_ord,
        end_offsets_ord,
        m_entries=m_entries,
        n_gauss_per_img=n_gauss_per_img,
        n_az=n_az,
        tile_n_bits=tile_n_bits,
        alloc_pairs=alloc_pairs,
        packed=packed,
        use_radix=use_radix,
    )

    use_dynamic_radix = use_radix and alloc_pairs >= 16384

    if use_dynamic_radix:
        tile_keys, flatten_ids = _radix_sort_pairs_pallas(
            tile_keys, flatten_ids, clamped_pair_count, alloc_pairs, num_tile_keys
        )
        if is_padded and slice_exact is None and not skip_tail:
            tile_keys, flatten_ids = _fill_tail_pallas(
                tile_keys, flatten_ids, clamped_pair_count, alloc_pairs
            )
    elif use_radix:
        if is_padded:
            tile_keys, flatten_ids = _fill_tail_pallas(
                tile_keys, flatten_ids, clamped_pair_count, alloc_pairs
            )
        tile_keys, flatten_ids = jax.lax.sort((tile_keys, flatten_ids), num_keys=1, is_stable=True)
    elif sort:
        if is_padded:
            tile_keys, flatten_ids = _fill_tail_pallas(
                tile_keys, flatten_ids, clamped_pair_count, alloc_pairs
            )
        depth_u32 = _sortable_depth_u32(dep_1d)
        safe_g = jnp.maximum(flatten_ids, 0)
        depth_keys = jnp.where(flatten_ids >= 0, depth_u32[safe_g], jnp.uint32(0xFFFFFFFF))
        tile_keys, depth_keys, flatten_ids = jax.lax.sort(
            (tile_keys, depth_keys, flatten_ids), num_keys=2, is_stable=True
        )
        if x64:
            tile_keys = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(
                jnp.int64
            )
    else:
        if is_padded and (x64 or (slice_exact is None and not skip_tail)):
            tile_keys, flatten_ids = _fill_tail_pallas(
                tile_keys, flatten_ids, clamped_pair_count, alloc_pairs
            )
        if x64:
            depth_u32 = _sortable_depth_u32(dep_1d)
            safe_g = jnp.maximum(flatten_ids, 0)
            depth_keys = jnp.where(flatten_ids >= 0, depth_u32[safe_g], jnp.uint32(0xFFFFFFFF))
            tile_keys = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(
                jnp.int64
            )

    if slice_exact is not None:
        tile_keys = tile_keys[:slice_exact]
        flatten_ids = flatten_ids[:slice_exact]

    res = (counts.reshape(orig_shape), tile_keys, flatten_ids)
    if return_required:
        # Unclamped pair count == the ``max_isects`` this input needs to avoid truncation.
        return (*res, clamped_pair_count.reshape(1), pair_count.reshape(1))
    if return_pair_count:
        return (*res, clamped_pair_count.reshape(1))
    return res


# ---------------------------------------------------------------------------
# Pallas Mosaic GPU Eval3D Spinning LiDAR Rasterizer (Forward + Backward)
# ---------------------------------------------------------------------------


def _init_lidar_fwd_pallas(
    n_pix: int, cdim: int, return_normals: bool
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Initialize all 6 forward LiDAR output buffers in a single v8/v4 Mosaic GPU kernel."""
    n_rgb = n_pix * cdim
    n_nor = n_pix * 3 if return_normals else 1
    max_sz = max(n_rgb, n_pix, n_nor)
    threads = 256
    use_v8 = bool(_is_blackwell())
    vec_w = 8 if use_v8 else 4
    vec_shift = 3 if use_v8 else 2
    unroll = 4
    step = threads * unroll * vec_w

    specs = (
        (n_rgb, "f32", 0.0),
        (n_pix, "f32", 0.0),
        (n_nor, "f32", 0.0),
        (n_pix, "f32", 1.0),
        (n_pix, "i32", -1),
        (n_pix, "i32", 0),
    )

    def kernel(rgb_r, alpha_r, nor_r, ft_r, ll_r, cnt_r):
        @plgpu.inline_mgpu(arg_types=(_REF_WO,) * 6, return_type=())
        def _run_init(ctx, *refs_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            base_v = arith.addi(arith.muli(bid_i32, arith.constant(i32, threads * unroll)), tid_i32)
            c0_i32 = arith.constant(i32, 0)

            for ref_ir, (sz, kind, val) in zip(refs_ir, specs, strict=True):
                v_c = (
                    arith.constant(f32, float(val))
                    if kind == "f32"
                    else arith.constant(i32, int(val))
                )
                n_vec = sz // vec_w
                tail_start = n_vec * vec_w
                if n_vec > 0:
                    c_nv = arith.constant(i32, n_vec)
                    for u in range(unroll):
                        if u * threads < n_vec:
                            vi = (
                                base_v
                                if u == 0
                                else arith.addi(base_v, arith.constant(i32, u * threads))
                            )
                            if_v = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, vi, c_nv))
                            with ir.InsertionPoint(if_v.then_block):
                                elem_i64 = arith.shli(
                                    arith.extsi(i64, vi), arith.constant(i64, vec_shift)
                                )
                                if use_v8:
                                    if kind == "f32":
                                        _ptx_st_global_v8_f32(
                                            v_c, v_c, v_c, v_c, v_c, v_c, v_c, v_c, ref_ir, elem_i64
                                        )
                                    else:
                                        _ptx_st_global_v8_i32(
                                            v_c, v_c, v_c, v_c, v_c, v_c, v_c, v_c, ref_ir, elem_i64
                                        )
                                elif kind == "f32":
                                    _ptx_st_global_v4_f32(v_c, v_c, v_c, v_c, ref_ir, elem_i64)
                                else:
                                    _ptx_st_global_v4_i32(v_c, v_c, v_c, v_c, ref_ir, elem_i64)
                                scf.yield_([])
                tail = sz - tail_start
                if tail > 0:
                    is_tail = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.eq, bid_i32, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, tail)),
                    )
                    if_t = scf.IfOp(is_tail)
                    with ir.InsertionPoint(if_t.then_block):
                        t_idx = arith.index_cast(
                            idx_ty, arith.addi(arith.constant(i32, tail_start), tid_i32)
                        )
                        memref_d.store(v_c, ref_ir, [t_idx])
                        scf.yield_([])

        _run_init(rgb_r, alpha_r, nor_r, ft_r, ll_r, cnt_r)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_rgb,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_nor,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
        ),
        grid=(max(pl.cdiv(max_sz, step), 1),),
        num_threads=2,
        uninit_outputs=True,
        compiler_params=_NO_REDUCE,
        pdl_launch=True,
    )()


def _eval3d_lidar_fwd_pallas(
    m_1d: Array,
    q_1d: Array,
    s_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    tpack_1d: Array,
    t2e_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    *,
    n_imgs: int,
    C: int,
    N_safe: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    has_pair_count: bool,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """256-thread Pallas Mosaic GPU Eval3D LiDAR forward kernel for cdim <= 64."""
    n_pix = n_imgs * height * width
    total_tiles = n_imgs * n_tiles_per_img
    fwd_batch = 128 if cdim <= 8 else 64
    cache_col = cdim <= 16
    n_col_stored = cdim - 1 if use_hit_distance else cdim
    n_nor_rows = 3 if return_normals else 0
    n_sc_rows = 3 if use_hit_distance else 0
    # SoA SMEM rows: [0..8]=RS, [9..11]=m, [12]=op, [13..]=s?, rn?, col?
    row_s = 13
    row_rn = row_s + n_sc_rows
    row_col = row_rn + n_nor_rows
    n_attr = row_col + (n_col_stored if cache_col else 0)

    init_bufs = _init_lidar_fwd_pallas(n_pix, cdim, return_normals)
    n_ro = 15
    n_out = 6

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_out : n_ro + 2 * n_out]
        s_fgid_ref, s_attr_ref = k_args[n_ro + 2 * n_out :]
        tile_global_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_ro),
                *((_REF_RW,) * n_out),
                plgpu.RefType(),
                plgpu.RefType(),
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_fwd(ctx, *ir_args):
            del ctx
            (
                m_ir,
                q_ir,
                s_ir,
                col_ir,
                opa_ir,
                ro_ir,
                rd_ir,
                rv_ir,
                tpack_ir,
                t2e_ir,
                off_ir,
                fid_ir,
                bg_ir,
                msk_ir,
                pc_ir,
            ) = ir_args[:n_ro]
            out_rgb_ir, out_alpha_ir, out_nor_ir, out_ft_ir, out_ll_ir, out_cnt_ir = ir_args[
                n_ro : n_ro + n_out
            ]
            s_fgid_ir = ir_args[n_ro + n_out]
            s_attr_ir = ir_args[n_ro + n_out + 1]
            tile_global = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c256_i32 = arith.constant(i32, 256)
            c_batch_i32 = arith.constant(i32, fwd_batch)
            c_nisects = arith.constant(i32, n_isects)
            c_total_tiles = arith.constant(i32, total_tiles)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c1_f32 = arith.constant(f32, 1.0)
            cm1_f32 = arith.constant(f32, -1.0)
            c_neg_half_log2e = arith.constant(f32, float(_NEG_HALF_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_trans_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))
            c_s_eps = arith.constant(f32, 1e-8)
            c_grd_eps = arith.constant(f32, 1e-16)

            img_id = arith.divui(tile_global, arith.constant(i32, n_tiles_per_img))
            b_idx = arith.divui(img_id, arith.constant(i32, C))
            b_off_i32 = arith.muli(b_idx, arith.constant(i32, N_safe))
            local_tile = arith.remui(tile_global, arith.constant(i32, n_tiles_per_img))
            lt2 = arith.muli(arith.index_cast(idx_ty, local_tile), arith.constant(idx_ty, 2))
            elem_offset = memref_d.load(tpack_ir, [lt2])
            elem_count = memref_d.load(tpack_ir, [arith.addi(lt2, arith.constant(idx_ty, 1))])

            if_has_elem = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, elem_count, c0_i32))
            with ir.InsertionPoint(if_has_elem.then_block):
                tile_idx = arith.index_cast(idx_ty, tile_global)
                if has_mask:
                    msk_raw = memref_d.load(msk_ir, [tile_idx])
                    tile_enabled = arith.cmpi(
                        arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                    )
                else:
                    tile_enabled = c1_i1

                if has_pair_count:
                    pc_raw = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                    total_isects = _mlir_clamp_i32(pc_raw, c0_i32, c_nisects)
                else:
                    total_isects = c_nisects

                start_raw = memref_d.load(off_ir, [tile_idx])
                start = _mlir_clamp_i32(start_raw, c0_i32, total_isects)
                next_tg = arith.addi(tile_global, c1_i32)
                if_next = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, next_tg, c_total_tiles),
                    [i32],
                    has_else=True,
                )
                with ir.InsertionPoint(if_next.then_block):
                    end_next = memref_d.load(off_ir, [arith.index_cast(idx_ty, next_tg)])
                    scf.yield_([arith.minsi(end_next, total_isects)])
                with ir.InsertionPoint(if_next.else_block):
                    scf.yield_([total_isects])
                end_cand = if_next.results[0]
                end = arith.select(
                    arith.andi(tile_enabled, arith.cmpi(arith.CmpIPredicate.sge, end_cand, start)),
                    end_cand,
                    start,
                )

                # Outer stripe loop over elements in this tile (256 elements per stripe)
                s_loop = scf.WhileOp([i32], [c0_i32])
                s_before = s_loop.before.blocks.append(i32)
                s_after = s_loop.after.blocks.append(i32)
                with ir.InsertionPoint(s_before):
                    scf.ConditionOp(
                        arith.cmpi(arith.CmpIPredicate.slt, s_before.arguments[0], elem_count),
                        [s_before.arguments[0]],
                    )
                with ir.InsertionPoint(s_after):
                    stripe = s_after.arguments[0]
                    loc_e = arith.addi(stripe, tid_i32)
                    in_elem = arith.cmpi(arith.CmpIPredicate.slt, loc_e, elem_count)

                    if_ray = scf.IfOp(
                        in_elem, [i32, f32, f32, f32, f32, f32, f32, i1], has_else=True
                    )
                    with ir.InsertionPoint(if_ray.then_block):
                        e_idx = arith.index_cast(idx_ty, arith.addi(elem_offset, loc_e))
                        e2 = arith.muli(e_idx, arith.constant(idx_ty, 2))
                        px = memref_d.load(t2e_ir, [e2])
                        py = memref_d.load(t2e_ir, [arith.addi(e2, arith.constant(idx_ty, 1))])
                        pix_idx_val = arith.addi(
                            arith.muli(
                                arith.addi(
                                    arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                                    arith.index_cast(idx_ty, py),
                                ),
                                c_w_idx,
                            ),
                            arith.index_cast(idx_ty, px),
                        )
                        pix_i32 = arith.index_cast(i32, pix_idx_val)
                        p3 = arith.muli(pix_idx_val, arith.constant(idx_ty, 3))
                        rv_raw = memref_d.load(rv_ir, [pix_idx_val])
                        r_ok_v = arith.cmpi(
                            arith.CmpIPredicate.ne, rv_raw, arith.constant(rv_raw.type, 0)
                        )
                        scf.yield_(
                            [
                                pix_i32,
                                memref_d.load(ro_ir, [p3]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                memref_d.load(rd_ir, [p3]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                r_ok_v,
                            ]
                        )
                    with ir.InsertionPoint(if_ray.else_block):
                        scf.yield_([c0_i32, c0_f32, c0_f32, c0_f32, c0_f32, c0_f32, c1_f32, c0_i1])
                    pix_i32, ro0, ro1, ro2, rd0, rd1, rd2, r_ok = list(if_ray.results)
                    alive0 = arith.andi(in_elem, r_ok)

                    # State: [T, last_local, cnt, alive, *acc(cdim), *(n_acc0..2 if return_normals)]
                    st_tys = [f32, i32, i32, i1, *([f32] * (cdim + n_nor_rows))]
                    st_init = [c1_f32, cm1_i32, c0_i32, alive0, *([c0_f32] * (cdim + n_nor_rows))]

                    if_has_g = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.slt, start, end), st_tys, has_else=True
                    )
                    with ir.InsertionPoint(if_has_g.then_block):
                        b_tys = [i32, i1, *st_tys]
                        b_loop = scf.WhileOp(b_tys, [start, c1_i1, *st_init])
                        b_before = b_loop.before.blocks.append(*b_tys)
                        b_after = b_loop.after.blocks.append(*b_tys)
                        with ir.InsertionPoint(b_before):
                            scf.ConditionOp(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.slt, b_before.arguments[0], end),
                                    b_before.arguments[1],
                                ),
                                list(b_before.arguments),
                            )
                        with ir.InsertionPoint(b_after):
                            b_start = b_after.arguments[0]
                            st_cur = list(b_after.arguments[2:])
                            batch_len = arith.minsi(c_batch_i32, arith.subi(end, b_start))

                            def _st_s(row: int, val: ir.Value) -> None:
                                off = (
                                    tid
                                    if row == 0
                                    else arith.addi(arith.constant(idx_ty, row * fwd_batch), tid)
                                )
                                memref_d.store(val, s_attr_ir, [off])

                            if_pf = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.slt, tid_i32, batch_len)
                            )
                            with ir.InsertionPoint(if_pf.then_block):
                                flat_g = memref_d.load(
                                    fid_ir,
                                    [arith.index_cast(idx_ty, arith.addi(b_start, tid_i32))],
                                )
                                memref_d.store(flat_g, s_fgid_ir, [tid])
                                if_pg = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32)
                                )
                                with ir.InsertionPoint(if_pg.then_block):
                                    bg_i32 = arith.addi(
                                        b_off_i32,
                                        arith.remui(flat_g, arith.constant(i32, N_safe)),
                                    )
                                    bg_idx = arith.index_cast(idx_ty, bg_i32)
                                    i64 = ir.IntegerType.get_signless(64)
                                    g4_i64 = arith.shli(
                                        arith.extsi(i64, bg_i32), arith.constant(i64, 2)
                                    )
                                    qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, g4_i64)
                                    _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = (
                                        _mlir_quat_to_rot(qw, qx, qy, qz)
                                    )

                                    g3 = arith.muli(bg_idx, arith.constant(idx_ty, 3))
                                    s0 = memref_d.load(s_ir, [g3])
                                    s1 = memref_d.load(
                                        s_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                    )
                                    s2 = memref_d.load(
                                        s_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                    )
                                    is0 = _ptx_rcp_approx(_mlir_fmax_f32(s0, c_s_eps))
                                    is1 = _ptx_rcp_approx(_mlir_fmax_f32(s1, c_s_eps))
                                    is2 = _ptx_rcp_approx(_mlir_fmax_f32(s2, c_s_eps))

                                    _st_s(0, arith.mulf(r00, is0))
                                    _st_s(1, arith.mulf(r10, is0))
                                    _st_s(2, arith.mulf(r20, is0))
                                    _st_s(3, arith.mulf(r01, is1))
                                    _st_s(4, arith.mulf(r11, is1))
                                    _st_s(5, arith.mulf(r21, is1))
                                    _st_s(6, arith.mulf(r02, is2))
                                    _st_s(7, arith.mulf(r12, is2))
                                    _st_s(8, arith.mulf(r22, is2))
                                    _st_s(9, memref_d.load(m_ir, [g3]))
                                    _st_s(
                                        10,
                                        memref_d.load(
                                            m_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                    )
                                    _st_s(
                                        11,
                                        memref_d.load(
                                            m_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                    )
                                    fg_idx = arith.index_cast(idx_ty, flat_g)
                                    _st_s(12, memref_d.load(opa_ir, [fg_idx]))
                                    if use_hit_distance:
                                        _st_s(row_s, s0)
                                        _st_s(row_s + 1, s1)
                                        _st_s(row_s + 2, s2)
                                    if return_normals:
                                        _st_s(row_rn, r02)
                                        _st_s(row_rn + 1, r12)
                                        _st_s(row_rn + 2, r22)
                                    if cache_col and n_col_stored > 0:
                                        cb = (
                                            fg_idx
                                            if cdim == 1
                                            else arith.muli(fg_idx, arith.constant(idx_ty, cdim))
                                        )
                                        for c in range(n_col_stored):
                                            c_off = (
                                                cb
                                                if c == 0
                                                else arith.addi(cb, arith.constant(idx_ty, c))
                                            )
                                            _st_s(row_col + c, memref_d.load(col_ir, [c_off]))
                                    scf.yield_([])
                                scf.yield_([])
                            gpu_d.barrier()

                            # Inner warp-accelerated k loop
                            batch_off = arith.subi(b_start, start)
                            k_tys = [i32, *st_tys]
                            k_loop = scf.WhileOp(k_tys, [c0_i32, *st_cur])
                            k_before = k_loop.before.blocks.append(*k_tys)
                            k_after = k_loop.after.blocks.append(*k_tys)
                            with ir.InsertionPoint(k_before):
                                k_v = k_before.arguments[0]
                                any_w = _ptx_vote_any(k_before.arguments[4])
                                scf.ConditionOp(
                                    arith.andi(
                                        arith.cmpi(arith.CmpIPredicate.slt, k_v, batch_len),
                                        any_w,
                                    ),
                                    list(k_before.arguments),
                                )
                            with ir.InsertionPoint(k_after):
                                k_v = k_after.arguments[0]
                                T_v = k_after.arguments[1]
                                last_v = k_after.arguments[2]
                                cnt_v = k_after.arguments[3]
                                alive_v = k_after.arguments[4]
                                acc_v = list(k_after.arguments[5 : 5 + cdim])
                                n_acc_v = list(k_after.arguments[5 + cdim :])
                                k_idx = arith.index_cast(idx_ty, k_v)

                                def _ld_s(row: int) -> ir.Value:
                                    off = (
                                        k_idx
                                        if row == 0
                                        else arith.addi(
                                            arith.constant(idx_ty, row * fwd_batch), k_idx
                                        )
                                    )
                                    return memref_d.load(s_attr_ir, [off])

                                if_al = scf.IfOp(alive_v, st_tys, has_else=True)
                                with ir.InsertionPoint(if_al.then_block):
                                    flat_gk = memref_d.load(s_fgid_ir, [k_idx])
                                    if_okg = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.sge, flat_gk, c0_i32),
                                        st_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_okg.then_block):
                                        d0 = arith.subf(ro0, _ld_s(9))
                                        d1 = arith.subf(ro1, _ld_s(10))
                                        d2 = arith.subf(ro2, _ld_s(11))
                                        rs00, rs01, rs02 = _ld_s(0), _ld_s(1), _ld_s(2)
                                        rs10, rs11, rs12 = _ld_s(3), _ld_s(4), _ld_s(5)
                                        rs20, rs21, rs22 = _ld_s(6), _ld_s(7), _ld_s(8)
                                        gro0 = math_d.fma(
                                            rs00, d0, math_d.fma(rs01, d1, arith.mulf(rs02, d2))
                                        )
                                        gro1 = math_d.fma(
                                            rs10, d0, math_d.fma(rs11, d1, arith.mulf(rs12, d2))
                                        )
                                        gro2 = math_d.fma(
                                            rs20, d0, math_d.fma(rs21, d1, arith.mulf(rs22, d2))
                                        )
                                        grdr0 = math_d.fma(
                                            rs00, rd0, math_d.fma(rs01, rd1, arith.mulf(rs02, rd2))
                                        )
                                        grdr1 = math_d.fma(
                                            rs10, rd0, math_d.fma(rs11, rd1, arith.mulf(rs12, rd2))
                                        )
                                        grdr2 = math_d.fma(
                                            rs20, rd0, math_d.fma(rs21, rd1, arith.mulf(rs22, rd2))
                                        )
                                        grd_n2 = math_d.fma(
                                            grdr0,
                                            grdr0,
                                            math_d.fma(grdr1, grdr1, arith.mulf(grdr2, grdr2)),
                                        )
                                        grd_inv = _ptx_rsqrt_approx(
                                            _mlir_fmax_f32(grd_n2, c_grd_eps)
                                        )
                                        grd0 = arith.mulf(grdr0, grd_inv)
                                        grd1 = arith.mulf(grdr1, grd_inv)
                                        grd2 = arith.mulf(grdr2, grd_inv)
                                        t_hit = arith.negf(
                                            math_d.fma(
                                                grd0,
                                                gro0,
                                                math_d.fma(grd1, gro1, arith.mulf(grd2, gro2)),
                                            )
                                        )
                                        if_th = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, t_hit, c0_f32),
                                            st_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_th.then_block):
                                            cx = arith.subf(
                                                arith.mulf(grd1, gro2), arith.mulf(grd2, gro1)
                                            )
                                            cy = arith.subf(
                                                arith.mulf(grd2, gro0), arith.mulf(grd0, gro2)
                                            )
                                            cz = arith.subf(
                                                arith.mulf(grd0, gro1), arith.mulf(grd1, gro0)
                                            )
                                            dist2 = math_d.fma(
                                                cx, cx, math_d.fma(cy, cy, arith.mulf(cz, cz))
                                            )
                                            vis = _ptx_ex2_approx(
                                                arith.mulf(c_neg_half_log2e, dist2)
                                            )
                                            alpha = _mlir_fmin_f32(
                                                c_max_alpha, arith.mulf(_ld_s(12), vis)
                                            )
                                            if_a = scf.IfOp(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGE, alpha, c_alpha_thr
                                                ),
                                                st_tys,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_a.then_block):
                                                next_T = arith.mulf(T_v, arith.subf(c1_f32, alpha))
                                                if_stop = scf.IfOp(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OLE, next_T, c_trans_thr
                                                    ),
                                                    st_tys,
                                                    has_else=True,
                                                )
                                                with ir.InsertionPoint(if_stop.then_block):
                                                    scf.yield_(
                                                        [
                                                            T_v,
                                                            last_v,
                                                            cnt_v,
                                                            c0_i1,
                                                            *acc_v,
                                                            *n_acc_v,
                                                        ]
                                                    )
                                                with ir.InsertionPoint(if_stop.else_block):
                                                    fac = arith.mulf(alpha, T_v)
                                                    acc_new: list[ir.Value] = []
                                                    if not cache_col and n_col_stored > 0:
                                                        fg_k_idx = arith.index_cast(idx_ty, flat_gk)
                                                        col_base_k = arith.muli(
                                                            fg_k_idx, arith.constant(idx_ty, cdim)
                                                        )
                                                    else:
                                                        col_base_k = None
                                                    for c in range(cdim):
                                                        if use_hit_distance and c == cdim - 1:
                                                            hv0 = arith.mulf(
                                                                arith.mulf(_ld_s(row_s), grd0),
                                                                t_hit,
                                                            )
                                                            hv1 = arith.mulf(
                                                                arith.mulf(_ld_s(row_s + 1), grd1),
                                                                t_hit,
                                                            )
                                                            hv2 = arith.mulf(
                                                                arith.mulf(_ld_s(row_s + 2), grd2),
                                                                t_hit,
                                                            )
                                                            hd = math_d.sqrt(
                                                                math_d.fma(
                                                                    hv0,
                                                                    hv0,
                                                                    math_d.fma(
                                                                        hv1,
                                                                        hv1,
                                                                        arith.mulf(hv2, hv2),
                                                                    ),
                                                                )
                                                            )
                                                            acc_new.append(
                                                                math_d.fma(fac, hd, acc_v[c])
                                                            )
                                                        else:
                                                            if cache_col:
                                                                col_c = _ld_s(row_col + c)
                                                            else:
                                                                assert col_base_k is not None
                                                                c_off = (
                                                                    col_base_k
                                                                    if c == 0
                                                                    else arith.addi(
                                                                        col_base_k,
                                                                        arith.constant(idx_ty, c),
                                                                    )
                                                                )
                                                                col_c = memref_d.load(
                                                                    col_ir, [c_off]
                                                                )
                                                            acc_new.append(
                                                                math_d.fma(fac, col_c, acc_v[c])
                                                            )
                                                    n_acc_new: list[ir.Value] = []
                                                    if return_normals:
                                                        rn0 = _ld_s(row_rn)
                                                        rn1 = _ld_s(row_rn + 1)
                                                        rn2 = _ld_s(row_rn + 2)
                                                        ndot = math_d.fma(
                                                            rn0,
                                                            rd0,
                                                            math_d.fma(
                                                                rn1, rd1, arith.mulf(rn2, rd2)
                                                            ),
                                                        )
                                                        sgn = arith.select(
                                                            arith.cmpf(
                                                                arith.CmpFPredicate.OGT,
                                                                ndot,
                                                                c0_f32,
                                                            ),
                                                            cm1_f32,
                                                            c1_f32,
                                                        )
                                                        sfac = arith.mulf(fac, sgn)
                                                        n_acc_new = [
                                                            math_d.fma(sfac, rn0, n_acc_v[0]),
                                                            math_d.fma(sfac, rn1, n_acc_v[1]),
                                                            math_d.fma(sfac, rn2, n_acc_v[2]),
                                                        ]
                                                    scf.yield_(
                                                        [
                                                            next_T,
                                                            arith.addi(batch_off, k_v),
                                                            arith.addi(cnt_v, c1_i32),
                                                            c1_i1,
                                                            *acc_new,
                                                            *n_acc_new,
                                                        ]
                                                    )
                                                scf.yield_(list(if_stop.results))
                                            with ir.InsertionPoint(if_a.else_block):
                                                scf.yield_(
                                                    [T_v, last_v, cnt_v, c1_i1, *acc_v, *n_acc_v]
                                                )
                                            scf.yield_(list(if_a.results))
                                        with ir.InsertionPoint(if_th.else_block):
                                            scf.yield_(
                                                [T_v, last_v, cnt_v, c1_i1, *acc_v, *n_acc_v]
                                            )
                                        scf.yield_(list(if_th.results))
                                    with ir.InsertionPoint(if_okg.else_block):
                                        scf.yield_([T_v, last_v, cnt_v, c0_i1, *acc_v, *n_acc_v])
                                    scf.yield_(list(if_okg.results))
                                with ir.InsertionPoint(if_al.else_block):
                                    scf.yield_([T_v, last_v, cnt_v, c0_i1, *acc_v, *n_acc_v])
                                scf.yield_([arith.addi(k_v, c1_i32), *list(if_al.results)])

                            st_next = list(k_loop.results[1:])
                            block_active = _ptx_bar_red_or_cta(st_next[3])
                            scf.yield_([arith.addi(b_start, c_batch_i32), block_active, *st_next])
                        scf.yield_(list(b_loop.results[2:]))
                    with ir.InsertionPoint(if_has_g.else_block):
                        scf.yield_(st_init)

                    st_fin = list(if_has_g.results)
                    T_fin = st_fin[0]
                    last_fin = st_fin[1]
                    cnt_fin = st_fin[2]
                    acc_fin = st_fin[4 : 4 + cdim]
                    n_acc_fin = st_fin[4 + cdim :]

                    if_wr = scf.IfOp(in_elem)
                    with ir.InsertionPoint(if_wr.then_block):
                        p_idx = arith.index_cast(idx_ty, pix_i32)
                        rgb_base = (
                            p_idx if cdim == 1 else arith.muli(p_idx, arith.constant(idx_ty, cdim))
                        )
                        if has_bg:
                            bg_base = (
                                arith.index_cast(idx_ty, img_id)
                                if cdim == 1
                                else arith.muli(
                                    arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, cdim)
                                )
                            )
                        else:
                            bg_base = None
                        for c in range(cdim):
                            val = acc_fin[c]
                            if has_bg:
                                assert bg_base is not None
                                b_off = (
                                    bg_base
                                    if c == 0
                                    else arith.addi(bg_base, arith.constant(idx_ty, c))
                                )
                                val = math_d.fma(T_fin, memref_d.load(bg_ir, [b_off]), val)
                            o_off = (
                                rgb_base
                                if c == 0
                                else arith.addi(rgb_base, arith.constant(idx_ty, c))
                            )
                            memref_d.store(val, out_rgb_ir, [o_off])
                        memref_d.store(arith.subf(c1_f32, T_fin), out_alpha_ir, [p_idx])
                        memref_d.store(T_fin, out_ft_ir, [p_idx])
                        memref_d.store(last_fin, out_ll_ir, [p_idx])
                        memref_d.store(cnt_fin, out_cnt_ir, [p_idx])
                        if return_normals:
                            p3 = arith.muli(p_idx, arith.constant(idx_ty, 3))
                            memref_d.store(n_acc_fin[0], out_nor_ir, [p3])
                            memref_d.store(
                                n_acc_fin[1],
                                out_nor_ir,
                                [arith.addi(p3, arith.constant(idx_ty, 1))],
                            )
                            memref_d.store(
                                n_acc_fin[2],
                                out_nor_ir,
                                [arith.addi(p3, arith.constant(idx_ty, 2))],
                            )
                        scf.yield_([])

                    gpu_d.barrier()
                    scf.yield_([arith.addi(stripe, c256_i32)])
                scf.yield_([])

        _run_fwd(*ro_refs, *out_refs, s_fgid_ref, s_attr_ref, tile_global_arg)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_pix * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.float32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
            jax.ShapeDtypeStruct((n_pix,), jnp.int32),
        ),
        grid=(total_tiles,),
        input_output_aliases={n_ro + i: i for i in range(n_out)},
        scratch_types=(
            plgpu.SMEM((fwd_batch,), jnp.int32),
            plgpu.SMEM((n_attr * fwd_batch,), jnp.float32),
        ),
        num_threads=2,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m_1d,
        q_1d,
        s_1d,
        col_1d,
        opa_1d,
        ro_1d,
        rd_1d,
        rv_1d,
        tpack_1d,
        t2e_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        pc_1d,
        *init_bufs,
    )


def _eval3d_lidar_bwd_pallas(
    m_1d: Array,
    q_1d: Array,
    s_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    tpack_1d: Array,
    t2e_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    *,
    B: int,
    n_imgs: int,
    C: int,
    N_safe: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    compute_ray_grad: bool,
    has_rgb_grad: bool,
    has_alpha_grad: bool,
    has_normal_grad: bool,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """256-thread Pallas Mosaic GPU Eval3D LiDAR analytical backward kernel for cdim <= 64."""
    bn = max(B * N_safe, 1)
    in_c = max(n_imgs * N_safe, 1)
    n_pix = max(n_imgs * height * width, 1)
    total_tiles = n_imgs * n_tiles_per_img
    bwd_batch = 64
    cache_col = cdim <= 16 and has_rgb_grad
    reg_vr = cdim <= 16 and has_rgb_grad
    eff_hit_dist = use_hit_distance and has_rgb_grad
    eff_normal_grad = return_normals and has_normal_grad
    n_col_stored = (cdim - 1 if use_hit_distance else cdim) if has_rgb_grad else 0
    # SoA SMEM rows: [0..8]=R, [9..11]=is, [12..14]=s, [15..17]=m, [18..22]=(w,x,y,z,q_inv), [23]=op, [24..]=col?
    row_col = 24
    n_bwd_attr = row_col + (n_col_stored if cache_col else 0)

    out_sizes = (
        bn * 3,
        bn * 4,
        bn * 3,
        in_c * cdim,
        in_c,
        n_imgs * cdim if has_bg else 1,
        n_pix * 3 if compute_ray_grad else 1,
        n_pix * 3 if compute_ray_grad else 1,
    )
    zero_bufs = mgpu_zero_buffers(out_sizes)
    if not (has_rgb_grad or has_alpha_grad or eff_normal_grad):
        return zero_bufs

    n_ro = 19
    n_out = 8

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_out : n_ro + 2 * n_out]
        s_fgid_ref, s_wmax_ref, s_attr_ref = k_args[n_ro + 2 * n_out :]
        tile_global_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_ro),
                *((_REF_RW,) * n_out),
                plgpu.RefType(),
                plgpu.RefType(),
                plgpu.RefType(),
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_bwd(ctx, *ir_args):
            del ctx
            (
                m_ir,
                q_ir,
                s_ir,
                col_ir,
                opa_ir,
                ro_ir,
                rd_ir,
                rv_ir,
                tpack_ir,
                t2e_ir,
                off_ir,
                fid_ir,
                bg_ir,
                msk_ir,
                ft_ir,
                ll_ir,
                vrgb_ir,
                va_ir,
                vnor_ir,
            ) = ir_args[:n_ro]
            g_m_ir, g_q_ir, g_s_ir, g_col_ir, g_opa_ir, g_bg_ir, g_ro_ir, g_rd_ir = ir_args[
                n_ro : n_ro + n_out
            ]
            s_fgid_ir = ir_args[n_ro + n_out]
            s_wmax_ir = ir_args[n_ro + n_out + 1]
            s_attr_ir = ir_args[n_ro + n_out + 2]
            tile_global = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            warp_idx = arith.index_cast(idx_ty, warp)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c256_i32 = arith.constant(i32, 256)
            c_batch_i32 = arith.constant(i32, bwd_batch)
            c_nisects = arith.constant(i32, n_isects)
            c_cdim_i32 = arith.constant(i32, cdim)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)
            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32)

            c0_f32 = arith.constant(f32, 0.0)
            c1_f32 = arith.constant(f32, 1.0)
            cm05_f32 = arith.constant(f32, -0.5)
            cm1_f32 = arith.constant(f32, -1.0)
            c2_f32 = arith.constant(f32, 2.0)
            c_neg_half_log2e = arith.constant(f32, float(_NEG_HALF_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_min_oma = arith.constant(f32, float(MIN_ONE_MINUS_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_s_eps = arith.constant(f32, 1e-8)
            c_hd_eps = arith.constant(f32, 1e-12)
            c_grd_eps = arith.constant(f32, 1e-16)

            img_id = arith.divui(tile_global, arith.constant(i32, n_tiles_per_img))
            b_idx = arith.divui(img_id, arith.constant(i32, C))
            b_off_i32 = arith.muli(b_idx, arith.constant(i32, N_safe))
            local_tile = arith.remui(tile_global, arith.constant(i32, n_tiles_per_img))
            lt2 = arith.muli(arith.index_cast(idx_ty, local_tile), arith.constant(idx_ty, 2))
            elem_offset = memref_d.load(tpack_ir, [lt2])
            elem_count = memref_d.load(tpack_ir, [arith.addi(lt2, arith.constant(idx_ty, 1))])

            if_has_elem = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, elem_count, c0_i32))
            with ir.InsertionPoint(if_has_elem.then_block):
                tile_idx = arith.index_cast(idx_ty, tile_global)
                if has_mask:
                    msk_raw = memref_d.load(msk_ir, [tile_idx])
                    tile_enabled = arith.cmpi(
                        arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                    )
                else:
                    tile_enabled = c1_i1
                start = memref_d.load(off_ir, [tile_idx])
                bg_base_i32 = img_id if cdim == 1 else arith.muli(img_id, c_cdim_i32)
                bg_base_idx = arith.index_cast(idx_ty, bg_base_i32)

                # Outer stripe loop over elements in this tile
                s_loop = scf.WhileOp([i32], [c0_i32])
                s_before = s_loop.before.blocks.append(i32)
                s_after = s_loop.after.blocks.append(i32)
                with ir.InsertionPoint(s_before):
                    scf.ConditionOp(
                        arith.cmpi(arith.CmpIPredicate.slt, s_before.arguments[0], elem_count),
                        [s_before.arguments[0]],
                    )
                with ir.InsertionPoint(s_after):
                    stripe = s_after.arguments[0]
                    loc_e = arith.addi(stripe, tid_i32)
                    in_elem = arith.cmpi(arith.CmpIPredicate.slt, loc_e, elem_count)

                    # Load pixel index, T_final, ray geometry, last_loc, v_a, v_normals
                    # [pix_i32, T_final, active_pix, last_loc, ro0..2, rd0..2, v_a, vn0..2]
                    pix_res_tys = [
                        i32,
                        f32,
                        i1,
                        i32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                        f32,
                    ]
                    if_pix = scf.IfOp(in_elem, pix_res_tys, has_else=True)
                    with ir.InsertionPoint(if_pix.then_block):
                        e_idx = arith.index_cast(idx_ty, arith.addi(elem_offset, loc_e))
                        e2 = arith.muli(e_idx, arith.constant(idx_ty, 2))
                        px = memref_d.load(t2e_ir, [e2])
                        py = memref_d.load(t2e_ir, [arith.addi(e2, arith.constant(idx_ty, 1))])
                        pix_idx_v = arith.addi(
                            arith.muli(
                                arith.addi(
                                    arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                                    arith.index_cast(idx_ty, py),
                                ),
                                c_w_idx,
                            ),
                            arith.index_cast(idx_ty, px),
                        )
                        pix_i32_v = arith.index_cast(i32, pix_idx_v)
                        tf_v = memref_d.load(ft_ir, [pix_idx_v])
                        rv_raw = memref_d.load(rv_ir, [pix_idx_v])
                        rv_ok = arith.cmpi(
                            arith.CmpIPredicate.ne, rv_raw, arith.constant(rv_raw.type, 0)
                        )
                        act_v = arith.andi(rv_ok, tile_enabled)
                        if_act = scf.IfOp(
                            act_v,
                            [i32, f32, f32, f32, f32, f32, f32, f32, f32, f32, f32],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_act.then_block):
                            p3 = arith.muli(pix_idx_v, arith.constant(idx_ty, 3))
                            ll_v = memref_d.load(ll_ir, [pix_idx_v])
                            va_v = memref_d.load(va_ir, [pix_idx_v]) if has_alpha_grad else c0_f32
                            if eff_normal_grad:
                                vn0_v = memref_d.load(vnor_ir, [p3])
                                vn1_v = memref_d.load(
                                    vnor_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]
                                )
                                vn2_v = memref_d.load(
                                    vnor_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]
                                )
                            else:
                                vn0_v = vn1_v = vn2_v = c0_f32
                            scf.yield_(
                                [
                                    ll_v,
                                    memref_d.load(ro_ir, [p3]),
                                    memref_d.load(
                                        ro_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]
                                    ),
                                    memref_d.load(
                                        ro_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]
                                    ),
                                    memref_d.load(rd_ir, [p3]),
                                    memref_d.load(
                                        rd_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]
                                    ),
                                    memref_d.load(
                                        rd_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]
                                    ),
                                    va_v,
                                    vn0_v,
                                    vn1_v,
                                    vn2_v,
                                ]
                            )
                        with ir.InsertionPoint(if_act.else_block):
                            scf.yield_(
                                [
                                    cm1_i32,
                                    c0_f32,
                                    c0_f32,
                                    c0_f32,
                                    c0_f32,
                                    c0_f32,
                                    c1_f32,
                                    c0_f32,
                                    c0_f32,
                                    c0_f32,
                                    c0_f32,
                                ]
                            )
                        scf.yield_([pix_i32_v, tf_v, act_v, *list(if_act.results)])
                    with ir.InsertionPoint(if_pix.else_block):
                        scf.yield_(
                            [
                                c0_i32,
                                c1_f32,
                                c0_i1,
                                cm1_i32,
                                c0_f32,
                                c0_f32,
                                c0_f32,
                                c0_f32,
                                c0_f32,
                                c1_f32,
                                c0_f32,
                                c0_f32,
                                c0_f32,
                                c0_f32,
                            ]
                        )
                    (
                        pix_i32,
                        T_final,
                        active_pix,
                        last_loc,
                        ro0,
                        ro1,
                        ro2,
                        rd0,
                        rd1,
                        rd2,
                        v_a,
                        vn0,
                        vn1,
                        vn2,
                    ) = list(if_pix.results)
                    pix_idx_val = arith.index_cast(idx_ty, pix_i32)
                    vrgb_base = (
                        pix_idx_val
                        if cdim == 1
                        else arith.muli(pix_idx_val, arith.constant(idx_ty, cdim))
                    )

                    # Load v_rgb (keep in registers if cdim <= 16) and compute bg_dot & g_bg atomics
                    bg_dot = c0_f32
                    vr_regs: list[ir.Value] = []
                    if has_rgb_grad and (reg_vr or has_bg):
                        for c in range(cdim):
                            if_vc = scf.IfOp(in_elem, [f32], has_else=True)
                            with ir.InsertionPoint(if_vc.then_block):
                                off_c = (
                                    vrgb_base
                                    if c == 0
                                    else arith.addi(vrgb_base, arith.constant(idx_ty, c))
                                )
                                scf.yield_([memref_d.load(vrgb_ir, [off_c])])
                            with ir.InsertionPoint(if_vc.else_block):
                                scf.yield_([c0_f32])
                            v_c = if_vc.results[0]
                            if reg_vr:
                                vr_regs.append(v_c)
                            if has_bg:
                                b_off = (
                                    bg_base_idx
                                    if c == 0
                                    else arith.addi(bg_base_idx, arith.constant(idx_ty, c))
                                )
                                bg_c = memref_d.load(bg_ir, [b_off])
                                bg_dot = math_d.fma(bg_c, v_c, bg_dot)
                                bg_sum = _mlir_warp_sum_f32(arith.mulf(T_final, v_c))
                                if_bg_em = scf.IfOp(
                                    arith.andi(
                                        is_l0, arith.cmpf(arith.CmpFPredicate.ONE, bg_sum, c0_f32)
                                    )
                                )
                                with ir.InsertionPoint(if_bg_em.then_block):
                                    dst_bg = (
                                        bg_base_i32
                                        if c == 0
                                        else arith.addi(bg_base_i32, arith.constant(i32, c))
                                    )
                                    _emit_atomic_add_elem(g_bg_ir, dst_bg, bg_sum, True)
                                    scf.yield_([])

                    # CTA-wide max last_loc (8 warps for 256 threads)
                    w_max = _mlir_warp_max_i32(arith.select(active_pix, last_loc, cm1_i32))
                    if_l0_mx = scf.IfOp(is_l0)
                    with ir.InsertionPoint(if_l0_mx.then_block):
                        memref_d.store(w_max, s_wmax_ir, [warp_idx])
                        scf.yield_([])
                    gpu_d.barrier()
                    tile_max = memref_d.load(s_wmax_ir, [arith.constant(idx_ty, 0)])
                    for w_i in range(1, 8):
                        tile_max = arith.maxsi(
                            tile_max, memref_d.load(s_wmax_ir, [arith.constant(idx_ty, w_i)])
                        )

                    # Loop-carried state across chunks and k:
                    # [T, *buf(cdim if has_rgb_grad else 0), *(buf_n0..2 if eff_normal_grad), *(gro0..2, grd0..2 if compute_ray_grad)]
                    n_buf = cdim if has_rgb_grad else 0
                    n_bn = 3 if eff_normal_grad else 0
                    n_rg = 6 if compute_ray_grad else 0
                    st_f_cnt = 1 + n_buf + n_bn + n_rg
                    st_tys = [f32] * st_f_cnt
                    st_init = [T_final, *([c0_f32] * (st_f_cnt - 1))]
                    va_minus_bg = arith.subf(v_a, bg_dot)

                    chunk_end0 = arith.addi(tile_max, c1_i32)
                    c_tys = [i32, *st_tys]
                    c_loop = scf.WhileOp(c_tys, [chunk_end0, *st_init])
                    c_before = c_loop.before.blocks.append(*c_tys)
                    c_after = c_loop.after.blocks.append(*c_tys)
                    with ir.InsertionPoint(c_before):
                        scf.ConditionOp(
                            arith.cmpi(arith.CmpIPredicate.sgt, c_before.arguments[0], c0_i32),
                            list(c_before.arguments),
                        )
                    with ir.InsertionPoint(c_after):
                        chunk_end = c_after.arguments[0]
                        st_c = list(c_after.arguments[1:])
                        chunk_start = arith.maxsi(c0_i32, arith.subi(chunk_end, c_batch_i32))
                        chunk_len = arith.subi(chunk_end, chunk_start)

                        def _st_b(row: int, val: ir.Value) -> None:
                            off = (
                                tid
                                if row == 0
                                else arith.addi(arith.constant(idx_ty, row * bwd_batch), tid)
                            )
                            memref_d.store(val, s_attr_ir, [off])

                        if_pf = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, chunk_len))
                        with ir.InsertionPoint(if_pf.then_block):
                            g_pos = arith.addi(arith.addi(start, chunk_start), tid_i32)
                            if_gp = scf.IfOp(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sge, g_pos, c0_i32),
                                    arith.cmpi(arith.CmpIPredicate.slt, g_pos, c_nisects),
                                ),
                                [i32],
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_gp.then_block):
                                scf.yield_(
                                    [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                )
                            with ir.InsertionPoint(if_gp.else_block):
                                scf.yield_([cm1_i32])
                            flat_g = if_gp.results[0]
                            memref_d.store(flat_g, s_fgid_ir, [tid])
                            if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32))
                            with ir.InsertionPoint(if_pg.then_block):
                                bg_i32 = arith.addi(
                                    b_off_i32,
                                    arith.remui(flat_g, arith.constant(i32, N_safe)),
                                )
                                bg_idx = arith.index_cast(idx_ty, bg_i32)
                                i64 = ir.IntegerType.get_signless(64)
                                g4_i64 = arith.shli(
                                    arith.extsi(i64, bg_i32), arith.constant(i64, 2)
                                )
                                qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, g4_i64)
                                q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22 = (
                                    _mlir_quat_to_rot(qw, qx, qy, qz)
                                )
                                _st_b(0, r00)
                                _st_b(1, r01)
                                _st_b(2, r02)
                                _st_b(3, r10)
                                _st_b(4, r11)
                                _st_b(5, r12)
                                _st_b(6, r20)
                                _st_b(7, r21)
                                _st_b(8, r22)

                                g3 = arith.muli(bg_idx, arith.constant(idx_ty, 3))
                                s0 = memref_d.load(s_ir, [g3])
                                s1 = memref_d.load(
                                    s_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                )
                                s2 = memref_d.load(
                                    s_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                )
                                _st_b(9, _ptx_rcp_approx(_mlir_fmax_f32(s0, c_s_eps)))
                                _st_b(10, _ptx_rcp_approx(_mlir_fmax_f32(s1, c_s_eps)))
                                _st_b(11, _ptx_rcp_approx(_mlir_fmax_f32(s2, c_s_eps)))
                                _st_b(12, s0)
                                _st_b(13, s1)
                                _st_b(14, s2)
                                _st_b(15, memref_d.load(m_ir, [g3]))
                                _st_b(
                                    16,
                                    memref_d.load(
                                        m_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                    ),
                                )
                                _st_b(
                                    17,
                                    memref_d.load(
                                        m_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                    ),
                                )
                                _st_b(18, w)
                                _st_b(19, x)
                                _st_b(20, y)
                                _st_b(21, z)
                                _st_b(22, q_inv)
                                fg_idx = arith.index_cast(idx_ty, flat_g)
                                _st_b(23, memref_d.load(opa_ir, [fg_idx]))
                                if cache_col and n_col_stored > 0:
                                    cb = (
                                        fg_idx
                                        if cdim == 1
                                        else arith.muli(fg_idx, arith.constant(idx_ty, cdim))
                                    )
                                    for c in range(n_col_stored):
                                        c_off = (
                                            cb
                                            if c == 0
                                            else arith.addi(cb, arith.constant(idx_ty, c))
                                        )
                                        _st_b(row_col + c, memref_d.load(col_ir, [c_off]))
                                scf.yield_([])
                            scf.yield_([])
                        gpu_d.barrier()

                        # Warp-uniform reverse loop over k
                        k0 = arith.select(
                            arith.cmpi(arith.CmpIPredicate.sle, chunk_start, w_max),
                            arith.minsi(
                                arith.subi(chunk_len, c1_i32), arith.subi(w_max, chunk_start)
                            ),
                            cm1_i32,
                        )
                        k_tys = [i32, *st_tys]
                        k_loop = scf.WhileOp(k_tys, [k0, *st_c])
                        k_before = k_loop.before.blocks.append(*k_tys)
                        k_after = k_loop.after.blocks.append(*k_tys)
                        with ir.InsertionPoint(k_before):
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.sge, k_before.arguments[0], c0_i32),
                                list(k_before.arguments),
                            )
                        with ir.InsertionPoint(k_after):
                            k_v = k_after.arguments[0]
                            st_k = list(k_after.arguments[1:])
                            T_v = st_k[0]
                            buf_v = st_k[1 : 1 + n_buf]
                            bn_v = st_k[1 + n_buf : 1 + n_buf + n_bn]
                            rg_v = st_k[1 + n_buf + n_bn :]

                            k_idx = arith.index_cast(idx_ty, k_v)
                            flat_gk = memref_d.load(s_fgid_ir, [k_idx])
                            loc_idx = arith.addi(chunk_start, k_v)

                            def _ld_b(row: int) -> ir.Value:
                                off = (
                                    k_idx
                                    if row == 0
                                    else arith.addi(arith.constant(idx_ty, row * bwd_batch), k_idx)
                                )
                                return memref_d.load(s_attr_ir, [off])

                            if_fgk = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.sge, flat_gk, c0_i32),
                                st_tys,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_fgk.then_block):
                                r00, r01, r02 = _ld_b(0), _ld_b(1), _ld_b(2)
                                r10, r11, r12 = _ld_b(3), _ld_b(4), _ld_b(5)
                                r20, r21, r22 = _ld_b(6), _ld_b(7), _ld_b(8)
                                is0, is1, is2 = _ld_b(9), _ld_b(10), _ld_b(11)
                                m0, m1, m2 = _ld_b(15), _ld_b(16), _ld_b(17)
                                op_k = _ld_b(23)

                                # Evaluate hit for active pixels with loc_idx <= last_loc
                                # [hit, alpha, raw_alpha, vis, t_hit, d0..2, gro0..2, grdr0..2, grd_inv, grd0..2, cx, cy, cz]
                                eval_tys = [i1, *([f32] * 20)]
                                can_eval = arith.andi(
                                    active_pix,
                                    arith.cmpi(arith.CmpIPredicate.sle, loc_idx, last_loc),
                                )
                                if_ev = scf.IfOp(can_eval, eval_tys, has_else=True)
                                with ir.InsertionPoint(if_ev.then_block):
                                    d0 = arith.subf(ro0, m0)
                                    d1 = arith.subf(ro1, m1)
                                    d2 = arith.subf(ro2, m2)
                                    gro0 = arith.mulf(
                                        math_d.fma(
                                            r00, d0, math_d.fma(r10, d1, arith.mulf(r20, d2))
                                        ),
                                        is0,
                                    )
                                    gro1 = arith.mulf(
                                        math_d.fma(
                                            r01, d0, math_d.fma(r11, d1, arith.mulf(r21, d2))
                                        ),
                                        is1,
                                    )
                                    gro2 = arith.mulf(
                                        math_d.fma(
                                            r02, d0, math_d.fma(r12, d1, arith.mulf(r22, d2))
                                        ),
                                        is2,
                                    )
                                    grdr0 = arith.mulf(
                                        math_d.fma(
                                            r00, rd0, math_d.fma(r10, rd1, arith.mulf(r20, rd2))
                                        ),
                                        is0,
                                    )
                                    grdr1 = arith.mulf(
                                        math_d.fma(
                                            r01, rd0, math_d.fma(r11, rd1, arith.mulf(r21, rd2))
                                        ),
                                        is1,
                                    )
                                    grdr2 = arith.mulf(
                                        math_d.fma(
                                            r02, rd0, math_d.fma(r12, rd1, arith.mulf(r22, rd2))
                                        ),
                                        is2,
                                    )
                                    grd_n2 = math_d.fma(
                                        grdr0,
                                        grdr0,
                                        math_d.fma(grdr1, grdr1, arith.mulf(grdr2, grdr2)),
                                    )
                                    grd_inv = _ptx_rsqrt_approx(_mlir_fmax_f32(grd_n2, c_grd_eps))
                                    grd0 = arith.mulf(grdr0, grd_inv)
                                    grd1 = arith.mulf(grdr1, grd_inv)
                                    grd2 = arith.mulf(grdr2, grd_inv)
                                    t_hit = arith.negf(
                                        math_d.fma(
                                            grd0,
                                            gro0,
                                            math_d.fma(grd1, gro1, arith.mulf(grd2, gro2)),
                                        )
                                    )
                                    if_th = scf.IfOp(
                                        arith.cmpf(arith.CmpFPredicate.OGE, t_hit, c0_f32),
                                        eval_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_th.then_block):
                                        cx = arith.subf(
                                            arith.mulf(grd1, gro2), arith.mulf(grd2, gro1)
                                        )
                                        cy = arith.subf(
                                            arith.mulf(grd2, gro0), arith.mulf(grd0, gro2)
                                        )
                                        cz = arith.subf(
                                            arith.mulf(grd0, gro1), arith.mulf(grd1, gro0)
                                        )
                                        dist2 = math_d.fma(
                                            cx, cx, math_d.fma(cy, cy, arith.mulf(cz, cz))
                                        )
                                        vis = _ptx_ex2_approx(arith.mulf(c_neg_half_log2e, dist2))
                                        raw_alpha = arith.mulf(op_k, vis)
                                        alpha = _mlir_fmin_f32(c_max_alpha, raw_alpha)
                                        hit_v = arith.cmpf(
                                            arith.CmpFPredicate.OGE, alpha, c_alpha_thr
                                        )
                                        scf.yield_(
                                            [
                                                hit_v,
                                                alpha,
                                                raw_alpha,
                                                vis,
                                                t_hit,
                                                d0,
                                                d1,
                                                d2,
                                                gro0,
                                                gro1,
                                                gro2,
                                                grdr0,
                                                grdr1,
                                                grdr2,
                                                grd_inv,
                                                grd0,
                                                grd1,
                                                grd2,
                                                cx,
                                                cy,
                                                cz,
                                            ]
                                        )
                                    with ir.InsertionPoint(if_th.else_block):
                                        scf.yield_([c0_i1, *([c0_f32] * 20)])
                                    scf.yield_(list(if_th.results))
                                with ir.InsertionPoint(if_ev.else_block):
                                    scf.yield_([c0_i1, *([c0_f32] * 20)])

                                (
                                    hit,
                                    alpha,
                                    raw_alpha,
                                    vis,
                                    t_hit,
                                    d0,
                                    d1,
                                    d2,
                                    gro0,
                                    gro1,
                                    gro2,
                                    grdr0,
                                    grdr1,
                                    grdr2,
                                    grd_inv,
                                    grd0,
                                    grd1,
                                    grd2,
                                    cx,
                                    cy,
                                    cz,
                                ) = list(if_ev.results)

                                if_any_hit = scf.IfOp(_ptx_vote_any(hit), st_tys, has_else=True)
                                with ir.InsertionPoint(if_any_hit.then_block):
                                    bg_idx_k = arith.addi(
                                        b_off_i32,
                                        arith.remui(flat_gk, arith.constant(i32, N_safe)),
                                    )
                                    s0, s1, s2 = _ld_b(12), _ld_b(13), _ld_b(14)
                                    w, x, y, z, q_inv = (
                                        _ld_b(18),
                                        _ld_b(19),
                                        _ld_b(20),
                                        _ld_b(21),
                                        _ld_b(22),
                                    )

                                    # Step 1: update T, compute ra, T_b, fac, initial va_term
                                    ra = _ptx_rcp_approx(
                                        _mlir_fmax_f32(c_min_oma, arith.subf(c1_f32, alpha))
                                    )
                                    T_b = arith.select(hit, arith.mulf(T_v, ra), T_v)
                                    fac = arith.select(hit, arith.mulf(alpha, T_b), c0_f32)
                                    va_term = arith.select(
                                        hit,
                                        arith.mulf(arith.mulf(T_final, ra), va_minus_bg),
                                        c0_f32,
                                    )

                                    # Step 2: per-channel va_term, buf update, and immediate warp-reduced g_col atomic
                                    buf_new: list[ir.Value] = []
                                    hv0 = hv1 = hv2 = hd = vr_last = c0_f32
                                    if has_rgb_grad:
                                        fg_k_idx = arith.index_cast(idx_ty, flat_gk)
                                        col_base_g = (
                                            fg_k_idx
                                            if cdim == 1
                                            else arith.muli(fg_k_idx, arith.constant(idx_ty, cdim))
                                        )
                                        col_base_i32 = (
                                            flat_gk
                                            if cdim == 1
                                            else arith.muli(flat_gk, c_cdim_i32)
                                        )
                                        for c in range(cdim):
                                            if reg_vr:
                                                vr_c = vr_regs[c]
                                            else:
                                                if_vrc = scf.IfOp(hit, [f32], has_else=True)
                                                with ir.InsertionPoint(if_vrc.then_block):
                                                    off_c = (
                                                        vrgb_base
                                                        if c == 0
                                                        else arith.addi(
                                                            vrgb_base, arith.constant(idx_ty, c)
                                                        )
                                                    )
                                                    scf.yield_([memref_d.load(vrgb_ir, [off_c])])
                                                with ir.InsertionPoint(if_vrc.else_block):
                                                    scf.yield_([c0_f32])
                                                vr_c = if_vrc.results[0]

                                            if use_hit_distance and c == cdim - 1:
                                                vr_last = vr_c
                                                hv0 = arith.mulf(arith.mulf(s0, grd0), t_hit)
                                                hv1 = arith.mulf(arith.mulf(s1, grd1), t_hit)
                                                hv2 = arith.mulf(arith.mulf(s2, grd2), t_hit)
                                                hd = math_d.sqrt(
                                                    math_d.fma(
                                                        hv0,
                                                        hv0,
                                                        math_d.fma(hv1, hv1, arith.mulf(hv2, hv2)),
                                                    )
                                                )
                                                term_c = arith.mulf(
                                                    arith.subf(
                                                        arith.mulf(hd, T_b),
                                                        arith.mulf(buf_v[c], ra),
                                                    ),
                                                    vr_c,
                                                )
                                                va_term = arith.select(
                                                    hit, arith.addf(va_term, term_c), va_term
                                                )
                                                buf_new.append(math_d.fma(hd, fac, buf_v[c]))
                                            else:
                                                if cache_col:
                                                    col_c = _ld_b(row_col + c)
                                                else:
                                                    c_off = (
                                                        col_base_g
                                                        if c == 0
                                                        else arith.addi(
                                                            col_base_g, arith.constant(idx_ty, c)
                                                        )
                                                    )
                                                    col_c = memref_d.load(col_ir, [c_off])
                                                gc_c = arith.mulf(fac, vr_c)
                                                term_c = arith.mulf(
                                                    arith.subf(
                                                        arith.mulf(col_c, T_b),
                                                        arith.mulf(buf_v[c], ra),
                                                    ),
                                                    vr_c,
                                                )
                                                va_term = arith.select(
                                                    hit, arith.addf(va_term, term_c), va_term
                                                )
                                                buf_new.append(math_d.fma(col_c, fac, buf_v[c]))
                                                gc_sum = _mlir_warp_sum_f32(gc_c)
                                                if_gc = scf.IfOp(
                                                    arith.andi(
                                                        is_l0,
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.ONE, gc_sum, c0_f32
                                                        ),
                                                    )
                                                )
                                                with ir.InsertionPoint(if_gc.then_block):
                                                    dst_c = (
                                                        col_base_i32
                                                        if c == 0
                                                        else arith.addi(
                                                            col_base_i32, arith.constant(i32, c)
                                                        )
                                                    )
                                                    _emit_atomic_add_elem(
                                                        g_col_ir, dst_c, gc_sum, True
                                                    )
                                                    scf.yield_([])

                                    # Step 3: per-hit geometric gradients + normal & ray state updates
                                    geom_tys = [f32] * (11 + n_bn + n_rg)
                                    if_h = scf.IfOp(hit, geom_tys, has_else=True)
                                    with ir.InsertionPoint(if_h.then_block):
                                        va_t = va_term
                                        sign_n = c1_f32
                                        bn_out: list[ir.Value] = []
                                        if eff_normal_grad:
                                            ndot = math_d.fma(
                                                r02, rd0, math_d.fma(r12, rd1, arith.mulf(r22, rd2))
                                            )
                                            sign_n = arith.select(
                                                arith.cmpf(arith.CmpFPredicate.OGT, ndot, c0_f32),
                                                cm1_f32,
                                                c1_f32,
                                            )
                                            nv0 = arith.mulf(sign_n, r02)
                                            nv1 = arith.mulf(sign_n, r12)
                                            nv2 = arith.mulf(sign_n, r22)
                                            va_t = math_d.fma(
                                                arith.subf(
                                                    arith.mulf(nv0, T_b), arith.mulf(bn_v[0], ra)
                                                ),
                                                vn0,
                                                va_t,
                                            )
                                            va_t = math_d.fma(
                                                arith.subf(
                                                    arith.mulf(nv1, T_b), arith.mulf(bn_v[1], ra)
                                                ),
                                                vn1,
                                                va_t,
                                            )
                                            va_t = math_d.fma(
                                                arith.subf(
                                                    arith.mulf(nv2, T_b), arith.mulf(bn_v[2], ra)
                                                ),
                                                vn2,
                                                va_t,
                                            )
                                            bn_out = [
                                                math_d.fma(nv0, fac, bn_v[0]),
                                                math_d.fma(nv1, fac, bn_v[1]),
                                                math_d.fma(nv2, fac, bn_v[2]),
                                            ]

                                        if_uncl = scf.IfOp(
                                            arith.cmpf(
                                                arith.CmpFPredicate.OLE, raw_alpha, c_max_alpha
                                            ),
                                            [f32] * 7,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_uncl.then_block):
                                            g_op_v = arith.mulf(vis, va_t)
                                            v_d2 = arith.mulf(arith.mulf(cm05_f32, raw_alpha), va_t)
                                            v2d2 = arith.mulf(c2_f32, v_d2)
                                            vcx = arith.mulf(v2d2, cx)
                                            vcy = arith.mulf(v2d2, cy)
                                            vcz = arith.mulf(v2d2, cz)
                                            scf.yield_(
                                                [
                                                    g_op_v,
                                                    arith.subf(
                                                        arith.mulf(gro1, vcz), arith.mulf(gro2, vcy)
                                                    ),
                                                    arith.subf(
                                                        arith.mulf(gro2, vcx), arith.mulf(gro0, vcz)
                                                    ),
                                                    arith.subf(
                                                        arith.mulf(gro0, vcy), arith.mulf(gro1, vcx)
                                                    ),
                                                    arith.subf(
                                                        arith.mulf(vcy, grd2), arith.mulf(vcz, grd1)
                                                    ),
                                                    arith.subf(
                                                        arith.mulf(vcz, grd0), arith.mulf(vcx, grd2)
                                                    ),
                                                    arith.subf(
                                                        arith.mulf(vcx, grd1), arith.mulf(vcy, grd0)
                                                    ),
                                                ]
                                            )
                                        with ir.InsertionPoint(if_uncl.else_block):
                                            scf.yield_([c0_f32] * 7)
                                        g_op, v_grd0, v_grd1, v_grd2, v_gro0, v_gro1, v_gro2 = list(
                                            if_uncl.results
                                        )

                                        gs0 = gs1 = gs2 = c0_f32
                                        if eff_hit_dist:
                                            if_hd = scf.IfOp(
                                                arith.cmpf(arith.CmpFPredicate.OGT, hd, c_hd_eps),
                                                [f32] * 9,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_hd.then_block):
                                                inv_hd = arith.mulf(
                                                    arith.mulf(fac, vr_last), _ptx_rcp_approx(hd)
                                                )
                                                vhv0 = arith.mulf(hv0, inv_hd)
                                                vhv1 = arith.mulf(hv1, inv_hd)
                                                vhv2 = arith.mulf(hv2, inv_hd)
                                                gs0_h = arith.mulf(arith.mulf(vhv0, grd0), t_hit)
                                                gs1_h = arith.mulf(arith.mulf(vhv1, grd1), t_hit)
                                                gs2_h = arith.mulf(arith.mulf(vhv2, grd2), t_hit)
                                                v_thit = math_d.fma(
                                                    arith.mulf(vhv0, s0),
                                                    grd0,
                                                    math_d.fma(
                                                        arith.mulf(vhv1, s1),
                                                        grd1,
                                                        arith.mulf(arith.mulf(vhv2, s2), grd2),
                                                    ),
                                                )
                                                ngrd0 = arith.subf(
                                                    math_d.fma(arith.mulf(vhv0, s0), t_hit, v_grd0),
                                                    arith.mulf(v_thit, gro0),
                                                )
                                                ngrd1 = arith.subf(
                                                    math_d.fma(arith.mulf(vhv1, s1), t_hit, v_grd1),
                                                    arith.mulf(v_thit, gro1),
                                                )
                                                ngrd2 = arith.subf(
                                                    math_d.fma(arith.mulf(vhv2, s2), t_hit, v_grd2),
                                                    arith.mulf(v_thit, gro2),
                                                )
                                                ngro0 = arith.subf(v_gro0, arith.mulf(v_thit, grd0))
                                                ngro1 = arith.subf(v_gro1, arith.mulf(v_thit, grd1))
                                                ngro2 = arith.subf(v_gro2, arith.mulf(v_thit, grd2))
                                                scf.yield_(
                                                    [
                                                        gs0_h,
                                                        gs1_h,
                                                        gs2_h,
                                                        ngrd0,
                                                        ngrd1,
                                                        ngrd2,
                                                        ngro0,
                                                        ngro1,
                                                        ngro2,
                                                    ]
                                                )
                                            with ir.InsertionPoint(if_hd.else_block):
                                                scf.yield_(
                                                    [
                                                        c0_f32,
                                                        c0_f32,
                                                        c0_f32,
                                                        v_grd0,
                                                        v_grd1,
                                                        v_grd2,
                                                        v_gro0,
                                                        v_gro1,
                                                        v_gro2,
                                                    ]
                                                )
                                            (
                                                gs0,
                                                gs1,
                                                gs2,
                                                v_grd0,
                                                v_grd1,
                                                v_grd2,
                                                v_gro0,
                                                v_gro1,
                                                v_gro2,
                                            ) = list(if_hd.results)

                                        dot_vg = math_d.fma(
                                            v_grd0,
                                            grd0,
                                            math_d.fma(v_grd1, grd1, arith.mulf(v_grd2, grd2)),
                                        )
                                        neg_dvg = arith.negf(dot_vg)
                                        v_grdr0 = arith.mulf(
                                            math_d.fma(neg_dvg, grd0, v_grd0), grd_inv
                                        )
                                        v_grdr1 = arith.mulf(
                                            math_d.fma(neg_dvg, grd1, v_grd1), grd_inv
                                        )
                                        v_grdr2 = arith.mulf(
                                            math_d.fma(neg_dvg, grd2, v_grd2), grd_inv
                                        )

                                        gs0 = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s0, c_s_eps),
                                            arith.subf(
                                                gs0,
                                                arith.mulf(
                                                    math_d.fma(
                                                        v_gro0, gro0, arith.mulf(v_grdr0, grdr0)
                                                    ),
                                                    is0,
                                                ),
                                            ),
                                            gs0,
                                        )
                                        gs1 = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s1, c_s_eps),
                                            arith.subf(
                                                gs1,
                                                arith.mulf(
                                                    math_d.fma(
                                                        v_gro1, gro1, arith.mulf(v_grdr1, grdr1)
                                                    ),
                                                    is1,
                                                ),
                                            ),
                                            gs1,
                                        )
                                        gs2 = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s2, c_s_eps),
                                            arith.subf(
                                                gs2,
                                                arith.mulf(
                                                    math_d.fma(
                                                        v_gro2, gro2, arith.mulf(v_grdr2, grdr2)
                                                    ),
                                                    is2,
                                                ),
                                            ),
                                            gs2,
                                        )

                                        vrtd0 = arith.mulf(v_gro0, is0)
                                        vrtd1 = arith.mulf(v_gro1, is1)
                                        vrtd2 = arith.mulf(v_gro2, is2)
                                        vrtr0 = arith.mulf(v_grdr0, is0)
                                        vrtr1 = arith.mulf(v_grdr1, is1)
                                        vrtr2 = arith.mulf(v_grdr2, is2)

                                        gm0 = arith.negf(
                                            math_d.fma(
                                                r00,
                                                vrtd0,
                                                math_d.fma(r01, vrtd1, arith.mulf(r02, vrtd2)),
                                            )
                                        )
                                        gm1 = arith.negf(
                                            math_d.fma(
                                                r10,
                                                vrtd0,
                                                math_d.fma(r11, vrtd1, arith.mulf(r12, vrtd2)),
                                            )
                                        )
                                        gm2 = arith.negf(
                                            math_d.fma(
                                                r20,
                                                vrtd0,
                                                math_d.fma(r21, vrtd1, arith.mulf(r22, vrtd2)),
                                            )
                                        )

                                        rg_out: list[ir.Value] = []
                                        if compute_ray_grad:
                                            rg_out = [
                                                arith.subf(rg_v[0], gm0),
                                                arith.subf(rg_v[1], gm1),
                                                arith.subf(rg_v[2], gm2),
                                                arith.addf(
                                                    rg_v[3],
                                                    math_d.fma(
                                                        r00,
                                                        vrtr0,
                                                        math_d.fma(
                                                            r01, vrtr1, arith.mulf(r02, vrtr2)
                                                        ),
                                                    ),
                                                ),
                                                arith.addf(
                                                    rg_v[4],
                                                    math_d.fma(
                                                        r10,
                                                        vrtr0,
                                                        math_d.fma(
                                                            r11, vrtr1, arith.mulf(r12, vrtr2)
                                                        ),
                                                    ),
                                                ),
                                                arith.addf(
                                                    rg_v[5],
                                                    math_d.fma(
                                                        r20,
                                                        vrtr0,
                                                        math_d.fma(
                                                            r21, vrtr1, arith.mulf(r22, vrtr2)
                                                        ),
                                                    ),
                                                ),
                                            ]

                                        vr00 = math_d.fma(d0, vrtd0, arith.mulf(rd0, vrtr0))
                                        vr01 = math_d.fma(d0, vrtd1, arith.mulf(rd0, vrtr1))
                                        vr02 = math_d.fma(d0, vrtd2, arith.mulf(rd0, vrtr2))
                                        vr10 = math_d.fma(d1, vrtd0, arith.mulf(rd1, vrtr0))
                                        vr11 = math_d.fma(d1, vrtd1, arith.mulf(rd1, vrtr1))
                                        vr12 = math_d.fma(d1, vrtd2, arith.mulf(rd1, vrtr2))
                                        vr20 = math_d.fma(d2, vrtd0, arith.mulf(rd2, vrtr0))
                                        vr21 = math_d.fma(d2, vrtd1, arith.mulf(rd2, vrtr1))
                                        vr22 = math_d.fma(d2, vrtd2, arith.mulf(rd2, vrtr2))
                                        if eff_normal_grad:
                                            sfac = arith.mulf(sign_n, fac)
                                            vr02 = math_d.fma(sfac, vn0, vr02)
                                            vr12 = math_d.fma(sfac, vn1, vr12)
                                            vr22 = math_d.fma(sfac, vn2, vr22)

                                        gq0, gq1, gq2, gq3 = _mlir_gq_from_vr(
                                            vr00,
                                            vr01,
                                            vr02,
                                            vr10,
                                            vr11,
                                            vr12,
                                            vr20,
                                            vr21,
                                            vr22,
                                            w,
                                            x,
                                            y,
                                            z,
                                            q_inv,
                                        )
                                        scf.yield_(
                                            [
                                                gm0,
                                                gm1,
                                                gm2,
                                                gq0,
                                                gq1,
                                                gq2,
                                                gq3,
                                                gs0,
                                                gs1,
                                                gs2,
                                                g_op,
                                                *bn_out,
                                                *rg_out,
                                            ]
                                        )
                                    with ir.InsertionPoint(if_h.else_block):
                                        scf.yield_([*([c0_f32] * 11), *bn_v, *rg_v])

                                    h_res = list(if_h.results)
                                    _mlir_bfly_reduce_11_and_atomic(
                                        h_res[:11],
                                        lane,
                                        bg_idx_k,
                                        flat_gk,
                                        g_m_ir,
                                        g_q_ir,
                                        g_s_ir,
                                        g_opa_ir,
                                    )
                                    bn_next = h_res[11 : 11 + n_bn]
                                    rg_next = h_res[11 + n_bn :]
                                    scf.yield_([T_b, *buf_new, *bn_next, *rg_next])
                                with ir.InsertionPoint(if_any_hit.else_block):
                                    scf.yield_(st_k)
                                scf.yield_(list(if_any_hit.results))
                            with ir.InsertionPoint(if_fgk.else_block):
                                scf.yield_(st_k)
                            scf.yield_([arith.subi(k_v, c1_i32), *list(if_fgk.results)])

                        gpu_d.barrier()
                        scf.yield_([chunk_start, *list(k_loop.results[1:])])

                    if compute_ray_grad:
                        rg_fin = list(c_loop.results[1 + 1 + n_buf + n_bn :])
                        if_st_rg = scf.IfOp(active_pix)
                        with ir.InsertionPoint(if_st_rg.then_block):
                            p3 = arith.muli(pix_idx_val, arith.constant(idx_ty, 3))
                            for j in range(3):
                                off_j = p3 if j == 0 else arith.addi(p3, arith.constant(idx_ty, j))
                                memref_d.store(rg_fin[j], g_ro_ir, [off_j])
                                memref_d.store(rg_fin[3 + j], g_rd_ir, [off_j])
                            scf.yield_([])

                    gpu_d.barrier()
                    scf.yield_([arith.addi(stripe, c256_i32)])
                scf.yield_([])

        _run_bwd(*ro_refs, *out_refs, s_fgid_ref, s_wmax_ref, s_attr_ref, tile_global_arg)

    return mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in out_sizes),
        grid=(total_tiles,),
        input_output_aliases={n_ro + i: i for i in range(n_out)},
        scratch_types=(
            plgpu.SMEM((bwd_batch,), jnp.int32),
            plgpu.SMEM((8,), jnp.int32),
            plgpu.SMEM((n_bwd_attr * bwd_batch,), jnp.float32),
        ),
        num_threads=2,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m_1d,
        q_1d,
        s_1d,
        col_1d,
        opa_1d,
        ro_1d,
        rd_1d,
        rv_1d,
        tpack_1d,
        t2e_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        ft_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        *zero_bufs,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29),
)
@vary_outputs
def _eval3d_lidar_pallas_op(
    m_bn: Array,
    q_bn: Array,
    s_bn: Array,
    col_in: Array,
    opa_in: Array,
    bg: Array,
    ro_a: Array,
    rd_a: Array,
    rv_a: Array,
    tpack: Array,
    t2e: Array,
    off_a: Array,
    fid_a: Array,
    msk_a: Array,
    pc_a: Array,
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    n_tiles_per_img: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    has_pair_count: bool,
    compute_ray_grad: bool,
):
    del B, compute_ray_grad
    N_safe = max(N, 1)
    n_isects_eff = 0 if N == 0 else n_isects
    m_safe = jnp.zeros((3,), jnp.float32) if N == 0 else m_bn.reshape(-1)
    q_safe = jnp.zeros((4,), jnp.float32) if N == 0 else q_bn.reshape(-1)
    s_safe = jnp.zeros((3,), jnp.float32) if N == 0 else s_bn.reshape(-1)
    col_safe = jnp.zeros((cdim,), jnp.float32) if N == 0 else col_in.reshape(-1)
    opa_safe = jnp.zeros((1,), jnp.float32) if N == 0 else opa_in.reshape(-1)
    rgb, alpha, rnor, _, last_local, cnt = _eval3d_lidar_fwd_pallas(
        m_safe,
        q_safe,
        s_safe,
        col_safe,
        opa_safe,
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        n_imgs=n_imgs,
        C=C,
        N_safe=N_safe,
        width=width,
        height=height,
        n_tiles_per_img=n_tiles_per_img,
        n_isects=n_isects_eff,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        has_pair_count=has_pair_count,
    )
    return rgb, alpha, rnor, last_local, cnt


def _eval3d_lidar_pallas_fwd(
    m_bn,
    q_bn,
    s_bn,
    col_in,
    opa_in,
    bg,
    ro_a,
    rd_a,
    rv_a,
    tpack,
    t2e,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    n_tiles_per_img,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    has_pair_count,
    compute_ray_grad,
):
    del B, compute_ray_grad
    m_bn = m_bn.value
    q_bn = q_bn.value
    s_bn = s_bn.value
    col_in = col_in.value
    opa_in = opa_in.value
    bg = bg.value
    ro_a = ro_a.value
    rd_a = rd_a.value
    rv_a = rv_a.value
    tpack = tpack.value
    t2e = t2e.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value

    N_safe = max(N, 1)
    n_isects_eff = 0 if N == 0 else n_isects
    m_safe = jnp.zeros((3,), jnp.float32) if N == 0 else m_bn.reshape(-1)
    q_safe = jnp.zeros((4,), jnp.float32) if N == 0 else q_bn.reshape(-1)
    s_safe = jnp.zeros((3,), jnp.float32) if N == 0 else s_bn.reshape(-1)
    col_safe = jnp.zeros((cdim,), jnp.float32) if N == 0 else col_in.reshape(-1)
    opa_safe = jnp.zeros((1,), jnp.float32) if N == 0 else opa_in.reshape(-1)
    rgb, alpha, rnor, final_t, last_local, cnt = _eval3d_lidar_fwd_pallas(
        m_safe,
        q_safe,
        s_safe,
        col_safe,
        opa_safe,
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        n_imgs=n_imgs,
        C=C,
        N_safe=N_safe,
        width=width,
        height=height,
        n_tiles_per_img=n_tiles_per_img,
        n_isects=n_isects_eff,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        has_pair_count=has_pair_count,
    )
    return (rgb, alpha, rnor, last_local, cnt), (
        m_bn,
        q_bn,
        s_bn,
        col_in,
        opa_in,
        bg,
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
    )


def _eval3d_lidar_pallas_bwd(
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    n_tiles_per_img,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    has_pair_count,
    compute_ray_grad,
    res,
    cotangents,
):
    del has_pair_count
    (
        m_bn,
        q_bn,
        s_bn,
        col_in,
        opa_in,
        bg,
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
    ) = res
    v_rgb, v_alpha, v_rnor, _, _ = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    has_rgb_grad = not isinstance(v_rgb, SymZero)
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    has_normal_grad = return_normals and (not isinstance(v_rnor, SymZero))
    v_rgb_f = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_rgb_grad
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_f = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_alpha_grad
        else v_alpha.astype(jnp.float32).reshape(-1)
    )
    v_rnor_f = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_normal_grad
        else v_rnor.astype(jnp.float32).reshape(-1)
    )

    N_safe = max(N, 1)
    n_isects_eff = 0 if N == 0 else n_isects
    m_safe = jnp.zeros((3,), jnp.float32) if N == 0 else m_bn.reshape(-1)
    q_safe = jnp.zeros((4,), jnp.float32) if N == 0 else q_bn.reshape(-1)
    s_safe = jnp.zeros((3,), jnp.float32) if N == 0 else s_bn.reshape(-1)
    col_safe = jnp.zeros((cdim,), jnp.float32) if N == 0 else col_in.reshape(-1)
    opa_safe = jnp.zeros((1,), jnp.float32) if N == 0 else opa_in.reshape(-1)

    gm, gq, gs, gcol, gop, gbg, gro, grd = _eval3d_lidar_bwd_pallas(
        m_safe,
        q_safe,
        s_safe,
        col_safe,
        opa_safe,
        ro_a,
        rd_a,
        rv_a,
        tpack,
        t2e,
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb_f,
        v_alpha_f,
        v_rnor_f,
        B=B,
        n_imgs=n_imgs,
        C=C,
        N_safe=N_safe,
        width=width,
        height=height,
        n_tiles_per_img=n_tiles_per_img,
        n_isects=n_isects_eff,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        compute_ray_grad=compute_ray_grad,
        has_rgb_grad=has_rgb_grad,
        has_alpha_grad=has_alpha_grad,
        has_normal_grad=has_normal_grad,
    )
    return (
        gm[: B * N * 3].reshape(B, N, 3),
        gq[: B * N * 4].reshape(B, N, 4),
        gs[: B * N * 3].reshape(B, N, 3),
        gcol[: n_imgs * N * cdim].reshape(n_imgs * N, cdim),
        gop[: n_imgs * N],
        gbg if has_bg else jnp.zeros_like(bg),
        gro[: ro_a.size].reshape(ro_a.shape) if compute_ray_grad else jnp.zeros_like(ro_a),
        grd[: rd_a.size].reshape(rd_a.shape) if compute_ray_grad else jnp.zeros_like(rd_a),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_eval3d_lidar_pallas_op.defvjp(
    vma_fwd(_eval3d_lidar_pallas_fwd), vma_bwd(_eval3d_lidar_pallas_bwd), symbolic_zeros=True
)


def rasterize_eval3d_lidar_pallas(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    ray_o: Array,
    ray_d: Array,
    ray_valid: Array,
    lidar: RowOffsetStructuredSpinningLidarModelParametersExt,
    image_width: int,
    image_height: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    return_sample_counts: bool = False,
    return_last_ids: bool = True,
    *,
    pair_count: Array | None = None,
    compute_ray_grad: bool = True,
) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
    """Pallas Mosaic GPU Eval3D rasterizer for Spinning LiDAR packed angular tiles."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(isect_offsets.shape[-3])
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = B * C
    n_tiles_per_img = TH * TW
    D = int(colors.shape[-1])
    if D <= 0 or D > 64:
        raise ValueError(f"rasterize_eval3d_lidar_pallas supports 1 <= cdim <= 64, got {D}")
    n_isects = int(flatten_ids.shape[0])
    out_shape = (*batch_shape, C, image_height, image_width)
    if n_imgs == 0 or image_width == 0 or image_height == 0 or n_tiles_per_img == 0:
        return (
            jnp.zeros((*out_shape, D), dtype=jnp.float32),
            jnp.zeros((*out_shape, 1), dtype=jnp.float32),
            jnp.full(out_shape, -1, dtype=jnp.int32) if return_last_ids else None,
            jnp.zeros(out_shape, dtype=jnp.int32) if return_sample_counts else None,
            jnp.zeros((*out_shape, 3), dtype=jnp.float32) if return_normals else None,
        )

    means_bn = means.astype(jnp.float32).reshape(B, N, 3)
    quats_bn = quats.astype(jnp.float32).reshape(B, N, 4)
    scales_bn = scales.astype(jnp.float32).reshape(B, N, 3)
    colors_in = colors.astype(jnp.float32).reshape(n_imgs * N, D)
    opas_in = opacities.astype(jnp.float32).reshape(n_imgs * N)

    ray_o_arr = jnp.asarray(ray_o, dtype=jnp.float32)
    ray_d_arr = jnp.asarray(ray_d, dtype=jnp.float32)
    ray_v_arr = jnp.asarray(ray_valid)
    if batch_shape and ray_o_arr.ndim == len(batch_shape) + 4:
        ray_o_arr = ray_o_arr.reshape(n_imgs, image_height, image_width, 3)
    if batch_shape and ray_d_arr.ndim == len(batch_shape) + 4:
        ray_d_arr = ray_d_arr.reshape(n_imgs, image_height, image_width, 3)
    if batch_shape and ray_v_arr.ndim == len(batch_shape) + 3:
        ray_v_arr = ray_v_arr.reshape(n_imgs, image_height, image_width)

    ro_1d = jnp.broadcast_to(ray_o_arr, (n_imgs, image_height, image_width, 3)).reshape(-1)
    rd_1d = jnp.broadcast_to(ray_d_arr, (n_imgs, image_height, image_width, 3)).reshape(-1)
    rv_1d = jax.lax.stop_gradient(
        jnp.broadcast_to(ray_v_arr, (n_imgs, image_height, image_width))
        .astype(jnp.int8)
        .reshape(-1)
    )
    if not compute_ray_grad:
        ro_1d = jax.lax.stop_gradient(ro_1d)
        rd_1d = jax.lax.stop_gradient(rd_1d)

    tpack = jnp.asarray(lidar.tiling.tiles_pack_info, dtype=jnp.int32).reshape(-1)
    t2e_raw = jnp.asarray(lidar.tiling.tiles_to_elements_map, dtype=jnp.int32).reshape(-1)
    t2e = jnp.zeros((2,), dtype=jnp.int32) if int(t2e_raw.size) == 0 else t2e_raw
    offsets_1d = isect_offsets.astype(jnp.int32).reshape(-1)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else _normalize_backgrounds(backgrounds, (*batch_shape, C), n_imgs, D, jnp.float32).reshape(
            -1
        )
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, (*batch_shape, C), n_imgs, TH, TW, jnp.int8).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    rgb, alpha, rnor, last_local, cnt = _eval3d_lidar_pallas_op(
        means_bn,
        quats_bn,
        scales_bn,
        colors_in,
        opas_in,
        bg_arg,
        ro_1d,
        rd_1d,
        rv_1d,
        tpack,
        t2e,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        B,
        n_imgs,
        C,
        N,
        image_width,
        image_height,
        n_tiles_per_img,
        n_isects,
        D,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        has_pc,
        compute_ray_grad,
    )
    return (
        rgb.reshape(*out_shape, D),
        alpha.reshape(*out_shape, 1),
        last_local.reshape(*out_shape) if return_last_ids else None,
        cnt.reshape(*out_shape) if return_sample_counts else None,
        rnor.reshape(*out_shape, 3) if return_normals else None,
    )


__all__ = ["isect_tiles_lidar_pallas", "rasterize_eval3d_lidar_pallas"]
