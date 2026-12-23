# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU spinning-LiDAR tile intersection kernels."""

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

from .._backend_utils import _check_isects, _isect_end_offsets
from .._constants import (
    ANGLE_TO_PIXEL_SCALING_FACTOR,
    bits_for_count,
)
from .._lidar import (
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
)
from ._mgpu import (
    _REF_RO,
    _REF_WO,
    mgpu_call,
)
from .isect import (
    _bucket_pairs,
    _fill_tail_pallas,
    _radix_sort_pairs_pallas,
)

_TWO_PI: float = 6.283185307179586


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
        grid=(cdiv(m_entries, block),),
        num_threads=2,
        uninit_outputs=True,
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
        grid=(cdiv(m_entries, block),),
        num_threads=2,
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

    end_offsets_ord = _isect_end_offsets(counts_ord, num_tiles)
    pair_count = end_offsets_ord[-1]

    slice_exact: int | None = None
    is_padded = max_isects is not None
    if max_isects is None:
        if isinstance(end_offsets_ord, jax.core.Tracer):
            alloc_pairs = min(m_entries * num_tiles, max(m_entries * 64, 8192))
            is_padded = True
        else:
            total = _check_isects(int(pair_count))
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
