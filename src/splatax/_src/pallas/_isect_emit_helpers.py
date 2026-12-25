# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Extracted MLIR tile-emit helper builder for Pallas isect."""

from __future__ import annotations

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    math as math_d,
    memref as memref_d,
    scf,
)

from ..constants import ALPHA_THRESHOLD
from ..kernel_utils import _accutile_tsm1
from ._isect_accutile import (
    _EMIT_WCAP,
    _mlir_aabb_tile_bounds,
    _mlir_accutile_chord,
    _mlir_accutile_setup,
    _mlir_accutile_span_bounds,
    _mlir_lp_disk_setup,
    _mlir_lp_disk_span,
    _mlir_union_spans,
)
from ._pair_sort_scan import _mlir_warp_scan_inc
from ._ptx import (
    _ptx_bar_warp_sync,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v4_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_u16_as_i32,
    _ptx_shfl_idx_i32,
    _ptx_st_shared_i32,
    _ptx_st_shared_u16_from_i32,
    _smem_addr_u32,
    _smem_base_u32,
)


def _make_emit_helpers_for_config(
    *,
    aos_geom,
    coalesced_emit,
    has_ell,
    has_lp,
    key_shift,
    key_u16,
    lp_filter_inv_sq,
    max_pairs,
    n_gauss_per_img,
    packed,
    tile_height,
    tile_n_bits,
    tile_size,
    tile_width,
    use_accutile,
):
    def _make_emit_helpers(
        m2r,
        radr,
        conr,
        opar,
        em2r,
        imgr,
        okr,
        ofr,
        s_keys_ir: ir.Value | None,
        s_fids_ir: ir.Value | None,
        lane_i32: ir.Value,
        w_sm_i32: ir.Value | None,
    ):
        idx_ty = ir.IndexType.get()
        i16 = ir.IntegerType.get_signless(16)
        i32 = ir.IntegerType.get_signless(32)
        i64 = ir.IntegerType.get_signless(64)
        f32 = ir.F32Type.get()
        c0_i32 = arith.constant(i32, 0)
        c1_i32 = arith.constant(i32, 1)
        c32_i32 = arith.constant(i32, 32)
        c1_idx = arith.constant(idx_ty, 1)
        c2_idx = arith.constant(idx_ty, 2)
        c3_idx = arith.constant(idx_ty, 3)
        c_tw = arith.constant(i32, tile_width)
        c_th = arith.constant(i32, tile_height)
        c_maxp = arith.constant(i32, max_pairs)
        c_inv_ts = arith.constant(f32, float(1.0 / tile_size))
        sk_base = _smem_base_u32(s_keys_ir) if s_keys_ir is not None else None
        sf_base = _smem_base_u32(s_fids_ir) if s_fids_ir is not None else None

        def _store_gmem(k_i32: ir.Value, fid_v: ir.Value, sl_i32: ir.Value) -> None:
            if_cw = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, sl_i32, c_maxp))
            with ir.InsertionPoint(if_cw.then_block):
                sl_idx = arith.index_cast(idx_ty, sl_i32)
                memref_d.store(arith.trunci(i16, k_i32) if key_u16 else k_i32, okr, [sl_idx])
                memref_d.store(fid_v, ofr, [sl_idx])
                scf.yield_([])

        def _store_smem_w(k_i32: ir.Value, fid_v: ir.Value, rel_slot: ir.Value) -> None:
            assert sk_base is not None and sf_base is not None and w_sm_i32 is not None
            if_ok = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, rel_slot, arith.constant(i32, _EMIT_WCAP))
            )
            with ir.InsertionPoint(if_ok.then_block):
                s_pos = arith.addi(w_sm_i32, rel_slot)
                k_addr = _smem_addr_u32(sk_base, s_pos, key_shift)
                if key_u16:
                    _ptx_st_shared_u16_from_i32(k_i32, k_addr)
                else:
                    _ptx_st_shared_i32(k_i32, k_addr)
                _ptx_st_shared_i32(fid_v, _smem_addr_u32(sf_base, s_pos, 2))
                scf.yield_([])

        def _flush_smem_to_gmem(g_start: ir.Value, count_tot: ir.Value) -> None:
            assert sk_base is not None and sf_base is not None and w_sm_i32 is not None
            _ptx_bar_warp_sync()
            p_for = scf.ForOp(lane_i32, count_tot, c32_i32)
            with ir.InsertionPoint(p_for.body):
                p_v = p_for.induction_variable
                sl_v = arith.addi(g_start, p_v)
                if_cw = scf.IfOp(
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, sl_v, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, sl_v, c_maxp),
                    )
                )
                with ir.InsertionPoint(if_cw.then_block):
                    s_pos = arith.addi(w_sm_i32, p_v)
                    k_addr = _smem_addr_u32(sk_base, s_pos, key_shift)
                    kv = (
                        _ptx_ld_shared_u16_as_i32(k_addr) if key_u16 else _ptx_ld_shared_i32(k_addr)
                    )
                    fv = _ptx_ld_shared_i32(_smem_addr_u32(sf_base, s_pos, 2))
                    sl_idx = arith.index_cast(idx_ty, sl_v)
                    memref_d.store(arith.trunci(i16, kv) if key_u16 else kv, okr, [sl_idx])
                    memref_d.store(fv, ofr, [sl_idx])
                    scf.yield_([])
                scf.yield_([])

        def _prefix_for_fid(flat_id: ir.Value) -> ir.Value:
            if packed:
                img_id = memref_d.load(imgr, [arith.index_cast(idx_ty, flat_id)])
            else:
                img_id = arith.divui(flat_id, arith.constant(i32, n_gauss_per_img))
            return (
                img_id if tile_n_bits == 0 else arith.shli(img_id, arith.constant(i32, tile_n_bits))
            )

        def _emit_one_per_thread(
            flat_id: ir.Value, out_id: ir.Value, base_slot: ir.Value, store_fn
        ) -> None:
            prefix = _prefix_for_fid(flat_id)
            flat_idx = arith.index_cast(idx_ty, flat_id)
            f2 = arith.muli(flat_idx, c2_idx)
            if aos_geom:
                aos_base = arith.shli(arith.extsi(i64, flat_id), arith.constant(i64, 3))
                mx, my, a_s, b_s = _ptx_ld_global_v4_f32(m2r, aos_base)
                c_s, opa = _ptx_ld_global_v2_f32(m2r, arith.addi(aos_base, arith.constant(i64, 4)))
                c_un2 = arith.constant(f32, -1.3862943611198906)
                c_un1 = arith.constant(f32, -0.6931471805599453)
                a = arith.mulf(a_s, c_un2)
                b = arith.mulf(b_s, c_un1)
                c = arith.mulf(c_s, c_un2)
            else:
                mx = memref_d.load(m2r, [f2])
                my = memref_d.load(m2r, [arith.addi(f2, c1_idx)])
            if use_accutile:
                if not aos_geom:
                    f3 = arith.muli(flat_idx, c3_idx)
                    a = memref_d.load(conr, [f3])
                    b = memref_d.load(conr, [arith.addi(f3, c1_idx)])
                    c = memref_d.load(conr, [arith.addi(f3, c2_idx)])
                    opa = memref_d.load(opar, [flat_idx])
                emx = memref_d.load(em2r, [f2]) if has_ell else mx
                emy = memref_d.load(em2r, [arith.addi(f2, c1_idx)]) if has_ell else my
                clip_b = (
                    _mlir_aabb_tile_bounds(
                        mx,
                        my,
                        memref_d.load(radr, [f2]),
                        memref_d.load(radr, [arith.addi(f2, c1_idx)]),
                        tile_size,
                        tile_width,
                        tile_height,
                    )
                    if has_ell
                    else None
                )
                (
                    valid,
                    px,
                    py,
                    sa,
                    sb,
                    sc,
                    sdisc,
                    t,
                    is_y,
                    u0,
                    u1,
                    v0,
                    v1,
                    bu_min,
                    bu_max,
                    bv_min,
                    bv_max,
                    arg_min,
                    arg_max,
                ) = _mlir_accutile_setup(
                    emx, emy, a, b, c, opa, tile_size, tile_width, tile_height, clip_b
                )
                if has_lp:
                    assert lp_filter_inv_sq is not None
                    d_state = _mlir_lp_disk_setup(
                        mx,
                        my,
                        arith.cmpf(
                            arith.CmpFPredicate.OGE,
                            opa,
                            arith.constant(f32, float(ALPHA_THRESHOLD)),
                        ),
                        t,
                        lp_filter_inv_sq,
                        is_y,
                        clip_b,
                        tile_size,
                        tile_width,
                        tile_height,
                    )
                    d_val, d_u0, d_u1 = d_state[0], d_state[4], d_state[5]
                    any_valid = arith.ori(valid, d_val)
                    lu0 = arith.select(valid, arith.select(d_val, arith.minsi(u0, d_u0), u0), d_u0)
                    lu1 = arith.select(valid, arith.select(d_val, arith.maxsi(u1, d_u1), u1), d_u1)
                else:
                    d_state = ()
                    any_valid = valid
                    lu0, lu1 = u0, u1
                if_v = scf.IfOp(any_valid)
                with ir.InsertionPoint(if_v.then_block):
                    c_ts = arith.constant(f32, float(tile_size))
                    c_tsm1 = arith.constant(f32, _accutile_tsm1(tile_size))
                    c1_f = arith.constant(f32, 1.0)
                    line0 = arith.mulf(arith.sitofp(f32, lu0), c_ts)
                    in_ch0 = arith.andi(
                        arith.cmpf(arith.CmpFPredicate.OLE, bu_min, line0),
                        arith.cmpf(arith.CmpFPredicate.OLE, line0, bu_max),
                    )
                    cmin0, cmax0 = _mlir_accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, line0)
                    lmin0 = arith.select(in_ch0, cmin0, bv_max)
                    lmax0 = arith.select(in_ch0, cmax0, bv_min)
                    uw = scf.WhileOp(
                        [i32, f32, f32, f32, i32], [lu0, line0, lmin0, lmax0, base_slot]
                    )
                    u_b = uw.before.blocks.append(i32, f32, f32, f32, i32)
                    u_a = uw.after.blocks.append(i32, f32, f32, f32, i32)
                    with ir.InsertionPoint(u_b):
                        scf.ConditionOp(
                            arith.cmpi(arith.CmpIPredicate.slt, u_b.arguments[0], lu1),
                            list(u_b.arguments),
                        )
                    with ir.InsertionPoint(u_a):
                        u, line, lmin, lmax, slot = u_a.arguments
                        next_line = arith.addf(line, c_ts)
                        in_ch = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OLE, bu_min, next_line),
                            arith.cmpf(arith.CmpFPredicate.OLE, next_line, bu_max),
                        )
                        cmin, cmax = _mlir_accutile_chord(
                            px, py, sa, sb, sc, sdisc, t, is_y, next_line
                        )
                        umin = arith.select(in_ch, cmin, bv_max)
                        umax = arith.select(in_ch, cmax, bv_min)
                        emin = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, lmin, umin), lmin, umin
                        )
                        emax = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, lmax, umax), lmax, umax
                        )
                        emin = arith.select(
                            arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OLE, line, arg_min),
                                arith.cmpf(arith.CmpFPredicate.OLT, arg_min, next_line),
                            ),
                            bv_min,
                            emin,
                        )
                        emax = arith.select(
                            arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OLE, line, arg_max),
                                arith.cmpf(arith.CmpFPredicate.OLT, arg_max, next_line),
                            ),
                            bv_max,
                            emax,
                        )
                        first, end = _mlir_accutile_span_bounds(
                            emin, emax, v0, v1, c_tsm1, c_inv_ts, c1_f
                        )
                        if has_lp:
                            e_in = arith.andi(
                                valid,
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sge, u, u0),
                                    arith.cmpi(arith.CmpIPredicate.slt, u, u1),
                                ),
                            )
                            ef = arith.select(e_in, first, c0_i32)
                            ee = arith.select(e_in, end, c0_i32)
                            df, de = _mlir_lp_disk_span(u, line, c_tsm1, c_inv_ts, c1_f, d_state)
                            a0, l0, a1, l1, _ = _mlir_union_spans(ef, ee, df, de)
                            span_pairs = ((a0, arith.addi(a0, l0)), (a1, arith.addi(a1, l1)))
                        else:
                            span_pairs = ((first, end),)
                        cur_sl = slot
                        for sp_lo, sp_hi in span_pairs:
                            v_for = scf.ForOp(sp_lo, sp_hi, c1_i32, [cur_sl])
                            with ir.InsertionPoint(v_for.body):
                                v_v = v_for.induction_variable
                                sl_v = v_for.inner_iter_args[0]
                                tid_tile = arith.select(
                                    is_y,
                                    arith.addi(arith.muli(u, c_tw), v_v),
                                    arith.addi(arith.muli(v_v, c_tw), u),
                                )
                                store_fn(arith.ori(prefix, tid_tile), out_id, sl_v)
                                scf.yield_([arith.addi(sl_v, c1_i32)])
                            cur_sl = v_for.results[0]
                        scf.yield_(
                            [
                                arith.addi(u, c1_i32),
                                next_line,
                                umin,
                                umax,
                                cur_sl,
                            ]
                        )
                    scf.yield_([])
            else:
                rx = arith.sitofp(f32, memref_d.load(radr, [f2]))
                ry = arith.sitofp(f32, memref_d.load(radr, [arith.addi(f2, c1_idx)]))
                x0 = arith.minsi(
                    arith.maxsi(
                        arith.fptosi(i32, math_d.floor(arith.mulf(arith.subf(mx, rx), c_inv_ts))),
                        c0_i32,
                    ),
                    c_tw,
                )
                x1 = arith.minsi(
                    arith.maxsi(
                        arith.fptosi(i32, math_d.ceil(arith.mulf(arith.addf(mx, rx), c_inv_ts))),
                        c0_i32,
                    ),
                    c_tw,
                )
                y0 = arith.minsi(
                    arith.maxsi(
                        arith.fptosi(i32, math_d.floor(arith.mulf(arith.subf(my, ry), c_inv_ts))),
                        c0_i32,
                    ),
                    c_th,
                )
                y1 = arith.minsi(
                    arith.maxsi(
                        arith.fptosi(i32, math_d.ceil(arith.mulf(arith.addf(my, ry), c_inv_ts))),
                        c0_i32,
                    ),
                    c_th,
                )
                y_for = scf.ForOp(y0, y1, c1_i32, [base_slot])
                with ir.InsertionPoint(y_for.body):
                    ty = y_for.induction_variable
                    sl_y = y_for.inner_iter_args[0]
                    row_base = arith.muli(ty, c_tw)
                    x_for = scf.ForOp(x0, x1, c1_i32, [sl_y])
                    with ir.InsertionPoint(x_for.body):
                        tx = x_for.induction_variable
                        sl_x = x_for.inner_iter_args[0]
                        store_fn(arith.ori(prefix, arith.addi(row_base, tx)), out_id, sl_x)
                        scf.yield_([arith.addi(sl_x, c1_i32)])
                    scf.yield_([x_for.results[0]])

        def _emit_one_coop_large(b_fid: ir.Value, b_oid: ir.Value, b_base: ir.Value) -> None:
            """32-lane warp-cooperative emitter with 32-lane parallel u-slices for AccuTile."""
            if_okb = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, b_base, c_maxp))
            with ir.InsertionPoint(if_okb.then_block):
                b_pref = _prefix_for_fid(b_fid)
                b_fidx = arith.index_cast(idx_ty, b_fid)
                b_f2 = arith.muli(b_fidx, c2_idx)
                if aos_geom:
                    b_aos = arith.shli(arith.extsi(i64, b_fid), arith.constant(i64, 3))
                    b_mx, b_my, b_as, b_bs = _ptx_ld_global_v4_f32(m2r, b_aos)
                    b_cs, b_opa = _ptx_ld_global_v2_f32(
                        m2r, arith.addi(b_aos, arith.constant(i64, 4))
                    )
                    c_un2 = arith.constant(f32, -1.3862943611198906)
                    c_un1 = arith.constant(f32, -0.6931471805599453)
                    b_a = arith.mulf(b_as, c_un2)
                    b_b = arith.mulf(b_bs, c_un1)
                    b_c = arith.mulf(b_cs, c_un2)
                else:
                    b_mx = memref_d.load(m2r, [b_f2])
                    b_my = memref_d.load(m2r, [arith.addi(b_f2, c1_idx)])
                if use_accutile:
                    if not aos_geom:
                        b_f3 = arith.muli(b_fidx, c3_idx)
                        b_a = memref_d.load(conr, [b_f3])
                        b_b = memref_d.load(conr, [arith.addi(b_f3, c1_idx)])
                        b_c = memref_d.load(conr, [arith.addi(b_f3, c2_idx)])
                        b_opa = memref_d.load(opar, [b_fidx])
                    b_emx = memref_d.load(em2r, [b_f2]) if has_ell else b_mx
                    b_emy = memref_d.load(em2r, [arith.addi(b_f2, c1_idx)]) if has_ell else b_my
                    b_clip = (
                        _mlir_aabb_tile_bounds(
                            b_mx,
                            b_my,
                            memref_d.load(radr, [b_f2]),
                            memref_d.load(radr, [arith.addi(b_f2, c1_idx)]),
                            tile_size,
                            tile_width,
                            tile_height,
                        )
                        if has_ell
                        else None
                    )
                    (
                        valid,
                        px,
                        py,
                        sa,
                        sb,
                        sc,
                        sdisc,
                        t,
                        is_y,
                        u0,
                        u1,
                        v0,
                        v1,
                        bu_min,
                        bu_max,
                        bv_min,
                        bv_max,
                        arg_min,
                        arg_max,
                    ) = _mlir_accutile_setup(
                        b_emx,
                        b_emy,
                        b_a,
                        b_b,
                        b_c,
                        b_opa,
                        tile_size,
                        tile_width,
                        tile_height,
                        b_clip,
                    )
                    if has_lp:
                        assert lp_filter_inv_sq is not None
                        bd_state = _mlir_lp_disk_setup(
                            b_mx,
                            b_my,
                            arith.cmpf(
                                arith.CmpFPredicate.OGE,
                                b_opa,
                                arith.constant(f32, float(ALPHA_THRESHOLD)),
                            ),
                            t,
                            lp_filter_inv_sq,
                            is_y,
                            b_clip,
                            tile_size,
                            tile_width,
                            tile_height,
                        )
                        bd_val, bd_u0, bd_u1 = bd_state[0], bd_state[4], bd_state[5]
                        b_any_valid = arith.ori(valid, bd_val)
                        bu0 = arith.select(
                            valid, arith.select(bd_val, arith.minsi(u0, bd_u0), u0), bd_u0
                        )
                        bu1 = arith.select(
                            valid, arith.select(bd_val, arith.maxsi(u1, bd_u1), u1), bd_u1
                        )
                    else:
                        bd_state = ()
                        b_any_valid = valid
                        bu0, bu1 = u0, u1
                    if_bv = scf.IfOp(b_any_valid)
                    with ir.InsertionPoint(if_bv.then_block):
                        c_ts = arith.constant(f32, float(tile_size))
                        c_tsm1 = arith.constant(f32, _accutile_tsm1(tile_size))
                        c1_f = arith.constant(f32, 1.0)
                        c31_i32 = arith.constant(i32, 31)
                        # Process 32 u-slices in parallel across warp lanes!
                        uw = scf.WhileOp([i32, i32], [bu0, b_base])
                        u_b = uw.before.blocks.append(i32, i32)
                        u_a = uw.after.blocks.append(i32, i32)
                        with ir.InsertionPoint(u_b):
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.slt, u_b.arguments[0], bu1),
                                list(u_b.arguments),
                            )
                        with ir.InsertionPoint(u_a):
                            u_base, cur_off = u_a.arguments
                            u_l = arith.addi(u_base, lane_i32)
                            if_u = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.slt, u_l, bu1),
                                [i32, i32, i32, i32] if has_lp else [i32, i32],
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_u.then_block):
                                line = arith.mulf(arith.sitofp(f32, u_l), c_ts)
                                next_line = arith.addf(line, c_ts)
                                in_l = arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OLE, bu_min, line),
                                    arith.cmpf(arith.CmpFPredicate.OLE, line, bu_max),
                                )
                                cl0, cl1 = _mlir_accutile_chord(
                                    px, py, sa, sb, sc, sdisc, t, is_y, line
                                )
                                lmin = arith.select(in_l, cl0, bv_max)
                                lmax = arith.select(in_l, cl1, bv_min)
                                in_n = arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OLE, bu_min, next_line),
                                    arith.cmpf(arith.CmpFPredicate.OLE, next_line, bu_max),
                                )
                                cn0, cn1 = _mlir_accutile_chord(
                                    px, py, sa, sb, sc, sdisc, t, is_y, next_line
                                )
                                umin = arith.select(in_n, cn0, bv_max)
                                umax = arith.select(in_n, cn1, bv_min)
                                emin = arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OLT, lmin, umin), lmin, umin
                                )
                                emax = arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, lmax, umax), lmax, umax
                                )
                                emin = arith.select(
                                    arith.andi(
                                        arith.cmpf(arith.CmpFPredicate.OLE, line, arg_min),
                                        arith.cmpf(arith.CmpFPredicate.OLT, arg_min, next_line),
                                    ),
                                    bv_min,
                                    emin,
                                )
                                emax = arith.select(
                                    arith.andi(
                                        arith.cmpf(arith.CmpFPredicate.OLE, line, arg_max),
                                        arith.cmpf(arith.CmpFPredicate.OLT, arg_max, next_line),
                                    ),
                                    bv_max,
                                    emax,
                                )
                                first_u, end_u = _mlir_accutile_span_bounds(
                                    emin, emax, v0, v1, c_tsm1, c_inv_ts, c1_f
                                )
                                if has_lp:
                                    e_in = arith.andi(
                                        valid,
                                        arith.andi(
                                            arith.cmpi(arith.CmpIPredicate.sge, u_l, u0),
                                            arith.cmpi(arith.CmpIPredicate.slt, u_l, u1),
                                        ),
                                    )
                                    ef = arith.select(e_in, first_u, c0_i32)
                                    ee = arith.select(e_in, end_u, c0_i32)
                                    df, de = _mlir_lp_disk_span(
                                        u_l, line, c_tsm1, c_inv_ts, c1_f, bd_state
                                    )
                                    a0_u, l0_u, a1_u, _, tot_u = _mlir_union_spans(ef, ee, df, de)
                                    scf.yield_([a0_u, tot_u, l0_u, a1_u])
                                else:
                                    len_u = arith.maxsi(arith.subi(end_u, first_u), c0_i32)
                                    scf.yield_([first_u, len_u])
                            with ir.InsertionPoint(if_u.else_block):
                                scf.yield_([c0_i32] * (4 if has_lp else 2))
                            first_u, len_u = if_u.results[0], if_u.results[1]
                            l0_lane = if_u.results[2] if has_lp else len_u
                            a1_lane = if_u.results[3] if has_lp else c0_i32

                            inc_u = _mlir_warp_scan_inc(len_u, lane_i32, 5)
                            pref_u = arith.subi(inc_u, len_u)
                            chunk_tot = _ptx_shfl_idx_i32(inc_u, c31_i32)

                            def _emit_warp_gmem() -> None:
                                # Four lanes per span, eight spans at a time. The last group
                                # reads zero lengths from if_u for any missing spans.
                                group = arith.shrui(lane_i32, arith.constant(i32, 2))
                                sublane = arith.andi(lane_i32, arith.constant(i32, 3))
                                n_spans = arith.minsi(arith.subi(bu1, u_base), c32_i32)
                                spans = scf.ForOp(c0_i32, n_spans, arith.constant(i32, 8))
                                with ir.InsertionPoint(spans.body):
                                    ul = arith.addi(spans.induction_variable, group)
                                    u_cur = arith.addi(u_base, ul)
                                    fu = _ptx_shfl_idx_i32(first_u, ul)
                                    lu = _ptx_shfl_idx_i32(len_u, ul)
                                    fl0 = _ptx_shfl_idx_i32(l0_lane, ul) if has_lp else lu
                                    fa1 = _ptx_shfl_idx_i32(a1_lane, ul) if has_lp else c0_i32
                                    pu = _ptx_shfl_idx_i32(pref_u, ul)
                                    base_s = arith.addi(cur_off, pu)
                                    dv_for = scf.ForOp(sublane, lu, arith.constant(i32, 4))
                                    with ir.InsertionPoint(dv_for.body):
                                        dv = dv_for.induction_variable
                                        v_v = (
                                            arith.select(
                                                arith.cmpi(arith.CmpIPredicate.slt, dv, fl0),
                                                arith.addi(fu, dv),
                                                arith.addi(fa1, arith.subi(dv, fl0)),
                                            )
                                            if has_lp
                                            else arith.addi(fu, dv)
                                        )
                                        tid_tile = arith.select(
                                            is_y,
                                            arith.addi(arith.muli(u_cur, c_tw), v_v),
                                            arith.addi(arith.muli(v_v, c_tw), u_cur),
                                        )
                                        _store_gmem(
                                            arith.ori(b_pref, tid_tile),
                                            b_oid,
                                            arith.addi(base_s, dv),
                                        )
                                        scf.yield_([])
                                    scf.yield_([])

                            if coalesced_emit and sk_base is not None:
                                can_sm = arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sgt, chunk_tot, c0_i32),
                                    arith.cmpi(
                                        arith.CmpIPredicate.sle,
                                        chunk_tot,
                                        arith.constant(i32, _EMIT_WCAP),
                                    ),
                                )
                                if_sm = scf.IfOp(can_sm, has_else=True)
                                with ir.InsertionPoint(if_sm.then_block):
                                    if_lu = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.sgt, len_u, c0_i32)
                                    )
                                    with ir.InsertionPoint(if_lu.then_block):
                                        dv_for = scf.ForOp(c0_i32, len_u, c1_i32)
                                        with ir.InsertionPoint(dv_for.body):
                                            dv = dv_for.induction_variable
                                            v_v = (
                                                arith.select(
                                                    arith.cmpi(
                                                        arith.CmpIPredicate.slt, dv, l0_lane
                                                    ),
                                                    arith.addi(first_u, dv),
                                                    arith.addi(a1_lane, arith.subi(dv, l0_lane)),
                                                )
                                                if has_lp
                                                else arith.addi(first_u, dv)
                                            )
                                            tid_tile = arith.select(
                                                is_y,
                                                arith.addi(arith.muli(u_l, c_tw), v_v),
                                                arith.addi(arith.muli(v_v, c_tw), u_l),
                                            )
                                            _store_smem_w(
                                                arith.ori(b_pref, tid_tile),
                                                b_oid,
                                                arith.addi(pref_u, dv),
                                            )
                                            scf.yield_([])
                                        scf.yield_([])
                                    _flush_smem_to_gmem(cur_off, chunk_tot)
                                    _ptx_bar_warp_sync()
                                    scf.yield_([])
                                with ir.InsertionPoint(if_sm.else_block):
                                    _emit_warp_gmem()
                                    scf.yield_([])
                            else:
                                _emit_warp_gmem()
                            scf.yield_(
                                [arith.addi(u_base, c32_i32), arith.addi(cur_off, chunk_tot)]
                            )
                        scf.yield_([])
                else:
                    b_rx = arith.sitofp(f32, memref_d.load(radr, [b_f2]))
                    b_ry = arith.sitofp(f32, memref_d.load(radr, [arith.addi(b_f2, c1_idx)]))
                    x0 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.floor(arith.mulf(arith.subf(b_mx, b_rx), c_inv_ts))
                            ),
                            c0_i32,
                        ),
                        c_tw,
                    )
                    x1 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.ceil(arith.mulf(arith.addf(b_mx, b_rx), c_inv_ts))
                            ),
                            c0_i32,
                        ),
                        c_tw,
                    )
                    y0 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.floor(arith.mulf(arith.subf(b_my, b_ry), c_inv_ts))
                            ),
                            c0_i32,
                        ),
                        c_th,
                    )
                    y1 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.ceil(arith.mulf(arith.addf(b_my, b_ry), c_inv_ts))
                            ),
                            c0_i32,
                        ),
                        c_th,
                    )
                    nx = arith.maxsi(arith.subi(x1, x0), c0_i32)
                    ny = arith.maxsi(arith.subi(y1, y0), c0_i32)
                    tot_b = arith.muli(nx, ny)
                    if_tot = scf.IfOp(
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sgt, nx, c0_i32),
                            arith.cmpi(arith.CmpIPredicate.sgt, tot_b, c0_i32),
                        )
                    )
                    with ir.InsertionPoint(if_tot.then_block):
                        k_for = scf.ForOp(lane_i32, tot_b, c32_i32)
                        with ir.InsertionPoint(k_for.body):
                            k_v = k_for.induction_variable
                            dy_v = arith.divui(k_v, nx)
                            dx_v = arith.subi(k_v, arith.muli(dy_v, nx))
                            ty_v = arith.addi(y0, dy_v)
                            tx_v = arith.addi(x0, dx_v)
                            _store_gmem(
                                arith.ori(b_pref, arith.addi(arith.muli(ty_v, c_tw), tx_v)),
                                b_oid,
                                arith.addi(b_base, k_v),
                            )
                            scf.yield_([])
                        scf.yield_([])
                scf.yield_([])

        return (
            sk_base,
            sf_base,
            _store_gmem,
            _store_smem_w,
            _flush_smem_to_gmem,
            _emit_one_per_thread,
            _emit_one_coop_large,
        )

    return _make_emit_helpers
