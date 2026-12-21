# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Extracted leaf MLIR emitters for fused Eval3D backward rasterization."""

from __future__ import annotations

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    math as math_d,
    memref as memref_d,
    scf,
)

from ._mgpu import (
    _ptx_bar_warp_sync,
    _ptx_cp_async_16_u32,
    _ptx_cp_async_commit,
    _ptx_ex2_approx,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v8_f32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_st_shared_i32,
    _smem_addr_u32,
)
from ._mlir_math import (
    _mlir_gq_from_vr,
    _mlir_quat_to_rot_unit as _mlir_unit_quat_to_rot,
)


def _build_issue_rev_aos_chunk(
    *,
    N,
    b_fwd,
    b_off_i32,
    b_sidx,
    c0_i32,
    c32_i32,
    chunk_sz,
    cm1_i32,
    fid_ir,
    fwd_stride,
    i32,
    i64,
    idx2_off_t8,
    idx_ty,
    is_t8,
    lane,
    last_isect,
    n_vecs_fwd,
    pf_ir,
    seg_start,
    smem_stride,
    start,
    use_split,
    warp,
    warp_slot_base_i32,
):
    def _issue_rev_aos_chunk(buf_slot: ir.Value, b_step_v: ir.Value) -> None:
        if is_t8:
            lane_g = arith.andi(lane, arith.constant(i32, 15))
            half = arith.shrui(lane, arith.constant(i32, 4))
            is_h0 = arith.cmpi(arith.CmpIPredicate.eq, half, c0_i32)
            p_step = arith.subi(b_step_v, lane_g)
            g_pos = arith.addi(start, p_step)
            p_valid = arith.andi(
                arith.cmpi(arith.CmpIPredicate.sge, p_step, c0_i32),
                arith.cmpi(arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)),
            )
            if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
            with ir.InsertionPoint(if_pvalid.then_block):
                scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
            with ir.InsertionPoint(if_pvalid.else_block):
                scf.yield_([cm1_i32])
            flat_g = if_pvalid.results[0]
            p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32)
            if_gbn = scf.IfOp(p_gid_ok, [i32], has_else=True)
            with ir.InsertionPoint(if_gbn.then_block):
                scf.yield_([arith.addi(b_off_i32, arith.remui(flat_g, arith.constant(i32, N)))])
            with ir.InsertionPoint(if_gbn.else_block):
                scf.yield_([c0_i32])
            g_bn = if_gbn.results[0]
            buf_off = arith.addi(warp_slot_base_i32, arith.muli(buf_slot, c32_i32))
            s_idx_i32 = arith.addi(buf_off, lane_g)
            if_h0 = scf.IfOp(is_h0)
            with ir.InsertionPoint(if_h0.then_block):
                si_u32 = _smem_addr_u32(b_sidx, s_idx_i32)
                _ptx_st_shared_i32(flat_g, si_u32, 0)
                _ptx_st_shared_i32(g_bn, si_u32, idx2_off_t8 * 4)
                scf.yield_([])
            if_pg = scf.IfOp(p_gid_ok)
            with ir.InsertionPoint(if_pg.then_block):
                sf_base_u32 = _smem_addr_u32(
                    b_fwd, arith.muli(s_idx_i32, arith.constant(i32, smem_stride))
                )
                gf_base = arith.muli(arith.extsi(i64, flat_g), arith.constant(i64, fwd_stride))
                for v_i in range(0, n_vecs_fwd, 2):
                    if v_i + 1 < n_vecs_fwd:
                        v_off = arith.select(
                            is_h0,
                            arith.constant(i32, v_i * 4),
                            arith.constant(i32, (v_i + 1) * 4),
                        )
                        _ptx_cp_async_16_u32(
                            _smem_addr_u32(sf_base_u32, v_off),
                            pf_ir,
                            arith.addi(gf_base, arith.extsi(i64, v_off)),
                        )
                    else:
                        if_ev = scf.IfOp(is_h0)
                        with ir.InsertionPoint(if_ev.then_block):
                            _ptx_cp_async_16_u32(
                                sf_base_u32,
                                pf_ir,
                                arith.addi(gf_base, arith.constant(i64, v_i * 4)),
                                v_i * 16,
                            )
                            scf.yield_([])
                scf.yield_([])
            _ptx_cp_async_commit()
            return

        buf_off = arith.muli(buf_slot, c32_i32)
        p_step = arith.subi(b_step_v, lane)
        g_pos = arith.addi(start, p_step)
        p_valid = arith.andi(
            arith.cmpi(arith.CmpIPredicate.sge, p_step, seg_start if use_split else c0_i32),
            arith.cmpi(arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)),
        )
        if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
        with ir.InsertionPoint(if_pvalid.then_block):
            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
        with ir.InsertionPoint(if_pvalid.else_block):
            scf.yield_([cm1_i32])
        flat_g = if_pvalid.results[0]
        p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32)
        if_gbn = scf.IfOp(p_gid_ok, [i32], has_else=True)
        with ir.InsertionPoint(if_gbn.then_block):
            scf.yield_([arith.addi(b_off_i32, arith.remui(flat_g, arith.constant(i32, N)))])
        with ir.InsertionPoint(if_gbn.else_block):
            scf.yield_([c0_i32])
        g_bn = if_gbn.results[0]
        s_idx_i32 = arith.addi(buf_off, lane)
        is_w0 = arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32)
        if_w0 = scf.IfOp(is_w0)
        with ir.InsertionPoint(if_w0.then_block):
            si_u32 = _smem_addr_u32(b_sidx, s_idx_i32)
            _ptx_st_shared_i32(flat_g, si_u32, 0)
            _ptx_st_shared_i32(g_bn, si_u32, 2 * chunk_sz * 4)
            scf.yield_([])
        if_pg = scf.IfOp(p_gid_ok)
        with ir.InsertionPoint(if_pg.then_block):
            sf_base_u32 = _smem_addr_u32(
                b_fwd, arith.muli(s_idx_i32, arith.constant(i32, smem_stride))
            )
            gf_base = arith.muli(arith.extsi(i64, flat_g), arith.constant(i64, fwd_stride))
            w4_i32 = arith.shli(warp, arith.constant(i32, 2))
            _ptx_cp_async_16_u32(
                _smem_addr_u32(sf_base_u32, w4_i32),
                pf_ir,
                arith.addi(gf_base, arith.extsi(i64, w4_i32)),
            )
            for extra_v in range(4, n_vecs_fwd):
                if_ev = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, extra_v - 4))
                )
                with ir.InsertionPoint(if_ev.then_block):
                    _ptx_cp_async_16_u32(
                        sf_base_u32,
                        pf_ir,
                        arith.addi(gf_base, arith.constant(i64, extra_v * 4)),
                        extra_v * 16,
                    )
                    scf.yield_([])
            scf.yield_([])
        _ptx_cp_async_commit()

    return _issue_rev_aos_chunk


def _build_flush_eval3d_t8(
    *,
    _emit_nz_g,
    _emit_nz_g_v4,
    b_grad,
    b_sidx,
    b_whit,
    c0_f32,
    c0_i32,
    c32_i32,
    c_s_eps,
    cdim,
    chunk_sz,
    eff_normal_grad,
    g_col_ir,
    g_m_ir,
    g_opa_ir,
    g_q_ir,
    g_s_ir,
    grad_stride,
    hd_off,
    i32,
    i64,
    idx2_off_t8,
    lane,
    n_col_stored,
    pb_ir,
    pin_ro,
    pinhole_inline,
    use_bw_v8,
    use_hit_distance,
    vn_off,
    warp,
):
    def _flush_eval3d_t8(cur_off_i32_v: ir.Value) -> None:
        _ptx_bar_warp_sync()
        if_l16 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, lane, c32_i32))
        with ir.InsertionPoint(if_l16.then_block):
            wk_l = arith.addi(arith.muli(warp, arith.constant(i32, chunk_sz)), lane)
            h0 = _ptx_ld_shared_i32(_smem_addr_u32(b_whit, wk_l))
            if_h0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, h0, c0_i32))
            with ir.InsertionPoint(if_h0.then_block):
                idx_slot = arith.addi(cur_off_i32_v, lane)
                si_u32 = _smem_addr_u32(b_sidx, idx_slot)
                fg_out = _ptx_ld_shared_i32(si_u32, 0)
                if_fg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, fg_out, c0_i32))
                with ir.InsertionPoint(if_fg.then_block):
                    bg_out = _ptx_ld_shared_i32(si_u32, idx2_off_t8 * 4)
                    sg_w0 = _smem_addr_u32(
                        b_grad, arith.muli(wk_l, arith.constant(i32, grad_stride))
                    )

                    def _ld_w0(f_i: int) -> ir.Value:
                        return _ptx_ld_shared_f32(sg_w0, f_i * 4)

                    bb_i64 = arith.muli(arith.extsi(i64, bg_out), arith.constant(i64, 16))
                    if use_bw_v8:
                        m0, m1, m2, q_inv, qw, qx, qy, qz = _ptx_ld_global_v8_f32(pb_ir, bb_i64)
                        s0, s1, s2, is0, is1, is2, _, _ = _ptx_ld_global_v8_f32(
                            pb_ir, arith.addi(bb_i64, arith.constant(i64, 8))
                        )
                    else:
                        m0, m1, m2, q_inv = _ptx_ld_global_v4_f32(pb_ir, bb_i64)
                        qw, qx, qy, qz = _ptx_ld_global_v4_f32(
                            pb_ir, arith.addi(bb_i64, arith.constant(i64, 4))
                        )
                        s0, s1, s2, is0 = _ptx_ld_global_v4_f32(
                            pb_ir, arith.addi(bb_i64, arith.constant(i64, 8))
                        )
                        is1, is2 = _ptx_ld_global_v2_f32(
                            pb_ir, arith.addi(bb_i64, arith.constant(i64, 12))
                        )
                    r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mlir_unit_quat_to_rot(
                        qw, qx, qy, qz
                    )
                    vrtd0 = arith.mulf(_ld_w0(0), is0)
                    vrtd1 = arith.mulf(_ld_w0(1), is1)
                    vrtd2 = arith.mulf(_ld_w0(2), is2)
                    gm0 = arith.negf(
                        math_d.fma(r00, vrtd0, math_d.fma(r01, vrtd1, arith.mulf(r02, vrtd2)))
                    )
                    gm1 = arith.negf(
                        math_d.fma(r10, vrtd0, math_d.fma(r11, vrtd1, arith.mulf(r12, vrtd2)))
                    )
                    gm2 = arith.negf(
                        math_d.fma(r20, vrtd0, math_d.fma(r21, vrtd1, arith.mulf(r22, vrtd2)))
                    )
                    _emit_nz_g(g_m_ir, bg_out, 3, 0, gm0)
                    _emit_nz_g(g_m_ir, bg_out, 3, 1, gm1)
                    _emit_nz_g(g_m_ir, bg_out, 3, 2, gm2)

                    gs_hds = (
                        [_ld_w0(hd_off), _ld_w0(hd_off + 1), _ld_w0(hd_off + 2)]
                        if use_hit_distance
                        else [c0_f32, c0_f32, c0_f32]
                    )
                    for j, (sj, isj) in enumerate(((s0, is0), (s1, is1), (s2, is2))):
                        gsj = arith.subf(
                            gs_hds[j],
                            arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, sj, c_s_eps),
                                arith.mulf(_ld_w0(3 + j), isj),
                                c0_f32,
                            ),
                        )
                        _emit_nz_g(g_s_ir, bg_out, 3, j, gsj)

                    if pinhole_inline:
                        assert pin_ro is not None
                        dm0 = arith.subf(pin_ro[0], m0)
                        dm1 = arith.subf(pin_ro[1], m1)
                        dm2 = arith.subf(pin_ro[2], m2)
                        vr00 = math_d.fma(dm0, vrtd0, arith.mulf(_ld_w0(6), is0))
                        vr01 = math_d.fma(dm0, vrtd1, arith.mulf(_ld_w0(7), is1))
                        vr02 = math_d.fma(dm0, vrtd2, arith.mulf(_ld_w0(8), is2))
                        vr10 = math_d.fma(dm1, vrtd0, arith.mulf(_ld_w0(9), is0))
                        vr11 = math_d.fma(dm1, vrtd1, arith.mulf(_ld_w0(10), is1))
                        vr12 = math_d.fma(dm1, vrtd2, arith.mulf(_ld_w0(11), is2))
                        vr20 = math_d.fma(dm2, vrtd0, arith.mulf(_ld_w0(12), is0))
                        vr21 = math_d.fma(dm2, vrtd1, arith.mulf(_ld_w0(13), is1))
                        vr22 = math_d.fma(dm2, vrtd2, arith.mulf(_ld_w0(14), is2))
                    else:
                        vr00 = arith.mulf(_ld_w0(6), is0)
                        vr01 = arith.mulf(_ld_w0(7), is1)
                        vr02 = arith.mulf(_ld_w0(8), is2)
                        vr10 = arith.mulf(_ld_w0(9), is0)
                        vr11 = arith.mulf(_ld_w0(10), is1)
                        vr12 = arith.mulf(_ld_w0(11), is2)
                        vr20 = arith.mulf(_ld_w0(12), is0)
                        vr21 = arith.mulf(_ld_w0(13), is1)
                        vr22 = arith.mulf(_ld_w0(14), is2)
                    if eff_normal_grad:
                        vr02 = arith.addf(vr02, _ld_w0(vn_off))
                        vr12 = arith.addf(vr12, _ld_w0(vn_off + 1))
                        vr22 = arith.addf(vr22, _ld_w0(vn_off + 2))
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
                        qw,
                        qx,
                        qy,
                        qz,
                        q_inv,
                    )
                    _emit_nz_g_v4(g_q_ir, bg_out, gq0, gq1, gq2, gq3)
                    _emit_nz_g(g_opa_ir, fg_out, 1, 0, _ld_w0(15))
                    for c in range(n_col_stored):
                        _emit_nz_g(g_col_ir, fg_out, cdim, c, _ld_w0(16 + c))
                    scf.yield_([])
                scf.yield_([])
            scf.yield_([])

    return _flush_eval3d_t8


def _build_flush_eval3d_t16(
    *,
    _emit_nz_g,
    _emit_nz_g_v4,
    b_grad,
    b_sidx,
    b_whit,
    c0_f32,
    c0_i32,
    c1_i32,
    c_s_eps,
    cdim,
    chunk_sz,
    eff_normal_grad,
    g_col_ir,
    g_m_ir,
    g_opa_ir,
    g_q_ir,
    g_s_ir,
    grad_stride,
    hd_off,
    i32,
    i64,
    idx_ty,
    lane,
    n_col_stored,
    pb_ir,
    pin_ro,
    pinhole_inline,
    use_bw_v8,
    use_hit_distance,
    vn_off,
    warp,
):
    def _flush_eval3d_t16(cur_off_i32_v: ir.Value, cur_whit_base_v: ir.Value) -> None:
        idx_slot = arith.addi(cur_off_i32_v, lane)
        si_u32 = _smem_addr_u32(b_sidx, idx_slot)
        fg_out = _ptx_ld_shared_i32(si_u32, 0)
        if_fg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, fg_out, c0_i32))
        with ir.InsertionPoint(if_fg.then_block):
            sw_lane = _smem_addr_u32(b_whit, arith.addi(cur_whit_base_v, lane))
            hs = [_ptx_ld_shared_i32(sw_lane, w * chunk_sz * 4) for w in range(4)]
            any_h = arith.ori(arith.ori(hs[0], hs[1]), arith.ori(hs[2], hs[3]))
            if_any_h = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, any_h, c0_i32))
            with ir.InsertionPoint(if_any_h.then_block):
                bg_out = _ptx_ld_shared_i32(si_u32, 2 * chunk_sz * 4)
                bb_i64 = arith.muli(arith.extsi(i64, bg_out), arith.constant(i64, 16))
                h_bools = [arith.cmpi(arith.CmpIPredicate.ne, h_w, c0_i32) for h_w in hs]
                sg_lane = _smem_addr_u32(b_grad, arith.muli(lane, arith.constant(i32, grad_stride)))
                w_stride_b = chunk_sz * grad_stride * 4

                def _sum_4w(f_idx: int) -> ir.Value:
                    acc = arith.select(h_bools[0], _ptx_ld_shared_f32(sg_lane, f_idx * 4), c0_f32)
                    for w_i in range(1, 4):
                        wv = arith.select(
                            h_bools[w_i],
                            _ptx_ld_shared_f32(sg_lane, w_i * w_stride_b + f_idx * 4),
                            c0_f32,
                        )
                        acc = arith.addf(acc, wv)
                    return acc

                # Warp 0: g_quats (4)
                if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                with ir.InsertionPoint(if_w0.then_block):
                    bb_idx = arith.index_cast(idx_ty, bb_i64)
                    is0 = memref_d.load(pb_ir, [arith.addi(bb_idx, arith.constant(idx_ty, 11))])
                    is1, is2 = _ptx_ld_global_v2_f32(
                        pb_ir, arith.addi(bb_i64, arith.constant(i64, 12))
                    )
                    if pinhole_inline:
                        assert pin_ro is not None
                        if use_bw_v8:
                            m0, m1, m2, q_inv, qw, qx, qy, qz = _ptx_ld_global_v8_f32(pb_ir, bb_i64)
                        else:
                            m0, m1, m2, q_inv = _ptx_ld_global_v4_f32(pb_ir, bb_i64)
                            qw, qx, qy, qz = _ptx_ld_global_v4_f32(
                                pb_ir, arith.addi(bb_i64, arith.constant(i64, 4))
                            )
                        dm0 = arith.subf(pin_ro[0], m0)
                        dm1 = arith.subf(pin_ro[1], m1)
                        dm2 = arith.subf(pin_ro[2], m2)
                        vrtd0 = arith.mulf(_sum_4w(0), is0)
                        vrtd1 = arith.mulf(_sum_4w(1), is1)
                        vrtd2 = arith.mulf(_sum_4w(2), is2)
                        vr00 = math_d.fma(dm0, vrtd0, arith.mulf(_sum_4w(6), is0))
                        vr01 = math_d.fma(dm0, vrtd1, arith.mulf(_sum_4w(7), is1))
                        vr02 = math_d.fma(dm0, vrtd2, arith.mulf(_sum_4w(8), is2))
                        vr10 = math_d.fma(dm1, vrtd0, arith.mulf(_sum_4w(9), is0))
                        vr11 = math_d.fma(dm1, vrtd1, arith.mulf(_sum_4w(10), is1))
                        vr12 = math_d.fma(dm1, vrtd2, arith.mulf(_sum_4w(11), is2))
                        vr20 = math_d.fma(dm2, vrtd0, arith.mulf(_sum_4w(12), is0))
                        vr21 = math_d.fma(dm2, vrtd1, arith.mulf(_sum_4w(13), is1))
                        vr22 = math_d.fma(dm2, vrtd2, arith.mulf(_sum_4w(14), is2))
                    else:
                        qw, qx, qy, qz = _ptx_ld_global_v4_f32(
                            pb_ir, arith.addi(bb_i64, arith.constant(i64, 4))
                        )
                        q_inv = memref_d.load(
                            pb_ir, [arith.addi(bb_idx, arith.constant(idx_ty, 3))]
                        )
                        vr00 = arith.mulf(_sum_4w(6), is0)
                        vr01 = arith.mulf(_sum_4w(7), is1)
                        vr02 = arith.mulf(_sum_4w(8), is2)
                        vr10 = arith.mulf(_sum_4w(9), is0)
                        vr11 = arith.mulf(_sum_4w(10), is1)
                        vr12 = arith.mulf(_sum_4w(11), is2)
                        vr20 = arith.mulf(_sum_4w(12), is0)
                        vr21 = arith.mulf(_sum_4w(13), is1)
                        vr22 = arith.mulf(_sum_4w(14), is2)
                    if eff_normal_grad:
                        vr02 = arith.addf(vr02, _sum_4w(vn_off))
                        vr12 = arith.addf(vr12, _sum_4w(vn_off + 1))
                        vr22 = arith.addf(vr22, _sum_4w(vn_off + 2))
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
                        qw,
                        qx,
                        qy,
                        qz,
                        q_inv,
                    )
                    _emit_nz_g_v4(g_q_ir, bg_out, gq0, gq1, gq2, gq3)
                    scf.yield_([])

                # Warp 1: g_means (3) + g_opacities (1)
                if_w1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32))
                with ir.InsertionPoint(if_w1.then_block):
                    qw, qx, qy, qz = _ptx_ld_global_v4_f32(
                        pb_ir, arith.addi(bb_i64, arith.constant(i64, 4))
                    )
                    bb_idx = arith.index_cast(idx_ty, bb_i64)
                    is0 = memref_d.load(pb_ir, [arith.addi(bb_idx, arith.constant(idx_ty, 11))])
                    is1, is2 = _ptx_ld_global_v2_f32(
                        pb_ir, arith.addi(bb_i64, arith.constant(i64, 12))
                    )
                    r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mlir_unit_quat_to_rot(
                        qw, qx, qy, qz
                    )
                    vrtd0 = arith.mulf(_sum_4w(0), is0)
                    vrtd1 = arith.mulf(_sum_4w(1), is1)
                    vrtd2 = arith.mulf(_sum_4w(2), is2)
                    gm0 = arith.negf(
                        math_d.fma(r00, vrtd0, math_d.fma(r01, vrtd1, arith.mulf(r02, vrtd2)))
                    )
                    gm1 = arith.negf(
                        math_d.fma(r10, vrtd0, math_d.fma(r11, vrtd1, arith.mulf(r12, vrtd2)))
                    )
                    gm2 = arith.negf(
                        math_d.fma(r20, vrtd0, math_d.fma(r21, vrtd1, arith.mulf(r22, vrtd2)))
                    )
                    _emit_nz_g(g_m_ir, bg_out, 3, 0, gm0)
                    _emit_nz_g(g_m_ir, bg_out, 3, 1, gm1)
                    _emit_nz_g(g_m_ir, bg_out, 3, 2, gm2)
                    _emit_nz_g(g_opa_ir, fg_out, 1, 0, _sum_4w(15))
                    scf.yield_([])

                # Warp 2: g_scales (3)
                if_w2 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 2)))
                with ir.InsertionPoint(if_w2.then_block):
                    if use_bw_v8:
                        s0, s1, s2, is0, is1, is2, _, _ = _ptx_ld_global_v8_f32(
                            pb_ir, arith.addi(bb_i64, arith.constant(i64, 8))
                        )
                    else:
                        s0, s1, s2, is0 = _ptx_ld_global_v4_f32(
                            pb_ir, arith.addi(bb_i64, arith.constant(i64, 8))
                        )
                        is1, is2 = _ptx_ld_global_v2_f32(
                            pb_ir, arith.addi(bb_i64, arith.constant(i64, 12))
                        )
                    gs_hds = (
                        [_sum_4w(hd_off), _sum_4w(hd_off + 1), _sum_4w(hd_off + 2)]
                        if use_hit_distance
                        else [c0_f32, c0_f32, c0_f32]
                    )
                    for j, (sj, isj) in enumerate(((s0, is0), (s1, is1), (s2, is2))):
                        gsj = arith.subf(
                            gs_hds[j],
                            arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, sj, c_s_eps),
                                arith.mulf(_sum_4w(3 + j), isj),
                                c0_f32,
                            ),
                        )
                        _emit_nz_g(g_s_ir, bg_out, 3, j, gsj)
                    scf.yield_([])

                # Warp 3: g_colors
                if_w3 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 3)))
                with ir.InsertionPoint(if_w3.then_block):
                    for c in range(n_col_stored):
                        _emit_nz_g(g_col_ir, fg_out, cdim, c, _sum_4w(16 + c))
                    scf.yield_([])
                scf.yield_([])
            scf.yield_([])

    return _flush_eval3d_t16


def _build_eval_pair(
    *,
    _ld_f,
    c0_f32,
    c0_i1,
    c1_f32,
    c1_i1,
    c_alpha_thr,
    c_grd_eps,
    c_hd_eps,
    c_max_alpha,
    c_min_oma,
    c_neg_half_log2e,
    cdim,
    cm1_f32,
    compute_ray_grad,
    eff_normal_grad,
    f32,
    i1,
    k_st,
    n_bn_st,
    n_pfac,
    n_sum_f,
    need_tf_vabg,
    nor_off,
    pinhole_inline,
    pix_lasts,
    pix_rd,
    pix_ro,
    pix_vns,
    pix_vrs,
    sc_off,
    step_k,
    tf_vabgs,
    use_hit_distance,
):
    def _eval_pair():
        # Each hit already tests its own last contributor. A separate
        # per-pair branch duplicates the inactive gradient state.
        t_pair = [k_st[0], k_st[1]]
        b_pair = [
            k_st[2 : 2 + cdim],
            k_st[2 + cdim : 2 + 2 * cdim],
        ]
        cur_off_st = 2 + 2 * cdim
        bn_pair = (
            [
                k_st[cur_off_st : cur_off_st + 3],
                k_st[cur_off_st + 3 : cur_off_st + 6],
            ]
            if eff_normal_grad
            else [[], []]
        )
        cur_off_st += n_bn_st
        rg_pair = (
            [
                k_st[cur_off_st : cur_off_st + 6],
                k_st[cur_off_st + 6 : cur_off_st + 12],
            ]
            if compute_ray_grad
            else [[], []]
        )

        any_p = c0_i1
        sum_acc = [c0_f32] * n_sum_f
        pfac_pair: list[list[ir.Value]] = [
            [c0_f32] * n_pfac,
            [c0_f32] * n_pfac,
        ]
        pix_state_tys = [
            i1,
            f32,
            *(
                [f32]
                * (
                    cdim
                    + (3 if eff_normal_grad else 0)
                    + (6 if compute_ray_grad else 0)
                    + n_sum_f
                    + n_pfac
                )
            ),
        ]

        for p in range(2):
            cur_t = t_pair[p]
            cur_b = b_pair[p]
            cur_bn = bn_pair[p]
            cur_rg = rg_pair[p]
            rd0, rd1, rd2 = pix_rd[p]
            # Load rs00..rs22 row-by-row inline so 9 regs die before if_hit!
            if pinhole_inline:
                gro0_e, gro1_e, gro2_e = (
                    _ld_f(9),
                    _ld_f(10),
                    _ld_f(11),
                )
                d0_p = d1_p = d2_p = c0_f32
                grd_r0 = math_d.fma(
                    _ld_f(0),
                    rd0,
                    math_d.fma(_ld_f(1), rd1, arith.mulf(_ld_f(2), rd2)),
                )
                grd_r1 = math_d.fma(
                    _ld_f(3),
                    rd0,
                    math_d.fma(_ld_f(4), rd1, arith.mulf(_ld_f(5), rd2)),
                )
                grd_r2 = math_d.fma(
                    _ld_f(6),
                    rd0,
                    math_d.fma(_ld_f(7), rd1, arith.mulf(_ld_f(8), rd2)),
                )
            else:
                d0_p = arith.subf(pix_ro[p][0], _ld_f(9))
                d1_p = arith.subf(pix_ro[p][1], _ld_f(10))
                d2_p = arith.subf(pix_ro[p][2], _ld_f(11))
                r0, r1, r2 = _ld_f(0), _ld_f(1), _ld_f(2)
                gro0_e = math_d.fma(
                    r0,
                    d0_p,
                    math_d.fma(r1, d1_p, arith.mulf(r2, d2_p)),
                )
                grd_r0 = math_d.fma(
                    r0,
                    rd0,
                    math_d.fma(r1, rd1, arith.mulf(r2, rd2)),
                )
                r0, r1, r2 = _ld_f(3), _ld_f(4), _ld_f(5)
                gro1_e = math_d.fma(
                    r0,
                    d0_p,
                    math_d.fma(r1, d1_p, arith.mulf(r2, d2_p)),
                )
                grd_r1 = math_d.fma(
                    r0,
                    rd0,
                    math_d.fma(r1, rd1, arith.mulf(r2, rd2)),
                )
                r0, r1, r2 = _ld_f(6), _ld_f(7), _ld_f(8)
                gro2_e = math_d.fma(
                    r0,
                    d0_p,
                    math_d.fma(r1, d1_p, arith.mulf(r2, d2_p)),
                )
                grd_r2 = math_d.fma(
                    r0,
                    rd0,
                    math_d.fma(r1, rd1, arith.mulf(r2, rd2)),
                )
            gr_norm2 = math_d.fma(
                grd_r0,
                grd_r0,
                math_d.fma(grd_r1, grd_r1, arith.mulf(grd_r2, grd_r2)),
            )
            grd_inv = _ptx_rsqrt_approx(
                arith.select(
                    arith.cmpf(
                        arith.CmpFPredicate.OGT,
                        gr_norm2,
                        c_grd_eps,
                    ),
                    gr_norm2,
                    c_grd_eps,
                )
            )
            # grd_r0..2 die right here (v_grdr*grd_r == tmp*grd)!
            grd0 = arith.mulf(grd_r0, grd_inv)
            grd1 = arith.mulf(grd_r1, grd_inv)
            grd2 = arith.mulf(grd_r2, grd_inv)
            t_hit = arith.negf(
                math_d.fma(
                    grd0,
                    gro0_e,
                    math_d.fma(grd1, gro1_e, arith.mulf(grd2, gro2_e)),
                )
            )
            cx = math_d.fma(grd1, gro2_e, arith.negf(arith.mulf(grd2, gro1_e)))
            cy = math_d.fma(grd2, gro0_e, arith.negf(arith.mulf(grd0, gro2_e)))
            cz = math_d.fma(grd0, gro1_e, arith.negf(arith.mulf(grd1, gro0_e)))
            dist2 = math_d.fma(cx, cx, math_d.fma(cy, cy, arith.mulf(cz, cz)))
            vis = _ptx_ex2_approx(arith.mulf(c_neg_half_log2e, dist2))
            raw_a = arith.mulf(_ld_f(12), vis)
            alpha = arith.select(
                arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_alpha),
                raw_a,
                c_max_alpha,
            )
            hit_p = arith.andi(
                arith.cmpi(arith.CmpIPredicate.sle, step_k, pix_lasts[p]),
                arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OGE, t_hit, c0_f32),
                    arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_alpha_thr),
                ),
            )
            if_hit = scf.IfOp(hit_p, pix_state_tys, has_else=True)
            with ir.InsertionPoint(if_hit.then_block):
                one_m_a = arith.subf(c1_f32, alpha)
                denom = arith.select(
                    arith.cmpf(
                        arith.CmpFPredicate.OGT,
                        c_min_oma,
                        one_m_a,
                    ),
                    c_min_oma,
                    one_m_a,
                )
                ra = _ptx_rcp_approx(denom)
                t_b = arith.mulf(cur_t, ra)
                fac = arith.mulf(alpha, t_b)
                va_t = arith.mulf(tf_vabgs[p], ra) if need_tf_vabg else c0_f32

                buf_new: list[ir.Value] = []
                hv0 = hv1 = hv2 = hd = c0_f32
                s0_h = s1_h = s2_h = c0_f32
                if use_hit_distance:
                    s0_h = _ld_f(sc_off)
                    s1_h = _ld_f(sc_off + 1)
                    s2_h = _ld_f(sc_off + 2)
                    hv0 = arith.mulf(arith.mulf(s0_h, grd0), t_hit)
                    hv1 = arith.mulf(arith.mulf(s1_h, grd1), t_hit)
                    hv2 = arith.mulf(arith.mulf(s2_h, grd2), t_hit)
                    hd = math_d.sqrt(
                        math_d.fma(
                            hv0,
                            hv0,
                            math_d.fma(hv1, hv1, arith.mulf(hv2, hv2)),
                        )
                    )
                for c in range(cdim):
                    vr_c = pix_vrs[p][c]
                    if use_hit_distance and c == cdim - 1:
                        va_t = math_d.fma(
                            arith.subf(
                                arith.mulf(hd, t_b),
                                arith.mulf(cur_b[c], ra),
                            ),
                            vr_c,
                            va_t,
                        )
                        buf_new.append(math_d.fma(hd, fac, cur_b[c]))
                    else:
                        col_c = _ld_f(13 + c)
                        va_t = math_d.fma(
                            arith.subf(
                                arith.mulf(col_c, t_b),
                                arith.mulf(cur_b[c], ra),
                            ),
                            vr_c,
                            va_t,
                        )
                        buf_new.append(math_d.fma(col_c, fac, cur_b[c]))

                bn_new: list[ir.Value] = []
                avn_p: list[ir.Value] = []
                if eff_normal_grad:
                    nr02 = _ld_f(nor_off)
                    nr12 = _ld_f(nor_off + 1)
                    nr22 = _ld_f(nor_off + 2)
                    n_dot = math_d.fma(
                        nr02,
                        rd0,
                        math_d.fma(nr12, rd1, arith.mulf(nr22, rd2)),
                    )
                    sign_n = arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, n_dot, c0_f32),
                        cm1_f32,
                        c1_f32,
                    )
                    nvs = (
                        arith.mulf(sign_n, nr02),
                        arith.mulf(sign_n, nr12),
                        arith.mulf(sign_n, nr22),
                    )
                    for j in range(3):
                        va_t = math_d.fma(
                            arith.subf(
                                arith.mulf(nvs[j], t_b),
                                arith.mulf(cur_bn[j], ra),
                            ),
                            pix_vns[p][j],
                            va_t,
                        )
                        bn_new.append(math_d.fma(nvs[j], fac, cur_bn[j]))
                    sn_fac = arith.mulf(sign_n, fac)
                    avn_p = [arith.mulf(sn_fac, pix_vns[p][j]) for j in range(3)]

                unclamped = arith.cmpf(arith.CmpFPredicate.OLE, raw_a, c_max_alpha)
                va_m = arith.select(unclamped, va_t, c0_f32)
                gop_p = arith.mulf(vis, va_m)
                vc_mul = arith.negf(arith.mulf(raw_a, va_m))
                vcx = arith.mulf(vc_mul, cx)
                vcy = arith.mulf(vc_mul, cy)
                vcz = arith.mulf(vc_mul, cz)

                # In pinhole_inline, reload gro from SMEM so gro dies before color loop
                if pinhole_inline:
                    gro0, gro1, gro2 = (
                        _ld_f(9),
                        _ld_f(10),
                        _ld_f(11),
                    )
                else:
                    gro0, gro1, gro2 = gro0_e, gro1_e, gro2_e
                v_grd0 = math_d.fma(gro1, vcz, arith.negf(arith.mulf(gro2, vcy)))
                v_grd1 = math_d.fma(gro2, vcx, arith.negf(arith.mulf(gro0, vcz)))
                v_grd2 = math_d.fma(gro0, vcy, arith.negf(arith.mulf(gro1, vcx)))
                v_gro0 = math_d.fma(vcy, grd2, arith.negf(arith.mulf(vcz, grd1)))
                v_gro1 = math_d.fma(vcz, grd0, arith.negf(arith.mulf(vcx, grd2)))
                v_gro2 = math_d.fma(vcx, grd1, arith.negf(arith.mulf(vcy, grd0)))

                gs_hd_p: list[ir.Value] = []
                if use_hit_distance:
                    v_hd = arith.mulf(fac, pix_vrs[p][cdim - 1])
                    inv_hd = arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, hd, c_hd_eps),
                        arith.mulf(v_hd, _ptx_rcp_approx(hd)),
                        c0_f32,
                    )
                    vhv0 = arith.mulf(hv0, inv_hd)
                    vhv1 = arith.mulf(hv1, inv_hd)
                    vhv2 = arith.mulf(hv2, inv_hd)
                    gs_hd_p = [
                        arith.mulf(arith.mulf(vhv0, grd0), t_hit),
                        arith.mulf(arith.mulf(vhv1, grd1), t_hit),
                        arith.mulf(arith.mulf(vhv2, grd2), t_hit),
                    ]
                    v_grd0 = math_d.fma(arith.mulf(vhv0, s0_h), t_hit, v_grd0)
                    v_grd1 = math_d.fma(arith.mulf(vhv1, s1_h), t_hit, v_grd1)
                    v_grd2 = math_d.fma(arith.mulf(vhv2, s2_h), t_hit, v_grd2)
                    v_thit = math_d.fma(
                        arith.mulf(vhv0, s0_h),
                        grd0,
                        math_d.fma(
                            arith.mulf(vhv1, s1_h),
                            grd1,
                            arith.mulf(arith.mulf(vhv2, s2_h), grd2),
                        ),
                    )
                    neg_vth = arith.negf(v_thit)
                    v_grd0 = math_d.fma(neg_vth, gro0, v_grd0)
                    v_grd1 = math_d.fma(neg_vth, gro1, v_grd1)
                    v_grd2 = math_d.fma(neg_vth, gro2, v_grd2)
                    v_gro0 = math_d.fma(neg_vth, grd0, v_gro0)
                    v_gro1 = math_d.fma(neg_vth, grd1, v_gro1)
                    v_gro2 = math_d.fma(neg_vth, grd2, v_gro2)

                dot_vg = math_d.fma(
                    v_grd0,
                    grd0,
                    math_d.fma(v_grd1, grd1, arith.mulf(v_grd2, grd2)),
                )
                neg_dvg = arith.negf(dot_vg)
                tmp_g0 = math_d.fma(neg_dvg, grd0, v_grd0)
                tmp_g1 = math_d.fma(neg_dvg, grd1, v_grd1)
                tmp_g2 = math_d.fma(neg_dvg, grd2, v_grd2)
                v_grdr0 = arith.mulf(tmp_g0, grd_inv)
                v_grdr1 = arith.mulf(tmp_g1, grd_inv)
                v_grdr2 = arith.mulf(tmp_g2, grd_inv)

                rg_new: list[ir.Value] = []
                if compute_ray_grad:
                    rs00, rs01, rs02 = (
                        _ld_f(0),
                        _ld_f(1),
                        _ld_f(2),
                    )
                    rs10, rs11, rs12 = (
                        _ld_f(3),
                        _ld_f(4),
                        _ld_f(5),
                    )
                    rs20, rs21, rs22 = (
                        _ld_f(6),
                        _ld_f(7),
                        _ld_f(8),
                    )
                    rg_new = [
                        math_d.fma(
                            rs00,
                            v_gro0,
                            math_d.fma(
                                rs10,
                                v_gro1,
                                math_d.fma(rs20, v_gro2, cur_rg[0]),
                            ),
                        ),
                        math_d.fma(
                            rs01,
                            v_gro0,
                            math_d.fma(
                                rs11,
                                v_gro1,
                                math_d.fma(rs21, v_gro2, cur_rg[1]),
                            ),
                        ),
                        math_d.fma(
                            rs02,
                            v_gro0,
                            math_d.fma(
                                rs12,
                                v_gro1,
                                math_d.fma(rs22, v_gro2, cur_rg[2]),
                            ),
                        ),
                        math_d.fma(
                            rs00,
                            v_grdr0,
                            math_d.fma(
                                rs10,
                                v_grdr1,
                                math_d.fma(rs20, v_grdr2, cur_rg[3]),
                            ),
                        ),
                        math_d.fma(
                            rs01,
                            v_grdr0,
                            math_d.fma(
                                rs11,
                                v_grdr1,
                                math_d.fma(rs21, v_grdr2, cur_rg[4]),
                            ),
                        ),
                        math_d.fma(
                            rs02,
                            v_grdr0,
                            math_d.fma(
                                rs12,
                                v_grdr1,
                                math_d.fma(rs22, v_grdr2, cur_rg[5]),
                            ),
                        ),
                    ]

                if pinhole_inline:
                    # v_grdr*grd_r == tmp_g*grd; v_gro*gro deferred!
                    gs_raw_p = [
                        arith.mulf(tmp_g0, grd0),
                        arith.mulf(tmp_g1, grd1),
                        arith.mulf(tmp_g2, grd2),
                    ]
                    avr_p: list[ir.Value] = []
                    pfac_p = [fac, v_grdr0, v_grdr1, v_grdr2]
                else:
                    gs_raw_p = [
                        math_d.fma(v_gro0, gro0, arith.mulf(tmp_g0, grd0)),
                        math_d.fma(v_gro1, gro1, arith.mulf(tmp_g1, grd1)),
                        math_d.fma(v_gro2, gro2, arith.mulf(tmp_g2, grd2)),
                    ]
                    avr_p = [
                        math_d.fma(d0_p, v_gro0, arith.mulf(rd0, v_grdr0)),
                        math_d.fma(d0_p, v_gro1, arith.mulf(rd0, v_grdr1)),
                        math_d.fma(d0_p, v_gro2, arith.mulf(rd0, v_grdr2)),
                        math_d.fma(d1_p, v_gro0, arith.mulf(rd1, v_grdr0)),
                        math_d.fma(d1_p, v_gro1, arith.mulf(rd1, v_grdr1)),
                        math_d.fma(d1_p, v_gro2, arith.mulf(rd1, v_grdr2)),
                        math_d.fma(d2_p, v_gro0, arith.mulf(rd2, v_grdr0)),
                        math_d.fma(d2_p, v_gro1, arith.mulf(rd2, v_grdr1)),
                        math_d.fma(d2_p, v_gro2, arith.mulf(rd2, v_grdr2)),
                    ]
                    pfac_p = [fac]
                sum_delta = [
                    v_gro0,
                    v_gro1,
                    v_gro2,
                    *gs_raw_p,
                    *avr_p,
                    gop_p,
                    *gs_hd_p,
                    *avn_p,
                ]
                new_sum = (
                    sum_delta
                    if p == 0
                    else [arith.addf(sum_acc[i], sum_delta[i]) for i in range(n_sum_f)]
                )
                scf.yield_(
                    [
                        c1_i1,
                        t_b,
                        *buf_new,
                        *bn_new,
                        *rg_new,
                        *new_sum,
                        *pfac_p,
                    ]
                )
            with ir.InsertionPoint(if_hit.else_block):
                bn_v = cur_bn if eff_normal_grad else []
                rg_v = cur_rg if compute_ray_grad else []
                scf.yield_(
                    [
                        c0_i1 if p == 0 else any_p,
                        cur_t,
                        *cur_b,
                        *bn_v,
                        *rg_v,
                        *([c0_f32] * n_sum_f if p == 0 else sum_acc),
                        *([c0_f32] * n_pfac),
                    ]
                )
            pr = list(if_hit.results)
            ri_p = 0
            any_p = pr[ri_p]
            ri_p += 1
            t_pair[p] = pr[ri_p]
            ri_p += 1
            b_pair[p] = pr[ri_p : ri_p + cdim]
            ri_p += cdim
            if eff_normal_grad:
                bn_pair[p] = pr[ri_p : ri_p + 3]
                ri_p += 3
            if compute_ray_grad:
                rg_pair[p] = pr[ri_p : ri_p + 6]
                ri_p += 6
            sum_acc = pr[ri_p : ri_p + n_sum_f]
            pfac_pair[p] = pr[ri_p + n_sum_f :]

        bn_out = [*bn_pair[0], *bn_pair[1]] if eff_normal_grad else []
        rg_out = [*rg_pair[0], *rg_pair[1]] if compute_ray_grad else []
        state = [*t_pair, *b_pair[0], *b_pair[1], *bn_out, *rg_out]
        return any_p, state, sum_acc, pfac_pair[0], pfac_pair[1]

    return _eval_pair
