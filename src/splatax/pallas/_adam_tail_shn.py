# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Extracted Phase 3 shN MLIR emitters for SelectiveAdam trainer tail."""

from __future__ import annotations

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    math as math_d,
    memref as memref_d,
    scf,
)

from ._adam_common import _mlir_adam_elem as _mlir_adam_elem
from ._mgpu import (
    _ptx_fns_b32,
    _ptx_ld_global_bf16_as_f32,
    _ptx_ld_global_cs_f32,
    _ptx_st_global_cs_f32,
)


def _build_shn_phase3_emitters(
    *,
    act_elems_cta,
    act_elems_lim,
    active_elems,
    b1_c,
    b2_c,
    base_off,
    bv_stride,
    c0_f32,
    c0_i32,
    c1_i32,
    c32_i32,
    c3_i32,
    c3_idx,
    c_d_shn_i32,
    c_d_shn_idx,
    c_stride,
    d_shN,
    eps_c,
    f32,
    fuse_shN,
    has_dyn_sh,
    hvo_mask,
    i32,
    idx_ty,
    ir_r,
    lr_shn,
    n_act_cta,
    need_dir_grad,
    need_shn_recon,
    om5_r,
    omb1_c,
    omb2_c,
    op5_r,
    ov5_r,
    s_rows_r,
    shn_any_row_v,
    shn_bf16,
    shn_m_bf16,
    shn_rms_row,
    shn_row_v,
    shn_sr_seed,
    tid_i32,
    use_shn_cs,
    use_words,
    vis_mask,
):
    def _emit_rms_store(
        idx_p: ir.Value,
        pv_v: ir.Value,
        gv_v: ir.Value,
        neg_lr_inv: ir.Value,
        *,
        cop_cs: bool,
    ) -> None:
        nz_g = arith.cmpf(arith.CmpFPredicate.UNE, gv_v, c0_f32)
        if_nzg = scf.IfOp(nz_g)
        with ir.InsertionPoint(if_nzg.then_block):
            p_new = math_d.fma(gv_v, neg_lr_inv, pv_v)
            if cop_cs:
                _ptx_st_global_cs_f32(p_new, op5_r, idx_p)
            else:
                memref_d.store(p_new, op5_r, [idx_p])
            scf.yield_([])

    def _emit_shn_generic_loop(*, zero_sh: bool = False) -> None:
        while_op = scf.WhileOp([i32], [tid_i32])
        before_b = while_op.before.blocks.append(i32)
        after_b = while_op.after.blocks.append(i32)
        with ir.InsertionPoint(before_b):
            k_b = before_b.arguments[0]
            scf.ConditionOp(arith.cmpi(arith.CmpIPredicate.slt, k_b, act_elems_cta), [k_b])
        with ir.InsertionPoint(after_b):
            k_val = after_b.arguments[0]
            ai = arith.divui(k_val, c_d_shn_i32)
            col_n = arith.subi(k_val, arith.muli(ai, c_d_shn_i32))
            if use_words:
                r_n = _ptx_fns_b32(vis_mask, arith.addi(ai, c1_i32))
            else:
                assert s_rows_r is not None
                r_n = memref_d.load(s_rows_r, [arith.index_cast(idx_ty, ai)])
            r_n_idx = arith.index_cast(idx_ty, r_n)
            col_n_idx = arith.index_cast(idx_ty, col_n)
            g_idx_n = arith.addi(base_off, arith.addi(arith.muli(r_n_idx, c_d_shn_idx), col_n_idx))
            inv_den_n = memref_d.load(ir_r("s_vden"), [r_n_idx]) if shn_any_row_v else None
            if need_shn_recon and not zero_sh:
                has_v = arith.cmpi(
                    arith.CmpIPredicate.ne,
                    arith.andi(arith.shrui(hvo_mask, r_n), c1_i32),
                    c0_i32,
                )
                in_e = arith.cmpi(
                    arith.CmpIPredicate.slt,
                    col_n,
                    act_elems_lim,
                )
                stage_elem = arith.andi(has_v, in_e)
                if shn_rms_row:
                    # Without a first moment, zero-grad / inactive elements need no read or write.
                    if_stg = scf.IfOp(stage_elem)
                    with ir.InsertionPoint(if_stg.then_block):
                        band_n = arith.divui(col_n, c3_i32)
                        ch_n = arith.subi(col_n, arith.muli(band_n, c3_i32))
                        bv_off = arith.addi(
                            arith.muli(r_n_idx, arith.constant(idx_ty, bv_stride)),
                            arith.index_cast(idx_ty, band_n),
                        )
                        vo_off = arith.addi(
                            arith.muli(r_n_idx, c3_idx),
                            arith.index_cast(idx_ty, ch_n),
                        )
                        gv_n = arith.mulf(
                            memref_d.load(ir_r("s_bv"), [bv_off]),
                            memref_d.load(ir_r("s_vo"), [vo_off]),
                        )
                        pv_c = (
                            _ptx_ld_global_cs_f32(op5_r, g_idx_n)
                            if use_shn_cs
                            else memref_d.load(op5_r, [g_idx_n])
                        )
                        if need_dir_grad:
                            sc_off = arith.addi(
                                arith.muli(r_n_idx, arith.constant(idx_ty, c_stride)),
                                col_n_idx,
                            )
                            memref_d.store(pv_c, ir_r("s_c"), [sc_off])
                        assert inv_den_n is not None
                        _emit_rms_store(g_idx_n, pv_c, gv_n, inv_den_n, cop_cs=use_shn_cs)
                        scf.yield_([])
                else:
                    assert om5_r is not None
                    # All visible rows consume their old moments, even at zero gradient.
                    # Only staging for the direction derivative depends on stage_elem.
                    pv_c = (
                        _ptx_ld_global_cs_f32(op5_r, g_idx_n)
                        if use_shn_cs
                        else memref_d.load(op5_r, [g_idx_n])
                    )
                    if_gv = scf.IfOp(stage_elem, [f32], has_else=True)
                    with ir.InsertionPoint(if_gv.then_block):
                        if need_dir_grad:
                            sc_off = arith.addi(
                                arith.muli(r_n_idx, arith.constant(idx_ty, c_stride)),
                                col_n_idx,
                            )
                            memref_d.store(pv_c, ir_r("s_c"), [sc_off])
                        band_n = arith.divui(col_n, c3_i32)
                        ch_n = arith.subi(col_n, arith.muli(band_n, c3_i32))
                        bv_off = arith.addi(
                            arith.muli(r_n_idx, arith.constant(idx_ty, bv_stride)),
                            arith.index_cast(idx_ty, band_n),
                        )
                        vo_off = arith.addi(
                            arith.muli(r_n_idx, c3_idx),
                            arith.index_cast(idx_ty, ch_n),
                        )
                        scf.yield_(
                            [
                                arith.mulf(
                                    memref_d.load(ir_r("s_bv"), [bv_off]),
                                    memref_d.load(ir_r("s_vo"), [vo_off]),
                                )
                            ]
                        )
                    with ir.InsertionPoint(if_gv.else_block):
                        scf.yield_([c0_f32])
                    _mlir_adam_elem(
                        op5_r,
                        om5_r,
                        ov5_r,
                        g_idx_n,
                        if_gv.results[0],
                        lr_shn,
                        b1_c,
                        omb1_c,
                        b2_c,
                        omb2_c,
                        eps_c,
                        cop_cs=use_shn_cs,
                        skip_zero_state=True,
                        pv_pre_val=pv_c,
                        moment_bf16=shn_bf16,
                        m_bf16_only=shn_row_v,
                        inv_den_override=inv_den_n,
                        v_sr_seed=shn_sr_seed,
                    )
            elif not shn_rms_row:
                assert om5_r is not None
                gv_n = (
                    c0_f32
                    if fuse_shN
                    else (
                        _ptx_ld_global_cs_f32(ir_r("g5"), g_idx_n)
                        if use_shn_cs
                        else memref_d.load(ir_r("g5"), [g_idx_n])
                    )
                )
                _mlir_adam_elem(
                    op5_r,
                    om5_r,
                    ov5_r,
                    g_idx_n,
                    gv_n,
                    lr_shn,
                    b1_c,
                    omb1_c,
                    b2_c,
                    omb2_c,
                    eps_c,
                    cop_cs=use_shn_cs,
                    skip_zero_state=True,
                    hoist_p=not zero_sh,
                    moment_bf16=shn_bf16,
                    m_bf16_only=shn_row_v,
                    inv_den_override=inv_den_n,
                    v_sr_seed=shn_sr_seed,
                )
            scf.yield_([arith.addi(k_val, arith.constant(i32, 256))])

    def _emit_shn_phase3_body() -> None:
        if need_shn_recon and d_shN == 45 and active_elems == 45:
            # Contiguous 32x45 = 1,440-float slab (128B-aligned) dominates after Morton
            # reordering. Keep 3 coalesced 256-thread waves in flight, using the
            # same cache policy as partial blocks for FP32 parameters and moments.
            is_full = arith.cmpi(arith.CmpIPredicate.eq, n_act_cta, c32_i32)
            if has_dyn_sh:
                is_full = arith.andi(
                    is_full,
                    arith.cmpi(arith.CmpIPredicate.eq, act_elems_lim, c_d_shn_i32),
                )
            c_bv_st = arith.constant(idx_ty, bv_stride)
            c_c_st = arith.constant(idx_ty, c_stride)
            c_160_i32 = arith.constant(i32, 160)

            wave_cs = use_shn_cs or shn_m_bf16

            def _ld_wave_f32(src: ir.Value, idx: ir.Value) -> ir.Value:
                if wave_cs:
                    return _ptx_ld_global_cs_f32(src, idx)
                return memref_d.load(src, [idx])

            def _ld_wave_state(g_idx: ir.Value) -> list[ir.Value]:
                assert om5_r is not None
                vals_w = [
                    _ld_wave_f32(op5_r, g_idx),
                    _ptx_ld_global_bf16_as_f32(om5_r, g_idx, cop_cs=True)
                    if shn_m_bf16
                    else _ld_wave_f32(om5_r, g_idx),
                ]
                if not shn_row_v:
                    vals_w.append(
                        _ptx_ld_global_bf16_as_f32(ov5_r, g_idx, cop_cs=True)
                        if shn_bf16
                        else _ld_wave_f32(ov5_r, g_idx)
                    )
                return vals_w

            def _emit_wave_batch(waves: tuple[int, ...]) -> None:
                staged = []
                for w_i in waves:
                    k_w = (
                        tid_i32 if w_i == 0 else arith.addi(tid_i32, arith.constant(i32, w_i * 256))
                    )
                    g_w = arith.addi(base_off, arith.index_cast(idx_ty, k_w))
                    partial = w_i == 5
                    if shn_rms_row:
                        r_w = arith.divui(k_w, c_d_shn_i32)
                        has_vw = arith.cmpi(
                            arith.CmpIPredicate.ne,
                            arith.andi(arith.shrui(hvo_mask, r_w), c1_i32),
                            c0_i32,
                        )
                        in_w = (
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_160_i32),
                                has_vw,
                            )
                            if partial
                            else has_vw
                        )
                        if_ld = scf.IfOp(in_w, [f32], has_else=True)
                        with ir.InsertionPoint(if_ld.then_block):
                            scf.yield_([_ptx_ld_global_cs_f32(op5_r, g_w)])
                        with ir.InsertionPoint(if_ld.else_block):
                            scf.yield_([c0_f32])
                        staged.append((k_w, g_w, in_w, if_ld.results[0], None, None))
                        continue
                    if partial:
                        in_w = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_160_i32)
                        res_tys = [f32, f32] if shn_row_v else [f32, f32, f32]
                        if_ld = scf.IfOp(in_w, res_tys, has_else=True)
                        with ir.InsertionPoint(if_ld.then_block):
                            scf.yield_(_ld_wave_state(g_w))
                        with ir.InsertionPoint(if_ld.else_block):
                            scf.yield_([c0_f32] * len(res_tys))
                        vals_ld = list(if_ld.results)
                    else:
                        in_w = None
                        vals_ld = _ld_wave_state(g_w)
                    pv_w, mv_w = vals_ld[0], vals_ld[1]
                    vv_w = None if shn_row_v else vals_ld[2]
                    staged.append((k_w, g_w, in_w, pv_w, mv_w, vv_w))

                for k_w, g_w, in_w, pv_w, mv_w, vv_w in staged:

                    def _finish_wave(_k=k_w, _g=g_w, _pv=pv_w, _mv=mv_w, _vv=vv_w) -> None:
                        r_w = arith.divui(_k, c_d_shn_i32)
                        col_w = arith.subi(_k, arith.muli(r_w, c_d_shn_i32))
                        r_idx = arith.index_cast(idx_ty, r_w)
                        if shn_rms_row:
                            if need_dir_grad:
                                sc_o = arith.addi(
                                    arith.muli(r_idx, c_c_st),
                                    arith.index_cast(idx_ty, col_w),
                                )
                                memref_d.store(_pv, ir_r("s_c"), [sc_o])
                            band_w = arith.divui(col_w, c3_i32)
                            ch_w = arith.subi(col_w, arith.muli(band_w, c3_i32))
                            bv_o = arith.addi(
                                arith.muli(r_idx, c_bv_st),
                                arith.index_cast(idx_ty, band_w),
                            )
                            vo_o = arith.addi(
                                arith.muli(r_idx, c3_idx),
                                arith.index_cast(idx_ty, ch_w),
                            )
                            gv_w = arith.mulf(
                                memref_d.load(ir_r("s_bv"), [bv_o]),
                                memref_d.load(ir_r("s_vo"), [vo_o]),
                            )
                            _emit_rms_store(
                                _g,
                                _pv,
                                gv_w,
                                memref_d.load(ir_r("s_vden"), [r_idx]),
                                cop_cs=True,
                            )
                            return
                        assert om5_r is not None
                        has_vw = arith.cmpi(
                            arith.CmpIPredicate.ne,
                            arith.andi(arith.shrui(hvo_mask, r_w), c1_i32),
                            c0_i32,
                        )
                        if_gv = scf.IfOp(has_vw, [f32], has_else=True)
                        with ir.InsertionPoint(if_gv.then_block):
                            if need_dir_grad:
                                sc_o = arith.addi(
                                    arith.muli(r_idx, c_c_st),
                                    arith.index_cast(idx_ty, col_w),
                                )
                                memref_d.store(_pv, ir_r("s_c"), [sc_o])
                            band_w = arith.divui(col_w, c3_i32)
                            ch_w = arith.subi(col_w, arith.muli(band_w, c3_i32))
                            bv_o = arith.addi(
                                arith.muli(r_idx, c_bv_st),
                                arith.index_cast(idx_ty, band_w),
                            )
                            vo_o = arith.addi(
                                arith.muli(r_idx, c3_idx),
                                arith.index_cast(idx_ty, ch_w),
                            )
                            scf.yield_(
                                [
                                    arith.mulf(
                                        memref_d.load(ir_r("s_bv"), [bv_o]),
                                        memref_d.load(ir_r("s_vo"), [vo_o]),
                                    )
                                ]
                            )
                        with ir.InsertionPoint(if_gv.else_block):
                            scf.yield_([c0_f32])
                        _mlir_adam_elem(
                            op5_r,
                            om5_r,
                            ov5_r,
                            _g,
                            if_gv.results[0],
                            lr_shn,
                            b1_c,
                            omb1_c,
                            b2_c,
                            omb2_c,
                            eps_c,
                            cop_cs=wave_cs,
                            skip_zero_state=True,
                            pv_pre_val=_pv,
                            mv_pre_val=_mv,
                            vv_pre_val=_vv,
                            moment_bf16=shn_bf16,
                            m_bf16_only=shn_row_v,
                            inv_den_override=(
                                memref_d.load(ir_r("s_vden"), [r_idx]) if shn_row_v else None
                            ),
                            v_sr_seed=shn_sr_seed,
                        )

                    if in_w is not None:
                        if_inw = scf.IfOp(in_w)
                        with ir.InsertionPoint(if_inw.then_block):
                            _finish_wave()
                            scf.yield_([])
                    else:
                        _finish_wave()

            if_full = scf.IfOp(is_full, has_else=True)
            with ir.InsertionPoint(if_full.then_block):
                _emit_wave_batch((0, 1, 2))
                _emit_wave_batch((3, 4, 5))
                scf.yield_([])
            with ir.InsertionPoint(if_full.else_block):
                _emit_shn_generic_loop()
                scf.yield_([])
        else:
            _emit_shn_generic_loop()

    return (_emit_shn_generic_loop, _emit_shn_phase3_body)
