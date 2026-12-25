# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU tile-emit, compaction, and histogram-gather kernels."""

from __future__ import annotations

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
    memref as memref_d,
    scf,
)

from ._isect_accutile import _EMIT_WCAP
from ._isect_compact import (
    _compact_vis_depth_pallas as _compact_vis_depth_pallas,
    _fill_tail_pallas as _fill_tail_pallas,
    _gather_scan_counts_pallas as _gather_scan_counts_pallas,
)
from ._isect_emit_helpers import _make_emit_helpers_for_config
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO
from ._ptx import (
    _ptx_atom_global_add_u32,
    _ptx_bar_warp_sync,
    _ptx_brev,
    _ptx_clz,
    _ptx_lanemask_lt,
    _ptx_popc,
    _ptx_shfl_idx_i32,
    _ptx_st_shared_i32,
    _ptx_st_shared_u16_from_i32,
    _ptx_vote_ballot,
    _smem_addr_u32,
)


def _emit_tiles_pallas(
    m2d_1d: Array,
    rad_1d: Array,
    con_1d: Array,
    opa_1d: Array,
    img_1d: Array,
    order: Array,
    counts_ord: Array,
    end_offsets_ord: Array,
    *,
    n_entries: int,
    n_gauss_per_img: int,
    packed: bool,
    ordered: bool,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    use_accutile: bool,
    key_u16: bool = False,
    coalesced_emit: bool = False,
    active_count: Array | None = None,
    emit_vis_ids_1d: Array | None = None,
    ell_m2d_1d: Array | None = None,
    lp_filter_inv_sq: float | None = None,
    inline_meta: bool = False,
    aos_geom: bool = False,
) -> tuple[Array, Array]:
    block = 256
    warps = block // 32
    key_dtype = jnp.uint16 if key_u16 else jnp.uint32
    key_shift = 1 if key_u16 else 2
    has_ac = active_count is not None
    has_vids = emit_vis_ids_1d is not None
    has_ell = bool(use_accutile and ell_m2d_1d is not None)
    has_lp = bool(use_accutile and lp_filter_inv_sq is not None and lp_filter_inv_sq > 0.0)
    # Limit divergent per-thread loops. A separate warp handles each large footprint.
    # Only the per-entry emitter (2DGS) gains from it (2DGS step -1.7%); on the inline-meta
    # path (3DGS training and inference) the split made a 1M synthetic inference frame 8-9%
    # slower and left training unchanged, so that path keeps the single kernel.
    large_min = 16
    split_big = (
        (not coalesced_emit)
        and ((not inline_meta) or has_lp)
        and (n_entries >= 4096)
        and (max_pairs >= 16384)
    )
    # The queued spans are disjoint. At most one straddles the arena boundary.
    big_cap = min(n_entries, cdiv(max_pairs, large_min)) if split_big else 1
    vids_in = emit_vis_ids_1d if has_vids else jnp.zeros((1,), dtype=jnp.int32)
    em2_in = ell_m2d_1d if has_ell else jnp.zeros((1,), dtype=jnp.float32)
    ac_in = (
        jnp.asarray(active_count, dtype=jnp.int32).reshape(1)
        if has_ac
        else jnp.array([n_entries], dtype=jnp.int32)
    )

    _make_emit_helpers = _make_emit_helpers_for_config(
        aos_geom=aos_geom,
        coalesced_emit=coalesced_emit,
        has_ell=has_ell,
        has_lp=has_lp,
        key_shift=key_shift,
        key_u16=key_u16,
        lp_filter_inv_sq=lp_filter_inv_sq,
        max_pairs=max_pairs,
        n_gauss_per_img=n_gauss_per_img,
        packed=packed,
        tile_height=tile_height,
        tile_n_bits=tile_n_bits,
        tile_size=tile_size,
        tile_width=tile_width,
        use_accutile=use_accutile,
    )

    def _emit_body(
        m2r,
        radr,
        conr,
        opar,
        em2r,
        vidsr,
        imgr,
        ordr,
        cntr,
        endr,
        acr,
        okr,
        ofr,
        s_keys_ir: ir.Value | None,
        s_fids_ir: ir.Value | None,
        big_st_ir: ir.Value | None = None,
        big_j_ir: ir.Value | None = None,
    ) -> None:
        idx_ty = ir.IndexType.get()
        i1 = ir.IntegerType.get_signless(1)
        i32 = ir.IntegerType.get_signless(32)
        i64 = ir.IntegerType.get_signless(64)
        tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
        bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
        lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
        warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
        cta_first = arith.muli(bid_i32, arith.constant(i32, block))
        j_i32 = arith.addi(cta_first, tid_i32)
        c0_i32 = arith.constant(i32, 0)
        c1_i32 = arith.constant(i32, 1)
        c32_i32 = arith.constant(i32, 32)
        c_maxp = arith.constant(i32, max_pairs)
        c_nent = arith.constant(i32, n_entries)

        lim = (
            arith.minsi(
                arith.maxsi(memref_d.load(acr, [arith.constant(idx_ty, 0)]), c0_i32), c_nent
            )
            if has_ac
            else c_nent
        )
        if_cta = (
            scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, cta_first, lim))
            if (has_ac or coalesced_emit)
            else None
        )
        cta_ctx = ir.InsertionPoint(if_cta.then_block) if if_cta is not None else None
        if cta_ctx is not None:
            cta_ctx.__enter__()

        wcap = 288 if (inline_meta and not coalesced_emit) else _EMIT_WCAP
        w_sm_i32 = arith.muli(warp_i32, arith.constant(i32, wcap))
        (
            sk_base,
            sf_base,
            _store_gmem,
            _store_smem_w,
            _flush_smem_to_gmem,
            _emit_one_per_thread,
            _emit_one_coop_large,
        ) = _make_emit_helpers(
            m2r, radr, conr, opar, em2r, imgr, okr, ofr, s_keys_ir, s_fids_ir, lane_i32, w_sm_i32
        )

        in_range = arith.cmpi(arith.CmpIPredicate.slt, j_i32, lim)
        j_idx = arith.index_cast(idx_ty, j_i32)
        if coalesced_emit:
            # Load (cnt, end_off) cleanly even on partial last warp so w_end - w_start is exact.
            if_ce = scf.IfOp(in_range, [i32, i32], has_else=True)
            with ir.InsertionPoint(if_ce.then_block):
                scf.yield_([memref_d.load(cntr, [j_idx]), memref_d.load(endr, [j_idx])])
            with ir.InsertionPoint(if_ce.else_block):
                last_off = memref_d.load(endr, [arith.index_cast(idx_ty, arith.subi(lim, c1_i32))])
                scf.yield_([c0_i32, last_off])
            cnt, end_off = if_ce.results[0], if_ce.results[1]
            offset = arith.subi(end_off, cnt)
            active_mask = _ptx_vote_ballot(arith.cmpi(arith.CmpIPredicate.sgt, cnt, c0_i32))
            if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, active_mask, c0_i32))
            with ir.InsertionPoint(if_act.then_block):
                w_start = _ptx_shfl_idx_i32(offset, c0_i32)
                w_end = _ptx_shfl_idx_i32(end_off, arith.constant(i32, 31))
                w_total = arith.subi(w_end, w_start)
                if_wt = scf.IfOp(
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sgt, w_total, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, w_start, c_maxp),
                    )
                )
                with ir.InsertionPoint(if_wt.then_block):
                    if_id = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.sgt, cnt, c0_i32), [i32, i32], has_else=True
                    )
                    with ir.InsertionPoint(if_id.then_block):
                        raw_id = memref_d.load(ordr, [j_idx]) if ordered else j_i32
                        src_id = (
                            memref_d.load(vidsr, [arith.index_cast(idx_ty, raw_id)])
                            if has_vids
                            else raw_id
                        )
                        scf.yield_([src_id, raw_id])
                    with ir.InsertionPoint(if_id.else_block):
                        scf.yield_([c0_i32, c0_i32])
                    i_val, o_val = if_id.results[0], if_id.results[1]
                    large_mask = _ptx_vote_ballot(arith.cmpi(arith.CmpIPredicate.sgt, cnt, c32_i32))
                    fast_warp = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.eq, large_mask, c0_i32),
                        arith.cmpi(
                            arith.CmpIPredicate.sle, w_total, arith.constant(i32, _EMIT_WCAP)
                        ),
                    )
                    if_fw = scf.IfOp(fast_warp, has_else=True)
                    with ir.InsertionPoint(if_fw.then_block):
                        if_c0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, cnt, c0_i32))
                        with ir.InsertionPoint(if_c0.then_block):
                            _emit_one_per_thread(
                                i_val,
                                o_val,
                                arith.subi(offset, w_start),
                                _store_smem_w,
                            )
                            scf.yield_([])
                        _flush_smem_to_gmem(w_start, w_total)
                        scf.yield_([])
                    with ir.InsertionPoint(if_fw.else_block):
                        c_ff = arith.constant(i32, 0xFF)
                        for q in range(4):
                            l0_i = q * 8
                            l1_i = l0_i + 8
                            q_act = arith.andi(
                                active_mask
                                if l0_i == 0
                                else arith.shrui(active_mask, arith.constant(i32, l0_i)),
                                c_ff,
                            )
                            if_qa = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, q_act, c0_i32))
                            with ir.InsertionPoint(if_qa.then_block):
                                q_start = _ptx_shfl_idx_i32(offset, arith.constant(i32, l0_i))
                                q_end = _ptx_shfl_idx_i32(end_off, arith.constant(i32, l1_i - 1))
                                q_tot = arith.subi(q_end, q_start)
                                if_qt = scf.IfOp(
                                    arith.andi(
                                        arith.cmpi(arith.CmpIPredicate.sgt, q_tot, c0_i32),
                                        arith.cmpi(arith.CmpIPredicate.slt, q_start, c_maxp),
                                    )
                                )
                                with ir.InsertionPoint(if_qt.then_block):
                                    q_large = arith.andi(
                                        large_mask
                                        if l0_i == 0
                                        else arith.shrui(large_mask, arith.constant(i32, l0_i)),
                                        c_ff,
                                    )
                                    if_ql = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.eq, q_large, c0_i32),
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_ql.then_block):
                                        in_q = arith.andi(
                                            arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.sge,
                                                    lane_i32,
                                                    arith.constant(i32, l0_i),
                                                ),
                                                arith.cmpi(
                                                    arith.CmpIPredicate.slt,
                                                    lane_i32,
                                                    arith.constant(i32, l1_i),
                                                ),
                                            ),
                                            arith.cmpi(arith.CmpIPredicate.sgt, cnt, c0_i32),
                                        )
                                        if_iq = scf.IfOp(in_q)
                                        with ir.InsertionPoint(if_iq.then_block):
                                            _emit_one_per_thread(
                                                i_val,
                                                o_val,
                                                arith.subi(offset, q_start),
                                                _store_smem_w,
                                            )
                                            scf.yield_([])
                                        _flush_smem_to_gmem(q_start, q_tot)
                                        _ptx_bar_warp_sync()
                                        scf.yield_([])
                                    with ir.InsertionPoint(if_ql.else_block):
                                        w_rem = scf.WhileOp([i32], [q_act])
                                        wrb = w_rem.before.blocks.append(i32)
                                        wra = w_rem.after.blocks.append(i32)
                                        with ir.InsertionPoint(wrb):
                                            scf.ConditionOp(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.ne,
                                                    wrb.arguments[0],
                                                    c0_i32,
                                                ),
                                                [wrb.arguments[0]],
                                            )
                                        with ir.InsertionPoint(wra):
                                            rm = wra.arguments[0]
                                            bit = _ptx_clz(_ptx_brev(rm))
                                            rm_nxt = arith.andi(rm, arith.subi(rm, c1_i32))
                                            src_l = (
                                                bit
                                                if l0_i == 0
                                                else arith.addi(arith.constant(i32, l0_i), bit)
                                            )
                                            i_l = _ptx_shfl_idx_i32(i_val, src_l)
                                            o_l = (
                                                _ptx_shfl_idx_i32(o_val, src_l) if has_vids else i_l
                                            )
                                            off_l = _ptx_shfl_idx_i32(offset, src_l)
                                            _emit_one_coop_large(i_l, o_l, off_l)
                                            scf.yield_([rm_nxt])
                                        scf.yield_([])
                                    scf.yield_([])
                                scf.yield_([])
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])
        else:
            if_cnt = scf.IfOp(in_range, [i32], has_else=True)
            with ir.InsertionPoint(if_cnt.then_block):
                scf.yield_([memref_d.load(cntr, [j_idx])])
            with ir.InsertionPoint(if_cnt.else_block):
                scf.yield_([c0_i32])
            raw_cnt = if_cnt.results[0]

            if inline_meta:
                # Fast path: when all 32 lanes in a warp carry 3x3 inline bitmasks (<= 288 pairs),
                # stage pairs in per-warp SMEM and flush to GMEM with 100% coalesced 32-lane stores.
                assert sk_base is not None and sf_base is not None
                is_inl = arith.cmpi(arith.CmpIPredicate.slt, raw_cnt, c0_i32)
                all_inl = arith.cmpi(
                    arith.CmpIPredicate.eq, _ptx_vote_ballot(is_inl), arith.constant(i32, -1)
                )
                tw_m3 = arith.constant(i32, tile_width - 3)
                c11_i32 = arith.constant(i32, 11)
                c5_i32 = arith.constant(i32, 5)

                def _emit_inline_mask(
                    raw_v: ir.Value, out_id_v: ir.Value, start_sl: ir.Value, store_f
                ) -> None:
                    t0_v = arith.andi(raw_v, arith.constant(i32, 0xFFFF))
                    mask_v = arith.andi(
                        arith.shrui(raw_v, arith.constant(i32, 16)), arith.constant(i32, 0x1FF)
                    )
                    mw_op = scf.WhileOp([i32, i32], [mask_v, start_sl])
                    mwb = mw_op.before.blocks.append(i32, i32)
                    mwa = mw_op.after.blocks.append(i32, i32)
                    with ir.InsertionPoint(mwb):
                        scf.ConditionOp(
                            arith.cmpi(arith.CmpIPredicate.ne, mwb.arguments[0], c0_i32),
                            list(mwb.arguments),
                        )
                    with ir.InsertionPoint(mwa):
                        cur_m, cur_sl = mwa.arguments
                        bit_i = _ptx_clz(_ptx_brev(cur_m))
                        nxt_m = arith.andi(cur_m, arith.subi(cur_m, c1_i32))
                        dy_i = arith.shrui(arith.muli(bit_i, c11_i32), c5_i32)
                        tk_i = arith.addi(arith.addi(t0_v, bit_i), arith.muli(dy_i, tw_m3))
                        store_f(tk_i, out_id_v, cur_sl)
                        scf.yield_([nxt_m, arith.addi(cur_sl, c1_i32)])

                def _store_smem_unchecked(k_v: ir.Value, f_v: ir.Value, rel_sl: ir.Value) -> None:
                    s_pos = arith.addi(w_sm_i32, rel_sl)
                    k_addr = _smem_addr_u32(sk_base, s_pos, key_shift)
                    if key_u16:
                        _ptx_st_shared_u16_from_i32(k_v, k_addr)
                    else:
                        _ptx_st_shared_i32(k_v, k_addr)
                    _ptx_st_shared_i32(f_v, _smem_addr_u32(sf_base, s_pos, 2))

                if_all_inl = scf.IfOp(all_inl, has_else=True)
                with ir.InsertionPoint(if_all_inl.then_block):
                    mask_a = arith.andi(
                        arith.shrui(raw_cnt, arith.constant(i32, 16)), arith.constant(i32, 0x1FF)
                    )
                    cnt_a = _ptx_popc(mask_a)
                    end_a = memref_d.load(endr, [j_idx])
                    slot_a = arith.subi(end_a, cnt_a)
                    out_id_a = memref_d.load(ordr, [j_idx]) if ordered else j_i32
                    w_start_a = _ptx_shfl_idx_i32(slot_a, c0_i32)
                    w_end_a = _ptx_shfl_idx_i32(end_a, arith.constant(i32, 31))
                    w_tot_a = arith.subi(w_end_a, w_start_a)
                    _emit_inline_mask(
                        raw_cnt, out_id_a, arith.subi(slot_a, w_start_a), _store_smem_unchecked
                    )
                    _flush_smem_to_gmem(w_start_a, w_tot_a)
                    scf.yield_([])
                with ir.InsertionPoint(if_all_inl.else_block):
                    if_inl = scf.IfOp(is_inl)
                    with ir.InsertionPoint(if_inl.then_block):
                        mask_b = arith.andi(
                            arith.shrui(raw_cnt, arith.constant(i32, 16)),
                            arith.constant(i32, 0x1FF),
                        )
                        cnt_b = _ptx_popc(mask_b)
                        slot_b = arith.subi(memref_d.load(endr, [j_idx]), cnt_b)
                        out_id_b = memref_d.load(ordr, [j_idx]) if ordered else j_i32
                        _emit_inline_mask(raw_cnt, out_id_b, slot_b, _store_gmem)
                        scf.yield_([])
                    cnt = arith.select(is_inl, c0_i32, raw_cnt)
            else:
                if_all_inl = None
                cnt = raw_cnt

            def _emit_non_inline(cnt_v: ir.Value) -> None:
                c_large = arith.constant(i32, large_min)
                is_small = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, cnt_v, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.slt, cnt_v, c_large),
                )
                if_sm = scf.IfOp(is_small)
                with ir.InsertionPoint(if_sm.then_block):
                    base_slot = arith.subi(memref_d.load(endr, [j_idx]), cnt_v)
                    out_id = memref_d.load(ordr, [j_idx]) if ordered else j_i32
                    flat_id = (
                        memref_d.load(vidsr, [arith.index_cast(idx_ty, out_id)])
                        if has_vids
                        else out_id
                    )
                    _emit_one_per_thread(flat_id, out_id, base_slot, _store_gmem)
                    scf.yield_([])

                is_big = arith.cmpi(arith.CmpIPredicate.sge, cnt_v, c_large)
                if big_st_ir is not None and big_j_ir is not None:
                    # Enqueue live large Gaussians into big_j via warp-aggregated atomicAdd so a
                    # dedicated warp-per-Gaussian pass distributes them uniformly across all SMs.
                    if_bchk = scf.IfOp(is_big, [i1], has_else=True)
                    with ir.InsertionPoint(if_bchk.then_block):
                        b_base_chk = arith.subi(memref_d.load(endr, [j_idx]), cnt_v)
                        scf.yield_([arith.cmpi(arith.CmpIPredicate.slt, b_base_chk, c_maxp)])
                    with ir.InsertionPoint(if_bchk.else_block):
                        scf.yield_([arith.constant(i1, 0)])
                    is_big_live = if_bchk.results[0]
                    big_mask = _ptx_vote_ballot(is_big_live)
                    if_any_big = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, big_mask, c0_i32))
                    with ir.InsertionPoint(if_any_big.then_block):
                        n_big_w = _ptx_popc(big_mask)
                        if_l0 = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32),
                            [i32],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_l0.then_block):
                            scf.yield_(
                                [
                                    _ptx_atom_global_add_u32(
                                        big_st_ir, arith.constant(i64, 0), n_big_w
                                    )
                                ]
                            )
                        with ir.InsertionPoint(if_l0.else_block):
                            scf.yield_([c0_i32])
                        q_base = _ptx_shfl_idx_i32(if_l0.results[0], c0_i32)
                        if_bl = scf.IfOp(is_big_live)
                        with ir.InsertionPoint(if_bl.then_block):
                            q_rank = _ptx_popc(arith.andi(big_mask, _ptx_lanemask_lt()))
                            q_pos = arith.addi(q_base, q_rank)
                            if_qp = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, q_pos, arith.constant(i32, big_cap)
                                )
                            )
                            with ir.InsertionPoint(if_qp.then_block):
                                memref_d.store(j_i32, big_j_ir, [arith.index_cast(idx_ty, q_pos)])
                                scf.yield_([])
                            scf.yield_([])
                        scf.yield_([])
                else:
                    if_bp = scf.IfOp(is_big, [i32, i32, i32], has_else=True)
                    with ir.InsertionPoint(if_bp.then_block):
                        raw_bid = memref_d.load(ordr, [j_idx]) if ordered else j_i32
                        src_bid = (
                            memref_d.load(vidsr, [arith.index_cast(idx_ty, raw_bid)])
                            if has_vids
                            else raw_bid
                        )
                        scf.yield_(
                            [
                                arith.subi(memref_d.load(endr, [j_idx]), cnt_v),
                                src_bid,
                                raw_bid,
                            ]
                        )
                    with ir.InsertionPoint(if_bp.else_block):
                        scf.yield_([c0_i32, c0_i32, c0_i32])
                    my_base, my_fid, my_oid = if_bp.results[0], if_bp.results[1], if_bp.results[2]

                    big_mask = _ptx_vote_ballot(is_big)
                    if_any_big = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, big_mask, c0_i32))
                    with ir.InsertionPoint(if_any_big.then_block):
                        wb_op = scf.WhileOp([i32], [big_mask])
                        wb_b = wb_op.before.blocks.append(i32)
                        wb_a = wb_op.after.blocks.append(i32)
                        with ir.InsertionPoint(wb_b):
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.ne, wb_b.arguments[0], c0_i32),
                                [wb_b.arguments[0]],
                            )
                        with ir.InsertionPoint(wb_a):
                            m_cur = wb_a.arguments[0]
                            src_lane = _ptx_clz(_ptx_brev(m_cur))
                            m_next = arith.andi(m_cur, arith.subi(m_cur, c1_i32))
                            b_base = _ptx_shfl_idx_i32(my_base, src_lane)
                            b_fid = _ptx_shfl_idx_i32(my_fid, src_lane)
                            b_oid = _ptx_shfl_idx_i32(my_oid, src_lane) if has_vids else b_fid
                            _emit_one_coop_large(b_fid, b_oid, b_base)
                            scf.yield_([m_next])
                        scf.yield_([])

            if if_all_inl is not None:
                with ir.InsertionPoint(if_all_inl.else_block):
                    _emit_non_inline(cnt)
                    scf.yield_([])
            else:
                _emit_non_inline(cnt)

        if cta_ctx is not None:
            scf.yield_([])
            cta_ctx.__exit__(None, None, None)

    # Both emit kernels use a uint32 queue count to keep the aliased zero
    # initializer distinct from the read-only int32 placeholders in XLA.
    def _run_big_phase(
        out_keys: Array, out_fids: Array, big_j: Array, big_state: Array
    ) -> tuple[Array, Array]:
        big_warps = 4
        sm_count = int(getattr(jax.devices()[0], "core_count", 0) or 128)
        big_grid = min(cdiv(big_cap, big_warps), 8 * sm_count)
        total_big_warps = big_grid * big_warps

        def kernel_big(
            m2d_ref,
            rad_ref,
            con_ref,
            opa_ref,
            em2_ref,
            vids_ref,
            img_ref,
            ord_ref,
            cnt_ref,
            end_ref,
            bj_ref,
            big_count_ref,
            _ok_in_ref,
            _of_in_ref,
            ok_out_ref,
            of_out_ref,
        ):
            del _ok_in_ref, _of_in_ref

            @plgpu.inline_mgpu(
                arg_types=(*(_REF_RO,) * 12, _REF_RW, _REF_RW),
                return_type=(),
            )
            def _run_big(
                ctx,
                m2r,
                radr,
                conr,
                opar,
                em2r,
                vidsr,
                imgr,
                ordr,
                cntr,
                endr,
                bjr,
                bstr,
                okr,
                ofr,
            ):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
                bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c_bcap = arith.constant(i32, big_cap)
                c_twarps = arith.constant(i32, total_big_warps)

                n_big = arith.minsi(memref_d.load(bstr, [c0_idx]), c_bcap)
                _, _, _, _, _, _, _emit_one_coop_large = _make_emit_helpers(
                    m2r, radr, conr, opar, em2r, imgr, okr, ofr, None, None, lane_i32, None
                )

                # Interleave the first warp of each CTA, then stride through the queue.
                g_warp = arith.addi(arith.muli(warp_i32, arith.constant(i32, big_grid)), bid_i32)
                tasks = scf.ForOp(g_warp, n_big, c_twarps)
                with ir.InsertionPoint(tasks.body):
                    t_idx = tasks.induction_variable
                    j_v = memref_d.load(bjr, [arith.index_cast(idx_ty, t_idx)])
                    j_idx_l = arith.index_cast(idx_ty, j_v)
                    cnt_l = memref_d.load(cntr, [j_idx_l])
                    end_l = memref_d.load(endr, [j_idx_l])
                    b_base = arith.subi(end_l, cnt_l)
                    b_oid = memref_d.load(ordr, [j_idx_l]) if ordered else j_v
                    b_fid = (
                        memref_d.load(vidsr, [arith.index_cast(idx_ty, b_oid)])
                        if has_vids
                        else b_oid
                    )
                    _emit_one_coop_large(b_fid, b_oid, b_base)
                    scf.yield_([])

            _run_big(
                m2d_ref,
                rad_ref,
                con_ref,
                opa_ref,
                em2_ref,
                vids_ref,
                img_ref,
                ord_ref,
                cnt_ref,
                end_ref,
                bj_ref,
                big_count_ref,
                ok_out_ref,
                of_out_ref,
            )

        ok_f, of_f = mgpu_call(
            kernel_big,
            out_shape=(
                jax.ShapeDtypeStruct((max_pairs,), key_dtype),
                jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
            ),
            grid=(big_grid,),
            input_output_aliases={12: 0, 13: 1},
            uninit_outputs=True,
            num_threads=1,
            pdl_wait=True,
            pdl_launch=True,
        )(
            m2d_1d,
            rad_1d,
            con_1d,
            opa_1d,
            em2_in,
            vids_in,
            img_1d,
            order,
            counts_ord,
            end_offsets_ord,
            big_j,
            big_state,
            out_keys,
            out_fids,
        )
        return ok_f, of_f

    if coalesced_emit or inline_meta:
        smem_wcap = 288 if (inline_meta and not coalesced_emit) else _EMIT_WCAP
        if split_big:

            def kernel_cs(
                m2d_ref,
                rad_ref,
                con_ref,
                opa_ref,
                em2_ref,
                vids_ref,
                img_ref,
                ord_ref,
                cnt_ref,
                end_ref,
                ac_ref,
                _bst_in_ref,
                out_keys_ref,
                out_fids_ref,
                big_j_ref,
                big_st_ref,
                s_keys_ref,
                s_fids_ref,
            ):
                del _bst_in_ref

                @plgpu.inline_mgpu(
                    arg_types=(
                        *(_REF_RO,) * 11,
                        _REF_WO,
                        _REF_WO,
                        _REF_WO,
                        _REF_RW,
                        _REF_RW,
                        _REF_RW,
                    ),
                    return_type=(),
                )
                def _run_emit_cs(
                    ctx,
                    m2r,
                    radr,
                    conr,
                    opar,
                    em2r,
                    vidsr,
                    imgr,
                    ordr,
                    cntr,
                    endr,
                    acr,
                    okr,
                    ofr,
                    bjr,
                    bstr,
                    skr,
                    sfr,
                ):
                    del ctx
                    _emit_body(
                        m2r,
                        radr,
                        conr,
                        opar,
                        em2r,
                        vidsr,
                        imgr,
                        ordr,
                        cntr,
                        endr,
                        acr,
                        okr,
                        ofr,
                        skr,
                        sfr,
                        bstr,
                        bjr,
                    )

                _run_emit_cs(
                    m2d_ref,
                    rad_ref,
                    con_ref,
                    opa_ref,
                    em2_ref,
                    vids_ref,
                    img_ref,
                    ord_ref,
                    cnt_ref,
                    end_ref,
                    ac_ref,
                    out_keys_ref,
                    out_fids_ref,
                    big_j_ref,
                    big_st_ref,
                    s_keys_ref,
                    s_fids_ref,
                )

            ok1, of1, bj1, bst1 = mgpu_call(
                kernel_cs,
                out_shape=(
                    jax.ShapeDtypeStruct((max_pairs,), key_dtype),
                    jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
                    jax.ShapeDtypeStruct((big_cap,), jnp.int32),
                    jax.ShapeDtypeStruct((1,), jnp.uint32),
                ),
                grid=(cdiv(n_entries, block),),
                input_output_aliases={11: 3},
                uninit_outputs=True,
                scratch_types=(
                    plgpu.SMEM((warps * smem_wcap,), key_dtype),
                    plgpu.SMEM((warps * smem_wcap,), jnp.int32),
                ),
                num_threads=2,
                pdl_wait=True,
                pdl_launch=True,
            )(
                m2d_1d,
                rad_1d,
                con_1d,
                opa_1d,
                em2_in,
                vids_in,
                img_1d,
                order,
                counts_ord,
                end_offsets_ord,
                ac_in,
                jnp.zeros((1,), dtype=jnp.uint32),
            )
            return _run_big_phase(ok1, of1, bj1, bst1)

        def kernel_c(
            m2d_ref,
            rad_ref,
            con_ref,
            opa_ref,
            em2_ref,
            vids_ref,
            img_ref,
            ord_ref,
            cnt_ref,
            end_ref,
            ac_ref,
            out_keys_ref,
            out_fids_ref,
            s_keys_ref,
            s_fids_ref,
        ):
            @plgpu.inline_mgpu(
                arg_types=(
                    *(_REF_RO,) * 11,
                    _REF_WO,
                    _REF_WO,
                    _REF_RW,
                    _REF_RW,
                ),
                return_type=(),
            )
            def _run_emit_c(
                ctx,
                m2r,
                radr,
                conr,
                opar,
                em2r,
                vidsr,
                imgr,
                ordr,
                cntr,
                endr,
                acr,
                okr,
                ofr,
                skr,
                sfr,
            ):
                del ctx
                _emit_body(
                    m2r,
                    radr,
                    conr,
                    opar,
                    em2r,
                    vidsr,
                    imgr,
                    ordr,
                    cntr,
                    endr,
                    acr,
                    okr,
                    ofr,
                    skr,
                    sfr,
                )

            _run_emit_c(
                m2d_ref,
                rad_ref,
                con_ref,
                opa_ref,
                em2_ref,
                vids_ref,
                img_ref,
                ord_ref,
                cnt_ref,
                end_ref,
                ac_ref,
                out_keys_ref,
                out_fids_ref,
                s_keys_ref,
                s_fids_ref,
            )

        return mgpu_call(
            kernel_c,
            out_shape=(
                jax.ShapeDtypeStruct((max_pairs,), key_dtype),
                jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
            ),
            grid=(cdiv(n_entries, block),),
            scratch_types=(
                plgpu.SMEM((warps * smem_wcap,), key_dtype),
                plgpu.SMEM((warps * smem_wcap,), jnp.int32),
            ),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )(
            m2d_1d,
            rad_1d,
            con_1d,
            opa_1d,
            em2_in,
            vids_in,
            img_1d,
            order,
            counts_ord,
            end_offsets_ord,
            ac_in,
        )

    if split_big:

        def kernel_s(
            m2d_ref,
            rad_ref,
            con_ref,
            opa_ref,
            em2_ref,
            vids_ref,
            img_ref,
            ord_ref,
            cnt_ref,
            end_ref,
            ac_ref,
            _bst_in_ref,
            out_keys_ref,
            out_fids_ref,
            big_j_ref,
            big_st_ref,
        ):
            del _bst_in_ref

            @plgpu.inline_mgpu(
                arg_types=(
                    *(_REF_RO,) * 11,
                    _REF_WO,
                    _REF_WO,
                    _REF_WO,
                    _REF_RW,
                ),
                return_type=(),
            )
            def _run_emit_s(
                ctx,
                m2r,
                radr,
                conr,
                opar,
                em2r,
                vidsr,
                imgr,
                ordr,
                cntr,
                endr,
                acr,
                okr,
                ofr,
                bjr,
                bstr,
            ):
                del ctx
                _emit_body(
                    m2r,
                    radr,
                    conr,
                    opar,
                    em2r,
                    vidsr,
                    imgr,
                    ordr,
                    cntr,
                    endr,
                    acr,
                    okr,
                    ofr,
                    None,
                    None,
                    bstr,
                    bjr,
                )

            _run_emit_s(
                m2d_ref,
                rad_ref,
                con_ref,
                opa_ref,
                em2_ref,
                vids_ref,
                img_ref,
                ord_ref,
                cnt_ref,
                end_ref,
                ac_ref,
                out_keys_ref,
                out_fids_ref,
                big_j_ref,
                big_st_ref,
            )

        ok1, of1, bj1, bst1 = mgpu_call(
            kernel_s,
            out_shape=(
                jax.ShapeDtypeStruct((max_pairs,), key_dtype),
                jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
                jax.ShapeDtypeStruct((big_cap,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.uint32),
            ),
            grid=(cdiv(n_entries, block),),
            input_output_aliases={11: 3},
            uninit_outputs=True,
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )(
            m2d_1d,
            rad_1d,
            con_1d,
            opa_1d,
            em2_in,
            vids_in,
            img_1d,
            order,
            counts_ord,
            end_offsets_ord,
            ac_in,
            jnp.zeros((1,), dtype=jnp.uint32),
        )
        return _run_big_phase(ok1, of1, bj1, bst1)

    def kernel(
        m2d_ref,
        rad_ref,
        con_ref,
        opa_ref,
        em2_ref,
        vids_ref,
        img_ref,
        ord_ref,
        cnt_ref,
        end_ref,
        ac_ref,
        out_keys_ref,
        out_fids_ref,
    ):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 11,
                _REF_WO,
                _REF_WO,
            ),
            return_type=(),
        )
        def _run_emit(
            ctx, m2r, radr, conr, opar, em2r, vidsr, imgr, ordr, cntr, endr, acr, okr, ofr
        ):
            del ctx
            _emit_body(
                m2r,
                radr,
                conr,
                opar,
                em2r,
                vidsr,
                imgr,
                ordr,
                cntr,
                endr,
                acr,
                okr,
                ofr,
                None,
                None,
            )

        _run_emit(
            m2d_ref,
            rad_ref,
            con_ref,
            opa_ref,
            em2_ref,
            vids_ref,
            img_ref,
            ord_ref,
            cnt_ref,
            end_ref,
            ac_ref,
            out_keys_ref,
            out_fids_ref,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((max_pairs,), key_dtype),
            jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
        ),
        grid=(cdiv(n_entries, block),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m2d_1d,
        rad_1d,
        con_1d,
        opa_1d,
        em2_in,
        vids_in,
        img_1d,
        order,
        counts_ord,
        end_offsets_ord,
        ac_in,
    )
