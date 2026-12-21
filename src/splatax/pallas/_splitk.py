# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Split-K backward MLIR helpers and checkpoint-capacity gating."""

from __future__ import annotations

from collections.abc import (
    Callable,
    Sequence,
)

from jax.experimental.mosaic import gpu as mgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    memref as memref_d,
    scf,
)

from ._ptx import (
    _emit_atomic_add_elem,
    _ptx_atom_global_add_u32,
    _ptx_ld_global_v2_i32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_redux_max_s32,
    _ptx_st_global_v2_i32,
    _ptx_st_shared_f32,
    _ptx_st_shared_i32,
    _ptx_vote_any,
    _smem_addr_u32,
    _smem_base_u32,
)


def _compute_bwd_split_max_ckpts(
    *,
    stride: int,
    max_ckpts_cap: int,
    min_pairs_mult: int,
    tile_size: int,
    cdim: int,
    use_aos: bool,
    n_isects: int,
    disabled: bool = False,
) -> int:
    """Return bounded interior checkpoint slot capacity for Split-K backward (0 = disabled)."""
    if (
        stride <= 0
        or (not use_aos)
        or disabled
        or tile_size != 16
        or cdim > 4
        or n_isects < min_pairs_mult * stride
    ):
        return 0
    return min(n_isects // stride, max_ckpts_cap)


def _mlir_reduce_bg_and_last(
    *,
    pix_lasts: Sequence[ir.Value],
    pix_tfs: Sequence[ir.Value],
    pix_vrs: Sequence[Sequence[ir.Value]],
    bg_ir: ir.Value,
    g_bg_ir: ir.Value | None,
    s_wbg_ir: ir.Value | None,
    s_wmax_ir: ir.Value,
    img_id: ir.Value,
    tid: ir.Value,
    tid_i32: ir.Value,
    warp_idx: ir.Value,
    is_l0: ir.Value,
    cdim: int,
    has_bg: bool,
    n_isects: int,
    emit_bg_atomic: ir.Value | None = None,
) -> tuple[list[ir.Value], ir.Value | None, ir.Value | None]:
    """Compute per-pixel bg_dot, CTA-reduce g_bg atomics, and return (bg_dots, warp_max, block_max)."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_f32 = arith.constant(f32, 0.0)
    bg_dots = [c0_f32, c0_f32]
    bg_base_i32: ir.Value | None = None
    if has_bg:
        assert g_bg_ir is not None and s_wbg_ir is not None
        bg_base_i32 = img_id if cdim == 1 else arith.muli(img_id, arith.constant(i32, cdim))
        bg_base_idx = arith.index_cast(idx_ty, bg_base_i32)
        for c in range(cdim):
            bg_c = memref_d.load(
                bg_ir,
                [bg_base_idx if c == 0 else arith.addi(bg_base_idx, arith.constant(idx_ty, c))],
            )
            bg_dots[0] = arith.addf(bg_dots[0], arith.mulf(bg_c, pix_vrs[0][c]))
            bg_dots[1] = arith.addf(bg_dots[1], arith.mulf(bg_c, pix_vrs[1][c]))
            wbg = arith.addf(
                arith.mulf(pix_tfs[0], pix_vrs[0][c]),
                arith.mulf(pix_tfs[1], pix_vrs[1][c]),
            )
            for delta in (16, 8, 4, 2, 1):
                wbg = arith.addf(wbg, mgpu.utils.shfl_bfly(wbg, delta))
            if_l0_bg = scf.IfOp(is_l0)
            with ir.InsertionPoint(if_l0_bg.then_block):
                w_off = warp_idx if c == 0 else arith.addi(arith.constant(idx_ty, c * 4), warp_idx)
                memref_d.store(wbg, s_wbg_ir, [w_off])
                scf.yield_([])

    warp_max: ir.Value | None = None
    if n_isects > 0:
        my_max = arith.select(
            arith.cmpi(arith.CmpIPredicate.sgt, pix_lasts[0], pix_lasts[1]),
            pix_lasts[0],
            pix_lasts[1],
        )
        my_max = _ptx_redux_max_s32(my_max)
        if_l0_mx = scf.IfOp(is_l0)
        with ir.InsertionPoint(if_l0_mx.then_block):
            memref_d.store(my_max, s_wmax_ir, [warp_idx])
            scf.yield_([])
        warp_max = my_max

    if has_bg or n_isects > 0:
        gpu_d.barrier()

    if has_bg:
        assert g_bg_ir is not None and s_wbg_ir is not None and bg_base_i32 is not None
        bg_cond = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, cdim))
        if emit_bg_atomic is not None:
            bg_cond = arith.andi(bg_cond, emit_bg_atomic)
        if_bg_ch = scf.IfOp(bg_cond)
        with ir.InsertionPoint(if_bg_ch.then_block):
            ch_base = arith.muli(tid, arith.constant(idx_ty, 4))
            bg_sum = memref_d.load(s_wbg_ir, [ch_base])
            for w in range(1, 4):
                bg_sum = arith.addf(
                    bg_sum,
                    memref_d.load(s_wbg_ir, [arith.addi(ch_base, arith.constant(idx_ty, w))]),
                )
            if_nz_bg = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, bg_sum, c0_f32))
            with ir.InsertionPoint(if_nz_bg.then_block):
                _emit_atomic_add_elem(g_bg_ir, arith.addi(bg_base_i32, tid_i32), bg_sum, True)
                scf.yield_([])
            scf.yield_([])

    block_max_last: ir.Value | None = None
    if n_isects > 0:
        block_max_last = memref_d.load(s_wmax_ir, [arith.constant(idx_ty, 0)])
        for w in range(1, 4):
            wm = memref_d.load(s_wmax_ir, [arith.constant(idx_ty, w)])
            block_max_last = arith.select(
                arith.cmpi(arith.CmpIPredicate.sgt, block_max_last, wm), block_max_last, wm
            )

    return bg_dots, warp_max, block_max_last


def _mlir_splitk_store_planes(
    want_ckpt: ir.Value,
    tile_global: ir.Value,
    rel_next: ir.Value,
    planes: Sequence[ir.Value],
    ckpt_cnt_ir: ir.Value,
    ckpt_meta_ir: ir.Value,
    ckpt_buf_ir: ir.Value,
    s_ckpt_ir: ir.Value,
    tid_i32: ir.Value,
    warp: ir.Value,
    lane: ir.Value,
    split_max_ckpts: int,
    *,
    half_warp_4x4: bool = False,
    double_stride_tag: bool = False,
) -> None:
    """Append a row-major 16x16 checkpoint slice for a 256-thread (8x4-warp) forward CTA."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    c0_i32 = arith.constant(i32, 0)
    c1_i32 = arith.constant(i32, 1)
    n_ch = len(planes)
    if_ck = scf.IfOp(want_ckpt)
    with ir.InsertionPoint(if_ck.then_block):
        is_t0 = arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32)
        if_t0 = scf.IfOp(is_t0)
        with ir.InsertionPoint(if_t0.then_block):
            ci_0 = _ptx_atom_global_add_u32(ckpt_cnt_ir, arith.constant(i64, 0), c1_i32)
            memref_d.store(ci_0, s_ckpt_ir, [arith.constant(idx_ty, 0)])
            scf.yield_([])
        gpu_d.barrier()
        ci = memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 0)])
        in_cap = arith.cmpi(arith.CmpIPredicate.ult, ci, arith.constant(i32, split_max_ckpts))
        if_cap = scf.IfOp(in_cap)
        with ir.InsertionPoint(if_cap.then_block):
            ci64 = arith.extui(i64, ci)
            if_m0 = scf.IfOp(is_t0)
            with ir.InsertionPoint(if_m0.then_block):
                se_meta = (
                    arith.ori(rel_next, arith.constant(i32, -2147483648))
                    if double_stride_tag
                    else rel_next
                )
                _ptx_st_global_v2_i32(
                    tile_global,
                    se_meta,
                    ckpt_meta_ir,
                    arith.shli(ci64, arith.constant(i64, 1)),
                )
                memref_d.store(rel_next, s_ckpt_ir, [arith.constant(idx_ty, 1)])
                scf.yield_([])
            if half_warp_4x4:
                lx_w = arith.ori(
                    arith.shli(arith.shrui(lane, arith.constant(i32, 4)), arith.constant(i32, 2)),
                    arith.andi(lane, arith.constant(i32, 3)),
                )
                ly_w = arith.andi(arith.shrui(lane, arith.constant(i32, 2)), arith.constant(i32, 3))
            else:
                lx_w = arith.andi(lane, arith.constant(i32, 7))
                ly_w = arith.shrui(lane, arith.constant(i32, 3))
            lx_tile = arith.ori(
                arith.shli(arith.andi(warp, c1_i32), arith.constant(i32, 3)),
                lx_w,
            )
            ly_tile = arith.ori(
                arith.shli(arith.shrui(warp, c1_i32), arith.constant(i32, 2)),
                ly_w,
            )
            lpix64 = arith.extui(
                i64, arith.ori(arith.shli(ly_tile, arith.constant(i32, 4)), lx_tile)
            )
            ci_base64 = arith.muli(ci64, arith.constant(i64, n_ch))
            c8_i64 = arith.constant(i64, 8)
            for ch, val in enumerate(planes):
                slot64 = ci_base64 if ch == 0 else arith.addi(ci_base64, arith.constant(i64, ch))
                off64 = arith.addi(arith.shli(slot64, c8_i64), lpix64)
                memref_d.store(val, ckpt_buf_ir, [arith.index_cast(idx_ty, off64)])
            scf.yield_([])
        scf.yield_([])


def _mlir_splitk_dispatch_bwd(
    raw_bid_i32: ir.Value,
    to_ir: ir.Value | None,
    splat_tg: ir.Value,
    ckpt_cnt_ro_ir: ir.Value,
    ckpt_meta_ro_ir: ir.Value,
    tile_lseg_ro_ir: ir.Value,
    split_max_ckpts: int,
    split_stride: int,
    n_isects: int,
    total_tiles: int,
    *,
    allow_double_stride: bool = False,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value, ir.Value]:
    """Dispatch variable-length LPT tile tails ahead of fixed-length interior checkpoint segments.

    When forward checkpoints saturate ``split_max_ckpts``, any un-split heavy tile tail runs
    first in descending LPT order while uniform ``split_stride`` interior chunks backfill behind
    it, minimizing end-of-grid straggler makespan.
    """
    idx_ty = ir.IndexType.get()
    i1 = ir.IntegerType.get_signless(1)
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    c1_i1 = arith.constant(i1, 1)
    c0_i32 = arith.constant(i32, 0)
    cm1_i32 = arith.constant(i32, -1)
    c_ntiles = arith.constant(i32, total_tiles)
    c_max_ck = arith.constant(i32, split_max_ckpts)
    del splat_tg
    is_tail = arith.cmpi(arith.CmpIPredicate.slt, raw_bid_i32, c_ntiles)
    if_tail = scf.IfOp(is_tail, [i1, i32, i32, i32, i32], has_else=True)
    with ir.InsertionPoint(if_tail.then_block):
        tg_f = (
            memref_d.load(to_ir, [arith.index_cast(idx_ty, raw_bid_i32)])
            if to_ir is not None
            else raw_bid_i32
        )
        ss_f = memref_d.load(tile_lseg_ro_ir, [arith.index_cast(idx_ty, tg_f)])
        scf.yield_([c1_i1, tg_f, ss_f, arith.constant(i32, n_isects), cm1_i32])
    with ir.InsertionPoint(if_tail.else_block):
        ck_id = arith.subi(raw_bid_i32, c_ntiles)
        ck_tot = arith.minui(memref_d.load(ckpt_cnt_ro_ir, [arith.constant(idx_ty, 0)]), c_max_ck)
        ck_ok = arith.cmpi(arith.CmpIPredicate.ult, ck_id, ck_tot)
        if allow_double_stride:
            # Schedule trailing checkpoints appended by combine_fwd_split (2x stride) first so
            # heavy 2x segments never land in the tail wave of backward.
            r_head = arith.minui(ck_tot, arith.constant(i32, 512))
            in_head = arith.cmpi(arith.CmpIPredicate.ult, ck_id, r_head)
            eff_ck = arith.select(
                in_head,
                arith.subi(arith.subi(ck_tot, arith.constant(i32, 1)), ck_id),
                arith.subi(ck_id, r_head),
            )
        else:
            eff_ck = ck_id
        if_cok = scf.IfOp(ck_ok, [i32, i32], has_else=True)
        with ir.InsertionPoint(if_cok.then_block):
            ci2_i64 = arith.shli(arith.extui(i64, eff_ck), arith.constant(i64, 1))
            tg_c, se_c = _ptx_ld_global_v2_i32(ckpt_meta_ro_ir, ci2_i64)
            scf.yield_([tg_c, se_c])
        with ir.InsertionPoint(if_cok.else_block):
            scf.yield_([c0_i32, c0_i32])
        tg_ci, se_raw = if_cok.results[0], if_cok.results[1]
        if allow_double_stride:
            is_2x = arith.cmpi(arith.CmpIPredicate.slt, se_raw, c0_i32)
            se_ci = arith.andi(se_raw, arith.constant(i32, 0x7FFFFFFF))
            stride_ci = arith.select(
                is_2x,
                arith.constant(i32, 2 * split_stride),
                arith.constant(i32, split_stride),
            )
            ss_ci = arith.subi(se_ci, stride_ci)
        else:
            se_ci = se_raw
            ss_ci = arith.subi(se_ci, arith.constant(i32, split_stride))
        scf.yield_([ck_ok, tg_ci, ss_ci, se_ci, eff_ck])
    r = list(if_tail.results)
    return r[0], r[1], r[2], r[3], r[4]


def _mlir_splitk_load_planes(
    ckpt_buf_ir: ir.Value,
    ckpt_slot: ir.Value,
    lpix_i32: ir.Value,
    n_ch: int,
    ch_indices: Sequence[int],
) -> list[ir.Value]:
    """Load selected row-major checkpoint channel planes at ``lpix_i32`` in ``ckpt_slot``."""
    idx_ty = ir.IndexType.get()
    i64 = ir.IntegerType.get_signless(64)
    ci_base64 = arith.muli(arith.extui(i64, ckpt_slot), arith.constant(i64, n_ch))
    lpix64 = arith.extui(i64, lpix_i32)
    c8_i64 = arith.constant(i64, 8)
    out: list[ir.Value] = []
    for ch in ch_indices:
        slot64 = ci_base64 if ch == 0 else arith.addi(ci_base64, arith.constant(i64, ch))
        off64 = arith.addi(arith.shli(slot64, c8_i64), lpix64)
        out.append(memref_d.load(ckpt_buf_ir, [arith.index_cast(idx_ty, off64)]))
    return out


def _mlir_butterfly_warp_sums(vals: Sequence[ir.Value], lane_i32: ir.Value) -> tuple[ir.Value, int]:
    """Butterfly-packed warp sum of ``<= 16`` floats; returns ``(lane_val, shift_out)``."""
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    n = len(vals)
    assert 1 <= n <= 16
    p2 = 1 << (n - 1).bit_length()
    steps = p2.bit_length() - 1  # 0..4
    shift_out = 5 - steps
    c0_i32 = arith.constant(i32, 0)
    c1_bit = arith.constant(i32, 1)
    c0_f32 = arith.constant(f32, 0.0)
    level: list[ir.Value] = list(vals) + [c0_f32] * (p2 - n)
    for step in range(5):
        bit = 4 - step
        delta = 1 << bit
        if step < steps:
            half = len(level) // 2
            shifted = lane_i32 if bit == 0 else arith.shrui(lane_i32, arith.constant(i32, bit))
            upper = arith.cmpi(arith.CmpIPredicate.ne, arith.andi(shifted, c1_bit), c0_i32)
            merged: list[ir.Value] = []
            for j in range(half):
                a_v = level[j]
                b_v = level[j + half]
                keep = arith.select(upper, b_v, a_v)
                send = arith.select(upper, a_v, b_v)
                recv = mgpu.utils.shfl_bfly(send, delta)
                merged.append(arith.addf(keep, recv))
            level = merged
        else:
            recv = mgpu.utils.shfl_bfly(level[0], delta)
            level = [arith.addf(level[0], recv)]
    return level[0], shift_out


def _mlir_warp_reduce_store_packed(
    any_p: ir.Value,
    grads: Sequence[ir.Value | Callable[[], ir.Value]],
    s_grad_ir: ir.Value,
    s_whit_ir: ir.Value,
    warp_idx: ir.Value,
    lane_i32: ir.Value,
    k_idx: ir.Value,
    is_l0: ir.Value,
    chunk_sz: int,
    c1_i32: ir.Value,
    grad_stride: int,
    *,
    whit_base: ir.Value | None = None,
    s_grad_u32: ir.Value | None = None,
    s_whit_u32: ir.Value | None = None,
    group_sz: int = 16,
) -> None:
    """Split butterfly-packed warp sum of ``n_fields <= 32`` values with 32-bit SMEM store.

    ``grads`` entries may be ``ir.Value`` or zero-arg callables evaluated lazily inside each
    reduction group so rank-1 / factored gradients never coexist in registers simultaneously.
    """
    i32 = ir.IntegerType.get_signless(32)
    n_fields = len(grads)
    assert 1 <= n_fields <= 32
    assert 1 <= group_sz <= 16

    warp_any = _ptx_vote_any(any_p)
    if_wh = scf.IfOp(warp_any)
    with ir.InsertionPoint(if_wh.then_block):
        c0_i32 = arith.constant(i32, 0)
        sg_base = s_grad_u32 if s_grad_u32 is not None else _smem_base_u32(s_grad_ir)
        sw_base = s_whit_u32 if s_whit_u32 is not None else _smem_base_u32(s_whit_ir)
        warp_i32 = (
            warp_idx
            if isinstance(warp_idx.type, ir.IntegerType)
            else arith.index_cast(i32, warp_idx)
        )
        k_i32 = k_idx if isinstance(k_idx.type, ir.IntegerType) else arith.index_cast(i32, k_idx)
        wk_i32 = arith.addi(arith.muli(warp_i32, arith.constant(i32, chunk_sz)), k_i32)
        row_u32 = _smem_addr_u32(sg_base, arith.muli(wk_i32, arith.constant(i32, grad_stride)), 2)

        for g_off in range(0, n_fields, group_sz):
            sub_raw = grads[g_off : min(g_off + group_sz, n_fields)]
            sub = [v() if callable(v) else v for v in sub_raw]
            sub_n = len(sub)
            final_val, shift_out = _mlir_butterfly_warp_sums(sub, lane_i32)
            f_local = arith.shrui(lane_i32, arith.constant(i32, shift_out))
            low_mask = arith.constant(i32, (1 << shift_out) - 1)
            do_st = arith.andi(
                arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane_i32, low_mask), c0_i32),
                arith.cmpi(arith.CmpIPredicate.slt, f_local, arith.constant(i32, sub_n)),
            )
            if_st = scf.IfOp(do_st)
            with ir.InsertionPoint(if_st.then_block):
                dst_u32 = _smem_addr_u32(row_u32, f_local, 2)
                _ptx_st_shared_f32(final_val, dst_u32, byte_off=g_off * 4)
                scf.yield_([])

        if_wh0 = scf.IfOp(is_l0)
        with ir.InsertionPoint(if_wh0.then_block):
            if whit_base is not None:
                wb_i32 = (
                    whit_base
                    if isinstance(whit_base.type, ir.IntegerType)
                    else arith.index_cast(i32, whit_base)
                )
                wh_i32 = arith.addi(wb_i32, wk_i32)
            else:
                wh_i32 = wk_i32
            _ptx_st_shared_i32(c1_i32, _smem_addr_u32(sw_base, wh_i32, 2))
            scf.yield_([])
        scf.yield_([])


def _mlir_flush_chunk_grads_packed(
    s_idx_ir: ir.Value,
    s_grad_ir: ir.Value,
    s_whit_ir: ir.Value,
    flush_targets: Sequence[tuple[bool, ir.Value, int, int]],
    warp: ir.Value,
    lane_idx: ir.Value,
    chunk_sz: int,
    grad_stride: int,
    *,
    idx_slot_base: ir.Value | None = None,
    whit_base: ir.Value | None = None,
    need_idx2: bool = False,
    idx2_stride: int | None = None,
    trailing_barrier: bool = True,
    s_idx_u32: ir.Value | None = None,
    s_grad_u32: ir.Value | None = None,
    s_whit_u32: ir.Value | None = None,
    det_rows: tuple[ir.Value, ir.Value, Callable[[], ir.Value]] | None = None,
    gid_slot: int | None = None,
    s_aos_u32: ir.Value | None = None,
    aos_stride: int = 0,
    mask_sh_grad_ref: ir.Value | None = None,
) -> None:
    """Barrier, merge warp SMEM gradients from packed ``[4, chunk_sz, grad_stride]``, flush atomics.

    With ``det_rows = (rows, flags, row_fn)`` nothing is added atomically: field ``f`` of the
    lane's Gaussian is stored at ``rows[row * len(flush_targets) + f]``, where ``row = row_fn()``
    (evaluated only for valid slots), and warp 0 sets ``flags[row]``. The deterministic rasterizer
    backward then sums the rows in a fixed order.
    """
    gpu_d.barrier()
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c0_f32 = arith.constant(f32, 0.0)
    n_fields = len(flush_targets)

    si_base = s_idx_u32 if s_idx_u32 is not None else _smem_base_u32(s_idx_ir)
    sg_base = s_grad_u32 if s_grad_u32 is not None else _smem_base_u32(s_grad_ir)
    sw_base = s_whit_u32 if s_whit_u32 is not None else _smem_base_u32(s_whit_ir)

    lane_i32 = (
        lane_idx if isinstance(lane_idx.type, ir.IntegerType) else arith.index_cast(i32, lane_idx)
    )
    if idx_slot_base is None:
        idx_slot = lane_i32
    else:
        ib_i32 = (
            idx_slot_base
            if isinstance(idx_slot_base.type, ir.IntegerType)
            else arith.index_cast(i32, idx_slot_base)
        )
        idx_slot = arith.addi(ib_i32, lane_i32)

    si_addr = _smem_addr_u32(si_base, idx_slot, 2)
    g_flush = _ptx_ld_shared_i32(si_addr)
    if_gfl = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_flush, c0_i32))
    with ir.InsertionPoint(if_gfl.then_block):
        idx2_off = chunk_sz if idx2_stride is None else idx2_stride
        g_idx2 = _ptx_ld_shared_i32(si_addr, byte_off=idx2_off * 4) if need_idx2 else g_flush
        if whit_base is None:
            wh_lane = lane_i32
        else:
            wb_i32 = (
                whit_base
                if isinstance(whit_base.type, ir.IntegerType)
                else arith.index_cast(i32, whit_base)
            )
            wh_lane = arith.addi(wb_i32, lane_i32)
        sw_addr = _smem_addr_u32(sw_base, wh_lane, 2)
        hs = [_ptx_ld_shared_i32(sw_addr, byte_off=w * chunk_sz * 4) for w in range(4)]
        any_h = arith.ori(arith.ori(hs[0], hs[1]), arith.ori(hs[2], hs[3]))
        if_any_h = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, any_h, c0_i32))
        with ir.InsertionPoint(if_any_h.then_block):
            idx_ty = ir.IndexType.get()
            sb_fl: ir.Value | None = None
            if s_aos_u32 is not None and (gid_slot is not None or mask_sh_grad_ref is not None):
                sb_fl = _smem_addr_u32(
                    s_aos_u32, arith.muli(idx_slot, arith.constant(i32, aos_stride))
                )
                if gid_slot is not None and det_rows is None:
                    g_flush = _ptx_ld_shared_i32(sb_fl, gid_slot * 4)
            row_i32 = row_base = None
            if det_rows is not None:
                row_i32 = det_rows[2]()
                row_base = arith.muli(row_i32, arith.constant(i32, n_fields))
            h_bools = [arith.cmpi(arith.CmpIPredicate.ne, h_w, c0_i32) for h_w in hs]
            sg_lane_addr = _smem_addr_u32(
                sg_base, arith.muli(lane_i32, arith.constant(i32, grad_stride)), 2
            )
            w_byte_stride = chunk_sz * grad_stride * 4
            for grp in range(4):
                fields_grp = list(range(grp, n_fields, 4))
                if not fields_grp:
                    continue
                if_grp = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, grp))
                )
                with ir.InsertionPoint(if_grp.then_block):
                    for f_idx in fields_grp:
                        use_idx2, t_ref, stride, offset = flush_targets[f_idx]
                        acc = c0_f32
                        for w in range(4):
                            if_hw = scf.IfOp(h_bools[w], [f32], has_else=True)
                            with ir.InsertionPoint(if_hw.then_block):
                                v_w = _ptx_ld_shared_f32(
                                    sg_lane_addr, byte_off=w * w_byte_stride + f_idx * 4
                                )
                                scf.yield_([arith.addf(acc, v_w)])
                            with ir.InsertionPoint(if_hw.else_block):
                                scf.yield_([acc])
                            acc = if_hw.results[0]
                        if det_rows is not None:
                            assert row_base is not None
                            slot = arith.addi(row_base, arith.constant(i32, f_idx))
                            memref_d.store(acc, det_rows[0], [arith.index_cast(idx_ty, slot)])
                            continue
                        nz = arith.cmpf(arith.CmpFPredicate.ONE, acc, c0_f32)
                        if mask_sh_grad_ref is not None and t_ref is mask_sh_grad_ref:
                            assert sb_fl is not None
                            rgb = _ptx_ld_shared_f32(sb_fl, (6 + offset) * 4)
                            nz = arith.andi(nz, arith.cmpf(arith.CmpFPredicate.OGT, rgb, c0_f32))
                        if_nz = scf.IfOp(nz)
                        with ir.InsertionPoint(if_nz.then_block):
                            g_base = g_idx2 if use_idx2 else g_flush
                            base_i32 = (
                                g_base
                                if stride == 1
                                else arith.muli(g_base, arith.constant(i32, stride))
                            )
                            out_i32 = (
                                base_i32
                                if offset == 0
                                else arith.addi(base_i32, arith.constant(i32, offset))
                            )
                            _emit_atomic_add_elem(t_ref, out_i32, acc, True)
                            scf.yield_([])
                    if det_rows is not None and grp == 0:
                        assert row_i32 is not None
                        memref_d.store(
                            arith.constant(f32, 1.0),
                            det_rows[1],
                            [arith.index_cast(idx_ty, row_i32)],
                        )
                    scf.yield_([])
            scf.yield_([])
        scf.yield_([])
    if trailing_barrier:
        gpu_d.barrier()
