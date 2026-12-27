# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU visibility compaction, histogram-gather, and tail-fill kernels."""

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
    memref as memref_d,
    scf,
)

from ._isect_accutile import _mlir_decode_inline_count
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO
from ._pair_sort_scan import (
    _mlir_exclusive_scan_256,
    _scan_block_sums_pallas,
    _warp_sum_i32,
)
from ._ptx import (
    _ptx_ld_global_v4_i32,
    _ptx_ld_shared_i32,
    _ptx_popc,
    _ptx_st_global_v4_i32,
    _ptx_st_shared_i32,
    _smem_addr_u32,
    _smem_base_u32,
)

#: Bits of the keys of depths with a known minimum: five of the exponent and the mantissa.
DEPTH_KEY_BITS = 28


def _count_bits_pallas(words: Array, group: int, n_groups: int) -> Array:
    """Number of bits set in each ``group`` words, a multiple of 32, and room for one more number."""
    n_words, per_thread = int(words.size), group // 32

    def kernel(words_ref, sums_ref):
        @plgpu.inline_mgpu(arg_types=(_REF_RO, _REF_WO), return_type=())
        def body(ctx, words_r, sums_r):
            del ctx
            index, i32 = ir.IndexType.get(), ir.IntegerType.get_signless(32)

            def ci(v: int) -> ir.Value:
                return arith.constant(i32, v)

            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            lane, warp = arith.andi(tid, ci(31)), arith.shrui(tid, ci(5))
            block = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            at = arith.addi(arith.muli(block, ci(8)), warp)
            first = arith.addi(arith.muli(at, ci(group)), arith.muli(lane, ci(per_thread)))
            total = ci(0)
            for k in range(per_thread):
                i = arith.addi(first, ci(k))
                if_in = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, i, ci(n_words)), [i32], has_else=True
                )
                with ir.InsertionPoint(if_in.then_block):
                    scf.yield_([memref_d.load(words_r, [arith.index_cast(index, i)])])
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([ci(0)])
                total = arith.addi(total, _ptx_popc(if_in.results[0]))
            total = _warp_sum_i32(total)
            is_first = arith.cmpi(arith.CmpIPredicate.eq, lane, ci(0))
            exists = arith.cmpi(arith.CmpIPredicate.slt, at, ci(n_groups))
            if_first = scf.IfOp(arith.andi(is_first, exists))
            with ir.InsertionPoint(if_first.then_block):
                memref_d.store(total, sums_r, [arith.index_cast(index, at)])
                scf.yield_([])

        body(words_ref, sums_ref)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_groups + 1,), jnp.int32),
        grid=(cdiv(n_groups, 8),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(words)


def _compact_vis_depth_pallas(
    counts: Array,
    dep_1d: Array,
    n_entries: int,
    *,
    emit_compact_meta: bool = False,
    inline_meta: bool = False,
    words: Array | None = None,
    min_depth: float | None = None,
) -> tuple[Array, ...]:
    """Deterministically compact visible entries (``counts != 0``) via 2048/CTA v4 & single-CTA scan.

    ``words`` tells instead which entries are visible, one bit each. The counts of the others do not
    have to be defined then.

    The keys have the order of the depths. With ``min_depth``, the smallest possible depth, they are
    below ``2**DEPTH_KEY_BITS``. Only depths above ``2**31 * min_depth`` can then have equal keys.
    """
    vis_pred = arith.CmpIPredicate.ne if inline_meta else arith.CmpIPredicate.sgt
    block = 256
    items = 8
    chunk = block * items  # 2048 entries per CTA
    n_blocks = cdiv(n_entries, chunk)

    def count_kernel(cnt_ref, blk_vis_ref, s_scan_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_WO,
                _REF_RW,
            ),
            return_type=(),
        )
        def _run_c(ctx, cntr, bvr, sscan):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c_nent = arith.constant(i32, n_entries)
            first = arith.muli(bid_i32, arith.constant(i32, chunk))
            base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
            is_full = arith.cmpi(
                arith.CmpIPredicate.sle, arith.addi(first, arith.constant(i32, chunk)), c_nent
            )
            if_full = scf.IfOp(is_full, [i32], has_else=True)
            with ir.InsertionPoint(if_full.then_block):
                b64 = arith.extsi(i64, base)
                c0, c1, c2, c3 = _ptx_ld_global_v4_i32(cntr, b64)
                c4, c5, c6, c7 = _ptx_ld_global_v4_i32(
                    cntr, arith.addi(b64, arith.constant(i64, 4))
                )
                acc = c0_i32
                for cv in (c0, c1, c2, c3, c4, c5, c6, c7):
                    acc = arith.addi(
                        acc,
                        arith.select(arith.cmpi(vis_pred, cv, c0_i32), c1_i32, c0_i32),
                    )
                scf.yield_([acc])
            with ir.InsertionPoint(if_full.else_block):
                acc = c0_i32
                for s in range(items):
                    idx_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                    if_in = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.slt, idx_v, c_nent), [i32], has_else=True
                    )
                    with ir.InsertionPoint(if_in.then_block):
                        c_v = memref_d.load(cntr, [arith.index_cast(idx_ty, idx_v)])
                        scf.yield_(
                            [arith.select(arith.cmpi(vis_pred, c_v, c0_i32), c1_i32, c0_i32)]
                        )
                    with ir.InsertionPoint(if_in.else_block):
                        scf.yield_([c0_i32])
                    acc = arith.addi(acc, if_in.results[0])
                scf.yield_([acc])
            _, tot = _mlir_exclusive_scan_256(
                if_full.results[0], sscan, lane_i32, warp_i32, trailing_barrier=False
            )
            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                memref_d.store(tot, bvr, [bid])
                scf.yield_([])

        _run_c(cnt_ref, blk_vis_ref, s_scan_ref)

    if words is not None:
        blk_vis = _count_bits_pallas(words, chunk // 32, n_blocks)
    else:
        blk_vis = mgpu_call(
            count_kernel,
            out_shape=jax.ShapeDtypeStruct((n_blocks + 1,), jnp.int32),
            grid=(n_blocks,),
            scratch_types=(plgpu.SMEM((8,), jnp.int32),),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )(counts)
    blk_vis_offs, vis_count, _ = _scan_block_sums_pallas(
        blk_vis, jnp.array([n_entries], dtype=jnp.int32), n_entries, chunk
    )

    def scatter_kernel(word_ref, cnt_ref, dep_ref, bvo_ref, keys_out, ids_out, *rest):
        if emit_compact_meta:
            vcnts_out, s_scan_ref, s_k_ref, s_id_ref, s_cnt_ref = rest
        else:
            s_scan_ref, s_k_ref, s_id_ref = rest
            vcnts_out = s_cnt_ref = None

        n_out = 3 if emit_compact_meta else 2
        n_sm = 4 if emit_compact_meta else 3

        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 4,
                *(_REF_WO,) * n_out,
                *(_REF_RW,) * n_sm,
            ),
            return_type=(),
        )
        def _run_s(ctx, wordr, cntr, depr, bvor, kout, iout, *s_rest):
            del ctx
            if emit_compact_meta:
                vcout, sscan, sk, sid, scnt = s_rest
            else:
                vcout = scnt = None
                sscan, sk, sid = s_rest
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c31_i32 = arith.constant(i32, 31)
            c0_f32 = arith.constant(f32, 0.0)
            c_sign = arith.constant(i32, -2147483648)
            c_nent = arith.constant(i32, n_entries)

            b_start = memref_d.load(bvor, [bid])
            b_end = memref_d.load(bvor, [arith.addi(bid, arith.constant(idx_ty, 1))])
            b_tot = arith.subi(b_end, b_start)
            if_any = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, b_tot, c0_i32))
            with ir.InsertionPoint(if_any.then_block):
                first = arith.muli(bid_i32, arith.constant(i32, chunk))
                base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
                is_full = arith.cmpi(
                    arith.CmpIPredicate.sle, arith.addi(first, arith.constant(i32, chunk)), c_nent
                )
                ld_tys = [i32] * (1 + items) if emit_compact_meta else [i32]
                if_full = scf.IfOp(is_full, ld_tys, has_else=True)
                with ir.InsertionPoint(if_full.then_block):
                    b64 = arith.extsi(i64, base)
                    c0, c1, c2, c3 = _ptx_ld_global_v4_i32(cntr, b64)
                    c4, c5, c6, c7 = _ptx_ld_global_v4_i32(
                        cntr, arith.addi(b64, arith.constant(i64, 4))
                    )
                    c_all = [c0, c1, c2, c3, c4, c5, c6, c7]
                    mask_v = c0_i32
                    for s, cv in enumerate(c_all):
                        bit_v = arith.select(
                            arith.cmpi(vis_pred, cv, c0_i32),
                            arith.constant(i32, 1 << s),
                            c0_i32,
                        )
                        mask_v = arith.ori(mask_v, bit_v)
                    scf.yield_([mask_v, *c_all] if emit_compact_meta else [mask_v])
                with ir.InsertionPoint(if_full.else_block):
                    mask_v = c0_i32
                    c_all_t: list[ir.Value] = []
                    for s in range(items):
                        idx_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                        if_in = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, idx_v, c_nent), [i32], has_else=True
                        )
                        with ir.InsertionPoint(if_in.then_block):
                            scf.yield_([memref_d.load(cntr, [arith.index_cast(idx_ty, idx_v)])])
                        with ir.InsertionPoint(if_in.else_block):
                            scf.yield_([c0_i32])
                        cv_t = if_in.results[0]
                        c_all_t.append(cv_t)
                        bit_v = arith.select(
                            arith.cmpi(vis_pred, cv_t, c0_i32),
                            arith.constant(i32, 1 << s),
                            c0_i32,
                        )
                        mask_v = arith.ori(mask_v, bit_v)
                    scf.yield_([mask_v, *c_all_t] if emit_compact_meta else [mask_v])
                vis_mask = if_full.results[0]
                c_reg = list(if_full.results[1:]) if emit_compact_meta else []
                if words is not None:
                    if_word = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.slt, base, c_nent), [i32], has_else=True
                    )
                    with ir.InsertionPoint(if_word.then_block):
                        word = arith.shrui(base, arith.constant(i32, 5))
                        word = memref_d.load(wordr, [arith.index_cast(idx_ty, word)])
                        word = arith.shrui(word, arith.andi(base, c31_i32))
                        scf.yield_([arith.andi(word, arith.constant(i32, (1 << items) - 1))])
                    with ir.InsertionPoint(if_word.else_block):
                        scf.yield_([c0_i32])
                    vis_mask = if_word.results[0]
                acc = _ptx_popc(vis_mask)

                # All loads start before the first one is needed.
                rows = []
                for s in range(items):
                    has_s = arith.cmpi(
                        arith.CmpIPredicate.ne,
                        arith.andi(vis_mask, arith.constant(i32, 1 << s)),
                        c0_i32,
                    )
                    idx_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                    if_v = scf.IfOp(has_s, [f32], has_else=True)
                    with ir.InsertionPoint(if_v.then_block):
                        scf.yield_([memref_d.load(depr, [arith.index_cast(idx_ty, idx_v)])])
                    with ir.InsertionPoint(if_v.else_block):
                        scf.yield_([c0_f32])
                    rows.append((has_s, idx_v, if_v.results[0]))

                pref, _ = _mlir_exclusive_scan_256(
                    acc, sscan, lane_i32, warp_i32, trailing_barrier=False
                )
                sk_base = _smem_base_u32(sk)
                sid_base = _smem_base_u32(sid)
                scnt_base = _smem_base_u32(scnt) if emit_compact_meta else None
                loc = pref
                for s, (has_s, idx_v, depth) in enumerate(rows):
                    if_v = scf.IfOp(has_s, [i32], has_else=True)
                    with ir.InsertionPoint(if_v.then_block):
                        d_i = arith.bitcast(i32, arith.addf(depth, c0_f32))
                        if min_depth is None:
                            mask = arith.ori(arith.shrsi(d_i, c31_i32), c_sign)
                            key_i = arith.xori(d_i, mask)
                        else:
                            # Start at the power of two below ``min_depth``.
                            first_key = (math.frexp(min_depth)[1] + 126) << 23
                            key_i = arith.subi(d_i, arith.constant(i32, first_key))
                            key_i = arith.minui(
                                key_i, arith.constant(i32, (1 << DEPTH_KEY_BITS) - 1)
                            )
                        _ptx_st_shared_i32(key_i, _smem_addr_u32(sk_base, loc, 2))
                        _ptx_st_shared_i32(idx_v, _smem_addr_u32(sid_base, loc, 2))
                        if emit_compact_meta:
                            assert scnt_base is not None
                            _ptx_st_shared_i32(c_reg[s], _smem_addr_u32(scnt_base, loc, 2))
                        scf.yield_([arith.addi(loc, c1_i32)])
                    with ir.InsertionPoint(if_v.else_block):
                        scf.yield_([loc])
                    loc = if_v.results[0]
                gpu_d.barrier()
                # Coalesced CTA flush from SMEM to GMEM (full 128B sectors).
                sk_t = _smem_addr_u32(sk_base, tid_i32, 2)
                sid_t = _smem_addr_u32(sid_base, tid_i32, 2)
                scnt_t = _smem_addr_u32(scnt_base, tid_i32, 2) if emit_compact_meta else None
                for w in range(items):
                    p_loc = (
                        tid_i32 if w == 0 else arith.addi(tid_i32, arith.constant(i32, w * block))
                    )
                    if_fl = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, p_loc, b_tot))
                    with ir.InsertionPoint(if_fl.then_block):
                        boff = w * block * 4
                        g_idx = arith.index_cast(idx_ty, arith.addi(b_start, p_loc))
                        memref_d.store(_ptx_ld_shared_i32(sk_t, byte_off=boff), kout, [g_idx])
                        memref_d.store(_ptx_ld_shared_i32(sid_t, byte_off=boff), iout, [g_idx])
                        if emit_compact_meta:
                            assert vcout is not None and scnt_t is not None
                            memref_d.store(
                                _ptx_ld_shared_i32(scnt_t, byte_off=boff), vcout, [g_idx]
                            )
                        scf.yield_([])
                scf.yield_([])

        if emit_compact_meta:
            assert vcnts_out is not None and s_cnt_ref is not None
            _run_s(
                word_ref,
                cnt_ref,
                dep_ref,
                bvo_ref,
                keys_out,
                ids_out,
                vcnts_out,
                s_scan_ref,
                s_k_ref,
                s_id_ref,
                s_cnt_ref,
            )
        else:
            _run_s(
                word_ref,
                cnt_ref,
                dep_ref,
                bvo_ref,
                keys_out,
                ids_out,
                s_scan_ref,
                s_k_ref,
                s_id_ref,
            )

    out_shapes = (
        jax.ShapeDtypeStruct((n_entries,), jnp.uint32),
        jax.ShapeDtypeStruct((n_entries,), jnp.int32),
    ) + ((jax.ShapeDtypeStruct((n_entries,), jnp.int32),) if emit_compact_meta else ())
    smem_types = (
        plgpu.SMEM((8,), jnp.int32),
        plgpu.SMEM((chunk,), jnp.int32),
        plgpu.SMEM((chunk,), jnp.int32),
    ) + ((plgpu.SMEM((chunk,), jnp.int32),) if emit_compact_meta else ())
    outs = mgpu_call(
        scatter_kernel,
        out_shape=out_shapes,
        grid=(n_blocks,),
        scratch_types=smem_types,
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(jnp.zeros((1,), jnp.int32) if words is None else words, counts, dep_1d, blk_vis_offs)
    return (*outs, vis_count)


def _gather_scan_counts_pallas(
    counts: Array,
    order: Array,
    vis_count: Array | None,
    n_entries: int,
    *,
    inline_meta: bool = False,
    capacity: int | None = None,
) -> tuple[Array, Array, Array, Array]:
    """Gather ``counts[order[0..lim]]`` and inclusive scan via 2048/CTA v4 & single-CTA block scan.

    Also returns the sum of all counts, and that sum or ``capacity``, whichever is smaller.
    """
    block = 256
    items = 8
    chunk = block * items  # 2048 entries per CTA
    n_blocks = cdiv(n_entries, chunk)
    has_vc = vis_count is not None
    vc_arr = (
        jnp.asarray(vis_count, dtype=jnp.int32).reshape(1)
        if has_vc
        else jnp.array([n_entries], dtype=jnp.int32)
    )

    def gather_sum_kernel(cnt_ref, ord_ref, vc_ref, cnt_ord_out, blk_sum_out, s_scan_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 3,
                _REF_WO,
                _REF_WO,
                _REF_RW,
            ),
            return_type=(),
        )
        def _run_gs(ctx, cntr, ordr, vcr, cor, bsr, sscan):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_idx = arith.constant(idx_ty, 0)
            c0_i32 = arith.constant(i32, 0)
            c_nent = arith.constant(i32, n_entries)
            vc = (
                arith.minsi(arith.maxsi(memref_d.load(vcr, [c0_idx]), c0_i32), c_nent)
                if has_vc
                else c_nent
            )
            first = arith.muli(bid_i32, arith.constant(i32, chunk))
            if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, vc), has_else=True)
            with ir.InsertionPoint(if_act.then_block):
                base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
                is_full = arith.cmpi(
                    arith.CmpIPredicate.sle, arith.addi(first, arith.constant(i32, chunk)), vc
                )
                if_full = scf.IfOp(is_full, [i32], has_else=True)
                with ir.InsertionPoint(if_full.then_block):
                    b64 = arith.extsi(i64, base)
                    o0, o1, o2, o3 = _ptx_ld_global_v4_i32(ordr, b64)
                    o4, o5, o6, o7 = _ptx_ld_global_v4_i32(
                        ordr, arith.addi(b64, arith.constant(i64, 4))
                    )
                    c0 = memref_d.load(cntr, [arith.index_cast(idx_ty, o0)])
                    c1 = memref_d.load(cntr, [arith.index_cast(idx_ty, o1)])
                    c2 = memref_d.load(cntr, [arith.index_cast(idx_ty, o2)])
                    c3 = memref_d.load(cntr, [arith.index_cast(idx_ty, o3)])
                    c4 = memref_d.load(cntr, [arith.index_cast(idx_ty, o4)])
                    c5 = memref_d.load(cntr, [arith.index_cast(idx_ty, o5)])
                    c6 = memref_d.load(cntr, [arith.index_cast(idx_ty, o6)])
                    c7 = memref_d.load(cntr, [arith.index_cast(idx_ty, o7)])
                    _ptx_st_global_v4_i32(c0, c1, c2, c3, cor, b64)
                    _ptx_st_global_v4_i32(
                        c4, c5, c6, c7, cor, arith.addi(b64, arith.constant(i64, 4))
                    )
                    if inline_meta:
                        d0, d1, d2, d3 = (_mlir_decode_inline_count(x) for x in (c0, c1, c2, c3))
                        d4, d5, d6, d7 = (_mlir_decode_inline_count(x) for x in (c4, c5, c6, c7))
                    else:
                        d0, d1, d2, d3, d4, d5, d6, d7 = c0, c1, c2, c3, c4, c5, c6, c7
                    s_lo = arith.addi(arith.addi(d0, d1), arith.addi(d2, d3))
                    s_hi = arith.addi(arith.addi(d4, d5), arith.addi(d6, d7))
                    scf.yield_([arith.addi(s_lo, s_hi)])
                with ir.InsertionPoint(if_full.else_block):
                    acc = c0_i32
                    for s in range(items):
                        j_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                        if_in = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, j_v, vc), [i32], has_else=True
                        )
                        with ir.InsertionPoint(if_in.then_block):
                            j_idx = arith.index_cast(idx_ty, j_v)
                            fid = memref_d.load(ordr, [j_idx])
                            c_v = memref_d.load(cntr, [arith.index_cast(idx_ty, fid)])
                            memref_d.store(c_v, cor, [j_idx])
                            scf.yield_([_mlir_decode_inline_count(c_v) if inline_meta else c_v])
                        with ir.InsertionPoint(if_in.else_block):
                            scf.yield_([c0_i32])
                        acc = arith.addi(acc, if_in.results[0])
                    scf.yield_([acc])
                _, tot = _mlir_exclusive_scan_256(
                    if_full.results[0], sscan, lane_i32, warp_i32, trailing_barrier=False
                )
                if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0.then_block):
                    memref_d.store(tot, bsr, [bid])
                    scf.yield_([])
                scf.yield_([])
            with ir.InsertionPoint(if_act.else_block):
                if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0.then_block):
                    memref_d.store(c0_i32, bsr, [bid])
                    scf.yield_([])
                scf.yield_([])

        _run_gs(cnt_ref, ord_ref, vc_ref, cnt_ord_out, blk_sum_out, s_scan_ref)

    counts_ord, blk_sum = mgpu_call(
        gather_sum_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_entries,), jnp.int32),
            jax.ShapeDtypeStruct((n_blocks + 1,), jnp.int32),
        ),
        grid=(n_blocks,),
        scratch_types=(plgpu.SMEM((8,), jnp.int32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(counts, order, vc_arr)
    blk_offs, pair_count, stored_count = _scan_block_sums_pallas(
        blk_sum, vc_arr, n_entries, chunk, capacity
    )

    def scan_active_kernel(cnt_ord_ref, blk_off_ref, vc_ref, end_off_out, s_scan_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 3,
                _REF_WO,
                _REF_RW,
            ),
            return_type=(),
        )
        def _run_sa(ctx, cor, bor, vcr, eor, sscan):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_idx = arith.constant(idx_ty, 0)
            c0_i32 = arith.constant(i32, 0)
            c_nent = arith.constant(i32, n_entries)
            vc = (
                arith.minsi(arith.maxsi(memref_d.load(vcr, [c0_idx]), c0_i32), c_nent)
                if has_vc
                else c_nent
            )
            first = arith.muli(bid_i32, arith.constant(i32, chunk))
            if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, vc))
            with ir.InsertionPoint(if_act.then_block):
                b_base = memref_d.load(bor, [bid])
                base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
                is_full = arith.cmpi(
                    arith.CmpIPredicate.sle, arith.addi(first, arith.constant(i32, chunk)), vc
                )
                if_full = scf.IfOp(is_full, has_else=True)
                with ir.InsertionPoint(if_full.then_block):
                    b64 = arith.extsi(i64, base)
                    v0, v1, v2, v3 = _ptx_ld_global_v4_i32(cor, b64)
                    v4, v5, v6, v7 = _ptx_ld_global_v4_i32(
                        cor, arith.addi(b64, arith.constant(i64, 4))
                    )
                    if inline_meta:
                        v0, v1, v2, v3 = (_mlir_decode_inline_count(x) for x in (v0, v1, v2, v3))
                        v4, v5, v6, v7 = (_mlir_decode_inline_count(x) for x in (v4, v5, v6, v7))
                    sum8 = arith.addi(
                        arith.addi(arith.addi(v0, v1), arith.addi(v2, v3)),
                        arith.addi(arith.addi(v4, v5), arith.addi(v6, v7)),
                    )
                    pref, _ = _mlir_exclusive_scan_256(
                        sum8, sscan, lane_i32, warp_i32, trailing_barrier=False
                    )
                    r0 = arith.addi(arith.addi(b_base, pref), v0)
                    r1 = arith.addi(r0, v1)
                    r2 = arith.addi(r1, v2)
                    r3 = arith.addi(r2, v3)
                    r4 = arith.addi(r3, v4)
                    r5 = arith.addi(r4, v5)
                    r6 = arith.addi(r5, v6)
                    r7 = arith.addi(r6, v7)
                    _ptx_st_global_v4_i32(r0, r1, r2, r3, eor, b64)
                    _ptx_st_global_v4_i32(
                        r4, r5, r6, r7, eor, arith.addi(b64, arith.constant(i64, 4))
                    )
                    scf.yield_([])
                with ir.InsertionPoint(if_full.else_block):
                    vals: list[ir.Value] = []
                    js: list[ir.Value] = []
                    acc = c0_i32
                    for s in range(items):
                        j_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                        js.append(j_v)
                        if_in = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, j_v, vc), [i32], has_else=True
                        )
                        with ir.InsertionPoint(if_in.then_block):
                            c_raw = memref_d.load(cor, [arith.index_cast(idx_ty, j_v)])
                            scf.yield_([_mlir_decode_inline_count(c_raw) if inline_meta else c_raw])
                        with ir.InsertionPoint(if_in.else_block):
                            scf.yield_([c0_i32])
                        cv = if_in.results[0]
                        vals.append(cv)
                        acc = arith.addi(acc, cv)
                    pref, _ = _mlir_exclusive_scan_256(
                        acc, sscan, lane_i32, warp_i32, trailing_barrier=False
                    )
                    run = arith.addi(b_base, pref)
                    for s in range(items):
                        run = arith.addi(run, vals[s])
                        j_v = js[s]
                        if_st = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, j_v, vc))
                        with ir.InsertionPoint(if_st.then_block):
                            memref_d.store(run, eor, [arith.index_cast(idx_ty, j_v)])
                            scf.yield_([])
                    scf.yield_([])
                scf.yield_([])

        _run_sa(cnt_ord_ref, blk_off_ref, vc_ref, end_off_out, s_scan_ref)

    end_offsets_ord = mgpu_call(
        scan_active_kernel,
        out_shape=jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        grid=(n_blocks,),
        scratch_types=(plgpu.SMEM((8,), jnp.int32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(counts_ord, blk_offs, vc_arr)
    return counts_ord, end_offsets_ord, pair_count, stored_count


def _fill_tail_pallas(
    tile_keys: Array, flatten_ids: Array, pair_count: Array, max_pairs: int
) -> tuple[Array, Array]:
    block = 256
    unroll = 4
    step = block * unroll

    def kernel(keys_in_ref, fids_in_ref, pc_ref, keys_out_ref, fids_out_ref):
        del keys_in_ref, fids_in_ref

        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_WO,
                _REF_WO,
            ),
            return_type=(),
        )
        def _run_tail(ctx, pcr, okr, ofr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            c0_idx = arith.constant(idx_ty, 0)
            c0_i32 = arith.constant(i32, 0)
            c_maxp = arith.constant(i32, max_pairs)
            cm1 = arith.constant(i32, -1)
            cnt = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_maxp)
            base = arith.addi(
                cnt, arith.addi(arith.muli(bid_i32, arith.constant(i32, step)), tid_i32)
            )
            if_any = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, base, c_maxp))
            with ir.InsertionPoint(if_any.then_block):
                for u in range(unroll):
                    off = base if u == 0 else arith.addi(base, arith.constant(i32, u * block))
                    if_o = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, off, c_maxp))
                    with ir.InsertionPoint(if_o.then_block):
                        o_idx = arith.index_cast(idx_ty, off)
                        memref_d.store(cm1, okr, [o_idx])
                        memref_d.store(cm1, ofr, [o_idx])
                        scf.yield_([])
                scf.yield_([])

        _run_tail(pc_ref, keys_out_ref, fids_out_ref)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((max_pairs,), jnp.uint32),
            jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
        ),
        grid=(cdiv(max_pairs, step),),
        input_output_aliases={0: 0, 1: 1},
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(tile_keys, flatten_ids, jnp.asarray(pair_count, jnp.int32).reshape(1))
