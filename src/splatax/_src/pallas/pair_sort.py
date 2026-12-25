# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU radix sort and scan kernels (mirrors kernels/pair_sort.py)."""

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

from ..vma import vary_like
from ._mgpu import _is_blackwell, mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO
from ._pair_sort_onesweep import (
    _radix_sort_pairs_onesweep_pallas as _radix_sort_pairs_onesweep_pallas,
)
from ._pair_sort_scan import (
    _digit_plan as _digit_plan,
    _mlir_dual_exclusive_scan_256 as _mlir_dual_exclusive_scan_256,
    _mlir_dual_exclusive_scan_256_u32 as _mlir_dual_exclusive_scan_256_u32,
    _mlir_exclusive_scan_256 as _mlir_exclusive_scan_256,
    _mlir_warp_scan_inc as _mlir_warp_scan_inc,
    _scan_block_sums_pallas as _scan_block_sums_pallas,
    _warp_sum_i32 as _warp_sum_i32,
)
from ._ptx import (
    _inline_ptx,
    _ptx_lanemask_lt,
    _ptx_ld_global_v4_i32,
    _ptx_ld_global_v4_u16_as_i32,
    _ptx_ld_global_v8_i32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_u16_as_i32,
    _ptx_mbar_wait_parity,
    _ptx_popc,
    _ptx_red_shared_add_u32_1,
    _ptx_st_bulk_shared_zero,
    _ptx_st_global_v4_i32,
    _ptx_st_global_v8_i32,
    _ptx_st_shared_i32,
    _ptx_st_shared_u16_from_i32,
    _ptx_tma_1d_load_2buf,
    _smem_addr_u32,
    _smem_base_u32,
    _warp_barrier,
)


def _radix_sort_pairs_pallas(
    tile_keys: Array,
    flatten_ids: Array,
    pair_count: Array,
    alloc_pairs: int,
    num_tile_keys: int,
    *,
    force_passes: tuple[int, int] | None = None,
    implicit_iota_vals: bool = False,
    return_keys: bool = True,
) -> tuple[Array, Array]:
    """Stable 256-thread / 2048-pair LSD radix sort with u16 keys/SMEM, v4 in-place scan & u32 SMEM."""
    if alloc_pairs <= 0:
        return tile_keys, flatten_ids
    if force_passes is not None:
        n_passes, digit_bits = force_passes
    else:
        if num_tile_keys <= 1:
            return tile_keys, (
                jnp.arange(alloc_pairs, dtype=jnp.int32) if implicit_iota_vals else flatten_ids
            )
        n_passes, digit_bits = _digit_plan(num_tile_keys)
    key_u16 = tile_keys.dtype == jnp.uint16
    if alloc_pairs < (1 << 30) and (
        n_passes >= 3 or (not key_u16 and alloc_pairs >= 4_000_000) or alloc_pairs >= 12_000_000
    ):
        return _radix_sort_pairs_onesweep_pallas(
            tile_keys,
            flatten_ids,
            pair_count,
            alloc_pairs,
            n_passes,
            digit_bits,
            implicit_iota_vals=implicit_iota_vals,
            return_keys=return_keys,
        )
    if implicit_iota_vals:
        flatten_ids = jnp.arange(alloc_pairs, dtype=jnp.int32)
    key_dtype = jnp.uint16 if key_u16 else jnp.uint32
    key_shift = 1 if key_u16 else 2
    radix_r = 1 << digit_bits  # <= 256 -> fits in 1 single 256-thread wave!
    block = 256
    warps = 8
    items = 8
    chunk = block * items  # 2048 pairs per block
    max_blocks = cdiv(alloc_pairs, chunk)
    use_bw_v8 = _is_blackwell()
    hist_stride = (max_blocks + 7) & ~7  # 32B-aligned rows for Blackwell v8 / Hopper v4 scan
    pc_arr = jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
    stream_hint = ".L1::evict_first.L2::256B"

    def _make_hist_fn():
        def kernel(k0_ref, k1_ref, pc_ref, p_ref, h_ref, s_cnt_ref):
            @plgpu.inline_mgpu(
                arg_types=(
                    _REF_RO,
                    _REF_RO,
                    _REF_RO,
                    _REF_RO,
                    _REF_WO,
                    _REF_RW,
                ),
                return_type=(),
            )
            def _run_hist(ctx, k0r, k1r, pcr, pr, hr, scnt):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                i64 = ir.IntegerType.get_signless(64)
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                bid = gpu_d.block_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                bid_i32 = arith.index_cast(i32, bid)
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c_rad_i32 = arith.constant(i32, radix_r)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)
                p_val = memref_d.load(pr, [c0_idx])
                c_shift = arith.muli(p_val, arith.constant(i32, digit_bits))
                is_odd = arith.cmpi(
                    arith.CmpIPredicate.ne, arith.andi(p_val, arith.constant(i32, 1)), c0_i32
                )
                kr = arith.select(is_odd, k1r, k0r)
                c_hstride = arith.constant(idx_ty, hist_stride)
                in_rad = (
                    None
                    if radix_r == block
                    else arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_rad_i32)
                )

                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                first = arith.muli(bid_i32, arith.constant(i32, chunk))
                scnt_base = _smem_base_u32(scnt)
                if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, pc))
                with ir.InsertionPoint(if_cta.then_block):
                    scnt_tid_u32 = _smem_addr_u32(scnt_base, tid_i32, 2)
                    if use_bw_v8 and (radix_r * 4) % 8 == 0:
                        _ptx_st_bulk_shared_zero(tid_i32, scnt_base, radix_r * 4)
                    else:
                        if in_rad is not None:
                            if_z = scf.IfOp(in_rad)
                            with ir.InsertionPoint(if_z.then_block):
                                _ptx_st_shared_i32(c0_i32, scnt_tid_u32)
                                scf.yield_([])
                        else:
                            _ptx_st_shared_i32(c0_i32, scnt_tid_u32)
                    gpu_d.barrier()

                    is_full = arith.cmpi(
                        arith.CmpIPredicate.sle,
                        arith.addi(first, arith.constant(i32, chunk)),
                        pc,
                    )
                    if_full = scf.IfOp(is_full, has_else=True)
                    with ir.InsertionPoint(if_full.then_block):
                        if key_u16:
                            # 1 x ld.global.L1::evict_first.L2::256B.v4.u32 loads all 8 u16 keys!
                            v4_off = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
                            pws = _ptx_ld_global_v4_u16_as_i32(
                                kr, arith.extsi(i64, v4_off), cache_hint=stream_hint
                            )
                            c_hi_shift = arith.addi(arith.constant(i32, 16), c_shift)
                            for pw in pws:
                                dig_lo = arith.andi(arith.shrui(pw, c_shift), c_mask_i32)
                                dig_hi = arith.andi(arith.shrui(pw, c_hi_shift), c_mask_i32)
                                _ptx_red_shared_add_u32_1(_smem_addr_u32(scnt_base, dig_lo, 2))
                                _ptx_red_shared_add_u32_1(_smem_addr_u32(scnt_base, dig_hi, 2))
                        elif use_bw_v8:
                            # Blackwell sm_100+: 1 x 256-bit v8 load = all 8 u32 keys/thread!
                            v8_off = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
                            ks = _ptx_ld_global_v8_i32(
                                kr, arith.extsi(i64, v8_off), cache_hint=stream_hint
                            )
                            for kv in ks:
                                dig = arith.andi(arith.shrui(kv, c_shift), c_mask_i32)
                                _ptx_red_shared_add_u32_1(_smem_addr_u32(scnt_base, dig, 2))
                        else:
                            # Hopper sm_90a: 2 x 128-bit v4 streaming loads = 8 u32 keys/thread!
                            v4_base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 2)))
                            for s in range(items // 4):
                                off_v = (
                                    v4_base
                                    if s == 0
                                    else arith.addi(v4_base, arith.constant(i32, s * block * 4))
                                )
                                ks = _ptx_ld_global_v4_i32(
                                    kr, arith.extsi(i64, off_v), cache_hint=stream_hint
                                )
                                for kv in ks:
                                    dig = arith.andi(arith.shrui(kv, c_shift), c_mask_i32)
                                    _ptx_red_shared_add_u32_1(_smem_addr_u32(scnt_base, dig, 2))
                        scf.yield_([])
                    with ir.InsertionPoint(if_full.else_block):
                        for s in range(items):
                            off = arith.addi(
                                arith.addi(first, arith.constant(i32, s * block)), tid_i32
                            )
                            if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, off, pc))
                            with ir.InsertionPoint(if_in.then_block):
                                raw_k = memref_d.load(kr, [arith.index_cast(idx_ty, off)])
                                kv = arith.extui(i32, raw_k) if key_u16 else raw_k
                                dig = arith.andi(arith.shrui(kv, c_shift), c_mask_i32)
                                _ptx_red_shared_add_u32_1(_smem_addr_u32(scnt_base, dig, 2))
                                scf.yield_([])
                        scf.yield_([])
                    gpu_d.barrier()

                    if in_rad is not None:
                        if_s = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_s.then_block):
                            out_i = arith.addi(arith.muli(tid, c_hstride), bid)
                            memref_d.store(_ptx_ld_shared_i32(scnt_tid_u32), hr, [out_i])
                            scf.yield_([])
                    else:
                        out_i = arith.addi(arith.muli(tid, c_hstride), bid)
                        memref_d.store(_ptx_ld_shared_i32(scnt_tid_u32), hr, [out_i])
                    scf.yield_([])

            _run_hist(k0_ref, k1_ref, pc_ref, p_ref, h_ref, s_cnt_ref)

        return mgpu_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((radix_r * hist_stride,), jnp.int32),
            grid=(max_blocks,),
            scratch_types=(plgpu.SMEM((radix_r,), jnp.int32),),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )

    def _make_scan_blocks_fn():
        """In-place 4-wide v4 exclusive prefix scan over active blocks per digit."""

        def kernel(h_in_ref, pc_ref, h_out_ref, dt_ref, s_scan_ref):
            del h_in_ref

            @plgpu.inline_mgpu(
                arg_types=(
                    _REF_RO,
                    _REF_RW,
                    _REF_WO,
                    _REF_RW,
                ),
                return_type=(),
            )
            def _run_scan(ctx, pcr, hr, dtr, sscan):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                i64 = ir.IntegerType.get_signless(64)
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                dig = gpu_d.block_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                dig_i32 = arith.index_cast(i32, dig)
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                scan_w = 8 if use_bw_v8 else 4
                scan_sh = 3 if use_bw_v8 else 2
                c_scan_sh = arith.constant(i32, scan_sh)
                c_scan_last = arith.constant(i32, scan_w - 1)
                c_step_i32 = arith.constant(i32, block * scan_w)
                row_base_i32 = arith.muli(dig_i32, arith.constant(i32, hist_stride))

                pc = arith.minsi(
                    arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32),
                    arith.constant(i32, alloc_pairs),
                )
                blocks = arith.divui(
                    arith.addi(pc, arith.constant(i32, chunk - 1)), arith.constant(i32, chunk)
                )

                while_op = scf.WhileOp([i32, i32], [c0_i32, c0_i32])
                before_b = while_op.before.blocks.append(i32, i32)
                after_b = while_op.after.blocks.append(i32, i32)
                with ir.InsertionPoint(before_b):
                    st_v, _ = before_b.arguments
                    scf.ConditionOp(
                        arith.cmpi(arith.CmpIPredicate.slt, st_v, blocks),
                        list(before_b.arguments),
                    )
                with ir.InsertionPoint(after_b):
                    st_v, carry_v = after_b.arguments
                    b_v = arith.addi(st_v, arith.shli(tid_i32, c_scan_sh))
                    full_vec = arith.cmpi(
                        arith.CmpIPredicate.slt, arith.addi(b_v, c_scan_last), blocks
                    )
                    hb_i32 = arith.addi(row_base_i32, b_v)
                    hb_i64 = arith.extsi(i64, hb_i32)

                    if_ld = scf.IfOp(full_vec, [i32] * scan_w, has_else=True)
                    with ir.InsertionPoint(if_ld.then_block):
                        if use_bw_v8:
                            scf.yield_(list(_ptx_ld_global_v8_i32(hr, hb_i64)))
                        else:
                            scf.yield_(list(_ptx_ld_global_v4_i32(hr, hb_i64)))
                    with ir.InsertionPoint(if_ld.else_block):
                        vs = []
                        for k in range(scan_w):
                            bk = b_v if k == 0 else arith.addi(b_v, arith.constant(i32, k))
                            if_k = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.slt, bk, blocks),
                                [i32],
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_k.then_block):
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            hr,
                                            [
                                                arith.index_cast(
                                                    idx_ty, arith.addi(row_base_i32, bk)
                                                )
                                            ],
                                        )
                                    ]
                                )
                            with ir.InsertionPoint(if_k.else_block):
                                scf.yield_([c0_i32])
                            vs.append(if_k.results[0])
                        scf.yield_(vs)
                    vals_v = list(if_ld.results)
                    sum_v = vals_v[0]
                    for k in range(1, scan_w):
                        sum_v = arith.addi(sum_v, vals_v[k])
                    pref, tot = _mlir_exclusive_scan_256(
                        sum_v, sscan, lane_i32, warp_i32, trailing_barrier=True
                    )
                    ps = [arith.addi(carry_v, pref)]
                    for k in range(1, scan_w):
                        ps.append(arith.addi(ps[-1], vals_v[k - 1]))
                    if_st = scf.IfOp(full_vec, has_else=True)
                    with ir.InsertionPoint(if_st.then_block):
                        if use_bw_v8:
                            _ptx_st_global_v8_i32(ps, hr, hb_i64)
                        else:
                            _ptx_st_global_v4_i32(ps[0], ps[1], ps[2], ps[3], hr, hb_i64)
                        scf.yield_([])
                    with ir.InsertionPoint(if_st.else_block):
                        for k in range(scan_w - 1):
                            bk = b_v if k == 0 else arith.addi(b_v, arith.constant(i32, k))
                            if_sk = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, bk, blocks))
                            with ir.InsertionPoint(if_sk.then_block):
                                memref_d.store(
                                    ps[k],
                                    hr,
                                    [arith.index_cast(idx_ty, arith.addi(row_base_i32, bk))],
                                )
                                scf.yield_([])
                        scf.yield_([])
                    scf.yield_([arith.addi(st_v, c_step_i32), arith.addi(carry_v, tot)])

                if_dt = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_dt.then_block):
                    memref_d.store(while_op.results[1], dtr, [dig])
                    scf.yield_([])

            _run_scan(pc_ref, h_out_ref, dt_ref, s_scan_ref)

        return mgpu_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((radix_r * hist_stride,), jnp.int32),
                jax.ShapeDtypeStruct((radix_r,), jnp.int32),
            ),
            grid=(radix_r,),
            input_output_aliases={0: 0},
            scratch_types=(plgpu.SMEM((warps,), jnp.int32),),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )

    def _make_scatter_fn():
        def kernel(
            k0_in,
            v0_in,
            k1_in,
            v1_in,
            bo_ref,
            dt_ref,
            pc_ref,
            p_ref,
            k0_out,
            v0_out,
            k1_out,
            v1_out,
            s_sk_ref,
            s_sv_ref,
            s_mbar_ref,
            s_scan_ref,
            s_wc_ref,
            s_bo_ref,
            s_om_ref,
        ):
            del k0_in, v0_in, k1_in, v1_in

            @plgpu.inline_mgpu(
                arg_types=(
                    *(_REF_RW,) * 4,
                    *(_REF_RO,) * 4,
                    *(_REF_RW,) * 7,
                ),
                return_type=(),
            )
            def _run_scatter(
                ctx,
                k0r,
                v0r,
                k1r,
                v1r,
                bor,
                dtr,
                pcr,
                pr,
                ssk,
                ssv,
                smbar,
                sscan,
                swc,
                sbo,
                som,
            ):
                del ctx
                idx_ty = ir.IndexType.get()
                i16 = ir.IntegerType.get_signless(16)
                i32 = ir.IntegerType.get_signless(32)
                i64 = ir.IntegerType.get_signless(64)
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                bid = gpu_d.block_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                bid_i32 = arith.index_cast(i32, bid)
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c_neg1 = arith.constant(i32, -1)
                c_rad_i32 = arith.constant(i32, radix_r)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)
                p_val = memref_d.load(pr, [c0_idx])
                c_shift = arith.muli(p_val, arith.constant(i32, digit_bits))
                is_odd = arith.cmpi(
                    arith.CmpIPredicate.ne, arith.andi(p_val, arith.constant(i32, 1)), c0_i32
                )
                kr = arith.select(is_odd, k1r, k0r)
                vr = arith.select(is_odd, v1r, v0r)
                kout = arith.select(is_odd, k0r, k1r)
                vout = arith.select(is_odd, v0r, v1r)
                c_hstride = arith.constant(idx_ty, hist_stride)
                warp_rad_i32 = arith.muli(warp_i32, c_rad_i32)
                in_rad = (
                    None
                    if radix_r == block
                    else arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_rad_i32)
                )

                # 32-bit SMEM base addresses (eliminates 64-bit %rd address registers!).
                ssk_base = _smem_base_u32(ssk)
                ssv_base = _smem_base_u32(ssv)
                mbar_u32 = _smem_base_u32(smbar)
                swc_base = _smem_base_u32(swc)
                sbo_base = _smem_base_u32(sbo)
                som_base = _smem_base_u32(som)

                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                first = arith.muli(bid_i32, arith.constant(i32, chunk))
                if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, pc))
                with ir.InsertionPoint(if_cta.then_block):
                    is_full = arith.cmpi(
                        arith.CmpIPredicate.sle,
                        arith.addi(first, arith.constant(i32, chunk)),
                        pc,
                    )

                    def _zero_swc() -> None:
                        wc_bytes = warps * radix_r * 2
                        if use_bw_v8 and wc_bytes % 8 == 0:
                            _ptx_st_bulk_shared_zero(tid_i32, swc_base, wc_bytes)
                            return
                        n_wc_u32 = (warps * radix_r) // 2
                        for w in range(cdiv(n_wc_u32, block)):
                            pos_u32 = (
                                tid_i32
                                if w == 0
                                else arith.addi(tid_i32, arith.constant(i32, w * block))
                            )
                            if (w + 1) * block <= n_wc_u32:
                                _ptx_st_shared_i32(c0_i32, _smem_addr_u32(swc_base, pos_u32, 2))
                            else:
                                if_zw = scf.IfOp(
                                    arith.cmpi(
                                        arith.CmpIPredicate.slt,
                                        pos_u32,
                                        arith.constant(i32, n_wc_u32),
                                    )
                                )
                                with ir.InsertionPoint(if_zw.then_block):
                                    _ptx_st_shared_i32(c0_i32, _smem_addr_u32(swc_base, pos_u32, 2))
                                    scf.yield_([])

                    # 1. Hopper/Blackwell 1D TMA bulk-loads keys+vals into s_sk/s_sv in parallel
                    #    with zeroing s_wc (zero extra SMEM, zero GMEM stalls in match.any loop!).
                    if_full_tma = scf.IfOp(is_full, has_else=True)
                    with ir.InsertionPoint(if_full_tma.then_block):
                        first_i64 = arith.extsi(i64, first)
                        _ptx_tma_1d_load_2buf(
                            tid_i32,
                            mbar_u32,
                            ssk_base,
                            kr,
                            first_i64,
                            chunk * (2 if key_u16 else 4),
                            i16 if key_u16 else i32,
                            ssv_base,
                            vr,
                            first_i64,
                            chunk * 4,
                            i32,
                        )
                        _zero_swc()
                        gpu_d.barrier()
                        _ptx_mbar_wait_parity(mbar_u32, 0)
                        scf.yield_([])
                    with ir.InsertionPoint(if_full_tma.else_block):
                        _zero_swc()
                        for s in range(items):
                            loc_s = (
                                tid_i32
                                if s == 0
                                else arith.addi(arith.constant(i32, s * block), tid_i32)
                            )
                            g_s = arith.addi(first, loc_s)
                            if_in_s = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, g_s, pc))
                            with ir.InsertionPoint(if_in_s.then_block):
                                g_idx = arith.index_cast(idx_ty, g_s)
                                rk_s = memref_d.load(kr, [g_idx])
                                sk_a = _smem_addr_u32(ssk_base, loc_s, key_shift)
                                if key_u16:
                                    _ptx_st_shared_u16_from_i32(arith.extui(i32, rk_s), sk_a)
                                else:
                                    _ptx_st_shared_i32(rk_s, sk_a)
                                _ptx_st_shared_i32(
                                    memref_d.load(vr, [g_idx]), _smem_addr_u32(ssv_base, loc_s, 2)
                                )
                                scf.yield_([])
                        gpu_d.barrier()
                        scf.yield_([])

                    # 2. Rank 8 consecutive warp waves from SMEM s_sk ONLY (no own_vals/own_digs!).
                    below = _ptx_lanemask_lt()
                    warp_loc_base = arith.muli(warp_i32, arith.constant(i32, items * 32))
                    warp_loc_lane = arith.addi(warp_loc_base, lane_i32)
                    warp_g_lane = arith.addi(first, warp_loc_lane)
                    ssk_w_addr = _smem_addr_u32(ssk_base, warp_loc_lane, key_shift)
                    swc_warp_base = _smem_addr_u32(swc_base, warp_rad_i32, 1)
                    own_keys: list[ir.Value] = []
                    ranks_packed = [c0_i32, c0_i32]
                    for r in range(items):
                        i_r = (
                            warp_g_lane
                            if r == 0
                            else arith.addi(warp_g_lane, arith.constant(i32, r * 32))
                        )
                        k_boff_r = r * 32 * (1 << key_shift)
                        if_ld = scf.IfOp(
                            arith.ori(is_full, arith.cmpi(arith.CmpIPredicate.slt, i_r, pc)),
                            [i32, i32],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_ld.then_block):
                            kv = (
                                _ptx_ld_shared_u16_as_i32(ssk_w_addr, byte_off=k_boff_r)
                                if key_u16
                                else _ptx_ld_shared_i32(ssk_w_addr, byte_off=k_boff_r)
                            )
                            dig_v = arith.andi(arith.shrui(kv, c_shift), c_mask_i32)
                            scf.yield_([kv, dig_v])
                        with ir.InsertionPoint(if_ld.else_block):
                            scf.yield_([c0_i32, c_neg1])
                        kv_r, dig_r = if_ld.results[0], if_ld.results[1]

                        peers = _inline_ptx(
                            "match.any.sync.b32 $0, $1, 0xffffffff;",
                            dig_r,
                            result_types=i32,
                            has_side_effects=True,
                            convergent=True,
                        )
                        lt_mask = arith.andi(peers, below)
                        dig_ok = arith.cmpi(arith.CmpIPredicate.sge, dig_r, c0_i32)
                        wc_addr = _smem_addr_u32(swc_warp_base, dig_r, 1)

                        if r == 0:
                            # s_wc was zeroed immediately before wave 0.
                            wc_cur_r = c0_i32
                            rank_r = arith.select(dig_ok, _ptx_popc(lt_mask), c0_i32)
                        else:
                            if_rk = scf.IfOp(dig_ok, [i32, i32], has_else=True)
                            with ir.InsertionPoint(if_rk.then_block):
                                lt_cnt = _ptx_popc(lt_mask)
                                wc_cur = _ptx_ld_shared_u16_as_i32(wc_addr)
                                scf.yield_([wc_cur, arith.addi(wc_cur, lt_cnt)])
                            with ir.InsertionPoint(if_rk.else_block):
                                scf.yield_([c0_i32, c0_i32])
                            wc_cur_r, rank_r = if_rk.results[0], if_rk.results[1]
                        _warp_barrier()

                        is_leader = arith.andi(
                            dig_ok, arith.cmpi(arith.CmpIPredicate.eq, lt_mask, c0_i32)
                        )
                        if_up = scf.IfOp(is_leader)
                        with ir.InsertionPoint(if_up.then_block):
                            tot_p = _ptx_popc(peers)
                            new_wc = tot_p if r == 0 else arith.addi(wc_cur_r, tot_p)
                            _ptx_st_shared_u16_from_i32(new_wc, wc_addr)
                            scf.yield_([])
                        _warp_barrier()

                        own_keys.append(kv_r)
                        # Each warp processes 8 * 32 = 256 items -> rank_r in [0, 255] fits in u8.
                        w_rk = r >> 2
                        sh_rk = (r & 3) * 8
                        ranks_packed[w_rk] = (
                            rank_r
                            if sh_rk == 0
                            else arith.ori(
                                ranks_packed[w_rk], arith.shli(rank_r, arith.constant(i32, sh_rk))
                            )
                        )
                    gpu_d.barrier()

                    # 3+4. Fused 1-wave dual scan -> sbo & precomputed out_minus_blk (som)!
                    swc_tid_addr = _smem_addr_u32(swc_base, tid_i32, 1)
                    if in_rad is not None:
                        if_tot = scf.IfOp(in_rad, [i32, i32], has_else=True)
                        with ir.InsertionPoint(if_tot.then_block):
                            tot_w = c0_i32
                            for w in range(warps):
                                boff = w * radix_r * 2
                                p_w = _ptx_ld_shared_u16_as_i32(swc_tid_addr, byte_off=boff)
                                _ptx_st_shared_u16_from_i32(tot_w, swc_tid_addr, byte_off=boff)
                                tot_w = arith.addi(tot_w, p_w)
                            scf.yield_([tot_w, memref_d.load(dtr, [tid])])
                        with ir.InsertionPoint(if_tot.else_block):
                            scf.yield_([c0_i32, c0_i32])
                        val_blk, val_dt = if_tot.results[0], if_tot.results[1]
                    else:
                        tot_w = c0_i32
                        for w in range(warps):
                            boff = w * radix_r * 2
                            p_w = _ptx_ld_shared_u16_as_i32(swc_tid_addr, byte_off=boff)
                            _ptx_st_shared_u16_from_i32(tot_w, swc_tid_addr, byte_off=boff)
                            tot_w = arith.addi(tot_w, p_w)
                        val_blk = tot_w
                        val_dt = memref_d.load(dtr, [tid])

                    pref_b, pref_o = _mlir_dual_exclusive_scan_256(
                        val_blk, val_dt, sscan, lane_i32, warp_i32
                    )
                    if in_rad is not None:
                        if_so = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_so.then_block):
                            _ptx_st_shared_u16_from_i32(
                                pref_b, _smem_addr_u32(sbo_base, tid_i32, 1)
                            )
                            h_idx = arith.addi(arith.muli(tid, c_hstride), bid)
                            om_val = arith.subi(
                                arith.addi(pref_o, memref_d.load(bor, [h_idx])), pref_b
                            )
                            _ptx_st_shared_i32(om_val, _smem_addr_u32(som_base, tid_i32, 2))
                            scf.yield_([])
                    else:
                        _ptx_st_shared_u16_from_i32(pref_b, _smem_addr_u32(sbo_base, tid_i32, 1))
                        h_idx = arith.addi(arith.muli(tid, c_hstride), bid)
                        om_val = arith.subi(arith.addi(pref_o, memref_d.load(bor, [h_idx])), pref_b)
                        _ptx_st_shared_i32(om_val, _smem_addr_u32(som_base, tid_i32, 2))
                    # Read own_vals from TMA-populated s_sv before barrier & Step 5 overwrite!
                    ssv_w_addr = _smem_addr_u32(ssv_base, warp_loc_lane, 2)
                    own_vals = [
                        _ptx_ld_shared_i32(ssv_w_addr, byte_off=r * 32 * 4) for r in range(items)
                    ]
                    gpu_d.barrier()

                    # 5. Stage sorted block into SMEM (recomputes dig_r in 2 ALU cycles -> -8 regs!)
                    c_ff_i32 = arith.constant(i32, 0xFF)
                    for r in range(items):
                        i_r = (
                            warp_g_lane
                            if r == 0
                            else arith.addi(warp_g_lane, arith.constant(i32, r * 32))
                        )
                        if_st_sm = scf.IfOp(
                            arith.ori(is_full, arith.cmpi(arith.CmpIPredicate.slt, i_r, pc))
                        )
                        with ir.InsertionPoint(if_st_sm.then_block):
                            dig_r = arith.andi(arith.shrui(own_keys[r], c_shift), c_mask_i32)
                            w_rk = r >> 2
                            sh_rk = (r & 3) * 8
                            rk_r = arith.andi(
                                ranks_packed[w_rk]
                                if sh_rk == 0
                                else arith.shrui(ranks_packed[w_rk], arith.constant(i32, sh_rk)),
                                c_ff_i32,
                            )
                            slot = arith.addi(
                                arith.addi(
                                    _ptx_ld_shared_u16_as_i32(_smem_addr_u32(sbo_base, dig_r, 1)),
                                    _ptx_ld_shared_u16_as_i32(
                                        _smem_addr_u32(swc_warp_base, dig_r, 1)
                                    ),
                                ),
                                rk_r,
                            )
                            sk_a = _smem_addr_u32(ssk_base, slot, key_shift)
                            if key_u16:
                                _ptx_st_shared_u16_from_i32(own_keys[r], sk_a)
                            else:
                                _ptx_st_shared_i32(own_keys[r], sk_a)
                            _ptx_st_shared_i32(own_vals[r], _smem_addr_u32(ssv_base, slot, 2))
                            scf.yield_([])
                    gpu_d.barrier()

                    # 6. Coalesced GMEM scatter (1 SMEM lookup som[dig] + slot!)
                    size = arith.minsi(arith.subi(pc, first), arith.constant(i32, chunk))
                    ssk_tid_addr = _smem_addr_u32(ssk_base, tid_i32, key_shift)
                    ssv_tid_addr = _smem_addr_u32(ssv_base, tid_i32, 2)
                    for k in range(items):
                        slot = (
                            tid_i32
                            if k == 0
                            else arith.addi(arith.constant(i32, k * block), tid_i32)
                        )
                        if_wr = scf.IfOp(
                            arith.ori(is_full, arith.cmpi(arith.CmpIPredicate.slt, slot, size))
                        )
                        with ir.InsertionPoint(if_wr.then_block):
                            k_boff = k * block * (1 << key_shift)
                            v_boff = k * block * 4
                            key_v = (
                                _ptx_ld_shared_u16_as_i32(ssk_tid_addr, byte_off=k_boff)
                                if key_u16
                                else _ptx_ld_shared_i32(ssk_tid_addr, byte_off=k_boff)
                            )
                            val_v = _ptx_ld_shared_i32(ssv_tid_addr, byte_off=v_boff)
                            dig_w = arith.andi(arith.shrui(key_v, c_shift), c_mask_i32)
                            pos = arith.addi(
                                _ptx_ld_shared_i32(_smem_addr_u32(som_base, dig_w, 2)), slot
                            )
                            pos_idx = arith.index_cast(idx_ty, pos)
                            memref_d.store(
                                arith.trunci(i16, key_v) if key_u16 else key_v, kout, [pos_idx]
                            )
                            memref_d.store(val_v, vout, [pos_idx])
                            scf.yield_([])
                    scf.yield_([])

            _run_scatter(
                k0_out,
                v0_out,
                k1_out,
                v1_out,
                bo_ref,
                dt_ref,
                pc_ref,
                p_ref,
                s_sk_ref,
                s_sv_ref,
                s_mbar_ref,
                s_scan_ref,
                s_wc_ref,
                s_bo_ref,
                s_om_ref,
            )

        return mgpu_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((alloc_pairs,), key_dtype),
                jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
                jax.ShapeDtypeStruct((alloc_pairs,), key_dtype),
                jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
            ),
            grid=(max_blocks,),
            input_output_aliases={0: 0, 1: 1, 2: 2, 3: 3},
            uninit_outputs=True,
            scratch_types=(
                plgpu.SMEM((chunk,), key_dtype),
                plgpu.SMEM((chunk,), jnp.int32),
                plgpu.SMEM((2,), jnp.int64),
                plgpu.SMEM((2 * warps,), jnp.int32),
                plgpu.SMEM((warps * radix_r,), jnp.uint16),
                plgpu.SMEM((radix_r,), jnp.uint16),
                plgpu.SMEM((radix_r,), jnp.int32),
            ),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )

    hist_fn = _make_hist_fn()
    scan_fn = _make_scan_blocks_fn()
    scatter_fn = _make_scatter_fn()

    def _run_pass(
        p_idx: int | Array, carry: tuple[Array, Array, Array, Array]
    ) -> tuple[Array, Array, Array, Array]:
        k0, v0, k1, v1 = carry
        p_arr = jnp.asarray(p_idx, dtype=jnp.int32).reshape(1)
        h = hist_fn(k0, k1, pc_arr, p_arr)
        blk_offs, digit_totals = scan_fn(h, pc_arr)
        # Keep buffer tuple slots fixed across iterations (kernels flip src/dst by pass parity)
        # so XLA CopyInsertion aliases both ping-pong buffers in place with zero D2D copies.
        out = scatter_fn(k0, v0, k1, v1, blk_offs, digit_totals, pc_arr, p_arr)
        return vary_like(out, k0, v0, k1, v1, pc_arr)

    k_tmp = jax.lax.empty((alloc_pairs,), key_dtype)
    v_tmp = jax.lax.empty((alloc_pairs,), jnp.int32)
    carry: tuple[Array, Array, Array, Array] = (tile_keys, flatten_ids, k_tmp, v_tmp)
    # Unroll across the small fixed pass count (1..2) so XLA fuses the entire
    # training step into one CUDA Graph with zero while-loop D2H syncs.
    for p in range(n_passes):
        carry = _run_pass(p, carry)
    k0_f, v0_f, k1_f, v1_f = carry
    return (k0_f, v0_f) if (n_passes % 2 == 0) else (k1_f, v1_f)
