# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU OneSweep radix-sort-pairs implementation."""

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
from ._pair_sort_scan import _mlir_dual_exclusive_scan_256_u32
from ._ptx import (
    _inline_ptx,
    _ptx_atom_global_add_u32,
    _ptx_lanemask_lt,
    _ptx_ld_global_relaxed_u32,
    _ptx_ld_global_v4_i32,
    _ptx_ld_global_v4_u16_as_i32,
    _ptx_ld_global_v8_i32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_u16_as_i32,
    _ptx_mbar_wait_parity,
    _ptx_popc,
    _ptx_red_global_add_u32,
    _ptx_red_shared_add_u32_1,
    _ptx_st_bulk_shared_zero,
    _ptx_st_global_relaxed_u32,
    _ptx_st_global_v4_i32,
    _ptx_st_global_v8_i32,
    _ptx_st_shared_i32,
    _ptx_st_shared_u16_from_i32,
    _ptx_tma_1d_load_2buf,
    _smem_addr_u32,
    _smem_base_u32,
    _warp_barrier,
)


def _radix_sort_pairs_onesweep_pallas(
    tile_keys: Array,
    flatten_ids: Array,
    pair_count: Array,
    alloc_pairs: int,
    n_passes: int,
    digit_bits: int,
    *,
    implicit_iota_vals: bool = False,
    return_keys: bool = True,
) -> tuple[Array, Array]:
    """Stable OneSweep LSD radix sort: 1 fused multi-pass global histogram + decoupled-lookback scatter."""
    key_u16 = tile_keys.dtype == jnp.uint16
    key_dtype = jnp.uint16 if key_u16 else jnp.uint32
    key_shift = 1 if key_u16 else 2
    radix_r = 1 << digit_bits
    block = 256
    warps = 8
    items = 8
    chunk = block * items  # 2048 pairs per partition
    chunk_shift = 11
    max_blocks = cdiv(alloc_pairs, chunk)
    sm_count = int(getattr(jax.devices()[0], "core_count", 0) or 128)
    hist_grid = min(max_blocks, max(512, 4 * sm_count))
    scatter_grid = min(max_blocks, 4 * sm_count)
    use_persistent_scatter = max_blocks > scatter_grid
    total_hist = n_passes * radix_r
    total_meta = total_hist + n_passes
    pass_stride = max_blocks * radix_r
    use_bw_v8 = _is_blackwell()
    pc_arr = jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
    stream_hint = ".L1::evict_first.L2::256B"

    # Sub-buffer byte sizes shared by packed single-SMEM OneSweep scatter variants.
    sv_bytes = chunk * 4
    wc_bytes = warps * radix_r * 2
    bo_bytes = radix_r * 2
    om_bytes = radix_r * 4

    def _make_multi_hist_fn():
        def kernel(k0_ref, pc_ref, meta_in_ref, meta_out_ref, ts_out_ref, s_gh_ref):
            del meta_in_ref

            @plgpu.inline_mgpu(
                arg_types=(
                    _REF_RO,
                    _REF_RO,
                    _REF_RW,
                    _REF_WO,
                    _REF_RW,
                ),
                return_type=(),
            )
            def _run_mhist(ctx, k0r, pcr, metar, tsr, sgh):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                i64 = ir.IntegerType.get_signless(64)
                tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
                bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)
                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                active_blocks = arith.select(
                    arith.cmpi(arith.CmpIPredicate.sgt, pc, c0_i32),
                    arith.shrui(
                        arith.addi(pc, arith.constant(i32, chunk - 1)),
                        arith.constant(i32, chunk_shift),
                    ),
                    c0_i32,
                )

                # Zero only active decoupled-lookback status slots (keeps padded allocs cheap).
                gtid = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)
                gstride = arith.constant(i32, hist_grid * block)
                n_words = arith.muli(active_blocks, arith.constant(i32, radix_r))
                zeros8 = (c0_i32,) * 8
                for p in range(n_passes):
                    p_base = arith.constant(i64, p * pass_stride)
                    if use_bw_v8 and radix_r >= 8:
                        n_vec = arith.shrui(n_words, arith.constant(i32, 3))
                        zl = scf.WhileOp([i32], [gtid])
                        zb = zl.before.blocks.append(i32)
                        with ir.InsertionPoint(zb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.slt, zb.arguments[0], n_vec),
                                [zb.arguments[0]],
                            )
                        za = zl.after.blocks.append(i32)
                        with ir.InsertionPoint(za):
                            vi = za.arguments[0]
                            off = arith.addi(
                                p_base, arith.shli(arith.extsi(i64, vi), arith.constant(i64, 3))
                            )
                            _ptx_st_global_v8_i32(zeros8, tsr, off)
                            scf.yield_([arith.addi(vi, gstride)])
                    elif radix_r >= 4:
                        n_vec = arith.shrui(n_words, arith.constant(i32, 2))
                        zl = scf.WhileOp([i32], [gtid])
                        zb = zl.before.blocks.append(i32)
                        with ir.InsertionPoint(zb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.slt, zb.arguments[0], n_vec),
                                [zb.arguments[0]],
                            )
                        za = zl.after.blocks.append(i32)
                        with ir.InsertionPoint(za):
                            vi = za.arguments[0]
                            off = arith.addi(
                                p_base, arith.shli(arith.extsi(i64, vi), arith.constant(i64, 2))
                            )
                            _ptx_st_global_v4_i32(c0_i32, c0_i32, c0_i32, c0_i32, tsr, off)
                            scf.yield_([arith.addi(vi, gstride)])
                    else:
                        zl = scf.WhileOp([i32], [gtid])
                        zb = zl.before.blocks.append(i32)
                        with ir.InsertionPoint(zb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.slt, zb.arguments[0], n_words),
                                [zb.arguments[0]],
                            )
                        za = zl.after.blocks.append(i32)
                        with ir.InsertionPoint(za):
                            vi = za.arguments[0]
                            off = arith.index_cast(idx_ty, arith.addi(p_base, arith.extsi(i64, vi)))
                            memref_d.store(c0_i32, tsr, [off])
                            scf.yield_([arith.addi(vi, gstride)])

                if_h = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, bid_i32, active_blocks))
                with ir.InsertionPoint(if_h.then_block):
                    sgh_base = _smem_base_u32(sgh)
                    if use_bw_v8 and (total_hist * 4) % 8 == 0:
                        _ptx_st_bulk_shared_zero(tid_i32, sgh_base, total_hist * 4)
                    else:
                        for w in range(cdiv(total_hist, block)):
                            pos_h = (
                                tid_i32
                                if w == 0
                                else arith.addi(tid_i32, arith.constant(i32, w * block))
                            )
                            if (w + 1) * block <= total_hist:
                                _ptx_st_shared_i32(c0_i32, _smem_addr_u32(sgh_base, pos_h, 2))
                            else:
                                if_zh = scf.IfOp(
                                    arith.cmpi(
                                        arith.CmpIPredicate.slt,
                                        pos_h,
                                        arith.constant(i32, total_hist),
                                    )
                                )
                                with ir.InsertionPoint(if_zh.then_block):
                                    _ptx_st_shared_i32(c0_i32, _smem_addr_u32(sgh_base, pos_h, 2))
                                    scf.yield_([])
                    gpu_d.barrier()

                    sgh_bases = [
                        sgh_base
                        if p == 0
                        else arith.addi(sgh_base, arith.constant(i32, p * radix_r * 4))
                        for p in range(n_passes)
                    ]
                    c_hgrid = arith.constant(i32, hist_grid)
                    bl = scf.WhileOp([i32], [bid_i32])
                    bb = bl.before.blocks.append(i32)
                    with ir.InsertionPoint(bb):
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.slt, bb.arguments[0], active_blocks),
                            [bb.arguments[0]],
                        )
                    ba = bl.after.blocks.append(i32)
                    with ir.InsertionPoint(ba):
                        blk = ba.arguments[0]
                        first = arith.muli(blk, arith.constant(i32, chunk))
                        is_full = arith.cmpi(
                            arith.CmpIPredicate.sle,
                            arith.addi(first, arith.constant(i32, chunk)),
                            pc,
                        )
                        if_full = scf.IfOp(is_full, has_else=True)
                        with ir.InsertionPoint(if_full.then_block):
                            if key_u16:
                                v4_base = arith.addi(
                                    first, arith.shli(tid_i32, arith.constant(i32, 3))
                                )
                                for sub in range(items // 8):
                                    v4_off = (
                                        v4_base
                                        if sub == 0
                                        else arith.addi(
                                            v4_base, arith.constant(i32, sub * block * 8)
                                        )
                                    )
                                    pws = _ptx_ld_global_v4_u16_as_i32(
                                        k0r, arith.extsi(i64, v4_off), cache_hint=stream_hint
                                    )
                                    for pw in pws:
                                        for p in range(n_passes):
                                            sh_lo = p * digit_bits
                                            sh_hi = 16 + sh_lo
                                            v_lo = (
                                                pw
                                                if sh_lo == 0
                                                else arith.shrui(pw, arith.constant(i32, sh_lo))
                                            )
                                            v_hi = arith.shrui(pw, arith.constant(i32, sh_hi))
                                            d_lo = arith.andi(v_lo, c_mask_i32)
                                            d_hi = arith.andi(v_hi, c_mask_i32)
                                            _ptx_red_shared_add_u32_1(
                                                _smem_addr_u32(sgh_bases[p], d_lo, 2)
                                            )
                                            _ptx_red_shared_add_u32_1(
                                                _smem_addr_u32(sgh_bases[p], d_hi, 2)
                                            )
                            elif use_bw_v8:
                                v8_base = arith.addi(
                                    first, arith.shli(tid_i32, arith.constant(i32, 3))
                                )
                                for sub in range(items // 8):
                                    v8_off = (
                                        v8_base
                                        if sub == 0
                                        else arith.addi(
                                            v8_base, arith.constant(i32, sub * block * 8)
                                        )
                                    )
                                    ks = _ptx_ld_global_v8_i32(
                                        k0r, arith.extsi(i64, v8_off), cache_hint=stream_hint
                                    )
                                    for kv in ks:
                                        for p in range(n_passes):
                                            sh_p = p * digit_bits
                                            vp = (
                                                kv
                                                if sh_p == 0
                                                else arith.shrui(kv, arith.constant(i32, sh_p))
                                            )
                                            dp = arith.andi(vp, c_mask_i32)
                                            _ptx_red_shared_add_u32_1(
                                                _smem_addr_u32(sgh_bases[p], dp, 2)
                                            )
                            else:
                                v4_base = arith.addi(
                                    first, arith.shli(tid_i32, arith.constant(i32, 2))
                                )
                                for s in range(items // 4):
                                    off_v = (
                                        v4_base
                                        if s == 0
                                        else arith.addi(v4_base, arith.constant(i32, s * block * 4))
                                    )
                                    ks = _ptx_ld_global_v4_i32(
                                        k0r, arith.extsi(i64, off_v), cache_hint=stream_hint
                                    )
                                    for kv in ks:
                                        for p in range(n_passes):
                                            sh_p = p * digit_bits
                                            vp = (
                                                kv
                                                if sh_p == 0
                                                else arith.shrui(kv, arith.constant(i32, sh_p))
                                            )
                                            dp = arith.andi(vp, c_mask_i32)
                                            _ptx_red_shared_add_u32_1(
                                                _smem_addr_u32(sgh_bases[p], dp, 2)
                                            )
                            scf.yield_([])
                        with ir.InsertionPoint(if_full.else_block):
                            for s in range(items):
                                off = arith.addi(
                                    arith.addi(first, arith.constant(i32, s * block)), tid_i32
                                )
                                if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, off, pc))
                                with ir.InsertionPoint(if_in.then_block):
                                    raw_k = memref_d.load(k0r, [arith.index_cast(idx_ty, off)])
                                    kv = arith.extui(i32, raw_k) if key_u16 else raw_k
                                    for p in range(n_passes):
                                        sh_p = p * digit_bits
                                        vp = (
                                            kv
                                            if sh_p == 0
                                            else arith.shrui(kv, arith.constant(i32, sh_p))
                                        )
                                        dp = arith.andi(vp, c_mask_i32)
                                        _ptx_red_shared_add_u32_1(
                                            _smem_addr_u32(sgh_bases[p], dp, 2)
                                        )
                                    scf.yield_([])
                            scf.yield_([])
                        scf.yield_([arith.addi(blk, c_hgrid)])
                    gpu_d.barrier()

                    for w in range(cdiv(total_hist, block)):
                        pos_h = (
                            tid_i32
                            if w == 0
                            else arith.addi(tid_i32, arith.constant(i32, w * block))
                        )

                        def _emit_flush(ph: ir.Value) -> None:
                            cnt = _ptx_ld_shared_i32(_smem_addr_u32(sgh_base, ph, 2))
                            if_nz = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, cnt, c0_i32))
                            with ir.InsertionPoint(if_nz.then_block):
                                _ptx_red_global_add_u32(cnt, metar, arith.extsi(i64, ph))
                                scf.yield_([])

                        if (w + 1) * block <= total_hist:
                            _emit_flush(pos_h)
                        else:
                            if_fh = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, pos_h, arith.constant(i32, total_hist)
                                )
                            )
                            with ir.InsertionPoint(if_fh.then_block):
                                _emit_flush(pos_h)
                                scf.yield_([])
                    scf.yield_([])

            _run_mhist(k0_ref, pc_ref, meta_out_ref, ts_out_ref, s_gh_ref)

        return mgpu_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((total_meta,), jnp.int32),
                jax.ShapeDtypeStruct((n_passes * pass_stride,), jnp.int32),
            ),
            grid=(hist_grid,),
            input_output_aliases={2: 0},
            uninit_outputs=True,
            scratch_types=(plgpu.SMEM((total_hist,), jnp.int32),),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )

    def _make_os_scatter_fn(
        *,
        is_iota_pass: bool,
        write_keys: bool,
        const_pass: int | None,
    ):
        # Single packed SMEM buffer: shrinks u32 R=256 from 25.6 KB -> 22.9 KB (4 CTAs/SM = 66.7% occ)
        # and replaces 7 SMEM base regs with 1 base + PTX immediate byte offsets.
        sk_u16 = key_u16 or (not write_keys)
        sk_shift = 1 if sk_u16 else 2
        sk_bytes = chunk * (2 if sk_u16 else 4)
        l_off_sk = 0
        l_off_sv = l_off_sk + sk_bytes
        l_off_wc = l_off_sv + sv_bytes
        l_off_bo = l_off_wc + wc_bytes
        l_off_om = l_off_bo + bo_bytes
        l_off_scan = l_off_om + om_bytes
        l_off_part = l_off_scan + 2 * warps * 4
        l_off_mbar = (
            cdiv(l_off_part + 4, 8) * 8
        )  # 8-byte aligned mbarrier inside single packed SMEM
        l_smem_u32 = cdiv(l_off_mbar + 16, 16) * 4

        # Build exact minimal argument layout & aliases (zero runtime pointer muxing!).
        out_shapes_list: list[jax.ShapeDtypeStruct] = []
        aliases: dict[int, int] = {}
        in_idx = 1  # 0 = k_src
        if not is_iota_pass:
            in_idx += 1  # v_src
        out_idx = 0
        if write_keys:
            aliases[in_idx] = out_idx
            out_shapes_list.append(jax.ShapeDtypeStruct((alloc_pairs,), key_dtype))
            in_idx += 1
            out_idx += 1
        aliases[in_idx] = out_idx
        out_shapes_list.append(jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32))
        in_idx += 1
        out_idx += 1
        aliases[in_idx] = out_idx
        out_shapes_list.append(jax.ShapeDtypeStruct((total_meta,), jnp.int32))
        in_idx += 1
        out_idx += 1
        aliases[in_idx] = out_idx
        out_shapes_list.append(jax.ShapeDtypeStruct((n_passes * pass_stride,), jnp.int32))
        in_idx += 1
        out_idx += 1
        n_in = in_idx + (1 if const_pass is not None else 2)  # + pc_ref [, p_ref]
        n_out = out_idx

        def kernel(*all_refs):
            in_refs = all_refs[:n_in]
            out_refs = all_refs[n_in : n_in + n_out]
            s_buf_ref = all_refs[n_in + n_out]

            cur_in = 0
            k_src_ref = in_refs[cur_in]
            cur_in += 1
            v_src_ref = None
            if not is_iota_pass:
                v_src_ref = in_refs[cur_in]
                cur_in += 1
            # Skip aliased inputs (read/write through out_refs).
            cur_in += n_out
            pc_r = in_refs[cur_in]
            p_r = None if const_pass is not None else in_refs[cur_in + 1]

            cur_out = 0
            k_dst_ref = None
            if write_keys:
                k_dst_ref = out_refs[cur_out]
                cur_out += 1
            v_dst_ref = out_refs[cur_out]
            meta_ref = out_refs[cur_out + 1]
            ts_ref = out_refs[cur_out + 2]

            mgpu_args = [k_src_ref]
            mgpu_types = [_REF_RO]
            if v_src_ref is not None:
                mgpu_args.append(v_src_ref)
                mgpu_types.append(_REF_RO)
            if k_dst_ref is not None:
                mgpu_args.append(k_dst_ref)
                mgpu_types.append(_REF_WO)
            mgpu_args.extend([v_dst_ref, meta_ref, ts_ref, pc_r])
            mgpu_types.extend([_REF_WO, _REF_RW, _REF_RW, _REF_RO])
            if p_r is not None:
                mgpu_args.append(p_r)
                mgpu_types.append(_REF_RO)
            mgpu_args.append(s_buf_ref)
            mgpu_types.append(_REF_RW)

            @plgpu.inline_mgpu(arg_types=tuple(mgpu_types), return_type=())
            def _run_os_scatter(ctx, *ir_args):
                del ctx
                ai = 0
                kr = ir_args[ai]
                ai += 1
                vr = None
                if not is_iota_pass:
                    vr = ir_args[ai]
                    ai += 1
                kout = None
                if write_keys:
                    kout = ir_args[ai]
                    ai += 1
                vout = ir_args[ai]
                metar = ir_args[ai + 1]
                tsr = ir_args[ai + 2]
                pcr = ir_args[ai + 3]
                ai += 4
                pr = None
                if const_pass is None:
                    pr = ir_args[ai]
                    ai += 1
                sbuf = ir_args[ai]

                idx_ty = ir.IndexType.get()
                i1 = ir.IntegerType.get_signless(1)
                i16 = ir.IntegerType.get_signless(16)
                i32 = ir.IntegerType.get_signless(32)
                i64 = ir.IntegerType.get_signless(64)
                tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
                bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c1_i32 = arith.constant(i32, 1)
                c16_i32 = arith.constant(i32, 16)
                c_neg1 = arith.constant(i32, -1)
                c_ffff = arith.constant(i32, 0xFFFF)
                c_rad_i32 = arith.constant(i32, radix_r)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)

                if const_pass is not None:
                    p_val = arith.constant(i32, const_pass)
                    const_shift = const_pass * digit_bits
                    c_shift = arith.constant(i32, const_shift)
                else:
                    assert pr is not None
                    p_val = memref_d.load(pr, [c0_idx])
                    const_shift = None
                    c_shift = arith.muli(p_val, arith.constant(i32, digit_bits))

                warp_rad_i32 = arith.muli(warp_i32, c_rad_i32)
                in_rad = (
                    None
                    if radix_r == block
                    else arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_rad_i32)
                )

                smem_base = _smem_base_u32(sbuf)
                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                active_blocks = arith.select(
                    arith.cmpi(arith.CmpIPredicate.sgt, pc, c0_i32),
                    arith.shrui(
                        arith.addi(pc, arith.constant(i32, chunk - 1)),
                        arith.constant(i32, chunk_shift),
                    ),
                    c0_i32,
                )
                if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, bid_i32, active_blocks))
                with ir.InsertionPoint(if_cta.then_block):
                    # Dynamic partition ticket in SM residency order guarantees deadlock-free lookback.
                    tc_off = (
                        arith.constant(i64, total_hist + const_pass)
                        if const_pass is not None
                        else arith.extsi(i64, arith.addi(arith.constant(i32, total_hist), p_val))
                    )
                    if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                    with ir.InsertionPoint(if_t0.then_block):
                        pid_0 = _ptx_atom_global_add_u32(metar, tc_off, c1_i32)
                        _ptx_st_shared_i32(pid_0, smem_base, byte_off=l_off_part)
                        scf.yield_([])
                    gpu_d.barrier()
                    init_part = _ptx_ld_shared_i32(smem_base, byte_off=l_off_part)

                    if use_persistent_scatter:
                        p_loop = scf.WhileOp([i32], [init_part])
                        p_before = p_loop.before.blocks.append(i32)
                        with ir.InsertionPoint(p_before):
                            scf.condition(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, p_before.arguments[0], active_blocks
                                ),
                                [p_before.arguments[0]],
                            )
                        p_after = p_loop.after.blocks.append(i32)
                        part_ctx = ir.InsertionPoint(p_after)
                        part_ctx.__enter__()
                        part_i32 = p_after.arguments[0]
                    else:
                        part_ctx = None
                        part_i32 = init_part

                    first = arith.muli(part_i32, arith.constant(i32, chunk))
                    is_full = arith.cmpi(
                        arith.CmpIPredicate.sle,
                        arith.addi(first, arith.constant(i32, chunk)),
                        pc,
                    )

                    # 1. Zero s_wc in parallel with 1D TMA bulk-loading all 2048 keys into s_sv
                    #    (free during Steps 1-5A -> zero GMEM stalls inside match.any loop!).
                    def _zero_swc() -> None:
                        if use_bw_v8 and wc_bytes % 8 == 0:
                            _ptx_st_bulk_shared_zero(
                                tid_i32,
                                arith.addi(smem_base, arith.constant(i32, l_off_wc)),
                                wc_bytes,
                            )
                        else:
                            n_wc_u32 = (warps * radix_r) // 2
                            for w in range(cdiv(n_wc_u32, block)):
                                pos_u32 = (
                                    tid_i32
                                    if w == 0
                                    else arith.addi(tid_i32, arith.constant(i32, w * block))
                                )
                                if (w + 1) * block <= n_wc_u32:
                                    _ptx_st_shared_i32(
                                        c0_i32,
                                        _smem_addr_u32(smem_base, pos_u32, 2),
                                        byte_off=l_off_wc,
                                    )
                                else:
                                    if_zw = scf.IfOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.slt,
                                            pos_u32,
                                            arith.constant(i32, n_wc_u32),
                                        )
                                    )
                                    with ir.InsertionPoint(if_zw.then_block):
                                        _ptx_st_shared_i32(
                                            c0_i32,
                                            _smem_addr_u32(smem_base, pos_u32, 2),
                                            byte_off=l_off_wc,
                                        )
                                        scf.yield_([])

                    mbar_u32 = arith.addi(smem_base, arith.constant(i32, l_off_mbar))
                    ssv_base_u32 = arith.addi(smem_base, arith.constant(i32, l_off_sv))
                    if_full_tma = scf.IfOp(is_full, has_else=True)
                    with ir.InsertionPoint(if_full_tma.then_block):
                        _ptx_tma_1d_load_2buf(
                            tid_i32,
                            mbar_u32,
                            ssv_base_u32,
                            kr,
                            arith.extsi(i64, first),
                            chunk * (2 if key_u16 else 4),
                            i16 if key_u16 else i32,
                        )
                        _zero_swc()
                        gpu_d.barrier()
                        _ptx_mbar_wait_parity(mbar_u32, 0)
                        scf.yield_([])
                    with ir.InsertionPoint(if_full_tma.else_block):
                        _zero_swc()
                        c_blk_ld = arith.constant(i32, block)
                        size_ld = arith.subi(pc, first)
                        ld_loop = scf.WhileOp([i32], [tid_i32])
                        ldb = ld_loop.before.blocks.append(i32)
                        with ir.InsertionPoint(ldb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.slt, ldb.arguments[0], size_ld),
                                [ldb.arguments[0]],
                            )
                        lda = ld_loop.after.blocks.append(i32)
                        with ir.InsertionPoint(lda):
                            loc_s = lda.arguments[0]
                            g_s = arith.addi(first, loc_s)
                            rk_s = memref_d.load(kr, [arith.index_cast(idx_ty, g_s)])
                            sk_a = _smem_addr_u32(smem_base, loc_s, key_shift)
                            if key_u16:
                                _ptx_st_shared_u16_from_i32(
                                    arith.extui(i32, rk_s), sk_a, byte_off=l_off_sv
                                )
                            else:
                                _ptx_st_shared_i32(rk_s, sk_a, byte_off=l_off_sv)
                            scf.yield_([arith.addi(loc_s, c_blk_ld)])
                        gpu_d.barrier()
                        scf.yield_([])

                    # 2. Rolled r=0..7 warp multisplit ranking reading keys from TMA-populated s_sv.
                    warp_loc_lane = arith.addi(
                        arith.muli(warp_i32, arith.constant(i32, items * 32)), lane_i32
                    )
                    warp_g_lane = arith.addi(first, warp_loc_lane)
                    below = _ptx_lanemask_lt()
                    swc_warp_base = _smem_addr_u32(smem_base, warp_rad_i32, 1)
                    c8_i32 = arith.constant(i32, 8)
                    c24_i32 = arith.constant(i32, 24)
                    c32_i32 = arith.constant(i32, 32)
                    c_items_i32 = _inline_ptx(
                        "mov.b32 $0, $1;",
                        arith.constant(i32, items),
                        result_types=i32,
                        has_side_effects=False,
                    )

                    def _dig_from_key(kv_v: ir.Value) -> ir.Value:
                        if const_shift == 0:
                            return arith.andi(kv_v, c_mask_i32)
                        return arith.andi(arith.shrui(kv_v, c_shift), c_mask_i32)

                    r_loop = scf.WhileOp([i32, i32, i32], [c0_i32, c0_i32, c0_i32])
                    rb = r_loop.before.blocks.append(i32, i32, i32)
                    with ir.InsertionPoint(rb):
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.slt, rb.arguments[0], c_items_i32),
                            list(rb.arguments),
                        )
                    ra = r_loop.after.blocks.append(i32, i32, i32)
                    with ir.InsertionPoint(ra):
                        r_i, rk0, rk1 = ra.arguments
                        r_off = arith.shli(r_i, arith.constant(i32, 5))  # r * 32
                        i_r = arith.addi(warp_g_lane, r_off)
                        w_loc = arith.addi(warp_loc_lane, r_off)
                        dig_ok = arith.cmpi(arith.CmpIPredicate.slt, i_r, pc)
                        if_ldk = scf.IfOp(dig_ok, [i32], has_else=True)
                        with ir.InsertionPoint(if_ldk.then_block):
                            kv_a = _smem_addr_u32(smem_base, w_loc, key_shift)
                            kv_v = (
                                _ptx_ld_shared_u16_as_i32(kv_a, byte_off=l_off_sv)
                                if key_u16
                                else _ptx_ld_shared_i32(kv_a, byte_off=l_off_sv)
                            )
                            scf.yield_([_dig_from_key(kv_v)])
                        with ir.InsertionPoint(if_ldk.else_block):
                            scf.yield_([c_neg1])
                        dig_r = if_ldk.results[0]

                        peers = _inline_ptx(
                            "match.any.sync.b32 $0, $1, 0xffffffff;",
                            dig_r,
                            result_types=i32,
                            has_side_effects=True,
                            convergent=True,
                        )
                        lt_mask = arith.andi(peers, below)
                        wc_addr = _smem_addr_u32(swc_warp_base, dig_r, 1)
                        if_rk = scf.IfOp(dig_ok, [i32, i32], has_else=True)
                        with ir.InsertionPoint(if_rk.then_block):
                            lt_cnt = _ptx_popc(lt_mask)
                            wc_cur = _ptx_ld_shared_u16_as_i32(wc_addr, byte_off=l_off_wc)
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
                            new_wc = arith.addi(wc_cur_r, _ptx_popc(peers))
                            _ptx_st_shared_u16_from_i32(new_wc, wc_addr, byte_off=l_off_wc)
                            scf.yield_([])
                        _warp_barrier()

                        # Push 8-bit rank_r into MSB of 64-bit shift register (rk1:rk0).
                        nxt_rk0 = arith.ori(arith.shrui(rk0, c8_i32), arith.shli(rk1, c24_i32))
                        nxt_rk1 = arith.ori(arith.shrui(rk1, c8_i32), arith.shli(rank_r, c24_i32))
                        scf.yield_([arith.addi(r_i, c1_i32), nxt_rk0, nxt_rk1])
                    rk0_fin, rk1_fin = r_loop.results[1], r_loop.results[2]
                    gpu_d.barrier()

                    # 3. Sum per-warp counts & publish local aggregate (or inclusive for part 0)
                    #    early so subsequent partitions can poll while we run the dual scan.
                    smem_tid_u16 = _smem_addr_u32(smem_base, tid_i32, 1)
                    smem_tid_u32 = _smem_addr_u32(smem_base, tid_i32, 2)
                    gh_base_i32 = (
                        arith.constant(i32, const_pass * radix_r)
                        if const_pass is not None
                        else arith.muli(p_val, c_rad_i32)
                    )
                    c_flag_agg = arith.constant(i32, 0x40000000)
                    c_flag_inc = arith.constant(i32, -0x80000000)
                    c_payload_mask = arith.constant(i32, 0x3FFFFFFF)
                    c2_i32 = arith.constant(i32, 2)
                    c30_i32 = arith.constant(i32, 30)
                    is_part0 = arith.cmpi(arith.CmpIPredicate.eq, part_i32, c0_i32)
                    pass_ts_base = (
                        arith.constant(i64, const_pass * pass_stride)
                        if const_pass is not None
                        else arith.muli(arith.extsi(i64, p_val), arith.constant(i64, pass_stride))
                    )
                    row_stride_i64 = arith.constant(i64, radix_r)
                    my_ts_off = arith.addi(
                        pass_ts_base,
                        arith.addi(
                            arith.muli(arith.extsi(i64, part_i32), row_stride_i64),
                            arith.extsi(i64, tid_i32),
                        ),
                    )
                    pub_tag = arith.select(is_part0, c_flag_inc, c_flag_agg)

                    def _sum_and_publish() -> tuple[ir.Value, ir.Value]:
                        w_step = arith.constant(i32, radix_r * 2)
                        w_end = arith.addi(smem_tid_u16, arith.constant(i32, warps * radix_r * 2))
                        w_loop = scf.WhileOp([i32, i32], [smem_tid_u16, c0_i32])
                        wb = w_loop.before.blocks.append(i32, i32)
                        with ir.InsertionPoint(wb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.ne, wb.arguments[0], w_end),
                                list(wb.arguments),
                            )
                        wa = w_loop.after.blocks.append(i32, i32)
                        with ir.InsertionPoint(wa):
                            w_addr, tot_w = wa.arguments
                            p_w = _ptx_ld_shared_u16_as_i32(w_addr, byte_off=l_off_wc)
                            _ptx_st_shared_u16_from_i32(tot_w, w_addr, byte_off=l_off_wc)
                            scf.yield_([arith.addi(w_addr, w_step), arith.addi(tot_w, p_w)])
                        tot_w = w_loop.results[1]
                        _ptx_st_global_relaxed_u32(arith.ori(pub_tag, tot_w), tsr, my_ts_off)
                        dt_v = memref_d.load(
                            metar, [arith.index_cast(idx_ty, arith.addi(gh_base_i32, tid_i32))]
                        )
                        return tot_w, dt_v

                    if in_rad is not None:
                        if_tot = scf.IfOp(in_rad, [i32, i32], has_else=True)
                        with ir.InsertionPoint(if_tot.then_block):
                            scf.yield_(list(_sum_and_publish()))
                        with ir.InsertionPoint(if_tot.else_block):
                            scf.yield_([c0_i32, c0_i32])
                        val_blk, val_dt = if_tot.results[0], if_tot.results[1]
                    else:
                        val_blk, val_dt = _sum_and_publish()

                    # 4. Dual exclusive scan + decoupled lookback -> s_bo & s_om.
                    pref_b, pref_o = _mlir_dual_exclusive_scan_256_u32(
                        val_blk, val_dt, smem_base, lane_i32, warp_i32, byte_off=l_off_scan
                    )

                    def _lookback_and_store() -> None:
                        _ptx_st_shared_u16_from_i32(pref_b, smem_tid_u16, byte_off=l_off_bo)
                        if_p0 = scf.IfOp(is_part0, [i32], has_else=True)
                        with ir.InsertionPoint(if_p0.then_block):
                            scf.yield_([c0_i32])
                        with ir.InsertionPoint(if_p0.else_block):
                            init_lb_off = arith.subi(my_ts_off, row_stride_i64)
                            lb_loop = scf.WhileOp(
                                [i1, i64, i32], [arith.constant(i1, 1), init_lb_off, c0_i32]
                            )
                            lb_before = lb_loop.before.blocks.append(i1, i64, i32)
                            with ir.InsertionPoint(lb_before):
                                scf.condition(lb_before.arguments[0], list(lb_before.arguments))
                            lb_after = lb_loop.after.blocks.append(i1, i64, i32)
                            with ir.InsertionPoint(lb_after):
                                _, cur_lb_off, cur_excl = lb_after.arguments
                                word = _ptx_ld_global_relaxed_u32(tsr, cur_lb_off)
                                flag = arith.shrui(word, c30_i32)
                                payload = arith.andi(word, c_payload_mask)
                                is_ready = arith.cmpi(arith.CmpIPredicate.ne, flag, c0_i32)
                                is_inc = arith.cmpi(arith.CmpIPredicate.eq, flag, c2_i32)
                                next_excl = arith.select(
                                    is_ready, arith.addi(cur_excl, payload), cur_excl
                                )
                                next_lb_off = arith.select(
                                    is_ready, arith.subi(cur_lb_off, row_stride_i64), cur_lb_off
                                )
                                cont = arith.xori(is_inc, arith.constant(i1, 1))
                                scf.yield_([cont, next_lb_off, next_excl])
                            excl_v = lb_loop.results[2]
                            _ptx_st_global_relaxed_u32(
                                arith.ori(c_flag_inc, arith.addi(excl_v, val_blk)), tsr, my_ts_off
                            )
                            scf.yield_([excl_v])
                        om_val = arith.subi(arith.addi(pref_o, if_p0.results[0]), pref_b)
                        _ptx_st_shared_i32(om_val, smem_tid_u32, byte_off=l_off_om)

                    if in_rad is not None:
                        if_so = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_so.then_block):
                            _lookback_and_store()
                            scf.yield_([])
                    else:
                        _lookback_and_store()
                    gpu_d.barrier()

                    # 5A. Rolled r=0..7: read cached keys from s_sv, pop ranks from (rk1:rk0),
                    #     stage sorted keys to s_sk[slot], push 11-bit slots into (sl3:sl2:sl1:sl0).
                    c_ff_i32 = arith.constant(i32, 0xFF)
                    s5a_loop = scf.WhileOp(
                        [i32, i32, i32, i32, i32, i32, i32],
                        [c0_i32, rk0_fin, rk1_fin, c0_i32, c0_i32, c0_i32, c0_i32],
                    )
                    s5ab = s5a_loop.before.blocks.append(i32, i32, i32, i32, i32, i32, i32)
                    with ir.InsertionPoint(s5ab):
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.slt, s5ab.arguments[0], c_items_i32),
                            list(s5ab.arguments),
                        )
                    s5aa = s5a_loop.after.blocks.append(i32, i32, i32, i32, i32, i32, i32)
                    with ir.InsertionPoint(s5aa):
                        r_i, rk0, rk1, sl0, sl1, sl2, sl3 = s5aa.arguments
                        r_off = arith.shli(r_i, arith.constant(i32, 5))
                        i_r = arith.addi(warp_g_lane, r_off)
                        w_loc = arith.addi(warp_loc_lane, r_off)
                        rk_r = arith.andi(rk0, c_ff_i32)
                        if_st_k = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, i_r, pc), [i32], has_else=True
                        )
                        with ir.InsertionPoint(if_st_k.then_block):
                            kv_a = _smem_addr_u32(smem_base, w_loc, key_shift)
                            kv_v = (
                                _ptx_ld_shared_u16_as_i32(kv_a, byte_off=l_off_sv)
                                if key_u16
                                else _ptx_ld_shared_i32(kv_a, byte_off=l_off_sv)
                            )
                            dig_r = _dig_from_key(kv_v)
                            slot = arith.addi(
                                arith.addi(
                                    _ptx_ld_shared_u16_as_i32(
                                        _smem_addr_u32(smem_base, dig_r, 1), byte_off=l_off_bo
                                    ),
                                    _ptx_ld_shared_u16_as_i32(
                                        _smem_addr_u32(swc_warp_base, dig_r, 1), byte_off=l_off_wc
                                    ),
                                ),
                                rk_r,
                            )
                            sk_a = _smem_addr_u32(smem_base, slot, sk_shift)
                            st_val = kv_v if write_keys else dig_r
                            if sk_u16:
                                _ptx_st_shared_u16_from_i32(st_val, sk_a, byte_off=l_off_sk)
                            else:
                                _ptx_st_shared_i32(st_val, sk_a, byte_off=l_off_sk)
                            scf.yield_([slot])
                        with ir.InsertionPoint(if_st_k.else_block):
                            scf.yield_([c0_i32])
                        slot_r = if_st_k.results[0]
                        nxt_rk0 = arith.ori(arith.shrui(rk0, c8_i32), arith.shli(rk1, c24_i32))
                        nxt_rk1 = arith.shrui(rk1, c8_i32)
                        nxt_sl0 = arith.ori(arith.shrui(sl0, c16_i32), arith.shli(sl1, c16_i32))
                        nxt_sl1 = arith.ori(arith.shrui(sl1, c16_i32), arith.shli(sl2, c16_i32))
                        nxt_sl2 = arith.ori(arith.shrui(sl2, c16_i32), arith.shli(sl3, c16_i32))
                        nxt_sl3 = arith.ori(arith.shrui(sl3, c16_i32), arith.shli(slot_r, c16_i32))
                        scf.yield_(
                            [
                                arith.addi(r_i, c1_i32),
                                nxt_rk0,
                                nxt_rk1,
                                nxt_sl0,
                                nxt_sl1,
                                nxt_sl2,
                                nxt_sl3,
                            ]
                        )
                    sl0_f, sl1_f, sl2_f, sl3_f = s5a_loop.results[3:7]
                    gpu_d.barrier()  # s_sv reads complete; safe to write sorted values into s_sv.

                    # 5B. Stage sorted values into s_sv (4-wide parallel LDG.E on full partitions!).
                    if is_iota_pass:
                        i_end = arith.minsi(
                            arith.addi(warp_g_lane, arith.constant(i32, items * 32)), pc
                        )
                        s5b_loop = scf.WhileOp(
                            [i32, i32, i32, i32, i32],
                            [warp_g_lane, sl0_f, sl1_f, sl2_f, sl3_f],
                        )
                        s5bb = s5b_loop.before.blocks.append(i32, i32, i32, i32, i32)
                        with ir.InsertionPoint(s5bb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.slt, s5bb.arguments[0], i_end),
                                list(s5bb.arguments),
                            )
                        s5ba = s5b_loop.after.blocks.append(i32, i32, i32, i32, i32)
                        with ir.InsertionPoint(s5ba):
                            i_r, sl0, sl1, sl2, sl3 = s5ba.arguments
                            sl_r = arith.andi(sl0, c_ffff)
                            _ptx_st_shared_i32(
                                i_r,
                                _smem_addr_u32(smem_base, sl_r, 2),
                                byte_off=l_off_sv,
                            )
                            nxt_sl0 = arith.ori(arith.shrui(sl0, c16_i32), arith.shli(sl1, c16_i32))
                            nxt_sl1 = arith.ori(arith.shrui(sl1, c16_i32), arith.shli(sl2, c16_i32))
                            nxt_sl2 = arith.ori(arith.shrui(sl2, c16_i32), arith.shli(sl3, c16_i32))
                            nxt_sl3 = arith.shrui(sl3, c16_i32)
                            scf.yield_(
                                [arith.addi(i_r, c32_i32), nxt_sl0, nxt_sl1, nxt_sl2, nxt_sl3]
                            )
                    else:
                        assert vr is not None
                        if_full_v = scf.IfOp(is_full, has_else=True)
                        with ir.InsertionPoint(if_full_v.then_block):
                            c2_rt = _inline_ptx(
                                "mov.b32 $0, $1;",
                                arith.constant(i32, 2),
                                result_types=i32,
                                has_side_effects=False,
                            )
                            c128_i32 = arith.constant(i32, 128)
                            h_loop = scf.WhileOp(
                                [i32, i32, i32, i32, i32, i32],
                                [c0_i32, warp_g_lane, sl0_f, sl1_f, sl2_f, sl3_f],
                            )
                            hb = h_loop.before.blocks.append(i32, i32, i32, i32, i32, i32)
                            with ir.InsertionPoint(hb):
                                scf.condition(
                                    arith.cmpi(arith.CmpIPredicate.slt, hb.arguments[0], c2_rt),
                                    list(hb.arguments),
                                )
                            ha = h_loop.after.blocks.append(i32, i32, i32, i32, i32, i32)
                            with ir.InsertionPoint(ha):
                                hi, ibase, s0, s1, s2, s3 = ha.arguments
                                v0 = memref_d.load(vr, [arith.index_cast(idx_ty, ibase)])
                                v1 = memref_d.load(
                                    vr, [arith.index_cast(idx_ty, arith.addi(ibase, c32_i32))]
                                )
                                v2 = memref_d.load(
                                    vr,
                                    [
                                        arith.index_cast(
                                            idx_ty, arith.addi(ibase, arith.constant(i32, 64))
                                        )
                                    ],
                                )
                                v3 = memref_d.load(
                                    vr,
                                    [
                                        arith.index_cast(
                                            idx_ty, arith.addi(ibase, arith.constant(i32, 96))
                                        )
                                    ],
                                )
                                _ptx_st_shared_i32(
                                    v0,
                                    _smem_addr_u32(smem_base, arith.andi(s0, c_ffff), 2),
                                    byte_off=l_off_sv,
                                )
                                _ptx_st_shared_i32(
                                    v1,
                                    _smem_addr_u32(smem_base, arith.shrui(s0, c16_i32), 2),
                                    byte_off=l_off_sv,
                                )
                                _ptx_st_shared_i32(
                                    v2,
                                    _smem_addr_u32(smem_base, arith.andi(s1, c_ffff), 2),
                                    byte_off=l_off_sv,
                                )
                                _ptx_st_shared_i32(
                                    v3,
                                    _smem_addr_u32(smem_base, arith.shrui(s1, c16_i32), 2),
                                    byte_off=l_off_sv,
                                )
                                scf.yield_(
                                    [
                                        arith.addi(hi, c1_i32),
                                        arith.addi(ibase, c128_i32),
                                        s2,
                                        s3,
                                        c0_i32,
                                        c0_i32,
                                    ]
                                )
                            scf.yield_([])
                        with ir.InsertionPoint(if_full_v.else_block):
                            i_end = arith.minsi(
                                arith.addi(warp_g_lane, arith.constant(i32, items * 32)), pc
                            )
                            s5b_loop = scf.WhileOp(
                                [i32, i32, i32, i32, i32],
                                [warp_g_lane, sl0_f, sl1_f, sl2_f, sl3_f],
                            )
                            s5bb = s5b_loop.before.blocks.append(i32, i32, i32, i32, i32)
                            with ir.InsertionPoint(s5bb):
                                scf.condition(
                                    arith.cmpi(arith.CmpIPredicate.slt, s5bb.arguments[0], i_end),
                                    list(s5bb.arguments),
                                )
                            s5ba = s5b_loop.after.blocks.append(i32, i32, i32, i32, i32)
                            with ir.InsertionPoint(s5ba):
                                i_r, sl0, sl1, sl2, sl3 = s5ba.arguments
                                sl_r = arith.andi(sl0, c_ffff)
                                val_r = memref_d.load(vr, [arith.index_cast(idx_ty, i_r)])
                                _ptx_st_shared_i32(
                                    val_r,
                                    _smem_addr_u32(smem_base, sl_r, 2),
                                    byte_off=l_off_sv,
                                )
                                nxt_sl0 = arith.ori(
                                    arith.shrui(sl0, c16_i32), arith.shli(sl1, c16_i32)
                                )
                                nxt_sl1 = arith.ori(
                                    arith.shrui(sl1, c16_i32), arith.shli(sl2, c16_i32)
                                )
                                nxt_sl2 = arith.ori(
                                    arith.shrui(sl2, c16_i32), arith.shli(sl3, c16_i32)
                                )
                                nxt_sl3 = arith.shrui(sl3, c16_i32)
                                scf.yield_(
                                    [arith.addi(i_r, c32_i32), nxt_sl0, nxt_sl1, nxt_sl2, nxt_sl3]
                                )
                            scf.yield_([])
                    gpu_d.barrier()

                    # 6. Coalesced GMEM scatter (rolled loop eliminates 7 hoisted slot regs).
                    size = arith.minsi(arith.subi(pc, first), arith.constant(i32, chunk))
                    c_blk = arith.constant(i32, block)
                    s6_loop = scf.WhileOp([i32], [tid_i32])
                    s6_b = s6_loop.before.blocks.append(i32)
                    with ir.InsertionPoint(s6_b):
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.slt, s6_b.arguments[0], size),
                            [s6_b.arguments[0]],
                        )
                    s6_a = s6_loop.after.blocks.append(i32)
                    with ir.InsertionPoint(s6_a):
                        slot = s6_a.arguments[0]
                        sk_a = _smem_addr_u32(smem_base, slot, sk_shift)
                        sv_a = _smem_addr_u32(smem_base, slot, 2)
                        key_v = (
                            _ptx_ld_shared_u16_as_i32(sk_a, byte_off=l_off_sk)
                            if sk_u16
                            else _ptx_ld_shared_i32(sk_a, byte_off=l_off_sk)
                        )
                        val_v = _ptx_ld_shared_i32(sv_a, byte_off=l_off_sv)
                        if not write_keys:
                            dig_w = key_v
                        elif const_shift == 0:
                            dig_w = arith.andi(key_v, c_mask_i32)
                        else:
                            dig_w = arith.andi(arith.shrui(key_v, c_shift), c_mask_i32)
                        pos = arith.addi(
                            _ptx_ld_shared_i32(
                                _smem_addr_u32(smem_base, dig_w, 2), byte_off=l_off_om
                            ),
                            slot,
                        )
                        pos_idx = arith.index_cast(idx_ty, pos)
                        if write_keys:
                            assert kout is not None
                            memref_d.store(
                                arith.trunci(i16, key_v) if key_u16 else key_v,
                                kout,
                                [pos_idx],
                            )
                        memref_d.store(val_v, vout, [pos_idx])
                        scf.yield_([arith.addi(slot, c_blk)])

                    if part_ctx is not None:
                        if_t0n = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                        with ir.InsertionPoint(if_t0n.then_block):
                            if_inv = scf.IfOp(is_full)
                            with ir.InsertionPoint(if_inv.then_block):
                                _inline_ptx(
                                    "mbarrier.inval.shared::cta.b64 [$0];",
                                    mbar_u32,
                                    has_side_effects=True,
                                )
                                scf.yield_([])
                            pid_nxt = _ptx_atom_global_add_u32(metar, tc_off, c1_i32)
                            _ptx_st_shared_i32(pid_nxt, smem_base, byte_off=l_off_part)
                            scf.yield_([])
                        gpu_d.barrier()
                        scf.yield_([_ptx_ld_shared_i32(smem_base, byte_off=l_off_part)])
                        part_ctx.__exit__(None, None, None)
                    scf.yield_([])

            _run_os_scatter(*mgpu_args)

        return mgpu_call(
            kernel,
            out_shape=tuple(out_shapes_list),
            grid=(scatter_grid,),
            input_output_aliases=aliases,
            uninit_outputs=True,
            scratch_types=(plgpu.SMEM((l_smem_u32,), jnp.int32),),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )

    mhist_fn = _make_multi_hist_fn()
    scatter_cache: dict[tuple[bool, bool, int | None], object] = {}

    def _get_scatter(is_iota_pass: bool, write_keys: bool, const_pass: int | None):
        key = (is_iota_pass, write_keys, const_pass)
        fn = scatter_cache.get(key)
        if fn is None:
            fn = _make_os_scatter_fn(
                is_iota_pass=is_iota_pass,
                write_keys=write_keys,
                const_pass=const_pass,
            )
            scatter_cache[key] = fn
        return fn

    meta_init = jnp.zeros((total_meta,), jnp.int32)
    meta, ts = mhist_fn(tile_keys, pc_arr, meta_init)

    k_cur, v_cur = tile_keys, flatten_ids
    k_alt = jax.lax.empty((alloc_pairs,), key_dtype)
    v_alt = jax.lax.empty((alloc_pairs,), jnp.int32)

    # Unroll across the small fixed pass count (1..4) so XLA emits a single CUDA Graph
    # for the entire step with zero per-pass while-loop D2H syncs and zero buffer copies.
    for p in range(n_passes):
        is_iota = implicit_iota_vals and (p == 0)
        write_k = return_keys or (p < n_passes - 1)
        const_p = p if (is_iota or not write_k) else None
        sfn = _get_scatter(is_iota, write_k, const_p)
        call_args: list[Array] = [k_cur]
        if not is_iota:
            call_args.append(v_cur)
        if write_k:
            call_args.append(k_alt)
        call_args.extend([v_alt, meta, ts, pc_arr])
        if const_p is None:
            call_args.append(jnp.asarray(p, dtype=jnp.int32).reshape(1))
        out = sfn(*call_args)
        out = vary_like(out, *call_args)
        if write_k:
            k_new, v_new, meta, ts = out
            k_cur, k_alt = k_new, k_cur
            v_cur, v_alt = v_new, v_cur
        else:
            v_new, meta, ts = out
            v_cur, v_alt = v_new, v_cur
    return k_cur, v_cur
