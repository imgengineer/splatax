# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU warp/block scan primitives for radix sort."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    memref as memref_d,
    scf,
)

from ..constants import MAX_ISECTS
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, inline_mgpu
from ._ptx import (
    _inline_ptx,
    _ptx_ld_global_v4_i32,
    _ptx_ld_shared_i32,
    _ptx_shfl_idx_i32,
    _ptx_st_global_v4_i32,
    _ptx_st_shared_i32,
    _smem_addr_u32,
)


def _digit_plan(num_tiles: int) -> tuple[int, int]:
    """(passes, digit_bits) for keys below ``num_tiles``; up to 8 bits per pass."""
    bits = max(1, (num_tiles - 1).bit_length())
    passes = -(-bits // 8)
    return passes, -(-bits // passes)


def _mlir_held_add(a: ir.Value, b: ir.Value) -> ir.Value:
    """Sum of two numbers up to ``MAX_ISECTS + 1``, held at that number."""
    i32 = ir.IntegerType.get_signless(32)
    return arith.minui(arith.addi(a, b), arith.constant(i32, MAX_ISECTS + 1))


def _mlir_warp_scan_inc(
    val_i32: ir.Value,
    lane_i32: ir.Value,
    levels: int = 5,
    add: Callable[[ir.Value, ir.Value], ir.Value] = arith.addi,
) -> ir.Value:
    i32 = ir.IntegerType.get_signless(32)
    inc = val_i32
    for level in range(levels):
        delta = 1 << level
        nbr = _inline_ptx(
            f"shfl.sync.up.b32 $0, $1, {delta}, 0, 0xffffffff;",
            inc,
            result_types=i32,
            has_side_effects=True,
            convergent=True,
        )
        ge = arith.cmpi(arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta))
        inc = arith.select(ge, add(inc, nbr), inc)
    return inc


def _warp_sum_i32(value: ir.Value) -> ir.Value:
    return _inline_ptx(
        "redux.sync.add.u32 $0, $1, 0xffffffff;",
        value,
        result_types=ir.IntegerType.get_signless(32),
        has_side_effects=True,
        convergent=True,
    )


def _mlir_exclusive_scan_256(
    val_i32: ir.Value,
    shared_smem: ir.Value,
    lane_i32: ir.Value,
    warp_i32: ir.Value,
    *,
    trailing_barrier: bool = True,
) -> tuple[ir.Value, ir.Value]:
    """256-thread (8-warp) block exclusive prefix sum; returns ``(prefix, total)``."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    c0_i32 = arith.constant(i32, 0)
    c8_i32 = arith.constant(i32, 8)
    c31_i32 = arith.constant(i32, 31)

    inc = _mlir_warp_scan_inc(val_i32, lane_i32, 5)
    warp_idx = arith.index_cast(idx_ty, warp_i32)
    if_l31 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c31_i32))
    with ir.InsertionPoint(if_l31.then_block):
        memref_d.store(inc, shared_smem, [warp_idx])
        scf.yield_([])
    gpu_d.barrier()

    # Read the eight warp sums without overwriting them. Lane i contributes
    # warp i's count to the carry only when i precedes the current warp.
    src = arith.index_cast(idx_ty, arith.andi(lane_i32, arith.constant(i32, 7)))
    value = memref_d.load(shared_smem, [src])
    before = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, warp_i32)
    valid = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, c8_i32)
    base = _warp_sum_i32(arith.select(before, value, c0_i32))
    total = _warp_sum_i32(arith.select(valid, value, c0_i32))
    prefix = arith.subi(arith.addi(base, inc), val_i32)
    if trailing_barrier:
        gpu_d.barrier()
    return prefix, total


def _mlir_held_exclusive_scan_256(
    value: ir.Value, s_scan: ir.Value, lane: ir.Value, warp: ir.Value
) -> tuple[ir.Value, ir.Value]:
    """:func:`_mlir_exclusive_scan_256` with :func:`_mlir_held_add`, so without subtractions."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    c0, c1, c7 = (arith.constant(i32, x) for x in (0, 1, 7))
    inc = _mlir_warp_scan_inc(value, lane, 5, _mlir_held_add)
    if_last = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane, arith.constant(i32, 31)))
    with ir.InsertionPoint(if_last.then_block):
        memref_d.store(inc, s_scan, [arith.index_cast(idx_ty, warp)])
        scf.yield_([])
    gpu_d.barrier()

    sums = memref_d.load(s_scan, [arith.index_cast(idx_ty, arith.andi(lane, c7))])
    sums = _mlir_warp_scan_inc(sums, lane, 3, _mlir_held_add)
    total = _ptx_shfl_idx_i32(sums, c7)
    base = _ptx_shfl_idx_i32(sums, arith.maxsi(arith.subi(warp, c1), c0))
    base = arith.select(arith.cmpi(arith.CmpIPredicate.eq, warp, c0), c0, base)
    before = _ptx_shfl_idx_i32(inc, arith.maxsi(arith.subi(lane, c1), c0))
    before = arith.select(arith.cmpi(arith.CmpIPredicate.eq, lane, c0), c0, before)
    gpu_d.barrier()
    return _mlir_held_add(base, before), total


def _mlir_dual_exclusive_scan_256(
    val_a: ir.Value,
    val_b: ir.Value,
    s_scan: ir.Value,
    lane_i32: ir.Value,
    warp_i32: ir.Value,
) -> tuple[ir.Value, ir.Value]:
    """Two 256-thread exclusive scans sharing one barrier and 16 int32 scratch slots."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    c0_i32 = arith.constant(i32, 0)
    c8_idx = arith.constant(idx_ty, 8)
    c31_i32 = arith.constant(i32, 31)

    inc_a = _mlir_warp_scan_inc(val_a, lane_i32, 5)
    inc_b = _mlir_warp_scan_inc(val_b, lane_i32, 5)
    warp_idx = arith.index_cast(idx_ty, warp_i32)
    if_l31 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c31_i32))
    with ir.InsertionPoint(if_l31.then_block):
        memref_d.store(inc_a, s_scan, [warp_idx])
        memref_d.store(inc_b, s_scan, [arith.addi(c8_idx, warp_idx)])
        scf.yield_([])
    gpu_d.barrier()

    # The eight sums stay read-only until the scatter barrier. In each
    # warp only lanes below its warp index contribute to the carry.
    src = arith.index_cast(idx_ty, arith.andi(lane_i32, arith.constant(i32, 7)))
    before = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, warp_i32)
    wa = memref_d.load(s_scan, [src])
    wb = memref_d.load(s_scan, [arith.addi(c8_idx, src)])
    base_a = _warp_sum_i32(arith.select(before, wa, c0_i32))
    base_b = _warp_sum_i32(arith.select(before, wb, c0_i32))
    return arith.subi(arith.addi(base_a, inc_a), val_a), arith.subi(
        arith.addi(base_b, inc_b), val_b
    )


def _mlir_dual_exclusive_scan_256_u32(
    val_a: ir.Value,
    val_b: ir.Value,
    sscan_base: ir.Value,
    lane_i32: ir.Value,
    warp_i32: ir.Value,
    *,
    byte_off: int = 0,
) -> tuple[ir.Value, ir.Value]:
    """Two 256-thread exclusive scans using a 32-bit packed SMEM base (no 64-bit memref)."""
    i32 = ir.IntegerType.get_signless(32)
    c0_i32 = arith.constant(i32, 0)
    c31_i32 = arith.constant(i32, 31)

    inc_a = _mlir_warp_scan_inc(val_a, lane_i32, 5)
    inc_b = _mlir_warp_scan_inc(val_b, lane_i32, 5)
    if_l31 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c31_i32))
    with ir.InsertionPoint(if_l31.then_block):
        w_addr = _smem_addr_u32(sscan_base, warp_i32, 2)
        _ptx_st_shared_i32(inc_a, w_addr, byte_off=byte_off)
        _ptx_st_shared_i32(inc_b, w_addr, byte_off=byte_off + 32)
        scf.yield_([])
    gpu_d.barrier()

    src = arith.andi(lane_i32, arith.constant(i32, 7))
    before = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, warp_i32)
    s_addr = _smem_addr_u32(sscan_base, src, 2)
    wa = _ptx_ld_shared_i32(s_addr, byte_off=byte_off)
    wb = _ptx_ld_shared_i32(s_addr, byte_off=byte_off + 32)
    base_a = _warp_sum_i32(arith.select(before, wa, c0_i32))
    base_b = _warp_sum_i32(arith.select(before, wb, c0_i32))
    return arith.subi(arith.addi(base_a, inc_a), val_a), arith.subi(
        arith.addi(base_b, inc_b), val_b
    )


def _scan_block_sums_pallas(
    blk_arr: Array,
    eff_n_arr: Array,
    n_entries: int,
    chunk: int,
    capacity: int | None = None,
    num_zeros: int = 0,
) -> tuple[Array, ...]:
    """Single-CTA 4-wide v4 in-place exclusive prefix sum over block totals (zero XLA cumsum).

    The sums are held as in :func:`~splatax._src.kernel_utils._hold_isect_offsets`. Also returns the
    total, and the total or ``capacity``, whichever is smaller. With ``num_zeros``, an array of as
    many zeros comes last.
    """
    block = 256
    warps = block // 32
    arr_len = int(blk_arr.shape[0])  # n_blocks + 1

    def kernel(a_in_ref, n_ref, a_out_ref, tot_out_ref, stored_out_ref, *rest):
        del a_in_ref
        *zeros_ref, s_scan_ref = rest

        @inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RW,
                _REF_WO,
                _REF_WO,
                _REF_RW,
                *(_REF_WO for _ in zeros_ref),
            ),
            return_type=(),
        )
        def _run_sbs(ctx, nr, ar, tr, sr, sscan, *zeros):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_idx = arith.constant(idx_ty, 0)
            c0_i32 = arith.constant(i32, 0)
            c2_i32 = arith.constant(i32, 2)
            c3_i32 = arith.constant(i32, 3)
            c_step = arith.constant(i32, block * 4)

            eff_n = arith.minsi(
                arith.maxsi(memref_d.load(nr, [c0_idx]), c0_i32), arith.constant(i32, n_entries)
            )
            n_blks = arith.divui(
                arith.addi(eff_n, arith.constant(i32, chunk - 1)), arith.constant(i32, chunk)
            )

            w_op = scf.WhileOp([i32, i32], [c0_i32, c0_i32])
            wb = w_op.before.blocks.append(i32, i32)
            wa = w_op.after.blocks.append(i32, i32)
            with ir.InsertionPoint(wb):
                scf.ConditionOp(
                    arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], n_blks),
                    list(wb.arguments),
                )
            with ir.InsertionPoint(wa):
                st_v, carry_v = wa.arguments
                b_v = arith.addi(st_v, arith.shli(tid_i32, c2_i32))
                full_v4 = arith.cmpi(arith.CmpIPredicate.slt, arith.addi(b_v, c3_i32), n_blks)
                b_i64 = arith.extsi(i64, b_v)
                if_ld = scf.IfOp(full_v4, [i32, i32, i32, i32], has_else=True)
                with ir.InsertionPoint(if_ld.then_block):
                    v0, v1, v2, v3 = _ptx_ld_global_v4_i32(ar, b_i64)
                    scf.yield_([v0, v1, v2, v3])
                with ir.InsertionPoint(if_ld.else_block):
                    vs = []
                    for k in range(4):
                        bk = b_v if k == 0 else arith.addi(b_v, arith.constant(i32, k))
                        if_k = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, bk, n_blks), [i32], has_else=True
                        )
                        with ir.InsertionPoint(if_k.then_block):
                            scf.yield_([memref_d.load(ar, [arith.index_cast(idx_ty, bk)])])
                        with ir.InsertionPoint(if_k.else_block):
                            scf.yield_([c0_i32])
                        vs.append(if_k.results[0])
                    scf.yield_(vs)
                v0, v1, v2, v3 = (
                    arith.minui(v, arith.constant(i32, MAX_ISECTS + 1)) for v in if_ld.results
                )
                sum4 = _mlir_held_add(_mlir_held_add(v0, v1), _mlir_held_add(v2, v3))
                pref, tot = _mlir_held_exclusive_scan_256(sum4, sscan, lane_i32, warp_i32)
                p0 = _mlir_held_add(carry_v, pref)
                p1 = _mlir_held_add(p0, v0)
                p2 = _mlir_held_add(p1, v1)
                p3 = _mlir_held_add(p2, v2)
                if_st = scf.IfOp(full_v4, has_else=True)
                with ir.InsertionPoint(if_st.then_block):
                    _ptx_st_global_v4_i32(p0, p1, p2, p3, ar, b_i64)
                    scf.yield_([])
                with ir.InsertionPoint(if_st.else_block):
                    for k, pk in enumerate((p0, p1, p2)):
                        bk = b_v if k == 0 else arith.addi(b_v, arith.constant(i32, k))
                        if_sk = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, bk, n_blks))
                        with ir.InsertionPoint(if_sk.then_block):
                            memref_d.store(pk, ar, [arith.index_cast(idx_ty, bk)])
                            scf.yield_([])
                    scf.yield_([])
                scf.yield_([arith.addi(st_v, c_step), _mlir_held_add(carry_v, tot)])

            for zr in zeros:
                for start in range(0, num_zeros, block):
                    z_i32 = arith.addi(tid_i32, arith.constant(i32, start))
                    in_z = arith.cmpi(
                        arith.CmpIPredicate.slt, z_i32, arith.constant(i32, num_zeros)
                    )
                    if_z = scf.IfOp(in_z)
                    with ir.InsertionPoint(if_z.then_block):
                        memref_d.store(c0_i32, zr, [arith.index_cast(idx_ty, z_i32)])
                        scf.yield_([])

            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                tot_all = w_op.results[1]
                memref_d.store(tot_all, tr, [c0_idx])
                limit = arith.constant(i32, MAX_ISECTS + 1 if capacity is None else capacity)
                memref_d.store(arith.minsi(tot_all, limit), sr, [c0_idx])
                memref_d.store(tot_all, ar, [arith.index_cast(idx_ty, n_blks)])
                scf.yield_([])

        _run_sbs(n_ref, a_out_ref, tot_out_ref, stored_out_ref, s_scan_ref, *zeros_ref)

    zeros_shape = [jax.ShapeDtypeStruct((num_zeros,), jnp.int32)] if num_zeros else []
    blk_offs, total_1, stored_1, *zeros = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((arr_len,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
            *zeros_shape,
        ),
        grid=(1,),
        input_output_aliases={0: 0},
        uninit_outputs=True,
        scratch_types=(plgpu.SMEM((warps,), jnp.int32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(blk_arr, eff_n_arr)
    return blk_offs, total_1[0], stored_1[0], *zeros
