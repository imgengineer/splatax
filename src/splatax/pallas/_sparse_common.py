# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared sparse-tile MLIR decoding helpers for Pallas sparse ops."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    memref as memref_d,
    scf,
)

from ._mgpu import (
    _ptx_popc,
    _ptx_vote_ballot,
)

_NEG_LOG2E: float = -1.4426950408889634


def _tpm_to_u32(tile_pixel_mask: Array) -> tuple[Array, int]:
    """View a ``uint32`` or ``uint64`` tile pixel bitmask as flat ``uint32`` words."""
    if tile_pixel_mask.dtype == jnp.uint64:
        return (
            jax.lax.bitcast_convert_type(tile_pixel_mask, jnp.uint32).reshape(-1),
            int(tile_pixel_mask.shape[-1]) * 2,
        )
    return tile_pixel_mask.astype(jnp.uint32).reshape(-1), int(tile_pixel_mask.shape[-1])


def _mlir_decode_active_tile_pits(
    tpm_u32_ir: ir.Value,
    at_idx_i32: ir.Value,
    tid_i32: ir.Value,
    tid_idx: ir.Value,
    warp_i32: ir.Value,
    warp_idx: ir.Value,
    lane_i32: ir.Value,
    s_wcnt_ir: ir.Value,
    s_pits_ir: ir.Value,
    *,
    tile_size: int,
    n_words_u32: int,
) -> None:
    """Compact active pixel indices within a tile (<=256 bits) into ``s_pits`` (2 CTA barriers).

    Zero-initializes ``s_pits`` before scattering so duplicate sparse pixels deterministically
    resolve overflow slots to 0 (matching Pure JAX ``argmax`` and CuTe).
    """
    idx_ty = ir.IndexType.get()
    i1 = ir.IntegerType.get_signless(1)
    i32 = ir.IntegerType.get_signless(32)
    c0_i1 = arith.constant(i1, 0)
    c0_i32 = arith.constant(i32, 0)
    c1_i32 = arith.constant(i32, 1)
    max_bits = tile_size * tile_size

    if max_bits == 256:
        w_i = arith.shrui(tid_i32, arith.constant(i32, 5))
        b_i = arith.andi(tid_i32, arith.constant(i32, 31))
        w_off = arith.addi(arith.muli(at_idx_i32, arith.constant(i32, n_words_u32)), w_i)
        word = memref_d.load(tpm_u32_ir, [arith.index_cast(idx_ty, w_off)])
        bit = arith.andi(arith.shrui(word, b_i), c1_i32)
        is_set = arith.cmpi(arith.CmpIPredicate.ne, bit, c0_i32)
    else:
        in_bits = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, max_bits))
        if_bit = scf.IfOp(in_bits, [i1], has_else=True)
        with ir.InsertionPoint(if_bit.then_block):
            w_i = arith.shrui(tid_i32, arith.constant(i32, 5))
            b_i = arith.andi(tid_i32, arith.constant(i32, 31))
            w_off = arith.addi(arith.muli(at_idx_i32, arith.constant(i32, n_words_u32)), w_i)
            word = memref_d.load(tpm_u32_ir, [arith.index_cast(idx_ty, w_off)])
            bit = arith.andi(arith.shrui(word, b_i), c1_i32)
            scf.yield_([arith.cmpi(arith.CmpIPredicate.ne, bit, c0_i32)])
        with ir.InsertionPoint(if_bit.else_block):
            scf.yield_([c0_i1])
        is_set = if_bit.results[0]

    mask_u = _ptx_vote_ballot(is_set)
    lanemask_lt = arith.subi(arith.shli(c1_i32, lane_i32), c1_i32)
    lane_rank = _ptx_popc(arith.andi(mask_u, lanemask_lt))
    warp_cnt = _ptx_popc(mask_u)

    memref_d.store(c0_i32, s_pits_ir, [tid_idx])
    if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32))
    with ir.InsertionPoint(if_l0.then_block):
        memref_d.store(warp_cnt, s_wcnt_ir, [warp_idx])
        scf.yield_([])
    gpu_d.barrier()

    base = c0_i32
    for w_i in range(8):
        w_val = memref_d.load(s_wcnt_ir, [arith.constant(idx_ty, w_i)])
        lt_w = arith.cmpi(arith.CmpIPredicate.slt, arith.constant(i32, w_i), warp_i32)
        base = arith.select(lt_w, arith.addi(base, w_val), base)
    if_set = scf.IfOp(is_set)
    with ir.InsertionPoint(if_set.then_block):
        dst = arith.index_cast(idx_ty, arith.addi(base, lane_rank))
        memref_d.store(tid_i32, s_pits_ir, [dst])
        scf.yield_([])
    gpu_d.barrier()
