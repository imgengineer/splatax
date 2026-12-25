# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared sparse-tile CuTe DSL decoding helpers."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute

_LOG2E: float = 1.4426950408889634


@cute.jit
def _decode_active_tile_pits(
    tile_pixel_mask: cute.Tensor,
    at_idx: int,
    tid: int,
    s_wcnt: cute.Tensor,  # [8] i32
    s_pits: cute.Tensor,  # [256] i32
    tile_size: cutlass.Constexpr,
    n_words: cutlass.Constexpr,
    word_bits: cutlass.Constexpr,
):
    """Compact active pixel indices within a tile (<=256 bits) via ballot+popc (2 barriers)."""
    max_bits: cutlass.Constexpr = tile_size * tile_size
    is_set = cutlass.Int32(0)
    if tid < max_bits:
        w_i = tid // word_bits
        b_i = tid - w_i * word_bits
        word = tile_pixel_mask[at_idx * n_words + w_i]
        if cutlass.const_expr(word_bits == 64):
            bit = (word >> cutlass.Uint64(b_i)) & cutlass.Uint64(1)
            if bit != cutlass.Uint64(0):
                is_set = cutlass.Int32(1)
        else:
            bit = (word >> cutlass.Uint32(b_i)) & cutlass.Uint32(1)
            if bit != cutlass.Uint32(0):
                is_set = cutlass.Int32(1)

    warp = tid >> 5
    lane = tid & 31
    mask_u = cutlass.Uint32(cute.arch.vote_ballot_sync(is_set != 0))
    lane_rank = cutlass.Int32(cute.arch.popc(mask_u & cute.arch.lanemask_lt()))
    warp_cnt = cutlass.Int32(cute.arch.popc(mask_u))

    s_pits[tid] = cutlass.Int32(0)
    if lane == 0:
        s_wcnt[warp] = warp_cnt
    cute.arch.sync_threads()

    base = cutlass.Int32(0)
    for w_i in cutlass.range_constexpr(8):
        if w_i < warp:
            base = base + s_wcnt[w_i]
    if is_set != 0:
        s_pits[base + lane_rank] = tid
    cute.arch.sync_threads()
