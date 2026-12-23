# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Stable radix sort of the emitted (tile, Gaussian) pairs by tile.

The pair arena has a fixed capacity, but only its first pair_count entries
hold pairs. XLA's radix sort always sorts the whole arena; these kernels sort
only the pairs, so the cost follows the scene instead of the capacity. Each
pass is a stable counting sort by one digit of the tile key, least
significant first:

1. per-block digit histograms;
2. for every digit, an exclusive scan of its counts over the blocks;
3. per block, a stable rank of every pair among the pairs with its digit
   (warps rank their consecutive pairs with match.any), staged in shared
   memory in sorted order so that each digit's run is written contiguously.

A single reusable radix-pass ``cutlass_call`` (parameterized by a device
``shift_buf`` scalar) is compiled once per ``(capacity, dtype, digit_bits)``
and shared across all passes so capacity bucket changes never recompile
duplicate per-pass PTXAS binaries. Entries past pair_count are neither read
nor written.
"""

import functools

import chex
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op
from cutlass.memory import SmemAllocator

from .._backend_utils import _hold_isect_offsets
from ._common import _ld_global_v4_i32, _st_global_v4_i32

_THREADS = 256
_WARPS = _THREADS // 32
_ITEMS = 8  # pairs per thread
_BLOCK_PAIRS = _THREADS * _ITEMS
_WARP_ROUNDS = _ITEMS  # each warp ranks _WARP_ROUNDS consecutive groups of 32 pairs


def digit_plan(num_tiles: int) -> tuple[int, int]:
    """(passes, digit bits) for keys below num_tiles; digits have at most 8 bits."""
    bits = max(1, (num_tiles - 1).bit_length())
    passes = -(-bits // 8)
    return passes, -(-bits // passes)


@cute.jit
def _pair_count(pair_count, max_pairs):
    return cute.min(cute.max(pair_count[0], 0), max_pairs)


@cute.kernel
def _histogram(
    keys: cute.Tensor,
    pair_count: cute.Tensor,
    shift_buf: cute.Tensor,
    histograms: cute.Tensor,
    max_pairs: int,
    hist_stride: int,
    grid_size: int,
    digit_bits: cutlass.Constexpr,
):
    """histograms[digit * hist_stride + block]: the block's pairs with that digit."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    radix = 1 << digit_bits
    u_mask = cutlass.Uint32(radix - 1)
    counters = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout(radix))
    count = _pair_count(pair_count, max_pairs)
    active_blocks = (count + _BLOCK_PAIRS - 1) // _BLOCK_PAIRS
    if bidx < active_blocks:
        u_shift = cutlass.Uint32(shift_buf[0])
        is_u16: cutlass.Constexpr = keys.element_type in (cutlass.Uint16, cutlass.Int16)
        use_v4: cutlass.Constexpr = keys.element_type in (cutlass.Uint32, cutlass.Int32)
        block = bidx
        while block < active_blocks:
            first = block * _BLOCK_PAIRS
            if tid < radix:
                counters[tid] = cutlass.Int32(0)
            cute.arch.sync_threads()

            if is_u16 and first + _BLOCK_PAIRS <= count:
                for k in cutlass.range_constexpr(_ITEMS // 8):
                    w0, w1, w2, w3 = _ld_global_v4_i32(
                        keys.iterator + first + (k * _THREADS + tid) * 8
                    )
                    for wv in (w0, w1, w2, w3):
                        wu = cutlass.Uint32(wv)
                        d0 = cutlass.Int32(((wu & cutlass.Uint32(0xFFFF)) >> u_shift) & u_mask)
                        d1 = cutlass.Int32(((wu >> cutlass.Uint32(16)) >> u_shift) & u_mask)
                        cute.arch.atomic_add(counters.iterator + d0, cutlass.Int32(1))
                        cute.arch.atomic_add(counters.iterator + d1, cutlass.Int32(1))
            elif use_v4 and first + _BLOCK_PAIRS <= count:
                for k in cutlass.range_constexpr(_ITEMS // 4):
                    k0, k1, k2, k3 = _ld_global_v4_i32(
                        keys.iterator + first + (k * _THREADS + tid) * 4
                    )
                    for kv in (k0, k1, k2, k3):
                        digit = cutlass.Int32((cutlass.Uint32(kv) >> u_shift) & u_mask)
                        cute.arch.atomic_add(counters.iterator + digit, cutlass.Int32(1))
            else:
                for k in cutlass.range_constexpr(_ITEMS):
                    i = first + k * _THREADS + tid
                    if i < count:
                        ku = cutlass.Uint32(keys[i])
                        if cutlass.const_expr(is_u16):
                            ku = ku & cutlass.Uint32(0xFFFF)
                        digit = cutlass.Int32((ku >> u_shift) & u_mask)
                        cute.arch.atomic_add(counters.iterator + digit, cutlass.Int32(1))

            cute.arch.sync_threads()
            if tid < radix:
                histograms[tid * hist_stride + block] = counters[tid]
            block += grid_size


@cute.jit
def _exclusive_scan(value, shared):
    """Block-wide exclusive scan of one value per thread; returns (prefix, total)."""
    tid, _, _ = cute.arch.thread_idx()
    lane, warp = tid & 31, tid >> 5
    inclusive = value
    for level in cutlass.range_constexpr(5):
        neighbor = cute.arch.shuffle_sync_up(inclusive, 1 << level)
        if lane >= (1 << level):
            inclusive += neighbor
    if lane == 31:
        shared[warp] = inclusive
    cute.arch.sync_threads()
    if warp == 0:
        warp_total = cutlass.Int32(0)
        if lane < _WARPS:
            warp_total = shared[lane]
        warp_inclusive = warp_total
        for level in cutlass.range_constexpr(3):
            neighbor = cute.arch.shuffle_sync_up(warp_inclusive, 1 << level)
            if lane >= (1 << level):
                warp_inclusive += neighbor
        if lane < _WARPS:
            shared[lane] = warp_inclusive - warp_total
        if lane == _WARPS - 1:
            shared[_WARPS] = warp_inclusive
    cute.arch.sync_threads()
    prefix = shared[warp] + inclusive - value
    total = shared[_WARPS]
    return prefix, total


@cute.jit
def _exclusive_scan_2(val0, val1, shared0, shared1):
    """Fused block-wide exclusive scan of two values per thread using two CTA barriers."""
    tid, _, _ = cute.arch.thread_idx()
    lane, warp = tid & 31, tid >> 5
    inc0 = val0
    inc1 = val1
    for level in cutlass.range_constexpr(5):
        n0 = cute.arch.shuffle_sync_up(inc0, 1 << level)
        n1 = cute.arch.shuffle_sync_up(inc1, 1 << level)
        if lane >= (1 << level):
            inc0 += n0
            inc1 += n1
    if lane == 31:
        shared0[warp] = inc0
        shared1[warp] = inc1
    cute.arch.sync_threads()
    if warp == 0:
        wt0 = cutlass.Int32(0)
        wt1 = cutlass.Int32(0)
        if lane < _WARPS:
            wt0 = shared0[lane]
            wt1 = shared1[lane]
        wi0 = wt0
        wi1 = wt1
        for level in cutlass.range_constexpr(3):
            n0 = cute.arch.shuffle_sync_up(wi0, 1 << level)
            n1 = cute.arch.shuffle_sync_up(wi1, 1 << level)
            if lane >= (1 << level):
                wi0 += n0
                wi1 += n1
        if lane < _WARPS:
            shared0[lane] = wi0 - wt0
            shared1[lane] = wi1 - wt1
    cute.arch.sync_threads()
    return shared0[warp] + inc0 - val0, shared1[warp] + inc1 - val1


@cute.kernel
def _scan_blocks(
    histograms: cute.Tensor,
    pair_count: cute.Tensor,
    digit_totals: cute.Tensor,
    max_pairs: int,
    hist_stride: int,
):
    """Per digit (one block each): 4-wide vectorized exclusive prefix over blocks, in place."""
    tid, _, _ = cute.arch.thread_idx()
    digit, _, _ = cute.arch.block_idx()
    shared = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout(_WARPS + 1))
    count = _pair_count(pair_count, max_pairs)
    blocks = (count + _BLOCK_PAIRS - 1) // _BLOCK_PAIRS
    row_base = digit * hist_stride
    carry = cutlass.Int32(0)
    start = cutlass.Int32(0)
    while start < blocks:
        b = start + tid * 4
        v0 = cutlass.Int32(0)
        v1 = cutlass.Int32(0)
        v2 = cutlass.Int32(0)
        v3 = cutlass.Int32(0)
        full_v4 = b + 3 < blocks
        if full_v4:
            v0, v1, v2, v3 = _ld_global_v4_i32(histograms.iterator + row_base + b)
        else:
            if b < blocks:
                v0 = histograms[row_base + b]
            if b + 1 < blocks:
                v1 = histograms[row_base + b + 1]
            if b + 2 < blocks:
                v2 = histograms[row_base + b + 2]
        prefix, total = _exclusive_scan(v0 + v1 + v2 + v3, shared)
        p0 = carry + prefix
        p1 = p0 + v0
        p2 = p1 + v1
        p3 = p2 + v2
        if full_v4:
            _st_global_v4_i32(histograms.iterator + row_base + b, p0, p1, p2, p3)
        else:
            if b < blocks:
                histograms[row_base + b] = p0
            if b + 1 < blocks:
                histograms[row_base + b + 1] = p1
            if b + 2 < blocks:
                histograms[row_base + b + 2] = p2
        carry += total
        start += _THREADS * 4
        if start < blocks:
            cute.arch.sync_threads()
    if tid == 0:
        digit_totals[digit] = carry


@cute.kernel
def _scatter(
    keys: cute.Tensor,
    values: cute.Tensor,
    sorted_keys: cute.Tensor,
    sorted_values: cute.Tensor,
    pair_count: cute.Tensor,
    shift_buf: cute.Tensor,
    histograms: cute.Tensor,
    digit_totals: cute.Tensor,
    max_pairs: int,
    hist_stride: int,
    grid_size: int,
    digit_bits: cutlass.Constexpr,
    implicit_iota: cutlass.Constexpr,
):
    """Write the block's pairs to their stable positions for this digit."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane, warp = tid & 31, tid >> 5
    radix = 1 << digit_bits
    u_mask = cutlass.Uint32(radix - 1)
    n_wc: cutlass.Constexpr = _WARPS * radix
    smem = SmemAllocator()
    shared = smem.allocate_tensor(cutlass.Int32, cute.make_layout(_WARPS + 1))
    shared_out = smem.allocate_tensor(cutlass.Int32, cute.make_layout(_WARPS + 1))
    warp_counts = smem.allocate_tensor(cutlass.Uint16, cute.make_layout(n_wc), byte_alignment=16)
    block_offsets = smem.allocate_tensor(cutlass.Int32, cute.make_layout(radix))
    out_minus_blk = smem.allocate_tensor(cutlass.Int32, cute.make_layout(radix))
    staged_keys = smem.allocate_tensor(
        keys.element_type, cute.make_layout(_BLOCK_PAIRS), byte_alignment=16
    )
    staged_values = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout(_BLOCK_PAIRS), byte_alignment=16
    )
    count = _pair_count(pair_count, max_pairs)
    active_blocks = (count + _BLOCK_PAIRS - 1) // _BLOCK_PAIRS
    if bidx < active_blocks:
        u_shift = cutlass.Uint32(shift_buf[0])
        own_keys = cute.make_rmem_tensor(_WARP_ROUNDS, keys.element_type)
        own_values = cute.make_rmem_tensor(_WARP_ROUNDS, cutlass.Int32)
        digits = cute.make_rmem_tensor(_WARP_ROUNDS, cutlass.Int32)
        ranks = cute.make_rmem_tensor(_WARP_ROUNDS, cutlass.Int32)
        below = cute.arch.lanemask_lt()
        w_off = warp * radix
        is_u16: cutlass.Constexpr = keys.element_type in (cutlass.Uint16, cutlass.Int16)

        block = bidx
        while block < active_blocks:
            first = block * _BLOCK_PAIRS
            for idx in cutlass.range_constexpr((n_wc + _THREADS - 1) // _THREADS):
                pos = idx * _THREADS + tid
                if pos < n_wc:
                    warp_counts[pos] = cutlass.Uint16(0)
            cute.arch.sync_threads()

            for r in cutlass.range_constexpr(_WARP_ROUNDS):
                i = first + (warp * _WARP_ROUNDS + r) * 32 + lane
                digit = cutlass.Int32(-1)
                if i < count:
                    k_val = keys[i]
                    own_keys[r] = k_val
                    own_values[r] = i if cutlass.const_expr(implicit_iota) else values[i]
                    ku = cutlass.Uint32(k_val)
                    if cutlass.const_expr(is_u16):
                        ku = ku & cutlass.Uint32(0xFFFF)
                    digit = cutlass.Int32((ku >> u_shift) & u_mask)
                digits[r] = digit
                peers = cute.arch.match_sync(0xFFFFFFFF, digit, "any")
                rank = cutlass.Int32(0)
                base = cutlass.Int32(0)
                if digit >= 0:
                    base = cutlass.Int32(warp_counts[w_off + digit])
                    rank = base + cutlass.Int32(cute.arch.popc(peers & below))
                ranks[r] = rank
                cute.arch.sync_warp()
                if digit >= 0 and (peers & below) == 0:
                    warp_counts[w_off + digit] = cutlass.Uint16(
                        base + cutlass.Int32(cute.arch.popc(peers))
                    )
                cute.arch.sync_warp()
            cute.arch.sync_threads()

            # Fused scan of warp totals -> block_offsets & digit_totals -> out_minus_blk (radix <= 256).
            total = cutlass.Int32(0)
            glob_tot = cutlass.Int32(0)
            if tid < radix:
                for w in cutlass.range_constexpr(_WARPS):
                    pairs = cutlass.Int32(warp_counts[w * radix + tid])
                    warp_counts[w * radix + tid] = cutlass.Uint16(total)
                    total += pairs
                glob_tot = digit_totals[tid]
            p_blk, p_out = _exclusive_scan_2(total, glob_tot, shared, shared_out)
            if tid < radix:
                block_offsets[tid] = p_blk
                out_minus_blk[tid] = p_out + histograms[tid * hist_stride + block] - p_blk
            cute.arch.sync_threads()

            for r in cutlass.range_constexpr(_WARP_ROUNDS):
                d_r = digits[r]
                if d_r >= 0:
                    slot = block_offsets[d_r] + cutlass.Int32(warp_counts[w_off + d_r]) + ranks[r]
                    staged_keys[slot] = own_keys[r]
                    staged_values[slot] = own_values[r]
            cute.arch.sync_threads()

            size = count - first
            for k in cutlass.range_constexpr(_ITEMS):
                slot = k * _THREADS + tid
                if slot < size:
                    key = staged_keys[slot]
                    ku = cutlass.Uint32(key)
                    if cutlass.const_expr(is_u16):
                        ku = ku & cutlass.Uint32(0xFFFF)
                    d_s = cutlass.Int32((ku >> u_shift) & u_mask)
                    position = out_minus_blk[d_s] + slot
                    sorted_keys[position] = key
                    sorted_values[position] = staged_values[slot]
            block += grid_size


@cute.jit
def launch_radix_pass(
    stream: cuda.CUstream,
    keys: cute.Tensor,
    values: cute.Tensor,
    pair_count: cute.Tensor,
    shift_buf: cute.Tensor,
    sorted_keys: cute.Tensor,
    sorted_values: cute.Tensor,
    histograms: cute.Tensor,
    digit_totals: cute.Tensor,
    *,
    max_pairs: int,
    hist_grid: int,
    scatter_grid: int,
    digit_bits: cutlass.Constexpr,
    implicit_iota: cutlass.Constexpr = False,
):
    """Single stable counting-sort pass on [0..pair_count-1] by the digit at shift_buf[0]."""
    max_blocks = (max_pairs + _BLOCK_PAIRS - 1) // _BLOCK_PAIRS
    hist_stride = (max_blocks + 3) & ~3
    _histogram(
        keys, pair_count, shift_buf, histograms, max_pairs, hist_stride, hist_grid, digit_bits
    ).launch(grid=[hist_grid, 1, 1], block=[_THREADS, 1, 1], stream=stream)
    _scan_blocks(histograms, pair_count, digit_totals, max_pairs, hist_stride).launch(
        grid=[1 << digit_bits, 1, 1], block=[_THREADS, 1, 1], stream=stream
    )
    _scatter(
        keys,
        values,
        sorted_keys,
        sorted_values,
        pair_count,
        shift_buf,
        histograms,
        digit_totals,
        max_pairs,
        hist_stride,
        scatter_grid,
        digit_bits,
        implicit_iota,
    ).launch(grid=[scatter_grid, 1, 1], block=[_THREADS, 1, 1], stream=stream)


@cute.kernel
def _fill_tail_kernel(
    sorted_keys: cute.Tensor,
    sorted_values: cute.Tensor,
    pair_count: cute.Tensor,
    max_pairs: int,
):
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    count = _pair_count(pair_count, max_pairs)
    base = count + block * _THREADS + tid
    if base < max_pairs:
        if cutlass.const_expr(sorted_keys.element_type == cutlass.Int16):
            sorted_keys[base] = cutlass.Int16(-1)
        elif cutlass.const_expr(sorted_keys.element_type == cutlass.Uint16):
            sorted_keys[base] = cutlass.Uint16(0xFFFF)
        else:
            sorted_keys[base] = cutlass.Uint32(0xFFFFFFFF)
        sorted_values[base] = cutlass.Int32(-1)


@cute.jit
def launch_fill_tail(
    stream: cuda.CUstream,
    sorted_keys: cute.Tensor,
    sorted_values: cute.Tensor,
    pair_count: cute.Tensor,
    *,
    max_pairs: int,
):
    """Fill [pair_count, max_pairs) in place via aliased outputs."""
    _fill_tail_kernel(sorted_keys, sorted_values, pair_count, max_pairs).launch(
        grid=[(max_pairs + _THREADS - 1) // _THREADS, 1, 1],
        block=[_THREADS, 1, 1],
        stream=stream,
    )


@functools.lru_cache(maxsize=256)
def _get_radix_pass_call(
    max_pairs: int, key_dtype, val_dtype, digit_bits: int, implicit_iota: bool = False
):
    from cutlass.jax import cutlass_call

    max_blocks = -(-max_pairs // _BLOCK_PAIRS)
    hist_stride = (max_blocks + 3) & ~3
    sm_count = int(getattr(jax.devices()[0], "core_count", 0) or 128)
    hist_grid = min(max_blocks, max(512, 6 * sm_count))
    scatter_grid = min(max_blocks, max(512, 4 * sm_count))
    return cutlass_call(
        launch_radix_pass,
        compile_key=launch_radix_pass,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((max_pairs,), key_dtype),
            jax.ShapeDtypeStruct((max_pairs,), val_dtype),
            jax.ShapeDtypeStruct(((1 << digit_bits) * hist_stride,), jnp.int32),
            jax.ShapeDtypeStruct((1 << digit_bits,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        max_pairs=max_pairs,
        hist_grid=hist_grid,
        scatter_grid=scatter_grid,
        digit_bits=digit_bits,
        implicit_iota=implicit_iota,
    )


@functools.lru_cache(maxsize=256)
def _get_fill_tail_call(max_pairs: int, key_dtype, val_dtype):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_fill_tail,
        compile_key=launch_fill_tail,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((max_pairs,), key_dtype),
            jax.ShapeDtypeStruct((max_pairs,), val_dtype),
        ),
        input_output_aliases={0: 0, 1: 1},
        use_static_tensors=True,
        vmap_method="sequential",
        max_pairs=max_pairs,
    )


def sort_pairs_by_tile(
    tile_ids: chex.Array,
    gaussian_ids: chex.Array,
    pair_count: chex.Array,
    num_tiles: int,
    *,
    fill_tail: bool = False,
) -> tuple[chex.Array, chex.Array]:
    """Stably sort the first pair_count pairs (clamped to the arena) by tile id.

    Tile ids must lie below num_tiles. When ``fill_tail=True``, entries in
    ``[pair_count, max_pairs)`` are filled with ``(0xFFFFFFFF, -1)``.
    """
    max_pairs = int(tile_ids.shape[0])
    if max_pairs == 0:
        return tile_ids, gaussian_ids
    passes, digit_bits = digit_plan(num_tiles)
    pass_call = _get_radix_pass_call(max_pairs, tile_ids.dtype, gaussian_ids.dtype, digit_bits)
    pc = jnp.asarray(pair_count, jnp.int32).reshape(1)
    keys, vals = tile_ids, gaussian_ids
    for p in range(passes):
        shift_buf = jnp.array([p * digit_bits], dtype=jnp.int32)
        keys, vals, _, _ = pass_call(keys, vals, pc, shift_buf)
    if fill_tail:
        fill_call = _get_fill_tail_call(max_pairs, tile_ids.dtype, gaussian_ids.dtype)
        keys, vals = fill_call(keys, vals, pc)
    return keys, vals


# ---------------------------------------------------------------------------
# Visible-only stream compaction + dynamic-count float32 depth radix sort +
# fused counts gather & inclusive scan (eliminates sorting/scanning culled GS).
# ---------------------------------------------------------------------------


@dsl_user_op
def _float_to_sortable_u32(val, *, loc=None, ip=None):
    """Order-preserving IEEE-754 float32 -> uint32 key (canonicalizing -0.0 to +0.0)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .f32 z; .reg .u32 u, m; .reg .pred p; "
            "add.rn.f32 z, $1, 0f00000000; "
            "mov.b32 u, z; "
            "setp.lt.s32 p, u, 0; "
            "selp.u32 m, 0xFFFFFFFF, 0x80000000, p; "
            "xor.b32 $0, u, m; }",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _decode_inline_count(c_raw):
    """Decode raw count or negative 3x3 inline tile bitmask word into its tile count."""
    res = c_raw
    if c_raw < cutlass.Int32(0):
        m = (cutlass.Uint32(c_raw) >> cutlass.Uint32(16)) & cutlass.Uint32(0x1FF)
        res = cutlass.Int32(cute.arch.popc(m))
    return res


@cute.kernel
def _compact_vis_count_kernel(
    counts: cute.Tensor,
    block_vis_offsets: cute.Tensor,
    n_entries: int,
    inline_meta: cutlass.Constexpr = False,
):
    """Pass 1: count visible entries per 2048-element block."""
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    shared = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout(_WARPS + 1))
    first = block * _BLOCK_PAIRS
    base = first + tid * _ITEMS
    c_t = cutlass.Int32(0)
    if first + _BLOCK_PAIRS <= n_entries:
        c0, c1, c2, c3 = _ld_global_v4_i32(counts.iterator + base)
        c4, c5, c6, c7 = _ld_global_v4_i32(counts.iterator + base + 4)
        for cv in (c0, c1, c2, c3, c4, c5, c6, c7):
            if (cv != 0) if cutlass.const_expr(inline_meta) else (cv > 0):
                c_t += 1
    else:
        for k in cutlass.range_constexpr(_ITEMS):
            idx = base + k
            if idx < n_entries:
                cv = counts[idx]
                if (cv != 0) if cutlass.const_expr(inline_meta) else (cv > 0):
                    c_t += 1
    _, total = _exclusive_scan(c_t, shared)
    if tid == 0:
        block_vis_offsets[block] = total


@cute.kernel
def _scan_block_sums_kernel(
    arr: cute.Tensor,
    count_buf: cute.Tensor,
    total_out: cute.Tensor,
    n_entries: int,
):
    """Single-block 4-wide exclusive prefix sum over active blocks of ``arr`` in place."""
    tid, _, _ = cute.arch.thread_idx()
    shared = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout(_WARPS + 1))
    eff_n = _pair_count(count_buf, n_entries)
    n_blocks = (eff_n + _BLOCK_PAIRS - 1) // _BLOCK_PAIRS
    carry = cutlass.Int32(0)
    start = cutlass.Int32(0)
    while start < n_blocks:
        b = start + tid * 4
        v0 = cutlass.Int32(0)
        v1 = cutlass.Int32(0)
        v2 = cutlass.Int32(0)
        v3 = cutlass.Int32(0)
        full_v4 = b + 3 < n_blocks
        if full_v4:
            v0, v1, v2, v3 = _ld_global_v4_i32(arr.iterator + b)
        else:
            if b < n_blocks:
                v0 = arr[b]
            if b + 1 < n_blocks:
                v1 = arr[b + 1]
            if b + 2 < n_blocks:
                v2 = arr[b + 2]
        prefix, total = _exclusive_scan(v0 + v1 + v2 + v3, shared)
        p0 = carry + prefix
        p1 = p0 + v0
        p2 = p1 + v1
        p3 = p2 + v2
        if full_v4:
            _st_global_v4_i32(arr.iterator + b, p0, p1, p2, p3)
        else:
            if b < n_blocks:
                arr[b] = p0
            if b + 1 < n_blocks:
                arr[b + 1] = p1
            if b + 2 < n_blocks:
                arr[b + 2] = p2
        carry += total
        start += _THREADS * 4
        if start < n_blocks:
            cute.arch.sync_threads()
    if tid == 0:
        total_out[0] = carry
        arr[n_blocks] = carry


@cute.kernel
def _compact_vis_scatter_kernel(
    depths: cute.Tensor,
    counts: cute.Tensor,
    block_vis_offsets: cute.Tensor,
    out_keys: cute.Tensor,
    out_ids: cute.Tensor,
    out_vis_ids: cute.Tensor,
    out_vis_cnts: cute.Tensor,
    n_entries: int,
    emit_compact_meta: cutlass.Constexpr,
    inline_meta: cutlass.Constexpr = False,
):
    """Pass 3: SMEM-staged coalesced compaction of visible entries in ascending order.

    When ``emit_compact_meta`` is True, writes only ``out_keys``, ``out_vis_ids`` (orig flat gid),
    and ``out_vis_cnts`` (tile count or packed inline meta); the first radix pass supplies
    implicit ``0..vis_count-1`` compact indices without reading or writing ``out_ids``.
    """
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    smem = SmemAllocator()
    shared = smem.allocate_tensor(cutlass.Int32, cute.make_layout(_WARPS + 1))
    s_keys = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(_BLOCK_PAIRS), byte_alignment=16)
    s_ids = smem.allocate_tensor(cutlass.Int32, cute.make_layout(_BLOCK_PAIRS), byte_alignment=16)
    if cutlass.const_expr(emit_compact_meta):
        s_cnts = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(_BLOCK_PAIRS), byte_alignment=16
        )
    b_start = block_vis_offsets[block]
    b_end = block_vis_offsets[block + 1]
    if b_end > b_start:
        first = block * _BLOCK_PAIRS
        base = first + tid * _ITEMS
        mask = cutlass.Uint32(0)
        c_vals = cute.make_rmem_tensor(_ITEMS, cutlass.Int32)
        if first + _BLOCK_PAIRS <= n_entries:
            c0, c1, c2, c3 = _ld_global_v4_i32(counts.iterator + base)
            c4, c5, c6, c7 = _ld_global_v4_i32(counts.iterator + base + 4)
            if cutlass.const_expr(emit_compact_meta):
                c_vals[0] = c0
                c_vals[1] = c1
                c_vals[2] = c2
                c_vals[3] = c3
                c_vals[4] = c4
                c_vals[5] = c5
                c_vals[6] = c6
                c_vals[7] = c7
            if (c0 != 0) if cutlass.const_expr(inline_meta) else (c0 > 0):
                mask = mask | cutlass.Uint32(1)
            if (c1 != 0) if cutlass.const_expr(inline_meta) else (c1 > 0):
                mask = mask | cutlass.Uint32(2)
            if (c2 != 0) if cutlass.const_expr(inline_meta) else (c2 > 0):
                mask = mask | cutlass.Uint32(4)
            if (c3 != 0) if cutlass.const_expr(inline_meta) else (c3 > 0):
                mask = mask | cutlass.Uint32(8)
            if (c4 != 0) if cutlass.const_expr(inline_meta) else (c4 > 0):
                mask = mask | cutlass.Uint32(16)
            if (c5 != 0) if cutlass.const_expr(inline_meta) else (c5 > 0):
                mask = mask | cutlass.Uint32(32)
            if (c6 != 0) if cutlass.const_expr(inline_meta) else (c6 > 0):
                mask = mask | cutlass.Uint32(64)
            if (c7 != 0) if cutlass.const_expr(inline_meta) else (c7 > 0):
                mask = mask | cutlass.Uint32(128)
        else:
            for k in cutlass.range_constexpr(_ITEMS):
                idx = base + k
                if idx < n_entries:
                    cv = counts[idx]
                    if cutlass.const_expr(emit_compact_meta):
                        c_vals[k] = cv
                    if (cv != 0) if cutlass.const_expr(inline_meta) else (cv > 0):
                        mask = mask | (cutlass.Uint32(1) << cutlass.Uint32(k))
        c_t = cutlass.Int32(cute.arch.popc(mask))
        prefix, _ = _exclusive_scan(c_t, shared)
        if mask != cutlass.Uint32(0):
            l_slot = prefix
            for k in cutlass.range_constexpr(_ITEMS):
                if (mask & (cutlass.Uint32(1) << cutlass.Uint32(k))) != cutlass.Uint32(0):
                    idx = base + k
                    s_keys[l_slot] = _float_to_sortable_u32(depths[idx])
                    s_ids[l_slot] = idx
                    if cutlass.const_expr(emit_compact_meta):
                        s_cnts[l_slot] = c_vals[k]
                    l_slot += 1
        cute.arch.sync_threads()
        n_vis = b_end - b_start
        p = tid
        while p < n_vis:
            dst = b_start + p
            out_keys[dst] = s_keys[p]
            if cutlass.const_expr(emit_compact_meta):
                out_vis_ids[dst] = s_ids[p]
                out_vis_cnts[dst] = s_cnts[p]
            else:
                out_ids[dst] = s_ids[p]
            p += _THREADS


@cute.kernel
def _gather_counts_block_sum_kernel(
    counts: cute.Tensor,
    sorted_ids: cute.Tensor,
    vis_count: cute.Tensor,
    counts_ord: cute.Tensor,
    block_pair_sums: cute.Tensor,
    n_entries: int,
    inline_meta: cutlass.Constexpr = False,
):
    """Gather counts[sorted_ids[j]] for j < vis_count and compute per-block pair sums."""
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    vis_n = _pair_count(vis_count, n_entries)
    first = block * _BLOCK_PAIRS
    if first < vis_n:
        shared = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout(_WARPS + 1))
        base = first + tid * _ITEMS
        s_t = cutlass.Int32(0)
        if first + _BLOCK_PAIRS <= vis_n:
            g0, g1, g2, g3 = _ld_global_v4_i32(sorted_ids.iterator + base)
            g4, g5, g6, g7 = _ld_global_v4_i32(sorted_ids.iterator + base + 4)
            v0 = counts[g0]
            v1 = counts[g1]
            v2 = counts[g2]
            v3 = counts[g3]
            v4 = counts[g4]
            v5 = counts[g5]
            v6 = counts[g6]
            v7 = counts[g7]
            _st_global_v4_i32(counts_ord.iterator + base, v0, v1, v2, v3)
            _st_global_v4_i32(counts_ord.iterator + base + 4, v4, v5, v6, v7)
            if cutlass.const_expr(inline_meta):
                s_t = (
                    _decode_inline_count(v0)
                    + _decode_inline_count(v1)
                    + _decode_inline_count(v2)
                    + _decode_inline_count(v3)
                    + _decode_inline_count(v4)
                    + _decode_inline_count(v5)
                    + _decode_inline_count(v6)
                    + _decode_inline_count(v7)
                )
            else:
                s_t = v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7
        else:
            for k in cutlass.range_constexpr(_ITEMS):
                idx = base + k
                if idx < vis_n:
                    v = counts[sorted_ids[idx]]
                    counts_ord[idx] = v
                    s_t += _decode_inline_count(v) if cutlass.const_expr(inline_meta) else v
        _, total = _exclusive_scan(s_t, shared)
        if tid == 0:
            block_pair_sums[block] = total


@cute.kernel
def _scan_counts_ord_kernel(
    counts_ord: cute.Tensor,
    block_pair_sums: cute.Tensor,
    vis_count: cute.Tensor,
    end_offsets_ord: cute.Tensor,
    n_entries: int,
    inline_meta: cutlass.Constexpr = False,
):
    """Compute inclusive prefix sum end_offsets_ord[j] for j < vis_count."""
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    vis_n = _pair_count(vis_count, n_entries)
    first = block * _BLOCK_PAIRS
    if first < vis_n:
        shared = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout(_WARPS + 1))
        b_off = block_pair_sums[block]
        base = first + tid * _ITEMS
        if first + _BLOCK_PAIRS <= vis_n:
            r0, r1, r2, r3 = _ld_global_v4_i32(counts_ord.iterator + base)
            r4, r5, r6, r7 = _ld_global_v4_i32(counts_ord.iterator + base + 4)
            v0 = _decode_inline_count(r0) if cutlass.const_expr(inline_meta) else r0
            v1 = _decode_inline_count(r1) if cutlass.const_expr(inline_meta) else r1
            v2 = _decode_inline_count(r2) if cutlass.const_expr(inline_meta) else r2
            v3 = _decode_inline_count(r3) if cutlass.const_expr(inline_meta) else r3
            v4 = _decode_inline_count(r4) if cutlass.const_expr(inline_meta) else r4
            v5 = _decode_inline_count(r5) if cutlass.const_expr(inline_meta) else r5
            v6 = _decode_inline_count(r6) if cutlass.const_expr(inline_meta) else r6
            v7 = _decode_inline_count(r7) if cutlass.const_expr(inline_meta) else r7
            prefix, _ = _exclusive_scan(v0 + v1 + v2 + v3 + v4 + v5 + v6 + v7, shared)
            p0 = b_off + prefix + v0
            p1 = p0 + v1
            p2 = p1 + v2
            p3 = p2 + v3
            p4 = p3 + v4
            p5 = p4 + v5
            p6 = p5 + v6
            p7 = p6 + v7
            _st_global_v4_i32(end_offsets_ord.iterator + base, p0, p1, p2, p3)
            _st_global_v4_i32(end_offsets_ord.iterator + base + 4, p4, p5, p6, p7)
        else:
            vals = cute.make_rmem_tensor(_ITEMS, cutlass.Int32)
            s_t = cutlass.Int32(0)
            for k in cutlass.range_constexpr(_ITEMS):
                idx = base + k
                v = cutlass.Int32(0)
                if idx < vis_n:
                    rv = counts_ord[idx]
                    v = _decode_inline_count(rv) if cutlass.const_expr(inline_meta) else rv
                vals[k] = v
                s_t += v
            prefix, _ = _exclusive_scan(s_t, shared)
            acc = b_off + prefix
            for k in cutlass.range_constexpr(_ITEMS):
                idx = base + k
                if idx < vis_n:
                    acc += vals[k]
                    end_offsets_ord[idx] = acc


@cute.jit
def launch_compact_vis_count(
    stream: cuda.CUstream,
    counts: cute.Tensor,
    block_vis_offsets: cute.Tensor,
    *,
    n_entries: int,
    inline_meta: cutlass.Constexpr = False,
):
    max_blocks = (n_entries + _BLOCK_PAIRS - 1) // _BLOCK_PAIRS
    _compact_vis_count_kernel(counts, block_vis_offsets, n_entries, inline_meta).launch(
        grid=[max_blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream
    )


@cute.jit
def launch_scan_block_sums(
    stream: cuda.CUstream,
    block_sums: cute.Tensor,
    count_buf: cute.Tensor,
    total_out: cute.Tensor,
    *,
    n_entries: int,
):
    """Shared single-block scan (reused by both visible compaction and pair-offset scan)."""
    _scan_block_sums_kernel(block_sums, count_buf, total_out, n_entries).launch(
        grid=[1, 1, 1], block=[_THREADS, 1, 1], stream=stream
    )


@cute.jit
def launch_compact_vis_scatter(
    stream: cuda.CUstream,
    depths: cute.Tensor,
    counts: cute.Tensor,
    block_vis_offsets: cute.Tensor,
    out_keys: cute.Tensor,
    out_ids: cute.Tensor,
    out_vis_ids: cute.Tensor,
    out_vis_cnts: cute.Tensor,
    *,
    n_entries: int,
    emit_compact_meta: cutlass.Constexpr = False,
    inline_meta: cutlass.Constexpr = False,
):
    max_blocks = (n_entries + _BLOCK_PAIRS - 1) // _BLOCK_PAIRS
    _compact_vis_scatter_kernel(
        depths,
        counts,
        block_vis_offsets,
        out_keys,
        out_ids,
        out_vis_ids,
        out_vis_cnts,
        n_entries,
        emit_compact_meta,
        inline_meta,
    ).launch(grid=[max_blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)


@cute.jit
def launch_gather_counts_block_sum(
    stream: cuda.CUstream,
    counts: cute.Tensor,
    order_vis: cute.Tensor,
    vis_count: cute.Tensor,
    counts_ord: cute.Tensor,
    block_pair_sums: cute.Tensor,
    *,
    n_entries: int,
    inline_meta: cutlass.Constexpr = False,
):
    max_blocks = (n_entries + _BLOCK_PAIRS - 1) // _BLOCK_PAIRS
    _gather_counts_block_sum_kernel(
        counts, order_vis, vis_count, counts_ord, block_pair_sums, n_entries, inline_meta
    ).launch(grid=[max_blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)


@cute.jit
def launch_scan_counts_ord(
    stream: cuda.CUstream,
    counts_ord: cute.Tensor,
    block_pair_sums: cute.Tensor,
    vis_count: cute.Tensor,
    end_offsets_ord: cute.Tensor,
    *,
    n_entries: int,
    inline_meta: cutlass.Constexpr = False,
):
    max_blocks = (n_entries + _BLOCK_PAIRS - 1) // _BLOCK_PAIRS
    _scan_counts_ord_kernel(
        counts_ord, block_pair_sums, vis_count, end_offsets_ord, n_entries, inline_meta
    ).launch(grid=[max_blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_compact_vis_count_call(n_entries: int, inline_meta: bool = False):
    from cutlass.jax import cutlass_call

    max_blocks = -(-n_entries // _BLOCK_PAIRS)
    blk_buf_len = ((max_blocks + 1) + 3) & ~3
    return cutlass_call(
        launch_compact_vis_count,
        compile_key=launch_compact_vis_count,
        output_shape_dtype=jax.ShapeDtypeStruct((blk_buf_len,), jnp.int32),
        use_static_tensors=True,
        vmap_method="sequential",
        n_entries=n_entries,
        inline_meta=inline_meta,
    )


@functools.lru_cache(maxsize=256)
def _get_scan_block_sums_call(n_entries: int):
    from cutlass.jax import cutlass_call

    max_blocks = -(-n_entries // _BLOCK_PAIRS)
    blk_buf_len = ((max_blocks + 1) + 3) & ~3
    return cutlass_call(
        launch_scan_block_sums,
        compile_key=launch_scan_block_sums,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((blk_buf_len,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        ),
        input_output_aliases={0: 0},
        use_static_tensors=True,
        vmap_method="sequential",
        n_entries=n_entries,
    )


@functools.lru_cache(maxsize=256)
def _get_compact_vis_scatter_call(
    n_entries: int, emit_compact_meta: bool = False, inline_meta: bool = False
):
    from cutlass.jax import cutlass_call

    ids_len = 1 if emit_compact_meta else n_entries
    meta_len = n_entries if emit_compact_meta else 1
    return cutlass_call(
        launch_compact_vis_scatter,
        compile_key=launch_compact_vis_scatter,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_entries,), jnp.uint32),
            jax.ShapeDtypeStruct((ids_len,), jnp.int32),
            jax.ShapeDtypeStruct((meta_len,), jnp.int32),
            jax.ShapeDtypeStruct((meta_len,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_entries=n_entries,
        emit_compact_meta=emit_compact_meta,
        inline_meta=inline_meta,
    )


@functools.lru_cache(maxsize=256)
def _get_gather_counts_block_sum_call(n_entries: int, inline_meta: bool = False):
    from cutlass.jax import cutlass_call

    max_blocks = -(-n_entries // _BLOCK_PAIRS)
    blk_buf_len = ((max_blocks + 1) + 3) & ~3
    return cutlass_call(
        launch_gather_counts_block_sum,
        compile_key=launch_gather_counts_block_sum,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((n_entries,), jnp.int32),
            jax.ShapeDtypeStruct((blk_buf_len,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_entries=n_entries,
        inline_meta=inline_meta,
    )


@functools.lru_cache(maxsize=256)
def _get_scan_counts_ord_call(n_entries: int, inline_meta: bool = False):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_scan_counts_ord,
        compile_key=launch_scan_counts_ord,
        output_shape_dtype=jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        use_static_tensors=True,
        vmap_method="sequential",
        n_entries=n_entries,
        inline_meta=inline_meta,
    )


def compact_sort_scan_by_depth(
    depths: chex.Array,
    counts: chex.Array,
    *,
    return_compact_vis: bool = False,
    inline_meta: bool = False,
):
    """Compact visible entries, stably depth-sort only visible rows, and scan ``counts_ord``."""
    n_entries = int(depths.shape[0])
    scan_blocks = _get_scan_block_sums_call(n_entries)

    # 1. Deterministic visible stream compaction -> (keys, order_vis) [0..vis_count-1]
    blk_vis = _get_compact_vis_count_call(n_entries, inline_meta)(counts)
    blk_vis, vis_count = scan_blocks(blk_vis, jnp.array([n_entries], dtype=jnp.int32))
    keys, order_vis, vis_ids, vis_cnts = _get_compact_vis_scatter_call(
        n_entries, return_compact_vis, inline_meta
    )(depths, counts, blk_vis)

    # 2. 4-pass 8-bit dynamic-count stable radix sort on [0..vis_count-1]
    radix_pass = _get_radix_pass_call(n_entries, jnp.uint32, jnp.int32, 8)
    if return_compact_vis:
        radix_pass0 = _get_radix_pass_call(n_entries, jnp.uint32, jnp.int32, 8, implicit_iota=True)
        keys, order_vis, _, _ = radix_pass0(
            keys, order_vis, vis_count, jnp.array([0], dtype=jnp.int32)
        )
        start_p = 1
    else:
        start_p = 0
    for p in range(start_p, 4):
        shift_buf = jnp.array([p * 8], dtype=jnp.int32)
        keys, order_vis, _, _ = radix_pass(keys, order_vis, vis_count, shift_buf)

    # 3. Fused gather counts[order_vis] + inclusive scan on [0..vis_count-1]
    cnt_src = vis_cnts if return_compact_vis else counts
    counts_ord, blk_pairs = _get_gather_counts_block_sum_call(n_entries, inline_meta)(
        cnt_src, order_vis, vis_count
    )
    blk_pairs, _ = scan_blocks(blk_pairs, vis_count)
    blk_pairs = _hold_isect_offsets(blk_pairs)
    pair_count = blk_pairs[-(-vis_count // _BLOCK_PAIRS)]
    end_offsets_ord = _get_scan_counts_ord_call(n_entries, inline_meta)(
        counts_ord, blk_pairs, vis_count
    )
    if return_compact_vis:
        return order_vis, counts_ord, end_offsets_ord, vis_count, pair_count, vis_ids
    return order_vis, counts_ord, end_offsets_ord, vis_count, pair_count
