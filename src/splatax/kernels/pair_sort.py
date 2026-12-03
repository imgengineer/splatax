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

Entries past pair_count are neither read nor written.
"""

import functools

import chex
import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator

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
    histograms: cute.Tensor,
    max_pairs: int,
    hist_stride: int,
    shift: cutlass.Constexpr,
    digit_bits: cutlass.Constexpr,
):
    """histograms[digit * hist_stride + block]: the block's pairs with that digit."""
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    radix = 1 << digit_bits
    mask = radix - 1
    counters = SmemAllocator().allocate_tensor(cutlass.Int32, cute.make_layout(radix))
    count = _pair_count(pair_count, max_pairs)
    first = block * _BLOCK_PAIRS
    if first < count:
        if tid < radix:
            counters[tid] = cutlass.Int32(0)
        cute.arch.sync_threads()

        is_u16: cutlass.Constexpr = keys.element_type in (cutlass.Uint16, cutlass.Int16)
        use_v4: cutlass.Constexpr = keys.element_type in (cutlass.Uint32, cutlass.Int32)
        if is_u16 and first + _BLOCK_PAIRS <= count:
            for k in cutlass.range_constexpr(_ITEMS // 8):
                w0, w1, w2, w3 = _ld_global_v4_i32(keys.iterator + first + (k * _THREADS + tid) * 8)
                for wv in (w0, w1, w2, w3):
                    wu = cutlass.Uint32(wv)
                    d0 = (cutlass.Int32(wu & cutlass.Uint32(0xFFFF)) >> shift) & mask
                    d1 = (cutlass.Int32(wu >> cutlass.Uint32(16)) >> shift) & mask
                    cute.arch.atomic_add(counters.iterator + d0, cutlass.Int32(1))
                    cute.arch.atomic_add(counters.iterator + d1, cutlass.Int32(1))
        elif use_v4 and first + _BLOCK_PAIRS <= count:
            for k in cutlass.range_constexpr(_ITEMS // 4):
                k0, k1, k2, k3 = _ld_global_v4_i32(keys.iterator + first + (k * _THREADS + tid) * 4)
                for kv in (k0, k1, k2, k3):
                    digit = (cutlass.Int32(cutlass.Uint32(kv)) >> shift) & mask
                    cute.arch.atomic_add(counters.iterator + digit, cutlass.Int32(1))
        else:
            for k in cutlass.range_constexpr(_ITEMS):
                i = first + k * _THREADS + tid
                if i < count:
                    ku = cutlass.Uint32(keys[i])
                    if cutlass.const_expr(is_u16):
                        ku = ku & cutlass.Uint32(0xFFFF)
                    digit = (cutlass.Int32(ku) >> shift) & mask
                    cute.arch.atomic_add(counters.iterator + digit, cutlass.Int32(1))

        cute.arch.sync_threads()
        if tid < radix:
            histograms[tid * hist_stride + block] = counters[tid]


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
    histograms: cute.Tensor,
    digit_totals: cute.Tensor,
    max_pairs: int,
    hist_stride: int,
    shift: cutlass.Constexpr,
    digit_bits: cutlass.Constexpr,
):
    """Write the block's pairs to their stable positions for this digit."""
    tid, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    lane, warp = tid & 31, tid >> 5
    radix = 1 << digit_bits
    mask = radix - 1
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
    first = block * _BLOCK_PAIRS
    if first < count:
        for idx in cutlass.range_constexpr((n_wc + _THREADS - 1) // _THREADS):
            pos = idx * _THREADS + tid
            if pos < n_wc:
                warp_counts[pos] = cutlass.Uint16(0)
        cute.arch.sync_threads()

        own_keys = cute.make_rmem_tensor(_WARP_ROUNDS, keys.element_type)
        own_values = cute.make_rmem_tensor(_WARP_ROUNDS, cutlass.Int32)
        digits = cute.make_rmem_tensor(_WARP_ROUNDS, cutlass.Int32)
        ranks = cute.make_rmem_tensor(_WARP_ROUNDS, cutlass.Int32)
        below = cute.arch.lanemask_lt()
        w_off = warp * radix
        is_full = first + _BLOCK_PAIRS <= count
        is_u16: cutlass.Constexpr = keys.element_type in (cutlass.Uint16, cutlass.Int16)

        if is_full:
            for r in cutlass.range_constexpr(_WARP_ROUNDS):
                i = first + (warp * _WARP_ROUNDS + r) * 32 + lane
                k_val = keys[i]
                own_keys[r] = k_val
                own_values[r] = values[i]
                ku = cutlass.Uint32(k_val)
                if cutlass.const_expr(is_u16):
                    ku = ku & cutlass.Uint32(0xFFFF)
                digit = (cutlass.Int32(ku) >> shift) & mask
                digits[r] = digit
                peers = cute.arch.match_sync(0xFFFFFFFF, digit, "any")
                base = cutlass.Int32(warp_counts[w_off + digit])
                ranks[r] = base + cutlass.Int32(cute.arch.popc(peers & below))
                cute.arch.sync_warp()
                if (peers & below) == 0:
                    warp_counts[w_off + digit] = cutlass.Uint16(
                        base + cutlass.Int32(cute.arch.popc(peers))
                    )
                cute.arch.sync_warp()
        else:
            for r in cutlass.range_constexpr(_WARP_ROUNDS):
                i = first + (warp * _WARP_ROUNDS + r) * 32 + lane
                digit = cutlass.Int32(-1)
                if i < count:
                    k_val = keys[i]
                    own_keys[r] = k_val
                    own_values[r] = values[i]
                    ku = cutlass.Uint32(k_val)
                    if cutlass.const_expr(is_u16):
                        ku = ku & cutlass.Uint32(0xFFFF)
                    digit = (cutlass.Int32(ku) >> shift) & mask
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

        if is_full:
            for r in cutlass.range_constexpr(_WARP_ROUNDS):
                d_r = digits[r]
                slot = block_offsets[d_r] + cutlass.Int32(warp_counts[w_off + d_r]) + ranks[r]
                staged_keys[slot] = own_keys[r]
                staged_values[slot] = own_values[r]
            cute.arch.sync_threads()
            for k in cutlass.range_constexpr(_ITEMS):
                slot = k * _THREADS + tid
                key = staged_keys[slot]
                ku = cutlass.Uint32(key)
                if cutlass.const_expr(is_u16):
                    ku = ku & cutlass.Uint32(0xFFFF)
                d_s = (cutlass.Int32(ku) >> shift) & mask
                position = out_minus_blk[d_s] + slot
                sorted_keys[position] = key
                sorted_values[position] = staged_values[slot]
        else:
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
                    d_s = (cutlass.Int32(ku) >> shift) & mask
                    position = out_minus_blk[d_s] + slot
                    sorted_keys[position] = key
                    sorted_values[position] = staged_values[slot]


@cute.jit
def _sort_pass(
    stream,
    keys,
    values,
    sorted_keys,
    sorted_values,
    pair_count,
    histograms,
    digit_totals,
    max_pairs,
    max_blocks,
    hist_stride,
    shift: cutlass.Constexpr,
    digit_bits: cutlass.Constexpr,
):
    _histogram(keys, pair_count, histograms, max_pairs, hist_stride, shift, digit_bits).launch(
        grid=[max_blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream
    )
    _scan_blocks(histograms, pair_count, digit_totals, max_pairs, hist_stride).launch(
        grid=[1 << digit_bits, 1, 1], block=[_THREADS, 1, 1], stream=stream
    )
    _scatter(
        keys,
        values,
        sorted_keys,
        sorted_values,
        pair_count,
        histograms,
        digit_totals,
        max_pairs,
        hist_stride,
        shift,
        digit_bits,
    ).launch(grid=[max_blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)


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
def launch_sort_pairs(
    stream: cuda.CUstream,
    keys: cute.Tensor,
    values: cute.Tensor,
    pair_count: cute.Tensor,
    sorted_keys: cute.Tensor,
    sorted_values: cute.Tensor,
    scratch_keys: cute.Tensor,
    scratch_values: cute.Tensor,
    histograms: cute.Tensor,
    digit_totals: cute.Tensor,
    *,
    max_pairs: int,
    passes: cutlass.Constexpr,
    digit_bits: cutlass.Constexpr,
    fill_tail: cutlass.Constexpr = False,
):
    """Stably sort the first pair_count (key, value) pairs by key."""
    max_blocks = (max_pairs + _BLOCK_PAIRS - 1) // _BLOCK_PAIRS
    hist_stride = (max_blocks + 3) & ~3
    # Alternate between the scratch and output buffers so the last pass
    # writes the output.
    source = (keys, values)
    for p in cutlass.range_constexpr(passes):
        target = (scratch_keys, scratch_values)
        if cutlass.const_expr((passes - 1 - p) % 2 == 0):
            target = (sorted_keys, sorted_values)
        _sort_pass(
            stream,
            *source,
            *target,
            pair_count,
            histograms,
            digit_totals,
            max_pairs,
            max_blocks,
            hist_stride,
            p * digit_bits,
            digit_bits,
        )
        source = target
    if cutlass.const_expr(fill_tail):
        _fill_tail_kernel(sorted_keys, sorted_values, pair_count, max_pairs).launch(
            grid=[(max_pairs + _THREADS - 1) // _THREADS, 1, 1],
            block=[_THREADS, 1, 1],
            stream=stream,
        )


@functools.lru_cache(maxsize=256)
def _get_sort_call(
    max_pairs: int, key_dtype, val_dtype, passes: int, digit_bits: int, fill_tail: bool
):
    from cutlass.jax import cutlass_call

    max_blocks = -(-max_pairs // _BLOCK_PAIRS)
    hist_stride = (max_blocks + 3) & ~3
    return cutlass_call(
        launch_sort_pairs,
        compile_key=launch_sort_pairs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((max_pairs,), key_dtype),
            jax.ShapeDtypeStruct((max_pairs,), val_dtype),
            jax.ShapeDtypeStruct((max_pairs if passes > 1 else 1,), key_dtype),
            jax.ShapeDtypeStruct((max_pairs if passes > 1 else 1,), val_dtype),
            jax.ShapeDtypeStruct(((1 << digit_bits) * hist_stride,), jnp.int32),
            jax.ShapeDtypeStruct((1 << digit_bits,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        max_pairs=max_pairs,
        passes=passes,
        digit_bits=digit_bits,
        fill_tail=fill_tail,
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
    passes, digit_bits = digit_plan(num_tiles)
    call = _get_sort_call(
        max_pairs, tile_ids.dtype, gaussian_ids.dtype, passes, digit_bits, bool(fill_tail)
    )
    sorted_tiles, sorted_ids, *_ = call(
        tile_ids, gaussian_ids, jnp.asarray(pair_count, jnp.int32).reshape(1)
    )
    return sorted_tiles, sorted_ids
