# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU sparse rasterization, contributing-Gaussian queries, and index-range kernels."""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from .._constants import (
    ALPHA_THRESHOLD,
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ..pallas._vma import vary_outputs, vma_bwd, vma_fwd
from ._common import _red_add_gpu, _syncthreads_or, _warp_sum, _zero_vec4
from .isect import _bucket_pairs
from .pair_sort import sort_pairs_by_tile

_LOG2E: float = 1.4426950408889634

# ---------------------------------------------------------------------------
# 1. Sparse active-tile intersection (2-pass GPU count + emit + CuTe radix sort)
# ---------------------------------------------------------------------------


@cute.kernel
def _isect_sparse_count_kernel(
    means2d: cute.Tensor,  # [M * 2] f32
    radii: cute.Tensor,  # [M * 2] i32
    image_ids: cute.Tensor,  # [M] i32 (when packed) or [1]
    tile_to_at: cute.Tensor,  # [n_images * TH * TW] i32 (-1 if inactive else 0..AT-1)
    out_counts: cute.Tensor,  # [M] i32
    m_count: int,
    n_gauss_per_img: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    if i < m_count:
        rx = radii[i * 2]
        ry = radii[i * 2 + 1]
        cnt = cutlass.Int32(0)
        if rx > 0 and ry > 0:
            inv_ts = cute.Float32(1.0) / cute.Float32(tile_size)
            mx = means2d[i * 2]
            my = means2d[i * 2 + 1]
            rxf = cute.Float32(rx)
            ryf = cute.Float32(ry)
            tx0 = cute.max(cutlass.Int32(0), cutlass.Int32(cute.floor((mx - rxf) * inv_ts)))
            tx1 = cute.min(cutlass.Int32(tile_width), cutlass.Int32(cute.ceil((mx + rxf) * inv_ts)))
            ty0 = cute.max(cutlass.Int32(0), cutlass.Int32(cute.floor((my - ryf) * inv_ts)))
            ty1 = cute.min(
                cutlass.Int32(tile_height), cutlass.Int32(cute.ceil((my + ryf) * inv_ts))
            )
            if tx1 > tx0 and ty1 > ty0:
                img_i = image_ids[i] if cutlass.const_expr(packed) else (i // n_gauss_per_img)
                base_t = img_i * (tile_width * tile_height)
                ty = ty0
                while ty < ty1:
                    row_t = base_t + ty * tile_width
                    tx = tx0
                    while tx < tx1:
                        if tile_to_at[row_t + tx] >= 0:
                            cnt += 1
                        tx += 1
                    ty += 1
        out_counts[i] = cnt


@cute.kernel
def _isect_sparse_emit_kernel(
    means2d: cute.Tensor,  # [M * 2] f32
    radii: cute.Tensor,  # [M * 2] i32
    image_ids: cute.Tensor,  # [M] i32 (when packed) or [1]
    tile_to_at: cute.Tensor,  # [n_images * TH * TW] i32
    order: cute.Tensor,  # [M] i32 (Gaussians sorted by depth ascending)
    offsets_ord: cute.Tensor,  # [M] i32 (exclusive prefix sum of counts[order])
    out_tile_keys: cute.Tensor,  # [alloc] u32
    out_fids: cute.Tensor,  # [alloc] i32
    m_count: int,
    n_gauss_per_img: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    alloc: int,
    packed: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    ord_i = bidx * 256 + tid
    if ord_i < m_count:
        i = order[ord_i]
        rx = radii[i * 2]
        ry = radii[i * 2 + 1]
        if rx > 0 and ry > 0:
            inv_ts = cute.Float32(1.0) / cute.Float32(tile_size)
            mx = means2d[i * 2]
            my = means2d[i * 2 + 1]
            rxf = cute.Float32(rx)
            ryf = cute.Float32(ry)
            tx0 = cute.max(cutlass.Int32(0), cutlass.Int32(cute.floor((mx - rxf) * inv_ts)))
            tx1 = cute.min(cutlass.Int32(tile_width), cutlass.Int32(cute.ceil((mx + rxf) * inv_ts)))
            ty0 = cute.max(cutlass.Int32(0), cutlass.Int32(cute.floor((my - ryf) * inv_ts)))
            ty1 = cute.min(
                cutlass.Int32(tile_height), cutlass.Int32(cute.ceil((my + ryf) * inv_ts))
            )
            if tx1 > tx0 and ty1 > ty0:
                img_i = image_ids[i] if cutlass.const_expr(packed) else (i // n_gauss_per_img)
                base_t = img_i * (tile_width * tile_height)
                pos = offsets_ord[ord_i]
                ty = ty0
                while ty < ty1:
                    row_t = base_t + ty * tile_width
                    tx = tx0
                    while tx < tx1:
                        at_idx = tile_to_at[row_t + tx]
                        if at_idx >= 0:
                            if pos >= cutlass.Int32(0) and pos < alloc:
                                out_tile_keys[pos] = cutlass.Uint32(at_idx)
                                out_fids[pos] = cutlass.Int32(i)
                            pos += 1
                        tx += 1
                    ty += 1


@cute.jit
def _launch_isect_sparse_count(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    radii: cute.Tensor,
    image_ids: cute.Tensor,
    tile_to_at: cute.Tensor,
    out_counts: cute.Tensor,
    *,
    m_count: int,
    n_gauss_per_img: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: cutlass.Constexpr,
):
    if m_count > 0:
        _isect_sparse_count_kernel(
            means2d,
            radii,
            image_ids,
            tile_to_at,
            out_counts,
            m_count,
            n_gauss_per_img,
            tile_size,
            tile_width,
            tile_height,
            packed,
        ).launch(grid=[(m_count + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.jit
def _launch_isect_sparse_emit(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    radii: cute.Tensor,
    image_ids: cute.Tensor,
    tile_to_at: cute.Tensor,
    order: cute.Tensor,
    offsets_ord: cute.Tensor,
    out_tile_keys: cute.Tensor,
    out_fids: cute.Tensor,
    *,
    m_count: int,
    n_gauss_per_img: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    alloc: int,
    packed: cutlass.Constexpr,
):
    if m_count > 0 and alloc > 0:
        _isect_sparse_emit_kernel(
            means2d,
            radii,
            image_ids,
            tile_to_at,
            order,
            offsets_ord,
            out_tile_keys,
            out_fids,
            m_count,
            n_gauss_per_img,
            tile_size,
            tile_width,
            tile_height,
            alloc,
            packed,
        ).launch(grid=[(m_count + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_isect_sparse_count_call(
    m_count: int,
    n_gauss_per_img: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        _launch_isect_sparse_count,
        compile_key=_launch_isect_sparse_count,
        output_shape_dtype=jax.ShapeDtypeStruct((max(m_count, 1),), jnp.int32),
        use_static_tensors=True,
        vmap_method="sequential",
        m_count=m_count,
        n_gauss_per_img=n_gauss_per_img,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        packed=packed,
    )


@functools.lru_cache(maxsize=256)
def _get_isect_sparse_emit_call(
    m_count: int,
    n_gauss_per_img: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    alloc: int,
    packed: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        _launch_isect_sparse_emit,
        compile_key=_launch_isect_sparse_emit,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((max(alloc, 1),), jnp.uint32),
            jax.ShapeDtypeStruct((max(alloc, 1),), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        m_count=m_count,
        n_gauss_per_img=n_gauss_per_img,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        alloc=alloc,
        packed=packed,
    )


def isect_tiles_sparse_cute(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_mask: Array,
    active_tiles: Array,
    n_images: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    image_ids: Array | None = None,
    *,
    max_isects: int | None = None,
) -> tuple[Array, Array]:
    """CuTe GPU active-tile-only intersection -> (tile_offsets [AT+1], flatten_ids)."""
    del tile_mask
    packed = image_ids is not None
    at = int(active_tiles.shape[0])
    m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1, 2)
    rad = jnp.asarray(radii, dtype=jnp.int32).reshape(-1, 2)
    dep = jnp.asarray(depths, dtype=jnp.float32).reshape(-1)
    M = int(dep.shape[0])
    if at == 0 or M == 0:
        return jnp.zeros((at + 1,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.int32)

    n_gauss_per_img = 1 if packed else max(int(depths.shape[-1]), 1)
    img_arg = (
        jnp.asarray(image_ids, dtype=jnp.int32).reshape(-1)
        if packed
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    total_tiles = int(n_images) * int(tile_height) * int(tile_width)
    at_i32 = jnp.asarray(active_tiles, dtype=jnp.int32).reshape(-1)
    valid_at = (at_i32 >= 0) & (at_i32 < total_tiles)
    safe_at = jnp.where(valid_at, at_i32, total_tiles)
    tile_to_at = (
        jnp.full((total_tiles + 1,), -1, dtype=jnp.int32)
        .at[safe_at]
        .set(jnp.where(valid_at, jnp.arange(at, dtype=jnp.int32), -1))[:total_tiles]
    )

    counts = _get_isect_sparse_count_call(
        M, n_gauss_per_img, int(tile_size), int(tile_width), int(tile_height), packed
    )(m2d.reshape(-1), rad.reshape(-1), img_arg, tile_to_at)[:M]

    order = jnp.argsort(dep, stable=True).astype(jnp.int32)
    counts_ord = counts[order]
    cum_ord = jnp.cumsum(counts_ord, dtype=jnp.int32)
    offsets_ord = cum_ord - counts_ord
    pair_count = cum_ord[-1]

    is_traced = isinstance(cum_ord, jax.core.Tracer)
    slice_exact: int | None = None
    if max_isects is not None:
        alloc = int(max_isects)
        if alloc <= 0:
            return jnp.zeros((at + 1,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.int32)
    elif is_traced:
        alloc = min(M * at, 4_000_000)
    else:
        total = int(pair_count)
        if total == 0:
            return jnp.zeros((at + 1,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.int32)
        alloc = _bucket_pairs(total)
        slice_exact = total

    clamped_pair_count = jnp.minimum(pair_count, jnp.int32(alloc))

    tkeys, fids = _get_isect_sparse_emit_call(
        M, n_gauss_per_img, int(tile_size), int(tile_width), int(tile_height), alloc, packed
    )(m2d.reshape(-1), rad.reshape(-1), img_arg, tile_to_at, order, offsets_ord)
    tkeys = tkeys[:alloc]
    fids = fids[:alloc]

    s_tkeys, s_fids = sort_pairs_by_tile(
        tkeys, fids, clamped_pair_count, at, fill_tail=is_traced or (max_isects is not None)
    )
    if slice_exact is not None:
        s_tkeys = s_tkeys[:slice_exact]
        s_fids = s_fids[:slice_exact]
    query = jnp.arange(at + 1, dtype=jnp.uint32)
    sparse_offsets = jnp.searchsorted(s_tkeys, query, side="left").astype(jnp.int32)
    return sparse_offsets, s_fids


# ---------------------------------------------------------------------------
# 2. Active-tile bitmask compaction helper (shared by all sparse CTA kernels)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 3. Sparse 3DGS differentiable rasterizer (CTA-per-active-tile, SMEM-batched)
# ---------------------------------------------------------------------------


@cute.kernel
def _sparse_rast_fwd_kernel(
    means2d: cute.Tensor,  # [M * 2] f32
    conics: cute.Tensor,  # [M * 3] f32
    colors: cute.Tensor,  # [M * D] f32
    opacities: cute.Tensor,  # [M] f32
    backgrounds: cute.Tensor,  # [I * D] or [1]
    masks: cute.Tensor,  # [I * TH * TW] i8 or [1]
    active_tiles: cute.Tensor,  # [AT] i32
    tile_offsets: cute.Tensor,  # [AT + 1] i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    tile_pixel_mask: cute.Tensor,  # [AT * n_words] u32/u64
    tile_pixel_cumsum: cute.Tensor,  # [AT] i32
    pixel_map: cute.Tensor,  # [P] i32
    out_rgb: cute.Tensor,  # [P * D] f32
    out_alpha: cute.Tensor,  # [P] f32
    out_final_t: cute.Tensor,  # [P] or [1] f32
    out_last_local: cute.Tensor,  # [P] or [1] i32
    tile_size: cutlass.Constexpr,
    tile_width: int,
    tile_height: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    bg_shared: cutlass.Constexpr,
    mask_shared: cutlass.Constexpr,
    save_bwd: cutlass.Constexpr,
    n_words: cutlass.Constexpr,
    word_bits: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    at_idx, _, _ = cute.arch.block_idx()

    cache_col: cutlass.Constexpr = cdim <= 16
    smem = SmemAllocator()
    s_wcnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8))
    s_pits = smem.allocate_tensor(cutlass.Int32, cute.make_layout(256))
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(256))
    s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256 * cdim if cache_col else 1))

    tile_id = active_tiles[at_idx]
    if tile_id >= 0:
        prev_c = tile_pixel_cumsum[at_idx - 1] if at_idx > 0 else cutlass.Int32(0)
        cur_c = tile_pixel_cumsum[at_idx]
        n_pix = cur_c - prev_c
        if n_pix > 0:
            _decode_active_tile_pits(
                tile_pixel_mask,
                at_idx,
                tid,
                s_wcnt,
                s_pits,
                tile_size,
                n_words,
                word_bits,
            )

            tiles_per_img = tile_width * tile_height
            img_id = tile_id // tiles_per_img
            rem = tile_id - img_id * tiles_per_img
            ty = rem // tile_width
            tx = rem - ty * tile_width

            enabled = True
            if cutlass.const_expr(has_mask):
                mask_idx = rem if cutlass.const_expr(mask_shared) else tile_id
                enabled = masks[mask_idx] != 0
            bg_img = cutlass.Int32(0) if cutlass.const_expr(bg_shared) else img_id

            start = tile_offsets[at_idx]
            end = tile_offsets[at_idx + 1] if enabled else start
            if end > n_isects:
                end = cutlass.Int32(n_isects)

            active_pix = tid < n_pix
            px_f = cute.Float32(0.0)
            py_f = cute.Float32(0.0)
            orig_p = cutlass.Int32(0)
            if active_pix:
                pit = s_pits[tid]
                ly = pit // tile_size
                py = ty * tile_size + ly
                px = tx * tile_size + (pit - ly * tile_size)
                px_f = cute.Float32(px) + cute.Float32(0.5)
                py_f = cute.Float32(py) + cute.Float32(0.5)
                orig_p = pixel_map[prev_c + tid]

            T = cute.Float32(1.0)
            last_local = cutlass.Int32(-1)
            done = not active_pix
            acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
            for c in cutlass.range_constexpr(cdim):
                acc[c] = cute.Float32(0.0)

            batch_start = start
            block_active = True
            while batch_start < end and block_active:
                b_len = cute.min(cutlass.Int32(256), end - batch_start)
                if tid < b_len:
                    g = flatten_ids[batch_start + tid]
                    s_gid[tid] = g
                    if g >= 0:
                        s_mx[tid] = means2d[g * 2]
                        s_my[tid] = means2d[g * 2 + 1]
                        s_c0[tid] = conics[g * 3]
                        s_c1[tid] = conics[g * 3 + 1]
                        s_c2[tid] = conics[g * 3 + 2]
                        s_op[tid] = opacities[g]
                        if cutlass.const_expr(cache_col):
                            gb = g * cdim
                            sb = tid * cdim
                            for c in cutlass.range_constexpr(cdim):
                                s_col[sb + c] = colors[gb + c]
                cute.arch.sync_threads()

                if not done:
                    k = cutlass.Int32(0)
                    while k < b_len and not done:
                        g = s_gid[k]
                        if g < 0:
                            done = True
                        else:
                            dx = s_mx[k] - px_f
                            dy = s_my[k] - py_f
                            sigma = (
                                cute.Float32(0.5) * (s_c0[k] * dx * dx + s_c2[k] * dy * dy)
                                + s_c1[k] * dx * dy
                            )
                            if sigma >= cute.Float32(0.0):
                                alpha = cute.arch.fmin(
                                    cute.Float32(MAX_ALPHA),
                                    s_op[k] * cute.exp2(cute.Float32(-_LOG2E) * sigma),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    next_T = T * (cute.Float32(1.0) - alpha)
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done = True
                                    else:
                                        fac = alpha * T
                                        if cutlass.const_expr(cache_col):
                                            sb = k * cdim
                                            for c in cutlass.range_constexpr(cdim):
                                                acc[c] = acc[c] + fac * s_col[sb + c]
                                        else:
                                            gb = g * cdim
                                            for c in cutlass.range_constexpr(cdim):
                                                acc[c] = acc[c] + fac * colors[gb + c]
                                        T = next_T
                                        last_local = (batch_start - start) + k
                        k += 1

                block_active = _syncthreads_or(
                    cutlass.Int32(0) if done else cutlass.Int32(1)
                ) != cutlass.Int32(0)
                batch_start += 256

            if active_pix:
                for c in cutlass.range_constexpr(cdim):
                    v = acc[c]
                    if cutlass.const_expr(has_bg):
                        v = v + T * backgrounds[bg_img * cdim + c]
                    out_rgb[orig_p * cdim + c] = v
                out_alpha[orig_p] = cute.Float32(1.0) - T
                if cutlass.const_expr(save_bwd):
                    out_final_t[orig_p] = T
                    out_last_local[orig_p] = last_local


@cute.kernel
def _sparse_rast_bwd_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    active_tiles: cute.Tensor,
    tile_offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    tile_pixel_mask: cute.Tensor,
    tile_pixel_cumsum: cute.Tensor,
    pixel_map: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    tile_size: cutlass.Constexpr,
    tile_width: int,
    tile_height: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    bg_shared: cutlass.Constexpr,
    mask_shared: cutlass.Constexpr,
    n_words: cutlass.Constexpr,
    word_bits: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    at_idx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5

    cache_col: cutlass.Constexpr = cdim <= 16
    smem = SmemAllocator()
    s_wcnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8))
    s_pits = smem.allocate_tensor(cutlass.Int32, cute.make_layout(256))
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8))
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(256))
    s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256 * cdim if cache_col else 1))

    tile_id = active_tiles[at_idx]
    if tile_id >= 0:
        prev_c = tile_pixel_cumsum[at_idx - 1] if at_idx > 0 else cutlass.Int32(0)
        cur_c = tile_pixel_cumsum[at_idx]
        n_pix = cur_c - prev_c
        if n_pix > 0:
            _decode_active_tile_pits(
                tile_pixel_mask,
                at_idx,
                tid,
                s_wcnt,
                s_pits,
                tile_size,
                n_words,
                word_bits,
            )

            tiles_per_img = tile_width * tile_height
            img_id = tile_id // tiles_per_img
            rem = tile_id - img_id * tiles_per_img
            ty = rem // tile_width
            tx = rem - ty * tile_width

            enabled = True
            if cutlass.const_expr(has_mask):
                mask_idx = rem if cutlass.const_expr(mask_shared) else tile_id
                enabled = masks[mask_idx] != 0
            bg_img = cutlass.Int32(0) if cutlass.const_expr(bg_shared) else img_id

            start = tile_offsets[at_idx]
            active_pix = tid < n_pix

            px_f = cute.Float32(0.0)
            py_f = cute.Float32(0.0)
            T = cute.Float32(1.0)
            T_final = cute.Float32(1.0)
            v_a = cute.Float32(0.0)
            bg_dot = cute.Float32(0.0)
            my_last = cutlass.Int32(-1)
            vr = cute.make_rmem_tensor(cdim, cutlass.Float32)
            buf = cute.make_rmem_tensor(cdim, cutlass.Float32)
            for c in cutlass.range_constexpr(cdim):
                vr[c] = cute.Float32(0.0)
                buf[c] = cute.Float32(0.0)

            if active_pix:
                pit = s_pits[tid]
                ly = pit // tile_size
                py = ty * tile_size + ly
                px = tx * tile_size + (pit - ly * tile_size)
                px_f = cute.Float32(px) + cute.Float32(0.5)
                py_f = cute.Float32(py) + cute.Float32(0.5)
                orig_p = pixel_map[prev_c + tid]
                T_final = final_t[orig_p]
                T = T_final
                v_a = v_alpha[orig_p]
                for c in cutlass.range_constexpr(cdim):
                    gc = v_rgb[orig_p * cdim + c]
                    vr[c] = gc
                    if cutlass.const_expr(has_bg):
                        bg_dot = bg_dot + backgrounds[bg_img * cdim + c] * gc
                if enabled:
                    my_last = last_local_buf[orig_p]

            if cutlass.const_expr(has_bg):
                for c in cutlass.range_constexpr(cdim):
                    bg_g = _warp_sum(T_final * vr[c] if active_pix else cute.Float32(0.0))
                    if lane == 0 and bg_g != cute.Float32(0.0):
                        _red_add_gpu(g_bg.iterator + bg_img * cdim + c, bg_g)

            w_max = cute.arch.warp_redux_sync(my_last, "max")
            if lane == 0:
                s_wmax[warp] = w_max
            cute.arch.sync_threads()
            b_max = cutlass.Int32(-1)
            for w_i in cutlass.range_constexpr(8):
                b_max = cute.max(b_max, s_wmax[w_i])

            chunk_end = b_max + cutlass.Int32(1)
            while chunk_end > 0:
                chunk_start = cute.max(cutlass.Int32(0), chunk_end - cutlass.Int32(256))
                chunk_len = chunk_end - chunk_start
                if tid < chunk_len:
                    g = flatten_ids[start + chunk_start + tid]
                    s_gid[tid] = g
                    if g >= 0:
                        s_mx[tid] = means2d[g * 2]
                        s_my[tid] = means2d[g * 2 + 1]
                        s_c0[tid] = conics[g * 3]
                        s_c1[tid] = conics[g * 3 + 1]
                        s_c2[tid] = conics[g * 3 + 2]
                        s_op[tid] = opacities[g]
                        if cutlass.const_expr(cache_col):
                            gb = g * cdim
                            sb = tid * cdim
                            for c in cutlass.range_constexpr(cdim):
                                s_col[sb + c] = colors[gb + c]
                cute.arch.sync_threads()

                if chunk_start <= w_max:
                    k = cute.min(chunk_len - cutlass.Int32(1), w_max - chunk_start)
                    while k >= 0:
                        step = chunk_start + k
                        g = s_gid[k]
                        hit = False
                        dx = cute.Float32(0.0)
                        dy = cute.Float32(0.0)
                        c0 = cute.Float32(0.0)
                        c1 = cute.Float32(0.0)
                        c2 = cute.Float32(0.0)
                        vis = cute.Float32(0.0)
                        raw_a = cute.Float32(0.0)
                        alpha = cute.Float32(0.0)
                        if g >= 0 and active_pix and step <= my_last:
                            dx = s_mx[k] - px_f
                            dy = s_my[k] - py_f
                            c0 = s_c0[k]
                            c1 = s_c1[k]
                            c2 = s_c2[k]
                            sigma = cute.Float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                            if sigma >= cute.Float32(0.0):
                                vis = cute.exp2(cute.Float32(-_LOG2E) * sigma)
                                raw_a = s_op[k] * vis
                                alpha = cute.arch.fmin(cute.Float32(MAX_ALPHA), raw_a)
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    hit = True

                        if cute.arch.vote_any_sync(hit):
                            gm0 = cute.Float32(0.0)
                            gm1 = cute.Float32(0.0)
                            gc0 = cute.Float32(0.0)
                            gc1 = cute.Float32(0.0)
                            gc2 = cute.Float32(0.0)
                            gop = cute.Float32(0.0)
                            fac = cute.Float32(0.0)
                            if hit:
                                ra = cute.Float32(1.0) / cute.arch.fmax(
                                    cute.Float32(MIN_ONE_MINUS_ALPHA), cute.Float32(1.0) - alpha
                                )
                                T_b = T * ra
                                fac = alpha * T_b
                                va_term = T_final * ra * (v_a - bg_dot)
                                if cutlass.const_expr(cache_col):
                                    sb = k * cdim
                                    for c in cutlass.range_constexpr(cdim):
                                        cg = s_col[sb + c]
                                        va_term = va_term + (cg * T_b - buf[c] * ra) * vr[c]
                                        buf[c] = buf[c] + cg * fac
                                else:
                                    gb = g * cdim
                                    for c in cutlass.range_constexpr(cdim):
                                        cg = colors[gb + c]
                                        va_term = va_term + (cg * T_b - buf[c] * ra) * vr[c]
                                        buf[c] = buf[c] + cg * fac
                                T = T_b
                                if raw_a <= cute.Float32(MAX_ALPHA):
                                    vs = -raw_a * va_term
                                    gop = vis * va_term
                                    gc0 = cute.Float32(0.5) * vs * dx * dx
                                    gc1 = vs * dx * dy
                                    gc2 = cute.Float32(0.5) * vs * dy * dy
                                    gm0 = vs * (c0 * dx + c1 * dy)
                                    gm1 = vs * (c1 * dx + c2 * dy)

                            gm0 = _warp_sum(gm0)
                            gm1 = _warp_sum(gm1)
                            gc0 = _warp_sum(gc0)
                            gc1 = _warp_sum(gc1)
                            gc2 = _warp_sum(gc2)
                            gop = _warp_sum(gop)
                            if lane == 0:
                                if gm0 != cute.Float32(0.0):
                                    _red_add_gpu(g_means2d.iterator + g * 2, gm0)
                                if gm1 != cute.Float32(0.0):
                                    _red_add_gpu(g_means2d.iterator + g * 2 + 1, gm1)
                                if gc0 != cute.Float32(0.0):
                                    _red_add_gpu(g_conics.iterator + g * 3, gc0)
                                if gc1 != cute.Float32(0.0):
                                    _red_add_gpu(g_conics.iterator + g * 3 + 1, gc1)
                                if gc2 != cute.Float32(0.0):
                                    _red_add_gpu(g_conics.iterator + g * 3 + 2, gc2)
                                if gop != cute.Float32(0.0):
                                    _red_add_gpu(g_opacities.iterator + g, gop)
                            gb = g * cdim
                            for c in cutlass.range_constexpr(cdim):
                                gcol = _warp_sum(fac * vr[c] if hit else cute.Float32(0.0))
                                if lane == 0 and gcol != cute.Float32(0.0):
                                    _red_add_gpu(g_colors.iterator + gb + c, gcol)
                        k -= 1
                cute.arch.sync_threads()
                chunk_end = chunk_start


@cute.kernel
def _zero_sparse_fwd_kernel(
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    n_rgb: int,
    n_alpha: int,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    _zero_vec4(out_rgb, n_rgb, i, z)
    _zero_vec4(out_alpha, n_alpha, i, z)


@cute.kernel
def _zero_sparse_bwd_grads_kernel(
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    n_m2: int,
    n_con: int,
    n_col: int,
    n_op: int,
    n_bg: int,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    _zero_vec4(g_means2d, n_m2, i, z)
    _zero_vec4(g_conics, n_con, i, z)
    _zero_vec4(g_colors, n_col, i, z)
    _zero_vec4(g_opacities, n_op, i, z)
    _zero_vec4(g_bg, n_bg, i, z)


@cute.jit
def _launch_sparse_rast_fwd(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    active_tiles: cute.Tensor,
    tile_offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    tile_pixel_mask: cute.Tensor,
    tile_pixel_cumsum: cute.Tensor,
    pixel_map: cute.Tensor,
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_final_t: cute.Tensor,
    out_last_local: cute.Tensor,
    *,
    n_pix: int,
    n_at: int,
    tile_size: cutlass.Constexpr,
    tile_width: int,
    tile_height: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    bg_shared: cutlass.Constexpr,
    mask_shared: cutlass.Constexpr,
    save_bwd: cutlass.Constexpr,
    n_words: cutlass.Constexpr,
    word_bits: cutlass.Constexpr,
):
    if n_pix > 0:
        n_rgb = n_pix * cdim
        max_n = n_rgb if n_rgb >= n_pix else n_pix
        n_v4 = (max_n + 3) // 4
        _zero_sparse_fwd_kernel(out_rgb, out_alpha, n_rgb, n_pix).launch(
            grid=[(n_v4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream
        )
    if n_at > 0:
        _sparse_rast_fwd_kernel(
            means2d,
            conics,
            colors,
            opacities,
            backgrounds,
            masks,
            active_tiles,
            tile_offsets,
            flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            out_rgb,
            out_alpha,
            out_final_t,
            out_last_local,
            tile_size,
            tile_width,
            tile_height,
            n_isects,
            cdim,
            has_bg,
            has_mask,
            bg_shared,
            mask_shared,
            save_bwd,
            n_words,
            word_bits,
        ).launch(grid=[n_at, 1, 1], block=[256, 1, 1], stream=stream)


@cute.jit
def _launch_sparse_rast_bwd(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    active_tiles: cute.Tensor,
    tile_offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    tile_pixel_mask: cute.Tensor,
    tile_pixel_cumsum: cute.Tensor,
    pixel_map: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    *,
    m_count: int,
    bg_elems: int,
    n_at: int,
    tile_size: cutlass.Constexpr,
    tile_width: int,
    tile_height: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    bg_shared: cutlass.Constexpr,
    mask_shared: cutlass.Constexpr,
    n_words: cutlass.Constexpr,
    word_bits: cutlass.Constexpr,
):
    n_m2 = max(m_count * 2, 1)
    n_con = max(m_count * 3, 1)
    n_col = max(m_count * cdim, 1)
    n_op = max(m_count, 1)
    n_bg = max(bg_elems, 1)
    max_n = max(n_m2, n_con, n_col, n_op, n_bg)
    n_v4 = (max_n + 3) // 4
    _zero_sparse_bwd_grads_kernel(
        g_means2d,
        g_conics,
        g_colors,
        g_opacities,
        g_bg,
        n_m2,
        n_con,
        n_col,
        n_op,
        n_bg,
    ).launch(grid=[(n_v4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    if n_at > 0 and (n_isects > 0 or has_bg):
        _sparse_rast_bwd_kernel(
            means2d,
            conics,
            colors,
            opacities,
            backgrounds,
            masks,
            active_tiles,
            tile_offsets,
            flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            final_t,
            last_local_buf,
            v_rgb,
            v_alpha,
            g_means2d,
            g_conics,
            g_colors,
            g_opacities,
            g_bg,
            tile_size,
            tile_width,
            tile_height,
            n_isects,
            cdim,
            has_bg,
            has_mask,
            bg_shared,
            mask_shared,
            n_words,
            word_bits,
        ).launch(grid=[n_at, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_sparse_rast_fwd_call(
    n_pix: int,
    n_at: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    bg_shared: bool,
    mask_shared: bool,
    save_bwd: bool,
    n_words: int,
    word_bits: int,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        _launch_sparse_rast_fwd,
        compile_key=_launch_sparse_rast_fwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((max(n_pix * cdim, 1),), jnp.float32),
            jax.ShapeDtypeStruct((max(n_pix, 1),), jnp.float32),
            jax.ShapeDtypeStruct((max(n_pix, 1) if save_bwd else 1,), jnp.float32),
            jax.ShapeDtypeStruct((max(n_pix, 1) if save_bwd else 1,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_pix=n_pix,
        n_at=n_at,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        bg_shared=bg_shared,
        mask_shared=mask_shared,
        save_bwd=save_bwd,
        n_words=n_words,
        word_bits=word_bits,
    )


@functools.lru_cache(maxsize=256)
def _get_sparse_rast_bwd_call(
    m_count: int,
    bg_elems: int,
    n_at: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    bg_shared: bool,
    mask_shared: bool,
    n_words: int,
    word_bits: int,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        _launch_sparse_rast_bwd,
        compile_key=_launch_sparse_rast_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((max(m_count * 2, 1),), jnp.float32),
            jax.ShapeDtypeStruct((max(m_count * 3, 1),), jnp.float32),
            jax.ShapeDtypeStruct((max(m_count * cdim, 1),), jnp.float32),
            jax.ShapeDtypeStruct((max(m_count, 1),), jnp.float32),
            jax.ShapeDtypeStruct((max(bg_elems, 1),), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        m_count=m_count,
        bg_elems=bg_elems,
        n_at=n_at,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        bg_shared=bg_shared,
        mask_shared=mask_shared,
        n_words=n_words,
        word_bits=word_bits,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(12, 27)))
@vary_outputs
def _sparse_rast_cute_op(
    m2d,
    con,
    col,
    opa,
    bg,
    msk,
    active_tiles,
    tile_offsets,
    fids,
    tpm,
    tpc,
    pmap,
    M: int,
    P: int,
    AT: int,
    bg_elems: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    bg_shared: bool,
    mask_shared: bool,
    n_words: int,
    word_bits: int,
):
    del M, bg_elems
    fwd = _get_sparse_rast_fwd_call(
        P,
        AT,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        bg_shared,
        mask_shared,
        False,
        n_words,
        word_bits,
    )
    rgb, alpha, _, _ = fwd(
        m2d, con, col, opa, bg, msk, active_tiles, tile_offsets, fids, tpm, tpc, pmap
    )
    return rgb[: P * cdim].reshape(P, cdim), alpha[:P].reshape(P, 1)


def _sparse_rast_cute_fwd(
    m2d,
    con,
    col,
    opa,
    bg,
    msk,
    active_tiles,
    tile_offsets,
    fids,
    tpm,
    tpc,
    pmap,
    M,
    P,
    AT,
    bg_elems,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    bg_shared,
    mask_shared,
    n_words,
    word_bits,
):
    del M, bg_elems
    fwd = _get_sparse_rast_fwd_call(
        P,
        AT,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        bg_shared,
        mask_shared,
        True,
        n_words,
        word_bits,
    )
    rgb, alpha, fT, last_local = fwd(
        m2d, con, col, opa, bg, msk, active_tiles, tile_offsets, fids, tpm, tpc, pmap
    )
    return (rgb[: P * cdim].reshape(P, cdim), alpha[:P].reshape(P, 1)), (
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm,
        tpc,
        pmap,
        fT,
        last_local,
    )


def _sparse_rast_cute_bwd(
    M,
    P,
    AT,
    bg_elems,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    bg_shared,
    mask_shared,
    n_words,
    word_bits,
    res,
    cotangents,
):
    del P
    m2d, con, col, opa, bg, msk, active_tiles, tile_offsets, fids, tpm, tpc, pmap, fT, last_l = res
    v_rgb, v_alpha = cotangents
    bwd = _get_sparse_rast_bwd_call(
        M,
        bg_elems,
        AT,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        bg_shared,
        mask_shared,
        n_words,
        word_bits,
    )
    gm, gcon, gcol, gop, gbg = bwd(
        m2d,
        con,
        col,
        opa,
        bg,
        msk,
        active_tiles,
        tile_offsets,
        fids,
        tpm,
        tpc,
        pmap,
        fT,
        last_l,
        v_rgb.astype(jnp.float32).reshape(-1),
        v_alpha.astype(jnp.float32).reshape(-1),
    )
    return (
        gm[: m2d.size],
        gcon[: con.size],
        gcol[: col.size],
        gop[: opa.size],
        gbg[: bg.size] if has_bg else jnp.zeros_like(bg),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    )


_sparse_rast_cute_op.defvjp(vma_fwd(_sparse_rast_cute_fwd), vma_bwd(_sparse_rast_cute_bwd))


def rasterize_to_pixels_sparse_cute(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_ids: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    packed: bool = False,
    absgrad: bool = False,
) -> tuple[Array, Array]:
    """CuTe GPU differentiable sparse-pixel 3DGS rasterizer returning ([P, D], [P, 1])."""
    del image_ids, image_width, image_height, absgrad
    P = int(pixel_map.shape[0])
    D = int(colors.shape[-1])
    AT = int(active_tiles.shape[0])
    if P == 0 or AT == 0:
        return jnp.zeros((P, D), dtype=jnp.float32), jnp.zeros((P, 1), dtype=jnp.float32)

    m2d_f = means2d.astype(jnp.float32).reshape(-1)
    con_f = conics.astype(jnp.float32).reshape(-1)
    col_f = colors.astype(jnp.float32).reshape(-1)
    opa_f = opacities.astype(jnp.float32).reshape(-1)
    M = int(opa_f.shape[0])
    m_alloc = max(M, 1)
    m2d_safe = jnp.zeros((2,), dtype=jnp.float32) if M == 0 else m2d_f
    con_safe = jnp.zeros((3,), dtype=jnp.float32) if M == 0 else con_f
    col_safe = jnp.zeros((D,), dtype=jnp.float32) if M == 0 else col_f
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_f
    n_isects = int(flatten_ids.shape[0])
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )

    has_bg = backgrounds is not None
    has_mask = masks is not None
    bg_shared = False
    mask_shared = False
    if not packed and means2d.ndim >= 3:
        batch_img_shape = means2d.shape[:-2]
        n_imgs = int(math.prod(batch_img_shape))
        bg_arg = (
            jnp.zeros((1,), dtype=jnp.float32)
            if not has_bg
            else _normalize_backgrounds(
                backgrounds, batch_img_shape, n_imgs, D, jnp.float32
            ).reshape(-1)
        )
        msk_arg = (
            jnp.zeros((1,), dtype=jnp.int8)
            if not has_mask
            else _normalize_tile_masks(
                masks, batch_img_shape, n_imgs, int(tile_height), int(tile_width), jnp.int8
            ).reshape(-1)
        )
    else:
        if not has_bg:
            bg_arg = jnp.zeros((1,), dtype=jnp.float32)
        elif backgrounds.ndim == 1 or int(math.prod(backgrounds.shape[:-1])) == 1:
            bg_shared = True
            bg_arg = backgrounds.astype(jnp.float32).reshape(D)
        else:
            bg_arg = backgrounds.astype(jnp.float32).reshape(-1)

        if not has_mask:
            msk_arg = jnp.zeros((1,), dtype=jnp.int8)
        elif masks.ndim == 2 or int(math.prod(masks.shape[:-2])) == 1:
            mask_shared = True
            msk_arg = masks.astype(jnp.int8).reshape(int(tile_height) * int(tile_width))
        else:
            msk_arg = masks.astype(jnp.int8).reshape(-1)

    bg_elems = int(bg_arg.size) if has_bg else 1
    word_bits = 64 if tile_pixel_mask.dtype == jnp.uint64 else 32
    n_words = int(tile_pixel_mask.shape[-1])

    return _sparse_rast_cute_op(
        m2d_safe,
        con_safe,
        col_safe,
        opa_safe,
        bg_arg,
        msk_arg,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tile_pixel_mask.reshape(-1),
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
        m_alloc,
        P,
        AT,
        bg_elems,
        int(tile_size),
        int(tile_width),
        int(tile_height),
        n_isects,
        D,
        has_bg,
        has_mask,
        bg_shared,
        mask_shared,
        n_words,
        word_bits,
    )


# ---------------------------------------------------------------------------
# 4. Contributing Gaussian queries (Dense & Sparse: num, all-ids, top-K)
# ---------------------------------------------------------------------------


@cute.kernel
def _contrib_dense_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    offsets: cute.Tensor,  # [I * TH * TW] i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    out_counts: cute.Tensor,  # [I*H*W] i32 (mode 0) or [1]
    out_alphas: cute.Tensor,  # [I*H*W] f32 (mode 0) or [1]
    out_ids: cute.Tensor,  # [I*H*W*K] i32 (mode 1, 2) or [1]
    out_w: cute.Tensor,  # [I*H*W*K] f32 (mode 1, 2) or [1]
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    n_gauss: int,
    k_cap: cutlass.Constexpr,
    mode: cutlass.Constexpr,  # 0: num+alpha, 1: all-ids(<=k_cap), 2: top-k(k_cap<=32)
    modulo_n_gauss: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(block_sz))
    s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))

    num_tiles = tiles_x * tiles_y
    img_id = tile_global // num_tiles
    tile_local = tile_global - img_id * num_tiles
    ty = tile_local // tiles_x
    tx = tile_local - ty * tiles_x

    ly = tid // tile_size
    px = tx * tile_size + (tid - ly * tile_size)
    py = ty * tile_size + ly
    in_img = (tid < tile_size * tile_size) and (px < width) and (py < height)
    pix_idx = (img_id * height + py) * width + px
    px_f = cute.Float32(px) + cute.Float32(0.5)
    py_f = cute.Float32(py) + cute.Float32(0.5)

    start = offsets[tile_global]
    end = (
        offsets[tile_global + 1]
        if tile_global + 1 < n_images * num_tiles
        else cutlass.Int32(n_isects)
    )

    T = cute.Float32(1.0)
    cnt = cutlass.Int32(0)
    step_ord = cutlass.Int32(0)
    done = not in_img

    tk_sz: cutlass.Constexpr = k_cap if (mode == 2 and k_cap > 0) else 1
    tk_ord_sz: cutlass.Constexpr = k_cap if (mode == 2 and k_cap > 16) else 1
    tk_ids = cute.make_rmem_tensor(tk_sz, cutlass.Int32)
    tk_ws = cute.make_rmem_tensor(tk_sz, cutlass.Float32)
    tk_ords = cute.make_rmem_tensor(tk_ord_sz, cutlass.Int32)
    if cutlass.const_expr(mode == 2 and k_cap > 0):
        for s in cutlass.range_constexpr(k_cap):
            tk_ids[s] = cutlass.Int32(-1)
            tk_ws[s] = cute.Float32(0.0)
            if cutlass.const_expr(k_cap > 16):
                tk_ords[s] = cutlass.Int32(0x3FFFFFFF)

    batch_start = start
    block_active = True
    while batch_start < end and block_active:
        b_len = cute.min(cutlass.Int32(block_sz), end - batch_start)
        if tid < b_len:
            g = flatten_ids[batch_start + tid]
            s_gid[tid] = g
            if g >= 0:
                s_mx[tid] = means2d[g * 2]
                s_my[tid] = means2d[g * 2 + 1]
                s_c0[tid] = conics[g * 3]
                s_c1[tid] = conics[g * 3 + 1]
                s_c2[tid] = conics[g * 3 + 2]
                s_op[tid] = opacities[g]
        cute.arch.sync_threads()

        if not done:
            k = cutlass.Int32(0)
            while k < b_len and not done:
                g = s_gid[k]
                if g < 0:
                    done = True
                else:
                    dx = s_mx[k] - px_f
                    dy = s_my[k] - py_f
                    sigma = (
                        cute.Float32(0.5) * (s_c0[k] * dx * dx + s_c2[k] * dy * dy)
                        + s_c1[k] * dx * dy
                    )
                    if sigma >= cute.Float32(0.0):
                        alpha = cute.arch.fmin(
                            cute.Float32(MAX_ALPHA),
                            s_op[k] * cute.exp2(cute.Float32(-_LOG2E) * sigma),
                        )
                        if alpha >= cute.Float32(ALPHA_THRESHOLD):
                            next_T = T * (cute.Float32(1.0) - alpha)
                            if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                done = True
                            else:
                                w = alpha * T
                                if cutlass.const_expr(mode == 1):
                                    if cnt < k_cap:
                                        gid = (
                                            (g - (g // n_gauss) * n_gauss)
                                            if cutlass.const_expr(modulo_n_gauss)
                                            else g
                                        )
                                        out_ids[pix_idx * k_cap + cnt] = gid
                                        out_w[pix_idx * k_cap + cnt] = w
                                elif cutlass.const_expr(mode == 2 and k_cap > 0):
                                    if cutlass.const_expr(k_cap <= 16):
                                        if cnt < k_cap:
                                            for s in cutlass.range_constexpr(k_cap):
                                                if cnt == cutlass.Int32(s):
                                                    tk_ids[s] = g
                                                    tk_ws[s] = w
                                        else:
                                            min_p = cutlass.Int32(0)
                                            min_v = tk_ws[0]
                                            for s in cutlass.range_constexpr(1, k_cap):
                                                if tk_ws[s] < min_v:
                                                    min_v = tk_ws[s]
                                                    min_p = cutlass.Int32(s)
                                            if w > min_v:
                                                # Maintain arrival (depth) order by shifting left
                                                for s in cutlass.range_constexpr(k_cap - 1):
                                                    if cutlass.Int32(s) >= min_p:
                                                        tk_ids[s] = tk_ids[s + 1]
                                                        tk_ws[s] = tk_ws[s + 1]
                                                tk_ids[k_cap - 1] = g
                                                tk_ws[k_cap - 1] = w
                                    else:
                                        if cnt < k_cap:
                                            tk_ids[cnt] = g
                                            tk_ws[cnt] = w
                                            tk_ords[cnt] = step_ord
                                        else:
                                            min_p = cutlass.Int32(0)
                                            min_v = tk_ws[0]
                                            for s in cutlass.range_constexpr(1, k_cap):
                                                if tk_ws[s] < min_v:
                                                    min_v = tk_ws[s]
                                                    min_p = cutlass.Int32(s)
                                            if w > min_v:
                                                tk_ids[min_p] = g
                                                tk_ws[min_p] = w
                                                tk_ords[min_p] = step_ord
                                T = next_T
                                cnt += 1
                                if cutlass.const_expr(mode == 2 and k_cap > 16):
                                    step_ord += 1
                k += 1

        block_active = _syncthreads_or(
            cutlass.Int32(0) if done else cutlass.Int32(1)
        ) != cutlass.Int32(0)
        batch_start += block_sz

    if in_img:
        if cutlass.const_expr(mode == 0):
            out_counts[pix_idx] = cnt
            out_alphas[pix_idx] = cute.Float32(1.0) - T
        elif cutlass.const_expr(mode == 1):
            c_i = cnt
            while c_i < k_cap:
                out_ids[pix_idx * k_cap + c_i] = cutlass.Int32(-1)
                out_w[pix_idx * k_cap + c_i] = cute.Float32(0.0)
                c_i += 1
        elif cutlass.const_expr(mode == 2 and k_cap > 0):
            if cutlass.const_expr(k_cap > 16):
                # Stable insertion sort by step_ord ascending (k_cap <= 16 already in arrival order)
                for i_s in cutlass.range_constexpr(1, k_cap):
                    key_o = tk_ords[i_s]
                    key_id = tk_ids[i_s]
                    key_w = tk_ws[i_s]
                    j_s = cutlass.Int32(i_s - 1)
                    while j_s >= 0 and tk_ords[j_s] > key_o:
                        tk_ords[j_s + 1] = tk_ords[j_s]
                        tk_ids[j_s + 1] = tk_ids[j_s]
                        tk_ws[j_s + 1] = tk_ws[j_s]
                        j_s -= 1
                    tk_ords[j_s + 1] = key_o
                    tk_ids[j_s + 1] = key_id
                    tk_ws[j_s + 1] = key_w
            for s in cutlass.range_constexpr(k_cap):
                raw_g = tk_ids[s]
                out_ids[pix_idx * k_cap + s] = (
                    (raw_g - (raw_g // n_gauss) * n_gauss)
                    if (cutlass.const_expr(modulo_n_gauss) and raw_g >= 0)
                    else raw_g
                )
                out_w[pix_idx * k_cap + s] = tk_ws[s]


@cute.kernel
def _contrib_sparse_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    active_tiles: cute.Tensor,
    tile_offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    tile_pixel_mask: cute.Tensor,
    tile_pixel_cumsum: cute.Tensor,
    pixel_map: cute.Tensor,
    out_counts: cute.Tensor,
    out_alphas: cute.Tensor,
    out_ids: cute.Tensor,
    out_w: cute.Tensor,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    n_gauss: int,
    k_cap: cutlass.Constexpr,
    mode: cutlass.Constexpr,  # 0: num+alpha, 1: all-ids(<=k_cap), 2: top-k(k_cap<=32)
    modulo_n_gauss: cutlass.Constexpr,
    n_words: cutlass.Constexpr,
    word_bits: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    at_idx, _, _ = cute.arch.block_idx()

    smem = SmemAllocator()
    s_wcnt = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8))
    s_pits = smem.allocate_tensor(cutlass.Int32, cute.make_layout(256))
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(256))
    s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(256))

    tile_id = active_tiles[at_idx]
    if tile_id >= 0:
        prev_c = tile_pixel_cumsum[at_idx - 1] if at_idx > 0 else cutlass.Int32(0)
        cur_c = tile_pixel_cumsum[at_idx]
        n_pix = cur_c - prev_c
        if n_pix > 0:
            _decode_active_tile_pits(
                tile_pixel_mask,
                at_idx,
                tid,
                s_wcnt,
                s_pits,
                tile_size,
                n_words,
                word_bits,
            )

            tiles_per_img = tiles_x * tiles_y
            img_id = tile_id // tiles_per_img
            rem = tile_id - img_id * tiles_per_img
            ty = rem // tiles_x
            tx = rem - ty * tiles_x

            active_pix = tid < n_pix
            px_f = cute.Float32(0.0)
            py_f = cute.Float32(0.0)
            orig_p = cutlass.Int32(0)
            if active_pix:
                pit = s_pits[tid]
                ly = pit // tile_size
                py = ty * tile_size + ly
                px = tx * tile_size + (pit - ly * tile_size)
                px_f = cute.Float32(px) + cute.Float32(0.5)
                py_f = cute.Float32(py) + cute.Float32(0.5)
                if cutlass.const_expr(mode == 1):
                    orig_p = pixel_map[prev_c + tid]
                else:
                    s_pits[tid] = pixel_map[prev_c + tid]

            start = tile_offsets[at_idx]
            end = cute.min(tile_offsets[at_idx + 1], cutlass.Int32(n_isects))

            T = cute.Float32(1.0)
            cnt = cutlass.Int32(0)
            step_ord = cutlass.Int32(0)
            done = not active_pix

            tk_sz: cutlass.Constexpr = k_cap if (mode == 2 and k_cap > 0) else 1
            tk_ord_sz: cutlass.Constexpr = k_cap if (mode == 2 and k_cap > 16) else 1
            tk_ids = cute.make_rmem_tensor(tk_sz, cutlass.Int32)
            tk_ws = cute.make_rmem_tensor(tk_sz, cutlass.Float32)
            tk_ords = cute.make_rmem_tensor(tk_ord_sz, cutlass.Int32)
            if cutlass.const_expr(mode == 2 and k_cap > 0):
                for s in cutlass.range_constexpr(k_cap):
                    tk_ids[s] = cutlass.Int32(-1)
                    tk_ws[s] = cute.Float32(0.0)
                    if cutlass.const_expr(k_cap > 16):
                        tk_ords[s] = cutlass.Int32(0x3FFFFFFF)

            batch_start = start
            block_active = True
            while batch_start < end and block_active:
                b_len = cute.min(cutlass.Int32(256), end - batch_start)
                if tid < b_len:
                    g = flatten_ids[batch_start + tid]
                    s_gid[tid] = g
                    if g >= 0:
                        s_mx[tid] = means2d[g * 2]
                        s_my[tid] = means2d[g * 2 + 1]
                        s_c0[tid] = conics[g * 3]
                        s_c1[tid] = conics[g * 3 + 1]
                        s_c2[tid] = conics[g * 3 + 2]
                        s_op[tid] = opacities[g]
                cute.arch.sync_threads()

                if not done:
                    k = cutlass.Int32(0)
                    while k < b_len and not done:
                        g = s_gid[k]
                        if g < 0:
                            done = True
                        else:
                            dx = s_mx[k] - px_f
                            dy = s_my[k] - py_f
                            sigma = (
                                cute.Float32(0.5) * (s_c0[k] * dx * dx + s_c2[k] * dy * dy)
                                + s_c1[k] * dx * dy
                            )
                            if sigma >= cute.Float32(0.0):
                                alpha = cute.arch.fmin(
                                    cute.Float32(MAX_ALPHA),
                                    s_op[k] * cute.exp2(cute.Float32(-_LOG2E) * sigma),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    next_T = T * (cute.Float32(1.0) - alpha)
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done = True
                                    else:
                                        w = alpha * T
                                        if cutlass.const_expr(mode == 1):
                                            if cnt < k_cap:
                                                gid = (
                                                    (g - (g // n_gauss) * n_gauss)
                                                    if cutlass.const_expr(modulo_n_gauss)
                                                    else g
                                                )
                                                out_ids[orig_p * k_cap + cnt] = gid
                                                out_w[orig_p * k_cap + cnt] = w
                                        elif cutlass.const_expr(mode == 2 and k_cap > 0):
                                            if cutlass.const_expr(k_cap <= 16):
                                                if cnt < k_cap:
                                                    for s in cutlass.range_constexpr(k_cap):
                                                        if cnt == cutlass.Int32(s):
                                                            tk_ids[s] = g
                                                            tk_ws[s] = w
                                                else:
                                                    min_p = cutlass.Int32(0)
                                                    min_v = tk_ws[0]
                                                    for s in cutlass.range_constexpr(1, k_cap):
                                                        if tk_ws[s] < min_v:
                                                            min_v = tk_ws[s]
                                                            min_p = cutlass.Int32(s)
                                                    if w > min_v:
                                                        for s in cutlass.range_constexpr(k_cap - 1):
                                                            if cutlass.Int32(s) >= min_p:
                                                                tk_ids[s] = tk_ids[s + 1]
                                                                tk_ws[s] = tk_ws[s + 1]
                                                        tk_ids[k_cap - 1] = g
                                                        tk_ws[k_cap - 1] = w
                                            else:
                                                if cnt < k_cap:
                                                    tk_ids[cnt] = g
                                                    tk_ws[cnt] = w
                                                    tk_ords[cnt] = step_ord
                                                else:
                                                    min_p = cutlass.Int32(0)
                                                    min_v = tk_ws[0]
                                                    for s in cutlass.range_constexpr(1, k_cap):
                                                        if tk_ws[s] < min_v:
                                                            min_v = tk_ws[s]
                                                            min_p = cutlass.Int32(s)
                                                    if w > min_v:
                                                        tk_ids[min_p] = g
                                                        tk_ws[min_p] = w
                                                        tk_ords[min_p] = step_ord
                                        T = next_T
                                        cnt += 1
                                        if cutlass.const_expr(mode == 2 and k_cap > 16):
                                            step_ord += 1
                        k += 1

                block_active = _syncthreads_or(
                    cutlass.Int32(0) if done else cutlass.Int32(1)
                ) != cutlass.Int32(0)
                batch_start += 256

            if active_pix:
                if cutlass.const_expr(mode == 0):
                    op_out = s_pits[tid]
                    out_counts[op_out] = cnt
                    out_alphas[op_out] = cute.Float32(1.0) - T
                elif cutlass.const_expr(mode == 1):
                    c_i = cnt
                    while c_i < k_cap:
                        out_ids[orig_p * k_cap + c_i] = cutlass.Int32(-1)
                        out_w[orig_p * k_cap + c_i] = cute.Float32(0.0)
                        c_i += 1
                elif cutlass.const_expr(mode == 2 and k_cap > 0):
                    op_out = s_pits[tid]
                    if cutlass.const_expr(k_cap > 16):
                        for i_s in cutlass.range_constexpr(1, k_cap):
                            key_o = tk_ords[i_s]
                            key_id = tk_ids[i_s]
                            key_w = tk_ws[i_s]
                            j_s = cutlass.Int32(i_s - 1)
                            while j_s >= 0 and tk_ords[j_s] > key_o:
                                tk_ords[j_s + 1] = tk_ords[j_s]
                                tk_ids[j_s + 1] = tk_ids[j_s]
                                tk_ws[j_s + 1] = tk_ws[j_s]
                                j_s -= 1
                            tk_ords[j_s + 1] = key_o
                            tk_ids[j_s + 1] = key_id
                            tk_ws[j_s + 1] = key_w
                    for s in cutlass.range_constexpr(k_cap):
                        raw_g = tk_ids[s]
                        out_ids[op_out * k_cap + s] = (
                            (raw_g - (raw_g // n_gauss) * n_gauss)
                            if (cutlass.const_expr(modulo_n_gauss) and raw_g >= 0)
                            else raw_g
                        )
                        out_w[op_out * k_cap + s] = tk_ws[s]


@cute.jit
def _launch_contrib_dense(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    out_counts: cute.Tensor,
    out_alphas: cute.Tensor,
    out_ids: cute.Tensor,
    out_w: cute.Tensor,
    *,
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    n_gauss: int,
    k_cap: cutlass.Constexpr,
    mode: cutlass.Constexpr,
    modulo_n_gauss: cutlass.Constexpr,
):
    block_sz: cutlass.Constexpr = ((tile_size * tile_size + 31) // 32) * 32
    if n_images * tiles_x * tiles_y > 0:
        _contrib_dense_kernel(
            means2d,
            conics,
            opacities,
            offsets,
            flatten_ids,
            out_counts,
            out_alphas,
            out_ids,
            out_w,
            n_images,
            width,
            height,
            tile_size,
            tiles_x,
            tiles_y,
            n_isects,
            n_gauss,
            k_cap,
            mode,
            modulo_n_gauss,
            block_sz,
        ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream)


@cute.jit
def _launch_contrib_sparse(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    active_tiles: cute.Tensor,
    tile_offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    tile_pixel_mask: cute.Tensor,
    tile_pixel_cumsum: cute.Tensor,
    pixel_map: cute.Tensor,
    out_counts: cute.Tensor,
    out_alphas: cute.Tensor,
    out_ids: cute.Tensor,
    out_w: cute.Tensor,
    *,
    n_at: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    n_gauss: int,
    k_cap: cutlass.Constexpr,
    mode: cutlass.Constexpr,
    modulo_n_gauss: cutlass.Constexpr,
    n_words: cutlass.Constexpr,
    word_bits: cutlass.Constexpr,
):
    if n_at > 0:
        _contrib_sparse_kernel(
            means2d,
            conics,
            opacities,
            active_tiles,
            tile_offsets,
            flatten_ids,
            tile_pixel_mask,
            tile_pixel_cumsum,
            pixel_map,
            out_counts,
            out_alphas,
            out_ids,
            out_w,
            tile_size,
            tiles_x,
            tiles_y,
            n_isects,
            n_gauss,
            k_cap,
            mode,
            modulo_n_gauss,
            n_words,
            word_bits,
        ).launch(grid=[n_at, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_contrib_dense_call(
    n_images: int,
    width: int,
    height: int,
    tile_size: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    n_gauss: int,
    k_cap: int,
    mode: int,
    modulo_n_gauss: bool,
):
    from cutlass.jax import cutlass_call

    pixels = n_images * height * width
    return cutlass_call(
        _launch_contrib_dense,
        compile_key=_launch_contrib_dense,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((max(pixels, 1) if mode == 0 else 1,), jnp.int32),
            jax.ShapeDtypeStruct((max(pixels, 1) if mode == 0 else 1,), jnp.float32),
            jax.ShapeDtypeStruct((max(pixels * k_cap, 1) if mode != 0 else 1,), jnp.int32),
            jax.ShapeDtypeStruct((max(pixels * k_cap, 1) if mode != 0 else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_images=n_images,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        n_isects=n_isects,
        n_gauss=n_gauss,
        k_cap=k_cap,
        mode=mode,
        modulo_n_gauss=modulo_n_gauss,
    )


@functools.lru_cache(maxsize=256)
def _get_contrib_sparse_call(
    n_pix: int,
    n_at: int,
    tile_size: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    n_gauss: int,
    k_cap: int,
    mode: int,
    modulo_n_gauss: bool,
    n_words: int,
    word_bits: int,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        _launch_contrib_sparse,
        compile_key=_launch_contrib_sparse,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((max(n_pix, 1) if mode == 0 else 1,), jnp.int32),
            jax.ShapeDtypeStruct((max(n_pix, 1) if mode == 0 else 1,), jnp.float32),
            jax.ShapeDtypeStruct((max(n_pix * k_cap, 1) if mode != 0 else 1,), jnp.int32),
            jax.ShapeDtypeStruct((max(n_pix * k_cap, 1) if mode != 0 else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_at=n_at,
        tile_size=tile_size,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        n_isects=n_isects,
        n_gauss=n_gauss,
        k_cap=k_cap,
        mode=mode,
        modulo_n_gauss=modulo_n_gauss,
        n_words=n_words,
        word_bits=word_bits,
    )


def _safe_contrib_inputs(means2d: Array, conics: Array, opacities: Array):
    m = int(opacities.size)
    if m == 0:
        return (
            jnp.zeros((2,), dtype=jnp.float32),
            jnp.zeros((3,), dtype=jnp.float32),
            jnp.zeros((1,), dtype=jnp.float32),
        )
    return (
        means2d.astype(jnp.float32).reshape(-1),
        conics.astype(jnp.float32).reshape(-1),
        opacities.astype(jnp.float32).reshape(-1),
    )


def rasterize_num_contributing_gaussians_cute(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    del packed
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    if n_imgs == 0 or int(image_width) == 0 or int(image_height) == 0 or TH == 0 or TW == 0:
        out_shape = (*batch_shape, int(image_height), int(image_width))
        return jnp.zeros(out_shape, dtype=jnp.int32), jnp.zeros(out_shape, dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    cnt, alp, _, _ = _get_contrib_dense_call(
        n_imgs,
        int(image_width),
        int(image_height),
        int(tile_size),
        TW,
        TH,
        n_isects,
        1,
        0,
        0,
        False,
    )(
        m2d_s,
        con_s,
        opa_s,
        offsets.reshape(-1),
        fids_safe,
    )
    pixels = n_imgs * int(image_height) * int(image_width)
    return (
        cnt[:pixels].reshape(*batch_shape, int(image_height), int(image_width)),
        alp[:pixels].reshape(*batch_shape, int(image_height), int(image_width)),
    )


def rasterize_contributing_gaussian_ids_cute(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_contributing_gaussians: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    if num_contributing_gaussians.size == 0:
        K = 0
    elif isinstance(num_contributing_gaussians, jax.core.Tracer):
        K = min(int(opacities.shape[-1]) if not packed else int(opacities.size), n_isects)
    else:
        K = int(jnp.max(num_contributing_gaussians))
    if (
        K == 0
        or n_imgs == 0
        or int(image_width) == 0
        or int(image_height) == 0
        or TH == 0
        or TW == 0
    ):
        return (
            jnp.zeros((*batch_shape, int(image_height), int(image_width), K), dtype=jnp.int32),
            jnp.zeros((*batch_shape, int(image_height), int(image_width), K), dtype=jnp.float32),
        )
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    _, _, ids, ws = _get_contrib_dense_call(
        n_imgs,
        int(image_width),
        int(image_height),
        int(tile_size),
        TW,
        TH,
        n_isects,
        n_gauss,
        K,
        1,
        not packed,
    )(
        m2d_s,
        con_s,
        opa_s,
        offsets.reshape(-1),
        fids_safe,
    )
    pixels = n_imgs * int(image_height) * int(image_width)
    return (
        ids[: pixels * K].reshape(*batch_shape, int(image_height), int(image_width), K),
        ws[: pixels * K].reshape(*batch_shape, int(image_height), int(image_width), K),
    )


def rasterize_top_contributing_gaussian_ids_cute(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_depth_samples: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    S = int(num_depth_samples)
    if (
        S <= 0
        or n_imgs == 0
        or int(image_width) == 0
        or int(image_height) == 0
        or TH == 0
        or TW == 0
    ):
        return (
            jnp.zeros(
                (*batch_shape, int(image_height), int(image_width), max(S, 0)), dtype=jnp.int32
            ),
            jnp.zeros(
                (*batch_shape, int(image_height), int(image_width), max(S, 0)), dtype=jnp.float32
            ),
        )
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    _, _, ids, ws = _get_contrib_dense_call(
        n_imgs,
        int(image_width),
        int(image_height),
        int(tile_size),
        TW,
        TH,
        n_isects,
        n_gauss,
        S,
        2,
        not packed,
    )(
        m2d_s,
        con_s,
        opa_s,
        offsets.reshape(-1),
        fids_safe,
    )
    pixels = n_imgs * int(image_height) * int(image_width)
    return (
        ids[: pixels * S].reshape(*batch_shape, int(image_height), int(image_width), S),
        ws[: pixels * S].reshape(*batch_shape, int(image_height), int(image_width), S),
    )


def rasterize_num_contributing_gaussians_sparse_cute(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    del image_width, image_height, packed
    P = int(pixel_map.shape[0])
    AT = int(active_tiles.shape[0])
    if P == 0 or AT == 0:
        return jnp.zeros((P,), dtype=jnp.int32), jnp.zeros((P,), dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    word_bits = 64 if tile_pixel_mask.dtype == jnp.uint64 else 32
    n_words = int(tile_pixel_mask.shape[-1])
    cnt, alp, _, _ = _get_contrib_sparse_call(
        P,
        AT,
        int(tile_size),
        int(tile_width),
        int(tile_height),
        n_isects,
        1,
        0,
        0,
        False,
        n_words,
        word_bits,
    )(
        m2d_s,
        con_s,
        opa_s,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tile_pixel_mask.reshape(-1),
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
    )
    return cnt[:P], alp[:P]


def rasterize_contributing_gaussian_ids_sparse_cute(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_contributing_gaussians: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    del image_width, image_height
    P = int(pixel_map.shape[0])
    AT = int(active_tiles.shape[0])
    if P == 0:
        return jnp.zeros((0, 0), dtype=jnp.int32), jnp.zeros((0, 0), dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    if isinstance(num_contributing_gaussians, jax.core.Tracer):
        K = min(int(opacities.shape[-1]) if not packed else int(opacities.size), n_isects)
    else:
        K = int(jnp.max(num_contributing_gaussians))
    if K == 0 or AT == 0:
        return jnp.full((P, K), -1, dtype=jnp.int32), jnp.zeros((P, K), dtype=jnp.float32)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    word_bits = 64 if tile_pixel_mask.dtype == jnp.uint64 else 32
    n_words = int(tile_pixel_mask.shape[-1])
    _, _, ids, ws = _get_contrib_sparse_call(
        P,
        AT,
        int(tile_size),
        int(tile_width),
        int(tile_height),
        n_isects,
        n_gauss,
        K,
        1,
        not packed,
        n_words,
        word_bits,
    )(
        m2d_s,
        con_s,
        opa_s,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tile_pixel_mask.reshape(-1),
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
    )
    return ids[: P * K].reshape(P, K), ws[: P * K].reshape(P, K)


def rasterize_top_contributing_gaussian_ids_sparse_cute(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_depth_samples: int,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    del image_width, image_height
    P = int(pixel_map.shape[0])
    S = int(num_depth_samples)
    AT = int(active_tiles.shape[0])
    if P == 0 or S <= 0:
        return jnp.zeros((P, max(S, 0)), dtype=jnp.int32), jnp.zeros(
            (P, max(S, 0)), dtype=jnp.float32
        )
    if AT == 0:
        return jnp.full((P, S), -1, dtype=jnp.int32), jnp.zeros((P, S), dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    word_bits = 64 if tile_pixel_mask.dtype == jnp.uint64 else 32
    n_words = int(tile_pixel_mask.shape[-1])
    _, _, ids, ws = _get_contrib_sparse_call(
        P,
        AT,
        int(tile_size),
        int(tile_width),
        int(tile_height),
        n_isects,
        n_gauss,
        S,
        2,
        not packed,
        n_words,
        word_bits,
    )(
        m2d_s,
        con_s,
        opa_s,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tile_pixel_mask.reshape(-1),
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
    )
    return ids[: P * S].reshape(P, S), ws[: P * S].reshape(P, S)


# ---------------------------------------------------------------------------
# 5. rasterize_to_indices_in_range[_2dgs] (2-pass GPU count + emit)
# ---------------------------------------------------------------------------


@cute.kernel
def _indices_in_range_kernel(
    transmittances: cute.Tensor,  # [I * H * W] f32
    means2d: cute.Tensor,  # [M * 2] f32
    geom: cute.Tensor,  # conics [M * 3] (3DGS) or ray_transforms [M * 9] (2DGS)
    opacities: cute.Tensor,  # [M] f32
    offsets: cute.Tensor,  # [I * TH * TW] i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    in_pix_offsets: cute.Tensor,  # [I * TH * TW * ts * ts] i32 (when emit) or [1]
    out_counts: cute.Tensor,  # [I * TH * TW * ts * ts] i32 (when not emit) or [1]
    out_g: cute.Tensor,  # [total] i32 (when emit) or [1]
    out_p: cute.Tensor,  # [total] i32 (when emit) or [1]
    out_i: cute.Tensor,  # [total] i32 (when emit) or [1]
    range_start: int,
    range_end: int,
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    is_2dgs: cutlass.Constexpr,
    emit: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    warp = tid >> 5
    lane = tid & 31

    pixels_per_tile: cutlass.Constexpr = tile_size * tile_size
    batch_sz: cutlass.Constexpr = (
        128 if ((is_2dgs or emit) and block_sz >= 128) else (256 if block_sz >= 256 else block_sz)
    )
    use_coal_buf: cutlass.Constexpr = emit and (block_sz <= 256)
    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(batch_sz))
    s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(batch_sz))
    s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(batch_sz))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(batch_sz))
    s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(1 if is_2dgs else batch_sz))
    s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(1 if is_2dgs else batch_sz))
    s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(1 if is_2dgs else batch_sz))
    s_rt = smem.allocate_tensor(cutlass.Float32, cute.make_layout(batch_sz * 9 if is_2dgs else 1))
    # Odd-stride 17 avoids SMEM bank conflicts while coalescing 16-wide global writes per pixel
    s_buf = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout(block_sz * 17 if use_coal_buf else 1)
    )

    num_tiles = tiles_x * tiles_y
    img_id = tile_global // num_tiles
    tile_local = tile_global - img_id * num_tiles
    ty = tile_local // tiles_x
    tx = tile_local - ty * tiles_x

    local_y = tid // tile_size
    local_x = tid - local_y * tile_size
    px = tx * tile_size + local_x
    py = ty * tile_size + local_y
    in_tile = tid < pixels_per_tile
    in_img = in_tile and (px < width) and (py < height)
    pt_idx = tile_global * pixels_per_tile + tid

    t_start = cute.min(cute.max(offsets[tile_global], cutlass.Int32(0)), cutlass.Int32(n_isects))
    t_end = (
        cute.min(offsets[tile_global + 1], cutlass.Int32(n_isects))
        if tile_global + 1 < n_images * num_tiles
        else cutlass.Int32(n_isects)
    )
    b_start = t_start + range_start * pixels_per_tile
    b_end = cute.min(t_end, t_start + range_end * pixels_per_tile)

    cnt = cutlass.Int32(0)
    buf_n = cutlass.Int32(0)
    pix_in_img = py * width + px
    px_f = cute.Float32(px) + cute.Float32(0.5)
    py_f = cute.Float32(py) + cute.Float32(0.5)
    T = cute.Float32(0.0)
    pos = cutlass.Int32(0)
    if in_img:
        T = transmittances[img_id * height * width + pix_in_img]
        if cutlass.const_expr(emit):
            pos = in_pix_offsets[pt_idx]
    done = (not in_img) or (T <= cute.Float32(TRANSMITTANCE_THRESHOLD))

    if b_start < b_end:
        batch_start = b_start
        block_active = _syncthreads_or(
            cutlass.Int32(0) if done else cutlass.Int32(1)
        ) != cutlass.Int32(0)
        while batch_start < b_end and block_active:
            b_len = cute.min(cutlass.Int32(batch_sz), b_end - batch_start)
            if tid < b_len:
                g = flatten_ids[batch_start + tid]
                s_gid[tid] = g
                if g >= 0:
                    s_mx[tid] = means2d[g * 2]
                    s_my[tid] = means2d[g * 2 + 1]
                    s_op[tid] = opacities[g]
                    if cutlass.const_expr(is_2dgs):
                        gb = g * 9
                        m00 = geom[gb]
                        m01 = geom[gb + 1]
                        m02 = geom[gb + 2]
                        m10 = geom[gb + 3]
                        m11 = geom[gb + 4]
                        m12 = geom[gb + 5]
                        m20 = geom[gb + 6]
                        m21 = geom[gb + 7]
                        m22 = geom[gb + 8]
                        rb = tid * 9
                        # Precompute ray-plane cofactors once per Gaussian in SMEM
                        s_rt[rb] = m22 * m11 - m21 * m12
                        s_rt[rb + 1] = m02 * m21 - m01 * m22
                        s_rt[rb + 2] = m01 * m12 - m02 * m11
                        s_rt[rb + 3] = m20 * m12 - m22 * m10
                        s_rt[rb + 4] = m00 * m22 - m02 * m20
                        s_rt[rb + 5] = m02 * m10 - m00 * m12
                        s_rt[rb + 6] = m21 * m10 - m20 * m11
                        s_rt[rb + 7] = m01 * m20 - m00 * m21
                        s_rt[rb + 8] = m00 * m11 - m01 * m10
                    else:
                        s_c0[tid] = geom[g * 3]
                        s_c1[tid] = geom[g * 3 + 1]
                        s_c2[tid] = geom[g * 3 + 2]
            cute.arch.sync_threads()

            if cutlass.const_expr(use_coal_buf):
                k = cutlass.Int32(0)
                while k < b_len:
                    if not done:
                        g = s_gid[k]
                        if g >= 0:
                            valid_g = False
                            sigma = cute.Float32(0.0)
                            if cutlass.const_expr(is_2dgs):
                                rb = k * 9
                                z2 = s_rt[rb + 6] * px_f + s_rt[rb + 7] * py_f + s_rt[rb + 8]
                                if z2 > cute.Float32(1e-12) or z2 < cute.Float32(-1e-12):
                                    z0 = s_rt[rb] * px_f + s_rt[rb + 1] * py_f + s_rt[rb + 2]
                                    z1 = s_rt[rb + 3] * px_f + s_rt[rb + 4] * py_f + s_rt[rb + 5]
                                    inv_z = cute.arch.rcp_approx(z2)
                                    u = z0 * inv_z
                                    v = z1 * inv_z
                                    gw3 = u * u + v * v
                                    dx = s_mx[k] - px_f
                                    dy = s_my[k] - py_f
                                    gw2 = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                                    sigma = cute.Float32(0.5) * cute.arch.fmin(gw3, gw2)
                                    valid_g = True
                            else:
                                dx = s_mx[k] - px_f
                                dy = s_my[k] - py_f
                                sigma = (
                                    cute.Float32(0.5) * (s_c0[k] * dx * dx + s_c2[k] * dy * dy)
                                    + s_c1[k] * dx * dy
                                )
                                if sigma >= cute.Float32(0.0):
                                    valid_g = True

                            if valid_g:
                                alpha = cute.arch.fmin(
                                    cute.Float32(MAX_ALPHA),
                                    s_op[k] * cute.exp2(cute.Float32(-_LOG2E) * sigma),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    next_T = T * (cute.Float32(1.0) - alpha)
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done = True
                                    else:
                                        s_buf[tid * 17 + buf_n] = g
                                        buf_n += 1
                                        T = next_T
                    if cute.arch.vote_any_sync(buf_n == cutlass.Int32(16)):
                        flush_mask = cutlass.Uint32(
                            cute.arch.vote_ballot_sync(buf_n >= cutlass.Int32(8))
                        )
                        for t in range(32):
                            if (
                                (flush_mask >> cutlass.Uint32(t)) & cutlass.Uint32(1)
                            ) != cutlass.Uint32(0):
                                n_t = cute.arch.shuffle_sync(buf_n, t)
                                p_t = cute.arch.shuffle_sync(pos, t)
                                px_t = cute.arch.shuffle_sync(pix_in_img, t)
                                if lane < n_t:
                                    out_g[p_t + lane] = s_buf[(warp * 32 + t) * 17 + lane]
                                    out_p[p_t + lane] = px_t
                                    out_i[p_t + lane] = img_id
                        cute.arch.sync_warp()
                        if buf_n >= cutlass.Int32(8):
                            pos = pos + buf_n
                            buf_n = cutlass.Int32(0)
                    k += 1
            else:
                if not done:
                    k = cutlass.Int32(0)
                    while k < b_len and not done:
                        g = s_gid[k]
                        if g >= 0:
                            valid_g = False
                            sigma = cute.Float32(0.0)
                            if cutlass.const_expr(is_2dgs):
                                rb = k * 9
                                z2 = s_rt[rb + 6] * px_f + s_rt[rb + 7] * py_f + s_rt[rb + 8]
                                if z2 > cute.Float32(1e-12) or z2 < cute.Float32(-1e-12):
                                    z0 = s_rt[rb] * px_f + s_rt[rb + 1] * py_f + s_rt[rb + 2]
                                    z1 = s_rt[rb + 3] * px_f + s_rt[rb + 4] * py_f + s_rt[rb + 5]
                                    inv_z = cute.arch.rcp_approx(z2)
                                    u = z0 * inv_z
                                    v = z1 * inv_z
                                    gw3 = u * u + v * v
                                    dx = s_mx[k] - px_f
                                    dy = s_my[k] - py_f
                                    gw2 = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                                    sigma = cute.Float32(0.5) * cute.arch.fmin(gw3, gw2)
                                    valid_g = True
                            else:
                                dx = s_mx[k] - px_f
                                dy = s_my[k] - py_f
                                sigma = (
                                    cute.Float32(0.5) * (s_c0[k] * dx * dx + s_c2[k] * dy * dy)
                                    + s_c1[k] * dx * dy
                                )
                                if sigma >= cute.Float32(0.0):
                                    valid_g = True

                            if valid_g:
                                alpha = cute.arch.fmin(
                                    cute.Float32(MAX_ALPHA),
                                    s_op[k] * cute.exp2(cute.Float32(-_LOG2E) * sigma),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    next_T = T * (cute.Float32(1.0) - alpha)
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done = True
                                    else:
                                        if cutlass.const_expr(emit):
                                            out_g[pos] = g
                                            out_p[pos] = pix_in_img
                                            out_i[pos] = img_id
                                            pos += 1
                                        else:
                                            cnt += 1
                                        T = next_T
                        k += 1

            block_active = _syncthreads_or(
                cutlass.Int32(0) if done else cutlass.Int32(1)
            ) != cutlass.Int32(0)
            batch_start += batch_sz

        if cutlass.const_expr(use_coal_buf):
            flush_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(buf_n > cutlass.Int32(0)))
            for t in range(32):
                if ((flush_mask >> cutlass.Uint32(t)) & cutlass.Uint32(1)) != cutlass.Uint32(0):
                    n_t = cute.arch.shuffle_sync(buf_n, t)
                    p_t = cute.arch.shuffle_sync(pos, t)
                    px_t = cute.arch.shuffle_sync(pix_in_img, t)
                    if lane < n_t:
                        out_g[p_t + lane] = s_buf[(warp * 32 + t) * 17 + lane]
                        out_p[p_t + lane] = px_t
                        out_i[p_t + lane] = img_id

    if cutlass.const_expr(not emit):
        if in_tile:
            out_counts[pt_idx] = cnt


@cute.jit
def _launch_indices_in_range(
    stream: cuda.CUstream,
    transmittances: cute.Tensor,
    means2d: cute.Tensor,
    geom: cute.Tensor,
    opacities: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    in_pix_offsets: cute.Tensor,
    out_counts: cute.Tensor,
    out_g: cute.Tensor,
    out_p: cute.Tensor,
    out_i: cute.Tensor,
    *,
    range_start: int,
    range_end: int,
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    is_2dgs: cutlass.Constexpr,
    emit: cutlass.Constexpr,
):
    block_sz: cutlass.Constexpr = ((tile_size * tile_size + 31) // 32) * 32
    if n_images * tiles_x * tiles_y > 0:
        _indices_in_range_kernel(
            transmittances,
            means2d,
            geom,
            opacities,
            offsets,
            flatten_ids,
            in_pix_offsets,
            out_counts,
            out_g,
            out_p,
            out_i,
            range_start,
            range_end,
            n_images,
            width,
            height,
            tile_size,
            tiles_x,
            tiles_y,
            n_isects,
            is_2dgs,
            emit,
            block_sz,
        ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_indices_in_range_call(
    range_start: int,
    range_end: int,
    n_images: int,
    width: int,
    height: int,
    tile_size: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    total_out: int,
    is_2dgs: bool,
    emit: bool,
):
    from cutlass.jax import cutlass_call

    n_slots = n_images * tiles_x * tiles_y * tile_size * tile_size
    c_n = max(n_slots, 1) if not emit else 1
    o_n = max(total_out, 1) if emit else 1
    return cutlass_call(
        _launch_indices_in_range,
        compile_key=_launch_indices_in_range,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((c_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        range_start=range_start,
        range_end=range_end,
        n_images=n_images,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tiles_x,
        tiles_y=tiles_y,
        n_isects=n_isects,
        is_2dgs=is_2dgs,
        emit=emit,
    )


def _rasterize_to_indices_in_range_cute_impl(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    geom: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    *,
    is_2dgs: bool,
) -> tuple[Array, Array, Array]:
    offsets = jnp.asarray(isect_offsets, dtype=jnp.int32)
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(offsets.shape[:-2])) if offsets.ndim > 2 else 1
    n_isects = int(flatten_ids.shape[0])
    if (
        n_imgs == 0
        or int(image_width) == 0
        or int(image_height) == 0
        or TH == 0
        or TW == 0
        or n_isects == 0
        or range_end <= range_start
        or int(opacities.size) == 0
    ):
        z = jnp.zeros((0,), dtype=jnp.int32)
        return z, z, z

    # A tile holds at most n_isects intersections, so batches from ceil(n_isects / tile_size**2)
    # on are empty. Clamping to that bound leaves the result unchanged and keeps the kernel's
    # Int32 range arguments and range * tile_size**2 from wrapping for huge ranges.
    max_batches = -(-n_isects // (int(tile_size) * int(tile_size)))
    range_start = min(int(range_start), max_batches)
    range_end = min(int(range_end), max_batches)

    t_f = jnp.asarray(transmittances, dtype=jnp.float32).reshape(-1)
    m_f = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1)
    g_f = jnp.asarray(geom, dtype=jnp.float32).reshape(-1)
    o_f = jnp.asarray(opacities, dtype=jnp.float32).reshape(-1)
    off_f = offsets.reshape(-1)
    fids_f = jnp.asarray(flatten_ids, dtype=jnp.int32).reshape(-1)
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)

    counts = _get_indices_in_range_call(
        int(range_start),
        int(range_end),
        n_imgs,
        int(image_width),
        int(image_height),
        int(tile_size),
        TW,
        TH,
        n_isects,
        0,
        is_2dgs,
        False,
    )(t_f, m_f, g_f, o_f, off_f, fids_f, d_i32)[0]
    n_slots = n_imgs * TH * TW * int(tile_size) * int(tile_size)
    counts = counts[:n_slots]
    cum = jnp.cumsum(counts, dtype=jnp.int32)
    if isinstance(cum, jax.core.Tracer):
        raise ValueError(
            "rasterize_to_indices_in_range has a data-dependent output shape and cannot be traced inside jax.jit"
        )
    total = int(cum[-1])
    if total == 0:
        z = jnp.zeros((0,), dtype=jnp.int32)
        return z, z, z
    pix_offsets = cum - counts
    alloc_out = _bucket_pairs(total)
    _, out_g, out_p, out_i = _get_indices_in_range_call(
        int(range_start),
        int(range_end),
        n_imgs,
        int(image_width),
        int(image_height),
        int(tile_size),
        TW,
        TH,
        n_isects,
        alloc_out,
        is_2dgs,
        True,
    )(t_f, m_f, g_f, o_f, off_f, fids_f, pix_offsets)
    return out_g[:total], out_p[:total], out_i[:total]


def rasterize_to_indices_in_range_cute(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    return _rasterize_to_indices_in_range_cute_impl(
        range_start,
        range_end,
        transmittances,
        means2d,
        conics,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        is_2dgs=False,
    )


def rasterize_to_indices_in_range_2dgs_cute(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    ray_transforms: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    return _rasterize_to_indices_in_range_cute_impl(
        range_start,
        range_end,
        transmittances,
        means2d,
        ray_transforms,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        is_2dgs=True,
    )


__all__ = [
    "isect_tiles_sparse_cute",
    "rasterize_to_pixels_sparse_cute",
    "rasterize_num_contributing_gaussians_cute",
    "rasterize_num_contributing_gaussians_sparse_cute",
    "rasterize_contributing_gaussian_ids_cute",
    "rasterize_contributing_gaussian_ids_sparse_cute",
    "rasterize_top_contributing_gaussian_ids_cute",
    "rasterize_top_contributing_gaussian_ids_sparse_cute",
    "rasterize_to_indices_in_range_cute",
    "rasterize_to_indices_in_range_2dgs_cute",
]
