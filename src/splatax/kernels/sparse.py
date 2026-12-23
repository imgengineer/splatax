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

from .._backend_utils import _check_isects, _isect_end_offsets
from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import (
    _normalize_backgrounds,
    _normalize_tile_masks,
)
from ..pallas._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)
from ._common import (
    _red_add_gpu,
    _syncthreads_or,
    _warp_sum,
    _zero_vec4,
)
from ._sparse_common import (
    _LOG2E as _LOG2E,
    _decode_active_tile_pits as _decode_active_tile_pits,
)
from ._sparse_contrib import (
    _contrib_dense_kernel as _contrib_dense_kernel,
    _contrib_sparse_kernel as _contrib_sparse_kernel,
    _get_contrib_dense_call as _get_contrib_dense_call,
    _get_contrib_sparse_call as _get_contrib_sparse_call,
    _launch_contrib_dense as _launch_contrib_dense,
    _launch_contrib_sparse as _launch_contrib_sparse,
    rasterize_contributing_gaussian_ids_cute as rasterize_contributing_gaussian_ids_cute,
    rasterize_contributing_gaussian_ids_sparse_cute as rasterize_contributing_gaussian_ids_sparse_cute,
    rasterize_num_contributing_gaussians_cute as rasterize_num_contributing_gaussians_cute,
    rasterize_num_contributing_gaussians_sparse_cute as rasterize_num_contributing_gaussians_sparse_cute,
    rasterize_top_contributing_gaussian_ids_cute as rasterize_top_contributing_gaussian_ids_cute,
    rasterize_top_contributing_gaussian_ids_sparse_cute as rasterize_top_contributing_gaussian_ids_sparse_cute,
)
from ._sparse_indices import (
    _get_indices_in_range_call as _get_indices_in_range_call,
    _indices_in_range_kernel as _indices_in_range_kernel,
    _launch_indices_in_range as _launch_indices_in_range,
    _rasterize_to_indices_in_range_cute_impl as _rasterize_to_indices_in_range_cute_impl,
    rasterize_to_indices_in_range_2dgs_cute as rasterize_to_indices_in_range_2dgs_cute,
    rasterize_to_indices_in_range_cute as rasterize_to_indices_in_range_cute,
)
from .isect import _bucket_pairs
from .pair_sort import sort_pairs_by_tile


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
    cum_ord = _isect_end_offsets(counts_ord, at)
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
        total = _check_isects(int(pair_count))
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


__all__ = [
    "isect_tiles_sparse_cute",
    "rasterize_contributing_gaussian_ids_cute",
    "rasterize_contributing_gaussian_ids_sparse_cute",
    "rasterize_num_contributing_gaussians_cute",
    "rasterize_num_contributing_gaussians_sparse_cute",
    "rasterize_to_indices_in_range_2dgs_cute",
    "rasterize_to_indices_in_range_cute",
    "rasterize_to_pixels_sparse_cute",
    "rasterize_top_contributing_gaussian_ids_cute",
    "rasterize_top_contributing_gaussian_ids_sparse_cute",
]
