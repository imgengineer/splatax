# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL contributing-Gaussian count and ID query kernels."""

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

from .._backend_utils import _safe_contrib_inputs
from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ._common import _syncthreads_or
from ._sparse_common import (
    _LOG2E,
    _decode_active_tile_pits,
)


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
