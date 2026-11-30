"""CuTe DSL 3DGS tile-sorted forward & backward rasterizer with SMEM batching & warp-vote skip."""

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
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ._common import _NEG_LOG2E, _warp_sum


@cute.kernel
def _zero_rast_grads_kernel(
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_absgrad: cute.Tensor,
    n_gauss: int,
    bg_elems: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    compute_absgrad: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    if i < n_gauss:
        g_means2d[i * 2] = z
        g_means2d[i * 2 + 1] = z
        g_conics[i * 3] = z
        g_conics[i * 3 + 1] = z
        g_conics[i * 3 + 2] = z
        g_opacities[i] = z
        base_c = i * cdim
        for c in cutlass.range_constexpr(cdim):
            g_colors[base_c + c] = z
        if cutlass.const_expr(compute_absgrad):
            g_absgrad[i * 2] = z
            g_absgrad[i * 2 + 1] = z
    if cutlass.const_expr(has_bg):
        if i < bg_elems:
            g_bg[i] = z
    else:
        if i == 0:
            g_bg[0] = z
    if cutlass.const_expr(not compute_absgrad):
        if i == 0:
            g_absgrad[0] = z


@cute.kernel
def _forward_3dgs_kernel(
    means2d: cute.Tensor,  # [M * 2] f32
    conics: cute.Tensor,  # [M * 3] f32
    colors: cute.Tensor,  # [M * D] f32
    opacities: cute.Tensor,  # [M] f32
    offsets: cute.Tensor,  # [I * TH * TW] i64/i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    backgrounds: cute.Tensor,  # [I * D] f32 (or [1])
    masks: cute.Tensor,  # [I * TH * TW] i8 (or [1])
    pair_count: cute.Tensor,  # [1] i32 (unused when has_pair_count=False)
    out_rgb: cute.Tensor,  # [I * H * W * D] f32
    out_alpha: cute.Tensor,  # [I * H * W] f32
    out_final_t: cute.Tensor,  # [I * H * W] f32
    out_last_local: cute.Tensor,  # [I * H * W] i32 (-1 if no hits)
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid % 32

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    tile_local = tile_global % num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local % tiles_x

    tile_enabled = True
    if cutlass.const_expr(has_mask):
        tile_enabled = masks[tile_global] != 0

    start = cutlass.Int32(offsets[tile_global])
    end = cutlass.Int32(n_isects)
    if tile_global + 1 < n_images * num_tiles_per_img:
        end = cutlass.Int32(offsets[tile_global + 1])
    elif cutlass.const_expr(has_pair_count):
        end = cute.min(
            cute.max(cutlass.Int32(pair_count[0]), cutlass.Int32(0)),
            cutlass.Int32(n_isects),
        )
    if not tile_enabled:
        end = start

    pixels_per_tile = tile_size * tile_size
    if cutlass.const_expr(pixels_per_tile <= 256):
        # Fast path: 1 thread per pixel, 64-Gaussian SMEM batching + block early-out
        smem = SmemAllocator()
        fwd_batch: cutlass.Constexpr = 64 if block_sz >= 64 else block_sz
        s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(fwd_batch))
        s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        cache_col = cdim <= 4
        s_col = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(fwd_batch * cdim if cache_col else 1)
        )
        s_active = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2))

        in_tile = tid < pixels_per_tile
        if cutlass.const_expr(tile_size == 16):
            warp = tid // 32
            px = tx * 16 + (warp & 1) * 8 + (lane & 7)
            py = ty * 16 + (warp >> 1) * 4 + (lane >> 3)
        else:
            px = tx * tile_size + (tid % tile_size)
            py = ty * tile_size + (tid // tile_size)
        in_image = in_tile and px < width and py < height
        px_f = cute.Float32(px) + 0.5
        py_f = cute.Float32(py) + 0.5

        acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
        for c in cutlass.range_constexpr(cdim):
            acc[c] = cute.Float32(0.0)
        T = cute.Float32(1.0)
        last_local = cutlass.Int32(-1)
        done = not in_image

        batch_start = start
        block_active = True
        parity = cutlass.Int32(0)
        while batch_start < end and block_active:
            batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
            if tid == 0:
                s_active[parity] = cutlass.Int32(0)
            if tid < batch_len:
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
                        base_c = g * cdim
                        s_base = tid * cdim
                        for c in cutlass.range_constexpr(cdim):
                            s_col[s_base + c] = colors[base_c + c]
            cute.arch.sync_threads()

            if not done:
                k = cutlass.Int32(0)
                while k < batch_len and not done:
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
                            alpha = cute.min(
                                cute.Float32(MAX_ALPHA),
                                s_op[k] * cute.exp2(cute.Float32(_NEG_LOG2E) * sigma),
                            )
                            if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                next_T = T * (cute.Float32(1.0) - alpha)
                                if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                    done = True
                                else:
                                    fac = alpha * T
                                    if cutlass.const_expr(cache_col):
                                        s_base = k * cdim
                                        for c in cutlass.range_constexpr(cdim):
                                            acc[c] = acc[c] + fac * s_col[s_base + c]
                                    else:
                                        base_c = g * cdim
                                        for c in cutlass.range_constexpr(cdim):
                                            acc[c] = acc[c] + fac * colors[base_c + c]
                                    T = next_T
                                    last_local = (batch_start - start) + k
                    k += 1

            any_w = cute.arch.vote_any_sync(not done)
            if lane == 0 and any_w:
                s_active[parity] = cutlass.Int32(1)
            cute.arch.sync_threads()
            block_active = s_active[parity] != 0
            parity = cutlass.Int32(1) - parity
            batch_start += fwd_batch

        if in_image:
            pix_idx = (img_id * height + py) * width + px
            for c in cutlass.range_constexpr(cdim):
                val = acc[c]
                if cutlass.const_expr(has_bg):
                    val = val + T * backgrounds[img_id * cdim + c]
                out_rgb[pix_idx * cdim + c] = val
            out_alpha[pix_idx] = cute.Float32(1.0) - T
            if cutlass.const_expr(save_bwd_state):
                out_final_t[pix_idx] = T
                out_last_local[pix_idx] = last_local
    else:
        for local in range(tid, pixels_per_tile, block_sz):
            px = tx * tile_size + local % tile_size
            py = ty * tile_size + local // tile_size
            if px < width and py < height:
                pix_idx = (img_id * height + py) * width + px
                px_f = cute.Float32(px) + 0.5
                py_f = cute.Float32(py) + 0.5
                acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
                for c in cutlass.range_constexpr(cdim):
                    acc[c] = cute.Float32(0.0)
                T = cute.Float32(1.0)
                last_local = cutlass.Int32(-1)
                idx = start
                done = False
                while idx < end and not done:
                    g = flatten_ids[idx]
                    if g < 0:
                        done = True
                    else:
                        dx = means2d[g * 2] - px_f
                        dy = means2d[g * 2 + 1] - py_f
                        c0 = conics[g * 3]
                        c1 = conics[g * 3 + 1]
                        c2 = conics[g * 3 + 2]
                        sigma = cute.Float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                        if sigma >= cute.Float32(0.0):
                            alpha = cute.min(
                                cute.Float32(MAX_ALPHA),
                                opacities[g] * cute.exp2(cute.Float32(_NEG_LOG2E) * sigma),
                            )
                            if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                next_T = T * (cute.Float32(1.0) - alpha)
                                if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                    done = True
                                else:
                                    fac = alpha * T
                                    for c in cutlass.range_constexpr(cdim):
                                        acc[c] = acc[c] + fac * colors[g * cdim + c]
                                    T = next_T
                                    last_local = idx - start
                    idx += 1

                for c in cutlass.range_constexpr(cdim):
                    val = acc[c]
                    if cutlass.const_expr(has_bg):
                        val = val + T * backgrounds[img_id * cdim + c]
                    out_rgb[pix_idx * cdim + c] = val
                out_alpha[pix_idx] = cute.Float32(1.0) - T
                if cutlass.const_expr(save_bwd_state):
                    out_final_t[pix_idx] = T
                    out_last_local[pix_idx] = last_local


@cute.kernel
def _backward_3dgs_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_absgrad: cute.Tensor,
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    compute_absgrad: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32
    n_warps = block_sz // 32

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(block_sz))
    s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    cache_col = cdim <= 4
    s_col = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(block_sz * cdim if cache_col else 1)
    )
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8))

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    tile_local = tile_global % num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local % tiles_x

    tile_enabled = True
    if cutlass.const_expr(has_mask):
        tile_enabled = masks[tile_global] != 0

    pixels_per_tile = tile_size * tile_size
    in_tile = tid < pixels_per_tile
    if cutlass.const_expr(tile_size == 16):
        px = tx * 16 + (warp & 1) * 8 + (lane & 7)
        py = ty * 16 + (warp >> 1) * 4 + (lane >> 3)
    else:
        px = tx * tile_size + (tid % tile_size)
        py = ty * tile_size + (tid // tile_size)
    in_image = in_tile and px < width and py < height
    pix_idx = (img_id * height + py) * width + px

    start = cutlass.Int32(offsets[tile_global])
    my_last = cutlass.Int32(-1)
    T_final = cute.Float32(1.0)
    v_a = cute.Float32(0.0)
    bg_dot = cute.Float32(0.0)
    vr = cute.make_rmem_tensor(cdim, cutlass.Float32)
    buf = cute.make_rmem_tensor(cdim, cutlass.Float32)
    for c in cutlass.range_constexpr(cdim):
        vr[c] = cute.Float32(0.0)
        buf[c] = cute.Float32(0.0)

    if in_image:
        my_last = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
        T_final = final_t[pix_idx]
        v_a = v_alpha[pix_idx]
        for c in cutlass.range_constexpr(cdim):
            g_c = v_rgb[pix_idx * cdim + c]
            vr[c] = g_c
            if cutlass.const_expr(has_bg):
                bg_dot += backgrounds[img_id * cdim + c] * g_c

    if cutlass.const_expr(has_bg):
        for c in cutlass.range_constexpr(cdim):
            bg_grad = T_final * vr[c] if in_image else cute.Float32(0.0)
            bg_grad = _warp_sum(bg_grad)
            if lane == 0 and bg_grad != 0.0:
                cute.arch.atomic_add(g_bg.iterator + img_id * cdim + c, bg_grad)

    # Warp max & block max of last hit index
    warp_max_last = cute.arch.warp_redux_sync(my_last, "max")
    if lane == 0:
        s_wmax[warp] = warp_max_last
    cute.arch.sync_threads()
    block_max_last = cutlass.Int32(-1)
    for w_i in cutlass.range_constexpr(n_warps):
        block_max_last = cute.max(block_max_last, s_wmax[w_i])

    T = T_final
    px_f = cute.Float32(px) + 0.5
    py_f = cute.Float32(py) + 0.5

    chunk_end = block_max_last + 1
    while chunk_end > 0:
        chunk_start = cute.max(cutlass.Int32(0), chunk_end - block_sz)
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
                    base_c = g * cdim
                    s_base = tid * cdim
                    for c in cutlass.range_constexpr(cdim):
                        s_col[s_base + c] = colors[base_c + c]
        cute.arch.sync_threads()

        if chunk_start <= warp_max_last:
            k = cute.min(chunk_len - 1, warp_max_last - chunk_start)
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
                raw_alpha = cute.Float32(0.0)
                alpha = cute.Float32(0.0)

                if g >= 0 and in_image and step <= my_last:
                    dx = s_mx[k] - px_f
                    dy = s_my[k] - py_f
                    c0 = s_c0[k]
                    c1 = s_c1[k]
                    c2 = s_c2[k]
                    sigma = cute.Float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                    if sigma >= cute.Float32(0.0):
                        vis = cute.exp2(cute.Float32(_NEG_LOG2E) * sigma)
                        raw_alpha = s_op[k] * vis
                        alpha = cute.min(cute.Float32(MAX_ALPHA), raw_alpha)
                        if alpha >= cute.Float32(ALPHA_THRESHOLD):
                            hit = True

                # Skip all 9-11 warp reductions & global atomics if 0 of 32 lanes hit g!
                if cute.arch.vote_any_sync(hit):
                    g_mx = cute.Float32(0.0)
                    g_my = cute.Float32(0.0)
                    g_ax = cute.Float32(0.0)
                    g_ay = cute.Float32(0.0)
                    g_c0 = cute.Float32(0.0)
                    g_c1 = cute.Float32(0.0)
                    g_c2 = cute.Float32(0.0)
                    g_op = cute.Float32(0.0)
                    gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)
                    for c in cutlass.range_constexpr(cdim):
                        gc_local[c] = cute.Float32(0.0)

                    if hit:
                        ra = cute.arch.rcp_approx(
                            cute.max(
                                cute.Float32(MIN_ONE_MINUS_ALPHA),
                                cute.Float32(1.0) - alpha,
                            )
                        )
                        T *= ra
                        fac = alpha * T
                        va_term = T_final * ra * (v_a - bg_dot)
                        if cutlass.const_expr(cache_col):
                            s_base = k * cdim
                            for c in cutlass.range_constexpr(cdim):
                                col_c = s_col[s_base + c]
                                gc_local[c] = fac * vr[c]
                                va_term += (col_c * T - buf[c] * ra) * vr[c]
                                buf[c] = buf[c] + col_c * fac
                        else:
                            base_c = g * cdim
                            for c in cutlass.range_constexpr(cdim):
                                col_c = colors[base_c + c]
                                gc_local[c] = fac * vr[c]
                                va_term += (col_c * T - buf[c] * ra) * vr[c]
                                buf[c] = buf[c] + col_c * fac
                        if raw_alpha <= cute.Float32(MAX_ALPHA):
                            v_sigma = -raw_alpha * va_term
                            vx = v_sigma * dx
                            vy = v_sigma * dy
                            g_op = vis * va_term
                            g_c0 = cute.Float32(0.5) * vx * dx
                            g_c1 = vx * dy
                            g_c2 = cute.Float32(0.5) * vy * dy
                            g_mx = c0 * vx + c1 * vy
                            g_my = c1 * vx + c2 * vy
                            if cutlass.const_expr(compute_absgrad):
                                g_ax = cute.abs(g_mx)
                                g_ay = cute.abs(g_my)

                    g_mx = _warp_sum(g_mx)
                    g_my = _warp_sum(g_my)
                    g_c0 = _warp_sum(g_c0)
                    g_c1 = _warp_sum(g_c1)
                    g_c2 = _warp_sum(g_c2)
                    g_op = _warp_sum(g_op)
                    if cutlass.const_expr(compute_absgrad):
                        g_ax = _warp_sum(g_ax)
                        g_ay = _warp_sum(g_ay)

                    for c in cutlass.range_constexpr(cdim):
                        gc_sum = _warp_sum(gc_local[c])
                        if lane == 0 and gc_sum != 0.0:
                            cute.arch.atomic_add(g_colors.iterator + g * cdim + c, gc_sum)
                    if lane == 0:
                        if g_mx != 0.0:
                            cute.arch.atomic_add(g_means2d.iterator + g * 2, g_mx)
                        if g_my != 0.0:
                            cute.arch.atomic_add(g_means2d.iterator + g * 2 + 1, g_my)
                        if g_c0 != 0.0:
                            cute.arch.atomic_add(g_conics.iterator + g * 3, g_c0)
                        if g_c1 != 0.0:
                            cute.arch.atomic_add(g_conics.iterator + g * 3 + 1, g_c1)
                        if g_c2 != 0.0:
                            cute.arch.atomic_add(g_conics.iterator + g * 3 + 2, g_c2)
                        if g_op != 0.0:
                            cute.arch.atomic_add(g_opacities.iterator + g, g_op)
                        if cutlass.const_expr(compute_absgrad):
                            if g_ax != 0.0:
                                cute.arch.atomic_add(g_absgrad.iterator + g * 2, g_ax)
                            if g_ay != 0.0:
                                cute.arch.atomic_add(g_absgrad.iterator + g * 2 + 1, g_ay)
                k -= 1

        cute.arch.sync_threads()
        chunk_end = chunk_start


@cute.kernel
def _backward_3dgs_quad_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_absgrad: cute.Tensor,
    n_images: int,
    width: int,
    height: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    compute_absgrad: cutlass.Constexpr,
):
    """2-warp (4 pixels/thread 2x2 quad) 16x16 backward kernel with 4x fewer atomics."""
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32
    chunk_sz: cutlass.Constexpr = 64

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(chunk_sz))
    s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz))
    s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz))
    s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz))
    s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz))
    s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz))
    s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * cdim))
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2))

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    tile_local = tile_global % num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local % tiles_x

    tile_enabled = True
    if cutlass.const_expr(has_mask):
        tile_enabled = masks[tile_global] != 0

    start = cutlass.Int32(offsets[tile_global])
    bg_reg = cute.make_rmem_tensor(cdim, cutlass.Float32)
    if cutlass.const_expr(has_bg):
        for c in cutlass.range_constexpr(cdim):
            bg_reg[c] = backgrounds[img_id * cdim + c]

    px_arr = cute.make_rmem_tensor(4, cutlass.Float32)
    py_arr = cute.make_rmem_tensor(4, cutlass.Float32)
    in_arr = cute.make_rmem_tensor(4, cutlass.Int32)
    last_arr = cute.make_rmem_tensor(4, cutlass.Int32)
    Tf_arr = cute.make_rmem_tensor(4, cutlass.Float32)
    T_arr = cute.make_rmem_tensor(4, cutlass.Float32)
    va_bg_arr = cute.make_rmem_tensor(4, cutlass.Float32)
    vr = cute.make_rmem_tensor((4, cdim), cutlass.Float32)
    buf = cute.make_rmem_tensor((4, cdim), cutlass.Float32)
    bg_acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
    for c in cutlass.range_constexpr(cdim):
        bg_acc[c] = cute.Float32(0.0)

    my_max = cutlass.Int32(-1)
    for p in cutlass.range_constexpr(4):
        px = tx * 16 + (lane & 7) * 2 + (p & 1)
        py = ty * 16 + warp * 8 + (lane >> 3) * 2 + (p >> 1)
        px_arr[p] = cute.Float32(px) + cute.Float32(0.5)
        py_arr[p] = cute.Float32(py) + cute.Float32(0.5)
        ok = px < width and py < height
        in_arr[p] = cutlass.Int32(1) if ok else cutlass.Int32(0)
        if ok:
            pix_idx = (img_id * height + py) * width + px
            ll = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
            last_arr[p] = ll
            my_max = cute.max(my_max, ll)
            tf = final_t[pix_idx]
            Tf_arr[p] = tf
            T_arr[p] = tf
            bg_dot = cute.Float32(0.0)
            for c in cutlass.range_constexpr(cdim):
                g_c = v_rgb[pix_idx * cdim + c]
                vr[p, c] = g_c
                if cutlass.const_expr(has_bg):
                    bg_dot = bg_dot + bg_reg[c] * g_c
                    bg_acc[c] = bg_acc[c] + tf * g_c
            va_bg_arr[p] = v_alpha[pix_idx] - bg_dot
        else:
            last_arr[p] = cutlass.Int32(-1)
            Tf_arr[p] = cute.Float32(1.0)
            T_arr[p] = cute.Float32(1.0)
            va_bg_arr[p] = cute.Float32(0.0)
            for c in cutlass.range_constexpr(cdim):
                vr[p, c] = cute.Float32(0.0)
        for c in cutlass.range_constexpr(cdim):
            buf[p, c] = cute.Float32(0.0)

    if cutlass.const_expr(has_bg):
        for c in cutlass.range_constexpr(cdim):
            bg_grad = _warp_sum(bg_acc[c])
            if lane == 0 and bg_grad != 0.0:
                cute.arch.atomic_add(g_bg.iterator + img_id * cdim + c, bg_grad)

    warp_max = cute.arch.warp_redux_sync(my_max, "max")
    if lane == 0:
        s_wmax[warp] = warp_max
    cute.arch.sync_threads()
    block_max = cute.max(s_wmax[0], s_wmax[1])

    col_reg = cute.make_rmem_tensor(cdim, cutlass.Float32)
    gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)

    chunk_end = block_max + 1
    while chunk_end > 0:
        chunk_start = cute.max(cutlass.Int32(0), chunk_end - chunk_sz)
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
                base_c = g * cdim
                s_base = tid * cdim
                for c in cutlass.range_constexpr(cdim):
                    s_col[s_base + c] = colors[base_c + c]
        cute.arch.sync_threads()

        if chunk_start <= warp_max:
            k = cute.min(chunk_len - 1, warp_max - chunk_start)
            while k >= 0:
                step = chunk_start + k
                g = s_gid[k]
                if g >= 0:
                    mx = s_mx[k]
                    my = s_my[k]
                    c0 = s_c0[k]
                    c1 = s_c1[k]
                    c2 = s_c2[k]
                    op = s_op[k]
                    s_base = k * cdim
                    for c in cutlass.range_constexpr(cdim):
                        col_reg[c] = s_col[s_base + c]
                        gc_local[c] = cute.Float32(0.0)
                    g_mx = cute.Float32(0.0)
                    g_my = cute.Float32(0.0)
                    g_ax = cute.Float32(0.0)
                    g_ay = cute.Float32(0.0)
                    g_c0 = cute.Float32(0.0)
                    g_c1 = cute.Float32(0.0)
                    g_c2 = cute.Float32(0.0)
                    g_op = cute.Float32(0.0)
                    any_p = False
                    for p in cutlass.range_constexpr(4):
                        if in_arr[p] != 0 and step <= last_arr[p]:
                            dx = mx - px_arr[p]
                            dy = my - py_arr[p]
                            sigma = cute.Float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                            if sigma >= cute.Float32(0.0):
                                vis = cute.exp2(cute.Float32(_NEG_LOG2E) * sigma)
                                raw_a = op * vis
                                alpha = cute.min(cute.Float32(MAX_ALPHA), raw_a)
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    any_p = True
                                    ra = cute.arch.rcp_approx(
                                        cute.max(
                                            cute.Float32(MIN_ONE_MINUS_ALPHA),
                                            cute.Float32(1.0) - alpha,
                                        )
                                    )
                                    T_p = T_arr[p] * ra
                                    T_arr[p] = T_p
                                    fac = alpha * T_p
                                    va_t = Tf_arr[p] * ra * va_bg_arr[p]
                                    for c in cutlass.range_constexpr(cdim):
                                        vc = vr[p, c]
                                        cc = col_reg[c]
                                        gc_local[c] = gc_local[c] + fac * vc
                                        va_t = va_t + (cc * T_p - buf[p, c] * ra) * vc
                                        buf[p, c] = buf[p, c] + cc * fac
                                    if raw_a <= cute.Float32(MAX_ALPHA):
                                        v_sig = -raw_a * va_t
                                        vx = v_sig * dx
                                        vy = v_sig * dy
                                        g_op = g_op + vis * va_t
                                        g_c0 = g_c0 + cute.Float32(0.5) * vx * dx
                                        g_c1 = g_c1 + vx * dy
                                        g_c2 = g_c2 + cute.Float32(0.5) * vy * dy
                                        pmx = c0 * vx + c1 * vy
                                        pmy = c1 * vx + c2 * vy
                                        g_mx = g_mx + pmx
                                        g_my = g_my + pmy
                                        if cutlass.const_expr(compute_absgrad):
                                            g_ax = g_ax + cute.abs(pmx)
                                            g_ay = g_ay + cute.abs(pmy)
                    if cute.arch.vote_any_sync(any_p):
                        g_mx = _warp_sum(g_mx)
                        g_my = _warp_sum(g_my)
                        g_c0 = _warp_sum(g_c0)
                        g_c1 = _warp_sum(g_c1)
                        g_c2 = _warp_sum(g_c2)
                        g_op = _warp_sum(g_op)
                        if cutlass.const_expr(compute_absgrad):
                            g_ax = _warp_sum(g_ax)
                            g_ay = _warp_sum(g_ay)
                        for c in cutlass.range_constexpr(cdim):
                            gc_sum = _warp_sum(gc_local[c])
                            if lane == 0 and gc_sum != 0.0:
                                cute.arch.atomic_add(g_colors.iterator + g * cdim + c, gc_sum)
                        if lane == 0:
                            if g_mx != 0.0:
                                cute.arch.atomic_add(g_means2d.iterator + g * 2, g_mx)
                            if g_my != 0.0:
                                cute.arch.atomic_add(g_means2d.iterator + g * 2 + 1, g_my)
                            if g_c0 != 0.0:
                                cute.arch.atomic_add(g_conics.iterator + g * 3, g_c0)
                            if g_c1 != 0.0:
                                cute.arch.atomic_add(g_conics.iterator + g * 3 + 1, g_c1)
                            if g_c2 != 0.0:
                                cute.arch.atomic_add(g_conics.iterator + g * 3 + 2, g_c2)
                            if g_op != 0.0:
                                cute.arch.atomic_add(g_opacities.iterator + g, g_op)
                            if cutlass.const_expr(compute_absgrad):
                                if g_ax != 0.0:
                                    cute.arch.atomic_add(g_absgrad.iterator + g * 2, g_ax)
                                if g_ay != 0.0:
                                    cute.arch.atomic_add(g_absgrad.iterator + g * 2 + 1, g_ay)
                k -= 1

        cute.arch.sync_threads()
        chunk_end = chunk_start


@cute.jit
def launch_forward_3dgs(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    pair_count: cute.Tensor,
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_final_t: cute.Tensor,
    out_last_local: cute.Tensor,
    *,
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
):
    block_sz: cutlass.Constexpr = max(32, min(256, tile_size * tile_size))
    _forward_3dgs_kernel(
        means2d,
        conics,
        colors,
        opacities,
        offsets,
        flatten_ids,
        backgrounds,
        masks,
        pair_count,
        out_rgb,
        out_alpha,
        out_final_t,
        out_last_local,
        n_images,
        width,
        height,
        tile_size,
        tiles_x,
        tiles_y,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        has_pair_count,
        save_bwd_state,
        block_sz,
    ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream)


@cute.jit
def launch_backward_3dgs(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_absgrad: cute.Tensor,
    *,
    n_gauss: int,
    n_images: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    compute_absgrad: cutlass.Constexpr,
):
    bg_z = n_images * cdim if has_bg else 1
    z_grid = (n_gauss + bg_z + 255) // 256
    _zero_rast_grads_kernel(
        g_means2d,
        g_conics,
        g_colors,
        g_opacities,
        g_bg,
        g_absgrad,
        n_gauss,
        bg_z,
        cdim,
        has_bg,
        compute_absgrad,
    ).launch(grid=[z_grid, 1, 1], block=[256, 1, 1], stream=stream)

    if n_isects > 0:
        if cutlass.const_expr(tile_size == 16 and cdim <= 4):
            _backward_3dgs_quad_kernel(
                means2d,
                conics,
                colors,
                opacities,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                final_t,
                last_local_buf,
                v_rgb,
                v_alpha,
                g_means2d,
                g_conics,
                g_colors,
                g_opacities,
                g_bg,
                g_absgrad,
                n_images,
                width,
                height,
                tiles_x,
                tiles_y,
                n_isects,
                cdim,
                has_bg,
                has_mask,
                compute_absgrad,
            ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[64, 1, 1], stream=stream)
        else:
            block_sz: cutlass.Constexpr = max(32, tile_size * tile_size)
            _backward_3dgs_kernel(
                means2d,
                conics,
                colors,
                opacities,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                final_t,
                last_local_buf,
                v_rgb,
                v_alpha,
                g_means2d,
                g_conics,
                g_colors,
                g_opacities,
                g_bg,
                g_absgrad,
                n_images,
                width,
                height,
                tile_size,
                tiles_x,
                tiles_y,
                n_isects,
                cdim,
                has_bg,
                has_mask,
                compute_absgrad,
                block_sz,
            ).launch(
                grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream
            )


@functools.lru_cache(maxsize=256)
def _get_rast3d_fwd_call(
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
):
    from cutlass.jax import cutlass_call

    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    return cutlass_call(
        launch_forward_3dgs,
        compile_key=launch_forward_3dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
        ),
        use_static_tensors=True,
        n_images=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tw,
        tiles_y=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        has_pair_count=has_pair_count,
        save_bwd_state=save_bwd_state,
    )


@functools.lru_cache(maxsize=256)
def _get_rast3d_bwd_call(
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    has_carrier: bool,
):
    from cutlass.jax import cutlass_call

    m_alloc = max(m_count, 1)
    return cutlass_call(
        launch_backward_3dgs,
        compile_key=launch_backward_3dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((n_imgs * cdim if has_bg else 1,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 2 if has_carrier else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        n_gauss=m_alloc if m_count > 0 else 0,
        n_images=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tw,
        tiles_y=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        compute_absgrad=has_carrier,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22),
)
def _rast3d_cute_op(
    m2d,
    con,
    col,
    opa,
    bg,
    carrier,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    has_carrier: bool,
    has_pair_count: bool,
):
    del carrier, m_count, has_carrier
    fwd = _get_rast3d_fwd_call(
        n_imgs,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        has_pair_count,
        False,
    )
    rgb, alpha, _, _ = fwd(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    )


def _rast3d_cute_fwd(
    m2d,
    con,
    col,
    opa,
    bg,
    carrier,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    m_count,
    n_imgs,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    has_carrier,
    has_pair_count,
):
    del carrier, m_count, has_carrier
    fwd = _get_rast3d_fwd_call(
        n_imgs,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        has_pair_count,
        True,
    )
    rgb, alpha, final_t, last_local = fwd(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    ), (m2d, con, col, opa, bg, off_a, fid_a, msk_a, final_t, last_local)


def _rast3d_cute_bwd(
    m_count,
    n_imgs,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    has_carrier,
    has_pair_count,
    res,
    cotangents,
):
    del has_pair_count
    m2d, con, col, opa, bg, off_a, fid_a, msk_a, final_t, last_local = res
    v_rgb, v_alpha = cotangents
    m_alloc = max(m_count, 1)
    bwd = _get_rast3d_bwd_call(
        m_count,
        n_imgs,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        has_carrier,
    )
    gm, gc, gcol, gop, gbg, gabs = bwd(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb.astype(jnp.float32).reshape(-1),
        v_alpha.astype(jnp.float32).reshape(-1),
    )
    return (
        gm.reshape(m_alloc, 2),
        gc.reshape(m_alloc, 3),
        gcol.reshape(m_alloc, cdim),
        gop.reshape(m_alloc),
        gbg if has_bg else jnp.zeros_like(bg),
        gabs.reshape(m_alloc, 2) if has_carrier else jnp.zeros_like(m2d),
        None,
        None,
        None,
        None,
    )


_rast3d_cute_op.defvjp(_rast3d_cute_fwd, _rast3d_cute_bwd)


def rasterize_3dgs_cute(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    absgrad: bool = False,
    absgrad_carrier: Array | None = None,
    *,
    pair_count: Array | None = None,
) -> tuple[Array, Array]:
    """CuTe GPU 3DGS rasterizer with SMEM batching, warp-vote skip, and exact custom_vjp."""
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])

    m2d_flat = means2d.astype(jnp.float32).reshape(-1, 2)
    con_flat = conics.astype(jnp.float32).reshape(-1, 3)
    col_flat = colors.astype(jnp.float32).reshape(-1, D)
    opa_flat = opacities.astype(jnp.float32).reshape(-1)

    m2d_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else m2d_flat
    con_safe = jnp.zeros((1, 3), dtype=jnp.float32) if M == 0 else con_flat
    col_safe = jnp.zeros((1, D), dtype=jnp.float32) if M == 0 else col_flat
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_flat
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    offsets_1d = isect_offsets.astype(jnp.int32).reshape(-1)

    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else backgrounds.astype(jnp.float32).reshape(-1)
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8) if not has_mask else masks.astype(jnp.int8).reshape(-1)
    )
    has_carrier = absgrad and absgrad_carrier is not None
    carrier_arg = (
        jnp.zeros((1, 2), dtype=jnp.float32)
        if M == 0
        else (
            jnp.zeros_like(m2d_safe)
            if not has_carrier
            else absgrad_carrier.astype(jnp.float32).reshape(-1, 2)
        )
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    rgb, alpha = _rast3d_cute_op(
        m2d_safe,
        con_safe,
        col_safe,
        opa_safe,
        bg_arg,
        carrier_arg,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        M,
        n_imgs,
        image_width,
        image_height,
        tile_size,
        TW,
        TH,
        n_isects,
        D,
        has_bg,
        has_mask,
        has_carrier,
        has_pc,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
    )
