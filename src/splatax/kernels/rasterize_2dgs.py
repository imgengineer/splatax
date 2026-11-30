"""CuTe DSL 2DGS tile-sorted forward & backward surfel rasterizer with SMEM & warp-vote skip."""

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
from ._common import _NEG_LOG2E, _warp_sum


@cute.kernel
def _zero_2dgs_grads_kernel(
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_bg: cute.Tensor,
    n_gauss: int,
    bg_elems: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    if i < n_gauss:
        g_means2d[i * 2] = z
        g_means2d[i * 2 + 1] = z
        base_rt = i * 9
        for m_i in cutlass.range_constexpr(9):
            g_rt[base_rt + m_i] = z
        base_c = i * cdim
        for c in cutlass.range_constexpr(cdim):
            g_colors[base_c + c] = z
        g_opacities[i] = z
        g_normals[i * 3] = z
        g_normals[i * 3 + 1] = z
        g_normals[i * 3 + 2] = z
        g_densify[i * 2] = z
        g_densify[i * 2 + 1] = z
    if cutlass.const_expr(has_bg):
        if i < bg_elems:
            g_bg[i] = z
    else:
        if i == 0:
            g_bg[0] = z


@cute.kernel
def _forward_2dgs_kernel(
    means2d: cute.Tensor,  # [M * 2] f32
    ray_transforms: cute.Tensor,  # [M * 9] f32
    colors: cute.Tensor,  # [M * D] f32
    opacities: cute.Tensor,  # [M] f32
    normals: cute.Tensor,  # [M * 3] f32
    offsets: cute.Tensor,  # [I * TH * TW] i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    backgrounds: cute.Tensor,  # [I * D] f32 (or [1])
    masks: cute.Tensor,  # [I * TH * TW] i8 (or [1])
    pair_count: cute.Tensor,  # [1] i32 (unused when has_pair_count=False)
    out_rgb: cute.Tensor,  # [I * H * W * D] f32
    out_alpha: cute.Tensor,  # [I * H * W] f32
    out_normals: cute.Tensor,  # [I * H * W * 3] f32
    out_distort: cute.Tensor,  # [I * H * W] f32
    out_median: cute.Tensor,  # [I * H * W] f32
    out_final_t: cute.Tensor,  # [I * H * W] f32
    out_accum_wz: cute.Tensor,  # [I * H * W] f32
    out_last_local: cute.Tensor,  # [I * H * W] i32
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
    distloss: cutlass.Constexpr,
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
        smem = SmemAllocator()
        fwd_batch: cutlass.Constexpr = 64 if block_sz >= 64 else block_sz
        s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(fwd_batch))
        s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch))
        s_rt = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch * 9))
        s_nor = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch * 3))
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
        n0 = cute.Float32(0.0)
        n1 = cute.Float32(0.0)
        n2 = cute.Float32(0.0)
        T = cute.Float32(1.0)
        distort = cute.Float32(0.0)
        accum_wz = cute.Float32(0.0)
        med_d = cute.Float32(0.0)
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
                    s_op[tid] = opacities[g]
                    gm_b = g * 9
                    sm_b = tid * 9
                    m00 = ray_transforms[gm_b]
                    m01 = ray_transforms[gm_b + 1]
                    m02 = ray_transforms[gm_b + 2]
                    m10 = ray_transforms[gm_b + 3]
                    m11 = ray_transforms[gm_b + 4]
                    m12 = ray_transforms[gm_b + 5]
                    m20 = ray_transforms[gm_b + 6]
                    m21 = ray_transforms[gm_b + 7]
                    m22 = ray_transforms[gm_b + 8]
                    # Precompute cofactors: hu x hv = (r0 x r1) + px*(r1 x r2) + py*(r2 x r0)
                    s_rt[sm_b] = m01 * m12 - m02 * m11
                    s_rt[sm_b + 1] = m02 * m10 - m00 * m12
                    s_rt[sm_b + 2] = m00 * m11 - m01 * m10
                    s_rt[sm_b + 3] = m11 * m22 - m12 * m21
                    s_rt[sm_b + 4] = m12 * m20 - m10 * m22
                    s_rt[sm_b + 5] = m10 * m21 - m11 * m20
                    s_rt[sm_b + 6] = m21 * m02 - m22 * m01
                    s_rt[sm_b + 7] = m22 * m00 - m20 * m02
                    s_rt[sm_b + 8] = m20 * m01 - m21 * m00
                    s_nor[tid * 3] = normals[g * 3]
                    s_nor[tid * 3 + 1] = normals[g * 3 + 1]
                    s_nor[tid * 3 + 2] = normals[g * 3 + 2]
                    if cutlass.const_expr(cache_col):
                        gc_b = g * cdim
                        sc_b = tid * cdim
                        for c in cutlass.range_constexpr(cdim):
                            s_col[sc_b + c] = colors[gc_b + c]
            cute.arch.sync_threads()

            if not done:
                k = cutlass.Int32(0)
                while k < batch_len and not done:
                    g = s_gid[k]
                    if g < 0:
                        done = True
                    else:
                        sm_b = k * 9
                        zx = s_rt[sm_b] + px_f * s_rt[sm_b + 3] + py_f * s_rt[sm_b + 6]
                        zy = s_rt[sm_b + 1] + px_f * s_rt[sm_b + 4] + py_f * s_rt[sm_b + 7]
                        zz = s_rt[sm_b + 2] + px_f * s_rt[sm_b + 5] + py_f * s_rt[sm_b + 8]

                        if cute.abs(zz) > cute.Float32(1e-12):
                            inv_zz = cute.Float32(1.0) / zz
                            u = zx * inv_zz
                            v = zy * inv_zz
                            gw_3d = u * u + v * v
                            dx = s_mx[k] - px_f
                            dy = s_my[k] - py_f
                            gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                            sigma = cute.Float32(0.5) * cute.min(gw_3d, gw_2d)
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
                                        z_g = cute.Float32(0.0)
                                        if cutlass.const_expr(cache_col):
                                            sc_b = k * cdim
                                            for c in cutlass.range_constexpr(cdim):
                                                cv = s_col[sc_b + c]
                                                acc[c] = acc[c] + fac * cv
                                                if cutlass.const_expr(c == cdim - 1):
                                                    z_g = cv
                                        else:
                                            gc_b = g * cdim
                                            for c in cutlass.range_constexpr(cdim):
                                                cv = colors[gc_b + c]
                                                acc[c] = acc[c] + fac * cv
                                                if cutlass.const_expr(c == cdim - 1):
                                                    z_g = cv
                                        n0 = n0 + fac * s_nor[k * 3]
                                        n1 = n1 + fac * s_nor[k * 3 + 1]
                                        n2 = n2 + fac * s_nor[k * 3 + 2]
                                        if cutlass.const_expr(distloss):
                                            distort = distort + cute.Float32(2.0) * (
                                                fac * z_g * (cute.Float32(1.0) - T) - fac * accum_wz
                                            )
                                            accum_wz = accum_wz + fac * z_g
                                        if T > cute.Float32(0.5):
                                            med_d = z_g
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
            out_normals[pix_idx * 3] = n0
            out_normals[pix_idx * 3 + 1] = n1
            out_normals[pix_idx * 3 + 2] = n2
            out_distort[pix_idx] = distort
            out_median[pix_idx] = med_d
            if cutlass.const_expr(save_bwd_state):
                out_final_t[pix_idx] = T
                out_accum_wz[pix_idx] = accum_wz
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
                n0 = cute.Float32(0.0)
                n1 = cute.Float32(0.0)
                n2 = cute.Float32(0.0)
                T = cute.Float32(1.0)
                distort = cute.Float32(0.0)
                accum_wz = cute.Float32(0.0)
                med_d = cute.Float32(0.0)
                last_local = cutlass.Int32(-1)
                idx = start
                done = False
                while idx < end and not done:
                    g = flatten_ids[idx]
                    if g < 0:
                        done = True
                    else:
                        base_m = g * 9
                        m00 = ray_transforms[base_m]
                        m01 = ray_transforms[base_m + 1]
                        m02 = ray_transforms[base_m + 2]
                        m10 = ray_transforms[base_m + 3]
                        m11 = ray_transforms[base_m + 4]
                        m12 = ray_transforms[base_m + 5]
                        m20 = ray_transforms[base_m + 6]
                        m21 = ray_transforms[base_m + 7]
                        m22 = ray_transforms[base_m + 8]
                        hu0 = px_f * m20 - m00
                        hu1 = px_f * m21 - m01
                        hu2 = px_f * m22 - m02
                        hv0 = py_f * m20 - m10
                        hv1 = py_f * m21 - m11
                        hv2 = py_f * m22 - m12
                        zx = hu1 * hv2 - hu2 * hv1
                        zy = hu2 * hv0 - hu0 * hv2
                        zz = hu0 * hv1 - hu1 * hv0
                        if cute.abs(zz) > cute.Float32(1e-12):
                            inv_zz = cute.Float32(1.0) / zz
                            u = zx * inv_zz
                            v = zy * inv_zz
                            gw_3d = u * u + v * v
                            dx = means2d[g * 2] - px_f
                            dy = means2d[g * 2 + 1] - py_f
                            gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                            sigma = cute.Float32(0.5) * cute.min(gw_3d, gw_2d)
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
                                        n0 = n0 + fac * normals[g * 3]
                                        n1 = n1 + fac * normals[g * 3 + 1]
                                        n2 = n2 + fac * normals[g * 3 + 2]
                                        z_g = colors[g * cdim + (cdim - 1)]
                                        if cutlass.const_expr(distloss):
                                            distort = distort + cute.Float32(2.0) * (
                                                fac * z_g * (cute.Float32(1.0) - T) - fac * accum_wz
                                            )
                                            accum_wz = accum_wz + fac * z_g
                                        if T > cute.Float32(0.5):
                                            med_d = z_g
                                        T = next_T
                                        last_local = idx - start
                    idx += 1

                for c in cutlass.range_constexpr(cdim):
                    val = acc[c]
                    if cutlass.const_expr(has_bg):
                        val = val + T * backgrounds[img_id * cdim + c]
                    out_rgb[pix_idx * cdim + c] = val
                out_alpha[pix_idx] = cute.Float32(1.0) - T
                out_normals[pix_idx * 3] = n0
                out_normals[pix_idx * 3 + 1] = n1
                out_normals[pix_idx * 3 + 2] = n2
                out_distort[pix_idx] = distort
                out_median[pix_idx] = med_d
                if cutlass.const_expr(save_bwd_state):
                    out_final_t[pix_idx] = T
                    out_accum_wz[pix_idx] = accum_wz
                    out_last_local[pix_idx] = last_local


@cute.kernel
def _backward_2dgs_kernel(
    means2d: cute.Tensor,
    ray_transforms: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    normals: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    accum_wz_buf: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    v_rnor: cute.Tensor,
    v_dist: cute.Tensor,
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_bg: cute.Tensor,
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
    distloss: cutlass.Constexpr,
    absgrad: cutlass.Constexpr,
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
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_rt = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz * 9))
    s_nor = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz * 3))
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
    accum_wz = cute.Float32(0.0)
    v_a = cute.Float32(0.0)
    v_d = cute.Float32(0.0)
    bg_dot = cute.Float32(0.0)
    vn0 = cute.Float32(0.0)
    vn1 = cute.Float32(0.0)
    vn2 = cute.Float32(0.0)
    buf_n0 = cute.Float32(0.0)
    buf_n1 = cute.Float32(0.0)
    buf_n2 = cute.Float32(0.0)
    suf_w = cute.Float32(0.0)
    suf_wz = cute.Float32(0.0)
    buf_dist = cute.Float32(0.0)

    vr = cute.make_rmem_tensor(cdim, cutlass.Float32)
    buf = cute.make_rmem_tensor(cdim, cutlass.Float32)
    for c in cutlass.range_constexpr(cdim):
        vr[c] = cute.Float32(0.0)
        buf[c] = cute.Float32(0.0)

    if in_image:
        my_last = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
        T_final = final_t[pix_idx]
        accum_wz = accum_wz_buf[pix_idx]
        v_a = v_alpha[pix_idx]
        v_d = v_dist[pix_idx]
        vn0 = v_rnor[pix_idx * 3]
        vn1 = v_rnor[pix_idx * 3 + 1]
        vn2 = v_rnor[pix_idx * 3 + 2]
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
                s_op[tid] = opacities[g]
                gm_b = g * 9
                sm_b = tid * 9
                for m_i in cutlass.range_constexpr(9):
                    s_rt[sm_b + m_i] = ray_transforms[gm_b + m_i]
                s_nor[tid * 3] = normals[g * 3]
                s_nor[tid * 3 + 1] = normals[g * 3 + 1]
                s_nor[tid * 3 + 2] = normals[g * 3 + 2]
                if cutlass.const_expr(cache_col):
                    gc_b = g * cdim
                    sc_b = tid * cdim
                    for c in cutlass.range_constexpr(cdim):
                        s_col[sc_b + c] = colors[gc_b + c]
        cute.arch.sync_threads()

        if chunk_start <= warp_max_last:
            k = cute.min(chunk_len - 1, warp_max_last - chunk_start)
            while k >= 0:
                step = chunk_start + k
                g = s_gid[k]
                hit = False
                use_3d = False
                inv_zz = cute.Float32(0.0)
                u = cute.Float32(0.0)
                v = cute.Float32(0.0)
                dx = cute.Float32(0.0)
                dy = cute.Float32(0.0)
                hu0 = cute.Float32(0.0)
                hu1 = cute.Float32(0.0)
                hu2 = cute.Float32(0.0)
                hv0 = cute.Float32(0.0)
                hv1 = cute.Float32(0.0)
                hv2 = cute.Float32(0.0)
                m20 = cute.Float32(0.0)
                m21 = cute.Float32(0.0)
                m22 = cute.Float32(0.0)
                vis = cute.Float32(0.0)
                raw_alpha = cute.Float32(0.0)
                alpha = cute.Float32(0.0)

                if g >= 0 and in_image and step <= my_last:
                    sm_b = k * 9
                    m00 = s_rt[sm_b]
                    m01 = s_rt[sm_b + 1]
                    m02 = s_rt[sm_b + 2]
                    m10 = s_rt[sm_b + 3]
                    m11 = s_rt[sm_b + 4]
                    m12 = s_rt[sm_b + 5]
                    m20 = s_rt[sm_b + 6]
                    m21 = s_rt[sm_b + 7]
                    m22 = s_rt[sm_b + 8]
                    hu0 = px_f * m20 - m00
                    hu1 = px_f * m21 - m01
                    hu2 = px_f * m22 - m02
                    hv0 = py_f * m20 - m10
                    hv1 = py_f * m21 - m11
                    hv2 = py_f * m22 - m12
                    zx = hu1 * hv2 - hu2 * hv1
                    zy = hu2 * hv0 - hu0 * hv2
                    zz = hu0 * hv1 - hu1 * hv0
                    if cute.abs(zz) > cute.Float32(1e-12):
                        inv_zz = cute.Float32(1.0) / zz
                        u = zx * inv_zz
                        v = zy * inv_zz
                        gw_3d = u * u + v * v
                        dx = s_mx[k] - px_f
                        dy = s_my[k] - py_f
                        gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                        use_3d = gw_3d <= gw_2d
                        sigma = cute.Float32(0.5) * (gw_3d if use_3d else gw_2d)
                        if sigma >= cute.Float32(0.0):
                            vis = cute.exp2(cute.Float32(_NEG_LOG2E) * sigma)
                            raw_alpha = s_op[k] * vis
                            alpha = cute.min(cute.Float32(MAX_ALPHA), raw_alpha)
                            if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                hit = True

                # Skip all 20 warp shuffles & 20 atomics if 0 of 32 lanes hit g!
                if cute.arch.vote_any_sync(hit):
                    g_mx = cute.Float32(0.0)
                    g_my = cute.Float32(0.0)
                    g_dx = cute.Float32(0.0)
                    g_dy = cute.Float32(0.0)
                    g_op = cute.Float32(0.0)
                    gn0 = cute.Float32(0.0)
                    gn1 = cute.Float32(0.0)
                    gn2 = cute.Float32(0.0)
                    gm = cute.make_rmem_tensor(9, cutlass.Float32)
                    for m_i in cutlass.range_constexpr(9):
                        gm[m_i] = cute.Float32(0.0)
                    gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)
                    for c in cutlass.range_constexpr(cdim):
                        gc_local[c] = cute.Float32(0.0)

                    if hit:
                        ra = cute.arch.rcp_approx(
                            cute.max(cute.Float32(MIN_ONE_MINUS_ALPHA), cute.Float32(1.0) - alpha)
                        )
                        T_b = T * ra
                        fac = alpha * T_b
                        va_term = T_final * ra * (v_a - bg_dot)
                        z_g = cute.Float32(0.0)
                        if cutlass.const_expr(cache_col):
                            sc_b = k * cdim
                            for c in cutlass.range_constexpr(cdim):
                                col_c = s_col[sc_b + c]
                                gc_local[c] = fac * vr[c]
                                va_term += (col_c * T_b - buf[c] * ra) * vr[c]
                                buf[c] += col_c * fac
                                if cutlass.const_expr(c == cdim - 1):
                                    z_g = col_c
                        else:
                            gc_b = g * cdim
                            for c in cutlass.range_constexpr(cdim):
                                col_c = colors[gc_b + c]
                                gc_local[c] = fac * vr[c]
                                va_term += (col_c * T_b - buf[c] * ra) * vr[c]
                                buf[c] += col_c * fac
                                if cutlass.const_expr(c == cdim - 1):
                                    z_g = col_c

                        nor0 = s_nor[k * 3]
                        nor1 = s_nor[k * 3 + 1]
                        nor2 = s_nor[k * 3 + 2]
                        gn0 = fac * vn0
                        gn1 = fac * vn1
                        gn2 = fac * vn2
                        va_term += (
                            (nor0 * T_b - buf_n0 * ra) * vn0
                            + (nor1 * T_b - buf_n1 * ra) * vn1
                            + (nor2 * T_b - buf_n2 * ra) * vn2
                        )
                        buf_n0 += nor0 * fac
                        buf_n1 += nor1 * fac
                        buf_n2 += nor2 * fac

                        if cutlass.const_expr(distloss):
                            pref_w = cute.Float32(1.0) - T_b
                            pref_wz = accum_wz - suf_wz - fac * z_g
                            dD_dw = cute.Float32(2.0) * (
                                z_g * pref_w - pref_wz + suf_wz - z_g * suf_w
                            )
                            dD_dz = cute.Float32(2.0) * fac * (pref_w - suf_w)
                            va_term += v_d * (T_b * dD_dw - ra * buf_dist)
                            gc_local[cdim - 1] = gc_local[cdim - 1] + v_d * dD_dz
                            suf_w += fac
                            suf_wz += fac * z_g
                            buf_dist += fac * dD_dw

                        T = T_b
                        if raw_alpha <= cute.Float32(MAX_ALPHA):
                            g_op = vis * va_term
                            v_sigma = -raw_alpha * va_term
                            if use_3d:
                                v_u = v_sigma * u
                                v_v = v_sigma * v
                                v_zx = v_u * inv_zz
                                v_zy = v_v * inv_zz
                                v_zz = -(v_u * u + v_v * v) * inv_zz
                                v_hu0 = hv1 * v_zz - hv2 * v_zy
                                v_hu1 = hv2 * v_zx - hv0 * v_zz
                                v_hu2 = hv0 * v_zy - hv1 * v_zx
                                v_hv0 = v_zy * hu2 - v_zz * hu1
                                v_hv1 = v_zz * hu0 - v_zx * hu2
                                v_hv2 = v_zx * hu1 - v_zy * hu0
                                gm[0] = -v_hu0
                                gm[1] = -v_hu1
                                gm[2] = -v_hu2
                                gm[3] = -v_hv0
                                gm[4] = -v_hv1
                                gm[5] = -v_hv2
                                gm[6] = px_f * v_hu0 + py_f * v_hv0
                                gm[7] = px_f * v_hu1 + py_f * v_hv1
                                gm[8] = px_f * v_hu2 + py_f * v_hv2
                                v_px = v_hu0 * m20 + v_hu1 * m21 + v_hu2 * m22
                                v_py = v_hv0 * m20 + v_hv1 * m21 + v_hv2 * m22
                                g_dx = -v_px
                                g_dy = -v_py
                            else:
                                g_mx = v_sigma * cute.Float32(FILTER_INV_SQUARE_2DGS) * dx
                                g_my = v_sigma * cute.Float32(FILTER_INV_SQUARE_2DGS) * dy
                                g_dx = g_mx
                                g_dy = g_my
                            if cutlass.const_expr(absgrad):
                                g_dx = cute.abs(g_dx)
                                g_dy = cute.abs(g_dy)

                    g_mx = _warp_sum(g_mx)
                    g_my = _warp_sum(g_my)
                    g_dx = _warp_sum(g_dx)
                    g_dy = _warp_sum(g_dy)
                    g_op = _warp_sum(g_op)
                    gn0 = _warp_sum(gn0)
                    gn1 = _warp_sum(gn1)
                    gn2 = _warp_sum(gn2)
                    for m_i in cutlass.range_constexpr(9):
                        gm[m_i] = _warp_sum(gm[m_i])
                    for c in cutlass.range_constexpr(cdim):
                        gc_local[c] = _warp_sum(gc_local[c])
                    if lane == 0:
                        if g_mx != 0.0:
                            cute.arch.atomic_add(g_means2d.iterator + g * 2, g_mx)
                        if g_my != 0.0:
                            cute.arch.atomic_add(g_means2d.iterator + g * 2 + 1, g_my)
                        if g_dx != 0.0:
                            cute.arch.atomic_add(g_densify.iterator + g * 2, g_dx)
                        if g_dy != 0.0:
                            cute.arch.atomic_add(g_densify.iterator + g * 2 + 1, g_dy)
                        if g_op != 0.0:
                            cute.arch.atomic_add(g_opacities.iterator + g, g_op)
                        if gn0 != 0.0:
                            cute.arch.atomic_add(g_normals.iterator + g * 3, gn0)
                        if gn1 != 0.0:
                            cute.arch.atomic_add(g_normals.iterator + g * 3 + 1, gn1)
                        if gn2 != 0.0:
                            cute.arch.atomic_add(g_normals.iterator + g * 3 + 2, gn2)
                        for m_i in cutlass.range_constexpr(9):
                            if gm[m_i] != 0.0:
                                cute.arch.atomic_add(g_rt.iterator + g * 9 + m_i, gm[m_i])
                        for c in cutlass.range_constexpr(cdim):
                            if gc_local[c] != 0.0:
                                cute.arch.atomic_add(g_colors.iterator + g * cdim + c, gc_local[c])
                k -= 1

        cute.arch.sync_threads()
        chunk_end = chunk_start


@cute.kernel
def _backward_2dgs_multipix_kernel(
    means2d: cute.Tensor,
    ray_transforms: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    normals: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    accum_wz_buf: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    v_rnor: cute.Tensor,
    v_dist: cute.Tensor,
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_bg: cute.Tensor,
    n_images: int,
    width: int,
    height: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    distloss: cutlass.Constexpr,
    absgrad: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    pix_per_thr: cutlass.Constexpr,
):
    """Multi-pixel-per-thread 16x16 2DGS backward kernel with cofactor precompute & fewer atomics."""
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32
    chunk_sz: cutlass.Constexpr = 64

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(chunk_sz))
    s_mx = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz))
    s_my = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz))
    s_rt = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 9))
    s_nor = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 3))
    s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * cdim))
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8))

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

    px_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    py_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    in_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Int32)
    last_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Int32)
    Tf_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    T_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    va_bg_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    vn0_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    vn1_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    vn2_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    bn0_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    bn1_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    bn2_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    vr = cute.make_rmem_tensor((pix_per_thr, cdim), cutlass.Float32)
    buf = cute.make_rmem_tensor((pix_per_thr, cdim), cutlass.Float32)
    # Allocate distloss state only when needed
    d_sz: cutlass.Constexpr = pix_per_thr if distloss else 1
    awz_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
    vd_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
    sw_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
    swz_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
    bd_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
    bg_acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
    for c in cutlass.range_constexpr(cdim):
        bg_acc[c] = cute.Float32(0.0)

    my_max = cutlass.Int32(-1)
    for p in cutlass.range_constexpr(pix_per_thr):
        if cutlass.const_expr(pix_per_thr == 2):
            px = tx * 16 + (warp & 1) * 8 + (lane & 7)
            py = ty * 16 + (warp >> 1) * 8 + (lane >> 3) * 2 + p
        else:
            px = tx * 16 + (lane & 7) * 2 + (p & 1)
            py = ty * 16 + warp * 8 + (lane >> 3) * 2 + (p >> 1)
        px_a[p] = cute.Float32(px) + cute.Float32(0.5)
        py_a[p] = cute.Float32(py) + cute.Float32(0.5)
        ok = px < width and py < height
        in_a[p] = cutlass.Int32(1) if ok else cutlass.Int32(0)
        if ok:
            pix_idx = (img_id * height + py) * width + px
            ll = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
            last_a[p] = ll
            my_max = cute.max(my_max, ll)
            tf = final_t[pix_idx]
            Tf_a[p] = tf
            T_a[p] = tf
            vn0_a[p] = v_rnor[pix_idx * 3]
            vn1_a[p] = v_rnor[pix_idx * 3 + 1]
            vn2_a[p] = v_rnor[pix_idx * 3 + 2]
            bg_dot = cute.Float32(0.0)
            for c in cutlass.range_constexpr(cdim):
                g_c = v_rgb[pix_idx * cdim + c]
                vr[p, c] = g_c
                if cutlass.const_expr(has_bg):
                    bg_dot = bg_dot + bg_reg[c] * g_c
                    bg_acc[c] = bg_acc[c] + tf * g_c
            va_bg_a[p] = v_alpha[pix_idx] - bg_dot
            if cutlass.const_expr(distloss):
                awz_a[p] = accum_wz_buf[pix_idx]
                vd_a[p] = v_dist[pix_idx]
        else:
            last_a[p] = cutlass.Int32(-1)
            Tf_a[p] = cute.Float32(1.0)
            T_a[p] = cute.Float32(1.0)
            va_bg_a[p] = cute.Float32(0.0)
            vn0_a[p] = cute.Float32(0.0)
            vn1_a[p] = cute.Float32(0.0)
            vn2_a[p] = cute.Float32(0.0)
            for c in cutlass.range_constexpr(cdim):
                vr[p, c] = cute.Float32(0.0)
            if cutlass.const_expr(distloss):
                awz_a[p] = cute.Float32(0.0)
                vd_a[p] = cute.Float32(0.0)
        bn0_a[p] = cute.Float32(0.0)
        bn1_a[p] = cute.Float32(0.0)
        bn2_a[p] = cute.Float32(0.0)
        for c in cutlass.range_constexpr(cdim):
            buf[p, c] = cute.Float32(0.0)
        if cutlass.const_expr(distloss):
            sw_a[p] = cute.Float32(0.0)
            swz_a[p] = cute.Float32(0.0)
            bd_a[p] = cute.Float32(0.0)

    if cutlass.const_expr(has_bg):
        for c in cutlass.range_constexpr(cdim):
            bg_grad = _warp_sum(bg_acc[c])
            if lane == 0 and bg_grad != 0.0:
                cute.arch.atomic_add(g_bg.iterator + img_id * cdim + c, bg_grad)

    warp_max = cute.arch.warp_redux_sync(my_max, "max")
    if lane == 0:
        s_wmax[warp] = warp_max
    cute.arch.sync_threads()
    block_max = cutlass.Int32(-1)
    for w_i in cutlass.range_constexpr(n_warps):
        block_max = cute.max(block_max, s_wmax[w_i])

    col_reg = cute.make_rmem_tensor(cdim, cutlass.Float32)
    gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)
    gm = cute.make_rmem_tensor(9, cutlass.Float32)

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
                s_op[tid] = opacities[g]
                gm_b = g * 9
                sm_b = tid * 9
                for m_i in cutlass.range_constexpr(9):
                    s_rt[sm_b + m_i] = ray_transforms[gm_b + m_i]
                s_nor[tid * 3] = normals[g * 3]
                s_nor[tid * 3 + 1] = normals[g * 3 + 1]
                s_nor[tid * 3 + 2] = normals[g * 3 + 2]
                gc_b = g * cdim
                sc_b = tid * cdim
                for c in cutlass.range_constexpr(cdim):
                    s_col[sc_b + c] = colors[gc_b + c]
        cute.arch.sync_threads()

        if chunk_start <= warp_max:
            k = cute.min(chunk_len - 1, warp_max - chunk_start)
            while k >= 0:
                step = chunk_start + k
                g = s_gid[k]
                if g >= 0:
                    sm_b = k * 9
                    m00 = s_rt[sm_b]
                    m01 = s_rt[sm_b + 1]
                    m02 = s_rt[sm_b + 2]
                    m10 = s_rt[sm_b + 3]
                    m11 = s_rt[sm_b + 4]
                    m12 = s_rt[sm_b + 5]
                    m20 = s_rt[sm_b + 6]
                    m21 = s_rt[sm_b + 7]
                    m22 = s_rt[sm_b + 8]
                    mx = s_mx[k]
                    my = s_my[k]
                    op = s_op[k]
                    nor0 = s_nor[k * 3]
                    nor1 = s_nor[k * 3 + 1]
                    nor2 = s_nor[k * 3 + 2]
                    sc_b = k * cdim
                    for c in cutlass.range_constexpr(cdim):
                        col_reg[c] = s_col[sc_b + c]
                        gc_local[c] = cute.Float32(0.0)
                    for m_i in cutlass.range_constexpr(9):
                        gm[m_i] = cute.Float32(0.0)
                    g_mx = cute.Float32(0.0)
                    g_my = cute.Float32(0.0)
                    g_dx = cute.Float32(0.0)
                    g_dy = cute.Float32(0.0)
                    g_op = cute.Float32(0.0)
                    gn0 = cute.Float32(0.0)
                    gn1 = cute.Float32(0.0)
                    gn2 = cute.Float32(0.0)
                    any_p = False

                    for p in cutlass.range_constexpr(pix_per_thr):
                        if in_a[p] != 0 and step <= last_a[p]:
                            px_f = px_a[p]
                            py_f = py_a[p]
                            hu0 = px_f * m20 - m00
                            hu1 = px_f * m21 - m01
                            hu2 = px_f * m22 - m02
                            hv0 = py_f * m20 - m10
                            hv1 = py_f * m21 - m11
                            hv2 = py_f * m22 - m12
                            zx = hu1 * hv2 - hu2 * hv1
                            zy = hu2 * hv0 - hu0 * hv2
                            zz = hu0 * hv1 - hu1 * hv0
                            if cute.abs(zz) > cute.Float32(1e-12):
                                inv_zz = cute.Float32(1.0) / zz
                                u = zx * inv_zz
                                v = zy * inv_zz
                                gw_3d = u * u + v * v
                                dx = mx - px_f
                                dy = my - py_f
                                gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                                use_3d = gw_3d <= gw_2d
                                sigma = cute.Float32(0.5) * (gw_3d if use_3d else gw_2d)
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
                                        T_b = T_a[p] * ra
                                        T_a[p] = T_b
                                        fac = alpha * T_b
                                        va_term = Tf_a[p] * ra * va_bg_a[p]
                                        z_g = col_reg[cdim - 1]
                                        for c in cutlass.range_constexpr(cdim):
                                            cc = col_reg[c]
                                            vc = vr[p, c]
                                            gc_local[c] = gc_local[c] + fac * vc
                                            va_term = va_term + (cc * T_b - buf[p, c] * ra) * vc
                                            buf[p, c] = buf[p, c] + cc * fac
                                        vn0 = vn0_a[p]
                                        vn1 = vn1_a[p]
                                        vn2 = vn2_a[p]
                                        gn0 = gn0 + fac * vn0
                                        gn1 = gn1 + fac * vn1
                                        gn2 = gn2 + fac * vn2
                                        va_term = va_term + (
                                            (nor0 * T_b - bn0_a[p] * ra) * vn0
                                            + (nor1 * T_b - bn1_a[p] * ra) * vn1
                                            + (nor2 * T_b - bn2_a[p] * ra) * vn2
                                        )
                                        bn0_a[p] = bn0_a[p] + nor0 * fac
                                        bn1_a[p] = bn1_a[p] + nor1 * fac
                                        bn2_a[p] = bn2_a[p] + nor2 * fac

                                        if cutlass.const_expr(distloss):
                                            pref_w = cute.Float32(1.0) - T_b
                                            pref_wz = awz_a[p] - swz_a[p] - fac * z_g
                                            dD_dw = cute.Float32(2.0) * (
                                                z_g * pref_w - pref_wz + swz_a[p] - z_g * sw_a[p]
                                            )
                                            dD_dz = cute.Float32(2.0) * fac * (pref_w - sw_a[p])
                                            va_term = va_term + vd_a[p] * (
                                                T_b * dD_dw - ra * bd_a[p]
                                            )
                                            gc_local[cdim - 1] = (
                                                gc_local[cdim - 1] + vd_a[p] * dD_dz
                                            )
                                            sw_a[p] = sw_a[p] + fac
                                            swz_a[p] = swz_a[p] + fac * z_g
                                            bd_a[p] = bd_a[p] + fac * dD_dw

                                        if raw_a <= cute.Float32(MAX_ALPHA):
                                            g_op = g_op + vis * va_term
                                            v_sigma = -raw_a * va_term
                                            if use_3d:
                                                v_u = v_sigma * u
                                                v_v = v_sigma * v
                                                v_zx = v_u * inv_zz
                                                v_zy = v_v * inv_zz
                                                v_zz = -(v_u * u + v_v * v) * inv_zz
                                                v_hu0 = hv1 * v_zz - hv2 * v_zy
                                                v_hu1 = hv2 * v_zx - hv0 * v_zz
                                                v_hu2 = hv0 * v_zy - hv1 * v_zx
                                                v_hv0 = v_zy * hu2 - v_zz * hu1
                                                v_hv1 = v_zz * hu0 - v_zx * hu2
                                                v_hv2 = v_zx * hu1 - v_zy * hu0
                                                gm[0] = gm[0] - v_hu0
                                                gm[1] = gm[1] - v_hu1
                                                gm[2] = gm[2] - v_hu2
                                                gm[3] = gm[3] - v_hv0
                                                gm[4] = gm[4] - v_hv1
                                                gm[5] = gm[5] - v_hv2
                                                gm[6] = gm[6] + px_f * v_hu0 + py_f * v_hv0
                                                gm[7] = gm[7] + px_f * v_hu1 + py_f * v_hv1
                                                gm[8] = gm[8] + px_f * v_hu2 + py_f * v_hv2
                                                pdx = -(v_hu0 * m20 + v_hu1 * m21 + v_hu2 * m22)
                                                pdy = -(v_hv0 * m20 + v_hv1 * m21 + v_hv2 * m22)
                                                if cutlass.const_expr(absgrad):
                                                    g_dx = g_dx + cute.abs(pdx)
                                                    g_dy = g_dy + cute.abs(pdy)
                                                else:
                                                    g_dx = g_dx + pdx
                                                    g_dy = g_dy + pdy
                                            else:
                                                pmx = (
                                                    v_sigma
                                                    * cute.Float32(FILTER_INV_SQUARE_2DGS)
                                                    * dx
                                                )
                                                pmy = (
                                                    v_sigma
                                                    * cute.Float32(FILTER_INV_SQUARE_2DGS)
                                                    * dy
                                                )
                                                g_mx = g_mx + pmx
                                                g_my = g_my + pmy
                                                if cutlass.const_expr(absgrad):
                                                    g_dx = g_dx + cute.abs(pmx)
                                                    g_dy = g_dy + cute.abs(pmy)
                                                else:
                                                    g_dx = g_dx + pmx
                                                    g_dy = g_dy + pmy

                    if cute.arch.vote_any_sync(any_p):
                        g_mx = _warp_sum(g_mx)
                        g_my = _warp_sum(g_my)
                        g_dx = _warp_sum(g_dx)
                        g_dy = _warp_sum(g_dy)
                        g_op = _warp_sum(g_op)
                        gn0 = _warp_sum(gn0)
                        gn1 = _warp_sum(gn1)
                        gn2 = _warp_sum(gn2)
                        for m_i in cutlass.range_constexpr(9):
                            gm[m_i] = _warp_sum(gm[m_i])
                        for c in cutlass.range_constexpr(cdim):
                            gc_local[c] = _warp_sum(gc_local[c])
                        if lane == 0:
                            if g_mx != 0.0:
                                cute.arch.atomic_add(g_means2d.iterator + g * 2, g_mx)
                            if g_my != 0.0:
                                cute.arch.atomic_add(g_means2d.iterator + g * 2 + 1, g_my)
                            if g_dx != 0.0:
                                cute.arch.atomic_add(g_densify.iterator + g * 2, g_dx)
                            if g_dy != 0.0:
                                cute.arch.atomic_add(g_densify.iterator + g * 2 + 1, g_dy)
                            if g_op != 0.0:
                                cute.arch.atomic_add(g_opacities.iterator + g, g_op)
                            if gn0 != 0.0:
                                cute.arch.atomic_add(g_normals.iterator + g * 3, gn0)
                            if gn1 != 0.0:
                                cute.arch.atomic_add(g_normals.iterator + g * 3 + 1, gn1)
                            if gn2 != 0.0:
                                cute.arch.atomic_add(g_normals.iterator + g * 3 + 2, gn2)
                            for m_i in cutlass.range_constexpr(9):
                                if gm[m_i] != 0.0:
                                    cute.arch.atomic_add(g_rt.iterator + g * 9 + m_i, gm[m_i])
                            for c in cutlass.range_constexpr(cdim):
                                if gc_local[c] != 0.0:
                                    cute.arch.atomic_add(
                                        g_colors.iterator + g * cdim + c, gc_local[c]
                                    )
                k -= 1

        cute.arch.sync_threads()
        chunk_end = chunk_start


@cute.jit
def launch_forward_2dgs(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    ray_transforms: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    normals: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    pair_count: cute.Tensor,
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_normals: cute.Tensor,
    out_distort: cute.Tensor,
    out_median: cute.Tensor,
    out_final_t: cute.Tensor,
    out_accum_wz: cute.Tensor,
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
    distloss: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
):
    block_sz: cutlass.Constexpr = max(32, min(256, tile_size * tile_size))
    _forward_2dgs_kernel(
        means2d,
        ray_transforms,
        colors,
        opacities,
        normals,
        offsets,
        flatten_ids,
        backgrounds,
        masks,
        pair_count,
        out_rgb,
        out_alpha,
        out_normals,
        out_distort,
        out_median,
        out_final_t,
        out_accum_wz,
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
        distloss,
        has_pair_count,
        save_bwd_state,
        block_sz,
    ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream)


@cute.jit
def launch_backward_2dgs(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    ray_transforms: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    normals: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    accum_wz_buf: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    v_rnor: cute.Tensor,
    v_dist: cute.Tensor,
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_bg: cute.Tensor,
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
    distloss: cutlass.Constexpr,
    absgrad: cutlass.Constexpr,
):
    n_z = max(n_gauss, 1)
    bg_z = max(n_images * cdim, 1) if cutlass.const_expr(has_bg) else 1
    z_grid = (n_z + bg_z + 255) // 256
    _zero_2dgs_grads_kernel(
        g_means2d,
        g_rt,
        g_colors,
        g_opacities,
        g_normals,
        g_densify,
        g_bg,
        n_z,
        bg_z,
        cdim,
        has_bg,
    ).launch(grid=[z_grid, 1, 1], block=[256, 1, 1], stream=stream)

    if n_isects > 0:
        if cutlass.const_expr(tile_size == 16 and cdim <= 4):
            n_w: cutlass.Constexpr = 4
            ppt: cutlass.Constexpr = 2
            _backward_2dgs_multipix_kernel(
                means2d,
                ray_transforms,
                colors,
                opacities,
                normals,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                final_t,
                accum_wz_buf,
                last_local_buf,
                v_rgb,
                v_alpha,
                v_rnor,
                v_dist,
                g_means2d,
                g_rt,
                g_colors,
                g_opacities,
                g_normals,
                g_densify,
                g_bg,
                n_images,
                width,
                height,
                tiles_x,
                tiles_y,
                n_isects,
                cdim,
                has_bg,
                has_mask,
                distloss,
                absgrad,
                n_w,
                ppt,
            ).launch(
                grid=[n_images * tiles_x * tiles_y, 1, 1], block=[n_w * 32, 1, 1], stream=stream
            )
        else:
            block_sz: cutlass.Constexpr = max(32, tile_size * tile_size)
            _backward_2dgs_kernel(
                means2d,
                ray_transforms,
                colors,
                opacities,
                normals,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                final_t,
                accum_wz_buf,
                last_local_buf,
                v_rgb,
                v_alpha,
                v_rnor,
                v_dist,
                g_means2d,
                g_rt,
                g_colors,
                g_opacities,
                g_normals,
                g_densify,
                g_bg,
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
                distloss,
                absgrad,
                block_sz,
            ).launch(
                grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream
            )


@functools.lru_cache(maxsize=256)
def _get_rast2d_fwd_call(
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
    distloss: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
):
    from cutlass.jax import cutlass_call

    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    return cutlass_call(
        launch_forward_2dgs,
        compile_key=launch_forward_2dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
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
        distloss=distloss,
        has_pair_count=has_pair_count,
        save_bwd_state=save_bwd_state,
    )


@functools.lru_cache(maxsize=256)
def _get_rast2d_bwd_call(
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
    distloss: bool,
    absgrad: bool,
):
    from cutlass.jax import cutlass_call

    m_alloc = max(m_count, 1)
    return cutlass_call(
        launch_backward_2dgs,
        compile_key=launch_backward_2dgs,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 9,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((m_alloc * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_imgs * cdim if has_bg else 1,), jnp.float32),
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
        distloss=distloss,
        absgrad=absgrad,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24),
)
def _rast2d_cute_op(
    m2d,
    rt,
    col,
    opa,
    nor,
    den,
    bg,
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
    distloss: bool,
    absgrad: bool,
    has_pair_count: bool,
):
    del den, m_count, absgrad
    fwd = _get_rast2d_fwd_call(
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
        distloss,
        has_pair_count,
        False,
    )
    rgb, alpha, rnor, distort, med, _, _, _ = fwd(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1),
    )


def _rast2d_cute_fwd(
    m2d,
    rt,
    col,
    opa,
    nor,
    den,
    bg,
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
    distloss,
    absgrad,
    has_pair_count,
):
    del den, m_count, absgrad
    fwd = _get_rast2d_fwd_call(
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
        distloss,
        has_pair_count,
        True,
    )
    rgb, alpha, rnor, distort, med, final_t, accum_wz, last_local = fwd(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1),
    ), (m2d, rt, col, opa, nor, bg, off_a, fid_a, msk_a, final_t, accum_wz, last_local)


def _rast2d_cute_bwd(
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
    distloss,
    absgrad,
    has_pair_count,
    res,
    cotangents,
):
    del has_pair_count
    m2d, rt, col, opa, nor, bg, off_a, fid_a, msk_a, final_t, accum_wz, last_local = res
    v_rgb, v_alpha, v_rnor, v_dist, _v_med = cotangents
    m_alloc = max(m_count, 1)
    bwd = _get_rast2d_bwd_call(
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
        distloss,
        absgrad,
    )
    gm, grt, gcol, gop, gnor, gden, gbg = bwd(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        v_rgb.astype(jnp.float32).reshape(-1),
        v_alpha.astype(jnp.float32).reshape(-1),
        v_rnor.astype(jnp.float32).reshape(-1),
        v_dist.astype(jnp.float32).reshape(-1),
    )
    return (
        gm.reshape(m_alloc, 2),
        grt.reshape(m_alloc, 3, 3),
        gcol.reshape(m_alloc, cdim),
        gop.reshape(m_alloc),
        gnor.reshape(m_alloc, 3),
        gden.reshape(m_alloc, 2),
        gbg if has_bg else jnp.zeros_like(bg),
        None,
        None,
        None,
        None,
    )


_rast2d_cute_op.defvjp(_rast2d_cute_fwd, _rast2d_cute_bwd)


def rasterize_2dgs_cute(
    means2d: Array,
    ray_transforms: Array,
    colors: Array,
    opacities: Array,
    normals: Array,
    densify: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    absgrad: bool = False,
    distloss: bool = False,
    *,
    pair_count: Array | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """CuTe GPU 2DGS rasterizer with SMEM batching, warp-vote skip, and exact custom_vjp."""
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])

    m2d_flat = means2d.astype(jnp.float32).reshape(-1, 2)
    rt_flat = ray_transforms.astype(jnp.float32).reshape(-1, 3, 3)
    col_flat = colors.astype(jnp.float32).reshape(-1, D)
    opa_flat = opacities.astype(jnp.float32).reshape(-1)
    nor_flat = normals.astype(jnp.float32).reshape(-1, 3)
    den_flat = densify.astype(jnp.float32).reshape(-1, 2)

    m2d_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else m2d_flat
    rt_safe = jnp.zeros((1, 3, 3), dtype=jnp.float32) if M == 0 else rt_flat
    col_safe = jnp.zeros((1, D), dtype=jnp.float32) if M == 0 else col_flat
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_flat
    nor_safe = jnp.zeros((1, 3), dtype=jnp.float32) if M == 0 else nor_flat
    den_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else den_flat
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
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    rgb, alpha, rnor, distort, med = _rast2d_cute_op(
        m2d_safe,
        rt_safe,
        col_safe,
        opa_safe,
        nor_safe,
        den_safe,
        bg_arg,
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
        distloss,
        absgrad,
        has_pc,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
        rnor.reshape(*batch_img_shape, image_height, image_width, 3),
        distort.reshape(*batch_img_shape, image_height, image_width, 1),
        med.reshape(*batch_img_shape, image_height, image_width, 1),
    )


__all__ = ["rasterize_2dgs_cute"]
