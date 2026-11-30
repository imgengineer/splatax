"""CuTe DSL Eval3D world-space ray-Gaussian rasterizer with SMEM precompute & warp-vote skip."""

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
from ._common import _NEG_HALF_LOG2E, _warp_sum


@cute.kernel
def _forward_eval3d_kernel(
    means: cute.Tensor,  # [B * N * 3] f32
    quats: cute.Tensor,  # [B * N * 4] f32 (wxyz)
    scales: cute.Tensor,  # [B * N * 3] f32
    colors: cute.Tensor,  # [I * N * D] f32
    opacities: cute.Tensor,  # [I * N] f32
    ray_o: cute.Tensor,  # [I * H * W * 3] f32
    ray_d: cute.Tensor,  # [I * H * W * 3] f32
    ray_valid: cute.Tensor,  # [I * H * W] i8
    offsets: cute.Tensor,  # [I * TH * TW] i32
    flatten_ids: cute.Tensor,  # [n_isects] i32
    backgrounds: cute.Tensor,  # [I * D] f32 (or [1])
    masks: cute.Tensor,  # [I * TH * TW] i8 (or [1])
    pair_count: cute.Tensor,  # [1] i32 (unused when has_pair_count=False)
    out_rgb: cute.Tensor,  # [I * H * W * D] f32
    out_alpha: cute.Tensor,  # [I * H * W] f32
    out_normals: cute.Tensor,  # [I * H * W * 3] f32
    out_final_t: cute.Tensor,  # [I * H * W] f32
    out_last_local: cute.Tensor,  # [I * H * W] i32
    out_counts: cute.Tensor,  # [I * H * W] i32
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    pinhole_inline: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid % 32

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    b_idx = img_id // n_cameras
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
        # Cooperative SMEM precomputation of R^T*inv_s, pinhole gro, means, opacities (+ colors)
        smem = SmemAllocator()
        fwd_batch: cutlass.Constexpr = 64 if block_sz >= 64 else block_sz
        s_fgid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(fwd_batch))
        s_m = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(1 if pinhole_inline else fwd_batch * 3)
        )
        s_gro = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(fwd_batch * 3 if pinhole_inline else 1)
        )
        s_rs = smem.allocate_tensor(cutlass.Float32, cute.make_layout(fwd_batch * 9))
        s_r2 = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(fwd_batch * 3 if return_normals else 1)
        )
        s_s = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(fwd_batch * 3 if use_hit_distance else 1)
        )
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
        pix_idx = (img_id * height + py) * width + px

        cam_o0 = cute.Float32(0.0)
        cam_o1 = cute.Float32(0.0)
        cam_o2 = cute.Float32(0.0)
        if cutlass.const_expr(pinhole_inline):
            cb = img_id * 16
            cam_o0 = ray_o[cb]
            cam_o1 = ray_o[cb + 1]
            cam_o2 = ray_o[cb + 2]

        ro0 = cam_o0
        ro1 = cam_o1
        ro2 = cam_o2
        rd0 = cute.Float32(0.0)
        rd1 = cute.Float32(0.0)
        rd2 = cute.Float32(1.0)
        r_ok = False
        if in_image:
            if cutlass.const_expr(pinhole_inline):
                cb = img_id * 16
                dc0 = (cute.Float32(px) + cute.Float32(0.5) - ray_o[cb + 14]) * ray_o[cb + 12]
                dc1 = (cute.Float32(py) + cute.Float32(0.5) - ray_o[cb + 15]) * ray_o[cb + 13]
                inv_d = cute.rsqrt(dc0 * dc0 + dc1 * dc1 + cute.Float32(1.0))
                dc0 = dc0 * inv_d
                dc1 = dc1 * inv_d
                dc2 = inv_d
                rd0 = ray_o[cb + 3] * dc0 + ray_o[cb + 4] * dc1 + ray_o[cb + 5] * dc2
                rd1 = ray_o[cb + 6] * dc0 + ray_o[cb + 7] * dc1 + ray_o[cb + 8] * dc2
                rd2 = ray_o[cb + 9] * dc0 + ray_o[cb + 10] * dc1 + ray_o[cb + 11] * dc2
                r_ok = True
            else:
                ro0 = ray_o[pix_idx * 3]
                ro1 = ray_o[pix_idx * 3 + 1]
                ro2 = ray_o[pix_idx * 3 + 2]
                rd0 = ray_d[pix_idx * 3]
                rd1 = ray_d[pix_idx * 3 + 1]
                rd2 = ray_d[pix_idx * 3 + 2]
                r_ok = ray_valid[pix_idx] != 0

        acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
        for c in cutlass.range_constexpr(cdim):
            acc[c] = cute.Float32(0.0)
        n_acc0 = cute.Float32(0.0)
        n_acc1 = cute.Float32(0.0)
        n_acc2 = cute.Float32(0.0)
        T = cute.Float32(1.0)
        last_local = cutlass.Int32(-1)
        cnt = cutlass.Int32(0)
        done = (not in_image) or (not r_ok)

        batch_start = start
        block_active = True
        parity = cutlass.Int32(0)
        while batch_start < end and block_active:
            batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
            if tid == 0:
                s_active[parity] = cutlass.Int32(0)
            if tid < batch_len:
                flat_g = flatten_ids[batch_start + tid]
                s_fgid[tid] = flat_g
                if flat_g >= 0:
                    bg_idx = b_idx * n_gauss_per_batch + (flat_g % n_gauss_per_batch)
                    qw = quats[bg_idx * 4]
                    qx = quats[bg_idx * 4 + 1]
                    qy = quats[bg_idx * 4 + 2]
                    qz = quats[bg_idx * 4 + 3]
                    qn_inv = cute.rsqrt(
                        cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
                    )
                    w = qw * qn_inv
                    x = qx * qn_inv
                    y = qy * qn_inv
                    z = qz * qn_inv
                    r00 = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                    r01 = cute.Float32(2.0) * (x * y - w * z)
                    r02 = cute.Float32(2.0) * (x * z + w * y)
                    r10 = cute.Float32(2.0) * (x * y + w * z)
                    r11 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                    r12 = cute.Float32(2.0) * (y * z - w * x)
                    r20 = cute.Float32(2.0) * (x * z - w * y)
                    r21 = cute.Float32(2.0) * (y * z + w * x)
                    r22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)

                    s0 = scales[bg_idx * 3]
                    s1 = scales[bg_idx * 3 + 1]
                    s2 = scales[bg_idx * 3 + 2]
                    is0 = cute.arch.rcp_approx(cute.max(s0, cute.Float32(1e-8)))
                    is1 = cute.arch.rcp_approx(cute.max(s1, cute.Float32(1e-8)))
                    is2 = cute.arch.rcp_approx(cute.max(s2, cute.Float32(1e-8)))
                    rs00 = r00 * is0
                    rs01 = r10 * is0
                    rs02 = r20 * is0
                    rs10 = r01 * is1
                    rs11 = r11 * is1
                    rs12 = r21 * is1
                    rs20 = r02 * is2
                    rs21 = r12 * is2
                    rs22 = r22 * is2
                    rb = tid * 9
                    s_rs[rb] = rs00
                    s_rs[rb + 1] = rs01
                    s_rs[rb + 2] = rs02
                    s_rs[rb + 3] = rs10
                    s_rs[rb + 4] = rs11
                    s_rs[rb + 5] = rs12
                    s_rs[rb + 6] = rs20
                    s_rs[rb + 7] = rs21
                    s_rs[rb + 8] = rs22
                    if cutlass.const_expr(return_normals):
                        s_r2[tid * 3] = r02
                        s_r2[tid * 3 + 1] = r12
                        s_r2[tid * 3 + 2] = r22
                    if cutlass.const_expr(use_hit_distance):
                        s_s[tid * 3] = s0
                        s_s[tid * 3 + 1] = s1
                        s_s[tid * 3 + 2] = s2
                    m0 = means[bg_idx * 3]
                    m1 = means[bg_idx * 3 + 1]
                    m2 = means[bg_idx * 3 + 2]
                    if cutlass.const_expr(pinhole_inline):
                        dm0 = cam_o0 - m0
                        dm1 = cam_o1 - m1
                        dm2 = cam_o2 - m2
                        s_gro[tid * 3] = rs00 * dm0 + rs01 * dm1 + rs02 * dm2
                        s_gro[tid * 3 + 1] = rs10 * dm0 + rs11 * dm1 + rs12 * dm2
                        s_gro[tid * 3 + 2] = rs20 * dm0 + rs21 * dm1 + rs22 * dm2
                    else:
                        s_m[tid * 3] = m0
                        s_m[tid * 3 + 1] = m1
                        s_m[tid * 3 + 2] = m2
                    s_op[tid] = opacities[flat_g]
                    if cutlass.const_expr(cache_col):
                        gc_b = flat_g * cdim
                        sc_b = tid * cdim
                        for c in cutlass.range_constexpr(cdim):
                            s_col[sc_b + c] = colors[gc_b + c]
            cute.arch.sync_threads()

            if not done:
                k = cutlass.Int32(0)
                while k < batch_len and not done:
                    flat_g = s_fgid[k]
                    if flat_g < 0:
                        done = True
                    else:
                        rb = k * 9
                        rs00 = s_rs[rb]
                        rs01 = s_rs[rb + 1]
                        rs02 = s_rs[rb + 2]
                        rs10 = s_rs[rb + 3]
                        rs11 = s_rs[rb + 4]
                        rs12 = s_rs[rb + 5]
                        rs20 = s_rs[rb + 6]
                        rs21 = s_rs[rb + 7]
                        rs22 = s_rs[rb + 8]
                        if cutlass.const_expr(pinhole_inline):
                            gro0 = s_gro[k * 3]
                            gro1 = s_gro[k * 3 + 1]
                            gro2 = s_gro[k * 3 + 2]
                        else:
                            d0 = ro0 - s_m[k * 3]
                            d1 = ro1 - s_m[k * 3 + 1]
                            d2_v = ro2 - s_m[k * 3 + 2]
                            gro0 = rs00 * d0 + rs01 * d1 + rs02 * d2_v
                            gro1 = rs10 * d0 + rs11 * d1 + rs12 * d2_v
                            gro2 = rs20 * d0 + rs21 * d1 + rs22 * d2_v

                        grd_r0 = rs00 * rd0 + rs01 * rd1 + rs02 * rd2
                        grd_r1 = rs10 * rd0 + rs11 * rd1 + rs12 * rd2
                        grd_r2 = rs20 * rd0 + rs21 * rd1 + rs22 * rd2
                        grd_inv = cute.rsqrt(
                            cute.max(
                                grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2,
                                cute.Float32(1e-16),
                            )
                        )
                        grd0 = grd_r0 * grd_inv
                        grd1 = grd_r1 * grd_inv
                        grd2 = grd_r2 * grd_inv

                        t_hit = -(grd0 * gro0 + grd1 * gro1 + grd2 * gro2)
                        if t_hit >= cute.Float32(0.0):
                            cx = grd1 * gro2 - grd2 * gro1
                            cy = grd2 * gro0 - grd0 * gro2
                            cz = grd0 * gro1 - grd1 * gro0
                            dist2 = cx * cx + cy * cy + cz * cz
                            alpha = cute.min(
                                cute.Float32(MAX_ALPHA),
                                s_op[k] * cute.exp2(cute.Float32(_NEG_HALF_LOG2E) * dist2),
                            )
                            if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                next_T = T * (cute.Float32(1.0) - alpha)
                                if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                    done = True
                                else:
                                    fac = alpha * T
                                    for c in cutlass.range_constexpr(cdim):
                                        if cutlass.const_expr(use_hit_distance and c == cdim - 1):
                                            hv0 = s_s[k * 3] * grd0 * t_hit
                                            hv1 = s_s[k * 3 + 1] * grd1 * t_hit
                                            hv2 = s_s[k * 3 + 2] * grd2 * t_hit
                                            hd = cute.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                                            acc[c] = acc[c] + fac * hd
                                        elif cutlass.const_expr(cache_col):
                                            acc[c] = acc[c] + fac * s_col[k * cdim + c]
                                        else:
                                            acc[c] = acc[c] + fac * colors[flat_g * cdim + c]
                                    if cutlass.const_expr(return_normals):
                                        nr02 = s_r2[k * 3]
                                        nr12 = s_r2[k * 3 + 1]
                                        nr22 = s_r2[k * 3 + 2]
                                        n_dot = nr02 * rd0 + nr12 * rd1 + nr22 * rd2
                                        sign_n = (
                                            cute.Float32(-1.0)
                                            if n_dot > cute.Float32(0.0)
                                            else cute.Float32(1.0)
                                        )
                                        n_acc0 = n_acc0 + fac * (sign_n * nr02)
                                        n_acc1 = n_acc1 + fac * (sign_n * nr12)
                                        n_acc2 = n_acc2 + fac * (sign_n * nr22)
                                    T = next_T
                                    last_local = (batch_start - start) + k
                                    cnt = cnt + 1
                    k += 1

            any_w = cute.arch.vote_any_sync(not done)
            if lane == 0 and any_w:
                s_active[parity] = cutlass.Int32(1)
            cute.arch.sync_threads()
            block_active = s_active[parity] != 0
            parity = cutlass.Int32(1) - parity
            batch_start += fwd_batch

        if in_image:
            for c in cutlass.range_constexpr(cdim):
                val = acc[c]
                if cutlass.const_expr(has_bg):
                    val = val + T * backgrounds[img_id * cdim + c]
                out_rgb[pix_idx * cdim + c] = val
            out_alpha[pix_idx] = cute.Float32(1.0) - T
            if cutlass.const_expr(return_normals):
                out_normals[pix_idx * 3] = n_acc0
                out_normals[pix_idx * 3 + 1] = n_acc1
                out_normals[pix_idx * 3 + 2] = n_acc2
            if cutlass.const_expr(save_bwd_state):
                out_final_t[pix_idx] = T
            out_last_local[pix_idx] = last_local
            out_counts[pix_idx] = cnt
    else:
        for local in range(tid, pixels_per_tile, block_sz):
            px = tx * tile_size + local % tile_size
            py = ty * tile_size + local // tile_size
            if px < width and py < height:
                pix_idx = (img_id * height + py) * width + px
                if cutlass.const_expr(pinhole_inline):
                    cb = img_id * 16
                    ro0 = ray_o[cb]
                    ro1 = ray_o[cb + 1]
                    ro2 = ray_o[cb + 2]
                    dc0 = (cute.Float32(px) + cute.Float32(0.5) - ray_o[cb + 14]) * ray_o[cb + 12]
                    dc1 = (cute.Float32(py) + cute.Float32(0.5) - ray_o[cb + 15]) * ray_o[cb + 13]
                    inv_d = cute.rsqrt(dc0 * dc0 + dc1 * dc1 + cute.Float32(1.0))
                    dc0 = dc0 * inv_d
                    dc1 = dc1 * inv_d
                    dc2 = inv_d
                    rd0 = ray_o[cb + 3] * dc0 + ray_o[cb + 4] * dc1 + ray_o[cb + 5] * dc2
                    rd1 = ray_o[cb + 6] * dc0 + ray_o[cb + 7] * dc1 + ray_o[cb + 8] * dc2
                    rd2 = ray_o[cb + 9] * dc0 + ray_o[cb + 10] * dc1 + ray_o[cb + 11] * dc2
                    r_ok = True
                else:
                    ro0 = ray_o[pix_idx * 3]
                    ro1 = ray_o[pix_idx * 3 + 1]
                    ro2 = ray_o[pix_idx * 3 + 2]
                    rd0 = ray_d[pix_idx * 3]
                    rd1 = ray_d[pix_idx * 3 + 1]
                    rd2 = ray_d[pix_idx * 3 + 2]
                    r_ok = ray_valid[pix_idx] != 0
                acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
                for c in cutlass.range_constexpr(cdim):
                    acc[c] = cute.Float32(0.0)
                n_acc0 = cute.Float32(0.0)
                n_acc1 = cute.Float32(0.0)
                n_acc2 = cute.Float32(0.0)
                T = cute.Float32(1.0)
                last_local = cutlass.Int32(-1)
                cnt = cutlass.Int32(0)
                pix_end = end if r_ok else start
                idx = start
                done = False
                while idx < pix_end and not done:
                    flat_g = flatten_ids[idx]
                    if flat_g < 0:
                        done = True
                    else:
                        g_local = flat_g % n_gauss_per_batch
                        bg_idx = b_idx * n_gauss_per_batch + g_local
                        qw = quats[bg_idx * 4]
                        qx = quats[bg_idx * 4 + 1]
                        qy = quats[bg_idx * 4 + 2]
                        qz = quats[bg_idx * 4 + 3]
                        qn_inv = cute.rsqrt(
                            cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
                        )
                        w = qw * qn_inv
                        x = qx * qn_inv
                        y = qy * qn_inv
                        z = qz * qn_inv
                        r00 = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                        r01 = cute.Float32(2.0) * (x * y - w * z)
                        r02 = cute.Float32(2.0) * (x * z + w * y)
                        r10 = cute.Float32(2.0) * (x * y + w * z)
                        r11 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                        r12 = cute.Float32(2.0) * (y * z - w * x)
                        r20 = cute.Float32(2.0) * (x * z - w * y)
                        r21 = cute.Float32(2.0) * (y * z + w * x)
                        r22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)
                        s0 = scales[bg_idx * 3]
                        s1 = scales[bg_idx * 3 + 1]
                        s2 = scales[bg_idx * 3 + 2]
                        is0 = cute.Float32(1.0) / cute.max(s0, cute.Float32(1e-8))
                        is1 = cute.Float32(1.0) / cute.max(s1, cute.Float32(1e-8))
                        is2 = cute.Float32(1.0) / cute.max(s2, cute.Float32(1e-8))
                        d0 = ro0 - means[bg_idx * 3]
                        d1 = ro1 - means[bg_idx * 3 + 1]
                        d2_v = ro2 - means[bg_idx * 3 + 2]
                        gro0 = (r00 * d0 + r10 * d1 + r20 * d2_v) * is0
                        gro1 = (r01 * d0 + r11 * d1 + r21 * d2_v) * is1
                        gro2 = (r02 * d0 + r12 * d1 + r22 * d2_v) * is2
                        grd_r0 = (r00 * rd0 + r10 * rd1 + r20 * rd2) * is0
                        grd_r1 = (r01 * rd0 + r11 * rd1 + r21 * rd2) * is1
                        grd_r2 = (r02 * rd0 + r12 * rd1 + r22 * rd2) * is2
                        grd_inv = cute.rsqrt(
                            cute.max(
                                grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2,
                                cute.Float32(1e-16),
                            )
                        )
                        grd0 = grd_r0 * grd_inv
                        grd1 = grd_r1 * grd_inv
                        grd2 = grd_r2 * grd_inv
                        t_hit = -(grd0 * gro0 + grd1 * gro1 + grd2 * gro2)
                        if t_hit >= cute.Float32(0.0):
                            cx = grd1 * gro2 - grd2 * gro1
                            cy = grd2 * gro0 - grd0 * gro2
                            cz = grd0 * gro1 - grd1 * gro0
                            dist2 = cx * cx + cy * cy + cz * cz
                            alpha = cute.min(
                                cute.Float32(MAX_ALPHA),
                                opacities[flat_g]
                                * cute.exp2(cute.Float32(_NEG_HALF_LOG2E) * dist2),
                            )
                            if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                next_T = T * (cute.Float32(1.0) - alpha)
                                if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                    done = True
                                else:
                                    fac = alpha * T
                                    for c in cutlass.range_constexpr(cdim):
                                        if cutlass.const_expr(use_hit_distance and c == cdim - 1):
                                            hv0 = s0 * grd0 * t_hit
                                            hv1 = s1 * grd1 * t_hit
                                            hv2 = s2 * grd2 * t_hit
                                            hd = cute.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                                            acc[c] = acc[c] + fac * hd
                                        else:
                                            acc[c] = acc[c] + fac * colors[flat_g * cdim + c]
                                    if cutlass.const_expr(return_normals):
                                        n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                                        sign_n = (
                                            cute.Float32(-1.0)
                                            if n_dot > cute.Float32(0.0)
                                            else cute.Float32(1.0)
                                        )
                                        n_acc0 = n_acc0 + fac * (sign_n * r02)
                                        n_acc1 = n_acc1 + fac * (sign_n * r12)
                                        n_acc2 = n_acc2 + fac * (sign_n * r22)
                                    T = next_T
                                    last_local = idx - start
                                    cnt = cnt + 1
                    idx += 1

                for c in cutlass.range_constexpr(cdim):
                    val = acc[c]
                    if cutlass.const_expr(has_bg):
                        val = val + T * backgrounds[img_id * cdim + c]
                    out_rgb[pix_idx * cdim + c] = val
                out_alpha[pix_idx] = cute.Float32(1.0) - T
                if cutlass.const_expr(return_normals):
                    out_normals[pix_idx * 3] = n_acc0
                    out_normals[pix_idx * 3 + 1] = n_acc1
                    out_normals[pix_idx * 3 + 2] = n_acc2
                if cutlass.const_expr(save_bwd_state):
                    out_final_t[pix_idx] = T
                out_last_local[pix_idx] = last_local
                out_counts[pix_idx] = cnt


@cute.kernel
def _backward_eval3d_kernel(
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    ray_o: cute.Tensor,
    ray_d: cute.Tensor,
    ray_valid: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    v_rnor: cute.Tensor,
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    pinhole_inline: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32
    n_warps = block_sz // 32

    # Precompute R(q), inv_s, means, opacities in SMEM once per 256-Gaussian chunk
    smem = SmemAllocator()
    s_fgid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(block_sz))
    s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz * 3))
    s_r = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz * 9))
    s_is = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz * 3))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8))

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    b_idx = img_id // n_cameras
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
    ro0 = cute.Float32(0.0)
    ro1 = cute.Float32(0.0)
    ro2 = cute.Float32(0.0)
    rd0 = cute.Float32(0.0)
    rd1 = cute.Float32(0.0)
    rd2 = cute.Float32(1.0)
    vn0 = cute.Float32(0.0)
    vn1 = cute.Float32(0.0)
    vn2 = cute.Float32(0.0)
    buf_n0 = cute.Float32(0.0)
    buf_n1 = cute.Float32(0.0)
    buf_n2 = cute.Float32(0.0)

    vr = cute.make_rmem_tensor(cdim, cutlass.Float32)
    buf = cute.make_rmem_tensor(cdim, cutlass.Float32)
    for c in cutlass.range_constexpr(cdim):
        vr[c] = cute.Float32(0.0)
        buf[c] = cute.Float32(0.0)

    pix_ray_ok = False
    if in_image:
        T_final = final_t[pix_idx]
        v_a = v_alpha[pix_idx]
        for c in cutlass.range_constexpr(cdim):
            g_c = v_rgb[pix_idx * cdim + c]
            vr[c] = g_c
            if cutlass.const_expr(has_bg):
                bg_dot += backgrounds[img_id * cdim + c] * g_c
        ray_ok_b = True if cutlass.const_expr(pinhole_inline) else (ray_valid[pix_idx] != 0)
        if tile_enabled and ray_ok_b:
            pix_ray_ok = True
            my_last = last_local_buf[pix_idx]
            if cutlass.const_expr(pinhole_inline):
                cb = img_id * 16
                ro0 = ray_o[cb]
                ro1 = ray_o[cb + 1]
                ro2 = ray_o[cb + 2]
                dc0 = (cute.Float32(px) + cute.Float32(0.5) - ray_o[cb + 14]) * ray_o[cb + 12]
                dc1 = (cute.Float32(py) + cute.Float32(0.5) - ray_o[cb + 15]) * ray_o[cb + 13]
                inv_d = cute.rsqrt(dc0 * dc0 + dc1 * dc1 + cute.Float32(1.0))
                dc0 = dc0 * inv_d
                dc1 = dc1 * inv_d
                dc2 = inv_d
                rd0 = ray_o[cb + 3] * dc0 + ray_o[cb + 4] * dc1 + ray_o[cb + 5] * dc2
                rd1 = ray_o[cb + 6] * dc0 + ray_o[cb + 7] * dc1 + ray_o[cb + 8] * dc2
                rd2 = ray_o[cb + 9] * dc0 + ray_o[cb + 10] * dc1 + ray_o[cb + 11] * dc2
            else:
                ro0 = ray_o[pix_idx * 3]
                ro1 = ray_o[pix_idx * 3 + 1]
                ro2 = ray_o[pix_idx * 3 + 2]
                rd0 = ray_d[pix_idx * 3]
                rd1 = ray_d[pix_idx * 3 + 1]
                rd2 = ray_d[pix_idx * 3 + 2]
            if cutlass.const_expr(return_normals):
                vn0 = v_rnor[pix_idx * 3]
                vn1 = v_rnor[pix_idx * 3 + 1]
                vn2 = v_rnor[pix_idx * 3 + 2]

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
    chunk_end = block_max_last + 1
    while chunk_end > 0:
        chunk_start = cute.max(cutlass.Int32(0), chunk_end - block_sz)
        chunk_len = chunk_end - chunk_start
        if tid < chunk_len:
            flat_g = flatten_ids[start + chunk_start + tid]
            s_fgid[tid] = flat_g
            if flat_g >= 0:
                bg_idx = b_idx * n_gauss_per_batch + (flat_g % n_gauss_per_batch)
                qw = quats[bg_idx * 4]
                qx = quats[bg_idx * 4 + 1]
                qy = quats[bg_idx * 4 + 2]
                qz = quats[bg_idx * 4 + 3]
                qn_inv = cute.rsqrt(
                    cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
                )
                w = qw * qn_inv
                x = qx * qn_inv
                y = qy * qn_inv
                z = qz * qn_inv
                rb = tid * 9
                s_r[rb] = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                s_r[rb + 1] = cute.Float32(2.0) * (x * y - w * z)
                s_r[rb + 2] = cute.Float32(2.0) * (x * z + w * y)
                s_r[rb + 3] = cute.Float32(2.0) * (x * y + w * z)
                s_r[rb + 4] = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                s_r[rb + 5] = cute.Float32(2.0) * (y * z - w * x)
                s_r[rb + 6] = cute.Float32(2.0) * (x * z - w * y)
                s_r[rb + 7] = cute.Float32(2.0) * (y * z + w * x)
                s_r[rb + 8] = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)
                s_is[tid * 3] = cute.Float32(1.0) / cute.max(scales[bg_idx * 3], cute.Float32(1e-8))
                s_is[tid * 3 + 1] = cute.Float32(1.0) / cute.max(
                    scales[bg_idx * 3 + 1], cute.Float32(1e-8)
                )
                s_is[tid * 3 + 2] = cute.Float32(1.0) / cute.max(
                    scales[bg_idx * 3 + 2], cute.Float32(1e-8)
                )
                s_m[tid * 3] = means[bg_idx * 3]
                s_m[tid * 3 + 1] = means[bg_idx * 3 + 1]
                s_m[tid * 3 + 2] = means[bg_idx * 3 + 2]
                s_op[tid] = opacities[flat_g]
        cute.arch.sync_threads()

        if chunk_start <= warp_max_last:
            k = cute.min(chunk_len - 1, warp_max_last - chunk_start)
            while k >= 0:
                step = chunk_start + k
                flat_g = s_fgid[k]
                hit = False
                d0 = cute.Float32(0.0)
                d1 = cute.Float32(0.0)
                d2_v = cute.Float32(0.0)
                gro0 = cute.Float32(0.0)
                gro1 = cute.Float32(0.0)
                gro2 = cute.Float32(0.0)
                grd_r0 = cute.Float32(0.0)
                grd_r1 = cute.Float32(0.0)
                grd_r2 = cute.Float32(0.0)
                grd_inv = cute.Float32(0.0)
                grd0 = cute.Float32(0.0)
                grd1 = cute.Float32(0.0)
                grd2 = cute.Float32(0.0)
                t_hit = cute.Float32(0.0)
                cx = cute.Float32(0.0)
                cy = cute.Float32(0.0)
                cz = cute.Float32(0.0)
                vis = cute.Float32(0.0)
                raw_alpha = cute.Float32(0.0)
                alpha = cute.Float32(0.0)

                if flat_g >= 0 and pix_ray_ok and step <= my_last:
                    rb = k * 9
                    r00 = s_r[rb]
                    r01 = s_r[rb + 1]
                    r02 = s_r[rb + 2]
                    r10 = s_r[rb + 3]
                    r11 = s_r[rb + 4]
                    r12 = s_r[rb + 5]
                    r20 = s_r[rb + 6]
                    r21 = s_r[rb + 7]
                    r22 = s_r[rb + 8]
                    is0 = s_is[k * 3]
                    is1 = s_is[k * 3 + 1]
                    is2 = s_is[k * 3 + 2]
                    d0 = ro0 - s_m[k * 3]
                    d1 = ro1 - s_m[k * 3 + 1]
                    d2_v = ro2 - s_m[k * 3 + 2]
                    gro0 = (r00 * d0 + r10 * d1 + r20 * d2_v) * is0
                    gro1 = (r01 * d0 + r11 * d1 + r21 * d2_v) * is1
                    gro2 = (r02 * d0 + r12 * d1 + r22 * d2_v) * is2
                    grd_r0 = (r00 * rd0 + r10 * rd1 + r20 * rd2) * is0
                    grd_r1 = (r01 * rd0 + r11 * rd1 + r21 * rd2) * is1
                    grd_r2 = (r02 * rd0 + r12 * rd1 + r22 * rd2) * is2
                    grd_inv = cute.rsqrt(
                        cute.max(
                            grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2,
                            cute.Float32(1e-16),
                        )
                    )
                    grd0 = grd_r0 * grd_inv
                    grd1 = grd_r1 * grd_inv
                    grd2 = grd_r2 * grd_inv
                    t_hit = -(grd0 * gro0 + grd1 * gro1 + grd2 * gro2)
                    if t_hit >= cute.Float32(0.0):
                        cx = grd1 * gro2 - grd2 * gro1
                        cy = grd2 * gro0 - grd0 * gro2
                        cz = grd0 * gro1 - grd1 * gro0
                        dist2 = cx * cx + cy * cy + cz * cz
                        vis = cute.exp2(cute.Float32(_NEG_HALF_LOG2E) * dist2)
                        raw_alpha = s_op[k] * vis
                        alpha = cute.min(cute.Float32(MAX_ALPHA), raw_alpha)
                        if alpha >= cute.Float32(ALPHA_THRESHOLD):
                            hit = True

                # Skip ALL backward math, 14 warp reductions, and 14 atomics if 0 lanes hit!
                if cute.arch.vote_any_sync(hit):
                    bg_idx = b_idx * n_gauss_per_batch + (flat_g % n_gauss_per_batch)
                    gm0 = cute.Float32(0.0)
                    gm1 = cute.Float32(0.0)
                    gm2 = cute.Float32(0.0)
                    gq0 = cute.Float32(0.0)
                    gq1 = cute.Float32(0.0)
                    gq2 = cute.Float32(0.0)
                    gq3 = cute.Float32(0.0)
                    gs0 = cute.Float32(0.0)
                    gs1 = cute.Float32(0.0)
                    gs2 = cute.Float32(0.0)
                    g_op = cute.Float32(0.0)
                    gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)
                    for c in cutlass.range_constexpr(cdim):
                        gc_local[c] = cute.Float32(0.0)

                    if hit:
                        rb = k * 9
                        r00 = s_r[rb]
                        r01 = s_r[rb + 1]
                        r02 = s_r[rb + 2]
                        r10 = s_r[rb + 3]
                        r11 = s_r[rb + 4]
                        r12 = s_r[rb + 5]
                        r20 = s_r[rb + 6]
                        r21 = s_r[rb + 7]
                        r22 = s_r[rb + 8]
                        is0 = s_is[k * 3]
                        is1 = s_is[k * 3 + 1]
                        is2 = s_is[k * 3 + 2]
                        s0 = scales[bg_idx * 3]
                        s1 = scales[bg_idx * 3 + 1]
                        s2 = scales[bg_idx * 3 + 2]
                        qw = quats[bg_idx * 4]
                        qx = quats[bg_idx * 4 + 1]
                        qy = quats[bg_idx * 4 + 2]
                        qz = quats[bg_idx * 4 + 3]
                        q_inv = cute.rsqrt(
                            cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
                        )
                        w = qw * q_inv
                        x = qx * q_inv
                        y = qy * q_inv
                        z = qz * q_inv

                        ra = cute.arch.rcp_approx(
                            cute.max(cute.Float32(MIN_ONE_MINUS_ALPHA), cute.Float32(1.0) - alpha)
                        )
                        T_b = T * ra
                        fac = alpha * T_b
                        T = T_b

                        va_term = T_final * ra * (v_a - bg_dot)
                        hd = cute.Float32(0.0)
                        hv0 = cute.Float32(0.0)
                        hv1 = cute.Float32(0.0)
                        hv2 = cute.Float32(0.0)
                        for c in cutlass.range_constexpr(cdim):
                            if cutlass.const_expr(use_hit_distance and c == cdim - 1):
                                hv0 = s0 * grd0 * t_hit
                                hv1 = s1 * grd1 * t_hit
                                hv2 = s2 * grd2 * t_hit
                                hd = cute.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                                va_term += (hd * T_b - buf[c] * ra) * vr[c]
                                buf[c] += hd * fac
                            else:
                                col_c = colors[flat_g * cdim + c]
                                gc_local[c] = fac * vr[c]
                                va_term += (col_c * T_b - buf[c] * ra) * vr[c]
                                buf[c] += col_c * fac

                        sign_n = cute.Float32(1.0)
                        if cutlass.const_expr(return_normals):
                            n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                            if n_dot > cute.Float32(0.0):
                                sign_n = cute.Float32(-1.0)
                            nv0 = sign_n * r02
                            nv1 = sign_n * r12
                            nv2 = sign_n * r22
                            va_term += (
                                (nv0 * T_b - buf_n0 * ra) * vn0
                                + (nv1 * T_b - buf_n1 * ra) * vn1
                                + (nv2 * T_b - buf_n2 * ra) * vn2
                            )
                            buf_n0 += nv0 * fac
                            buf_n1 += nv1 * fac
                            buf_n2 += nv2 * fac

                        v_grd0 = cute.Float32(0.0)
                        v_grd1 = cute.Float32(0.0)
                        v_grd2 = cute.Float32(0.0)
                        v_gro0 = cute.Float32(0.0)
                        v_gro1 = cute.Float32(0.0)
                        v_gro2 = cute.Float32(0.0)

                        if raw_alpha <= cute.Float32(MAX_ALPHA):
                            g_op = vis * va_term
                            v_d2 = cute.Float32(-0.5) * raw_alpha * va_term
                            vcx = cute.Float32(2.0) * v_d2 * cx
                            vcy = cute.Float32(2.0) * v_d2 * cy
                            vcz = cute.Float32(2.0) * v_d2 * cz
                            v_grd0 += gro1 * vcz - gro2 * vcy
                            v_grd1 += gro2 * vcx - gro0 * vcz
                            v_grd2 += gro0 * vcy - gro1 * vcx
                            v_gro0 += vcy * grd2 - vcz * grd1
                            v_gro1 += vcz * grd0 - vcx * grd2
                            v_gro2 += vcx * grd1 - vcy * grd0

                        if cutlass.const_expr(use_hit_distance):
                            v_hd = fac * vr[cdim - 1]
                            if hd > cute.Float32(1e-12):
                                inv_hd = v_hd / hd
                                vhv0 = hv0 * inv_hd
                                vhv1 = hv1 * inv_hd
                                vhv2 = hv2 * inv_hd
                                gs0 += vhv0 * grd0 * t_hit
                                gs1 += vhv1 * grd1 * t_hit
                                gs2 += vhv2 * grd2 * t_hit
                                v_grd0 += vhv0 * s0 * t_hit
                                v_grd1 += vhv1 * s1 * t_hit
                                v_grd2 += vhv2 * s2 * t_hit
                                v_thit = vhv0 * s0 * grd0 + vhv1 * s1 * grd1 + vhv2 * s2 * grd2
                                v_grd0 -= v_thit * gro0
                                v_grd1 -= v_thit * gro1
                                v_grd2 -= v_thit * gro2
                                v_gro0 -= v_thit * grd0
                                v_gro1 -= v_thit * grd1
                                v_gro2 -= v_thit * grd2

                        dot_vg = v_grd0 * grd0 + v_grd1 * grd1 + v_grd2 * grd2
                        v_grdr0 = (v_grd0 - dot_vg * grd0) * grd_inv
                        v_grdr1 = (v_grd1 - dot_vg * grd1) * grd_inv
                        v_grdr2 = (v_grd2 - dot_vg * grd2) * grd_inv

                        if s0 > cute.Float32(1e-8):
                            gs0 -= (v_gro0 * gro0 + v_grdr0 * grd_r0) * is0
                        if s1 > cute.Float32(1e-8):
                            gs1 -= (v_gro1 * gro1 + v_grdr1 * grd_r1) * is1
                        if s2 > cute.Float32(1e-8):
                            gs2 -= (v_gro2 * gro2 + v_grdr2 * grd_r2) * is2

                        vrtd0 = v_gro0 * is0
                        vrtd1 = v_gro1 * is1
                        vrtd2 = v_gro2 * is2
                        vrtr0 = v_grdr0 * is0
                        vrtr1 = v_grdr1 * is1
                        vrtr2 = v_grdr2 * is2

                        gm0 = -(r00 * vrtd0 + r01 * vrtd1 + r02 * vrtd2)
                        gm1 = -(r10 * vrtd0 + r11 * vrtd1 + r12 * vrtd2)
                        gm2 = -(r20 * vrtd0 + r21 * vrtd1 + r22 * vrtd2)

                        vr00 = d0 * vrtd0 + rd0 * vrtr0
                        vr01 = d0 * vrtd1 + rd0 * vrtr1
                        vr02 = d0 * vrtd2 + rd0 * vrtr2
                        vr10 = d1 * vrtd0 + rd1 * vrtr0
                        vr11 = d1 * vrtd1 + rd1 * vrtr1
                        vr12 = d1 * vrtd2 + rd1 * vrtr2
                        vr20 = d2_v * vrtd0 + rd2 * vrtr0
                        vr21 = d2_v * vrtd1 + rd2 * vrtr1
                        vr22 = d2_v * vrtd2 + rd2 * vrtr2
                        if cutlass.const_expr(return_normals):
                            vr02 += sign_n * fac * vn0
                            vr12 += sign_n * fac * vn1
                            vr22 += sign_n * fac * vn2

                        vw = cute.Float32(2.0) * (
                            -z * vr01 + y * vr02 + z * vr10 - x * vr12 - y * vr20 + x * vr21
                        )
                        vx = cute.Float32(2.0) * (
                            y * vr01
                            + z * vr02
                            + y * vr10
                            - cute.Float32(2.0) * x * vr11
                            - w * vr12
                            + z * vr20
                            + w * vr21
                            - cute.Float32(2.0) * x * vr22
                        )
                        vy = cute.Float32(2.0) * (
                            -cute.Float32(2.0) * y * vr00
                            + x * vr01
                            + w * vr02
                            + x * vr10
                            + z * vr12
                            - w * vr20
                            + z * vr21
                            - cute.Float32(2.0) * y * vr22
                        )
                        vz = cute.Float32(2.0) * (
                            -cute.Float32(2.0) * z * vr00
                            - w * vr01
                            + x * vr02
                            + w * vr10
                            - cute.Float32(2.0) * z * vr11
                            + y * vr12
                            + x * vr20
                            + y * vr21
                        )
                        dot_vq = vw * w + vx * x + vy * y + vz * z
                        gq0 = (vw - dot_vq * w) * q_inv
                        gq1 = (vx - dot_vq * x) * q_inv
                        gq2 = (vy - dot_vq * y) * q_inv
                        gq3 = (vz - dot_vq * z) * q_inv

                    gm0 = _warp_sum(gm0)
                    gm1 = _warp_sum(gm1)
                    gm2 = _warp_sum(gm2)
                    gq0 = _warp_sum(gq0)
                    gq1 = _warp_sum(gq1)
                    gq2 = _warp_sum(gq2)
                    gq3 = _warp_sum(gq3)
                    gs0 = _warp_sum(gs0)
                    gs1 = _warp_sum(gs1)
                    gs2 = _warp_sum(gs2)
                    g_op = _warp_sum(g_op)
                    for c in cutlass.range_constexpr(cdim):
                        gc_local[c] = _warp_sum(gc_local[c])
                    if lane == 0:
                        if gm0 != 0.0:
                            cute.arch.atomic_add(g_means.iterator + bg_idx * 3, gm0)
                        if gm1 != 0.0:
                            cute.arch.atomic_add(g_means.iterator + bg_idx * 3 + 1, gm1)
                        if gm2 != 0.0:
                            cute.arch.atomic_add(g_means.iterator + bg_idx * 3 + 2, gm2)
                        if gq0 != 0.0:
                            cute.arch.atomic_add(g_quats.iterator + bg_idx * 4, gq0)
                        if gq1 != 0.0:
                            cute.arch.atomic_add(g_quats.iterator + bg_idx * 4 + 1, gq1)
                        if gq2 != 0.0:
                            cute.arch.atomic_add(g_quats.iterator + bg_idx * 4 + 2, gq2)
                        if gq3 != 0.0:
                            cute.arch.atomic_add(g_quats.iterator + bg_idx * 4 + 3, gq3)
                        if gs0 != 0.0:
                            cute.arch.atomic_add(g_scales.iterator + bg_idx * 3, gs0)
                        if gs1 != 0.0:
                            cute.arch.atomic_add(g_scales.iterator + bg_idx * 3 + 1, gs1)
                        if gs2 != 0.0:
                            cute.arch.atomic_add(g_scales.iterator + bg_idx * 3 + 2, gs2)
                        if g_op != 0.0:
                            cute.arch.atomic_add(g_opacities.iterator + flat_g, g_op)
                        for c in cutlass.range_constexpr(cdim):
                            if gc_local[c] != 0.0:
                                cute.arch.atomic_add(
                                    g_colors.iterator + flat_g * cdim + c, gc_local[c]
                                )
                k -= 1

        cute.arch.sync_threads()
        chunk_end = chunk_start


@cute.kernel
def _backward_eval3d_multipix_kernel(
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    ray_o: cute.Tensor,
    ray_d: cute.Tensor,
    ray_valid: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    v_rnor: cute.Tensor,
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    pinhole_inline: cutlass.Constexpr,
    n_warps: cutlass.Constexpr,
    pix_per_thr: cutlass.Constexpr,
):
    """Multi-pixel 16x16 Eval3D backward: full SMEM cache + precomputed R_s/gro + 4x fewer atomics."""
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid % 32
    warp = tid // 32
    chunk_sz: cutlass.Constexpr = 64

    smem = SmemAllocator()
    s_fgid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(chunk_sz))
    s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 3))
    s_r = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 9))
    s_rs = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 9))
    s_is = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 3))
    s_s = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 3))
    s_q = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 5))
    s_gro = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(chunk_sz * 3 if pinhole_inline else 1)
    )
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz))
    s_col = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * cdim))
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8))

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    b_idx = img_id // n_cameras
    tile_local = tile_global % num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local % tiles_x

    tile_enabled = True
    if cutlass.const_expr(has_mask):
        tile_enabled = masks[tile_global] != 0

    start = cutlass.Int32(offsets[tile_global])
    cam_o0 = cute.Float32(0.0)
    cam_o1 = cute.Float32(0.0)
    cam_o2 = cute.Float32(0.0)
    if cutlass.const_expr(pinhole_inline):
        cb = img_id * 16
        cam_o0 = ray_o[cb]
        cam_o1 = ray_o[cb + 1]
        cam_o2 = ray_o[cb + 2]

    bg_reg = cute.make_rmem_tensor(cdim, cutlass.Float32)
    bg_acc = cute.make_rmem_tensor(cdim, cutlass.Float32)
    for c in cutlass.range_constexpr(cdim):
        bg_acc[c] = cute.Float32(0.0)
        if cutlass.const_expr(has_bg):
            bg_reg[c] = backgrounds[img_id * cdim + c]

    ok_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Int32)
    last_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Int32)
    Tf_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    T_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    va_bg_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    rd0_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    rd1_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    rd2_a = cute.make_rmem_tensor(pix_per_thr, cutlass.Float32)
    ro_sz: cutlass.Constexpr = 1 if pinhole_inline else pix_per_thr
    ro0_a = cute.make_rmem_tensor(ro_sz, cutlass.Float32)
    ro1_a = cute.make_rmem_tensor(ro_sz, cutlass.Float32)
    ro2_a = cute.make_rmem_tensor(ro_sz, cutlass.Float32)
    rn_sz: cutlass.Constexpr = pix_per_thr if return_normals else 1
    vn0_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    vn1_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    vn2_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    bn0_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    bn1_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    bn2_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    vr = cute.make_rmem_tensor((pix_per_thr, cdim), cutlass.Float32)
    buf = cute.make_rmem_tensor((pix_per_thr, cdim), cutlass.Float32)

    my_max = cutlass.Int32(-1)
    for p in cutlass.range_constexpr(pix_per_thr):
        if cutlass.const_expr(pix_per_thr == 2):
            px = tx * 16 + (warp & 1) * 8 + (lane & 7)
            py = ty * 16 + (warp >> 1) * 8 + (lane >> 3) * 2 + p
        else:
            px = tx * 16 + (lane & 7) * 2 + (p & 1)
            py = ty * 16 + warp * 8 + (lane >> 3) * 2 + (p >> 1)
        in_img = px < width and py < height
        ok_a[p] = cutlass.Int32(0)
        last_a[p] = cutlass.Int32(-1)
        Tf_a[p] = cute.Float32(1.0)
        T_a[p] = cute.Float32(1.0)
        va_bg_a[p] = cute.Float32(0.0)
        rd0_a[p] = cute.Float32(0.0)
        rd1_a[p] = cute.Float32(0.0)
        rd2_a[p] = cute.Float32(1.0)
        for c in cutlass.range_constexpr(cdim):
            vr[p, c] = cute.Float32(0.0)
            buf[p, c] = cute.Float32(0.0)
        if cutlass.const_expr(return_normals):
            vn0_a[p] = cute.Float32(0.0)
            vn1_a[p] = cute.Float32(0.0)
            vn2_a[p] = cute.Float32(0.0)
            bn0_a[p] = cute.Float32(0.0)
            bn1_a[p] = cute.Float32(0.0)
            bn2_a[p] = cute.Float32(0.0)
        if in_img:
            pix_idx = (img_id * height + py) * width + px
            tf = final_t[pix_idx]
            Tf_a[p] = tf
            T_a[p] = tf
            bg_dot = cute.Float32(0.0)
            for c in cutlass.range_constexpr(cdim):
                g_c = v_rgb[pix_idx * cdim + c]
                vr[p, c] = g_c
                if cutlass.const_expr(has_bg):
                    bg_dot = bg_dot + bg_reg[c] * g_c
                    bg_acc[c] = bg_acc[c] + tf * g_c
            va_bg_a[p] = v_alpha[pix_idx] - bg_dot
            ray_ok_b = True if cutlass.const_expr(pinhole_inline) else (ray_valid[pix_idx] != 0)
            if tile_enabled and ray_ok_b:
                ok_a[p] = cutlass.Int32(1)
                ll = last_local_buf[pix_idx]
                last_a[p] = ll
                my_max = cute.max(my_max, ll)
                if cutlass.const_expr(pinhole_inline):
                    cb = img_id * 16
                    dc0 = (cute.Float32(px) + cute.Float32(0.5) - ray_o[cb + 14]) * ray_o[cb + 12]
                    dc1 = (cute.Float32(py) + cute.Float32(0.5) - ray_o[cb + 15]) * ray_o[cb + 13]
                    inv_d = cute.rsqrt(dc0 * dc0 + dc1 * dc1 + cute.Float32(1.0))
                    dc0 = dc0 * inv_d
                    dc1 = dc1 * inv_d
                    dc2 = inv_d
                    rd0_a[p] = ray_o[cb + 3] * dc0 + ray_o[cb + 4] * dc1 + ray_o[cb + 5] * dc2
                    rd1_a[p] = ray_o[cb + 6] * dc0 + ray_o[cb + 7] * dc1 + ray_o[cb + 8] * dc2
                    rd2_a[p] = ray_o[cb + 9] * dc0 + ray_o[cb + 10] * dc1 + ray_o[cb + 11] * dc2
                else:
                    ro0_a[p] = ray_o[pix_idx * 3]
                    ro1_a[p] = ray_o[pix_idx * 3 + 1]
                    ro2_a[p] = ray_o[pix_idx * 3 + 2]
                    rd0_a[p] = ray_d[pix_idx * 3]
                    rd1_a[p] = ray_d[pix_idx * 3 + 1]
                    rd2_a[p] = ray_d[pix_idx * 3 + 2]
                if cutlass.const_expr(return_normals):
                    vn0_a[p] = v_rnor[pix_idx * 3]
                    vn1_a[p] = v_rnor[pix_idx * 3 + 1]
                    vn2_a[p] = v_rnor[pix_idx * 3 + 2]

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

    chunk_end = block_max + 1
    while chunk_end > 0:
        chunk_start = cute.max(cutlass.Int32(0), chunk_end - chunk_sz)
        chunk_len = chunk_end - chunk_start
        if tid < chunk_len:
            flat_g = flatten_ids[start + chunk_start + tid]
            s_fgid[tid] = flat_g
            if flat_g >= 0:
                bg_idx = b_idx * n_gauss_per_batch + (flat_g % n_gauss_per_batch)
                qw = quats[bg_idx * 4]
                qx = quats[bg_idx * 4 + 1]
                qy = quats[bg_idx * 4 + 2]
                qz = quats[bg_idx * 4 + 3]
                qn_inv = cute.rsqrt(
                    cute.max(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
                )
                w = qw * qn_inv
                x = qx * qn_inv
                y = qy * qn_inv
                z = qz * qn_inv
                s_q[tid * 5] = w
                s_q[tid * 5 + 1] = x
                s_q[tid * 5 + 2] = y
                s_q[tid * 5 + 3] = z
                s_q[tid * 5 + 4] = qn_inv
                r00 = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                r01 = cute.Float32(2.0) * (x * y - w * z)
                r02 = cute.Float32(2.0) * (x * z + w * y)
                r10 = cute.Float32(2.0) * (x * y + w * z)
                r11 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                r12 = cute.Float32(2.0) * (y * z - w * x)
                r20 = cute.Float32(2.0) * (x * z - w * y)
                r21 = cute.Float32(2.0) * (y * z + w * x)
                r22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)
                rb = tid * 9
                s_r[rb] = r00
                s_r[rb + 1] = r01
                s_r[rb + 2] = r02
                s_r[rb + 3] = r10
                s_r[rb + 4] = r11
                s_r[rb + 5] = r12
                s_r[rb + 6] = r20
                s_r[rb + 7] = r21
                s_r[rb + 8] = r22
                s0 = scales[bg_idx * 3]
                s1 = scales[bg_idx * 3 + 1]
                s2 = scales[bg_idx * 3 + 2]
                s_s[tid * 3] = s0
                s_s[tid * 3 + 1] = s1
                s_s[tid * 3 + 2] = s2
                is0 = cute.arch.rcp_approx(cute.max(s0, cute.Float32(1e-8)))
                is1 = cute.arch.rcp_approx(cute.max(s1, cute.Float32(1e-8)))
                is2 = cute.arch.rcp_approx(cute.max(s2, cute.Float32(1e-8)))
                s_is[tid * 3] = is0
                s_is[tid * 3 + 1] = is1
                s_is[tid * 3 + 2] = is2
                rs00 = r00 * is0
                rs01 = r10 * is0
                rs02 = r20 * is0
                rs10 = r01 * is1
                rs11 = r11 * is1
                rs12 = r21 * is1
                rs20 = r02 * is2
                rs21 = r12 * is2
                rs22 = r22 * is2
                s_rs[rb] = rs00
                s_rs[rb + 1] = rs01
                s_rs[rb + 2] = rs02
                s_rs[rb + 3] = rs10
                s_rs[rb + 4] = rs11
                s_rs[rb + 5] = rs12
                s_rs[rb + 6] = rs20
                s_rs[rb + 7] = rs21
                s_rs[rb + 8] = rs22
                m0 = means[bg_idx * 3]
                m1 = means[bg_idx * 3 + 1]
                m2 = means[bg_idx * 3 + 2]
                s_m[tid * 3] = m0
                s_m[tid * 3 + 1] = m1
                s_m[tid * 3 + 2] = m2
                if cutlass.const_expr(pinhole_inline):
                    dm0 = cam_o0 - m0
                    dm1 = cam_o1 - m1
                    dm2 = cam_o2 - m2
                    s_gro[tid * 3] = rs00 * dm0 + rs01 * dm1 + rs02 * dm2
                    s_gro[tid * 3 + 1] = rs10 * dm0 + rs11 * dm1 + rs12 * dm2
                    s_gro[tid * 3 + 2] = rs20 * dm0 + rs21 * dm1 + rs22 * dm2
                s_op[tid] = opacities[flat_g]
                gc_b = flat_g * cdim
                sc_b = tid * cdim
                for c in cutlass.range_constexpr(cdim):
                    s_col[sc_b + c] = colors[gc_b + c]
        cute.arch.sync_threads()

        if chunk_start <= warp_max:
            k = cute.min(chunk_len - 1, warp_max - chunk_start)
            while k >= 0:
                step = chunk_start + k
                flat_g = s_fgid[k]
                if flat_g >= 0:
                    rb = k * 9
                    rs00 = s_rs[rb]
                    rs01 = s_rs[rb + 1]
                    rs02 = s_rs[rb + 2]
                    rs10 = s_rs[rb + 3]
                    rs11 = s_rs[rb + 4]
                    rs12 = s_rs[rb + 5]
                    rs20 = s_rs[rb + 6]
                    rs21 = s_rs[rb + 7]
                    rs22 = s_rs[rb + 8]
                    op = s_op[k]
                    m0 = s_m[k * 3]
                    m1 = s_m[k * 3 + 1]
                    m2 = s_m[k * 3 + 2]
                    gro_c0 = (
                        s_gro[k * 3] if cutlass.const_expr(pinhole_inline) else cute.Float32(0.0)
                    )
                    gro_c1 = (
                        s_gro[k * 3 + 1]
                        if cutlass.const_expr(pinhole_inline)
                        else cute.Float32(0.0)
                    )
                    gro_c2 = (
                        s_gro[k * 3 + 2]
                        if cutlass.const_expr(pinhole_inline)
                        else cute.Float32(0.0)
                    )
                    sc_b = k * cdim
                    for c in cutlass.range_constexpr(cdim):
                        col_reg[c] = s_col[sc_b + c]
                        gc_local[c] = cute.Float32(0.0)
                    gm0 = cute.Float32(0.0)
                    gm1 = cute.Float32(0.0)
                    gm2 = cute.Float32(0.0)
                    gq0 = cute.Float32(0.0)
                    gq1 = cute.Float32(0.0)
                    gq2 = cute.Float32(0.0)
                    gq3 = cute.Float32(0.0)
                    gs0 = cute.Float32(0.0)
                    gs1 = cute.Float32(0.0)
                    gs2 = cute.Float32(0.0)
                    g_op = cute.Float32(0.0)
                    any_p = False

                    for p in cutlass.range_constexpr(pix_per_thr):
                        if ok_a[p] != 0 and step <= last_a[p]:
                            rd0 = rd0_a[p]
                            rd1 = rd1_a[p]
                            rd2 = rd2_a[p]
                            if cutlass.const_expr(pinhole_inline):
                                d0 = cam_o0 - m0
                                d1 = cam_o1 - m1
                                d2_v = cam_o2 - m2
                                gro0 = gro_c0
                                gro1 = gro_c1
                                gro2 = gro_c2
                            else:
                                d0 = ro0_a[p] - m0
                                d1 = ro1_a[p] - m1
                                d2_v = ro2_a[p] - m2
                                gro0 = rs00 * d0 + rs01 * d1 + rs02 * d2_v
                                gro1 = rs10 * d0 + rs11 * d1 + rs12 * d2_v
                                gro2 = rs20 * d0 + rs21 * d1 + rs22 * d2_v
                            grd_r0 = rs00 * rd0 + rs01 * rd1 + rs02 * rd2
                            grd_r1 = rs10 * rd0 + rs11 * rd1 + rs12 * rd2
                            grd_r2 = rs20 * rd0 + rs21 * rd1 + rs22 * rd2
                            grd_inv = cute.rsqrt(
                                cute.max(
                                    grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2,
                                    cute.Float32(1e-16),
                                )
                            )
                            grd0 = grd_r0 * grd_inv
                            grd1 = grd_r1 * grd_inv
                            grd2 = grd_r2 * grd_inv
                            t_hit = -(grd0 * gro0 + grd1 * gro1 + grd2 * gro2)
                            if t_hit >= cute.Float32(0.0):
                                cx = grd1 * gro2 - grd2 * gro1
                                cy = grd2 * gro0 - grd0 * gro2
                                cz = grd0 * gro1 - grd1 * gro0
                                dist2 = cx * cx + cy * cy + cz * cz
                                vis = cute.exp2(cute.Float32(_NEG_HALF_LOG2E) * dist2)
                                raw_a = op * vis
                                alpha = cute.min(cute.Float32(MAX_ALPHA), raw_a)
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    any_p = True
                                    r00 = s_r[rb]
                                    r01 = s_r[rb + 1]
                                    r02 = s_r[rb + 2]
                                    r10 = s_r[rb + 3]
                                    r11 = s_r[rb + 4]
                                    r12 = s_r[rb + 5]
                                    r20 = s_r[rb + 6]
                                    r21 = s_r[rb + 7]
                                    r22 = s_r[rb + 8]
                                    is0 = s_is[k * 3]
                                    is1 = s_is[k * 3 + 1]
                                    is2 = s_is[k * 3 + 2]
                                    s0 = s_s[k * 3]
                                    s1 = s_s[k * 3 + 1]
                                    s2 = s_s[k * 3 + 2]
                                    w = s_q[k * 5]
                                    x = s_q[k * 5 + 1]
                                    y = s_q[k * 5 + 2]
                                    z = s_q[k * 5 + 3]
                                    q_inv = s_q[k * 5 + 4]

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
                                    hd = cute.Float32(0.0)
                                    hv0 = cute.Float32(0.0)
                                    hv1 = cute.Float32(0.0)
                                    hv2 = cute.Float32(0.0)
                                    for c in cutlass.range_constexpr(cdim):
                                        vc = vr[p, c]
                                        if cutlass.const_expr(use_hit_distance and c == cdim - 1):
                                            hv0 = s0 * grd0 * t_hit
                                            hv1 = s1 * grd1 * t_hit
                                            hv2 = s2 * grd2 * t_hit
                                            hd = cute.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                                            va_term = va_term + (hd * T_b - buf[p, c] * ra) * vc
                                            buf[p, c] = buf[p, c] + hd * fac
                                        else:
                                            cc = col_reg[c]
                                            gc_local[c] = gc_local[c] + fac * vc
                                            va_term = va_term + (cc * T_b - buf[p, c] * ra) * vc
                                            buf[p, c] = buf[p, c] + cc * fac

                                    sign_n = cute.Float32(1.0)
                                    if cutlass.const_expr(return_normals):
                                        n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                                        if n_dot > cute.Float32(0.0):
                                            sign_n = cute.Float32(-1.0)
                                        nv0 = sign_n * r02
                                        nv1 = sign_n * r12
                                        nv2 = sign_n * r22
                                        va_term = va_term + (
                                            (nv0 * T_b - bn0_a[p] * ra) * vn0_a[p]
                                            + (nv1 * T_b - bn1_a[p] * ra) * vn1_a[p]
                                            + (nv2 * T_b - bn2_a[p] * ra) * vn2_a[p]
                                        )
                                        bn0_a[p] = bn0_a[p] + nv0 * fac
                                        bn1_a[p] = bn1_a[p] + nv1 * fac
                                        bn2_a[p] = bn2_a[p] + nv2 * fac

                                    v_grd0 = cute.Float32(0.0)
                                    v_grd1 = cute.Float32(0.0)
                                    v_grd2 = cute.Float32(0.0)
                                    v_gro0 = cute.Float32(0.0)
                                    v_gro1 = cute.Float32(0.0)
                                    v_gro2 = cute.Float32(0.0)
                                    if raw_a <= cute.Float32(MAX_ALPHA):
                                        g_op = g_op + vis * va_term
                                        v_d2 = cute.Float32(-0.5) * raw_a * va_term
                                        vcx = cute.Float32(2.0) * v_d2 * cx
                                        vcy = cute.Float32(2.0) * v_d2 * cy
                                        vcz = cute.Float32(2.0) * v_d2 * cz
                                        v_grd0 = gro1 * vcz - gro2 * vcy
                                        v_grd1 = gro2 * vcx - gro0 * vcz
                                        v_grd2 = gro0 * vcy - gro1 * vcx
                                        v_gro0 = vcy * grd2 - vcz * grd1
                                        v_gro1 = vcz * grd0 - vcx * grd2
                                        v_gro2 = vcx * grd1 - vcy * grd0

                                    if cutlass.const_expr(use_hit_distance):
                                        v_hd = fac * vr[p, cdim - 1]
                                        if hd > cute.Float32(1e-12):
                                            inv_hd = v_hd * cute.arch.rcp_approx(hd)
                                            vhv0 = hv0 * inv_hd
                                            vhv1 = hv1 * inv_hd
                                            vhv2 = hv2 * inv_hd
                                            gs0 = gs0 + vhv0 * grd0 * t_hit
                                            gs1 = gs1 + vhv1 * grd1 * t_hit
                                            gs2 = gs2 + vhv2 * grd2 * t_hit
                                            v_grd0 = v_grd0 + vhv0 * s0 * t_hit
                                            v_grd1 = v_grd1 + vhv1 * s1 * t_hit
                                            v_grd2 = v_grd2 + vhv2 * s2 * t_hit
                                            v_thit = (
                                                vhv0 * s0 * grd0
                                                + vhv1 * s1 * grd1
                                                + vhv2 * s2 * grd2
                                            )
                                            v_grd0 = v_grd0 - v_thit * gro0
                                            v_grd1 = v_grd1 - v_thit * gro1
                                            v_grd2 = v_grd2 - v_thit * gro2
                                            v_gro0 = v_gro0 - v_thit * grd0
                                            v_gro1 = v_gro1 - v_thit * grd1
                                            v_gro2 = v_gro2 - v_thit * grd2

                                    dot_vg = v_grd0 * grd0 + v_grd1 * grd1 + v_grd2 * grd2
                                    v_grdr0 = (v_grd0 - dot_vg * grd0) * grd_inv
                                    v_grdr1 = (v_grd1 - dot_vg * grd1) * grd_inv
                                    v_grdr2 = (v_grd2 - dot_vg * grd2) * grd_inv

                                    if s0 > cute.Float32(1e-8):
                                        gs0 = gs0 - (v_gro0 * gro0 + v_grdr0 * grd_r0) * is0
                                    if s1 > cute.Float32(1e-8):
                                        gs1 = gs1 - (v_gro1 * gro1 + v_grdr1 * grd_r1) * is1
                                    if s2 > cute.Float32(1e-8):
                                        gs2 = gs2 - (v_gro2 * gro2 + v_grdr2 * grd_r2) * is2

                                    vrtd0 = v_gro0 * is0
                                    vrtd1 = v_gro1 * is1
                                    vrtd2 = v_gro2 * is2
                                    vrtr0 = v_grdr0 * is0
                                    vrtr1 = v_grdr1 * is1
                                    vrtr2 = v_grdr2 * is2

                                    gm0 = gm0 - (r00 * vrtd0 + r01 * vrtd1 + r02 * vrtd2)
                                    gm1 = gm1 - (r10 * vrtd0 + r11 * vrtd1 + r12 * vrtd2)
                                    gm2 = gm2 - (r20 * vrtd0 + r21 * vrtd1 + r22 * vrtd2)

                                    vr00 = d0 * vrtd0 + rd0 * vrtr0
                                    vr01 = d0 * vrtd1 + rd0 * vrtr1
                                    vr02 = d0 * vrtd2 + rd0 * vrtr2
                                    vr10 = d1 * vrtd0 + rd1 * vrtr0
                                    vr11 = d1 * vrtd1 + rd1 * vrtr1
                                    vr12 = d1 * vrtd2 + rd1 * vrtr2
                                    vr20 = d2_v * vrtd0 + rd2 * vrtr0
                                    vr21 = d2_v * vrtd1 + rd2 * vrtr1
                                    vr22 = d2_v * vrtd2 + rd2 * vrtr2
                                    if cutlass.const_expr(return_normals):
                                        vr02 = vr02 + sign_n * fac * vn0_a[p]
                                        vr12 = vr12 + sign_n * fac * vn1_a[p]
                                        vr22 = vr22 + sign_n * fac * vn2_a[p]

                                    vw = cute.Float32(2.0) * (
                                        -z * vr01
                                        + y * vr02
                                        + z * vr10
                                        - x * vr12
                                        - y * vr20
                                        + x * vr21
                                    )
                                    vx = cute.Float32(2.0) * (
                                        y * vr01
                                        + z * vr02
                                        + y * vr10
                                        - cute.Float32(2.0) * x * vr11
                                        - w * vr12
                                        + z * vr20
                                        + w * vr21
                                        - cute.Float32(2.0) * x * vr22
                                    )
                                    vy = cute.Float32(2.0) * (
                                        -cute.Float32(2.0) * y * vr00
                                        + x * vr01
                                        + w * vr02
                                        + x * vr10
                                        + z * vr12
                                        - w * vr20
                                        + z * vr21
                                        - cute.Float32(2.0) * y * vr22
                                    )
                                    vz = cute.Float32(2.0) * (
                                        -cute.Float32(2.0) * z * vr00
                                        - w * vr01
                                        + x * vr02
                                        + w * vr10
                                        - cute.Float32(2.0) * z * vr11
                                        + y * vr12
                                        + x * vr20
                                        + y * vr21
                                    )
                                    dot_vq = vw * w + vx * x + vy * y + vz * z
                                    gq0 = gq0 + (vw - dot_vq * w) * q_inv
                                    gq1 = gq1 + (vx - dot_vq * x) * q_inv
                                    gq2 = gq2 + (vy - dot_vq * y) * q_inv
                                    gq3 = gq3 + (vz - dot_vq * z) * q_inv

                    if cute.arch.vote_any_sync(any_p):
                        bg_idx = b_idx * n_gauss_per_batch + (flat_g % n_gauss_per_batch)
                        gm0 = _warp_sum(gm0)
                        gm1 = _warp_sum(gm1)
                        gm2 = _warp_sum(gm2)
                        gq0 = _warp_sum(gq0)
                        gq1 = _warp_sum(gq1)
                        gq2 = _warp_sum(gq2)
                        gq3 = _warp_sum(gq3)
                        gs0 = _warp_sum(gs0)
                        gs1 = _warp_sum(gs1)
                        gs2 = _warp_sum(gs2)
                        g_op = _warp_sum(g_op)
                        for c in cutlass.range_constexpr(cdim):
                            gc_local[c] = _warp_sum(gc_local[c])
                        if lane == 0:
                            if gm0 != 0.0:
                                cute.arch.atomic_add(g_means.iterator + bg_idx * 3, gm0)
                            if gm1 != 0.0:
                                cute.arch.atomic_add(g_means.iterator + bg_idx * 3 + 1, gm1)
                            if gm2 != 0.0:
                                cute.arch.atomic_add(g_means.iterator + bg_idx * 3 + 2, gm2)
                            if gq0 != 0.0:
                                cute.arch.atomic_add(g_quats.iterator + bg_idx * 4, gq0)
                            if gq1 != 0.0:
                                cute.arch.atomic_add(g_quats.iterator + bg_idx * 4 + 1, gq1)
                            if gq2 != 0.0:
                                cute.arch.atomic_add(g_quats.iterator + bg_idx * 4 + 2, gq2)
                            if gq3 != 0.0:
                                cute.arch.atomic_add(g_quats.iterator + bg_idx * 4 + 3, gq3)
                            if gs0 != 0.0:
                                cute.arch.atomic_add(g_scales.iterator + bg_idx * 3, gs0)
                            if gs1 != 0.0:
                                cute.arch.atomic_add(g_scales.iterator + bg_idx * 3 + 1, gs1)
                            if gs2 != 0.0:
                                cute.arch.atomic_add(g_scales.iterator + bg_idx * 3 + 2, gs2)
                            if g_op != 0.0:
                                cute.arch.atomic_add(g_opacities.iterator + flat_g, g_op)
                            for c in cutlass.range_constexpr(cdim):
                                if gc_local[c] != 0.0:
                                    cute.arch.atomic_add(
                                        g_colors.iterator + flat_g * cdim + c, gc_local[c]
                                    )
                k -= 1

        cute.arch.sync_threads()
        chunk_end = chunk_start


@cute.jit
def launch_forward_eval3d(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    ray_o: cute.Tensor,
    ray_d: cute.Tensor,
    ray_valid: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    pair_count: cute.Tensor,
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_normals: cute.Tensor,
    out_final_t: cute.Tensor,
    out_last_local: cute.Tensor,
    out_counts: cute.Tensor,
    *,
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    pinhole_inline: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
):
    block_sz: cutlass.Constexpr = max(32, min(256, tile_size * tile_size))
    _forward_eval3d_kernel(
        means,
        quats,
        scales,
        colors,
        opacities,
        ray_o,
        ray_d,
        ray_valid,
        offsets,
        flatten_ids,
        backgrounds,
        masks,
        pair_count,
        out_rgb,
        out_alpha,
        out_normals,
        out_final_t,
        out_last_local,
        out_counts,
        n_images,
        n_cameras,
        n_gauss_per_batch,
        width,
        height,
        tile_size,
        tiles_x,
        tiles_y,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        pinhole_inline,
        has_pair_count,
        save_bwd_state,
        block_sz,
    ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream)


@cute.kernel
def _zero_eval3d_grads_kernel(
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    bn_count: int,
    in_count: int,
    bg_count: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 256 + tid
    z = cute.Float32(0.0)
    if idx < bn_count:
        g_means[idx * 3] = z
        g_means[idx * 3 + 1] = z
        g_means[idx * 3 + 2] = z
        g_quats[idx * 4] = z
        g_quats[idx * 4 + 1] = z
        g_quats[idx * 4 + 2] = z
        g_quats[idx * 4 + 3] = z
        g_scales[idx * 3] = z
        g_scales[idx * 3 + 1] = z
        g_scales[idx * 3 + 2] = z
    if idx < in_count:
        g_opacities[idx] = z
        base = idx * cdim
        for c in cutlass.range_constexpr(cdim):
            g_colors[base + c] = z
    if cutlass.const_expr(has_bg):
        if idx < bg_count:
            g_bg[idx] = z
    else:
        if idx == 0:
            g_bg[0] = z


@cute.jit
def launch_backward_eval3d(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    ray_o: cute.Tensor,
    ray_d: cute.Tensor,
    ray_valid: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    v_rnor: cute.Tensor,
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    *,
    bn_count: int,
    in_count: int,
    n_images: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    pinhole_inline: cutlass.Constexpr,
):
    bg_z = n_images * cdim if cutlass.const_expr(has_bg) else 1
    z_grid = (bn_count + in_count + bg_z + 255) // 256
    _zero_eval3d_grads_kernel(
        g_means,
        g_quats,
        g_scales,
        g_colors,
        g_opacities,
        g_bg,
        bn_count,
        in_count,
        bg_z,
        cdim,
        has_bg,
    ).launch(grid=[z_grid, 1, 1], block=[256, 1, 1], stream=stream)

    if n_isects > 0:
        if cutlass.const_expr(tile_size == 16 and cdim <= 4):
            n_w: cutlass.Constexpr = 4
            ppt: cutlass.Constexpr = 2
            _backward_eval3d_multipix_kernel(
                means,
                quats,
                scales,
                colors,
                opacities,
                ray_o,
                ray_d,
                ray_valid,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                final_t,
                last_local_buf,
                v_rgb,
                v_alpha,
                v_rnor,
                g_means,
                g_quats,
                g_scales,
                g_colors,
                g_opacities,
                g_bg,
                n_images,
                n_cameras,
                n_gauss_per_batch,
                width,
                height,
                tiles_x,
                tiles_y,
                n_isects,
                cdim,
                has_bg,
                has_mask,
                use_hit_distance,
                return_normals,
                pinhole_inline,
                n_w,
                ppt,
            ).launch(
                grid=[n_images * tiles_x * tiles_y, 1, 1], block=[n_w * 32, 1, 1], stream=stream
            )
        else:
            block_sz: cutlass.Constexpr = max(32, tile_size * tile_size)
            _backward_eval3d_kernel(
                means,
                quats,
                scales,
                colors,
                opacities,
                ray_o,
                ray_d,
                ray_valid,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                final_t,
                last_local_buf,
                v_rgb,
                v_alpha,
                v_rnor,
                g_means,
                g_quats,
                g_scales,
                g_colors,
                g_opacities,
                g_bg,
                n_images,
                n_cameras,
                n_gauss_per_batch,
                width,
                height,
                tile_size,
                tiles_x,
                tiles_y,
                n_isects,
                cdim,
                has_bg,
                has_mask,
                use_hit_distance,
                return_normals,
                pinhole_inline,
                block_sz,
            ).launch(
                grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream
            )


@functools.lru_cache(maxsize=256)
def _get_eval3d_fwd_call(
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
):
    from cutlass.jax import cutlass_call

    pixels = n_imgs * height * width
    return cutlass_call(
        launch_forward_eval3d,
        compile_key=launch_forward_eval3d,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels if save_bwd_state else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
        ),
        use_static_tensors=True,
        n_images=n_imgs,
        n_cameras=C,
        n_gauss_per_batch=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tw,
        tiles_y=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
        has_pair_count=has_pair_count,
        save_bwd_state=save_bwd_state,
    )


@functools.lru_cache(maxsize=256)
def _get_eval3d_bwd_call(
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
):
    from cutlass.jax import cutlass_call

    bn_alloc = max(B * N, 1)
    in_alloc = max(n_imgs * N, 1)
    return cutlass_call(
        launch_backward_eval3d,
        compile_key=launch_backward_eval3d,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((bn_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 4,), jnp.float32),
            jax.ShapeDtypeStruct((bn_alloc * 3,), jnp.float32),
            jax.ShapeDtypeStruct((in_alloc * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((in_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((n_imgs * cdim if has_bg else 1,), jnp.float32),
        ),
        use_static_tensors=True,
        bn_count=bn_alloc,
        in_count=in_alloc,
        n_images=n_imgs,
        n_cameras=C,
        n_gauss_per_batch=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tiles_x=tw,
        tiles_y=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29),
)
def _eval3d_cute_op(
    m_bn,
    q_bn,
    s_bn,
    col_in,
    opa_in,
    bg,
    ro_a,
    rd_a,
    rv_a,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    has_pair_count: bool,
):
    del B
    fwd = _get_eval3d_fwd_call(
        n_imgs,
        C,
        N,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        pinhole_inline,
        has_pair_count,
        False,
    )
    rgb, alpha, rnor, _, last_local, cnt = fwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    )


def _eval3d_cute_fwd(
    m_bn,
    q_bn,
    s_bn,
    col_in,
    opa_in,
    bg,
    ro_a,
    rd_a,
    rv_a,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    pinhole_inline,
    has_pair_count,
):
    del B
    fwd = _get_eval3d_fwd_call(
        n_imgs,
        C,
        N,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        pinhole_inline,
        has_pair_count,
        True,
    )
    rgb, alpha, rnor, final_t, last_local, cnt = fwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    ), (
        m_bn,
        q_bn,
        s_bn,
        col_in,
        opa_in,
        bg,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
    )


def _eval3d_cute_bwd(
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    pinhole_inline,
    has_pair_count,
    res,
    cotangents,
):
    del has_pair_count
    (
        m_bn,
        q_bn,
        s_bn,
        col_in,
        opa_in,
        bg,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
    ) = res
    v_rgb, v_alpha, v_rnor, _, _ = cotangents
    bwd = _get_eval3d_bwd_call(
        B,
        n_imgs,
        C,
        N,
        width,
        height,
        tile_size,
        tw,
        th,
        n_isects,
        cdim,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        pinhole_inline,
    )
    gm, gq, gs, gcol, gop, gbg = bwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb.astype(jnp.float32).reshape(-1),
        v_alpha.astype(jnp.float32).reshape(-1),
        v_rnor.astype(jnp.float32).reshape(-1),
    )
    return (
        gm[: B * N * 3].reshape(B, N, 3),
        gq[: B * N * 4].reshape(B, N, 4),
        gs[: B * N * 3].reshape(B, N, 3),
        gcol[: n_imgs * N * cdim].reshape(n_imgs * N, cdim),
        gop[: n_imgs * N],
        gbg if has_bg else jnp.zeros_like(bg),
        jnp.zeros_like(ro_a),
        jnp.zeros_like(rd_a),
        None,
        None,
        None,
        None,
        None,
    )


_eval3d_cute_op.defvjp(_eval3d_cute_fwd, _eval3d_cute_bwd)


def rasterize_eval3d_cute(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    ray_o: Array | None,
    ray_d: Array | None,
    ray_valid: Array | None,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    return_sample_counts: bool = False,
    return_last_ids: bool = True,
    pinhole_cam: Array | None = None,
    *,
    pair_count: Array | None = None,
) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
    """CuTe GPU Eval3D rasterizer with SMEM precompute, warp-vote skip, and exact custom_vjp."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(isect_offsets.shape[-3])
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = B * C
    D = int(colors.shape[-1])
    n_isects = int(flatten_ids.shape[0])

    means_bn = means.astype(jnp.float32).reshape(B, N, 3)
    quats_bn = quats.astype(jnp.float32).reshape(B, N, 4)
    scales_bn = scales.astype(jnp.float32).reshape(B, N, 3)
    colors_in = colors.astype(jnp.float32).reshape(n_imgs * N, D)
    opas_in = opacities.astype(jnp.float32).reshape(n_imgs * N)
    pinhole_inline = pinhole_cam is not None
    if pinhole_inline:
        ro_1d = jax.lax.stop_gradient(pinhole_cam.astype(jnp.float32).reshape(-1))
        rd_1d = jnp.zeros((1,), dtype=jnp.float32)
        rv_1d = jnp.zeros((1,), dtype=jnp.int8)
    else:
        assert ray_o is not None and ray_d is not None and ray_valid is not None
        ro_1d = jax.lax.stop_gradient(
            jnp.broadcast_to(ray_o, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
        rd_1d = jax.lax.stop_gradient(
            jnp.broadcast_to(ray_d, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
        rv_1d = jax.lax.stop_gradient(
            jnp.broadcast_to(ray_valid, (n_imgs, image_height, image_width))
            .astype(jnp.int8)
            .reshape(-1)
        )
    offsets_1d = isect_offsets.astype(jnp.int32).reshape(-1)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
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

    rgb, alpha, rnor, last_local, cnt = _eval3d_cute_op(
        means_bn,
        quats_bn,
        scales_bn,
        colors_in,
        opas_in,
        bg_arg,
        ro_1d,
        rd_1d,
        rv_1d,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        B,
        n_imgs,
        C,
        N,
        image_width,
        image_height,
        tile_size,
        TW,
        TH,
        n_isects,
        D,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        pinhole_inline,
        has_pc,
    )
    out_shape = (*batch_shape, C, image_height, image_width)
    return (
        rgb.reshape(*out_shape, D),
        alpha.reshape(*out_shape, 1),
        last_local.reshape(*out_shape) if return_last_ids else None,
        cnt.reshape(*out_shape) if return_sample_counts else None,
        rnor.reshape(*out_shape, 3) if return_normals else None,
    )


__all__ = ["rasterize_eval3d_cute"]
