# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL Eval3D backward rasterization kernels."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, MIN_ONE_MINUS_ALPHA
from ._common import _NEG_HALF_LOG2E, _red_add_gpu, _warp_sum, _zero_vec4
from ._rasterize_eval3d_bwd_fused import (
    _backward_eval3d_fused_kernel,
    _flush_pinhole_cam_grad_warp,
)
from ._rasterize_eval3d_fwd import _BWD_SPLIT_STRIDE_EVAL3D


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
    g_ro: cute.Tensor,
    g_rd: cute.Tensor,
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
    compute_ray_grad: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid // 32
    n_warps = block_sz // 32

    # Precompute R(q), inv_s, scales, quats, means, opacities (+ colors) in SMEM per chunk
    chunk_sz: cutlass.Constexpr = 64 if block_sz >= 64 else block_sz
    cache_col: cutlass.Constexpr = cdim <= 16
    smem = SmemAllocator()
    s_fgid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(chunk_sz))
    s_m = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 3))
    s_gro = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(chunk_sz * 3 if pinhole_inline else 1)
    )
    s_r = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 9))
    s_is = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 3))
    s_s = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 3))
    s_q = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz * 5))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(chunk_sz))
    s_col = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(chunk_sz * cdim if cache_col else 1)
    )
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(max(n_warps, 1)))

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    b_idx = img_id // n_cameras
    tile_local = tile_global - img_id * num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local - ty * tiles_x

    tile_enabled = True
    if cutlass.const_expr(has_mask):
        tile_enabled = masks[tile_global] != 0

    pixels_per_tile = tile_size * tile_size
    in_tile = tid < pixels_per_tile
    if cutlass.const_expr(tile_size == 16):
        px = tx * 16 + (warp & 1) * 8 + (lane & 7)
        py = ty * 16 + (warp >> 1) * 4 + (lane >> 3)
    else:
        ly = tid // tile_size
        px = tx * tile_size + (tid - ly * tile_size)
        py = ty * tile_size + ly
    in_image = in_tile and px < width and py < height
    pix_idx = (img_id * height + py) * width + px

    start = cutlass.Int32(offsets[tile_global])
    my_last = cutlass.Int32(-1)
    T_final = cute.Float32(1.0)
    v_a = cute.Float32(0.0)
    bg_dot = cute.Float32(0.0)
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
    vn0 = cute.Float32(0.0)
    vn1 = cute.Float32(0.0)
    vn2 = cute.Float32(0.0)
    buf_n0 = cute.Float32(0.0)
    buf_n1 = cute.Float32(0.0)
    buf_n2 = cute.Float32(0.0)
    gro_acc0 = cute.Float32(0.0)
    gro_acc1 = cute.Float32(0.0)
    gro_acc2 = cute.Float32(0.0)
    grd_acc0 = cute.Float32(0.0)
    grd_acc1 = cute.Float32(0.0)
    grd_acc2 = cute.Float32(0.0)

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
                _red_add_gpu(g_bg.iterator + img_id * cdim + c, bg_grad)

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
        chunk_start = cute.max(cutlass.Int32(0), chunk_end - chunk_sz)
        chunk_len = chunk_end - chunk_start
        if tid < chunk_len:
            flat_g = flatten_ids[start + chunk_start + tid]
            s_fgid[tid] = flat_g
            if flat_g >= 0:
                bg_idx = b_idx * n_gauss_per_batch + (
                    flat_g - (flat_g // n_gauss_per_batch) * n_gauss_per_batch
                )
                qw = quats[bg_idx * 4]
                qx = quats[bg_idx * 4 + 1]
                qy = quats[bg_idx * 4 + 2]
                qz = quats[bg_idx * 4 + 3]
                qn_inv = cute.rsqrt(
                    cute.arch.fmax(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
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
                rb = tid * 9
                r00 = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                r01 = cute.Float32(2.0) * (x * y - w * z)
                r02 = cute.Float32(2.0) * (x * z + w * y)
                r10 = cute.Float32(2.0) * (x * y + w * z)
                r11 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                r12 = cute.Float32(2.0) * (y * z - w * x)
                r20 = cute.Float32(2.0) * (x * z - w * y)
                r21 = cute.Float32(2.0) * (y * z + w * x)
                r22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)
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
                is0 = cute.arch.rcp_approx(cute.arch.fmax(s0, cute.Float32(1e-8)))
                is1 = cute.arch.rcp_approx(cute.arch.fmax(s1, cute.Float32(1e-8)))
                is2 = cute.arch.rcp_approx(cute.arch.fmax(s2, cute.Float32(1e-8)))
                s_is[tid * 3] = is0
                s_is[tid * 3 + 1] = is1
                s_is[tid * 3 + 2] = is2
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
                    s_gro[tid * 3] = (r00 * dm0 + r10 * dm1 + r20 * dm2) * is0
                    s_gro[tid * 3 + 1] = (r01 * dm0 + r11 * dm1 + r21 * dm2) * is1
                    s_gro[tid * 3 + 2] = (r02 * dm0 + r12 * dm1 + r22 * dm2) * is2
                s_op[tid] = opacities[flat_g]
                if cutlass.const_expr(cache_col):
                    gc_b = flat_g * cdim
                    sc_b = tid * cdim
                    for c in cutlass.range_constexpr(cdim):
                        s_col[sc_b + c] = colors[gc_b + c]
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
                r00 = cute.Float32(0.0)
                r01 = cute.Float32(0.0)
                r02 = cute.Float32(0.0)
                r10 = cute.Float32(0.0)
                r11 = cute.Float32(0.0)
                r12 = cute.Float32(0.0)
                r20 = cute.Float32(0.0)
                r21 = cute.Float32(0.0)
                r22 = cute.Float32(0.0)
                is0 = cute.Float32(0.0)
                is1 = cute.Float32(0.0)
                is2 = cute.Float32(0.0)

                if flat_g >= 0:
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
                    if cutlass.const_expr(pinhole_inline):
                        d0 = cam_o0 - s_m[k * 3]
                        d1 = cam_o1 - s_m[k * 3 + 1]
                        d2_v = cam_o2 - s_m[k * 3 + 2]
                        gro0 = s_gro[k * 3]
                        gro1 = s_gro[k * 3 + 1]
                        gro2 = s_gro[k * 3 + 2]
                    if pix_ray_ok and step <= my_last:
                        if cutlass.const_expr(not pinhole_inline):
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
                            cute.arch.fmax(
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
                            alpha = cute.arch.fmin(cute.Float32(MAX_ALPHA), raw_alpha)
                            if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                hit = True

                # Skip ALL backward math, warp reductions, and atomics if 0 lanes hit!
                if cute.arch.vote_any_sync(hit):
                    bg_idx = b_idx * n_gauss_per_batch + (
                        flat_g - (flat_g // n_gauss_per_batch) * n_gauss_per_batch
                    )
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
                        s0 = s_s[k * 3]
                        s1 = s_s[k * 3 + 1]
                        s2 = s_s[k * 3 + 2]
                        w = s_q[k * 5]
                        x = s_q[k * 5 + 1]
                        y = s_q[k * 5 + 2]
                        z = s_q[k * 5 + 3]
                        q_inv = s_q[k * 5 + 4]

                        ra = cute.arch.rcp_approx(
                            cute.arch.fmax(
                                cute.Float32(MIN_ONE_MINUS_ALPHA), cute.Float32(1.0) - alpha
                            )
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
                                col_c = (
                                    s_col[k * cdim + c]
                                    if cutlass.const_expr(cache_col)
                                    else colors[flat_g * cdim + c]
                                )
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
                                inv_hd = v_hd * cute.arch.rcp_approx(hd)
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

                        if cutlass.const_expr(compute_ray_grad):
                            gro_acc0 = gro_acc0 - gm0
                            gro_acc1 = gro_acc1 - gm1
                            gro_acc2 = gro_acc2 - gm2
                            grd_acc0 = grd_acc0 + (r00 * vrtr0 + r01 * vrtr1 + r02 * vrtr2)
                            grd_acc1 = grd_acc1 + (r10 * vrtr0 + r11 * vrtr1 + r12 * vrtr2)
                            grd_acc2 = grd_acc2 + (r20 * vrtr0 + r21 * vrtr1 + r22 * vrtr2)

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
                            _red_add_gpu(g_means.iterator + bg_idx * 3, gm0)
                        if gm1 != 0.0:
                            _red_add_gpu(g_means.iterator + bg_idx * 3 + 1, gm1)
                        if gm2 != 0.0:
                            _red_add_gpu(g_means.iterator + bg_idx * 3 + 2, gm2)
                        if gq0 != 0.0:
                            _red_add_gpu(g_quats.iterator + bg_idx * 4, gq0)
                        if gq1 != 0.0:
                            _red_add_gpu(g_quats.iterator + bg_idx * 4 + 1, gq1)
                        if gq2 != 0.0:
                            _red_add_gpu(g_quats.iterator + bg_idx * 4 + 2, gq2)
                        if gq3 != 0.0:
                            _red_add_gpu(g_quats.iterator + bg_idx * 4 + 3, gq3)
                        if gs0 != 0.0:
                            _red_add_gpu(g_scales.iterator + bg_idx * 3, gs0)
                        if gs1 != 0.0:
                            _red_add_gpu(g_scales.iterator + bg_idx * 3 + 1, gs1)
                        if gs2 != 0.0:
                            _red_add_gpu(g_scales.iterator + bg_idx * 3 + 2, gs2)
                        if g_op != 0.0:
                            _red_add_gpu(g_opacities.iterator + flat_g, g_op)
                        for c in cutlass.range_constexpr(cdim):
                            if gc_local[c] != 0.0:
                                _red_add_gpu(g_colors.iterator + flat_g * cdim + c, gc_local[c])
                k -= 1

        cute.arch.sync_threads()
        chunk_end = chunk_start

    if cutlass.const_expr(compute_ray_grad):
        if cutlass.const_expr(pinhole_inline):
            gp0 = cute.Float32(0.0)
            gp1 = cute.Float32(0.0)
            gp2 = cute.Float32(0.0)
            gp3 = cute.Float32(0.0)
            gp4 = cute.Float32(0.0)
            gp5 = cute.Float32(0.0)
            gp6 = cute.Float32(0.0)
            gp7 = cute.Float32(0.0)
            gp8 = cute.Float32(0.0)
            gp9 = cute.Float32(0.0)
            gp10 = cute.Float32(0.0)
            gp11 = cute.Float32(0.0)
            gp12 = cute.Float32(0.0)
            gp13 = cute.Float32(0.0)
            gp14 = cute.Float32(0.0)
            gp15 = cute.Float32(0.0)
            if in_image and pix_ray_ok:
                cb = img_id * 16
                inv_fx_c = ray_o[cb + 12]
                inv_fy_c = ray_o[cb + 13]
                cx_c = ray_o[cb + 14]
                cy_c = ray_o[cb + 15]
                dx_p = cute.Float32(px) + cute.Float32(0.5) - cx_c
                dy_p = cute.Float32(py) + cute.Float32(0.5) - cy_c
                u0 = dx_p * inv_fx_c
                u1 = dy_p * inv_fy_c
                inv_d = cute.rsqrt(u0 * u0 + u1 * u1 + cute.Float32(1.0))
                dc0 = u0 * inv_d
                dc1 = u1 * inv_d
                dc2 = inv_d
                cr0_c = ray_o[cb + 3]
                cr1_c = ray_o[cb + 4]
                cr2_c = ray_o[cb + 5]
                cr3_c = ray_o[cb + 6]
                cr4_c = ray_o[cb + 7]
                cr5_c = ray_o[cb + 8]
                cr6_c = ray_o[cb + 9]
                cr7_c = ray_o[cb + 10]
                cr8_c = ray_o[cb + 11]
                gp0 = gro_acc0
                gp1 = gro_acc1
                gp2 = gro_acc2
                gp3 = grd_acc0 * dc0
                gp4 = grd_acc0 * dc1
                gp5 = grd_acc0 * dc2
                gp6 = grd_acc1 * dc0
                gp7 = grd_acc1 * dc1
                gp8 = grd_acc1 * dc2
                gp9 = grd_acc2 * dc0
                gp10 = grd_acc2 * dc1
                gp11 = grd_acc2 * dc2
                g_dc0 = cr0_c * grd_acc0 + cr3_c * grd_acc1 + cr6_c * grd_acc2
                g_dc1 = cr1_c * grd_acc0 + cr4_c * grd_acc1 + cr7_c * grd_acc2
                g_dc2 = cr2_c * grd_acc0 + cr5_c * grd_acc1 + cr8_c * grd_acc2
                dot_gdc = g_dc0 * dc0 + g_dc1 * dc1 + g_dc2 * dc2
                g_u0 = (g_dc0 - dot_gdc * dc0) * inv_d
                g_u1 = (g_dc1 - dot_gdc * dc1) * inv_d
                gp12 = g_u0 * dx_p
                gp13 = g_u1 * dy_p
                gp14 = -g_u0 * inv_fx_c
                gp15 = -g_u1 * inv_fy_c
            _flush_pinhole_cam_grad_warp(
                g_ro,
                img_id * 16,
                lane,
                gp0,
                gp1,
                gp2,
                gp3,
                gp4,
                gp5,
                gp6,
                gp7,
                gp8,
                gp9,
                gp10,
                gp11,
                gp12,
                gp13,
                gp14,
                gp15,
            )
        else:
            if in_image and pix_ray_ok:
                g_ro[pix_idx * 3] = gro_acc0
                g_ro[pix_idx * 3 + 1] = gro_acc1
                g_ro[pix_idx * 3 + 2] = gro_acc2
                g_rd[pix_idx * 3] = grd_acc0
                g_rd[pix_idx * 3 + 1] = grd_acc1
                g_rd[pix_idx * 3 + 2] = grd_acc2


@cute.kernel
def _zero_eval3d_grads_kernel(
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_ro: cute.Tensor,
    g_rd: cute.Tensor,
    bn_count: int,
    in_count: int,
    bg_count: int,
    ro_count: int,
    rd_count: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    compute_ray_grad: cutlass.Constexpr,
    pinhole_inline: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    if bn_count > 0:
        _zero_vec4(g_means, bn_count * 3, i, z)
        _zero_vec4(g_quats, bn_count * 4, i, z)
        _zero_vec4(g_scales, bn_count * 3, i, z)
    if in_count > 0:
        _zero_vec4(g_opacities, in_count, i, z)
        _zero_vec4(g_colors, in_count * cdim, i, z)
    if cutlass.const_expr(has_bg):
        _zero_vec4(g_bg, bg_count, i, z)
    else:
        if i == 0:
            g_bg[0] = z
    if cutlass.const_expr(compute_ray_grad):
        _zero_vec4(g_ro, ro_count, i, z)
        if cutlass.const_expr(not pinhole_inline):
            _zero_vec4(g_rd, rd_count, i, z)
        else:
            if i == 0:
                g_rd[0] = z
    else:
        if i == 0:
            g_ro[0] = z
            g_rd[0] = z


@cute.jit
def launch_backward_eval3d(
    stream: cuda.CUstream,
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    packed_fwd: cute.Tensor,
    packed_bwd: cute.Tensor,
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
    tile_order: cute.Tensor,
    ckpt_cnt: cute.Tensor,
    ckpt_meta: cute.Tensor,
    ckpt_buf: cute.Tensor,
    tile_lseg: cute.Tensor,
    rgb_out: cute.Tensor,
    nor_out: cute.Tensor,
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_ro: cute.Tensor,
    g_rd: cute.Tensor,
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
    use_aos: cutlass.Constexpr,
    fwd_stride: cutlass.Constexpr,
    compute_ray_grad: cutlass.Constexpr,
    has_alpha_grad: cutlass.Constexpr,
    has_normal_grad: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr = False,
    cull: cutlass.Constexpr = True,
    split_ckpts: cutlass.Constexpr = 0,
    split_stride: cutlass.Constexpr = _BWD_SPLIT_STRIDE_EVAL3D,
    use_bw_v8: cutlass.Constexpr = False,
    use_red_v4: cutlass.Constexpr = False,
):
    bg_z = n_images * cdim if cutlass.const_expr(has_bg) else 1
    pixels = n_images * height * width
    ro_z = (
        (n_images * 16 if cutlass.const_expr(pinhole_inline) else max(pixels * 3, 1))
        if cutlass.const_expr(compute_ray_grad)
        else 1
    )
    rd_z = max(pixels * 3, 1) if cutlass.const_expr(compute_ray_grad and not pinhole_inline) else 1
    max_z = max(bn_count * 4, in_count * cdim, bg_z, ro_z, rd_z)
    z_grid = max(((max_z + 3) // 4 + 255) // 256, 1)
    _zero_eval3d_grads_kernel(
        g_means,
        g_quats,
        g_scales,
        g_colors,
        g_opacities,
        g_bg,
        g_ro,
        g_rd,
        bn_count,
        in_count,
        bg_z,
        ro_z,
        rd_z,
        cdim,
        has_bg,
        compute_ray_grad,
        pinhole_inline,
    ).launch(grid=[z_grid, 1, 1], block=[256, 1, 1], stream=stream)

    if n_isects > 0 or has_bg:
        if cutlass.const_expr(use_aos):
            aos_block: cutlass.Constexpr = 128 if tile_size == 16 else 32
            bwd_grid = n_images * tiles_x * tiles_y + (
                split_ckpts if cutlass.const_expr(split_ckpts > 0) else 0
            )
            _backward_eval3d_fused_kernel(
                packed_fwd,
                packed_bwd,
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
                tile_order,
                ckpt_cnt,
                ckpt_meta,
                ckpt_buf,
                tile_lseg,
                rgb_out,
                nor_out,
                g_means,
                g_quats,
                g_scales,
                g_colors,
                g_opacities,
                g_bg,
                g_ro,
                g_rd,
                n_images,
                n_cameras,
                n_gauss_per_batch,
                width,
                height,
                tile_size,
                tiles_x,
                tiles_y,
                cdim,
                has_bg,
                has_mask,
                use_hit_distance,
                return_normals,
                pinhole_inline,
                fwd_stride,
                compute_ray_grad,
                has_alpha_grad,
                has_normal_grad,
                use_lpt,
                cull,
                split_ckpts,
                split_stride,
                use_bw_v8,
                use_red_v4,
            ).launch(grid=[bwd_grid, 1, 1], block=[aos_block, 1, 1], stream=stream)
        else:
            block_sz: cutlass.Constexpr = ((tile_size * tile_size + 31) // 32) * 32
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
                g_ro,
                g_rd,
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
                compute_ray_grad,
            ).launch(
                grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream
            )
