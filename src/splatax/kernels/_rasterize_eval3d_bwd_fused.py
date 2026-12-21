# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL fused Eval3D backward rasterization kernel."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
)
from . import half2
from ._common import (
    _NEG_HALF_LOG2E,
    _cp_async_16,
    _flush_4w_field,
    _ld_global_v2_f32,
    _ld_global_v4_f32,
    _red_add_gpu,
    _sum_4w_field,
    _warp_sum,
)


@cute.jit
def _flush_pinhole_cam_grad_warp(
    g_ro: cute.Tensor,
    cam_base,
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
):
    """Warp-reduce and emit 16 pinhole_cam gradients via red.gpu."""
    vals = [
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
    ]
    for j in cutlass.range_constexpr(16):
        s = _warp_sum(vals[j])
        if lane == 0 and s != cute.Float32(0.0):
            _red_add_gpu(g_ro.iterator + cam_base + j, s)


@cute.kernel
def _backward_eval3d_fused_kernel(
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
    g_means: cute.Tensor,
    g_quats: cute.Tensor,
    g_scales: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_ro: cute.Tensor,
    g_rd: cute.Tensor,
    n_cameras: int,
    n_gauss_per_batch: int,
    width: int,
    height: int,
    tile_size: cutlass.Constexpr,
    tiles_x: int,
    tiles_y: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    pinhole_inline: cutlass.Constexpr,
    fwd_stride: cutlass.Constexpr,
    compute_ray_grad: cutlass.Constexpr,
    has_alpha_grad: cutlass.Constexpr,
    has_normal_grad: cutlass.Constexpr,
):
    """1-warp (8x8) or 4-warp (16x16) 2-pixel/lane Eval3D bwd: cp.async AoS + linearized flush."""
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid // 32

    n_warps: cutlass.Constexpr = 4 if tile_size == 16 else 1
    chunk_sz: cutlass.Constexpr = 32
    n_vecs_fwd: cutlass.Constexpr = fwd_stride // 4
    n_col_stored: cutlass.Constexpr = cdim - 1 if use_hit_distance else cdim
    nor_off: cutlass.Constexpr = 13 + n_col_stored
    sc_off: cutlass.Constexpr = nor_off + (3 if return_normals else 0)
    use_tf_vabg: cutlass.Constexpr = has_bg or has_alpha_grad
    # Linearized warp-merged fields:
    # 0..2: acc_vgro, 3..5: acc_gs_raw, 6..14: avr00..22, 15: g_op,
    # 16..16+n_col_stored-1: g_colors, [hd_off..+2]: gs_hd, [vn_off..+2]: avn.
    hd_off: cutlass.Constexpr = 16 + n_col_stored
    vn_off: cutlass.Constexpr = hd_off + (3 if use_hit_distance else 0)
    n_extra: cutlass.Constexpr = (
        n_col_stored + (3 if use_hit_distance else 0) + (3 if has_normal_grad else 0)
    )
    n_fields: cutlass.Constexpr = 16 + n_extra
    wgrad_stride: cutlass.Constexpr = n_fields | 1

    smem = SmemAllocator()
    s_fgid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * chunk_sz), byte_alignment=16)
    s_bgid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * chunk_sz), byte_alignment=16)
    s_fwd = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(2 * chunk_sz * fwd_stride), byte_alignment=16
    )
    s_wgrad = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(n_warps * chunk_sz * wgrad_stride), byte_alignment=16
    )
    n_whit_slot: cutlass.Constexpr = n_warps * chunk_sz
    s_whit = smem.allocate_tensor(
        cutlass.Int32, cute.make_layout(2 * n_whit_slot), byte_alignment=16
    )
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(n_warps))

    # Block has n_warps * 32 == n_whit_slot threads; clear slot 0 before pre-chunk sync_threads().
    s_whit[tid] = cutlass.Int32(0)

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    b_idx = img_id // n_cameras
    tile_local = tile_global - img_id * num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local - ty * tiles_x

    tile_enabled = True
    if cutlass.const_expr(has_mask):
        tile_enabled = masks[tile_global] != 0

    start = cutlass.Int32(offsets[tile_global])

    bg_sz: cutlass.Constexpr = cdim if has_bg else 1
    bg_reg = cute.make_rmem_tensor(bg_sz, cutlass.Float32)
    bg_acc = cute.make_rmem_tensor(bg_sz, cutlass.Float32)
    if cutlass.const_expr(has_bg):
        for c in cutlass.range_constexpr(cdim):
            bg_reg[c] = backgrounds[img_id * cdim + c]
            bg_acc[c] = cute.Float32(0.0)

    last_a = cute.make_rmem_tensor(2, cutlass.Int32)
    T_a = cute.make_rmem_tensor(2, cutlass.Float32)
    tf_vabg_sz: cutlass.Constexpr = 2 if use_tf_vabg else 1
    tf_vabg_a = cute.make_rmem_tensor(tf_vabg_sz, cutlass.Float32)
    rd0_a = cute.make_rmem_tensor(2, cutlass.Float32)
    rd1_a = cute.make_rmem_tensor(2, cutlass.Float32)
    rd2_a = cute.make_rmem_tensor(2, cutlass.Float32)
    ro_sz: cutlass.Constexpr = 1 if pinhole_inline else 2
    ro0_a = cute.make_rmem_tensor(ro_sz, cutlass.Float32)
    ro1_a = cute.make_rmem_tensor(ro_sz, cutlass.Float32)
    ro2_a = cute.make_rmem_tensor(ro_sz, cutlass.Float32)
    rn_sz: cutlass.Constexpr = 2 if has_normal_grad else 1
    vn0_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    vn1_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    vn2_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    bn0_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    bn1_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    bn2_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    vr = cute.make_rmem_tensor((2, cdim), cutlass.Float32)
    buf = cute.make_rmem_tensor((2, cdim), cutlass.Float32)
    rg_sz: cutlass.Constexpr = 2 if compute_ray_grad else 1
    gro_acc0_a = cute.make_rmem_tensor(rg_sz, cutlass.Float32)
    gro_acc1_a = cute.make_rmem_tensor(rg_sz, cutlass.Float32)
    gro_acc2_a = cute.make_rmem_tensor(rg_sz, cutlass.Float32)
    grd_acc0_a = cute.make_rmem_tensor(rg_sz, cutlass.Float32)
    grd_acc1_a = cute.make_rmem_tensor(rg_sz, cutlass.Float32)
    grd_acc2_a = cute.make_rmem_tensor(rg_sz, cutlass.Float32)
    pix_ok_a = cute.make_rmem_tensor(rg_sz, cutlass.Int32)

    px = tx * tile_size + (warp & 1) * 8 + (lane & 7)
    py0 = ty * tile_size + (warp >> 1) * 8 + (lane >> 3) * 2

    my_max = cutlass.Int32(-1)
    for p in cutlass.range_constexpr(2):
        py = py0 + p
        in_img = px < width and py < height
        last_a[p] = cutlass.Int32(-1)
        T_a[p] = cute.Float32(1.0)
        if cutlass.const_expr(use_tf_vabg):
            tf_vabg_a[p] = cute.Float32(0.0)
        rd0_a[p] = cute.Float32(0.0)
        rd1_a[p] = cute.Float32(0.0)
        rd2_a[p] = cute.Float32(1.0)
        if cutlass.const_expr(compute_ray_grad):
            gro_acc0_a[p] = cute.Float32(0.0)
            gro_acc1_a[p] = cute.Float32(0.0)
            gro_acc2_a[p] = cute.Float32(0.0)
            grd_acc0_a[p] = cute.Float32(0.0)
            grd_acc1_a[p] = cute.Float32(0.0)
            grd_acc2_a[p] = cute.Float32(0.0)
            pix_ok_a[p] = cutlass.Int32(0)
        if cutlass.const_expr(not pinhole_inline):
            ro0_a[p] = cute.Float32(0.0)
            ro1_a[p] = cute.Float32(0.0)
            ro2_a[p] = cute.Float32(0.0)
        for c in cutlass.range_constexpr(cdim):
            vr[p, c] = cute.Float32(0.0)
            buf[p, c] = cute.Float32(0.0)
        if cutlass.const_expr(has_normal_grad):
            vn0_a[p] = cute.Float32(0.0)
            vn1_a[p] = cute.Float32(0.0)
            vn2_a[p] = cute.Float32(0.0)
            bn0_a[p] = cute.Float32(0.0)
            bn1_a[p] = cute.Float32(0.0)
            bn2_a[p] = cute.Float32(0.0)
        if in_img:
            pix_idx = (img_id * height + py) * width + px
            tf = final_t[pix_idx]
            T_a[p] = tf
            bg_dot = cute.Float32(0.0)
            for c in cutlass.range_constexpr(cdim):
                g_c = v_rgb[pix_idx * cdim + c]
                vr[p, c] = g_c
                if cutlass.const_expr(has_bg):
                    bg_dot = bg_dot + bg_reg[c] * g_c
                    bg_acc[c] = bg_acc[c] + tf * g_c
            if cutlass.const_expr(use_tf_vabg):
                v_a = v_alpha[pix_idx] if cutlass.const_expr(has_alpha_grad) else cute.Float32(0.0)
                tf_vabg_a[p] = tf * (v_a - bg_dot)
            ray_ok_b = True if cutlass.const_expr(pinhole_inline) else (ray_valid[pix_idx] != 0)
            if tile_enabled and ray_ok_b:
                if cutlass.const_expr(compute_ray_grad):
                    pix_ok_a[p] = cutlass.Int32(1)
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
                if cutlass.const_expr(has_normal_grad):
                    vn0_a[p] = v_rnor[pix_idx * 3]
                    vn1_a[p] = v_rnor[pix_idx * 3 + 1]
                    vn2_a[p] = v_rnor[pix_idx * 3 + 2]

    if cutlass.const_expr(has_bg):
        for c in cutlass.range_constexpr(cdim):
            bg_grad = _warp_sum(bg_acc[c])
            if lane == 0 and bg_grad != 0.0:
                _red_add_gpu(g_bg.iterator + img_id * cdim + c, bg_grad)

    warp_max = cute.arch.warp_redux_sync(my_max, "max")
    if cutlass.const_expr(n_warps == 1):
        block_max = warp_max
    else:
        if lane == 0:
            s_wmax[warp] = warp_max
        cute.arch.sync_threads()
        block_max = cute.max(cute.max(s_wmax[0], s_wmax[1]), cute.max(s_wmax[2], s_wmax[3]))

    gc_local = cute.make_rmem_tensor(max(n_col_stored, 1), cutlass.Float32)

    chunk_end = block_max + 1
    if chunk_end > 0:
        cur = cutlass.Int32(0)
        chunk_start = cute.max(cutlass.Int32(0), chunk_end - chunk_sz)
        chunk_len = chunk_end - chunk_start

        if lane < chunk_len:
            fg0 = flatten_ids[start + chunk_start + lane]
            bg0 = (
                b_idx * n_gauss_per_batch + (fg0 - (fg0 // n_gauss_per_batch) * n_gauss_per_batch)
                if fg0 >= 0
                else cutlass.Int32(0)
            )
            if warp == 0:
                s_fgid[lane] = fg0
                s_bgid[lane] = bg0
            if fg0 >= 0:
                sm_f0 = lane * fwd_stride
                gf0 = fg0 * fwd_stride
                for v in cutlass.range_constexpr(n_vecs_fwd):
                    if v % n_warps == warp:
                        _cp_async_16(
                            s_fwd.iterator + sm_f0 + v * 4,
                            packed_fwd.iterator + gf0 + v * 4,
                        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        while chunk_end > 0:
            nxt = cutlass.Int32(1) - cur
            next_end = chunk_start
            has_next = next_end > 0
            next_start = (
                cute.max(cutlass.Int32(0), next_end - chunk_sz) if has_next else cutlass.Int32(0)
            )
            next_len = next_end - next_start if has_next else cutlass.Int32(0)

            if has_next:
                nxt_off = nxt * chunk_sz
                s_whit[nxt * n_whit_slot + tid] = cutlass.Int32(0)
                if lane < next_len:
                    fg_n = flatten_ids[start + next_start + lane]
                    bg_n = (
                        b_idx * n_gauss_per_batch
                        + (fg_n - (fg_n // n_gauss_per_batch) * n_gauss_per_batch)
                        if fg_n >= 0
                        else cutlass.Int32(0)
                    )
                    if warp == 0:
                        s_fgid[nxt_off + lane] = fg_n
                        s_bgid[nxt_off + lane] = bg_n
                    if fg_n >= 0:
                        sm_fn = (nxt_off + lane) * fwd_stride
                        gf_n = fg_n * fwd_stride
                        for v in cutlass.range_constexpr(n_vecs_fwd):
                            if v % n_warps == warp:
                                _cp_async_16(
                                    s_fwd.iterator + sm_fn + v * 4,
                                    packed_fwd.iterator + gf_n + v * 4,
                                )
                cute.arch.cp_async_commit_group()

            cur_off = cur * chunk_sz
            cur_wh = cur * n_whit_slot
            if chunk_start <= warp_max:
                k = cute.min(chunk_len - 1, warp_max - chunk_start)
                while k >= 0:
                    step = chunk_start + k
                    flat_g = s_fgid[cur_off + k]
                    if flat_g >= 0:
                        acc_vgro0 = cute.Float32(0.0)
                        acc_vgro1 = cute.Float32(0.0)
                        acc_vgro2 = cute.Float32(0.0)
                        acc_gs_raw0 = cute.Float32(0.0)
                        acc_gs_raw1 = cute.Float32(0.0)
                        acc_gs_raw2 = cute.Float32(0.0)
                        avr00 = cute.Float32(0.0)
                        avr01 = cute.Float32(0.0)
                        avr02 = cute.Float32(0.0)
                        avr10 = cute.Float32(0.0)
                        avr11 = cute.Float32(0.0)
                        avr12 = cute.Float32(0.0)
                        avr20 = cute.Float32(0.0)
                        avr21 = cute.Float32(0.0)
                        avr22 = cute.Float32(0.0)
                        g_op = cute.Float32(0.0)
                        gs_hd0 = cute.Float32(0.0)
                        gs_hd1 = cute.Float32(0.0)
                        gs_hd2 = cute.Float32(0.0)
                        avn0 = cute.Float32(0.0)
                        avn1 = cute.Float32(0.0)
                        avn2 = cute.Float32(0.0)
                        for c in cutlass.range_constexpr(n_col_stored):
                            gc_local[c] = cute.Float32(0.0)
                        any_p = False

                        if step <= last_a[0] or step <= last_a[1]:
                            sb = (cur_off + k) * fwd_stride
                            rs00 = s_fwd[sb]
                            rs01 = s_fwd[sb + 1]
                            rs02 = s_fwd[sb + 2]
                            rs10 = s_fwd[sb + 3]
                            rs11 = s_fwd[sb + 4]
                            rs12 = s_fwd[sb + 5]
                            rs20 = s_fwd[sb + 6]
                            rs21 = s_fwd[sb + 7]
                            rs22 = s_fwd[sb + 8]
                            p9 = s_fwd[sb + 9]
                            p10 = s_fwd[sb + 10]
                            p11 = s_fwd[sb + 11]
                            op = s_fwd[sb + 12]

                            for p in cutlass.range_constexpr(2):
                                if step <= last_a[p]:
                                    rd0 = rd0_a[p]
                                    rd1 = rd1_a[p]
                                    rd2 = rd2_a[p]
                                    d0 = cute.Float32(0.0)
                                    d1 = cute.Float32(0.0)
                                    d2_v = cute.Float32(0.0)
                                    if cutlass.const_expr(pinhole_inline):
                                        gro0 = p9
                                        gro1 = p10
                                        gro2 = p11
                                    else:
                                        d0 = ro0_a[p] - p9
                                        d1 = ro1_a[p] - p10
                                        d2_v = ro2_a[p] - p11
                                        gro0 = rs00 * d0 + rs01 * d1 + rs02 * d2_v
                                        gro1 = rs10 * d0 + rs11 * d1 + rs12 * d2_v
                                        gro2 = rs20 * d0 + rs21 * d1 + rs22 * d2_v
                                    grd_r0 = rs00 * rd0 + rs01 * rd1 + rs02 * rd2
                                    grd_r1 = rs10 * rd0 + rs11 * rd1 + rs12 * rd2
                                    grd_r2 = rs20 * rd0 + rs21 * rd1 + rs22 * rd2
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
                                        raw_a = op * vis
                                        alpha = cute.arch.fmin(cute.Float32(MAX_ALPHA), raw_a)
                                        if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                            any_p = True
                                            ra = cute.arch.rcp_approx(
                                                cute.arch.fmax(
                                                    cute.Float32(MIN_ONE_MINUS_ALPHA),
                                                    cute.Float32(1.0) - alpha,
                                                )
                                            )
                                            T_b = T_a[p] * ra
                                            T_a[p] = T_b
                                            fac = alpha * T_b
                                            va_term = (
                                                tf_vabg_a[p] * ra
                                                if cutlass.const_expr(use_tf_vabg)
                                                else cute.Float32(0.0)
                                            )

                                            hd = cute.Float32(0.0)
                                            hv0 = cute.Float32(0.0)
                                            hv1 = cute.Float32(0.0)
                                            hv2 = cute.Float32(0.0)
                                            s0_h = cute.Float32(0.0)
                                            s1_h = cute.Float32(0.0)
                                            s2_h = cute.Float32(0.0)
                                            if cutlass.const_expr(use_hit_distance):
                                                s0_h = s_fwd[sb + sc_off]
                                                s1_h = s_fwd[sb + sc_off + 1]
                                                s2_h = s_fwd[sb + sc_off + 2]
                                                hv0 = s0_h * grd0 * t_hit
                                                hv1 = s1_h * grd1 * t_hit
                                                hv2 = s2_h * grd2 * t_hit
                                                hd = cute.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)

                                            for c in cutlass.range_constexpr(cdim):
                                                vc = vr[p, c]
                                                if cutlass.const_expr(
                                                    use_hit_distance and c == cdim - 1
                                                ):
                                                    va_term = (
                                                        va_term + (hd * T_b - buf[p, c] * ra) * vc
                                                    )
                                                    buf[p, c] = buf[p, c] + hd * fac
                                                else:
                                                    cc = s_fwd[sb + 13 + c]
                                                    gc_local[c] = gc_local[c] + fac * vc
                                                    va_term = (
                                                        va_term + (cc * T_b - buf[p, c] * ra) * vc
                                                    )
                                                    buf[p, c] = buf[p, c] + cc * fac

                                            if cutlass.const_expr(has_normal_grad):
                                                nr02 = s_fwd[sb + nor_off]
                                                nr12 = s_fwd[sb + nor_off + 1]
                                                nr22 = s_fwd[sb + nor_off + 2]
                                                n_dot = nr02 * rd0 + nr12 * rd1 + nr22 * rd2
                                                sign_n = (
                                                    cute.Float32(-1.0)
                                                    if n_dot > cute.Float32(0.0)
                                                    else cute.Float32(1.0)
                                                )
                                                nv0 = sign_n * nr02
                                                nv1 = sign_n * nr12
                                                nv2 = sign_n * nr22
                                                va_term = va_term + (
                                                    (nv0 * T_b - bn0_a[p] * ra) * vn0_a[p]
                                                    + (nv1 * T_b - bn1_a[p] * ra) * vn1_a[p]
                                                    + (nv2 * T_b - bn2_a[p] * ra) * vn2_a[p]
                                                )
                                                bn0_a[p] = bn0_a[p] + nv0 * fac
                                                bn1_a[p] = bn1_a[p] + nv1 * fac
                                                bn2_a[p] = bn2_a[p] + nv2 * fac
                                                avn0 = avn0 + sign_n * fac * vn0_a[p]
                                                avn1 = avn1 + sign_n * fac * vn1_a[p]
                                                avn2 = avn2 + sign_n * fac * vn2_a[p]

                                            v_grd0 = cute.Float32(0.0)
                                            v_grd1 = cute.Float32(0.0)
                                            v_grd2 = cute.Float32(0.0)
                                            v_gro0 = cute.Float32(0.0)
                                            v_gro1 = cute.Float32(0.0)
                                            v_gro2 = cute.Float32(0.0)
                                            if raw_a <= cute.Float32(MAX_ALPHA):
                                                g_op = g_op + vis * va_term
                                                neg_ra_va = -raw_a * va_term
                                                vcx = neg_ra_va * cx
                                                vcy = neg_ra_va * cy
                                                vcz = neg_ra_va * cz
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
                                                    gs_hd0 = gs_hd0 + vhv0 * grd0 * t_hit
                                                    gs_hd1 = gs_hd1 + vhv1 * grd1 * t_hit
                                                    gs_hd2 = gs_hd2 + vhv2 * grd2 * t_hit
                                                    v_grd0 = v_grd0 + vhv0 * s0_h * t_hit
                                                    v_grd1 = v_grd1 + vhv1 * s1_h * t_hit
                                                    v_grd2 = v_grd2 + vhv2 * s2_h * t_hit
                                                    v_thit = (
                                                        vhv0 * s0_h * grd0
                                                        + vhv1 * s1_h * grd1
                                                        + vhv2 * s2_h * grd2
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

                                            if cutlass.const_expr(compute_ray_grad):
                                                gro_acc0_a[p] = gro_acc0_a[p] + (
                                                    rs00 * v_gro0 + rs10 * v_gro1 + rs20 * v_gro2
                                                )
                                                gro_acc1_a[p] = gro_acc1_a[p] + (
                                                    rs01 * v_gro0 + rs11 * v_gro1 + rs21 * v_gro2
                                                )
                                                gro_acc2_a[p] = gro_acc2_a[p] + (
                                                    rs02 * v_gro0 + rs12 * v_gro1 + rs22 * v_gro2
                                                )
                                                grd_acc0_a[p] = grd_acc0_a[p] + (
                                                    rs00 * v_grdr0 + rs10 * v_grdr1 + rs20 * v_grdr2
                                                )
                                                grd_acc1_a[p] = grd_acc1_a[p] + (
                                                    rs01 * v_grdr0 + rs11 * v_grdr1 + rs21 * v_grdr2
                                                )
                                                grd_acc2_a[p] = grd_acc2_a[p] + (
                                                    rs02 * v_grdr0 + rs12 * v_grdr1 + rs22 * v_grdr2
                                                )

                                            acc_vgro0 = acc_vgro0 + v_gro0
                                            acc_vgro1 = acc_vgro1 + v_gro1
                                            acc_vgro2 = acc_vgro2 + v_gro2
                                            acc_gs_raw0 = (
                                                acc_gs_raw0 + v_gro0 * gro0 + v_grdr0 * grd_r0
                                            )
                                            acc_gs_raw1 = (
                                                acc_gs_raw1 + v_gro1 * gro1 + v_grdr1 * grd_r1
                                            )
                                            acc_gs_raw2 = (
                                                acc_gs_raw2 + v_gro2 * gro2 + v_grdr2 * grd_r2
                                            )
                                            if cutlass.const_expr(pinhole_inline):
                                                avr00 = avr00 + rd0 * v_grdr0
                                                avr01 = avr01 + rd0 * v_grdr1
                                                avr02 = avr02 + rd0 * v_grdr2
                                                avr10 = avr10 + rd1 * v_grdr0
                                                avr11 = avr11 + rd1 * v_grdr1
                                                avr12 = avr12 + rd1 * v_grdr2
                                                avr20 = avr20 + rd2 * v_grdr0
                                                avr21 = avr21 + rd2 * v_grdr1
                                                avr22 = avr22 + rd2 * v_grdr2
                                            else:
                                                avr00 = avr00 + d0 * v_gro0 + rd0 * v_grdr0
                                                avr01 = avr01 + d0 * v_gro1 + rd0 * v_grdr1
                                                avr02 = avr02 + d0 * v_gro2 + rd0 * v_grdr2
                                                avr10 = avr10 + d1 * v_gro0 + rd1 * v_grdr0
                                                avr11 = avr11 + d1 * v_gro1 + rd1 * v_grdr1
                                                avr12 = avr12 + d1 * v_gro2 + rd1 * v_grdr2
                                                avr20 = avr20 + d2_v * v_gro0 + rd2 * v_grdr0
                                                avr21 = avr21 + d2_v * v_gro1 + rd2 * v_grdr1
                                                avr22 = avr22 + d2_v * v_gro2 + rd2 * v_grdr2

                        if cute.arch.vote_any_sync(any_p):
                            vals_a = [
                                acc_vgro0,
                                acc_vgro1,
                                acc_vgro2,
                                acc_gs_raw0,
                                acc_gs_raw1,
                                acc_gs_raw2,
                                avr00,
                                avr01,
                                avr02,
                                avr10,
                                avr11,
                                avr12,
                                avr20,
                                avr21,
                                avr22,
                                g_op,
                            ]
                            red_a = half2.warp_sums(vals_a, lane)
                            wslot = warp * chunk_sz + k
                            if lane == 0:
                                s_whit[cur_wh + wslot] = cutlass.Int32(1)
                            if (lane & 1) == 0:
                                s_wgrad[wslot * wgrad_stride + (lane >> 1)] = red_a

                            vals_b = []
                            for c in cutlass.range_constexpr(n_col_stored):
                                vals_b.append(gc_local[c])
                            if cutlass.const_expr(use_hit_distance):
                                vals_b.append(gs_hd0)
                                vals_b.append(gs_hd1)
                                vals_b.append(gs_hd2)
                            if cutlass.const_expr(has_normal_grad):
                                vals_b.append(avn0)
                                vals_b.append(avn1)
                                vals_b.append(avn2)

                            if cutlass.const_expr(n_extra <= 4):
                                for _ in cutlass.range_constexpr(n_extra, 4):
                                    vals_b.append(cute.Float32(0.0))
                                red_b = half2.warp_sums(vals_b, lane)
                                if (lane & 7) == 0:
                                    f_b = lane >> 3
                                    if f_b < n_extra:
                                        s_wgrad[wslot * wgrad_stride + 16 + f_b] = red_b
                            elif cutlass.const_expr(n_extra <= 8):
                                for _ in cutlass.range_constexpr(n_extra, 8):
                                    vals_b.append(cute.Float32(0.0))
                                red_b = half2.warp_sums(vals_b, lane)
                                if (lane & 3) == 0:
                                    f_b = lane >> 2
                                    if f_b < n_extra:
                                        s_wgrad[wslot * wgrad_stride + 16 + f_b] = red_b
                            else:
                                for _ in cutlass.range_constexpr(n_extra, 16):
                                    vals_b.append(cute.Float32(0.0))
                                red_b = half2.warp_sums(vals_b, lane)
                                if (lane & 1) == 0:
                                    f_b = lane >> 1
                                    if f_b < n_extra:
                                        s_wgrad[wslot * wgrad_stride + 16 + f_b] = red_b
                    k -= 1

            if has_next:
                cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            if lane < chunk_len:
                if cutlass.const_expr(n_warps == 1):
                    h0 = s_whit[cur_wh + lane]
                    if h0 != 0:
                        fg_out = s_fgid[cur_off + lane]
                        if fg_out >= 0:
                            bg_out = s_bgid[cur_off + lane]
                            w0 = lane * wgrad_stride
                            bb = bg_out * 16
                            m0, m1, m2, q_inv = _ld_global_v4_f32(packed_bwd.iterator + bb)
                            w, x, y, z = _ld_global_v4_f32(packed_bwd.iterator + bb + 4)
                            s0, s1, s2, is0 = _ld_global_v4_f32(packed_bwd.iterator + bb + 8)
                            is1, is2 = _ld_global_v2_f32(packed_bwd.iterator + bb + 12)

                            r00 = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                            r01 = cute.Float32(2.0) * (x * y - w * z)
                            r02 = cute.Float32(2.0) * (x * z + w * y)
                            r10 = cute.Float32(2.0) * (x * y + w * z)
                            r11 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                            r12 = cute.Float32(2.0) * (y * z - w * x)
                            r20 = cute.Float32(2.0) * (x * z - w * y)
                            r21 = cute.Float32(2.0) * (y * z + w * x)
                            r22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)

                            vg0 = s_wgrad[w0]
                            vg1 = s_wgrad[w0 + 1]
                            vg2 = s_wgrad[w0 + 2]
                            vrtd0 = vg0 * is0
                            vrtd1 = vg1 * is1
                            vrtd2 = vg2 * is2
                            gm0 = -(r00 * vrtd0 + r01 * vrtd1 + r02 * vrtd2)
                            gm1 = -(r10 * vrtd0 + r11 * vrtd1 + r12 * vrtd2)
                            gm2 = -(r20 * vrtd0 + r21 * vrtd1 + r22 * vrtd2)
                            if gm0 != cute.Float32(0.0):
                                _red_add_gpu(g_means.iterator + bg_out * 3, gm0)
                            if gm1 != cute.Float32(0.0):
                                _red_add_gpu(g_means.iterator + bg_out * 3 + 1, gm1)
                            if gm2 != cute.Float32(0.0):
                                _red_add_gpu(g_means.iterator + bg_out * 3 + 2, gm2)

                            ghd0 = (
                                s_wgrad[w0 + hd_off]
                                if cutlass.const_expr(use_hit_distance)
                                else cute.Float32(0.0)
                            )
                            ghd1 = (
                                s_wgrad[w0 + hd_off + 1]
                                if cutlass.const_expr(use_hit_distance)
                                else cute.Float32(0.0)
                            )
                            ghd2 = (
                                s_wgrad[w0 + hd_off + 2]
                                if cutlass.const_expr(use_hit_distance)
                                else cute.Float32(0.0)
                            )
                            gs0 = ghd0 - (
                                s_wgrad[w0 + 3] * is0
                                if s0 > cute.Float32(1e-8)
                                else cute.Float32(0.0)
                            )
                            gs1 = ghd1 - (
                                s_wgrad[w0 + 4] * is1
                                if s1 > cute.Float32(1e-8)
                                else cute.Float32(0.0)
                            )
                            gs2 = ghd2 - (
                                s_wgrad[w0 + 5] * is2
                                if s2 > cute.Float32(1e-8)
                                else cute.Float32(0.0)
                            )
                            if gs0 != cute.Float32(0.0):
                                _red_add_gpu(g_scales.iterator + bg_out * 3, gs0)
                            if gs1 != cute.Float32(0.0):
                                _red_add_gpu(g_scales.iterator + bg_out * 3 + 1, gs1)
                            if gs2 != cute.Float32(0.0):
                                _red_add_gpu(g_scales.iterator + bg_out * 3 + 2, gs2)

                            if cutlass.const_expr(pinhole_inline):
                                cb = img_id * 16
                                dm0 = ray_o[cb] - m0
                                dm1 = ray_o[cb + 1] - m1
                                dm2 = ray_o[cb + 2] - m2
                                vr00 = dm0 * vrtd0 + s_wgrad[w0 + 6] * is0
                                vr01 = dm0 * vrtd1 + s_wgrad[w0 + 7] * is1
                                vr02 = dm0 * vrtd2 + s_wgrad[w0 + 8] * is2
                                vr10 = dm1 * vrtd0 + s_wgrad[w0 + 9] * is0
                                vr11 = dm1 * vrtd1 + s_wgrad[w0 + 10] * is1
                                vr12 = dm1 * vrtd2 + s_wgrad[w0 + 11] * is2
                                vr20 = dm2 * vrtd0 + s_wgrad[w0 + 12] * is0
                                vr21 = dm2 * vrtd1 + s_wgrad[w0 + 13] * is1
                                vr22 = dm2 * vrtd2 + s_wgrad[w0 + 14] * is2
                            else:
                                vr00 = s_wgrad[w0 + 6] * is0
                                vr01 = s_wgrad[w0 + 7] * is1
                                vr02 = s_wgrad[w0 + 8] * is2
                                vr10 = s_wgrad[w0 + 9] * is0
                                vr11 = s_wgrad[w0 + 10] * is1
                                vr12 = s_wgrad[w0 + 11] * is2
                                vr20 = s_wgrad[w0 + 12] * is0
                                vr21 = s_wgrad[w0 + 13] * is1
                                vr22 = s_wgrad[w0 + 14] * is2
                            if cutlass.const_expr(has_normal_grad):
                                vr02 = vr02 + s_wgrad[w0 + vn_off]
                                vr12 = vr12 + s_wgrad[w0 + vn_off + 1]
                                vr22 = vr22 + s_wgrad[w0 + vn_off + 2]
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
                            if gq0 != cute.Float32(0.0):
                                _red_add_gpu(g_quats.iterator + bg_out * 4, gq0)
                            if gq1 != cute.Float32(0.0):
                                _red_add_gpu(g_quats.iterator + bg_out * 4 + 1, gq1)
                            if gq2 != cute.Float32(0.0):
                                _red_add_gpu(g_quats.iterator + bg_out * 4 + 2, gq2)
                            if gq3 != cute.Float32(0.0):
                                _red_add_gpu(g_quats.iterator + bg_out * 4 + 3, gq3)

                            v_op = s_wgrad[w0 + 15]
                            if v_op != cute.Float32(0.0):
                                _red_add_gpu(g_opacities.iterator + fg_out, v_op)
                            for c in cutlass.range_constexpr(n_col_stored):
                                v_c = s_wgrad[w0 + 16 + c]
                                if v_c != cute.Float32(0.0):
                                    _red_add_gpu(g_colors.iterator + fg_out * cdim + c, v_c)
                else:
                    h0 = s_whit[cur_wh + lane]
                    h1 = s_whit[cur_wh + chunk_sz + lane]
                    h2 = s_whit[cur_wh + 2 * chunk_sz + lane]
                    h3 = s_whit[cur_wh + 3 * chunk_sz + lane]
                    if h0 != 0 or h1 != 0 or h2 != 0 or h3 != 0:
                        fg_out = s_fgid[cur_off + lane]
                        if fg_out >= 0:
                            bg_out = s_bgid[cur_off + lane]
                            w0 = lane * wgrad_stride
                            w1 = (chunk_sz + lane) * wgrad_stride
                            w2 = (2 * chunk_sz + lane) * wgrad_stride
                            w3 = (3 * chunk_sz + lane) * wgrad_stride
                            bb = bg_out * 16
                            if warp == 0:
                                w, x, y, z = _ld_global_v4_f32(packed_bwd.iterator + bb + 4)
                                is0 = packed_bwd[bb + 11]
                                is1, is2 = _ld_global_v2_f32(packed_bwd.iterator + bb + 12)
                                if cutlass.const_expr(pinhole_inline):
                                    m0, m1, m2, q_inv = _ld_global_v4_f32(packed_bwd.iterator + bb)
                                    cb = img_id * 16
                                    dm0 = ray_o[cb] - m0
                                    dm1 = ray_o[cb + 1] - m1
                                    dm2 = ray_o[cb + 2] - m2
                                    vrtd0 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 0, h0, h1, h2, h3)
                                        * is0
                                    )
                                    vrtd1 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 1, h0, h1, h2, h3)
                                        * is1
                                    )
                                    vrtd2 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 2, h0, h1, h2, h3)
                                        * is2
                                    )
                                    vr00 = (
                                        dm0 * vrtd0
                                        + _sum_4w_field(s_wgrad, w0, w1, w2, w3, 6, h0, h1, h2, h3)
                                        * is0
                                    )
                                    vr01 = (
                                        dm0 * vrtd1
                                        + _sum_4w_field(s_wgrad, w0, w1, w2, w3, 7, h0, h1, h2, h3)
                                        * is1
                                    )
                                    vr02 = (
                                        dm0 * vrtd2
                                        + _sum_4w_field(s_wgrad, w0, w1, w2, w3, 8, h0, h1, h2, h3)
                                        * is2
                                    )
                                    vr10 = (
                                        dm1 * vrtd0
                                        + _sum_4w_field(s_wgrad, w0, w1, w2, w3, 9, h0, h1, h2, h3)
                                        * is0
                                    )
                                    vr11 = (
                                        dm1 * vrtd1
                                        + _sum_4w_field(s_wgrad, w0, w1, w2, w3, 10, h0, h1, h2, h3)
                                        * is1
                                    )
                                    vr12 = (
                                        dm1 * vrtd2
                                        + _sum_4w_field(s_wgrad, w0, w1, w2, w3, 11, h0, h1, h2, h3)
                                        * is2
                                    )
                                    vr20 = (
                                        dm2 * vrtd0
                                        + _sum_4w_field(s_wgrad, w0, w1, w2, w3, 12, h0, h1, h2, h3)
                                        * is0
                                    )
                                    vr21 = (
                                        dm2 * vrtd1
                                        + _sum_4w_field(s_wgrad, w0, w1, w2, w3, 13, h0, h1, h2, h3)
                                        * is1
                                    )
                                    vr22 = (
                                        dm2 * vrtd2
                                        + _sum_4w_field(s_wgrad, w0, w1, w2, w3, 14, h0, h1, h2, h3)
                                        * is2
                                    )
                                else:
                                    q_inv = packed_bwd[bb + 3]
                                    vr00 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 6, h0, h1, h2, h3)
                                        * is0
                                    )
                                    vr01 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 7, h0, h1, h2, h3)
                                        * is1
                                    )
                                    vr02 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 8, h0, h1, h2, h3)
                                        * is2
                                    )
                                    vr10 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 9, h0, h1, h2, h3)
                                        * is0
                                    )
                                    vr11 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 10, h0, h1, h2, h3)
                                        * is1
                                    )
                                    vr12 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 11, h0, h1, h2, h3)
                                        * is2
                                    )
                                    vr20 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 12, h0, h1, h2, h3)
                                        * is0
                                    )
                                    vr21 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 13, h0, h1, h2, h3)
                                        * is1
                                    )
                                    vr22 = (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 14, h0, h1, h2, h3)
                                        * is2
                                    )
                                if cutlass.const_expr(has_normal_grad):
                                    vr02 = vr02 + _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, vn_off, h0, h1, h2, h3
                                    )
                                    vr12 = vr12 + _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, vn_off + 1, h0, h1, h2, h3
                                    )
                                    vr22 = vr22 + _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, vn_off + 2, h0, h1, h2, h3
                                    )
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
                                if gq0 != cute.Float32(0.0):
                                    _red_add_gpu(g_quats.iterator + bg_out * 4, gq0)
                                if gq1 != cute.Float32(0.0):
                                    _red_add_gpu(g_quats.iterator + bg_out * 4 + 1, gq1)
                                if gq2 != cute.Float32(0.0):
                                    _red_add_gpu(g_quats.iterator + bg_out * 4 + 2, gq2)
                                if gq3 != cute.Float32(0.0):
                                    _red_add_gpu(g_quats.iterator + bg_out * 4 + 3, gq3)
                            elif warp == 1:
                                w, x, y, z = _ld_global_v4_f32(packed_bwd.iterator + bb + 4)
                                is0 = packed_bwd[bb + 11]
                                is1, is2 = _ld_global_v2_f32(packed_bwd.iterator + bb + 12)
                                r00 = cute.Float32(1.0) - cute.Float32(2.0) * (y * y + z * z)
                                r01 = cute.Float32(2.0) * (x * y - w * z)
                                r02 = cute.Float32(2.0) * (x * z + w * y)
                                r10 = cute.Float32(2.0) * (x * y + w * z)
                                r11 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + z * z)
                                r12 = cute.Float32(2.0) * (y * z - w * x)
                                r20 = cute.Float32(2.0) * (x * z - w * y)
                                r21 = cute.Float32(2.0) * (y * z + w * x)
                                r22 = cute.Float32(1.0) - cute.Float32(2.0) * (x * x + y * y)
                                vrtd0 = (
                                    _sum_4w_field(s_wgrad, w0, w1, w2, w3, 0, h0, h1, h2, h3) * is0
                                )
                                vrtd1 = (
                                    _sum_4w_field(s_wgrad, w0, w1, w2, w3, 1, h0, h1, h2, h3) * is1
                                )
                                vrtd2 = (
                                    _sum_4w_field(s_wgrad, w0, w1, w2, w3, 2, h0, h1, h2, h3) * is2
                                )
                                gm0 = -(r00 * vrtd0 + r01 * vrtd1 + r02 * vrtd2)
                                gm1 = -(r10 * vrtd0 + r11 * vrtd1 + r12 * vrtd2)
                                gm2 = -(r20 * vrtd0 + r21 * vrtd1 + r22 * vrtd2)
                                if gm0 != cute.Float32(0.0):
                                    _red_add_gpu(g_means.iterator + bg_out * 3, gm0)
                                if gm1 != cute.Float32(0.0):
                                    _red_add_gpu(g_means.iterator + bg_out * 3 + 1, gm1)
                                if gm2 != cute.Float32(0.0):
                                    _red_add_gpu(g_means.iterator + bg_out * 3 + 2, gm2)
                                _flush_4w_field(
                                    g_opacities.iterator + fg_out,
                                    s_wgrad,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    15,
                                    h0,
                                    h1,
                                    h2,
                                    h3,
                                )
                            elif warp == 2:
                                s0, s1, s2, is0 = _ld_global_v4_f32(packed_bwd.iterator + bb + 8)
                                is1, is2 = _ld_global_v2_f32(packed_bwd.iterator + bb + 12)
                                ghd0 = (
                                    _sum_4w_field(s_wgrad, w0, w1, w2, w3, hd_off, h0, h1, h2, h3)
                                    if cutlass.const_expr(use_hit_distance)
                                    else cute.Float32(0.0)
                                )
                                ghd1 = (
                                    _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, hd_off + 1, h0, h1, h2, h3
                                    )
                                    if cutlass.const_expr(use_hit_distance)
                                    else cute.Float32(0.0)
                                )
                                ghd2 = (
                                    _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, hd_off + 2, h0, h1, h2, h3
                                    )
                                    if cutlass.const_expr(use_hit_distance)
                                    else cute.Float32(0.0)
                                )
                                gs0 = ghd0 - (
                                    _sum_4w_field(s_wgrad, w0, w1, w2, w3, 3, h0, h1, h2, h3) * is0
                                    if s0 > cute.Float32(1e-8)
                                    else cute.Float32(0.0)
                                )
                                gs1 = ghd1 - (
                                    _sum_4w_field(s_wgrad, w0, w1, w2, w3, 4, h0, h1, h2, h3) * is1
                                    if s1 > cute.Float32(1e-8)
                                    else cute.Float32(0.0)
                                )
                                gs2 = ghd2 - (
                                    _sum_4w_field(s_wgrad, w0, w1, w2, w3, 5, h0, h1, h2, h3) * is2
                                    if s2 > cute.Float32(1e-8)
                                    else cute.Float32(0.0)
                                )
                                if gs0 != cute.Float32(0.0):
                                    _red_add_gpu(g_scales.iterator + bg_out * 3, gs0)
                                if gs1 != cute.Float32(0.0):
                                    _red_add_gpu(g_scales.iterator + bg_out * 3 + 1, gs1)
                                if gs2 != cute.Float32(0.0):
                                    _red_add_gpu(g_scales.iterator + bg_out * 3 + 2, gs2)
                            else:
                                for c in cutlass.range_constexpr(n_col_stored):
                                    _flush_4w_field(
                                        g_colors.iterator + fg_out * cdim + c,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        16 + c,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )

            if has_next:
                cute.arch.sync_threads()

            cur = nxt
            chunk_end = next_end
            chunk_start = next_start
            chunk_len = next_len

    if cutlass.const_expr(compute_ray_grad):
        if cutlass.const_expr(pinhole_inline):
            cb = img_id * 16
            cr0 = ray_o[cb + 3]
            cr1 = ray_o[cb + 4]
            cr2 = ray_o[cb + 5]
            cr3 = ray_o[cb + 6]
            cr4 = ray_o[cb + 7]
            cr5 = ray_o[cb + 8]
            cr6 = ray_o[cb + 9]
            cr7 = ray_o[cb + 10]
            cr8 = ray_o[cb + 11]
            inv_fx = ray_o[cb + 12]
            inv_fy = ray_o[cb + 13]
            cx_c = ray_o[cb + 14]
            cy_c = ray_o[cb + 15]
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
            for p in cutlass.range_constexpr(2):
                if pix_ok_a[p] != 0:
                    py = py0 + p
                    dx_p = cute.Float32(px) + cute.Float32(0.5) - cx_c
                    dy_p = cute.Float32(py) + cute.Float32(0.5) - cy_c
                    u0 = dx_p * inv_fx
                    u1 = dy_p * inv_fy
                    inv_d = cute.rsqrt(u0 * u0 + u1 * u1 + cute.Float32(1.0))
                    dc0 = u0 * inv_d
                    dc1 = u1 * inv_d
                    dc2 = inv_d
                    go0 = gro_acc0_a[p]
                    go1 = gro_acc1_a[p]
                    go2 = gro_acc2_a[p]
                    gd0 = grd_acc0_a[p]
                    gd1 = grd_acc1_a[p]
                    gd2 = grd_acc2_a[p]
                    gp0 = gp0 + go0
                    gp1 = gp1 + go1
                    gp2 = gp2 + go2
                    gp3 = gp3 + gd0 * dc0
                    gp4 = gp4 + gd0 * dc1
                    gp5 = gp5 + gd0 * dc2
                    gp6 = gp6 + gd1 * dc0
                    gp7 = gp7 + gd1 * dc1
                    gp8 = gp8 + gd1 * dc2
                    gp9 = gp9 + gd2 * dc0
                    gp10 = gp10 + gd2 * dc1
                    gp11 = gp11 + gd2 * dc2
                    g_dc0 = cr0 * gd0 + cr3 * gd1 + cr6 * gd2
                    g_dc1 = cr1 * gd0 + cr4 * gd1 + cr7 * gd2
                    g_dc2 = cr2 * gd0 + cr5 * gd1 + cr8 * gd2
                    dot_gdc = g_dc0 * dc0 + g_dc1 * dc1 + g_dc2 * dc2
                    g_u0 = (g_dc0 - dot_gdc * dc0) * inv_d
                    g_u1 = (g_dc1 - dot_gdc * dc1) * inv_d
                    gp12 = gp12 + g_u0 * dx_p
                    gp13 = gp13 + g_u1 * dy_p
                    gp14 = gp14 - g_u0 * inv_fx
                    gp15 = gp15 - g_u1 * inv_fy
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
            for p in cutlass.range_constexpr(2):
                if pix_ok_a[p] != 0:
                    pix_idx = (img_id * height + (py0 + p)) * width + px
                    g_ro[pix_idx * 3] = gro_acc0_a[p]
                    g_ro[pix_idx * 3 + 1] = gro_acc1_a[p]
                    g_ro[pix_idx * 3 + 2] = gro_acc2_a[p]
                    g_rd[pix_idx * 3] = grd_acc0_a[p]
                    g_rd[pix_idx * 3 + 1] = grd_acc1_a[p]
                    g_rd[pix_idx * 3 + 2] = grd_acc2_a[p]
