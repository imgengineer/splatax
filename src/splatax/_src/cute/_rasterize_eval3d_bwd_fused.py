# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL fused Eval3D backward rasterization kernel."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, MIN_ONE_MINUS_ALPHA
from . import half2
from ._common import (
    _NEG_HALF_LOG2E,
    _bfind_u32,
    _cp_async_16,
    _ex2_approx_ftz,
    _flush_4w_field,
    _ld_global_v2_f32,
    _ld_global_v4_f32,
    _ld_global_v8_f32,
    _ld_shared_v4_f32,
    _rcp_approx_ftz,
    _red_add_gpu,
    _red_add_gpu_v4,
    _rsqrt_approx_ftz,
    _sqrt_approx,
    _sum_4w_field,
    _warp_sum,
)
from ._rasterize_eval3d_fwd import (
    _BWD_SPLIT_STRIDE_EVAL3D,
    _eval3d_reaches_box,
    _warp_axis_box_2,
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
    n_images: int,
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
    use_lpt: cutlass.Constexpr = False,
    cull: cutlass.Constexpr = True,
    split_ckpts: cutlass.Constexpr = 0,
    split_stride: cutlass.Constexpr = _BWD_SPLIT_STRIDE_EVAL3D,
    use_bw_v8: cutlass.Constexpr = False,
    use_red_v4: cutlass.Constexpr = False,
):
    """1-warp (8x8) or 4-warp (16x16) 2-pixel/lane Eval3D bwd: Split-K + ray-box cull +
    collapsed scalar back-dot + deferred color/avr + cp.async AoS.
    """
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5

    tile_global = bid
    is_tile_blk = True
    seg_lo = cutlass.Int32(0)
    seg_hi = cutlass.Int32(1 << 30)
    ck_slot = cutlass.Int32(-1)
    skip_blk = False
    if cutlass.const_expr(split_ckpts > 0):
        # Launch full 256-pair checkpoint segments FIRST, then LPT tiles (shortest tails LAST).
        if bid < split_ckpts:
            is_tile_blk = False
            if bid < cute.min(cutlass.Int32(ckpt_cnt[0]), cutlass.Int32(split_ckpts)):
                tile_global = cutlass.Int32(ckpt_meta[bid * 2])
                seg_hi = cutlass.Int32(ckpt_meta[bid * 2 + 1])
                seg_lo = seg_hi - split_stride
                ck_slot = bid
            else:
                skip_blk = True
        else:
            t_idx = bid - split_ckpts
            tile_global = cutlass.Int32(tile_order[t_idx]) if cutlass.const_expr(use_lpt) else t_idx
            seg_lo = cutlass.Int32(tile_lseg[tile_global])
    elif cutlass.const_expr(use_lpt):
        tile_global = cutlass.Int32(tile_order[bid])

    n_warps: cutlass.Constexpr = 4 if tile_size == 16 else 1
    blk_threads: cutlass.Constexpr = n_warps * 32
    chunk_sz: cutlass.Constexpr = 32
    n_vecs_fwd: cutlass.Constexpr = fwd_stride // 4
    smem_stride: cutlass.Constexpr = fwd_stride | 4
    n_col_stored: cutlass.Constexpr = cdim - 1 if use_hit_distance else cdim
    nor_off: cutlass.Constexpr = 13 + n_col_stored
    sc_off: cutlass.Constexpr = nor_off + (3 if return_normals else 0)
    use_tf_vabg: cutlass.Constexpr = has_bg or has_alpha_grad
    n_ck_ch: cutlass.Constexpr = 1 + cdim + (3 if return_normals else 0)
    rbox_stride: cutlass.Constexpr = 6 if pinhole_inline else 12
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
        cutlass.Float32, cute.make_layout(2 * chunk_sz * smem_stride), byte_alignment=16
    )
    s_wgrad = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(n_warps * chunk_sz * wgrad_stride), byte_alignment=16
    )
    s_whit_mask = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(n_warps), byte_alignment=16)
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(n_warps), byte_alignment=16)
    # s_bmeta_i: [0]=start, [1]=seg_lo, [4..7]=warp_max
    s_bmeta_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8), byte_alignment=16)
    s_rbox = smem.allocate_tensor(
        cutlass.Float32,
        cute.make_layout(n_warps * rbox_stride if cull else 1),
        byte_alignment=16,
    )
    s_tfva = smem.allocate_tensor(
        cutlass.Float32,
        cute.make_layout(2 * blk_threads if use_tf_vabg else 1),
        byte_alignment=16,
    )

    if not skip_blk:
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
        if tid == 0:
            s_bmeta_i[0] = start
            s_bmeta_i[1] = seg_lo

        bg_sz: cutlass.Constexpr = cdim if has_bg else 1
        bg_reg = cute.make_rmem_tensor(bg_sz, cutlass.Float32)
        bg_acc = cute.make_rmem_tensor(bg_sz, cutlass.Float32)
        if cutlass.const_expr(has_bg):
            for c in cutlass.range_constexpr(cdim):
                bg_reg[c] = backgrounds[img_id * cdim + c]
                bg_acc[c] = cute.Float32(0.0)

        last_a = cute.make_rmem_tensor(2, cutlass.Int32)
        T_a = cute.make_rmem_tensor(2, cutlass.Float32)
        # Collapsed scalar dot(v_rgb, behind_rgb) + dot(v_nor, behind_nor) per pixel.
        bs_a = cute.make_rmem_tensor(2, cutlass.Float32)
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
        vr = cute.make_rmem_tensor((2, cdim), cutlass.Float32)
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
            bs_a[p] = cute.Float32(0.0)
            if cutlass.const_expr(use_tf_vabg):
                s_tfva[p * blk_threads + tid] = cute.Float32(0.0)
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
            if cutlass.const_expr(has_normal_grad):
                vn0_a[p] = cute.Float32(0.0)
                vn1_a[p] = cute.Float32(0.0)
                vn2_a[p] = cute.Float32(0.0)
            if in_img:
                pix_idx = (img_id * height + py) * width + px
                tf = final_t[pix_idx]
                T_a[p] = tf
                cot_mag = cute.Float32(0.0)
                bg_dot = cute.Float32(0.0)
                for c in cutlass.range_constexpr(cdim):
                    g_c = v_rgb[pix_idx * cdim + c]
                    vr[p, c] = g_c
                    cot_mag = cot_mag + cute.abs(g_c)
                    if cutlass.const_expr(has_bg):
                        bg_dot = bg_dot + bg_reg[c] * g_c
                        if is_tile_blk:
                            bg_acc[c] = bg_acc[c] + tf * g_c
                if cutlass.const_expr(has_alpha_grad):
                    v_a = v_alpha[pix_idx]
                    cot_mag = cot_mag + cute.abs(v_a)
                    s_tfva[p * blk_threads + tid] = tf * (v_a - bg_dot)
                elif cutlass.const_expr(has_bg):
                    s_tfva[p * blk_threads + tid] = -tf * bg_dot
                if cutlass.const_expr(has_normal_grad):
                    vn0_v = v_rnor[pix_idx * 3]
                    vn1_v = v_rnor[pix_idx * 3 + 1]
                    vn2_v = v_rnor[pix_idx * 3 + 2]
                    vn0_a[p] = vn0_v
                    vn1_a[p] = vn1_v
                    vn2_a[p] = vn2_v
                    cot_mag = cot_mag + cute.abs(vn0_v) + cute.abs(vn1_v) + cute.abs(vn2_v)
                ray_ok_b = True if cutlass.const_expr(pinhole_inline) else (ray_valid[pix_idx] != 0)
                if tile_enabled and ray_ok_b:
                    if cutlass.const_expr(compute_ray_grad):
                        pix_ok_a[p] = cutlass.Int32(1)
                    raw_ll = last_local_buf[pix_idx]
                    if cot_mag == cute.Float32(0.0):
                        raw_ll = cutlass.Int32(-1)
                    if cutlass.const_expr(split_ckpts > 0):
                        if raw_ll < seg_lo:
                            last_a[p] = cutlass.Int32(-1)
                        elif ck_slot >= 0 and raw_ll >= seg_hi:
                            lpix = (py - ty * 16) * 16 + (px - tx * 16)
                            ck_base = ck_slot * (n_ck_ch * 256) + lpix
                            T_a[p] = ckpt_buf[ck_base]
                            ib_s = cute.Float32(0.0)
                            for c in cutlass.range_constexpr(cdim):
                                out_c = rgb_out[pix_idx * cdim + c]
                                if cutlass.const_expr(has_bg):
                                    out_c = out_c - tf * bg_reg[c]
                                ck_c = ckpt_buf[ck_base + (1 + c) * 256]
                                ib_s = ib_s + (out_c - ck_c) * vr[p, c]
                            if cutlass.const_expr(has_normal_grad and return_normals):
                                ib_s = (
                                    ib_s
                                    + (nor_out[pix_idx * 3] - ckpt_buf[ck_base + (1 + cdim) * 256])
                                    * vn0_a[p]
                                    + (
                                        nor_out[pix_idx * 3 + 1]
                                        - ckpt_buf[ck_base + (2 + cdim) * 256]
                                    )
                                    * vn1_a[p]
                                    + (
                                        nor_out[pix_idx * 3 + 2]
                                        - ckpt_buf[ck_base + (3 + cdim) * 256]
                                    )
                                    * vn2_a[p]
                                )
                            bs_a[p] = ib_s
                            last_a[p] = seg_hi - cutlass.Int32(1)
                        else:
                            last_a[p] = raw_ll
                    else:
                        last_a[p] = raw_ll
                    my_max = cute.max(my_max, last_a[p])
                    if cutlass.const_expr(pinhole_inline):
                        cb = img_id * 16
                        dc0 = (cute.Float32(px) + cute.Float32(0.5) - ray_o[cb + 14]) * ray_o[
                            cb + 12
                        ]
                        dc1 = (cute.Float32(py) + cute.Float32(0.5) - ray_o[cb + 15]) * ray_o[
                            cb + 13
                        ]
                        inv_d = _rsqrt_approx_ftz(dc0 * dc0 + dc1 * dc1 + cute.Float32(1.0))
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

        if cutlass.const_expr(has_bg):
            if is_tile_blk:
                for c in cutlass.range_constexpr(cdim):
                    bg_grad = _warp_sum(bg_acc[c])
                    if lane == 0 and bg_grad != 0.0:
                        _red_add_gpu(g_bg.iterator + img_id * cdim + c, bg_grad)

        if cutlass.const_expr(cull):
            ok0 = last_a[0] >= cutlass.Int32(0)
            ok1 = last_a[1] >= cutlass.Int32(0)
            rd_cx, rd_rx = _warp_axis_box_2(rd0_a[0], ok0, rd0_a[1], ok1)
            rd_cy, rd_ry = _warp_axis_box_2(rd1_a[0], ok0, rd1_a[1], ok1)
            rd_cz, rd_rz = _warp_axis_box_2(rd2_a[0], ok0, rd2_a[1], ok1)
            if lane == 0:
                rb_w = warp * rbox_stride
                s_rbox[rb_w] = rd_cx
                s_rbox[rb_w + 1] = rd_cy
                s_rbox[rb_w + 2] = rd_cz
                s_rbox[rb_w + 3] = rd_rx
                s_rbox[rb_w + 4] = rd_ry
                s_rbox[rb_w + 5] = rd_rz
            if cutlass.const_expr(not pinhole_inline):
                ro_cx, ro_rx = _warp_axis_box_2(ro0_a[0], ok0, ro0_a[1], ok1)
                ro_cy, ro_ry = _warp_axis_box_2(ro1_a[0], ok0, ro1_a[1], ok1)
                ro_cz, ro_rz = _warp_axis_box_2(ro2_a[0], ok0, ro2_a[1], ok1)
                if lane == 0:
                    rb_w = warp * rbox_stride
                    s_rbox[rb_w + 6] = ro_cx
                    s_rbox[rb_w + 7] = ro_cy
                    s_rbox[rb_w + 8] = ro_cz
                    s_rbox[rb_w + 9] = ro_rx
                    s_rbox[rb_w + 10] = ro_ry
                    s_rbox[rb_w + 11] = ro_rz

        warp_max = cute.arch.warp_redux_sync(my_max, "max")
        if lane == 0:
            s_bmeta_i[4 + warp] = warp_max
        if cutlass.const_expr(n_warps == 1):
            block_max = warp_max
        else:
            if lane == 0:
                s_wmax[warp] = warp_max
            cute.arch.sync_threads()
            block_max = cute.max(cute.max(s_wmax[0], s_wmax[1]), cute.max(s_wmax[2], s_wmax[3]))

        chunk_end = block_max + 1
        if chunk_end > s_bmeta_i[1]:
            cur = cutlass.Int32(0)
            seg_lo_0 = s_bmeta_i[1]
            chunk_start = cute.max(seg_lo_0, chunk_end - chunk_sz)
            chunk_len = chunk_end - chunk_start

            if lane < chunk_len:
                fg0 = flatten_ids[s_bmeta_i[0] + chunk_start + lane]
                bg0 = (
                    b_idx * n_gauss_per_batch
                    + (fg0 - (fg0 // n_gauss_per_batch) * n_gauss_per_batch)
                    if fg0 >= 0
                    else cutlass.Int32(0)
                )
                if warp == 0:
                    s_fgid[lane] = fg0
                    s_bgid[lane] = bg0
                if fg0 >= 0:
                    sm_f0 = lane * smem_stride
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

            while chunk_end > s_bmeta_i[1]:
                nxt = cutlass.Int32(1) - cur
                seg_lo_w = s_bmeta_i[1]
                next_end = chunk_start
                has_next = next_end > seg_lo_w
                next_start = cute.max(seg_lo_w, next_end - chunk_sz) if has_next else seg_lo_w
                next_len = next_end - next_start if has_next else cutlass.Int32(0)

                if has_next:
                    nxt_off = nxt * chunk_sz
                    if lane < next_len:
                        fg_n = flatten_ids[s_bmeta_i[0] + next_start + lane]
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
                            sm_fn = (nxt_off + lane) * smem_stride
                            gf_n = fg_n * fwd_stride
                            for v in cutlass.range_constexpr(n_vecs_fwd):
                                if v % n_warps == warp:
                                    _cp_async_16(
                                        s_fwd.iterator + sm_fn + v * 4,
                                        packed_fwd.iterator + gf_n + v * 4,
                                    )
                    cute.arch.cp_async_commit_group()

                cur_off = cur * chunk_sz
                warp_hit_mask = cutlass.Uint32(0)
                w_max_c = s_bmeta_i[4 + warp]
                if chunk_start <= w_max_c:
                    step_l = chunk_start + lane
                    hit_l = False
                    if lane < chunk_len and step_l <= w_max_c:
                        if s_fgid[cur_off + lane] >= 0:
                            if cutlass.const_expr(cull):
                                sj = (cur_off + lane) * smem_stride
                                j00, j01, j02, j10 = _ld_shared_v4_f32(s_fwd.iterator + sj)
                                j11, j12, j20, j21 = _ld_shared_v4_f32(s_fwd.iterator + sj + 4)
                                j22, jv0, jv1, jv2 = _ld_shared_v4_f32(s_fwd.iterator + sj + 8)
                                jop = s_fwd[sj + 12]
                                rb_w = warp * rbox_stride
                                ro_cx_c = (
                                    cute.Float32(0.0)
                                    if cutlass.const_expr(pinhole_inline)
                                    else s_rbox[rb_w + 6]
                                )
                                ro_cy_c = (
                                    cute.Float32(0.0)
                                    if cutlass.const_expr(pinhole_inline)
                                    else s_rbox[rb_w + 7]
                                )
                                ro_cz_c = (
                                    cute.Float32(0.0)
                                    if cutlass.const_expr(pinhole_inline)
                                    else s_rbox[rb_w + 8]
                                )
                                ro_rx_c = (
                                    cute.Float32(0.0)
                                    if cutlass.const_expr(pinhole_inline)
                                    else s_rbox[rb_w + 9]
                                )
                                ro_ry_c = (
                                    cute.Float32(0.0)
                                    if cutlass.const_expr(pinhole_inline)
                                    else s_rbox[rb_w + 10]
                                )
                                ro_rz_c = (
                                    cute.Float32(0.0)
                                    if cutlass.const_expr(pinhole_inline)
                                    else s_rbox[rb_w + 11]
                                )
                                hit_l = _eval3d_reaches_box(
                                    j00,
                                    j01,
                                    j02,
                                    j10,
                                    j11,
                                    j12,
                                    j20,
                                    j21,
                                    j22,
                                    jv0,
                                    jv1,
                                    jv2,
                                    jop,
                                    s_rbox[rb_w],
                                    s_rbox[rb_w + 1],
                                    s_rbox[rb_w + 2],
                                    s_rbox[rb_w + 3],
                                    s_rbox[rb_w + 4],
                                    s_rbox[rb_w + 5],
                                    ro_cx_c,
                                    ro_cy_c,
                                    ro_cz_c,
                                    ro_rx_c,
                                    ro_ry_c,
                                    ro_rz_c,
                                    pinhole_inline,
                                )
                            else:
                                hit_l = True
                    live = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_l))
                    while live != cutlass.Uint32(0):
                        k = _bfind_u32(live)
                        bit_k = cutlass.Uint32(1) << cutlass.Uint32(k)
                        live = live ^ bit_k
                        step = chunk_start + k
                        sb = (cur_off + k) * smem_stride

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
                        fac0 = cute.Float32(0.0)
                        fac1 = cute.Float32(0.0)
                        vg0_0 = cute.Float32(0.0)
                        vg0_1 = cute.Float32(0.0)
                        vg0_2 = cute.Float32(0.0)
                        vg1_0 = cute.Float32(0.0)
                        vg1_1 = cute.Float32(0.0)
                        vg1_2 = cute.Float32(0.0)
                        any_p = False

                        if step <= last_a[0] or step <= last_a[1]:
                            rs00, rs01, rs02, rs10 = _ld_shared_v4_f32(s_fwd.iterator + sb)
                            rs11, rs12, rs20, rs21 = _ld_shared_v4_f32(s_fwd.iterator + sb + 4)
                            rs22, p9, p10, p11 = _ld_shared_v4_f32(s_fwd.iterator + sb + 8)
                            op = s_fwd[sb + 12]

                            for p in cutlass.range_constexpr(2):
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
                                grd_inv = _rsqrt_approx_ftz(
                                    cute.arch.fmax(
                                        grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2,
                                        cute.Float32(1e-16),
                                    )
                                )
                                grd0 = grd_r0 * grd_inv
                                grd1 = grd_r1 * grd_inv
                                grd2 = grd_r2 * grd_inv
                                t_hit = -(grd0 * gro0 + grd1 * gro1 + grd2 * gro2)
                                cx = grd1 * gro2 - grd2 * gro1
                                cy = grd2 * gro0 - grd0 * gro2
                                cz = grd0 * gro1 - grd1 * gro0
                                dist2 = cx * cx + cy * cy + cz * cz
                                vis = _ex2_approx_ftz(cute.Float32(_NEG_HALF_LOG2E) * dist2)
                                raw_a = op * vis
                                alpha = cute.arch.fmin(cute.Float32(MAX_ALPHA), raw_a)
                                if (
                                    step <= last_a[p]
                                    and t_hit >= cute.Float32(0.0)
                                    and alpha >= cute.Float32(ALPHA_THRESHOLD)
                                ):
                                    any_p = True
                                    ra = _rcp_approx_ftz(
                                        cute.arch.fmax(
                                            cute.Float32(MIN_ONE_MINUS_ALPHA),
                                            cute.Float32(1.0) - alpha,
                                        )
                                    )
                                    T_b = T_a[p] * ra
                                    T_a[p] = T_b
                                    fac = alpha * T_b
                                    if cutlass.const_expr(p == 0):
                                        fac0 = fac
                                    else:
                                        fac1 = fac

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
                                        hd = _sqrt_approx(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)

                                    dot_v = cute.Float32(0.0)
                                    if cutlass.const_expr(n_col_stored >= 3):
                                        _, cc0, cc1, cc2 = _ld_shared_v4_f32(
                                            s_fwd.iterator + sb + 12
                                        )
                                        dot_v = cc0 * vr[p, 0] + cc1 * vr[p, 1] + cc2 * vr[p, 2]
                                        if cutlass.const_expr(cdim == 4):
                                            cc3 = (
                                                hd
                                                if cutlass.const_expr(use_hit_distance)
                                                else s_fwd[sb + 16]
                                            )
                                            dot_v = dot_v + cc3 * vr[p, 3]
                                    else:
                                        for c in cutlass.range_constexpr(cdim):
                                            if cutlass.const_expr(
                                                use_hit_distance and c == cdim - 1
                                            ):
                                                dot_v = dot_v + hd * vr[p, c]
                                            else:
                                                dot_v = dot_v + s_fwd[sb + 13 + c] * vr[p, c]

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
                                        dot_v = dot_v + sign_n * (
                                            nr02 * vn0_a[p] + nr12 * vn1_a[p] + nr22 * vn2_a[p]
                                        )
                                        sn_fac = sign_n * fac
                                        avn0 = avn0 + sn_fac * vn0_a[p]
                                        avn1 = avn1 + sn_fac * vn1_a[p]
                                        avn2 = avn2 + sn_fac * vn2_a[p]

                                    tfva_p = (
                                        s_tfva[p * blk_threads + tid]
                                        if cutlass.const_expr(use_tf_vabg)
                                        else cute.Float32(0.0)
                                    )
                                    va_term = (tfva_p - bs_a[p]) * ra + T_b * dot_v
                                    bs_a[p] = bs_a[p] + fac * dot_v

                                    va_m = cutlass.select_(
                                        raw_a <= cute.Float32(MAX_ALPHA),
                                        va_term,
                                        cute.Float32(0.0),
                                    )
                                    g_op = g_op + vis * va_m
                                    neg_ra_va = -raw_a * va_m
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
                                        inv_hd = cutlass.select_(
                                            hd > cute.Float32(1e-12),
                                            v_hd * _rcp_approx_ftz(hd),
                                            cute.Float32(0.0),
                                        )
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
                                    tmp_g0 = v_grd0 - dot_vg * grd0
                                    tmp_g1 = v_grd1 - dot_vg * grd1
                                    tmp_g2 = v_grd2 - dot_vg * grd2
                                    v_grdr0 = tmp_g0 * grd_inv
                                    v_grdr1 = tmp_g1 * grd_inv
                                    v_grdr2 = tmp_g2 * grd_inv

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
                                    if cutlass.const_expr(pinhole_inline):
                                        # v_grdr * grd_r == tmp_g * grd; v_gro * gro deferred!
                                        acc_gs_raw0 = acc_gs_raw0 + tmp_g0 * grd0
                                        acc_gs_raw1 = acc_gs_raw1 + tmp_g1 * grd1
                                        acc_gs_raw2 = acc_gs_raw2 + tmp_g2 * grd2
                                        if cutlass.const_expr(p == 0):
                                            vg0_0 = v_grdr0
                                            vg0_1 = v_grdr1
                                            vg0_2 = v_grdr2
                                        else:
                                            vg1_0 = v_grdr0
                                            vg1_1 = v_grdr1
                                            vg1_2 = v_grdr2
                                    else:
                                        acc_gs_raw0 = acc_gs_raw0 + v_gro0 * gro0 + tmp_g0 * grd0
                                        acc_gs_raw1 = acc_gs_raw1 + v_gro1 * gro1 + tmp_g1 * grd1
                                        acc_gs_raw2 = acc_gs_raw2 + v_gro2 * gro2 + tmp_g2 * grd2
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
                            warp_hit_mask = warp_hit_mask | bit_k
                            if cutlass.const_expr(pinhole_inline):
                                if any_p:
                                    acc_gs_raw0 = acc_gs_raw0 + acc_vgro0 * s_fwd[sb + 9]
                                    acc_gs_raw1 = acc_gs_raw1 + acc_vgro1 * s_fwd[sb + 10]
                                    acc_gs_raw2 = acc_gs_raw2 + acc_vgro2 * s_fwd[sb + 11]
                                avr00 = rd0_a[0] * vg0_0 + rd0_a[1] * vg1_0
                                avr01 = rd0_a[0] * vg0_1 + rd0_a[1] * vg1_1
                                avr02 = rd0_a[0] * vg0_2 + rd0_a[1] * vg1_2
                                avr10 = rd1_a[0] * vg0_0 + rd1_a[1] * vg1_0
                                avr11 = rd1_a[0] * vg0_1 + rd1_a[1] * vg1_1
                                avr12 = rd1_a[0] * vg0_2 + rd1_a[1] * vg1_2
                                avr20 = rd2_a[0] * vg0_0 + rd2_a[1] * vg1_0
                                avr21 = rd2_a[0] * vg0_1 + rd2_a[1] * vg1_1
                                avr22 = rd2_a[0] * vg0_2 + rd2_a[1] * vg1_2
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
                            if (lane & 1) == 0:
                                s_wgrad[wslot * wgrad_stride + (lane >> 1)] = red_a

                            vals_b = []
                            for c in cutlass.range_constexpr(n_col_stored):
                                vals_b.append(fac0 * vr[0, c] + fac1 * vr[1, c])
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

                if lane == 0:
                    s_whit_mask[warp] = warp_hit_mask

                if has_next:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                if lane < chunk_len:
                    bit_l = cutlass.Uint32(1) << cutlass.Uint32(lane)
                    if cutlass.const_expr(n_warps == 1):
                        if (s_whit_mask[0] & bit_l) != cutlass.Uint32(0):
                            fg_out = s_fgid[cur_off + lane]
                            if fg_out >= 0:
                                bg_out = s_bgid[cur_off + lane]
                                w0 = lane * wgrad_stride
                                bb = bg_out * 16
                                if cutlass.const_expr(use_bw_v8):
                                    m0, m1, m2, q_inv, w, x, y, z = _ld_global_v8_f32(
                                        packed_bwd.iterator + bb
                                    )
                                    s0, s1, s2, is0, is1, is2, _, _ = _ld_global_v8_f32(
                                        packed_bwd.iterator + bb + 8
                                    )
                                else:
                                    m0, m1, m2, q_inv = _ld_global_v4_f32(packed_bwd.iterator + bb)
                                    w, x, y, z = _ld_global_v4_f32(packed_bwd.iterator + bb + 4)
                                    s0, s1, s2, is0 = _ld_global_v4_f32(
                                        packed_bwd.iterator + bb + 8
                                    )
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
                                if cutlass.const_expr(use_red_v4):
                                    if (
                                        gq0 != cute.Float32(0.0)
                                        or gq1 != cute.Float32(0.0)
                                        or gq2 != cute.Float32(0.0)
                                        or gq3 != cute.Float32(0.0)
                                    ):
                                        _red_add_gpu_v4(
                                            g_quats.iterator + bg_out * 4, gq0, gq1, gq2, gq3
                                        )
                                else:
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
                        h0 = cutlass.Int32(s_whit_mask[0] & bit_l)
                        h1 = cutlass.Int32(s_whit_mask[1] & bit_l)
                        h2 = cutlass.Int32(s_whit_mask[2] & bit_l)
                        h3 = cutlass.Int32(s_whit_mask[3] & bit_l)
                        if (h0 | h1 | h2 | h3) != cutlass.Int32(0):
                            fg_out = s_fgid[cur_off + lane]
                            if fg_out >= 0:
                                bg_out = s_bgid[cur_off + lane]
                                w0 = lane * wgrad_stride
                                w1 = (chunk_sz + lane) * wgrad_stride
                                w2 = (2 * chunk_sz + lane) * wgrad_stride
                                w3 = (3 * chunk_sz + lane) * wgrad_stride
                                bb = bg_out * 16
                                if warp == 0:
                                    is0 = packed_bwd[bb + 11]
                                    is1, is2 = _ld_global_v2_f32(packed_bwd.iterator + bb + 12)
                                    if cutlass.const_expr(pinhole_inline):
                                        if cutlass.const_expr(use_bw_v8):
                                            m0, m1, m2, q_inv, w, x, y, z = _ld_global_v8_f32(
                                                packed_bwd.iterator + bb
                                            )
                                        else:
                                            m0, m1, m2, q_inv = _ld_global_v4_f32(
                                                packed_bwd.iterator + bb
                                            )
                                            w, x, y, z = _ld_global_v4_f32(
                                                packed_bwd.iterator + bb + 4
                                            )
                                        cb = img_id * 16
                                        dm0 = ray_o[cb] - m0
                                        dm1 = ray_o[cb + 1] - m1
                                        dm2 = ray_o[cb + 2] - m2
                                        vrtd0 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 0, h0, h1, h2, h3
                                            )
                                            * is0
                                        )
                                        vrtd1 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 1, h0, h1, h2, h3
                                            )
                                            * is1
                                        )
                                        vrtd2 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 2, h0, h1, h2, h3
                                            )
                                            * is2
                                        )
                                        vr00 = (
                                            dm0 * vrtd0
                                            + _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 6, h0, h1, h2, h3
                                            )
                                            * is0
                                        )
                                        vr01 = (
                                            dm0 * vrtd1
                                            + _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 7, h0, h1, h2, h3
                                            )
                                            * is1
                                        )
                                        vr02 = (
                                            dm0 * vrtd2
                                            + _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 8, h0, h1, h2, h3
                                            )
                                            * is2
                                        )
                                        vr10 = (
                                            dm1 * vrtd0
                                            + _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 9, h0, h1, h2, h3
                                            )
                                            * is0
                                        )
                                        vr11 = (
                                            dm1 * vrtd1
                                            + _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 10, h0, h1, h2, h3
                                            )
                                            * is1
                                        )
                                        vr12 = (
                                            dm1 * vrtd2
                                            + _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 11, h0, h1, h2, h3
                                            )
                                            * is2
                                        )
                                        vr20 = (
                                            dm2 * vrtd0
                                            + _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 12, h0, h1, h2, h3
                                            )
                                            * is0
                                        )
                                        vr21 = (
                                            dm2 * vrtd1
                                            + _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 13, h0, h1, h2, h3
                                            )
                                            * is1
                                        )
                                        vr22 = (
                                            dm2 * vrtd2
                                            + _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 14, h0, h1, h2, h3
                                            )
                                            * is2
                                        )
                                    else:
                                        w, x, y, z = _ld_global_v4_f32(packed_bwd.iterator + bb + 4)
                                        q_inv = packed_bwd[bb + 3]
                                        vr00 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 6, h0, h1, h2, h3
                                            )
                                            * is0
                                        )
                                        vr01 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 7, h0, h1, h2, h3
                                            )
                                            * is1
                                        )
                                        vr02 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 8, h0, h1, h2, h3
                                            )
                                            * is2
                                        )
                                        vr10 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 9, h0, h1, h2, h3
                                            )
                                            * is0
                                        )
                                        vr11 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 10, h0, h1, h2, h3
                                            )
                                            * is1
                                        )
                                        vr12 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 11, h0, h1, h2, h3
                                            )
                                            * is2
                                        )
                                        vr20 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 12, h0, h1, h2, h3
                                            )
                                            * is0
                                        )
                                        vr21 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 13, h0, h1, h2, h3
                                            )
                                            * is1
                                        )
                                        vr22 = (
                                            _sum_4w_field(
                                                s_wgrad, w0, w1, w2, w3, 14, h0, h1, h2, h3
                                            )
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
                                    gq0 = (vw - dot_vq * w) * q_inv
                                    gq1 = (vx - dot_vq * x) * q_inv
                                    gq2 = (vy - dot_vq * y) * q_inv
                                    gq3 = (vz - dot_vq * z) * q_inv
                                    if cutlass.const_expr(use_red_v4):
                                        if (
                                            gq0 != cute.Float32(0.0)
                                            or gq1 != cute.Float32(0.0)
                                            or gq2 != cute.Float32(0.0)
                                            or gq3 != cute.Float32(0.0)
                                        ):
                                            _red_add_gpu_v4(
                                                g_quats.iterator + bg_out * 4, gq0, gq1, gq2, gq3
                                            )
                                    else:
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
                                    if cutlass.const_expr(use_bw_v8):
                                        s0, s1, s2, is0, is1, is2, _, _ = _ld_global_v8_f32(
                                            packed_bwd.iterator + bb + 8
                                        )
                                    else:
                                        s0, s1, s2, is0 = _ld_global_v4_f32(
                                            packed_bwd.iterator + bb + 8
                                        )
                                        is1, is2 = _ld_global_v2_f32(packed_bwd.iterator + bb + 12)
                                    ghd0 = (
                                        _sum_4w_field(
                                            s_wgrad, w0, w1, w2, w3, hd_off, h0, h1, h2, h3
                                        )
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
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 3, h0, h1, h2, h3)
                                        * is0
                                        if s0 > cute.Float32(1e-8)
                                        else cute.Float32(0.0)
                                    )
                                    gs1 = ghd1 - (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 4, h0, h1, h2, h3)
                                        * is1
                                        if s1 > cute.Float32(1e-8)
                                        else cute.Float32(0.0)
                                    )
                                    gs2 = ghd2 - (
                                        _sum_4w_field(s_wgrad, w0, w1, w2, w3, 5, h0, h1, h2, h3)
                                        * is2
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
                        inv_d = _rsqrt_approx_ftz(u0 * u0 + u1 * u1 + cute.Float32(1.0))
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
