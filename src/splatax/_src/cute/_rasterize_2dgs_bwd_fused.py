# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL fused 2DGS backward rasterization kernel."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

from ..constants import ALPHA_THRESHOLD, FILTER_INV_SQUARE_2DGS, MAX_ALPHA, MIN_ONE_MINUS_ALPHA
from . import half2
from ._common import (
    _NEG_LOG2E,
    _bfind_u32,
    _cp_async_16,
    _ex2_approx_ftz,
    _f32_as_i32,
    _flush_4w_field,
    _ld_shared_v4_f32,
    _red_add_gpu,
    _sum_4w_field,
    _warp_sum,
)
from ._rasterize_2dgs_fwd import (
    _BWD_SPLIT_STRIDE_2DGS,
    _2dgs_reaches_rect_with_s2,
    _2dgs_s2_hi,
    _compute_cofactors_to_smem_v4,
)


@cute.kernel
def _backward_2dgs_fused_kernel(
    packed_attrs: cute.Tensor,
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
    tile_order: cute.Tensor,
    ckpt_cnt: cute.Tensor,
    ckpt_meta: cute.Tensor,
    ckpt_buf: cute.Tensor,
    tile_lseg: cute.Tensor,
    rgb_out: cute.Tensor,
    nor_out: cute.Tensor,
    dist_out: cute.Tensor,
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_dep: cute.Tensor,
    g_bg: cute.Tensor,
    n_images: int,
    width: int,
    height: int,
    tiles_x: int,
    tiles_y: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    distloss: cutlass.Constexpr,
    absgrad: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    has_normal_grad: cutlass.Constexpr = True,
    has_alpha_grad: cutlass.Constexpr = True,
    use_lpt: cutlass.Constexpr = False,
    cull: cutlass.Constexpr = True,
    has_compact_vis: cutlass.Constexpr = False,
    gid_slot: cutlass.Constexpr = -1,
    has_dep_split: cutlass.Constexpr = False,
    split_ckpts: cutlass.Constexpr = 0,
    split_stride: cutlass.Constexpr = _BWD_SPLIT_STRIDE_2DGS,
    ckpt_has_nor: cutlass.Constexpr = True,
    ckpt_has_dist: cutlass.Constexpr = False,
):
    """4-warp 2-pixel/lane 16x16 2DGS bwd: 256-row Split-K + scalar back-dot + v4 SMEM cofactors."""
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    n_tiles = n_images * tiles_x * tiles_y

    tile_global = bid
    is_tile_blk = True
    seg_lo = cutlass.Int32(0)
    seg_hi = cutlass.Int32(1 << 30)
    ck_slot = cutlass.Int32(-1)
    skip_blk = False
    if cutlass.const_expr(split_ckpts > 0):
        is_tile_blk = bid < n_tiles
        if is_tile_blk:
            if cutlass.const_expr(use_lpt):
                tile_global = cutlass.Int32(tile_order[bid])
            seg_lo = cutlass.Int32(tile_lseg[tile_global])
        else:
            ci = bid - n_tiles
            if ci < cute.min(cutlass.Int32(ckpt_cnt[0]), cutlass.Int32(split_ckpts)):
                tile_global = cutlass.Int32(ckpt_meta[ci * 2])
                seg_hi = cutlass.Int32(ckpt_meta[ci * 2 + 1])
                seg_lo = seg_hi - split_stride
                ck_slot = ci
            else:
                skip_blk = True
    elif cutlass.const_expr(use_lpt):
        tile_global = cutlass.Int32(tile_order[bid])

    chunk_sz: cutlass.Constexpr = 32
    cof_stride: cutlass.Constexpr = 12
    n_vecs: cutlass.Constexpr = aos_stride // 4
    n_ck_ch: cutlass.Constexpr = 1 + cdim + (3 if ckpt_has_nor else 0) + (1 if ckpt_has_dist else 0)
    # Core fields: [g_mx, g_my, g_op, gm[0..8], gc[0..cdim-1]] = 12 + cdim
    dx_off: cutlass.Constexpr = 12 + cdim
    nor_off: cutlass.Constexpr = dx_off + (2 if absgrad else 0)
    n_fields: cutlass.Constexpr = nor_off + (3 if has_normal_grad else 0)
    wgrad_stride: cutlass.Constexpr = n_fields | 1
    need_tf_vabg: cutlass.Constexpr = has_bg or has_alpha_grad

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * chunk_sz), byte_alignment=16)
    s_aos = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(2 * chunk_sz * aos_stride), byte_alignment=16
    )
    s_cof = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(chunk_sz * cof_stride), byte_alignment=16
    )
    s_wgrad = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(4 * chunk_sz * wgrad_stride), byte_alignment=16
    )
    s_whit_mask = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(4), byte_alignment=16)
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4), byte_alignment=16)
    # Block/warp metadata in SMEM to keep live register pressure low across the inner loop.
    s_bmeta_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout(16), byte_alignment=16)
    s_bmeta_f = smem.allocate_tensor(cutlass.Float32, cute.make_layout(8), byte_alignment=16)
    s_tfva = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(256 if need_tf_vabg else 1), byte_alignment=16
    )

    if not skip_blk:
        num_tiles_per_img = tiles_x * tiles_y
        img_id = tile_global // num_tiles_per_img
        tile_local = tile_global - img_id * num_tiles_per_img
        ty = tile_local // tiles_x
        tx = tile_local - ty * tiles_x

        tile_enabled = True
        if cutlass.const_expr(has_mask):
            tile_enabled = masks[tile_global] != 0

        start = cutlass.Int32(offsets[tile_global])
        wx_base = tx * 16 + (warp & 1) * 8
        wy_base = ty * 16 + (warp >> 1) * 8
        if tid == 0:
            s_bmeta_i[0] = start
            s_bmeta_i[1] = seg_lo
        if lane == 0:
            s_bmeta_f[warp] = cute.Float32(wx_base) + cute.Float32(4.0)
            s_bmeta_f[4 + warp] = cute.Float32(wy_base) + cute.Float32(4.0)

        bg_sz: cutlass.Constexpr = cdim if has_bg else 1
        bg_reg = cute.make_rmem_tensor(bg_sz, cutlass.Float32)
        bg_acc = cute.make_rmem_tensor(bg_sz, cutlass.Float32)
        if cutlass.const_expr(has_bg):
            for c in cutlass.range_constexpr(cdim):
                bg_reg[c] = backgrounds[img_id * cdim + c]
                bg_acc[c] = cute.Float32(0.0)

        px = wx_base + (lane & 7)
        py0 = wy_base + (lane >> 3) * 2
        px_f = cute.Float32(px) + cute.Float32(0.5)
        py0_f = cute.Float32(py0) + cute.Float32(0.5)

        last_a = cute.make_rmem_tensor(2, cutlass.Int32)
        T_a = cute.make_rmem_tensor(2, cutlass.Float32)
        # Collapsed scalar dot(v_rgb, behind_rgb) + dot(v_nor, behind_nor) per pixel (-12 live regs).
        bs_a = cute.make_rmem_tensor(2, cutlass.Float32)
        n_sz: cutlass.Constexpr = 2 if has_normal_grad else 1
        vn0_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
        vn1_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
        vn2_a = cute.make_rmem_tensor(n_sz, cutlass.Float32)
        vr = cute.make_rmem_tensor((2, cdim), cutlass.Float32)
        d_sz: cutlass.Constexpr = 2 if distloss else 1
        awz_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
        vd_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
        sw_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
        swz_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)
        bd_a = cute.make_rmem_tensor(d_sz, cutlass.Float32)

        my_max = cutlass.Int32(-1)
        for p in cutlass.range_constexpr(2):
            py = py0 + p
            bs_a[p] = cute.Float32(0.0)
            if cutlass.const_expr(distloss):
                sw_a[p] = cute.Float32(0.0)
                swz_a[p] = cute.Float32(0.0)
                bd_a[p] = cute.Float32(0.0)
            if px < width and py < height:
                pix_idx = (img_id * height + py) * width + px
                raw_ll = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
                tf = final_t[pix_idx]
                T_a[p] = tf
                cot_mag = cute.Float32(0.0)
                if cutlass.const_expr(has_normal_grad):
                    vn0_v = v_rnor[pix_idx * 3]
                    vn1_v = v_rnor[pix_idx * 3 + 1]
                    vn2_v = v_rnor[pix_idx * 3 + 2]
                    vn0_a[p] = vn0_v
                    vn1_a[p] = vn1_v
                    vn2_a[p] = vn2_v
                    cot_mag = cot_mag + cute.abs(vn0_v) + cute.abs(vn1_v) + cute.abs(vn2_v)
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
                    va_v = v_alpha[pix_idx]
                    cot_mag = cot_mag + cute.abs(va_v)
                    s_tfva[p * 128 + tid] = tf * (va_v - bg_dot)
                elif cutlass.const_expr(has_bg):
                    s_tfva[p * 128 + tid] = -tf * bg_dot
                if cutlass.const_expr(distloss):
                    awz_a[p] = accum_wz_buf[pix_idx]
                    vd_v = v_dist[pix_idx]
                    vd_a[p] = vd_v
                    cot_mag = cot_mag + cute.abs(vd_v)
                if cot_mag == cute.Float32(0.0):
                    raw_ll = cutlass.Int32(-1)
                if cutlass.const_expr(split_ckpts > 0):
                    if raw_ll < seg_lo:
                        last_a[p] = cutlass.Int32(-1)
                    elif ck_slot >= 0 and raw_ll >= seg_hi:
                        lpix = (py - ty * 16) * 16 + (px - tx * 16)
                        ck_base = ck_slot * (n_ck_ch * 256) + lpix
                        ck_t = ckpt_buf[ck_base]
                        T_a[p] = ck_t
                        ib_s = cute.Float32(0.0)
                        pwz = cute.Float32(0.0)
                        for c in cutlass.range_constexpr(cdim):
                            out_c = rgb_out[pix_idx * cdim + c]
                            if cutlass.const_expr(has_bg):
                                out_c = out_c - tf * bg_reg[c]
                            ck_c = ckpt_buf[ck_base + (1 + c) * 256]
                            ib_s = ib_s + (out_c - ck_c) * vr[p, c]
                            if cutlass.const_expr(distloss and c == cdim - 1):
                                pwz = ck_c
                        if cutlass.const_expr(has_normal_grad and ckpt_has_nor):
                            ib_s = (
                                ib_s
                                + (nor_out[pix_idx * 3] - ckpt_buf[ck_base + (1 + cdim) * 256])
                                * vn0_a[p]
                                + (nor_out[pix_idx * 3 + 1] - ckpt_buf[ck_base + (2 + cdim) * 256])
                                * vn1_a[p]
                                + (nor_out[pix_idx * 3 + 2] - ckpt_buf[ck_base + (3 + cdim) * 256])
                                * vn2_a[p]
                            )
                        bs_a[p] = ib_s
                        if cutlass.const_expr(distloss and ckpt_has_dist):
                            ck_dist = ckpt_buf[ck_base + (n_ck_ch - 1) * 256]
                            isw = ck_t - tf
                            iswz = awz_a[p] - pwz
                            pw = cute.Float32(1.0) - ck_t
                            cross = pw * iswz - pwz * isw
                            od = dist_out[pix_idx]
                            sw_a[p] = isw
                            swz_a[p] = iswz
                            bd_a[p] = cute.Float32(2.0) * ((od - ck_dist) - cross)
                        last_a[p] = seg_hi - cutlass.Int32(1)
                    else:
                        last_a[p] = raw_ll
                else:
                    last_a[p] = raw_ll
                my_max = cute.max(my_max, last_a[p])
            else:
                last_a[p] = cutlass.Int32(-1)
                T_a[p] = cute.Float32(1.0)
                if cutlass.const_expr(need_tf_vabg):
                    s_tfva[p * 128 + tid] = cute.Float32(0.0)
                if cutlass.const_expr(has_normal_grad):
                    vn0_a[p] = cute.Float32(0.0)
                    vn1_a[p] = cute.Float32(0.0)
                    vn2_a[p] = cute.Float32(0.0)
                for c in cutlass.range_constexpr(cdim):
                    vr[p, c] = cute.Float32(0.0)
                if cutlass.const_expr(distloss):
                    awz_a[p] = cute.Float32(0.0)
                    vd_a[p] = cute.Float32(0.0)

        if cutlass.const_expr(has_bg):
            if is_tile_blk:
                for c in cutlass.range_constexpr(cdim):
                    bg_grad = _warp_sum(bg_acc[c])
                    if lane == 0 and bg_grad != 0.0:
                        _red_add_gpu(g_bg.iterator + img_id * cdim + c, bg_grad)

        warp_max = cute.arch.warp_redux_sync(my_max, "max")
        top_max = cute.arch.warp_redux_sync(
            cutlass.select_(lane < 16, my_max, cutlass.Int32(-1)), "max"
        )
        bot_max = cute.arch.warp_redux_sync(
            cutlass.select_(lane >= 16, my_max, cutlass.Int32(-1)), "max"
        )
        if lane == 0:
            s_wmax[warp] = warp_max
            s_bmeta_i[4 + warp] = top_max
            s_bmeta_i[8 + warp] = bot_max
            s_bmeta_i[12 + warp] = warp_max
        cute.arch.sync_threads()
        block_max = cute.max(cute.max(s_wmax[0], s_wmax[1]), cute.max(s_wmax[2], s_wmax[3]))

        gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)
        gm = cute.make_rmem_tensor(9 if absgrad else 1, cutlass.Float32)

        chunk_end = block_max + 1
        if chunk_end > s_bmeta_i[1]:
            cur = cutlass.Int32(0)
            chunk_start = cute.max(s_bmeta_i[1], chunk_end - chunk_sz)
            chunk_len = chunk_end - chunk_start

            if lane < chunk_len:
                g0 = flatten_ids[s_bmeta_i[0] + chunk_start + lane]
                if warp == 0:
                    s_gid[lane] = g0
                if g0 >= 0:
                    sm0 = lane * aos_stride
                    gm0 = g0 * aos_stride
                    _cp_async_16(
                        s_aos.iterator + sm0 + warp * 4,
                        packed_attrs.iterator + gm0 + warp * 4,
                    )
                    if cutlass.const_expr(n_vecs > 4):
                        if warp == 0:
                            _cp_async_16(
                                s_aos.iterator + sm0 + 16,
                                packed_attrs.iterator + gm0 + 16,
                            )
            cute.arch.cp_async_commit_group()
            cute.arch.cp_async_wait_group(0)
            cute.arch.sync_threads()

            while chunk_end > s_bmeta_i[1]:
                nxt = cutlass.Int32(1) - cur
                cur_off = cur * chunk_sz
                seg_lo_w = s_bmeta_i[1]
                next_end = chunk_start
                has_next = next_end > seg_lo_w
                next_start = cute.max(seg_lo_w, next_end - chunk_sz) if has_next else seg_lo_w
                next_len = next_end - next_start if has_next else cutlass.Int32(0)

                # Single cofactor compute site at loop top (overlaps Warp 0 with prev flush).
                if tid < chunk_len:
                    if s_gid[cur_off + tid] >= 0:
                        _compute_cofactors_to_smem_v4(
                            s_aos, (cur_off + tid) * aos_stride, s_cof, tid * cof_stride
                        )
                cute.arch.sync_threads()

                if has_next:
                    nxt_off = nxt * chunk_sz
                    if lane < next_len:
                        g_n = flatten_ids[s_bmeta_i[0] + next_start + lane]
                        if warp == 0:
                            s_gid[nxt_off + lane] = g_n
                        if g_n >= 0:
                            sm_n = (nxt_off + lane) * aos_stride
                            gm_n = g_n * aos_stride
                            _cp_async_16(
                                s_aos.iterator + sm_n + warp * 4,
                                packed_attrs.iterator + gm_n + warp * 4,
                            )
                            if cutlass.const_expr(n_vecs > 4):
                                if warp == 0:
                                    _cp_async_16(
                                        s_aos.iterator + sm_n + 16,
                                        packed_attrs.iterator + gm_n + 16,
                                    )
                    cute.arch.cp_async_commit_group()

                warp_hit_mask = cutlass.Uint32(0)
                w_max_c = s_bmeta_i[12 + warp]
                if chunk_start <= w_max_c:
                    step_l = chunk_start + lane
                    live_t = cutlass.Uint32(0)
                    live_b = cutlass.Uint32(0)
                    h_i = cutlass.Int32(0)
                    while h_i < cutlass.Int32(2):
                        h_max_c = s_bmeta_i[4 + warp] if h_i == 0 else s_bmeta_i[8 + warp]
                        hit_h = False
                        if lane < chunk_len and step_l <= h_max_c:
                            if s_gid[cur_off + lane] >= 0:
                                if cutlass.const_expr(cull):
                                    sj = (cur_off + lane) * aos_stride
                                    cj = lane * cof_stride
                                    jc00, jc01, jc02, jc10 = _ld_shared_v4_f32(s_cof.iterator + cj)
                                    jc11, jc12, jc20, jc21 = _ld_shared_v4_f32(
                                        s_cof.iterator + cj + 4
                                    )
                                    jc22 = s_cof[cj + 8]
                                    _, jmx, jmy, jop = _ld_shared_v4_f32(s_aos.iterator + sj + 8)
                                    rcx = s_bmeta_f[warp]
                                    rcy = s_bmeta_f[4 + warp] + (
                                        cute.Float32(-2.0) if h_i == 0 else cute.Float32(2.0)
                                    )
                                    hit_h = _2dgs_reaches_rect_with_s2(
                                        jc00,
                                        jc01,
                                        jc02,
                                        jc10,
                                        jc11,
                                        jc12,
                                        jc20,
                                        jc21,
                                        jc22,
                                        jmx,
                                        jmy,
                                        _2dgs_s2_hi(jop),
                                        rcx,
                                        rcy,
                                        3.5,
                                        1.5,
                                    )
                                else:
                                    hit_h = True
                        m_h = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_h))
                        if h_i == 0:
                            live_t = m_h
                        else:
                            live_b = m_h
                        h_i += 1
                    mine = cutlass.select_(lane >= 16, live_b, live_t)
                    live = live_t | live_b
                    while live != cutlass.Uint32(0):
                        k = _bfind_u32(live)
                        bit_k = cutlass.Uint32(1) << cutlass.Uint32(k)
                        live = live ^ bit_k
                        step = chunk_start + k
                        if cutlass.const_expr(absgrad):
                            for m_i in cutlass.range_constexpr(9):
                                gm[m_i] = cute.Float32(0.0)
                        fac0 = cute.Float32(0.0)
                        fac1 = cute.Float32(0.0)
                        g_dep_ex = cute.Float32(0.0)
                        sz0 = cute.Float32(0.0)
                        sz1 = cute.Float32(0.0)
                        sz2 = cute.Float32(0.0)
                        v1x = cute.Float32(0.0)
                        v1y = cute.Float32(0.0)
                        v1z = cute.Float32(0.0)
                        any_3d = False
                        g_mx = cute.Float32(0.0)
                        g_my = cute.Float32(0.0)
                        g_dx = cute.Float32(0.0)
                        g_dy = cute.Float32(0.0)
                        g_op = cute.Float32(0.0)
                        any_p = False
                        sb = (cur_off + k) * aos_stride

                        if (mine & bit_k) != cutlass.Uint32(0) and (
                            step <= last_a[0] or step <= last_a[1]
                        ):
                            cb = k * cof_stride
                            c00, c01, c02, c10 = _ld_shared_v4_f32(s_cof.iterator + cb)
                            c11, c12, c20, c21 = _ld_shared_v4_f32(s_cof.iterator + cb + 4)
                            c22 = s_cof[cb + 8]
                            _, mx, my, op = _ld_shared_v4_f32(s_aos.iterator + sb + 8)
                            dx = mx - px_f
                            dx2 = dx * dx
                            dy0 = my - py0_f

                            zx0 = c00 + dx * c10 - dy0 * c20
                            zy0 = c01 + dx * c11 - dy0 * c21
                            zz0 = c02 + dx * c12 - dy0 * c22

                            for p in cutlass.range_constexpr(2):
                                if step <= last_a[p]:
                                    py_f = py0_f + cute.Float32(float(p))
                                    zx = zx0 if cutlass.const_expr(p == 0) else (zx0 + c20)
                                    zy = zy0 if cutlass.const_expr(p == 0) else (zy0 + c21)
                                    zz = zz0 if cutlass.const_expr(p == 0) else (zz0 + c22)
                                    if cute.abs(zz) > cute.Float32(1e-12):
                                        inv_zz = cute.arch.rcp_approx(zz)
                                        u = zx * inv_zz
                                        v = zy * inv_zz
                                        gw_3d = u * u + v * v
                                        dy = (
                                            dy0
                                            if cutlass.const_expr(p == 0)
                                            else (dy0 - cute.Float32(1.0))
                                        )
                                        gw_2d = cute.Float32(FILTER_INV_SQUARE_2DGS) * (
                                            dx2 + dy * dy
                                        )
                                        use_3d = gw_3d <= gw_2d
                                        min_gw = gw_3d if use_3d else gw_2d
                                        if min_gw >= cute.Float32(0.0):
                                            vis = _ex2_approx_ftz(
                                                cute.Float32(0.5 * _NEG_LOG2E) * min_gw
                                            )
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
                                                if cutlass.const_expr(p == 0):
                                                    fac0 = fac
                                                else:
                                                    fac1 = fac
                                                va_term = (
                                                    s_tfva[p * 128 + tid] * ra
                                                    if cutlass.const_expr(need_tf_vabg)
                                                    else cute.Float32(0.0)
                                                )
                                                nor0, nor1, nor2, cc0 = _ld_shared_v4_f32(
                                                    s_aos.iterator + sb + 12
                                                )
                                                dot_c = cc0 * vr[p, 0]
                                                z_g = cc0
                                                if cutlass.const_expr(
                                                    cdim >= 2 and aos_stride == 20
                                                ):
                                                    cc1, cc2, cc3, _ = _ld_shared_v4_f32(
                                                        s_aos.iterator + sb + 16
                                                    )
                                                    dot_c = dot_c + cc1 * vr[p, 1]
                                                    if cutlass.const_expr(cdim == 2):
                                                        z_g = cc1
                                                    if cutlass.const_expr(cdim >= 3):
                                                        dot_c = dot_c + cc2 * vr[p, 2]
                                                        if cutlass.const_expr(cdim == 3):
                                                            z_g = cc2
                                                    if cutlass.const_expr(cdim >= 4):
                                                        dot_c = dot_c + cc3 * vr[p, 3]
                                                        if cutlass.const_expr(cdim == 4):
                                                            z_g = cc3
                                                else:
                                                    for c in cutlass.range_constexpr(1, cdim):
                                                        cc = s_aos[sb + 15 + c]
                                                        dot_c = dot_c + cc * vr[p, c]
                                                        if cutlass.const_expr(c == cdim - 1):
                                                            z_g = cc
                                                if cutlass.const_expr(has_normal_grad):
                                                    dot_c = (
                                                        dot_c
                                                        + nor0 * vn0_a[p]
                                                        + nor1 * vn1_a[p]
                                                        + nor2 * vn2_a[p]
                                                    )
                                                va_term = va_term + (dot_c * T_b - bs_a[p] * ra)
                                                bs_a[p] = bs_a[p] + dot_c * fac

                                                if cutlass.const_expr(distloss):
                                                    pref_w = cute.Float32(1.0) - T_b
                                                    pref_wz = awz_a[p] - swz_a[p] - fac * z_g
                                                    dD_dw = cute.Float32(2.0) * (
                                                        z_g * pref_w
                                                        - pref_wz
                                                        + swz_a[p]
                                                        - z_g * sw_a[p]
                                                    )
                                                    dD_dz = (
                                                        cute.Float32(2.0) * fac * (pref_w - sw_a[p])
                                                    )
                                                    va_term = va_term + vd_a[p] * (
                                                        T_b * dD_dw - ra * bd_a[p]
                                                    )
                                                    g_dep_ex = g_dep_ex + vd_a[p] * dD_dz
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
                                                        if cutlass.const_expr(absgrad):
                                                            m00, m01, m02, m10 = _ld_shared_v4_f32(
                                                                s_aos.iterator + sb
                                                            )
                                                            m11, m12, m20, m21 = _ld_shared_v4_f32(
                                                                s_aos.iterator + sb + 4
                                                            )
                                                            m22 = s_aos[sb + 8]
                                                            hu0 = px_f * m20 - m00
                                                            hu1 = px_f * m21 - m01
                                                            hu2 = px_f * m22 - m02
                                                            hv0 = py_f * m20 - m10
                                                            hv1 = py_f * m21 - m11
                                                            hv2 = py_f * m22 - m12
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
                                                            gm[6] = (
                                                                gm[6] + px_f * v_hu0 + py_f * v_hv0
                                                            )
                                                            gm[7] = (
                                                                gm[7] + px_f * v_hu1 + py_f * v_hv1
                                                            )
                                                            gm[8] = (
                                                                gm[8] + px_f * v_hu2 + py_f * v_hv2
                                                            )
                                                            g_dx = g_dx + cute.abs(v_hu2 * m22)
                                                            g_dy = g_dy + cute.abs(v_hv2 * m22)
                                                        else:
                                                            any_3d = True
                                                            sz0 = sz0 + v_zx
                                                            sz1 = sz1 + v_zy
                                                            sz2 = sz2 + v_zz
                                                            if cutlass.const_expr(p == 1):
                                                                v1x = v_zx
                                                                v1y = v_zy
                                                                v1z = v_zz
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

                        if cute.arch.vote_any_sync(any_p):
                            warp_hit_mask = warp_hit_mask | bit_k
                            for c in cutlass.range_constexpr(cdim):
                                gc_local[c] = fac0 * vr[0, c] + fac1 * vr[1, c]
                            if cutlass.const_expr(distloss):
                                gc_local[cdim - 1] = gc_local[cdim - 1] + g_dep_ex
                            gn0 = cute.Float32(0.0)
                            gn1 = cute.Float32(0.0)
                            gn2 = cute.Float32(0.0)
                            if cutlass.const_expr(has_normal_grad):
                                gn0 = fac0 * vn0_a[0] + fac1 * vn0_a[1]
                                gn1 = fac0 * vn1_a[0] + fac1 * vn1_a[1]
                                gn2 = fac0 * vn2_a[0] + fac1 * vn2_a[1]
                            if cutlass.const_expr(absgrad):
                                gm0, gm1, gm2 = gm[0], gm[1], gm[2]
                                gm3, gm4, gm5 = gm[3], gm[4], gm[5]
                                gm6, gm7, gm8 = gm[6], gm[7], gm[8]
                            else:
                                gm0 = cute.Float32(0.0)
                                gm1 = cute.Float32(0.0)
                                gm2 = cute.Float32(0.0)
                                gm3 = cute.Float32(0.0)
                                gm4 = cute.Float32(0.0)
                                gm5 = cute.Float32(0.0)
                                gm6 = cute.Float32(0.0)
                                gm7 = cute.Float32(0.0)
                                gm8 = cute.Float32(0.0)
                                if any_3d:
                                    m00, m01, m02, m10 = _ld_shared_v4_f32(s_aos.iterator + sb)
                                    m11, m12, m20, m21 = _ld_shared_v4_f32(s_aos.iterator + sb + 4)
                                    m22 = s_aos[sb + 8]
                                    hu0 = px_f * m20 - m00
                                    hu1 = px_f * m21 - m01
                                    hu2 = px_f * m22 - m02
                                    sy0 = py0_f * sz0 + v1x
                                    sy1 = py0_f * sz1 + v1y
                                    sy2 = py0_f * sz2 + v1z
                                    vhu0 = (m21 * sy2 - m22 * sy1) - (m11 * sz2 - m12 * sz1)
                                    vhu1 = (m22 * sy0 - m20 * sy2) - (m12 * sz0 - m10 * sz2)
                                    vhu2 = (m20 * sy1 - m21 * sy0) - (m10 * sz1 - m11 * sz0)
                                    vhv0 = sz1 * hu2 - sz2 * hu1
                                    vhv1 = sz2 * hu0 - sz0 * hu2
                                    vhv2 = sz0 * hu1 - sz1 * hu0
                                    gm0 = -vhu0
                                    gm1 = -vhu1
                                    gm2 = -vhu2
                                    gm3 = -vhv0
                                    gm4 = -vhv1
                                    gm5 = -vhv2
                                    gm6 = px_f * vhu0 + (sy1 * hu2 - sy2 * hu1)
                                    gm7 = px_f * vhu1 + (sy2 * hu0 - sy0 * hu2)
                                    gm8 = px_f * vhu2 + (sy0 * hu1 - sy1 * hu0)
                            all_vals = [
                                g_mx,
                                g_my,
                                g_op,
                                gm0,
                                gm1,
                                gm2,
                                gm3,
                                gm4,
                                gm5,
                                gm6,
                                gm7,
                                gm8,
                            ]
                            for c in cutlass.range_constexpr(cdim):
                                all_vals.append(gc_local[c])
                            if cutlass.const_expr(absgrad):
                                all_vals.append(g_dx)
                                all_vals.append(g_dy)
                            if cutlass.const_expr(has_normal_grad):
                                all_vals.append(gn0)
                                all_vals.append(gn1)
                                all_vals.append(gn2)

                            vals_a = all_vals[:16]
                            for _ in cutlass.range_constexpr(len(vals_a), 16):
                                vals_a.append(cute.Float32(0.0))
                            red_a = half2.warp_sums(vals_a, lane)

                            wslot = warp * chunk_sz + k
                            if (lane & 1) == 0:
                                f_a = lane >> 1
                                if f_a < n_fields:
                                    s_wgrad[wslot * wgrad_stride + f_a] = red_a

                            if cutlass.const_expr(n_fields > 16):
                                vals_b = all_vals[16:]
                                for _ in cutlass.range_constexpr(len(vals_b), 8):
                                    vals_b.append(cute.Float32(0.0))
                                red_b = half2.warp_sums(vals_b, lane)
                                if (lane & 3) == 0:
                                    f_b = 16 + (lane >> 2)
                                    if f_b < n_fields:
                                        s_wgrad[wslot * wgrad_stride + f_b] = red_b

                if lane == 0:
                    s_whit_mask[warp] = warp_hit_mask
                if has_next:
                    cute.arch.cp_async_wait_group(0)
                cute.arch.sync_threads()

                if lane < chunk_len:
                    bit_l = cutlass.Uint32(1) << cutlass.Uint32(lane)
                    h0 = (
                        cutlass.Int32(1)
                        if (s_whit_mask[0] & bit_l) != cutlass.Uint32(0)
                        else cutlass.Int32(0)
                    )
                    h1 = (
                        cutlass.Int32(1)
                        if (s_whit_mask[1] & bit_l) != cutlass.Uint32(0)
                        else cutlass.Int32(0)
                    )
                    h2 = (
                        cutlass.Int32(1)
                        if (s_whit_mask[2] & bit_l) != cutlass.Uint32(0)
                        else cutlass.Int32(0)
                    )
                    h3 = (
                        cutlass.Int32(1)
                        if (s_whit_mask[3] & bit_l) != cutlass.Uint32(0)
                        else cutlass.Int32(0)
                    )
                    if h0 != 0 or h1 != 0 or h2 != 0 or h3 != 0:
                        g_out = s_gid[cur_off + lane]
                        if g_out >= 0:
                            if cutlass.const_expr(has_compact_vis and gid_slot >= 0):
                                g_out = _f32_as_i32(s_aos[(cur_off + lane) * aos_stride + gid_slot])
                            w0 = lane * wgrad_stride
                            w1 = (chunk_sz + lane) * wgrad_stride
                            w2 = (2 * chunk_sz + lane) * wgrad_stride
                            w3 = (3 * chunk_sz + lane) * wgrad_stride
                            if warp == 0:
                                mx_v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, 0, h0, h1, h2, h3)
                                my_v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, 1, h0, h1, h2, h3)
                                if mx_v != 0.0:
                                    _red_add_gpu(g_means2d.iterator + g_out * 2, mx_v)
                                if my_v != 0.0:
                                    _red_add_gpu(g_means2d.iterator + g_out * 2 + 1, my_v)
                                _flush_4w_field(
                                    g_opacities.iterator + g_out,
                                    s_wgrad,
                                    w0,
                                    w1,
                                    w2,
                                    w3,
                                    2,
                                    h0,
                                    h1,
                                    h2,
                                    h3,
                                )
                                if cutlass.const_expr(absgrad):
                                    _flush_4w_field(
                                        g_densify.iterator + g_out * 2,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        dx_off,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )
                                    _flush_4w_field(
                                        g_densify.iterator + g_out * 2 + 1,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        dx_off + 1,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )
                                else:
                                    m22_o = s_aos[(cur_off + lane) * aos_stride + 8]
                                    dx_v = m22_o * _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, 5, h0, h1, h2, h3
                                    )
                                    dy_v = m22_o * _sum_4w_field(
                                        s_wgrad, w0, w1, w2, w3, 8, h0, h1, h2, h3
                                    )
                                    if dx_v != 0.0:
                                        _red_add_gpu(g_densify.iterator + g_out * 2, dx_v)
                                    if dy_v != 0.0:
                                        _red_add_gpu(g_densify.iterator + g_out * 2 + 1, dy_v)
                            elif warp == 1:
                                for f_i in cutlass.range_constexpr(5):
                                    _flush_4w_field(
                                        g_rt.iterator + g_out * 9 + f_i,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        3 + f_i,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )
                            elif warp == 2:
                                for f_i in cutlass.range_constexpr(5, 9):
                                    _flush_4w_field(
                                        g_rt.iterator + g_out * 9 + f_i,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        3 + f_i,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )
                                if cutlass.const_expr(has_normal_grad):
                                    for n_i in cutlass.range_constexpr(3):
                                        _flush_4w_field(
                                            g_normals.iterator + g_out * 3 + n_i,
                                            s_wgrad,
                                            w0,
                                            w1,
                                            w2,
                                            w3,
                                            nor_off + n_i,
                                            h0,
                                            h1,
                                            h2,
                                            h3,
                                        )
                            else:
                                col_dim_b: cutlass.Constexpr = cdim - 1 if has_dep_split else cdim
                                for c in cutlass.range_constexpr(col_dim_b):
                                    _flush_4w_field(
                                        g_colors.iterator + g_out * col_dim_b + c,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        12 + c,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )
                                if cutlass.const_expr(has_dep_split):
                                    _flush_4w_field(
                                        g_dep.iterator + g_out,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        12 + col_dim_b,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                    )

                cur = nxt
                chunk_end = next_end
                chunk_start = next_start
                chunk_len = next_len
