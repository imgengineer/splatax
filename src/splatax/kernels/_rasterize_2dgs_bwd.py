# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL 2DGS backward rasterization kernels."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

from .._constants import (
    ALPHA_THRESHOLD,
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
)
from ._common import (
    _NEG_LOG2E,
    _red_add_gpu,
    _warp_sum,
    _zero_vec4,
)
from ._rasterize_2dgs_bwd_fused import _backward_2dgs_fused_kernel as _backward_2dgs_fused_kernel
from ._rasterize_2dgs_fwd import _BWD_SPLIT_STRIDE_2DGS


@cute.kernel
def _zero_2dgs_grads_kernel(
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_dep: cute.Tensor,
    g_bg: cute.Tensor,
    n_gauss: int,
    bg_elems: int,
    col_dim: cutlass.Constexpr,
    has_dep_split: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    if n_gauss > 0:
        _zero_vec4(g_means2d, n_gauss * 2, i, z)
        _zero_vec4(g_rt, n_gauss * 9, i, z)
        _zero_vec4(g_colors, n_gauss * col_dim, i, z)
        _zero_vec4(g_opacities, n_gauss, i, z)
        _zero_vec4(g_normals, n_gauss * 3, i, z)
        _zero_vec4(g_densify, n_gauss * 2, i, z)
        if cutlass.const_expr(has_dep_split):
            _zero_vec4(g_dep, n_gauss, i, z)
        elif i == 0:
            g_dep[0] = z
    if cutlass.const_expr(has_bg):
        _zero_vec4(g_bg, bg_elems, i, z)
    else:
        if i == 0:
            g_bg[0] = z


@cute.kernel
def _zero_2dgs_grads_vis_kernel(
    g_means2d: cute.Tensor,
    g_rt: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_normals: cute.Tensor,
    g_densify: cute.Tensor,
    g_dep: cute.Tensor,
    g_bg: cute.Tensor,
    radii: cute.Tensor,
    n_gauss: int,
    bg_elems: int,
    col_dim: cutlass.Constexpr,
    has_dep_split: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
):
    """Warp-gated vectorized 2DGS gradient zeroing (one warp per 32-row group).

    ``g_opacities`` is zeroed everywhere because dense opacity regularizers read every active row.
    """
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    grp = bidx * 8 + (tid >> 5)
    z = cute.Float32(0.0)

    if lane < 8:
        _zero_vec4(g_opacities, n_gauss, grp * 8 + lane, z)

    any_vis = False
    if cutlass.const_expr(has_vis_words):
        if grp * 32 < n_gauss:
            any_vis = radii[grp] != cutlass.Int32(0)
    else:
        row = grp * 32 + lane
        vis_l = False
        if row < n_gauss:
            vis_l = (radii[row * 2] > 0) and (radii[row * 2 + 1] > 0)
        any_vis = cute.arch.vote_any_sync(vis_l)

    if any_vis:
        # 32 rows * 9 floats = 288 floats = 72 vec4s
        k = lane
        while k < 72:
            _zero_vec4(g_rt, n_gauss * 9, grp * 72 + k, z)
            k += 32
        # 32 rows * col_dim floats = 8 * col_dim vec4s (<= 32 vec4s since col_dim <= 4)
        c_vecs: cutlass.Constexpr = 8 * col_dim
        if lane < c_vecs:
            _zero_vec4(g_colors, n_gauss * col_dim, grp * c_vecs + lane, z)
        # 32 rows * 3 floats = 96 floats = 24 vec4s
        if lane < 24:
            _zero_vec4(g_normals, n_gauss * 3, grp * 24 + lane, z)
        # 32 rows * 2 floats = 64 floats = 16 vec4s
        if lane < 16:
            _zero_vec4(g_means2d, n_gauss * 2, grp * 16 + lane, z)
            _zero_vec4(g_densify, n_gauss * 2, grp * 16 + lane, z)
        if cutlass.const_expr(has_dep_split):
            if lane < 8:
                _zero_vec4(g_dep, n_gauss, grp * 8 + lane, z)

    if bidx == 0:
        if cutlass.const_expr(has_bg):
            k_bg = tid
            while k_bg < bg_elems:
                g_bg[k_bg] = z
                k_bg += 256
        elif tid == 0:
            g_bg[0] = z
        if cutlass.const_expr(not has_dep_split):
            if tid == 0:
                g_dep[0] = z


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
    lane = tid & 31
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
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(max(n_warps, 1)))

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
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
        v_a = v_alpha[pix_idx]
        if cutlass.const_expr(distloss):
            accum_wz = accum_wz_buf[pix_idx]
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
                _red_add_gpu(g_bg.iterator + img_id * cdim + c, bg_grad)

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
                            _red_add_gpu(g_means2d.iterator + g * 2, g_mx)
                        if g_my != 0.0:
                            _red_add_gpu(g_means2d.iterator + g * 2 + 1, g_my)
                        if g_dx != 0.0:
                            _red_add_gpu(g_densify.iterator + g * 2, g_dx)
                        if g_dy != 0.0:
                            _red_add_gpu(g_densify.iterator + g * 2 + 1, g_dy)
                        if g_op != 0.0:
                            _red_add_gpu(g_opacities.iterator + g, g_op)
                        if gn0 != 0.0:
                            _red_add_gpu(g_normals.iterator + g * 3, gn0)
                        if gn1 != 0.0:
                            _red_add_gpu(g_normals.iterator + g * 3 + 1, gn1)
                        if gn2 != 0.0:
                            _red_add_gpu(g_normals.iterator + g * 3 + 2, gn2)
                        for m_i in cutlass.range_constexpr(9):
                            if gm[m_i] != 0.0:
                                _red_add_gpu(g_rt.iterator + g * 9 + m_i, gm[m_i])
                        for c in cutlass.range_constexpr(cdim):
                            if gc_local[c] != 0.0:
                                _red_add_gpu(g_colors.iterator + g * cdim + c, gc_local[c])
                k -= 1

        cute.arch.sync_threads()
        chunk_end = chunk_start


@cute.jit
def launch_backward_2dgs(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    ray_transforms: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    normals: cute.Tensor,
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
    radii: cute.Tensor,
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
    use_aos: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    has_normal_grad: cutlass.Constexpr = True,
    has_alpha_grad: cutlass.Constexpr = True,
    use_lpt: cutlass.Constexpr = False,
    cull: cutlass.Constexpr = True,
    has_compact_vis: cutlass.Constexpr = False,
    gid_slot: cutlass.Constexpr = -1,
    has_dep_split: cutlass.Constexpr = False,
    skip_invisible_zero: cutlass.Constexpr = False,
    has_vis_words: cutlass.Constexpr = False,
    split_ckpts: cutlass.Constexpr = 0,
    split_stride: cutlass.Constexpr = _BWD_SPLIT_STRIDE_2DGS,
    ckpt_has_nor: cutlass.Constexpr = True,
    ckpt_has_dist: cutlass.Constexpr = False,
):
    col_dim_l: cutlass.Constexpr = cdim - 1 if has_dep_split else cdim
    n_z = max(n_gauss, 1)
    bg_z = max(n_images * cdim, 1) if cutlass.const_expr(has_bg) else 1
    if cutlass.const_expr(skip_invisible_zero and col_dim_l <= 4) and n_gauss > 0:
        _zero_2dgs_grads_vis_kernel(
            g_means2d,
            g_rt,
            g_colors,
            g_opacities,
            g_normals,
            g_densify,
            g_dep,
            g_bg,
            radii,
            n_gauss,
            bg_z,
            col_dim_l,
            has_dep_split,
            has_bg,
            has_vis_words,
        ).launch(grid=[(n_gauss + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    else:
        max_z = max(n_z * max(9, col_dim_l), bg_z)
        z_grid = max(((max_z + 3) // 4 + 255) // 256, 1)
        _zero_2dgs_grads_kernel(
            g_means2d,
            g_rt,
            g_colors,
            g_opacities,
            g_normals,
            g_densify,
            g_dep,
            g_bg,
            n_z,
            bg_z,
            col_dim_l,
            has_dep_split,
            has_bg,
        ).launch(grid=[z_grid, 1, 1], block=[256, 1, 1], stream=stream)

    if n_isects > 0 or has_bg:
        if cutlass.const_expr(use_aos):
            bwd_grid = n_images * tiles_x * tiles_y + (
                split_ckpts if cutlass.const_expr(split_ckpts > 0) else 0
            )
            _backward_2dgs_fused_kernel(
                packed_attrs,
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
                tile_order,
                ckpt_cnt,
                ckpt_meta,
                ckpt_buf,
                tile_lseg,
                rgb_out,
                nor_out,
                dist_out,
                g_means2d,
                g_rt,
                g_colors,
                g_opacities,
                g_normals,
                g_densify,
                g_dep,
                g_bg,
                n_images,
                width,
                height,
                tiles_x,
                tiles_y,
                cdim,
                has_bg,
                has_mask,
                distloss,
                absgrad,
                aos_stride,
                has_normal_grad,
                has_alpha_grad,
                use_lpt,
                cull,
                has_compact_vis,
                gid_slot,
                has_dep_split,
                split_ckpts,
                split_stride,
                ckpt_has_nor,
                ckpt_has_dist,
            ).launch(grid=[bwd_grid, 1, 1], block=[128, 1, 1], stream=stream)
        else:
            block_sz: cutlass.Constexpr = ((tile_size * tile_size + 31) // 32) * 32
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
