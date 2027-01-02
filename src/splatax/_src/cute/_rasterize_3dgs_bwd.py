# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL 3DGS backward rasterization kernels."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, MIN_ONE_MINUS_ALPHA
from . import half2
from ._common import (
    _NEG_HALF_LOG2E,
    _NEG_LOG2E,
    _bfind_u32,
    _cp_async_16,
    _ex2_approx_ftz,
    _f32_as_i32,
    _ld_global_v2_i32,
    _ld_shared_v4_f32,
    _red_add_gpu,
    _st_shared_v4_f32,
    _warp_sum,
    _zero_vec4,
)
from ._rasterize_3dgs_fwd import (
    _AOS_CULL_SLOT,
    _AOS_GID_SLOT,
    _blocks_of_tile_3dgs,
    _cull_limit,
)


@cute.jit
def _flush_warp_wgrad_field(
    ptr_out,
    s_wgrad: cute.Tensor,
    w0,
    w1,
    w2,
    w3,
    f_idx: cutlass.Constexpr,
    h0,
    h1,
    h2,
    h3,
):
    """Combine 4 per-warp gradient slots for one field and emit red.gpu if nonzero."""
    v = (
        (s_wgrad[w0 + f_idx] if h0 != 0 else cute.Float32(0.0))
        + (s_wgrad[w1 + f_idx] if h1 != 0 else cute.Float32(0.0))
        + (s_wgrad[w2 + f_idx] if h2 != 0 else cute.Float32(0.0))
        + (s_wgrad[w3 + f_idx] if h3 != 0 else cute.Float32(0.0))
    )
    if v != 0.0:
        _red_add_gpu(ptr_out, v)


@cute.jit
def _flush_3dgs_wgrad_to_global(
    g_out,
    s_wgrad: cute.Tensor,
    w0,
    w1,
    w2,
    w3,
    h0,
    h1,
    h2,
    h3,
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_absgrad: cute.Tensor,
    cdim: cutlass.Constexpr,
    compute_absgrad: cutlass.Constexpr,
    mod4: cutlass.Constexpr = -1,
):
    """Merge 4 per-warp SMEM gradients without SMEM atomics and emit GPU relaxed reductions."""
    if cutlass.const_expr(mod4 < 0 or mod4 == 0):
        _flush_warp_wgrad_field(
            g_means2d.iterator + g_out * 2, s_wgrad, w0, w1, w2, w3, 0, h0, h1, h2, h3
        )
        _flush_warp_wgrad_field(
            g_conics.iterator + g_out * 3 + 2, s_wgrad, w0, w1, w2, w3, 4, h0, h1, h2, h3
        )
    if cutlass.const_expr(mod4 < 0 or mod4 == 1):
        _flush_warp_wgrad_field(
            g_means2d.iterator + g_out * 2 + 1, s_wgrad, w0, w1, w2, w3, 1, h0, h1, h2, h3
        )
        _flush_warp_wgrad_field(
            g_opacities.iterator + g_out, s_wgrad, w0, w1, w2, w3, 5, h0, h1, h2, h3
        )
    if cutlass.const_expr(mod4 < 0 or mod4 == 2):
        _flush_warp_wgrad_field(
            g_conics.iterator + g_out * 3, s_wgrad, w0, w1, w2, w3, 2, h0, h1, h2, h3
        )
    if cutlass.const_expr(mod4 < 0 or mod4 == 3):
        _flush_warp_wgrad_field(
            g_conics.iterator + g_out * 3 + 1, s_wgrad, w0, w1, w2, w3, 3, h0, h1, h2, h3
        )
    for c in cutlass.range_constexpr(cdim):
        if cutlass.const_expr(mod4 < 0 or ((6 + c) & 3) == mod4):
            _flush_warp_wgrad_field(
                g_colors.iterator + g_out * cdim + c, s_wgrad, w0, w1, w2, w3, 6 + c, h0, h1, h2, h3
            )
    if cutlass.const_expr(compute_absgrad):
        if cutlass.const_expr(mod4 < 0 or ((6 + cdim) & 3) == mod4):
            _flush_warp_wgrad_field(
                g_absgrad.iterator + g_out * 2, s_wgrad, w0, w1, w2, w3, 6 + cdim, h0, h1, h2, h3
            )
        if cutlass.const_expr(mod4 < 0 or ((7 + cdim) & 3) == mod4):
            _flush_warp_wgrad_field(
                g_absgrad.iterator + g_out * 2 + 1,
                s_wgrad,
                w0,
                w1,
                w2,
                w3,
                7 + cdim,
                h0,
                h1,
                h2,
                h3,
            )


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
    if n_gauss > 0:
        _zero_vec4(g_means2d, n_gauss * 2, i, z)
        _zero_vec4(g_conics, n_gauss * 3, i, z)
        _zero_vec4(g_opacities, n_gauss, i, z)
        _zero_vec4(g_colors, n_gauss * cdim, i, z)
        if cutlass.const_expr(compute_absgrad):
            _zero_vec4(g_absgrad, n_gauss * 2, i, z)
    if cutlass.const_expr(has_bg):
        _zero_vec4(g_bg, bg_elems, i, z)
    else:
        if i == 0:
            g_bg[0] = z
    if cutlass.const_expr(not compute_absgrad):
        if i == 0:
            g_absgrad[0] = z


@cute.kernel
def _zero_rast_grads_vis_kernel(
    g_means2d: cute.Tensor,
    g_conics: cute.Tensor,
    g_colors: cute.Tensor,
    g_opacities: cute.Tensor,
    g_bg: cute.Tensor,
    g_absgrad: cute.Tensor,
    radii: cute.Tensor,  # [n_gauss * 2] i32 or vis_words [cdiv(n_gauss, 32)] i32
    n_gauss: int,
    bg_elems: int,
    cdim: cutlass.Constexpr,
    has_bg: cutlass.Constexpr,
    compute_absgrad: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
):
    """Zero the per-row gradient buffers only on 32-row groups with a visible Gaussian.

    One warp per group. The trainer reads the means2d, conic, colour and absgrad gradients only
    where ``radii > 0`` (projection backward and Adam tail), so the rows of other groups keep
    stale values. Opacity gradients are zeroed everywhere (the MCMC regularizers read every row).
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
        vis = False
        if row < n_gauss:
            rx, ry = _ld_global_v2_i32(radii.iterator + row * 2)
            vis = rx > 0 and ry > 0
        any_vis = cute.arch.vote_any_sync(vis)
    if any_vis:
        if lane < 16:
            _zero_vec4(g_means2d, n_gauss * 2, grp * 16 + lane, z)
            if cutlass.const_expr(compute_absgrad):
                _zero_vec4(g_absgrad, n_gauss * 2, grp * 16 + lane, z)
        if lane < 24:
            _zero_vec4(g_conics, n_gauss * 3, grp * 24 + lane, z)
        for v in cutlass.range_constexpr(0, 8 * cdim, 32):
            if v + lane < 8 * cdim:
                _zero_vec4(g_colors, n_gauss * cdim, grp * 8 * cdim + v + lane, z)
    if bidx == 0:
        if cutlass.const_expr(has_bg):
            v = tid
            while v < (bg_elems + 3) // 4:
                _zero_vec4(g_bg, bg_elems, v, z)
                v += 256
        elif tid == 0:
            g_bg[0] = z
        if cutlass.const_expr(not compute_absgrad):
            if tid == 0:
                g_absgrad[0] = z


@cute.jit
def _store_rgb_warp_grads(grads, lane, warp, s_wgrad: cute.Tensor, k, n_fields: cutlass.Constexpr):
    """Reduce 9 (RGB) or 11 (RGB+absgrad) warp fields in 12/13 shfls into ``[k, field, warp]``.

    Fields ``>= 8`` rotate their warp slot by ``(warp + 1) & 3`` to eliminate 2-way STS bank
    conflicts with fields ``0..2``.
    """
    level = list(grads)
    for delta in cutlass.range_constexpr(4):
        d: cutlass.Constexpr = 16 >> delta
        upper = (lane & cutlass.Int32(d)) != cutlass.Int32(0)
        half: cutlass.Constexpr = len(level) // 2
        merged = []
        for j in cutlass.range_constexpr(half):
            a = level[j]
            b = level[j + half]
            keep = cutlass.select_(upper, b, a)
            send = cutlass.select_(upper, a, b)
            merged.append(keep + cute.arch.shuffle_sync_bfly(send, d))
        if cutlass.const_expr(len(level) % 2 == 1):
            tail = level[-1]
            merged.append(tail + cute.arch.shuffle_sync_bfly(tail, d))
        level = merged
    value = level[0] + cute.arch.shuffle_sync_bfly(level[0], 1)

    first = (lane & cutlass.Int32(3)) == cutlass.Int32(0)
    w_rot = (warp + cutlass.Int32(1)) & cutlass.Int32(3)
    row_base = k * (n_fields * 4)
    if cutlass.const_expr(n_fields == 9):
        extra = lane == cutlass.Int32(2)
        if first or extra:
            field = cutlass.select_(extra, cutlass.Int32(8), lane >> cutlass.Int32(2))
            w_slot = cutlass.select_(extra, w_rot, warp)
            s_wgrad[row_base + (field << cutlass.Int32(2)) + w_slot] = value
    else:
        l2 = lane == cutlass.Int32(2)
        l10 = lane == cutlass.Int32(10)
        l18 = lane == cutlass.Int32(18)
        if first or l2 or l10 or l18:
            q = lane >> cutlass.Int32(2)
            f_first = q + (q >> cutlass.Int32(2)) + ((q >> cutlass.Int32(1)) & cutlass.Int32(1))
            f_extra = cutlass.select_(
                l10,
                cutlass.Int32(10),
                cutlass.select_(l18, cutlass.Int32(7), cutlass.Int32(2)),
            )
            field = cutlass.select_(first, f_first, f_extra)
            w_slot = cutlass.select_(field >= cutlass.Int32(8), w_rot, warp)
            s_wgrad[row_base + (field << cutlass.Int32(2)) + w_slot] = value


@cute.jit
def _sum_zero_4w(s_wgrad: cute.Tensor, base_off):
    """Load 4 warps' SMEM gradient partials in one v4 LDS, zero the slot in place, return sum."""
    v0, v1, v2, v3 = _ld_shared_v4_f32(s_wgrad.iterator + base_off)
    z0 = cute.Float32(0.0)
    _st_shared_v4_f32(s_wgrad.iterator + base_off, z0, z0, z0, z0)
    return (v0 + v1) + (v2 + v3)


@cute.kernel
def _backward_3dgs_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    packed_attrs: cute.Tensor,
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
    use_aos: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    block_sz: cutlass.Constexpr,
    has_alpha_grad: cutlass.Constexpr,
    mask_sh_grad: cutlass.Constexpr,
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
    s_c0 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_c1 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_c2 = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
    s_op = smem.allocate_tensor(cutlass.Float32, cute.make_layout(block_sz))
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
    vr = cute.make_rmem_tensor(cdim, cutlass.Float32)
    buf = cute.make_rmem_tensor(cdim, cutlass.Float32)
    for c in cutlass.range_constexpr(cdim):
        vr[c] = cute.Float32(0.0)
        buf[c] = cute.Float32(0.0)

    if in_image:
        my_last = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
        T_final = final_t[pix_idx]
        if cutlass.const_expr(has_alpha_grad):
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
                if cutlass.const_expr(use_aos):
                    gb = g * aos_stride
                    s_mx[tid] = packed_attrs[gb]
                    s_my[tid] = packed_attrs[gb + 1]
                    s_c0[tid] = packed_attrs[gb + 2]
                    s_c1[tid] = packed_attrs[gb + 3]
                    s_c2[tid] = packed_attrs[gb + 4]
                    s_op[tid] = packed_attrs[gb + 5]
                    if cutlass.const_expr(cache_col):
                        s_base = tid * cdim
                        for c in cutlass.range_constexpr(cdim):
                            s_col[s_base + c] = packed_attrs[gb + 6 + c]
                else:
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
                            emit_c = True
                            if cutlass.const_expr(mask_sh_grad):
                                col_chk = (
                                    s_col[k * cdim + c]
                                    if cutlass.const_expr(cache_col)
                                    else colors[g * cdim + c]
                                )
                                emit_c = col_chk > cute.Float32(0.0)
                            if emit_c:
                                _red_add_gpu(g_colors.iterator + g * cdim + c, gc_sum)
                    if lane == 0:
                        if g_mx != 0.0:
                            _red_add_gpu(g_means2d.iterator + g * 2, g_mx)
                        if g_my != 0.0:
                            _red_add_gpu(g_means2d.iterator + g * 2 + 1, g_my)
                        if g_c0 != 0.0:
                            _red_add_gpu(g_conics.iterator + g * 3, g_c0)
                        if g_c1 != 0.0:
                            _red_add_gpu(g_conics.iterator + g * 3 + 1, g_c1)
                        if g_c2 != 0.0:
                            _red_add_gpu(g_conics.iterator + g * 3 + 2, g_c2)
                        if g_op != 0.0:
                            _red_add_gpu(g_opacities.iterator + g, g_op)
                        if cutlass.const_expr(compute_absgrad):
                            if g_ax != 0.0:
                                _red_add_gpu(g_absgrad.iterator + g * 2, g_ax)
                            if g_ay != 0.0:
                                _red_add_gpu(g_absgrad.iterator + g * 2 + 1, g_ay)
                k -= 1

        cute.arch.sync_threads()
        chunk_end = chunk_start


@cute.kernel
def _backward_3dgs_fused_kernel(
    packed_attrs: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    tile_order: cute.Tensor,
    ckpt_cnt: cute.Tensor,
    ckpt_meta: cute.Tensor,
    ckpt_buf: cute.Tensor,
    tile_lseg: cute.Tensor,
    rgb_out: cute.Tensor,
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
    aos_stride: cutlass.Constexpr,
    has_alpha_grad: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr,
    split_ckpts: cutlass.Constexpr,
    split_stride: cutlass.Constexpr,
    mask_sh_grad: cutlass.Constexpr,
    has_compact_vis: cutlass.Constexpr,
):
    """16x16 backward: 4-warp 8x8 quadrants (a top and a bottom pixel per lane), per-half
    culling, cp.async AoS, tiles in `tile_order` when ``use_lpt``."""
    del n_isects
    tid, _, _ = cute.arch.thread_idx()
    bid, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    n_tiles = n_images * tiles_x * tiles_y
    # Split-K: block < n_tiles takes a tile from its last checkpoint (tile_lseg) to its end;
    # block n_tiles + i takes the split_stride entries before the boundary of checkpoint i.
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
    n_vecs: cutlass.Constexpr = aos_stride // 4
    n_fields: cutlass.Constexpr = 6 + cdim + (2 if compute_absgrad else 0)
    use_fast_rgb: cutlass.Constexpr = cdim == 3
    wgrad_stride: cutlass.Constexpr = n_fields | 1

    smem = SmemAllocator()
    s_gid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * chunk_sz), byte_alignment=16)
    s_aos = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(2 * chunk_sz * aos_stride), byte_alignment=16
    )
    if cutlass.const_expr(use_fast_rgb):
        # [k, field, warp] layout (16B aligned per (k, field) float4) for 12/13-shfl rotated STS
        # and single v4 LDS + zero-in-place flush.
        s_wgrad = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(chunk_sz * n_fields * 4), byte_alignment=16
        )
        s_whit_mask = smem.allocate_tensor(cutlass.Uint32, cute.make_layout(4), byte_alignment=16)
    else:
        s_wgrad = smem.allocate_tensor(
            cutlass.Float32, cute.make_layout(4 * chunk_sz * wgrad_stride), byte_alignment=16
        )
        # Double-buffered s_whit (2 * 128 ints = 1 KB): cleared during prefetch without extra bar.
        s_whit = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(2 * 4 * chunk_sz), byte_alignment=16
        )
    s_wmax = smem.allocate_tensor(cutlass.Int32, cute.make_layout(4))
    # Block/warp-uniform metadata kept in SMEM so live registers stay low across the inner loop.
    s_bmeta_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout(16), byte_alignment=16)
    s_blk = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * chunk_sz), byte_alignment=16)

    if not skip_blk:
        if cutlass.const_expr(not use_fast_rgb):
            # Block has 128 threads == 4 * chunk_sz; clear slot 0 before initial sync_threads().
            s_whit[tid] = cutlass.Int32(0)

        num_tiles_per_img = tiles_x * tiles_y
        img_id = tile_global // num_tiles_per_img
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

        # 4-warp 8x8 quadrant layout: each lane owns a pixel in the top 8x4 half of its warp's
        # quadrant and the pixel four rows below it, so that Gaussians are culled per half.
        wx_base = tx * 16 + (warp & 1) * 8
        wy_base = ty * 16 + (warp >> 1) * 8
        if tid == 0:
            s_bmeta_i[0] = start
            s_bmeta_i[1] = seg_lo
            s_bmeta_i[2] = tx * 16
            s_bmeta_i[3] = ty * 16
        px = wx_base + (lane & 7)
        py0 = wy_base + (lane >> 3)
        px_f = cute.Float32(px) + cute.Float32(0.5)
        py0_f = cute.Float32(py0) + cute.Float32(0.5)

        use_tf_vabg: cutlass.Constexpr = has_bg or has_alpha_grad
        last_arr = cute.make_rmem_tensor(2, cutlass.Int32)
        T_arr = cute.make_rmem_tensor(2, cutlass.Float32)
        tf_vabg_sz: cutlass.Constexpr = 2 if use_tf_vabg else 1
        tf_vabg_arr = cute.make_rmem_tensor(tf_vabg_sz, cutlass.Float32)
        vr = cute.make_rmem_tensor((2, cdim), cutlass.Float32)
        # dot(v_rgb, colour blended behind the current Gaussian) per pixel. The pixel's cotangent is
        # fixed during the traversal, so this one sum replaces cdim running colour sums.
        back_dot = cute.make_rmem_tensor(2, cutlass.Float32)

        for p in cutlass.range_constexpr(2):
            py = py0 + p * 4
            back_dot[p] = cute.Float32(0.0)
            if px < width and py < height:
                pix_idx = (img_id * height + py) * width + px
                ll = last_local_buf[pix_idx] if tile_enabled else cutlass.Int32(-1)
                if cutlass.const_expr(split_ckpts > 0):
                    ll = cute.min(ll, seg_hi - 1)
                    if ll < seg_lo:
                        ll = cutlass.Int32(-1)
                last_arr[p] = ll
                tf = final_t[pix_idx]
                T_arr[p] = tf
                bg_dot = cute.Float32(0.0)
                for c in cutlass.range_constexpr(cdim):
                    g_c = v_rgb[pix_idx * cdim + c]
                    vr[p, c] = g_c
                    if cutlass.const_expr(has_bg):
                        bg_dot = bg_dot + bg_reg[c] * g_c
                        if is_tile_blk:
                            bg_acc[c] = bg_acc[c] + tf * g_c
                if cutlass.const_expr(use_tf_vabg):
                    if cutlass.const_expr(has_alpha_grad):
                        tf_vabg_arr[p] = tf * (v_alpha[pix_idx] - bg_dot)
                    else:
                        tf_vabg_arr[p] = -tf * bg_dot
                if cutlass.const_expr(split_ckpts > 0):
                    if ck_slot >= 0:
                        # Start from the checkpoint: the transmittance before the boundary, and
                        # dot(v_rgb, colour blended from the boundary on).
                        ck_base = (
                            ck_slot * ((1 + cdim) * 256) + (py - ty * 16) * 16 + (px - tx * 16)
                        )
                        T_arr[p] = ckpt_buf[ck_base]
                        bd = cute.Float32(0.0)
                        for c in cutlass.range_constexpr(cdim):
                            behind = rgb_out[pix_idx * cdim + c] - ckpt_buf[ck_base + (1 + c) * 256]
                            if cutlass.const_expr(has_bg):
                                behind = behind - tf * bg_reg[c]
                            bd = bd + vr[p, c] * behind
                        back_dot[p] = bd
            else:
                last_arr[p] = cutlass.Int32(-1)
                T_arr[p] = cute.Float32(1.0)
                if cutlass.const_expr(use_tf_vabg):
                    tf_vabg_arr[p] = cute.Float32(0.0)
                for c in cutlass.range_constexpr(cdim):
                    vr[p, c] = cute.Float32(0.0)

        if cutlass.const_expr(has_bg):
            for c in cutlass.range_constexpr(cdim):
                bg_grad = _warp_sum(bg_acc[c])
                if lane == 0 and bg_grad != 0.0:
                    _red_add_gpu(g_bg.iterator + img_id * cdim + c, bg_grad)

        # Last contributing step of the warp's top and bottom halves.
        top_max = cute.arch.warp_redux_sync(last_arr[0], "max")
        bot_max = cute.arch.warp_redux_sync(last_arr[1], "max")
        warp_max = cute.max(top_max, bot_max)
        if lane == 0:
            s_wmax[warp] = warp_max
            s_bmeta_i[4 + warp] = top_max
            s_bmeta_i[8 + warp] = bot_max
            s_bmeta_i[12 + warp] = warp_max
        cute.arch.sync_threads()
        block_max = cute.max(cute.max(s_wmax[0], s_wmax[1]), cute.max(s_wmax[2], s_wmax[3]))

        if cutlass.const_expr(not use_fast_rgb):
            gc_local = cute.make_rmem_tensor(cdim, cutlass.Float32)

        chunk_end = block_max + 1
        if chunk_end > s_bmeta_i[1]:
            cur = cutlass.Int32(0)
            chunk_start = cute.max(s_bmeta_i[1], chunk_end - chunk_sz)
            chunk_len = chunk_end - chunk_start

            if tid < chunk_len:
                g0 = flatten_ids[s_bmeta_i[0] + chunk_start + tid]
                s_gid[tid] = g0
                if g0 >= 0:
                    for v_i in cutlass.range_constexpr(n_vecs):
                        _cp_async_16(
                            s_aos.iterator + tid * aos_stride + v_i * 4,
                            packed_attrs.iterator + g0 * aos_stride + v_i * 4,
                        )
            cute.arch.cp_async_commit_group()
            if cutlass.const_expr(use_fast_rgb):
                # Clear all chunk_sz * n_fields float4 partials once while chunk 0 prefetches;
                # each chunk's flush zeroes consumed slots in place.
                z0 = cute.Float32(0.0)
                _st_shared_v4_f32(s_wgrad.iterator + tid * 4, z0, z0, z0, z0)
                _st_shared_v4_f32(s_wgrad.iterator + (tid + 128) * 4, z0, z0, z0, z0)
                rem_f4: cutlass.Constexpr = chunk_sz * n_fields - 256
                if tid < rem_f4:
                    _st_shared_v4_f32(s_wgrad.iterator + (tid + 256) * 4, z0, z0, z0, z0)
            cute.arch.cp_async_wait_group(0)
            if tid < chunk_len:
                if s_gid[tid] >= 0:
                    st0 = tid * aos_stride
                    mx_j, my_j, c0_j, c1_j = _ld_shared_v4_f32(s_aos.iterator + st0)
                    c2_j = s_aos[st0 + 4]
                    if cutlass.const_expr(aos_stride == 12):
                        lim_j = s_aos[st0 + _AOS_CULL_SLOT]
                    else:
                        lim_j = _cull_limit(c0_j, c1_j, c2_j, s_aos[st0 + 5])
                    s_blk[tid] = _blocks_of_tile_3dgs(
                        mx_j - cute.Float32(s_bmeta_i[2]),
                        my_j - cute.Float32(s_bmeta_i[3]),
                        c0_j,
                        c1_j,
                        c2_j,
                        lim_j,
                    )
                    if cutlass.const_expr(use_fast_rgb and not compute_absgrad):
                        s_aos[st0 + 2] = c0_j * cute.Float32(_NEG_HALF_LOG2E)
                        s_aos[st0 + 3] = c1_j * cute.Float32(_NEG_LOG2E)
                        s_aos[st0 + 4] = c2_j * cute.Float32(_NEG_HALF_LOG2E)
                else:
                    s_blk[tid] = cutlass.Int32(0)
            cute.arch.sync_threads()

            top_shift = cutlass.Uint32(((warp & 2) << 2) + ((warp & 1) << 1))
            while chunk_end > s_bmeta_i[1]:
                nxt = cutlass.Int32(1) - cur
                has_next = chunk_start > s_bmeta_i[1]
                nxt_off = nxt * chunk_sz
                next_start = cute.max(s_bmeta_i[1], chunk_start - chunk_sz)
                next_len = chunk_start - next_start

                if has_next:
                    if cutlass.const_expr(not use_fast_rgb):
                        s_whit[nxt * 128 + tid] = cutlass.Int32(0)
                    if tid < next_len:
                        g_n = flatten_ids[s_bmeta_i[0] + next_start + tid]
                        s_gid[nxt_off + tid] = g_n
                        if g_n >= 0:
                            for v_i in cutlass.range_constexpr(n_vecs):
                                _cp_async_16(
                                    s_aos.iterator + (nxt_off + tid) * aos_stride + v_i * 4,
                                    packed_attrs.iterator + g_n * aos_stride + v_i * 4,
                                )
                    cute.arch.cp_async_commit_group()

                cur_off = cur * chunk_sz
                cur_wh = cur * 128
                warp_hit_bits = cutlass.Uint32(0)
                w_max_c = s_bmeta_i[12 + warp]
                if chunk_start <= w_max_c:
                    # Read CTA-wide 4x4 block mask computed once in warp 0; two 4x4 blocks form
                    # each 8x4 half of this warp's 8x8 quadrant.
                    step_l = chunk_start + lane
                    blk = (
                        cutlass.Uint32(s_blk[cur_off + lane])
                        if (lane < chunk_len and step_l <= w_max_c)
                        else cutlass.Uint32(0)
                    )
                    bw = blk >> top_shift
                    hit_t = step_l <= s_bmeta_i[4 + warp] and (
                        (bw & cutlass.Uint32(3)) != cutlass.Uint32(0)
                    )
                    hit_b = step_l <= s_bmeta_i[8 + warp] and (
                        (bw & cutlass.Uint32(0x30)) != cutlass.Uint32(0)
                    )
                    live_t = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_t))
                    live_b = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_b))
                    live = live_t | live_b

                    # Traverse surviving Gaussians strictly in reverse (descending bit) order.
                    while live != cutlass.Uint32(0):
                        k = _bfind_u32(live)
                        bit_k = cutlass.Uint32(1) << cutlass.Uint32(k)
                        live = live ^ bit_k
                        step = chunk_start + k

                        if cutlass.const_expr(use_fast_rgb):
                            gc0 = cute.Float32(0.0)
                            gc1 = cute.Float32(0.0)
                            gc2 = cute.Float32(0.0)
                        else:
                            for c in cutlass.range_constexpr(cdim):
                                gc_local[c] = cute.Float32(0.0)
                        g_mx = cute.Float32(0.0)
                        g_my = cute.Float32(0.0)
                        g_ax = cute.Float32(0.0)
                        g_ay = cute.Float32(0.0)
                        g_c0 = cute.Float32(0.0)
                        g_c1 = cute.Float32(0.0)
                        g_c2 = cute.Float32(0.0)
                        g_op = cute.Float32(0.0)
                        v_sig_sum = cute.Float32(0.0)
                        vy_sum = cute.Float32(0.0)
                        any_p = False

                        sb = (cur_off + k) * aos_stride
                        mx, my, c0, c1 = _ld_shared_v4_f32(s_aos.iterator + sb)
                        c2, op, col0, col1 = _ld_shared_v4_f32(s_aos.iterator + sb + 4)
                        if cutlass.const_expr(use_fast_rgb):
                            col2 = s_aos[sb + 8]
                        else:
                            cols = [col0, col1]
                            for c in cutlass.range_constexpr(2, cdim):
                                cols.append(s_aos[sb + 6 + c])
                        dx = mx - px_f
                        dy0 = my - py0_f
                        if cutlass.const_expr(use_fast_rgb and not compute_absgrad):
                            s_dx2 = (c0 * dx) * dx
                            s_c1_dx = c1 * dx
                            s_c2 = c2
                        else:
                            s_dx2 = cute.Float32(_NEG_HALF_LOG2E) * (c0 * dx * dx)
                            s_c1_dx = cute.Float32(_NEG_LOG2E) * (c1 * dx)
                            s_c2 = cute.Float32(_NEG_HALF_LOG2E) * c2

                        for p in cutlass.range_constexpr(2):
                            live_p = live_t if cutlass.const_expr(p == 0) else live_b
                            if (live_p & bit_k) != cutlass.Uint32(0):
                                dy = (
                                    dy0 if cutlass.const_expr(p == 0) else (dy0 - cute.Float32(4.0))
                                )
                                exp_p = s_dx2 + (s_c2 * dy + s_c1_dx) * dy
                                vis = _ex2_approx_ftz(exp_p)
                                raw_a = op * vis
                                is_hit = (
                                    (step <= last_arr[p])
                                    and (exp_p <= cute.Float32(0.0))
                                    and (raw_a >= cute.Float32(ALPHA_THRESHOLD))
                                )
                                if cutlass.const_expr(use_fast_rgb):
                                    alpha = cutlass.select_(
                                        is_hit,
                                        cute.arch.fmin(cute.Float32(MAX_ALPHA), raw_a),
                                        cute.Float32(0.0),
                                    )
                                    any_p = any_p or is_hit
                                    ra = cute.arch.rcp_approx(cute.Float32(1.0) - alpha)
                                    T_p = T_arr[p] * ra
                                    T_arr[p] = T_p
                                    fac = alpha * T_p
                                    vr0 = vr[p, 0]
                                    vr1 = vr[p, 1]
                                    vr2 = vr[p, 2]
                                    c_dot = col0 * vr0 + col1 * vr1 + col2 * vr2
                                    gc0 = gc0 + fac * vr0
                                    gc1 = gc1 + fac * vr1
                                    gc2 = gc2 + fac * vr2
                                    va_t = T_p * c_dot - back_dot[p] * ra
                                    if cutlass.const_expr(use_tf_vabg):
                                        va_t = va_t + tf_vabg_arr[p] * ra
                                    back_dot[p] = back_dot[p] + fac * c_dot
                                    is_free = is_hit and (raw_a <= cute.Float32(MAX_ALPHA))
                                    v_sig = cutlass.select_(
                                        is_free, -alpha * va_t, cute.Float32(0.0)
                                    )
                                    g_op = g_op + cutlass.select_(
                                        is_free, vis * va_t, cute.Float32(0.0)
                                    )
                                    vy = v_sig * dy
                                    g_c2 = g_c2 + vy * dy
                                    if cutlass.const_expr(compute_absgrad):
                                        vx = v_sig * dx
                                        g_c0 = g_c0 + vx * dx
                                        g_c1 = g_c1 + vx * dy
                                        pmx = c0 * vx + c1 * vy
                                        pmy = c1 * vx + c2 * vy
                                        g_mx = g_mx + pmx
                                        g_my = g_my + pmy
                                        g_ax = g_ax + cute.abs(pmx)
                                        g_ay = g_ay + cute.abs(pmy)
                                    else:
                                        v_sig_sum = v_sig_sum + v_sig
                                        vy_sum = vy_sum + vy
                                else:
                                    if is_hit:
                                        alpha = cute.arch.fmin(cute.Float32(MAX_ALPHA), raw_a)
                                        any_p = True
                                        ra = cute.arch.rcp_approx(cute.Float32(1.0) - alpha)
                                        T_p = T_arr[p] * ra
                                        T_arr[p] = T_p
                                        fac = alpha * T_p
                                        c_dot = cols[0] * vr[p, 0]
                                        for c in cutlass.range_constexpr(1, cdim):
                                            c_dot = c_dot + cols[c] * vr[p, c]
                                        for c in cutlass.range_constexpr(cdim):
                                            gc_local[c] = gc_local[c] + fac * vr[p, c]
                                        va_t = T_p * c_dot - back_dot[p] * ra
                                        if cutlass.const_expr(use_tf_vabg):
                                            va_t = va_t + tf_vabg_arr[p] * ra
                                        back_dot[p] = back_dot[p] + fac * c_dot
                                        if raw_a <= cute.Float32(MAX_ALPHA):
                                            v_sig = -raw_a * va_t
                                            vx = v_sig * dx
                                            vy = v_sig * dy
                                            g_op = g_op + vis * va_t
                                            g_c0 = g_c0 + vx * dx
                                            g_c1 = g_c1 + vx * dy
                                            g_c2 = g_c2 + vy * dy
                                            if cutlass.const_expr(compute_absgrad):
                                                pmx = c0 * vx + c1 * vy
                                                pmy = c1 * vx + c2 * vy
                                                g_mx = g_mx + pmx
                                                g_my = g_my + pmy
                                                g_ax = g_ax + cute.abs(pmx)
                                                g_ay = g_ay + cute.abs(pmy)
                                            else:
                                                g_mx = g_mx + vx
                                                g_my = g_my + vy

                        if cute.arch.vote_any_sync(any_p):
                            if cutlass.const_expr(use_fast_rgb):
                                if cutlass.const_expr(not compute_absgrad):
                                    g_mx = v_sig_sum * dx
                                    g_my = vy_sum
                                    g_c0 = g_mx * dx
                                    g_c1 = vy_sum * dx
                                warp_hit_bits = warp_hit_bits | bit_k
                                vals = [g_mx, g_my, g_c0, g_c1, g_c2, g_op, gc0, gc1, gc2]
                                if cutlass.const_expr(compute_absgrad):
                                    vals.append(g_ax)
                                    vals.append(g_ay)
                                _store_rgb_warp_grads(vals, lane, warp, s_wgrad, k, n_fields)
                            else:
                                if cutlass.const_expr(not compute_absgrad):
                                    if any_p:
                                        vx_s = g_mx
                                        vy_s = g_my
                                        g_mx = c0 * vx_s + c1 * vy_s
                                        g_my = c1 * vx_s + c2 * vy_s
                                vals = [
                                    g_mx,
                                    g_my,
                                    cute.Float32(0.5) * g_c0,
                                    g_c1,
                                    cute.Float32(0.5) * g_c2,
                                    g_op,
                                ]
                                for c in cutlass.range_constexpr(cdim):
                                    vals.append(gc_local[c])
                                if cutlass.const_expr(compute_absgrad):
                                    vals.append(g_ax)
                                    vals.append(g_ay)
                                wslot = warp * chunk_sz + k
                                w_base = wslot * wgrad_stride
                                if lane == 0:
                                    s_whit[cur_wh + wslot] = cutlass.Int32(1)
                                if cutlass.const_expr(n_fields <= 8):
                                    for _ in cutlass.range_constexpr(n_fields, 8):
                                        vals.append(cute.Float32(0.0))
                                    red_v = half2.warp_sums(vals, lane)
                                    if (lane & 3) == 0:
                                        f_idx = lane >> 2
                                        if f_idx < n_fields:
                                            s_wgrad[w_base + f_idx] = red_v
                                else:
                                    rest = vals[8:]
                                    for _ in cutlass.range_constexpr(n_fields, 12):
                                        rest.append(cute.Float32(0.0))
                                    red_a = half2.warp_sums(vals[:8], lane)
                                    red_b = half2.warp_sums(rest, lane)
                                    if (lane & 3) == 0:
                                        s_wgrad[w_base + (lane >> 2)] = red_a
                                    if (lane & 7) == 0:
                                        f_b = 8 + (lane >> 3)
                                        if f_b < n_fields:
                                            s_wgrad[w_base + f_b] = red_b

                if cutlass.const_expr(use_fast_rgb):
                    if lane == 0:
                        s_whit_mask[warp] = warp_hit_bits
                    cute.arch.sync_threads()

                    # Flush current chunk while nxt cp.async remains in flight.
                    any_hit = s_whit_mask[0] | s_whit_mask[1] | s_whit_mask[2] | s_whit_mask[3]
                    if lane < chunk_len and (
                        (any_hit >> cutlass.Uint32(lane)) & cutlass.Uint32(1)
                    ) != cutlass.Uint32(0):
                        g_out = s_gid[cur_off + lane]
                        if g_out >= 0:
                            if cutlass.const_expr(has_compact_vis):
                                g_out = _f32_as_i32(
                                    s_aos[(cur_off + lane) * aos_stride + _AOS_GID_SLOT]
                                )
                            k_base = lane * (n_fields * 4)
                            if warp == 0:
                                v0 = _sum_zero_4w(s_wgrad, k_base)
                                v1 = _sum_zero_4w(s_wgrad, k_base + 4)
                                if cutlass.const_expr(compute_absgrad):
                                    gmx = v0
                                    gmy = v1
                                else:
                                    sa_f = (cur_off + lane) * aos_stride
                                    c0_f = s_aos[sa_f + 2] * cute.Float32(2.0 / _NEG_LOG2E)
                                    c1_f = s_aos[sa_f + 3] * cute.Float32(1.0 / _NEG_LOG2E)
                                    c2_f = s_aos[sa_f + 4] * cute.Float32(2.0 / _NEG_LOG2E)
                                    gmx = c0_f * v0 + c1_f * v1
                                    gmy = c1_f * v0 + c2_f * v1
                                if gmx != 0.0:
                                    _red_add_gpu(g_means2d.iterator + g_out * 2, gmx)
                                if gmy != 0.0:
                                    _red_add_gpu(g_means2d.iterator + g_out * 2 + 1, gmy)
                                if cutlass.const_expr(compute_absgrad):
                                    v9 = _sum_zero_4w(s_wgrad, k_base + 36)
                                    if v9 != 0.0:
                                        _red_add_gpu(g_absgrad.iterator + g_out * 2, v9)
                            elif warp == 1:
                                v2 = cute.Float32(0.5) * _sum_zero_4w(s_wgrad, k_base + 8)
                                v3 = _sum_zero_4w(s_wgrad, k_base + 12)
                                v4 = cute.Float32(0.5) * _sum_zero_4w(s_wgrad, k_base + 16)
                                if v2 != 0.0:
                                    _red_add_gpu(g_conics.iterator + g_out * 3, v2)
                                if v3 != 0.0:
                                    _red_add_gpu(g_conics.iterator + g_out * 3 + 1, v3)
                                if v4 != 0.0:
                                    _red_add_gpu(g_conics.iterator + g_out * 3 + 2, v4)
                            elif warp == 2:
                                v5 = _sum_zero_4w(s_wgrad, k_base + 20)
                                v6 = _sum_zero_4w(s_wgrad, k_base + 24)
                                if v5 != 0.0:
                                    _red_add_gpu(g_opacities.iterator + g_out, v5)
                                if v6 != 0.0:
                                    emit0 = True
                                    if cutlass.const_expr(mask_sh_grad):
                                        emit0 = s_aos[
                                            (cur_off + lane) * aos_stride + 6
                                        ] > cute.Float32(0.0)
                                    if emit0:
                                        _red_add_gpu(g_colors.iterator + g_out * 3, v6)
                                if cutlass.const_expr(compute_absgrad):
                                    v10 = _sum_zero_4w(s_wgrad, k_base + 40)
                                    if v10 != 0.0:
                                        _red_add_gpu(g_absgrad.iterator + g_out * 2 + 1, v10)
                            else:
                                v7 = _sum_zero_4w(s_wgrad, k_base + 28)
                                v8 = _sum_zero_4w(s_wgrad, k_base + 32)
                                if v7 != 0.0:
                                    emit1 = True
                                    if cutlass.const_expr(mask_sh_grad):
                                        emit1 = s_aos[
                                            (cur_off + lane) * aos_stride + 7
                                        ] > cute.Float32(0.0)
                                    if emit1:
                                        _red_add_gpu(g_colors.iterator + g_out * 3 + 1, v7)
                                if v8 != 0.0:
                                    emit2 = True
                                    if cutlass.const_expr(mask_sh_grad):
                                        emit2 = s_aos[
                                            (cur_off + lane) * aos_stride + 8
                                        ] > cute.Float32(0.0)
                                    if emit2:
                                        _red_add_gpu(g_colors.iterator + g_out * 3 + 2, v8)
                    if has_next:
                        cute.arch.cp_async_wait_group(0)
                        if tid < next_len:
                            if s_gid[nxt_off + tid] >= 0:
                                stn = (nxt_off + tid) * aos_stride
                                mx_j, my_j, c0_j, c1_j = _ld_shared_v4_f32(s_aos.iterator + stn)
                                c2_j = s_aos[stn + 4]
                                if cutlass.const_expr(aos_stride == 12):
                                    lim_j = s_aos[stn + _AOS_CULL_SLOT]
                                else:
                                    lim_j = _cull_limit(c0_j, c1_j, c2_j, s_aos[stn + 5])
                                s_blk[nxt_off + tid] = _blocks_of_tile_3dgs(
                                    mx_j - cute.Float32(s_bmeta_i[2]),
                                    my_j - cute.Float32(s_bmeta_i[3]),
                                    c0_j,
                                    c1_j,
                                    c2_j,
                                    lim_j,
                                )
                                if cutlass.const_expr(use_fast_rgb and not compute_absgrad):
                                    s_aos[stn + 2] = c0_j * cute.Float32(_NEG_HALF_LOG2E)
                                    s_aos[stn + 3] = c1_j * cute.Float32(_NEG_LOG2E)
                                    s_aos[stn + 4] = c2_j * cute.Float32(_NEG_HALF_LOG2E)
                            else:
                                s_blk[nxt_off + tid] = cutlass.Int32(0)
                        cute.arch.sync_threads()
                else:
                    if has_next:
                        cute.arch.cp_async_wait_group(0)
                        if tid < next_len:
                            if s_gid[nxt_off + tid] >= 0:
                                stn = (nxt_off + tid) * aos_stride
                                mx_j, my_j, c0_j, c1_j = _ld_shared_v4_f32(s_aos.iterator + stn)
                                c2_j = s_aos[stn + 4]
                                if cutlass.const_expr(aos_stride == 12):
                                    lim_j = s_aos[stn + _AOS_CULL_SLOT]
                                else:
                                    lim_j = _cull_limit(c0_j, c1_j, c2_j, s_aos[stn + 5])
                                s_blk[nxt_off + tid] = _blocks_of_tile_3dgs(
                                    mx_j - cute.Float32(s_bmeta_i[2]),
                                    my_j - cute.Float32(s_bmeta_i[3]),
                                    c0_j,
                                    c1_j,
                                    c2_j,
                                    lim_j,
                                )
                            else:
                                s_blk[nxt_off + tid] = cutlass.Int32(0)
                    cute.arch.sync_threads()

                    if lane < chunk_len:
                        h0 = s_whit[cur_wh + lane]
                        h1 = s_whit[cur_wh + chunk_sz + lane]
                        h2 = s_whit[cur_wh + 2 * chunk_sz + lane]
                        h3 = s_whit[cur_wh + 3 * chunk_sz + lane]
                        if h0 != 0 or h1 != 0 or h2 != 0 or h3 != 0:
                            g_out = s_gid[cur_off + lane]
                            if g_out >= 0:
                                if cutlass.const_expr(has_compact_vis):
                                    g_out = _f32_as_i32(
                                        s_aos[(cur_off + lane) * aos_stride + _AOS_GID_SLOT]
                                    )
                                w0 = lane * wgrad_stride
                                w1 = (chunk_sz + lane) * wgrad_stride
                                w2 = (2 * chunk_sz + lane) * wgrad_stride
                                w3 = (3 * chunk_sz + lane) * wgrad_stride
                                if warp == 0:
                                    _flush_3dgs_wgrad_to_global(
                                        g_out,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                        g_means2d,
                                        g_conics,
                                        g_colors,
                                        g_opacities,
                                        g_absgrad,
                                        cdim,
                                        compute_absgrad,
                                        0,
                                    )
                                elif warp == 1:
                                    _flush_3dgs_wgrad_to_global(
                                        g_out,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                        g_means2d,
                                        g_conics,
                                        g_colors,
                                        g_opacities,
                                        g_absgrad,
                                        cdim,
                                        compute_absgrad,
                                        1,
                                    )
                                elif warp == 2:
                                    _flush_3dgs_wgrad_to_global(
                                        g_out,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                        g_means2d,
                                        g_conics,
                                        g_colors,
                                        g_opacities,
                                        g_absgrad,
                                        cdim,
                                        compute_absgrad,
                                        2,
                                    )
                                else:
                                    _flush_3dgs_wgrad_to_global(
                                        g_out,
                                        s_wgrad,
                                        w0,
                                        w1,
                                        w2,
                                        w3,
                                        h0,
                                        h1,
                                        h2,
                                        h3,
                                        g_means2d,
                                        g_conics,
                                        g_colors,
                                        g_opacities,
                                        g_absgrad,
                                        cdim,
                                        compute_absgrad,
                                        3,
                                    )
                    if has_next:
                        cute.arch.sync_threads()

                cur = nxt
                chunk_end = chunk_start
                chunk_start = cute.max(s_bmeta_i[1], chunk_end - chunk_sz)
                chunk_len = chunk_end - chunk_start


@cute.jit
def launch_backward_3dgs(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    conics: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    packed_attrs: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    final_t: cute.Tensor,
    last_local_buf: cute.Tensor,
    v_rgb: cute.Tensor,
    v_alpha: cute.Tensor,
    tile_order: cute.Tensor,
    radii: cute.Tensor,
    ckpt_cnt: cute.Tensor,
    ckpt_meta: cute.Tensor,
    ckpt_buf: cute.Tensor,
    tile_lseg: cute.Tensor,
    rgb_out: cute.Tensor,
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
    use_aos: cutlass.Constexpr,
    aos_stride: cutlass.Constexpr,
    has_alpha_grad: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr,
    skip_zero: cutlass.Constexpr,
    has_vis_words: cutlass.Constexpr,
    split_ckpts: cutlass.Constexpr,
    split_stride: cutlass.Constexpr,
    mask_sh_grad: cutlass.Constexpr,
    has_compact_vis: cutlass.Constexpr,
):
    bg_z = n_images * cdim if has_bg else 1
    if cutlass.const_expr(skip_zero):
        _zero_rast_grads_vis_kernel(
            g_means2d,
            g_conics,
            g_colors,
            g_opacities,
            g_bg,
            g_absgrad,
            radii,
            n_gauss,
            bg_z,
            cdim,
            has_bg,
            compute_absgrad,
            has_vis_words,
        ).launch(grid=[max((n_gauss + 255) // 256, 1), 1, 1], block=[256, 1, 1], stream=stream)
    else:
        max_z = max(n_gauss * max(cdim, 3), bg_z)
        z_grid = max(((max_z + 3) // 4 + 255) // 256, 1)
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

    if n_isects > 0 or has_bg:
        if cutlass.const_expr(tile_size == 16 and use_aos):
            _backward_3dgs_fused_kernel(
                packed_attrs,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                final_t,
                last_local_buf,
                v_rgb,
                v_alpha,
                tile_order,
                ckpt_cnt,
                ckpt_meta,
                ckpt_buf,
                tile_lseg,
                rgb_out,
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
                aos_stride,
                has_alpha_grad,
                use_lpt,
                split_ckpts,
                split_stride,
                mask_sh_grad,
                has_compact_vis,
            ).launch(
                grid=[n_images * tiles_x * tiles_y + split_ckpts, 1, 1],
                block=[128, 1, 1],
                stream=stream,
            )
        else:
            block_sz: cutlass.Constexpr = ((tile_size * tile_size + 31) // 32) * 32
            _backward_3dgs_kernel(
                means2d,
                conics,
                colors,
                opacities,
                packed_attrs,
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
                use_aos,
                aos_stride,
                block_sz,
                has_alpha_grad,
                mask_sh_grad,
            ).launch(
                grid=[n_images * tiles_x * tiles_y, 1, 1], block=[block_sz, 1, 1], stream=stream
            )
