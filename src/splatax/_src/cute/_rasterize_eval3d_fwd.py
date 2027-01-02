# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL Eval3D forward rasterization, culling, and AoS-pack kernels."""

from __future__ import annotations

import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, TRANSMITTANCE_THRESHOLD
from ._common import (
    _NEG_HALF_LOG2E,
    _bfind_u32,
    _cp_async_16,
    _ex2_approx_ftz,
    _fmax_nan,
    _fmin_nan,
    _i32_as_f32,
    _ld_shared_v4_f32,
    _lg2_approx_ftz,
    _rcp_approx_ftz,
    _rsqrt_approx_ftz,
    _sqrt_approx,
    _st_global_v4_f32,
    _syncthreads_or,
)

# Split-K backward for Eval3D: interior checkpoint every 256 pairs of a tile.
_BWD_SPLIT_STRIDE_EVAL3D = 256

# Slack keeping `_eval3d_reaches_box` conservative against float32 rounding (matches Pallas).
_CULL3D_REL = 1.0e-5
_CULL3D_S2_REL = 1.0e-4
_CULL3D_S2_ABS = 2.0e-3


@cute.kernel
def _zero_i32_one_eval3d_kernel(buf: cute.Tensor):
    buf[0] = cutlass.Int32(0)


@cute.jit
def _warp_axis_box_1(v, ok):
    """Return ``(centre, radius_with_slack)`` of valid ``v`` across 32 lanes (NaN-propagating)."""
    pos_inf = _i32_as_f32(cutlass.Int32(0x7F800000))
    neg_inf = _i32_as_f32(cutlass.Int32(-8388608))
    lo = cutlass.select_(ok, v, pos_inf)
    hi = cutlass.select_(ok, v, neg_inf)
    for step in cutlass.range_constexpr(5):
        delta: cutlass.Constexpr = 16 >> step
        lo = _fmin_nan(lo, cute.arch.shuffle_sync_bfly(lo, delta))
        hi = _fmax_nan(hi, cute.arch.shuffle_sync_bfly(hi, delta))
    c = cute.Float32(0.5) * (lo + hi)
    r = cute.Float32(0.5) * (hi - lo)
    return c, r + cute.Float32(_CULL3D_REL) * (cute.abs(c) + r)


@cute.jit
def _warp_axis_box_2(v0, ok0, v1, ok1):
    """Return ``(centre, radius_with_slack)`` of valid ``(v0, v1)`` across 32 lanes."""
    pos_inf = _i32_as_f32(cutlass.Int32(0x7F800000))
    neg_inf = _i32_as_f32(cutlass.Int32(-8388608))
    lo = cutlass.select_(ok0, v0, pos_inf)
    hi = cutlass.select_(ok0, v0, neg_inf)
    lo = cutlass.select_(ok1, _fmin_nan(lo, v1), lo)
    hi = cutlass.select_(ok1, _fmax_nan(hi, v1), hi)
    for step in cutlass.range_constexpr(5):
        delta: cutlass.Constexpr = 16 >> step
        lo = _fmin_nan(lo, cute.arch.shuffle_sync_bfly(lo, delta))
        hi = _fmax_nan(hi, cute.arch.shuffle_sync_bfly(hi, delta))
    c = cute.Float32(0.5) * (lo + hi)
    r = cute.Float32(0.5) * (hi - lo)
    return c, r + cute.Float32(_CULL3D_REL) * (cute.abs(c) + r)


@cute.jit
def _rs_row_box(r0, r1, r2, a0, a1, a2, c0, c1, c2, rad0, rad1, rad2):
    """Centre and half-width with float32 slack of ``(RS @ x)_i`` for ``x in c +- rad``."""
    mid = r0 * c0 + r1 * c1 + r2 * c2
    half = a0 * rad0 + a1 * rad1 + a2 * rad2
    size = a0 * cute.abs(c0) + a1 * cute.abs(c1) + a2 * cute.abs(c2) + half
    return mid, half + cute.Float32(_CULL3D_REL) * size


@cute.jit
def _cross_lb_1d(gj, gjh, gj_hi, gk, gkh, gk_hi, wj, wjh, wj_hi, wk, wkh, wk_hi):
    """Lower bound on ``|g_j * w_k - g_k * w_j|`` over the ray-box intervals (NaN -> 0)."""
    mid = gj * wk - gk * wj
    half = cute.abs(gj) * wkh + gjh * wk_hi + cute.abs(gk) * wjh + gkh * wj_hi
    size = gj_hi * wk_hi + gk_hi * wj_hi
    v = cute.abs(mid) - (half + cute.Float32(_CULL3D_REL) * size)
    return cutlass.select_(v > cute.Float32(0.0), v, cute.Float32(0.0))


@cute.jit
def _eval3d_reaches_box(
    rs00,
    rs01,
    rs02,
    rs10,
    rs11,
    rs12,
    rs20,
    rs21,
    rs22,
    v0,
    v1,
    v2,
    op,
    rd_cx,
    rd_cy,
    rd_cz,
    rd_rx,
    rd_ry,
    rd_rz,
    ro_cx,
    ro_cy,
    ro_cz,
    ro_rx,
    ro_ry,
    ro_rz,
    pinhole_inline: cutlass.Constexpr,
):
    """Conservative ray-box test: False only if Gaussian cannot reach ALPHA_THRESHOLD on box."""
    a00 = cute.abs(rs00)
    a01 = cute.abs(rs01)
    a02 = cute.abs(rs02)
    a10 = cute.abs(rs10)
    a11 = cute.abs(rs11)
    a12 = cute.abs(rs12)
    a20 = cute.abs(rs20)
    a21 = cute.abs(rs21)
    a22 = cute.abs(rs22)

    w0m, w0h = _rs_row_box(
        rs00, rs01, rs02, a00, a01, a02, rd_cx, rd_cy, rd_cz, rd_rx, rd_ry, rd_rz
    )
    w1m, w1h = _rs_row_box(
        rs10, rs11, rs12, a10, a11, a12, rd_cx, rd_cy, rd_cz, rd_rx, rd_ry, rd_rz
    )
    w2m, w2h = _rs_row_box(
        rs20, rs21, rs22, a20, a21, a22, rd_cx, rd_cy, rd_cz, rd_rx, rd_ry, rd_rz
    )

    if cutlass.const_expr(pinhole_inline):
        g0m = v0
        g1m = v1
        g2m = v2
        g0h = cute.Float32(0.0)
        g1h = cute.Float32(0.0)
        g2h = cute.Float32(0.0)
    else:
        dc0 = ro_cx - v0
        dc1 = ro_cy - v1
        dc2 = ro_cz - v2
        g0m, g0h = _rs_row_box(rs00, rs01, rs02, a00, a01, a02, dc0, dc1, dc2, ro_rx, ro_ry, ro_rz)
        g1m, g1h = _rs_row_box(rs10, rs11, rs12, a10, a11, a12, dc0, dc1, dc2, ro_rx, ro_ry, ro_rz)
        g2m, g2h = _rs_row_box(rs20, rs21, rs22, a20, a21, a22, dc0, dc1, dc2, ro_rx, ro_ry, ro_rz)

    w0_hi = cute.abs(w0m) + w0h
    w1_hi = cute.abs(w1m) + w1h
    w2_hi = cute.abs(w2m) + w2h
    g0_hi = cute.abs(g0m) + g0h
    g1_hi = cute.abs(g1m) + g1h
    g2_hi = cute.abs(g2m) + g2h

    lb0 = _cross_lb_1d(g1m, g1h, g1_hi, g2m, g2h, g2_hi, w1m, w1h, w1_hi, w2m, w2h, w2_hi)
    lb1 = _cross_lb_1d(g2m, g2h, g2_hi, g0m, g0h, g0_hi, w2m, w2h, w2_hi, w0m, w0h, w0_hi)
    lb2 = _cross_lb_1d(g0m, g0h, g0_hi, g1m, g1h, g1_hi, w0m, w0h, w0_hi, w1m, w1h, w1_hi)

    num = lb0 * lb0 + lb1 * lb1 + lb2 * lb2
    den = _fmax_nan(w0_hi * w0_hi + w1_hi * w1_hi + w2_hi * w2_hi, cute.Float32(1e-16))
    s2 = cute.Float32(2.0 * math.log(2.0)) * _lg2_approx_ftz(
        op * cute.Float32(1.0 / ALPHA_THRESHOLD)
    )
    s2_hi = s2 * cute.Float32(1.0 + _CULL3D_S2_REL) + cute.Float32(_CULL3D_S2_ABS)
    return not (num > s2_hi * den)


@cute.kernel
def _pack_aos_eval3d_kernel(
    means: cute.Tensor,
    quats: cute.Tensor,
    scales: cute.Tensor,
    colors: cute.Tensor,
    opacities: cute.Tensor,
    ray_o: cute.Tensor,
    packed_fwd: cute.Tensor,
    packed_bwd: cute.Tensor,
    in_count: int,
    n_cameras: int,
    n_gauss_per_batch: int,
    cdim: cutlass.Constexpr,
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    pinhole_inline: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
    fwd_stride: cutlass.Constexpr,
):
    """Precompute R(q), inv_s, R^T*inv_s, pinhole gro and pack 16B-aligned Eval3D AoS tuples."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    if i < in_count:
        img_id = i // n_gauss_per_batch
        g_local = i - img_id * n_gauss_per_batch
        b_idx = img_id // n_cameras
        cam_local = img_id - b_idx * n_cameras
        bg_idx = b_idx * n_gauss_per_batch + g_local

        qw = quats[bg_idx * 4]
        qx = quats[bg_idx * 4 + 1]
        qy = quats[bg_idx * 4 + 2]
        qz = quats[bg_idx * 4 + 3]
        qn_inv = _rsqrt_approx_ftz(
            cute.arch.fmax(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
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
        is0 = _rcp_approx_ftz(cute.arch.fmax(s0, cute.Float32(1e-8)))
        is1 = _rcp_approx_ftz(cute.arch.fmax(s1, cute.Float32(1e-8)))
        is2 = _rcp_approx_ftz(cute.arch.fmax(s2, cute.Float32(1e-8)))
        rs00 = r00 * is0
        rs01 = r10 * is0
        rs02 = r20 * is0
        rs10 = r01 * is1
        rs11 = r11 * is1
        rs12 = r21 * is1
        rs20 = r02 * is2
        rs21 = r12 * is2
        rs22 = r22 * is2

        m0 = means[bg_idx * 3]
        m1 = means[bg_idx * 3 + 1]
        m2 = means[bg_idx * 3 + 2]
        if cutlass.const_expr(pinhole_inline):
            cb = img_id * 16
            dm0 = ray_o[cb] - m0
            dm1 = ray_o[cb + 1] - m1
            dm2 = ray_o[cb + 2] - m2
            p9 = rs00 * dm0 + rs01 * dm1 + rs02 * dm2
            p10 = rs10 * dm0 + rs11 * dm1 + rs12 * dm2
            p11 = rs20 * dm0 + rs21 * dm1 + rs22 * dm2
        else:
            p9 = m0
            p10 = m1
            p11 = m2

        base = i * fwd_stride
        _st_global_v4_f32(packed_fwd.iterator + base, rs00, rs01, rs02, rs10)
        _st_global_v4_f32(packed_fwd.iterator + base + 4, rs11, rs12, rs20, rs21)
        _st_global_v4_f32(packed_fwd.iterator + base + 8, rs22, p9, p10, p11)

        n_col_stored: cutlass.Constexpr = cdim - 1 if use_hit_distance else cdim
        tail_vals = [opacities[i]]
        for c in cutlass.range_constexpr(n_col_stored):
            tail_vals.append(colors[i * cdim + c])
        if cutlass.const_expr(return_normals):
            tail_vals.append(r02)
            tail_vals.append(r12)
            tail_vals.append(r22)
        if cutlass.const_expr(use_hit_distance):
            tail_vals.append(s0)
            tail_vals.append(s1)
            tail_vals.append(s2)
        for _ in cutlass.range_constexpr(len(tail_vals), fwd_stride - 12):
            tail_vals.append(cute.Float32(0.0))
        for v in cutlass.range_constexpr((fwd_stride - 12) // 4):
            _st_global_v4_f32(
                packed_fwd.iterator + base + 12 + v * 4,
                tail_vals[v * 4],
                tail_vals[v * 4 + 1],
                tail_vals[v * 4 + 2],
                tail_vals[v * 4 + 3],
            )

        if cutlass.const_expr(save_bwd_state):
            if cam_local == 0:
                bb = bg_idx * 16
                _st_global_v4_f32(packed_bwd.iterator + bb, m0, m1, m2, qn_inv)
                _st_global_v4_f32(packed_bwd.iterator + bb + 4, w, x, y, z)
                _st_global_v4_f32(packed_bwd.iterator + bb + 8, s0, s1, s2, is0)
                _st_global_v4_f32(
                    packed_bwd.iterator + bb + 12,
                    is1,
                    is2,
                    cute.Float32(0.0),
                    cute.Float32(0.0),
                )


@cute.kernel
def _forward_eval3d_fused_256_kernel(
    packed_fwd: cute.Tensor,
    ray_o: cute.Tensor,
    ray_d: cute.Tensor,
    ray_valid: cute.Tensor,
    offsets: cute.Tensor,
    flatten_ids: cute.Tensor,
    backgrounds: cute.Tensor,
    masks: cute.Tensor,
    pair_count: cute.Tensor,
    tile_order: cute.Tensor,
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_normals: cute.Tensor,
    out_final_t: cute.Tensor,
    out_last_local: cute.Tensor,
    out_counts: cute.Tensor,
    ckpt_cnt: cute.Tensor,
    ckpt_meta: cute.Tensor,
    ckpt_buf: cute.Tensor,
    tile_lseg: cute.Tensor,
    n_images: int,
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
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
    fwd_stride: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr,
    cull: cutlass.Constexpr,
    split_ckpts: cutlass.Constexpr,
    split_stride: cutlass.Constexpr,
):
    """8-warp 256-thread (8x4 warp footprint) 16x16 Eval3D fwd with 64-GS cp.async AoS,
    per-warp 3D ray-box culling, and optional 256-row Split-K backward checkpoint emission.
    """
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(use_lpt):
        tile_global = cutlass.Int32(tile_order[tile_global])
    lane = tid & 31
    warp = tid >> 5

    fwd_batch: cutlass.Constexpr = 64
    n_vecs: cutlass.Constexpr = fwd_stride // 4
    smem_stride: cutlass.Constexpr = fwd_stride | 4
    n_col_stored: cutlass.Constexpr = cdim - 1 if use_hit_distance else cdim
    nor_off: cutlass.Constexpr = 13 + n_col_stored
    sc_off: cutlass.Constexpr = nor_off + (3 if return_normals else 0)
    n_ck_ch: cutlass.Constexpr = 1 + cdim + (3 if return_normals else 0)
    rbox_stride: cutlass.Constexpr = 6 if pinhole_inline else 12

    smem = SmemAllocator()
    s_fgid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * fwd_batch), byte_alignment=16)
    s_fwd = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(2 * fwd_batch * smem_stride), byte_alignment=16
    )
    # s_meta_i: [0]=ci, [1]=tile_global, [2]=last_seg, [3]=start, [4]=end_rel
    s_meta_i = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8), byte_alignment=16)
    s_rbox = smem.allocate_tensor(
        cutlass.Float32,
        cute.make_layout(8 * rbox_stride if cull else 1),
        byte_alignment=16,
    )

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    tile_local = tile_global - img_id * num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local - ty * tiles_x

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
    if end > cutlass.Int32(n_isects):
        end = cutlass.Int32(n_isects)
    if not tile_enabled or end < start:
        end = start
    end_rel = end - start

    if tid == 0:
        s_meta_i[1] = tile_global
        s_meta_i[2] = cutlass.Int32(0)
        s_meta_i[3] = start
        s_meta_i[4] = end_rel

    px = tx * 16 + (warp & 1) * 8 + (lane & 7)
    py = ty * 16 + (warp >> 1) * 4 + (lane >> 3)
    in_img = px < width and py < height

    ro0 = cute.Float32(0.0)
    ro1 = cute.Float32(0.0)
    ro2 = cute.Float32(0.0)
    rd0 = cute.Float32(0.0)
    rd1 = cute.Float32(0.0)
    rd2 = cute.Float32(1.0)
    done = not in_img

    if in_img:
        if cutlass.const_expr(pinhole_inline):
            cb = img_id * 16
            dc0 = (cute.Float32(px) + cute.Float32(0.5) - ray_o[cb + 14]) * ray_o[cb + 12]
            dc1 = (cute.Float32(py) + cute.Float32(0.5) - ray_o[cb + 15]) * ray_o[cb + 13]
            inv_d = _rsqrt_approx_ftz(dc0 * dc0 + dc1 * dc1 + cute.Float32(1.0))
            dc0 = dc0 * inv_d
            dc1 = dc1 * inv_d
            dc2 = inv_d
            rd0 = ray_o[cb + 3] * dc0 + ray_o[cb + 4] * dc1 + ray_o[cb + 5] * dc2
            rd1 = ray_o[cb + 6] * dc0 + ray_o[cb + 7] * dc1 + ray_o[cb + 8] * dc2
            rd2 = ray_o[cb + 9] * dc0 + ray_o[cb + 10] * dc1 + ray_o[cb + 11] * dc2
        else:
            pix_idx = (img_id * height + py) * width + px
            ro0 = ray_o[pix_idx * 3]
            ro1 = ray_o[pix_idx * 3 + 1]
            ro2 = ray_o[pix_idx * 3 + 2]
            rd0 = ray_d[pix_idx * 3]
            rd1 = ray_d[pix_idx * 3 + 1]
            rd2 = ray_d[pix_idx * 3 + 2]
            if ray_valid[pix_idx] == 0:
                done = True

    if cutlass.const_expr(cull):
        ray_ok = not done
        rd_cx, rd_rx = _warp_axis_box_1(rd0, ray_ok)
        rd_cy, rd_ry = _warp_axis_box_1(rd1, ray_ok)
        rd_cz, rd_rz = _warp_axis_box_1(rd2, ray_ok)
        if lane == 0:
            rb_w = warp * rbox_stride
            s_rbox[rb_w] = rd_cx
            s_rbox[rb_w + 1] = rd_cy
            s_rbox[rb_w + 2] = rd_cz
            s_rbox[rb_w + 3] = rd_rx
            s_rbox[rb_w + 4] = rd_ry
            s_rbox[rb_w + 5] = rd_rz
        if cutlass.const_expr(not pinhole_inline):
            ro_cx, ro_rx = _warp_axis_box_1(ro0, ray_ok)
            ro_cy, ro_ry = _warp_axis_box_1(ro1, ray_ok)
            ro_cz, ro_rz = _warp_axis_box_1(ro2, ray_ok)
            if lane == 0:
                rb_w = warp * rbox_stride
                s_rbox[rb_w + 6] = ro_cx
                s_rbox[rb_w + 7] = ro_cy
                s_rbox[rb_w + 8] = ro_cz
                s_rbox[rb_w + 9] = ro_rx
                s_rbox[rb_w + 10] = ro_ry
                s_rbox[rb_w + 11] = ro_rz
    cute.arch.sync_threads()

    T = cute.Float32(1.0)
    last_local = cutlass.Int32(-1)
    cnt = cutlass.Int32(0)
    acc0 = cute.Float32(0.0)
    acc1 = cute.Float32(0.0)
    acc2 = cute.Float32(0.0)
    acc3 = cute.Float32(0.0)
    n_acc0 = cute.Float32(0.0)
    n_acc1 = cute.Float32(0.0)
    n_acc2 = cute.Float32(0.0)

    if end_rel > 0:
        cur = cutlass.Int32(0)
        rel_base = cutlass.Int32(0)
        batch_len = cute.min(cutlass.Int32(fwd_batch), end_rel)

        # 8 warps = 2 halves x 4 sub-warps cooperatively stage 64 AoS records.
        half = warp >> 2
        sub_w = warp & 3
        slot_l = half * 32 + lane
        slot_s = half * 32 + (lane ^ 31)
        if slot_l < batch_len:
            fg0 = flatten_ids[start + slot_l]
            if sub_w == 0:
                s_fgid[slot_s] = fg0
            if fg0 >= 0:
                sm0 = slot_s * smem_stride
                gf0 = fg0 * fwd_stride
                for v in cutlass.range_constexpr(n_vecs):
                    if v % 4 == sub_w:
                        _cp_async_16(
                            s_fwd.iterator + sm0 + v * 4,
                            packed_fwd.iterator + gf0 + v * 4,
                        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        block_active = True
        while rel_base < end_rel and block_active:
            nxt = cutlass.Int32(1) - cur
            next_rel = rel_base + fwd_batch
            has_next = next_rel < end_rel
            next_len = (
                cute.min(cutlass.Int32(fwd_batch), end_rel - next_rel)
                if has_next
                else cutlass.Int32(0)
            )
            if has_next:
                nxt_off = nxt * fwd_batch
                if slot_l < next_len:
                    fg_n = flatten_ids[s_meta_i[3] + next_rel + slot_l]
                    if sub_w == 0:
                        s_fgid[nxt_off + slot_s] = fg_n
                    if fg_n >= 0:
                        sm_n = (nxt_off + slot_s) * smem_stride
                        gf_n = fg_n * fwd_stride
                        for v in cutlass.range_constexpr(n_vecs):
                            if v % 4 == sub_w:
                                _cp_async_16(
                                    s_fwd.iterator + sm_n + v * 4,
                                    packed_fwd.iterator + gf_n + v * 4,
                                )
                cute.arch.cp_async_commit_group()

            cur_off = cur * fwd_batch
            for h_idx in cutlass.range_constexpr(2):
                h_off: cutlass.Constexpr = h_idx * 32
                if cute.arch.vote_any_sync(not done):
                    # Slot (h_off + lane) stores Gaussian (h_off + (lane ^ 31)) so MSB = earliest.
                    k_orig = h_off + (lane ^ 31)
                    hit_l = False
                    neg = False
                    if k_orig < batch_len:
                        if s_fgid[cur_off + h_off + lane] < 0:
                            neg = True
                        elif cutlass.const_expr(cull):
                            sj = (cur_off + h_off + lane) * smem_stride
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
                    neg_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(neg))
                    live = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_l))
                    if neg_mask != cutlass.Uint32(0):
                        first_neg = _bfind_u32(neg_mask)
                        live = live & (cutlass.Uint32(0xFFFFFFFE) << cutlass.Uint32(first_neg))
                    while live != cutlass.Uint32(0) and not done:
                        k_bit = _bfind_u32(live)
                        live = live ^ (cutlass.Uint32(1) << cutlass.Uint32(k_bit))
                        sb = (cur_off + h_off + k_bit) * smem_stride
                        rs00, rs01, rs02, rs10 = _ld_shared_v4_f32(s_fwd.iterator + sb)
                        rs11, rs12, rs20, rs21 = _ld_shared_v4_f32(s_fwd.iterator + sb + 4)
                        rs22, p9, p10, p11 = _ld_shared_v4_f32(s_fwd.iterator + sb + 8)
                        op = s_fwd[sb + 12]

                        if cutlass.const_expr(pinhole_inline):
                            gro0 = p9
                            gro1 = p10
                            gro2 = p11
                        else:
                            d0 = ro0 - p9
                            d1 = ro1 - p10
                            d2_v = ro2 - p11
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
                        alpha = cute.arch.fmin(
                            cute.Float32(MAX_ALPHA),
                            op * _ex2_approx_ftz(cute.Float32(_NEG_HALF_LOG2E) * dist2),
                        )
                        if t_hit >= cute.Float32(0.0) and alpha >= cute.Float32(ALPHA_THRESHOLD):
                            next_T = T * (cute.Float32(1.0) - alpha)
                            if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                done = True
                            else:
                                fac = alpha * T
                                hd = cute.Float32(0.0)
                                if cutlass.const_expr(use_hit_distance):
                                    hv0 = s_fwd[sb + sc_off] * grd0 * t_hit
                                    hv1 = s_fwd[sb + sc_off + 1] * grd1 * t_hit
                                    hv2 = s_fwd[sb + sc_off + 2] * grd2 * t_hit
                                    hd = _sqrt_approx(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                                if cutlass.const_expr(n_col_stored >= 3):
                                    _, c0_v, c1_v, c2_v = _ld_shared_v4_f32(
                                        s_fwd.iterator + sb + 12
                                    )
                                    acc0 = acc0 + fac * c0_v
                                    acc1 = acc1 + fac * c1_v
                                    acc2 = acc2 + fac * c2_v
                                    if cutlass.const_expr(cdim == 4):
                                        c3_v = (
                                            hd
                                            if cutlass.const_expr(use_hit_distance)
                                            else s_fwd[sb + 16]
                                        )
                                        acc3 = acc3 + fac * c3_v
                                else:
                                    if cutlass.const_expr(use_hit_distance and cdim == 1):
                                        acc0 = acc0 + fac * hd
                                    else:
                                        acc0 = acc0 + fac * s_fwd[sb + 13]
                                    if cutlass.const_expr(cdim >= 2):
                                        if cutlass.const_expr(use_hit_distance and cdim == 2):
                                            acc1 = acc1 + fac * hd
                                        else:
                                            acc1 = acc1 + fac * s_fwd[sb + 14]
                                    if cutlass.const_expr(cdim >= 3):
                                        if cutlass.const_expr(use_hit_distance and cdim == 3):
                                            acc2 = acc2 + fac * hd
                                        else:
                                            acc2 = acc2 + fac * s_fwd[sb + 15]
                                if cutlass.const_expr(return_normals):
                                    nr02 = s_fwd[sb + nor_off]
                                    nr12 = s_fwd[sb + nor_off + 1]
                                    nr22 = s_fwd[sb + nor_off + 2]
                                    n_dot = nr02 * rd0 + nr12 * rd1 + nr22 * rd2
                                    sign_n = (
                                        cute.Float32(-1.0)
                                        if n_dot > cute.Float32(0.0)
                                        else cute.Float32(1.0)
                                    )
                                    fs = fac * sign_n
                                    n_acc0 = n_acc0 + fs * nr02
                                    n_acc1 = n_acc1 + fs * nr12
                                    n_acc2 = n_acc2 + fs * nr22
                                T = next_T
                                last_local = rel_base + h_off + (k_bit ^ 31)
                                cnt = cnt + 1
                    if neg_mask != cutlass.Uint32(0):
                        done = True

            if has_next:
                cute.arch.cp_async_wait_group(0)
            block_active = _syncthreads_or(
                cutlass.Int32(0) if done else cutlass.Int32(1)
            ) != cutlass.Int32(0)
            if cutlass.const_expr(split_ckpts > 0):
                if (
                    has_next
                    and block_active
                    and (next_rel & (split_stride - 1)) == cutlass.Int32(0)
                ):
                    if tid == 0:
                        s_meta_i[0] = cute.arch.atomic_add(ckpt_cnt.iterator, cutlass.Int32(1))
                    cute.arch.sync_threads()
                    ci = s_meta_i[0]
                    if ci < split_ckpts:
                        if tid == 0:
                            tg_ck = s_meta_i[1]
                            ckpt_meta[ci * 2] = tg_ck
                            ckpt_meta[ci * 2 + 1] = next_rel
                            s_meta_i[2] = next_rel
                        lpix = (((warp >> 1) * 4 + (lane >> 3)) * 16) + (
                            (warp & 1) * 8 + (lane & 7)
                        )
                        ck_base = ci * (n_ck_ch * 256) + lpix
                        ckpt_buf[ck_base] = T
                        ckpt_buf[ck_base + 256] = acc0
                        if cutlass.const_expr(cdim >= 2):
                            ckpt_buf[ck_base + 512] = acc1
                        if cutlass.const_expr(cdim >= 3):
                            ckpt_buf[ck_base + 768] = acc2
                        if cutlass.const_expr(cdim >= 4):
                            ckpt_buf[ck_base + 1024] = acc3
                        if cutlass.const_expr(return_normals):
                            ckpt_buf[ck_base + (1 + cdim) * 256] = n_acc0
                            ckpt_buf[ck_base + (2 + cdim) * 256] = n_acc1
                            ckpt_buf[ck_base + (3 + cdim) * 256] = n_acc2
            cur = nxt
            rel_base = next_rel
            batch_len = next_len
            end_rel = s_meta_i[4]

    tg_ep = s_meta_i[1]
    img_ep = tg_ep // (tiles_x * tiles_y)
    if in_img:
        pix_idx = (img_ep * height + py) * width + px
        v0 = acc0 + T * backgrounds[img_ep * cdim] if cutlass.const_expr(has_bg) else acc0
        out_rgb[pix_idx * cdim] = v0
        if cutlass.const_expr(cdim >= 2):
            v1 = acc1 + T * backgrounds[img_ep * cdim + 1] if cutlass.const_expr(has_bg) else acc1
            out_rgb[pix_idx * cdim + 1] = v1
        if cutlass.const_expr(cdim >= 3):
            v2 = acc2 + T * backgrounds[img_ep * cdim + 2] if cutlass.const_expr(has_bg) else acc2
            out_rgb[pix_idx * cdim + 2] = v2
        if cutlass.const_expr(cdim >= 4):
            v3 = acc3 + T * backgrounds[img_ep * cdim + 3] if cutlass.const_expr(has_bg) else acc3
            out_rgb[pix_idx * cdim + 3] = v3
        out_alpha[pix_idx] = cute.Float32(1.0) - T
        if cutlass.const_expr(return_normals):
            out_normals[pix_idx * 3] = n_acc0
            out_normals[pix_idx * 3 + 1] = n_acc1
            out_normals[pix_idx * 3 + 2] = n_acc2
        if cutlass.const_expr(save_bwd_state):
            out_final_t[pix_idx] = T
        out_last_local[pix_idx] = last_local
        out_counts[pix_idx] = cnt
    if cutlass.const_expr(split_ckpts > 0):
        if tid == 0:
            tile_lseg[tg_ep] = s_meta_i[2]


@cute.kernel
def _forward_eval3d_multipix_kernel(
    packed_fwd: cute.Tensor,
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
    use_hit_distance: cutlass.Constexpr,
    return_normals: cutlass.Constexpr,
    pinhole_inline: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
    save_bwd_state: cutlass.Constexpr,
    fwd_stride: cutlass.Constexpr,
    cull: cutlass.Constexpr = True,
):
    """1-warp (8x8) 2-pixel/lane Eval3D fwd with double-buffered cp.async AoS and ray-box cull."""
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid // 32

    n_warps: cutlass.Constexpr = 4 if tile_size == 16 else 1
    fwd_batch: cutlass.Constexpr = 32
    n_vecs: cutlass.Constexpr = fwd_stride // 4
    smem_stride: cutlass.Constexpr = fwd_stride | 4
    n_col_stored: cutlass.Constexpr = cdim - 1 if use_hit_distance else cdim
    nor_off: cutlass.Constexpr = 13 + n_col_stored
    sc_off: cutlass.Constexpr = nor_off + (3 if return_normals else 0)
    rbox_stride: cutlass.Constexpr = 6 if pinhole_inline else 12

    num_tiles_per_img = tiles_x * tiles_y
    img_id = tile_global // num_tiles_per_img
    tile_local = tile_global - img_id * num_tiles_per_img
    ty = tile_local // tiles_x
    tx = tile_local - ty * tiles_x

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
    if end > cutlass.Int32(n_isects):
        end = cutlass.Int32(n_isects)
    if not tile_enabled or end < start:
        end = start

    smem = SmemAllocator()
    s_fgid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * fwd_batch), byte_alignment=16)
    s_fwd = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(2 * fwd_batch * smem_stride), byte_alignment=16
    )
    s_rbox = smem.allocate_tensor(
        cutlass.Float32,
        cute.make_layout(n_warps * rbox_stride if cull else 1),
        byte_alignment=16,
    )

    px = tx * tile_size + (warp & 1) * 8 + (lane & 7)
    py0 = ty * tile_size + (warp >> 1) * 8 + (lane >> 3) * 2

    in_img_a = cute.make_rmem_tensor(2, cutlass.Int32)
    done_a = cute.make_rmem_tensor(2, cutlass.Int32)
    last_a = cute.make_rmem_tensor(2, cutlass.Int32)
    cnt_a = cute.make_rmem_tensor(2, cutlass.Int32)
    T_a = cute.make_rmem_tensor(2, cutlass.Float32)
    rd0_a = cute.make_rmem_tensor(2, cutlass.Float32)
    rd1_a = cute.make_rmem_tensor(2, cutlass.Float32)
    rd2_a = cute.make_rmem_tensor(2, cutlass.Float32)
    ro_sz: cutlass.Constexpr = 1 if pinhole_inline else 2
    ro0_a = cute.make_rmem_tensor(ro_sz, cutlass.Float32)
    ro1_a = cute.make_rmem_tensor(ro_sz, cutlass.Float32)
    ro2_a = cute.make_rmem_tensor(ro_sz, cutlass.Float32)
    acc = cute.make_rmem_tensor((2, cdim), cutlass.Float32)
    rn_sz: cutlass.Constexpr = 2 if return_normals else 1
    n_acc0_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    n_acc1_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)
    n_acc2_a = cute.make_rmem_tensor(rn_sz, cutlass.Float32)

    cr0 = cute.Float32(0.0)
    cr1 = cute.Float32(0.0)
    cr2 = cute.Float32(0.0)
    cr3 = cute.Float32(0.0)
    cr4 = cute.Float32(0.0)
    cr5 = cute.Float32(0.0)
    cr6 = cute.Float32(0.0)
    cr7 = cute.Float32(0.0)
    cr8 = cute.Float32(0.0)
    inv_fx = cute.Float32(0.0)
    inv_fy = cute.Float32(0.0)
    cx_c = cute.Float32(0.0)
    cy_c = cute.Float32(0.0)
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

    for p in cutlass.range_constexpr(2):
        py = py0 + p
        in_img = px < width and py < height
        in_img_a[p] = cutlass.Int32(1) if in_img else cutlass.Int32(0)
        T_a[p] = cute.Float32(1.0)
        last_a[p] = cutlass.Int32(-1)
        cnt_a[p] = cutlass.Int32(0)
        for c in cutlass.range_constexpr(cdim):
            acc[p, c] = cute.Float32(0.0)
        if cutlass.const_expr(return_normals):
            n_acc0_a[p] = cute.Float32(0.0)
            n_acc1_a[p] = cute.Float32(0.0)
            n_acc2_a[p] = cute.Float32(0.0)
        if in_img:
            pix_idx = (img_id * height + py) * width + px
            if cutlass.const_expr(pinhole_inline):
                dc0 = (cute.Float32(px) + cute.Float32(0.5) - cx_c) * inv_fx
                dc1 = (cute.Float32(py) + cute.Float32(0.5) - cy_c) * inv_fy
                inv_d = _rsqrt_approx_ftz(dc0 * dc0 + dc1 * dc1 + cute.Float32(1.0))
                dc0 = dc0 * inv_d
                dc1 = dc1 * inv_d
                dc2 = inv_d
                rd0_a[p] = cr0 * dc0 + cr1 * dc1 + cr2 * dc2
                rd1_a[p] = cr3 * dc0 + cr4 * dc1 + cr5 * dc2
                rd2_a[p] = cr6 * dc0 + cr7 * dc1 + cr8 * dc2
                done_a[p] = cutlass.Int32(0)
            else:
                ro0_a[p] = ray_o[pix_idx * 3]
                ro1_a[p] = ray_o[pix_idx * 3 + 1]
                ro2_a[p] = ray_o[pix_idx * 3 + 2]
                rd0_a[p] = ray_d[pix_idx * 3]
                rd1_a[p] = ray_d[pix_idx * 3 + 1]
                rd2_a[p] = ray_d[pix_idx * 3 + 2]
                done_a[p] = cutlass.Int32(0) if (ray_valid[pix_idx] != 0) else cutlass.Int32(1)
        else:
            done_a[p] = cutlass.Int32(1)
            rd0_a[p] = cute.Float32(0.0)
            rd1_a[p] = cute.Float32(0.0)
            rd2_a[p] = cute.Float32(1.0)
            if cutlass.const_expr(not pinhole_inline):
                ro0_a[p] = cute.Float32(0.0)
                ro1_a[p] = cute.Float32(0.0)
                ro2_a[p] = cute.Float32(0.0)

    if cutlass.const_expr(cull):
        ok0 = done_a[0] == cutlass.Int32(0)
        ok1 = done_a[1] == cutlass.Int32(0)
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

    batch_start = start
    if batch_start < end:
        cur = cutlass.Int32(0)
        batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
        slot_s = lane ^ 31
        if lane < batch_len:
            fg0 = flatten_ids[batch_start + lane]
            if warp == 0:
                s_fgid[slot_s] = fg0
            if fg0 >= 0:
                sm0 = slot_s * smem_stride
                gf0 = fg0 * fwd_stride
                for v in cutlass.range_constexpr(n_vecs):
                    if v % n_warps == warp:
                        _cp_async_16(
                            s_fwd.iterator + sm0 + v * 4,
                            packed_fwd.iterator + gf0 + v * 4,
                        )
        cute.arch.cp_async_commit_group()
        cute.arch.cp_async_wait_group(0)
        cute.arch.sync_threads()

        block_active = True
        while batch_start < end and block_active:
            nxt = cutlass.Int32(1) - cur
            next_start = batch_start + fwd_batch
            has_next = next_start < end
            next_len = (
                cute.min(cutlass.Int32(fwd_batch), end - next_start)
                if has_next
                else cutlass.Int32(0)
            )
            if has_next:
                nxt_off = nxt * fwd_batch
                if lane < next_len:
                    fg_n = flatten_ids[next_start + lane]
                    if warp == 0:
                        s_fgid[nxt_off + slot_s] = fg_n
                    if fg_n >= 0:
                        sm_n = (nxt_off + slot_s) * smem_stride
                        gf_n = fg_n * fwd_stride
                        for v in cutlass.range_constexpr(n_vecs):
                            if v % n_warps == warp:
                                _cp_async_16(
                                    s_fwd.iterator + sm_n + v * 4,
                                    packed_fwd.iterator + gf_n + v * 4,
                                )
                cute.arch.cp_async_commit_group()

            cur_off = cur * fwd_batch
            if cute.arch.vote_any_sync(done_a[0] == 0 or done_a[1] == 0):
                k_orig = lane ^ 31
                hit_l = False
                neg = False
                if k_orig < batch_len:
                    if s_fgid[cur_off + lane] < 0:
                        neg = True
                    elif cutlass.const_expr(cull):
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
                neg_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(neg))
                live = cutlass.Uint32(cute.arch.vote_ballot_sync(hit_l))
                if neg_mask != cutlass.Uint32(0):
                    first_neg = _bfind_u32(neg_mask)
                    live = live & (cutlass.Uint32(0xFFFFFFFE) << cutlass.Uint32(first_neg))
                while live != cutlass.Uint32(0) and (done_a[0] == 0 or done_a[1] == 0):
                    k_bit = _bfind_u32(live)
                    live = live ^ (cutlass.Uint32(1) << cutlass.Uint32(k_bit))
                    sb = (cur_off + k_bit) * smem_stride
                    rs00, rs01, rs02, rs10 = _ld_shared_v4_f32(s_fwd.iterator + sb)
                    rs11, rs12, rs20, rs21 = _ld_shared_v4_f32(s_fwd.iterator + sb + 4)
                    rs22, p9, p10, p11 = _ld_shared_v4_f32(s_fwd.iterator + sb + 8)
                    op = s_fwd[sb + 12]

                    for p in cutlass.range_constexpr(2):
                        if done_a[p] == 0:
                            rd0 = rd0_a[p]
                            rd1 = rd1_a[p]
                            rd2 = rd2_a[p]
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
                            if t_hit >= cute.Float32(0.0):
                                cx = grd1 * gro2 - grd2 * gro1
                                cy = grd2 * gro0 - grd0 * gro2
                                cz = grd0 * gro1 - grd1 * gro0
                                dist2 = cx * cx + cy * cy + cz * cz
                                alpha = cute.arch.fmin(
                                    cute.Float32(MAX_ALPHA),
                                    op * _ex2_approx_ftz(cute.Float32(_NEG_HALF_LOG2E) * dist2),
                                )
                                if alpha >= cute.Float32(ALPHA_THRESHOLD):
                                    next_T = T_a[p] * (cute.Float32(1.0) - alpha)
                                    if next_T <= cute.Float32(TRANSMITTANCE_THRESHOLD):
                                        done_a[p] = cutlass.Int32(1)
                                    else:
                                        fac = alpha * T_a[p]
                                        hd = cute.Float32(0.0)
                                        if cutlass.const_expr(use_hit_distance):
                                            hv0 = s_fwd[sb + sc_off] * grd0 * t_hit
                                            hv1 = s_fwd[sb + sc_off + 1] * grd1 * t_hit
                                            hv2 = s_fwd[sb + sc_off + 2] * grd2 * t_hit
                                            hd = _sqrt_approx(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                                        for c in cutlass.range_constexpr(cdim):
                                            if cutlass.const_expr(
                                                use_hit_distance and c == cdim - 1
                                            ):
                                                acc[p, c] = acc[p, c] + fac * hd
                                            else:
                                                acc[p, c] = acc[p, c] + fac * s_fwd[sb + 13 + c]
                                        if cutlass.const_expr(return_normals):
                                            nr02 = s_fwd[sb + nor_off]
                                            nr12 = s_fwd[sb + nor_off + 1]
                                            nr22 = s_fwd[sb + nor_off + 2]
                                            n_dot = nr02 * rd0 + nr12 * rd1 + nr22 * rd2
                                            sign_n = (
                                                cute.Float32(-1.0)
                                                if n_dot > cute.Float32(0.0)
                                                else cute.Float32(1.0)
                                            )
                                            n_acc0_a[p] = n_acc0_a[p] + fac * (sign_n * nr02)
                                            n_acc1_a[p] = n_acc1_a[p] + fac * (sign_n * nr12)
                                            n_acc2_a[p] = n_acc2_a[p] + fac * (sign_n * nr22)
                                        T_a[p] = next_T
                                        last_a[p] = (batch_start - start) + (k_bit ^ 31)
                                        cnt_a[p] = cnt_a[p] + 1
                if neg_mask != cutlass.Uint32(0):
                    done_a[0] = cutlass.Int32(1)
                    done_a[1] = cutlass.Int32(1)

            if has_next:
                cute.arch.cp_async_wait_group(0)
            any_alive = cutlass.Int32(1) if (done_a[0] == 0 or done_a[1] == 0) else cutlass.Int32(0)
            block_active = _syncthreads_or(any_alive) != cutlass.Int32(0)
            cur = nxt
            batch_start = next_start
            batch_len = next_len

    for p in cutlass.range_constexpr(2):
        if in_img_a[p] != 0:
            pix_idx = (img_id * height + (py0 + p)) * width + px
            tp = T_a[p]
            for c in cutlass.range_constexpr(cdim):
                val = acc[p, c]
                if cutlass.const_expr(has_bg):
                    val = val + tp * backgrounds[img_id * cdim + c]
                out_rgb[pix_idx * cdim + c] = val
            out_alpha[pix_idx] = cute.Float32(1.0) - tp
            if cutlass.const_expr(return_normals):
                out_normals[pix_idx * 3] = n_acc0_a[p]
                out_normals[pix_idx * 3 + 1] = n_acc1_a[p]
                out_normals[pix_idx * 3 + 2] = n_acc2_a[p]
            if cutlass.const_expr(save_bwd_state):
                out_final_t[pix_idx] = tp
            out_last_local[pix_idx] = last_a[p]
            out_counts[pix_idx] = cnt_a[p]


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
    lane = tid & 31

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
    cache_col: cutlass.Constexpr = cdim <= 16
    s_col = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(fwd_batch * cdim if cache_col else 1)
    )

    in_tile = tid < pixels_per_tile
    if cutlass.const_expr(tile_size == 16):
        warp = tid // 32
        px = tx * 16 + (warp & 1) * 8 + (lane & 7)
        py = ty * 16 + (warp >> 1) * 4 + (lane >> 3)
    else:
        ly = tid // tile_size
        px = tx * tile_size + (tid - ly * tile_size)
        py = ty * tile_size + ly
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
            inv_d = _rsqrt_approx_ftz(dc0 * dc0 + dc1 * dc1 + cute.Float32(1.0))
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
    while batch_start < end and block_active:
        batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
        if tid < batch_len:
            flat_g = flatten_ids[batch_start + tid]
            s_fgid[tid] = flat_g
            if flat_g >= 0:
                bg_idx = b_idx * n_gauss_per_batch + (
                    flat_g - (flat_g // n_gauss_per_batch) * n_gauss_per_batch
                )
                qw = quats[bg_idx * 4]
                qx = quats[bg_idx * 4 + 1]
                qy = quats[bg_idx * 4 + 2]
                qz = quats[bg_idx * 4 + 3]
                qn_inv = _rsqrt_approx_ftz(
                    cute.arch.fmax(qw * qw + qx * qx + qy * qy + qz * qz, cute.Float32(1e-12))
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
                is0 = cute.arch.rcp_approx(cute.arch.fmax(s0, cute.Float32(1e-8)))
                is1 = cute.arch.rcp_approx(cute.arch.fmax(s1, cute.Float32(1e-8)))
                is2 = cute.arch.rcp_approx(cute.arch.fmax(s2, cute.Float32(1e-8)))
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
                    if t_hit >= cute.Float32(0.0):
                        cx = grd1 * gro2 - grd2 * gro1
                        cy = grd2 * gro0 - grd0 * gro2
                        cz = grd0 * gro1 - grd1 * gro0
                        dist2 = cx * cx + cy * cy + cz * cz
                        alpha = cute.arch.fmin(
                            cute.Float32(MAX_ALPHA),
                            s_op[k] * _ex2_approx_ftz(cute.Float32(_NEG_HALF_LOG2E) * dist2),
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
                                        hd = _sqrt_approx(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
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

        block_active = _syncthreads_or(
            cutlass.Int32(0) if done else cutlass.Int32(1)
        ) != cutlass.Int32(0)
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
    tile_order: cute.Tensor,
    out_rgb: cute.Tensor,
    out_alpha: cute.Tensor,
    out_normals: cute.Tensor,
    out_final_t: cute.Tensor,
    out_last_local: cute.Tensor,
    out_counts: cute.Tensor,
    out_packed_fwd: cute.Tensor,
    out_packed_bwd: cute.Tensor,
    ckpt_cnt: cute.Tensor,
    ckpt_meta: cute.Tensor,
    ckpt_buf: cute.Tensor,
    tile_lseg: cute.Tensor,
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
    use_aos: cutlass.Constexpr,
    fwd_stride: cutlass.Constexpr,
    use_lpt: cutlass.Constexpr = False,
    cull: cutlass.Constexpr = True,
    split_ckpts: cutlass.Constexpr = 0,
    split_stride: cutlass.Constexpr = _BWD_SPLIT_STRIDE_EVAL3D,
):
    in_count = n_images * n_gauss_per_batch
    if cutlass.const_expr(use_aos) and in_count > 0 and n_isects > 0:
        _pack_aos_eval3d_kernel(
            means,
            quats,
            scales,
            colors,
            opacities,
            ray_o,
            out_packed_fwd,
            out_packed_bwd,
            in_count,
            n_cameras,
            n_gauss_per_batch,
            cdim,
            use_hit_distance,
            return_normals,
            pinhole_inline,
            save_bwd_state,
            fwd_stride,
        ).launch(grid=[(in_count + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
        if cutlass.const_expr(split_ckpts > 0):
            _zero_i32_one_eval3d_kernel(ckpt_cnt).launch(
                grid=[1, 1, 1], block=[1, 1, 1], stream=stream
            )
        if cutlass.const_expr(tile_size == 16):
            _forward_eval3d_fused_256_kernel(
                out_packed_fwd,
                ray_o,
                ray_d,
                ray_valid,
                offsets,
                flatten_ids,
                backgrounds,
                masks,
                pair_count,
                tile_order,
                out_rgb,
                out_alpha,
                out_normals,
                out_final_t,
                out_last_local,
                out_counts,
                ckpt_cnt,
                ckpt_meta,
                ckpt_buf,
                tile_lseg,
                n_images,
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
                has_pair_count,
                save_bwd_state,
                fwd_stride,
                use_lpt,
                cull,
                split_ckpts,
                split_stride,
            ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[256, 1, 1], stream=stream)
        else:
            _forward_eval3d_multipix_kernel(
                out_packed_fwd,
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
                fwd_stride,
                cull,
            ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[32, 1, 1], stream=stream)
    else:
        block_sz: cutlass.Constexpr = min(256, ((tile_size * tile_size + 31) // 32) * 32)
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
