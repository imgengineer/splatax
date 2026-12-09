# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL Eval3D world-space ray-Gaussian rasterizer with AoS cp.async & SMEM warp-merge."""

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
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ..pallas._vma import vary_outputs, vma_bwd, vma_fwd
from . import half2
from ._common import (
    _NEG_HALF_LOG2E,
    _cp_async_16,
    _ld_global_v2_f32,
    _ld_global_v4_f32,
    _red_add_gpu,
    _st_global_v4_f32,
    _syncthreads_or,
    _warp_sum,
    _zero_vec4,
)


def _should_use_aos_eval3d(
    tile_size: int,
    cdim: int,
    bn_count: int,
    in_count: int,
    n_isects: int,
    save_bwd_state: bool,
) -> bool:
    """Gate precomputed AoS packing for 8x8 and 16x16 Eval3D tiles with cdim <= 4."""
    return (
        tile_size in (8, 16)
        and cdim <= 4
        and bn_count > 0
        and in_count > 0
        and n_isects > 0
        and (save_bwd_state or n_isects >= 2 * in_count)
    )


def _eval3d_fwd_stride(cdim: int, use_hit_distance: bool, return_normals: bool) -> int:
    """16B-aligned float32 stride for precomputed Eval3D forward AoS tuples."""
    n_col = cdim - 1 if use_hit_distance else cdim
    raw = 13 + n_col + (3 if return_normals else 0) + (3 if use_hit_distance else 0)
    return ((raw + 3) // 4) * 4


@cute.jit
def _sum_4w_field(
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
    """Combine 4 per-warp SMEM gradient slots for one field."""
    return (
        (s_wgrad[w0 + f_idx] if h0 != 0 else cute.Float32(0.0))
        + (s_wgrad[w1 + f_idx] if h1 != 0 else cute.Float32(0.0))
        + (s_wgrad[w2 + f_idx] if h2 != 0 else cute.Float32(0.0))
        + (s_wgrad[w3 + f_idx] if h3 != 0 else cute.Float32(0.0))
    )


@cute.jit
def _flush_4w_field(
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
    """Combine 4 per-warp SMEM gradient slots for one field and emit red.gpu if nonzero."""
    v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, f_idx, h0, h1, h2, h3)
    if v != 0.0:
        _red_add_gpu(ptr_out, v)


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
        qn_inv = cute.rsqrt(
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
):
    """1-warp (8x8) or 4-warp (16x16) 2-pixel/lane Eval3D fwd with double-buffered cp.async AoS."""
    tid, _, _ = cute.arch.thread_idx()
    tile_global, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid // 32

    n_warps: cutlass.Constexpr = 4 if tile_size == 16 else 1
    fwd_batch: cutlass.Constexpr = 32
    n_vecs: cutlass.Constexpr = fwd_stride // 4
    n_col_stored: cutlass.Constexpr = cdim - 1 if use_hit_distance else cdim
    nor_off: cutlass.Constexpr = 13 + n_col_stored
    sc_off: cutlass.Constexpr = nor_off + (3 if return_normals else 0)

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
    if not tile_enabled:
        end = start

    smem = SmemAllocator()
    s_fgid = smem.allocate_tensor(cutlass.Int32, cute.make_layout(2 * fwd_batch), byte_alignment=16)
    s_fwd = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(2 * fwd_batch * fwd_stride), byte_alignment=16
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
                inv_d = cute.rsqrt(dc0 * dc0 + dc1 * dc1 + cute.Float32(1.0))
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

    batch_start = start
    if batch_start < end:
        cur = cutlass.Int32(0)
        batch_len = cute.min(cutlass.Int32(fwd_batch), end - batch_start)
        if lane < batch_len:
            fg0 = flatten_ids[batch_start + lane]
            if warp == 0:
                s_fgid[lane] = fg0
            if fg0 >= 0:
                sm0 = lane * fwd_stride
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
                        s_fgid[nxt_off + lane] = fg_n
                    if fg_n >= 0:
                        sm_n = (nxt_off + lane) * fwd_stride
                        gf_n = fg_n * fwd_stride
                        for v in cutlass.range_constexpr(n_vecs):
                            if v % n_warps == warp:
                                _cp_async_16(
                                    s_fwd.iterator + sm_n + v * 4,
                                    packed_fwd.iterator + gf_n + v * 4,
                                )
                cute.arch.cp_async_commit_group()

            cur_off = cur * fwd_batch
            if done_a[0] == 0 or done_a[1] == 0:
                k = cutlass.Int32(0)
                while k < batch_len and (done_a[0] == 0 or done_a[1] == 0):
                    flat_g = s_fgid[cur_off + k]
                    if flat_g < 0:
                        done_a[0] = cutlass.Int32(1)
                        done_a[1] = cutlass.Int32(1)
                    else:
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
                                    alpha = cute.arch.fmin(
                                        cute.Float32(MAX_ALPHA),
                                        op * cute.exp2(cute.Float32(_NEG_HALF_LOG2E) * dist2),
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
                                                hd = cute.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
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
                                            last_a[p] = (batch_start - start) + k
                                            cnt_a[p] = cnt_a[p] + 1
                    k += 1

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
                    qn_inv = cute.rsqrt(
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
                            alpha = cute.arch.fmin(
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
    else:
        for local in range(tid, pixels_per_tile, block_sz):
            ly = local // tile_size
            px = tx * tile_size + (local - ly * tile_size)
            py = ty * tile_size + ly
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
                        g_local = flat_g - (flat_g // n_gauss_per_batch) * n_gauss_per_batch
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
    out_packed_fwd: cute.Tensor,
    out_packed_bwd: cute.Tensor,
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
        aos_block: cutlass.Constexpr = 128 if tile_size == 16 else 32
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
        ).launch(grid=[n_images * tiles_x * tiles_y, 1, 1], block=[aos_block, 1, 1], stream=stream)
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
                g_means,
                g_quats,
                g_scales,
                g_colors,
                g_opacities,
                g_bg,
                g_ro,
                g_rd,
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
            ).launch(
                grid=[n_images * tiles_x * tiles_y, 1, 1], block=[aos_block, 1, 1], stream=stream
            )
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


@functools.lru_cache(maxsize=256)
def _get_eval3d_fwd_call(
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
    save_bwd_state: bool,
):
    from cutlass.jax import cutlass_call

    pixels = n_imgs * height * width
    bn_count = B * N
    in_count = n_imgs * N
    use_aos = _should_use_aos_eval3d(tile_size, cdim, bn_count, in_count, n_isects, save_bwd_state)
    fwd_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals) if use_aos else 16
    packed_fwd_elems = in_count * fwd_stride if use_aos else 1
    packed_bwd_elems = bn_count * 16 if (use_aos and save_bwd_state) else 1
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
            jax.ShapeDtypeStruct((packed_fwd_elems,), jnp.float32),
            jax.ShapeDtypeStruct((packed_bwd_elems,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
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
        use_aos=use_aos,
        fwd_stride=fwd_stride,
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
    compute_ray_grad: bool,
    has_alpha_grad: bool,
    has_normal_grad: bool,
):
    from cutlass.jax import cutlass_call

    bn_alloc = max(B * N, 1)
    in_alloc = max(n_imgs * N, 1)
    pixels = n_imgs * height * width
    ro_alloc = (
        (max(n_imgs * 16, 1) if pinhole_inline else max(pixels * 3, 1)) if compute_ray_grad else 1
    )
    rd_alloc = max(pixels * 3, 1) if (compute_ray_grad and not pinhole_inline) else 1
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, True)
    fwd_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals) if use_aos else 16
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
            jax.ShapeDtypeStruct((ro_alloc,), jnp.float32),
            jax.ShapeDtypeStruct((rd_alloc,), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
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
        use_aos=use_aos,
        fwd_stride=fwd_stride,
        compute_ray_grad=compute_ray_grad,
        has_alpha_grad=has_alpha_grad,
        has_normal_grad=has_normal_grad,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(13, 31)),
)
@vary_outputs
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
    compute_ray_grad: bool,
):
    del compute_ray_grad
    fwd = _get_eval3d_fwd_call(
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
        False,
    )
    rgb, alpha, rnor, _, last_local, cnt, _, _ = fwd(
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
    compute_ray_grad,
):
    del compute_ray_grad
    ro_pert = bool(ro_a.perturbed)
    rd_pert = bool(rd_a.perturbed)
    m_bn = m_bn.value
    q_bn = q_bn.value
    s_bn = s_bn.value
    col_in = col_in.value
    opa_in = opa_in.value
    bg = bg.value
    ro_a = ro_a.value
    rd_a = rd_a.value
    rv_a = rv_a.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    fwd = _get_eval3d_fwd_call(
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
        True,
    )
    rgb, alpha, rnor, final_t, last_local, cnt, packed_fwd, packed_bwd = fwd(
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
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, True)
    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    if use_aos:
        saved_soa = (dummy1, dummy1, dummy1, dummy1, dummy1)
    else:
        saved_soa = (m_bn, q_bn, s_bn, col_in, opa_in)
        packed_fwd = dummy1
        packed_bwd = dummy1
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    ), (
        *saved_soa,
        packed_fwd,
        packed_bwd,
        bg,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        () if ro_pert else None,
        () if rd_pert else None,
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
    compute_ray_grad,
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
        packed_fwd,
        packed_bwd,
        bg,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        ro_pert_flag,
        rd_pert_flag,
    ) = res
    ro_pert = ro_pert_flag is not None
    rd_pert = rd_pert_flag is not None
    eff_ray_grad = bool(compute_ray_grad) and (ro_pert or rd_pert)
    v_rgb, v_alpha, v_rnor, _, _ = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    has_normal_grad = return_normals and (not isinstance(v_rnor, SymZero))
    pixels = n_imgs * height * width
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, True)
    v_rgb_arr = (
        jnp.zeros((pixels * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_arr = (
        jnp.zeros((1 if use_aos else pixels,), dtype=jnp.float32)
        if not has_alpha_grad
        else v_alpha.astype(jnp.float32).reshape(-1)
    )
    v_rnor_arr = (
        jnp.zeros((1 if (use_aos or not return_normals) else pixels * 3,), dtype=jnp.float32)
        if not has_normal_grad
        else v_rnor.astype(jnp.float32).reshape(-1)
    )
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
        eff_ray_grad,
        has_alpha_grad,
        has_normal_grad,
    )
    gm, gq, gs, gcol, gop, gbg, gro, grd = bwd(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        packed_fwd,
        packed_bwd,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb_arr,
        v_alpha_arr,
        v_rnor_arr,
    )
    if eff_ray_grad:
        g_ro_out = gro[: ro_a.size] if ro_pert else None
        g_rd_out = (
            (jnp.zeros_like(rd_a) if pinhole_inline else grd[: rd_a.size]) if rd_pert else None
        )
    else:
        g_ro_out = jnp.zeros_like(ro_a) if ro_pert else None
        g_rd_out = jnp.zeros_like(rd_a) if rd_pert else None
    return (
        gm[: B * N * 3].reshape(B, N, 3),
        gq[: B * N * 4].reshape(B, N, 4),
        gs[: B * N * 3].reshape(B, N, 3),
        gcol[: n_imgs * N * cdim].reshape(n_imgs * N, cdim),
        gop[: n_imgs * N],
        gbg if has_bg else jnp.zeros_like(bg),
        g_ro_out,
        g_rd_out,
        None,
        None,
        None,
        None,
        None,
    )


_eval3d_cute_op.defvjp(vma_fwd(_eval3d_cute_fwd), vma_bwd(_eval3d_cute_bwd), symbolic_zeros=True)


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
    compute_ray_grad: bool = True,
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
    out_shape = (*batch_shape, C, image_height, image_width)
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        return (
            jnp.zeros((*out_shape, D), dtype=jnp.float32),
            jnp.zeros((*out_shape, 1), dtype=jnp.float32),
            jnp.zeros((*out_shape, 3), dtype=jnp.float32) if return_normals else None,
            jnp.zeros((n_imgs * image_height * image_width,), dtype=jnp.int32)
            if return_last_ids
            else None,
            jnp.zeros(out_shape, dtype=jnp.int32) if return_sample_counts else None,
        )

    means_bn = means.astype(jnp.float32).reshape(B, N, 3)
    quats_bn = quats.astype(jnp.float32).reshape(B, N, 4)
    scales_bn = scales.astype(jnp.float32).reshape(B, N, 3)
    colors_in = colors.astype(jnp.float32).reshape(n_imgs * N, D)
    opas_in = opacities.astype(jnp.float32).reshape(n_imgs * N)
    pinhole_inline = pinhole_cam is not None
    if pinhole_inline:
        ro_raw = pinhole_cam.astype(jnp.float32).reshape(-1)
        ro_1d = ro_raw if compute_ray_grad else jax.lax.stop_gradient(ro_raw)
        rd_1d = jnp.zeros((1,), dtype=jnp.float32)
        rv_1d = jnp.zeros((1,), dtype=jnp.int8)
    else:
        assert ray_o is not None and ray_d is not None and ray_valid is not None
        ro_raw = (
            jnp.broadcast_to(ray_o, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
        rd_raw = (
            jnp.broadcast_to(ray_d, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
        ro_1d = ro_raw if compute_ray_grad else jax.lax.stop_gradient(ro_raw)
        rd_1d = rd_raw if compute_ray_grad else jax.lax.stop_gradient(rd_raw)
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
        else _normalize_backgrounds(backgrounds, (*batch_shape, C), n_imgs, D, jnp.float32).reshape(
            -1
        )
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, (*batch_shape, C), n_imgs, TH, TW, jnp.int8).reshape(-1)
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
        bool(compute_ray_grad),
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
