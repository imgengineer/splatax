# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU tile intersection (AABB + AccuTile), depth-first radix sort & offset encode."""

from __future__ import annotations

import functools

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from .._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, bits_for_count
from . import half2
from .pair_sort import compact_sort_scan_by_depth, sort_pairs_by_tile


def _bucket_pairs(n: int) -> int:
    """Round pair buffer capacity up to a small set of power-of-2 / half-step buckets."""
    if n <= 1024:
        return 1024
    bit = 1 << (n - 1).bit_length()
    half = (bit >> 1) + (bit >> 2)
    return half if n <= half else bit


@cute.jit
def _store_tile_key(buf: cute.Tensor, slot, key_v: cutlass.Uint32):
    if cutlass.const_expr(buf.element_type == cutlass.Int16):
        buf[slot] = cutlass.Int16(key_v)
    elif cutlass.const_expr(buf.element_type == cutlass.Uint16):
        buf[slot] = cutlass.Uint16(key_v)
    else:
        buf[slot] = key_v


@cute.jit
def _accutile_chord(px, py, a, b, c, disc, t, is_y, coord):
    pu, pv, coeff = px, py, c
    if is_y:
        pu, pv, coeff = py, px, a
    delta = coord - pu
    # Explicitly rounded, like the discriminant: left to the compiler, each kernel fuses
    # these products into the sums its own way, and the count and emit kernels then
    # disagree on a tile range whose end lies within an ulp of a tile boundary.
    rad = cute.max(
        half2.ffma(delta, half2.fmul(disc, delta), half2.fmul(t, coeff)), cute.Float32(0.0)
    )
    root = cute.sqrt(rad)
    mid = half2.fmul(-b, delta)
    return half2.fsub(mid, root) / coeff + pv, half2.fadd(mid, root) / coeff + pv


@cute.jit
def _accutile_disc(a, b, c):
    return half2.fsub(half2.fmul(b, b), half2.fmul(a, c))


@cute.jit
def _accutile_process(
    mean_x,
    mean_y,
    a,
    b,
    c,
    opacity,
    img_id,
    flat_id,
    offset,
    tile_size,
    tile_width,
    tile_height,
    tile_n_bits,
    max_pairs,
    out_tile_keys,
    out_fids,
    emit: cutlass.Constexpr,
):
    disc = _accutile_disc(a, b, c)
    count = cutlass.Int32(0)
    if disc < 0.0 and a > 0.0 and c > 0.0 and opacity >= cute.Float32(ALPHA_THRESHOLD):
        t = cute.min(
            cute.Float32(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND),
            2.0 * cute.log(opacity / cute.Float32(ALPHA_THRESHOLD)),
        )
        if t > 0.0:
            px = mean_x - 0.5
            py = mean_y - 0.5
            x_ext = cute.sqrt(cute.max(-t * c / disc, cute.Float32(0.0)))
            y_ext = cute.sqrt(cute.max(-t * a / disc, cute.Float32(0.0)))
            xmin, xmax = px - x_ext, px + x_ext
            ymin, ymax = py - y_ext, py + y_ext
            x0 = cute.max(0, cute.min(tile_width, cutlass.Int32(cute.floor(xmin / tile_size))))
            x1 = cute.max(
                0, cute.min(tile_width, cutlass.Int32(cute.floor((xmax + tile_size) / tile_size)))
            )
            y0 = cute.max(0, cute.min(tile_height, cutlass.Int32(cute.floor(ymin / tile_size))))
            y1 = cute.max(
                0, cute.min(tile_height, cutlass.Int32(cute.floor((ymax + tile_size) / tile_size)))
            )
            if x1 > x0 and y1 > y0:
                argmin_x = py + b * x_ext / c
                argmax_x = py - b * x_ext / c
                argmin_y = px + b * y_ext / a
                argmax_y = px - b * y_ext / a
                is_y = (y1 - y0) < (x1 - x0)
                u0, u1, v0, v1 = x0, x1, y0, y1
                bu_min, bu_max, bv_min, bv_max = xmin, xmax, ymin, ymax
                arg_min, arg_max = argmin_y, argmax_y
                if is_y:
                    u0, u1, v0, v1 = y0, y1, x0, x1
                    bu_min, bu_max, bv_min, bv_max = ymin, ymax, xmin, xmax
                    arg_min, arg_max = argmin_x, argmax_x

                lower_min, lower_max = bv_max, bv_min
                line = cute.Float32(u0 * tile_size)
                if bu_min <= line and line <= bu_max:
                    lower_min, lower_max = _accutile_chord(px, py, a, b, c, disc, t, is_y, line)
                prefix = cutlass.Uint32(img_id) << cutlass.Uint32(tile_n_bits)
                for u in range(u0, u1):
                    next_line = line + cute.Float32(tile_size)
                    upper_min, upper_max = bv_max, bv_min
                    if bu_min <= next_line and next_line <= bu_max:
                        upper_min, upper_max = _accutile_chord(
                            px, py, a, b, c, disc, t, is_y, next_line
                        )
                    emin = cute.min(lower_min, upper_min)
                    emax = cute.max(lower_max, upper_max)
                    if line <= arg_min and arg_min < next_line:
                        emin = bv_min
                    if line <= arg_max and arg_max < next_line:
                        emax = bv_max
                    first = cute.max(v0, cute.min(v1, cutlass.Int32(cute.floor(emin / tile_size))))
                    end = cute.min(
                        v1, cute.max(v0, cutlass.Int32(cute.floor(emax / tile_size) + 1))
                    )
                    if cutlass.const_expr(emit):
                        for v in range(first, end):
                            slot = offset + count + (v - first)
                            if slot >= 0 and slot < max_pairs:
                                tid = u * tile_width + v if is_y else v * tile_width + u
                                key_v = prefix | cutlass.Uint32(tid)
                                _store_tile_key(out_tile_keys, slot, key_v)
                                out_fids[slot] = flat_id
                    if end > first:
                        count += end - first
                    lower_min, lower_max = upper_min, upper_max
                    line = next_line
    return count


@cute.kernel
def _count_tiles_kernel(
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    out_counts: cute.Tensor,
    n_entries: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    use_accutile: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    if i < n_entries:
        rx = radii[i * 2]
        ry = radii[i * 2 + 1]
        count = cutlass.Int32(0)
        if rx > 0 and ry > 0:
            mx = means2d[i * 2]
            my = means2d[i * 2 + 1]
            if cutlass.const_expr(use_accutile):
                count = _accutile_process(
                    mx,
                    my,
                    conics[i * 3],
                    conics[i * 3 + 1],
                    conics[i * 3 + 2],
                    opacities[i],
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    tile_size,
                    tile_width,
                    tile_height,
                    cutlass.Int32(0),
                    cutlass.Int32(0),
                    out_counts,
                    out_counts,
                    False,
                )
            else:
                x0 = cute.max(
                    0, cute.min(tile_width, cutlass.Int32(cute.floor((mx - rx) / tile_size)))
                )
                x1 = cute.max(
                    0, cute.min(tile_width, cutlass.Int32(cute.ceil((mx + rx) / tile_size)))
                )
                y0 = cute.max(
                    0, cute.min(tile_height, cutlass.Int32(cute.floor((my - ry) / tile_size)))
                )
                y1 = cute.max(
                    0, cute.min(tile_height, cutlass.Int32(cute.ceil((my + ry) / tile_size)))
                )
                if x1 > x0 and y1 > y0:
                    count = (x1 - x0) * (y1 - y0)
        out_counts[i] = count


_EMIT_THREADS = 128
_EMIT_WARPS = _EMIT_THREADS // 32
_EMIT_WCAP = 512  # SMEM pairs staged per warp (4 * 512 * 6B = 12KB u16, 16KB u32)


@cute.jit
def _emit_one_to_buf(
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    img_ids: cute.Tensor,
    i,
    dst_offset,
    dst_limit,
    dst_keys: cute.Tensor,
    dst_fids: cute.Tensor,
    n_gauss_per_img: int,
    packed: cutlass.Constexpr,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    use_accutile: cutlass.Constexpr,
):
    img_id = cutlass.Int32(img_ids[i]) if cutlass.const_expr(packed) else (i // n_gauss_per_img)
    mx = means2d[i * 2]
    my = means2d[i * 2 + 1]
    if cutlass.const_expr(use_accutile):
        _accutile_process(
            mx,
            my,
            conics[i * 3],
            conics[i * 3 + 1],
            conics[i * 3 + 2],
            opacities[i],
            img_id,
            i,
            dst_offset,
            tile_size,
            tile_width,
            tile_height,
            tile_n_bits,
            dst_limit,
            dst_keys,
            dst_fids,
            True,
        )
    else:
        rx = radii[i * 2]
        ry = radii[i * 2 + 1]
        x0 = cute.max(0, cute.min(tile_width, cutlass.Int32(cute.floor((mx - rx) / tile_size))))
        x1 = cute.max(0, cute.min(tile_width, cutlass.Int32(cute.ceil((mx + rx) / tile_size))))
        y0 = cute.max(0, cute.min(tile_height, cutlass.Int32(cute.floor((my - ry) / tile_size))))
        y1 = cute.max(0, cute.min(tile_height, cutlass.Int32(cute.ceil((my + ry) / tile_size))))
        prefix = cutlass.Uint32(img_id) << cutlass.Uint32(tile_n_bits)
        slot = dst_offset
        for ty in range(y0, y1):
            for tx in range(x0, x1):
                if slot >= 0 and slot < dst_limit:
                    key_v = prefix | cutlass.Uint32(ty * tile_width + tx)
                    _store_tile_key(dst_keys, slot, key_v)
                    dst_fids[slot] = i
                slot += 1


@cute.jit
def _emit_one_coop(
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    img_ids: cute.Tensor,
    i_l,
    off_l,
    lane,
    w_sm,
    s_keys: cute.Tensor,
    s_fids: cute.Tensor,
    out_tile_keys: cute.Tensor,
    out_fids: cute.Tensor,
    n_gauss_per_img: int,
    packed: cutlass.Constexpr,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    use_accutile: cutlass.Constexpr,
):
    """32-lane warp-cooperative coalesced emit for a single Gaussian."""
    img_l = cutlass.Int32(img_ids[i_l]) if cutlass.const_expr(packed) else (i_l // n_gauss_per_img)
    prefix_l = cutlass.Uint32(img_l) << cutlass.Uint32(tile_n_bits)
    mx = means2d[i_l * 2]
    my = means2d[i_l * 2 + 1]
    if cutlass.const_expr(not use_accutile):
        rx = radii[i_l * 2]
        ry = radii[i_l * 2 + 1]
        x0 = cute.max(0, cute.min(tile_width, cutlass.Int32(cute.floor((mx - rx) / tile_size))))
        x1 = cute.max(0, cute.min(tile_width, cutlass.Int32(cute.ceil((mx + rx) / tile_size))))
        y0 = cute.max(0, cute.min(tile_height, cutlass.Int32(cute.floor((my - ry) / tile_size))))
        y1 = cute.max(0, cute.min(tile_height, cutlass.Int32(cute.ceil((my + ry) / tile_size))))
        nx = x1 - x0
        ny = y1 - y0
        if nx > 0 and ny > 0:
            tot = nx * ny
            p = lane
            while p < tot:
                slot = off_l + p
                if slot >= 0 and slot < max_pairs:
                    dy_i = p // nx
                    dx_i = p - dy_i * nx
                    key_v = prefix_l | cutlass.Uint32((y0 + dy_i) * tile_width + (x0 + dx_i))
                    _store_tile_key(out_tile_keys, slot, key_v)
                    out_fids[slot] = i_l
                p += 32
    else:
        a = conics[i_l * 3]
        b = conics[i_l * 3 + 1]
        c = conics[i_l * 3 + 2]
        op = opacities[i_l]
        disc = _accutile_disc(a, b, c)
        if disc < 0.0 and a > 0.0 and c > 0.0 and op >= cute.Float32(ALPHA_THRESHOLD):
            t = cute.min(
                cute.Float32(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND),
                2.0 * cute.log(op / cute.Float32(ALPHA_THRESHOLD)),
            )
            if t > 0.0:
                px = mx - 0.5
                py = my - 0.5
                x_ext = cute.sqrt(cute.max(-t * c / disc, cute.Float32(0.0)))
                y_ext = cute.sqrt(cute.max(-t * a / disc, cute.Float32(0.0)))
                xmin, xmax = px - x_ext, px + x_ext
                ymin, ymax = py - y_ext, py + y_ext
                x0 = cute.max(0, cute.min(tile_width, cutlass.Int32(cute.floor(xmin / tile_size))))
                x1 = cute.max(
                    0,
                    cute.min(tile_width, cutlass.Int32(cute.floor((xmax + tile_size) / tile_size))),
                )
                y0 = cute.max(0, cute.min(tile_height, cutlass.Int32(cute.floor(ymin / tile_size))))
                y1 = cute.max(
                    0,
                    cute.min(
                        tile_height, cutlass.Int32(cute.floor((ymax + tile_size) / tile_size))
                    ),
                )
                if x1 > x0 and y1 > y0:
                    argmin_x = py + b * x_ext / c
                    argmax_x = py - b * x_ext / c
                    argmin_y = px + b * y_ext / a
                    argmax_y = px - b * y_ext / a
                    is_y = (y1 - y0) < (x1 - x0)
                    u0, u1, v0, v1 = x0, x1, y0, y1
                    bu_min, bu_max, bv_min, bv_max = xmin, xmax, ymin, ymax
                    arg_min, arg_max = argmin_y, argmax_y
                    if is_y:
                        u0, u1, v0, v1 = y0, y1, x0, x1
                        bu_min, bu_max, bv_min, bv_max = ymin, ymax, xmin, xmax
                        arg_min, arg_max = argmin_x, argmax_x

                    cur_off = off_l
                    u_base = u0
                    while u_base < u1:
                        u = u_base + lane
                        first_u = cutlass.Int32(0)
                        end_u = cutlass.Int32(0)
                        len_u = cutlass.Int32(0)
                        if u < u1:
                            line = cute.Float32(u * tile_size)
                            next_line = line + cute.Float32(tile_size)
                            lmin, lmax = bv_max, bv_min
                            if bu_min <= line and line <= bu_max:
                                lmin, lmax = _accutile_chord(px, py, a, b, c, disc, t, is_y, line)
                            umin, umax = bv_max, bv_min
                            if bu_min <= next_line and next_line <= bu_max:
                                umin, umax = _accutile_chord(
                                    px, py, a, b, c, disc, t, is_y, next_line
                                )
                            emin = cute.min(lmin, umin)
                            emax = cute.max(lmax, umax)
                            if line <= arg_min and arg_min < next_line:
                                emin = bv_min
                            if line <= arg_max and arg_max < next_line:
                                emax = bv_max
                            first_u = cute.max(
                                v0, cute.min(v1, cutlass.Int32(cute.floor(emin / tile_size)))
                            )
                            end_u = cute.min(
                                v1,
                                cute.max(v0, cutlass.Int32(cute.floor(emax / tile_size) + 1)),
                            )
                            if end_u > first_u:
                                len_u = end_u - first_u

                        inc_u = len_u
                        for level in cutlass.range_constexpr(5):
                            nb = cute.arch.shuffle_sync_up(inc_u, 1 << level)
                            if lane >= (1 << level):
                                inc_u += nb
                        pref_u = inc_u - len_u
                        chunk_tot = cute.arch.shuffle_sync(inc_u, 31)

                        if chunk_tot > 0:
                            if chunk_tot <= _EMIT_WCAP:
                                if len_u > 0:
                                    for v in range(first_u, end_u):
                                        tid_v = u * tile_width + v if is_y else v * tile_width + u
                                        key_v = prefix_l | cutlass.Uint32(tid_v)
                                        s_pos = w_sm + pref_u + (v - first_u)
                                        _store_tile_key(s_keys, s_pos, key_v)
                                        s_fids[s_pos] = i_l
                                cute.arch.sync_warp()
                                p = lane
                                while p < chunk_tot:
                                    slot = cur_off + p
                                    if slot >= 0 and slot < max_pairs:
                                        out_tile_keys[slot] = s_keys[w_sm + p]
                                        out_fids[slot] = s_fids[w_sm + p]
                                    p += 32
                                cute.arch.sync_warp()
                            else:
                                if len_u > 0:
                                    for v in range(first_u, end_u):
                                        slot = cur_off + pref_u + (v - first_u)
                                        if slot >= 0 and slot < max_pairs:
                                            tid_v = (
                                                u * tile_width + v if is_y else v * tile_width + u
                                            )
                                            key_v = prefix_l | cutlass.Uint32(tid_v)
                                            _store_tile_key(out_tile_keys, slot, key_v)
                                            out_fids[slot] = i_l
                        cur_off += chunk_tot
                        u_base += 32


@cute.kernel
def _emit_tiles_kernel(
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    img_ids: cute.Tensor,
    order: cute.Tensor,  # [n_entries] i32 (or [1] when ordered=False)
    counts_ord: cute.Tensor,
    end_offsets_ord: cute.Tensor,
    vis_count: cute.Tensor,  # [1] i32 (used when has_vis_count=True)
    out_tile_keys: cute.Tensor,
    out_fids: cute.Tensor,
    n_entries: int,
    n_gauss_per_img: int,
    packed: cutlass.Constexpr,
    ordered: cutlass.Constexpr,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    use_accutile: cutlass.Constexpr,
    has_vis_count: cutlass.Constexpr,
):
    """Warp-staged coalesced & large-Gaussian cooperative tile pair emitter."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    eff_n = (
        cute.min(cute.max(vis_count[0], cutlass.Int32(0)), cutlass.Int32(n_entries))
        if cutlass.const_expr(has_vis_count)
        else cutlass.Int32(n_entries)
    )
    if bidx * _EMIT_THREADS < eff_n:
        lane = tid & 31
        warp = tid >> 5
        j = bidx * _EMIT_THREADS + tid

        smem = SmemAllocator()
        s_keys = smem.allocate_tensor(
            out_tile_keys.element_type,
            cute.make_layout(_EMIT_WARPS * _EMIT_WCAP),
            byte_alignment=16,
        )
        s_fids = smem.allocate_tensor(
            cutlass.Int32, cute.make_layout(_EMIT_WARPS * _EMIT_WCAP), byte_alignment=16
        )
        w_sm = warp * _EMIT_WCAP

        cnt = cutlass.Int32(0)
        end_off = cutlass.Int32(0)
        if j < eff_n:
            cnt = counts_ord[j]
            end_off = end_offsets_ord[j]
        else:
            end_off = end_offsets_ord[eff_n - 1]
        offset = end_off - cnt

        active_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(cnt > 0))
        if active_mask != cutlass.Uint32(0):
            w_start = cute.arch.shuffle_sync(offset, 0)
            w_end = cute.arch.shuffle_sync(end_off, 31)
            w_total = w_end - w_start
            if w_total > 0 and w_start < max_pairs:
                i_val = cutlass.Int32(0)
                if cnt > 0:
                    i_val = order[j] if cutlass.const_expr(ordered) else j
                large_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(cnt > 32))
                if large_mask == cutlass.Uint32(0) and w_total <= _EMIT_WCAP:
                    if cnt > 0:
                        _emit_one_to_buf(
                            means2d,
                            radii,
                            conics,
                            opacities,
                            img_ids,
                            i_val,
                            w_sm + (offset - w_start),
                            w_sm + _EMIT_WCAP,
                            s_keys,
                            s_fids,
                            n_gauss_per_img,
                            packed,
                            tile_size,
                            tile_width,
                            tile_height,
                            tile_n_bits,
                            use_accutile,
                        )
                    cute.arch.sync_warp()
                    p = lane
                    while p < w_total:
                        slot = w_start + p
                        if slot >= 0 and slot < max_pairs:
                            out_tile_keys[slot] = s_keys[w_sm + p]
                            out_fids[slot] = s_fids[w_sm + p]
                        p += 32
                else:
                    q = cutlass.Int32(0)
                    while q < 4:
                        l0 = q * 8
                        l1 = l0 + 8
                        q_act = (active_mask >> cutlass.Uint32(l0)) & cutlass.Uint32(0xFF)
                        if q_act != cutlass.Uint32(0):
                            q_start = cute.arch.shuffle_sync(offset, l0)
                            q_end = cute.arch.shuffle_sync(end_off, l1 - 1)
                            q_tot = q_end - q_start
                            if q_tot > 0 and q_start < max_pairs:
                                q_large = (large_mask >> cutlass.Uint32(l0)) & cutlass.Uint32(0xFF)
                                if q_large == cutlass.Uint32(0):
                                    if lane >= l0 and lane < l1 and cnt > 0:
                                        _emit_one_to_buf(
                                            means2d,
                                            radii,
                                            conics,
                                            opacities,
                                            img_ids,
                                            i_val,
                                            w_sm + (offset - q_start),
                                            w_sm + _EMIT_WCAP,
                                            s_keys,
                                            s_fids,
                                            n_gauss_per_img,
                                            packed,
                                            tile_size,
                                            tile_width,
                                            tile_height,
                                            tile_n_bits,
                                            use_accutile,
                                        )
                                    cute.arch.sync_warp()
                                    p = lane
                                    while p < q_tot:
                                        slot = q_start + p
                                        if slot >= 0 and slot < max_pairs:
                                            out_tile_keys[slot] = s_keys[w_sm + p]
                                            out_fids[slot] = s_fids[w_sm + p]
                                        p += 32
                                    cute.arch.sync_warp()
                                else:
                                    rem = q_act
                                    while rem != cutlass.Uint32(0):
                                        lsb = rem & (cutlass.Uint32(0) - rem)
                                        bit = cutlass.Int32(cute.arch.popc(lsb - cutlass.Uint32(1)))
                                        src_l = l0 + bit
                                        i_l = cute.arch.shuffle_sync(i_val, src_l)
                                        off_l = cute.arch.shuffle_sync(offset, src_l)
                                        if off_l < max_pairs:
                                            _emit_one_coop(
                                                means2d,
                                                radii,
                                                conics,
                                                opacities,
                                                img_ids,
                                                i_l,
                                                off_l,
                                                lane,
                                                w_sm,
                                                s_keys,
                                                s_fids,
                                                out_tile_keys,
                                                out_fids,
                                                n_gauss_per_img,
                                                packed,
                                                tile_size,
                                                tile_width,
                                                tile_height,
                                                tile_n_bits,
                                                max_pairs,
                                                use_accutile,
                                            )
                                        rem = rem & (rem - cutlass.Uint32(1))
                        q += 1


@cute.kernel
def _emit_tiles_accutile_kernel(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    img_ids: cute.Tensor,
    order: cute.Tensor,  # [n_entries] i32 (or [1] when ordered=False)
    counts_ord: cute.Tensor,
    end_offsets_ord: cute.Tensor,
    vis_count: cute.Tensor,  # [1] i32 (used when has_vis_count=True)
    out_tile_keys: cute.Tensor,
    out_fids: cute.Tensor,
    n_entries: int,
    n_gauss_per_img: int,
    packed: cutlass.Constexpr,
    ordered: cutlass.Constexpr,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    has_vis_count: cutlass.Constexpr,
):
    """Zero-SMEM hybrid AccuTile emitter: direct per-thread (<32) + warp-coop coalesced (>=32)."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    eff_n = (
        cute.min(cute.max(vis_count[0], cutlass.Int32(0)), cutlass.Int32(n_entries))
        if cutlass.const_expr(has_vis_count)
        else cutlass.Int32(n_entries)
    )
    if bidx * 256 < eff_n:
        lane = tid & 31
        j = bidx * 256 + tid
        cnt = cutlass.Int32(0)
        offset = cutlass.Int32(0)
        i_val = cutlass.Int32(0)
        if j < eff_n:
            cnt = counts_ord[j]
            if cnt > 0:
                offset = end_offsets_ord[j] - cnt
                i_val = order[j] if cutlass.const_expr(ordered) else j

        # Fast zero-SMEM per-thread path for small Gaussians (0 < cnt < 32).
        if cnt > 0 and cnt < 32:
            img_id = (
                cutlass.Int32(img_ids[i_val])
                if cutlass.const_expr(packed)
                else (i_val // n_gauss_per_img)
            )
            _accutile_process(
                means2d[i_val * 2],
                means2d[i_val * 2 + 1],
                conics[i_val * 3],
                conics[i_val * 3 + 1],
                conics[i_val * 3 + 2],
                opacities[i_val],
                img_id,
                i_val,
                offset,
                tile_size,
                tile_width,
                tile_height,
                tile_n_bits,
                max_pairs,
                out_tile_keys,
                out_fids,
                True,
            )

        # Zero-SMEM 32-lane warp-cooperative v-coalesced emit for giant Gaussians (cnt >= 32).
        big_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(cnt >= 32))
        while big_mask != cutlass.Uint32(0):
            src_l = cutlass.Int32(cute.arch.clz(cute.arch.brev(big_mask)))
            big_mask = big_mask & (big_mask - cutlass.Uint32(1))
            i_l = cute.arch.shuffle_sync(i_val, src_l)
            off_l = cute.arch.shuffle_sync(offset, src_l)
            if off_l < max_pairs:
                img_l = (
                    cutlass.Int32(img_ids[i_l])
                    if cutlass.const_expr(packed)
                    else (i_l // n_gauss_per_img)
                )
                prefix_l = cutlass.Uint32(img_l) << cutlass.Uint32(tile_n_bits)
                mx = means2d[i_l * 2]
                my = means2d[i_l * 2 + 1]
                a = conics[i_l * 3]
                b = conics[i_l * 3 + 1]
                c = conics[i_l * 3 + 2]
                op = opacities[i_l]
                disc = _accutile_disc(a, b, c)
                if disc < 0.0 and a > 0.0 and c > 0.0 and op >= cute.Float32(ALPHA_THRESHOLD):
                    t = cute.min(
                        cute.Float32(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND),
                        2.0 * cute.log(op / cute.Float32(ALPHA_THRESHOLD)),
                    )
                    if t > 0.0:
                        px = mx - 0.5
                        py = my - 0.5
                        x_ext = cute.sqrt(cute.max(-t * c / disc, cute.Float32(0.0)))
                        y_ext = cute.sqrt(cute.max(-t * a / disc, cute.Float32(0.0)))
                        xmin, xmax = px - x_ext, px + x_ext
                        ymin, ymax = py - y_ext, py + y_ext
                        x0 = cute.max(
                            0, cute.min(tile_width, cutlass.Int32(cute.floor(xmin / tile_size)))
                        )
                        x1 = cute.max(
                            0,
                            cute.min(
                                tile_width,
                                cutlass.Int32(cute.floor((xmax + tile_size) / tile_size)),
                            ),
                        )
                        y0 = cute.max(
                            0, cute.min(tile_height, cutlass.Int32(cute.floor(ymin / tile_size)))
                        )
                        y1 = cute.max(
                            0,
                            cute.min(
                                tile_height,
                                cutlass.Int32(cute.floor((ymax + tile_size) / tile_size)),
                            ),
                        )
                        if x1 > x0 and y1 > y0:
                            argmin_x = py + b * x_ext / c
                            argmax_x = py - b * x_ext / c
                            argmin_y = px + b * y_ext / a
                            argmax_y = px - b * y_ext / a
                            is_y = (y1 - y0) < (x1 - x0)
                            u0, u1, v0, v1 = x0, x1, y0, y1
                            bu_min, bu_max, bv_min, bv_max = xmin, xmax, ymin, ymax
                            arg_min, arg_max = argmin_y, argmax_y
                            if is_y:
                                u0, u1, v0, v1 = y0, y1, x0, x1
                                bu_min, bu_max, bv_min, bv_max = ymin, ymax, xmin, xmax
                                arg_min, arg_max = argmin_x, argmax_x

                            cur_off = off_l
                            u_base = u0
                            while u_base < u1:
                                u = u_base + lane
                                first_u = cutlass.Int32(0)
                                len_u = cutlass.Int32(0)
                                if u < u1:
                                    line = cute.Float32(u * tile_size)
                                    next_line = line + cute.Float32(tile_size)
                                    lmin, lmax = bv_max, bv_min
                                    if bu_min <= line and line <= bu_max:
                                        lmin, lmax = _accutile_chord(
                                            px, py, a, b, c, disc, t, is_y, line
                                        )
                                    umin, umax = bv_max, bv_min
                                    if bu_min <= next_line and next_line <= bu_max:
                                        umin, umax = _accutile_chord(
                                            px, py, a, b, c, disc, t, is_y, next_line
                                        )
                                    emin = cute.min(lmin, umin)
                                    emax = cute.max(lmax, umax)
                                    if line <= arg_min and arg_min < next_line:
                                        emin = bv_min
                                    if line <= arg_max and arg_max < next_line:
                                        emax = bv_max
                                    first_u = cute.max(
                                        v0,
                                        cute.min(v1, cutlass.Int32(cute.floor(emin / tile_size))),
                                    )
                                    end_u = cute.min(
                                        v1,
                                        cute.max(
                                            v0, cutlass.Int32(cute.floor(emax / tile_size) + 1)
                                        ),
                                    )
                                    if end_u > first_u:
                                        len_u = end_u - first_u

                                inc_u = len_u
                                for level in cutlass.range_constexpr(5):
                                    nb = cute.arch.shuffle_sync_up(inc_u, 1 << level)
                                    if lane >= (1 << level):
                                        inc_u += nb
                                pref_u = inc_u - len_u
                                chunk_tot = cute.arch.shuffle_sync(inc_u, 31)

                                u_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(len_u > 0))
                                while u_mask != cutlass.Uint32(0):
                                    ul = cutlass.Int32(cute.arch.clz(cute.arch.brev(u_mask)))
                                    u_mask = u_mask & (u_mask - cutlass.Uint32(1))
                                    u_cur = u_base + ul
                                    fu = cute.arch.shuffle_sync(first_u, ul)
                                    lu = cute.arch.shuffle_sync(len_u, ul)
                                    pu = cute.arch.shuffle_sync(pref_u, ul)
                                    base_s = cur_off + pu
                                    p = lane
                                    while p < lu:
                                        slot = base_s + p
                                        if slot >= 0 and slot < max_pairs:
                                            v_cur = fu + p
                                            tid_v = (
                                                u_cur * tile_width + v_cur
                                                if is_y
                                                else v_cur * tile_width + u_cur
                                            )
                                            key_v = prefix_l | cutlass.Uint32(tid_v)
                                            _store_tile_key(out_tile_keys, slot, key_v)
                                            out_fids[slot] = i_l
                                        p += 32
                                cur_off += chunk_tot
                                u_base += 32


@cute.kernel
def _fill_unsorted_tail_kernel(
    tile_keys: cute.Tensor,
    fids: cute.Tensor,
    pair_count: cute.Tensor,
    max_pairs: int,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    cnt = cute.min(cute.max(pair_count[0], cutlass.Int32(0)), cutlass.Int32(max_pairs))
    idx = cnt + bidx * 256 + tid
    if idx < max_pairs:
        _store_tile_key(tile_keys, idx, cutlass.Uint32(0xFFFFFFFF))
        fids[idx] = cutlass.Int32(-1)


@cute.kernel
def _isect_offset_encode_kernel(
    isect_ids: cute.Tensor,  # [n_isects] u32 or i64
    pair_count_buf: cute.Tensor,  # [1] i32 (unused when has_pair_count=False)
    out_offsets: cute.Tensor,  # [total_tiles] i32 or i64
    n_isects: int,
    num_tiles_per_img: int,
    total_tiles: int,
    tile_n_bits: int,
    is_i64: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
):
    """Per-tile binary search lower_bound on sorted tile keys (~0.005 ms on GPU)."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    t = bidx * 256 + tid
    if t < total_tiles:
        img_id = t // num_tiles_per_img
        tile_id = t - img_id * num_tiles_per_img
        qkey = (cutlass.Uint32(img_id) << cutlass.Uint32(tile_n_bits)) | cutlass.Uint32(tile_id)
        lo = cutlass.Int32(0)
        hi = cutlass.Int32(n_isects)
        if cutlass.const_expr(has_pair_count):
            hi = cute.min(
                cute.max(cutlass.Int32(pair_count_buf[0]), cutlass.Int32(0)),
                cutlass.Int32(n_isects),
            )
        while lo < hi:
            mid = lo + ((hi - lo) >> cutlass.Int32(1))
            if cutlass.const_expr(is_i64):
                k_mid = cutlass.Uint32(cutlass.Uint64(isect_ids[mid]) >> cutlass.Uint64(32))
            elif cutlass.const_expr(isect_ids.element_type in (cutlass.Uint16, cutlass.Int16)):
                k_mid = cutlass.Uint32(isect_ids[mid]) & cutlass.Uint32(0xFFFF)
            else:
                k_mid = cutlass.Uint32(isect_ids[mid])
            if k_mid < qkey:
                lo = mid + 1
            else:
                hi = mid
        if cutlass.const_expr(is_i64):
            out_offsets[t] = cutlass.Int64(lo)
        else:
            out_offsets[t] = lo


@cute.jit
def launch_count_tiles(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    out_counts: cute.Tensor,
    *,
    n_entries: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    use_accutile: cutlass.Constexpr,
):
    _count_tiles_kernel(
        means2d,
        radii,
        conics,
        opacities,
        out_counts,
        n_entries,
        tile_size,
        tile_width,
        tile_height,
        use_accutile,
    ).launch(grid=[(n_entries + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.jit
def launch_emit_tiles(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    img_ids: cute.Tensor,
    order: cute.Tensor,
    counts_ord: cute.Tensor,
    end_offsets_ord: cute.Tensor,
    vis_count: cute.Tensor,
    out_tile_keys: cute.Tensor,
    out_fids: cute.Tensor,
    *,
    n_entries: int,
    n_gauss_per_img: int,
    packed: cutlass.Constexpr,
    ordered: cutlass.Constexpr,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    use_accutile: cutlass.Constexpr,
    fill_tail: cutlass.Constexpr = False,
    coalesced_emit: cutlass.Constexpr = False,
    has_vis_count: cutlass.Constexpr = False,
):
    if cutlass.const_expr(use_accutile and not coalesced_emit):
        _emit_tiles_accutile_kernel(
            means2d,
            conics,
            opacities,
            img_ids,
            order,
            counts_ord,
            end_offsets_ord,
            vis_count,
            out_tile_keys,
            out_fids,
            n_entries,
            n_gauss_per_img,
            packed,
            ordered,
            tile_size,
            tile_width,
            tile_height,
            tile_n_bits,
            max_pairs,
            has_vis_count,
        ).launch(grid=[(n_entries + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    else:
        _emit_tiles_kernel(
            means2d,
            radii,
            conics,
            opacities,
            img_ids,
            order,
            counts_ord,
            end_offsets_ord,
            vis_count,
            out_tile_keys,
            out_fids,
            n_entries,
            n_gauss_per_img,
            packed,
            ordered,
            tile_size,
            tile_width,
            tile_height,
            tile_n_bits,
            max_pairs,
            use_accutile,
            has_vis_count,
        ).launch(
            grid=[(n_entries + _EMIT_THREADS - 1) // _EMIT_THREADS, 1, 1],
            block=[_EMIT_THREADS, 1, 1],
            stream=stream,
        )
    if cutlass.const_expr(fill_tail):
        _fill_unsorted_tail_kernel(out_tile_keys, out_fids, end_offsets_ord, max_pairs).launch(
            grid=[(max_pairs + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream
        )


@cute.jit
def launch_isect_offset_encode(
    stream: cuda.CUstream,
    isect_ids: cute.Tensor,
    pair_count_buf: cute.Tensor,
    out_offsets: cute.Tensor,
    *,
    n_isects: int,
    num_tiles_per_img: int,
    total_tiles: int,
    tile_n_bits: int,
    is_i64: cutlass.Constexpr,
    has_pair_count: cutlass.Constexpr,
):
    if total_tiles > 0:
        _isect_offset_encode_kernel(
            isect_ids,
            pair_count_buf,
            out_offsets,
            n_isects,
            num_tiles_per_img,
            total_tiles,
            tile_n_bits,
            is_i64,
            has_pair_count,
        ).launch(grid=[(total_tiles + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@functools.lru_cache(maxsize=256)
def _get_count_call(
    n_entries: int, tile_size: int, tile_width: int, tile_height: int, use_accutile: bool
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_count_tiles,
        compile_key=launch_count_tiles,
        output_shape_dtype=jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        use_static_tensors=True,
        vmap_method="sequential",
        n_entries=n_entries,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        use_accutile=use_accutile,
    )


@functools.lru_cache(maxsize=256)
def _get_emit_call(
    n_entries: int,
    n_gauss_per_img: int,
    packed: bool,
    ordered: bool,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    alloc_pairs: int,
    use_accutile: bool,
    fill_tail: bool,
    use_u16: bool = False,
    coalesced_emit: bool = False,
    has_vis_count: bool = False,
):
    from cutlass.jax import cutlass_call

    key_out_dtype = jnp.uint16 if use_u16 else jnp.uint32
    return cutlass_call(
        launch_emit_tiles,
        compile_key=launch_emit_tiles,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((alloc_pairs,), key_out_dtype),
            jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        n_entries=n_entries,
        n_gauss_per_img=n_gauss_per_img,
        packed=packed,
        ordered=ordered,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        tile_n_bits=tile_n_bits,
        max_pairs=alloc_pairs,
        use_accutile=use_accutile,
        fill_tail=fill_tail,
        coalesced_emit=coalesced_emit,
        has_vis_count=has_vis_count,
    )


@functools.lru_cache(maxsize=256)
def _get_offset_encode_call(
    n_isects: int,
    num_tiles_per_img: int,
    total_tiles: int,
    tile_n_bits: int,
    is_i64: bool,
    is_u16: bool,
    has_pair_count: bool,
):
    from cutlass.jax import cutlass_call

    del is_u16
    out_dtype = jnp.int64 if is_i64 else jnp.int32
    return cutlass_call(
        launch_isect_offset_encode,
        compile_key=launch_isect_offset_encode,
        output_shape_dtype=jax.ShapeDtypeStruct((total_tiles,), out_dtype),
        use_static_tensors=True,
        vmap_method="sequential",
        n_isects=n_isects,
        num_tiles_per_img=num_tiles_per_img,
        total_tiles=total_tiles,
        tile_n_bits=tile_n_bits,
        is_i64=is_i64,
        has_pair_count=has_pair_count,
    )


def isect_offset_encode_cute(
    isect_ids: Array,
    n_images: int,
    tile_width: int,
    tile_height: int,
    *,
    pair_count: Array | None = None,
) -> Array:
    """CuTe GPU tile offset encoder returning ``[n_images, tile_height, tile_width]``."""
    num_tiles = tile_width * tile_height
    total_tiles = n_images * num_tiles
    tile_n_bits = bits_for_count(num_tiles)
    n_isects = int(isect_ids.shape[0])
    is_i64 = isect_ids.dtype in (jnp.int64, jnp.uint64)
    is_u16 = isect_ids.dtype == jnp.uint16
    out_dtype = jnp.int64 if jax.config.jax_enable_x64 else jnp.int32
    if total_tiles == 0 or n_isects == 0:
        return jnp.zeros((n_images, tile_height, tile_width), dtype=out_dtype)

    in_dtype = jnp.int64 if is_i64 else (jnp.uint16 if is_u16 else jnp.uint32)
    ids_in = isect_ids.astype(in_dtype).reshape(-1)
    has_pc = pair_count is not None
    pc_in = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    call = _get_offset_encode_call(
        n_isects, num_tiles, total_tiles, tile_n_bits, is_i64, is_u16, has_pc
    )
    offsets = call(ids_in, pc_in)
    return offsets.astype(out_dtype).reshape(n_images, tile_height, tile_width)


def isect_tiles_cute(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    sort: bool = True,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    conics: Array | None = None,
    opacities: Array | None = None,
    *,
    max_isects: int | None = None,
    skip_tail: bool = False,
    return_pair_count: bool = False,
    return_required: bool = False,
    coalesced_emit: bool | None = None,
):
    """CuTe GPU tile intersection with depth-first O(N) CuTe radix sort."""
    x64 = bool(jax.config.jax_enable_x64)
    key_dtype = jnp.int64 if x64 else jnp.uint32
    orig_shape = depths.shape
    n_entries = int(depths.size)
    if n_entries == 0:
        res_empty = (
            jnp.zeros(orig_shape, dtype=jnp.int32),
            jnp.zeros((0,), dtype=key_dtype),
            jnp.zeros((0,), dtype=jnp.int32),
        )
        if return_required:
            return (*res_empty, jnp.zeros((1,), dtype=jnp.int32), jnp.zeros((1,), dtype=jnp.int32))
        if return_pair_count:
            return (*res_empty, jnp.zeros((1,), dtype=jnp.int32))
        return res_empty
    if packed:
        if n_images is None or image_ids is None:
            raise ValueError("packed=True requires n_images and image_ids")
    n_gauss_per_img = 1 if packed else int(depths.shape[-1])
    n_imgs_total = int(n_images) if packed else max(n_entries // max(n_gauss_per_img, 1), 1)
    use_accutile = conics is not None and opacities is not None
    tile_n_bits = bits_for_count(tile_width * tile_height)
    num_tile_keys = max(n_imgs_total << tile_n_bits, 1)

    m2d_1d = means2d.astype(jnp.float32).reshape(-1)
    rad_1d = radii.astype(jnp.int32).reshape(-1)
    dep_1d = depths.astype(jnp.float32).reshape(-1)
    con_1d = (
        conics.astype(jnp.float32).reshape(-1) if use_accutile else jnp.zeros((1,), jnp.float32)
    )
    opa_1d = (
        opacities.astype(jnp.float32).reshape(-1) if use_accutile else jnp.zeros((1,), jnp.float32)
    )
    img_1d = (
        image_ids.astype(jnp.int32).reshape(-1)
        if (packed and image_ids is not None)
        else jnp.zeros((1,), jnp.int32)
    )

    count_call = _get_count_call(n_entries, tile_size, tile_width, tile_height, use_accutile)
    counts = count_call(m2d_1d, rad_1d, con_1d, opa_1d)

    # Depth-first ordering: for large scenes (>= 3M entries), visible-only compaction +
    # dynamic-count CuTe depth radix sort saves 150-255 us/step over full-N CUB sort.
    # For smaller/transient densification buckets (< 3M), precompiled XLA/CUB avoids
    # ~650 ms of per-bucket CuTe compilation overhead.
    use_radix = sort and num_tile_keys <= (1 << 24)
    if use_radix and n_entries >= 3_000_000:
        order, counts_ord, end_offsets_ord, vis_count_arg, pair_count_1 = (
            compact_sort_scan_by_depth(dep_1d, counts)
        )
        pair_count = pair_count_1[0]
        has_vis_count = True
    elif use_radix:
        _, order = jax.lax.sort(
            (dep_1d, jnp.arange(n_entries, dtype=jnp.int32)), num_keys=1, is_stable=True
        )
        counts_ord = counts[order]
        end_offsets_ord = jnp.cumsum(counts_ord, dtype=jnp.int32)
        pair_count = end_offsets_ord[-1]
        vis_count_arg = jnp.zeros((1,), dtype=jnp.int32)
        has_vis_count = False
    else:
        order = jnp.zeros((1,), dtype=jnp.int32)
        counts_ord = counts
        end_offsets_ord = jnp.cumsum(counts_ord, dtype=jnp.int32)
        pair_count = end_offsets_ord[-1]
        vis_count_arg = jnp.zeros((1,), dtype=jnp.int32)
        has_vis_count = False

    slice_exact: int | None = None
    is_padded = max_isects is not None
    if max_isects is None:
        if isinstance(end_offsets_ord, jax.core.Tracer):
            pairs_per_gauss = 64 if tile_size <= 8 else 32
            alloc_pairs = min(
                n_entries * tile_width * tile_height, max(n_entries * pairs_per_gauss, 8192)
            )
            is_padded = True
        else:
            total_isects = int(pair_count)
            if total_isects == 0:
                res_zero = (
                    counts.reshape(orig_shape),
                    jnp.zeros((0,), dtype=key_dtype),
                    jnp.zeros((0,), dtype=jnp.int32),
                )
                if return_required:
                    return (
                        *res_zero,
                        jnp.zeros((1,), dtype=jnp.int32),
                        jnp.zeros((1,), dtype=jnp.int32),
                    )
                if return_pair_count:
                    return (*res_zero, jnp.zeros((1,), dtype=jnp.int32))
                return res_zero
            # Bucket arena capacity so CuTe kernels stay cached across varying scene counts,
            # then slice to exact total_isects on return.
            alloc_pairs = _bucket_pairs(total_isects)
            slice_exact = total_isects
            is_padded = alloc_pairs > total_isects
    else:
        alloc_pairs = int(max_isects)
        if alloc_pairs <= 0:
            res_empty = (
                counts.reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
            )
            if return_required:
                return (*res_empty, jnp.zeros((1,), dtype=jnp.int32), pair_count.reshape(1))
            if return_pair_count:
                return (*res_empty, jnp.zeros((1,), dtype=jnp.int32))
            return res_empty

    clamped_pair_count = jnp.minimum(pair_count, jnp.int32(alloc_pairs))

    use_u16 = (not x64) and skip_tail and use_radix and num_tile_keys <= 65534
    eff_coalesced = (not use_accutile) if coalesced_emit is None else bool(coalesced_emit)
    emit_call = _get_emit_call(
        n_entries,
        n_gauss_per_img,
        packed,
        use_radix,
        tile_size,
        tile_width,
        tile_height,
        tile_n_bits,
        alloc_pairs,
        use_accutile,
        fill_tail=False,
        use_u16=use_u16,
        coalesced_emit=eff_coalesced,
        has_vis_count=has_vis_count,
    )
    tile_keys, flatten_ids = emit_call(
        m2d_1d, rad_1d, con_1d, opa_1d, img_1d, order, counts_ord, end_offsets_ord, vis_count_arg
    )

    if use_radix:
        # Eager mode slices [:slice_exact] immediately, and internal rasterization
        # passes pair_count directly to isect_offset_encode + rasterizers so tail
        # slots [pair_count, alloc_pairs) are never read.
        need_fill_tail = is_padded and slice_exact is None and not (skip_tail and not x64)
        tile_keys, flatten_ids = sort_pairs_by_tile(
            tile_keys,
            flatten_ids,
            clamped_pair_count,
            num_tile_keys,
            fill_tail=need_fill_tail,
        )
    elif sort:
        raw_u32 = jax.lax.bitcast_convert_type(dep_1d[jnp.maximum(flatten_ids, 0)], jnp.uint32)
        depth_keys = raw_u32 ^ jnp.where(
            (raw_u32 >> jnp.uint32(31)) != jnp.uint32(0),
            jnp.uint32(0xFFFFFFFF),
            jnp.uint32(0x80000000),
        )
        if is_padded:
            valid_pair = jnp.arange(alloc_pairs, dtype=jnp.int32) < clamped_pair_count
            tile_keys = jnp.where(valid_pair, tile_keys, jnp.uint32(0xFFFFFFFF))
            depth_keys = jnp.where(valid_pair, depth_keys, jnp.uint32(0xFFFFFFFF))
            flatten_ids = jnp.where(valid_pair, flatten_ids, jnp.int32(-1))
        tile_keys, depth_keys, flatten_ids = jax.lax.sort(
            (tile_keys, depth_keys, flatten_ids), num_keys=2, is_stable=True
        )
    elif is_padded and slice_exact is None:
        valid_pair = jnp.arange(alloc_pairs, dtype=jnp.int32) < clamped_pair_count
        tile_keys = jnp.where(valid_pair, tile_keys, jnp.uint32(0xFFFFFFFF))
        flatten_ids = jnp.where(valid_pair, flatten_ids, jnp.int32(-1))

    if slice_exact is not None:
        tile_keys = tile_keys[:slice_exact]
        flatten_ids = flatten_ids[:slice_exact]

    if x64:
        depth_keys = jax.lax.bitcast_convert_type(dep_1d[jnp.maximum(flatten_ids, 0)], jnp.uint32)
        if is_padded and slice_exact is None:
            depth_keys = jnp.where(flatten_ids >= 0, depth_keys, jnp.uint32(0xFFFFFFFF))
        isect_ids = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(jnp.int64)
    else:
        isect_ids = tile_keys
    if return_required:
        # Unclamped pair count == the ``max_isects`` this input needs to avoid truncation.
        return (
            counts.reshape(orig_shape),
            isect_ids,
            flatten_ids,
            clamped_pair_count.reshape(1),
            pair_count.reshape(1),
        )
    if return_pair_count:
        return counts.reshape(orig_shape), isect_ids, flatten_ids, clamped_pair_count.reshape(1)
    return counts.reshape(orig_shape), isect_ids, flatten_ids


__all__ = ["isect_offset_encode_cute", "isect_tiles_cute"]
