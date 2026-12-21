# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL AccuTile count, emit, and offset-encode kernels."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

from .._constants import (
    ALPHA_THRESHOLD,
    GAUSSIAN_EXTEND,
)
from ._isect_accutile import (
    _EMIT_THREADS as _EMIT_THREADS,
    _EMIT_WARPS as _EMIT_WARPS,
    _EMIT_WCAP as _EMIT_WCAP,
    _SPLIT_BIG_LARGE_MIN as _SPLIT_BIG_LARGE_MIN,
    _SPLIT_BIG_MIN_ENTRIES as _SPLIT_BIG_MIN_ENTRIES,
    _SPLIT_BIG_MIN_PAIRS as _SPLIT_BIG_MIN_PAIRS,
    _accutile_chord as _accutile_chord,
    _accutile_disc as _accutile_disc,
    _accutile_ext_process as _accutile_ext_process,
    _accutile_ext_setup as _accutile_ext_setup,
    _accutile_ext_strip_spans as _accutile_ext_strip_spans,
    _accutile_process as _accutile_process,
    _accutile_span_bounds as _accutile_span_bounds,
    _count_tiles_kernel as _count_tiles_kernel,
    _load_geom_3dgs as _load_geom_3dgs,
    _store_tile_key as _store_tile_key,
    _union_spans as _union_spans,
    launch_count_tiles as launch_count_tiles,
)
from ._isect_emit_split import (
    _emit_tiles_accutile_big_kernel as _emit_tiles_accutile_big_kernel,
    _emit_tiles_accutile_small_kernel as _emit_tiles_accutile_small_kernel,
    _fill_unsorted_tail_kernel as _fill_unsorted_tail_kernel,
    _isect_offset_encode_kernel as _isect_offset_encode_kernel,
    _zero_u32_one_kernel as _zero_u32_one_kernel,
    launch_emit_tiles_split as launch_emit_tiles_split,
    launch_isect_offset_encode as launch_isect_offset_encode,
)


@cute.jit
def _emit_one_to_buf(
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    img_ids: cute.Tensor,
    i,
    fid_out,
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
    use_aos_geom: cutlass.Constexpr = False,
):
    img_id = cutlass.Int32(img_ids[i]) if cutlass.const_expr(packed) else (i // n_gauss_per_img)
    if cutlass.const_expr(use_accutile):
        mx, my, a, b, c, op = _load_geom_3dgs(means2d, conics, opacities, i, use_aos_geom)
        _accutile_process(
            mx,
            my,
            a,
            b,
            c,
            op,
            img_id,
            fid_out,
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
        mx = means2d[i * 2]
        my = means2d[i * 2 + 1]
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
                    dst_fids[slot] = fid_out
                slot += 1


@cute.jit
def _emit_one_coop(
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    img_ids: cute.Tensor,
    i_l,
    fid_l,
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
    use_aos_geom: cutlass.Constexpr = False,
):
    """32-lane warp-cooperative coalesced emit for a single Gaussian."""
    img_l = cutlass.Int32(img_ids[i_l]) if cutlass.const_expr(packed) else (i_l // n_gauss_per_img)
    prefix_l = cutlass.Uint32(img_l) << cutlass.Uint32(tile_n_bits)
    if cutlass.const_expr(not use_accutile):
        mx = means2d[i_l * 2]
        my = means2d[i_l * 2 + 1]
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
                    out_fids[slot] = fid_l
                p += 32
    else:
        mx, my, a, b, c, op = _load_geom_3dgs(means2d, conics, opacities, i_l, use_aos_geom)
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
                                        s_fids[s_pos] = fid_l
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
                                            out_fids[slot] = fid_l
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
    vis_ids: cute.Tensor,  # [n_entries] i32 (used when has_compact_vis=True)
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
    has_compact_vis: cutlass.Constexpr,
    use_aos_geom: cutlass.Constexpr = False,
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
                fid_val = cutlass.Int32(0)
                i_val = cutlass.Int32(0)
                if cnt > 0:
                    fid_val = order[j] if cutlass.const_expr(ordered) else j
                    i_val = vis_ids[fid_val] if cutlass.const_expr(has_compact_vis) else fid_val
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
                            fid_val,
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
                            use_aos_geom,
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
                                            fid_val,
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
                                            use_aos_geom,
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
                                        fid_l = (
                                            cute.arch.shuffle_sync(fid_val, src_l)
                                            if cutlass.const_expr(has_compact_vis)
                                            else i_l
                                        )
                                        off_l = cute.arch.shuffle_sync(offset, src_l)
                                        if off_l < max_pairs:
                                            _emit_one_coop(
                                                means2d,
                                                radii,
                                                conics,
                                                opacities,
                                                img_ids,
                                                i_l,
                                                fid_l,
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
                                                use_aos_geom,
                                            )
                                        rem = rem & (rem - cutlass.Uint32(1))
                        q += 1


@cute.kernel
def _emit_tiles_accutile_kernel(
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    ell_means2d: cute.Tensor,
    img_ids: cute.Tensor,
    order: cute.Tensor,  # [n_entries] i32 (or [1] when ordered=False)
    counts_ord: cute.Tensor,
    end_offsets_ord: cute.Tensor,
    vis_count: cute.Tensor,  # [1] i32 (used when has_vis_count=True)
    vis_ids: cute.Tensor,  # [n_entries] i32 (used when has_compact_vis=True)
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
    tsm1: float,
    inv_ts: float,
    inv_lp_sq: float,
    has_vis_count: cutlass.Constexpr,
    has_compact_vis: cutlass.Constexpr,
    has_ell: cutlass.Constexpr,
    has_lp: cutlass.Constexpr,
    use_aos_geom: cutlass.Constexpr = False,
    inline_meta: cutlass.Constexpr = False,
):
    """Hybrid AccuTile emitter: warp-staged 3x3 inline_meta + per-thread (<32) + warp-coop (>=32)."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    if cutlass.const_expr(inline_meta):
        smem = SmemAllocator()
        s_keys = smem.allocate_tensor(
            out_tile_keys.element_type, cute.make_layout(8 * 288), byte_alignment=16
        )
        s_fids = smem.allocate_tensor(cutlass.Int32, cute.make_layout(8 * 288), byte_alignment=16)
    eff_n = (
        cute.min(cute.max(vis_count[0], cutlass.Int32(0)), cutlass.Int32(n_entries))
        if cutlass.const_expr(has_vis_count)
        else cutlass.Int32(n_entries)
    )
    if bidx * 256 < eff_n:
        lane = tid & 31
        warp = tid >> 5
        j = bidx * 256 + tid
        raw_cnt = counts_ord[j] if j < eff_n else cutlass.Int32(0)
        cnt = raw_cnt
        offset = cutlass.Int32(0)
        fid_val = cutlass.Int32(0)

        if cutlass.const_expr(inline_meta):
            is_inl = raw_cnt < cutlass.Int32(0)
            all_inl = cutlass.Uint32(cute.arch.vote_ballot_sync(is_inl)) == cutlass.Uint32(
                0xFFFFFFFF
            )
            tw_m3 = tile_width - cutlass.Int32(3)
            if all_inl:
                u_raw = cutlass.Uint32(raw_cnt)
                t0 = cutlass.Int32(u_raw & cutlass.Uint32(0xFFFF))
                mask = (u_raw >> cutlass.Uint32(16)) & cutlass.Uint32(0x1FF)
                cnt_a = cutlass.Int32(cute.arch.popc(mask))
                end_a = end_offsets_ord[j]
                slot_a = end_a - cnt_a
                fid_a = order[j] if cutlass.const_expr(ordered) else j
                w_start = cute.arch.shuffle_sync(slot_a, 0)
                w_end = cute.arch.shuffle_sync(end_a, 31)
                w_tot = w_end - w_start
                w_sm = warp * 288
                rel_sl = slot_a - w_start
                rem_m = mask
                while rem_m != cutlass.Uint32(0):
                    bit_i = cutlass.Int32(cute.arch.clz(cute.arch.brev(rem_m)))
                    rem_m = rem_m & (rem_m - cutlass.Uint32(1))
                    dy_i = (bit_i * cutlass.Int32(11)) >> cutlass.Int32(5)
                    tk_i = t0 + bit_i + dy_i * tw_m3
                    _store_tile_key(s_keys, w_sm + rel_sl, cutlass.Uint32(tk_i))
                    s_fids[w_sm + rel_sl] = fid_a
                    rel_sl += 1
                cute.arch.sync_warp()
                if w_start < max_pairs:
                    p = lane
                    while p < w_tot:
                        g_sl = w_start + p
                        if g_sl >= 0 and g_sl < max_pairs:
                            out_tile_keys[g_sl] = s_keys[w_sm + p]
                            out_fids[g_sl] = s_fids[w_sm + p]
                        p += 32
                cnt = cutlass.Int32(0)
            elif is_inl:
                u_raw = cutlass.Uint32(raw_cnt)
                t0 = cutlass.Int32(u_raw & cutlass.Uint32(0xFFFF))
                mask = (u_raw >> cutlass.Uint32(16)) & cutlass.Uint32(0x1FF)
                cnt_b = cutlass.Int32(cute.arch.popc(mask))
                g_sl = end_offsets_ord[j] - cnt_b
                fid_b = order[j] if cutlass.const_expr(ordered) else j
                rem_m = mask
                while rem_m != cutlass.Uint32(0):
                    bit_i = cutlass.Int32(cute.arch.clz(cute.arch.brev(rem_m)))
                    rem_m = rem_m & (rem_m - cutlass.Uint32(1))
                    dy_i = (bit_i * cutlass.Int32(11)) >> cutlass.Int32(5)
                    tk_i = t0 + bit_i + dy_i * tw_m3
                    if g_sl >= 0 and g_sl < max_pairs:
                        _store_tile_key(out_tile_keys, g_sl, cutlass.Uint32(tk_i))
                        out_fids[g_sl] = fid_b
                    g_sl += 1
                cnt = cutlass.Int32(0)

        if cnt > 0:
            offset = end_offsets_ord[j] - cnt
            fid_val = order[j] if cutlass.const_expr(ordered) else j

        # Fast zero-SMEM per-thread path for small Gaussians (0 < cnt < 32).
        if cnt > 0 and cnt < 32:
            i_val = vis_ids[fid_val] if cutlass.const_expr(has_compact_vis) else fid_val
            img_id = (
                cutlass.Int32(img_ids[i_val])
                if cutlass.const_expr(packed)
                else (i_val // n_gauss_per_img)
            )
            if cutlass.const_expr(has_ell or has_lp):
                mx_s = means2d[i_val * 2]
                my_s = means2d[i_val * 2 + 1]
                rx_s = radii[i_val * 2] if cutlass.const_expr(has_ell) else cutlass.Int32(0)
                ry_s = radii[i_val * 2 + 1] if cutlass.const_expr(has_ell) else cutlass.Int32(0)
                emx_s = ell_means2d[i_val * 2] if cutlass.const_expr(has_ell) else mx_s
                emy_s = ell_means2d[i_val * 2 + 1] if cutlass.const_expr(has_ell) else my_s
                _accutile_ext_process(
                    mx_s,
                    my_s,
                    rx_s,
                    ry_s,
                    emx_s,
                    emy_s,
                    conics[i_val * 3],
                    conics[i_val * 3 + 1],
                    conics[i_val * 3 + 2],
                    opacities[i_val],
                    img_id,
                    fid_val,
                    offset,
                    tile_size,
                    tile_width,
                    tile_height,
                    tile_n_bits,
                    max_pairs,
                    tsm1,
                    inv_ts,
                    inv_lp_sq,
                    out_tile_keys,
                    out_fids,
                    True,
                    has_ell,
                    has_lp,
                )
            else:
                mx_s, my_s, a_s, b_s, c_s, op_s = _load_geom_3dgs(
                    means2d, conics, opacities, i_val, use_aos_geom
                )
                _accutile_process(
                    mx_s,
                    my_s,
                    a_s,
                    b_s,
                    c_s,
                    op_s,
                    img_id,
                    fid_val,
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
            fid_l = cute.arch.shuffle_sync(fid_val, src_l)
            i_l = vis_ids[fid_l] if cutlass.const_expr(has_compact_vis) else fid_l
            off_l = cute.arch.shuffle_sync(offset, src_l)
            if off_l < max_pairs:
                img_l = (
                    cutlass.Int32(img_ids[i_l])
                    if cutlass.const_expr(packed)
                    else (i_l // n_gauss_per_img)
                )
                prefix_l = cutlass.Uint32(img_l) << cutlass.Uint32(tile_n_bits)
                mx, my, a, b, c, op = _load_geom_3dgs(means2d, conics, opacities, i_l, use_aos_geom)
                if cutlass.const_expr(has_ell or has_lp):
                    rx_l = radii[i_l * 2] if cutlass.const_expr(has_ell) else cutlass.Int32(0)
                    ry_l = radii[i_l * 2 + 1] if cutlass.const_expr(has_ell) else cutlass.Int32(0)
                    emx_l = ell_means2d[i_l * 2] if cutlass.const_expr(has_ell) else mx
                    emy_l = ell_means2d[i_l * 2 + 1] if cutlass.const_expr(has_ell) else my
                    (
                        any_valid,
                        valid,
                        px,
                        py,
                        sa,
                        sb,
                        sc,
                        sdisc,
                        t,
                        is_y,
                        u0,
                        u1,
                        v0,
                        v1,
                        bu_min,
                        bu_max,
                        bv_min,
                        bv_max,
                        arg_min,
                        arg_max,
                        d_valid,
                        d_pu,
                        d_pv,
                        r2_lp,
                        d_u0,
                        d_u1,
                        d_v0,
                        d_v1,
                        lu0,
                        lu1,
                    ) = _accutile_ext_setup(
                        mx,
                        my,
                        rx_l,
                        ry_l,
                        emx_l,
                        emy_l,
                        a,
                        b,
                        c,
                        op,
                        tile_size,
                        tile_width,
                        tile_height,
                        tsm1,
                        inv_ts,
                        inv_lp_sq,
                        has_ell,
                        has_lp,
                    )
                    if any_valid:
                        cur_off = off_l
                        u_base = lu0
                        while u_base < lu1:
                            u = u_base + lane
                            a0_u = cutlass.Int32(0)
                            l0_u = cutlass.Int32(0)
                            a1_u = cutlass.Int32(0)
                            l1_u = cutlass.Int32(0)
                            len_u = cutlass.Int32(0)
                            if u < lu1:
                                a0_u, l0_u, a1_u, l1_u, len_u = _accutile_ext_strip_spans(
                                    u,
                                    valid,
                                    px,
                                    py,
                                    sa,
                                    sb,
                                    sc,
                                    sdisc,
                                    t,
                                    is_y,
                                    u0,
                                    u1,
                                    v0,
                                    v1,
                                    bu_min,
                                    bu_max,
                                    bv_min,
                                    bv_max,
                                    arg_min,
                                    arg_max,
                                    d_valid,
                                    d_pu,
                                    d_pv,
                                    r2_lp,
                                    d_u0,
                                    d_u1,
                                    d_v0,
                                    d_v1,
                                    tile_size,
                                    tsm1,
                                    inv_ts,
                                    has_lp,
                                )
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
                                fa0 = cute.arch.shuffle_sync(a0_u, ul)
                                fl0 = cute.arch.shuffle_sync(l0_u, ul)
                                fa1 = cute.arch.shuffle_sync(a1_u, ul)
                                fl1 = cute.arch.shuffle_sync(l1_u, ul)
                                flen = fl0 + fl1
                                pu = cute.arch.shuffle_sync(pref_u, ul)
                                base_s = cur_off + pu
                                p = lane
                                while p < flen:
                                    slot = base_s + p
                                    if slot >= 0 and slot < max_pairs:
                                        v_cur = (fa0 + p) if p < fl0 else (fa1 + (p - fl0))
                                        tid_v = (
                                            u_cur * tile_width + v_cur
                                            if is_y
                                            else v_cur * tile_width + u_cur
                                        )
                                        key_v = prefix_l | cutlass.Uint32(tid_v)
                                        _store_tile_key(out_tile_keys, slot, key_v)
                                        out_fids[slot] = fid_l
                                    p += 32
                            cur_off += chunk_tot
                            u_base += 32
                else:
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
                                0,
                                cute.min(tile_width, cutlass.Int32(cute.floor(xmin / tile_size))),
                            )
                            x1 = cute.max(
                                0,
                                cute.min(
                                    tile_width,
                                    cutlass.Int32(cute.floor((xmax + tile_size) / tile_size)),
                                ),
                            )
                            y0 = cute.max(
                                0,
                                cute.min(tile_height, cutlass.Int32(cute.floor(ymin / tile_size))),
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
                                            cute.min(
                                                v1, cutlass.Int32(cute.floor(emin / tile_size))
                                            ),
                                        )
                                        end_u = cute.min(
                                            v1,
                                            cute.max(
                                                v0,
                                                cutlass.Int32(cute.floor(emax / tile_size) + 1),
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
                                                out_fids[slot] = fid_l
                                            p += 32
                                    cur_off += chunk_tot
                                    u_base += 32


@cute.jit
def launch_emit_tiles(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    ell_means2d: cute.Tensor,
    img_ids: cute.Tensor,
    order: cute.Tensor,
    counts_ord: cute.Tensor,
    end_offsets_ord: cute.Tensor,
    vis_count: cute.Tensor,
    vis_ids: cute.Tensor,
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
    tsm1: float,
    inv_ts: float,
    inv_lp_sq: float,
    use_accutile: cutlass.Constexpr,
    fill_tail: cutlass.Constexpr = False,
    coalesced_emit: cutlass.Constexpr = False,
    has_vis_count: cutlass.Constexpr = False,
    has_compact_vis: cutlass.Constexpr = False,
    has_ell: cutlass.Constexpr = False,
    has_lp: cutlass.Constexpr = False,
    use_aos_geom: cutlass.Constexpr = False,
    inline_meta: cutlass.Constexpr = False,
):
    if cutlass.const_expr(use_accutile and (not coalesced_emit or has_ell or has_lp)):
        _emit_tiles_accutile_kernel(
            means2d,
            radii,
            conics,
            opacities,
            ell_means2d,
            img_ids,
            order,
            counts_ord,
            end_offsets_ord,
            vis_count,
            vis_ids,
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
            tsm1,
            inv_ts,
            inv_lp_sq,
            has_vis_count,
            has_compact_vis,
            has_ell,
            has_lp,
            use_aos_geom,
            inline_meta,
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
            vis_ids,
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
            has_compact_vis,
            use_aos_geom,
        ).launch(
            grid=[(n_entries + _EMIT_THREADS - 1) // _EMIT_THREADS, 1, 1],
            block=[_EMIT_THREADS, 1, 1],
            stream=stream,
        )
    if cutlass.const_expr(fill_tail):
        _fill_unsorted_tail_kernel(out_tile_keys, out_fids, end_offsets_ord, max_pairs).launch(
            grid=[(max_pairs + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream
        )
