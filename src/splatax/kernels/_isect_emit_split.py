# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL split small/big AccuTile emit, tail-fill, and offset-encode kernels."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from ._common import (
    _atomic_add_u32,
    _lanemask_lt,
)
from ._isect_accutile import (
    _SPLIT_BIG_LARGE_MIN,
    _accutile_ext_process,
    _accutile_ext_setup,
    _accutile_ext_strip_spans,
    _store_tile_key,
)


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


@cute.kernel
def _zero_u32_one_kernel(buf: cute.Tensor):
    buf[0] = cutlass.Uint32(0)


@cute.kernel
def _emit_tiles_accutile_small_kernel(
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
    big_j: cute.Tensor,
    big_count: cute.Tensor,
    n_entries: int,
    n_gauss_per_img: int,
    packed: cutlass.Constexpr,
    ordered: cutlass.Constexpr,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    big_cap: int,
    tsm1: float,
    inv_ts: float,
    inv_lp_sq: float,
    has_vis_count: cutlass.Constexpr,
    has_compact_vis: cutlass.Constexpr,
    has_ell: cutlass.Constexpr,
    has_lp: cutlass.Constexpr,
):
    """Phase 1 of 2-phase AccuTile emitter: direct small (<16) + warp-aggregated big queue."""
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
        if j < eff_n:
            cnt = counts_ord[j]
            if cnt > 0:
                offset = end_offsets_ord[j] - cnt

        if cnt > 0 and cnt < _SPLIT_BIG_LARGE_MIN:
            fid_val = order[j] if cutlass.const_expr(ordered) else j
            i_val = vis_ids[fid_val] if cutlass.const_expr(has_compact_vis) else fid_val
            img_id = (
                cutlass.Int32(img_ids[i_val])
                if cutlass.const_expr(packed)
                else (i_val // n_gauss_per_img)
            )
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

        is_big_live = cnt >= _SPLIT_BIG_LARGE_MIN and offset < max_pairs
        big_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(is_big_live))
        if big_mask != cutlass.Uint32(0):
            n_big_w = cutlass.Uint32(cute.arch.popc(big_mask))
            q_base = cutlass.Int32(0)
            if lane == 0:
                q_base = cutlass.Int32(_atomic_add_u32(big_count.iterator, n_big_w))
            q_base = cute.arch.shuffle_sync(q_base, 0)
            if is_big_live:
                q_rank = cutlass.Int32(cute.arch.popc(big_mask & _lanemask_lt()))
                q_pos = q_base + q_rank
                if q_pos < big_cap:
                    big_j[q_pos] = j


@cute.kernel
def _emit_tiles_accutile_big_kernel(
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    ell_means2d: cute.Tensor,
    img_ids: cute.Tensor,
    order: cute.Tensor,
    counts_ord: cute.Tensor,
    end_offsets_ord: cute.Tensor,
    vis_ids: cute.Tensor,
    big_j: cute.Tensor,
    big_count: cute.Tensor,
    out_tile_keys: cute.Tensor,
    out_fids: cute.Tensor,
    n_gauss_per_img: int,
    packed: cutlass.Constexpr,
    ordered: cutlass.Constexpr,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    big_cap: int,
    big_grid: int,
    tsm1: float,
    inv_ts: float,
    inv_lp_sq: float,
    has_compact_vis: cutlass.Constexpr,
    has_ell: cutlass.Constexpr,
    has_lp: cutlass.Constexpr,
):
    """Phase 2 of 2-phase AccuTile emitter: interleaved warp-per-big-Gaussian across all SMs."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    group = lane >> 2
    sublane = lane & 3

    n_big = cute.min(cutlass.Int32(big_count[0]), cutlass.Int32(big_cap))
    total_big_warps = big_grid * 4
    t_idx = warp * big_grid + bidx
    while t_idx < n_big:
        j_v = big_j[t_idx]
        cnt_l = counts_ord[j_v]
        off_l = end_offsets_ord[j_v] - cnt_l
        if off_l < max_pairs:
            fid_l = order[j_v] if cutlass.const_expr(ordered) else j_v
            i_l = vis_ids[fid_l] if cutlass.const_expr(has_compact_vis) else fid_l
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
                    len_u = cutlass.Int32(0)
                    if u < lu1:
                        a0_u, l0_u, a1_u, _l1_u, len_u = _accutile_ext_strip_spans(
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

                    if chunk_tot > 0:
                        n_spans = cute.min(lu1 - u_base, cutlass.Int32(32))
                        sp_off = cutlass.Int32(0)
                        while sp_off < n_spans:
                            ul = sp_off + group
                            ul_s = cute.min(ul, cutlass.Int32(31))
                            u_cur = u_base + ul_s
                            fa0 = cute.arch.shuffle_sync(a0_u, ul_s)
                            fl0 = cute.arch.shuffle_sync(l0_u, ul_s)
                            fa1 = cute.arch.shuffle_sync(a1_u, ul_s)
                            flen = cute.arch.shuffle_sync(len_u, ul_s)
                            pu = cute.arch.shuffle_sync(pref_u, ul_s)
                            if ul >= n_spans:
                                flen = cutlass.Int32(0)
                            base_s = cur_off + pu
                            dv = sublane
                            while dv < flen:
                                slot = base_s + dv
                                if slot >= 0 and slot < max_pairs:
                                    if cutlass.const_expr(has_lp):
                                        v_cur = (fa0 + dv) if dv < fl0 else (fa1 + (dv - fl0))
                                    else:
                                        v_cur = fa0 + dv
                                    tid_v = (
                                        u_cur * tile_width + v_cur
                                        if is_y
                                        else v_cur * tile_width + u_cur
                                    )
                                    key_v = prefix_l | cutlass.Uint32(tid_v)
                                    _store_tile_key(out_tile_keys, slot, key_v)
                                    out_fids[slot] = fid_l
                                dv += 4
                            sp_off += 8
                    cur_off += chunk_tot
                    u_base += 32
        t_idx += total_big_warps


@cute.jit
def launch_emit_tiles_split(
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
    big_j: cute.Tensor,
    big_count: cute.Tensor,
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
    big_cap: int,
    big_grid: int,
    tsm1: float,
    inv_ts: float,
    inv_lp_sq: float,
    fill_tail: cutlass.Constexpr = False,
    has_vis_count: cutlass.Constexpr = False,
    has_compact_vis: cutlass.Constexpr = False,
    has_ell: cutlass.Constexpr = False,
    has_lp: cutlass.Constexpr = False,
):
    _zero_u32_one_kernel(big_count).launch(grid=[1, 1, 1], block=[1, 1, 1], stream=stream)
    _emit_tiles_accutile_small_kernel(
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
        big_j,
        big_count,
        n_entries,
        n_gauss_per_img,
        packed,
        ordered,
        tile_size,
        tile_width,
        tile_height,
        tile_n_bits,
        max_pairs,
        big_cap,
        tsm1,
        inv_ts,
        inv_lp_sq,
        has_vis_count,
        has_compact_vis,
        has_ell,
        has_lp,
    ).launch(grid=[(n_entries + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    _emit_tiles_accutile_big_kernel(
        means2d,
        radii,
        conics,
        opacities,
        ell_means2d,
        img_ids,
        order,
        counts_ord,
        end_offsets_ord,
        vis_ids,
        big_j,
        big_count,
        out_tile_keys,
        out_fids,
        n_gauss_per_img,
        packed,
        ordered,
        tile_size,
        tile_width,
        tile_height,
        tile_n_bits,
        max_pairs,
        big_cap,
        big_grid,
        tsm1,
        inv_ts,
        inv_lp_sq,
        has_compact_vis,
        has_ell,
        has_lp,
    ).launch(grid=[big_grid, 1, 1], block=[128, 1, 1], stream=stream)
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
