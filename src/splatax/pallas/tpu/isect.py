# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic TPU tile intersection & offset encoding kernels.

Fuses the two highest-bandwidth elementwise stages of tile intersection into ``(8, 128)`` VREG
Mosaic TPU kernels:
1. ``_aabb_bounds_tpu``: computes per-Gaussian tile AABB bounds ``(tx_min, ty_min, w_tiles,
   aabb_counts)`` and order-preserving unsigned depth keys in a single HBM pass.
2. ``_accutile_emit_tpu``: evaluates exact convex-quadratic AccuTile minimum over each candidate
   tile rectangle and emits ``(tile_keys, depth_keys, flatten_ids, hit)`` in one fused VMEM pass
   (eliminating ~15 intermediate ``[alloc]`` HBM buffers).
3. ``isect_offset_encode_tpu``: computes per-tile start offsets honoring optional ``pair_count``.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ..._constants import ALPHA_THRESHOLD, bits_for_count
from ._common import (
    _SC_SPMEM_MAX_WORDS,
    TPU_LANES,
    align_up,
    ceil_div,
    expand_segment_ids_diff,
    has_tpu_sparsecore,
    pad_axis,
    pallas_tpu_call,
    pl,
    plsc,
    pltpu,
    sc_gather_multi_1d,
    sc_scatter_add_1d_chunks,
    sc_tc_bucket_sort_tiles,
)

_BLK_ROWS: int = 32  # 32 * 128 = 4096 elements per grid program (4x8 sublanes)
_BLK_ELEMS: int = _BLK_ROWS * TPU_LANES


def _aabb_bounds_tpu(
    m2d: Array,  # [M, 2] float32
    rad: Array,  # [M, 2] int32
    dep: Array,  # [M] float32
    *,
    tile_size: int,
    tile_width: int,
    tile_height: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Fused Pallas TPU AABB bounds & order-preserving uint32 depth key encoder."""
    m = int(dep.shape[0])
    n_blocks = ceil_div(m, _BLK_ELEMS)
    m_pad = n_blocks * _BLK_ELEMS

    mx = pad_axis(m2d[:, 0], 0, m_pad, 0.0).reshape(n_blocks * _BLK_ROWS, TPU_LANES)
    my = pad_axis(m2d[:, 1], 0, m_pad, 0.0).reshape(n_blocks * _BLK_ROWS, TPU_LANES)
    rx = pad_axis(rad[:, 0], 0, m_pad, 0).reshape(n_blocks * _BLK_ROWS, TPU_LANES)
    ry = pad_axis(rad[:, 1], 0, m_pad, 0).reshape(n_blocks * _BLK_ROWS, TPU_LANES)
    dp = pad_axis(dep, 0, m_pad, 0.0).reshape(n_blocks * _BLK_ROWS, TPU_LANES)

    inv_ts = float(1.0 / float(tile_size))
    tw_i = int(tile_width)
    th_i = int(tile_height)

    def kernel(mx_r, my_r, rx_r, ry_r, dp_r, txmin_o, tymin_o, wt_o, cnt_o, dkey_o):
        mx_v = mx_r[...]
        my_v = my_r[...]
        rx_v = rx_r[...]
        ry_v = ry_r[...]
        dp_v = dp_r[...]

        valid = (rx_v > 0) & (ry_v > 0)
        rxf = rx_v.astype(jnp.float32)
        ryf = ry_v.astype(jnp.float32)

        tx_min = jnp.clip(jnp.floor((mx_v - rxf) * inv_ts).astype(jnp.int32), 0, tw_i)
        tx_max = jnp.clip(jnp.ceil((mx_v + rxf) * inv_ts).astype(jnp.int32), 0, tw_i)
        ty_min = jnp.clip(jnp.floor((my_v - ryf) * inv_ts).astype(jnp.int32), 0, th_i)
        ty_max = jnp.clip(jnp.ceil((my_v + ryf) * inv_ts).astype(jnp.int32), 0, th_i)

        wt = jnp.maximum(tx_max - tx_min, 0)
        ht = jnp.maximum(ty_max - ty_min, 0)
        cnt = jnp.where(valid, wt * ht, 0)

        # IEEE-754 float32 -> sortable uint32 key
        raw_u32 = jax.lax.bitcast_convert_type(dp_v, jnp.uint32)
        sign_neg = (raw_u32 >> jnp.uint32(31)) != jnp.uint32(0)
        dkey = raw_u32 ^ jnp.where(sign_neg, jnp.uint32(0xFFFFFFFF), jnp.uint32(0x80000000))

        txmin_o[...] = tx_min
        tymin_o[...] = ty_min
        wt_o[...] = wt
        cnt_o[...] = cnt
        dkey_o[...] = dkey

    spec = pl.BlockSpec((_BLK_ROWS, TPU_LANES), lambda i: (i, 0))
    out_shapes = (
        jax.ShapeDtypeStruct(mx.shape, jnp.int32),
        jax.ShapeDtypeStruct(mx.shape, jnp.int32),
        jax.ShapeDtypeStruct(mx.shape, jnp.int32),
        jax.ShapeDtypeStruct(mx.shape, jnp.int32),
        jax.ShapeDtypeStruct(mx.shape, jnp.uint32),
    )
    tx_min, ty_min, wt, cnt, dkey = pallas_tpu_call(
        kernel,
        out_shape=out_shapes,
        grid=(n_blocks,),
        in_specs=[spec] * 5,
        out_specs=(spec,) * 5,
        dimension_semantics=("parallel",),
        name="splatax_isect_aabb_bounds_tpu",
    )(mx, my, rx, ry, dp)

    return (
        tx_min.reshape(-1)[:m],
        ty_min.reshape(-1)[:m],
        wt.reshape(-1)[:m],
        cnt.reshape(-1)[:m],
        dkey.reshape(-1)[:m],
    )


def _accutile_emit_tpu(
    mx_s: Array,
    my_s: Array,
    c0_s: Array,
    c1_s: Array,
    c2_s: Array,
    opa_s: Array,
    tx_s: Array,
    ty_s: Array,
    img_s: Array,
    dkey_s: Array,
    gid_s: Array,
    in_b: Array,
    total_aabb: Array,
    *,
    tile_size: int,
    tile_width: int,
    tile_n_bits: int,
    num_tiles: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Fused Pallas TPU AccuTile exact quadratic test + key emission kernel (skips inactive tail)."""
    alloc = int(gid_s.shape[0])
    n_blocks = ceil_div(alloc, _BLK_ELEMS)
    a_pad = n_blocks * _BLK_ELEMS

    def _p(arr: Array, val: float | int = 0) -> Array:
        return pad_axis(arr, 0, a_pad, val).reshape(n_blocks * _BLK_ROWS, TPU_LANES)

    ts_f = float(tile_size)
    tw_i = int(tile_width)
    tnb = int(tile_n_bits)
    nt_i = int(num_tiles)
    tot_smem_in = total_aabb.reshape(1).astype(jnp.int32)

    def kernel(
        tot_smem,
        mx_r,
        my_r,
        c0_r,
        c1_r,
        c2_r,
        opa_r,
        tx_r,
        ty_r,
        img_r,
        dk_r,
        gid_r,
        inb_r,
        tk_o,
        dk_o,
        fid_o,
        hit_o,
        bkt_o,
    ):
        blk_start = pl.program_id(0) * jnp.int32(_BLK_ELEMS)
        n_act = tot_smem[0]

        def _active_blk():
            mx = mx_r[...]
            my = my_r[...]
            c0 = c0_r[...]
            c1 = c1_r[...]
            c2 = c2_r[...]
            opa = opa_r[...]
            tx = tx_r[...]
            ty = ty_r[...]
            img = img_r[...]
            dk = dk_r[...]
            gid = gid_r[...]
            inb = inb_r[...] > 0

            x0 = tx.astype(jnp.float32) * ts_f + 0.5
            x1 = (tx + 1).astype(jnp.float32) * ts_f - 0.5
            y0 = ty.astype(jnp.float32) * ts_f + 0.5
            y1 = (ty + 1).astype(jnp.float32) * ts_f - 0.5

            def _q(px, py):
                dx = px - mx
                dy = py - my
                return 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy

            q_c = _q(jnp.clip(mx, x0, x1), jnp.clip(my, y0, y1))

            safe_c0 = jnp.where(jnp.abs(c0) > 1e-12, c0, 1.0)
            x_y0 = jnp.clip(mx - (c1 / safe_c0) * (y0 - my), x0, x1)
            x_y1 = jnp.clip(mx - (c1 / safe_c0) * (y1 - my), x0, x1)
            q_h = jnp.minimum(_q(x_y0, y0), _q(x_y1, y1))

            safe_c2 = jnp.where(jnp.abs(c2) > 1e-12, c2, 1.0)
            y_x0 = jnp.clip(my - (c1 / safe_c2) * (x0 - mx), y0, y1)
            y_x1 = jnp.clip(my - (c1 / safe_c2) * (x1 - mx), y0, y1)
            q_v = jnp.minimum(_q(x0, y_x0), _q(x1, y_x1))

            min_sigma = jnp.minimum(q_c, jnp.minimum(q_h, q_v))
            thresh = jnp.log(jnp.maximum(opa, 1e-12) / ALPHA_THRESHOLD)
            hit = (
                inb
                & (opa >= ALPHA_THRESHOLD)
                & (c0 > 0.0)
                & (c2 > 0.0)
                & (min_sigma <= thresh + 1e-5)
            )

            tid_i = ty * tw_i + tx
            tid = tid_i.astype(jnp.uint32)
            tkey = (img << jnp.uint32(tnb)) | tid
            bkt = img.astype(jnp.int32) * jnp.int32(nt_i) + tid_i
            tk_o[...] = jnp.where(hit, tkey, jnp.uint32(0xFFFFFFFF))
            dk_o[...] = jnp.where(hit, dk, jnp.uint32(0xFFFFFFFF))
            fid_o[...] = jnp.where(hit, gid, jnp.int32(-1))
            hit_o[...] = hit.astype(jnp.int32)
            bkt_o[...] = jnp.where(hit, bkt, jnp.int32(0))

        def _empty_blk():
            tk_o[...] = jnp.full((_BLK_ROWS, TPU_LANES), jnp.uint32(0xFFFFFFFF), dtype=jnp.uint32)
            dk_o[...] = jnp.full((_BLK_ROWS, TPU_LANES), jnp.uint32(0xFFFFFFFF), dtype=jnp.uint32)
            fid_o[...] = jnp.full((_BLK_ROWS, TPU_LANES), jnp.int32(-1), dtype=jnp.int32)
            hit_o[...] = jnp.zeros((_BLK_ROWS, TPU_LANES), dtype=jnp.int32)
            bkt_o[...] = jnp.zeros((_BLK_ROWS, TPU_LANES), dtype=jnp.int32)

        jax.lax.cond(blk_start < n_act, _active_blk, _empty_blk)

    spec = pl.BlockSpec((_BLK_ROWS, TPU_LANES), lambda i, _tot: (i, 0))
    shape_2d = (n_blocks * _BLK_ROWS, TPU_LANES)
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(n_blocks,),
        in_specs=[spec] * 12,
        out_specs=(spec,) * 5,
    )
    out_shapes = (
        jax.ShapeDtypeStruct(shape_2d, jnp.uint32),
        jax.ShapeDtypeStruct(shape_2d, jnp.uint32),
        jax.ShapeDtypeStruct(shape_2d, jnp.int32),
        jax.ShapeDtypeStruct(shape_2d, jnp.int32),
        jax.ShapeDtypeStruct(shape_2d, jnp.int32),
    )
    tk, dk, fid, hit_i, bkt = pallas_tpu_call(
        kernel,
        out_shape=out_shapes,
        grid_spec=grid_spec,
        dimension_semantics=("parallel",),
        name="splatax_isect_accutile_emit_tpu",
    )(
        tot_smem_in,
        _p(mx_s, 0.0),
        _p(my_s, 0.0),
        _p(c0_s, 0.0),
        _p(c1_s, 0.0),
        _p(c2_s, 0.0),
        _p(opa_s, 0.0),
        _p(tx_s, 0),
        _p(ty_s, 0),
        _p(img_s, 0),
        _p(dkey_s, 0),
        _p(gid_s, -1),
        _p(in_b.astype(jnp.int32), 0),
    )
    return (
        tk.reshape(-1)[:alloc],
        dk.reshape(-1)[:alloc],
        fid.reshape(-1)[:alloc],
        hit_i.reshape(-1)[:alloc],
        bkt.reshape(-1)[:alloc],
    )


def _sc_fused_emit_hist(
    tx_min: Array,
    ty_min: Array,
    w_tiles: Array,
    aabb_counts: Array,
    depth_u32: Array,
    img_ids: Array,
    starts: Array,
    cum: Array,
    m2d: Array | None,
    con: Array | None,
    opa: Array | None,
    *,
    tile_size: int,
    tile_width: int,
    num_tiles: int,
    total_tiles: int,
    alloc: int,
    use_accutile: bool,
) -> tuple[Array, Array, Array, Array, Array | None, Array, bool]:
    """Fused SparseCore active-block Gaussian expand + AccuTile emit + tile histogram + TPG.

    Compacts only visible Gaussians (``aabb_counts > 0``) so every 1024-slot AABB block spans a
    contiguous visible-Gaussian window of width <= 1024, eliminating:
    - ``expand_segment_ids_diff`` over ``[alloc]`` (O(alloc) XLA scatter-add + cumsum)
    - 12-channel random HBM gather over ``[alloc]``
    - XLA int32 divmod over ``[alloc]``
    - Separate TensorCore ``_accutile_emit_tpu``, ``hit_prefix``, and Stage-1 histogram passes.

    When ``use_accutile`` and ``use_spmem_tpg`` hold, compacts AccuTile hits in VMEM via
    ``plsc.scan_count`` so misses are never written to HBM or read by Stage 2A (bit-exact
    per-worker hit streams starting at ``b_lo * blk`` with length ``sum(sub_hists[wid])``).

    Returns:
        ``(tiles_per_gauss [M], bkt_pad [alloc_pad], dk_s32_pad [alloc_pad],
          fid_pad [alloc_pad], None, sub_hists [n_workers, t_pad], compact_per_worker)``.
    """
    m_entries = int(aabb_counts.shape[0])
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
    n_cores = mesh.num_cores
    n_workers = n_cores * mesh.num_subcores
    blk = 1024
    g_win = 1048  # >= blk + 7 (alignment) + 8 (lookahead slack), multiple of 8
    t_pad = align_up(total_tiles, TPU_LANES)
    alloc_pad = align_up(alloc, blk)
    n_tot_b = alloc_pad // blk
    nb_pad = align_up(n_tot_b + 16, 8)
    n_pad = align_up(m_entries + g_win, 8)

    def _pg(x: Array, val: float | int = 0) -> Array:
        return pad_axis(x, 0, n_pad, val)

    # Compact visible Gaussians (only M entries, e.g., 300k).
    vis = aabb_counts > 0
    vis_cum = jnp.cumsum(vis.astype(jnp.int32), dtype=jnp.int32)
    n_vis = vis_cum[-1]
    vis_pos = jnp.where(vis, vis_cum - jnp.int32(1), jnp.int32(m_entries))
    vis_g = jnp.full((m_entries,), m_entries, dtype=jnp.int32).at[vis_pos].set(
        jnp.arange(m_entries, dtype=jnp.int32), mode="drop"
    )
    in_vis = jnp.arange(m_entries, dtype=jnp.int32) < n_vis
    v_orig_g_p = _pg(jnp.where(in_vis, vis_g, jnp.int32(-1)), -1)

    if use_accutile:
        assert m2d is not None and con is not None and opa is not None
        valid_g = (
            vis
            & (opa >= jnp.float32(ALPHA_THRESHOLD))
            & (con[:, 0] > jnp.float32(0.0))
            & (con[:, 2] > jnp.float32(0.0))
        )
        thr_g = jnp.where(
            valid_g,
            jnp.log(jnp.maximum(opa, jnp.float32(1e-12)) / jnp.float32(ALPHA_THRESHOLD))
            + jnp.float32(1e-5),
            jnp.float32(-1e30),
        )
        (
            v_ends_raw,
            v_starts,
            v_txmin,
            v_tymin,
            v_wt,
            v_img,
            v_dk,
            v_mx,
            v_my,
            v_c0,
            v_c1,
            v_c2,
            v_thr,
        ) = sc_gather_multi_1d(
            (
                cum,
                starts,
                tx_min,
                ty_min,
                w_tiles,
                img_ids,
                depth_u32,
                m2d[:, 0],
                m2d[:, 1],
                con[:, 0],
                con[:, 1],
                con[:, 2],
                thr_g,
            ),
            vis_g,
            m_entries,
            active_count=n_vis,
        )
        v_mx_p = _pg(v_mx, 0.0)
        v_my_p = _pg(v_my, 0.0)
        v_c0_p = _pg(v_c0, 0.0)
        v_c1_p = _pg(v_c1, 0.0)
        v_c2_p = _pg(v_c2, 0.0)
        v_thr_p = _pg(v_thr, -1e30)
    else:
        v_ends_raw, v_starts, v_txmin, v_tymin, v_wt, v_img, v_dk = sc_gather_multi_1d(
            (cum, starts, tx_min, ty_min, w_tiles, img_ids, depth_u32),
            vis_g,
            m_entries,
            active_count=n_vis,
        )
        v_mx_p = v_my_p = v_c0_p = v_c1_p = v_c2_p = v_thr_p = None

    v_ends = jnp.where(in_vis, v_ends_raw, jnp.int32(0x7FFFFFFF))
    v_ends_p = _pg(v_ends, 0x7FFFFFFF)
    v_starts_p = _pg(v_starts, 0)
    v_txmin_p = _pg(v_txmin, 0)
    v_tymin_p = _pg(v_tymin, 0)
    v_wt_p = _pg(jnp.maximum(v_wt, jnp.int32(1)), 1)
    v_img_p = _pg(v_img.astype(jnp.int32), 0)
    v_dk_s32 = jax.lax.bitcast_convert_type(v_dk ^ jnp.uint32(0x80000000), jnp.int32)
    v_dk_p = _pg(v_dk_s32, 0x7FFFFFFF)

    b_slots = jnp.arange(nb_pad, dtype=jnp.int32) * jnp.int32(blk)
    blk_v0 = jnp.minimum(jnp.searchsorted(v_ends, b_slots, side="right"), jnp.int32(m_entries))

    n_act_eff = jnp.minimum(cum[-1], jnp.int32(alloc))
    act_8 = jnp.broadcast_to(n_act_eff.reshape(1), (8,))
    ar_blk_in = jnp.arange(blk, dtype=jnp.int32)
    ts_f = jnp.float32(tile_size)

    n_sp_pad = align_up(max(m_entries, 1024), 1024)
    # SparseCore VMEM_SHARED and 16x local tile_spmem share a single 4 MiB (1,048,576-word) spmem
    # pool. Only fuse tpg_sp into the kernel when the combined footprint fits comfortably (<3 MiB);
    # larger scenes (500k..3M+ Gaussians) cleanly use 2 MiB N-tiled sc_scatter_add_1d_chunks.
    est_spmem_words = n_sp_pad + mesh.num_subcores * (31_000 + t_pad)
    use_spmem_tpg = use_accutile and (est_spmem_words <= 786_432) and (n_sp_pad <= _SC_SPMEM_MAX_WORDS)
    n_sp_blks = n_sp_pad // 1024

    if use_accutile:
        compact_hits = bool(use_spmem_tpg)
        out_types: tuple[jax.ShapeDtypeStruct, ...] = (
            jax.ShapeDtypeStruct((alloc_pad,), jnp.int32),
            jax.ShapeDtypeStruct((alloc_pad,), jnp.int32),
            jax.ShapeDtypeStruct((alloc_pad,), jnp.int32),
            jax.ShapeDtypeStruct((n_workers, t_pad), jnp.int32),
        )
        scratch: dict[str, Any] = dict(
            ve_v=pltpu.VMEM((g_win,), jnp.int32),
            vs_v=pltpu.VMEM((g_win,), jnp.int32),
            txm_v=pltpu.VMEM((g_win,), jnp.int32),
            tym_v=pltpu.VMEM((g_win,), jnp.int32),
            wt_v=pltpu.VMEM((g_win,), jnp.int32),
            img_v=pltpu.VMEM((g_win,), jnp.int32),
            dk_v=pltpu.VMEM((g_win,), jnp.int32),
            mx_v=pltpu.VMEM((g_win,), jnp.float32),
            my_v=pltpu.VMEM((g_win,), jnp.float32),
            c0_v=pltpu.VMEM((g_win,), jnp.float32),
            c1_v=pltpu.VMEM((g_win,), jnp.float32),
            c2_v=pltpu.VMEM((g_win,), jnp.float32),
            thr_v=pltpu.VMEM((g_win,), jnp.float32),
            og_v=pltpu.VMEM((g_win,), jnp.int32),
            hist_v=pltpu.VMEM((t_pad,), jnp.int32),
            ar_v=pltpu.VMEM((blk,), jnp.int32),
            bv0_v=pltpu.VMEM((16,), jnp.int32),
            act_v=pltpu.VMEM((8,), jnp.int32),
            rsem=pltpu.SemaphoreType.DMA,
            wsem0=pltpu.SemaphoreType.DMA,
        )
        if compact_hits:
            cbuf = 2 * blk
            scratch["ob"] = pltpu.VMEM((cbuf,), jnp.int32)
            scratch["od"] = pltpu.VMEM((cbuf,), jnp.int32)
            scratch["of"] = pltpu.VMEM((cbuf,), jnp.int32)
            scratch["tmp_v"] = pltpu.VMEM((8,), jnp.int32)
        else:
            scratch["ob0"] = pltpu.VMEM((blk,), jnp.int32)
            scratch["ob1"] = pltpu.VMEM((blk,), jnp.int32)
            scratch["od0"] = pltpu.VMEM((blk,), jnp.int32)
            scratch["od1"] = pltpu.VMEM((blk,), jnp.int32)
            scratch["of0"] = pltpu.VMEM((blk,), jnp.int32)
            scratch["of1"] = pltpu.VMEM((blk,), jnp.int32)
            scratch["wsem1"] = pltpu.SemaphoreType.DMA
        if use_spmem_tpg:
            out_types = (*out_types, jax.ShapeDtypeStruct((n_cores, n_sp_pad), jnp.int32))
            scratch["tpg_v"] = pltpu.VMEM((g_win,), jnp.int32)
            scratch["z_v"] = pltpu.VMEM((1024,), jnp.int32)
            scratch["tpg_sp"] = pltpu.VMEM_SHARED((n_sp_pad,), jnp.int32)

        @pl.kernel(
            out_type=out_types,
            mesh=mesh,
            scratch_types=scratch,
            name="splatax_sc_fused_accutile_emit_hist",
        )
        def _kern_accu(*args, **sc):
            (
                ve_h,
                vs_h,
                txm_h,
                tym_h,
                wt_h,
                img_h,
                dk_h,
                mx_h,
                my_h,
                c0_h,
                c1_h,
                c2_h,
                thr_h,
                og_h,
                bv0_h,
                ar_h,
                act_h,
            ) = args[:17]
            bkt_out, dk_out, fid_out, hists_out = args[17:21]
            tpg_out = args[21] if use_spmem_tpg else None

            ve_v, vs_v, txm_v, tym_v = sc["ve_v"], sc["vs_v"], sc["txm_v"], sc["tym_v"]
            wt_v, img_v, dk_v = sc["wt_v"], sc["img_v"], sc["dk_v"]
            mx_v, my_v = sc["mx_v"], sc["my_v"]
            c0_v, c1_v, c2_v, thr_v = sc["c0_v"], sc["c1_v"], sc["c2_v"], sc["thr_v"]
            og_v = sc["og_v"]
            hist_v, ar_v, bv0_v, act_v = sc["hist_v"], sc["ar_v"], sc["bv0_v"], sc["act_v"]
            rsem, wsem0 = sc["rsem"], sc["wsem0"]

            cid = jax.lax.axis_index("core")
            sid = jax.lax.axis_index("subcore")
            wid = cid * mesh.num_subcores + sid

            if use_spmem_tpg:
                z_v = sc["z_v"]
                tpg_sp = sc["tpg_sp"]
                tpg_v = sc["tpg_v"]
                z_v[...] = jnp.zeros((1024,), jnp.int32)

                @plsc.parallel_loop(sid, n_sp_blks, mesh.num_subcores)
                def _(sb):
                    pltpu.async_copy(z_v, tpg_sp.at[pl.ds(sb * 1024, 1024)], rsem).wait()

                plsc.subcore_barrier()

            c0 = pltpu.async_copy(act_h, act_v, rsem)
            c1 = pltpu.async_copy(ar_h, ar_v, rsem)
            c0.wait()
            c1.wait()
            n_act = act_v[...][0]
            n_blks = (n_act + jnp.int32(blk - 1)) // jnp.int32(blk)
            b_lo = (wid * n_blks) // jnp.int32(n_workers)
            b_hi = ((wid + jnp.int32(1)) * n_blks) // jnp.int32(n_workers)
            n_my = b_hi - b_lo

            hist_v[...] = jnp.zeros((t_pad,), jnp.int32)
            ones8 = jnp.ones((8,), jnp.int32)
            z8 = jnp.zeros((8,), jnp.int32)
            ar8 = jnp.arange(8, dtype=jnp.int32)

            def _flush_tpg():
                if use_spmem_tpg:
                    pltpu.async_copy(
                        tpg_v, tpg_sp.at[plsc.Indices(og_v, ignored_value=-1)], rsem, add=True
                    ).wait()

            def _load_win(v_base):
                gsl = pl.ds(v_base, g_win)
                cps = [
                    pltpu.async_copy(ve_h.at[gsl], ve_v, rsem),
                    pltpu.async_copy(vs_h.at[gsl], vs_v, rsem),
                    pltpu.async_copy(txm_h.at[gsl], txm_v, rsem),
                    pltpu.async_copy(tym_h.at[gsl], tym_v, rsem),
                    pltpu.async_copy(wt_h.at[gsl], wt_v, rsem),
                    pltpu.async_copy(img_h.at[gsl], img_v, rsem),
                    pltpu.async_copy(dk_h.at[gsl], dk_v, rsem),
                    pltpu.async_copy(mx_h.at[gsl], mx_v, rsem),
                    pltpu.async_copy(my_h.at[gsl], my_v, rsem),
                    pltpu.async_copy(c0_h.at[gsl], c0_v, rsem),
                    pltpu.async_copy(c1_h.at[gsl], c1_v, rsem),
                    pltpu.async_copy(c2_h.at[gsl], c2_v, rsem),
                    pltpu.async_copy(thr_h.at[gsl], thr_v, rsem),
                    pltpu.async_copy(og_h.at[gsl], og_v, rsem),
                ]
                for cp in cps:
                    cp.wait()
                if use_spmem_tpg:
                    tpg_v[...] = jnp.zeros((g_win,), jnp.int32)

            def _eval_accutile8(base_slot, k, cur_rv):
                s8 = pl.ds(k * 8, 8)
                slots8 = base_slot + ar_v[s8]
                inb8 = slots8 < n_act

                # 3-step branchless exact lookup in [cur_rv, cur_rv + 7]
                r = jnp.full((8,), cur_rv, dtype=jnp.int32)
                e3 = plsc.load_gather(ve_v, [r + jnp.int32(3)])
                r = jnp.where(e3 <= slots8, r + jnp.int32(4), r)
                e1 = plsc.load_gather(ve_v, [r + jnp.int32(1)])
                r = jnp.where(e1 <= slots8, r + jnp.int32(2), r)
                e0 = plsc.load_gather(ve_v, [r])
                r = jnp.where(e0 <= slots8, r + jnp.int32(1), r)

                st8 = plsc.load_gather(vs_v, [r])
                txm8 = plsc.load_gather(txm_v, [r])
                tym8 = plsc.load_gather(tym_v, [r])
                wt8 = plsc.load_gather(wt_v, [r])
                im8 = plsc.load_gather(img_v, [r])
                dk8 = plsc.load_gather(dk_v, [r])
                mx8 = plsc.load_gather(mx_v, [r])
                my8 = plsc.load_gather(my_v, [r])
                c08 = plsc.load_gather(c0_v, [r])
                c18 = plsc.load_gather(c1_v, [r])
                c28 = plsc.load_gather(c2_v, [r])
                thr8 = plsc.load_gather(thr_v, [r])
                og8 = plsc.load_gather(og_v, [r])

                loc8 = jnp.maximum(slots8 - st8, jnp.int32(0))
                q_est = (
                    loc8.astype(jnp.float32) / wt8.astype(jnp.float32) + jnp.float32(1e-5)
                ).astype(jnp.int32)
                rem8 = loc8 - q_est * wt8
                q8 = jnp.where(
                    rem8 < 0,
                    q_est - jnp.int32(1),
                    jnp.where(rem8 >= wt8, q_est + jnp.int32(1), q_est),
                )
                r8 = loc8 - q8 * wt8
                ty8 = tym8 + q8
                tx8 = txm8 + r8

                x0 = tx8.astype(jnp.float32) * ts_f + jnp.float32(0.5)
                x1 = (tx8 + jnp.int32(1)).astype(jnp.float32) * ts_f - jnp.float32(0.5)
                y0 = ty8.astype(jnp.float32) * ts_f + jnp.float32(0.5)
                y1 = (ty8 + jnp.int32(1)).astype(jnp.float32) * ts_f - jnp.float32(0.5)

                def _q(px, py):
                    dx = px - mx8
                    dy = py - my8
                    return jnp.float32(0.5) * (c08 * dx * dx + c28 * dy * dy) + c18 * dx * dy

                q_c = _q(jnp.clip(mx8, x0, x1), jnp.clip(my8, y0, y1))
                sc0 = jnp.where(jnp.abs(c08) > jnp.float32(1e-12), c08, jnp.float32(1.0))
                xy0 = jnp.clip(mx8 - (c18 / sc0) * (y0 - my8), x0, x1)
                xy1 = jnp.clip(mx8 - (c18 / sc0) * (y1 - my8), x0, x1)
                q_h = jnp.minimum(_q(xy0, y0), _q(xy1, y1))

                sc2 = jnp.where(jnp.abs(c28) > jnp.float32(1e-12), c28, jnp.float32(1.0))
                yx0 = jnp.clip(my8 - (c18 / sc2) * (x0 - mx8), y0, y1)
                yx1 = jnp.clip(my8 - (c18 / sc2) * (x1 - mx8), y0, y1)
                q_v = jnp.minimum(_q(x0, yx0), _q(x1, yx1))

                min_sig = jnp.minimum(q_c, jnp.minimum(q_h, q_v))
                hit8 = inb8 & (min_sig <= thr8)
                bkt8 = im8 * jnp.int32(num_tiles) + ty8 * jnp.int32(tile_width) + tx8

                plsc.addupdate_scatter(
                    hist_v, [jnp.where(hit8, bkt8, jnp.int32(0))], ones8, mask=hit8
                )
                if use_spmem_tpg:
                    plsc.addupdate_scatter(tpg_v, [r], ones8, mask=hit8)

                r_last = r[7]
                e_last = plsc.load_gather(ve_v, [jnp.full((8,), r_last, dtype=jnp.int32)])[0]
                nxt_slot = base_slot + (k + jnp.int32(1)) * jnp.int32(8)
                nxt_rv = jnp.where(e_last <= nxt_slot, r_last + jnp.int32(1), r_last)
                return s8, hit8, bkt8, dk8, og8, nxt_rv

            if compact_hits:
                ob, od, of, tmp_v = sc["ob"], sc["od"], sc["of"], sc["tmp_v"]

                def _run():
                    def _flush_full(out_b, w_cnt):
                        sl_o = pl.ds(out_b * blk, blk)
                        w0 = pltpu.async_copy(ob.at[pl.ds(0, blk)], bkt_out.at[sl_o], wsem0)
                        w1 = pltpu.async_copy(od.at[pl.ds(0, blk)], dk_out.at[sl_o], wsem0)
                        w2 = pltpu.async_copy(of.at[pl.ds(0, blk)], fid_out.at[sl_o], wsem0)
                        w0.wait()
                        w1.wait()
                        w2.wait()
                        rem = w_cnt - jnp.int32(blk)

                        def _sh(k, _):
                            d8 = pl.ds(k * 8, 8)
                            s8 = pl.ds(blk + k * 8, 8)
                            ob[d8] = ob[s8]
                            od[d8] = od[s8]
                            of[d8] = of[s8]
                            return None

                        jax.lax.fori_loop(0, (rem + jnp.int32(7)) // jnp.int32(8), _sh, None)
                        return out_b + jnp.int32(1), rem

                    def _blk_body(i, carry):
                        cur_vb, out_b, w_cnt = carry
                        b = b_lo + i
                        base_slot = b * jnp.int32(blk)
                        b_al = b & jnp.int32(-8)
                        pltpu.async_copy(bv0_h.at[pl.ds(b_al, 16)], bv0_v, rsem).wait()
                        v0 = plsc.load_gather(bv0_v, [jnp.full((8,), b - b_al, dtype=jnp.int32)])[0]
                        v1 = plsc.load_gather(
                            bv0_v, [jnp.full((8,), b - b_al + jnp.int32(1), dtype=jnp.int32)]
                        )[0]
                        need_reload = (
                            (cur_vb < jnp.int32(0))
                            | (v0 < cur_vb)
                            | ((v1 + jnp.int32(8)) > (cur_vb + jnp.int32(g_win)))
                        )

                        def _do_reload():
                            jax.lax.cond(cur_vb >= jnp.int32(0), _flush_tpg, lambda: None)
                            new_vb = v0 & jnp.int32(-8)
                            _load_win(new_vb)
                            return new_vb

                        cur_vb = jax.lax.cond(need_reload, _do_reload, lambda: cur_vb)

                        def _eval8(k, st):
                            cur_rv, wc = st
                            _, hit8, bkt8, dk8, og8, nxt_rv = _eval_accutile8(base_slot, k, cur_rv)
                            occ8, last8 = plsc.scan_count(z8, mask=hit8)
                            p8 = jnp.where(hit8, wc + (occ8 - jnp.int32(1)), jnp.int32(0))
                            plsc.store_scatter(ob, [p8], bkt8, mask=hit8)
                            plsc.store_scatter(od, [p8], dk8, mask=hit8)
                            plsc.store_scatter(of, [p8], og8, mask=hit8)
                            tmp_v[...] = z8
                            plsc.store_scatter(tmp_v, [z8], occ8, mask=last8)
                            nh8 = tmp_v[...][0]
                            return nxt_rv, wc + nh8

                        _, w_cnt = jax.lax.fori_loop(0, blk // 8, _eval8, (v0 - cur_vb, w_cnt))
                        out_b, w_cnt = jax.lax.cond(
                            w_cnt >= jnp.int32(blk),
                            lambda: _flush_full(out_b, w_cnt),
                            lambda: (out_b, w_cnt),
                        )
                        return cur_vb, out_b, w_cnt

                    fin_vb, fin_ob, rem_f = jax.lax.fori_loop(
                        0, n_my, _blk_body, (jnp.int32(-1), b_lo, jnp.int32(0))
                    )
                    jax.lax.cond(fin_vb >= jnp.int32(0), _flush_tpg, lambda: None)

                    def _do_tail():
                        def _pad_t(k, _):
                            s8 = pl.ds(k * 8, 8)
                            idx8 = k * jnp.int32(8) + ar8
                            ob[s8] = jnp.where(idx8 < rem_f, ob[s8], jnp.int32(-1))
                            return None

                        jax.lax.fori_loop(0, blk // 8, _pad_t, None)
                        sl_o = pl.ds(fin_ob * blk, blk)
                        w0 = pltpu.async_copy(ob.at[pl.ds(0, blk)], bkt_out.at[sl_o], wsem0)
                        w1 = pltpu.async_copy(od.at[pl.ds(0, blk)], dk_out.at[sl_o], wsem0)
                        w2 = pltpu.async_copy(of.at[pl.ds(0, blk)], fid_out.at[sl_o], wsem0)
                        w0.wait()
                        w1.wait()
                        w2.wait()

                    jax.lax.cond(rem_f > jnp.int32(0), _do_tail, lambda: None)

            else:
                ob0, ob1 = sc["ob0"], sc["ob1"]
                od0, od1 = sc["od0"], sc["od1"]
                of0, of1 = sc["of0"], sc["of1"]
                wsem1 = sc["wsem1"]

                def _sw(b, ob_b, od_b, of_b, ws):
                    sl = pl.ds(b * blk, blk)
                    pltpu.make_async_copy(ob_b, bkt_out.at[sl], ws).start()
                    pltpu.make_async_copy(od_b, dk_out.at[sl], ws).start()
                    pltpu.make_async_copy(of_b, fid_out.at[sl], ws).start()

                def _ww(b, ob_b, od_b, of_b, ws):
                    sl = pl.ds(b * blk, blk)
                    pltpu.make_async_copy(ob_b, bkt_out.at[sl], ws).wait()
                    pltpu.make_async_copy(od_b, dk_out.at[sl], ws).wait()
                    pltpu.make_async_copy(of_b, fid_out.at[sl], ws).wait()

                def _run():
                    def _blk_body(i, cur_vb):
                        b = b_lo + i
                        base_slot = b * jnp.int32(blk)
                        b_al = b & jnp.int32(-8)
                        pltpu.async_copy(bv0_h.at[pl.ds(b_al, 16)], bv0_v, rsem).wait()
                        v0 = plsc.load_gather(bv0_v, [jnp.full((8,), b - b_al, dtype=jnp.int32)])[0]
                        v1 = plsc.load_gather(
                            bv0_v, [jnp.full((8,), b - b_al + jnp.int32(1), dtype=jnp.int32)]
                        )[0]
                        need_reload = (
                            (cur_vb < jnp.int32(0))
                            | (v0 < cur_vb)
                            | ((v1 + jnp.int32(8)) > (cur_vb + jnp.int32(g_win)))
                        )

                        def _do_reload():
                            jax.lax.cond(cur_vb >= jnp.int32(0), _flush_tpg, lambda: None)
                            new_vb = v0 & jnp.int32(-8)
                            _load_win(new_vb)
                            return new_vb

                        cur_vb = jax.lax.cond(need_reload, _do_reload, lambda: cur_vb)
                        slot = i & jnp.int32(1)

                        def _eval_into(ob_b, od_b, of_b, ws):
                            jax.lax.cond(
                                i >= jnp.int32(2),
                                lambda: _ww(b - jnp.int32(2), ob_b, od_b, of_b, ws),
                                lambda: None,
                            )

                            def _eval8(k, cur_rv):
                                s8, hit8, bkt8, dk8, og8, nxt_rv = _eval_accutile8(
                                    base_slot, k, cur_rv
                                )
                                ob_b[s8] = jnp.where(hit8, bkt8, jnp.int32(-1))
                                od_b[s8] = jnp.where(hit8, dk8, jnp.int32(0x7FFFFFFF))
                                of_b[s8] = jnp.where(hit8, og8, jnp.int32(-1))
                                return nxt_rv

                            jax.lax.fori_loop(0, blk // 8, _eval8, v0 - cur_vb)
                            _sw(b, ob_b, od_b, of_b, ws)

                        jax.lax.cond(
                            slot == jnp.int32(0),
                            lambda: _eval_into(ob0, od0, of0, wsem0),
                            lambda: _eval_into(ob1, od1, of1, wsem1),
                        )
                        return cur_vb

                    final_vb = jax.lax.fori_loop(0, n_my, _blk_body, jnp.int32(-1))
                    jax.lax.cond(final_vb >= jnp.int32(0), _flush_tpg, lambda: None)
                    last_slot = (n_my - jnp.int32(1)) & jnp.int32(1)
                    jax.lax.cond(
                        last_slot == jnp.int32(0),
                        lambda: _ww(b_hi - jnp.int32(1), ob0, od0, of0, wsem0),
                        lambda: _ww(b_hi - jnp.int32(1), ob1, od1, of1, wsem1),
                    )
                    jax.lax.cond(
                        n_my >= jnp.int32(2),
                        lambda: jax.lax.cond(
                            last_slot == jnp.int32(0),
                            lambda: _ww(b_hi - jnp.int32(2), ob1, od1, of1, wsem1),
                            lambda: _ww(b_hi - jnp.int32(2), ob0, od0, of0, wsem0),
                        ),
                        lambda: None,
                    )

            jax.lax.cond(n_my > jnp.int32(0), _run, lambda: None)
            pltpu.async_copy(hist_v, hists_out.at[wid], rsem).wait()
            if use_spmem_tpg:
                plsc.subcore_barrier()

                @plsc.parallel_loop(sid, n_sp_blks, mesh.num_subcores)
                def _(sb):
                    sl_s = pl.ds(sb * 1024, 1024)
                    pltpu.async_copy(tpg_sp.at[sl_s], tpg_out.at[cid, sl_s], rsem).wait()

        res = _kern_accu(
            v_ends_p,
            v_starts_p,
            v_txmin_p,
            v_tymin_p,
            v_wt_p,
            v_img_p,
            v_dk_p,
            v_mx_p,
            v_my_p,
            v_c0_p,
            v_c1_p,
            v_c2_p,
            v_thr_p,
            v_orig_g_p,
            blk_v0,
            ar_blk_in,
            act_8,
        )
        bkt_pad, dk_pad, fid_pad, sub_hists = res[:4]
        if use_spmem_tpg:
            tpg = jnp.sum(res[4], axis=0)[:m_entries]
        else:
            # Exact for huge scenes (M > 524k) via tiled 2 MiB SPMEM scatter-add
            # (counts <= 16384 << 2^24, so float32 integer addition is bit-exact).
            act_c = (n_act_eff + jnp.int32(TPU_LANES - 1)) // jnp.int32(TPU_LANES)
            hit_m = bkt_pad >= jnp.int32(0)
            fids_2d = jnp.where(hit_m, fid_pad, jnp.int32(m_entries)).reshape(-1, TPU_LANES)
            tpg = sc_scatter_add_1d_chunks(
                hit_m.astype(jnp.float32).reshape(-1, TPU_LANES),
                fids_2d,
                act_c,
                m_entries,
            ).astype(jnp.int32)
        return tpg, bkt_pad, dk_pad, fid_pad, None, sub_hists, compact_hits

    # Non-AccuTile fast path: cached Gaussian window + double-buffered 3-output emit.
    @pl.kernel(
        out_type=(
            jax.ShapeDtypeStruct((alloc_pad,), jnp.int32),
            jax.ShapeDtypeStruct((alloc_pad,), jnp.int32),
            jax.ShapeDtypeStruct((alloc_pad,), jnp.int32),
            jax.ShapeDtypeStruct((n_workers, t_pad), jnp.int32),
        ),
        mesh=mesh,
        scratch_types=dict(
            ve_v=pltpu.VMEM((g_win,), jnp.int32),
            vs_v=pltpu.VMEM((g_win,), jnp.int32),
            txm_v=pltpu.VMEM((g_win,), jnp.int32),
            tym_v=pltpu.VMEM((g_win,), jnp.int32),
            wt_v=pltpu.VMEM((g_win,), jnp.int32),
            img_v=pltpu.VMEM((g_win,), jnp.int32),
            dk_v=pltpu.VMEM((g_win,), jnp.int32),
            og_v=pltpu.VMEM((g_win,), jnp.int32),
            ob0=pltpu.VMEM((blk,), jnp.int32),
            ob1=pltpu.VMEM((blk,), jnp.int32),
            od0=pltpu.VMEM((blk,), jnp.int32),
            od1=pltpu.VMEM((blk,), jnp.int32),
            of0=pltpu.VMEM((blk,), jnp.int32),
            of1=pltpu.VMEM((blk,), jnp.int32),
            hist_v=pltpu.VMEM((t_pad,), jnp.int32),
            ar_v=pltpu.VMEM((blk,), jnp.int32),
            bv0_v=pltpu.VMEM((16,), jnp.int32),
            act_v=pltpu.VMEM((8,), jnp.int32),
            rsem=pltpu.SemaphoreType.DMA,
            wsem0=pltpu.SemaphoreType.DMA,
            wsem1=pltpu.SemaphoreType.DMA,
        ),
        name="splatax_sc_fused_aabb_emit_hist",
    )
    def _kern_aabb(
        ve_h,
        vs_h,
        txm_h,
        tym_h,
        wt_h,
        img_h,
        dk_h,
        og_h,
        bv0_h,
        ar_h,
        act_h,
        bkt_out,
        dk_out,
        fid_out,
        hists_out,
        ve_v,
        vs_v,
        txm_v,
        tym_v,
        wt_v,
        img_v,
        dk_v,
        og_v,
        ob0,
        ob1,
        od0,
        od1,
        of0,
        of1,
        hist_v,
        ar_v,
        bv0_v,
        act_v,
        rsem,
        wsem0,
        wsem1,
    ):
        wid = jax.lax.axis_index("core") * mesh.num_subcores + jax.lax.axis_index("subcore")
        c0 = pltpu.async_copy(act_h, act_v, rsem)
        c1 = pltpu.async_copy(ar_h, ar_v, rsem)
        c0.wait()
        c1.wait()
        n_act = act_v[...][0]
        n_blks = (n_act + jnp.int32(blk - 1)) // jnp.int32(blk)
        b_lo = (wid * n_blks) // jnp.int32(n_workers)
        b_hi = ((wid + jnp.int32(1)) * n_blks) // jnp.int32(n_workers)
        n_my = b_hi - b_lo

        hist_v[...] = jnp.zeros((t_pad,), jnp.int32)
        ones8 = jnp.ones((8,), jnp.int32)

        def _load_win(v_base):
            gsl = pl.ds(v_base, g_win)
            cps = [
                pltpu.async_copy(ve_h.at[gsl], ve_v, rsem),
                pltpu.async_copy(vs_h.at[gsl], vs_v, rsem),
                pltpu.async_copy(txm_h.at[gsl], txm_v, rsem),
                pltpu.async_copy(tym_h.at[gsl], tym_v, rsem),
                pltpu.async_copy(wt_h.at[gsl], wt_v, rsem),
                pltpu.async_copy(img_h.at[gsl], img_v, rsem),
                pltpu.async_copy(dk_h.at[gsl], dk_v, rsem),
                pltpu.async_copy(og_h.at[gsl], og_v, rsem),
            ]
            for cp in cps:
                cp.wait()

        def _sw(b, ob, od, of, ws):
            sl = pl.ds(b * blk, blk)
            pltpu.make_async_copy(ob, bkt_out.at[sl], ws).start()
            pltpu.make_async_copy(od, dk_out.at[sl], ws).start()
            pltpu.make_async_copy(of, fid_out.at[sl], ws).start()

        def _ww(b, ob, od, of, ws):
            sl = pl.ds(b * blk, blk)
            pltpu.make_async_copy(ob, bkt_out.at[sl], ws).wait()
            pltpu.make_async_copy(od, dk_out.at[sl], ws).wait()
            pltpu.make_async_copy(of, fid_out.at[sl], ws).wait()

        def _run():
            def _blk_body(i, cur_vb):
                b = b_lo + i
                base_slot = b * jnp.int32(blk)
                b_al = b & jnp.int32(-8)
                pltpu.async_copy(bv0_h.at[pl.ds(b_al, 16)], bv0_v, rsem).wait()
                v0 = plsc.load_gather(bv0_v, [jnp.full((8,), b - b_al, dtype=jnp.int32)])[0]
                v1 = plsc.load_gather(
                    bv0_v, [jnp.full((8,), b - b_al + jnp.int32(1), dtype=jnp.int32)]
                )[0]
                need_reload = (
                    (cur_vb < jnp.int32(0))
                    | (v0 < cur_vb)
                    | ((v1 + jnp.int32(8)) > (cur_vb + jnp.int32(g_win)))
                )

                def _do_reload():
                    new_vb = v0 & jnp.int32(-8)
                    _load_win(new_vb)
                    return new_vb

                cur_vb = jax.lax.cond(need_reload, _do_reload, lambda: cur_vb)
                slot = i & jnp.int32(1)

                def _eval_into(ob, od, of, ws):
                    jax.lax.cond(
                        i >= jnp.int32(2),
                        lambda: _ww(b - jnp.int32(2), ob, od, of, ws),
                        lambda: None,
                    )

                    def _eval8(k, cur_rv):
                        s8 = pl.ds(k * 8, 8)
                        slots8 = base_slot + ar_v[s8]
                        inb8 = slots8 < n_act

                        r = jnp.full((8,), cur_rv, dtype=jnp.int32)
                        e3 = plsc.load_gather(ve_v, [r + jnp.int32(3)])
                        r = jnp.where(e3 <= slots8, r + jnp.int32(4), r)
                        e1 = plsc.load_gather(ve_v, [r + jnp.int32(1)])
                        r = jnp.where(e1 <= slots8, r + jnp.int32(2), r)
                        e0 = plsc.load_gather(ve_v, [r])
                        r = jnp.where(e0 <= slots8, r + jnp.int32(1), r)

                        st8 = plsc.load_gather(vs_v, [r])
                        txm8 = plsc.load_gather(txm_v, [r])
                        tym8 = plsc.load_gather(tym_v, [r])
                        wt8 = plsc.load_gather(wt_v, [r])
                        im8 = plsc.load_gather(img_v, [r])
                        dk8 = plsc.load_gather(dk_v, [r])
                        og8 = plsc.load_gather(og_v, [r])

                        loc8 = jnp.maximum(slots8 - st8, jnp.int32(0))
                        q_est = (
                            loc8.astype(jnp.float32) / wt8.astype(jnp.float32) + jnp.float32(1e-5)
                        ).astype(jnp.int32)
                        rem8 = loc8 - q_est * wt8
                        q8 = jnp.where(
                            rem8 < 0,
                            q_est - jnp.int32(1),
                            jnp.where(rem8 >= wt8, q_est + jnp.int32(1), q_est),
                        )
                        r8 = loc8 - q8 * wt8
                        ty8 = tym8 + q8
                        tx8 = txm8 + r8

                        bkt8 = im8 * jnp.int32(num_tiles) + ty8 * jnp.int32(tile_width) + tx8
                        ob[s8] = jnp.where(inb8, bkt8, jnp.int32(-1))
                        od[s8] = jnp.where(inb8, dk8, jnp.int32(0x7FFFFFFF))
                        of[s8] = jnp.where(inb8, og8, jnp.int32(-1))

                        plsc.addupdate_scatter(
                            hist_v, [jnp.where(inb8, bkt8, jnp.int32(0))], ones8, mask=inb8
                        )

                        r_last = r[7]
                        e_last = plsc.load_gather(
                            ve_v, [jnp.full((8,), r_last, dtype=jnp.int32)]
                        )[0]
                        nxt_slot = base_slot + (k + jnp.int32(1)) * jnp.int32(8)
                        return jnp.where(e_last <= nxt_slot, r_last + jnp.int32(1), r_last)

                    jax.lax.fori_loop(0, blk // 8, _eval8, v0 - cur_vb)
                    _sw(b, ob, od, of, ws)

                jax.lax.cond(
                    slot == jnp.int32(0),
                    lambda: _eval_into(ob0, od0, of0, wsem0),
                    lambda: _eval_into(ob1, od1, of1, wsem1),
                )
                return cur_vb

            jax.lax.fori_loop(0, n_my, _blk_body, jnp.int32(-1))
            last_slot = (n_my - jnp.int32(1)) & jnp.int32(1)
            jax.lax.cond(
                last_slot == jnp.int32(0),
                lambda: _ww(b_hi - jnp.int32(1), ob0, od0, of0, wsem0),
                lambda: _ww(b_hi - jnp.int32(1), ob1, od1, of1, wsem1),
            )
            jax.lax.cond(
                n_my >= jnp.int32(2),
                lambda: jax.lax.cond(
                    last_slot == jnp.int32(0),
                    lambda: _ww(b_hi - jnp.int32(2), ob1, od1, of1, wsem1),
                    lambda: _ww(b_hi - jnp.int32(2), ob0, od0, of0, wsem0),
                ),
                lambda: None,
            )

        jax.lax.cond(n_my > jnp.int32(0), _run, lambda: None)
        pltpu.async_copy(hist_v, hists_out.at[wid], rsem).wait()

    bkt_pad, dk_pad, fid_pad, sub_hists = _kern_aabb(
        v_ends_p,
        v_starts_p,
        v_txmin_p,
        v_tymin_p,
        v_wt_p,
        v_img_p,
        v_dk_p,
        v_orig_g_p,
        blk_v0,
        ar_blk_in,
        act_8,
    )
    return aabb_counts, bkt_pad, dk_pad, fid_pad, None, sub_hists, False


def isect_tiles_tpu(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    sort: bool = True,
    segmented: bool = False,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    conics: Array | None = None,
    opacities: Array | None = None,
    *,
    max_isects: int | None = None,
    skip_tail: bool = False,
    return_pair_count: bool = False,
    return_overflow: bool = False,
    return_packed_chunks: bool = False,
) -> tuple[Any, ...]:
    """Pallas Mosaic TPU tile intersection & depth sorting."""
    del segmented, gaussian_ids
    x64 = bool(jax.config.jax_enable_x64)
    key_dtype = jnp.int64 if x64 else jnp.uint32
    orig_shape = depths.shape

    def _finish(
        tiles_per_gauss: Array,
        isect_out: Array,
        flatten_ids: Array,
        req: Array,
        cap: int,
        known_pc: Array | None = None,
        packed_chunks: tuple[Array, Array, Array, Array] | None = None,
    ):
        res: tuple[Any, ...] = (tiles_per_gauss, isect_out, flatten_ids)
        if return_overflow:
            pc = (
                known_pc.reshape(1).astype(jnp.int32)
                if known_pc is not None
                else jnp.sum(flatten_ids >= 0, dtype=jnp.int32).reshape(1)
            )
            req_a = jnp.asarray(req, dtype=jnp.int32).reshape(1)
            ovf_a = (req_a > jnp.int32(cap)).reshape(1)
            res = (*res, pc, req_a, ovf_a)
        elif return_pair_count:
            pc = (
                known_pc.reshape(1).astype(jnp.int32)
                if known_pc is not None
                else jnp.sum(flatten_ids >= 0, dtype=jnp.int32).reshape(1)
            )
            res = (*res, pc)
        if return_packed_chunks:
            return (*res, packed_chunks)
        return res

    if packed:
        if n_images is None or image_ids is None:
            raise ValueError("packed=True requires n_images and image_ids")
        n_imgs = int(n_images)
        m_entries = int(depths.shape[0])
        m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(m_entries, 2)
        rad = jnp.asarray(radii, dtype=jnp.int32).reshape(m_entries, 2)
        dep = jnp.asarray(depths, dtype=jnp.float32).reshape(m_entries)
        img_ids = jnp.asarray(image_ids, dtype=jnp.uint32).reshape(m_entries)
    else:
        n_gauss = int(depths.shape[-1])
        n_imgs = int(math.prod(depths.shape[:-1])) if depths.ndim > 1 else 1
        m_entries = n_imgs * n_gauss
        m2d = jnp.asarray(means2d, dtype=jnp.float32).reshape(m_entries, 2)
        rad = jnp.asarray(radii, dtype=jnp.int32).reshape(m_entries, 2)
        dep = jnp.asarray(depths, dtype=jnp.float32).reshape(m_entries)
        img_ids = jnp.repeat(jnp.arange(n_imgs, dtype=jnp.uint32), n_gauss)

    if m_entries == 0:
        return _finish(
            jnp.zeros(orig_shape, dtype=jnp.int32),
            jnp.zeros((0,), dtype=key_dtype),
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.int32(0),
            0,
        )

    use_accutile = conics is not None and opacities is not None
    num_tiles = tile_width * tile_height
    tile_n_bits = bits_for_count(num_tiles)

    tx_min, ty_min, w_tiles, aabb_counts, depth_u32 = _aabb_bounds_tpu(
        m2d, rad, dep, tile_size=tile_size, tile_width=tile_width, tile_height=tile_height
    )
    cum = jnp.cumsum(aabb_counts, dtype=jnp.int32)
    starts = cum - aabb_counts

    is_traced = isinstance(cum, jax.core.Tracer)
    is_padded = max_isects is not None or is_traced
    if max_isects is not None:
        alloc = int(max_isects)
        if alloc <= 0:
            return _finish(
                aabb_counts.reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
                cum[-1],
                0,
            )
    elif is_traced:
        alloc = min(m_entries * num_tiles, max(m_entries * 64, 4096))
    else:
        total = int(cum[-1])
        if total == 0:
            return _finish(
                aabb_counts.reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
                jnp.int32(0),
                0,
            )
        alloc = total

    total_tiles = n_imgs * num_tiles
    use_sc_bucket_sort = (
        sort
        and not x64
        and has_tpu_sparsecore()
        and alloc >= 4096
        and 0 < total_tiles <= 16384
    )
    known_pc: Array | None = None

    if use_sc_bucket_sort:
        con = (
            jnp.asarray(conics, dtype=jnp.float32).reshape(m_entries, 3)
            if use_accutile
            else None
        )
        opa = (
            jnp.asarray(opacities, dtype=jnp.float32).reshape(m_entries)
            if use_accutile
            else None
        )
        tiles_per_gauss, bkt_pad, dk_pad, fid_pad, hit_pad, sub_hists, compact_pw = (
            _sc_fused_emit_hist(
                tx_min,
                ty_min,
                w_tiles,
                aabb_counts,
                depth_u32,
                img_ids,
                starts,
                cum,
                m2d if use_accutile else None,
                con,
                opa,
                tile_size=tile_size,
                tile_width=tile_width,
                num_tiles=num_tiles,
                total_tiles=total_tiles,
                alloc=alloc,
                use_accutile=use_accutile,
            )
        )
        direct_chunks = bool(return_packed_chunks)
        sort_res = sc_tc_bucket_sort_tiles(
            bkt_pad,
            dk_pad,
            fid_pad,
            hit_pad,
            cum[-1],
            total_tiles=total_tiles,
            num_tiles_per_img=num_tiles,
            tile_n_bits=tile_n_bits,
            alloc=alloc,
            sub_hists=sub_hists,
            pre_padded_s32=True,
            skip_tail=skip_tail,
            return_packed_chunks=direct_chunks,
            m_total=m_entries,
            compact_per_worker=compact_pw,
        )
        if direct_chunks:
            tile_keys, flatten_ids, known_pc, packed_chunks_out = sort_res
        else:
            tile_keys, flatten_ids, known_pc = sort_res
            packed_chunks_out = None
            if not is_padded:
                pc_n = int(known_pc)
                tile_keys = tile_keys[:pc_n]
                flatten_ids = flatten_ids[:pc_n]
        return _finish(
            tiles_per_gauss.reshape(orig_shape),
            tile_keys,
            flatten_ids,
            cum[-1],
            alloc,
            known_pc=known_pc,
            packed_chunks=packed_chunks_out,
        )

    g_idx, in_bounds = expand_segment_ids_diff(starts, cum, aabb_counts, alloc)
    safe_g = jnp.where(in_bounds, g_idx, jnp.int32(m_entries))
    slots = jnp.arange(alloc, dtype=jnp.int32)

    if use_accutile:
        con = jnp.asarray(conics, dtype=jnp.float32).reshape(m_entries, 3)
        opa = jnp.asarray(opacities, dtype=jnp.float32).reshape(m_entries)
        (
            starts_s,
            tx_min_s,
            ty_min_s,
            w_tiles_s,
            img_s,
            dkey_s,
            mx_s,
            my_s,
            c0_s,
            c1_s,
            c2_s,
            opa_s,
        ) = sc_gather_multi_1d(
            (
                starts,
                tx_min,
                ty_min,
                w_tiles,
                img_ids,
                depth_u32,
                m2d[:, 0],
                m2d[:, 1],
                con[:, 0],
                con[:, 1],
                con[:, 2],
                opa,
            ),
            safe_g,
            m_entries,
            active_count=cum[-1],
        )
        local = slots - starts_s
        wt = jnp.maximum(w_tiles_s, jnp.int32(1))
        ty = ty_min_s + local // wt
        tx = tx_min_s + local % wt
        gid_s = jnp.where(in_bounds, g_idx, jnp.int32(-1))
        tile_keys, depth_keys, flatten_ids, hit_i, _ = _accutile_emit_tpu(
            mx_s,
            my_s,
            c0_s,
            c1_s,
            c2_s,
            opa_s,
            tx,
            ty,
            img_s,
            dkey_s,
            gid_s,
            in_bounds,
            cum[-1],
            tile_size=tile_size,
            tile_width=tile_width,
            num_tiles=num_tiles,
            tile_n_bits=tile_n_bits,
        )
        hit_prefix = jnp.concatenate(
            [jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(hit_i, dtype=jnp.int32)]
        )
        alloc_i = jnp.int32(alloc)
        (end_hits,) = sc_gather_multi_1d((hit_prefix,), jnp.minimum(cum, alloc_i), alloc + 1)
        (start_hits,) = sc_gather_multi_1d((hit_prefix,), jnp.minimum(starts, alloc_i), alloc + 1)
        tiles_per_gauss = end_hits - start_hits
        if not is_padded:
            keep = jnp.flatnonzero(hit_i > 0)
            tile_keys = tile_keys[keep]
            depth_keys = depth_keys[keep]
            flatten_ids = flatten_ids[keep]
    else:
        starts_s, tx_min_s, ty_min_s, w_tiles_s, img_s, dkey_s = sc_gather_multi_1d(
            (starts, tx_min, ty_min, w_tiles, img_ids, depth_u32),
            safe_g,
            m_entries,
            active_count=cum[-1],
        )
        local = slots - starts_s
        wt = jnp.maximum(w_tiles_s, jnp.int32(1))
        ty = ty_min_s + local // wt
        tx = tx_min_s + local % wt
        tid_i = ty * jnp.int32(tile_width) + tx
        tid = tid_i.astype(jnp.uint32)
        tile_keys = jnp.where(
            in_bounds,
            (img_s << jnp.uint32(tile_n_bits)) | tid,
            jnp.uint32(0xFFFFFFFF),
        )
        depth_keys = jnp.where(in_bounds, dkey_s, jnp.uint32(0xFFFFFFFF))
        flatten_ids = jnp.where(in_bounds, g_idx, jnp.int32(-1))
        tiles_per_gauss = aabb_counts

    if sort and int(tile_keys.shape[0]) > 0:
        tile_keys, depth_keys, flatten_ids = jax.lax.sort(
            (tile_keys, depth_keys, flatten_ids), num_keys=2, is_stable=True
        )

    if x64:
        isect_out = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(jnp.int64)
    else:
        isect_out = tile_keys
    return _finish(
        tiles_per_gauss.reshape(orig_shape),
        isect_out,
        flatten_ids,
        cum[-1],
        alloc,
        known_pc=known_pc,
    )


def isect_offset_encode_tpu(
    isect_ids: Array,
    n_images: int,
    tile_width: int,
    tile_height: int,
    *,
    pair_count: Array | None = None,
) -> Array:
    """Encode sorted ``isect_ids`` into per-tile exclusive start offsets ``[n_images, TH, TW]``.

    Uses a parallel SparseCore binary-search kernel on 32-bit tile keys (avoiding the 50 MB
    TensorCore ``jnp.where`` copy + XLA binary search, ~6.8x faster on TPU v6e), and falls back
    cleanly to vectorized ``jnp.searchsorted`` for 64-bit keys or non-SparseCore devices.
    """
    num_tiles = tile_width * tile_height
    tile_n_bits = bits_for_count(num_tiles)
    n_isects = int(isect_ids.shape[0])
    x64 = bool(jax.config.jax_enable_x64)
    out_dtype = jnp.int64 if x64 else jnp.int32

    if n_isects == 0:
        return jnp.zeros((n_images, tile_height, tile_width), dtype=out_dtype)

    if (
        has_tpu_sparsecore()
        and not x64
        and isect_ids.dtype not in (jnp.int64, jnp.uint64)
        and n_isects >= 1024
    ):
        tot_t = n_images * num_tiles
        img_idx = jnp.arange(n_images, dtype=jnp.uint32)[:, None]
        tile_idx = jnp.arange(num_tiles, dtype=jnp.uint32)[None, :]
        q_u32 = ((img_idx << jnp.uint32(tile_n_bits)) | tile_idx).reshape(-1)
        q_s32 = jax.lax.bitcast_convert_type(q_u32 ^ jnp.uint32(0x80000000), jnp.int32)
        tk_raw = jax.lax.bitcast_convert_type(isect_ids.astype(jnp.uint32).reshape(-1), jnp.int32)
        blk = 128
        t_pad = align_up(tot_t, blk)
        n_blks = t_pad // blk
        q_pad = pad_axis(q_s32, 0, t_pad, 0x7FFFFFFF)
        n_eff = (
            jnp.minimum(pair_count.reshape(()).astype(jnp.int32), jnp.int32(n_isects))
            if pair_count is not None
            else jnp.int32(n_isects)
        )
        neff_8 = jnp.broadcast_to(n_eff.reshape(1), (8,))
        mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
        n_workers = mesh.num_cores * mesh.num_subcores
        n_steps = int(n_isects).bit_length() + 1

        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((t_pad,), jnp.int32),
            mesh=mesh,
            scratch_types=dict(
                q_v=pltpu.VMEM((blk,), jnp.int32),
                lo_v=pltpu.VMEM((blk,), jnp.int32),
                hi_v=pltpu.VMEM((blk,), jnp.int32),
                mid_v=pltpu.VMEM((blk,), jnp.int32),
                val_v=pltpu.VMEM((blk,), jnp.int32),
                ne_v=pltpu.VMEM((8,), jnp.int32),
                sem=pltpu.SemaphoreType.DMA,
            ),
            name="splatax_sc_isect_offset_encode",
        )
        def _off_kern(tk_h, q_h, ne_h, out_h, q_v, lo_v, hi_v, mid_v, val_v, ne_v, sem):
            wid = jax.lax.axis_index("core") * mesh.num_subcores + jax.lax.axis_index("subcore")
            pltpu.async_copy(ne_h, ne_v, sem).wait()
            hi0 = ne_v[...][0]
            sign_bit = jnp.int32(-2147483648)

            @plsc.parallel_loop(wid, n_blks, n_workers)
            def _(b):
                sl = pl.ds(b * blk, blk)
                pltpu.async_copy(q_h.at[sl], q_v, sem).wait()
                lo_v[...] = jnp.zeros((blk,), jnp.int32)
                hi_v[...] = jnp.full((blk,), hi0, jnp.int32)

                def _step(_, __):
                    lo = lo_v[...]
                    hi = hi_v[...]
                    act = lo < hi
                    m = (lo + hi) >> jnp.int32(1)
                    mid_v[...] = jnp.where(act, m, jnp.int32(n_isects))
                    val_v[...] = jnp.full((blk,), jnp.int32(0x7FFFFFFF), jnp.int32)
                    pltpu.async_copy(
                        tk_h.at[plsc.Indices(mid_v, ignored_value=n_isects)], val_v, sem
                    ).wait()
                    v_ord = val_v[...] ^ sign_bit
                    go_r = act & (v_ord < q_v[...])
                    go_l = act & (~go_r)
                    lo_v[...] = jnp.where(go_r, m + jnp.int32(1), lo)
                    hi_v[...] = jnp.where(go_l, m, hi)
                    return None

                jax.lax.fori_loop(0, n_steps, _step, None)
                pltpu.async_copy(lo_v, out_h.at[sl], sem).wait()

        return _off_kern(tk_raw, q_pad, neff_8)[:tot_t].reshape(
            n_images, tile_height, tile_width
        )

    if isect_ids.dtype in (jnp.int64, jnp.uint64):
        tile_keys = jnp.right_shift(isect_ids.astype(jnp.uint64), jnp.uint64(32))
        if pair_count is not None:
            n_eff = pair_count.reshape(()).astype(jnp.int32)
            tile_keys = jnp.where(
                jnp.arange(n_isects, dtype=jnp.int32) < n_eff,
                tile_keys,
                jnp.uint64(0xFFFFFFFF),
            )
        img_idx = jnp.arange(n_images, dtype=jnp.uint64)[:, None]
        tile_idx = jnp.arange(num_tiles, dtype=jnp.uint64)[None, :]
        query_keys = ((img_idx << jnp.uint64(tile_n_bits)) | tile_idx).reshape(-1)
    else:
        tile_keys = isect_ids.astype(jnp.uint32)
        if pair_count is not None:
            n_eff = pair_count.reshape(()).astype(jnp.int32)
            tile_keys = jnp.where(
                jnp.arange(n_isects, dtype=jnp.int32) < n_eff,
                tile_keys,
                jnp.uint32(0xFFFFFFFF),
            )
        img_idx = jnp.arange(n_images, dtype=jnp.uint32)[:, None]
        tile_idx = jnp.arange(num_tiles, dtype=jnp.uint32)[None, :]
        query_keys = ((img_idx << jnp.uint32(tile_n_bits)) | tile_idx).reshape(-1)

    offsets = jnp.searchsorted(tile_keys, query_keys, side="left").astype(out_dtype)
    if pair_count is not None:
        offsets = jnp.minimum(offsets, pair_count.reshape(()).astype(out_dtype))
    return offsets.reshape(n_images, tile_height, tile_width)


__all__ = ["isect_offset_encode_tpu", "isect_tiles_tpu"]
