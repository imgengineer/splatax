# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Mosaic TPU helpers, alignment utilities, and VPU parallel scans."""

from __future__ import annotations

import os
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

try:
    import jax.pallas as pl
    from jax.pallas import tpu as pltpu
except ImportError:
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

try:
    from jax.pallas import tpu_sc as plsc
except ImportError:
    try:
        from jax.experimental.pallas import tpu_sc as plsc
    except ImportError:
        plsc = None  # type: ignore[assignment]

# Native TPU TensorCore VPU tiling: 8 sublanes x 128 lanes (32-bit elements).
TPU_SUBLANES: int = 8
TPU_LANES: int = 128

# Safe per-SparseCore SPMEM (VMEM_SHARED) user word budget (4 MiB = 1,048,576 f32 words,
# shared with all 16 subcores' tile_spmem allocations).
_SC_SPMEM_MAX_WORDS: int = 851_968  # 3.25 MiB, leaves 0.75 MiB for 16x tile_spmem + compiler temps
_SC_SPMEM_TILE_N: int = 524_288  # 2 MiB N-tile when m_total exceeds single-pass SPMEM budget


def has_tpu_sparsecore() -> bool:
    """Return True when running on a real TPU with Pallas SparseCore (``tpu_sc``) support."""
    if plsc is None or jax.default_backend() != "tpu" or use_tpu_interpret():
        return False
    try:
        info = pltpu.get_tpu_info()
        return getattr(info, "sparse_core", None) is not None
    except Exception:
        return False


def expand_segment_ids_diff(
    starts: Array,
    ends: Array,
    counts: Array,
    alloc: int,
) -> tuple[Array, Array]:
    """Expand exclusive segment starts/ends into per-slot segment IDs in O(M + alloc).

    Bit-exact replacement for ``jnp.searchsorted(ends, jnp.arange(alloc), side="right")`` that
    avoids O(alloc * log M) random binary-search gathers on TPU HBM (~600x faster on TPU v6e).

    Returns:
        ``(seg_ids [alloc] int32, in_bounds [alloc] bool)``.
    """
    m = int(counts.shape[0])
    if alloc == 0:
        return jnp.zeros((0,), dtype=jnp.int32), jnp.zeros((0,), dtype=jnp.bool_)
    if m == 0:
        return jnp.zeros((alloc,), dtype=jnp.int32), jnp.zeros((alloc,), dtype=jnp.bool_)
    active = counts > 0
    val = jnp.where(active, jnp.arange(m, dtype=jnp.int32), jnp.int32(0))
    alloc_i = jnp.int32(alloc)
    idx_s = jnp.where(active, starts, alloc_i)
    idx_e = jnp.where(active, ends, alloc_i)
    diff = jnp.zeros((alloc,), dtype=jnp.int32)
    diff = diff.at[idx_s].add(val, mode="drop")
    diff = diff.at[idx_e].add(-val, mode="drop")
    seg_ids = jnp.cumsum(diff, dtype=jnp.int32)
    in_bounds = jnp.arange(alloc, dtype=jnp.int32) < ends[-1]
    return seg_ids, in_bounds


def sc_gather_multi_1d(
    tables: Sequence[Array],
    indices: Array,
    ignored_value: int,
    *,
    active_count: Array | None = None,
    blk_size: int = 1024,
) -> tuple[Array, ...]:
    """Gather ``K`` 1D 32-bit tables ``[M]`` at ``indices [S]`` on TPU SparseCore.

    Every table is bitcast to ``float32`` inside the SparseCore DMA kernel and bitcast back to its
    original 32-bit dtype, avoiding XLA's slow TensorCore dynamic-gather lowering (~25-50x faster
    on TPU v6e). Falls back cleanly to standard JAX gather when SparseCore is unavailable.
    """
    k = len(tables)
    if k == 0:
        return ()
    s_len = int(indices.shape[0])
    if s_len == 0:
        return tuple(jnp.zeros((0,), dtype=t.dtype) for t in tables)

    if not has_tpu_sparsecore():
        # Clean fallback (CPU interpret / non-SC devices): clamp ignored_value safely.
        m_len = int(tables[0].shape[0])
        safe_idx = jnp.minimum(jnp.maximum(indices, jnp.int32(0)), jnp.int32(max(m_len - 1, 0)))
        valid = (indices >= jnp.int32(0)) & (indices < jnp.int32(m_len))
        return tuple(
            jnp.where(valid, t[safe_idx], jnp.asarray(0, dtype=t.dtype)) for t in tables
        )

    orig_dtypes = [t.dtype for t in tables]
    f32_tables = tuple(jax.lax.bitcast_convert_type(t.reshape(-1), jnp.float32) for t in tables)
    s_pad = align_up(s_len, blk_size)
    n_blks = s_pad // blk_size
    idx_pad = pad_axis(indices.astype(jnp.int32).reshape(-1), 0, s_pad, ignored_value)
    if active_count is None:
        act_blks = jnp.full((8,), n_blks, dtype=jnp.int32)
    else:
        n_eff = jnp.minimum(active_count.reshape(()).astype(jnp.int32), jnp.int32(s_len))
        act_b = (n_eff + jnp.int32(blk_size - 1)) // jnp.int32(blk_size)
        act_blks = jnp.broadcast_to(act_b.reshape(1), (8,))

    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
    n_workers = mesh.num_cores * mesh.num_subcores
    # SparseCore per-subcore VMEM is 256 KiB; chunk channels in groups of up to 6 (24 KiB + 4 KiB idx).
    max_grp = 6
    out_list: list[Array] = []

    for g_start in range(0, k, max_grp):
        grp_tables = f32_tables[g_start : g_start + max_grp]
        g_len = len(grp_tables)

        @pl.kernel(
            out_type=tuple(jax.ShapeDtypeStruct((s_pad,), jnp.float32) for _ in range(g_len)),
            mesh=mesh,
            scratch_types=dict(
                idx_v=pltpu.VMEM((blk_size,), jnp.int32),
                out_vs=tuple(pltpu.VMEM((blk_size,), jnp.float32) for _ in range(g_len)),
                act_v=pltpu.VMEM((8,), jnp.int32),
                sem=pltpu.SemaphoreType.DMA,
            ),
            name=f"splatax_sc_gather_{g_len}x1d",
        )
        def _kern(*args, idx_v, out_vs, act_v, sem, _g_len=g_len):
            t_hbms = args[:_g_len]
            idx_hbm = args[_g_len]
            act_hbm = args[_g_len + 1]
            o_hbms = args[_g_len + 2 :]
            wid = jax.lax.axis_index("core") * mesh.num_subcores + jax.lax.axis_index("subcore")
            pltpu.async_copy(act_hbm, act_v, sem).wait()
            n_act_b = act_v[...][0]

            @plsc.parallel_loop(wid, n_act_b, n_workers)
            def _(b):
                sl = pl.ds(b * blk_size, blk_size)
                pltpu.async_copy(idx_hbm.at[sl], idx_v, sem).wait()
                g_idx = plsc.Indices(idx_v, ignored_value=ignored_value)
                z_blk = jnp.zeros((blk_size,), jnp.float32)
                for j in range(_g_len):
                    out_vs[j][...] = z_blk
                gcps = [pltpu.async_copy(t_hbms[j].at[g_idx], out_vs[j], sem) for j in range(_g_len)]
                for cp in gcps:
                    cp.wait()
                wcps = [pltpu.async_copy(out_vs[j], o_hbms[j].at[sl], sem) for j in range(_g_len)]
                for cp in wcps:
                    cp.wait()

        res = _kern(*grp_tables, idx_pad, act_blks)
        if g_len == 1 and not isinstance(res, tuple):
            res = (res,)
        for r in res:
            out_list.append(r[:s_len])

    return tuple(
        jax.lax.bitcast_convert_type(out_list[i], orig_dtypes[i]) for i in range(k)
    )


def sc_stream_compact_and_blkv0(
    vis_mask: Array,
    tables: Sequence[Array],
    nb_pad: int,
    *,
    blk: int = 512,
    pad_tail: int = 1048,
) -> tuple[tuple[Array, ...], Array, Array, Array]:
    """Single-pass streaming SparseCore compaction + zero-searchsorted ``blk_v0`` builder.

    Streams contiguous ``blk``-element blocks from all ``K`` 32-bit 1D tables ``[M]`` (where
    ``tables[0]`` is inclusive AABB ends ``cum`` and ``tables[1]`` is exclusive ``starts``),
    compacts ``vis_mask`` entries in VMEM via ``plsc.scan_count`` with zero random HBM gathers,
    emits compacted original Gaussian indices ``v_orig_g`` inline, and scatters 1024-slot block
    crossing owners into ``VMEM_SHARED`` to produce bit-exact ``blk_v0 [nb_pad]`` without calling
    ``jnp.searchsorted`` on HBM.
    """
    k_ch = len(tables)
    m = int(vis_mask.shape[0])
    n_out_pad = align_up(m + pad_tail, 8)
    orig_dtypes = [t.dtype for t in tables]

    if m == 0:
        empty_tabs = tuple(jnp.zeros((0,), dtype=dt) for dt in orig_dtypes)
        return (
            empty_tabs,
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.int32(0),
            jnp.zeros((nb_pad,), dtype=jnp.int32),
        )

    sp_blks = ceil_div(nb_pad, 1024)
    nb_sp = sp_blks * 1024
    use_sp_blkv0 = nb_sp <= 65536

    if not has_tpu_sparsecore():
        vis = jnp.asarray(vis_mask, dtype=jnp.bool_).reshape(-1)
        vis_cum = jnp.cumsum(vis.astype(jnp.int32), dtype=jnp.int32)
        n_vis = vis_cum[-1]
        vis_pos = jnp.where(vis, vis_cum - jnp.int32(1), jnp.int32(m))
        vis_g = jnp.full((m,), m, dtype=jnp.int32).at[vis_pos].set(
            jnp.arange(m, dtype=jnp.int32), mode="drop"
        )
        comp = sc_gather_multi_1d(tables, vis_g, m, active_count=n_vis)
        in_vis = jnp.arange(m, dtype=jnp.int32) < n_vis
        v_ends = jnp.where(in_vis, comp[0], jnp.int32(0x7FFFFFFF))
        b_slots = jnp.arange(nb_pad, dtype=jnp.int32) * jnp.int32(1024)
        bv0 = jnp.minimum(jnp.searchsorted(v_ends, b_slots, side="right"), jnp.int32(m))
        return comp, vis_g, n_vis, bv0

    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
    n_cores = mesh.num_cores
    n_sub = mesh.num_subcores
    n_workers = n_cores * n_sub
    m_pad = align_up(m, blk)
    n_blks = m_pad // blk

    f32_tabs = tuple(
        pad_axis(jax.lax.bitcast_convert_type(t.reshape(-1), jnp.float32), 0, m_pad, 0.0)
        for t in tables
    )
    vis_i = pad_axis(jnp.asarray(vis_mask, dtype=jnp.int32).reshape(-1), 0, m_pad, 0)
    blk_counts = jnp.sum(vis_i.reshape(n_blks, blk), axis=1, dtype=jnp.int32)
    blk_cum = jnp.cumsum(blk_counts, dtype=jnp.int32)
    n_vis = blk_cum[-1]
    w_ar = jnp.arange(n_workers, dtype=jnp.int32)
    w_blo = (w_ar * jnp.int32(n_blks)) // jnp.int32(n_workers)
    w_out_off = jnp.where(w_blo > 0, blk_cum[jnp.maximum(w_blo - jnp.int32(1), 0)], jnp.int32(0))
    w_off_p = pad_axis(w_out_off, 0, align_up(n_workers, 8), 0)
    nvis_8 = jnp.broadcast_to(n_vis.reshape(1), (8,))

    cbuf = 2 * blk
    out_types: tuple[jax.ShapeDtypeStruct, ...] = (
        tuple(jax.ShapeDtypeStruct((n_out_pad,), jnp.float32) for _ in range(k_ch))
        + (jax.ShapeDtypeStruct((n_out_pad,), jnp.int32),)
        + ((jax.ShapeDtypeStruct((n_cores, nb_sp), jnp.int32),) if use_sp_blkv0 else ())
    )
    scratch: dict[str, Any] = dict(
        vis_v=pltpu.VMEM((blk,), jnp.int32),
        in_vs=tuple(pltpu.VMEM((blk,), jnp.float32) for _ in range(k_ch)),
        out_vs=tuple(pltpu.VMEM((cbuf,), jnp.float32) for _ in range(k_ch)),
        og_o=pltpu.VMEM((cbuf,), jnp.int32),
        woff_v=pltpu.VMEM((align_up(n_workers, 8),), jnp.int32),
        nvis_v=pltpu.VMEM((8,), jnp.int32),
        tmp_v=pltpu.VMEM((8,), jnp.int32),
        rsem=pltpu.SemaphoreType.DMA,
        wsem=pltpu.SemaphoreType.DMA,
    )
    if use_sp_blkv0:
        scratch["bv0_sp"] = pltpu.VMEM_SHARED((nb_sp,), jnp.int32)
        scratch["inf_v"] = pltpu.VMEM((1024,), jnp.int32)
        scratch["bidx_v"] = pltpu.VMEM((blk,), jnp.int32)
        scratch["bval_v"] = pltpu.VMEM((blk,), jnp.int32)
        scratch["bi8_v"] = pltpu.VMEM((8,), jnp.int32)
        scratch["bv8_v"] = pltpu.VMEM((8,), jnp.int32)

    @pl.kernel(
        out_type=out_types,
        mesh=mesh,
        scratch_types=scratch,
        name=f"splatax_sc_stream_compact_{k_ch}ch",
    )
    def _kern(*args, **sc):
        vis_h = args[0]
        in_hs = args[1 : 1 + k_ch]
        woff_h = args[1 + k_ch]
        nvis_h = args[2 + k_ch]
        out_hs = args[3 + k_ch : 3 + 2 * k_ch]
        og_h = args[3 + 2 * k_ch]
        bv0_h = args[4 + 2 * k_ch] if use_sp_blkv0 else None

        vis_v, in_vs, out_vs, og_o = sc["vis_v"], sc["in_vs"], sc["out_vs"], sc["og_o"]
        woff_v, nvis_v, tmp_v = sc["woff_v"], sc["nvis_v"], sc["tmp_v"]
        rsem, wsem = sc["rsem"], sc["wsem"]
        cid = jax.lax.axis_index("core")
        sid = jax.lax.axis_index("subcore")
        wid = cid * n_sub + sid

        c_o = pltpu.async_copy(woff_h, woff_v, rsem)
        c_n = pltpu.async_copy(nvis_h, nvis_v, rsem)
        c_o.wait()
        c_n.wait()
        n_vis_s = nvis_v[...][0]

        if use_sp_blkv0:
            bv0_sp, inf_v = sc["bv0_sp"], sc["inf_v"]
            bidx_v, bval_v = sc["bidx_v"], sc["bval_v"]
            bi8_v, bv8_v = sc["bi8_v"], sc["bv8_v"]
            inf_v[...] = jnp.full((1024,), n_vis_s, jnp.int32)

            @plsc.parallel_loop(sid, sp_blks, n_sub)
            def _(sb):
                pltpu.async_copy(inf_v, bv0_sp.at[pl.ds(sb * 1024, 1024)], rsem).wait()

            plsc.subcore_barrier()

        out_base = plsc.load_gather(woff_v, [jnp.full((8,), wid, jnp.int32)])[0]
        b_lo = (wid * jnp.int32(n_blks)) // jnp.int32(n_workers)
        b_hi = ((wid + jnp.int32(1)) * jnp.int32(n_blks)) // jnp.int32(n_workers)
        n_my = b_hi - b_lo
        z8 = jnp.zeros((8,), jnp.int32)
        ar8 = jnp.arange(8, dtype=jnp.int32)

        def _write_unaligned_small(dst0, count):
            m8 = ar8 < count
            tmp_v[...] = jnp.where(m8, dst0 + ar8, jnp.int32(n_out_pad))
            gidx = plsc.Indices(tmp_v, ignored_value=n_out_pad)
            s8 = pl.ds(0, 8)
            cps = [pltpu.async_copy(out_vs[j].at[s8], out_hs[j].at[gidx], wsem) for j in range(k_ch)]
            cps.append(pltpu.async_copy(og_o.at[s8], og_h.at[gidx], wsem))
            for cp in cps:
                cp.wait()

        def _shift_down(shift_n, total_cnt):
            rem = total_cnt - shift_n

            def _sh(k, _):
                p8 = shift_n + k * jnp.int32(8) + ar8
                d8 = pl.ds(k * 8, 8)
                for j in range(k_ch):
                    out_vs[j][d8] = plsc.load_gather(out_vs[j], [p8])
                og_o[d8] = plsc.load_gather(og_o, [p8])
                return None

            jax.lax.fori_loop(0, (rem + jnp.int32(7)) // jnp.int32(8), _sh, None)
            return rem

        def _flush_aligned(w_dst, wc):
            rem_al = w_dst & jnp.int32(7)

            def _align():
                need = jnp.int32(8) - rem_al
                _write_unaligned_small(w_dst, need)
                return w_dst + need, _shift_down(need, wc)

            w_dst, wc = jax.lax.cond(rem_al != jnp.int32(0), _align, lambda: (w_dst, wc))

            def _fl_blk():
                dsl = pl.ds(w_dst, blk)
                ssl = pl.ds(0, blk)
                cps = [
                    pltpu.async_copy(out_vs[j].at[ssl], out_hs[j].at[dsl], wsem)
                    for j in range(k_ch)
                ]
                cps.append(pltpu.async_copy(og_o.at[ssl], og_h.at[dsl], wsem))
                for cp in cps:
                    cp.wait()
                rem = wc - jnp.int32(blk)

                def _s2(k, _):
                    d8 = pl.ds(k * 8, 8)
                    s8 = pl.ds(blk + k * 8, 8)
                    for j in range(k_ch):
                        out_vs[j][d8] = out_vs[j][s8]
                    og_o[d8] = og_o[s8]
                    return None

                jax.lax.fori_loop(0, (rem + jnp.int32(7)) // jnp.int32(8), _s2, None)
                return w_dst + jnp.int32(blk), rem

            return jax.lax.cond(wc >= jnp.int32(blk), _fl_blk, lambda: (w_dst, wc))

        def _run():
            def _blk_body(i, st):
                w_dst, wc = st
                b = b_lo + i
                sl = pl.ds(b * blk, blk)
                cps = [pltpu.async_copy(vis_h.at[sl], vis_v, rsem)] + [
                    pltpu.async_copy(in_hs[j].at[sl], in_vs[j], rsem) for j in range(k_ch)
                ]
                for cp in cps:
                    cp.wait()

                def _e8(k, wc_):
                    s8 = pl.ds(k * 8, 8)
                    m8 = vis_v[s8] != jnp.int32(0)
                    occ8, last8 = plsc.scan_count(z8, mask=m8)
                    p8 = jnp.where(m8, wc_ + (occ8 - jnp.int32(1)), jnp.int32(0))
                    for j in range(k_ch):
                        plsc.store_scatter(out_vs[j], [p8], in_vs[j][s8], mask=m8)
                    og8 = b * jnp.int32(blk) + k * jnp.int32(8) + ar8
                    plsc.store_scatter(og_o, [p8], og8, mask=m8)
                    if use_sp_blkv0:
                        ends8 = jax.lax.bitcast_convert_type(in_vs[0][s8], jnp.int32)
                        starts8 = jax.lax.bitcast_convert_type(in_vs[1][s8], jnp.int32)
                        b0_8 = (starts8 + jnp.int32(1023)) >> jnp.int32(10)
                        b1_8 = (ends8 - jnp.int32(1)) >> jnp.int32(10)
                        cross = m8 & (b0_8 <= b1_8) & (b0_8 < jnp.int32(nb_sp))
                        g_out8 = w_dst + p8
                        bidx_v[s8] = jnp.where(cross, b0_8, jnp.int32(nb_sp))
                        bval_v[s8] = g_out8
                        has_big = cross & (b1_8 > b0_8)
                        has_big_i = has_big.astype(jnp.int32)
                        tmp_v[...] = z8
                        plsc.store_scatter(tmp_v, [z8], jnp.ones((8,), jnp.int32), mask=has_big)

                        def _fill_big():
                            for u in range(8):
                                bi0 = b0_8[u]
                                bi1 = jnp.minimum(b1_8[u], jnp.int32(nb_sp - 1))
                                gi = g_out8[u]

                                def _loop_b(_bi0=bi0, _bi1=bi1, _gi=gi):
                                    bv8_v[...] = jnp.full((8,), _gi, jnp.int32)

                                    def _wb(bb, _):
                                        bi8_v[...] = jnp.where(
                                            ar8 == jnp.int32(0), bb, jnp.int32(nb_sp)
                                        )
                                        pltpu.async_copy(
                                            bv8_v,
                                            bv0_sp.at[plsc.Indices(bi8_v, ignored_value=nb_sp)],
                                            wsem,
                                        ).wait()
                                        return None

                                    jax.lax.fori_loop(_bi0 + jnp.int32(1), _bi1 + jnp.int32(1), _wb, None)

                                jax.lax.cond(has_big_i[u] != jnp.int32(0), _loop_b, lambda: None)

                        jax.lax.cond(tmp_v[...][0] != jnp.int32(0), _fill_big, lambda: None)

                    tmp_v[...] = z8
                    plsc.store_scatter(tmp_v, [z8], occ8, mask=last8)
                    return wc_ + tmp_v[...][0]

                wc = jax.lax.fori_loop(0, blk // 8, _e8, wc)
                if use_sp_blkv0:
                    pltpu.async_copy(
                        bval_v, bv0_sp.at[plsc.Indices(bidx_v, ignored_value=nb_sp)], wsem
                    ).wait()
                return jax.lax.cond(
                    wc >= jnp.int32(blk), lambda: _flush_aligned(w_dst, wc), lambda: (w_dst, wc)
                )

            w_dst, wc = jax.lax.fori_loop(0, n_my, _blk_body, (out_base, jnp.int32(0)))

            def _do_tail():
                rem_al = w_dst & jnp.int32(7)

                def _al():
                    need = jnp.minimum(jnp.int32(8) - rem_al, wc)
                    _write_unaligned_small(w_dst, need)
                    return w_dst + need, _shift_down(need, wc)

                wd2, wc2 = jax.lax.cond(rem_al != jnp.int32(0), _al, lambda: (w_dst, wc))
                n8 = wc2 // jnp.int32(8)

                def _w8(k, _):
                    s8 = pl.ds(k * 8, 8)
                    d8 = pl.ds(wd2 + k * 8, 8)
                    cps = [
                        pltpu.async_copy(out_vs[j].at[s8], out_hs[j].at[d8], wsem)
                        for j in range(k_ch)
                    ]
                    cps.append(pltpu.async_copy(og_o.at[s8], og_h.at[d8], wsem))
                    for cp in cps:
                        cp.wait()
                    return None

                jax.lax.fori_loop(0, n8, _w8, None)
                rem_end = wc2 - n8 * jnp.int32(8)

                def _wend():
                    _shift_down(n8 * jnp.int32(8), wc2)
                    _write_unaligned_small(wd2 + n8 * jnp.int32(8), rem_end)

                jax.lax.cond(rem_end > jnp.int32(0), _wend, lambda: None)

            jax.lax.cond(wc > jnp.int32(0), _do_tail, lambda: None)

        jax.lax.cond(n_my > jnp.int32(0), _run, lambda: None)
        if use_sp_blkv0:
            plsc.subcore_barrier()

            @plsc.parallel_loop(sid, sp_blks, n_sub)
            def _(sb):
                sl = pl.ds(sb * 1024, 1024)
                pltpu.async_copy(bv0_sp.at[sl], bv0_h.at[cid, sl], wsem).wait()

    res = _kern(vis_i, *f32_tabs, w_off_p, nvis_8)
    comp = tuple(jax.lax.bitcast_convert_type(res[j][:m], orig_dtypes[j]) for j in range(k_ch))
    v_orig_g = res[k_ch][:m]
    if use_sp_blkv0:
        bv0 = jnp.min(res[k_ch + 1], axis=0)[:nb_pad]
    else:
        in_vis = jnp.arange(m, dtype=jnp.int32) < n_vis
        v_ends = jnp.where(in_vis, comp[0], jnp.int32(0x7FFFFFFF))
        b_slots = jnp.arange(nb_pad, dtype=jnp.int32) * jnp.int32(1024)
        bv0 = jnp.minimum(jnp.searchsorted(v_ends, b_slots, side="right"), jnp.int32(m))
    return comp, v_orig_g, n_vis, bv0


def sc_tile_block_bounds_spmem(
    tile_starts: Array,
    tile_ends: Array,
    total_tiles: int,
    nb_pad: int,
) -> tuple[Array, Array]:
    """Compute Stage-4 ``(blk_t0, blk_t1)`` block tile bounds in SPMEM without HBM searchsorted."""
    sp_blks = ceil_div(nb_pad, 1024)
    nb_sp = sp_blks * 1024
    if not has_tpu_sparsecore() or nb_sp > 65536 or total_tiles <= 0:
        b_starts = jnp.arange(nb_pad, dtype=jnp.int32) * jnp.int32(1024)
        blk_t0 = jnp.minimum(
            jnp.searchsorted(tile_ends, b_starts, side="right"), jnp.int32(max(total_tiles - 1, 0))
        )
        blk_t1 = jnp.minimum(
            jnp.searchsorted(tile_ends, b_starts + jnp.int32(1023), side="right"),
            jnp.int32(max(total_tiles - 1, 0)),
        )
        return blk_t0, blk_t1

    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
    n_cores = mesh.num_cores
    n_sub = mesh.num_subcores
    n_workers = n_cores * n_sub
    t_blk = 256
    t_pad_b = align_up(total_tiles, t_blk)
    n_tblks = t_pad_b // t_blk
    ts_p = pad_axis(tile_starts, 0, t_pad_b, 0)
    te_p = pad_axis(tile_ends, 0, t_pad_b, 0)
    sent = total_tiles - 1

    @pl.kernel(
        out_type=(
            jax.ShapeDtypeStruct((n_cores, nb_sp), jnp.int32),
            jax.ShapeDtypeStruct((n_cores, nb_sp), jnp.int32),
        ),
        mesh=mesh,
        scratch_types=dict(
            bt0_sp=pltpu.VMEM_SHARED((nb_sp,), jnp.int32),
            bt1_sp=pltpu.VMEM_SHARED((nb_sp,), jnp.int32),
            inf_v=pltpu.VMEM((1024,), jnp.int32),
            ts_v=pltpu.VMEM((t_blk,), jnp.int32),
            te_v=pltpu.VMEM((t_blk,), jnp.int32),
            i0_v=pltpu.VMEM((t_blk,), jnp.int32),
            i1_v=pltpu.VMEM((t_blk,), jnp.int32),
            v_v=pltpu.VMEM((t_blk,), jnp.int32),
            bi8=pltpu.VMEM((8,), jnp.int32),
            bv8=pltpu.VMEM((8,), jnp.int32),
            tmp_v=pltpu.VMEM((8,), jnp.int32),
            sem=pltpu.SemaphoreType.DMA,
        ),
        name="splatax_sc_tile_blk_bounds",
    )
    def _kern(ts_h, te_h, o0_h, o1_h, bt0_sp, bt1_sp, inf_v, ts_v, te_v, i0_v, i1_v, v_v, bi8, bv8, tmp_v, sem):
        cid = jax.lax.axis_index("core")
        sid = jax.lax.axis_index("subcore")
        wid = cid * n_sub + sid
        inf_v[...] = jnp.full((1024,), sent, jnp.int32)

        @plsc.parallel_loop(sid, sp_blks, n_sub)
        def _(sb):
            sl = pl.ds(sb * 1024, 1024)
            c0 = pltpu.async_copy(inf_v, bt0_sp.at[sl], sem)
            c1 = pltpu.async_copy(inf_v, bt1_sp.at[sl], sem)
            c0.wait()
            c1.wait()

        plsc.subcore_barrier()
        z8 = jnp.zeros((8,), jnp.int32)
        ar8 = jnp.arange(8, dtype=jnp.int32)

        @plsc.parallel_loop(wid, n_tblks, n_workers)
        def _(tb):
            t0_b = tb * jnp.int32(t_blk)
            sl = pl.ds(t0_b, t_blk)
            c0 = pltpu.async_copy(ts_h.at[sl], ts_v, sem)
            c1 = pltpu.async_copy(te_h.at[sl], te_v, sem)
            c0.wait()
            c1.wait()

            def _e8(k, _):
                s8 = pl.ds(k * 8, 8)
                t_id8 = t0_b + k * jnp.int32(8) + ar8
                st8 = ts_v[s8]
                en8 = te_v[s8]
                act8 = (t_id8 < jnp.int32(total_tiles)) & (en8 > st8)
                # blk_t0: unique tile with st <= b*1024 < en
                a0 = (st8 + jnp.int32(1023)) >> jnp.int32(10)
                a1 = (en8 - jnp.int32(1)) >> jnp.int32(10)
                cr0 = act8 & (a0 <= a1) & (a0 < jnp.int32(nb_sp))
                i0_v[s8] = jnp.where(cr0, a0, jnp.int32(nb_sp))
                # blk_t1: unique tile with st <= b*1024 + 1023 < en
                b0 = st8 >> jnp.int32(10)
                b1 = jnp.where(en8 >= jnp.int32(1024), (en8 - jnp.int32(1024)) >> jnp.int32(10), jnp.int32(-1))
                cr1 = act8 & (b0 <= b1) & (b0 < jnp.int32(nb_sp))
                i1_v[s8] = jnp.where(cr1, b0, jnp.int32(nb_sp))
                v_v[s8] = t_id8

                big0 = cr0 & (a1 > a0)
                big1 = cr1 & (b1 > b0)
                any_big = big0 | big1
                tmp_v[...] = z8
                plsc.store_scatter(tmp_v, [z8], jnp.ones((8,), jnp.int32), mask=any_big)

                def _fill_big():
                    big0_i = big0.astype(jnp.int32)
                    big1_i = big1.astype(jnp.int32)
                    for u in range(8):
                        ti = t_id8[u]
                        a0_u = a0[u]
                        a1_u = jnp.minimum(a1[u], jnp.int32(nb_sp - 1))
                        b0_u = b0[u]
                        b1_u = jnp.minimum(b1[u], jnp.int32(nb_sp - 1))

                        def _do0(_a0=a0_u, _a1=a1_u, _ti=ti):
                            bv8[...] = jnp.full((8,), _ti, jnp.int32)

                            def _w(bb, _):
                                bi8[...] = jnp.where(ar8 == jnp.int32(0), bb, jnp.int32(nb_sp))
                                pltpu.async_copy(
                                    bv8, bt0_sp.at[plsc.Indices(bi8, ignored_value=nb_sp)], sem
                                ).wait()
                                return None

                            jax.lax.fori_loop(_a0 + jnp.int32(1), _a1 + jnp.int32(1), _w, None)

                        def _do1(_b0=b0_u, _b1=b1_u, _ti=ti):
                            bv8[...] = jnp.full((8,), _ti, jnp.int32)

                            def _w(bb, _):
                                bi8[...] = jnp.where(ar8 == jnp.int32(0), bb, jnp.int32(nb_sp))
                                pltpu.async_copy(
                                    bv8, bt1_sp.at[plsc.Indices(bi8, ignored_value=nb_sp)], sem
                                ).wait()
                                return None

                            jax.lax.fori_loop(_b0 + jnp.int32(1), _b1 + jnp.int32(1), _w, None)

                        jax.lax.cond(big0_i[u] != jnp.int32(0), _do0, lambda: None)
                        jax.lax.cond(big1_i[u] != jnp.int32(0), _do1, lambda: None)

                jax.lax.cond(tmp_v[...][0] != jnp.int32(0), _fill_big, lambda: None)
                return None

            jax.lax.fori_loop(0, t_blk // 8, _e8, None)
            w0 = pltpu.async_copy(v_v, bt0_sp.at[plsc.Indices(i0_v, ignored_value=nb_sp)], sem)
            w1 = pltpu.async_copy(v_v, bt1_sp.at[plsc.Indices(i1_v, ignored_value=nb_sp)], sem)
            w0.wait()
            w1.wait()

        plsc.subcore_barrier()

        @plsc.parallel_loop(sid, sp_blks, n_sub)
        def _(sb):
            sl = pl.ds(sb * 1024, 1024)
            w0 = pltpu.async_copy(bt0_sp.at[sl], o0_h.at[cid, sl], sem)
            w1 = pltpu.async_copy(bt1_sp.at[sl], o1_h.at[cid, sl], sem)
            w0.wait()
            w1.wait()

    o0, o1 = _kern(ts_p, te_p)
    return jnp.min(o0, axis=0)[:nb_pad], jnp.min(o1, axis=0)[:nb_pad]


def sc_gather_soa_chunks(
    channels: Sequence[Array],
    packed_fids: Array,
    active_chunks: Array,
    ignored_value: int,
    *,
    out_rows: int,
    dst_rows: Sequence[int],
    valid_row: int | None = None,
) -> Array:
    """Gather 1D ``[M]`` channels directly into TensorCore-native ``[max_chunks, out_rows, 128]``.

    Runs double-buffered across all TPU SparseCore Vector Subcores in parallel with zero
    intermediate transpose and zero work on inactive tail chunks past ``active_chunks``.
    """
    max_chunks = int(packed_fids.shape[0])
    n_ch = len(channels)
    act_8 = jnp.broadcast_to(active_chunks.reshape(1).astype(jnp.int32), (8,))
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
    n_workers = mesh.num_cores * mesh.num_subcores
    f32_chs = tuple(jnp.asarray(c, dtype=jnp.float32).reshape(-1) for c in channels)

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((max_chunks, out_rows, TPU_LANES), jnp.float32),
        mesh=mesh,
        scratch_types=dict(
            f0=pltpu.VMEM((TPU_LANES,), jnp.int32),
            f1=pltpu.VMEM((TPU_LANES,), jnp.int32),
            o0=pltpu.VMEM((out_rows, TPU_LANES), jnp.float32),
            o1=pltpu.VMEM((out_rows, TPU_LANES), jnp.float32),
            act_v=pltpu.VMEM((8,), jnp.int32),
            rsem0=pltpu.SemaphoreType.DMA,
            rsem1=pltpu.SemaphoreType.DMA,
            wsem0=pltpu.SemaphoreType.DMA,
            wsem1=pltpu.SemaphoreType.DMA,
        ),
        name=f"splatax_sc_pack_soa_{out_rows}x128",
    )
    def _kern(*args, f0, f1, o0, o1, act_v, rsem0, rsem1, wsem0, wsem1):
        ch_hbms = args[:n_ch]
        fids_hbm = args[n_ch]
        act_hbm = args[n_ch + 1]
        out_hbm = args[n_ch + 2]
        wid = jax.lax.axis_index("core") * mesh.num_subcores + jax.lax.axis_index("subcore")
        pltpu.async_copy(act_hbm, act_v, rsem0).wait()
        n_act = act_v[...][0]
        c_lo = (wid * n_act) // jnp.int32(n_workers)
        c_hi = ((wid + jnp.int32(1)) * n_act) // jnp.int32(n_workers)
        n_my = c_hi - c_lo
        z_out = jnp.zeros((out_rows, TPU_LANES), jnp.float32)

        def _run():
            pltpu.make_async_copy(fids_hbm.at[c_lo], f0, rsem0).start()

            def _loop(i, _):
                c = c_lo + i
                slot = i & jnp.int32(1)
                has_n = (i + jnp.int32(1)) < n_my

                def _step(fb, ob, fb_n, rsem, rsem_n, wsem):
                    pltpu.make_async_copy(fids_hbm.at[c], fb, rsem).wait()
                    jax.lax.cond(
                        has_n,
                        lambda: pltpu.make_async_copy(
                            fids_hbm.at[c + jnp.int32(1)], fb_n, rsem_n
                        ).start(),
                        lambda: None,
                    )
                    jax.lax.cond(
                        i >= jnp.int32(2),
                        lambda: pltpu.make_async_copy(
                            ob, out_hbm.at[c - jnp.int32(2)], wsem
                        ).wait(),
                        lambda: None,
                    )
                    ob[...] = z_out
                    idx = plsc.Indices(fb, ignored_value=ignored_value)
                    copies = [
                        pltpu.async_copy(ch_hbms[j].at[idx], ob.at[dst_rows[j]], rsem)
                        for j in range(n_ch)
                    ]
                    for cp in copies:
                        cp.wait()
                    if valid_row is not None:
                        ob[valid_row] = (fb[...] < jnp.int32(ignored_value)).astype(jnp.float32)
                    pltpu.make_async_copy(ob, out_hbm.at[c], wsem).start()

                jax.lax.cond(
                    slot == jnp.int32(0),
                    lambda: _step(f0, o0, f1, rsem0, rsem1, wsem0),
                    lambda: _step(f1, o1, f0, rsem1, rsem0, wsem1),
                )
                return None

            jax.lax.fori_loop(0, n_my, _loop, None)
            last_slot = (n_my - jnp.int32(1)) & jnp.int32(1)
            jax.lax.cond(
                last_slot == jnp.int32(0),
                lambda: pltpu.make_async_copy(o0, out_hbm.at[c_hi - jnp.int32(1)], wsem0).wait(),
                lambda: pltpu.make_async_copy(o1, out_hbm.at[c_hi - jnp.int32(1)], wsem1).wait(),
            )
            jax.lax.cond(
                n_my >= jnp.int32(2),
                lambda: jax.lax.cond(
                    last_slot == jnp.int32(0),
                    lambda: pltpu.make_async_copy(
                        o1, out_hbm.at[c_hi - jnp.int32(2)], wsem1
                    ).wait(),
                    lambda: pltpu.make_async_copy(
                        o0, out_hbm.at[c_hi - jnp.int32(2)], wsem0
                    ).wait(),
                ),
                lambda: None,
            )

        jax.lax.cond(n_my > jnp.int32(0), _run, lambda: None)

    return _kern(*f32_chs, packed_fids.astype(jnp.int32), act_8)


def sc_gather_channels_spmem_db(
    channels: Sequence[Array],
    packed_fids: Array,
    active_chunks: Array,
    n_in: int,
    *,
    emit_valid: bool = True,
    blk_chunks: int = 8,
) -> tuple[list[Array], Array | None]:
    """Double-buffered on-chip ``VMEM_SHARED`` gather for ``K`` 1D ``[n_in]`` channels.

    Loads 1-3 channels at a time into SparseCore's 4 MiB on-chip ``VMEM_SHARED`` SRAM and gathers
    ``[max_chunks, 128]`` per channel with ``blk_chunks=8`` (1024 slots/DMA) double-buffering,
    converting random HBM 4-byte gathers into on-chip SRAM gathers (~1.65x faster on TPU v6e).
    Optionally emits the float32 slot-validity mask ``(packed_fids < n_in)`` inline during the
    first channel batch.
    """
    k_tot = len(channels)
    max_chunks = int(packed_fids.shape[0])
    if k_tot == 0:
        sval = (
            (packed_fids < jnp.int32(n_in)).astype(jnp.float32) if emit_valid else None
        )
        return [], sval
    if n_in == 0 or max_chunks == 0:
        zeros = [jnp.zeros((max_chunks, TPU_LANES), dtype=jnp.float32) for _ in range(k_tot)]
        sval = jnp.zeros((max_chunks, TPU_LANES), dtype=jnp.float32) if emit_valid else None
        return zeros, sval

    n_pad = align_up(max(n_in, 1024), 1024)
    # 3.0 MiB SPMEM cap leaves >= 1.0 MiB for 16x subcore double-buffered VMEM + compiler temps.
    sp_budget = 786_432
    max_k = min(3, max(1, sp_budget // n_pad))

    blk_g = blk_chunks * TPU_LANES
    mc_pad = align_up(max_chunks, blk_chunks)
    pf_pad = pad_axis(packed_fids, 0, mc_pad, n_in) if mc_pad > max_chunks else packed_fids
    n_grp = mc_pad // blk_chunks
    f_grp = pf_pad.astype(jnp.int32).reshape(n_grp, blk_g)
    act_g = jnp.broadcast_to(
        (
            (active_chunks.reshape(()).astype(jnp.int32) + jnp.int32(blk_chunks - 1))
            // jnp.int32(blk_chunks)
        ).reshape(1),
        (8,),
    )
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
    n_sub = mesh.num_subcores
    n_workers = mesh.num_cores * n_sub
    n_blks = n_pad // 1024

    f32_pads = [
        pad_axis(jnp.asarray(c, dtype=jnp.float32).reshape(-1), 0, n_pad, 0.0) for c in channels
    ]

    results: list[Array] = []
    sval_out: Array | None = None

    for start in range(0, k_tot, max_k):
        grp_chs = tuple(f32_pads[start : start + max_k])
        k_ch = len(grp_chs)
        do_sv = emit_valid and (start == 0)
        n_out = k_ch + (1 if do_sv else 0)

        scratch: dict[str, Any] = dict(
            tbl_s=tuple(pltpu.VMEM_SHARED((n_pad,), jnp.float32) for _ in range(k_ch)),
            f0=pltpu.VMEM((blk_g,), jnp.int32),
            f1=pltpu.VMEM((blk_g,), jnp.int32),
            o0=tuple(pltpu.VMEM((blk_g,), jnp.float32) for _ in range(k_ch)),
            o1=tuple(pltpu.VMEM((blk_g,), jnp.float32) for _ in range(k_ch)),
            act_v=pltpu.VMEM((8,), jnp.int32),
            rsem0=pltpu.SemaphoreType.DMA,
            rsem1=pltpu.SemaphoreType.DMA,
            wsem0=pltpu.SemaphoreType.DMA,
            wsem1=pltpu.SemaphoreType.DMA,
        )
        if do_sv:
            scratch["sv0"] = pltpu.VMEM((blk_g,), jnp.float32)
            scratch["sv1"] = pltpu.VMEM((blk_g,), jnp.float32)

        @pl.kernel(
            out_type=tuple(
                jax.ShapeDtypeStruct((n_grp, blk_g), jnp.float32) for _ in range(n_out)
            ),
            mesh=mesh,
            scratch_types=scratch,
            name=f"splatax_sc_gather_spmem_db_{k_ch}ch{'_sv' if do_sv else ''}",
        )
        def _kern(*args, _kch=k_ch, _do_sv=do_sv, **sc):
            ch_hs = args[:_kch]
            f_h = args[_kch]
            act_h = args[_kch + 1]
            o_hs = args[_kch + 2 : _kch + 2 + _kch]
            sv_h = args[_kch + 2 + _kch] if _do_sv else None

            tbl_s = sc["tbl_s"]
            f0, f1 = sc["f0"], sc["f1"]
            o0, o1 = sc["o0"], sc["o1"]
            sv0 = sc["sv0"] if _do_sv else None
            sv1 = sc["sv1"] if _do_sv else None
            act_v = sc["act_v"]
            rsem0, rsem1 = sc["rsem0"], sc["rsem1"]
            wsem0, wsem1 = sc["wsem0"], sc["wsem1"]

            cid = jax.lax.axis_index("core")
            sid = jax.lax.axis_index("subcore")
            wid = cid * n_sub + sid

            # Cooperatively load [n_pad] channel tables into on-chip VMEM_SHARED SRAM.
            @plsc.parallel_loop(sid, n_blks, n_sub)
            def _(b):
                sl = pl.ds(b * 1024, 1024)
                cps = [pltpu.async_copy(ch_hs[j].at[sl], tbl_s[j].at[sl], rsem0) for j in range(_kch)]
                for cp in cps:
                    cp.wait()

            plsc.subcore_barrier()
            pltpu.async_copy(act_h, act_v, rsem0).wait()
            n_act_g = act_v[...][0]
            g_lo = (wid * n_act_g) // jnp.int32(n_workers)
            g_hi = ((wid + jnp.int32(1)) * n_act_g) // jnp.int32(n_workers)
            n_my = g_hi - g_lo
            z_blk = jnp.zeros((blk_g,), jnp.float32)

            def _sw(g, ob, svb, ws):
                for j in range(_kch):
                    pltpu.make_async_copy(ob[j], o_hs[j].at[g], ws).start()
                if _do_sv:
                    pltpu.make_async_copy(svb, sv_h.at[g], ws).start()

            def _ww(g, ob, svb, ws):
                for j in range(_kch):
                    pltpu.make_async_copy(ob[j], o_hs[j].at[g], ws).wait()
                if _do_sv:
                    pltpu.make_async_copy(svb, sv_h.at[g], ws).wait()

            def _run():
                pltpu.make_async_copy(f_h.at[g_lo], f0, rsem0).start()

                def _loop(i, _):
                    g = g_lo + i
                    slot = i & jnp.int32(1)
                    has_n = (i + jnp.int32(1)) < n_my

                    def _step(fb, ob, svb, fb_n, rs, rs_n, ws):
                        pltpu.make_async_copy(f_h.at[g], fb, rs).wait()
                        jax.lax.cond(
                            has_n,
                            lambda: pltpu.make_async_copy(f_h.at[g + jnp.int32(1)], fb_n, rs_n).start(),
                            lambda: None,
                        )
                        jax.lax.cond(
                            i >= jnp.int32(2),
                            lambda: _ww(g - jnp.int32(2), ob, svb, ws),
                            lambda: None,
                        )
                        for j in range(_kch):
                            ob[j][...] = z_blk
                        idx = plsc.Indices(fb, ignored_value=n_in)
                        cps = [
                            pltpu.async_copy(tbl_s[j].at[idx], ob[j], rs) for j in range(_kch)
                        ]
                        for cp in cps:
                            cp.wait()
                        if _do_sv:
                            svb[...] = (fb[...] < jnp.int32(n_in)).astype(jnp.float32)
                        _sw(g, ob, svb, ws)

                    jax.lax.cond(
                        slot == jnp.int32(0),
                        lambda: _step(f0, o0, sv0, f1, rsem0, rsem1, wsem0),
                        lambda: _step(f1, o1, sv1, f0, rsem1, rsem0, wsem1),
                    )
                    return None

                jax.lax.fori_loop(0, n_my, _loop, None)
                last_slot = (n_my - jnp.int32(1)) & jnp.int32(1)
                jax.lax.cond(
                    last_slot == jnp.int32(0),
                    lambda: _ww(g_hi - jnp.int32(1), o0, sv0, wsem0),
                    lambda: _ww(g_hi - jnp.int32(1), o1, sv1, wsem1),
                )
                jax.lax.cond(
                    n_my >= jnp.int32(2),
                    lambda: jax.lax.cond(
                        last_slot == jnp.int32(0),
                        lambda: _ww(g_hi - jnp.int32(2), o1, sv1, wsem1),
                        lambda: _ww(g_hi - jnp.int32(2), o0, sv0, wsem0),
                    ),
                    lambda: None,
                )

            jax.lax.cond(n_my > jnp.int32(0), _run, lambda: None)

        res = _kern(*grp_chs, f_grp, act_g)
        if n_out == 1 and not isinstance(res, tuple):
            res = (res,)
        for j in range(k_ch):
            results.append(res[j].reshape(mc_pad, TPU_LANES)[:max_chunks])
        if do_sv:
            sval_out = res[k_ch].reshape(mc_pad, TPU_LANES)[:max_chunks]

    return results, sval_out


def sc_scatter_add_1d_chunks(
    vals_2d: Array,
    packed_fids: Array,
    active_chunks: Array,
    n_out: int,
    *,
    blk_chunks: int = 8,
) -> Array:
    """Scatter-add ``vals_2d [max_chunks, 128]`` into ``[n_out]`` via SparseCore ``VMEM_SHARED``.

    Uses hardware atomic ``add=True`` indirect DMA into 4 MiB ``spmem`` with ``blk_chunks=8``
    (1024 slots/DMA) and skips all inactive tail chunks past ``active_chunks``. Automatically
    tiles across ``n_out`` in 2 MiB passes when ``n_out > 917,504`` so arbitrarily large scenes
    never exceed SparseCore ``spmem``.
    """
    max_chunks = int(packed_fids.shape[0])
    if n_out == 0 or max_chunks == 0:
        return jnp.zeros((n_out,), dtype=jnp.float32)

    blk_g = blk_chunks * TPU_LANES
    mc_pad = align_up(max_chunks, blk_chunks)
    if mc_pad > max_chunks:
        vals_2d = pad_axis(vals_2d, 0, mc_pad, 0.0)
        packed_fids = pad_axis(packed_fids, 0, mc_pad, n_out)
    n_grp = mc_pad // blk_chunks
    v_grp = vals_2d.astype(jnp.float32).reshape(n_grp, blk_g)
    f_grp = packed_fids.astype(jnp.int32).reshape(n_grp, blk_g)
    act_g = jnp.broadcast_to(
        ((active_chunks.reshape(()).astype(jnp.int32) + jnp.int32(blk_chunks - 1)) // jnp.int32(blk_chunks)).reshape(1),
        (8,),
    )
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
    n_cores = mesh.num_cores
    n_workers = n_cores * mesh.num_subcores
    n_pad = align_up(max(n_out, 1024), 1024)

    if n_pad <= _SC_SPMEM_MAX_WORDS:
        n_blks = n_pad // 1024

        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((n_cores, n_pad), jnp.float32),
            mesh=mesh,
            scratch_types=dict(
                acc_s=pltpu.VMEM_SHARED((n_pad,), jnp.float32),
                fids_v=pltpu.VMEM((blk_g,), jnp.int32),
                val_v=pltpu.VMEM((blk_g,), jnp.float32),
                act_v=pltpu.VMEM((8,), jnp.int32),
                z_v=pltpu.VMEM((1024,), jnp.float32),
                sem=pltpu.SemaphoreType.DMA,
            ),
            name="splatax_sc_scatter_add_1d",
        )
        def _kern(vals_hbm, fids_hbm, act_hbm, out_hbm, acc_s, fids_v, val_v, act_v, z_v, sem):
            cid = jax.lax.axis_index("core")
            sid = jax.lax.axis_index("subcore")
            wid = cid * mesh.num_subcores + sid
            z_v[...] = jnp.zeros((1024,), jnp.float32)

            @plsc.parallel_loop(sid, n_blks, mesh.num_subcores)
            def _(b):
                pltpu.async_copy(z_v, acc_s.at[pl.ds(b * 1024, 1024)], sem).wait()

            plsc.subcore_barrier()
            pltpu.async_copy(act_hbm, act_v, sem).wait()
            n_act_g = act_v[...][0]

            @plsc.parallel_loop(wid, n_act_g, n_workers)
            def _(g):
                pltpu.async_copy(fids_hbm.at[g], fids_v, sem).wait()
                pltpu.async_copy(vals_hbm.at[g], val_v, sem).wait()
                pltpu.async_copy(
                    val_v, acc_s.at[plsc.Indices(fids_v, ignored_value=n_out)], sem, add=True
                ).wait()

            plsc.subcore_barrier()

            @plsc.parallel_loop(sid, n_blks, mesh.num_subcores)
            def _(b):
                sl = pl.ds(b * 1024, 1024)
                pltpu.async_copy(acc_s.at[sl], out_hbm.at[cid, sl], sem).wait()

        res = _kern(v_grp, f_grp, act_g)
        return jnp.sum(res, axis=0)[:n_out]

    # Tiled N-pass fallback for huge scenes (N > 917,504 Gaussians).
    b_n = _SC_SPMEM_TILE_N
    n_tiles = ceil_div(n_out, b_n)
    n_pad_t = n_tiles * b_n
    n_blks_t = b_n // 1024

    @pl.kernel(
        out_type=jax.ShapeDtypeStruct((n_cores, n_pad_t), jnp.float32),
        mesh=mesh,
        scratch_types=dict(
            acc_s=pltpu.VMEM_SHARED((b_n,), jnp.float32),
            fids_v=pltpu.VMEM((blk_g,), jnp.int32),
            loc_v=pltpu.VMEM((blk_g,), jnp.int32),
            val_v=pltpu.VMEM((blk_g,), jnp.float32),
            act_v=pltpu.VMEM((8,), jnp.int32),
            z_v=pltpu.VMEM((1024,), jnp.float32),
            sem=pltpu.SemaphoreType.DMA,
        ),
        name="splatax_sc_scatter_add_1d_tiled",
    )
    def _kern_tiled(
        vals_hbm, fids_hbm, act_hbm, out_hbm, acc_s, fids_v, loc_v, val_v, act_v, z_v, sem
    ):
        cid = jax.lax.axis_index("core")
        sid = jax.lax.axis_index("subcore")
        wid = cid * mesh.num_subcores + sid
        pltpu.async_copy(act_hbm, act_v, sem).wait()
        n_act_g = act_v[...][0]
        z_v[...] = jnp.zeros((1024,), jnp.float32)

        for t in range(n_tiles):
            lo = t * b_n
            hi = lo + b_n

            @plsc.parallel_loop(sid, n_blks_t, mesh.num_subcores)
            def _(b):
                pltpu.async_copy(z_v, acc_s.at[pl.ds(b * 1024, 1024)], sem).wait()

            plsc.subcore_barrier()

            @plsc.parallel_loop(wid, n_act_g, n_workers)
            def _(g):
                pltpu.async_copy(fids_hbm.at[g], fids_v, sem).wait()
                pltpu.async_copy(vals_hbm.at[g], val_v, sem).wait()
                fv = fids_v[...]
                loc_v[...] = jnp.where((fv >= lo) & (fv < hi), fv - lo, jnp.int32(b_n))
                pltpu.async_copy(
                    val_v, acc_s.at[plsc.Indices(loc_v, ignored_value=b_n)], sem, add=True
                ).wait()

            plsc.subcore_barrier()

            @plsc.parallel_loop(sid, n_blks_t, mesh.num_subcores)
            def _(b):
                sl = pl.ds(b * 1024, 1024)
                osl = pl.ds(lo + b * 1024, 1024)
                pltpu.async_copy(acc_s.at[sl], out_hbm.at[cid, osl], sem).wait()

            plsc.subcore_barrier()

    res = _kern_tiled(v_grp, f_grp, act_g)
    return jnp.sum(res, axis=0)[:n_out]


def sc_scatter_add_multi_1d_chunks(
    vals_list: Sequence[Array],
    packed_fids: Array,
    active_chunks: Array,
    n_out: int,
    *,
    blk_chunks: int = 8,
) -> list[Array]:
    """Double-buffered multi-channel SparseCore ``VMEM_SHARED`` scatter-add for ``K`` channels.

    Packs as many channels as fit inside SparseCore's 4 MiB ``spmem`` budget (up to 3 channels per
    kernel launch), reading ``packed_fids`` once per group and overlapping HBM reads with
    ``VMEM_SHARED`` atomic ``add=True`` scatters. Falls back to tiled ``sc_scatter_add_1d_chunks``
    for huge scenes exceeding single-pass ``spmem`` capacity.
    """
    k_tot = len(vals_list)
    if k_tot == 0:
        return []
    max_chunks = int(packed_fids.shape[0])
    if n_out == 0 or max_chunks == 0:
        return [jnp.zeros((n_out,), dtype=jnp.float32) for _ in range(k_tot)]

    n_pad = align_up(max(n_out, 1024), 1024)
    # Leave >= 192 KiB for 16x subcore double-buffered local VMEM + compiler temps.
    sp_budget = 802_816
    if n_pad > sp_budget:
        return [
            sc_scatter_add_1d_chunks(v, packed_fids, active_chunks, n_out, blk_chunks=blk_chunks)
            for v in vals_list
        ]

    max_k = min(3, max(1, sp_budget // n_pad))
    blk_g = blk_chunks * TPU_LANES
    mc_pad = align_up(max_chunks, blk_chunks)
    if mc_pad > max_chunks:
        pf_pad = pad_axis(packed_fids, 0, mc_pad, n_out)
        v_pads = [pad_axis(v, 0, mc_pad, 0.0) for v in vals_list]
    else:
        pf_pad = packed_fids
        v_pads = list(vals_list)
    n_grp = mc_pad // blk_chunks
    f_grp = pf_pad.astype(jnp.int32).reshape(n_grp, blk_g)
    act_g = jnp.broadcast_to(
        (
            (active_chunks.reshape(()).astype(jnp.int32) + jnp.int32(blk_chunks - 1))
            // jnp.int32(blk_chunks)
        ).reshape(1),
        (8,),
    )
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
    n_cores = mesh.num_cores
    n_workers = n_cores * mesh.num_subcores
    n_blks = n_pad // 1024

    results: list[Array] = []
    for start in range(0, k_tot, max_k):
        grp_vs = tuple(
            v.astype(jnp.float32).reshape(n_grp, blk_g) for v in v_pads[start : start + max_k]
        )
        k_ch = len(grp_vs)

        @pl.kernel(
            out_type=tuple(
                jax.ShapeDtypeStruct((n_cores, n_pad), jnp.float32) for _ in range(k_ch)
            ),
            mesh=mesh,
            scratch_types=dict(
                acc_s=tuple(pltpu.VMEM_SHARED((n_pad,), jnp.float32) for _ in range(k_ch)),
                f0=pltpu.VMEM((blk_g,), jnp.int32),
                f1=pltpu.VMEM((blk_g,), jnp.int32),
                v0=tuple(pltpu.VMEM((blk_g,), jnp.float32) for _ in range(k_ch)),
                v1=tuple(pltpu.VMEM((blk_g,), jnp.float32) for _ in range(k_ch)),
                act_v=pltpu.VMEM((8,), jnp.int32),
                z_v=pltpu.VMEM((1024,), jnp.float32),
                rsem0=pltpu.SemaphoreType.DMA,
                rsem1=pltpu.SemaphoreType.DMA,
                wsem0=pltpu.SemaphoreType.DMA,
                wsem1=pltpu.SemaphoreType.DMA,
            ),
            name=f"splatax_sc_scatter_add_db_{k_ch}ch",
        )
        def _kern(
            *args,
            acc_s,
            f0,
            f1,
            v0,
            v1,
            act_v,
            z_v,
            rsem0,
            rsem1,
            wsem0,
            wsem1,
            _kch=k_ch,
        ):
            v_hs = args[:_kch]
            f_h = args[_kch]
            act_h = args[_kch + 1]
            o_hs = args[_kch + 2 :]
            cid = jax.lax.axis_index("core")
            sid = jax.lax.axis_index("subcore")
            wid = cid * mesh.num_subcores + sid
            z_v[...] = jnp.zeros((1024,), jnp.float32)

            @plsc.parallel_loop(sid, n_blks, mesh.num_subcores)
            def _(b):
                sl = pl.ds(b * 1024, 1024)
                cps = [pltpu.async_copy(z_v, acc_s[j].at[sl], wsem0) for j in range(_kch)]
                for cp in cps:
                    cp.wait()

            plsc.subcore_barrier()
            pltpu.async_copy(act_h, act_v, rsem0).wait()
            n_act_g = act_v[...][0]
            g_lo = (wid * n_act_g) // jnp.int32(n_workers)
            g_hi = ((wid + jnp.int32(1)) * n_act_g) // jnp.int32(n_workers)
            n_my = g_hi - g_lo

            def _sr(g, fb, vb, rsem):
                pltpu.make_async_copy(f_h.at[g], fb, rsem).start()
                for j in range(_kch):
                    pltpu.make_async_copy(v_hs[j].at[g], vb[j], rsem).start()

            def _wr(g, fb, vb, rsem):
                pltpu.make_async_copy(f_h.at[g], fb, rsem).wait()
                for j in range(_kch):
                    pltpu.make_async_copy(v_hs[j].at[g], vb[j], rsem).wait()

            def _sw(fb, vb, wsem):
                idx = plsc.Indices(fb, ignored_value=n_out)
                for j in range(_kch):
                    pltpu.make_async_copy(vb[j], acc_s[j].at[idx], wsem).start(add=True)

            def _ww(fb, vb, wsem):
                idx = plsc.Indices(fb, ignored_value=n_out)
                for j in range(_kch):
                    pltpu.make_async_copy(vb[j], acc_s[j].at[idx], wsem).wait()

            def _run():
                _sr(g_lo, f0, v0, rsem0)

                def _loop(i, _):
                    g = g_lo + i
                    slot = i & jnp.int32(1)
                    has_n = (i + jnp.int32(1)) < n_my

                    def _s0():
                        _wr(g, f0, v0, rsem0)
                        _sw(f0, v0, wsem0)
                        jax.lax.cond(i >= jnp.int32(1), lambda: _ww(f1, v1, wsem1), lambda: None)
                        jax.lax.cond(
                            has_n, lambda: _sr(g + jnp.int32(1), f1, v1, rsem1), lambda: None
                        )

                    def _s1():
                        _wr(g, f1, v1, rsem1)
                        _sw(f1, v1, wsem1)
                        _ww(f0, v0, wsem0)
                        jax.lax.cond(
                            has_n, lambda: _sr(g + jnp.int32(1), f0, v0, rsem0), lambda: None
                        )

                    jax.lax.cond(slot == jnp.int32(0), _s0, _s1)
                    return None

                jax.lax.fori_loop(0, n_my, _loop, None)
                last_slot = (n_my - jnp.int32(1)) & jnp.int32(1)
                jax.lax.cond(
                    last_slot == jnp.int32(0),
                    lambda: _ww(f0, v0, wsem0),
                    lambda: _ww(f1, v1, wsem1),
                )

            jax.lax.cond(n_my > jnp.int32(0), _run, lambda: None)
            plsc.subcore_barrier()

            @plsc.parallel_loop(sid, n_blks, mesh.num_subcores)
            def _(b):
                sl = pl.ds(b * 1024, 1024)
                cps = [pltpu.async_copy(acc_s[j].at[sl], o_hs[j].at[cid, sl], wsem0) for j in range(_kch)]
                for cp in cps:
                    cp.wait()

        res = _kern(*grp_vs, f_grp, act_g)
        if k_ch == 1 and not isinstance(res, tuple):
            res = (res,)
        for r in res:
            results.append(jnp.sum(r, axis=0)[:n_out])

    return results


def _bitonic_step_axis0(
    k: Array, v: Array, j: int, asc_mask: Array | bool, *, single_key: bool = False
) -> tuple[Array, Array]:
    """Single pure-vertical compare-swap stage along axis 0 on a ``[B, 128]`` VREG block."""
    b_rows = int(k.shape[0])
    if j >= TPU_SUBLANES and (b_rows % (2 * j)) == 0:
        # Sublane-aligned half-work slice compare-swap: zero pltpu.roll and half the comparisons.
        n_pairs = b_rows // (2 * j)
        k_parts: list[Array] = []
        v_parts: list[Array] = []
        is_scalar_asc = isinstance(asc_mask, bool) or getattr(asc_mask, "ndim", 0) == 0
        asc_b = jnp.asarray(asc_mask, dtype=jnp.bool_) if is_scalar_asc else asc_mask
        for p in range(n_pairs):
            lo0 = p * 2 * j
            hi0 = lo0 + j
            k_lo = k[lo0:hi0, :]
            k_hi = k[hi0 : hi0 + j, :]
            v_lo = v[lo0:hi0, :]
            v_hi = v[hi0 : hi0 + j, :]
            if single_key:
                if isinstance(asc_mask, bool):
                    sw = (k_lo > k_hi) if asc_mask else (k_lo < k_hi)
                else:
                    a_p = asc_b if is_scalar_asc else asc_b[lo0:hi0, :]
                    gt = k_lo > k_hi
                    lt = k_lo < k_hi
                    sw = (a_p & gt) | ((~a_p) & lt)
            else:
                gt = (k_lo > k_hi) | ((k_lo == k_hi) & (v_lo > v_hi))
                lt = (k_lo < k_hi) | ((k_lo == k_hi) & (v_lo < v_hi))
                if isinstance(asc_mask, bool):
                    sw = gt if asc_mask else lt
                else:
                    a_p = asc_b if is_scalar_asc else asc_b[lo0:hi0, :]
                    sw = (a_p & gt) | ((~a_p) & lt)
            k_parts.append(jnp.where(sw, k_hi, k_lo))
            k_parts.append(jnp.where(sw, k_lo, k_hi))
            v_parts.append(jnp.where(sw, v_hi, v_lo))
            v_parts.append(jnp.where(sw, v_lo, v_hi))
        return jnp.concatenate(k_parts, axis=0), jnp.concatenate(v_parts, axis=0)
    row_idx = jnp.arange(b_rows, dtype=jnp.int32)[:, None]
    is_lo = (row_idx & j) == 0
    k_hi = pltpu.roll(k, b_rows - j, axis=0)
    k_lo = pltpu.roll(k, j, axis=0)
    v_hi = pltpu.roll(v, b_rows - j, axis=0)
    v_lo = pltpu.roll(v, j, axis=0)
    kp = jnp.where(is_lo, k_hi, k_lo)
    vp = jnp.where(is_lo, v_hi, v_lo)
    want_min = is_lo == asc_mask
    if single_key:
        self_gt = k > kp
        self_lt = k < kp
        do_swap = (want_min & self_gt) | ((~want_min) & self_lt)
    else:
        self_gt = (k > kp) | ((k == kp) & (v > vp))
        self_lt = (k < kp) | ((k == kp) & (v < vp))
        do_swap = (want_min & self_gt) | ((~want_min) & self_lt)
    return jnp.where(do_swap, kp, k), jnp.where(do_swap, vp, v)


def _bitonic_merge_128_axis0(
    k: Array, v: Array, asc_scalar: Array | bool, *, single_key: bool = False
) -> tuple[Array, Array]:
    """Bitonic merge a ``(128, 128)`` VREG tile along axis 0 with uniform direction ``asc_scalar``."""
    for j in (64, 32, 16, 8, 4, 2, 1):
        k, v = _bitonic_step_axis0(k, v, j, asc_scalar, single_key=single_key)
    return k, v


def _bitonic_sort_128_axis0(
    k: Array, v: Array, asc_scalar: Array | bool, *, single_key: bool = False
) -> tuple[Array, Array]:
    """Full 128-element vertical bitonic sort along axis 0 (128 independent columns in parallel)."""
    row_idx = jnp.arange(128, dtype=jnp.int32)[:, None]
    for stage_k in (2, 4, 8, 16, 32, 64):
        asc = ((row_idx & stage_k) == 0) == asc_scalar
        j = stage_k // 2
        while j >= 1:
            k, v = _bitonic_step_axis0(k, v, j, asc, single_key=single_key)
            j //= 2
    return _bitonic_merge_128_axis0(k, v, asc_scalar, single_key=single_key)


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p *= 2
    return p


def sc_tc_bucket_sort_tiles(
    bucket_ids: Array,  # [alloc] (or [alloc_pad] if pre_padded_s32) int32 in [0, total_tiles) or -1
    depth_keys: Array,  # [alloc] uint32 (or [alloc_pad] int32 order-preserving if pre_padded_s32)
    flatten_ids: Array,  # [alloc] (or [alloc_pad] if pre_padded_s32) int32
    hit_i: Array | None,  # optional [alloc]/[alloc_pad] int32 (0 or 1); None when misses are -1 in bucket_ids
    active_aabb: Array,  # scalar int32 (number of in-bounds AABB candidate slots)
    *,
    total_tiles: int,
    num_tiles_per_img: int,
    tile_n_bits: int,
    alloc: int,
    sub_hists: Array | None = None,
    pre_padded_s32: bool = False,
    skip_tail: bool = False,
    return_packed_chunks: bool = False,
    m_total: int = 0,
    compact_per_worker: bool = False,
    single_key_sort: bool = False,
) -> tuple[Any, ...]:
    """Linear O(N_active) SparseCore tile-bucket scatter + TensorCore adaptive hierarchical bitonic sort.

    Replaces O(alloc * log^2 alloc) global ``jax.lax.sort`` on TPU v6e:
    - Skips all inactive padding slots past ``active_aabb`` in Passes 1, 2, and 3D.
    - Sorts 128 tiles in parallel purely along VPU axis 0 (zero cross-lane shuffles) using a
      hierarchical 128-row block bitonic network whose depth adapts per 128-tile group.
    - When ``return_packed_chunks=True``, compacts sorted tile blocks directly into rasterizer
      chunk layout ``(chunk_starts, chunk_ends, packed_fids, tile_starts)``, eliminating Stage 4
      tight gather, ``isect_offset_encode``, and ``_compute_chunk_fids``.
    - Otherwise uses direct VMEM tile-walk tight gather in Stage 4 (skipping the sentinel tail
      fill when ``skip_tail=True``).
    - Guarantees exact tie-breaking parity with ``jax.lax.sort(..., num_keys=2, is_stable=True)``
      via ``(depth_s32, flatten_id)`` total ordering.

    Returns:
        ``(sorted_tile_keys [alloc] uint32, sorted_flatten_ids [alloc] int32, pair_count scalar int32)``,
        or with ``(chunk_starts, chunk_ends, packed_fids, tile_starts)`` appended when
        ``return_packed_chunks=True``.
    """
    mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
    n_workers = mesh.num_cores * mesh.num_subcores
    t_pad = align_up(total_tiles, TPU_LANES)
    n_groups = t_pad // TPU_LANES
    blk = 1024
    # Choose per-tile bucket row capacity: 8192 (or 16384 for >=16M arenas), capped by HBM budget.
    max_r_by_hbm = max(128, 128_000_000 // max(n_groups * TPU_LANES, 1))
    r_target = 16384 if alloc >= 16_000_000 else 8192
    r_buf = min(r_target, _next_pow2(max(alloc, 128)), max_r_by_hbm)
    # Round r_buf down to power of 2 >= 128
    r_pow2 = 128
    while r_pow2 * 2 <= r_buf:
        r_pow2 *= 2
    r_buf = r_pow2

    alloc_pad = align_up(alloc, blk)
    if pre_padded_s32:
        b_pad = bucket_ids if hit_i is None else jnp.where(hit_i > 0, bucket_ids, jnp.int32(-1))
        dk_pad = depth_keys
        fid_pad = flatten_ids
    else:
        b_raw = bucket_ids.astype(jnp.int32)
        if hit_i is not None:
            b_raw = jnp.where(hit_i > 0, b_raw, jnp.int32(-1))
        b_pad = pad_axis(b_raw, 0, alloc_pad, -1)
        dk_s32 = jax.lax.bitcast_convert_type(depth_keys ^ jnp.uint32(0x80000000), jnp.int32)
        dk_pad = pad_axis(dk_s32, 0, alloc_pad, 0x7FFFFFFF)
        fid_pad = pad_axis(flatten_ids.astype(jnp.int32), 0, alloc_pad, -1)
    n_act_eff = jnp.minimum(active_aabb.reshape(()).astype(jnp.int32), jnp.int32(alloc))
    act_8 = jnp.broadcast_to(n_act_eff.reshape(1), (8,))

    # Stage 1: Per-worker private tile histogram in 16-128 KB local VMEM (skipped if precomputed).
    if sub_hists is None:

        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((n_workers, t_pad), jnp.int32),
            mesh=mesh,
            scratch_types=dict(
                hist_v=pltpu.VMEM((t_pad,), jnp.int32),
                tk_v=pltpu.VMEM((blk,), jnp.int32),
                act_v=pltpu.VMEM((8,), jnp.int32),
                sem=pltpu.SemaphoreType.DMA,
            ),
            name="splatax_sc_isect_hist",
        )
        def _hist_kern(tk_hbm, act_hbm, out_hbm, hist_v, tk_v, act_v, sem):
            wid = jax.lax.axis_index("core") * mesh.num_subcores + jax.lax.axis_index("subcore")
            pltpu.async_copy(act_hbm, act_v, sem).wait()
            n_act = act_v[...][0]
            n_blks = (n_act + jnp.int32(blk - 1)) // jnp.int32(blk)
            b_lo = (wid * n_blks) // jnp.int32(n_workers)
            b_hi = ((wid + jnp.int32(1)) * n_blks) // jnp.int32(n_workers)

            hist_v[...] = jnp.zeros((t_pad,), jnp.int32)
            ones = jnp.ones((blk,), jnp.int32)

            @plsc.parallel_loop(b_lo, b_hi, 1)
            def _(b):
                sl = pl.ds(b * blk, blk)
                pltpu.async_copy(tk_hbm.at[sl], tk_v, sem).wait()
                raw_tk = tk_v[...]
                m = raw_tk >= jnp.int32(0)
                tk_safe = jnp.where(m, raw_tk, jnp.int32(0))
                plsc.addupdate_scatter(hist_v, [tk_safe], ones, mask=m)

            pltpu.async_copy(hist_v, out_hbm.at[wid], sem).wait()

        sub_hists = _hist_kern(b_pad, act_8)  # [n_workers, t_pad]
    tile_counts = jnp.sum(sub_hists, axis=0)[:total_tiles]
    tile_ends = jnp.cumsum(tile_counts, dtype=jnp.int32)
    tile_starts = tile_ends - tile_counts
    pair_count = tile_ends[-1]
    w_local_off = jnp.cumsum(sub_hists, axis=0, dtype=jnp.int32) - sub_hists  # [n_workers, t_pad]

    # Stage 2: 2-Level VMEM-Coalesced Coarse-Group Flush + VMEM_SHARED On-Chip Group Scatter.
    # Eliminates all 4-byte random HBM scatter writes (which saturate SparseCore HBM write IOPS),
    # cutting Stage 2 by ~3.7x on TPU v6e while producing the exact (n_groups, r_buf, 128) layout.
    out_grp_len = n_groups * r_buf * TPU_LANES
    n_cores = mesh.num_cores
    n_sub = mesh.num_subcores
    g_pad = align_up(n_groups, 8)
    # Use the largest power-of-2 flush burst fitting comfortably inside 256 KiB per-subcore VMEM
    # (3 arrays x n_groups x 2*b_flush x 4 B <= 184 KiB), cutting flush checks and doubling DMA bursts.
    if n_groups <= 30:
        b_flush = 256
    elif n_groups <= 56:
        b_flush = 128
    elif n_groups <= 96:
        b_flush = 64
    else:
        b_flush = 32
    b_stride = b_flush * 2  # b_flush + b_flush slack (flushed every b_flush inputs)

    w_grp_cnt = jnp.sum(sub_hists.reshape(n_workers, n_groups, TPU_LANES), axis=2)  # [W, G]
    use_compact_2a = bool(compact_per_worker) and (sub_hists is not None)
    w_hits_pad = pad_axis(jnp.sum(w_grp_cnt, axis=1), 0, align_up(n_workers, 8), 0)
    w_grp_cap = ((w_grp_cnt + jnp.int32(7)) // jnp.int32(8)) * jnp.int32(8)
    grp_tot_cap = jnp.sum(w_grp_cap, axis=0)
    grp_starts = jnp.cumsum(grp_tot_cap, dtype=jnp.int32) - grp_tot_cap
    w_grp_off = grp_starts[None, :] + (
        jnp.cumsum(w_grp_cap, axis=0, dtype=jnp.int32) - w_grp_cap
    )
    w_grp_off_p = pad_axis(w_grp_off, 1, g_pad, 0)
    coarse_len = align_up(alloc + n_workers * n_groups * 8 + blk, 1024)
    ar8_in = jnp.arange(8, dtype=jnp.int32)
    buf_tot = n_groups * b_stride

    @pl.kernel(
        out_type=(
            jax.ShapeDtypeStruct((coarse_len,), jnp.int32),
            jax.ShapeDtypeStruct((coarse_len,), jnp.int32),
            jax.ShapeDtypeStruct((coarse_len,), jnp.int32),
        ),
        mesh=mesh,
        scratch_types=dict(
            goff_v=pltpu.VMEM((g_pad,), jnp.int32),
            gcnt_v=pltpu.VMEM((g_pad,), jnp.int32),
            blt=pltpu.VMEM((buf_tot,), jnp.int32),
            bdk=pltpu.VMEM((buf_tot,), jnp.int32),
            bfid=pltpu.VMEM((buf_tot,), jnp.int32),
            tk0=pltpu.VMEM((blk,), jnp.int32),
            tk1=pltpu.VMEM((blk,), jnp.int32),
            dk0=pltpu.VMEM((blk,), jnp.int32),
            dk1=pltpu.VMEM((blk,), jnp.int32),
            fid0=pltpu.VMEM((blk,), jnp.int32),
            fid1=pltpu.VMEM((blk,), jnp.int32),
            act_v=pltpu.VMEM((8,), jnp.int32),
            ar8_v=pltpu.VMEM((8,), jnp.int32),
            wh_v=pltpu.VMEM((align_up(n_workers, 8),), jnp.int32),
            rsem0=pltpu.SemaphoreType.DMA,
            rsem1=pltpu.SemaphoreType.DMA,
            wsem=pltpu.SemaphoreType.DMA,
        ),
        name="splatax_sc_isect_coarse_coalesce",
    )
    def _pass2a_kern(
        tk_hbm,
        dk_hbm,
        fid_hbm,
        goff_hbm,
        act_hbm,
        ar8_hbm,
        wh_hbm,
        out_lt,
        out_dk,
        out_fid,
        goff_v,
        gcnt_v,
        blt,
        bdk,
        bfid,
        tk0,
        tk1,
        dk0,
        dk1,
        fid0,
        fid1,
        act_v,
        ar8_v,
        wh_v,
        rsem0,
        rsem1,
        wsem,
    ):
        wid = jax.lax.axis_index("core") * n_sub + jax.lax.axis_index("subcore")
        c_a = pltpu.async_copy(act_hbm, act_v, rsem0)
        c_r = pltpu.async_copy(ar8_hbm, ar8_v, rsem0)
        c_o = pltpu.async_copy(goff_hbm.at[wid], goff_v, rsem0)
        c_w = pltpu.async_copy(wh_hbm, wh_v, rsem0)
        c_a.wait()
        c_r.wait()
        c_o.wait()
        c_w.wait()
        gcnt_v[...] = jnp.zeros((g_pad,), jnp.int32)
        n_act = act_v[...][0]
        n_blks = (n_act + jnp.int32(blk - 1)) // jnp.int32(blk)
        b_lo = (wid * n_blks) // jnp.int32(n_workers)
        b_hi = ((wid + jnp.int32(1)) * n_blks) // jnp.int32(n_workers)
        if use_compact_2a:
            my_hits = plsc.load_gather(wh_v, [jnp.full((8,), wid, dtype=jnp.int32)])[0]
            n_my = (my_hits + jnp.int32(blk - 1)) // jnp.int32(blk)
        else:
            n_my = b_hi - b_lo
        ar8 = ar8_v[...]
        m0 = ar8 == jnp.int32(0)

        def _sr(b, tkb, dkb, fidb, rs):
            sl = pl.ds(b * blk, blk)
            pltpu.make_async_copy(tk_hbm.at[sl], tkb, rs).start()
            pltpu.make_async_copy(dk_hbm.at[sl], dkb, rs).start()
            pltpu.make_async_copy(fid_hbm.at[sl], fidb, rs).start()

        def _wr(b, tkb, dkb, fidb, rs):
            sl = pl.ds(b * blk, blk)
            pltpu.make_async_copy(tk_hbm.at[sl], tkb, rs).wait()
            pltpu.make_async_copy(dk_hbm.at[sl], dkb, rs).wait()
            pltpu.make_async_copy(fid_hbm.at[sl], fidb, rs).wait()

        def _run():
            _sr(b_lo, tk0, dk0, fid0, rsem0)

            def _blk_body(i, _):
                b = b_lo + i
                slot = i & jnp.int32(1)
                has_n = (i + jnp.int32(1)) < n_my

                def _proc(tkb, dkb, fidb, rs, tk_n, dk_n, fid_n, rs_n):
                    _wr(b, tkb, dkb, fidb, rs)
                    jax.lax.cond(
                        has_n,
                        lambda: _sr(b + jnp.int32(1), tk_n, dk_n, fid_n, rs_n),
                        lambda: None,
                    )

                    def _sub_batch(s, _):
                        def _a8(k, _):
                            s8 = pl.ds(s * b_flush + k * 8, 8)
                            raw_t8 = tkb[s8]
                            m8 = raw_t8 >= jnp.int32(0)
                            t8 = jnp.where(m8, raw_t8, jnp.int32(0))
                            g8 = t8 >> jnp.int32(7)
                            lt8 = t8 & jnp.int32(TPU_LANES - 1)
                            occ8, last8 = plsc.scan_count(g8, mask=m8)
                            c8 = plsc.load_gather(gcnt_v, [g8], mask=m8)
                            p8 = g8 * jnp.int32(b_stride) + (c8 + occ8 - jnp.int32(1))
                            plsc.store_scatter(blt, [p8], lt8, mask=m8)
                            plsc.store_scatter(bdk, [p8], dkb[s8], mask=m8)
                            plsc.store_scatter(bfid, [p8], fidb[s8], mask=m8)
                            plsc.store_scatter(gcnt_v, [g8], c8 + occ8, mask=last8)
                            return None

                        jax.lax.fori_loop(0, b_flush // 8, _a8, None)

                        def _chk_g(g, _):
                            gv = jnp.full((8,), g, dtype=jnp.int32)
                            cnt = plsc.load_gather(gcnt_v, [gv])[0]

                            def _do_flush():
                                off = plsc.load_gather(goff_v, [gv])[0]
                                src_sl = pl.ds(g * b_stride, b_flush)
                                dst_sl = pl.ds(off, b_flush)
                                w0 = pltpu.async_copy(blt.at[src_sl], out_lt.at[dst_sl], wsem)
                                w1 = pltpu.async_copy(bdk.at[src_sl], out_dk.at[dst_sl], wsem)
                                w2 = pltpu.async_copy(bfid.at[src_sl], out_fid.at[dst_sl], wsem)
                                w0.wait()
                                w1.wait()
                                w2.wait()
                                rem = cnt - jnp.int32(b_flush)

                                def _sh(k, _):
                                    d8 = pl.ds(g * b_stride + k * 8, 8)
                                    s8 = pl.ds(g * b_stride + b_flush + k * 8, 8)
                                    blt[d8] = blt[s8]
                                    bdk[d8] = bdk[s8]
                                    bfid[d8] = bfid[s8]
                                    return None

                                jax.lax.fori_loop(
                                    0, (rem + jnp.int32(7)) // jnp.int32(8), _sh, None
                                )
                                plsc.store_scatter(
                                    gcnt_v, [gv], jnp.full((8,), rem, jnp.int32), mask=m0
                                )
                                plsc.store_scatter(
                                    goff_v,
                                    [gv],
                                    jnp.full((8,), off + jnp.int32(b_flush), jnp.int32),
                                    mask=m0,
                                )

                            jax.lax.cond(cnt >= jnp.int32(b_flush), _do_flush, lambda: None)
                            return None

                        jax.lax.fori_loop(0, n_groups, _chk_g, None)
                        return None

                    jax.lax.fori_loop(0, blk // b_flush, _sub_batch, None)

                jax.lax.cond(
                    slot == jnp.int32(0),
                    lambda: _proc(tk0, dk0, fid0, rsem0, tk1, dk1, fid1, rsem1),
                    lambda: _proc(tk1, dk1, fid1, rsem1, tk0, dk0, fid0, rsem0),
                )
                return None

            jax.lax.fori_loop(0, n_my, _blk_body, None)

            def _fin_g(g, _):
                gv = jnp.full((8,), g, dtype=jnp.int32)
                cnt = plsc.load_gather(gcnt_v, [gv])[0]

                def _do_fin():
                    off = plsc.load_gather(goff_v, [gv])[0]
                    n_pad8 = ((cnt + jnp.int32(7)) // jnp.int32(8)) * jnp.int32(8)

                    def _p(k, _):
                        s8 = pl.ds(g * b_stride + k * 8, 8)
                        idx8 = k * jnp.int32(8) + ar8
                        blt[s8] = jnp.where(idx8 < cnt, blt[s8], jnp.int32(-1))
                        return None

                    jax.lax.fori_loop(0, n_pad8 // jnp.int32(8), _p, None)

                    def _c8(k, _):
                        s8 = pl.ds(g * b_stride + k * 8, 8)
                        d8 = pl.ds(off + k * 8, 8)
                        w0 = pltpu.async_copy(blt.at[s8], out_lt.at[d8], wsem)
                        w1 = pltpu.async_copy(bdk.at[s8], out_dk.at[d8], wsem)
                        w2 = pltpu.async_copy(bfid.at[s8], out_fid.at[d8], wsem)
                        w0.wait()
                        w1.wait()
                        w2.wait()
                        return None

                    jax.lax.fori_loop(0, n_pad8 // jnp.int32(8), _c8, None)

                jax.lax.cond(cnt > jnp.int32(0), _do_fin, lambda: None)
                return None

            jax.lax.fori_loop(0, n_groups, _fin_g, None)

        jax.lax.cond(n_my > jnp.int32(0), _run, lambda: None)

    c_lt, c_dk, c_fid = _pass2a_kern(
        b_pad, dk_pad, fid_pad, w_grp_off_p, act_8, ar8_in, w_hits_pad
    )

    # Pass 2B: All 16 subcores of each SparseCore cooperate on one 128-tile group at a time,
    # scattering into on-chip VMEM_SHARED SRAM (2 MiB = 2048 rows x 128 tiles x 2 arrays) and
    # flushing active rows out to HBM with contiguous 4 KB DMAs.
    s_grp_start = w_grp_off.reshape(n_sub, n_cores, n_groups)[:, 0, :].T  # [G, n_sub]
    s_grp_len = jnp.sum(w_grp_cap.reshape(n_sub, n_cores, n_groups), axis=1).T  # [G, n_sub]
    s_local_off = (
        w_local_off.reshape(n_sub, n_cores, n_groups, TPU_LANES)[:, 0, :, :].transpose(1, 0, 2)
    )
    t_lens_pad = pad_axis(tile_counts, 0, t_pad, 0).reshape(n_groups, TPU_LANES)
    g_max = jnp.max(t_lens_pad, axis=1)
    g_max_p = pad_axis(g_max, 0, g_pad, 0)
    r_slice = min(r_buf, 2048)
    sp_words = r_slice * TPU_LANES

    @pl.kernel(
        out_type=(
            jax.ShapeDtypeStruct((out_grp_len,), jnp.int32),
            jax.ShapeDtypeStruct((out_grp_len,), jnp.int32),
        ),
        mesh=mesh,
        scratch_types=dict(
            dk_sp=pltpu.VMEM_SHARED((sp_words,), jnp.int32),
            fid_sp=pltpu.VMEM_SHARED((sp_words,), jnp.int32),
            cur_v=pltpu.VMEM((TPU_LANES,), jnp.int32),
            lt0=pltpu.VMEM((blk,), jnp.int32),
            lt1=pltpu.VMEM((blk,), jnp.int32),
            dk0=pltpu.VMEM((blk,), jnp.int32),
            dk1=pltpu.VMEM((blk,), jnp.int32),
            fid0=pltpu.VMEM((blk,), jnp.int32),
            fid1=pltpu.VMEM((blk,), jnp.int32),
            pos_v=pltpu.VMEM((blk,), jnp.int32),
            sgs_v=pltpu.VMEM((n_sub,), jnp.int32),
            sgl_v=pltpu.VMEM((n_sub,), jnp.int32),
            gmax_v=pltpu.VMEM((g_pad,), jnp.int32),
            rsem0=pltpu.SemaphoreType.DMA,
            rsem1=pltpu.SemaphoreType.DMA,
            wsem=pltpu.SemaphoreType.DMA,
        ),
        name="splatax_sc_isect_spmem_group_scatter",
    )
    def _pass2b_kern(
        clt_h,
        cdk_h,
        cfid_h,
        sgs_h,
        sgl_h,
        slo_h,
        gmax_h,
        out_dk,
        out_fid,
        dk_sp,
        fid_sp,
        cur_v,
        lt0,
        lt1,
        dk0,
        dk1,
        fid0,
        fid1,
        pos_v,
        sgs_v,
        sgl_v,
        gmax_v,
        rsem0,
        rsem1,
        wsem,
    ):
        cid = jax.lax.axis_index("core")
        sid = jax.lax.axis_index("subcore")
        pltpu.async_copy(gmax_h, gmax_v, rsem0).wait()
        sid_v = jnp.full((8,), sid, dtype=jnp.int32)

        @plsc.parallel_loop(cid, n_groups, n_cores)
        def _(g):
            gm = plsc.load_gather(gmax_v, [jnp.full((8,), g, dtype=jnp.int32)])[0]
            eff_gm = jnp.minimum(gm, jnp.int32(r_buf))
            n_slices = (eff_gm + jnp.int32(r_slice - 1)) // jnp.int32(r_slice)

            def _do_g():
                c0 = pltpu.async_copy(sgs_h.at[g], sgs_v, rsem0)
                c1 = pltpu.async_copy(sgl_h.at[g], sgl_v, rsem0)
                c0.wait()
                c1.wait()
                my_start = plsc.load_gather(sgs_v, [sid_v])[0]
                my_len = plsc.load_gather(sgl_v, [sid_v])[0]
                n_blks_g = (my_len + jnp.int32(blk - 1)) // jnp.int32(blk)

                def _slice_loop(s, _):
                    r_lo = s * jnp.int32(r_slice)
                    r_hi = r_lo + jnp.int32(r_slice)
                    pltpu.async_copy(slo_h.at[g, sid], cur_v, rsem0).wait()

                    def _sr(b, ltb, dkb, fidb, rs):
                        sl = pl.ds(my_start + b * jnp.int32(blk), blk)
                        pltpu.make_async_copy(clt_h.at[sl], ltb, rs).start()
                        pltpu.make_async_copy(cdk_h.at[sl], dkb, rs).start()
                        pltpu.make_async_copy(cfid_h.at[sl], fidb, rs).start()

                    def _wr(b, ltb, dkb, fidb, rs):
                        sl = pl.ds(my_start + b * jnp.int32(blk), blk)
                        pltpu.make_async_copy(clt_h.at[sl], ltb, rs).wait()
                        pltpu.make_async_copy(cdk_h.at[sl], dkb, rs).wait()
                        pltpu.make_async_copy(cfid_h.at[sl], fidb, rs).wait()

                    def _scatter_blk(ltb, dkb, fidb, n_valid8):
                        def _a8(i, _):
                            s8 = pl.ds(i * 8, 8)
                            lt8 = ltb[s8]
                            m8 = (lt8 >= jnp.int32(0)) & ((i * jnp.int32(8)) < n_valid8)
                            t8 = jnp.where(m8, lt8, jnp.int32(0))
                            occ8, last8 = plsc.scan_count(t8, mask=m8)
                            base8 = plsc.load_gather(cur_v, [t8], mask=m8)
                            k8 = base8 + (occ8 - jnp.int32(1))
                            in_s = m8 & (k8 >= r_lo) & (k8 < r_hi)
                            pos_v[s8] = jnp.where(
                                in_s,
                                (k8 - r_lo) * jnp.int32(TPU_LANES) + t8,
                                jnp.int32(sp_words),
                            )
                            plsc.store_scatter(cur_v, [t8], base8 + occ8, mask=last8)
                            return None

                        jax.lax.fori_loop(0, blk // 8, _a8, None)
                        idx = plsc.Indices(pos_v, ignored_value=sp_words)
                        w0 = pltpu.async_copy(dkb, dk_sp.at[idx], wsem)
                        w1 = pltpu.async_copy(fidb, fid_sp.at[idx], wsem)
                        w0.wait()
                        w1.wait()

                    def _run_db():
                        _sr(jnp.int32(0), lt0, dk0, fid0, rsem0)

                        def _fb(b, _):
                            slot = b & jnp.int32(1)
                            has_n = (b + jnp.int32(1)) < n_blks_g
                            nv = jnp.minimum(my_len - b * jnp.int32(blk), jnp.int32(blk))

                            def _step(ltb, dkb, fidb, rs, ltn, dkn, fidn, rsn):
                                _wr(b, ltb, dkb, fidb, rs)
                                jax.lax.cond(
                                    has_n,
                                    lambda: _sr(b + jnp.int32(1), ltn, dkn, fidn, rsn),
                                    lambda: None,
                                )
                                _scatter_blk(ltb, dkb, fidb, nv)

                            jax.lax.cond(
                                slot == jnp.int32(0),
                                lambda: _step(lt0, dk0, fid0, rsem0, lt1, dk1, fid1, rsem1),
                                lambda: _step(lt1, dk1, fid1, rsem1, lt0, dk0, fid0, rsem0),
                            )
                            return None

                        jax.lax.fori_loop(0, n_blks_g, _fb, None)

                    jax.lax.cond(n_blks_g > jnp.int32(0), _run_db, lambda: None)

                    plsc.subcore_barrier()
                    act_rows = jnp.minimum(eff_gm - r_lo, jnp.int32(r_slice))
                    act_row_blks = (act_rows + jnp.int32(7)) // jnp.int32(8)
                    g_base = (g * jnp.int32(r_buf) + r_lo) * jnp.int32(TPU_LANES)

                    @plsc.parallel_loop(sid, act_row_blks, n_sub)
                    def _(rb):
                        sp_sl = pl.ds(rb * 1024, 1024)
                        dst_sl = pl.ds(g_base + rb * 1024, 1024)
                        w0 = pltpu.async_copy(dk_sp.at[sp_sl], out_dk.at[dst_sl], wsem)
                        w1 = pltpu.async_copy(fid_sp.at[sp_sl], out_fid.at[dst_sl], wsem)
                        w0.wait()
                        w1.wait()

                    plsc.subcore_barrier()
                    return None

                jax.lax.fori_loop(0, n_slices, _slice_loop, None)

            jax.lax.cond(n_slices > jnp.int32(0), _do_g, lambda: None)

    dk_grp_1d, fid_grp_1d = _pass2b_kern(
        c_lt, c_dk, c_fid, s_grp_start, s_grp_len, s_local_off, g_max_p
    )
    dk_grp = dk_grp_1d.reshape(n_groups, r_buf, TPU_LANES)
    fid_grp = fid_grp_1d.reshape(n_groups, r_buf, TPU_LANES)

    # Stage 3: TensorCore 128-tile parallel adaptive hierarchical vertical bitonic sort + transpose.
    # Double-buffers both input loads and transposed output stores over [0, need_b) only, filling
    # empty power-of-2 padding blocks [need_b, nb_pow2) directly in VMEM with 0x7FFFFFFF sentinels.
    max_nb = r_buf // TPU_LANES
    need_b = jnp.minimum((g_max + jnp.int32(TPU_LANES - 1)) // jnp.int32(TPU_LANES), jnp.int32(max_nb))
    nb_pow2 = jnp.where(need_b <= 0, jnp.int32(0), jnp.int32(1))
    p2 = 1
    while p2 < max_nb:
        nb_pow2 = jnp.where(need_b > p2, jnp.int32(p2 * 2), nb_pow2)
        p2 *= 2
    nb_pow2 = jnp.minimum(nb_pow2, jnp.int32(max_nb))
    tl_8 = jnp.broadcast_to(t_lens_pad[:, None, :], (n_groups, TPU_SUBLANES, TPU_LANES))

    def _sort_tc_kern(
        nb_smem,
        need_smem,
        dk_ref,
        fid_ref,
        tl_ref,
        out_fid_tile,
        k_vm,
        v_vm,
        out_t_vm,
        tl_vm,
        sems,
    ):
        g = pl.program_id(0)
        n_b = nb_smem[g]
        n_need = need_smem[g]

        def do_group():
            pltpu.async_copy(tl_ref.at[g], tl_vm, sems.at[0]).wait()
            tl_row = tl_vm[0:1, :]
            r_idx128 = jnp.arange(TPU_LANES, dtype=jnp.int32)[:, None]

            # Double-buffered HBM load + 128-row vertical bitonic sort on active blocks [0, n_need).
            def _start_load(b, slot):
                sl = pl.ds(b * TPU_LANES, TPU_LANES)
                pltpu.make_async_copy(dk_ref.at[g, sl], k_vm.at[sl], sems.at[slot]).start()
                pltpu.make_async_copy(fid_ref.at[g, sl], v_vm.at[sl], sems.at[slot]).start()

            def _wait_load(b, slot):
                sl = pl.ds(b * TPU_LANES, TPU_LANES)
                pltpu.make_async_copy(dk_ref.at[g, sl], k_vm.at[sl], sems.at[slot]).wait()
                pltpu.make_async_copy(fid_ref.at[g, sl], v_vm.at[sl], sems.at[slot]).wait()

            _start_load(jnp.int32(0), jnp.int32(0))

            def load_and_sort_blk(b, _):
                slot = b & jnp.int32(1)
                nxt = jnp.int32(1) - slot
                _wait_load(b, slot)
                jax.lax.cond(
                    (b + jnp.int32(1)) < n_need,
                    lambda: _start_load(b + jnp.int32(1), nxt),
                    lambda: None,
                )
                sl = pl.ds(b * TPU_LANES, TPU_LANES)
                valid = (b * jnp.int32(TPU_LANES) + r_idx128) < tl_row
                k0 = jnp.where(valid, k_vm[sl], jnp.int32(0x7FFFFFFF))
                v0 = jnp.where(valid, v_vm[sl], jnp.int32(0x7FFFFFFF))
                ks, vs = _bitonic_sort_128_axis0(
                    k0, v0, (b & 1) == 0, single_key=single_key_sort
                )
                k_vm[sl] = ks
                v_vm[sl] = vs
                return None

            jax.lax.fori_loop(0, n_need, load_and_sort_blk, None)

            # Empty power-of-2 padding blocks [n_need, n_b) are already sorted sentinels.
            inf_blk = jnp.full((TPU_LANES, TPU_LANES), 0x7FFFFFFF, dtype=jnp.int32)

            def fill_empty_blk(b, _):
                sl = pl.ds(b * TPU_LANES, TPU_LANES)
                k_vm[sl] = inf_blk
                v_vm[sl] = inf_blk
                return None

            jax.lax.fori_loop(n_need, n_b, fill_empty_blk, None)

            def merge_cond(stage_b):
                return stage_b <= n_b

            def merge_body(stage_b):
                # Super-blocks starting at >= n_need contain pure 0x7FFFFFFF sentinels
                # and never interact with active blocks until stage_b covers them.
                lim_b = jnp.minimum(
                    n_b, ((n_need + stage_b - jnp.int32(1)) // stage_b) * stage_b
                )

                def jb_cond(jb):
                    return jb >= 1

                def jb_body(jb):
                    def swap_pair(b, _):
                        def do_pair():
                            asc = (b & stage_b) == 0
                            sl0 = pl.ds(b * TPU_LANES, TPU_LANES)
                            sl1 = pl.ds((b + jb) * TPU_LANES, TPU_LANES)
                            k0, v0 = k_vm[sl0], v_vm[sl0]
                            k1, v1 = k_vm[sl1], v_vm[sl1]
                            if single_key_sort:
                                gt = k0 > k1
                                lt = k0 < k1
                                sw = (asc & gt) | ((~asc) & lt)
                            else:
                                gt = (k0 > k1) | ((k0 == k1) & (v0 > v1))
                                lt = (k0 < k1) | ((k0 == k1) & (v0 < v1))
                                sw = (asc & gt) | ((~asc) & lt)
                            k_vm[sl0] = jnp.where(sw, k1, k0)
                            v_vm[sl0] = jnp.where(sw, v1, v0)
                            k_vm[sl1] = jnp.where(sw, k0, k1)
                            v_vm[sl1] = jnp.where(sw, v0, v1)

                        jax.lax.cond((b & jb) == 0, do_pair, lambda: None)
                        return None

                    jax.lax.fori_loop(0, lim_b, swap_pair, None)
                    return jb >> jnp.int32(1)

                jax.lax.while_loop(jb_cond, jb_body, stage_b >> jnp.int32(1))

                # In the final ascending stage (stage_b == n_b), all active keys lie in [0, n_need).
                merge_lim = jnp.where(stage_b == n_b, n_need, lim_b)

                def merge_blk(b, _):
                    sl = pl.ds(b * TPU_LANES, TPU_LANES)
                    km, vm = _bitonic_merge_128_axis0(
                        k_vm[sl], v_vm[sl], (b & stage_b) == 0, single_key=single_key_sort
                    )
                    k_vm[sl] = km
                    v_vm[sl] = vm
                    return None

                jax.lax.fori_loop(0, merge_lim, merge_blk, None)
                return stage_b << jnp.int32(1)

            jax.lax.while_loop(merge_cond, merge_body, jnp.int32(2))

            # Double-buffered transpose + HBM store for active blocks [0, n_need) only.
            def _wait_store(b, slot):
                sl = pl.ds(b * TPU_LANES, TPU_LANES)
                pltpu.make_async_copy(
                    out_t_vm.at[slot], out_fid_tile.at[g, :, sl], sems.at[slot]
                ).wait()

            def store_blk(b, _):
                slot = b & jnp.int32(1)
                jax.lax.cond(
                    b >= jnp.int32(2),
                    lambda: _wait_store(b - jnp.int32(2), slot),
                    lambda: None,
                )
                sl = pl.ds(b * TPU_LANES, TPU_LANES)
                out_t_vm.at[slot][...] = v_vm[sl].T
                pltpu.make_async_copy(
                    out_t_vm.at[slot], out_fid_tile.at[g, :, sl], sems.at[slot]
                ).start()
                return None

            jax.lax.fori_loop(0, n_need, store_blk, None)
            last_b = n_need - jnp.int32(1)
            _wait_store(last_b, last_b & jnp.int32(1))
            jax.lax.cond(
                n_need >= jnp.int32(2),
                lambda: _wait_store(
                    n_need - jnp.int32(2), (n_need - jnp.int32(2)) & jnp.int32(1)
                ),
                lambda: None,
            )

        jax.lax.cond(n_b > 0, do_group, lambda: None)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(n_groups,),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 3,
        out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        scratch_shapes=[
            pltpu.VMEM((r_buf, TPU_LANES), jnp.int32),
            pltpu.VMEM((r_buf, TPU_LANES), jnp.int32),
            pltpu.VMEM((2, TPU_LANES, TPU_LANES), jnp.int32),
            pltpu.VMEM((TPU_SUBLANES, TPU_LANES), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )
    (sorted_fid_tile,) = pallas_tpu_call(
        _sort_tc_kern,
        out_shape=(jax.ShapeDtypeStruct((n_groups, TPU_LANES, r_buf), jnp.int32),),
        grid_spec=grid_spec,
        dimension_semantics=("parallel",),
        name="splatax_tc_hier_bitonic_sort",
    )(nb_pow2, need_b, dk_grp, fid_grp, tl_8)

    pc_eff = jnp.minimum(pair_count, jnp.int32(alloc))
    if return_packed_chunks:
        # Direct Stage 3 -> packed_fids (DB8): bypasses Stage 4 tight gather, isect_offset_encode,
        # and rasterize _compute_chunk_fids in a single double-buffered SparseCore kernel.
        ts_eff = jnp.minimum(tile_starts, pc_eff)
        te_eff = jnp.minimum(tile_ends, pc_eff)
        tc_eff = jnp.maximum(te_eff - ts_eff, jnp.int32(0))
        n_c_tile = (tc_eff + jnp.int32(TPU_LANES - 1)) // jnp.int32(TPU_LANES)
        c_ends = jnp.cumsum(n_c_tile, dtype=jnp.int32)
        c_starts = c_ends - n_c_tile
        raw_max_chunks = max(alloc // TPU_LANES + total_tiles, 1)
        mc_align = 256 if (not use_tpu_interpret() and raw_max_chunks >= 256) else 8
        max_chunks = align_up(raw_max_chunks, mc_align)
        n_act_c = jnp.minimum(c_ends[-1], jnp.int32(max_chunks))
        c_starts_p = pad_axis(c_starts, 0, t_pad, 0)
        c_ends_p = pad_axis(c_ends, 0, t_pad, 0x7FFFFFFF)
        tc_p = pad_axis(tc_eff, 0, t_pad, 0)
        ar128_in = jnp.arange(TPU_LANES, dtype=jnp.int32)
        act_8c = jnp.broadcast_to(n_act_c.reshape(1), (8,))
        sf_2d = sorted_fid_tile.reshape(n_groups * TPU_LANES, r_buf)
        blk_c = 8
        mc_pad = align_up(max_chunks, blk_c)

        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((mc_pad, TPU_LANES), jnp.int32),
            mesh=mesh,
            scratch_types=dict(
                cs_v=pltpu.VMEM((t_pad,), jnp.int32),
                ce_v=pltpu.VMEM((t_pad,), jnp.int32),
                tl_v=pltpu.VMEM((t_pad,), jnp.int32),
                ar_v=pltpu.VMEM((TPU_LANES,), jnp.int32),
                b0=pltpu.VMEM((blk_c, TPU_LANES), jnp.int32),
                b1=pltpu.VMEM((blk_c, TPU_LANES), jnp.int32),
                act_v=pltpu.VMEM((8,), jnp.int32),
                ut_v=pltpu.VMEM((8,), jnp.int32),
                uloc_v=pltpu.VMEM((8,), jnp.int32),
                utl_v=pltpu.VMEM((8,), jnp.int32),
                rsem=pltpu.SemaphoreType.DMA,
                wsem0=pltpu.SemaphoreType.DMA,
                wsem1=pltpu.SemaphoreType.DMA,
            ),
            name="splatax_sc_stage3_to_packed_fids_db8",
        )
        def _direct_chunks_kern(
            sf_h,
            cs_h,
            ce_h,
            tl_h,
            ar_h,
            act_h,
            o_h,
            cs_v,
            ce_v,
            tl_v,
            ar_v,
            b0,
            b1,
            act_v,
            ut_v,
            uloc_v,
            utl_v,
            rsem,
            wsem0,
            wsem1,
        ):
            wid = jax.lax.axis_index("core") * n_sub + jax.lax.axis_index("subcore")
            c0 = pltpu.async_copy(cs_h, cs_v, rsem)
            c1 = pltpu.async_copy(ce_h, ce_v, rsem)
            c2 = pltpu.async_copy(tl_h, tl_v, rsem)
            c3 = pltpu.async_copy(ar_h, ar_v, rsem)
            c4 = pltpu.async_copy(act_h, act_v, rsem)
            c0.wait()
            c1.wait()
            c2.wait()
            c3.wait()
            c4.wait()
            n_act = act_v[...][0]
            n_grp_c = (n_act + jnp.int32(blk_c - 1)) // jnp.int32(blk_c)
            g_lo = (wid * n_grp_c) // jnp.int32(n_workers)
            g_hi = ((wid + jnp.int32(1)) * n_grp_c) // jnp.int32(n_workers)
            n_my = g_hi - g_lo
            ar128 = ar_v[...]
            m0 = jnp.arange(8, dtype=jnp.int32) == jnp.int32(0)

            def _find_tile(c_idx):
                def bstep(st):
                    lo, hi, rem = st
                    m = (lo + hi) >> jnp.int32(1)
                    e = plsc.load_gather(ce_v, [jnp.full((8,), m, jnp.int32)])[0]
                    go_r = e <= c_idx
                    return (
                        jnp.where(go_r, m + jnp.int32(1), lo),
                        jnp.where(go_r, hi, m),
                        rem >> jnp.int32(1),
                    )

                lo, _, _ = jax.lax.while_loop(
                    lambda s: s[2] > 0,
                    bstep,
                    (jnp.int32(0), jnp.int32(total_tiles), jnp.int32(total_tiles)),
                )
                return jnp.minimum(lo, jnp.int32(total_tiles - 1))

            def _run():
                t_init = _find_tile(g_lo * jnp.int32(blk_c))

                def _loop(i, cur_t):
                    g = g_lo + i
                    slot = i & jnp.int32(1)

                    def _fill(buf, ws):
                        jax.lax.cond(
                            i >= jnp.int32(2),
                            lambda: pltpu.make_async_copy(
                                buf, o_h.at[pl.ds((g - jnp.int32(2)) * blk_c, blk_c)], ws
                            ).wait(),
                            lambda: None,
                        )

                        # Phase 1: resolve all 8 chunk coordinates and issue 8 reads concurrently.
                        def _prep_c(u, t_c):
                            c = g * jnp.int32(blk_c) + u
                            uv = jnp.full((8,), u, jnp.int32)

                            def _do_c():
                                def _adv(t_x):
                                    e_x = plsc.load_gather(
                                        ce_v, [jnp.full((8,), t_x, jnp.int32)]
                                    )[0]
                                    return (e_x <= c) & (t_x < jnp.int32(total_tiles - 1))

                                t_now = jax.lax.while_loop(
                                    _adv, lambda t_x: t_x + jnp.int32(1), t_c
                                )
                                t_v = jnp.full((8,), t_now, jnp.int32)
                                cs_s = plsc.load_gather(cs_v, [t_v])[0]
                                tl_s = plsc.load_gather(tl_v, [t_v])[0]
                                loc_c = c - cs_s
                                k0 = loc_c * jnp.int32(TPU_LANES)
                                in_r = k0 < jnp.int32(r_buf)

                                def _start_rd():
                                    plsc.store_scatter(
                                        ut_v, [uv], jnp.full((8,), t_now, jnp.int32), mask=m0
                                    )
                                    plsc.store_scatter(
                                        uloc_v, [uv], jnp.full((8,), loc_c, jnp.int32), mask=m0
                                    )
                                    plsc.store_scatter(
                                        utl_v, [uv], jnp.full((8,), tl_s, jnp.int32), mask=m0
                                    )
                                    pltpu.make_async_copy(
                                        sf_h.at[t_now, pl.ds(k0, TPU_LANES)], buf.at[u], rsem
                                    ).start()

                                def _mark_pad():
                                    plsc.store_scatter(
                                        ut_v, [uv], jnp.full((8,), -1, jnp.int32), mask=m0
                                    )

                                jax.lax.cond(in_r, _start_rd, _mark_pad)
                                return t_now

                            def _empty_c():
                                plsc.store_scatter(
                                    ut_v, [uv], jnp.full((8,), -1, jnp.int32), mask=m0
                                )
                                return t_c

                            return jax.lax.cond(c < n_act, _do_c, _empty_c)

                        nxt_t = jax.lax.fori_loop(0, blk_c, _prep_c, cur_t)

                        # Phase 2: wait all 8 reads and mask invalid tail slots to m_total.
                        def _fin_c(u, _):
                            uv = jnp.full((8,), u, jnp.int32)
                            t_now = plsc.load_gather(ut_v, [uv])[0]

                            def _wait_rd():
                                loc_c = plsc.load_gather(uloc_v, [uv])[0]
                                k0 = loc_c * jnp.int32(TPU_LANES)
                                tl_s = plsc.load_gather(utl_v, [uv])[0]
                                pltpu.make_async_copy(
                                    sf_h.at[t_now, pl.ds(k0, TPU_LANES)], buf.at[u], rsem
                                ).wait()
                                raw = buf[u]
                                buf[u] = jnp.where(
                                    ((k0 + ar128) < tl_s) & (raw >= jnp.int32(0)),
                                    raw,
                                    jnp.int32(m_total),
                                )

                            def _fill_pad():
                                buf[u] = jnp.full((TPU_LANES,), m_total, jnp.int32)

                            jax.lax.cond(t_now >= jnp.int32(0), _wait_rd, _fill_pad)
                            return None

                        jax.lax.fori_loop(0, blk_c, _fin_c, None)
                        pltpu.make_async_copy(buf, o_h.at[pl.ds(g * blk_c, blk_c)], ws).start()
                        return nxt_t

                    return jax.lax.cond(
                        slot == jnp.int32(0), lambda: _fill(b0, wsem0), lambda: _fill(b1, wsem1)
                    )

                jax.lax.fori_loop(0, n_my, _loop, t_init)
                last_s = (n_my - jnp.int32(1)) & jnp.int32(1)
                jax.lax.cond(
                    last_s == jnp.int32(0),
                    lambda: pltpu.make_async_copy(
                        b0, o_h.at[pl.ds((g_hi - jnp.int32(1)) * blk_c, blk_c)], wsem0
                    ).wait(),
                    lambda: pltpu.make_async_copy(
                        b1, o_h.at[pl.ds((g_hi - jnp.int32(1)) * blk_c, blk_c)], wsem1
                    ).wait(),
                )
                jax.lax.cond(
                    n_my >= jnp.int32(2),
                    lambda: jax.lax.cond(
                        last_s == jnp.int32(0),
                        lambda: pltpu.make_async_copy(
                            b1, o_h.at[pl.ds((g_hi - jnp.int32(2)) * blk_c, blk_c)], wsem1
                        ).wait(),
                        lambda: pltpu.make_async_copy(
                            b0, o_h.at[pl.ds((g_hi - jnp.int32(2)) * blk_c, blk_c)], wsem0
                        ).wait(),
                    ),
                    lambda: None,
                )

            jax.lax.cond(n_my > jnp.int32(0), _run, lambda: None)

        packed_fids = _direct_chunks_kern(
            sf_2d, c_starts_p, c_ends_p, tc_p, ar128_in, act_8c
        )[:max_chunks]
        dummy_tk = jnp.zeros((1,), dtype=jnp.uint32)
        dummy_fid = jnp.zeros((1,), dtype=jnp.int32)
        return dummy_tk, dummy_fid, pc_eff, (c_starts, c_ends, packed_fids, ts_eff)

    # Stage 4: Direct SparseCore tile-walk tight gather (zero expand_segment_ids_diff!).
    # Keeps tile_starts / tile_ends (and multi-image tile_key LUT) in local VMEM, precomputes
    # per-block [t0, t1] bounds via tiny O(n_blks) searchsorted, fast-paths single-tile blocks,
    # and runs an adaptive [t0, t1] binary search only on boundary-crossing blocks.
    sf_1d = sorted_fid_tile.reshape(-1)
    sf_len = int(sf_1d.shape[0])
    n_tot_b = alloc_pad // blk
    nb_pad = align_up(n_tot_b, 8)
    t_starts_p = pad_axis(tile_starts, 0, t_pad, 0)
    t_ends_p = pad_axis(tile_ends, 0, t_pad, 0x7FFFFFFF)
    pc_8 = jnp.broadcast_to(pc_eff.reshape(1), (8,))
    ar_blk_in = jnp.arange(blk, dtype=jnp.int32)
    blk_t0, blk_t1 = sc_tile_block_bounds_spmem(tile_starts, tile_ends, total_tiles, nb_pad)
    multi_img = total_tiles != num_tiles_per_img
    if multi_img:
        t_ar = jnp.arange(total_tiles, dtype=jnp.int32)
        img_q = (t_ar // jnp.int32(num_tiles_per_img)).astype(jnp.uint32)
        loc_t = (t_ar - img_q.astype(jnp.int32) * jnp.int32(num_tiles_per_img)).astype(jnp.uint32)
        tk_lut_u32 = (img_q << jnp.uint32(tile_n_bits)) | loc_t
        tk_lut_p = pad_axis(
            jax.lax.bitcast_convert_type(tk_lut_u32, jnp.int32), 0, t_pad, -1
        )
    else:
        tk_lut_p = pad_axis(jnp.arange(total_tiles, dtype=jnp.int32), 0, t_pad, -1)

    blk_tail = 8192
    @pl.kernel(
        out_type=(
            jax.ShapeDtypeStruct((alloc_pad,), jnp.int32),
            jax.ShapeDtypeStruct((alloc_pad,), jnp.int32),
        ),
        mesh=mesh,
        scratch_types=dict(
            ts_v=pltpu.VMEM((t_pad,), jnp.int32),
            te_v=pltpu.VMEM((t_pad,), jnp.int32),
            lut_v=pltpu.VMEM((t_pad,), jnp.int32),
            ar_v=pltpu.VMEM((blk,), jnp.int32),
            src_v=pltpu.VMEM((blk,), jnp.int32),
            tmp_v=pltpu.VMEM((blk + 8,), jnp.int32),
            tk_v=pltpu.VMEM((blk,), jnp.int32),
            fid_v=pltpu.VMEM((blk,), jnp.int32),
            tail_v=pltpu.VMEM((blk_tail,), jnp.int32),
            bt0_v=pltpu.VMEM((8,), jnp.int32),
            bt1_v=pltpu.VMEM((8,), jnp.int32),
            pc_v=pltpu.VMEM((8,), jnp.int32),
            sem=pltpu.SemaphoreType.DMA,
        ),
        name="splatax_sc_isect_tight_gather",
    )
    def _tight_kern(
        sf_hbm,
        ts_hbm,
        te_hbm,
        lut_hbm,
        ar_hbm,
        bt0_hbm,
        bt1_hbm,
        pc_hbm,
        out_tk,
        out_fid,
        ts_v,
        te_v,
        lut_v,
        ar_v,
        src_v,
        tmp_v,
        tk_v,
        fid_v,
        tail_v,
        bt0_v,
        bt1_v,
        pc_v,
        sem,
    ):
        wid = jax.lax.axis_index("core") * mesh.num_subcores + jax.lax.axis_index("subcore")
        c0 = pltpu.async_copy(ts_hbm, ts_v, sem)
        c1 = pltpu.async_copy(te_hbm, te_v, sem)
        c2 = pltpu.async_copy(lut_hbm, lut_v, sem)
        c3 = pltpu.async_copy(ar_hbm, ar_v, sem)
        c4 = pltpu.async_copy(pc_hbm, pc_v, sem)
        c0.wait()
        c1.wait()
        c2.wait()
        c3.wait()
        c4.wait()
        pc_s = pc_v[...][0]
        n_act_b = (pc_s + jnp.int32(blk - 1)) // jnp.int32(blk)

        @plsc.parallel_loop(wid, n_act_b, n_workers)
        def _(b):
            base_slot = b * jnp.int32(blk)
            sl = pl.ds(base_slot, blk)
            b_al = b & jnp.int32(-8)
            r0 = pltpu.async_copy(bt0_hbm.at[pl.ds(b_al, 8)], bt0_v, sem)
            r1 = pltpu.async_copy(bt1_hbm.at[pl.ds(b_al, 8)], bt1_v, sem)
            r0.wait()
            r1.wait()
            b_off = jnp.full((8,), b - b_al, dtype=jnp.int32)
            t0_v = plsc.load_gather(bt0_v, [b_off])
            t1_v = plsc.load_gather(bt1_v, [b_off])
            t0_s = t0_v[0]
            t1_s = t1_v[0]

            def do_single_tile():
                ts_s = plsc.load_gather(ts_v, [t0_v])[0]
                tk_s = plsc.load_gather(lut_v, [t0_v])[0] if multi_img else t0_s
                t_off = t0_s * jnp.int32(r_buf)
                k0 = base_slot - ts_s
                src0 = t_off + k0
                src_al = src0 & jnp.int32(-8)
                sh = src0 - src_al
                can_contig = (
                    (k0 >= jnp.int32(0))
                    & ((k0 + jnp.int32(blk)) <= jnp.int32(r_buf))
                    & ((src_al + jnp.int32(blk + 8)) <= jnp.int32(sf_len))
                )

                def _contig_read():
                    pltpu.async_copy(sf_hbm.at[pl.ds(src_al, blk + 8)], tmp_v, sem).wait()

                    def _g8(i, _):
                        s8 = pl.ds(i * 8, 8)
                        ar8 = ar_v[s8]
                        slots8 = base_slot + ar8
                        valid8 = slots8 < pc_s
                        raw8 = plsc.load_gather(tmp_v, [sh + ar8])
                        fid_v[s8] = jnp.where(valid8, raw8, jnp.int32(-1))
                        tk_v[s8] = jnp.where(valid8, tk_s, jnp.int32(-1))
                        return None

                    jax.lax.fori_loop(0, blk // 8, _g8, None)

                def _indirect_read():
                    def _f8(i, _):
                        s8 = pl.ds(i * 8, 8)
                        slots8 = base_slot + ar_v[s8]
                        valid8 = slots8 < pc_s
                        k8 = slots8 - ts_s
                        ok8 = valid8 & (k8 >= 0) & (k8 < jnp.int32(r_buf))
                        src_v[s8] = jnp.where(ok8, t_off + k8, jnp.int32(sf_len))
                        tk_v[s8] = jnp.where(valid8, tk_s, jnp.int32(-1))
                        return None

                    jax.lax.fori_loop(0, blk // 8, _f8, None)
                    fid_v[...] = jnp.full((blk,), -1, jnp.int32)
                    pltpu.async_copy(
                        sf_hbm.at[plsc.Indices(src_v, ignored_value=sf_len)], fid_v, sem
                    ).wait()

                jax.lax.cond(can_contig, _contig_read, _indirect_read)

            def do_multi_tile():
                hi_init = jnp.minimum(t1_s + jnp.int32(1), jnp.int32(total_tiles))
                span_init = jnp.maximum(hi_init - t0_s, jnp.int32(1))

                def _f8(i, _):
                    s8 = pl.ds(i * 8, 8)
                    slots8 = base_slot + ar_v[s8]
                    lo8 = jnp.full((8,), t0_s, dtype=jnp.int32)
                    hi8 = jnp.full((8,), hi_init, dtype=jnp.int32)

                    def bcond(state):
                        _, _, rem = state
                        return rem > jnp.int32(0)

                    def bstep(state):
                        lo, hi, rem = state
                        act = lo < hi
                        m = (lo + hi) >> jnp.int32(1)
                        e = plsc.load_gather(te_v, [jnp.minimum(m, jnp.int32(t_pad - 1))])
                        go_r = act & (e <= slots8)
                        go_l = act & (~go_r)
                        return (
                            jnp.where(go_r, m + jnp.int32(1), lo),
                            jnp.where(go_l, m, hi),
                            rem >> jnp.int32(1),
                        )

                    lo8, _, _ = jax.lax.while_loop(bcond, bstep, (lo8, hi8, span_init))
                    valid8 = slots8 < pc_s
                    t8 = jnp.minimum(lo8, jnp.int32(total_tiles - 1))
                    ts8 = plsc.load_gather(ts_v, [t8], mask=valid8)
                    tk8 = plsc.load_gather(lut_v, [t8], mask=valid8) if multi_img else t8
                    k8 = slots8 - ts8
                    ok8 = valid8 & (k8 >= 0) & (k8 < jnp.int32(r_buf))
                    src_v[s8] = jnp.where(ok8, t8 * jnp.int32(r_buf) + k8, jnp.int32(sf_len))
                    tk_v[s8] = jnp.where(valid8, tk8, jnp.int32(-1))
                    return None

                jax.lax.fori_loop(0, blk // 8, _f8, None)
                fid_v[...] = jnp.full((blk,), -1, jnp.int32)
                pltpu.async_copy(
                    sf_hbm.at[plsc.Indices(src_v, ignored_value=sf_len)], fid_v, sem
                ).wait()

            jax.lax.cond(t0_s == t1_s, do_single_tile, do_multi_tile)
            w0 = pltpu.async_copy(tk_v, out_tk.at[sl], sem)
            w1 = pltpu.async_copy(fid_v, out_fid.at[sl], sem)
            w0.wait()
            w1.wait()

        # Fill inactive tail blocks with exact sentinels (0xFFFFFFFF / -1) unless skip_tail=True.
        if not skip_tail:
            tk_v[...] = jnp.full((blk,), -1, jnp.int32)
            b_tail_al = jnp.minimum(
                ((n_act_b + jnp.int32(7)) // jnp.int32(8)) * jnp.int32(8), jnp.int32(n_tot_b)
            )

            @plsc.parallel_loop(n_act_b + wid, b_tail_al, n_workers)
            def _(b):
                sl = pl.ds(b * blk, blk)
                w0 = pltpu.async_copy(tk_v, out_tk.at[sl], sem)
                w1 = pltpu.async_copy(tk_v, out_fid.at[sl], sem)
                w0.wait()
                w1.wait()

            n_big_start = b_tail_al // jnp.int32(8)
            n_big_end = jnp.int32(n_tot_b // 8)
            tail_v[...] = jnp.full((blk_tail,), -1, jnp.int32)

            @plsc.parallel_loop(n_big_start + wid, n_big_end, n_workers)
            def _(tb_i):
                sl = pl.ds(tb_i * blk_tail, blk_tail)
                w0 = pltpu.async_copy(tail_v, out_tk.at[sl], sem)
                w1 = pltpu.async_copy(tail_v, out_fid.at[sl], sem)
                w0.wait()
                w1.wait()

            b_rem_start = jnp.maximum(b_tail_al, n_big_end * jnp.int32(8))

            @plsc.parallel_loop(b_rem_start + wid, n_tot_b, n_workers)
            def _(b):
                sl = pl.ds(b * blk, blk)
                w0 = pltpu.async_copy(tk_v, out_tk.at[sl], sem)
                w1 = pltpu.async_copy(tk_v, out_fid.at[sl], sem)
                w0.wait()
                w1.wait()

    o_tk_i32, o_fid_raw = _tight_kern(
        sf_1d, t_starts_p, t_ends_p, tk_lut_p, ar_blk_in, blk_t0, blk_t1, pc_8
    )
    sorted_tk = jax.lax.bitcast_convert_type(o_tk_i32[:alloc], jnp.uint32)
    sorted_fid = o_fid_raw[:alloc]
    return sorted_tk, sorted_fid, pc_eff


def tpu_interpret_enabled() -> bool:
    """Return True when CPU interpret-mode emulation of Mosaic TPU kernels is opted in."""
    return os.environ.get("SPLATAX_TPU_INTERPRET", "").lower() in ("1", "true", "yes")


def use_tpu_interpret() -> bool:
    """Whether ``pallas_tpu_call`` should run through ``pltpu.InterpretParams``."""
    return jax.default_backend() != "tpu" and tpu_interpret_enabled()


def use_tpu_bf16() -> bool:
    """Return True when BF16 (BFP16) TPU VPU/MXU fast-path kernels are enabled."""
    return os.environ.get("SPLATAX_TPU_BF16", "").lower() in ("1", "true", "yes")


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def align_up(n: int, multiple: int) -> int:
    return ((n + multiple - 1) // multiple) * multiple


def pad_axis(x: Array, axis: int, target: int, value: float | int = 0) -> Array:
    """Pad ``x`` on the right of ``axis`` up to ``target`` (no-op if already ``target``)."""
    cur = int(x.shape[axis])
    if cur == target:
        return x
    if cur > target:
        raise ValueError(f"Cannot pad axis {axis} of length {cur} to smaller target {target}")
    pad_width = [(0, 0)] * x.ndim
    pad_width[axis] = (0, target - cur)
    return jnp.pad(x, pad_width, constant_values=jnp.asarray(value, dtype=x.dtype))


def pallas_tpu_call(
    kernel: Callable[..., Any],
    *,
    out_shape: Any,
    grid_spec: pltpu.PrefetchScalarGridSpec | None = None,
    grid: Sequence[int] | None = None,
    in_specs: Any = pl.no_block_spec,
    out_specs: Any = pl.no_block_spec,
    scratch_shapes: Any = (),
    dimension_semantics: Sequence[str] | None = None,
    vmem_limit_bytes: int | None = None,
    name: str | None = None,
) -> Callable[..., Any]:
    """Build a Mosaic TPU ``pallas_call`` with automatic interpret-mode support on non-TPU hosts."""
    interpret: Any = pltpu.InterpretParams() if use_tpu_interpret() else False
    compiler_params = pltpu.CompilerParams(
        dimension_semantics=tuple(dimension_semantics) if dimension_semantics is not None else None,
        vmem_limit_bytes=vmem_limit_bytes,
    )
    kwargs: dict[str, Any] = {
        "out_shape": out_shape,
        "compiler_params": compiler_params,
        "interpret": interpret,
    }
    if name is not None:
        kwargs["name"] = name
    if grid_spec is not None:
        kwargs["grid_spec"] = grid_spec
    else:
        if grid is not None:
            kwargs["grid"] = tuple(grid)
        kwargs["in_specs"] = in_specs
        kwargs["out_specs"] = out_specs
        if scratch_shapes:
            kwargs["scratch_shapes"] = scratch_shapes
    return pl.pallas_call(kernel, **kwargs)


def prefix_prod_axis0(x: Array) -> tuple[Array, Array]:
    """Hillis-Steele parallel prefix product along axis 0 for a 2D VMEM tile ``[N, M]``.

    Uses sublane ``pltpu.roll`` for strides < 8 and sublane-aligned ``concatenate`` slicing for
    strides >= 8 so Mosaic TPU lowers purely to vertical VPU operations with zero cross-lane
    shuffles, reduced VPU FLOPs, and exact FP32 arithmetic.

    Returns:
        ``(excl_prod, inc_prod)``, each of shape ``[N, M]``.
    """
    n = int(x.shape[0])
    idx = jnp.arange(n, dtype=jnp.int32)[:, None]
    ones = jnp.ones_like(x)
    p = x
    step = 1
    while step < n:
        if step >= TPU_SUBLANES and (n % TPU_SUBLANES) == 0:
            p = jnp.concatenate([p[:step, :], p[step:, :] * p[: n - step, :]], axis=0)
        else:
            shifted = jnp.where(idx >= step, pltpu.roll(p, step, axis=0), ones)
            p = p * shifted
        step *= 2
    excl = jnp.where(idx > 0, pltpu.roll(p, 1, axis=0), ones)
    return excl, p


def suffix_prod_axis0(x: Array) -> Array:
    """Hillis-Steele inclusive suffix product along axis 0 for a 2D VMEM tile ``[N, M]``.

    ``out[k, :] = prod_{j=k}^{N-1} x[j, :]``.
    """
    n = int(x.shape[0])
    idx = jnp.arange(n, dtype=jnp.int32)[:, None]
    ones = jnp.ones_like(x)
    p = x
    step = 1
    while step < n:
        if step >= TPU_SUBLANES and (n % TPU_SUBLANES) == 0:
            p = jnp.concatenate([p[: n - step, :] * p[step:, :], p[n - step :, :]], axis=0)
        else:
            shifted = jnp.where(idx < n - step, pltpu.roll(p, n - step, axis=0), ones)
            p = p * shifted
        step *= 2
    return p


def suffix_excl_sum_axis0(x: Array) -> tuple[Array, Array]:
    """Hillis-Steele exclusive suffix sum along axis 0 for a 2D VMEM tile ``[N, M]``.

    Returns:
        ``(excl_suffix_sum, total_sum_row0)`` where ``excl_suffix_sum[k, :] = sum_{j=k+1}^{N-1} x[j, :]``
        and ``total_sum_row0`` has shape ``[1, M]`` holding ``sum_{j=0}^{N-1} x[j, :]``.
    """
    n = int(x.shape[0])
    idx = jnp.arange(n, dtype=jnp.int32)[:, None]
    zeros = jnp.zeros_like(x)
    s = x
    step = 1
    while step < n:
        if step >= TPU_SUBLANES and (n % TPU_SUBLANES) == 0:
            s = jnp.concatenate([s[: n - step, :] + s[step:, :], s[n - step :, :]], axis=0)
        else:
            shifted = jnp.where(idx < n - step, pltpu.roll(s, n - step, axis=0), zeros)
            s = s + shifted
        step *= 2
    excl = jnp.where(idx < n - 1, pltpu.roll(s, n - 1, axis=0), zeros)
    return excl, s[0:1, :]
