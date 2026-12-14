# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic TPU 3DGS tile-based rasterizer (forward + custom VJP backward).

Architecture for TPU v5e / v6e (Trillium):
- Packs per-tile sorted intersections into tile-aligned chunks of ``B_G = 128`` Gaussians using
  O(T + max_chunks) difference-array expansion and TPU SparseCore direct SoA DMA gather (zero
  intermediate transpose, zero work on inactive tail chunks).
- For ``D <= 8`` (all RGB / RGBA / RGBD scenes), fuses geometry (8 rows) and colors (8 rows) into
  a single ``(max_chunks, 16, 128)`` HBM tile buffer—halving DMA descriptors in both forward and
  backward—and uses exact VPU 3-channel reductions for ``D == 3`` instead of 8-row MXU matmuls.
- For ``8 < D <= 64``, uses the general 2-buffer ``(8, 128)`` + ``(D_pad8, 128)`` MXU path.
- Inside each TensorCore tile program (``grid=(T,)``), processes 64-Gaussian sub-chunks over all
  ``P_pad`` pixels (``256`` for ``tile_size=16``, ``128`` for ``tile_size=8``) in ``(64, P_pad)``
  VPU layout with double-buffered async DMA, vertical Hillis-Steele ``pltpu.roll`` prefix/suffix
  scans, and per-sub-chunk early exit.
- Outside the backward kernel, accumulates per-chunk gradients via TPU SparseCore ``VMEM_SHARED``
  (``spmem``) atomic ``add=True`` DMA with ``blk_chunks=8`` (1024 slots/DMA, ~34x faster than XLA
  scatter-add on TPU v6e, skipping all inactive tail chunks), with automatic 2 MiB N-tiling for
  million-Gaussian scenes and deterministic sorted ``segment_sum`` when ``deterministic=True``.
"""

from __future__ import annotations

import functools
import math
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ..._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ..._math import _normalize_backgrounds, _normalize_tile_masks
from .._vma import vary_outputs, vma_bwd, vma_fwd
from ._common import (
    TPU_LANES,
    TPU_SUBLANES,
    align_up,
    expand_segment_ids_diff,
    has_tpu_sparsecore,
    pad_axis,
    pallas_tpu_call,
    pl,
    plsc,
    pltpu,
    prefix_prod_axis0,
    sc_gather_channels_spmem_db,
    sc_gather_multi_1d,
    sc_gather_soa_chunks,
    sc_scatter_add_multi_1d_chunks,
    suffix_excl_sum_axis0,
    suffix_prod_axis0,
    use_tpu_bf16,
    use_tpu_interpret,
)

# HBM chunk size matches TPU's 128-lane VPU width; Bulk 2 MiB window size (256 chunks = 2 MiB)
# eliminates per-chunk 8 KB DMA launch overhead on TPU v5e/v6e while fitting cleanly in VMEM.
_CHUNK_G: int = TPU_LANES  # 128
_SUB_G: int = 64
_BULK_W_C: int = 256


def _tile_pixel_pad(tile_size: int) -> int:
    p = tile_size * tile_size
    if p <= TPU_LANES:
        return TPU_LANES
    if p <= 2 * TPU_LANES:
        return 2 * TPU_LANES
    raise ValueError(f"rasterize_3dgs_tpu supports tile_size <= 16, got {tile_size}")


def _compute_chunk_fids(
    isect_offsets: Array,  # [n_imgs, TH, TW]
    flatten_ids: Array,  # [n_isects]
    masks: Array | None,  # [n_imgs, TH, TW] bool or None
    pair_count: Array | None,
    m_total: int,
    *,
    active_only: bool = False,
) -> tuple[Array, Array, Array]:
    """Build ``(chunk_starts [T], chunk_ends [T], packed_fids [max_chunks, 128])``."""
    n_imgs, th, tw = isect_offsets.shape
    t_total = n_imgs * th * tw
    n_isects = int(flatten_ids.shape[0])

    offsets_flat = isect_offsets.reshape(t_total).astype(jnp.int32)
    n_eff = (
        jnp.int32(n_isects)
        if pair_count is None
        else jnp.minimum(pair_count.reshape(()).astype(jnp.int32), jnp.int32(n_isects))
    )
    tile_starts = jnp.minimum(offsets_flat, n_eff)
    tile_ends = jnp.concatenate([tile_starts[1:], n_eff.reshape(1)])
    if masks is not None:
        tile_ends = jnp.where(masks.reshape(t_total), tile_ends, tile_starts)
    tile_lens = jnp.maximum(tile_ends - tile_starts, jnp.int32(0))
    tile_chunks = (tile_lens + jnp.int32(_CHUNK_G - 1)) // jnp.int32(_CHUNK_G)
    chunk_ends = jnp.cumsum(tile_chunks, dtype=jnp.int32)
    chunk_starts = chunk_ends - tile_chunks

    # Mathematical upper bound: sum_t ceil(L_t / 128) <= floor(sum_t L_t / 128) + T.
    # Align to 256 chunks (2 MiB window) when large so Bulk rasterizer reshapes with zero HBM copy,
    # and always at least 8 for SparseCore blk_chunks=8 scatter-add and active deinterleave.
    raw_max_chunks = max(n_isects // _CHUNK_G + t_total, 1)
    mc_align = _BULK_W_C if (not use_tpu_interpret() and raw_max_chunks >= _BULK_W_C) else 8
    max_chunks = align_up(raw_max_chunks, mc_align)

    owner_tile, in_active_chunk = expand_segment_ids_diff(
        chunk_starts, chunk_ends, tile_chunks, max_chunks
    )
    safe_tile = jnp.minimum(owner_tile, jnp.int32(t_total - 1))

    if active_only and has_tpu_sparsecore() and 0 < t_total <= 16384 and max_chunks >= 2048:
        mesh = plsc.VectorSubcoreMesh(core_axis_name="core", subcore_axis_name="subcore")
        n_workers = mesh.num_cores * mesh.num_subcores
        t_pad = align_up(t_total, TPU_LANES)
        ts_p = pad_axis(tile_starts, 0, t_pad, 0)
        te_p = pad_axis(tile_ends, 0, t_pad, 0)
        cs_p = pad_axis(chunk_starts, 0, t_pad, 0)
        ar128_in = jnp.arange(_CHUNK_G, dtype=jnp.int32)
        act_c = chunk_ends[-1]
        act_8 = jnp.broadcast_to(act_c.reshape(1), (8,))
        ot_pad = pad_axis(safe_tile, 0, align_up(max_chunks, 8), 0)

        @pl.kernel(
            out_type=jax.ShapeDtypeStruct((max_chunks, _CHUNK_G), jnp.int32),
            mesh=mesh,
            scratch_types=dict(
                ts_v=pltpu.VMEM((t_pad,), jnp.int32),
                te_v=pltpu.VMEM((t_pad,), jnp.int32),
                cs_v=pltpu.VMEM((t_pad,), jnp.int32),
                ar_v=pltpu.VMEM((_CHUNK_G,), jnp.int32),
                ot_v=pltpu.VMEM((8,), jnp.int32),
                src_v=pltpu.VMEM((_CHUNK_G,), jnp.int32),
                tmp_v=pltpu.VMEM((_CHUNK_G + 8,), jnp.int32),
                fid_v=pltpu.VMEM((_CHUNK_G,), jnp.int32),
                act_v=pltpu.VMEM((8,), jnp.int32),
                sem=pltpu.SemaphoreType.DMA,
            ),
            name="splatax_sc_compute_chunk_fids",
        )
        def _cfid_kern(
            fids_hbm,
            ot_hbm,
            ts_hbm,
            te_hbm,
            cs_hbm,
            ar_hbm,
            act_hbm,
            out_hbm,
            ts_v,
            te_v,
            cs_v,
            ar_v,
            ot_v,
            src_v,
            tmp_v,
            fid_v,
            act_v,
            sem,
        ):
            wid = jax.lax.axis_index("core") * mesh.num_subcores + jax.lax.axis_index("subcore")
            c0 = pltpu.async_copy(ts_hbm, ts_v, sem)
            c1 = pltpu.async_copy(te_hbm, te_v, sem)
            c2 = pltpu.async_copy(cs_hbm, cs_v, sem)
            c3 = pltpu.async_copy(ar_hbm, ar_v, sem)
            c4 = pltpu.async_copy(act_hbm, act_v, sem)
            c0.wait()
            c1.wait()
            c2.wait()
            c3.wait()
            c4.wait()
            n_act_c = act_v[...][0]
            # Pad the trailing 0..7 chunks of the last blk_chunks=8 scatter group with m_total.
            n_act_pad8 = ((n_act_c + jnp.int32(7)) // jnp.int32(8)) * jnp.int32(8)

            @plsc.parallel_loop(wid, n_act_pad8, n_workers)
            def _(c):
                def _active():
                    c_al = c & jnp.int32(-8)
                    pltpu.async_copy(ot_hbm.at[pl.ds(c_al, 8)], ot_v, sem).wait()
                    t_vec = plsc.load_gather(ot_v, [jnp.full((8,), c - c_al, dtype=jnp.int32)])
                    ts_s = plsc.load_gather(ts_v, [t_vec])[0]
                    te_s = plsc.load_gather(te_v, [t_vec])[0]
                    cs_s = plsc.load_gather(cs_v, [t_vec])[0]
                    base = ts_s + (c - cs_s) * jnp.int32(_CHUNK_G)
                    base_al = base & jnp.int32(-8)
                    sh = base - base_al
                    can_contig = (base_al >= jnp.int32(0)) & (
                        (base_al + jnp.int32(_CHUNK_G + 8)) <= jnp.int32(n_isects)
                    )

                    def _contig_read():
                        pltpu.async_copy(
                            fids_hbm.at[pl.ds(base_al, _CHUNK_G + 8)], tmp_v, sem
                        ).wait()

                        def _g8(i, _):
                            s8 = pl.ds(i * 8, 8)
                            off8 = ar_v[s8]
                            raw8 = plsc.load_gather(tmp_v, [sh + off8])
                            in_t = (base + off8) < te_s
                            fid_v[s8] = jnp.where(
                                in_t & (raw8 >= jnp.int32(0)), raw8, jnp.int32(m_total)
                            )
                            return None

                        jax.lax.fori_loop(0, _CHUNK_G // 8, _g8, None)

                    def _indirect_read():
                        src = base + ar_v[...]
                        in_t = src < te_s
                        src_v[...] = jnp.where(in_t, src, jnp.int32(n_isects))
                        fid_v[...] = jnp.full((_CHUNK_G,), m_total, dtype=jnp.int32)
                        pltpu.async_copy(
                            fids_hbm.at[plsc.Indices(src_v, ignored_value=n_isects)], fid_v, sem
                        ).wait()
                        raw = fid_v[...]
                        fid_v[...] = jnp.where(
                            in_t & (raw >= jnp.int32(0)), raw, jnp.int32(m_total)
                        )

                    jax.lax.cond(can_contig, _contig_read, _indirect_read)
                    pltpu.async_copy(fid_v, out_hbm.at[c], sem).wait()

                def _pad():
                    fid_v[...] = jnp.full((_CHUNK_G,), m_total, dtype=jnp.int32)
                    pltpu.async_copy(fid_v, out_hbm.at[c], sem).wait()

                jax.lax.cond(c < n_act_c, _active, _pad)

        packed_fids = _cfid_kern(
            flatten_ids.astype(jnp.int32), ot_pad, ts_p, te_p, cs_p, ar128_in, act_8
        )
        return chunk_starts, chunk_ends, packed_fids

    chunk_idx = jnp.arange(max_chunks, dtype=jnp.int32)
    local_chunk = chunk_idx - chunk_starts[safe_tile]
    local_k = (
        local_chunk[:, None] * jnp.int32(_CHUNK_G)
        + jnp.arange(_CHUNK_G, dtype=jnp.int32)[None, :]
    )
    src_idx = tile_starts[safe_tile][:, None] + local_k
    in_tile = in_active_chunk[:, None] & (src_idx < tile_ends[safe_tile][:, None])
    safe_src = jnp.where(in_tile, src_idx, jnp.int32(n_isects))
    active_slots = chunk_ends[-1] * jnp.int32(_CHUNK_G)
    (raw_fid_1d,) = sc_gather_multi_1d(
        (flatten_ids.astype(jnp.int32),),
        safe_src.reshape(-1),
        n_isects,
        active_count=active_slots,
    )
    raw_fid = raw_fid_1d.reshape(max_chunks, _CHUNK_G)
    slot_valid = in_tile & (raw_fid >= jnp.int32(0))
    packed_fids = jnp.where(slot_valid, raw_fid, jnp.int32(m_total))  # [max_chunks, 128]
    return chunk_starts, chunk_ends, packed_fids


def _interleave_active_chunks_tpu(
    src_channels: Sequence[Array],  # K arrays of [max_chunks, 128] float32 (max_chunks % 8 == 0)
    active_chunks: Array,  # scalar int32
    dst_rows: tuple[int, ...],
    *,
    out_rows: int = 16,
) -> Array:
    """Pack ``K`` channel-outer ``[max_chunks, 128]`` arrays into ``[max_chunks, out_rows, 128]``.

    Streams double-buffered 64-chunk blocks touching only ``[0, active_chunks)`` near peak HBM
    bandwidth while repacking 8 chunks at a time inside VREGs (zero VREG spills).
    """
    max_chunks = int(src_channels[0].shape[0])
    if not use_tpu_interpret() and max_chunks >= 256 and (max_chunks % 256) == 0:
        blk_c = 256
    elif not use_tpu_interpret() and max_chunks >= 64 and (max_chunks % 64) == 0:
        blk_c = 64
    else:
        blk_c = 8
    n_in = len(src_channels)
    row_to_idx = {r: k for k, r in enumerate(dst_rows)}
    act_1 = active_chunks.reshape(1).astype(jnp.int32)
    u_blk = TPU_SUBLANES

    def kernel(act_smem, *rest):
        in_refs = rest[:n_in]
        out_ref = rest[n_in]
        in_vm, out_vm, sems = rest[n_in + 1], rest[n_in + 2], rest[n_in + 3]
        n_act_b = (act_smem[0] + jnp.int32(blk_c - 1)) // jnp.int32(blk_c)
        z_u = jnp.zeros((u_blk, _CHUNK_G), dtype=jnp.float32)

        def _sr(b, slot):
            rs = sems.at[slot]
            sl = pl.ds(b * blk_c, blk_c)
            for k in range(n_in):
                pltpu.make_async_copy(in_refs[k].at[sl], in_vm.at[slot, k], rs).start()

        def _wr(b, slot):
            rs = sems.at[slot]
            sl = pl.ds(b * blk_c, blk_c)
            for k in range(n_in):
                pltpu.make_async_copy(in_refs[k].at[sl], in_vm.at[slot, k], rs).wait()

        def _sw(b, slot):
            pltpu.make_async_copy(
                out_vm.at[slot],
                out_ref.at[pl.ds(b * blk_c, blk_c)],
                sems.at[jnp.int32(2) + slot],
            ).start()

        def _ww(b, slot):
            pltpu.make_async_copy(
                out_vm.at[slot],
                out_ref.at[pl.ds(b * blk_c, blk_c)],
                sems.at[jnp.int32(2) + slot],
            ).wait()

        def _run():
            _sr(jnp.int32(0), jnp.int32(0))

            def _body(b, _):
                slot = b & jnp.int32(1)
                nxt = jnp.int32(1) - slot
                _wr(b, slot)
                jax.lax.cond(
                    (b + jnp.int32(1)) < n_act_b,
                    lambda: _sr(b + jnp.int32(1), nxt),
                    lambda: None,
                )
                jax.lax.cond(
                    b >= jnp.int32(2),
                    lambda: _ww(b - jnp.int32(2), slot),
                    lambda: None,
                )

                def _pack_u(i, _):
                    sl_u = pl.ds(i * u_blk, u_blk)
                    rows = [
                        in_vm.at[slot, row_to_idx[r], sl_u][...] if r in row_to_idx else z_u
                        for r in range(out_rows)
                    ]
                    out_vm.at[slot, sl_u][...] = jnp.stack(rows, axis=1)
                    return None

                jax.lax.fori_loop(0, blk_c // u_blk, _pack_u, None)
                _sw(b, slot)
                return None

            jax.lax.fori_loop(0, n_act_b, _body, None)
            last_b = n_act_b - jnp.int32(1)
            _ww(last_b, last_b & jnp.int32(1))
            jax.lax.cond(
                n_act_b >= jnp.int32(2),
                lambda: _ww(n_act_b - jnp.int32(2), (n_act_b - jnp.int32(2)) & jnp.int32(1)),
                lambda: None,
            )

        jax.lax.cond(n_act_b > jnp.int32(0), _run, lambda: None)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(1,),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * n_in,
        out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        scratch_shapes=[
            pltpu.VMEM((2, n_in, blk_c, _CHUNK_G), jnp.float32),
            pltpu.VMEM((2, blk_c, out_rows, _CHUNK_G), jnp.float32),
            pltpu.SemaphoreType.DMA((4,)),
        ],
    )
    (out_hbm,) = pallas_tpu_call(
        kernel,
        out_shape=(jax.ShapeDtypeStruct((max_chunks, out_rows, _CHUNK_G), jnp.float32),),
        grid_spec=grid_spec,
        dimension_semantics=("arbitrary",),
        name=f"splatax_interleave_active_{n_in}ch",
    )(act_1, *src_channels)
    return out_hbm


def _pack_tile_chunks_fused(
    means2d: Array,  # [M, 2]
    conics: Array,  # [M, 3]
    colors: Array,  # [M, D] (D <= 8)
    opacities: Array,  # [M]
    isect_offsets: Array,  # [n_imgs, TH, TW]
    flatten_ids: Array,  # [n_isects]
    masks: Array | None,
    pair_count: Array | None,
    *,
    active_only_fids: bool = False,
    prepacked_chunks: tuple[Array, Array, Array] | None = None,
    allow_channel_outer: bool = False,
) -> tuple[Array | tuple[tuple[Array, ...], tuple[int, ...]], Array, Array, Array]:
    """Pack per-tile intersections into a fused ``(max_chunks, 16, 128)`` HBM buffer (or channel-outer tuple)."""
    m_total = int(means2d.shape[0])
    d_dim = int(colors.shape[-1])
    if prepacked_chunks is not None:
        chunk_starts, chunk_ends, packed_fids = prepacked_chunks
    else:
        chunk_starts, chunk_ends, packed_fids = _compute_chunk_fids(
            isect_offsets, flatten_ids, masks, pair_count, m_total, active_only=active_only_fids
        )
    active_chunks = chunk_ends[-1]

    if has_tpu_sparsecore():
        channels = [
            means2d[:, 0],
            means2d[:, 1],
            conics[:, 0],
            conics[:, 1],
            conics[:, 2],
            opacities,
            *[colors[:, c] for c in range(d_dim)],
        ]
        dst_rows = (0, 1, 2, 3, 4, 5, *(8 + c for c in range(d_dim)))
        max_chunks = int(packed_fids.shape[0])
        n_sp_pad = align_up(max(m_total, 1024), 1024)
        if n_sp_pad <= 786_432 and max_chunks >= 512 and (max_chunks % 8) == 0:
            ch_list, sval_2d = sc_gather_channels_spmem_db(
                channels, packed_fids, active_chunks, m_total, emit_valid=True
            )
            assert sval_2d is not None
            ch_all = (*ch_list, sval_2d)
            dst_all = (*dst_rows, 6)
            if allow_channel_outer:
                return (ch_all, dst_all), chunk_starts, chunk_ends, packed_fids
            fused_hbm = _interleave_active_chunks_tpu(
                ch_all,
                active_chunks,
                dst_all,
                out_rows=16,
            )
            return fused_hbm, chunk_starts, chunk_ends, packed_fids
        fused_hbm = sc_gather_soa_chunks(
            channels,
            packed_fids,
            active_chunks,
            m_total,
            out_rows=16,
            dst_rows=dst_rows,
            valid_row=6,
        )
        return fused_hbm, chunk_starts, chunk_ends, packed_fids

    max_chunks = int(packed_fids.shape[0])
    col_pad8 = pad_axis(colors, 1, TPU_SUBLANES, 0.0) if d_dim < TPU_SUBLANES else colors
    tbl = jnp.concatenate(
        [
            means2d,
            conics,
            opacities[:, None],
            jnp.ones((m_total, 1), dtype=jnp.float32),
            jnp.zeros((m_total, 1), dtype=jnp.float32),
            col_pad8,
        ],
        axis=1,
    )
    tbl = jnp.concatenate([tbl, jnp.zeros((1, 16), dtype=jnp.float32)], axis=0)
    gathered = tbl[packed_fids.reshape(-1)].reshape(max_chunks, _CHUNK_G, 16)
    fused_hbm = jnp.transpose(gathered, (0, 2, 1))
    return fused_hbm, chunk_starts, chunk_ends, packed_fids


def _pack_tile_chunks(
    means2d: Array,  # [M, 2]
    conics: Array,  # [M, 3]
    colors: Array,  # [M, D]
    opacities: Array,  # [M]
    isect_offsets: Array,  # [n_imgs, TH, TW]
    flatten_ids: Array,  # [n_isects]
    masks: Array | None,  # [n_imgs, TH, TW] bool or None
    pair_count: Array | None,
    *,
    active_only_fids: bool = False,
    prepacked_chunks: tuple[Array, Array, Array] | None = None,
) -> tuple[Array, Array, Array, Array, Array, int]:
    """Pack per-tile intersections into ``(max_chunks, 8, 128)`` geom and ``(max_chunks, D_pad8, 128)`` color tiles."""
    m_total = int(means2d.shape[0])
    d_dim = int(colors.shape[-1])
    d_pad8 = align_up(d_dim, TPU_SUBLANES)
    if prepacked_chunks is not None:
        chunk_starts, chunk_ends, packed_fids = prepacked_chunks
    else:
        chunk_starts, chunk_ends, packed_fids = _compute_chunk_fids(
            isect_offsets, flatten_ids, masks, pair_count, m_total, active_only=active_only_fids
        )
    active_chunks = chunk_ends[-1]

    if has_tpu_sparsecore():
        geom_hbm = sc_gather_soa_chunks(
            [means2d[:, 0], means2d[:, 1], conics[:, 0], conics[:, 1], conics[:, 2], opacities],
            packed_fids,
            active_chunks,
            m_total,
            out_rows=TPU_SUBLANES,
            dst_rows=[0, 1, 2, 3, 4, 5],
            valid_row=6,
        )
        col_hbm = sc_gather_soa_chunks(
            [colors[:, c] for c in range(d_dim)],
            packed_fids,
            active_chunks,
            m_total,
            out_rows=d_pad8,
            dst_rows=list(range(d_dim)),
            valid_row=None,
        )
        return geom_hbm, col_hbm, chunk_starts, chunk_ends, packed_fids, d_pad8

    max_chunks = int(packed_fids.shape[0])
    geom_tbl = jnp.concatenate(
        [
            means2d,
            conics,
            opacities[:, None],
            jnp.ones((m_total, 1), dtype=jnp.float32),
            jnp.zeros((m_total, 1), dtype=jnp.float32),
        ],
        axis=1,
    )
    geom_tbl = jnp.concatenate([geom_tbl, jnp.zeros((1, TPU_SUBLANES), dtype=jnp.float32)], axis=0)
    col_pad = pad_axis(colors, 1, d_pad8, 0.0) if d_pad8 > d_dim else colors
    col_tbl = jnp.concatenate([col_pad, jnp.zeros((1, d_pad8), dtype=jnp.float32)], axis=0)

    fids_flat = packed_fids.reshape(-1)
    geom_hbm = jnp.transpose(
        geom_tbl[fids_flat].reshape(max_chunks, _CHUNK_G, TPU_SUBLANES), (0, 2, 1)
    )
    col_hbm = jnp.transpose(
        col_tbl[fids_flat].reshape(max_chunks, _CHUNK_G, d_pad8), (0, 2, 1)
    )
    return geom_hbm, col_hbm, chunk_starts, chunk_ends, packed_fids, d_pad8


def _fwd_pallas_tpu_fused(
    fused_hbm: Array | tuple[tuple[Array, ...], tuple[int, ...]],  # [mc, 16, 128] or (ch_list, dst_rows)
    chunk_starts: Array,  # [T] int32
    chunk_ends: Array,  # [T] int32
    bg_hbm: Array,  # [n_imgs, 8] float32
    *,
    n_imgs: int,
    th: int,
    tw: int,
    image_width: int,
    image_height: int,
    tile_size: int,
    d_dim: int,
    has_bg: bool,
    need_lastk: bool = True,
    dot_precision: jax.lax.Precision = jax.lax.Precision.HIGHEST,
    use_bf16: bool = False,
    tile_lens: Array | None = None,
) -> tuple[Array, Array, Array | None]:
    """Bulk 2 MiB double-buffered PG-Hybrid Mosaic TPU forward kernel for ``D <= 8``.

    Supports direct channel-outer HBM window reads (skipping ``_interleave_active_chunks_tpu`` for
    forward-only inference) and optional Cholesky zero-cancellation native BF16 VPU geometry.
    """
    del d_dim
    t_total = n_imgs * th * tw
    tiles_per_img = th * tw
    p_cnt = tile_size * tile_size
    p_pad = _tile_pixel_pad(tile_size)

    is_ch_outer = isinstance(fused_hbm, tuple)
    if is_ch_outer:
        ch_inputs, ch_dst_rows = fused_hbm
        n_in_ch = len(ch_inputs)
        in_r2c = {r: k for k, r in enumerate(ch_dst_rows)}
        max_chunks = int(ch_inputs[0].shape[0])
    else:
        ch_inputs = ()
        in_r2c = {}
        n_in_ch = 1
        max_chunks = int(fused_hbm.shape[0])

    # Choose 2 MiB (256-chunk) streaming windows and 32-tile output batches on real TPU;
    # use small windows/batches for tiny unit tests or CPU interpret mode.
    w_c = (
        _BULK_W_C
        if (not use_tpu_interpret() and max_chunks >= _BULK_W_C and (max_chunks % _BULK_W_C) == 0)
        else 8
    )
    mc_win = align_up(max_chunks, w_c)
    n_wins = mc_win // w_c
    if is_ch_outer:
        in_hbm_args: tuple[Array, ...] = tuple(
            (pad_axis(c, 0, mc_win, 0.0) if mc_win > max_chunks else c).reshape(
                n_wins, w_c, _CHUNK_G
            )
            for c in ch_inputs
        )
    else:
        assert not isinstance(fused_hbm, tuple)
        in_hbm_args = (
            (pad_axis(fused_hbm, 0, mc_win, 0.0) if mc_win > max_chunks else fused_hbm).reshape(
                n_wins, w_c, 16, _CHUNK_G
            ),
        )

    tb = 32 if (not use_tpu_interpret() and t_total >= 32) else (4 if t_total >= 4 else 1)
    t_pad = align_up(t_total, tb)
    n_batches = t_pad // tb

    act_c = chunk_ends[-1]
    act_wins = jnp.minimum((act_c + jnp.int32(w_c - 1)) // jnp.int32(w_c), jnp.int32(n_wins))
    use_half64 = tile_lens is not None
    if t_pad > t_total:
        tail = jnp.full((t_pad - t_total,), act_c, dtype=jnp.int32)
        cs_pad = jnp.concatenate([chunk_starts, tail], axis=0)
        ce_pad = jnp.concatenate([chunk_ends, tail], axis=0)
        tl_pad = (
            jnp.concatenate(
                [tile_lens.reshape(-1), jnp.zeros((t_pad - t_total,), dtype=jnp.int32)], axis=0
            )
            if use_half64
            else None
        )
    else:
        cs_pad = chunk_starts
        ce_pad = chunk_ends
        tl_pad = tile_lens.reshape(-1) if use_half64 else None
    meta_in = act_wins.reshape(1)

    bg_tiled = jnp.broadcast_to(bg_hbm[:, :, None], (n_imgs, TPU_SUBLANES, TPU_LANES))

    def kernel(
        cs_smem,
        ce_smem,
        meta_smem,
        *rest,
    ):
        if use_half64:
            tl_smem = rest[0]
            rest = rest[1:]
        else:
            tl_smem = None
        in_refs = rest[:n_in_ch]
        bg_ref = rest[n_in_ch]
        tail_r = rest[n_in_ch + 1 :]
        if need_lastk:
            rgb_out_ref, state_out_ref, lastk_out_ref = tail_r[:3]
            sc_r = tail_r[3:]
        else:
            rgb_out_ref, state_out_ref = tail_r[:2]
            lastk_out_ref = None
            sc_r = tail_r[2:]
        if is_ch_outer:
            in_ch_vmem = sc_r[0]
            sc_r = sc_r[1:]
        else:
            in_ch_vmem = None
        if need_lastk:
            win_vmem, bg_vmem, rgb_b_vmem, state_b_vmem, lastk_b_vmem, sems = sc_r
        else:
            win_vmem, bg_vmem, rgb_b_vmem, state_b_vmem, sems = sc_r
            lastk_b_vmem = None
        n_act_w = meta_smem[0]
        p_idx = jnp.arange(p_pad, dtype=jnp.int32)
        local_y = p_idx // tile_size
        local_x = p_idx - local_y * tile_size
        chunk_ar128 = jnp.arange(_CHUNK_G, dtype=jnp.int32)[:, None]
        chunk_ar64 = jnp.arange(_SUB_G, dtype=jnp.int32)[:, None]
        z_row = jnp.zeros((p_pad,), dtype=jnp.float32)
        z_u = jnp.zeros((TPU_SUBLANES, _CHUNK_G), dtype=jnp.float32)
        if use_bf16:
            lx_bf = (local_x.astype(jnp.float32) + 0.5).astype(jnp.bfloat16)
            ly_bf = (local_y.astype(jnp.float32) + 0.5).astype(jnp.bfloat16)
            lx_b_bf = jnp.broadcast_to(lx_bf[:, None], (p_pad, _CHUNK_G))
            ly_b_bf = jnp.broadcast_to(ly_bf[:, None], (p_pad, _CHUNK_G))

        if is_ch_outer:

            def _start_win(w, slot):
                sem = sems.at[slot]
                for k in range(n_in_ch):
                    pltpu.make_async_copy(in_refs[k].at[w], in_ch_vmem.at[slot, k], sem).start()

            def _wait_win(w, slot):
                sem = sems.at[slot]
                for k in range(n_in_ch):
                    pltpu.make_async_copy(in_refs[k].at[w], in_ch_vmem.at[slot, k], sem).wait()

            def _repack_slot(slot):
                def _rb(i, _):
                    sl_u = pl.ds(i * TPU_SUBLANES, TPU_SUBLANES)
                    rows = [
                        in_ch_vmem.at[slot, in_r2c[r], sl_u][...] if r in in_r2c else z_u
                        for r in range(16)
                    ]
                    win_vmem.at[slot, sl_u][...] = jnp.stack(rows, axis=1)
                    return None

                jax.lax.fori_loop(0, w_c // TPU_SUBLANES, _rb, None)

        else:
            fused_win_ref = in_refs[0]

            def _start_win(w, slot):
                pltpu.make_async_copy(
                    fused_win_ref.at[w], win_vmem.at[slot], sems.at[slot]
                ).start()

            def _wait_win(w, slot):
                pltpu.make_async_copy(
                    fused_win_ref.at[w], win_vmem.at[slot], sems.at[slot]
                ).wait()

        def _ensure_win(w, in_state):
            r0, r1, i0, i1 = in_state
            slot = w & jnp.int32(1)
            nxt_slot = jnp.int32(1) - slot
            r_s = jnp.where(slot == 0, r0, r1)
            i_s = jnp.where(slot == 0, i0, i1)
            r_n = jnp.where(slot == 0, r1, r0)
            i_n = jnp.where(slot == 0, i1, i0)

            def _load_or_wait():
                def _do_wait():
                    _wait_win(w, slot)

                def _do_sync_load():
                    jax.lax.cond(
                        i_s >= jnp.int32(0),
                        lambda: _wait_win(i_s, slot),
                        lambda: None,
                    )
                    _start_win(w, slot)
                    _wait_win(w, slot)

                jax.lax.cond(i_s == w, _do_wait, _do_sync_load)
                if is_ch_outer:
                    _repack_slot(slot)
                return w, jnp.int32(-1)

            r_s, i_s = jax.lax.cond(
                r_s == w,
                lambda: (r_s, i_s),
                _load_or_wait,
            )

            w_nxt = w + jnp.int32(1)
            need_pf = (w_nxt < n_act_w) & (r_n != w_nxt) & (i_n != w_nxt)

            def _do_pf():
                jax.lax.cond(
                    i_n >= jnp.int32(0),
                    lambda: _wait_win(i_n, nxt_slot),
                    lambda: None,
                )
                _start_win(w_nxt, nxt_slot)
                return jnp.int32(-1), w_nxt

            r_n, i_n = jax.lax.cond(need_pf, _do_pf, lambda: (r_n, i_n))
            return (
                jnp.where(slot == 0, r_s, r_n),
                jnp.where(slot == 0, r_n, r_s),
                jnp.where(slot == 0, i_s, i_n),
                jnp.where(slot == 0, i_n, i_s),
            )

        def _start_out_batch(b, bslot):
            sem = sems.at[jnp.int32(2) + bslot]
            pltpu.make_async_copy(rgb_b_vmem.at[bslot], rgb_out_ref.at[b], sem).start()
            pltpu.make_async_copy(state_b_vmem.at[bslot], state_out_ref.at[b], sem).start()
            if need_lastk:
                pltpu.make_async_copy(lastk_b_vmem.at[bslot], lastk_out_ref.at[b], sem).start()

        def _wait_out_batch(b, bslot):
            sem = sems.at[jnp.int32(2) + bslot]
            pltpu.make_async_copy(rgb_b_vmem.at[bslot], rgb_out_ref.at[b], sem).wait()
            pltpu.make_async_copy(state_b_vmem.at[bslot], state_out_ref.at[b], sem).wait()
            if need_lastk:
                pltpu.make_async_copy(lastk_b_vmem.at[bslot], lastk_out_ref.at[b], sem).wait()

        def _batch_body(b, carry):
            in_state, cur_bg_img = carry
            bslot = b & jnp.int32(1)
            jax.lax.cond(
                b >= jnp.int32(2),
                lambda: _wait_out_batch(b - jnp.int32(2), bslot),
                lambda: None,
            )

            def _tile_body(j, t_carry):
                t_in_state, t_bg_img = t_carry
                tid = b * jnp.int32(tb) + j
                rgb_tile = rgb_b_vmem.at[bslot, j]
                state_tile = state_b_vmem.at[bslot, j]
                lastk_tile = lastk_b_vmem.at[bslot, j] if need_lastk else None

                def _do_real_tile():
                    c_start = cs_smem[tid]
                    c_end = ce_smem[tid]
                    tl_t = tl_smem[tid] if use_half64 else jnp.int32(0)

                    img_id = tid // tiles_per_img
                    rem = tid - img_id * tiles_per_img
                    ty = rem // tw
                    tx = rem - ty * tw

                    py = ty * tile_size + local_y
                    px = tx * tile_size + local_x
                    in_img = (p_idx < p_cnt) & (py < image_height) & (px < image_width)
                    px_f = px.astype(jnp.float32) + 0.5
                    py_f = py.astype(jnp.float32) + 0.5
                    tx0 = (tx * tile_size).astype(jnp.float32)
                    ty0 = (ty * tile_size).astype(jnp.float32)

                    rgb_init = jnp.zeros((TPU_SUBLANES, p_pad), dtype=jnp.float32)
                    t_init = jnp.ones((TPU_SUBLANES, p_pad), dtype=jnp.float32)
                    done_init = jnp.broadcast_to(
                        jnp.where(in_img, 0.0, 1.0).astype(jnp.float32)[None, :],
                        (TPU_SUBLANES, p_pad),
                    )
                    lk_init = jnp.full((TPU_SUBLANES, p_pad), -1, dtype=jnp.int32)

                    def _run_chunks(ist):
                        # Hoist pixel coordinate broadcasts once per non-empty tile in (P_pad, 128).
                        if not use_bf16:
                            px_b = jnp.broadcast_to(px_f[:, None], (p_pad, _CHUNK_G))
                            py_b = jnp.broadcast_to(py_f[:, None], (p_pad, _CHUNK_G))

                        def _do_width(f_slice, base_k, rgb_acc, t_acc, done_acc, lk_acc, g_w):
                            chunk_ar = chunk_ar128 if g_w == _CHUNK_G else chunk_ar64
                            # Evaluate geometry & alpha in (P_pad, g_w) with zero XLU broadcasts.
                            if use_bf16:
                                lx_b = lx_b_bf if g_w == _CHUNK_G else lx_b_bf[:, :_SUB_G]
                                ly_b = ly_b_bf if g_w == _CHUNK_G else ly_b_bf[:, :_SUB_G]
                                mx_l = (f_slice[0:1, :] - tx0).astype(jnp.bfloat16)
                                my_l = (f_slice[1:2, :] - ty0).astype(jnp.bfloat16)
                                dx = jnp.broadcast_to(mx_l, (p_pad, g_w)) - lx_b
                                dy = jnp.broadcast_to(my_l, (p_pad, g_w)) - ly_b
                                c0_f = f_slice[2:3, :]
                                c1_f = f_slice[3:4, :]
                                c2_f = f_slice[4:5, :]
                                inv_c0 = jnp.where(c0_f > 1e-12, 1.0 / jnp.maximum(c0_f, 1e-12), 0.0)
                                k_f = c1_f * inv_c0
                                c2p_f = jnp.where(
                                    c0_f > 1e-12, jnp.maximum(c2_f - c1_f * k_f, 0.0), c2_f
                                )
                                u = dx + jnp.broadcast_to(
                                    k_f.astype(jnp.bfloat16), (p_pad, g_w)
                                ) * dy
                                sigma = jnp.bfloat16(0.5) * (
                                    jnp.broadcast_to(c0_f.astype(jnp.bfloat16), (p_pad, g_w))
                                    * u
                                    * u
                                    + jnp.broadcast_to(
                                        c2p_f.astype(jnp.bfloat16), (p_pad, g_w)
                                    )
                                    * dy
                                    * dy
                                )
                                opa = jnp.broadcast_to(
                                    f_slice[5:6, :].astype(jnp.bfloat16), (p_pad, g_w)
                                )
                                sval = jnp.broadcast_to(
                                    f_slice[6:7, :].astype(jnp.bfloat16), (p_pad, g_w)
                                )
                                vis = jnp.exp2(
                                    jnp.bfloat16(-1.4426950408889634)
                                    * jnp.maximum(sigma, jnp.bfloat16(0.0))
                                )
                                alpha = jnp.minimum(jnp.bfloat16(MAX_ALPHA), opa * vis)
                                valid_loc = (
                                    (sval > jnp.bfloat16(0.5))
                                    & (sigma >= jnp.bfloat16(0.0))
                                    & (alpha >= jnp.bfloat16(ALPHA_THRESHOLD))
                                )
                                a_gp = jnp.minimum(
                                    MAX_ALPHA,
                                    jnp.where(valid_loc, alpha, jnp.bfloat16(0.0))
                                    .T.astype(jnp.float32),
                                )
                            else:
                                px_w = px_b if g_w == _CHUNK_G else px_b[:, :_SUB_G]
                                py_w = py_b if g_w == _CHUNK_G else py_b[:, :_SUB_G]
                                dx = jnp.broadcast_to(f_slice[0:1, :], (p_pad, g_w)) - px_w
                                dy = jnp.broadcast_to(f_slice[1:2, :], (p_pad, g_w)) - py_w
                                c0 = jnp.broadcast_to(f_slice[2:3, :], (p_pad, g_w))
                                c1 = jnp.broadcast_to(f_slice[3:4, :], (p_pad, g_w))
                                c2 = jnp.broadcast_to(f_slice[4:5, :], (p_pad, g_w))
                                opa = jnp.broadcast_to(f_slice[5:6, :], (p_pad, g_w))
                                sval = jnp.broadcast_to(f_slice[6:7, :], (p_pad, g_w))

                                sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                                vis = jnp.exp2(-1.4426950408889634 * jnp.maximum(sigma, 0.0))
                                alpha = jnp.minimum(MAX_ALPHA, opa * vis)
                                valid_loc = (
                                    (sval > 0.5) & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)
                                )
                                a_gp = jnp.where(valid_loc, alpha, 0.0).T  # [g_w, P_pad]

                            # Vertical Hillis-Steele prefix scan + MXU color blend in (g_w, P_pad).
                            t_cur_b = jnp.broadcast_to(t_acc[0:1, :], (g_w, p_pad))
                            done_gp = jnp.broadcast_to(done_acc[0:1, :] > 0.5, (g_w, p_pad))
                            valid_gp = (a_gp > 0.0) & (~done_gp)
                            alpha_eff = jnp.where(valid_gp, a_gp, 0.0)
                            excl_p, inc_p = prefix_prod_axis0(1.0 - alpha_eff)

                            t_before = t_cur_b * excl_p
                            t_after = t_cur_b * inc_p
                            stop_hit = valid_gp & (t_after <= TRANSMITTANCE_THRESHOLD)
                            take = valid_gp & (t_after > TRANSMITTANCE_THRESHOLD)
                            w_gp = jnp.where(take, alpha_eff * t_before, 0.0)

                            if use_bf16:
                                rgb_delta = jnp.dot(
                                    f_slice[8:16, :].astype(jnp.bfloat16),
                                    w_gp.astype(jnp.bfloat16),
                                    preferred_element_type=jnp.float32,
                                )
                            else:
                                rgb_delta = jnp.dot(f_slice[8:16, :], w_gp, precision=dot_precision)
                            rgb_acc = rgb_acc + rgb_delta

                            t_new = jnp.min(jnp.where(take, t_after, t_cur_b), axis=0)
                            done_new = (done_acc[0, :] > 0.5) | jnp.any(stop_hit, axis=0)
                            t_acc = jnp.broadcast_to(t_new[None, :], (TPU_SUBLANES, p_pad))
                            done_acc = jnp.broadcast_to(
                                jnp.where(done_new, 1.0, 0.0).astype(jnp.float32)[None, :],
                                (TPU_SUBLANES, p_pad),
                            )

                            if need_lastk:
                                loc_last = jnp.max(
                                    jnp.where(
                                        take,
                                        jnp.broadcast_to(chunk_ar, (g_w, p_pad)),
                                        jnp.int32(-1),
                                    ),
                                    axis=0,
                                )
                                lk_new = jnp.where(
                                    loc_last >= jnp.int32(0), base_k + loc_last, lk_acc[0, :]
                                )
                                lk_acc = jnp.broadcast_to(lk_new[None, :], (TPU_SUBLANES, p_pad))

                            all_done = jnp.all(done_new)
                            return ~all_done, rgb_acc, t_acc, done_acc, lk_acc

                        def cond_fn(c_carry):
                            return (c_carry[0] < c_end) & c_carry[1]

                        def body_fn(c_carry):
                            c, _, cur_ist, rgb_acc, t_acc, done_acc, lk_acc = c_carry
                            w = c // jnp.int32(w_c)
                            loc = c - w * jnp.int32(w_c)
                            cur_ist = _ensure_win(w, cur_ist)
                            f_raw = win_vmem.at[w & jnp.int32(1), loc][...]  # [16, 128]
                            base_k = (c - c_start) * jnp.int32(_CHUNK_G)
                            if use_half64:
                                rem_g = tl_t - base_k
                                go, rgb_acc, t_acc, done_acc, lk_acc = jax.lax.cond(
                                    rem_g > jnp.int32(_SUB_G),
                                    lambda: _do_width(
                                        f_raw, base_k, rgb_acc, t_acc, done_acc, lk_acc, _CHUNK_G
                                    ),
                                    lambda: _do_width(
                                        f_raw[:, :_SUB_G],
                                        base_k,
                                        rgb_acc,
                                        t_acc,
                                        done_acc,
                                        lk_acc,
                                        _SUB_G,
                                    ),
                                )
                            else:
                                go, rgb_acc, t_acc, done_acc, lk_acc = _do_width(
                                    f_raw, base_k, rgb_acc, t_acc, done_acc, lk_acc, _CHUNK_G
                                )
                            return c + jnp.int32(1), go, cur_ist, rgb_acc, t_acc, done_acc, lk_acc

                        _, _, out_ist, rgb_f, t_f, done_f, lk_f = jax.lax.while_loop(
                            cond_fn,
                            body_fn,
                            (c_start, jnp.bool_(True), ist, rgb_init, t_init, done_init, lk_init),
                        )
                        return out_ist, rgb_f, t_f, done_f, lk_f

                    new_ist, rgb_f, t_f, done_f, lk_f = jax.lax.cond(
                        c_start < c_end,
                        _run_chunks,
                        lambda ist: (ist, rgb_init, t_init, done_init, lk_init),
                        t_in_state,
                    )

                    new_bg_img = t_bg_img
                    if has_bg:

                        def _load_bg():
                            cp_bg = pltpu.make_async_copy(bg_ref.at[img_id], bg_vmem, sems.at[4])
                            cp_bg.start()
                            cp_bg.wait()
                            return img_id

                        new_bg_img = jax.lax.cond(
                            img_id != t_bg_img, _load_bg, lambda: t_bg_img
                        )
                        bg_col = bg_vmem[:, 0:1]
                        rgb_f = rgb_f + jnp.broadcast_to(
                            bg_col, (TPU_SUBLANES, p_pad)
                        ) * jnp.broadcast_to(t_f[0:1, :], (TPU_SUBLANES, p_pad))

                    rgb_tile[...] = rgb_f
                    state_tile[...] = jnp.stack(
                        [t_f[0, :], done_f[0, :], px_f, py_f, z_row, z_row, z_row, z_row],
                        axis=0,
                    )
                    if need_lastk:
                        lastk_tile[...] = lk_f
                    return new_ist, new_bg_img

                return jax.lax.cond(
                    tid < jnp.int32(t_total), _do_real_tile, lambda: (t_in_state, t_bg_img)
                )

            in_state, cur_bg_img = jax.lax.fori_loop(0, tb, _tile_body, (in_state, cur_bg_img))
            _start_out_batch(b, bslot)
            return in_state, cur_bg_img

        init_in = (jnp.int32(-1), jnp.int32(-1), jnp.int32(-1), jnp.int32(-1))
        final_in, _ = jax.lax.fori_loop(0, n_batches, _batch_body, (init_in, jnp.int32(-1)))

        last_b = jnp.int32(n_batches - 1)
        _wait_out_batch(last_b, last_b & jnp.int32(1))
        if n_batches >= 2:
            prev_b = jnp.int32(n_batches - 2)
            _wait_out_batch(prev_b, prev_b & jnp.int32(1))

        _, _, fi0, fi1 = final_in
        jax.lax.cond(fi0 >= jnp.int32(0), lambda: _wait_win(fi0, jnp.int32(0)), lambda: None)
        jax.lax.cond(fi1 >= jnp.int32(0), lambda: _wait_win(fi1, jnp.int32(1)), lambda: None)

    out_specs = [pl.BlockSpec(memory_space=pltpu.HBM)] * (3 if need_lastk else 2)
    scratch_shapes: list[Any] = []
    if is_ch_outer:
        scratch_shapes.append(pltpu.VMEM((2, n_in_ch, w_c, _CHUNK_G), jnp.float32))
    scratch_shapes.extend(
        [
            pltpu.VMEM((2, w_c, 16, _CHUNK_G), jnp.float32),
            pltpu.VMEM((TPU_SUBLANES, TPU_LANES), jnp.float32),
            pltpu.VMEM((2, tb, TPU_SUBLANES, p_pad), jnp.float32),
            pltpu.VMEM((2, tb, TPU_SUBLANES, p_pad), jnp.float32),
        ]
    )
    if need_lastk:
        scratch_shapes.append(pltpu.VMEM((2, tb, TPU_SUBLANES, p_pad), jnp.int32))
    scratch_shapes.append(pltpu.SemaphoreType.DMA((5,)))

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=4 if use_half64 else 3,
        grid=(1,),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * (n_in_ch + 1),
        out_specs=out_specs,
        scratch_shapes=scratch_shapes,
    )
    out_shapes = (
        jax.ShapeDtypeStruct((n_batches, tb, TPU_SUBLANES, p_pad), jnp.float32),
        jax.ShapeDtypeStruct((n_batches, tb, TPU_SUBLANES, p_pad), jnp.float32),
    ) + ((jax.ShapeDtypeStruct((n_batches, tb, TPU_SUBLANES, p_pad), jnp.int32),) if need_lastk else ())
    scalar_args = (cs_pad, ce_pad, meta_in, tl_pad) if use_half64 else (cs_pad, ce_pad, meta_in)
    res = pallas_tpu_call(
        kernel,
        out_shape=out_shapes,
        grid_spec=grid_spec,
        dimension_semantics=("arbitrary",),
        name="splatax_rasterize_3dgs_fwd_fused_tpu",
    )(*scalar_args, *in_hbm_args, bg_tiled)
    rgb_out = res[0].reshape(t_pad, TPU_SUBLANES, p_pad)[:t_total]
    st_out = res[1].reshape(t_pad, TPU_SUBLANES, p_pad)[:t_total]
    lk_out = res[2].reshape(t_pad, TPU_SUBLANES, p_pad)[:t_total] if need_lastk else None
    return rgb_out, st_out, lk_out


def _bwd_pallas_tpu_fused(
    fused_hbm: Array,  # [max_chunks, 16, 128]
    chunk_starts: Array,  # [T] int32
    chunk_ends: Array,  # [T] int32
    state_tiles: Array,  # [T, 8, P_pad] float32
    lastk_tiles: Array,  # [T, 8, P_pad] int32
    v_rgb_tiles: Array,  # [T, 8, P_pad] float32
    v_amb_tiles: Array,  # [T, 8, P_pad] float32
    *,
    d_dim: int,
    compute_absgrad: bool,
    zero_tail: bool = False,
    channel_outer_out: bool = False,
    th: int = 1,
    tw: int = 1,
    tile_size: int = 16,
    use_bf16: bool = False,
) -> Array | tuple[Array, ...]:
    """Bulk 2 MiB double-buffered PG128-Hybrid Mosaic TPU backward kernel for ``D <= 8``.

    Uses a single parallel 128-row vertical suffix scan, a full half-64 fast path when
    ``max_lk < chunk_base + 64``, VREG carries for ``(T, S)``, hoisted ``final_t * v_amb``, and
    optional direct channel-outer gradient output (eliminating post-BWD HBM deinterleave and
    cutting BWD HBM output traffic by 44% on RGB scenes).
    """
    t_total = int(chunk_starts.shape[0])
    tiles_per_img = th * tw
    max_chunks = int(fused_hbm.shape[0])
    p_pad = int(state_tiles.shape[2])
    use_vpu_d3 = d_dim == 3

    n_geom = TPU_SUBLANES if compute_absgrad else 6
    grad_rows = (*range(n_geom), *(TPU_SUBLANES + c for c in range(d_dim)))
    n_grad_ch = len(grad_rows)
    row_to_ch = {r: k for k, r in enumerate(grad_rows)}
    u_blk = TPU_SUBLANES

    w_c = (
        _BULK_W_C
        if (not use_tpu_interpret() and max_chunks >= _BULK_W_C and (max_chunks % _BULK_W_C) == 0)
        else 8
    )
    mc_win = align_up(max_chunks, w_c)
    fused_win = (
        pad_axis(fused_hbm, 0, mc_win, 0.0) if mc_win > max_chunks else fused_hbm
    ).reshape(mc_win // w_c, w_c, 16, _CHUNK_G)
    n_wins = mc_win // w_c

    tb = 32 if (not use_tpu_interpret() and t_total >= 32) else (4 if t_total >= 4 else 1)
    t_pad = align_up(t_total, tb)
    n_batches = t_pad // tb

    act_c = chunk_ends[-1]
    act_wins = jnp.minimum((act_c + jnp.int32(w_c - 1)) // jnp.int32(w_c), jnp.int32(n_wins))
    act_c_pad8 = ((act_c + jnp.int32(7)) // jnp.int32(8)) * jnp.int32(8)
    n_zero_wins = (
        jnp.int32(n_wins)
        if zero_tail
        else jnp.minimum((act_c_pad8 + jnp.int32(w_c - 1)) // jnp.int32(w_c), jnp.int32(n_wins))
    )
    if t_pad > t_total:
        tail = jnp.full((t_pad - t_total,), act_c, dtype=jnp.int32)
        cs_pad = jnp.concatenate([chunk_starts, tail], axis=0)
        ce_pad = jnp.concatenate([chunk_ends, tail], axis=0)
        st_in_b = pad_axis(state_tiles, 0, t_pad, 0.0).reshape(n_batches, tb, TPU_SUBLANES, p_pad)
        lk_in_b = pad_axis(lastk_tiles, 0, t_pad, -1).reshape(n_batches, tb, TPU_SUBLANES, p_pad)
        vr_in_b = pad_axis(v_rgb_tiles, 0, t_pad, 0.0).reshape(n_batches, tb, TPU_SUBLANES, p_pad)
        va_in_b = pad_axis(v_amb_tiles, 0, t_pad, 0.0).reshape(n_batches, tb, TPU_SUBLANES, p_pad)
    else:
        cs_pad = chunk_starts
        ce_pad = chunk_ends
        st_in_b = state_tiles.reshape(n_batches, tb, TPU_SUBLANES, p_pad)
        lk_in_b = lastk_tiles.reshape(n_batches, tb, TPU_SUBLANES, p_pad)
        vr_in_b = v_rgb_tiles.reshape(n_batches, tb, TPU_SUBLANES, p_pad)
        va_in_b = v_amb_tiles.reshape(n_batches, tb, TPU_SUBLANES, p_pad)
    meta_in = jnp.stack([act_wins, n_zero_wins], axis=0)

    def kernel(
        cs_smem,
        ce_smem,
        meta_smem,
        fused_win_ref,
        st_ref,
        lk_ref,
        vr_ref,
        va_ref,
        *rest,
    ):
        if channel_outer_out:
            d_ch_refs = rest[:n_grad_ch]
            d_fused_win_ref = None
            sc_off = n_grad_ch
            in_win_vmem = rest[sc_off]
            out_win_vmem = rest[sc_off + 1]
            out_ch_vmem = rest[sc_off + 2]
            st_b_vmem = rest[sc_off + 3]
            lk_b_vmem = rest[sc_off + 4]
            vr_b_vmem = rest[sc_off + 5]
            va_b_vmem = rest[sc_off + 6]
            sems = rest[sc_off + 7]
        else:
            d_ch_refs = ()
            d_fused_win_ref = rest[0]
            in_win_vmem = rest[1]
            out_win_vmem = rest[2]
            out_ch_vmem = None
            st_b_vmem = rest[3]
            lk_b_vmem = rest[4]
            vr_b_vmem = rest[5]
            va_b_vmem = rest[6]
            sems = rest[7]

        n_act_w = meta_smem[0]
        n_zero_w = meta_smem[1]
        g_ar128 = jnp.arange(_CHUNK_G, dtype=jnp.int32)[None, :]
        g_ar64 = jnp.arange(_SUB_G, dtype=jnp.int32)[None, :]
        z128 = jnp.zeros((_CHUNK_G,), dtype=jnp.float32)
        z64 = jnp.zeros((_SUB_G,), dtype=jnp.float32)
        z_16x64 = jnp.zeros((16, _SUB_G), dtype=jnp.float32)
        z_win = jnp.zeros((w_c, 16, _CHUNK_G), dtype=jnp.float32)
        if use_bf16:
            p_idx = jnp.arange(p_pad, dtype=jnp.int32)
            local_y = p_idx // tile_size
            local_x = p_idx - local_y * tile_size
            lx_bf_col = (local_x.astype(jnp.float32) + 0.5).astype(jnp.bfloat16)[:, None]
            ly_bf_col = (local_y.astype(jnp.float32) + 0.5).astype(jnp.bfloat16)[:, None]

        def _start_in_win(w, slot):
            pltpu.make_async_copy(
                fused_win_ref.at[w], in_win_vmem.at[slot], sems.at[slot]
            ).start()

        def _wait_in_win(w, slot):
            pltpu.make_async_copy(
                fused_win_ref.at[w], in_win_vmem.at[slot], sems.at[slot]
            ).wait()

        def _ensure_in_win(w, in_state):
            r0, r1, i0, i1 = in_state
            slot = w & jnp.int32(1)
            r_s = jnp.where(slot == 0, r0, r1)
            i_s = jnp.where(slot == 0, i0, i1)

            def _load_or_wait():
                def _do_wait():
                    _wait_in_win(w, slot)

                def _do_sync_load():
                    jax.lax.cond(
                        i_s >= jnp.int32(0),
                        lambda: _wait_in_win(i_s, slot),
                        lambda: None,
                    )
                    _start_in_win(w, slot)
                    _wait_in_win(w, slot)

                jax.lax.cond(i_s == w, _do_wait, _do_sync_load)
                return w, jnp.int32(-1)

            r_s, i_s = jax.lax.cond(r_s == w, lambda: (r_s, i_s), _load_or_wait)
            return (
                jnp.where(slot == 0, r_s, r0),
                jnp.where(slot == 0, r1, r_s),
                jnp.where(slot == 0, i_s, i0),
                jnp.where(slot == 0, i1, i_s),
            )

        def _prefetch_in_win(w_pf, in_state):
            r0, r1, i0, i1 = in_state
            slot = w_pf & jnp.int32(1)
            r_s = jnp.where(slot == 0, r0, r1)
            i_s = jnp.where(slot == 0, i0, i1)
            need = (w_pf >= jnp.int32(0)) & (w_pf < n_act_w) & (r_s != w_pf) & (i_s != w_pf)

            def _do_pf():
                jax.lax.cond(
                    i_s >= jnp.int32(0),
                    lambda: _wait_in_win(i_s, slot),
                    lambda: None,
                )
                _start_in_win(w_pf, slot)
                return jnp.int32(-1), w_pf

            r_s, i_s = jax.lax.cond(need, _do_pf, lambda: (r_s, i_s))
            return (
                jnp.where(slot == 0, r_s, r0),
                jnp.where(slot == 0, r1, r_s),
                jnp.where(slot == 0, i_s, i0),
                jnp.where(slot == 0, i1, i_s),
            )

        if channel_outer_out:

            def _unpack_win_to_ch(slot):
                def _ub(i, _):
                    sl_u = pl.ds(i * u_blk, u_blk)
                    x = out_win_vmem.at[slot, sl_u][...]
                    for k, r in enumerate(grad_rows):
                        out_ch_vmem.at[slot, k, sl_u][...] = x[:, r, :]
                    return None

                jax.lax.fori_loop(0, w_c // u_blk, _ub, None)

            def _repack_ch_to_win(slot):
                z_u = jnp.zeros((u_blk, _CHUNK_G), dtype=jnp.float32)

                def _rb(i, _):
                    sl_u = pl.ds(i * u_blk, u_blk)
                    rows = [
                        out_ch_vmem.at[slot, row_to_ch[r], sl_u][...] if r in row_to_ch else z_u
                        for r in range(16)
                    ]
                    out_win_vmem.at[slot, sl_u][...] = jnp.stack(rows, axis=1)
                    return None

                jax.lax.fori_loop(0, w_c // u_blk, _rb, None)

            def _start_flush_out(w, slot):
                _unpack_win_to_ch(slot)
                sem = sems.at[jnp.int32(2) + slot]
                for k in range(n_grad_ch):
                    pltpu.make_async_copy(out_ch_vmem.at[slot, k], d_ch_refs[k].at[w], sem).start()

            def _wait_flush_out(w, slot):
                sem = sems.at[jnp.int32(2) + slot]
                for k in range(n_grad_ch):
                    pltpu.make_async_copy(out_ch_vmem.at[slot, k], d_ch_refs[k].at[w], sem).wait()

            def _sync_load_out(w, slot):
                sem = sems.at[jnp.int32(2) + slot]
                for k in range(n_grad_ch):
                    pltpu.make_async_copy(d_ch_refs[k].at[w], out_ch_vmem.at[slot, k], sem).start()
                for k in range(n_grad_ch):
                    pltpu.make_async_copy(d_ch_refs[k].at[w], out_ch_vmem.at[slot, k], sem).wait()
                _repack_ch_to_win(slot)

        else:

            def _start_flush_out(w, slot):
                pltpu.make_async_copy(
                    out_win_vmem.at[slot], d_fused_win_ref.at[w], sems.at[jnp.int32(2) + slot]
                ).start()

            def _wait_flush_out(w, slot):
                pltpu.make_async_copy(
                    out_win_vmem.at[slot], d_fused_win_ref.at[w], sems.at[jnp.int32(2) + slot]
                ).wait()

            def _sync_load_out(w, slot):
                cp = pltpu.make_async_copy(
                    d_fused_win_ref.at[w], out_win_vmem.at[slot], sems.at[jnp.int32(2) + slot]
                )
                cp.start()
                cp.wait()

        def _open_single_out_win(w, out_state):
            ow0, ow1, oi0, oi1, max_w = out_state
            slot = w & jnp.int32(1)
            ow_s = jnp.where(slot == 0, ow0, ow1)
            oi_s = jnp.where(slot == 0, oi0, oi1)

            def _do_open():
                jax.lax.cond(
                    oi_s >= jnp.int32(0),
                    lambda: _wait_flush_out(oi_s, slot),
                    lambda: None,
                )
                jax.lax.cond(
                    ow_s >= jnp.int32(0),
                    lambda: (_start_flush_out(ow_s, slot), _wait_flush_out(ow_s, slot))[0],
                    lambda: None,
                )

                def _init_fresh():
                    out_win_vmem.at[slot][...] = z_win
                    return w

                def _reload_prev():
                    _sync_load_out(w, slot)
                    return max_w

                new_max_w = jax.lax.cond(w > max_w, _init_fresh, _reload_prev)
                return w, jnp.int32(-1), new_max_w

            ow_s, oi_s, max_w = jax.lax.cond(
                ow_s == w, lambda: (ow_s, oi_s, max_w), _do_open
            )
            return (
                jnp.where(slot == 0, ow_s, ow0),
                jnp.where(slot == 0, ow1, ow_s),
                jnp.where(slot == 0, oi_s, oi0),
                jnp.where(slot == 0, oi1, oi_s),
                max_w,
            )

        def _ensure_out_win(w, out_state):
            # Zero any skipped intermediate windows strictly below w before opening w.
            out_state = jax.lax.while_loop(
                lambda st: (st[4] + jnp.int32(1)) < w,
                lambda st: _open_single_out_win(st[4] + jnp.int32(1), st),
                out_state,
            )
            return _open_single_out_win(w, out_state)

        def _flush_done_wins(done_w, out_state):
            ow0, ow1, oi0, oi1, max_w = out_state

            def _f0():
                _start_flush_out(ow0, jnp.int32(0))
                return jnp.int32(-1), ow0

            ow0, oi0 = jax.lax.cond(
                (ow0 >= jnp.int32(0)) & (ow0 < done_w), _f0, lambda: (ow0, oi0)
            )

            def _f1():
                _start_flush_out(ow1, jnp.int32(1))
                return jnp.int32(-1), ow1

            ow1, oi1 = jax.lax.cond(
                (ow1 >= jnp.int32(0)) & (ow1 < done_w), _f1, lambda: (ow1, oi1)
            )
            return ow0, ow1, oi0, oi1, max_w

        def _start_in_batch(b, bslot):
            sem = sems.at[jnp.int32(4) + bslot]
            pltpu.make_async_copy(st_ref.at[b], st_b_vmem.at[bslot], sem).start()
            pltpu.make_async_copy(lk_ref.at[b], lk_b_vmem.at[bslot], sem).start()
            pltpu.make_async_copy(vr_ref.at[b], vr_b_vmem.at[bslot], sem).start()
            pltpu.make_async_copy(va_ref.at[b], va_b_vmem.at[bslot], sem).start()

        def _wait_in_batch(b, bslot):
            sem = sems.at[jnp.int32(4) + bslot]
            pltpu.make_async_copy(st_ref.at[b], st_b_vmem.at[bslot], sem).wait()
            pltpu.make_async_copy(lk_ref.at[b], lk_b_vmem.at[bslot], sem).wait()
            pltpu.make_async_copy(vr_ref.at[b], vr_b_vmem.at[bslot], sem).wait()
            pltpu.make_async_copy(va_ref.at[b], va_b_vmem.at[bslot], sem).wait()

        _start_in_batch(jnp.int32(0), jnp.int32(0))

        def _batch_body(b, carry):
            in_state, out_state = carry
            bslot = b & jnp.int32(1)
            bnxt = jnp.int32(1) - bslot
            _wait_in_batch(b, bslot)
            jax.lax.cond(
                (b + jnp.int32(1)) < jnp.int32(n_batches),
                lambda: _start_in_batch(b + jnp.int32(1), bnxt),
                lambda: None,
            )

            def _tile_body(j, t_carry):
                t_in, t_out = t_carry
                tid = b * jnp.int32(tb) + j

                def _do_real_tile():
                    c_start = cs_smem[tid]
                    c_end = ce_smem[tid]

                    st_in = st_b_vmem.at[bslot, j][...]
                    lk_row = lk_b_vmem.at[bslot, j][0, :]
                    max_lk = jnp.max(lk_row)

                    last_active_c = jnp.minimum(
                        c_start + (max_lk // jnp.int32(_CHUNK_G)),
                        c_end - jnp.int32(1),
                    )
                    start_c = jnp.where(
                        (c_start < c_end) & (max_lk >= jnp.int32(0)),
                        last_active_c,
                        c_start - jnp.int32(1),
                    )
                    if use_bf16:
                        img_id = tid // tiles_per_img
                        rem = tid - img_id * tiles_per_img
                        ty = rem // tw
                        tx = rem - ty * tw
                        tx0 = (tx * tile_size).astype(jnp.float32)
                        ty0 = (ty * tile_size).astype(jnp.float32)

                    def _run_tile_bwd(ist, ost):
                        v_rgb = vr_b_vmem.at[bslot, j][...]  # [8, P_pad]
                        # Hoist final_t * v_amb once per tile.
                        ft_va_row = st_in[0:1, :] * va_b_vmem.at[bslot, j][0:1, :]
                        lk_col = lk_row[:, None]
                        if use_bf16:
                            v_rgb_bf = v_rgb.astype(jnp.bfloat16)
                            if use_vpu_d3:
                                vr0_bf = v_rgb_bf[0, :][:, None]
                                vr1_bf = v_rgb_bf[1, :][:, None]
                                vr2_bf = v_rgb_bf[2, :][:, None]
                            else:
                                v_rgb_bf_t = v_rgb_bf.T
                        else:
                            px_col = st_in[2, :][:, None]
                            py_col = st_in[3, :][:, None]
                            if use_vpu_d3:
                                vr0_col = v_rgb[0, :][:, None]
                                vr1_col = v_rgb[1, :][:, None]
                                vr2_col = v_rgb[2, :][:, None]
                            else:
                                v_rgb_t = v_rgb.T  # [P_pad, 8]

                        t_acc0 = jnp.broadcast_to(st_in[0:1, :], (TPU_SUBLANES, p_pad))
                        s_acc0 = jnp.zeros((TPU_SUBLANES, p_pad), dtype=jnp.float32)

                        def _do_width(f_slice, chunk_base, t_acc, s_acc, g_w):
                            lk_b_pg = jnp.broadcast_to(lk_col, (p_pad, g_w))
                            ar_g = g_ar128 if g_w == _CHUNK_G else g_ar64
                            zv = z128 if g_w == _CHUNK_G else z64

                            if use_bf16:
                                lx_b = jnp.broadcast_to(lx_bf_col, (p_pad, g_w))
                                ly_b = jnp.broadcast_to(ly_bf_col, (p_pad, g_w))
                                mx_l = (f_slice[0:1, :] - tx0).astype(jnp.bfloat16)
                                my_l = (f_slice[1:2, :] - ty0).astype(jnp.bfloat16)
                                dx_bf = jnp.broadcast_to(mx_l, (p_pad, g_w)) - lx_b
                                dy_bf = jnp.broadcast_to(my_l, (p_pad, g_w)) - ly_b
                                c0_f = f_slice[2:3, :]
                                c1_f = f_slice[3:4, :]
                                c2_f = f_slice[4:5, :]
                                inv_c0 = jnp.where(c0_f > 1e-12, 1.0 / jnp.maximum(c0_f, 1e-12), 0.0)
                                k_f = c1_f * inv_c0
                                c2p_f = jnp.where(
                                    c0_f > 1e-12, jnp.maximum(c2_f - c1_f * k_f, 0.0), c2_f
                                )
                                c0_bf = jnp.broadcast_to(c0_f.astype(jnp.bfloat16), (p_pad, g_w))
                                c1_bf = jnp.broadcast_to(c1_f.astype(jnp.bfloat16), (p_pad, g_w))
                                c2_bf = jnp.broadcast_to(c2_f.astype(jnp.bfloat16), (p_pad, g_w))
                                opa_bf = jnp.broadcast_to(
                                    f_slice[5:6, :].astype(jnp.bfloat16), (p_pad, g_w)
                                )
                                sv_bf = jnp.broadcast_to(
                                    f_slice[6:7, :].astype(jnp.bfloat16), (p_pad, g_w)
                                )
                                k_ids_pg = jnp.broadcast_to(chunk_base + ar_g, (p_pad, g_w))
                                in_range = (
                                    (sv_bf > jnp.bfloat16(0.5))
                                    & (lk_b_pg >= jnp.int32(0))
                                    & (k_ids_pg <= lk_b_pg)
                                )
                                u_bf = dx_bf + jnp.broadcast_to(
                                    k_f.astype(jnp.bfloat16), (p_pad, g_w)
                                ) * dy_bf
                                sig_bf = jnp.bfloat16(0.5) * (
                                    c0_bf * u_bf * u_bf
                                    + jnp.broadcast_to(c2p_f.astype(jnp.bfloat16), (p_pad, g_w))
                                    * dy_bf
                                    * dy_bf
                                )
                                vis_bf = jnp.exp2(
                                    jnp.bfloat16(-1.4426950408889634)
                                    * jnp.maximum(sig_bf, jnp.bfloat16(0.0))
                                )
                                alp_bf = jnp.minimum(jnp.bfloat16(MAX_ALPHA), opa_bf * vis_bf)
                                valid = (
                                    in_range
                                    & (sig_bf >= jnp.bfloat16(0.0))
                                    & (alp_bf >= jnp.bfloat16(ALPHA_THRESHOLD))
                                )
                                a_gp = jnp.minimum(
                                    MAX_ALPHA,
                                    jnp.where(valid, alp_bf, jnp.bfloat16(0.0))
                                    .T.astype(jnp.float32),
                                )
                                if use_vpu_d3:
                                    cdv_pg_bf = (
                                        jnp.broadcast_to(
                                            f_slice[8:9, :].astype(jnp.bfloat16), (p_pad, g_w)
                                        )
                                        * jnp.broadcast_to(vr0_bf, (p_pad, g_w))
                                        + jnp.broadcast_to(
                                            f_slice[9:10, :].astype(jnp.bfloat16), (p_pad, g_w)
                                        )
                                        * jnp.broadcast_to(vr1_bf, (p_pad, g_w))
                                        + jnp.broadcast_to(
                                            f_slice[10:11, :].astype(jnp.bfloat16), (p_pad, g_w)
                                        )
                                        * jnp.broadcast_to(vr2_bf, (p_pad, g_w))
                                    )
                                else:
                                    cdv_pg_bf = jnp.dot(
                                        v_rgb_bf_t,
                                        f_slice[8:16, :].astype(jnp.bfloat16),
                                        preferred_element_type=jnp.float32,
                                    ).astype(jnp.bfloat16)
                                cdv_gp = cdv_pg_bf.T.astype(jnp.float32)
                                ra_gp = 1.0 / jnp.maximum(MIN_ONE_MINUS_ALPHA, 1.0 - a_gp)

                                suf_ra = suffix_prod_axis0(ra_gp)
                                t_before_gp = jnp.broadcast_to(t_acc[0:1, :], (g_w, p_pad)) * suf_ra
                                fac_gp = a_gp * t_before_gp
                                excl_s, tot_s = suffix_excl_sum_axis0(fac_gp * cdv_gp)
                                s_after_gp = jnp.broadcast_to(s_acc[0:1, :], (g_w, p_pad)) + excl_s

                                new_t_acc = jnp.broadcast_to(
                                    t_before_gp[0:1, :], (TPU_SUBLANES, p_pad)
                                )
                                new_s_acc = jnp.broadcast_to(
                                    s_acc[0:1, :] + tot_s, (TPU_SUBLANES, p_pad)
                                )

                                ft_va_gp = jnp.broadcast_to(ft_va_row, (g_w, p_pad))
                                v_alpha_gp = jnp.where(
                                    a_gp > 0.0,
                                    t_before_gp * cdv_gp + ra_gp * (ft_va_gp - s_after_gp),
                                    0.0,
                                )
                                v_sig_gp = jnp.where(
                                    (a_gp > 0.0) & (a_gp < MAX_ALPHA),
                                    -a_gp * v_alpha_gp,
                                    0.0,
                                )

                                vs_pg_bf = v_sig_gp.astype(jnp.bfloat16).T
                                fac_pg_bf = fac_gp.astype(jnp.bfloat16).T
                                vs_dx_bf = vs_pg_bf * dx_bf
                                vs_dy_bf = vs_pg_bf * dy_bf
                                d_c0 = 0.5 * jnp.sum(
                                    (vs_dx_bf * dx_bf).astype(jnp.float32), axis=0
                                )
                                d_c1 = jnp.sum((vs_dx_bf * dy_bf).astype(jnp.float32), axis=0)
                                d_c2 = 0.5 * jnp.sum(
                                    (vs_dy_bf * dy_bf).astype(jnp.float32), axis=0
                                )
                                opa_1 = f_slice[5, :]
                                d_opa = jnp.where(
                                    opa_1 > 1e-12,
                                    -jnp.sum(vs_pg_bf.astype(jnp.float32), axis=0)
                                    / jnp.maximum(opa_1, 1e-12),
                                    0.0,
                                )
                                if compute_absgrad:
                                    g_mx_bf = c0_bf * vs_dx_bf + c1_bf * vs_dy_bf
                                    g_my_bf = c1_bf * vs_dx_bf + c2_bf * vs_dy_bf
                                    d_mx = jnp.sum(g_mx_bf.astype(jnp.float32), axis=0)
                                    d_my = jnp.sum(g_my_bf.astype(jnp.float32), axis=0)
                                    d_ax = jnp.sum(jnp.abs(g_mx_bf).astype(jnp.float32), axis=0)
                                    d_ay = jnp.sum(jnp.abs(g_my_bf).astype(jnp.float32), axis=0)
                                else:
                                    s_vs_dx = jnp.sum(vs_dx_bf.astype(jnp.float32), axis=0)
                                    s_vs_dy = jnp.sum(vs_dy_bf.astype(jnp.float32), axis=0)
                                    d_mx = f_slice[2, :] * s_vs_dx + f_slice[3, :] * s_vs_dy
                                    d_my = f_slice[3, :] * s_vs_dx + f_slice[4, :] * s_vs_dy
                                    d_ax = zv
                                    d_ay = zv

                                if use_vpu_d3:
                                    d_r = jnp.sum(
                                        (
                                            jnp.broadcast_to(vr0_bf, (p_pad, g_w)) * fac_pg_bf
                                        ).astype(jnp.float32),
                                        axis=0,
                                    )
                                    d_g = jnp.sum(
                                        (
                                            jnp.broadcast_to(vr1_bf, (p_pad, g_w)) * fac_pg_bf
                                        ).astype(jnp.float32),
                                        axis=0,
                                    )
                                    d_b = jnp.sum(
                                        (
                                            jnp.broadcast_to(vr2_bf, (p_pad, g_w)) * fac_pg_bf
                                        ).astype(jnp.float32),
                                        axis=0,
                                    )
                                    df_chunk = jnp.stack(
                                        [
                                            d_mx,
                                            d_my,
                                            d_c0,
                                            d_c1,
                                            d_c2,
                                            d_opa,
                                            d_ax,
                                            d_ay,
                                            d_r,
                                            d_g,
                                            d_b,
                                            zv,
                                            zv,
                                            zv,
                                            zv,
                                            zv,
                                        ],
                                        axis=0,
                                    )
                                else:
                                    d_g_c = jnp.stack(
                                        [d_mx, d_my, d_c0, d_c1, d_c2, d_opa, d_ax, d_ay], axis=0
                                    )
                                    d_c_c = jnp.dot(
                                        v_rgb_bf,
                                        fac_pg_bf,
                                        preferred_element_type=jnp.float32,
                                    )
                                    df_chunk = jnp.concatenate([d_g_c, d_c_c], axis=0)
                            else:
                                px_b = jnp.broadcast_to(px_col, (p_pad, g_w))
                                py_b = jnp.broadcast_to(py_col, (p_pad, g_w))

                                dx = jnp.broadcast_to(f_slice[0:1, :], (p_pad, g_w)) - px_b
                                dy = jnp.broadcast_to(f_slice[1:2, :], (p_pad, g_w)) - py_b
                                c0 = jnp.broadcast_to(f_slice[2:3, :], (p_pad, g_w))
                                c1 = jnp.broadcast_to(f_slice[3:4, :], (p_pad, g_w))
                                c2 = jnp.broadcast_to(f_slice[4:5, :], (p_pad, g_w))
                                opa = jnp.broadcast_to(f_slice[5:6, :], (p_pad, g_w))
                                sval = jnp.broadcast_to(f_slice[6:7, :], (p_pad, g_w))

                                k_ids_pg = jnp.broadcast_to(chunk_base + ar_g, (p_pad, g_w))
                                in_range = (
                                    (sval > 0.5)
                                    & (lk_b_pg >= jnp.int32(0))
                                    & (k_ids_pg <= lk_b_pg)
                                )
                                sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                                vis = jnp.exp2(-1.4426950408889634 * jnp.maximum(sigma, 0.0))
                                raw_alpha = opa * vis
                                alpha = jnp.minimum(MAX_ALPHA, raw_alpha)
                                valid = in_range & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)

                                a_pg = jnp.where(valid, alpha, 0.0)
                                if use_vpu_d3:
                                    c_dot_v_pg = (
                                        jnp.broadcast_to(f_slice[8:9, :], (p_pad, g_w))
                                        * jnp.broadcast_to(vr0_col, (p_pad, g_w))
                                        + jnp.broadcast_to(f_slice[9:10, :], (p_pad, g_w))
                                        * jnp.broadcast_to(vr1_col, (p_pad, g_w))
                                        + jnp.broadcast_to(f_slice[10:11, :], (p_pad, g_w))
                                        * jnp.broadcast_to(vr2_col, (p_pad, g_w))
                                    )
                                else:
                                    c_dot_v_pg = jnp.dot(
                                        v_rgb_t,
                                        f_slice[8:16, :],
                                        precision=jax.lax.Precision.HIGHEST,
                                    )

                                # Transpose only 2 tensors into (g_w, P_pad) so c0/c1/c2/vis/valid/opa
                                # all die before the suffix scan (low VMEM register spill).
                                a_gp = a_pg.T
                                ra_gp = 1.0 / jnp.maximum(MIN_ONE_MINUS_ALPHA, 1.0 - a_gp)
                                cdv_gp = c_dot_v_pg.T

                                suf_ra = suffix_prod_axis0(ra_gp)
                                t_before_gp = jnp.broadcast_to(t_acc[0:1, :], (g_w, p_pad)) * suf_ra
                                fac_gp = a_gp * t_before_gp
                                excl_s, tot_s = suffix_excl_sum_axis0(fac_gp * cdv_gp)
                                s_after_gp = jnp.broadcast_to(s_acc[0:1, :], (g_w, p_pad)) + excl_s

                                new_t_acc = jnp.broadcast_to(
                                    t_before_gp[0:1, :], (TPU_SUBLANES, p_pad)
                                )
                                new_s_acc = jnp.broadcast_to(
                                    s_acc[0:1, :] + tot_s, (TPU_SUBLANES, p_pad)
                                )

                                ft_va_gp = jnp.broadcast_to(ft_va_row, (g_w, p_pad))
                                v_alpha_gp = jnp.where(
                                    a_gp > 0.0,
                                    t_before_gp * cdv_gp + ra_gp * (ft_va_gp - s_after_gp),
                                    0.0,
                                )
                                v_sig_gp = jnp.where(
                                    (a_gp > 0.0) & (a_gp < MAX_ALPHA),
                                    -a_gp * v_alpha_gp,
                                    0.0,
                                )
                                v_sig_pg = v_sig_gp.T
                                fac_pg = fac_gp.T

                                # Factored vertical axis-0 reductions in (P_pad, g_w) (zero XLU sums).
                                vs_dx = v_sig_pg * dx
                                vs_dy = v_sig_pg * dy
                                d_c0 = 0.5 * jnp.sum(vs_dx * dx, axis=0)
                                d_c1 = jnp.sum(vs_dx * dy, axis=0)
                                d_c2 = 0.5 * jnp.sum(vs_dy * dy, axis=0)
                                opa_1 = f_slice[5, :]
                                d_opa = jnp.where(
                                    opa_1 > 1e-12,
                                    -jnp.sum(v_sig_pg, axis=0) / jnp.maximum(opa_1, 1e-12),
                                    0.0,
                                )
                                if compute_absgrad:
                                    c0_b = jnp.broadcast_to(f_slice[2:3, :], (p_pad, g_w))
                                    c1_b = jnp.broadcast_to(f_slice[3:4, :], (p_pad, g_w))
                                    c2_b = jnp.broadcast_to(f_slice[4:5, :], (p_pad, g_w))
                                    g_mx = c0_b * vs_dx + c1_b * vs_dy
                                    g_my = c1_b * vs_dx + c2_b * vs_dy
                                    d_mx = jnp.sum(g_mx, axis=0)
                                    d_my = jnp.sum(g_my, axis=0)
                                    d_ax = jnp.sum(jnp.abs(g_mx), axis=0)
                                    d_ay = jnp.sum(jnp.abs(g_my), axis=0)
                                else:
                                    s_vs_dx = jnp.sum(vs_dx, axis=0)
                                    s_vs_dy = jnp.sum(vs_dy, axis=0)
                                    c0_1 = f_slice[2, :]
                                    c1_1 = f_slice[3, :]
                                    c2_1 = f_slice[4, :]
                                    d_mx = c0_1 * s_vs_dx + c1_1 * s_vs_dy
                                    d_my = c1_1 * s_vs_dx + c2_1 * s_vs_dy
                                    d_ax = zv
                                    d_ay = zv

                                if use_vpu_d3:
                                    d_r = jnp.sum(
                                        jnp.broadcast_to(vr0_col, (p_pad, g_w)) * fac_pg, axis=0
                                    )
                                    d_g = jnp.sum(
                                        jnp.broadcast_to(vr1_col, (p_pad, g_w)) * fac_pg, axis=0
                                    )
                                    d_b = jnp.sum(
                                        jnp.broadcast_to(vr2_col, (p_pad, g_w)) * fac_pg, axis=0
                                    )
                                    df_chunk = jnp.stack(
                                        [
                                            d_mx,
                                            d_my,
                                            d_c0,
                                            d_c1,
                                            d_c2,
                                            d_opa,
                                            d_ax,
                                            d_ay,
                                            d_r,
                                            d_g,
                                            d_b,
                                            zv,
                                            zv,
                                            zv,
                                            zv,
                                            zv,
                                        ],
                                        axis=0,
                                    )
                                else:
                                    d_g_c = jnp.stack(
                                        [d_mx, d_my, d_c0, d_c1, d_c2, d_opa, d_ax, d_ay], axis=0
                                    )
                                    d_c_c = jnp.dot(
                                        v_rgb, fac_pg, precision=jax.lax.Precision.HIGHEST
                                    )
                                    df_chunk = jnp.concatenate([d_g_c, d_c_c], axis=0)

                            if g_w == _SUB_G:
                                df_chunk = jnp.concatenate([df_chunk, z_16x64], axis=1)
                            return df_chunk, new_t_acc, new_s_acc

                        def cond_fn(c_carry):
                            return c_carry[0] >= c_start

                        def body_fn(c_carry):
                            c, cur_in, cur_out, t_acc, s_acc = c_carry
                            w = c // jnp.int32(w_c)
                            loc = c - w * jnp.int32(w_c)
                            cur_in = _ensure_in_win(w, cur_in)
                            cur_out = _ensure_out_win(w, cur_out)

                            f_raw = in_win_vmem.at[w & jnp.int32(1), loc][...]  # [16, 128]
                            chunk_base = (c - c_start) * jnp.int32(_CHUNK_G)

                            df_chunk, new_t_acc, new_s_acc = jax.lax.cond(
                                max_lk >= (chunk_base + jnp.int32(_SUB_G)),
                                lambda: _do_width(f_raw, chunk_base, t_acc, s_acc, _CHUNK_G),
                                lambda: _do_width(
                                    f_raw[:, :_SUB_G], chunk_base, t_acc, s_acc, _SUB_G
                                ),
                            )
                            out_win_vmem.at[w & jnp.int32(1), loc][...] = df_chunk
                            return c - jnp.int32(1), cur_in, cur_out, new_t_acc, new_s_acc

                        _, out_in, out_out, _, _ = jax.lax.while_loop(
                            cond_fn, body_fn, (start_c, ist, ost, t_acc0, s_acc0)
                        )
                        return out_in, out_out

                    new_in, new_out = jax.lax.cond(
                        start_c >= c_start,
                        _run_tile_bwd,
                        lambda ist, ost: (ist, ost),
                        t_in,
                        t_out,
                    )

                    # Flush permanently finished output windows async and prefetch next input window.
                    w_done = c_end // jnp.int32(w_c)
                    new_out = _flush_done_wins(w_done, new_out)
                    r0, r1, i0, i1 = new_in
                    s_cur = w_done & jnp.int32(1)
                    cur_r = jnp.where(s_cur == 0, r0, r1)
                    cur_i = jnp.where(s_cur == 0, i0, i1)
                    cur_loaded = (cur_r == w_done) | (cur_i == w_done)
                    w_pf = jnp.where(cur_loaded, w_done + jnp.int32(1), w_done)
                    new_in = _prefetch_in_win(w_pf, new_in)
                    return new_in, new_out

                return jax.lax.cond(
                    tid < jnp.int32(t_total), _do_real_tile, lambda: (t_in, t_out)
                )

            return jax.lax.fori_loop(0, tb, _tile_body, (in_state, out_state))

        init_in = (jnp.int32(-1), jnp.int32(-1), jnp.int32(-1), jnp.int32(-1))
        init_out = (jnp.int32(-1), jnp.int32(-1), jnp.int32(-1), jnp.int32(-1), jnp.int32(-1))
        final_in, final_out = jax.lax.fori_loop(0, n_batches, _batch_body, (init_in, init_out))

        # Drain any pending input prefetches.
        _, _, fi0, fi1 = final_in
        jax.lax.cond(fi0 >= jnp.int32(0), lambda: _wait_in_win(fi0, jnp.int32(0)), lambda: None)
        jax.lax.cond(fi1 >= jnp.int32(0), lambda: _wait_in_win(fi1, jnp.int32(1)), lambda: None)

        # Flush remaining dirty output windows and wait any in-flight flushes.
        ow0, ow1, oi0, oi1, max_w = final_out
        jax.lax.cond(
            oi0 >= jnp.int32(0), lambda: _wait_flush_out(oi0, jnp.int32(0)), lambda: None
        )
        jax.lax.cond(
            oi1 >= jnp.int32(0), lambda: _wait_flush_out(oi1, jnp.int32(1)), lambda: None
        )
        jax.lax.cond(
            ow0 >= jnp.int32(0),
            lambda: (
                _start_flush_out(ow0, jnp.int32(0)),
                _wait_flush_out(ow0, jnp.int32(0)),
            )[0],
            lambda: None,
        )
        jax.lax.cond(
            ow1 >= jnp.int32(0),
            lambda: (
                _start_flush_out(ow1, jnp.int32(1)),
                _wait_flush_out(ow1, jnp.int32(1)),
            )[0],
            lambda: None,
        )

        # Bulk-zero any remaining uninitialized active (or tail when zero_tail=True) windows.
        def _zero_rem():
            if channel_outer_out:
                out_ch_vmem.at[0][...] = jnp.zeros((n_grad_ch, w_c, _CHUNK_G), dtype=jnp.float32)

                def _zb(w, _):
                    sem = sems.at[2]
                    for k in range(n_grad_ch):
                        pltpu.make_async_copy(
                            out_ch_vmem.at[0, k], d_ch_refs[k].at[w], sem
                        ).start()
                    for k in range(n_grad_ch):
                        pltpu.make_async_copy(
                            out_ch_vmem.at[0, k], d_ch_refs[k].at[w], sem
                        ).wait()
                    return None

                jax.lax.fori_loop(max_w + jnp.int32(1), n_zero_w, _zb, None)
            else:
                out_win_vmem.at[0][...] = z_win

                def _zb(w, _):
                    _start_flush_out(w, jnp.int32(0))
                    _wait_flush_out(w, jnp.int32(0))
                    return None

                jax.lax.fori_loop(max_w + jnp.int32(1), n_zero_w, _zb, None)

        jax.lax.cond((max_w + jnp.int32(1)) < n_zero_w, _zero_rem, lambda: None)

    scratch_shapes: list[Any] = [
        pltpu.VMEM((2, w_c, 16, _CHUNK_G), jnp.float32),
        pltpu.VMEM((2, w_c, 16, _CHUNK_G), jnp.float32),
    ]
    if channel_outer_out:
        scratch_shapes.append(pltpu.VMEM((2, n_grad_ch, w_c, _CHUNK_G), jnp.float32))
    scratch_shapes.extend(
        [
            pltpu.VMEM((2, tb, TPU_SUBLANES, p_pad), jnp.float32),
            pltpu.VMEM((2, tb, TPU_SUBLANES, p_pad), jnp.int32),
            pltpu.VMEM((2, tb, TPU_SUBLANES, p_pad), jnp.float32),
            pltpu.VMEM((2, tb, TPU_SUBLANES, p_pad), jnp.float32),
            pltpu.SemaphoreType.DMA((6,)),
        ]
    )
    if channel_outer_out:
        out_specs = [pl.BlockSpec(memory_space=pltpu.HBM)] * n_grad_ch
        out_shapes = tuple(
            jax.ShapeDtypeStruct((n_wins, w_c, _CHUNK_G), jnp.float32) for _ in range(n_grad_ch)
        )
    else:
        out_specs = [pl.BlockSpec(memory_space=pltpu.HBM)]
        out_shapes = (jax.ShapeDtypeStruct((n_wins, w_c, 16, _CHUNK_G), jnp.float32),)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=3,
        grid=(1,),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * 5,
        out_specs=out_specs,
        scratch_shapes=scratch_shapes,
    )
    res = pallas_tpu_call(
        kernel,
        out_shape=out_shapes,
        grid_spec=grid_spec,
        dimension_semantics=("arbitrary",),
        name="splatax_rasterize_3dgs_bwd_fused_tpu",
    )(cs_pad, ce_pad, meta_in, fused_win, st_in_b, lk_in_b, vr_in_b, va_in_b)
    if channel_outer_out:
        return tuple(r.reshape(mc_win, _CHUNK_G)[:max_chunks] for r in res)
    return res[0].reshape(mc_win, 16, _CHUNK_G)[:max_chunks]


def _fwd_pallas_tpu(
    geom_hbm: Array,  # [max_chunks, 8, 128]
    col_hbm: Array,  # [max_chunks, D_pad8, 128]
    chunk_starts: Array,  # [T] int32
    chunk_ends: Array,  # [T] int32
    bg_hbm: Array,  # [n_imgs, D_pad8] float32 (zeros when has_bg=False)
    *,
    n_imgs: int,
    th: int,
    tw: int,
    image_width: int,
    image_height: int,
    tile_size: int,
    d_pad8: int,
    has_bg: bool,
) -> tuple[Array, Array, Array]:
    """General 2-DMA Mosaic TPU forward rasterization kernel for arbitrary ``D <= 64``."""
    t_total = n_imgs * th * tw
    tiles_per_img = th * tw
    p_cnt = tile_size * tile_size
    p_pad = _tile_pixel_pad(tile_size)

    bg_tiled = jnp.broadcast_to(bg_hbm[:, :, None], (n_imgs, d_pad8, TPU_LANES))

    def kernel(
        cs_smem,
        ce_smem,
        geom_ref,
        col_ref,
        bg_ref,
        rgb_out_ref,
        state_out_ref,
        lastk_out_ref,
        geom_vmem,
        col_vmem,
        bg_vmem,
        rgb_vmem,
        state_vmem,
        lastk_vmem,
        sems,
    ):
        tid = pl.program_id(0)
        c_start = cs_smem[tid]
        c_end = ce_smem[tid]

        img_id = tid // tiles_per_img
        rem = tid - img_id * tiles_per_img
        ty = rem // tw
        tx = rem - ty * tw

        p_idx = jnp.arange(p_pad, dtype=jnp.int32)
        local_y = p_idx // tile_size
        local_x = p_idx - local_y * tile_size
        py = ty * tile_size + local_y
        px = tx * tile_size + local_x
        in_img = (p_idx < p_cnt) & (py < image_height) & (px < image_width)
        px_f = px.astype(jnp.float32) + 0.5
        py_f = py.astype(jnp.float32) + 0.5

        rgb_vmem[...] = jnp.zeros((d_pad8, p_pad), dtype=jnp.float32)
        z_row = jnp.zeros((p_pad,), dtype=jnp.float32)
        state_vmem[...] = jnp.stack(
            [
                jnp.ones((p_pad,), dtype=jnp.float32),
                jnp.where(in_img, 0.0, 1.0).astype(jnp.float32),
                px_f,
                py_f,
                z_row,
                z_row,
                z_row,
                z_row,
            ],
            axis=0,
        )
        lastk_vmem[...] = jnp.full((TPU_SUBLANES, p_pad), -1, dtype=jnp.int32)

        def _process_subchunk(g_sub: Array, c_sub: Array, base_k: Array) -> Array:
            st = state_vmem[...]
            t_cur = st[0:1, :]
            done_mask = st[1:2, :] > 0.5

            mx = jnp.broadcast_to(g_sub[:, 0:1], (_SUB_G, p_pad))
            my = jnp.broadcast_to(g_sub[:, 1:2], (_SUB_G, p_pad))
            c0 = jnp.broadcast_to(g_sub[:, 2:3], (_SUB_G, p_pad))
            c1 = jnp.broadcast_to(g_sub[:, 3:4], (_SUB_G, p_pad))
            c2 = jnp.broadcast_to(g_sub[:, 4:5], (_SUB_G, p_pad))
            opa = jnp.broadcast_to(g_sub[:, 5:6], (_SUB_G, p_pad))
            sval = jnp.broadcast_to(g_sub[:, 6:7], (_SUB_G, p_pad))

            dx = mx - jnp.broadcast_to(st[2:3, :], (_SUB_G, p_pad))
            dy = my - jnp.broadcast_to(st[3:4, :], (_SUB_G, p_pad))
            sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
            vis = jnp.exp(-jnp.maximum(sigma, 0.0))
            alpha = jnp.minimum(MAX_ALPHA, opa * vis)

            valid = (
                (sval > 0.5)
                & (~jnp.broadcast_to(done_mask, (_SUB_G, p_pad)))
                & (sigma >= 0.0)
                & (alpha >= ALPHA_THRESHOLD)
            )
            alpha_eff = jnp.where(valid, alpha, 0.0)
            excl_p, inc_p = prefix_prod_axis0(1.0 - alpha_eff)

            t_cur_b = jnp.broadcast_to(t_cur, (_SUB_G, p_pad))
            t_before = t_cur_b * excl_p
            t_after = t_cur_b * inc_p

            stop_hit = valid & (t_after <= TRANSMITTANCE_THRESHOLD)
            take = valid & (t_after > TRANSMITTANCE_THRESHOLD)

            w = jnp.where(take, alpha_eff * t_before, 0.0)
            rgb_delta = jnp.dot(c_sub.T, w, precision=jax.lax.Precision.HIGHEST)
            rgb_vmem[...] = rgb_vmem[...] + rgb_delta

            t_new = jnp.min(jnp.where(take, t_after, t_cur_b), axis=0)
            done_new = (st[1, :] > 0.5) | jnp.any(stop_hit, axis=0)

            z_r = jnp.zeros((p_pad,), dtype=jnp.float32)
            state_vmem[...] = jnp.stack(
                [
                    t_new,
                    jnp.where(done_new, 1.0, 0.0).astype(jnp.float32),
                    st[2, :],
                    st[3, :],
                    z_r,
                    z_r,
                    z_r,
                    z_r,
                ],
                axis=0,
            )

            k_ids_b = jnp.broadcast_to(
                base_k + jnp.arange(_SUB_G, dtype=jnp.int32)[:, None], (_SUB_G, p_pad)
            )
            chunk_last = jnp.max(jnp.where(take, k_ids_b, jnp.int32(-1)), axis=0)
            lk_new = jnp.maximum(lastk_vmem[0, :], chunk_last)
            lastk_vmem[...] = jnp.broadcast_to(lk_new[None, :], (TPU_SUBLANES, p_pad))
            return jnp.all(done_new)

        def _start_load(chunk_i, slot):
            pltpu.make_async_copy(geom_ref.at[chunk_i], geom_vmem.at[slot], sems.at[slot]).start()
            pltpu.make_async_copy(col_ref.at[chunk_i], col_vmem.at[slot], sems.at[slot]).start()

        def _wait_load(chunk_i, slot):
            pltpu.make_async_copy(geom_ref.at[chunk_i], geom_vmem.at[slot], sems.at[slot]).wait()
            pltpu.make_async_copy(col_ref.at[chunk_i], col_vmem.at[slot], sems.at[slot]).wait()

        def _run_chunks():
            _start_load(c_start, jnp.int32(0))

            def cond_fn(carry):
                c, active = carry
                return (c < c_end) & active

            def body_fn(carry):
                c, _ = carry
                slot = (c - c_start) & jnp.int32(1)
                nxt = jnp.int32(1) - slot
                _wait_load(c, slot)

                has_nxt = (c + jnp.int32(1)) < c_end
                jax.lax.cond(
                    has_nxt,
                    lambda: _start_load(c + jnp.int32(1), nxt),
                    lambda: None,
                )

                g_t = geom_vmem.at[slot][...].T
                c_t = col_vmem.at[slot][...].T
                chunk_base = (c - c_start) * jnp.int32(_CHUNK_G)

                all_done_0 = _process_subchunk(g_t[:_SUB_G, :], c_t[:_SUB_G, :], chunk_base)
                all_done_1 = jax.lax.cond(
                    all_done_0,
                    lambda: jnp.bool_(True),
                    lambda: _process_subchunk(
                        g_t[_SUB_G:, :], c_t[_SUB_G:, :], chunk_base + jnp.int32(_SUB_G)
                    ),
                )
                jax.lax.cond(
                    all_done_1 & has_nxt,
                    lambda: _wait_load(c + jnp.int32(1), nxt),
                    lambda: None,
                )
                return c + jnp.int32(1), ~all_done_1

            jax.lax.while_loop(cond_fn, body_fn, (c_start, jnp.bool_(True)))

        jax.lax.cond(c_start < c_end, _run_chunks, lambda: None)

        if has_bg:
            cp_bg = pltpu.make_async_copy(bg_ref.at[img_id], bg_vmem, sems.at[0])
            cp_bg.start()
            cp_bg.wait()
            bg_col = bg_vmem[:, 0:1]
            t_final_row = state_vmem[0:1, :]
            rgb_vmem[...] = rgb_vmem[...] + jnp.broadcast_to(
                bg_col, (d_pad8, p_pad)
            ) * jnp.broadcast_to(t_final_row, (d_pad8, p_pad))

        rgb_out_ref[...] = rgb_vmem[...]
        state_out_ref[...] = state_vmem[...]
        lastk_out_ref[...] = lastk_vmem[...]

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(t_total,),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec((None, d_pad8, p_pad), lambda tid, _cs, _ce: (tid, 0, 0)),
            pl.BlockSpec((None, TPU_SUBLANES, p_pad), lambda tid, _cs, _ce: (tid, 0, 0)),
            pl.BlockSpec((None, TPU_SUBLANES, p_pad), lambda tid, _cs, _ce: (tid, 0, 0)),
        ],
        scratch_shapes=[
            pltpu.VMEM((2, TPU_SUBLANES, _CHUNK_G), jnp.float32),
            pltpu.VMEM((2, d_pad8, _CHUNK_G), jnp.float32),
            pltpu.VMEM((d_pad8, TPU_LANES), jnp.float32),
            pltpu.VMEM((d_pad8, p_pad), jnp.float32),
            pltpu.VMEM((TPU_SUBLANES, p_pad), jnp.float32),
            pltpu.VMEM((TPU_SUBLANES, p_pad), jnp.int32),
            pltpu.SemaphoreType.DMA((2,)),
        ],
    )
    out_shapes = (
        jax.ShapeDtypeStruct((t_total, d_pad8, p_pad), jnp.float32),
        jax.ShapeDtypeStruct((t_total, TPU_SUBLANES, p_pad), jnp.float32),
        jax.ShapeDtypeStruct((t_total, TPU_SUBLANES, p_pad), jnp.int32),
    )
    return pallas_tpu_call(
        kernel,
        out_shape=out_shapes,
        grid_spec=grid_spec,
        dimension_semantics=("parallel",),
        name="splatax_rasterize_3dgs_fwd_tpu",
    )(chunk_starts, chunk_ends, geom_hbm, col_hbm, bg_tiled)


def _bwd_pallas_tpu(
    geom_hbm: Array,  # [max_chunks, 8, 128]
    col_hbm: Array,  # [max_chunks, D_pad8, 128]
    chunk_starts: Array,  # [T] int32
    chunk_ends: Array,  # [T] int32
    state_tiles: Array,  # [T, 8, P_pad] float32
    lastk_tiles: Array,  # [T, 8, P_pad] int32
    v_rgb_tiles: Array,  # [T, D_pad8, P_pad] float32
    v_amb_tiles: Array,  # [T, 8, P_pad] float32
    *,
    d_pad8: int,
    compute_absgrad: bool,
) -> tuple[Array, Array]:
    """General 2-DMA Mosaic TPU reverse-order backward kernel for arbitrary ``D <= 64``."""
    t_total = int(chunk_starts.shape[0])
    max_chunks = int(geom_hbm.shape[0])
    p_pad = int(state_tiles.shape[2])

    d_geom_init = jnp.zeros((max_chunks, TPU_SUBLANES, _CHUNK_G), dtype=jnp.float32)
    d_col_init = jnp.zeros((max_chunks, d_pad8, _CHUNK_G), dtype=jnp.float32)

    def kernel(
        cs_smem,
        ce_smem,
        geom_ref,
        col_ref,
        state_ref,
        lastk_ref,
        vrgb_ref,
        vamb_ref,
        _d_geom_in_ref,
        _d_col_in_ref,
        d_geom_ref,
        d_col_ref,
        geom_vmem,
        col_vmem,
        acc_vmem,
        dgeom_vmem,
        dcol_vmem,
        sems,
    ):
        tid = pl.program_id(0)
        c_start = cs_smem[tid]
        c_end = ce_smem[tid]

        st_in = state_ref[...]
        lk_row = lastk_ref[0, :]
        max_lk = jnp.max(lk_row)

        final_t_b = jnp.broadcast_to(st_in[0:1, :], (_SUB_G, p_pad))
        px_b = jnp.broadcast_to(st_in[2:3, :], (_SUB_G, p_pad))
        py_b = jnp.broadcast_to(st_in[3:4, :], (_SUB_G, p_pad))
        lk_b = jnp.broadcast_to(lk_row[None, :], (_SUB_G, p_pad))
        v_amb_b = jnp.broadcast_to(vamb_ref[0:1, :], (_SUB_G, p_pad))
        v_rgb = vrgb_ref[...]
        sub_arange = jnp.arange(_SUB_G, dtype=jnp.int32)[:, None]

        z_row = jnp.zeros((p_pad,), dtype=jnp.float32)
        acc_vmem[...] = jnp.stack(
            [st_in[0, :], z_row, z_row, z_row, z_row, z_row, z_row, z_row],
            axis=0,
        )

        last_active_c = jnp.minimum(
            c_start + (max_lk // jnp.int32(_CHUNK_G)),
            c_end - jnp.int32(1),
        )
        start_c = jnp.where(
            (c_start < c_end) & (max_lk >= jnp.int32(0)),
            last_active_c,
            c_start - jnp.int32(1),
        )

        def _bwd_subchunk(g_sub: Array, c_sub: Array, base_k: Array) -> tuple[Array, Array]:
            acc = acc_vmem[...]
            t_cur_b = jnp.broadcast_to(acc[0:1, :], (_SUB_G, p_pad))
            s_cur_b = jnp.broadcast_to(acc[1:2, :], (_SUB_G, p_pad))

            mx = jnp.broadcast_to(g_sub[:, 0:1], (_SUB_G, p_pad))
            my = jnp.broadcast_to(g_sub[:, 1:2], (_SUB_G, p_pad))
            c0 = jnp.broadcast_to(g_sub[:, 2:3], (_SUB_G, p_pad))
            c1 = jnp.broadcast_to(g_sub[:, 3:4], (_SUB_G, p_pad))
            c2 = jnp.broadcast_to(g_sub[:, 4:5], (_SUB_G, p_pad))
            opa = jnp.broadcast_to(g_sub[:, 5:6], (_SUB_G, p_pad))
            sval = jnp.broadcast_to(g_sub[:, 6:7], (_SUB_G, p_pad))

            k_ids_b = jnp.broadcast_to(base_k + sub_arange, (_SUB_G, p_pad))
            in_range = (sval > 0.5) & (lk_b >= jnp.int32(0)) & (k_ids_b <= lk_b)

            dx = mx - px_b
            dy = my - py_b
            sigma = 0.5 * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
            vis = jnp.exp(-jnp.maximum(sigma, 0.0))
            raw_alpha = opa * vis
            alpha = jnp.minimum(MAX_ALPHA, raw_alpha)
            valid = in_range & (sigma >= 0.0) & (alpha >= ALPHA_THRESHOLD)

            ra = jnp.where(valid, 1.0 / jnp.maximum(MIN_ONE_MINUS_ALPHA, 1.0 - alpha), 1.0)
            suf_ra = suffix_prod_axis0(ra)
            t_before = t_cur_b * suf_ra
            fac = jnp.where(valid, alpha * t_before, 0.0)

            c_dot_v = jnp.dot(c_sub, v_rgb, precision=jax.lax.Precision.HIGHEST)
            contrib = fac * c_dot_v
            excl_s, total_s = suffix_excl_sum_axis0(contrib)
            s_after = s_cur_b + excl_s

            z_r = jnp.zeros((p_pad,), dtype=jnp.float32)
            acc_vmem[...] = jnp.stack(
                [t_before[0, :], acc[1, :] + total_s[0, :], z_r, z_r, z_r, z_r, z_r, z_r],
                axis=0,
            )

            v_alpha_term = jnp.where(
                valid,
                t_before * c_dot_v - ra * s_after + final_t_b * ra * v_amb_b,
                0.0,
            )
            unclamped = valid & (raw_alpha <= MAX_ALPHA)
            v_sigma = jnp.where(unclamped, -raw_alpha * v_alpha_term, 0.0)
            g_opa = jnp.where(unclamped, vis * v_alpha_term, 0.0)
            g_con0 = 0.5 * v_sigma * dx * dx
            g_con1 = v_sigma * dx * dy
            g_con2 = 0.5 * v_sigma * dy * dy
            g_mx = v_sigma * (c0 * dx + c1 * dy)
            g_my = v_sigma * (c1 * dx + c2 * dy)

            d_mx = jnp.sum(g_mx, axis=1)
            d_my = jnp.sum(g_my, axis=1)
            d_c0 = jnp.sum(g_con0, axis=1)
            d_c1 = jnp.sum(g_con1, axis=1)
            d_c2 = jnp.sum(g_con2, axis=1)
            d_opa = jnp.sum(g_opa, axis=1)
            if compute_absgrad:
                d_ax = jnp.sum(jnp.abs(g_mx), axis=1)
                d_ay = jnp.sum(jnp.abs(g_my), axis=1)
            else:
                z64 = jnp.zeros((_SUB_G,), dtype=jnp.float32)
                d_ax = z64
                d_ay = z64

            d_g_sub = jnp.stack([d_mx, d_my, d_c0, d_c1, d_c2, d_opa, d_ax, d_ay], axis=0)
            d_c_sub = jnp.dot(v_rgb, fac.T, precision=jax.lax.Precision.HIGHEST)
            return d_g_sub, d_c_sub

        def _start_read(chunk_i, rslot):
            pltpu.make_async_copy(geom_ref.at[chunk_i], geom_vmem.at[rslot], sems.at[rslot]).start()
            pltpu.make_async_copy(col_ref.at[chunk_i], col_vmem.at[rslot], sems.at[rslot]).start()

        def _wait_read(chunk_i, rslot):
            pltpu.make_async_copy(geom_ref.at[chunk_i], geom_vmem.at[rslot], sems.at[rslot]).wait()
            pltpu.make_async_copy(col_ref.at[chunk_i], col_vmem.at[rslot], sems.at[rslot]).wait()

        def _start_write(chunk_i, wslot):
            wsem = jnp.int32(2) + wslot
            pltpu.make_async_copy(
                dgeom_vmem.at[wslot], d_geom_ref.at[chunk_i], sems.at[wsem]
            ).start()
            pltpu.make_async_copy(
                dcol_vmem.at[wslot], d_col_ref.at[chunk_i], sems.at[wsem]
            ).start()

        def _wait_write(chunk_i, wslot):
            wsem = jnp.int32(2) + wslot
            pltpu.make_async_copy(
                dgeom_vmem.at[wslot], d_geom_ref.at[chunk_i], sems.at[wsem]
            ).wait()
            pltpu.make_async_copy(
                dcol_vmem.at[wslot], d_col_ref.at[chunk_i], sems.at[wsem]
            ).wait()

        def _run_bwd_chunks():
            _start_read(start_c, jnp.int32(0))

            def cond_fn(c):
                return c >= c_start

            def body_fn(c):
                step = start_c - c
                slot = step & jnp.int32(1)
                nxt = jnp.int32(1) - slot

                _wait_read(c, slot)
                has_nxt = c > c_start
                jax.lax.cond(
                    has_nxt,
                    lambda: _start_read(c - jnp.int32(1), nxt),
                    lambda: None,
                )

                g_t = geom_vmem.at[slot][...].T
                c_t = col_vmem.at[slot][...].T
                chunk_base = (c - c_start) * jnp.int32(_CHUNK_G)

                dg1, dc1 = jax.lax.cond(
                    max_lk >= chunk_base + jnp.int32(_SUB_G),
                    lambda: _bwd_subchunk(
                        g_t[_SUB_G:, :], c_t[_SUB_G:, :], chunk_base + jnp.int32(_SUB_G)
                    ),
                    lambda: (
                        jnp.zeros((TPU_SUBLANES, _SUB_G), dtype=jnp.float32),
                        jnp.zeros((d_pad8, _SUB_G), dtype=jnp.float32),
                    ),
                )
                dg0, dc0 = _bwd_subchunk(g_t[:_SUB_G, :], c_t[:_SUB_G, :], chunk_base)

                jax.lax.cond(
                    step >= jnp.int32(2),
                    lambda: _wait_write(c + jnp.int32(2), slot),
                    lambda: None,
                )
                dgeom_vmem.at[slot][...] = jnp.concatenate([dg0, dg1], axis=1)
                dcol_vmem.at[slot][...] = jnp.concatenate([dc0, dc1], axis=1)
                _start_write(c, slot)
                return c - jnp.int32(1)

            jax.lax.while_loop(cond_fn, body_fn, start_c)

            total_steps = start_c - c_start + jnp.int32(1)
            last_slot = (total_steps - jnp.int32(1)) & jnp.int32(1)
            prev_slot = jnp.int32(1) - last_slot
            _wait_write(c_start, last_slot)
            jax.lax.cond(
                total_steps >= jnp.int32(2),
                lambda: _wait_write(c_start + jnp.int32(1), prev_slot),
                lambda: None,
            )

        jax.lax.cond(start_c >= c_start, _run_bwd_chunks, lambda: None)

    in_st_spec = pl.BlockSpec((None, TPU_SUBLANES, p_pad), lambda tid, _cs, _ce: (tid, 0, 0))
    in_vr_spec = pl.BlockSpec((None, d_pad8, p_pad), lambda tid, _cs, _ce: (tid, 0, 0))
    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=2,
        grid=(t_total,),
        in_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
            in_st_spec,
            in_st_spec,
            in_vr_spec,
            in_st_spec,
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        out_specs=[
            pl.BlockSpec(memory_space=pltpu.HBM),
            pl.BlockSpec(memory_space=pltpu.HBM),
        ],
        scratch_shapes=[
            pltpu.VMEM((2, TPU_SUBLANES, _CHUNK_G), jnp.float32),
            pltpu.VMEM((2, d_pad8, _CHUNK_G), jnp.float32),
            pltpu.VMEM((TPU_SUBLANES, p_pad), jnp.float32),
            pltpu.VMEM((2, TPU_SUBLANES, _CHUNK_G), jnp.float32),
            pltpu.VMEM((2, d_pad8, _CHUNK_G), jnp.float32),
            pltpu.SemaphoreType.DMA((4,)),
        ],
    )
    out_shapes = (
        jax.ShapeDtypeStruct((max_chunks, TPU_SUBLANES, _CHUNK_G), jnp.float32),
        jax.ShapeDtypeStruct((max_chunks, d_pad8, _CHUNK_G), jnp.float32),
    )
    interpret: Any = pltpu.InterpretParams() if use_tpu_interpret() else False
    return pl.pallas_call(
        kernel,
        out_shape=out_shapes,
        grid_spec=grid_spec,
        input_output_aliases={8: 0, 9: 1},
        compiler_params=pltpu.CompilerParams(dimension_semantics=("parallel",)),
        interpret=interpret,
        name="splatax_rasterize_3dgs_bwd_tpu",
    )(
        chunk_starts,
        chunk_ends,
        geom_hbm,
        col_hbm,
        state_tiles,
        lastk_tiles,
        v_rgb_tiles,
        v_amb_tiles,
        d_geom_init,
        d_col_init,
    )


def _tiles_to_image(
    rgb_tiles: Array,  # [T, D_pad8, P_pad]
    state_tiles: Array,  # [T, 8, P_pad]
    *,
    n_imgs: int,
    th: int,
    tw: int,
    image_height: int,
    image_width: int,
    tile_size: int,
    d_dim: int,
) -> tuple[Array, Array]:
    """Unpack per-tile ``[T, C, P_pad]`` outputs into ``(rgb [I,H,W,D], alpha [I,H,W,1])``."""
    p_cnt = tile_size * tile_size
    rgb_5d = rgb_tiles[:, :d_dim, :p_cnt].reshape(n_imgs, th, tw, d_dim, tile_size, tile_size)
    rgb_img = jnp.transpose(rgb_5d, (0, 1, 4, 2, 5, 3)).reshape(
        n_imgs, th * tile_size, tw * tile_size, d_dim
    )[:, :image_height, :image_width, :]
    t_5d = state_tiles[:, 0, :p_cnt].reshape(n_imgs, th, tw, tile_size, tile_size)
    final_t_img = jnp.transpose(t_5d, (0, 1, 3, 2, 4)).reshape(
        n_imgs, th * tile_size, tw * tile_size
    )[:, :image_height, :image_width]
    alpha_img = (1.0 - final_t_img)[..., None]
    return rgb_img, alpha_img


def _image_to_tiles(
    v_rgb: Array,  # [I, H, W, D]
    v_amb: Array,  # [I, H, W]
    *,
    n_imgs: int,
    th: int,
    tw: int,
    tile_size: int,
    d_pad8: int,
) -> tuple[Array, Array]:
    """Pack image-space cotangents into tile-aligned ``([T, D_pad8, P_pad], [T, 8, P_pad])``."""
    t_total = n_imgs * th * tw
    h_pad = th * tile_size
    w_pad = tw * tile_size
    d_dim = int(v_rgb.shape[-1])
    p_cnt = tile_size * tile_size
    p_pad = _tile_pixel_pad(tile_size)

    vr = v_rgb.astype(jnp.float32)
    va = v_amb.astype(jnp.float32)
    if h_pad > vr.shape[1] or w_pad > vr.shape[2]:
        vr = jnp.pad(vr, ((0, 0), (0, h_pad - vr.shape[1]), (0, w_pad - vr.shape[2]), (0, 0)))
        va = jnp.pad(va, ((0, 0), (0, h_pad - va.shape[1]), (0, w_pad - va.shape[2])))

    vr_t = jnp.transpose(
        vr.reshape(n_imgs, th, tile_size, tw, tile_size, d_dim), (0, 1, 3, 5, 2, 4)
    ).reshape(t_total, d_dim, p_cnt)
    if d_pad8 > d_dim:
        vr_t = pad_axis(vr_t, 1, d_pad8, 0.0)
    if p_pad > p_cnt:
        vr_t = pad_axis(vr_t, 2, p_pad, 0.0)

    va_t = jnp.transpose(
        va.reshape(n_imgs, th, tile_size, tw, tile_size), (0, 1, 3, 2, 4)
    ).reshape(t_total, 1, p_cnt)
    va_t = pad_axis(va_t, 1, TPU_SUBLANES, 0.0)
    if p_pad > p_cnt:
        va_t = pad_axis(va_t, 2, p_pad, 0.0)
    return vr_t, va_t


def _deinterleave_active_chunks_tpu(
    src_hbm: Array,  # [max_chunks, R, 128] float32 (max_chunks % 8 == 0)
    active_chunks: Array,  # scalar int32
    row_indices: tuple[int, ...],
) -> tuple[Array, ...]:
    """Extract selected channel rows ``[max_chunks, 128]`` touching only ``[0, active_chunks)``.

    Uses double-buffered bulk 64-chunk (512 KiB) streaming when ``max_chunks`` is 64-aligned so
    9-channel extraction runs near peak 1.64 TB/s HBM bandwidth (~0.79 ms vs 4.0 ms at blk=8).
    """
    max_chunks, n_rows, _ = src_hbm.shape
    blk_c = 64 if (not use_tpu_interpret() and max_chunks >= 64 and (max_chunks % 64) == 0) else 8
    n_out = len(row_indices)
    act_1 = active_chunks.reshape(1).astype(jnp.int32)

    def kernel(act_smem, src_ref, *rest):
        out_refs = rest[:n_out]
        in_vm, out_vm, sems = rest[n_out], rest[n_out + 1], rest[n_out + 2]
        n_act_b = (act_smem[0] + jnp.int32(blk_c - 1)) // jnp.int32(blk_c)

        def _sr(b, slot):
            pltpu.make_async_copy(
                src_ref.at[pl.ds(b * blk_c, blk_c)], in_vm.at[slot], sems.at[slot]
            ).start()

        def _wr(b, slot):
            pltpu.make_async_copy(
                src_ref.at[pl.ds(b * blk_c, blk_c)], in_vm.at[slot], sems.at[slot]
            ).wait()

        def _sw(b, slot):
            ws = sems.at[jnp.int32(2) + slot]
            for k in range(n_out):
                pltpu.make_async_copy(
                    out_vm.at[slot, k], out_refs[k].at[pl.ds(b * blk_c, blk_c)], ws
                ).start()

        def _ww(b, slot):
            ws = sems.at[jnp.int32(2) + slot]
            for k in range(n_out):
                pltpu.make_async_copy(
                    out_vm.at[slot, k], out_refs[k].at[pl.ds(b * blk_c, blk_c)], ws
                ).wait()

        def _run():
            _sr(jnp.int32(0), jnp.int32(0))

            def _body(b, _):
                slot = b & jnp.int32(1)
                nxt = jnp.int32(1) - slot
                _wr(b, slot)
                jax.lax.cond(
                    (b + jnp.int32(1)) < n_act_b, lambda: _sr(b + jnp.int32(1), nxt), lambda: None
                )
                jax.lax.cond(
                    b >= jnp.int32(2), lambda: _ww(b - jnp.int32(2), slot), lambda: None
                )
                x = in_vm.at[slot][...]  # [blk_c, R, 128]
                for k, r in enumerate(row_indices):
                    out_vm.at[slot, k][...] = x[:, r, :]
                _sw(b, slot)
                return None

            jax.lax.fori_loop(0, n_act_b, _body, None)
            last_b = n_act_b - jnp.int32(1)
            _ww(last_b, last_b & jnp.int32(1))
            jax.lax.cond(
                n_act_b >= jnp.int32(2),
                lambda: _ww(n_act_b - jnp.int32(2), (n_act_b - jnp.int32(2)) & jnp.int32(1)),
                lambda: None,
            )

        jax.lax.cond(n_act_b > jnp.int32(0), _run, lambda: None)

    grid_spec = pltpu.PrefetchScalarGridSpec(
        num_scalar_prefetch=1,
        grid=(1,),
        in_specs=[pl.BlockSpec(memory_space=pltpu.HBM)],
        out_specs=[pl.BlockSpec(memory_space=pltpu.HBM)] * n_out,
        scratch_shapes=[
            pltpu.VMEM((2, blk_c, n_rows, _CHUNK_G), jnp.float32),
            pltpu.VMEM((2, n_out, blk_c, _CHUNK_G), jnp.float32),
            pltpu.SemaphoreType.DMA((4,)),
        ],
    )
    out_shapes = tuple(
        jax.ShapeDtypeStruct((max_chunks, _CHUNK_G), jnp.float32) for _ in range(n_out)
    )
    return pallas_tpu_call(
        kernel,
        out_shape=out_shapes,
        grid_spec=grid_spec,
        dimension_semantics=("arbitrary",),
        name=f"splatax_deinterleave_active_{n_out}ch",
    )(act_1, src_hbm)


def _scatter_chunk_grads(
    packed_fids: Array,  # [max_chunks, 128]
    d_geom_hbm: Array | None,  # [max_chunks, 8, 128] (or None if d_fused_hbm/d_ch_list provided)
    d_col_hbm: Array | None,  # [max_chunks, D_pad8, 128] (or None if d_fused_hbm/d_ch_list provided)
    m_total: int,
    d_dim: int,
    *,
    d_fused_hbm: Array | None = None,  # [max_chunks, 16, 128] when use_fused=True
    d_ch_list: Sequence[Array] | None = None,  # direct channel-outer [max_chunks, 128] list
    active_chunks: Array | None = None,
    compute_absgrad: bool,
    deterministic: bool,
) -> tuple[Array, Array, Array, Array, Array | None]:
    """Reduce per-chunk gradients into per-Gaussian gradients ``(v_m2d, v_con, v_col, v_opa, v_abs)``."""
    max_chunks = int(packed_fids.shape[0])
    if not deterministic and has_tpu_sparsecore():
        act_c = (
            jnp.int32(max_chunks)
            if active_chunks is None
            else active_chunks.reshape(()).astype(jnp.int32)
        )
        n_geom = 8 if compute_absgrad else 6
        if d_ch_list is not None:
            ch_inputs = tuple(d_ch_list)
        elif d_fused_hbm is not None:
            if max_chunks > 2_048 and max_chunks % 8 == 0:
                rows = (*range(n_geom), *(TPU_SUBLANES + c for c in range(d_dim)))
                ch_inputs = _deinterleave_active_chunks_tpu(d_fused_hbm, act_c, rows)
            else:
                g_src = tuple(d_fused_hbm[:, r, :] for r in range(n_geom))
                c_src = tuple(d_fused_hbm[:, TPU_SUBLANES + r, :] for r in range(d_dim))
                ch_inputs = (*g_src, *c_src)
        else:
            assert d_geom_hbm is not None and d_col_hbm is not None
            if max_chunks > 2_048 and max_chunks % 8 == 0:
                g_src = _deinterleave_active_chunks_tpu(d_geom_hbm, act_c, tuple(range(n_geom)))
                c_src = _deinterleave_active_chunks_tpu(d_col_hbm, act_c, tuple(range(d_dim)))
            else:
                g_src = tuple(d_geom_hbm[:, r, :] for r in range(n_geom))
                c_src = tuple(d_col_hbm[:, r, :] for r in range(d_dim))
            ch_inputs = (*g_src, *c_src)

        all_chs = sc_scatter_add_multi_1d_chunks(ch_inputs, packed_fids, act_c, m_total)
        g_chs = all_chs[:n_geom]
        c_chs = all_chs[n_geom:]
        v_m2d = jnp.stack([g_chs[0], g_chs[1]], axis=1)
        v_con = jnp.stack([g_chs[2], g_chs[3], g_chs[4]], axis=1)
        v_opa = g_chs[5]
        v_abs = jnp.stack([g_chs[6], g_chs[7]], axis=1) if compute_absgrad else None
        v_col = jnp.stack(c_chs, axis=1)
        return v_m2d, v_con, v_col, v_opa, v_abs

    if d_fused_hbm is not None:
        d_geom_hbm = d_fused_hbm[:, :TPU_SUBLANES, :]
        d_col_hbm = d_fused_hbm[:, TPU_SUBLANES:, :]
    assert d_geom_hbm is not None and d_col_hbm is not None
    fids_flat = packed_fids.reshape(-1)  # [S], dummy = m_total
    dg_flat = jnp.transpose(d_geom_hbm, (0, 2, 1)).reshape(-1, TPU_SUBLANES)
    dc_flat = jnp.transpose(d_col_hbm[:, :d_dim, :], (0, 2, 1)).reshape(-1, d_dim)

    if deterministic:
        order = jnp.argsort(fids_flat, stable=True)
        sfids = fids_flat[order]
        v_geom_all = jax.ops.segment_sum(
            dg_flat[order], sfids, num_segments=m_total + 1, indices_are_sorted=True
        )[:m_total]
        v_col = jax.ops.segment_sum(
            dc_flat[order], sfids, num_segments=m_total + 1, indices_are_sorted=True
        )[:m_total]
    else:
        # mode='drop' discards dummy indices (fids == m_total) without sentinel hotspot contention.
        n_geom = TPU_SUBLANES if compute_absgrad else 6
        both = jnp.concatenate([dg_flat[:, :n_geom], dc_flat], axis=1)
        reduced = jnp.zeros((m_total, n_geom + d_dim), dtype=jnp.float32).at[fids_flat].add(
            both, mode="drop"
        )
        v_geom_all = reduced[:, :n_geom]
        v_col = reduced[:, n_geom:]

    v_m2d = v_geom_all[:, 0:2]
    v_con = v_geom_all[:, 2:5]
    v_opa = v_geom_all[:, 5]
    v_abs = v_geom_all[:, 6:8] if compute_absgrad else None
    return v_m2d, v_con, v_col, v_opa, v_abs


def rasterize_3dgs_tpu(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    absgrad: bool = False,
    *,
    absgrad_carrier: Array | None = None,
    pair_count: Array | None = None,
    has_alpha_grad: bool = True,
    deterministic: bool = False,
    prepacked_chunks: tuple[Array, Array, Array] | None = None,
) -> tuple[Array, Array]:
    """Differentiable Pallas Mosaic TPU 3DGS tile rasterizer."""
    offsets_shape = isect_offsets.shape
    th, tw = int(offsets_shape[-2]), int(offsets_shape[-1])
    batch_img_shape = offsets_shape[:-2]
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    d_dim = int(colors.shape[-1])
    d_pad8 = align_up(d_dim, TPU_SUBLANES)
    use_fused = d_dim <= TPU_SUBLANES

    m2d_flat = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1, 2)
    con_flat = jnp.asarray(conics, dtype=jnp.float32).reshape(-1, 3)
    col_flat = jnp.asarray(colors, dtype=jnp.float32).reshape(-1, d_dim)
    opa_flat = jnp.asarray(opacities, dtype=jnp.float32).reshape(-1)
    offsets_3d = jnp.asarray(isect_offsets).reshape(n_imgs, th, tw)
    fids_1d = jnp.asarray(flatten_ids, dtype=jnp.int32).reshape(-1)

    bg_2d = (
        None
        if backgrounds is None
        else _normalize_backgrounds(
            backgrounds, batch_img_shape, n_imgs, d_dim, jnp.float32
        ).reshape(n_imgs, d_dim)
    )
    masks_3d = (
        None
        if masks is None
        else _normalize_tile_masks(masks, batch_img_shape, n_imgs, th, tw, jnp.bool_).reshape(
            n_imgs, th, tw
        )
    )

    # Fast exact path when there are zero intersections.
    if prepacked_chunks is None and int(fids_1d.shape[0]) == 0:
        if bg_2d is not None:
            rgb = jnp.broadcast_to(
                bg_2d[:, None, None, :], (n_imgs, image_height, image_width, d_dim)
            )
        else:
            rgb = jnp.zeros((n_imgs, image_height, image_width, d_dim), dtype=jnp.float32)
        alpha = jnp.zeros((n_imgs, image_height, image_width, 1), dtype=jnp.float32)
        return (
            rgb.reshape(*batch_img_shape, image_height, image_width, d_dim),
            alpha.reshape(*batch_img_shape, image_height, image_width, 1),
        )

    has_bg = bg_2d is not None
    bg_arg = jnp.zeros((n_imgs, d_dim), dtype=jnp.float32) if not has_bg else bg_2d
    has_carrier = absgrad and absgrad_carrier is not None
    carrier_arg = (
        jnp.asarray(absgrad_carrier, dtype=jnp.float32).reshape(-1, 2)
        if has_carrier
        else jnp.zeros_like(m2d_flat)
    )
    has_mask = masks_3d is not None
    masks_arg = jnp.zeros((1,), dtype=jnp.bool_) if masks_3d is None else masks_3d
    has_pc = pair_count is not None
    pc_arg = (
        jnp.zeros((1,), dtype=jnp.int32)
        if pair_count is None
        else jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
    )
    has_prepacked = (prepacked_chunks is not None) and (not has_mask)
    if has_prepacked:
        assert prepacked_chunks is not None
        pp_cs_arg, pp_ce_arg, pp_pf_arg = prepacked_chunks
    else:
        pp_cs_arg = jnp.zeros((1,), dtype=jnp.int32)
        pp_ce_arg = jnp.zeros((1,), dtype=jnp.int32)
        pp_pf_arg = jnp.zeros((1, 1), dtype=jnp.int32)

    active_only_tpu = (not deterministic) and has_tpu_sparsecore()
    use_bf16 = (not deterministic) and use_tpu_bf16()
    fwd_dot_prec = (
        jax.lax.Precision.HIGHEST
        if (deterministic or use_tpu_interpret())
        else jax.lax.Precision.HIGH
    )

    def _tile_lens_from_off(off_a, fid_a, pc_a):
        flat_off = off_a.reshape(-1).astype(jnp.int32)
        end_s = (
            pc_a.reshape(1).astype(jnp.int32)
            if has_pc
            else jnp.asarray([int(fid_a.shape[0])], dtype=jnp.int32)
        )
        t_ends = jnp.concatenate([flat_off[1:], end_s], axis=0)
        return jnp.maximum(t_ends - flat_off, jnp.int32(0))

    @functools.partial(jax.custom_vjp)
    @vary_outputs
    def _rast_op(
        m2d, con, col, opa, bg, carrier, off_a, fid_a, msk_a, pc_a, pp_cs, pp_ce, pp_pf
    ):
        del carrier
        bg_pad = pad_axis(bg, 1, d_pad8, 0.0) if d_pad8 > d_dim else bg
        pp_arg = (pp_cs, pp_ce, pp_pf) if has_prepacked else None
        if use_fused:
            fused_hbm, cs, ce, _ = _pack_tile_chunks_fused(
                m2d,
                con,
                col,
                opa,
                off_a,
                fid_a,
                msk_a if has_mask else None,
                pc_a if has_pc else None,
                active_only_fids=active_only_tpu,
                prepacked_chunks=pp_arg,
                allow_channel_outer=True,
            )
            rgb_tiles, state_tiles, _ = _fwd_pallas_tpu_fused(
                fused_hbm,
                cs,
                ce,
                bg_pad,
                n_imgs=n_imgs,
                th=th,
                tw=tw,
                image_width=image_width,
                image_height=image_height,
                tile_size=tile_size,
                d_dim=d_dim,
                has_bg=has_bg,
                need_lastk=False,
                dot_precision=fwd_dot_prec,
                use_bf16=use_bf16,
                tile_lens=_tile_lens_from_off(off_a, fid_a, pc_a),
            )
        else:
            geom_hbm, col_hbm, cs, ce, _, _ = _pack_tile_chunks(
                m2d,
                con,
                col,
                opa,
                off_a,
                fid_a,
                msk_a if has_mask else None,
                pc_a if has_pc else None,
                active_only_fids=active_only_tpu,
                prepacked_chunks=pp_arg,
            )
            rgb_tiles, state_tiles, _ = _fwd_pallas_tpu(
                geom_hbm,
                col_hbm,
                cs,
                ce,
                bg_pad,
                n_imgs=n_imgs,
                th=th,
                tw=tw,
                image_width=image_width,
                image_height=image_height,
                tile_size=tile_size,
                d_pad8=d_pad8,
                has_bg=has_bg,
            )
        return _tiles_to_image(
            rgb_tiles,
            state_tiles,
            n_imgs=n_imgs,
            th=th,
            tw=tw,
            image_height=image_height,
            image_width=image_width,
            tile_size=tile_size,
            d_dim=d_dim,
        )

    def _rast_fwd(
        m2d, con, col, opa, bg, carrier, off_a, fid_a, msk_a, pc_a, pp_cs, pp_ce, pp_pf
    ):
        del carrier
        bg_pad = pad_axis(bg, 1, d_pad8, 0.0) if d_pad8 > d_dim else bg
        pp_arg = (pp_cs, pp_ce, pp_pf) if has_prepacked else None
        if use_fused:
            fused_hbm, cs, ce, packed_fids = _pack_tile_chunks_fused(
                m2d,
                con,
                col,
                opa,
                off_a,
                fid_a,
                msk_a if has_mask else None,
                pc_a if has_pc else None,
                active_only_fids=active_only_tpu,
                prepacked_chunks=pp_arg,
            )
            rgb_tiles, state_tiles, lastk_tiles = _fwd_pallas_tpu_fused(
                fused_hbm,
                cs,
                ce,
                bg_pad,
                n_imgs=n_imgs,
                th=th,
                tw=tw,
                image_width=image_width,
                image_height=image_height,
                tile_size=tile_size,
                d_dim=d_dim,
                has_bg=has_bg,
                need_lastk=True,
                dot_precision=fwd_dot_prec,
                use_bf16=use_bf16,
                tile_lens=_tile_lens_from_off(off_a, fid_a, pc_a),
            )
            assert lastk_tiles is not None
            assert not isinstance(fused_hbm, tuple)
            packed_payload: tuple[Array, ...] = (fused_hbm,)
        else:
            geom_hbm, col_hbm, cs, ce, packed_fids, _ = _pack_tile_chunks(
                m2d,
                con,
                col,
                opa,
                off_a,
                fid_a,
                msk_a if has_mask else None,
                pc_a if has_pc else None,
                active_only_fids=active_only_tpu,
                prepacked_chunks=pp_arg,
            )
            rgb_tiles, state_tiles, lastk_tiles = _fwd_pallas_tpu(
                geom_hbm,
                col_hbm,
                cs,
                ce,
                bg_pad,
                n_imgs=n_imgs,
                th=th,
                tw=tw,
                image_width=image_width,
                image_height=image_height,
                tile_size=tile_size,
                d_pad8=d_pad8,
                has_bg=has_bg,
            )
            packed_payload = (geom_hbm, col_hbm)
        rgb_img, alpha_img = _tiles_to_image(
            rgb_tiles,
            state_tiles,
            n_imgs=n_imgs,
            th=th,
            tw=tw,
            image_height=image_height,
            image_width=image_width,
            tile_size=tile_size,
            d_dim=d_dim,
        )
        res = (packed_payload, cs, ce, packed_fids, state_tiles, lastk_tiles, bg, alpha_img)
        return (rgb_img, alpha_img), res

    def _rast_bwd(res, cotangents):
        packed_payload, cs, ce, packed_fids, state_tiles, lastk_tiles, bg, alpha_img = res
        v_rgb, v_alpha = cotangents
        v_rgb = jnp.asarray(v_rgb, dtype=jnp.float32)
        final_t_img = 1.0 - alpha_img[..., 0]

        v_a_2d = (
            jnp.asarray(v_alpha, dtype=jnp.float32)[..., 0]
            if has_alpha_grad
            else jnp.zeros((n_imgs, image_height, image_width), dtype=jnp.float32)
        )
        if has_bg:
            v_bg = jnp.sum(final_t_img[..., None] * v_rgb, axis=(1, 2))
            bg_dot = jnp.sum(bg[:, None, None, :] * v_rgb, axis=-1)
            v_amb = v_a_2d - bg_dot
        else:
            v_bg = jnp.zeros_like(bg)
            v_amb = v_a_2d

        v_rgb_tiles, v_amb_tiles = _image_to_tiles(
            v_rgb,
            v_amb,
            n_imgs=n_imgs,
            th=th,
            tw=tw,
            tile_size=tile_size,
            d_pad8=d_pad8,
        )
        if use_fused:
            (fused_hbm,) = packed_payload
            if active_only_tpu:
                bwd_res = _bwd_pallas_tpu_fused(
                    fused_hbm,
                    cs,
                    ce,
                    state_tiles,
                    lastk_tiles,
                    v_rgb_tiles,
                    v_amb_tiles,
                    d_dim=d_dim,
                    compute_absgrad=has_carrier,
                    zero_tail=False,
                    channel_outer_out=True,
                    th=th,
                    tw=tw,
                    tile_size=tile_size,
                    use_bf16=use_bf16,
                )
                assert isinstance(bwd_res, tuple)
                d_ch_list: Sequence[Array] | None = bwd_res
                d_fused_hbm: Array | None = None
            else:
                bwd_res = _bwd_pallas_tpu_fused(
                    fused_hbm,
                    cs,
                    ce,
                    state_tiles,
                    lastk_tiles,
                    v_rgb_tiles,
                    v_amb_tiles,
                    d_dim=d_dim,
                    compute_absgrad=has_carrier,
                    zero_tail=True,
                    channel_outer_out=False,
                    th=th,
                    tw=tw,
                    tile_size=tile_size,
                    use_bf16=use_bf16,
                )
                assert not isinstance(bwd_res, tuple)
                d_fused_hbm = bwd_res
                d_ch_list = None
            d_geom_hbm = None
            d_col_hbm = None
        else:
            geom_hbm, col_hbm = packed_payload
            d_fused_hbm = None
            d_ch_list = None
            d_geom_hbm, d_col_hbm = _bwd_pallas_tpu(
                geom_hbm,
                col_hbm,
                cs,
                ce,
                state_tiles,
                lastk_tiles,
                v_rgb_tiles,
                v_amb_tiles,
                d_pad8=d_pad8,
                compute_absgrad=has_carrier,
            )

        m_total = int(m2d_flat.shape[0])
        v_m2d, v_con, v_col, v_opa, v_abs = _scatter_chunk_grads(
            packed_fids,
            d_geom_hbm,
            d_col_hbm,
            m_total,
            d_dim,
            d_fused_hbm=d_fused_hbm,
            d_ch_list=d_ch_list,
            active_chunks=ce[-1],
            compute_absgrad=has_carrier,
            deterministic=deterministic,
        )
        return (
            v_m2d,
            v_con,
            v_col,
            v_opa,
            v_bg,
            jnp.zeros_like(m2d_flat) if v_abs is None else v_abs,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    _rast_op.defvjp(vma_fwd(_rast_fwd), vma_bwd(_rast_bwd))
    rgb, alpha = _rast_op(
        m2d_flat,
        con_flat,
        col_flat,
        opa_flat,
        bg_arg,
        carrier_arg,
        offsets_3d,
        fids_1d,
        masks_arg,
        pc_arg,
        pp_cs_arg,
        pp_ce_arg,
        pp_pf_arg,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, d_dim),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
    )


__all__ = ["rasterize_3dgs_tpu"]
