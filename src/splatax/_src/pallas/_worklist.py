# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""LPT tile-order and Split-K worklist builders for Pallas rasterizers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
from jax import (
    Array,
    pallas as pl,
)
from jax.experimental.mosaic import gpu as mgpu
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    memref as memref_d,
    scf,
)

from ._mgpu_mem import inline_mgpu
from ._ptx import (
    _ptx_bar_warp_sync,
    _ptx_brev,
    _ptx_clz,
    _ptx_lanemask_lt,
    _ptx_ld_shared_i32,
    _ptx_popc,
    _ptx_red_shared_add_u32_1,
    _ptx_shfl_idx_i32,
    _ptx_st_global_v4_i32,
    _ptx_st_shared_i32,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
)


def mgpu_planar_snake_2d(
    lin_idx: Array,
    height_tiles: int,
    width_tiles: int,
    *,
    tile_width: int = 8,
) -> tuple[Array, Array]:
    """Map linear tile index to L2-friendly ``(ty, tx)`` via ``plgpu.planar_snake``."""
    th = int(height_tiles)
    tw = int(width_tiles)
    if th <= 1 or tw <= 1:
        tw_c = jnp.int32(max(tw, 1))
        return lin_idx // tw_c, lin_idx % tw_c
    band = min(int(tile_width), tw)
    return plgpu.planar_snake(lin_idx, (th, tw), minor_dim=1, tile_width=band)


def _snake_positions(th: int, tw: int, band: int) -> np.ndarray:
    """Position of each tile on a path that goes down and up in bands of ``band`` columns."""
    ty, tx = np.divmod(np.arange(th * tw), tw)
    strip = tx // band
    column, width = tx - strip * band, np.minimum(band, tw - strip * band)
    column = np.where(ty % 2, width - 1 - column, column)
    return strip * band * th + np.where(strip % 2, th - 1 - ty, ty) * width + column


def mgpu_build_tile_order_lpt(
    off_1d: Array,
    pc_1d: Array,
    *,
    n_imgs: int,
    th: int,
    tw: int,
    n_isects: int,
    has_pair_count: bool,
    tile_width: int = 8,
) -> Array:
    """List the tiles with the most pairs first, in 32 classes. In each, neighbors stay together.

    A single block does the work, in which every instruction counts. So the places of the tiles on
    the path through the images are a table, and each length is loaded and classified only once.
    """
    ntpi = int(th) * int(tw)
    total_tiles = int(n_imgs) * ntpi
    path = _snake_positions(int(th), int(tw), max(1, min(int(tile_width), int(tw))))
    path = (path + ntpi * np.arange(int(n_imgs))[:, None]).reshape(-1).astype(np.int32)

    warps, rows_at_once = 32, 8
    block = warps * 32
    # Rows of 32 tiles on the path for each warp.
    steps = pl.cdiv(total_tiles, block)
    in_smem = total_tiles <= 1 << 14  # A block of a GeForce has less than 100 KB.

    from ._mgpu import mgpu_call
    from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO

    def kernel(off_ref, pc_ref, path_ref, out_ref, *refs):
        @inline_mgpu(
            arg_types=(_REF_RO, _REF_RO, _REF_RO, _REF_WO, _REF_RW, _REF_RW, _REF_RW),
            return_type=(),
        )
        def _run_lpt(ctx, off_ir, pc_ir, path_ir, out_ir, items_ir, soff_ir, swcnt_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            warp32 = arith.shli(warp_i32, arith.constant(i32, 5))
            c0 = arith.constant(i32, 0)
            c1 = arith.constant(i32, 1)
            c2 = arith.constant(i32, 2)
            c22 = arith.constant(i32, 22)
            c31 = arith.constant(i32, 31)
            cm1 = arith.constant(i32, -1)
            c_tot = arith.constant(i32, total_tiles)
            c_last = arith.constant(i32, total_tiles - 1)
            c_nis = arith.constant(i32, int(n_isects))
            c_class = arith.constant(i32, 26)  # An item is a tile, and its class from this bit on.

            if has_pair_count:
                raw_pc = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                end_cap = arith.minsi(arith.maxsi(raw_pc, c0), c_nis)
            else:
                end_cap = c_nis

            soff_base = _smem_base_u32(soff_ir)
            swcnt_base = _smem_base_u32(swcnt_ir)
            _ptx_st_shared_i32(c0, _smem_addr_u32(swcnt_base, tid_i32, 2))
            gpu_d.barrier()

            # Put every tile at its place on the path, and count the classes of each warp there.
            rows = scf.ForOp(tid_i32, c_tot, arith.constant(i32, rows_at_once * block))
            with ir.InsertionPoint(rows.body):
                loaded = []
                for r in range(min(steps, rows_at_once)):
                    tile = arith.addi(rows.induction_variable, arith.constant(i32, r * block))
                    after = arith.addi(tile, c1)
                    at = arith.index_cast(idx_ty, arith.minsi(tile, c_last))
                    next_at = arith.index_cast(idx_ty, arith.minsi(after, c_last))
                    first, end = memref_d.load(off_ir, [at]), memref_d.load(off_ir, [next_at])
                    loaded.append((tile, after, first, end, memref_d.load(path_ir, [at])))
                for tile, after, first, end, place in loaded:
                    if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tile, c_tot))
                    with ir.InsertionPoint(if_in.then_block):
                        has_next = arith.cmpi(arith.CmpIPredicate.slt, after, c_tot)
                        end = arith.minsi(arith.select(has_next, end, end_cap), end_cap)
                        ln = arith.subi(end, arith.minsi(first, end_cap))
                        # The exponent and the first bit after it: two classes for each power of
                        # two, from 30 for one or two pairs to 0. Tiles without pairs are the last.
                        top = arith.bitcast(i32, arith.sitofp(f32, arith.maxsi(ln, c2)))
                        b = arith.subi(arith.constant(i32, 286), arith.shrui(top, c22))
                        is_empty = arith.cmpi(arith.CmpIPredicate.sle, ln, c0)
                        b = arith.select(is_empty, c31, arith.maxsi(b, c0))
                        item = arith.ori(arith.shli(b, c_class), tile)
                        memref_d.store(item, items_ir, [arith.index_cast(idx_ty, place)])
                        owner = arith.divui(place, arith.constant(i32, 32 * steps))
                        slot = arith.ori(arith.shli(owner, arith.constant(i32, 5)), b)
                        _ptx_red_shared_add_u32_1(_smem_addr_u32(swcnt_base, slot, 2))
                        scf.yield_([])
                scf.yield_([])
            gpu_d.barrier()

            # Warp 0 scans each bucket in traversal order, then scans bucket totals.
            if_scan = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp_i32, c0))
            with ir.InsertionPoint(if_scan.then_block):
                addr_l = _smem_addr_u32(soff_base, lane_i32, 2)
                col = _smem_addr_u32(swcnt_base, lane_i32, 2)
                hv = c0
                for w in range(warps):
                    count = _ptx_ld_shared_i32(col, w * 32 * 4)
                    _ptx_st_shared_i32(hv, col, w * 32 * 4)
                    hv = arith.addi(hv, count)
                sv = hv
                for delta in (1, 2, 4, 8, 16):
                    up = mgpu.utils.inline_ptx(
                        f"shfl.sync.up.b32 $0, $1, {delta}, 0x0, 0xffffffff;",
                        sv,
                        result_types=i32,
                        has_side_effects=True,
                        convergent=True,
                    )
                    sv = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta)),
                        arith.addi(sv, up),
                        sv,
                    )
                _ptx_st_shared_i32(arith.subi(sv, hv), addr_l)
                scf.yield_([])
            gpu_d.barrier()

            # Each warp advances only its own offsets. Read the old offset in
            # every lane before the leader advances it for the next 32 tiles.
            below = _ptx_lanemask_lt()
            start = arith.muli(warp32, arith.constant(i32, steps))
            limit = arith.minsi(arith.addi(start, arith.constant(i32, 32 * steps)), c_tot)
            scatter = scf.ForOp(start, limit, arith.constant(i32, 32))
            with ir.InsertionPoint(scatter.body):
                pos = arith.addi(scatter.induction_variable, lane_i32)
                in_t = arith.cmpi(arith.CmpIPredicate.slt, pos, c_tot)
                at = arith.index_cast(idx_ty, arith.minsi(pos, c_last))
                item = memref_d.load(items_ir, [at])
                b_r = arith.select(in_t, arith.shrui(item, c_class), cm1)
                peers = mgpu.utils.inline_ptx(
                    "match.any.sync.b32 $0, $1, 0xffffffff;",
                    b_r,
                    result_types=i32,
                    has_side_effects=True,
                    convergent=True,
                )
                lt_mask = arith.andi(peers, below)
                lrank = _ptx_popc(lt_mask)
                addr = _smem_addr_u32(swcnt_base, arith.addi(warp32, arith.andi(b_r, c31)), 2)
                prefix = _ptx_ld_shared_i32(addr)
                local_rank = arith.addi(prefix, lrank)
                _ptx_bar_warp_sync()
                leader = scf.IfOp(arith.andi(in_t, arith.cmpi(arith.CmpIPredicate.eq, lt_mask, c0)))
                with ir.InsertionPoint(leader.then_block):
                    _ptx_st_shared_i32(arith.addi(prefix, _ptx_popc(peers)), addr)
                    scf.yield_([])
                _ptx_bar_warp_sync()
                if_wr = scf.IfOp(in_t)
                with ir.InsertionPoint(if_wr.then_block):
                    bucket_start = _ptx_ld_shared_i32(_smem_addr_u32(soff_base, b_r, 2))
                    dst = arith.addi(bucket_start, local_rank)
                    tile = arith.andi(item, arith.constant(i32, (1 << 26) - 1))
                    memref_d.store(tile, out_ir, [arith.index_cast(idx_ty, dst)])
                    scf.yield_([])
                scf.yield_([])

        # The items are in the shared memory where they fit, and else the second output.
        items_ref = refs[-1] if in_smem else refs[0]
        s_off_ref, s_wcnt_ref = refs[:2] if in_smem else refs[1:]
        _run_lpt(off_ref, pc_ref, path_ref, out_ref, items_ref, s_off_ref, s_wcnt_ref)

    tiles_type = jax.ShapeDtypeStruct((total_tiles,), jnp.int32)
    out = mgpu_call(
        kernel,
        out_shape=(tiles_type,) if in_smem else (tiles_type, tiles_type),
        grid=(1,),
        scratch_types=(
            plgpu.SMEM((32,), jnp.int32),
            plgpu.SMEM((block,), jnp.int32),
            *([plgpu.SMEM((total_tiles,), jnp.int32)] if in_smem else []),
        ),
        num_threads=warps // 4,
        pdl_wait=True,
        pdl_launch=True,
    )(off_1d, pc_1d, jnp.asarray(path))
    return out[0]


def mgpu_build_tile_worklist_splitk(
    off_1d: Array,
    pc_1d: Array,
    *,
    th: int,
    tw: int,
    n_isects: int,
    has_pair_count: bool,
    split_thresh: int = 2048,
    chunk_size: int = 1024,
    k_max: int = 8,
    max_split_tiles: int = 256,
    max_split_slots: int = 768,
    tile_width: int = 8,
) -> tuple[Array, Array, Array, Array]:
    """Single-CTA LPT tile order + surgical outlier Split-K worklist for inference rasterization.

    ``split_thresh`` MUST be a bucket boundary of the half-octave LPT key
    (e.g. 1024, 1536, 2048, 3072, 4096) so that all tiles with
    ``length >= split_thresh`` form a contiguous prefix of ``tord``.

    Returns ``(tord, sinfo, cdesc, tmeta)``:
    - ``tord``: ``int32[total_tiles]`` descending LPT tile IDs.
    - ``sinfo``: ``int32[2]`` = ``[n_split_tiles, n_split_slots]``.
    - ``cdesc``: ``int32[max_split_slots * 4]`` = ``(tile_id, start, end, 0)`` per split chunk.
    - ``tmeta``: ``int32[max_split_tiles * 4]`` = ``(tile_id, base_slot, k, 0)`` per split tile.
    """
    ntpi = int(th) * int(tw)
    total_tiles = ntpi
    band = max(1, min(int(tile_width), int(tw)))
    strip_sz = int(th) * band

    warps = 32
    block = warps * 32
    steps = pl.cdiv(total_tiles, block)
    m_tiles = int(max_split_tiles)
    m_slots = int(max_split_slots)
    if m_tiles <= 0 or m_tiles > block or m_tiles % 32 != 0:
        raise ValueError(f"max_split_tiles must be a multiple of 32 in (0, 1024], got {m_tiles}")

    from ._mgpu import mgpu_call
    from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO

    def kernel(
        off_ref, pc_ref, tord_ref, sinfo_ref, cdesc_ref, tmeta_ref, s_off_ref, s_wcnt_ref, s_top_ref
    ):
        @inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RO,
                _REF_WO,
                _REF_WO,
                _REF_WO,
                _REF_WO,
                _REF_RW,
                _REF_RW,
                _REF_RW,
            ),
            return_type=(),
        )
        def _run_lpt_sk(
            ctx, off_ir, pc_ir, tord_ir, sinfo_ir, cdesc_ir, tmeta_ir, soff_ir, swcnt_ir, stop_ir
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            warp32 = arith.shli(warp_i32, arith.constant(i32, 5))
            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0 = arith.constant(i32, 0)
            c1 = arith.constant(i32, 1)
            c2 = arith.constant(i32, 2)
            c30 = arith.constant(i32, 30)
            c31 = arith.constant(i32, 31)
            cm1 = arith.constant(i32, -1)
            c32 = arith.constant(i32, 32)
            c_tot = arith.constant(i32, total_tiles)
            c_th = arith.constant(i32, int(th))
            c_tw = arith.constant(i32, int(tw))
            c_band = arith.constant(i32, band)
            c_strip = arith.constant(i32, strip_sz)
            c_nis = arith.constant(i32, int(n_isects))
            c_mtiles = arith.constant(i32, m_tiles)
            c_mslots = arith.constant(i32, m_slots)

            if has_pair_count:
                raw_pc = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                end_cap = arith.minsi(arith.maxsi(raw_pc, c0), c_nis)
            else:
                end_cap = c_nis

            soff_base = _smem_base_u32(soff_ir)
            swcnt_base = _smem_base_u32(swcnt_ir)
            stop_base = _smem_base_u32(stop_ir)

            start = arith.muli(warp32, arith.constant(i32, steps))
            limit = arith.minsi(arith.addi(start, arith.constant(i32, 32 * steps)), c_tot)
            _ptx_st_shared_i32(c0, _smem_addr_u32(swcnt_base, tid_i32, 2))
            _ptx_bar_warp_sync()
            below = _ptx_lanemask_lt()

            def _tile_range_clamped(tg: ir.Value) -> tuple[ir.Value, ir.Value]:
                st_raw = memref_d.load(off_ir, [arith.index_cast(idx_ty, tg)])
                st = arith.minsi(st_raw, end_cap)
                tg1 = arith.addi(tg, c1)
                if_hn = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, tg1, c_tot), [i32], has_else=True
                )
                with ir.InsertionPoint(if_hn.then_block):
                    scf.yield_(
                        [
                            arith.minsi(
                                memref_d.load(off_ir, [arith.index_cast(idx_ty, tg1)]), end_cap
                            )
                        ]
                    )
                with ir.InsertionPoint(if_hn.else_block):
                    scf.yield_([end_cap])
                return st, if_hn.results[0]

            def _snake_tile_and_bucket(pos: ir.Value) -> tuple[ir.Value, ir.Value]:
                band_id = arith.divui(pos, c_strip)
                in_band = arith.subi(pos, arith.muli(band_id, c_strip))
                bx0 = arith.muli(band_id, c_band)
                w_band = c_band
                r = arith.divui(in_band, c_band)
                if tw % band:
                    last = arith.cmpi(
                        arith.CmpIPredicate.eq, band_id, arith.constant(i32, tw // band)
                    )
                    tail = arith.constant(i32, tw % band)
                    r = arith.select(last, arith.divui(in_band, tail), r)
                    w_band = arith.select(last, tail, c_band)
                c = arith.subi(in_band, arith.muli(r, w_band))
                odd_b = arith.cmpi(arith.CmpIPredicate.ne, arith.andi(band_id, c1), c0)
                ty = arith.select(odd_b, arith.subi(arith.subi(c_th, c1), r), r)
                odd_r = arith.cmpi(arith.CmpIPredicate.ne, arith.andi(ty, c1), c0)
                tx = arith.addi(bx0, arith.select(odd_r, arith.subi(arith.subi(w_band, c1), c), c))
                tg = arith.addi(arith.muli(ty, c_tw), tx)
                st, en = _tile_range_clamped(tg)
                ln = arith.maxsi(arith.subi(en, st), c0)
                safe_ln = arith.maxsi(ln, c2)
                msb = arith.subi(c31, _ptx_clz(safe_ln))
                half = arith.andi(arith.shrui(safe_ln, arith.subi(msb, c1)), c1)
                key = arith.minsi(c30, arith.subi(arith.ori(arith.shli(msb, c1), half), c2))
                b_pos = arith.subi(c30, key)
                b = arith.select(
                    arith.cmpi(arith.CmpIPredicate.sle, ln, c0),
                    c31,
                    arith.select(arith.cmpi(arith.CmpIPredicate.sle, ln, c2), c30, b_pos),
                )
                return tg, b

            count_loop = scf.ForOp(start, limit, c32)
            with ir.InsertionPoint(count_loop.body):
                pos = arith.addi(count_loop.induction_variable, lane_i32)
                in_t = arith.cmpi(arith.CmpIPredicate.slt, pos, c_tot)
                if_in = scf.IfOp(in_t)
                with ir.InsertionPoint(if_in.then_block):
                    _, b = _snake_tile_and_bucket(pos)
                    addr = _smem_addr_u32(swcnt_base, arith.addi(warp32, b), 2)
                    _ptx_red_shared_add_u32_1(addr)
                    scf.yield_([])
                scf.yield_([])
            gpu_d.barrier()

            if_scan = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp_i32, c0))
            with ir.InsertionPoint(if_scan.then_block):
                addr_l = _smem_addr_u32(soff_base, lane_i32, 2)
                col = _smem_addr_u32(swcnt_base, lane_i32, 2)
                hv = c0
                for w in range(warps):
                    count = _ptx_ld_shared_i32(col, w * 32 * 4)
                    _ptx_st_shared_i32(hv, col, w * 32 * 4)
                    hv = arith.addi(hv, count)
                sv = hv
                for delta in (1, 2, 4, 8, 16):
                    up = mgpu.utils.inline_ptx(
                        f"shfl.sync.up.b32 $0, $1, {delta}, 0x0, 0xffffffff;",
                        sv,
                        result_types=i32,
                        has_side_effects=True,
                        convergent=True,
                    )
                    sv = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta)),
                        arith.addi(sv, up),
                        sv,
                    )
                _ptx_st_shared_i32(arith.subi(sv, hv), addr_l)
                scf.yield_([])
            gpu_d.barrier()

            scatter = scf.ForOp(start, limit, c32)
            with ir.InsertionPoint(scatter.body):
                pos = arith.addi(scatter.induction_variable, lane_i32)
                in_t = arith.cmpi(arith.CmpIPredicate.slt, pos, c_tot)
                if_tb = scf.IfOp(in_t, [i32, i32], has_else=True)
                with ir.InsertionPoint(if_tb.then_block):
                    tg_v, b_v = _snake_tile_and_bucket(pos)
                    scf.yield_([tg_v, b_v])
                with ir.InsertionPoint(if_tb.else_block):
                    scf.yield_([c0, cm1])
                tg_r, b_r = if_tb.results[0], if_tb.results[1]
                peers = mgpu.utils.inline_ptx(
                    "match.any.sync.b32 $0, $1, 0xffffffff;",
                    b_r,
                    result_types=i32,
                    has_side_effects=True,
                    convergent=True,
                )
                lt_mask = arith.andi(peers, below)
                lrank = _ptx_popc(lt_mask)
                addr = _smem_addr_u32(swcnt_base, arith.addi(warp32, arith.andi(b_r, c31)), 2)
                prefix = _ptx_ld_shared_i32(addr)
                local_rank = arith.addi(prefix, lrank)
                _ptx_bar_warp_sync()
                leader = scf.IfOp(arith.andi(in_t, arith.cmpi(arith.CmpIPredicate.eq, lt_mask, c0)))
                with ir.InsertionPoint(leader.then_block):
                    _ptx_st_shared_i32(arith.addi(prefix, _ptx_popc(peers)), addr)
                    scf.yield_([])
                _ptx_bar_warp_sync()
                if_wr = scf.IfOp(in_t)
                with ir.InsertionPoint(if_wr.then_block):
                    bucket_start = _ptx_ld_shared_i32(_smem_addr_u32(soff_base, b_r, 2))
                    dst = arith.addi(bucket_start, local_rank)
                    memref_d.store(tg_r, tord_ir, [arith.index_cast(idx_ty, dst)])
                    if_top = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, dst, c_mtiles))
                    with ir.InsertionPoint(if_top.then_block):
                        _ptx_st_shared_i32(tg_r, _smem_addr_u32(stop_base, dst, 2))
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])
            gpu_d.barrier()

            # Step B: inspect top max_split_tiles candidates in SMEM and build Split-K descriptors.
            if_cand = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_mtiles))
            with ir.InsertionPoint(if_cand.then_block):
                in_c = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_tot)
                if_ci = scf.IfOp(in_c, [i32, i32, i32], has_else=True)
                with ir.InsertionPoint(if_ci.then_block):
                    tg_c = _ptx_ld_shared_i32(_smem_addr_u32(stop_base, tid_i32, 2))
                    st_c, en_c = _tile_range_clamped(tg_c)
                    ln_c = arith.maxsi(arith.subi(en_c, st_c), c0)
                    elig = arith.cmpi(
                        arith.CmpIPredicate.sge, ln_c, arith.constant(i32, int(split_thresh))
                    )
                    k_raw = arith.divui(
                        arith.addi(ln_c, arith.constant(i32, int(chunk_size) - 1)),
                        arith.constant(i32, int(chunk_size)),
                    )
                    k_clamped = arith.minsi(arith.maxsi(k_raw, c2), arith.constant(i32, int(k_max)))
                    kv_c = arith.select(elig, k_clamped, c0)
                    scf.yield_([st_c, en_c, kv_c])
                with ir.InsertionPoint(if_ci.else_block):
                    scf.yield_([c0, c0, c0])
                _ptx_st_shared_i32(
                    if_ci.results[0],
                    _smem_addr_u32(stop_base, arith.addi(arith.constant(i32, m_tiles), tid_i32), 2),
                )
                _ptx_st_shared_i32(
                    if_ci.results[1],
                    _smem_addr_u32(
                        stop_base, arith.addi(arith.constant(i32, 2 * m_tiles), tid_i32), 2
                    ),
                )
                _ptx_st_shared_i32(
                    if_ci.results[2],
                    _smem_addr_u32(
                        stop_base, arith.addi(arith.constant(i32, 3 * m_tiles), tid_i32), 2
                    ),
                )
                scf.yield_([])
            gpu_d.barrier()

            # Warp 0 prefix-scans candidate chunk counts & finds valid split prefix fitting m_slots.
            if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp_i32, c0))
            with ir.InsertionPoint(if_w0.then_block):
                run_slots = c0
                stopped = c0_i1
                n_tiles_acc = c0
                n_slots_acc = c0
                for r_i in range(m_tiles // 32):
                    idx_r = arith.addi(arith.constant(i32, r_i * 32), lane_i32)
                    kv_r = _ptx_ld_shared_i32(
                        _smem_addr_u32(
                            stop_base, arith.addi(arith.constant(i32, 3 * m_tiles), idx_r), 2
                        )
                    )
                    inc = kv_r
                    for delta in (1, 2, 4, 8, 16):
                        up = mgpu.utils.inline_ptx(
                            f"shfl.sync.up.b32 $0, $1, {delta}, 0x0, 0xffffffff;",
                            inc,
                            result_types=i32,
                            has_side_effects=True,
                            convergent=True,
                        )
                        inc = arith.select(
                            arith.cmpi(
                                arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta)
                            ),
                            arith.addi(inc, up),
                            inc,
                        )
                    base_r = arith.addi(run_slots, arith.subi(inc, kv_r))
                    end_r = arith.addi(run_slots, inc)
                    _ptx_st_shared_i32(
                        base_r,
                        _smem_addr_u32(
                            stop_base, arith.addi(arith.constant(i32, 4 * m_tiles), idx_r), 2
                        ),
                    )
                    ok_r = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sgt, kv_r, c0),
                        arith.cmpi(arith.CmpIPredicate.sle, end_r, c_mslots),
                    )
                    bad_bal = _ptx_vote_ballot(arith.xori(ok_r, c1_i1))
                    all_ok = arith.cmpi(arith.CmpIPredicate.eq, bad_bal, c0)
                    first_bad = arith.select(all_ok, c32, _ptx_clz(_ptx_brev(bad_bal)))
                    last_ok_lane = arith.maxsi(arith.subi(first_bad, c1), c0)
                    end_at_last = _ptx_shfl_idx_i32(end_r, last_ok_lane)
                    new_slots_r = arith.select(
                        arith.cmpi(arith.CmpIPredicate.eq, first_bad, c0),
                        run_slots,
                        end_at_last,
                    )
                    not_stopped = arith.xori(stopped, c1_i1)
                    n_tiles_acc = arith.select(
                        not_stopped, arith.addi(n_tiles_acc, first_bad), n_tiles_acc
                    )
                    n_slots_acc = arith.select(not_stopped, new_slots_r, n_slots_acc)
                    stopped = arith.ori(stopped, arith.xori(all_ok, c1_i1))
                    run_slots = _ptx_shfl_idx_i32(end_r, c31)

                if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0))
                with ir.InsertionPoint(if_l0.then_block):
                    memref_d.store(n_tiles_acc, sinfo_ir, [arith.constant(idx_ty, 0)])
                    memref_d.store(n_slots_acc, sinfo_ir, [arith.constant(idx_ty, 1)])
                    _ptx_st_shared_i32(n_tiles_acc, soff_base)
                    scf.yield_([])
                scf.yield_([])
            gpu_d.barrier()

            n_split = _ptx_ld_shared_i32(soff_base)
            if_emit = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, n_split))
            with ir.InsertionPoint(if_emit.then_block):
                tg_e = _ptx_ld_shared_i32(_smem_addr_u32(stop_base, tid_i32, 2))
                st_e = _ptx_ld_shared_i32(
                    _smem_addr_u32(stop_base, arith.addi(arith.constant(i32, m_tiles), tid_i32), 2)
                )
                en_e = _ptx_ld_shared_i32(
                    _smem_addr_u32(
                        stop_base, arith.addi(arith.constant(i32, 2 * m_tiles), tid_i32), 2
                    )
                )
                kv_e = _ptx_ld_shared_i32(
                    _smem_addr_u32(
                        stop_base, arith.addi(arith.constant(i32, 3 * m_tiles), tid_i32), 2
                    )
                )
                base_e = _ptx_ld_shared_i32(
                    _smem_addr_u32(
                        stop_base, arith.addi(arith.constant(i32, 4 * m_tiles), tid_i32), 2
                    )
                )
                tm_off = arith.shli(arith.extsi(i64, tid_i32), arith.constant(i64, 2))
                _ptx_st_global_v4_i32(tg_e, base_e, kv_e, c0, tmeta_ir, tm_off)

                ln_e = arith.subi(en_e, st_e)
                raw_step = arith.divui(arith.subi(arith.addi(ln_e, kv_e), c1), kv_e)
                step64 = arith.andi(
                    arith.addi(raw_step, arith.constant(i32, 63)), arith.constant(i32, -64)
                )
                km1 = arith.subi(kv_e, c1)
                c_loop = scf.ForOp(c0, kv_e, c1)
                with ir.InsertionPoint(c_loop.body):
                    j = c_loop.induction_variable
                    c_st = arith.minsi(en_e, arith.addi(st_e, arith.muli(j, step64)))
                    j1 = arith.addi(j, c1)
                    c_en_mid = arith.minsi(en_e, arith.addi(st_e, arith.muli(j1, step64)))
                    c_en = arith.select(arith.cmpi(arith.CmpIPredicate.eq, j, km1), en_e, c_en_mid)
                    cd_off = arith.shli(
                        arith.extsi(i64, arith.addi(base_e, j)), arith.constant(i64, 2)
                    )
                    _ptx_st_global_v4_i32(tg_e, c_st, c_en, c0, cdesc_ir, cd_off)
                    scf.yield_([])
                scf.yield_([])

        _run_lpt_sk(
            off_ref,
            pc_ref,
            tord_ref,
            sinfo_ref,
            cdesc_ref,
            tmeta_ref,
            s_off_ref,
            s_wcnt_ref,
            s_top_ref,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((total_tiles,), jnp.int32),
            jax.ShapeDtypeStruct((2,), jnp.int32),
            jax.ShapeDtypeStruct((m_slots * 4,), jnp.int32),
            jax.ShapeDtypeStruct((m_tiles * 4,), jnp.int32),
        ),
        grid=(1,),
        scratch_types=(
            plgpu.SMEM((32,), jnp.int32),
            plgpu.SMEM((block,), jnp.int32),
            plgpu.SMEM((5 * m_tiles,), jnp.int32),
        ),
        uninit_outputs=True,
        num_threads=warps // 4,
        pdl_wait=True,
        pdl_launch=True,
    )(off_1d, pc_1d)
