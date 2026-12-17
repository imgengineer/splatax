# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Pallas Mosaic GPU primitives, OOB-safe GMEM access, SMEM helpers & aliased dispatch."""

from __future__ import annotations

import enum
import functools
import types
from collections import OrderedDict
from collections.abc import Callable, Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array, pallas as pl
from jax._src import core as _jax_core
from jax._src.interpreters import ad as _jax_ad
from jax.experimental.mosaic import gpu as mgpu
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    llvm,
    math as math_d,
    memref as memref_d,
    scf,
    vector as vec_d,
)

_GRID_AXIS_NAMES = ("gx", "gy", "gz")
_NO_REDUCE = plgpu.CompilerParams(reduction_scratch_bytes=0)
_REF_RO = plgpu.RefType(write=False)
_REF_WO = plgpu.RefType(read=False)
_REF_RW = plgpu.RefType()
_inline_ptx = mgpu.utils.inline_ptx
_memref_ptr = mgpu.utils.memref_ptr
_shfl_bfly = mgpu.utils.shfl_bfly
_warp_barrier = mgpu.utils.warp_barrier
_UNCACHEABLE = object()
_EAGER_CACHE_MAXSIZE = 256
_EAGER_KERNEL_CACHE: OrderedDict[Any, Callable[..., Any]] = OrderedDict()
_FREEZABLE_ATOMS = (
    type(None),
    bool,
    int,
    float,
    complex,
    str,
    bytes,
    type,
    np.dtype,
    enum.Enum,
    jax.ShapeDtypeStruct,
    type(plgpu.SMEM),
    type(plgpu.SMEM((1,), jnp.float32)),
    type(plgpu.Barrier()),
    plgpu.CompilerParams,
    plgpu.RefType,
)


def _freeze_cache_key(obj: Any, seen: set[int]) -> Any:
    """Build a structural hashable key for an eager ``mgpu_call`` closure or launch spec."""
    if isinstance(obj, _FREEZABLE_ATOMS):
        if isinstance(obj, float) and np.isnan(obj):
            return (float, "nan")
        try:
            hash(obj)
        except TypeError:
            return _UNCACHEABLE
        return (type(obj), obj)
    obj_id = id(obj)
    if obj_id in seen:
        return _UNCACHEABLE
    if isinstance(obj, (tuple, list)):
        seen.add(obj_id)
        items = []
        for elem in obj:
            frozen = _freeze_cache_key(elem, seen)
            if frozen is _UNCACHEABLE:
                seen.remove(obj_id)
                return _UNCACHEABLE
            items.append(frozen)
        seen.remove(obj_id)
        return (type(obj), tuple(items))
    if isinstance(obj, (set, frozenset)):
        seen.add(obj_id)
        items = []
        for elem in obj:
            frozen = _freeze_cache_key(elem, seen)
            if frozen is _UNCACHEABLE:
                seen.remove(obj_id)
                return _UNCACHEABLE
            items.append(frozen)
        seen.remove(obj_id)
        return (type(obj), frozenset(items))
    if isinstance(obj, dict):
        seen.add(obj_id)
        pairs = []
        for k, v in obj.items():
            fk = _freeze_cache_key(k, seen)
            fv = _freeze_cache_key(v, seen)
            if fk is _UNCACHEABLE or fv is _UNCACHEABLE:
                seen.remove(obj_id)
                return _UNCACHEABLE
            pairs.append((fk, fv))
        seen.remove(obj_id)
        try:
            return (dict, tuple(sorted(pairs)))
        except TypeError:
            return (dict, frozenset(pairs))
    if isinstance(obj, types.FunctionType):
        seen.add(obj_id)
        defaults = _freeze_cache_key(obj.__defaults__, seen)
        kwdefaults = _freeze_cache_key(obj.__kwdefaults__, seen)
        cells = []
        for cell in obj.__closure__ or ():
            try:
                val = cell.cell_contents
            except ValueError:
                cells.append(("empty_cell",))
                continue
            frozen = _freeze_cache_key(val, seen)
            if frozen is _UNCACHEABLE:
                seen.remove(obj_id)
                return _UNCACHEABLE
            cells.append(frozen)
        seen.remove(obj_id)
        if defaults is _UNCACHEABLE or kwdefaults is _UNCACHEABLE:
            return _UNCACHEABLE
        return (
            types.FunctionType,
            obj.__code__,
            id(obj.__globals__),
            defaults,
            kwdefaults,
            tuple(cells),
        )
    return _UNCACHEABLE


def _scalar_from_reg(reg: ir.Value) -> ir.Value:
    if isinstance(reg.type, ir.VectorType):
        return vec_d.extract(reg, static_position=[0], dynamic_position=[])
    return reg


def _reg_from_scalar(val: ir.Value) -> ir.Value:
    return vec_d.broadcast(ir.VectorType.get([1], val.type), val)


def _extract_splat(fa: Any) -> ir.Value:
    return _scalar_from_reg(fa.registers.item() if hasattr(fa, "registers") else fa)


def _is_signed_dtype(dtype: Any) -> bool | None:
    if jnp.issubdtype(dtype, jnp.integer):
        return bool(jnp.issubdtype(dtype, jnp.signedinteger))
    return None


def _upcast_loaded_val(val: ir.Value, src_dtype: Any, upcast_i8_to_i32: bool) -> ir.Value:
    if upcast_i8_to_i32 and src_dtype == jnp.int8:
        return arith.extsi(ir.IntegerType.get_signless(32), val)
    if upcast_i8_to_i32 and src_dtype == jnp.uint8:
        return arith.extui(ir.IntegerType.get_signless(32), val)
    return val


def mgpu_program_id(axis: int) -> Array:
    """Return block index along grid axis ``axis`` (0, 1, or 2)."""
    return jax.lax.axis_index(_GRID_AXIS_NAMES[axis])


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
    """Single-CTA 32-bucket descending LPT tile ordering preserving serpentine 2D snake order."""
    ntpi = int(th) * int(tw)
    total_tiles = int(n_imgs) * ntpi
    band = max(1, min(int(tile_width), int(tw)))
    strip_sz = int(th) * band

    warps = 32
    block = warps * 32
    steps = pl.cdiv(total_tiles, block)

    def kernel(off_ref, pc_ref, out_ref, s_off_ref, s_wcnt_ref):
        @plgpu.inline_mgpu(
            arg_types=(_REF_RO, _REF_RO, _REF_WO, _REF_RW, _REF_RW),
            return_type=(),
        )
        def _run_lpt(ctx, off_ir, pc_ir, out_ir, soff_ir, swcnt_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            warp32 = arith.shli(warp_i32, arith.constant(i32, 5))
            c0 = arith.constant(i32, 0)
            c1 = arith.constant(i32, 1)
            c2 = arith.constant(i32, 2)
            c30 = arith.constant(i32, 30)
            c31 = arith.constant(i32, 31)
            cm1 = arith.constant(i32, -1)
            c32 = arith.constant(i32, 32)
            c_tot = arith.constant(i32, total_tiles)
            c_ntpi = arith.constant(i32, ntpi)
            c_th = arith.constant(i32, int(th))
            c_tw = arith.constant(i32, int(tw))
            c_band = arith.constant(i32, band)
            c_strip = arith.constant(i32, strip_sz)
            c_nis = arith.constant(i32, int(n_isects))

            if has_pair_count:
                raw_pc = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                end_cap = arith.minsi(arith.maxsi(raw_pc, c0), c_nis)
            else:
                end_cap = c_nis

            soff_base = _smem_base_u32(soff_ir)
            swcnt_base = _smem_base_u32(swcnt_ir)
            # Each warp owns a consecutive part of the snake traversal.
            # Its per-bucket counters are private until the prefix scan.
            start = arith.muli(warp32, arith.constant(i32, steps))
            limit = arith.minsi(arith.addi(start, arith.constant(i32, 32 * steps)), c_tot)
            _ptx_st_shared_i32(c0, _smem_addr_u32(swcnt_base, tid_i32, 2))
            _ptx_bar_warp_sync()
            below = _ptx_lanemask_lt()

            def _snake_tile_and_bucket(pos: ir.Value) -> tuple[ir.Value, ir.Value]:
                if n_imgs == 1:
                    img = c0
                    loc = pos
                else:
                    img = arith.divui(pos, c_ntpi)
                    loc = arith.subi(pos, arith.muli(img, c_ntpi))
                band_id = arith.divui(loc, c_strip)
                in_band = arith.subi(loc, arith.muli(band_id, c_strip))
                bx0 = arith.muli(band_id, c_band)
                # Use constant divisors for both full bands and the shorter final band.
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
                tg = arith.addi(arith.muli(img, c_ntpi), arith.addi(arith.muli(ty, c_tw), tx))
                st_raw = memref_d.load(off_ir, [arith.index_cast(idx_ty, tg)])
                st = arith.minsi(st_raw, end_cap)
                tg1 = arith.addi(tg, c1)
                if_has_next = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, tg1, c_tot), [i32], has_else=True
                )
                with ir.InsertionPoint(if_has_next.then_block):
                    scf.yield_(
                        [
                            arith.minsi(
                                memref_d.load(off_ir, [arith.index_cast(idx_ty, tg1)]), end_cap
                            )
                        ]
                    )
                with ir.InsertionPoint(if_has_next.else_block):
                    scf.yield_([end_cap])
                ln = arith.maxsi(arith.subi(if_has_next.results[0], st), c0)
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
                    memref_d.store(tg_r, out_ir, [arith.index_cast(idx_ty, dst)])
                    scf.yield_([])
                scf.yield_([])

        _run_lpt(off_ref, pc_ref, out_ref, s_off_ref, s_wcnt_ref)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((total_tiles,), jnp.int32),
        grid=(1,),
        scratch_types=(plgpu.SMEM((32,), jnp.int32), plgpu.SMEM((block,), jnp.int32)),
        num_threads=warps // 4,
        pdl_wait=True,
        pdl_launch=True,
    )(off_1d, pc_1d)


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

    def kernel(
        off_ref, pc_ref, tord_ref, sinfo_ref, cdesc_ref, tmeta_ref, s_off_ref, s_wcnt_ref, s_top_ref
    ):
        @plgpu.inline_mgpu(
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


def mgpu_arange(n: int, dtype: Any = jnp.int32) -> Array:
    """Return 1D warpgroup-strided ``[0, ..., n - 1]`` where ``n`` is a multiple of 128."""
    if n < 128 or n % 128 != 0:
        raise ValueError(f"mgpu_arange expects n >= 128 and divisible by 128, got {n}")
    return plgpu.broadcasted_iota(dtype, (n,), 0, layout=plgpu.Layout.WG_STRIDED((n,), vec_size=1))


def mgpu_full(n: int, val: Any, dtype: Any = jnp.float32) -> Array:
    """Return 1D warpgroup-strided constant array of length ``n``."""
    return plgpu.layout_cast(
        jnp.full((n,), val, dtype=dtype), plgpu.Layout.WG_STRIDED((n,), vec_size=1)
    )


def mgpu_zeros(n: int, dtype: Any = jnp.float32) -> Array:
    """Return 1D warpgroup-strided zero array of length ``n``."""
    return mgpu_full(n, 0, dtype)


@functools.lru_cache(maxsize=1)
def _is_hopper_or_newer() -> bool:
    """Return True when targeting NVIDIA Hopper or newer (``sm_90+``)."""
    try:
        arch_major, _ = mgpu.utils._infer_arch()
        return int(arch_major) >= 9
    except Exception:
        return False


@functools.lru_cache(maxsize=1)
def _is_blackwell() -> bool:
    """Return True when targeting NVIDIA Blackwell (``sm_100+``, e.g. RTX 5090 ``sm_120a``)."""
    try:
        arch_major, _ = mgpu.utils._infer_arch()
        return int(arch_major) >= 10
    except Exception:
        return False


def mgpu_zero_buffers(sizes: Sequence[int]) -> tuple[Array, ...]:
    """Allocate and zero-initialize multiple 1D ``float32`` buffers (v8 on Blackwell, v4 on Hopper)."""
    sizes_t = tuple(int(s) for s in sizes)
    if not sizes_t:
        return ()
    max_sz = max(sizes_t)
    # 256 threads x 4 unroll x (8 floats on Blackwell sm_100+, 4 floats on Hopper)
    use_v8 = _is_blackwell()
    threads = 256
    unroll = 4
    vec = 8 if use_v8 else 4
    vec_shift = 3 if use_v8 else 2
    step = threads * unroll * vec

    def kernel(*out_refs):
        @plgpu.inline_mgpu(
            arg_types=tuple(_REF_WO for _ in sizes_t),
            return_type=(),
        )
        def _zero(ctx, *refs_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            base_v = arith.addi(arith.muli(bid_i32, arith.constant(i32, threads * unroll)), tid_i32)
            z0 = arith.constant(f32, 0.0)
            for ref_ir, sz in zip(refs_ir, sizes_t, strict=True):
                n_v = sz // vec
                tail_start = n_v * vec
                if n_v > 0:
                    c_nv = arith.constant(i32, n_v)
                    for u in range(unroll):
                        if u * threads < n_v:
                            vi = (
                                base_v
                                if u == 0
                                else arith.addi(base_v, arith.constant(i32, u * threads))
                            )
                            if_v = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, vi, c_nv))
                            with ir.InsertionPoint(if_v.then_block):
                                elem_i64 = arith.extsi(
                                    i64, arith.shli(vi, arith.constant(i32, vec_shift))
                                )
                                if use_v8:
                                    _ptx_st_global_cs_v8_f32(
                                        z0, z0, z0, z0, z0, z0, z0, z0, ref_ir, elem_i64
                                    )
                                else:
                                    _ptx_st_global_cs_v4_f32(z0, z0, z0, z0, ref_ir, elem_i64)
                                scf.yield_([])
                tail = sz - tail_start
                if tail > 0:
                    # Only CTA 0 lanes 0..tail-1 handle the 1..(vec-1) scalar tail elements.
                    is_tail = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.eq, bid_i32, arith.constant(i32, 0)),
                        arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, tail)),
                    )
                    if_t = scf.IfOp(is_tail)
                    with ir.InsertionPoint(if_t.then_block):
                        t_idx = arith.index_cast(
                            idx_ty, arith.addi(arith.constant(i32, tail_start), tid_i32)
                        )
                        memref_d.store(z0, ref_ir, [t_idx])
                        scf.yield_([])

        _zero(*out_refs)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in sizes_t),
        grid=(max(pl.cdiv(max_sz, step), 1),),
        num_threads=2,
        pdl_launch=True,
    )()
    return (res,) if not isinstance(res, tuple) else tuple(res)


def mgpu_zero_buffers_warp32(
    sizes: Sequence[int],
    row_mults: Sequence[int],
    radii_1d: Array,
    n_rows: int,
    *,
    vis_words: bool = False,
) -> tuple[Array, ...]:
    """Zero 1D ``float32`` buffers using warp-level 32-row visibility gating (0 SMEM, 0 barriers).

    With ``vis_words``, ``radii_1d`` holds one ``int32`` word per 32 rows whose bit ``j`` is
    ``rx > 0 and ry > 0`` for row ``32 * w + j`` (0 for rows ``>= n_rows``); each warp then
    reads its word instead of 32 radii pairs.

    ``row_mults[i]`` selects the contract for buffer ``i``:
    - ``> 0``: per-row buffer of ``n_rows * m`` floats; zeroed with 128B-aligned streaming vector
      stores only for 32-row warps containing at least one Gaussian with ``rx > 0 and ry > 0``.
    - ``< 0``: per-row buffer of ``n_rows * (-m)`` floats; always zeroed densely.
    - ``== 0``: small auxiliary buffer (e.g. background gradients or size-1 placeholder); zeroed by
      CTA 0.
    """
    sizes_t = tuple(int(s) for s in sizes)
    mults_t = tuple(int(m) for m in row_mults)
    if not sizes_t:
        return ()
    use_v8 = _is_blackwell()
    vec = 8 if use_v8 else 4
    vec_shift = 3 if use_v8 else 2
    has_tail_rows = (n_rows % 32) != 0

    def kernel(rad_ref, *out_refs):
        @plgpu.inline_mgpu(
            arg_types=(_REF_RO, *(_REF_WO for _ in sizes_t)),
            return_type=(),
        )
        def _zero(ctx, rad_ir, *refs_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c32_i32 = arith.constant(i32, 32)
            c_nrows = arith.constant(i32, n_rows)
            z0 = arith.constant(f32, 0.0)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            w_global = arith.addi(arith.shli(bid_i32, arith.constant(i32, 3)), warp_i32)
            w_base = arith.shli(w_global, arith.constant(i32, 5))
            if vis_words:
                # Warp-uniform: one broadcast load of the warp's word.
                if_w = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, w_base, c_nrows), [i32], has_else=True
                )
                with ir.InsertionPoint(if_w.then_block):
                    scf.yield_([memref_d.load(rad_ir, [arith.index_cast(idx_ty, w_global)])])
                with ir.InsertionPoint(if_w.else_block):
                    scf.yield_([c0_i32])
                any_vis = arith.cmpi(arith.CmpIPredicate.ne, if_w.results[0], c0_i32)
            else:
                r_i32 = arith.addi(w_base, lane_i32)
                in_r = arith.cmpi(arith.CmpIPredicate.slt, r_i32, c_nrows)
                if_r = scf.IfOp(in_r, [i1], has_else=True)
                with ir.InsertionPoint(if_r.then_block):
                    r2_i64 = arith.shli(arith.extsi(i64, r_i32), arith.constant(i64, 1))
                    rx, ry = _ptx_ld_global_v2_i32(rad_ir, r2_i64)
                    scf.yield_(
                        [
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                            )
                        ]
                    )
                with ir.InsertionPoint(if_r.else_block):
                    scf.yield_([c0_i1])
                any_vis = _ptx_vote_any(if_r.results[0])
            full_warp = arith.cmpi(arith.CmpIPredicate.sle, arith.addi(w_base, c32_i32), c_nrows)
            w_base_i64 = arith.extsi(i64, w_base)
            c_vshift_i64 = arith.constant(i64, vec_shift)

            def _emit_warp_zero(ref_ir: ir.Value, sz: int, mult_abs: int) -> None:
                n_vecs = (32 * mult_abs) // vec
                c_mult_i64 = arith.constant(i64, mult_abs)

                def _emit_full() -> None:
                    base_e_i64 = w_base_i64 if mult_abs == 1 else arith.muli(w_base_i64, c_mult_i64)
                    for off_l in range(0, n_vecs, 32):
                        rem_v = n_vecs - off_l

                        def _emit_st(_off: int = off_l) -> None:
                            lv = (
                                lane_i32
                                if _off == 0
                                else arith.addi(lane_i32, arith.constant(i32, _off))
                            )
                            elem_i64 = arith.addi(
                                base_e_i64, arith.shli(arith.extui(i64, lv), c_vshift_i64)
                            )
                            if use_v8:
                                _ptx_st_global_cs_v8_f32(
                                    z0, z0, z0, z0, z0, z0, z0, z0, ref_ir, elem_i64
                                )
                            else:
                                _ptx_st_global_cs_v4_f32(z0, z0, z0, z0, ref_ir, elem_i64)

                        if rem_v >= 32:
                            _emit_st()
                        else:
                            if_lv = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, lane_i32, arith.constant(i32, rem_v)
                                )
                            )
                            with ir.InsertionPoint(if_lv.then_block):
                                _emit_st()
                                scf.yield_([])

                if has_tail_rows:
                    if_fw = scf.IfOp(full_warp, has_else=True)
                    with ir.InsertionPoint(if_fw.then_block):
                        _emit_full()
                        scf.yield_([])
                    with ir.InsertionPoint(if_fw.else_block):
                        base_e = arith.muli(w_base, arith.constant(i32, mult_abs))
                        c_sz = arith.constant(i32, sz)
                        for off_e in range(0, 32 * mult_abs, 32):
                            ei = arith.addi(
                                base_e,
                                lane_i32
                                if off_e == 0
                                else arith.addi(lane_i32, arith.constant(i32, off_e)),
                            )
                            if_ei = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, ei, c_sz))
                            with ir.InsertionPoint(if_ei.then_block):
                                memref_d.store(z0, ref_ir, [arith.index_cast(idx_ty, ei)])
                                scf.yield_([])
                        scf.yield_([])
                else:
                    if_fw = scf.IfOp(full_warp)
                    with ir.InsertionPoint(if_fw.then_block):
                        _emit_full()
                        scf.yield_([])

            for ref_ir, sz, m in zip(refs_ir, sizes_t, mults_t, strict=True):
                if m < 0:
                    _emit_warp_zero(ref_ir, sz, -m)
            if any(m > 0 for m in mults_t):
                if_av = scf.IfOp(any_vis)
                with ir.InsertionPoint(if_av.then_block):
                    for ref_ir, sz, m in zip(refs_ir, sizes_t, mults_t, strict=True):
                        if m > 0:
                            _emit_warp_zero(ref_ir, sz, m)
                    scf.yield_([])
            if any(m == 0 for m in mults_t):
                if_b0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, bid_i32, c0_i32))
                with ir.InsertionPoint(if_b0.then_block):
                    c256_i32 = arith.constant(i32, 256)
                    for ref_ir, sz, m in zip(refs_ir, sizes_t, mults_t, strict=True):
                        if m != 0:
                            continue
                        if sz <= 256:
                            if_s = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, sz)
                                )
                            )
                            with ir.InsertionPoint(if_s.then_block):
                                memref_d.store(z0, ref_ir, [arith.index_cast(idx_ty, tid_i32)])
                                scf.yield_([])
                        else:
                            c_sz = arith.constant(i32, sz)
                            w_op = scf.WhileOp([i32], [tid_i32])
                            b_blk = w_op.before.blocks.append(i32)
                            a_blk = w_op.after.blocks.append(i32)
                            with ir.InsertionPoint(b_blk):
                                scf.ConditionOp(
                                    arith.cmpi(arith.CmpIPredicate.slt, b_blk.arguments[0], c_sz),
                                    [b_blk.arguments[0]],
                                )
                            with ir.InsertionPoint(a_blk):
                                cur_i = a_blk.arguments[0]
                                memref_d.store(z0, ref_ir, [arith.index_cast(idx_ty, cur_i)])
                                scf.yield_([arith.addi(cur_i, c256_i32)])
                    scf.yield_([])

        _zero(rad_ref, *out_refs)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in sizes_t),
        grid=(max(pl.cdiv(n_rows, 256), 1),),
        num_threads=2,
        pdl_launch=True,
    )(radii_1d)
    return (res,) if not isinstance(res, tuple) else tuple(res)


def mgpu_load(
    ref: Any,
    idx: Array,
    mask: Array | None = None,
    other: Any = 0.0,
    *,
    upcast_i8_to_i32: bool = False,
) -> Array:
    """OOB-safe GMEM load supporting scalar or 1D ``WG_STRIDED`` vector indices."""
    ref_dtype = ref.dtype
    out_dtype = (
        jnp.int32 if (upcast_i8_to_i32 and ref_dtype in (jnp.int8, jnp.uint8)) else ref_dtype
    )
    oth_arr = jnp.asarray(other, dtype=out_dtype)

    if idx.shape == ():
        if mask is None and not (upcast_i8_to_i32 and ref_dtype in (jnp.int8, jnp.uint8)):
            return ref[idx]
        arg_types: tuple[Any, ...] = (_REF_RO, plgpu.Layout.WG_SPLAT, plgpu.Layout.WG_SPLAT)
        if mask is not None:
            arg_types = (*arg_types, plgpu.Layout.WG_SPLAT)

        def _sload(ctx, m_ref, idx_fa, oth_fa, mask_fa=None):
            del ctx
            idx_ty = ir.IndexType.get()
            i_val = arith.index_cast(idx_ty, _extract_splat(idx_fa))
            o_val = _extract_splat(oth_fa)
            if mask_fa is None:
                v = _upcast_loaded_val(memref_d.load(m_ref, [i_val]), ref_dtype, upcast_i8_to_i32)
            else:
                if_op = scf.IfOp(_extract_splat(mask_fa), [o_val.type], has_else=True)
                with ir.InsertionPoint(if_op.then_block):
                    ld = _upcast_loaded_val(
                        memref_d.load(m_ref, [i_val]), ref_dtype, upcast_i8_to_i32
                    )
                    scf.yield_([ld])
                with ir.InsertionPoint(if_op.else_block):
                    scf.yield_([o_val])
                v = if_op.results[0]
            return mgpu.FragmentedArray.splat(v, shape=(), is_signed=_is_signed_dtype(out_dtype))

        op = plgpu.inline_mgpu(
            arg_types=arg_types,
            return_type=plgpu.ShapeDtypeStruct((), out_dtype, plgpu.Layout.WG_SPLAT),
        )(_sload)
        return (
            op(ref, idx, oth_arr)
            if mask is None
            else op(ref, idx, oth_arr, jnp.asarray(mask, jnp.bool_))
        )

    shape = idx.shape
    layout = plgpu.Layout.WG_STRIDED(shape, vec_size=1)
    idx_c = plgpu.layout_cast(idx, layout)
    has_mask = mask is not None
    if has_mask:
        mask_b = jnp.broadcast_to(jnp.asarray(mask, dtype=jnp.bool_), shape)
        mask_c = plgpu.layout_cast(mask_b, layout)
        arg_types = (_REF_RO, layout, plgpu.Layout.WG_SPLAT, layout)
    else:
        arg_types = (_REF_RO, layout, plgpu.Layout.WG_SPLAT)

    def _vload(ctx, m_ref, idx_fa, oth_fa, mask_fa=None):
        del ctx
        idx_ty = ir.IndexType.get()
        o_val = _extract_splat(oth_fa)
        flat_idx = idx_fa.registers.ravel()
        out_regs = np.empty(idx_fa.registers.shape, dtype=object)
        out_flat = out_regs.ravel()
        if mask_fa is None:
            for k in range(len(flat_idx)):
                i_val = arith.index_cast(idx_ty, _scalar_from_reg(flat_idx[k]))
                ld = _upcast_loaded_val(memref_d.load(m_ref, [i_val]), ref_dtype, upcast_i8_to_i32)
                out_flat[k] = _reg_from_scalar(ld)
        else:
            flat_msk = mask_fa.registers.ravel()
            for k in range(len(flat_idx)):
                i_val = arith.index_cast(idx_ty, _scalar_from_reg(flat_idx[k]))
                m_val = _scalar_from_reg(flat_msk[k])
                if_op = scf.IfOp(m_val, [o_val.type], has_else=True)
                with ir.InsertionPoint(if_op.then_block):
                    ld = _upcast_loaded_val(
                        memref_d.load(m_ref, [i_val]), ref_dtype, upcast_i8_to_i32
                    )
                    scf.yield_([ld])
                with ir.InsertionPoint(if_op.else_block):
                    scf.yield_([o_val])
                out_flat[k] = _reg_from_scalar(if_op.results[0])
        return mgpu.FragmentedArray(
            _registers=out_regs,
            _layout=mgpu.WGStridedFragLayout(shape, vec_size=1),
            _is_signed=_is_signed_dtype(out_dtype),
        )

    op = plgpu.inline_mgpu(
        arg_types=arg_types,
        return_type=plgpu.ShapeDtypeStruct(shape, out_dtype, layout),
    )(_vload)
    return op(ref, idx_c, oth_arr, mask_c) if has_mask else op(ref, idx_c, oth_arr)


def mgpu_store(ref: Any, idx: Array, val: Array, mask: Array | None = None) -> None:
    """OOB-safe GMEM store supporting scalar or 1D ``WG_STRIDED`` vector indices & int8 trunc."""
    ref_dtype = ref.dtype
    val_arr = jnp.asarray(
        val, dtype=(jnp.int32 if ref_dtype in (jnp.int8, jnp.uint8) else ref_dtype)
    )

    def _maybe_trunc(s_val: ir.Value, m_ref: ir.Value) -> ir.Value:
        mem_el_ty = ir.MemRefType(m_ref.type).element_type
        if s_val.type != mem_el_ty:
            return arith.trunci(mem_el_ty, s_val)
        return s_val

    if idx.shape == ():
        arg_types: tuple[Any, ...] = (_REF_WO, plgpu.Layout.WG_SPLAT, plgpu.Layout.WG_SPLAT)
        if mask is not None:
            arg_types = (*arg_types, plgpu.Layout.WG_SPLAT)

        def _sstore(ctx, m_ref, idx_fa, val_fa, mask_fa=None):
            del ctx
            idx_ty = ir.IndexType.get()
            is_t0 = mgpu.single_thread_predicate()
            cond = is_t0 if mask_fa is None else arith.andi(is_t0, _extract_splat(mask_fa))
            if_op = scf.IfOp(cond)
            with ir.InsertionPoint(if_op.then_block):
                i_val = arith.index_cast(idx_ty, _extract_splat(idx_fa))
                memref_d.store(_maybe_trunc(_extract_splat(val_fa), m_ref), m_ref, [i_val])
                scf.yield_([])

        op = plgpu.inline_mgpu(arg_types=arg_types, return_type=())(_sstore)
        if mask is None:
            op(ref, idx, val_arr)
        else:
            op(ref, idx, val_arr, jnp.asarray(mask, jnp.bool_))
        return

    shape = idx.shape
    layout = plgpu.Layout.WG_STRIDED(shape, vec_size=1)
    idx_c = plgpu.layout_cast(idx, layout)
    val_c = plgpu.layout_cast(jnp.broadcast_to(val_arr, shape), layout)
    has_mask = mask is not None
    if has_mask:
        mask_c = plgpu.layout_cast(jnp.broadcast_to(jnp.asarray(mask, jnp.bool_), shape), layout)
        arg_types = (_REF_WO, layout, layout, layout)
    else:
        arg_types = (_REF_WO, layout, layout)

    def _vstore(ctx, m_ref, idx_fa, val_fa, mask_fa=None):
        del ctx
        idx_ty = ir.IndexType.get()
        flat_idx = idx_fa.registers.ravel()
        flat_val = val_fa.registers.ravel()
        if mask_fa is None:
            for k in range(len(flat_idx)):
                i_val = arith.index_cast(idx_ty, _scalar_from_reg(flat_idx[k]))
                memref_d.store(_maybe_trunc(_scalar_from_reg(flat_val[k]), m_ref), m_ref, [i_val])
        else:
            flat_msk = mask_fa.registers.ravel()
            for k in range(len(flat_idx)):
                if_op = scf.IfOp(_scalar_from_reg(flat_msk[k]))
                with ir.InsertionPoint(if_op.then_block):
                    i_val = arith.index_cast(idx_ty, _scalar_from_reg(flat_idx[k]))
                    memref_d.store(
                        _maybe_trunc(_scalar_from_reg(flat_val[k]), m_ref), m_ref, [i_val]
                    )
                    scf.yield_([])

    op = plgpu.inline_mgpu(arg_types=arg_types, return_type=())(_vstore)
    if has_mask:
        op(ref, idx_c, val_c, mask_c)
    else:
        op(ref, idx_c, val_c)


def _emit_atomic_add_elem(m_ref: ir.Value, idx_i32: ir.Value, val_s: ir.Value, is_f32: bool):
    if is_f32:
        i64 = ir.IntegerType.get_signless(64)
        f32 = ir.F32Type.get()
        base_ptr = mgpu.utils.memref_ptr(m_ref)
        idx64 = arith.extsi(i64, idx_i32)
        ptr = llvm.getelementptr(
            base_ptr.type, base_ptr, [idx64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
        )
        llvm.inline_asm(
            ir.Type.parse("!llvm.void"),
            [ptr, val_s],
            "red.relaxed.gpu.global.add.f32 [$0], $1;",
            "l,f",
            has_side_effects=True,
        )
    else:
        i32 = ir.IntegerType.get_signless(32)
        i64 = ir.IntegerType.get_signless(64)
        base_ptr = mgpu.utils.memref_ptr(m_ref)
        idx64 = arith.extsi(i64, idx_i32)
        ptr = llvm.getelementptr(
            base_ptr.type, base_ptr, [idx64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
        )
        llvm.inline_asm(
            ir.Type.parse("!llvm.void"),
            [ptr, val_s],
            "red.relaxed.gpu.global.add.u32 [$0], $1;",
            "l,r",
            has_side_effects=True,
        )


def _emit_atomic_add_v2_f32(m_ref: ir.Value, idx_i32: ir.Value, v0: ir.Value, v1: ir.Value) -> None:
    """Emit Hopper/Blackwell 64-bit vector ``red.relaxed.gpu.global.add.v2.f32``.

    Caller MUST guarantee ``idx_i32`` is even (8-byte aligned in ``m_ref``).
    """
    i64 = ir.IntegerType.get_signless(64)
    f32 = ir.F32Type.get()
    base_ptr = mgpu.utils.memref_ptr(m_ref)
    idx64 = arith.extsi(i64, idx_i32)
    ptr = llvm.getelementptr(
        base_ptr.type, base_ptr, [idx64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [ptr, v0, v1],
        "red.relaxed.gpu.global.add.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
    )


def _emit_atomic_add_v4_f32(
    m_ref: ir.Value,
    idx_i32: ir.Value,
    v0: ir.Value,
    v1: ir.Value,
    v2: ir.Value,
    v3: ir.Value,
) -> None:
    """Emit Hopper/Blackwell 128-bit vector ``red.relaxed.gpu.global.add.v4.f32``.

    Caller MUST guarantee ``idx_i32`` is a multiple of 4 (16-byte aligned in ``m_ref``).
    """
    i64 = ir.IntegerType.get_signless(64)
    f32 = ir.F32Type.get()
    base_ptr = mgpu.utils.memref_ptr(m_ref)
    idx64 = arith.extsi(i64, idx_i32)
    ptr = llvm.getelementptr(
        base_ptr.type, base_ptr, [idx64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [ptr, v0, v1, v2, v3],
        "red.relaxed.gpu.global.add.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
    )


def mgpu_atomic_add(ref: Any, idx: Array, val: Array, mask: Array | None = None) -> None:
    """Emit relaxed GPU global reduction atomic (``red.relaxed.gpu`` for f32, ``atomic_rmw`` for i32)."""
    dtype = ref.dtype
    if dtype not in (jnp.float32, jnp.int32, jnp.uint32):
        raise TypeError(f"mgpu_atomic_add supports float32/int32/uint32, got {dtype}")
    is_f32 = dtype == jnp.float32
    val_arr = jnp.asarray(val, dtype=dtype)

    if idx.shape == ():
        arg_types: tuple[Any, ...] = (_REF_RW, plgpu.Layout.WG_SPLAT, plgpu.Layout.WG_SPLAT)
        if mask is not None:
            arg_types = (*arg_types, plgpu.Layout.WG_SPLAT)

        def _satomic(ctx, m_ref, idx_fa, val_fa, mask_fa=None):
            del ctx
            is_t0 = mgpu.single_thread_predicate()
            cond = is_t0 if mask_fa is None else arith.andi(is_t0, _extract_splat(mask_fa))
            if_op = scf.IfOp(cond)
            with ir.InsertionPoint(if_op.then_block):
                _emit_atomic_add_elem(m_ref, _extract_splat(idx_fa), _extract_splat(val_fa), is_f32)
                scf.yield_([])

        op = plgpu.inline_mgpu(arg_types=arg_types, return_type=())(_satomic)
        if mask is None:
            op(ref, idx, val_arr)
        else:
            op(ref, idx, val_arr, jnp.asarray(mask, jnp.bool_))
        return

    shape = idx.shape
    layout = plgpu.Layout.WG_STRIDED(shape, vec_size=1)
    idx_c = plgpu.layout_cast(idx, layout)
    val_c = plgpu.layout_cast(jnp.broadcast_to(val_arr, shape), layout)
    has_mask = mask is not None
    if has_mask:
        mask_c = plgpu.layout_cast(jnp.broadcast_to(jnp.asarray(mask, jnp.bool_), shape), layout)
        arg_types = (_REF_RW, layout, layout, layout)
    else:
        arg_types = (_REF_RW, layout, layout)

    def _vatomic(ctx, m_ref, idx_fa, val_fa, mask_fa=None):
        del ctx
        flat_idx = idx_fa.registers.ravel()
        flat_val = val_fa.registers.ravel()
        if mask_fa is None:
            for k in range(len(flat_idx)):
                _emit_atomic_add_elem(
                    m_ref,
                    _scalar_from_reg(flat_idx[k]),
                    _scalar_from_reg(flat_val[k]),
                    is_f32,
                )
        else:
            flat_msk = mask_fa.registers.ravel()
            for k in range(len(flat_idx)):
                if_op = scf.IfOp(_scalar_from_reg(flat_msk[k]))
                with ir.InsertionPoint(if_op.then_block):
                    _emit_atomic_add_elem(
                        m_ref,
                        _scalar_from_reg(flat_idx[k]),
                        _scalar_from_reg(flat_val[k]),
                        is_f32,
                    )
                    scf.yield_([])

    op = plgpu.inline_mgpu(arg_types=arg_types, return_type=())(_vatomic)
    if has_mask:
        op(ref, idx_c, val_c, mask_c)
    else:
        op(ref, idx_c, val_c)


def mgpu_call(
    kernel_fn: Callable[..., None],
    *,
    out_shape: jax.ShapeDtypeStruct | Sequence[jax.ShapeDtypeStruct],
    grid: tuple[int, ...],
    input_output_aliases: dict[int, int] | None = None,
    scratch_types: Sequence[Any] | tuple[Any, ...] = (),
    num_threads: int = 1,
    uninit_outputs: bool = False,
    compiler_params: Any = _NO_REDUCE,
    pdl_wait: bool = False,
    pdl_launch: bool = False,
) -> Callable[..., Any]:
    """Launch a Mosaic GPU kernel with zero-copy aliases, default zero reduction scratch, and PDL.

    When ``pdl_wait`` / ``pdl_launch`` is set on Hopper+ (``sm_90+``), inserts Pallas
    Programmatic Dependent Launch (PDL) ``griddepcontrol`` instructions at kernel entry:
    ``griddepcontrol.wait`` first (this attaches ``mosaic_gpu.uses_pdl``, so XLA launches
    the kernel programmatically), then ``griddepcontrol.launch_dependents`` before the
    kernel body. The next PDL-launched kernel is therefore scheduled during this kernel's
    last wave instead of after its final CTA exits. Kernel bodies must not write global
    memory or read predecessor outputs before the wait; launch-only kernels (``pdl_launch``
    without ``pdl_wait``) are not launched programmatically and keep full stream ordering.
    """
    is_single_out = not isinstance(out_shape, (tuple, list))
    out_specs = [out_shape] if is_single_out else list(out_shape)
    grid_names = _GRID_AXIS_NAMES[: len(grid)]
    scratch_tuple = tuple(scratch_types)
    aliases = dict(input_output_aliases) if input_output_aliases else {}
    wg_kwargs: dict[str, Any] = {}
    if num_threads > 1:
        wg_kwargs["num_threads"] = num_threads
        wg_kwargs["thread_name"] = "wg"
    if compiler_params is not None:
        wg_kwargs["compiler_params"] = compiler_params
    use_pdl_wait = bool(pdl_wait and _is_hopper_or_newer())
    use_pdl_launch = bool(pdl_launch and _is_hopper_or_newer())
    if use_pdl_wait or use_pdl_launch:
        _orig_kernel_fn = kernel_fn

        def _pdl_kernel_fn(*k_refs):
            if use_pdl_wait:
                plgpu.griddepcontrol_wait()
            # Trigger before the body: the trigger fires only once every CTA of this grid
            # has executed it, and dependents still block in their own wait until this grid
            # completes and flushes memory, so data ordering is unchanged.
            if use_pdl_launch:
                plgpu.griddepcontrol_launch_dependents()
            _orig_kernel_fn(*k_refs)

        eff_kernel_fn = _pdl_kernel_fn
    else:
        eff_kernel_fn = kernel_fn

    def caller(*args: Array) -> Any:
        if not aliases:
            out_type_arg: Any = out_specs[0] if is_single_out else tuple(out_specs)
            kwargs: dict[str, Any] = dict(wg_kwargs)
            if scratch_tuple:
                kwargs["scratch_types"] = scratch_tuple
            res = plgpu.kernel(
                eff_kernel_fn,
                out_type=out_type_arg,
                grid=grid,
                grid_names=grid_names,
                **kwargs,
            )(*args)
            if not is_single_out and len(out_specs) == 1 and not isinstance(res, tuple):
                return (res,)
            return res

        alias_out_to_in = {v: k for k, v in aliases.items()}
        alias_in_indices = sorted(aliases.keys())
        ro_indices = [i for i in range(len(args)) if i not in aliases]
        unaliased_out_indices = [j for j in range(len(out_specs)) if j not in alias_out_to_in]

        alloc_fn = jax.lax.empty if uninit_outputs else jnp.zeros
        state_init = [args[i] for i in alias_in_indices] + [
            alloc_fn(out_specs[j].shape, dtype=out_specs[j].dtype) for j in unaliased_out_indices
        ]
        n_alias = len(alias_in_indices)
        alias_pos = {in_idx: pos for pos, in_idx in enumerate(alias_in_indices)}
        unaliased_pos = {
            out_idx: n_alias + pos for pos, out_idx in enumerate(unaliased_out_indices)
        }
        ro_args = [args[i] for i in ro_indices]

        def state_body(state_refs):
            def _wrapped(*k_refs):
                ro_refs = k_refs[: len(ro_indices)]
                scratch_refs = k_refs[len(ro_indices) :]
                in_map = dict(zip(ro_indices, ro_refs, strict=True))
                for in_idx, pos in alias_pos.items():
                    in_map[in_idx] = state_refs[pos]
                full_in_refs = [in_map[i] for i in range(len(args))]
                full_out_refs = [
                    state_refs[alias_pos[alias_out_to_in[j]]]
                    if j in alias_out_to_in
                    else state_refs[unaliased_pos[j]]
                    for j in range(len(out_specs))
                ]
                eff_kernel_fn(*full_in_refs, *full_out_refs, *scratch_refs)

            kwargs: dict[str, Any] = dict(wg_kwargs)
            if scratch_tuple:
                kwargs["scratch_types"] = scratch_tuple
            plgpu.kernel(
                _wrapped,
                out_type=(),
                grid=grid,
                grid_names=grid_names,
                **kwargs,
            )(*ro_args)

        out_state = pl.run_state(state_body)(state_init)
        results = [
            out_state[alias_pos[alias_out_to_in[j]]]
            if j in alias_out_to_in
            else out_state[unaliased_pos[j]]
            for j in range(len(out_specs))
        ]
        return results[0] if is_single_out else tuple(results)

    # pl.run_state (used for input_output_aliases) has no vmap batching rule in JAX 0.12.1;
    # non-aliased plgpu.kernel calls batch natively without a custom_vmap wrapper.
    dispatch = jax.custom_batching.sequential_vmap(caller) if aliases else caller

    def _maybe_cached_eager(*args: Array) -> Any:
        trace = _jax_core.trace_ctx.trace
        if not isinstance(trace, (_jax_core.EvalTrace, _jax_ad.LinearizeTrace)) or any(
            isinstance(a, jax.core.Tracer) for a in args
        ):
            return dispatch(*args)
        # Outside jax.jit, eager mpmd_map builds and compiles a fresh pjit on every invocation.
        # Cache a jitted wrapper keyed on the frozen kernel closure and launch config instead.
        key = _freeze_cache_key(
            (
                kernel_fn,
                out_specs,
                is_single_out,
                tuple(grid),
                aliases,
                scratch_tuple,
                num_threads,
                uninit_outputs,
                compiler_params,
                use_pdl_wait,
                use_pdl_launch,
                bool(jax.config.jax_enable_x64),
            ),
            set(),
        )
        if key is _UNCACHEABLE:
            return dispatch(*args)
        jitted = _EAGER_KERNEL_CACHE.get(key)
        if jitted is None:
            jitted = jax.jit(caller)
            _EAGER_KERNEL_CACHE[key] = jitted
            if len(_EAGER_KERNEL_CACHE) > _EAGER_CACHE_MAXSIZE:
                _EAGER_KERNEL_CACHE.popitem(last=False)
        else:
            _EAGER_KERNEL_CACHE.move_to_end(key)
        return jitted(*args)

    return _maybe_cached_eager


def mgpu_smem_load_scalar(s_ref: Any, idx: Any) -> Array:
    """Load a single scalar from 1D SMEM ref at ``idx``."""
    out_dtype = s_ref.dtype
    idx_arr = jnp.asarray(idx, dtype=jnp.int32)

    @plgpu.inline_mgpu(
        arg_types=(_REF_RO, plgpu.Layout.WG_SPLAT),
        return_type=plgpu.ShapeDtypeStruct((), out_dtype, plgpu.Layout.WG_SPLAT),
    )
    def _sload(ctx, sr, idx_fa):
        del ctx
        i_val = arith.index_cast(ir.IndexType.get(), _extract_splat(idx_fa))
        val = memref_d.load(sr, [i_val])
        return mgpu.FragmentedArray.splat(val, shape=(), is_signed=_is_signed_dtype(out_dtype))

    return _sload(s_ref, idx_arr)


def _dedup_refs(specs: Sequence[tuple[Any, ...]], ref_pos: int) -> tuple[list[Any], list[int]]:
    unique_refs: list[Any] = []
    ref_to_idx: dict[int, int] = {}
    mapped: list[int] = []
    for sp in specs:
        r = sp[ref_pos]
        rid = id(r)
        if rid not in ref_to_idx:
            ref_to_idx[rid] = len(unique_refs)
            unique_refs.append(r)
        mapped.append(ref_to_idx[rid])
    return unique_refs, mapped


def mgpu_prefetch_chunk_to_smem(
    fid_ref: Any,
    s_idx: Any,
    s_attr: Any,
    *,
    base_step: Array,
    start: Array,
    end_or_last: Array,
    chunk_sz: int,
    reverse: bool,
    field_specs: Sequence[tuple[bool, Any, int, int, float]],
    s_grad: Any = None,
    n_grad_rows: int = 0,
    grad_warps: int = 1,
    b_offset: Array | None = None,
    mod_n_gauss: int | None = None,
) -> None:
    """Cooperatively prefetch up to ``chunk_sz`` Gaussian records from GMEM into packed SMEM."""
    if chunk_sz <= 0 or chunk_sz > 128:
        raise ValueError(f"chunk_sz must be in [1, 128], got {chunk_sz}")
    if grad_warps not in (1, 4):
        raise ValueError(f"grad_warps must be 1 or 4, got {grad_warps}")
    if grad_warps == 4 and chunk_sz > 32:
        raise ValueError(f"grad_warps=4 requires chunk_sz <= 32, got {chunk_sz}")
    unique_refs, ref_indices = _dedup_refs(field_specs, 1)
    has_idx2 = mod_n_gauss is not None
    has_grad = s_grad is not None and n_grad_rows > 0

    scalar_args: list[Array] = [
        jnp.asarray(base_step, dtype=jnp.int32),
        jnp.asarray(start, dtype=jnp.int32),
        jnp.asarray(end_or_last, dtype=jnp.int32),
    ]
    if has_idx2:
        scalar_args.append(jnp.asarray(0 if b_offset is None else b_offset, dtype=jnp.int32))

    ref_args: list[Any] = [fid_ref, s_idx, s_attr, *unique_refs]
    ref_arg_types: list[Any] = [_REF_RO, _REF_WO, _REF_WO, *([_REF_RO] * len(unique_refs))]
    if has_grad:
        ref_args.append(s_grad)
        ref_arg_types.append(_REF_WO)

    arg_types = (
        *ref_arg_types,
        *((plgpu.Layout.WG_SPLAT,) * len(scalar_args)),
    )

    @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
    def _prefetch(ctx, *ir_args):
        del ctx
        n_refs = len(ref_args)
        refs_ir = ir_args[:n_refs]
        scalars_ir = ir_args[n_refs:]
        fid_ir, sidx_ir, sattr_ir = refs_ir[0], refs_ir[1], refs_ir[2]
        g_refs_ir = refs_ir[3 : 3 + len(unique_refs)]
        sgrad_ir = refs_ir[-1] if has_grad else None

        base_v = _extract_splat(scalars_ir[0])
        start_v = _extract_splat(scalars_ir[1])
        bound_v = _extract_splat(scalars_ir[2])
        boff_v = _extract_splat(scalars_ir[3]) if has_idx2 else None

        idx_ty = ir.IndexType.get()
        i32 = ir.IntegerType.get_signless(32)
        f32 = ir.F32Type.get()
        tid = gpu_d.thread_id(gpu_d.Dimension.x)
        tid_i32 = arith.index_cast(i32, tid)
        c_chunk = arith.constant(idx_ty, chunk_sz)
        c0_i32 = arith.constant(i32, 0)
        cneg1_i32 = arith.constant(i32, -1)
        c0_f32 = arith.constant(f32, 0.0)

        if_active = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid, c_chunk))
        with ir.InsertionPoint(if_active.then_block):
            if reverse:
                step = arith.subi(base_v, tid_i32)
                g_pos = arith.addi(start_v, step)
                valid = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sge, step, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.sle, g_pos, bound_v),
                )
            else:
                g_pos = arith.addi(base_v, tid_i32)
                valid = arith.cmpi(arith.CmpIPredicate.slt, g_pos, bound_v)

            if_valid = scf.IfOp(valid, [i32], has_else=True)
            with ir.InsertionPoint(if_valid.then_block):
                loaded_gid = memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])
                scf.yield_([loaded_gid])
            with ir.InsertionPoint(if_valid.else_block):
                scf.yield_([cneg1_i32])
            gid = if_valid.results[0]
            memref_d.store(gid, sidx_ir, [tid])

            gid_ok = arith.cmpi(arith.CmpIPredicate.sge, gid, c0_i32)
            idx_tys = [i32] if has_idx2 else []
            res_tys = [*idx_tys, *([f32] * len(field_specs))]
            if_ok = scf.IfOp(gid_ok, res_tys, has_else=True)
            with ir.InsertionPoint(if_ok.then_block):
                yield_vals: list[ir.Value] = []
                gid_idx = arith.index_cast(idx_ty, gid)
                idx2_idx = None
                if has_idx2:
                    assert mod_n_gauss is not None and boff_v is not None
                    mod_c = arith.constant(i32, mod_n_gauss)
                    idx2_v = arith.addi(boff_v, arith.remsi(gid, mod_c))
                    idx2_idx = arith.index_cast(idx_ty, idx2_v)
                    yield_vals.append(idx2_v)
                for row, (use_idx2, _, stride, offset, _) in enumerate(field_specs):
                    base_idx = idx2_idx if use_idx2 else gid_idx
                    assert base_idx is not None
                    g_off = (
                        base_idx
                        if stride == 1
                        else arith.muli(base_idx, arith.constant(idx_ty, stride))
                    )
                    if offset != 0:
                        g_off = arith.addi(g_off, arith.constant(idx_ty, offset))
                    yield_vals.append(memref_d.load(g_refs_ir[ref_indices[row]], [g_off]))
                scf.yield_(yield_vals)
            with ir.InsertionPoint(if_ok.else_block):
                else_vals: list[ir.Value] = [c0_i32] if has_idx2 else []
                for _, _, _, _, default_val in field_specs:
                    else_vals.append(
                        c0_f32 if default_val == 0.0 else arith.constant(f32, float(default_val))
                    )
                scf.yield_(else_vals)

            res_idx = 0
            if has_idx2:
                memref_d.store(if_ok.results[0], sidx_ir, [arith.addi(c_chunk, tid)])
                res_idx = 1
            for row in range(len(field_specs)):
                s_off = tid if row == 0 else arith.addi(arith.constant(idx_ty, row * chunk_sz), tid)
                memref_d.store(if_ok.results[res_idx + row], sattr_ir, [s_off])

            if has_grad and grad_warps == 1:
                assert sgrad_ir is not None
                for row in range(n_grad_rows):
                    s_off = (
                        tid if row == 0 else arith.addi(arith.constant(idx_ty, row * chunk_sz), tid)
                    )
                    memref_d.store(c0_f32, sgrad_ir, [s_off])
            scf.yield_([])
        if has_grad and grad_warps == 4:
            assert sgrad_ir is not None
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_idx = arith.index_cast(idx_ty, lane_i32)
            base_w = arith.addi(arith.muli(arith.index_cast(idx_ty, warp_i32), c_chunk), lane_idx)
            cond_z = (
                arith.constant(ir.IntegerType.get_signless(1), 1)
                if chunk_sz == 32
                else arith.cmpi(arith.CmpIPredicate.ult, lane_idx, c_chunk)
            )
            if_z = scf.IfOp(cond_z)
            with ir.InsertionPoint(if_z.then_block):
                row_stride = 4 * chunk_sz
                for row in range(n_grad_rows):
                    s_off = (
                        base_w
                        if row == 0
                        else arith.addi(arith.constant(idx_ty, row * row_stride), base_w)
                    )
                    memref_d.store(c0_f32, sgrad_ir, [s_off])
                scf.yield_([])
        gpu_d.barrier()

    _prefetch(*ref_args, *scalar_args)


def mgpu_flush_smem_atomics(
    s_idx: Any,
    s_grad: Any,
    *,
    chunk_sz: int,
    flush_specs: Sequence[tuple[int, bool, Any, int, int]],
    grad_warps: int = 1,
) -> None:
    """Flush accumulated per-Gaussian SMEM gradients to GMEM with global relaxed atomics."""
    if chunk_sz <= 0 or chunk_sz > 128:
        raise ValueError(f"chunk_sz must be in [1, 128], got {chunk_sz}")
    if grad_warps not in (1, 4):
        raise ValueError(f"grad_warps must be 1 or 4, got {grad_warps}")
    if grad_warps == 4 and chunk_sz > 32:
        raise ValueError(f"grad_warps=4 requires chunk_sz <= 32, got {chunk_sz}")
    if not flush_specs:
        return
    unique_refs, ref_indices = _dedup_refs(flush_specs, 2)
    need_idx2 = any(sp[1] for sp in flush_specs)
    ref_args: list[Any] = [s_idx, s_grad, *unique_refs]

    @plgpu.inline_mgpu(
        arg_types=(_REF_RO, _REF_RO, *([_REF_RW] * len(unique_refs))),
        return_type=(),
    )
    def _flush(ctx, *ir_args):
        del ctx
        sidx_ir, sgrad_ir = ir_args[0], ir_args[1]
        g_refs_ir = ir_args[2:]

        gpu_d.barrier()
        idx_ty = ir.IndexType.get()
        i32 = ir.IntegerType.get_signless(32)
        f32 = ir.F32Type.get()
        tid = gpu_d.thread_id(gpu_d.Dimension.x)
        c_chunk = arith.constant(idx_ty, chunk_sz)
        c0_i32 = arith.constant(i32, 0)
        c0_f32 = arith.constant(f32, 0.0)

        def _flush_item(
            idx_f: int,
            sp: tuple[int, bool, Any, int, int],
            gid: ir.Value,
            idx2: Any,
            lane_idx: ir.Value,
        ):
            row, use_idx2, _, stride, offset = sp
            if grad_warps == 1:
                s_off = (
                    lane_idx
                    if row == 0
                    else arith.addi(arith.constant(idx_ty, row * chunk_sz), lane_idx)
                )
                v = memref_d.load(sgrad_ir, [s_off])
            else:
                row_base = row * 4 * chunk_sz
                v = memref_d.load(
                    sgrad_ir,
                    [
                        lane_idx
                        if row_base == 0
                        else arith.addi(arith.constant(idx_ty, row_base), lane_idx)
                    ],
                )
                for w in range(1, 4):
                    s_off = arith.addi(arith.constant(idx_ty, row_base + w * chunk_sz), lane_idx)
                    v = arith.addf(v, memref_d.load(sgrad_ir, [s_off]))
            if_nz = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, v, c0_f32))
            with ir.InsertionPoint(if_nz.then_block):
                base_i32 = idx2 if use_idx2 else gid
                assert base_i32 is not None
                g_off = (
                    base_i32 if stride == 1 else arith.muli(base_i32, arith.constant(i32, stride))
                )
                if offset != 0:
                    g_off = arith.addi(g_off, arith.constant(i32, offset))
                _emit_atomic_add_elem(g_refs_ir[ref_indices[idx_f]], g_off, v, is_f32=True)
                scf.yield_([])

        if grad_warps == 1:
            if_active = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid, c_chunk))
            with ir.InsertionPoint(if_active.then_block):
                gid = memref_d.load(sidx_ir, [tid])
                if_ok = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, gid, c0_i32))
                with ir.InsertionPoint(if_ok.then_block):
                    idx2 = memref_d.load(sidx_ir, [arith.addi(c_chunk, tid)]) if need_idx2 else None
                    for idx_f, sp in enumerate(flush_specs):
                        _flush_item(idx_f, sp, gid, idx2, tid)
                    scf.yield_([])
                scf.yield_([])
        else:
            tid_i32 = arith.index_cast(i32, tid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_idx = arith.index_cast(idx_ty, lane_i32)
            if_active = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, lane_idx, c_chunk))
            with ir.InsertionPoint(if_active.then_block):
                gid = memref_d.load(sidx_ir, [lane_idx])
                if_ok = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, gid, c0_i32))
                with ir.InsertionPoint(if_ok.then_block):
                    idx2 = (
                        memref_d.load(sidx_ir, [arith.addi(c_chunk, lane_idx)])
                        if need_idx2
                        else None
                    )
                    for w_id in range(4):
                        specs_w = [
                            (idx_f, flush_specs[idx_f])
                            for idx_f in range(w_id, len(flush_specs), 4)
                        ]
                        if specs_w:
                            if_w = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.eq, warp_i32, arith.constant(i32, w_id)
                                )
                            )
                            with ir.InsertionPoint(if_w.then_block):
                                for idx_f, sp in specs_w:
                                    _flush_item(idx_f, sp, gid, idx2, lane_idx)
                                scf.yield_([])
                    scf.yield_([])
                scf.yield_([])
        gpu_d.barrier()

    _flush(*ref_args)


def mgpu_any_cta(cond: Array) -> Array:
    """Reduce a 1D ``WG_STRIDED`` boolean vector across the warpgroup via ``bar.red.or.pred``."""
    cond_b = jnp.asarray(cond, dtype=jnp.bool_)
    if cond_b.shape == ():
        return cond_b
    layout = plgpu.Layout.WG_STRIDED(cond_b.shape, vec_size=1)
    cond_c = plgpu.layout_cast(cond_b, layout)

    @plgpu.inline_mgpu(
        arg_types=(layout,),
        return_type=plgpu.ShapeDtypeStruct((), jnp.bool_, plgpu.Layout.WG_SPLAT),
    )
    def _any(ctx, cond_fa):
        del ctx
        flat = cond_fa.registers.ravel()
        c = _scalar_from_reg(flat[0])
        for k in range(1, len(flat)):
            c = arith.ori(c, _scalar_from_reg(flat[k]))
        res_b = _ptx_bar_red_or(c)
        return mgpu.FragmentedArray.splat(res_b, shape=(), is_signed=False)

    return _any(cond_c)


def mgpu_warp_reduce_store_pack(
    s_grad: Any,
    slot: Any,
    chunk_sz: int,
    vals: Sequence[Array],
    active_mask: Array | None = None,
) -> None:
    """Warp-shuffle sum 1D ``WG_STRIDED`` vectors and store per-warp results into SMEM."""
    if not vals:
        return
    if chunk_sz <= 0 or chunk_sz > 32:
        raise ValueError(
            f"mgpu_warp_reduce_store_pack requires chunk_sz in [1, 32], got {chunk_sz}"
        )
    shape = vals[0].shape
    layout = plgpu.Layout.WG_STRIDED(shape, vec_size=1)
    slot_arr = jnp.asarray(slot, dtype=jnp.int32)
    val_arrs = [plgpu.layout_cast(jnp.asarray(v, dtype=jnp.float32), layout) for v in vals]
    has_mask = active_mask is not None
    if has_mask:
        mask_arr = plgpu.layout_cast(
            jnp.broadcast_to(jnp.asarray(active_mask, jnp.bool_), shape), layout
        )
        arg_types = (
            _REF_WO,
            plgpu.Layout.WG_SPLAT,
            layout,
            *((layout,) * len(val_arrs)),
        )
    else:
        arg_types = (
            _REF_WO,
            plgpu.Layout.WG_SPLAT,
            *((layout,) * len(val_arrs)),
        )

    @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
    def _wpack(ctx, sg_ir, slot_fa, *rest_fas):
        del ctx
        if has_mask:
            mask_fa = rest_fas[0]
            val_fas = rest_fas[1:]
        else:
            mask_fa = None
            val_fas = rest_fas

        idx_ty = ir.IndexType.get()
        i1 = ir.IntegerType.get_signless(1)
        i32 = ir.IntegerType.get_signless(32)
        tid = gpu_d.thread_id(gpu_d.Dimension.x)
        tid_i32 = arith.index_cast(i32, tid)
        lane = arith.andi(tid_i32, arith.constant(i32, 31))
        warp = arith.shrui(tid_i32, arith.constant(i32, 5))
        is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, arith.constant(i32, 0))
        base_slot = arith.addi(
            arith.muli(arith.index_cast(idx_ty, warp), arith.constant(idx_ty, chunk_sz)),
            arith.index_cast(idx_ty, _extract_splat(slot_fa)),
        )

        def _emit_body():
            row_stride = 4 * chunk_sz
            for r, v_fa in enumerate(val_fas):
                flat_v = v_fa.registers.ravel()
                acc = _scalar_from_reg(flat_v[0])
                for k in range(1, len(flat_v)):
                    acc = arith.addf(acc, _scalar_from_reg(flat_v[k]))
                for delta in (16, 8, 4, 2, 1):
                    acc = arith.addf(acc, mgpu.utils.shfl_bfly(acc, delta))
                if_l0 = scf.IfOp(is_l0)
                with ir.InsertionPoint(if_l0.then_block):
                    off = (
                        base_slot
                        if r == 0
                        else arith.addi(arith.constant(idx_ty, r * row_stride), base_slot)
                    )
                    memref_d.store(acc, sg_ir, [off])
                    scf.yield_([])

        if mask_fa is not None:
            flat_m = mask_fa.registers.ravel()
            m_or = _scalar_from_reg(flat_m[0])
            for k in range(1, len(flat_m)):
                m_or = arith.ori(m_or, _scalar_from_reg(flat_m[k]))
            warp_any = mgpu.utils.inline_ptx(
                "vote.sync.any.pred $0, $1, 0xffffffff;",
                m_or,
                result_types=i1,
                has_side_effects=True,
                convergent=True,
            )
            if_wa = scf.IfOp(warp_any)
            with ir.InsertionPoint(if_wa.then_block):
                _emit_body()
                scf.yield_([])
        else:
            _emit_body()

    if has_mask:
        _wpack(s_grad, slot_arr, mask_arr, *val_arrs)
    else:
        _wpack(s_grad, slot_arr, *val_arrs)


def _ptx_ex2_approx(val: ir.Value) -> ir.Value:
    """Emit fast hardware approximate base-2 exponential ``ex2.approx.ftz.f32``."""
    return mgpu.utils.inline_ptx("ex2.approx.ftz.f32 $0, $1;", val, result_types=ir.F32Type.get())


def _ptx_rcp_approx(val: ir.Value) -> ir.Value:
    """Emit fast hardware approximate reciprocal ``rcp.approx.ftz.f32``."""
    return mgpu.utils.inline_ptx("rcp.approx.ftz.f32 $0, $1;", val, result_types=ir.F32Type.get())


def _ptx_rcp_rn(val: ir.Value) -> ir.Value:
    """Emit IEEE-754 exact round-to-nearest-even reciprocal ``rcp.rn.f32``."""
    return mgpu.utils.inline_ptx("rcp.rn.f32 $0, $1;", val, result_types=ir.F32Type.get())


def _ptx_fns_b32(mask: ir.Value, offset_1based: ir.Value) -> ir.Value:
    """Return 0-based bit index of the ``offset_1based``-th set bit in ``mask`` via ``fns.b32``."""
    return mgpu.utils.inline_ptx(
        "fns.b32 $0, $1, 0, $2;",
        mask,
        offset_1based,
        result_types=ir.IntegerType.get_signless(32),
    )


def _ptx_rsqrt_approx(val: ir.Value) -> ir.Value:
    """Emit fast hardware approximate reciprocal square root ``rsqrt.approx.ftz.f32``."""
    return mgpu.utils.inline_ptx("rsqrt.approx.ftz.f32 $0, $1;", val, result_types=ir.F32Type.get())


def _ptx_sqrt_approx(val: ir.Value) -> ir.Value:
    """Emit single-instruction SFU approximate square root ``sqrt.approx.f32``."""
    return mgpu.utils.inline_ptx("sqrt.approx.f32 $0, $1;", val, result_types=ir.F32Type.get())


def _ptx_lg2_approx(val: ir.Value) -> ir.Value:
    """Emit fast hardware approximate base-2 logarithm ``lg2.approx.ftz.f32``."""
    return mgpu.utils.inline_ptx("lg2.approx.ftz.f32 $0, $1;", val, result_types=ir.F32Type.get())


def _ptx_abs(val: ir.Value) -> ir.Value:
    """Emit hardware ``abs.f32``."""
    return mgpu.utils.inline_ptx("abs.f32 $0, $1;", val, result_types=ir.F32Type.get())


def _mlir_sigmoid(op: ir.Value) -> ir.Value:
    """Use identical FP32 opacity math in prep, projection and the Adam chain rule."""
    f32 = ir.F32Type.get()
    e_m = math_d.exp(arith.negf(_ptx_abs(op)))
    inv_d = _ptx_rcp_approx(arith.addf(arith.constant(f32, 1.0), e_m))
    return arith.select(
        arith.cmpf(arith.CmpFPredicate.OGE, op, arith.constant(f32, 0.0)),
        inv_d,
        arith.mulf(e_m, inv_d),
    )


def _ptx_shfl_bfly_i32(val: ir.Value, delta: int) -> ir.Value:
    """Emit full-warp butterfly shuffle on a 32-bit integer."""
    return mgpu.utils.inline_ptx(
        f"shfl.sync.bfly.b32 $0, $1, {delta}, 31, 0xffffffff;",
        val,
        result_types=ir.IntegerType.get_signless(32),
        has_side_effects=True,
        convergent=True,
    )


def _ptx_shfl_idx_i32(val: ir.Value, src_lane: ir.Value) -> ir.Value:
    """Emit full-warp indexed shuffle ``shfl.sync.idx.b32`` on an ``i32``."""
    return mgpu.utils.inline_ptx(
        "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
        val,
        src_lane,
        result_types=ir.IntegerType.get_signless(32),
        has_side_effects=True,
        convergent=True,
    )


def _ptx_vote_any(pred: ir.Value) -> ir.Value:
    """Emit full-warp ``vote.sync.any.pred`` reduction returning ``i1``."""
    return mgpu.utils.inline_ptx(
        "vote.sync.any.pred $0, $1, 0xffffffff;",
        pred,
        result_types=ir.IntegerType.get_signless(1),
        has_side_effects=True,
        convergent=True,
    )


def _ptx_vote_ballot(pred: ir.Value) -> ir.Value:
    """Emit full-warp ``vote.sync.ballot.b32`` returning 32-bit lane mask as ``i32``."""
    return mgpu.utils.inline_ptx(
        "vote.sync.ballot.b32 $0, $1, 0xffffffff;",
        pred,
        result_types=ir.IntegerType.get_signless(32),
        has_side_effects=True,
        convergent=True,
    )


def _ptx_vote_ballot_masked(pred: ir.Value, member_mask: ir.Value) -> ir.Value:
    """Emit ``vote.sync.ballot.b32`` over the lanes in ``member_mask`` (an ``i32``).

    Every lane named in ``member_mask`` must execute the vote; lanes outside it read as 0.
    """
    return mgpu.utils.inline_ptx(
        "vote.sync.ballot.b32 $0, $1, $2;",
        pred,
        member_mask,
        result_types=ir.IntegerType.get_signless(32),
        has_side_effects=True,
        convergent=True,
    )


def _ptx_popc(val: ir.Value) -> ir.Value:
    """Emit hardware 32-bit population count ``popc.b32``."""
    return mgpu.utils.inline_ptx(
        "popc.b32 $0, $1;", val, result_types=ir.IntegerType.get_signless(32)
    )


def _ptx_clz(val: ir.Value) -> ir.Value:
    """Emit hardware 32-bit count leading zeros ``clz.b32``."""
    return mgpu.utils.inline_ptx(
        "clz.b32 $0, $1;", val, result_types=ir.IntegerType.get_signless(32)
    )


def _ptx_brev(val: ir.Value) -> ir.Value:
    """Emit hardware 32-bit bit reverse ``brev.b32``."""
    return mgpu.utils.inline_ptx(
        "brev.b32 $0, $1;", val, result_types=ir.IntegerType.get_signless(32)
    )


def _ptx_lanemask_lt() -> ir.Value:
    """Read special register ``%lanemask_lt`` (1-cycle bitmask of lanes strictly below current)."""
    return llvm.inline_asm(
        ir.IntegerType.get_signless(32),
        [],
        "mov.u32 $0, %lanemask_lt;",
        "=r",
        has_side_effects=False,
    )


def _ptx_redux_max_s32(val: ir.Value) -> ir.Value:
    """Emit single-instruction full-warp signed int32 max ``redux.sync.max.s32``."""
    return mgpu.utils.inline_ptx(
        "redux.sync.max.s32 $0, $1, 0xffffffff;",
        val,
        result_types=ir.IntegerType.get_signless(32),
        has_side_effects=True,
        convergent=True,
    )


def _smem_base_u32(s_ir: ir.Value) -> ir.Value:
    """Extract 32-bit shared-memory byte base address (eliminates 64-bit %rd address regs)."""
    i32 = ir.IntegerType.get_signless(32)
    return llvm.ptrtoint(i32, mgpu.utils.memref_ptr(s_ir))


def _smem_addr_u32(base_u32: ir.Value, elem_off_i32: ir.Value, elem_shift: int = 2) -> ir.Value:
    """Compute 32-bit SMEM byte address ``base_u32 + (elem_off_i32 << elem_shift)``."""
    i32 = ir.IntegerType.get_signless(32)
    byte_off = (
        elem_off_i32
        if elem_shift == 0
        else arith.shli(elem_off_i32, arith.constant(i32, elem_shift))
    )
    return arith.addi(base_u32, byte_off)


def _ptx_ld_shared_f32(addr_u32: ir.Value, byte_off: int = 0) -> ir.Value:
    """Load ``f32`` from 32-bit shared-memory address with optional constant byte offset."""
    asm = "ld.shared.f32 $0, [$1];" if byte_off == 0 else f"ld.shared.f32 $0, [$1+{byte_off}];"
    return llvm.inline_asm(ir.F32Type.get(), [addr_u32], asm, "=f,r", has_side_effects=True)


def _ptx_st_shared_f32(val: ir.Value, addr_u32: ir.Value, byte_off: int = 0) -> None:
    """Store ``f32`` to 32-bit shared-memory address with optional constant byte offset."""
    asm = "st.shared.f32 [$0], $1;" if byte_off == 0 else f"st.shared.f32 [$0+{byte_off}], $1;"
    llvm.inline_asm(ir.Type.parse("!llvm.void"), [addr_u32, val], asm, "r,f", has_side_effects=True)


def _ptx_ld_shared_i32(addr_u32: ir.Value, byte_off: int = 0) -> ir.Value:
    """Load ``i32`` from 32-bit shared-memory address with optional constant byte offset."""
    asm = "ld.shared.u32 $0, [$1];" if byte_off == 0 else f"ld.shared.u32 $0, [$1+{byte_off}];"
    return llvm.inline_asm(
        ir.IntegerType.get_signless(32), [addr_u32], asm, "=r,r", has_side_effects=True
    )


def _ptx_st_shared_i32(val: ir.Value, addr_u32: ir.Value, byte_off: int = 0) -> None:
    """Store ``i32`` to 32-bit shared-memory address with optional constant byte offset."""
    asm = "st.shared.u32 [$0], $1;" if byte_off == 0 else f"st.shared.u32 [$0+{byte_off}], $1;"
    llvm.inline_asm(ir.Type.parse("!llvm.void"), [addr_u32, val], asm, "r,r", has_side_effects=True)


def _ptx_ld_shared_u16_as_i32(addr_u32: ir.Value, byte_off: int = 0) -> ir.Value:
    """Load zero-extended ``u16`` as ``i32`` from 32-bit SMEM address (no i16 register)."""
    asm = "ld.shared.u16 $0, [$1];" if byte_off == 0 else f"ld.shared.u16 $0, [$1+{byte_off}];"
    return llvm.inline_asm(
        ir.IntegerType.get_signless(32), [addr_u32], asm, "=r,r", has_side_effects=True
    )


def _ptx_st_shared_u16_from_i32(val_i32: ir.Value, addr_u32: ir.Value, byte_off: int = 0) -> None:
    """Store low 16 bits of ``i32`` to 32-bit SMEM address (no i16 register)."""
    asm = "st.shared.u16 [$0], $1;" if byte_off == 0 else f"st.shared.u16 [$0+{byte_off}], $1;"
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"), [addr_u32, val_i32], asm, "r,r", has_side_effects=True
    )


def _ptx_cp_async_16_u32(
    s_addr_u32: ir.Value, g_ir: ir.Value, g_off_i64: ir.Value, byte_off: int = 0
) -> None:
    """Emit 16-byte ``cp.async.ca.shared.global`` using a 32-bit SMEM byte address."""
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    asm = (
        "cp.async.ca.shared.global [$0], [$1], 16;"
        if byte_off == 0
        else f"cp.async.ca.shared.global [$0+{byte_off}], [$1], 16;"
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [s_addr_u32, g_ptr],
        asm,
        "r,l",
        has_side_effects=True,
    )


def _ptx_cp_async_4_u32(
    s_addr_u32: ir.Value,
    g_ir: ir.Value,
    g_off_i64: ir.Value,
    src_size_i32: ir.Value,
    byte_off: int = 0,
) -> None:
    """Emit 4-byte ``cp.async.ca.shared.global`` using a 32-bit SMEM byte address."""
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    asm = (
        "cp.async.ca.shared.global [$0], [$1], 4, $2;"
        if byte_off == 0
        else f"cp.async.ca.shared.global [$0+{byte_off}], [$1], 4, $2;"
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [s_addr_u32, g_ptr, src_size_i32],
        asm,
        "r,l,r",
        has_side_effects=True,
    )


def _ptx_bar_red_or(pred: ir.Value) -> ir.Value:
    """Emit CTA-wide 128-thread barrier + OR predicate reduction via ``bar.red.or.pred``."""
    return mgpu.utils.inline_ptx(
        f"bar.red.or.pred $0, $1, {mgpu.utils.WARPGROUP_SIZE}, $2;",
        mgpu.utils.warpgroup_barrier_idx(sync=False),
        pred,
        result_types=ir.IntegerType.get_signless(1),
        has_side_effects=True,
        convergent=True,
    )


def _ptx_bar_red_or_cta(pred: ir.Value) -> ir.Value:
    """Emit whole-CTA barrier 0 + OR predicate reduction via ``bar.red.or.pred`` (any CTA size)."""
    return mgpu.utils.inline_ptx(
        "bar.red.or.pred $0, 0, $1;",
        pred,
        result_types=ir.IntegerType.get_signless(1),
        has_side_effects=True,
        convergent=True,
    )


def _ptx_bar_warp_sync() -> None:
    """Emit full-warp synchronization barrier ``bar.warp.sync 0xffffffff``."""
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [],
        "bar.warp.sync 0xffffffff;",
        "",
        has_side_effects=True,
    )


def _ptx_cp_async_16(
    s_ir: ir.Value, s_off_idx: ir.Value, g_ir: ir.Value, g_off_i64: ir.Value
) -> None:
    """Emit non-blocking 16-byte async copy from global memory to shared memory (``cp.async.ca``)."""
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    f32 = ir.F32Type.get()
    s_base = mgpu.utils.memref_ptr(s_ir)
    g_base = mgpu.utils.memref_ptr(g_ir)
    s_ptr = llvm.getelementptr(
        s_base.type,
        s_base,
        [arith.index_cast(i64, s_off_idx)],
        [-2147483648],
        f32,
        llvm.GEPNoWrapFlags.none,
    )
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    s_addr32 = llvm.ptrtoint(i32, s_ptr)
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [s_addr32, g_ptr],
        "cp.async.ca.shared.global [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
    )


def _ptx_atom_global_add_u32(g_ir: ir.Value, g_off_i64: ir.Value, val: ir.Value) -> ir.Value:
    """Emit ``atom.relaxed.gpu.global.add.u32`` returning the previous value."""
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
    )
    return llvm.inline_asm(
        i32,
        [g_ptr, val],
        "atom.relaxed.gpu.global.add.u32 $0, [$1], $2;",
        "=r,l,r",
        has_side_effects=True,
    )


def _ptx_red_global_add_u32(val: ir.Value, g_ir: ir.Value, g_off_i64: ir.Value) -> None:
    """Emit ``red.relaxed.gpu.global.add.u32`` (fire-and-forget unsigned 32-bit global add)."""
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, val],
        "red.relaxed.gpu.global.add.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
    )


def _ptx_st_global_relaxed_u32(val: ir.Value, g_ir: ir.Value, g_off_i64: ir.Value) -> None:
    """Emit GPU-scope coherent ``st.relaxed.gpu.global.u32`` for single-word lookback descriptors."""
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, val],
        "st.relaxed.gpu.global.u32 [$0], $1;",
        "l,r",
        has_side_effects=True,
    )


def _ptx_ld_global_relaxed_u32(g_ir: ir.Value, g_off_i64: ir.Value) -> ir.Value:
    """Emit GPU-scope coherent ``ld.relaxed.gpu.global.u32`` for single-word lookback polling."""
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
    )
    return llvm.inline_asm(
        i32,
        [g_ptr],
        "ld.relaxed.gpu.global.u32 $0, [$1];",
        "=r,l",
        has_side_effects=True,
    )


def _ptx_ld_global_cs_f32(g_ir: ir.Value, g_off_idx: ir.Value) -> ir.Value:
    """Emit streaming (evict-first) ``ld.global.cs.f32`` load."""
    i64 = ir.IntegerType.get_signless(64)
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type,
        g_base,
        [arith.index_cast(i64, g_off_idx)],
        [-2147483648],
        f32,
        llvm.GEPNoWrapFlags.none,
    )
    return llvm.inline_asm(
        f32,
        [g_ptr],
        "ld.global.cs.f32 $0, [$1];",
        "=f,l",
        has_side_effects=True,
    )


def _ptx_ld_global_l2_last_f32(g_ir: ir.Value, g_off_idx: ir.Value) -> ir.Value:
    """Hint that a scalar FP32 load should be evicted from L2 last."""
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type,
        g_base,
        [arith.index_cast(ir.IntegerType.get_signless(64), g_off_idx)],
        [-2147483648],
        f32,
        llvm.GEPNoWrapFlags.none,
    )
    return llvm.inline_asm(
        f32,
        [g_ptr],
        "{ .reg .b64 policy; "
        "createpolicy.fractional.L2::evict_last.b64 policy, 1.0; "
        "ld.global.L2::cache_hint.f32 $0, [$1], policy; }",
        "=f,l",
        has_side_effects=True,
    )


def _ptx_st_global_cs_f32(val: ir.Value, g_ir: ir.Value, g_off_idx: ir.Value) -> None:
    """Emit streaming (evict-first) ``st.global.cs.f32`` store."""
    i64 = ir.IntegerType.get_signless(64)
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type,
        g_base,
        [arith.index_cast(i64, g_off_idx)],
        [-2147483648],
        f32,
        llvm.GEPNoWrapFlags.none,
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, val],
        "st.global.cs.f32 [$0], $1;",
        "l,f",
        has_side_effects=True,
    )


def _ptx_ld_global_bf16_as_f32(g_ir: ir.Value, g_off_idx: ir.Value, *, cop_cs: bool) -> ir.Value:
    """Load a ``bfloat16`` element as exact ``float32`` via raw 16-bit PTX load + shift."""
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type,
        g_base,
        [arith.index_cast(i64, g_off_idx)],
        [-2147483648],
        i16,
        llvm.GEPNoWrapFlags.none,
    )
    asm = "ld.global.cs.u16 $0, [$1];" if cop_cs else "ld.global.u16 $0, [$1];"
    raw_u16 = llvm.inline_asm(i16, [g_ptr], asm, "=h,l", has_side_effects=True)
    return arith.bitcast(f32, arith.shli(arith.extui(i32, raw_u16), arith.constant(i32, 16)))


def _ptx_st_global_u16(
    raw_u16: ir.Value, g_ir: ir.Value, g_off_idx: ir.Value, *, cop_cs: bool
) -> None:
    """Store a raw 16-bit payload (e.g. encoded ``bfloat16``) to global memory."""
    i16 = ir.IntegerType.get_signless(16)
    i64 = ir.IntegerType.get_signless(64)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type,
        g_base,
        [arith.index_cast(i64, g_off_idx)],
        [-2147483648],
        i16,
        llvm.GEPNoWrapFlags.none,
    )
    asm = "st.global.cs.u16 [$0], $1;" if cop_cs else "st.global.u16 [$0], $1;"
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, raw_u16],
        asm,
        "l,h",
        has_side_effects=True,
    )


def _ptx_st_global_f32_as_bf16(
    val: ir.Value,
    g_ir: ir.Value,
    g_off_idx: ir.Value,
    *,
    cop_cs: bool,
    sr_seed_i32: ir.Value | None = None,
) -> None:
    """Store ``float32`` as ``bfloat16`` (RNE by default, or unbiased Murmur3-fmix32 SR)."""
    i16 = ir.IntegerType.get_signless(16)
    if sr_seed_i32 is None:
        raw_u16 = arith.bitcast(i16, arith.truncf(ir.BF16Type.get(), val))
    else:
        i32 = ir.IntegerType.get_signless(32)
        elem_i32 = arith.index_cast(i32, g_off_idx)
        h = arith.xori(elem_i32, arith.muli(sr_seed_i32, arith.constant(i32, -0x61C88647)))
        c16 = arith.constant(i32, 16)
        h = arith.xori(h, arith.shrui(h, c16))
        h = arith.muli(h, arith.constant(i32, -0x7A143595))
        h = arith.xori(h, arith.shrui(h, arith.constant(i32, 13)))
        h = arith.muli(h, arith.constant(i32, -0x3D4D51CB))
        h = arith.xori(h, arith.shrui(h, c16))
        rand16 = arith.andi(h, arith.constant(i32, 0xFFFF))
        bits = arith.bitcast(i32, val)
        abs_bits = arith.andi(bits, arith.constant(i32, 0x7FFFFFFF))
        safe = arith.cmpi(arith.CmpIPredicate.ult, abs_bits, arith.constant(i32, 0x7F7F0000))
        rounded = arith.select(safe, arith.addi(bits, rand16), bits)
        raw_u16 = arith.trunci(i16, arith.shrui(rounded, c16))
    _ptx_st_global_u16(raw_u16, g_ir, g_off_idx, cop_cs=cop_cs)


def _ptx_st_global_v4_f32(
    v0: ir.Value,
    v1: ir.Value,
    v2: ir.Value,
    v3: ir.Value,
    g_ir: ir.Value,
    g_off_i64: ir.Value,
) -> None:
    """Emit 16-byte aligned ``st.global.v4.f32`` vector store."""
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, v0, v1, v2, v3],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
    )


def _ptx_st_global_v2_f32(
    v0: ir.Value,
    v1: ir.Value,
    g_ir: ir.Value,
    g_off_i64: ir.Value,
) -> None:
    """Emit 8-byte aligned ``st.global.v2.f32`` store."""
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, v0, v1],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
    )


def _ptx_st_global_v2_i32(
    v0: ir.Value,
    v1: ir.Value,
    g_ir: ir.Value,
    g_off_i64: ir.Value,
) -> None:
    """Emit 8-byte aligned ``st.global.v2.b32`` store."""
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, v0, v1],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
    )


def _ptx_st_global_cs_v4_f32(
    v0: ir.Value,
    v1: ir.Value,
    v2: ir.Value,
    v3: ir.Value,
    g_ir: ir.Value,
    g_off_i64: ir.Value,
) -> None:
    """Emit 16-byte aligned streaming (evict-first) ``st.global.cs.v4.f32`` store."""
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, v0, v1, v2, v3],
        "st.global.cs.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
    )


def _ptx_red_shared_add_u32_1(s_addr_u32: ir.Value) -> None:
    """Emit non-returning CTA-scoped relaxed ``red.relaxed.cta.shared::cta.add.u32 [$0], 1;``."""
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [s_addr_u32],
        "red.relaxed.cta.shared::cta.add.u32 [$0], 1;",
        "r",
        has_side_effects=True,
    )


def _ptx_st_global_cs_v8_f32(
    v0: ir.Value,
    v1: ir.Value,
    v2: ir.Value,
    v3: ir.Value,
    v4: ir.Value,
    v5: ir.Value,
    v6: ir.Value,
    v7: ir.Value,
    g_ir: ir.Value,
    g_off_i64: ir.Value,
) -> None:
    """Blackwell ``sm_100+`` 32-byte aligned streaming ``st.global.cs.v8.b32`` store."""
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, v0, v1, v2, v3, v4, v5, v6, v7],
        "st.global.cs.v8.b32 [$0], {$1, $2, $3, $4, $5, $6, $7, $8};",
        "l,f,f,f,f,f,f,f,f",
        has_side_effects=True,
    )


def _ptx_st_global_v8_f32(
    v0: ir.Value,
    v1: ir.Value,
    v2: ir.Value,
    v3: ir.Value,
    v4: ir.Value,
    v5: ir.Value,
    v6: ir.Value,
    v7: ir.Value,
    g_ir: ir.Value,
    g_off_i64: ir.Value,
    *,
    cache_hint: str = "",
) -> None:
    """Blackwell ``sm_100+`` 32-byte aligned ``st.global[hint].v8.b32`` store (8 ``f32``)."""
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, v0, v1, v2, v3, v4, v5, v6, v7],
        f"st.global{cache_hint}.v8.b32 [$0], {{$1, $2, $3, $4, $5, $6, $7, $8}};",
        "l,f,f,f,f,f,f,f,f",
        has_side_effects=True,
    )


def _ptx_st_global_v8_i32(
    vals: Sequence[ir.Value],
    g_ir: ir.Value,
    g_off_i64: ir.Value,
    *,
    cache_hint: str = "",
) -> None:
    """Blackwell ``sm_100+`` 32-byte aligned ``st.global[hint].v8.b32`` store (8 ``i32``)."""
    assert len(vals) == 8
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, *vals],
        f"st.global{cache_hint}.v8.b32 [$0], {{$1, $2, $3, $4, $5, $6, $7, $8}};",
        "l,r,r,r,r,r,r,r,r",
        has_side_effects=True,
    )


def _ptx_ld_global_v8_i32(
    g_ir: ir.Value,
    g_off_i64: ir.Value,
    *,
    cache_hint: str = "",
    elem_ty: ir.Type | None = None,
) -> tuple[ir.Value, ...]:
    """Blackwell ``sm_100+`` 32-byte aligned ``ld.global[hint].v8.b32`` returning 8 ``i32``."""
    i32 = ir.IntegerType.get_signless(32)
    gep_ty = elem_ty if elem_ty is not None else i32
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], gep_ty, llvm.GEPNoWrapFlags.none
    )
    st_ty = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32, i32, i32, i32, i32)>")
    res = llvm.inline_asm(
        st_ty,
        [g_ptr],
        f"ld.global{cache_hint}.v8.b32 {{$0, $1, $2, $3, $4, $5, $6, $7}}, [$8];",
        "=r,=r,=r,=r,=r,=r,=r,=r,l",
        has_side_effects=True,
    )
    return tuple(llvm.extractvalue(i32, res, [k]) for k in range(8))


def _ptx_ld_global_v8_f32(
    g_ir: ir.Value,
    g_off_i64: ir.Value,
    *,
    cache_hint: str = "",
) -> tuple[ir.Value, ...]:
    """Blackwell ``sm_100+`` 32-byte aligned ``ld.global[hint].v8.b32`` returning 8 ``f32``."""
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [g_ptr],
        f"ld.global{cache_hint}.v8.b32 {{$0, $1, $2, $3, $4, $5, $6, $7}}, [$8];",
        "=f,=f,=f,=f,=f,=f,=f,=f,l",
        has_side_effects=True,
    )
    return tuple(llvm.extractvalue(f32, res, [k]) for k in range(8))


def _ptx_ld_shared_v4_f32(
    s_addr_u32: ir.Value, byte_off: int = 0
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """Emit 16-byte aligned 32-bit SMEM ``ld.shared.v4.b32`` returning 4 ``f32``."""
    f32 = ir.F32Type.get()
    off_str = f"+{byte_off}" if byte_off else ""
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [s_addr_u32],
        f"ld.shared.v4.b32 {{$0, $1, $2, $3}}, [$4{off_str}];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
    )
    return (
        llvm.extractvalue(f32, res, [0]),
        llvm.extractvalue(f32, res, [1]),
        llvm.extractvalue(f32, res, [2]),
        llvm.extractvalue(f32, res, [3]),
    )


def _ptx_ld_shared_v2_f32(s_addr_u32: ir.Value, byte_off: int = 0) -> tuple[ir.Value, ir.Value]:
    """Emit 8-byte aligned 32-bit SMEM ``ld.shared.v2.b32`` returning 2 ``f32``."""
    f32 = ir.F32Type.get()
    off_str = f"+{byte_off}" if byte_off else ""
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [s_addr_u32],
        f"ld.shared.v2.b32 {{$0, $1}}, [$2{off_str}];",
        "=f,=f,r",
        has_side_effects=True,
    )
    return llvm.extractvalue(f32, res, [0]), llvm.extractvalue(f32, res, [1])


def _ptx_st_shared_v4_f32(
    v0: ir.Value,
    v1: ir.Value,
    v2: ir.Value,
    v3: ir.Value,
    s_addr_u32: ir.Value,
    byte_off: int = 0,
) -> None:
    """Emit 16-byte aligned 32-bit SMEM ``st.shared.v4.b32`` storing 4 ``f32``."""
    off_str = f"+{byte_off}" if byte_off else ""
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [s_addr_u32, v0, v1, v2, v3],
        f"st.shared.v4.b32 [$0{off_str}], {{$1, $2, $3, $4}};",
        "r,f,f,f,f",
        has_side_effects=True,
    )


def _ptx_st_shared_v2_f32(
    v0: ir.Value,
    v1: ir.Value,
    s_addr_u32: ir.Value,
    byte_off: int = 0,
) -> None:
    """Emit 8-byte aligned 32-bit SMEM ``st.shared.v2.b32`` storing 2 ``f32``."""
    off_str = f"+{byte_off}" if byte_off else ""
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [s_addr_u32, v0, v1],
        f"st.shared.v2.b32 [$0{off_str}], {{$1, $2}};",
        "r,f,f",
        has_side_effects=True,
    )


def _ptx_ex2_approx_f16(a_f32: ir.Value) -> ir.Value:
    """Compute ``2^a`` via Hopper/Blackwell ``ex2.approx.f16`` (``MUFU.EX2.F16``)."""
    f32 = ir.F32Type.get()
    return llvm.inline_asm(
        f32,
        [a_f32],
        "{ .reg .b16 h0, h1; cvt.rn.f16.f32 h0, $1; ex2.approx.f16 h1, h0; cvt.f32.f16 $0, h1; }",
        "=f,f",
        has_side_effects=False,
    )


def _ptx_ex2_approx_f16x2(a_f32: ir.Value, b_f32: ir.Value) -> tuple[ir.Value, ir.Value]:
    """Compute ``(2^a, 2^b)`` in one Hopper/Blackwell ``ex2.approx.f16x2`` SFU op."""
    f32 = ir.F32Type.get()
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [a_f32, b_f32],
        "{ .reg .b32 h0, h1; .reg .b16 lo, hi; "
        "cvt.rn.f16x2.f32 h0, $3, $2; "
        "ex2.approx.f16x2 h1, h0; "
        "mov.b32 {lo, hi}, h1; "
        "cvt.f32.f16 $0, lo; cvt.f32.f16 $1, hi; }",
        "=f,=f,f,f",
        has_side_effects=False,
    )
    return llvm.extractvalue(f32, res, [0]), llvm.extractvalue(f32, res, [1])


def _ptx_st_bulk_shared_zero(tid_i32: ir.Value, s_addr_u32: ir.Value, nbytes: int) -> None:
    """Blackwell ``sm_100+`` hardware ``st.bulk.weak.shared::cta`` zero-fill from thread 0.

    ``s_addr_u32`` and ``nbytes`` must be 8-byte aligned; follow with a CTA barrier before reads.
    """
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [tid_i32, s_addr_u32],
        f"{{ .reg .pred p0; setp.eq.u32 p0, $0, 0; "
        f"@p0 st.bulk.weak.shared::cta [$1], {int(nbytes)}, 0; }}",
        "r,r",
        has_side_effects=True,
    )


def _ptx_tma_1d_load_2buf(
    tid_i32: ir.Value,
    mbar_u32: ir.Value,
    s0_u32: ir.Value,
    g0_ir: ir.Value,
    g0_off_i64: ir.Value,
    nbytes0: int,
    g0_elem_ty: ir.Type,
    s1_u32: ir.Value | None = None,
    g1_ir: ir.Value | None = None,
    g1_off_i64: ir.Value | None = None,
    nbytes1: int = 0,
    g1_elem_ty: ir.Type | None = None,
) -> None:
    """Issue 1 or 2 Hopper/Blackwell 1D TMA bulk loads from thread 0 (mbarrier initialized)."""
    g0_base = mgpu.utils.memref_ptr(g0_ir)
    g0_ptr = llvm.getelementptr(
        g0_base.type, g0_base, [g0_off_i64], [-2147483648], g0_elem_ty, llvm.GEPNoWrapFlags.none
    )
    tot_bytes = int(nbytes0) + (int(nbytes1) if s1_u32 is not None else 0)
    if (
        s1_u32 is not None
        and g1_ir is not None
        and g1_off_i64 is not None
        and g1_elem_ty is not None
    ):
        g1_base = mgpu.utils.memref_ptr(g1_ir)
        g1_ptr = llvm.getelementptr(
            g1_base.type,
            g1_base,
            [g1_off_i64],
            [-2147483648],
            g1_elem_ty,
            llvm.GEPNoWrapFlags.none,
        )
        llvm.inline_asm(
            ir.Type.parse("!llvm.void"),
            [tid_i32, mbar_u32, s0_u32, g0_ptr, s1_u32, g1_ptr],
            f"{{ .reg .pred p0; setp.eq.u32 p0, $0, 0; "
            f"@p0 mbarrier.init.shared::cta.b64 [$1], 1; "
            f"@p0 fence.proxy.async.shared::cta; "
            f"@p0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [$1], {tot_bytes}; "
            f"@p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$2], [$3], {nbytes0}, [$1]; "
            f"@p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$4], [$5], {nbytes1}, [$1]; }}",
            "r,r,r,l,r,l",
            has_side_effects=True,
        )
    else:
        llvm.inline_asm(
            ir.Type.parse("!llvm.void"),
            [tid_i32, mbar_u32, s0_u32, g0_ptr],
            f"{{ .reg .pred p0; setp.eq.u32 p0, $0, 0; "
            f"@p0 mbarrier.init.shared::cta.b64 [$1], 1; "
            f"@p0 fence.proxy.async.shared::cta; "
            f"@p0 mbarrier.arrive.expect_tx.shared::cta.b64 _, [$1], {tot_bytes}; "
            f"@p0 cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [$2], [$3], {nbytes0}, [$1]; }}",
            "r,r,r,l",
            has_side_effects=True,
        )


_MBAR_LABEL_SEQ = 0


def _ptx_mbar_wait_parity(mbar_u32: ir.Value, parity: int = 0) -> None:
    """Spin-wait CTA threads on mbarrier parity (Hopper/Blackwell ``sm_90+``)."""
    global _MBAR_LABEL_SEQ
    _MBAR_LABEL_SEQ += 1
    lbl = f"L_mbw_{parity}_{_MBAR_LABEL_SEQ}"
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [mbar_u32],
        f"{{ .reg .pred p_done; {lbl}: "
        f"mbarrier.try_wait.parity.shared::cta.b64 p_done, [$0], {parity}; "
        f"@!p_done bra {lbl}; }}",
        "r",
        has_side_effects=True,
    )


def _ptx_st_global_v4_i32(
    v0: ir.Value,
    v1: ir.Value,
    v2: ir.Value,
    v3: ir.Value,
    g_ir: ir.Value,
    g_off_i64: ir.Value,
) -> None:
    """Emit 16-byte aligned ``st.global.v4.u32`` vector store for 4 ``i32`` values."""
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
    )
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [g_ptr, v0, v1, v2, v3],
        "st.global.v4.u32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
    )


def _ptx_ld_global_v4_i32(
    g_ir: ir.Value, g_off_i64: ir.Value, *, cache_hint: str = ""
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """Emit 16-byte aligned ``ld.global[hint].v4.u32`` vector load returning 4 ``i32`` values."""
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
    )
    st_ty = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    res = llvm.inline_asm(
        st_ty,
        [g_ptr],
        f"ld.global{cache_hint}.v4.u32 {{$0, $1, $2, $3}}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
    )
    return (
        llvm.extractvalue(i32, res, [0]),
        llvm.extractvalue(i32, res, [1]),
        llvm.extractvalue(i32, res, [2]),
        llvm.extractvalue(i32, res, [3]),
    )


def _ptx_ld_global_v4_f32(
    g_ir: ir.Value, g_off_i64: ir.Value, *, cop_cs: bool = False, cache_hint: str = ""
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """Emit 16-byte aligned ``ld.global[.cs|hint].v4.f32`` vector load returning 4 ``f32`` values."""
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    hint = cache_hint if cache_hint else (".cs" if cop_cs else "")
    res = llvm.inline_asm(
        st_ty,
        [g_ptr],
        f"ld.global{hint}.v4.f32 {{$0, $1, $2, $3}}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=True,
    )
    return (
        llvm.extractvalue(f32, res, [0]),
        llvm.extractvalue(f32, res, [1]),
        llvm.extractvalue(f32, res, [2]),
        llvm.extractvalue(f32, res, [3]),
    )


def _ptx_ld_global_v2_i32(g_ir: ir.Value, g_off_i64: ir.Value) -> tuple[ir.Value, ir.Value]:
    """Emit 8-byte aligned ``ld.global.v2.s32`` vector load returning 2 ``i32`` values."""
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i32, llvm.GEPNoWrapFlags.none
    )
    st_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = llvm.inline_asm(
        st_ty,
        [g_ptr],
        "ld.global.v2.s32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
    )
    return (
        llvm.extractvalue(i32, res, [0]),
        llvm.extractvalue(i32, res, [1]),
    )


def _ptx_ld_global_v2_f32(g_ir: ir.Value, g_off_i64: ir.Value) -> tuple[ir.Value, ir.Value]:
    """Emit 8-byte aligned ``ld.global.v2.f32`` vector load returning 2 ``f32`` values."""
    f32 = ir.F32Type.get()
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], f32, llvm.GEPNoWrapFlags.none
    )
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [g_ptr],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=True,
    )
    return (
        llvm.extractvalue(f32, res, [0]),
        llvm.extractvalue(f32, res, [1]),
    )


def _ptx_ld_global_v4_u16_as_i32(
    g_ir: ir.Value, g_off_i64: ir.Value, *, cache_hint: str = ""
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """Emit 16-byte aligned ``ld.global[hint].v4.u32`` on ``uint16`` memref (8 u16s as 4 u32s)."""
    i16 = ir.IntegerType.get_signless(16)
    i32 = ir.IntegerType.get_signless(32)
    g_base = mgpu.utils.memref_ptr(g_ir)
    g_ptr = llvm.getelementptr(
        g_base.type, g_base, [g_off_i64], [-2147483648], i16, llvm.GEPNoWrapFlags.none
    )
    st_ty = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    res = llvm.inline_asm(
        st_ty,
        [g_ptr],
        f"ld.global{cache_hint}.v4.u32 {{$0, $1, $2, $3}}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
    )
    return (
        llvm.extractvalue(i32, res, [0]),
        llvm.extractvalue(i32, res, [1]),
        llvm.extractvalue(i32, res, [2]),
        llvm.extractvalue(i32, res, [3]),
    )


def _ptx_cp_async_commit() -> None:
    """Commit all previously issued ``cp.async`` operations into a group."""
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [],
        "cp.async.commit_group;",
        "",
        has_side_effects=True,
    )


def _ptx_cp_async_wait_all() -> None:
    """Wait until all committed ``cp.async`` groups complete."""
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [],
        "cp.async.wait_group 0;",
        "",
        has_side_effects=True,
    )


def _mlir_reduce_bg_and_last(
    *,
    pix_lasts: Sequence[ir.Value],
    pix_tfs: Sequence[ir.Value],
    pix_vrs: Sequence[Sequence[ir.Value]],
    bg_ir: ir.Value,
    g_bg_ir: ir.Value | None,
    s_wbg_ir: ir.Value | None,
    s_wmax_ir: ir.Value,
    img_id: ir.Value,
    tid: ir.Value,
    tid_i32: ir.Value,
    warp_idx: ir.Value,
    is_l0: ir.Value,
    cdim: int,
    has_bg: bool,
    n_isects: int,
    emit_bg_atomic: ir.Value | None = None,
) -> tuple[list[ir.Value], ir.Value | None, ir.Value | None]:
    """Compute per-pixel bg_dot, CTA-reduce g_bg atomics, and return (bg_dots, warp_max, block_max)."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_f32 = arith.constant(f32, 0.0)
    bg_dots = [c0_f32, c0_f32]
    bg_base_i32: ir.Value | None = None
    if has_bg:
        assert g_bg_ir is not None and s_wbg_ir is not None
        bg_base_i32 = img_id if cdim == 1 else arith.muli(img_id, arith.constant(i32, cdim))
        bg_base_idx = arith.index_cast(idx_ty, bg_base_i32)
        for c in range(cdim):
            bg_c = memref_d.load(
                bg_ir,
                [bg_base_idx if c == 0 else arith.addi(bg_base_idx, arith.constant(idx_ty, c))],
            )
            bg_dots[0] = arith.addf(bg_dots[0], arith.mulf(bg_c, pix_vrs[0][c]))
            bg_dots[1] = arith.addf(bg_dots[1], arith.mulf(bg_c, pix_vrs[1][c]))
            wbg = arith.addf(
                arith.mulf(pix_tfs[0], pix_vrs[0][c]),
                arith.mulf(pix_tfs[1], pix_vrs[1][c]),
            )
            for delta in (16, 8, 4, 2, 1):
                wbg = arith.addf(wbg, mgpu.utils.shfl_bfly(wbg, delta))
            if_l0_bg = scf.IfOp(is_l0)
            with ir.InsertionPoint(if_l0_bg.then_block):
                w_off = warp_idx if c == 0 else arith.addi(arith.constant(idx_ty, c * 4), warp_idx)
                memref_d.store(wbg, s_wbg_ir, [w_off])
                scf.yield_([])

    warp_max: ir.Value | None = None
    if n_isects > 0:
        my_max = arith.select(
            arith.cmpi(arith.CmpIPredicate.sgt, pix_lasts[0], pix_lasts[1]),
            pix_lasts[0],
            pix_lasts[1],
        )
        my_max = _ptx_redux_max_s32(my_max)
        if_l0_mx = scf.IfOp(is_l0)
        with ir.InsertionPoint(if_l0_mx.then_block):
            memref_d.store(my_max, s_wmax_ir, [warp_idx])
            scf.yield_([])
        warp_max = my_max

    if has_bg or n_isects > 0:
        gpu_d.barrier()

    if has_bg:
        assert g_bg_ir is not None and s_wbg_ir is not None and bg_base_i32 is not None
        bg_cond = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, cdim))
        if emit_bg_atomic is not None:
            bg_cond = arith.andi(bg_cond, emit_bg_atomic)
        if_bg_ch = scf.IfOp(bg_cond)
        with ir.InsertionPoint(if_bg_ch.then_block):
            ch_base = arith.muli(tid, arith.constant(idx_ty, 4))
            bg_sum = memref_d.load(s_wbg_ir, [ch_base])
            for w in range(1, 4):
                bg_sum = arith.addf(
                    bg_sum,
                    memref_d.load(s_wbg_ir, [arith.addi(ch_base, arith.constant(idx_ty, w))]),
                )
            if_nz_bg = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, bg_sum, c0_f32))
            with ir.InsertionPoint(if_nz_bg.then_block):
                _emit_atomic_add_elem(g_bg_ir, arith.addi(bg_base_i32, tid_i32), bg_sum, True)
                scf.yield_([])
            scf.yield_([])

    block_max_last: ir.Value | None = None
    if n_isects > 0:
        block_max_last = memref_d.load(s_wmax_ir, [arith.constant(idx_ty, 0)])
        for w in range(1, 4):
            wm = memref_d.load(s_wmax_ir, [arith.constant(idx_ty, w)])
            block_max_last = arith.select(
                arith.cmpi(arith.CmpIPredicate.sgt, block_max_last, wm), block_max_last, wm
            )

    return bg_dots, warp_max, block_max_last


def _mlir_splitk_store_planes(
    want_ckpt: ir.Value,
    tile_global: ir.Value,
    rel_next: ir.Value,
    planes: Sequence[ir.Value],
    ckpt_cnt_ir: ir.Value,
    ckpt_meta_ir: ir.Value,
    ckpt_buf_ir: ir.Value,
    s_ckpt_ir: ir.Value,
    tid_i32: ir.Value,
    warp: ir.Value,
    lane: ir.Value,
    split_max_ckpts: int,
    *,
    half_warp_4x4: bool = False,
    double_stride_tag: bool = False,
) -> None:
    """Append a row-major 16x16 checkpoint slice for a 256-thread (8x4-warp) forward CTA."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    c0_i32 = arith.constant(i32, 0)
    c1_i32 = arith.constant(i32, 1)
    n_ch = len(planes)
    if_ck = scf.IfOp(want_ckpt)
    with ir.InsertionPoint(if_ck.then_block):
        is_t0 = arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32)
        if_t0 = scf.IfOp(is_t0)
        with ir.InsertionPoint(if_t0.then_block):
            ci_0 = _ptx_atom_global_add_u32(ckpt_cnt_ir, arith.constant(i64, 0), c1_i32)
            memref_d.store(ci_0, s_ckpt_ir, [arith.constant(idx_ty, 0)])
            scf.yield_([])
        gpu_d.barrier()
        ci = memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 0)])
        in_cap = arith.cmpi(arith.CmpIPredicate.ult, ci, arith.constant(i32, split_max_ckpts))
        if_cap = scf.IfOp(in_cap)
        with ir.InsertionPoint(if_cap.then_block):
            ci64 = arith.extui(i64, ci)
            if_m0 = scf.IfOp(is_t0)
            with ir.InsertionPoint(if_m0.then_block):
                se_meta = (
                    arith.ori(rel_next, arith.constant(i32, -2147483648))
                    if double_stride_tag
                    else rel_next
                )
                _ptx_st_global_v2_i32(
                    tile_global,
                    se_meta,
                    ckpt_meta_ir,
                    arith.shli(ci64, arith.constant(i64, 1)),
                )
                memref_d.store(rel_next, s_ckpt_ir, [arith.constant(idx_ty, 1)])
                scf.yield_([])
            if half_warp_4x4:
                lx_w = arith.ori(
                    arith.shli(arith.shrui(lane, arith.constant(i32, 4)), arith.constant(i32, 2)),
                    arith.andi(lane, arith.constant(i32, 3)),
                )
                ly_w = arith.andi(arith.shrui(lane, arith.constant(i32, 2)), arith.constant(i32, 3))
            else:
                lx_w = arith.andi(lane, arith.constant(i32, 7))
                ly_w = arith.shrui(lane, arith.constant(i32, 3))
            lx_tile = arith.ori(
                arith.shli(arith.andi(warp, c1_i32), arith.constant(i32, 3)),
                lx_w,
            )
            ly_tile = arith.ori(
                arith.shli(arith.shrui(warp, c1_i32), arith.constant(i32, 2)),
                ly_w,
            )
            lpix64 = arith.extui(
                i64, arith.ori(arith.shli(ly_tile, arith.constant(i32, 4)), lx_tile)
            )
            ci_base64 = arith.muli(ci64, arith.constant(i64, n_ch))
            c8_i64 = arith.constant(i64, 8)
            for ch, val in enumerate(planes):
                slot64 = ci_base64 if ch == 0 else arith.addi(ci_base64, arith.constant(i64, ch))
                off64 = arith.addi(arith.shli(slot64, c8_i64), lpix64)
                memref_d.store(val, ckpt_buf_ir, [arith.index_cast(idx_ty, off64)])
            scf.yield_([])
        scf.yield_([])


def _mlir_splitk_dispatch_bwd(
    raw_bid_i32: ir.Value,
    to_ir: ir.Value | None,
    splat_tg: ir.Value,
    ckpt_cnt_ro_ir: ir.Value,
    ckpt_meta_ro_ir: ir.Value,
    tile_lseg_ro_ir: ir.Value,
    split_max_ckpts: int,
    split_stride: int,
    n_isects: int,
    total_tiles: int,
    *,
    allow_double_stride: bool = False,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value, ir.Value]:
    """Dispatch variable-length LPT tile tails ahead of fixed-length interior checkpoint segments.

    When forward checkpoints saturate ``split_max_ckpts``, any un-split heavy tile tail runs
    first in descending LPT order while uniform ``split_stride`` interior chunks backfill behind
    it, minimizing end-of-grid straggler makespan.
    """
    idx_ty = ir.IndexType.get()
    i1 = ir.IntegerType.get_signless(1)
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    c1_i1 = arith.constant(i1, 1)
    c0_i32 = arith.constant(i32, 0)
    cm1_i32 = arith.constant(i32, -1)
    c_ntiles = arith.constant(i32, total_tiles)
    c_max_ck = arith.constant(i32, split_max_ckpts)
    del splat_tg
    is_tail = arith.cmpi(arith.CmpIPredicate.slt, raw_bid_i32, c_ntiles)
    if_tail = scf.IfOp(is_tail, [i1, i32, i32, i32, i32], has_else=True)
    with ir.InsertionPoint(if_tail.then_block):
        tg_f = (
            memref_d.load(to_ir, [arith.index_cast(idx_ty, raw_bid_i32)])
            if to_ir is not None
            else raw_bid_i32
        )
        ss_f = memref_d.load(tile_lseg_ro_ir, [arith.index_cast(idx_ty, tg_f)])
        scf.yield_([c1_i1, tg_f, ss_f, arith.constant(i32, n_isects), cm1_i32])
    with ir.InsertionPoint(if_tail.else_block):
        ck_id = arith.subi(raw_bid_i32, c_ntiles)
        ck_tot = arith.minui(memref_d.load(ckpt_cnt_ro_ir, [arith.constant(idx_ty, 0)]), c_max_ck)
        ck_ok = arith.cmpi(arith.CmpIPredicate.ult, ck_id, ck_tot)
        if allow_double_stride:
            # Schedule trailing checkpoints appended by combine_fwd_split (2x stride) first so
            # heavy 2x segments never land in the tail wave of backward.
            r_head = arith.minui(ck_tot, arith.constant(i32, 512))
            in_head = arith.cmpi(arith.CmpIPredicate.ult, ck_id, r_head)
            eff_ck = arith.select(
                in_head,
                arith.subi(arith.subi(ck_tot, arith.constant(i32, 1)), ck_id),
                arith.subi(ck_id, r_head),
            )
        else:
            eff_ck = ck_id
        if_cok = scf.IfOp(ck_ok, [i32, i32], has_else=True)
        with ir.InsertionPoint(if_cok.then_block):
            ci2_i64 = arith.shli(arith.extui(i64, eff_ck), arith.constant(i64, 1))
            tg_c, se_c = _ptx_ld_global_v2_i32(ckpt_meta_ro_ir, ci2_i64)
            scf.yield_([tg_c, se_c])
        with ir.InsertionPoint(if_cok.else_block):
            scf.yield_([c0_i32, c0_i32])
        tg_ci, se_raw = if_cok.results[0], if_cok.results[1]
        if allow_double_stride:
            is_2x = arith.cmpi(arith.CmpIPredicate.slt, se_raw, c0_i32)
            se_ci = arith.andi(se_raw, arith.constant(i32, 0x7FFFFFFF))
            stride_ci = arith.select(
                is_2x,
                arith.constant(i32, 2 * split_stride),
                arith.constant(i32, split_stride),
            )
            ss_ci = arith.subi(se_ci, stride_ci)
        else:
            se_ci = se_raw
            ss_ci = arith.subi(se_ci, arith.constant(i32, split_stride))
        scf.yield_([ck_ok, tg_ci, ss_ci, se_ci, eff_ck])
    r = list(if_tail.results)
    return r[0], r[1], r[2], r[3], r[4]


def _mlir_splitk_load_planes(
    ckpt_buf_ir: ir.Value,
    ckpt_slot: ir.Value,
    lpix_i32: ir.Value,
    n_ch: int,
    ch_indices: Sequence[int],
) -> list[ir.Value]:
    """Load selected row-major checkpoint channel planes at ``lpix_i32`` in ``ckpt_slot``."""
    idx_ty = ir.IndexType.get()
    i64 = ir.IntegerType.get_signless(64)
    ci_base64 = arith.muli(arith.extui(i64, ckpt_slot), arith.constant(i64, n_ch))
    lpix64 = arith.extui(i64, lpix_i32)
    c8_i64 = arith.constant(i64, 8)
    out: list[ir.Value] = []
    for ch in ch_indices:
        slot64 = ci_base64 if ch == 0 else arith.addi(ci_base64, arith.constant(i64, ch))
        off64 = arith.addi(arith.shli(slot64, c8_i64), lpix64)
        out.append(memref_d.load(ckpt_buf_ir, [arith.index_cast(idx_ty, off64)]))
    return out


def _mlir_butterfly_warp_sums(vals: Sequence[ir.Value], lane_i32: ir.Value) -> tuple[ir.Value, int]:
    """Butterfly-packed warp sum of ``<= 16`` floats; returns ``(lane_val, shift_out)``."""
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    n = len(vals)
    assert 1 <= n <= 16
    p2 = 1 << (n - 1).bit_length()
    steps = p2.bit_length() - 1  # 0..4
    shift_out = 5 - steps
    c0_i32 = arith.constant(i32, 0)
    c1_bit = arith.constant(i32, 1)
    c0_f32 = arith.constant(f32, 0.0)
    level: list[ir.Value] = list(vals) + [c0_f32] * (p2 - n)
    for step in range(5):
        bit = 4 - step
        delta = 1 << bit
        if step < steps:
            half = len(level) // 2
            shifted = lane_i32 if bit == 0 else arith.shrui(lane_i32, arith.constant(i32, bit))
            upper = arith.cmpi(arith.CmpIPredicate.ne, arith.andi(shifted, c1_bit), c0_i32)
            merged: list[ir.Value] = []
            for j in range(half):
                a_v = level[j]
                b_v = level[j + half]
                keep = arith.select(upper, b_v, a_v)
                send = arith.select(upper, a_v, b_v)
                recv = mgpu.utils.shfl_bfly(send, delta)
                merged.append(arith.addf(keep, recv))
            level = merged
        else:
            recv = mgpu.utils.shfl_bfly(level[0], delta)
            level = [arith.addf(level[0], recv)]
    return level[0], shift_out


def _mlir_warp_reduce_store_packed(
    any_p: ir.Value,
    grads: Sequence[ir.Value | Callable[[], ir.Value]],
    s_grad_ir: ir.Value,
    s_whit_ir: ir.Value,
    warp_idx: ir.Value,
    lane_i32: ir.Value,
    k_idx: ir.Value,
    is_l0: ir.Value,
    chunk_sz: int,
    c1_i32: ir.Value,
    grad_stride: int,
    *,
    whit_base: ir.Value | None = None,
    s_grad_u32: ir.Value | None = None,
    s_whit_u32: ir.Value | None = None,
    group_sz: int = 16,
) -> None:
    """Split butterfly-packed warp sum of ``n_fields <= 32`` values with 32-bit SMEM store.

    ``grads`` entries may be ``ir.Value`` or zero-arg callables evaluated lazily inside each
    reduction group so rank-1 / factored gradients never coexist in registers simultaneously.
    """
    i32 = ir.IntegerType.get_signless(32)
    n_fields = len(grads)
    assert 1 <= n_fields <= 32
    assert 1 <= group_sz <= 16

    warp_any = _ptx_vote_any(any_p)
    if_wh = scf.IfOp(warp_any)
    with ir.InsertionPoint(if_wh.then_block):
        c0_i32 = arith.constant(i32, 0)
        sg_base = s_grad_u32 if s_grad_u32 is not None else _smem_base_u32(s_grad_ir)
        sw_base = s_whit_u32 if s_whit_u32 is not None else _smem_base_u32(s_whit_ir)
        warp_i32 = (
            warp_idx
            if isinstance(warp_idx.type, ir.IntegerType)
            else arith.index_cast(i32, warp_idx)
        )
        k_i32 = k_idx if isinstance(k_idx.type, ir.IntegerType) else arith.index_cast(i32, k_idx)
        wk_i32 = arith.addi(arith.muli(warp_i32, arith.constant(i32, chunk_sz)), k_i32)
        row_u32 = _smem_addr_u32(sg_base, arith.muli(wk_i32, arith.constant(i32, grad_stride)), 2)

        for g_off in range(0, n_fields, group_sz):
            sub_raw = grads[g_off : min(g_off + group_sz, n_fields)]
            sub = [v() if callable(v) else v for v in sub_raw]
            sub_n = len(sub)
            final_val, shift_out = _mlir_butterfly_warp_sums(sub, lane_i32)
            f_local = arith.shrui(lane_i32, arith.constant(i32, shift_out))
            low_mask = arith.constant(i32, (1 << shift_out) - 1)
            do_st = arith.andi(
                arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane_i32, low_mask), c0_i32),
                arith.cmpi(arith.CmpIPredicate.slt, f_local, arith.constant(i32, sub_n)),
            )
            if_st = scf.IfOp(do_st)
            with ir.InsertionPoint(if_st.then_block):
                dst_u32 = _smem_addr_u32(row_u32, f_local, 2)
                _ptx_st_shared_f32(final_val, dst_u32, byte_off=g_off * 4)
                scf.yield_([])

        if_wh0 = scf.IfOp(is_l0)
        with ir.InsertionPoint(if_wh0.then_block):
            if whit_base is not None:
                wb_i32 = (
                    whit_base
                    if isinstance(whit_base.type, ir.IntegerType)
                    else arith.index_cast(i32, whit_base)
                )
                wh_i32 = arith.addi(wb_i32, wk_i32)
            else:
                wh_i32 = wk_i32
            _ptx_st_shared_i32(c1_i32, _smem_addr_u32(sw_base, wh_i32, 2))
            scf.yield_([])
        scf.yield_([])


def _mlir_flush_chunk_grads_packed(
    s_idx_ir: ir.Value,
    s_grad_ir: ir.Value,
    s_whit_ir: ir.Value,
    flush_targets: Sequence[tuple[bool, ir.Value, int, int]],
    warp: ir.Value,
    lane_idx: ir.Value,
    chunk_sz: int,
    grad_stride: int,
    *,
    idx_slot_base: ir.Value | None = None,
    whit_base: ir.Value | None = None,
    need_idx2: bool = False,
    idx2_stride: int | None = None,
    trailing_barrier: bool = True,
    s_idx_u32: ir.Value | None = None,
    s_grad_u32: ir.Value | None = None,
    s_whit_u32: ir.Value | None = None,
    det_rows: tuple[ir.Value, ir.Value, Callable[[], ir.Value]] | None = None,
    gid_slot: int | None = None,
    s_aos_u32: ir.Value | None = None,
    aos_stride: int = 0,
    mask_sh_grad_ref: ir.Value | None = None,
) -> None:
    """Barrier, merge warp SMEM gradients from packed ``[4, chunk_sz, grad_stride]``, flush atomics.

    With ``det_rows = (rows, flags, row_fn)`` nothing is added atomically: field ``f`` of the
    lane's Gaussian is stored at ``rows[row * len(flush_targets) + f]``, where ``row = row_fn()``
    (evaluated only for valid slots), and warp 0 sets ``flags[row]``. The deterministic rasterizer
    backward then sums the rows in a fixed order.
    """
    gpu_d.barrier()
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c0_f32 = arith.constant(f32, 0.0)
    n_fields = len(flush_targets)

    si_base = s_idx_u32 if s_idx_u32 is not None else _smem_base_u32(s_idx_ir)
    sg_base = s_grad_u32 if s_grad_u32 is not None else _smem_base_u32(s_grad_ir)
    sw_base = s_whit_u32 if s_whit_u32 is not None else _smem_base_u32(s_whit_ir)

    lane_i32 = (
        lane_idx if isinstance(lane_idx.type, ir.IntegerType) else arith.index_cast(i32, lane_idx)
    )
    if idx_slot_base is None:
        idx_slot = lane_i32
    else:
        ib_i32 = (
            idx_slot_base
            if isinstance(idx_slot_base.type, ir.IntegerType)
            else arith.index_cast(i32, idx_slot_base)
        )
        idx_slot = arith.addi(ib_i32, lane_i32)

    si_addr = _smem_addr_u32(si_base, idx_slot, 2)
    g_flush = _ptx_ld_shared_i32(si_addr)
    if_gfl = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_flush, c0_i32))
    with ir.InsertionPoint(if_gfl.then_block):
        idx2_off = chunk_sz if idx2_stride is None else idx2_stride
        g_idx2 = _ptx_ld_shared_i32(si_addr, byte_off=idx2_off * 4) if need_idx2 else g_flush
        if whit_base is None:
            wh_lane = lane_i32
        else:
            wb_i32 = (
                whit_base
                if isinstance(whit_base.type, ir.IntegerType)
                else arith.index_cast(i32, whit_base)
            )
            wh_lane = arith.addi(wb_i32, lane_i32)
        sw_addr = _smem_addr_u32(sw_base, wh_lane, 2)
        hs = [_ptx_ld_shared_i32(sw_addr, byte_off=w * chunk_sz * 4) for w in range(4)]
        any_h = arith.ori(arith.ori(hs[0], hs[1]), arith.ori(hs[2], hs[3]))
        if_any_h = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, any_h, c0_i32))
        with ir.InsertionPoint(if_any_h.then_block):
            idx_ty = ir.IndexType.get()
            sb_fl: ir.Value | None = None
            if s_aos_u32 is not None and (gid_slot is not None or mask_sh_grad_ref is not None):
                sb_fl = _smem_addr_u32(
                    s_aos_u32, arith.muli(idx_slot, arith.constant(i32, aos_stride))
                )
                if gid_slot is not None and det_rows is None:
                    g_flush = _ptx_ld_shared_i32(sb_fl, gid_slot * 4)
            row_i32 = row_base = None
            if det_rows is not None:
                row_i32 = det_rows[2]()
                row_base = arith.muli(row_i32, arith.constant(i32, n_fields))
            h_bools = [arith.cmpi(arith.CmpIPredicate.ne, h_w, c0_i32) for h_w in hs]
            sg_lane_addr = _smem_addr_u32(
                sg_base, arith.muli(lane_i32, arith.constant(i32, grad_stride)), 2
            )
            w_byte_stride = chunk_sz * grad_stride * 4
            for grp in range(4):
                fields_grp = list(range(grp, n_fields, 4))
                if not fields_grp:
                    continue
                if_grp = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, grp))
                )
                with ir.InsertionPoint(if_grp.then_block):
                    for f_idx in fields_grp:
                        use_idx2, t_ref, stride, offset = flush_targets[f_idx]
                        acc = c0_f32
                        for w in range(4):
                            if_hw = scf.IfOp(h_bools[w], [f32], has_else=True)
                            with ir.InsertionPoint(if_hw.then_block):
                                v_w = _ptx_ld_shared_f32(
                                    sg_lane_addr, byte_off=w * w_byte_stride + f_idx * 4
                                )
                                scf.yield_([arith.addf(acc, v_w)])
                            with ir.InsertionPoint(if_hw.else_block):
                                scf.yield_([acc])
                            acc = if_hw.results[0]
                        if det_rows is not None:
                            assert row_base is not None
                            slot = arith.addi(row_base, arith.constant(i32, f_idx))
                            memref_d.store(acc, det_rows[0], [arith.index_cast(idx_ty, slot)])
                            continue
                        nz = arith.cmpf(arith.CmpFPredicate.ONE, acc, c0_f32)
                        if mask_sh_grad_ref is not None and t_ref is mask_sh_grad_ref:
                            assert sb_fl is not None
                            rgb = _ptx_ld_shared_f32(sb_fl, (6 + offset) * 4)
                            nz = arith.andi(nz, arith.cmpf(arith.CmpFPredicate.OGT, rgb, c0_f32))
                        if_nz = scf.IfOp(nz)
                        with ir.InsertionPoint(if_nz.then_block):
                            g_base = g_idx2 if use_idx2 else g_flush
                            base_i32 = (
                                g_base
                                if stride == 1
                                else arith.muli(g_base, arith.constant(i32, stride))
                            )
                            out_i32 = (
                                base_i32
                                if offset == 0
                                else arith.addi(base_i32, arith.constant(i32, offset))
                            )
                            _emit_atomic_add_elem(t_ref, out_i32, acc, True)
                            scf.yield_([])
                    if det_rows is not None and grp == 0:
                        assert row_i32 is not None
                        memref_d.store(
                            arith.constant(f32, 1.0),
                            det_rows[1],
                            [arith.index_cast(idx_ty, row_i32)],
                        )
                    scf.yield_([])
            scf.yield_([])
        scf.yield_([])
    if trailing_barrier:
        gpu_d.barrier()


__all__ = [
    "mgpu_any_cta",
    "mgpu_arange",
    "mgpu_atomic_add",
    "mgpu_call",
    "mgpu_flush_smem_atomics",
    "mgpu_full",
    "mgpu_load",
    "mgpu_prefetch_chunk_to_smem",
    "mgpu_program_id",
    "mgpu_smem_load_scalar",
    "mgpu_store",
    "mgpu_warp_reduce_store_pack",
    "mgpu_zero_buffers",
    "mgpu_zeros",
]
