# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Pallas Mosaic GPU primitives, OOB-safe GMEM access, SMEM helpers & aliased dispatch."""

from __future__ import annotations

import enum
import functools
import types
from collections import OrderedDict
from collections.abc import (
    Callable,
    Sequence,
)
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import (
    Array,
    pallas as pl,
)
from jax._src import core as _jax_core
from jax._src.interpreters import ad as _jax_ad
from jax.experimental.mosaic import gpu as mgpu
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    memref as memref_d,
    scf,
)

from ._mgpu_mem import (
    _REF_RO as _REF_RO,
    _REF_RW as _REF_RW,
    _REF_WO as _REF_WO,
    _check_i32_offsets as _check_i32_offsets,
    _dedup_refs as _dedup_refs,
    _emit_atomic_add_v2_f32 as _emit_atomic_add_v2_f32,
    _emit_atomic_add_v4_f32 as _emit_atomic_add_v4_f32,
    _extract_splat as _extract_splat,
    _is_signed_dtype as _is_signed_dtype,
    _reg_from_scalar as _reg_from_scalar,
    _scalar_from_reg as _scalar_from_reg,
    _upcast_loaded_val as _upcast_loaded_val,
    mgpu_any_cta as mgpu_any_cta,
    mgpu_atomic_add as mgpu_atomic_add,
    mgpu_flush_smem_atomics as mgpu_flush_smem_atomics,
    mgpu_load as mgpu_load,
    mgpu_prefetch_chunk_to_smem as mgpu_prefetch_chunk_to_smem,
    mgpu_smem_load_scalar as mgpu_smem_load_scalar,
    mgpu_store as mgpu_store,
    mgpu_warp_reduce_store_pack as mgpu_warp_reduce_store_pack,
)
from ._ptx import (
    _MBAR_LABEL_SEQ as _MBAR_LABEL_SEQ,
    _emit_atomic_add_elem as _emit_atomic_add_elem,
    _inline_ptx as _inline_ptx,
    _memref_ptr as _memref_ptr,
    _mlir_sigmoid as _mlir_sigmoid,
    _ptx_abs as _ptx_abs,
    _ptx_atom_global_add_u32 as _ptx_atom_global_add_u32,
    _ptx_bar_red_or as _ptx_bar_red_or,
    _ptx_bar_red_or_cta as _ptx_bar_red_or_cta,
    _ptx_bar_warp_sync as _ptx_bar_warp_sync,
    _ptx_brev as _ptx_brev,
    _ptx_clz as _ptx_clz,
    _ptx_cp_async_4_u32 as _ptx_cp_async_4_u32,
    _ptx_cp_async_16 as _ptx_cp_async_16,
    _ptx_cp_async_16_u32 as _ptx_cp_async_16_u32,
    _ptx_cp_async_commit as _ptx_cp_async_commit,
    _ptx_cp_async_wait_all as _ptx_cp_async_wait_all,
    _ptx_ex2_approx as _ptx_ex2_approx,
    _ptx_ex2_approx_f16 as _ptx_ex2_approx_f16,
    _ptx_fns_b32 as _ptx_fns_b32,
    _ptx_lanemask_lt as _ptx_lanemask_lt,
    _ptx_ld_global_bf16_as_f32 as _ptx_ld_global_bf16_as_f32,
    _ptx_ld_global_cs_f32 as _ptx_ld_global_cs_f32,
    _ptx_ld_global_l2_last_f32 as _ptx_ld_global_l2_last_f32,
    _ptx_ld_global_relaxed_u32 as _ptx_ld_global_relaxed_u32,
    _ptx_ld_global_v2_f32 as _ptx_ld_global_v2_f32,
    _ptx_ld_global_v2_i32 as _ptx_ld_global_v2_i32,
    _ptx_ld_global_v4_f32 as _ptx_ld_global_v4_f32,
    _ptx_ld_global_v4_i32 as _ptx_ld_global_v4_i32,
    _ptx_ld_global_v4_u16_as_i32 as _ptx_ld_global_v4_u16_as_i32,
    _ptx_ld_global_v8_f32 as _ptx_ld_global_v8_f32,
    _ptx_ld_global_v8_i32 as _ptx_ld_global_v8_i32,
    _ptx_ld_shared_f32 as _ptx_ld_shared_f32,
    _ptx_ld_shared_i32 as _ptx_ld_shared_i32,
    _ptx_ld_shared_u16_as_i32 as _ptx_ld_shared_u16_as_i32,
    _ptx_ld_shared_v2_f32 as _ptx_ld_shared_v2_f32,
    _ptx_ld_shared_v4_f32 as _ptx_ld_shared_v4_f32,
    _ptx_lg2_approx as _ptx_lg2_approx,
    _ptx_mbar_wait_parity as _ptx_mbar_wait_parity,
    _ptx_popc as _ptx_popc,
    _ptx_rcp_approx as _ptx_rcp_approx,
    _ptx_rcp_rn as _ptx_rcp_rn,
    _ptx_red_global_add_u32 as _ptx_red_global_add_u32,
    _ptx_red_shared_add_u32_1 as _ptx_red_shared_add_u32_1,
    _ptx_redux_max_s32 as _ptx_redux_max_s32,
    _ptx_rsqrt_approx as _ptx_rsqrt_approx,
    _ptx_shfl_bfly_i32 as _ptx_shfl_bfly_i32,
    _ptx_shfl_idx_i32 as _ptx_shfl_idx_i32,
    _ptx_sqrt_approx as _ptx_sqrt_approx,
    _ptx_st_bulk_shared_zero as _ptx_st_bulk_shared_zero,
    _ptx_st_global_cs_f32 as _ptx_st_global_cs_f32,
    _ptx_st_global_cs_v4_f32 as _ptx_st_global_cs_v4_f32,
    _ptx_st_global_cs_v8_f32 as _ptx_st_global_cs_v8_f32,
    _ptx_st_global_f32_as_bf16 as _ptx_st_global_f32_as_bf16,
    _ptx_st_global_relaxed_u32 as _ptx_st_global_relaxed_u32,
    _ptx_st_global_u16 as _ptx_st_global_u16,
    _ptx_st_global_v2_f32 as _ptx_st_global_v2_f32,
    _ptx_st_global_v2_i32 as _ptx_st_global_v2_i32,
    _ptx_st_global_v4_f32 as _ptx_st_global_v4_f32,
    _ptx_st_global_v4_i32 as _ptx_st_global_v4_i32,
    _ptx_st_global_v8_f32 as _ptx_st_global_v8_f32,
    _ptx_st_global_v8_i32 as _ptx_st_global_v8_i32,
    _ptx_st_shared_f32 as _ptx_st_shared_f32,
    _ptx_st_shared_i32 as _ptx_st_shared_i32,
    _ptx_st_shared_u16_from_i32 as _ptx_st_shared_u16_from_i32,
    _ptx_st_shared_v2_f32 as _ptx_st_shared_v2_f32,
    _ptx_st_shared_v4_f32 as _ptx_st_shared_v4_f32,
    _ptx_tma_1d_load_2buf as _ptx_tma_1d_load_2buf,
    _ptx_vote_any as _ptx_vote_any,
    _ptx_vote_ballot as _ptx_vote_ballot,
    _ptx_vote_ballot_masked as _ptx_vote_ballot_masked,
    _shfl_bfly as _shfl_bfly,
    _smem_addr_u32 as _smem_addr_u32,
    _smem_base_u32 as _smem_base_u32,
    _warp_barrier as _warp_barrier,
)
from ._splitk import (
    _mlir_butterfly_warp_sums as _mlir_butterfly_warp_sums,
    _mlir_flush_chunk_grads_packed as _mlir_flush_chunk_grads_packed,
    _mlir_reduce_bg_and_last as _mlir_reduce_bg_and_last,
    _mlir_splitk_dispatch_bwd as _mlir_splitk_dispatch_bwd,
    _mlir_splitk_load_planes as _mlir_splitk_load_planes,
    _mlir_splitk_store_planes as _mlir_splitk_store_planes,
    _mlir_warp_reduce_store_packed as _mlir_warp_reduce_store_packed,
)
from ._worklist import (
    mgpu_build_tile_order_lpt as mgpu_build_tile_order_lpt,
    mgpu_build_tile_worklist_splitk as mgpu_build_tile_worklist_splitk,
    mgpu_planar_snake_2d as mgpu_planar_snake_2d,
)

_GRID_AXIS_NAMES = ("gx", "gy", "gz")


_NO_REDUCE = plgpu.CompilerParams(reduction_scratch_bytes=0)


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


def mgpu_program_id(axis: int) -> Array:
    """Return block index along grid axis ``axis`` (0, 1, or 2)."""
    return jax.lax.axis_index(_GRID_AXIS_NAMES[axis])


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
    _check_i32_offsets(*sizes_t)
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
