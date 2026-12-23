# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""OOB-safe GMEM/SMEM load, store, atomic-add, prefetch, and warp-reduce helpers."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.experimental.mosaic import gpu as mgpu
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    llvm,
    memref as memref_d,
    scf,
    vector as vec_d,
)

from ._ptx import (
    _emit_atomic_add_elem as _emit_atomic_add_elem,
    _ptx_bar_red_or as _ptx_bar_red_or,
)

_REF_RO = plgpu.RefType(write=False)


_REF_WO = plgpu.RefType(read=False)


_REF_RW = plgpu.RefType()


def _check_i32_offsets(*sizes: int) -> None:
    """Reject arrays with elements that a kernel's 32-bit offsets cannot reach (they would wrap)."""
    if max(sizes) > 2**31 - 1:
        raise ValueError(
            f"This Pallas kernel uses 32-bit element offsets, at most {2**31 - 1:,}, but an array "
            f"has {max(sizes):,} elements. Use fewer Gaussians, channels, or cameras per call."
        )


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


def mgpu_load(
    ref: Any,
    idx: Array,
    mask: Array | None = None,
    other: Any = 0.0,
    *,
    upcast_i8_to_i32: bool = False,
) -> Array:
    """OOB-safe GMEM load supporting scalar or 1D ``WG_STRIDED`` vector indices."""
    _check_i32_offsets(math.prod(ref.shape))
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
    _check_i32_offsets(math.prod(ref.shape))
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
    _check_i32_offsets(math.prod(ref.shape))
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
