# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Low-level PTX, SMEM addressing, warp-vote, and atomic-add MLIR emitters."""

from __future__ import annotations

from collections.abc import Sequence

from jax.experimental.mosaic import gpu as mgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    llvm,
    math as math_d,
)

_inline_ptx = mgpu.utils.inline_ptx


_memref_ptr = mgpu.utils.memref_ptr


_shfl_bfly = mgpu.utils.shfl_bfly


_warp_barrier = mgpu.utils.warp_barrier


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
