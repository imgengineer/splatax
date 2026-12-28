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
    memref as memref_d,
)

from ..numerics import RATIO_CODE, V_CODE, CodeFormat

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


def _ptx_copy_i32(val: ir.Value) -> ir.Value:
    """Copy an i32 in a way that the compiler does not see through.

    It moves what depends only on ``val`` up to where ``val`` is known, out of loops and next to
    loads. What depends on the copy stays behind it, and occupies no register before.
    """
    return llvm.inline_asm(val.type, [val], "mov.b32 $0, $1;", "=r,r", has_side_effects=True)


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


def _ptx_bfind(val: ir.Value) -> ir.Value:
    """Place of the highest bit that is set, -1 if there is none."""
    return mgpu.utils.inline_ptx(
        "bfind.u32 $0, $1;", val, result_types=ir.IntegerType.get_signless(32)
    )


def _ptx_bit(place: ir.Value) -> ir.Value:
    """Number with only the bit at ``place``, 0 for the place -1."""
    return mgpu.utils.inline_ptx(
        "bmsk.clamp.b32 $0, $1, 1;", place, result_types=ir.IntegerType.get_signless(32)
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


def _global_address(ref: ir.Value, index: ir.Value, element: ir.Type) -> ir.Value:
    """Address of element ``index`` (index or int64) of ``ref``."""
    base = mgpu.utils.memref_ptr(ref)
    if isinstance(index.type, ir.IndexType):
        index = arith.index_cast(ir.IntegerType.get_signless(64), index)
    return llvm.getelementptr(
        base.type, base, [index], [-2147483648], element, llvm.GEPNoWrapFlags.none
    )


def _load_as_f32(ref: ir.Value, index: ir.Value) -> ir.Value:
    """Load a float32, bfloat16 or float16 from global memory as float32."""
    kind = ir.MemRefType(ref.type).element_type
    if kind not in (ir.BF16Type.get(), ir.F16Type.get()):
        return memref_d.load(ref, [index])
    i16, f32 = ir.IntegerType.get_signless(16), ir.F32Type.get()
    # The upper half of a float32 is the same number as bfloat16.
    asm = "{ .reg .b32 b; ld.global.u16 b, [$1]; shl.b32 $0, b, 16; }"
    if kind == ir.F16Type.get():
        asm = "{ .reg .b16 h; ld.global.b16 h, [$1]; cvt.f32.f16 $0, h; }"
    return llvm.inline_asm(
        f32, [_global_address(ref, index, i16)], asm, "=f,l", has_side_effects=True
    )


def _random_bits(index: ir.Value, seed: ir.Value) -> ir.Value:
    """The int32 of ``numerics._random_bits`` for element ``index`` (int32)."""
    i32 = ir.IntegerType.get_signless(32)

    def shifted(h: ir.Value, bits: int) -> ir.Value:
        return arith.xori(h, arith.shrui(h, arith.constant(i32, bits)))

    h = shifted(arith.xori(index, arith.muli(seed, arith.constant(i32, -0x61C88647))), 16)
    h = shifted(arith.muli(h, arith.constant(i32, -0x7A143595)), 13)
    return shifted(arith.muli(h, arith.constant(i32, -0x3D4D51CB)), 16)


def _bf16_in_upper_half(x: ir.Value, random: ir.Value | None) -> ir.Value:
    """The int32 whose upper half is ``x`` as bfloat16, as ``numerics._f32_to_bf16_sr`` rounds it.

    Without random bits, it is the nearest one, or that with an even last bit in between.
    """
    i32 = ir.IntegerType.get_signless(32)

    def c(v: int) -> ir.Value:
        return arith.constant(i32, v)

    bits = arith.bitcast(i32, x)
    if random is None:
        is_odd = arith.andi(arith.shrui(bits, c(16)), c(1))
        added = arith.addi(is_odd, c(0x7FFF))
    else:
        added = arith.andi(random, c(0xFFFF))
    # The largest numbers would become infinite, and the NaN of a GPU, 0x7fffffff, a zero.
    magnitude = arith.andi(bits, c(0x7FFFFFFF))
    is_safe = arith.cmpi(arith.CmpIPredicate.ult, magnitude, c(0x7F7F0000))
    return arith.select(is_safe, arith.addi(bits, added), bits)


def _as_f16(x: ir.Value, random: ir.Value | None) -> ir.Value:
    """``x``, or with random bits one of its two neighbors among the float16, as float32."""
    if random is None:
        return x
    i32 = ir.IntegerType.get_signless(32)
    bits = arith.bitcast(i32, x)
    magnitude = arith.andi(bits, arith.constant(i32, 0x7FFFFFFF))
    is_safe = arith.cmpi(arith.CmpIPredicate.ult, magnitude, arith.constant(i32, 0x477FE000))
    bits = arith.addi(bits, arith.shrui(random, arith.constant(i32, 19)))
    cut = arith.bitcast(x.type, arith.andi(bits, arith.constant(i32, -0x2000)))
    return arith.select(is_safe, cut, x)


def _store_f32(x: ir.Value, ref: ir.Value, index: ir.Value, seed: ir.Value | None = None) -> None:
    """Store float32 to global memory in the type of ``ref``: float32, bfloat16 or float16.

    With ``seed``, a shorter type is rounded at random as in ``numerics._f32_to_bf16_sr`` and
    ``_f32_to_f16_sr``, and to the nearest value otherwise.
    """
    kind = ir.MemRefType(ref.type).element_type
    if kind not in (ir.BF16Type.get(), ir.F16Type.get()):
        memref_d.store(x, ref, [index])
        return
    i16, i32 = (ir.IntegerType.get_signless(bits) for bits in (16, 32))
    random = None if seed is None else _random_bits(arith.index_cast(i32, index), seed)
    address = _global_address(ref, index, i16)
    if kind == ir.BF16Type.get():
        value = _bf16_in_upper_half(x, random)
        asm, kinds = "{ .reg .b32 h; shr.u32 h, $1, 16; st.global.u16 [$0], h; }", "l,r"
    else:
        value = _as_f16(x, random)
        asm, kinds = "{ .reg .b16 h; cvt.rn.f16.f32 h, $1; st.global.b16 [$0], h; }", "l,f"
    void = ir.Type.parse("!llvm.void")
    llvm.inline_asm(void, [address, value], asm, kinds, has_side_effects=True)


def _encoded(x: ir.Value, random: ir.Value, code: CodeFormat) -> ir.Value:
    """See ``numerics._encoded``."""
    i32 = ir.IntegerType.get_signless(32)

    def c(v: int) -> ir.Value:
        return arith.constant(i32, v)

    bits = arith.bitcast(i32, arith.addf(x, arith.constant(x.type, code.low)))
    bits = arith.addi(bits, arith.andi(random, c((1 << code.shift) - 1)))
    steps = arith.subi(arith.shrui(bits, c(code.shift)), c(code.first))
    return arith.minsi(steps, c(code.largest))


def _decoded(steps: ir.Value, code: CodeFormat) -> ir.Value:
    """See ``numerics._decoded``."""
    f32 = ir.F32Type.get()
    bits = arith.addi(steps, arith.constant(steps.type, code.first))
    bits = arith.shli(bits, arith.constant(steps.type, code.shift))
    return arith.subf(arith.bitcast(f32, bits), arith.constant(f32, code.low))


def _unpacked_moments(packed: ir.Value) -> tuple[ir.Value, ir.Value]:
    """Both moments for a code (int32) of ``numerics.pack_moments``."""
    i32 = packed.type

    def c(v: int) -> ir.Value:
        return arith.constant(i32, v)

    v = _decoded(arith.shrui(packed, c(6)), V_CODE)
    ratio = _decoded(arith.andi(packed, c(31)), RATIO_CODE)
    magnitude = arith.bitcast(i32, arith.mulf(ratio, _ptx_sqrt_approx(v)))
    sign = arith.shli(arith.andi(packed, c(32)), c(26))
    return arith.bitcast(v.type, arith.ori(magnitude, sign)), v


def _packed_moments(m: ir.Value, v: ir.Value, random: ir.Value) -> ir.Value:
    """The code (int32) of ``numerics.pack_moments``."""
    i32 = random.type

    def c(v: int) -> ir.Value:
        return arith.constant(i32, v)

    v_steps = _encoded(v, random, V_CODE)
    ratio = arith.mulf(_ptx_abs(m), _ptx_rsqrt_approx(_decoded(v_steps, V_CODE)))
    is_zero = arith.cmpi(arith.CmpIPredicate.eq, v_steps, c(0))
    ratio = arith.select(is_zero, arith.constant(m.type, 0.0), ratio)
    ratio_steps = _encoded(ratio, arith.shrui(random, c(6)), RATIO_CODE)
    sign = arith.andi(arith.shrui(arith.bitcast(i32, m), c(26)), c(32))
    return arith.ori(arith.shli(v_steps, c(6)), arith.ori(sign, ratio_steps))


def _from_bits(bits: ir.Value, kind: ir.Type) -> ir.Value:
    """The float32 for the bits (int32) of a float32 or float16."""
    f32 = ir.F32Type.get()
    if kind == f32:
        return arith.bitcast(f32, bits)
    half = arith.trunci(ir.IntegerType.get_signless(16), bits)
    return arith.extf(f32, arith.bitcast(kind, half))


def _to_bits(x: ir.Value, kind: ir.Type, random: ir.Value) -> ir.Value:
    """The bits (int32) of float32 ``x`` as float32, or as float16 like :func:`_store_f32`."""
    i16, i32 = (ir.IntegerType.get_signless(bits) for bits in (16, 32))
    if kind == x.type:
        return arith.bitcast(i32, x)
    return arith.extui(i32, arith.bitcast(i16, arith.truncf(kind, _as_f16(x, random))))


def _load_four_bits(ref: ir.Value, index: ir.Value) -> list[ir.Value]:
    """Bits of the four values from ``index``, a multiple of 4, on, as int32.

    Two values share an int32 if they have 16 bits. :func:`_bits_of` separates them, which can wait
    until they are needed.
    """
    i32, width = ir.IntegerType.get_signless(32), ir.MemRefType(ref.type).element_type.width
    count = width // 8
    names = ", ".join(f"${i}" for i in range(count))
    words = llvm.inline_asm(
        ir.Type.parse(f"!llvm.struct<({', '.join(['i32'] * count)})>"),
        [_global_address(ref, index, ir.IntegerType.get_signless(width))],
        f"ld.global.v{count}.b32 {{{names}}}, [${count}];",
        "=r," * count + "l",
        has_side_effects=True,
    )
    return [llvm.extractvalue(i32, words, [i]) for i in range(count)]


def _bits_of(words: list[ir.Value], j: int) -> ir.Value:
    """Bits of value ``j`` of :func:`_load_four_bits`."""
    if len(words) == 4:
        return words[j]
    word, i32 = words[j // 2], words[0].type
    if j % 2:
        return arith.shrui(word, arith.constant(i32, 16))
    return arith.andi(word, arith.constant(i32, 0xFFFF))


def _store_four_bits(bits: list[ir.Value], ref: ir.Value, index: ir.Value) -> None:
    """Store four values from ``index``, a multiple of 4, on, from their bits (int32)."""
    width = ir.MemRefType(ref.type).element_type.width
    if width == 16:
        upper = arith.constant(bits[0].type, 16)
        bits = [arith.ori(bits[j], arith.shli(bits[j + 1], upper)) for j in (0, 2)]
    names = ", ".join(f"${i + 1}" for i in range(len(bits)))
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [_global_address(ref, index, ir.IntegerType.get_signless(width)), *bits],
        f"st.global.v{len(bits)}.b32 [$0], {{{names}}};",
        "l" + ",r" * len(bits),
        has_side_effects=True,
    )


def _load_v4_as_f32(ref: ir.Value, index: ir.Value) -> tuple[ir.Value, ...]:
    """Four float32 or bfloat16 values from ``index`` (int64, a multiple of 4) on, as float32."""
    if ir.MemRefType(ref.type).element_type != ir.BF16Type.get():
        return _ptx_ld_global_v4_f32(ref, index)
    i16, i32 = (ir.IntegerType.get_signless(bits) for bits in (16, 32))
    words = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [_global_address(ref, index, i16)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
    )
    values = []
    for k in range(2):
        word = llvm.extractvalue(i32, words, [k])
        lower = arith.shli(word, arith.constant(i32, 16))
        upper = arith.andi(word, arith.constant(i32, -0x10000))
        values += [arith.bitcast(ir.F32Type.get(), x) for x in (lower, upper)]
    return tuple(values)


def _store_v4_f32(
    values: tuple[ir.Value, ...], ref: ir.Value, index: ir.Value, seed: ir.Value | None = None
) -> None:
    """Store four values as float32 or bfloat16, like four calls of :func:`_store_f32`."""
    if ir.MemRefType(ref.type).element_type != ir.BF16Type.get():
        _ptx_st_global_v4_f32(*values, ref, index)
        return
    i16, i32 = (ir.IntegerType.get_signless(bits) for bits in (16, 32))
    first, bits = arith.trunci(i32, index), []
    for k, x in enumerate(values):
        at = arith.addi(first, arith.constant(i32, k))
        bits.append(_bf16_in_upper_half(x, None if seed is None else _random_bits(at, seed)))
    words = [
        arith.ori(
            arith.andi(bits[k + 1], arith.constant(i32, -0x10000)),
            arith.shrui(bits[k], arith.constant(i32, 16)),
        )
        for k in (0, 2)
    ]
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [_global_address(ref, index, i16), *words],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
    )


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
