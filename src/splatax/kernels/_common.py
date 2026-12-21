# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared CuTe DSL primitives and mathematical constants used across GPU kernels."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from .._constants import (
    SH_C1 as _C1,
    SH_C2_0 as _C2_0,
    SH_C2_2 as _C2_2,
    SH_C2_2B as _C2_2B,
    SH_C2_4 as _C2_4,
    SH_C3_0 as _C3_0,
    SH_C3_1 as _C3_1,
    SH_C3_2A as _C3_2A,
    SH_C3_2B as _C3_2B,
    SH_C3_3A as _C3_3A,
    SH_C3_3B as _C3_3B,
    SH_C4_0 as _C4_0,
    SH_C4_1 as _C4_1,
    SH_C4_2A as _C4_2A,
    SH_C4_2B as _C4_2B,
    SH_C4_3A as _C4_3A,
    SH_C4_3B as _C4_3B,
    SH_C4_4A as _C4_4A,
    SH_C4_4B as _C4_4B,
)

# Fast exp2-based Gaussian evaluation constants
_NEG_LOG2E = -1.4426950408889634
_NEG_HALF_LOG2E = -0.7213475204444817


@cute.jit
def _warp_sum(value):
    """Warp-wide FP32 reduction returning the sum in lane 0."""
    value += cute.arch.shuffle_sync_down(value, 16)
    value += cute.arch.shuffle_sync_down(value, 8)
    value += cute.arch.shuffle_sync_down(value, 4)
    value += cute.arch.shuffle_sync_down(value, 2)
    value += cute.arch.shuffle_sync_down(value, 1)
    return value


@cute.kernel
def _zero_buf(buf: cute.Tensor, count: int):
    """Zero-initialize a flat float32 GPU tensor."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    if i < count:
        buf[i] = cute.Float32(0.0)


@dsl_user_op
def _cp_async_16(destination, source, *, loc=None, ip=None):
    """cp.async of 16 bytes (4 float32s) from global to shared memory cached at all levels (.ca)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(destination.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int64(source.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _cp_async_16_cg(destination, source, *, loc=None, ip=None):
    """cp.async of 16 bytes (4 float32s) from global to shared memory bypassing L1 (.cg)."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(destination.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int64(source.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16;",
        "r,l",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _fns_b32(mask, base, offset, *, loc=None, ip=None):
    """Find n-th set bit in 32-bit mask starting at base (PTX fns.b32, sm_70+)."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [
                cutlass.Uint32(mask).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(base).ir_value(loc=loc, ip=ip),
                cutlass.Int32(offset).ir_value(loc=loc, ip=ip),
            ],
            "fns.b32 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _syncthreads_or(pred, *, loc=None, ip=None):
    """CTA-wide barrier returning Int32(1) iff any thread passes a nonzero predicate."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Int32(pred).ir_value(loc=loc, ip=ip)],
            "{ .reg .pred p0, p1; setp.ne.s32 p0, $1, 0; bar.red.or.pred p1, 0, p0; selp.s32 $0, 1, 0, p1; }",
            "=r,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_v4_f32(ptr, v0, v1, v2, v3, *, loc=None, ip=None):
    """Store 4 float32s (16 bytes) to global memory using a single 128-bit st.global.v4.f32."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_v4_f32(ptr, *, loc=None, ip=None):
    """Load 4 float32s (16 bytes) via a single 128-bit ld.global.v4.f32."""
    f32_ty = cutlass.Float32.mlir_type
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_v4_f32_cs(ptr, *, loc=None, ip=None):
    """Load 4 float32s (16 bytes) streamingly via ld.global.cs.v4.f32."""
    f32_ty = cutlass.Float32.mlir_type
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "ld.global.cs.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,l",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_global_v2_f32(ptr, *, loc=None, ip=None):
    """Load 2 float32s (8 bytes) via a single 64-bit ld.global.v2.f32."""
    f32_ty = cutlass.Float32.mlir_type
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.f32 {$0, $1}, [$2];",
        "=f,=f,l",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_v2_f32(ptr, v0, v1, *, loc=None, ip=None):
    """Store 2 float32s (8 bytes) to global memory using a single 64-bit st.global.v2.f32."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.f32 [$0], {$1, $2};",
        "l,f,f",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_v2_i32(ptr, *, loc=None, ip=None):
    """Load 2 32-bit integers (8 bytes) via a single 64-bit ld.global.v2.b32."""
    i32_ty = cutlass.Int32.mlir_type
    st_ty = ir.Type.parse("!llvm.struct<(i32, i32)>")
    res = llvm.inline_asm(
        st_ty,
        [cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(i32_ty, res, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32_ty, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_v2_i32(ptr, v0, v1, *, loc=None, ip=None):
    """Store 2 32-bit integers (8 bytes) to global memory using st.global.v2.b32."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _rcp_rn(val, *, loc=None, ip=None):
    """IEEE-754 round-to-nearest-even reciprocal (PTX rcp.rn.f32, sm_20+)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "rcp.rn.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _i32_as_f32(val, *, loc=None, ip=None):
    """Bitcast Int32 to Float32 (PTX mov.b32)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_as_i32(val, *, loc=None, ip=None):
    """Bitcast Float32 to Int32 (PTX mov.b32)."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _sigmoid(x):
    """Numerically stable float32 sigmoid matching ``jax.nn.sigmoid``."""
    res = cute.Float32(0.0)
    if x >= cute.Float32(0.0):
        res = cute.Float32(1.0) / (cute.Float32(1.0) + cute.exp(-x))
    else:
        ex = cute.exp(x)
        res = ex / (cute.Float32(1.0) + ex)
    return res


@dsl_user_op
def _ld_shared_v2_f32(ptr, *, loc=None, ip=None):
    """Load 2 float32s (8 bytes, 8-byte aligned) from shared memory via ld.shared.v2.f32."""
    f32_ty = cutlass.Float32.mlir_type
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [cutlass.Int32(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "ld.shared.v2.f32 {$0, $1}, [$2];",
        "=f,=f,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ex2_approx_f16(val, *, loc=None, ip=None):
    """Compute ``2^val`` via SM75+/PTX7.0+ ``ex2.approx.f16`` (caller clamps val to [-20, 0])."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h0, h1; cvt.rn.f16.f32 h0, $1; ex2.approx.f16 h1, h0; cvt.f32.f16 $0, h1; }",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ex2_approx_f16x2(a, b, *, loc=None, ip=None):
    """Compute ``(2^a, 2^b)`` via SM80+/PTX7.0+ ``ex2.approx.f16x2`` (caller clamps to [-20, 0])."""
    f32_ty = cutlass.Float32.mlir_type
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [
            cutlass.Float32(a).ir_value(loc=loc, ip=ip),
            cutlass.Float32(b).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 h0, h1; .reg .b16 lo, hi; "
        "cvt.rn.f16x2.f32 h0, $3, $2; "
        "ex2.approx.f16x2 h1, h0; "
        "mov.b32 {lo, hi}, h1; "
        "cvt.f32.f16 $0, lo; cvt.f32.f16 $1, hi; }",
        "=f,=f,f,f",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def _ld_shared_v4_f32(ptr, *, loc=None, ip=None):
    """Load 4 float32s (16 bytes, 16-byte aligned) from shared memory via ld.shared.v4.f32.

    Marked as having side effects so the load is never moved across a barrier.
    """
    f32_ty = cutlass.Float32.mlir_type
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [cutlass.Int32(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "ld.shared.v4.f32 {$0, $1, $2, $3}, [$4];",
        "=f,=f,=f,=f,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_shared_v4_f32(ptr, v0, v1, v2, v3, *, loc=None, ip=None):
    """Store 4 float32s (16 bytes, 16-byte aligned) to shared memory via st.shared.v4.f32."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.shared.v4.f32 [$0], {$1, $2, $3, $4};",
        "r,f,f,f,f",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_v4_i32(ptr, *, loc=None, ip=None):
    """Load 4 32-bit integers (16 bytes) via a single 128-bit ld.global.v4.b32."""
    i32_ty = cutlass.Int32.mlir_type
    st_ty = ir.Type.parse("!llvm.struct<(i32, i32, i32, i32)>")
    res = llvm.inline_asm(
        st_ty,
        [cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "ld.global.v4.b32 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,l",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(i32_ty, res, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32_ty, res, [1], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32_ty, res, [2], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(i32_ty, res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def _st_global_v4_i32(ptr, v0, v1, v2, v3, *, loc=None, ip=None):
    """Store 4 32-bit integers (16 bytes) to global memory using st.global.v4.b32."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v4.b32 [$0], {$1, $2, $3, $4};",
        "l,r,r,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _st_global_u64(ptr, lo_u32, hi_u32, *, loc=None, ip=None):
    """Store two uint32 values (8 bytes, e.g. 4x fp16) via a single 64-bit st.global.v2.b32."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(lo_u32).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(hi_u32).ir_value(loc=loc, ip=ip),
        ],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _zero_vec4(buf: cute.Tensor, total_elems: int, i, z: cute.Float32):
    """Zero 4 float32s with st.global.v4.f32, falling back to scalar stores on tail."""
    base = i * 4
    if base + 3 < total_elems:
        _st_global_v4_f32(buf.iterator + base, z, z, z, z)
    elif base < total_elems:
        for k in range(base, total_elems):
            buf[k] = z


@cute.jit
def _fill_vec4_f32(buf: cute.Tensor, total_elems: int, i, val: cute.Float32):
    """Fill 4 float32s with st.global.v4.f32, falling back to scalar stores on tail."""
    base = i * 4
    if base + 3 < total_elems:
        _st_global_v4_f32(buf.iterator + base, val, val, val, val)
    elif base < total_elems:
        for k in range(base, total_elems):
            buf[k] = val


@cute.jit
def _fill_vec4_i32(buf: cute.Tensor, total_elems: int, i, val: cutlass.Int32):
    """Fill 4 int32s with st.global.v4.b32, falling back to scalar stores on tail."""
    base = i * 4
    if base + 3 < total_elems:
        _st_global_v4_i32(buf.iterator + base, val, val, val, val)
    elif base < total_elems:
        for k in range(base, total_elems):
            buf[k] = val


@cute.jit
def _red_add_gpu(ptr, val):
    """Fire-and-forget GPU-scope relaxed float32 atomic reduction to global memory."""
    cute.arch.red(ptr, val, op="add", dtype="f32", sem="relaxed", scope="gpu")


@cute.jit
def _red_add_cta(ptr, val):
    """Fire-and-forget CTA-scope relaxed float32 atomic reduction to shared memory."""
    cute.arch.red(ptr, val, op="add", dtype="f32", sem="relaxed", scope="cta")


@dsl_user_op
def _atomic_add_u32(ptr, val, *, loc=None, ip=None):
    """Global atomic uint32 add returning the previous value (PTX atom.global.add.u32)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [
                cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
                cutlass.Uint32(val).ir_value(loc=loc, ip=ip),
            ],
            "atom.global.add.u32 $0, [$1], $2;",
            "=r,l,r",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lanemask_lt(*, loc=None, ip=None):
    """Return bitmask of lanes strictly less than the current lane (%lanemask_lt)."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [],
            "mov.u32 $0, %lanemask_lt;",
            "=r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _sum_4w_field(
    s_wgrad: cute.Tensor,
    w0,
    w1,
    w2,
    w3,
    f_idx: cutlass.Constexpr,
    h0,
    h1,
    h2,
    h3,
):
    """Combine 4 per-warp SMEM gradient slots for one field."""
    return (
        (s_wgrad[w0 + f_idx] if h0 != 0 else cute.Float32(0.0))
        + (s_wgrad[w1 + f_idx] if h1 != 0 else cute.Float32(0.0))
        + (s_wgrad[w2 + f_idx] if h2 != 0 else cute.Float32(0.0))
        + (s_wgrad[w3 + f_idx] if h3 != 0 else cute.Float32(0.0))
    )


@cute.jit
def _flush_4w_field(
    ptr_out,
    s_wgrad: cute.Tensor,
    w0,
    w1,
    w2,
    w3,
    f_idx: cutlass.Constexpr,
    h0,
    h1,
    h2,
    h3,
):
    """Combine 4 per-warp SMEM gradient slots for one field and emit red.gpu if nonzero."""
    v = _sum_4w_field(s_wgrad, w0, w1, w2, w3, f_idx, h0, h1, h2, h3)
    if v != 0.0:
        _red_add_gpu(ptr_out, v)


_CUTLASS_JAX_RULES_INSTALLED = False


def install_cutlass_jax_rules() -> bool:
    """Register JAX 0.12 ``shard_map`` VMA propagation on ``cutlass_call_inner_p``.

    NVIDIA CUTLASS DSL 4.9 adds native ``vmap_method`` batching and effectful
    ``has_side_effect`` support on ``cutlass_call_inner_p``, but its abstract
    eval still drops JAX 0.12 varying manual axis types (breaking ``custom_vjp``
    inside ``jax.shard_map(check_vma=True)``).

    This idempotent hook installs a VMA-preserving ``def_effectful_abstract_eval``
    that preserves CUTLASS 4.9's ``_CUTLASS_CALL_EFFECT`` while propagating the
    union of input varying manual axes. On CUTLASS DSL < 4.9 (where ``cutlass_call``
    lacks ``vmap_method``), it also falls back to installing a sequential
    ``jax.lax.scan`` batching rule.
    """
    global _CUTLASS_JAX_RULES_INSTALLED
    if _CUTLASS_JAX_RULES_INSTALLED:
        return True
    try:
        import inspect

        import jax
        from cutlass.jax import primitive as cprim
        from jax._src import core as jax_core
        from jax._src.interpreters import batching
    except Exception:
        return False

    prim = getattr(cprim, "cutlass_call_inner_p", None)
    if prim is None:
        return False

    side_effect_token = getattr(cprim, "_CUTLASS_CALL_EFFECT", None)

    def _vma_abstract_eval(*avals_in, output_shape_dtype_flat, spec=None, **__):
        varying = frozenset().union(*(a.mat.varying for a in avals_in if hasattr(a, "mat")))
        if varying:
            sharding = next(
                (
                    a.sharding
                    for a in avals_in
                    if hasattr(a, "sharding") and not a.sharding.mesh.empty
                ),
                jax_core.get_cur_mesh_sharding(),
            )
            mat = jax_core.ManualAxisType(varying=varying)
            outputs = [
                jax_core.ShapedArray(x.shape, x.dtype, sharding=sharding, manual_axis_type=mat)
                for x in output_shape_dtype_flat
            ]
        else:
            outputs = [jax_core.ShapedArray(x.shape, x.dtype) for x in output_shape_dtype_flat]
        effs = (
            {side_effect_token}
            if side_effect_token is not None and getattr(spec, "has_side_effect", False)
            else set()
        )
        return outputs, effs

    prim.def_effectful_abstract_eval(_vma_abstract_eval)

    # CUTLASS DSL >= 4.9 provides native vmap_method support on cutlass_call;
    # only install the legacy batcher monkey-patch on older versions.
    cutlass_call_fn = getattr(cprim, "cutlass_call", None)
    has_native_vmap = (
        cutlass_call_fn is not None
        and "vmap_method" in inspect.signature(cutlass_call_fn).parameters
    )
    if not has_native_vmap:

        def _cutlass_vmap_rule(vector_arg_values, batch_axes, **params):
            axis_size = next(
                arg.shape[bdim]
                for arg, bdim in zip(vector_arg_values, batch_axes, strict=True)
                if bdim is not None
            )
            moved_args = [
                arg if bdim is None else batching.moveaxis(arg, bdim, 0)
                for arg, bdim in zip(vector_arg_values, batch_axes, strict=True)
            ]
            mapped_flags = [bdim is not None for bdim in batch_axes]
            mapped_only = [a for a, m in zip(moved_args, mapped_flags, strict=True) if m]

            def _scan_body(_, xs):
                it = iter(xs)
                sl_args = [
                    next(it) if m else a for a, m in zip(moved_args, mapped_flags, strict=True)
                ]
                outs = prim.bind(*sl_args, **params)
                return None, outs

            _, stacked_outs = jax.lax.scan(_scan_body, None, mapped_only, length=axis_size)
            return stacked_outs, [0] * len(stacked_outs)

        batching.primitive_batchers[prim] = _cutlass_vmap_rule

    _CUTLASS_JAX_RULES_INSTALLED = True
    return True


install_cutlass_jax_rules()


__all__ = [
    "_C1",
    "_C2_0",
    "_C2_2",
    "_C2_2B",
    "_C2_4",
    "_C3_0",
    "_C3_1",
    "_C3_2A",
    "_C3_2B",
    "_C3_3A",
    "_C3_3B",
    "_C4_0",
    "_C4_1",
    "_C4_2A",
    "_C4_2B",
    "_C4_3A",
    "_C4_3B",
    "_C4_4A",
    "_C4_4B",
    "_NEG_HALF_LOG2E",
    "_NEG_LOG2E",
    "_atomic_add_u32",
    "_cp_async_16",
    "_cp_async_16_cg",
    "_ex2_approx_f16",
    "_ex2_approx_f16x2",
    "_f32_as_i32",
    "_fill_vec4_f32",
    "_fill_vec4_i32",
    "_flush_4w_field",
    "_fns_b32",
    "_i32_as_f32",
    "_lanemask_lt",
    "_ld_global_v2_f32",
    "_ld_global_v2_i32",
    "_ld_global_v4_f32",
    "_ld_global_v4_f32_cs",
    "_ld_global_v4_i32",
    "_ld_shared_v2_f32",
    "_ld_shared_v4_f32",
    "_rcp_rn",
    "_red_add_cta",
    "_red_add_gpu",
    "_sigmoid",
    "_st_global_u64",
    "_st_global_v2_f32",
    "_st_global_v2_i32",
    "_st_global_v4_f32",
    "_st_global_v4_i32",
    "_st_shared_v4_f32",
    "_sum_4w_field",
    "_syncthreads_or",
    "_warp_sum",
    "_zero_buf",
    "_zero_vec4",
    "install_cutlass_jax_rules",
]
