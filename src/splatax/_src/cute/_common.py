# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared CuTe DSL primitives and mathematical constants used across GPU kernels."""

from __future__ import annotations

import functools
import math

import cutlass
import cutlass.cute as cute
from cutlass._mlir import ir
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

from ..numerics import RATIO_CODE, V_CODE


@functools.cache
def _gpu_sm_major() -> int:
    """Return the active GPU compute-capability major version, or 0 if unavailable."""
    try:
        import jax

        cc = getattr(jax.devices("gpu")[0], "compute_capability", None)
        return int(str(cc).split(".")[0]) if cc else 0
    except Exception:
        return 0


def _is_hopper_or_newer() -> bool:
    """Return True when targeting NVIDIA Hopper or newer (``sm_90+``)."""
    return _gpu_sm_major() >= 9


def _is_blackwell() -> bool:
    """Return True when targeting NVIDIA Blackwell (``sm_100+``)."""
    return _gpu_sm_major() >= 10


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
def _sqrt_approx(val, *, loc=None, ip=None):
    """Square root from one instruction, unlike ``cute.sqrt``, which rounds exactly."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "sqrt.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rsqrt_approx(val, *, loc=None, ip=None):
    """Reciprocal square root from one instruction (PTX rsqrt.approx.f32)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rsqrt_approx_ftz(val, *, loc=None, ip=None):
    """Single-instruction ``1/sqrt(val)`` flushing subnormals (PTX rsqrt.approx.ftz.f32)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "rsqrt.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _rcp_approx_ftz(val, *, loc=None, ip=None):
    """Single-instruction ``1/val`` flushing subnormals (PTX rcp.approx.ftz.f32)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _ld_global_v8_f32(ptr, *, loc=None, ip=None):
    """Blackwell ``sm_100+`` 256-bit aligned ``ld.global.v8.b32`` returning 8 float32s."""
    f32_ty = cutlass.Float32.mlir_type
    st_ty = ir.Type.parse("!llvm.struct<(f32, f32, f32, f32, f32, f32, f32, f32)>")
    res = llvm.inline_asm(
        st_ty,
        [cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "ld.global.v8.b32 {$0, $1, $2, $3, $4, $5, $6, $7}, [$8];",
        "=f,=f,=f,=f,=f,=f,=f,=f,l",
        has_side_effects=False,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(f32_ty, res, [k], loc=loc, ip=ip)) for k in range(8)
    )


@dsl_user_op
def _red_add_gpu_v4(ptr, v0, v1, v2, v3, *, loc=None, ip=None):
    """Hopper/Blackwell ``sm_90+`` 128-bit ``red.relaxed.gpu.global.add.v4.f32``."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Float32(v3).ir_value(loc=loc, ip=ip),
        ],
        "red.relaxed.gpu.global.add.v4.f32 [$0], {$1, $2, $3, $4};",
        "l,f,f,f,f",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ex2_approx_ftz(val, *, loc=None, ip=None):
    """Single-instruction ``2^val`` flushing subnormals to zero (PTX ex2.approx.ftz.f32)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _lg2_approx_ftz(val, *, loc=None, ip=None):
    """Single-instruction ``log2(val)`` flushing subnormals to zero (PTX lg2.approx.ftz.f32)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "lg2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmin_nan(a, b, *, loc=None, ip=None):
    """IEEE-754-2019 minimum propagating NaN (PTX min.NaN.f32, sm_80+)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "min.NaN.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _fmax_nan(a, b, *, loc=None, ip=None):
    """IEEE-754-2019 maximum propagating NaN (PTX max.NaN.f32, sm_80+)."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [
                cutlass.Float32(a).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b).ir_value(loc=loc, ip=ip),
            ],
            "max.NaN.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _bfind_u32(val, *, loc=None, ip=None):
    """0-based index of the most significant set bit of a uint32, or -1 if 0 (PTX bfind.u32)."""
    return cutlass.Int32(
        llvm.inline_asm(
            cutlass.Int32.mlir_type,
            [cutlass.Uint32(val).ir_value(loc=loc, ip=ip)],
            "bfind.u32 $0, $1;",
            "=r,r",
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


@dsl_user_op
def _ld_global_bf16(ptr, *, loc=None, ip=None):
    """Load a bfloat16 from global memory as the same float32."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 bits; ld.global.u16 bits, [$1]; shl.b32 $0, bits, 16; }",
            "=f,l",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_high_u16(ptr, bits, *, loc=None, ip=None):
    """Store the upper half of 32 bits, which are the bfloat16 of a truncated float32."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Uint32(bits).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b32 high; shr.u32 high, $1, 16; st.global.u16 [$0], high; }",
        "l,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_f16(ptr, *, loc=None, ip=None):
    """Load a float16 from global memory as the same float32."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; ld.global.b16 h, [$1]; cvt.f32.f16 $0, h; }",
            "=f,l",
            has_side_effects=True,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _st_global_f16(ptr, val, *, loc=None, ip=None):
    """Store a float32 as the nearest float16."""
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip),
            cutlass.Float32(val).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .b16 h; cvt.rn.f16.f32 h, $1; st.global.b16 [$0], h; }",
        "l,f",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def _ld_global_v2_u32(ptr, *, loc=None, ip=None):
    """Load two uint32 (8 bytes, 8-byte aligned) from global memory."""
    u32 = cutlass.Uint32.mlir_type
    pair = llvm.inline_asm(
        ir.Type.parse("!llvm.struct<(i32, i32)>"),
        [cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip)],
        "ld.global.v2.b32 {$0, $1}, [$2];",
        "=r,=r,l",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Uint32(llvm.extractvalue(u32, pair, [k], loc=loc, ip=ip)) for k in range(2)
    )


@dsl_user_op
def _st_global_v2_u32(ptr, a, b, *, loc=None, ip=None):
    """Store two uint32 (8 bytes, 8-byte aligned) to global memory."""
    values = [cutlass.Uint32(x).ir_value(loc=loc, ip=ip) for x in (a, b)]
    llvm.inline_asm(
        None,
        [cutlass.Int64(ptr.toint(loc=loc, ip=ip)).ir_value(loc=loc, ip=ip), *values],
        "st.global.v2.b32 [$0], {$1, $2};",
        "l,r,r",
        has_side_effects=True,
        loc=loc,
        ip=ip,
    )


@cute.jit
def _random_bits(index: cutlass.Int32, seed: cutlass.Int32) -> cutlass.Uint32:
    """The uint32 of ``numerics._random_bits`` for element ``index``."""
    h = cutlass.Uint32(index) ^ (cutlass.Uint32(seed) * cutlass.Uint32(0x9E3779B9))
    h = h ^ (h >> cutlass.Uint32(16))
    h = h * cutlass.Uint32(0x85EBCA6B)
    h = h ^ (h >> cutlass.Uint32(13))
    h = h * cutlass.Uint32(0xC2B2AE35)
    return h ^ (h >> cutlass.Uint32(16))


@cute.jit
def _bf16_in_upper_half(
    val: cute.Float32, index: cutlass.Int32, seed: cutlass.Int32, is_random: cutlass.Constexpr
) -> cutlass.Uint32:
    """The uint32 whose upper half is a float32 as bfloat16, see :func:`_store_f32`."""
    bits = cutlass.Uint32(_f32_as_i32(val))
    # The largest numbers would become infinite, and the NaN of a GPU, 0x7fffffff, a zero.
    if (bits & cutlass.Uint32(0x7FFFFFFF)) < cutlass.Uint32(0x7F7F0000):
        if cutlass.const_expr(is_random):
            bits = bits + (_random_bits(index, seed) & cutlass.Uint32(0xFFFF))
        else:
            is_odd = (bits >> cutlass.Uint32(16)) & cutlass.Uint32(1)
            bits = bits + cutlass.Uint32(0x7FFF) + is_odd
    return bits


@cute.jit
def _random_f16(val: cute.Float32, index: cutlass.Int32, seed: cutlass.Int32) -> cute.Float32:
    """One of the two neighbors of ``val`` among the float16, see ``numerics._f32_to_f16_sr``."""
    bits = cutlass.Uint32(_f32_as_i32(val))
    is_safe = (bits & cutlass.Uint32(0x7FFFFFFF)) < cutlass.Uint32(0x477FE000)
    bits = bits + (_random_bits(index, seed) >> cutlass.Uint32(19))
    cut = _i32_as_f32(cutlass.Int32(bits & cutlass.Uint32(0xFFFFE000)))
    return cutlass.select_(is_safe, cut, val)


@cute.jit
def _load_as_f32(x: cute.Tensor, i) -> cute.Float32:
    """Element ``i`` of a float32, bfloat16 or float16 tensor in global memory as float32."""
    if cutlass.const_expr(x.element_type == cutlass.BFloat16):
        return _ld_global_bf16(x.iterator + i)
    elif cutlass.const_expr(x.element_type == cutlass.Float16):
        return _ld_global_f16(x.iterator + i)
    else:
        return x[i]


@cute.jit
def _store_f32(
    x: cute.Tensor,
    i,
    val: cute.Float32,
    seed: cutlass.Int32,
    is_random: cutlass.Constexpr,
):
    """Store float32 to global memory in the type of ``x``: float32, bfloat16 or float16.

    A shorter type is rounded to the nearest value, or at random as in ``numerics._f32_to_bf16_sr``
    and ``_f32_to_f16_sr``.
    """
    if cutlass.const_expr(x.element_type == cutlass.BFloat16):
        _st_global_high_u16(x.iterator + i, _bf16_in_upper_half(val, i, seed, is_random))
    elif cutlass.const_expr(x.element_type == cutlass.Float16):
        if cutlass.const_expr(is_random):
            val = _random_f16(val, i, seed)
        _st_global_f16(x.iterator + i, val)
    else:
        x[i] = val


@dsl_user_op
def _f16_bits_as_f32(bits, *, loc=None, ip=None):
    """The float32 for the bits of a float16, the lower half of a uint32."""
    return cutlass.Float32(
        llvm.inline_asm(
            cutlass.Float32.mlir_type,
            [cutlass.Uint32(bits).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; cvt.u16.u32 h, $1; cvt.f32.f16 $0, h; }",
            "=f,r",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def _f32_as_f16_bits(val, *, loc=None, ip=None):
    """The bits of the nearest float16, as uint32."""
    return cutlass.Uint32(
        llvm.inline_asm(
            cutlass.Uint32.mlir_type,
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 h; cvt.rn.f16.f32 h, $1; cvt.u32.u16 $0, h; }",
            "=r,f",
            has_side_effects=False,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def _from_bits(bits: cutlass.Uint32, dtype: cutlass.Constexpr) -> cute.Float32:
    """The float32 for the bits of a float32 or float16."""
    if cutlass.const_expr(dtype == cutlass.Float16):
        return _f16_bits_as_f32(bits)
    else:
        return _i32_as_f32(cutlass.Int32(bits))


@cute.jit
def _to_bits(
    val: cute.Float32, dtype: cutlass.Constexpr, index: cutlass.Int32, seed: cutlass.Int32
) -> cutlass.Uint32:
    """The bits of ``val`` as float32, or as float16 with the random rounding of `_store_f32`."""
    if cutlass.const_expr(dtype == cutlass.Float16):
        return _f32_as_f16_bits(_random_f16(val, index, seed))
    else:
        return cutlass.Uint32(_f32_as_i32(val))


@cute.jit
def _load_four_bits(x: cute.Tensor, i, bits: cute.Tensor, first: cutlass.Constexpr):
    """Bits of the four values from ``i``, a multiple of 4, on, in ``bits`` from ``first`` on.

    Two values share a uint32 if they have 16 bits. :func:`_bits_of` separates them, which can wait
    until they are needed.
    """
    if cutlass.const_expr(x.element_type == cutlass.Float32):
        values = _ld_global_v4_f32(x.iterator + i)
        for j in cutlass.range_constexpr(4):
            bits[first + j] = cutlass.Uint32(_f32_as_i32(values[j]))
    else:
        a, b = _ld_global_v2_u32(x.iterator + i)
        bits[first] = a
        bits[first + 1] = b


@cute.jit
def _bits_of(
    bits: cute.Tensor, first: cutlass.Constexpr, j: cutlass.Constexpr, dtype: cutlass.Constexpr
) -> cutlass.Uint32:
    """Bits of value ``j`` of :func:`_load_four_bits`."""
    if cutlass.const_expr(dtype == cutlass.Float32):
        return bits[first + j]
    elif cutlass.const_expr(j % 2 == 1):
        return bits[first + j // 2] >> cutlass.Uint32(16)
    else:
        return bits[first + j // 2] & cutlass.Uint32(0xFFFF)


@cute.jit
def _store_four_bits(x: cute.Tensor, i, bits: cute.Tensor, first: cutlass.Constexpr):
    """Store four values from ``i``, a multiple of 4, on, from their bits."""
    if cutlass.const_expr(x.element_type == cutlass.Float32):
        v0, v1, v2, v3 = (_i32_as_f32(cutlass.Int32(bits[first + j])) for j in range(4))
        _st_global_v4_f32(x.iterator + i, v0, v1, v2, v3)
    else:
        upper = cutlass.Uint32(16)
        a = bits[first] | (bits[first + 1] << upper)
        b = bits[first + 2] | (bits[first + 3] << upper)
        _st_global_v2_u32(x.iterator + i, a, b)


@cute.jit
def _encoded(val: cute.Float32, random: cutlass.Uint32, code: cutlass.Constexpr) -> cutlass.Uint32:
    """See ``numerics._encoded``."""
    bits = cutlass.Uint32(_f32_as_i32(val + cute.Float32(code.low)))
    bits = bits + (random & cutlass.Uint32((1 << code.shift) - 1))
    steps = (bits >> cutlass.Uint32(code.shift)) - cutlass.Uint32(code.first)
    return cute.min(steps, cutlass.Uint32(code.largest))


@cute.jit
def _decoded(steps: cutlass.Uint32, code: cutlass.Constexpr) -> cute.Float32:
    """See ``numerics._decoded``."""
    bits = (steps + cutlass.Uint32(code.first)) << cutlass.Uint32(code.shift)
    return _i32_as_f32(cutlass.Int32(bits)) - cute.Float32(code.low)


@cute.jit
def _unpacked_moments(packed: cutlass.Uint32) -> tuple[cute.Float32, cute.Float32]:
    """Both moments for a code of ``numerics.pack_moments``."""
    v = _decoded(packed >> cutlass.Uint32(6), V_CODE)
    magnitude = _decoded(packed & cutlass.Uint32(31), RATIO_CODE) * _sqrt_approx(v)
    sign = (packed & cutlass.Uint32(32)) << cutlass.Uint32(26)
    return _i32_as_f32(cutlass.Int32(cutlass.Uint32(_f32_as_i32(magnitude)) | sign)), v


@cute.jit
def _packed_moments(m: cute.Float32, v: cute.Float32, random: cutlass.Uint32) -> cutlass.Uint32:
    """The code of ``numerics.pack_moments``."""
    v_steps = _encoded(v, random, V_CODE)
    ratio = cute.abs(m) * cute.rsqrt(_decoded(v_steps, V_CODE))
    ratio = cutlass.select_(v_steps != cutlass.Uint32(0), ratio, cute.Float32(0.0))
    ratio_steps = _encoded(ratio, random >> cutlass.Uint32(6), RATIO_CODE)
    sign = (cutlass.Uint32(_f32_as_i32(m)) >> cutlass.Uint32(26)) & cutlass.Uint32(32)
    return (v_steps << cutlass.Uint32(6)) | sign | ratio_steps


@cute.jit
def _load_v4_as_f32(x: cute.Tensor, i):
    """Four float32 or bfloat16 values from ``i``, a multiple of 4, on as float32."""
    if cutlass.const_expr(x.element_type == cutlass.BFloat16):
        a, b = _ld_global_v2_u32(x.iterator + i)
        high = cutlass.Uint32(0xFFFF0000)
        return (
            _i32_as_f32(cutlass.Int32(a << cutlass.Uint32(16))),
            _i32_as_f32(cutlass.Int32(a & high)),
            _i32_as_f32(cutlass.Int32(b << cutlass.Uint32(16))),
            _i32_as_f32(cutlass.Int32(b & high)),
        )
    else:
        return _ld_global_v4_f32(x.iterator + i)


@cute.jit
def _store_v4_f32(
    x: cute.Tensor,
    i,
    v0: cute.Float32,
    v1: cute.Float32,
    v2: cute.Float32,
    v3: cute.Float32,
    seed: cutlass.Int32,
    is_random: cutlass.Constexpr,
):
    """Store four values as float32 or bfloat16, like four calls of :func:`_store_f32`."""
    if cutlass.const_expr(x.element_type == cutlass.BFloat16):
        high = cutlass.Uint32(0xFFFF0000)
        b0 = _bf16_in_upper_half(v0, i, seed, is_random)
        b1 = _bf16_in_upper_half(v1, i + 1, seed, is_random)
        b2 = _bf16_in_upper_half(v2, i + 2, seed, is_random)
        b3 = _bf16_in_upper_half(v3, i + 3, seed, is_random)
        _st_global_v2_u32(
            x.iterator + i,
            (b1 & high) | (b0 >> cutlass.Uint32(16)),
            (b3 & high) | (b2 >> cutlass.Uint32(16)),
        )
    else:
        _st_global_v4_f32(x.iterator + i, v0, v1, v2, v3)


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
    """Register a size check and JAX 0.12 ``shard_map`` VMA propagation on ``cutlass_call_inner_p``.

    The abstract eval of NVIDIA CUTLASS DSL 4.9 drops JAX 0.12 varying manual axis types
    (breaking ``custom_vjp`` inside ``jax.shard_map(check_vma=True)``).

    This idempotent hook installs a VMA-preserving ``def_effectful_abstract_eval``
    that preserves CUTLASS 4.9's ``_CUTLASS_CALL_EFFECT`` while propagating the
    union of input varying manual axes. It also rejects arrays with more elements than the
    kernels' 32-bit offsets can address.
    """
    global _CUTLASS_JAX_RULES_INSTALLED
    if _CUTLASS_JAX_RULES_INSTALLED:
        return True
    try:
        from cutlass.jax import primitive as cprim
        from jax._src import core as jax_core
    except Exception:
        return False

    prim = getattr(cprim, "cutlass_call_inner_p", None)
    if prim is None:
        return False

    side_effect_token = getattr(cprim, "_CUTLASS_CALL_EFFECT", None)

    def _vma_abstract_eval(*avals_in, output_shape_dtype_flat, spec=None, **__):
        n_elems = max(math.prod(a.shape) for a in (*avals_in, *output_shape_dtype_flat))
        if n_elems > 2**31 - 1:
            raise ValueError(
                f"The CuTe kernels use 32-bit element offsets, at most {2**31 - 1:,}, but an array "
                f"has {n_elems:,} elements. Use fewer Gaussians, channels, or cameras per call, or "
                "the Pallas backend."
            )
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

    _CUTLASS_JAX_RULES_INSTALLED = True
    return True


install_cutlass_jax_rules()
