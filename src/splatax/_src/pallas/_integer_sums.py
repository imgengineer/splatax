# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Sums of gradients that do not depend on the order in which the warps add to them.

The sum of floats depends on their order, that of integers does not. So the backward rasterizer can
add 64-bit integers. For each of its numbers, a Gaussian has a scale, a power of two that follows
from its size, with which the sum over all pixels always fits. The integers are so long that much
less is lost than by the rounding of ``float32``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import Array, pallas as pl
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    llvm,
    math as math_d,
)

from ..constants import MAX_ALPHA
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_WO
from ._mlir_flow import _compare, _float, _if, _int, _pointer
from ._ptx import (
    _ptx_abs,
    _ptx_ld_global_v2_i32,
    _ptx_rcp_approx,
    _ptx_rcp_rn,
    _ptx_rsqrt_approx,
    _ptx_sqrt_approx,
)

#: What limits a sum: how often it has the exponents of the four numbers of ``_mlir_extents``, and a
#: constant that is added to them.
Scale = tuple[int, int, int, int, int]

#: All sums are below ``2 ** _BITS``, which leaves one bit for the rounding of their limits.
_BITS = 62


def integer_row(n: int) -> int:
    """32-bit words of a row: ``n`` sums, the extents, and the factor of the cotangents."""
    return 4 * pl.cdiv(n + 1, 2)


def factor_for(v_rgb: Array, v_alpha: Array, brightest: Array, cdim: int) -> Array:
    """Factor for the cotangents of the images, as an array with one element.

    With the factor, a Gaussian of full opacity as bright as ``brightest`` changes the loss at a
    pixel by at most 1. The factor is a power of two, and NaN if a cotangent is.
    """
    largest = jnp.max(jnp.abs(v_rgb))
    limit = jnp.maximum(cdim * brightest * largest + jnp.max(jnp.abs(v_alpha)), largest)
    unit = jnp.ldexp(jnp.float32(1.0), jnp.frexp(limit)[1])
    unit = jnp.where(jnp.isfinite(limit), unit, jnp.nan)
    return (1.0 / unit).reshape(1)


def _mlir_extents(
    row: Sequence[ir.Value], limit: ir.Value, brightest: ir.Value, width: int, height: int
) -> ir.Value:
    """Limits for what a Gaussian changes, as exponents of powers of two in four signed bytes.

    From the lowest one, these are the sum of ``v`` over all pixels, the largest distances from the
    mean in x and y, and the largest gradient of half the quadratic form. ``row`` has the mean, the
    coefficients of ``_mlir_row_conic``, the opacity, and the colors. No pixel sees the Gaussian
    where ``c0 dx^2 + c1 dx dy + c2 dy^2`` is below ``limit``.
    """
    i32, f32 = _int(0).type, _float(0.0).type
    add, sub, mul, fma, larger = arith.addf, arith.subf, arith.mulf, math_d.fma, arith.maxnumf
    mx, my, c0, c1, c2, opacity, *colors = row
    c0, c1, c2 = (_ptx_abs(c) for c in (c0, c1, c2))

    def above(x: ir.Value) -> ir.Value:
        """Exponent of a power of two above ``x``, within the range of the scales."""
        e = arith.subi(arith.shrui(arith.bitcast(i32, x), _int(23)), _int(126))
        return arith.minsi(arith.maxsi(e, _int(-30)), _int(40))

    def power(e: ir.Value) -> ir.Value:
        return arith.bitcast(f32, arith.shli(arith.addi(e, _int(127)), _int(23)))

    # The ellipse that the limit describes: its largest distances from the mean, and its area
    is_unlimited = _compare("OEQ", limit, _float(-math.inf))
    root = _ptx_rsqrt_approx(fma(mul(_float(4.0), c0), c2, arith.negf(mul(c1, c1))))
    size = mul(mul(_float(-4.0), limit), mul(root, root))
    x, y = (
        arith.select(is_unlimited, add(_ptx_abs(m), _float(n)), _ptx_sqrt_approx(mul(size, c)))
        for m, n, c in ((mx, width, c2), (my, height, c0))
    )
    area = mul(mul(_float(-2.0 * math.pi), limit), root)
    # A convex shape has at most as many pixels as its area, half its circumference, and one.
    pixels = add(fma(_float(2.0), add(x, y), _float(1.0)), area)
    every = _float(width * height)
    pixels = arith.select(is_unlimited, every, arith.minnumf(pixels, every))

    # ``v`` is the opacity times the difference between the colors of the Gaussian and behind it. If
    # no color is negative, at least 1 - opacity of the light from behind reaches the image.
    brightness = colors[0]
    for color in colors:
        brightness = larger(brightness, _ptx_abs(color))
    clamped = arith.minnumf(opacity, _float(MAX_ALPHA))
    most = larger(_float(2.0), _ptx_rcp_approx(sub(_float(1.0), clamped)))
    most = mul(opacity, larger(most, mul(brightness, _ptx_rcp_approx(brightest))))

    ex, ey = above(x), above(y)
    dx, dy = power(ex), power(ey)
    # The conic itself has -2 log(2) times c0 and c2, and -log(2) times c1.
    slope = larger(fma(c0, dx, mul(c1, dy)), fma(c1, dx, mul(c2, dy)))
    slope = mul(_float(2.0 * math.log(2.0)), slope)
    packed = arith.andi(above(mul(pixels, most)), _int(255))
    for k, e in enumerate((ex, ey, above(slope)), start=1):
        packed = arith.ori(packed, arith.shli(arith.andi(e, _int(255)), _int(8 * k)))
    return packed


def _packed(scale: Scale) -> int:
    return sum(x << 8 * k for k, x in enumerate(scale[:4]))


def _mlir_limit(extents: ir.Value, packed: ir.Value, constant: ir.Value) -> ir.Value:
    """Exponent of the limit of a sum, from the packed ``Scale`` and its last number."""
    return llvm.inline_asm(
        extents.type, [extents, packed, constant], "dp4a.s32.s32 $0, $1, $2, $3;", "=r,r,r,r"
    )


def _mlir_scaled(x: ir.Value, limit: ir.Value) -> ir.Value:
    """``x * 2 ** (_BITS - limit)``."""
    bits = arith.shli(arith.subi(_int(127 + _BITS), limit), _int(23))
    return arith.mulf(x, arith.bitcast(x.type, bits))


def _add_integer_if(condition: ir.Value, address: ir.Value, x: ir.Value) -> None:
    """Round a float and add it to a 64-bit integer in the global memory, without a branch."""
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [address, x, condition],
        "{ .reg .s64 n; cvt.rni.s64.f32 n, $1; @$2 red.relaxed.gpu.global.add.u64 [$0], n; }",
        "l,f,b",
        has_side_effects=True,
    )


def _mlir_load_sums(
    rows: ir.Value,
    row: ir.Value,
    n: int,
    scales: dict[int, Scale],
    offset: ir.Value | None = None,
) -> list[ir.Value]:
    """Some of the ``n`` sums in a row of integers as floats, those with a scale.

    ``offset`` is added to their numbers.
    """
    i64, f32 = ir.IntegerType.get_signless(64), _float(0.0).type
    first = arith.muli(row, _int(integer_row(n)))
    end = arith.extsi(i64, arith.addi(first, _int(2 * n)))
    extents, factor = _ptx_ld_global_v2_i32(rows, end)
    factor = arith.bitcast(f32, factor)
    # No warp has added to a row without a factor.
    is_used = _compare("UNE", factor, _float(0.0))
    unit = arith.select(is_used, _ptx_rcp_rn(factor), _float(0.0))
    if offset is not None:
        first = arith.addi(first, arith.shli(offset, _int(1)))
    sums = []
    for k, scale in scales.items():
        x = llvm.load(i64, _pointer(rows, arith.addi(first, _int(2 * k))))
        limit = _mlir_limit(extents, _int(_packed(scale)), _int(scale[4]))
        bits = arith.shli(arith.addi(limit, _int(127 - _BITS)), _int(23))
        sums.append(arith.mulf(arith.mulf(arith.sitofp(f32, x), arith.bitcast(f32, bits)), unit))
    return sums


def mgpu_integers_to_floats(
    rows: Array, scales: Sequence[Scale], n_rows: int, columns: Sequence[range]
) -> tuple[Array, ...]:
    """Turn rows with ``len(scales)`` integers into an array of floats for each range of them."""

    def kernel(*refs):
        types = _REF_RO, *(_REF_WO for _ in columns)

        @plgpu.inline_mgpu(arg_types=types, return_type=())
        def _run(ctx, rows, *outputs):
            del ctx
            i32 = _int(0).type
            thread = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            block = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            row = arith.addi(arith.muli(block, _int(256)), thread)

            def convert() -> None:
                sums = _mlir_load_sums(rows, row, len(scales), dict(enumerate(scales)))
                for output, numbers in zip(outputs, columns, strict=True):
                    first = arith.muli(row, _int(len(numbers)))
                    for j, k in enumerate(numbers):
                        llvm.store(sums[k], _pointer(output, arith.addi(first, _int(j))))

            _if(_compare("slt", row, _int(n_rows)), convert)

        _run(*refs)

    return mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((n_rows * len(c),), jnp.float32) for c in columns),
        grid=(pl.cdiv(n_rows, 256),),
        uninit_outputs=True,
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(rows)
