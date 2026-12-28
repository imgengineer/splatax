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
from jax import Array, lax, pallas as pl
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    llvm,
    math as math_d,
    memref as memref_d,
)

from ..constants import MAX_ALPHA
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO
from ._mlir_flow import _compare, _float, _if, _int, _pointer
from ._ptx import (
    _ptx_abs,
    _ptx_ld_global_v4_i32,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_sqrt_approx,
)

#: What limits a sum: how often it has the exponents of the four numbers of ``_mlir_extents``, and a
#: constant that is added to them.
Scale = tuple[int, int, int, int, int]

#: All sums are below ``2 ** _BITS``, which leaves one bit for the rounding of their limits.
_BITS = 62


def integer_row(n: int) -> int:
    """32-bit words of a row with ``n`` sums and the extents behind them."""
    return 4 * pl.cdiv(n + 1, 2)


def units_for(v_rgb: Array, v_alpha: Array, brightest: Array, cdim: int) -> Array:
    """Factor for the cotangents of the images, its inverse, and ``brightest``.

    With the factor, a Gaussian of full opacity as bright as ``brightest`` changes the loss at a
    pixel by at most 1. The factor is a power of two, and NaN if a cotangent is.
    """
    largest = jnp.max(jnp.abs(v_rgb))
    limit = jnp.maximum(cdim * brightest * largest + jnp.max(jnp.abs(v_alpha)), largest)
    unit = jnp.ldexp(jnp.float32(1.0), jnp.frexp(limit)[1])
    unit = jnp.where(jnp.isfinite(limit), unit, jnp.nan)
    return jnp.stack([1.0 / unit, unit, jnp.maximum(brightest, 1e-30)])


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


def mgpu_integers_to_floats(
    words: Array,
    units: Array,
    scales: Sequence[Scale],
    n_rows: int,
    *,
    columns: Sequence[range] | None = None,
    vis_words: Array | None = None,
) -> tuple[Array, ...]:
    """Turn the rows of ``integer_row(len(scales))`` words into floats.

    The sums, whose cotangents had the factor ``units[0]``, take the first places of their rows. With
    ``columns``, they go to an array for each range of them instead. ``vis_words``, one bit for each
    row, allows to leave out groups of 32 rows without a bit.
    """
    n, n_words = len(scales), integer_row(len(scales))
    in_place = columns is None
    n_in, n_out = 1 + int(vis_words is not None), 1 if columns is None else len(columns)

    def kernel(*refs):
        types = [_REF_RO] * n_in
        types += [_REF_RW] if in_place else [_REF_RO, *[_REF_WO] * n_out]

        @plgpu.inline_mgpu(arg_types=tuple(types), return_type=())
        def _run(ctx, *ir_args):
            del ctx
            _emit(ir_args[:n_in], ir_args[n_in], ir_args[n_in + 1 :])

        # The output shares the memory of the words.
        _run(*refs[:n_in], *refs[n_in + int(in_place) :])

    def _emit(inputs, rows: ir.Value, outputs) -> None:
        index, i64 = ir.IndexType.get(), ir.IntegerType.get_signless(64)
        i32, f32 = _int(0).type, _float(0.0).type
        thread = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
        block = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
        row = arith.addi(arith.muli(block, _int(256)), thread)
        is_row = _compare("slt", row, _int(n_rows))
        if vis_words is not None:

            def word() -> list[ir.Value]:
                at = arith.index_cast(index, arith.shrui(row, _int(5)))
                return [memref_d.load(inputs[1], [at])]

            (seen,) = _if(is_row, word, [_int(0)], [i32])
            is_row = _compare("ne", seen, _int(0))

        def convert() -> None:
            at = arith.muli(arith.extsi(i64, row), arith.constant(i64, n_words))
            loaded = [
                x
                for j in range(0, n_words, 4)
                for x in _ptx_ld_global_v4_i32(rows, arith.addi(at, arith.constant(i64, j)))
            ]
            unit = memref_d.load(inputs[0], [arith.constant(index, 1)])
            floats = []
            for k, scale in enumerate(scales):
                low, high = (arith.extui(i64, x) for x in loaded[2 * k : 2 * k + 2])
                x = arith.ori(low, arith.shli(high, arith.constant(i64, 32)))
                limit = _mlir_limit(loaded[2 * n], _int(_packed(scale)), _int(scale[4]))
                factor = arith.bitcast(
                    f32, arith.shli(arith.addi(limit, _int(127 - _BITS)), _int(23))
                )
                floats.append(arith.mulf(arith.mulf(arith.sitofp(f32, x), factor), unit))
            targets = [(rows, n_words, range(n))]
            if columns is not None:
                targets = [(x, len(c), c) for x, c in zip(outputs, columns, strict=True)]
            for ref, stride, numbers in targets:
                first = arith.muli(row, _int(stride))
                for j, k in enumerate(numbers):
                    llvm.store(floats[k], _pointer(ref, arith.addi(first, _int(j))))

        _if(is_row, convert)

    sizes = [n_rows * n_words] if columns is None else [n_rows * len(c) for c in columns]
    found = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((size,), jnp.float32) for size in sizes),
        grid=(pl.cdiv(n_rows, 256),),
        input_output_aliases={n_in: 0} if in_place else {},
        uninit_outputs=True,
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(units, *(() if vis_words is None else (lax.stop_gradient(vis_words),)), words)
    return tuple(found)
