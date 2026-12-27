# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared geometry helpers for Pallas 3DGS and 2DGS projection kernels."""

from __future__ import annotations

from collections.abc import Callable

from jax.pallas import cdiv
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    math as math_d,
    memref as memref_d,
    scf,
)

from ._ptx import _ptx_abs

_LN2: float = 0.6931471805599453


def _mlir_row_words(
    row: ir.Value, n: int, camera: ir.Value
) -> tuple[ir.Value, ir.Value, Callable[[ir.Value, ir.Value], None]]:
    """For words with one bit for each of the 32 rows of a warp, of ``n`` rows per camera.

    Returns the first of the rows, the mask of the lanes that have one, and a function that stores
    the word of these rows in an array with ``ceil(n / 32)`` words per camera.
    """
    i32 = ir.IntegerType.get_signless(32)

    def ci(v: int) -> ir.Value:
        return arith.constant(i32, v)

    first, lane, member = arith.andi(row, ci(~31)), arith.andi(row, ci(31)), ci(-1)
    if n % 32 != 0:
        left = arith.subi(ci(n), first)
        partial = arith.subi(arith.shli(ci(1), arith.andi(left, ci(31))), ci(1))
        is_full = arith.cmpi(arith.CmpIPredicate.sge, left, ci(32))
        member = arith.select(is_full, member, partial)

    def store_word(word: ir.Value, ref: ir.Value) -> None:
        if_first = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane, ci(0)))
        with ir.InsertionPoint(if_first.then_block):
            at = arith.addi(arith.muli(camera, ci(cdiv(n, 32))), arith.shrui(first, ci(5)))
            memref_d.store(word, ref, [arith.index_cast(ir.IndexType.get(), at)])
            scf.yield_([])

    return first, member, store_word


def _mlir_rot_spec2_bound(
    R00: ir.Value,
    R01: ir.Value,
    R02: ir.Value,
    R10: ir.Value,
    R11: ir.Value,
    R12: ir.Value,
    R20: ir.Value,
    R21: ir.Value,
    R22: ir.Value,
    c1_f: ir.Value,
) -> ir.Value:
    """Return a conservative upper bound on the squared spectral norm of a 3x3 matrix."""
    f32 = ir.F32Type.get()

    def _d3(a0, a1, a2, b0, b1, b2):
        return math_d.fma(a0, b0, math_d.fma(a1, b1, arith.mulf(a2, b2)))

    rn0 = _d3(R00, R01, R02, R00, R01, R02)
    rn1 = _d3(R10, R11, R12, R10, R11, R12)
    rn2 = _d3(R20, R21, R22, R20, R21, R22)
    rd01 = _d3(R00, R01, R02, R10, R11, R12)
    rd02 = _d3(R00, R01, R02, R20, R21, R22)
    rd12 = _d3(R10, R11, R12, R20, R21, R22)
    c_otol = arith.constant(f32, 1e-3)
    is_orth = arith.andi(
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(arith.subf(rn0, c1_f)), c_otol),
            arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(arith.subf(rn1, c1_f)), c_otol),
        ),
        arith.andi(
            arith.andi(
                arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(arith.subf(rn2, c1_f)), c_otol),
                arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(rd01), c_otol),
            ),
            arith.andi(
                arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(rd02), c_otol),
                arith.cmpf(arith.CmpFPredicate.OLT, _ptx_abs(rd12), c_otol),
            ),
        ),
    )
    frob2 = arith.addf(rn0, arith.addf(rn1, rn2))
    return arith.select(is_orth, arith.constant(f32, 1.005), frob2)


def _mlir_cov_from_rot_scale(
    q00: ir.Value,
    q01: ir.Value,
    q02: ir.Value,
    q10: ir.Value,
    q11: ir.Value,
    q12: ir.Value,
    q20: ir.Value,
    q21: ir.Value,
    q22: ir.Value,
    sx: ir.Value,
    sy: ir.Value,
    sz: ir.Value,
) -> tuple[ir.Value, ...]:
    """Compute symmetric 3D covariance ``(s00, s01, s02, s11, s12, s22)`` from ``Q`` and ``s``."""
    m00, m01, m02 = arith.mulf(q00, sx), arith.mulf(q01, sy), arith.mulf(q02, sz)
    m10, m11, m12 = arith.mulf(q10, sx), arith.mulf(q11, sy), arith.mulf(q12, sz)
    m20, m21, m22 = arith.mulf(q20, sx), arith.mulf(q21, sy), arith.mulf(q22, sz)
    return (
        math_d.fma(m00, m00, math_d.fma(m01, m01, arith.mulf(m02, m02))),
        math_d.fma(m00, m10, math_d.fma(m01, m11, arith.mulf(m02, m12))),
        math_d.fma(m00, m20, math_d.fma(m01, m21, arith.mulf(m02, m22))),
        math_d.fma(m10, m10, math_d.fma(m11, m11, arith.mulf(m12, m12))),
        math_d.fma(m10, m20, math_d.fma(m11, m21, arith.mulf(m12, m22))),
        math_d.fma(m20, m20, math_d.fma(m21, m21, arith.mulf(m22, m22))),
    )
