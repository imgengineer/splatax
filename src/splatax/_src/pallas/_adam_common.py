# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Adam updates inside of kernels."""

from __future__ import annotations

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    math as math_d,
    memref as memref_d,
    scf,
)

from ._ptx import _ptx_ld_global_v4_f32, _ptx_rcp_approx, _ptx_st_global_v4_f32


def _updated(
    p: ir.Value,
    m: ir.Value,
    v: ir.Value,
    g: ir.Value,
    lr: ir.Value,
    b1: ir.Value,
    rest_b1: ir.Value,
    b2: ir.Value,
    rest_b2: ir.Value,
    eps: ir.Value,
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """Parameter and moments after one update."""
    m = math_d.fma(rest_b1, g, arith.mulf(b1, m))
    v = math_d.fma(rest_b2, arith.mulf(g, g), arith.mulf(b2, v))
    inverse = _ptx_rcp_approx(arith.addf(math_d.sqrt(v), eps))
    return math_d.fma(arith.negf(arith.mulf(lr, m)), inverse, p), m, v


def _is_nonzero(*values: ir.Value) -> ir.Value:
    """Whether any of the values is not zero. The update changes nothing otherwise."""
    zero = arith.constant(ir.F32Type.get(), 0.0)
    result = arith.cmpf(arith.CmpFPredicate.UNE, values[0], zero)
    for x in values[1:]:
        result = arith.ori(result, arith.cmpf(arith.CmpFPredicate.UNE, x, zero))
    return result


def _mlir_adam_elem(
    p_ref: ir.Value,
    m_ref: ir.Value,
    v_ref: ir.Value,
    index: ir.Value,
    g: ir.Value,
    lr: ir.Value,
    *coeffs: ir.Value,
    p: ir.Value | None = None,
) -> None:
    """Update one element with the gradient ``g``. ``coeffs`` are b1, 1 - b1, b2, 1 - b2 and eps.

    ``p`` is its value if the kernel has already loaded it together with others. It saves waiting
    for the memory once more where the update almost always runs.
    """
    m, v = (memref_d.load(ref, [index]) for ref in (m_ref, v_ref))
    if_nonzero = scf.IfOp(_is_nonzero(g, m, v))
    with ir.InsertionPoint(if_nonzero.then_block):
        p = memref_d.load(p_ref, [index]) if p is None else p
        for x, ref in zip(_updated(p, m, v, g, lr, *coeffs), (p_ref, m_ref, v_ref), strict=True):
            memref_d.store(x, ref, [index])
        scf.yield_([])


def _mlir_adam_vec4(
    p_ref: ir.Value,
    m_ref: ir.Value,
    v_ref: ir.Value,
    index: ir.Value,
    grads: tuple[ir.Value, ...],
    lr: ir.Value,
    *coeffs: ir.Value,
) -> None:
    """Update four elements from ``index`` (int64, a multiple of 4) on, such as a quaternion."""
    # The parameters are loaded together with the moments, instead of staying in registers during
    # the computation of the gradient.
    old = [_ptx_ld_global_v4_f32(ref, index) for ref in (p_ref, m_ref, v_ref)]
    if_nonzero = scf.IfOp(_is_nonzero(*grads, *old[1], *old[2]))
    with ir.InsertionPoint(if_nonzero.then_block):
        new = [_updated(*x, g, lr, *coeffs) for *x, g in zip(*old, grads, strict=True)]
        for values, ref in zip(zip(*new, strict=True), (p_ref, m_ref, v_ref), strict=True):
            _ptx_st_global_v4_f32(*values, ref, index)
        scf.yield_([])
