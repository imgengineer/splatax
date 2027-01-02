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

from ._ptx import (
    _load_as_f32,
    _load_v4_as_f32,
    _ptx_rcp_approx,
    _ptx_sqrt_approx,
    _store_f32,
    _store_v4_f32,
)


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
    inverse = _ptx_rcp_approx(arith.addf(_ptx_sqrt_approx(v), eps))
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
    seed: ir.Value,
    p: ir.Value | None = None,
    moments: tuple[ir.Value, ir.Value] | None = None,
) -> None:
    """Update one element with the gradient ``g``. ``coeffs`` are b1, 1 - b1, b2, 1 - b2 and eps.

    The moments are float32 or bfloat16. ``seed`` (int32) is for the rounding of the second ones:
    to the nearest value, their decay would stop. ``p`` and ``moments`` are the old values if the
    kernel has already loaded them together with others. It then does not have to wait for the memory
    once more.
    """
    m, v = moments or (_load_as_f32(m_ref, index), _load_as_f32(v_ref, index))
    if_nonzero = scf.IfOp(_is_nonzero(g, m, v))
    with ir.InsertionPoint(if_nonzero.then_block):
        p = memref_d.load(p_ref, [index]) if p is None else p
        p, m, v = _updated(p, m, v, g, lr, *coeffs)
        memref_d.store(p, p_ref, [index])
        _store_f32(m, m_ref, index)
        _store_f32(v, v_ref, index, seed)
        scf.yield_([])


def _mlir_adam_vec4(
    p_ref: ir.Value,
    m_ref: ir.Value,
    v_ref: ir.Value,
    index: ir.Value,
    grads: tuple[ir.Value, ...],
    lr: ir.Value,
    *coeffs: ir.Value,
    seed: ir.Value,
    old: list[tuple[ir.Value, ...]] | None = None,
) -> None:
    """Update four elements from ``index`` (int64, a multiple of 4) on, such as a quaternion.

    ``old`` are the parameters and moments if the kernel has loaded them together with others.
    """
    # The parameters are loaded together with the moments, instead of staying in registers during
    # the computation of the gradient.
    old = old or [_load_v4_as_f32(ref, index) for ref in (p_ref, m_ref, v_ref)]
    if_nonzero = scf.IfOp(_is_nonzero(*grads, *old[1], *old[2]))
    with ir.InsertionPoint(if_nonzero.then_block):
        new = [_updated(*x, g, lr, *coeffs) for *x, g in zip(*old, grads, strict=True)]
        p, m, v = zip(*new, strict=True)
        _store_v4_f32(p, p_ref, index)
        _store_v4_f32(m, m_ref, index)
        _store_v4_f32(v, v_ref, index, seed)
        scf.yield_([])


def _mlir_update_gaussian(
    refs: dict[str, tuple[ir.Value, ir.Value, ir.Value]],
    row: ir.Value,
    grads: tuple[ir.Value, ...],
    is_visible: ir.Value,
    lrs_ref: ir.Value,
    *coeffs: ir.Value,
    seed: ir.Value,
    scale_reg: ir.Value | None,
) -> None:
    """Update the quaternion, position, and logarithmic scales of a Gaussian if it is visible.

    ``refs`` holds the parameters and both moments of ``quats``, ``means``, and ``scales``, and
    ``grads`` the gradients of the quaternion (4), the scales (3), and the position (3). With
    ``scale_reg``, it is the gradient of the regularization, which the invisible Gaussians have as
    well, and the gradients of the scales are those of their exponentials.
    """
    index, i64 = ir.IndexType.get(), ir.IntegerType.get_signless(64)
    four = arith.muli(arith.extsi(i64, row), arith.constant(i64, 4))
    first = arith.muli(arith.index_cast(index, row), arith.constant(index, 3))
    at = [arith.addi(first, arith.constant(index, i)) for i in range(3)]

    def load(name: str) -> list[list[ir.Value]]:
        return [[_load_as_f32(ref, i) for ref in refs[name]] for i in at]

    def update(name: str, old: list[list[ir.Value]], lr: ir.Value) -> None:
        gradient = grads[4:7] if name == "scales" else grads[7:]
        for i, (p, m, v), g in zip(at, old, gradient, strict=True):
            if name == "scales" and scale_reg is not None:
                g = arith.mulf(arith.addf(g, scale_reg), math_d.exp(p))
            _mlir_adam_elem(*refs[name], i, g, lr, *coeffs, seed=seed, p=p, moments=(m, v))

    lr_m, lr_s, lr_q = (memref_d.load(lrs_ref, [arith.constant(index, i)]) for i in range(3))
    # Even without a gradient, the moments can move a visible Gaussian. All old values are loaded
    # before the first of them is needed.
    if_visible = scf.IfOp(is_visible)
    with ir.InsertionPoint(if_visible.then_block):
        old_q = [_load_v4_as_f32(ref, four) for ref in refs["quats"]]
        old_m = load("means")
        old_s = load("scales") if scale_reg is None else None
        _mlir_adam_vec4(*refs["quats"], four, grads[:4], lr_q, *coeffs, seed=seed, old=old_q)
        update("means", old_m, lr_m)
        if old_s is not None:
            update("scales", old_s, lr_s)
        scf.yield_([])
    if scale_reg is not None:
        update("scales", load("scales"), lr_s)
