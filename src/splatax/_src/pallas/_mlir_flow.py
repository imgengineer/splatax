# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Short forms of MLIR operations for the kernels that are written in it."""

from __future__ import annotations

from collections.abc import Callable, Sequence

from jax.experimental.mosaic import gpu as mgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, llvm, scf


def _int(x: int) -> ir.Value:
    return arith.constant(ir.IntegerType.get_signless(32), x)


def _float(x: float) -> ir.Value:
    return arith.constant(ir.F32Type.get(), float(x))


def _compare(kind: str, a: ir.Value, b: ir.Value) -> ir.Value:
    """Compare two integers (``"slt"``, ...) or two floats (``"OLT"``, ...)."""
    if kind.islower():
        return arith.cmpi(getattr(arith.CmpIPredicate, kind), a, b)
    return arith.cmpf(getattr(arith.CmpFPredicate, kind), a, b)


def _if(
    condition: ir.Value,
    then: Callable[[], Sequence[ir.Value] | None],
    otherwise: Callable[[], Sequence[ir.Value]] | Sequence[ir.Value] = (),
    types: Sequence[ir.Type] = (),
) -> list[ir.Value]:
    op = scf.IfOp(condition, list(types), has_else=bool(types))
    with ir.InsertionPoint(op.then_block):
        scf.yield_(list(then() or ()))
    if types:
        with ir.InsertionPoint(op.else_block):
            scf.yield_(list(otherwise() if callable(otherwise) else otherwise))
    return list(op.results)


def _while(
    types: Sequence[ir.Type],
    initial: Sequence[ir.Value],
    condition: Callable[..., ir.Value],
    body: Callable[..., Sequence[ir.Value]],
) -> list[ir.Value]:
    op = scf.WhileOp(list(types), list(initial))
    before, after = op.before.blocks.append(*types), op.after.blocks.append(*types)
    with ir.InsertionPoint(before):
        scf.condition(condition(*before.arguments), list(before.arguments))
    with ir.InsertionPoint(after):
        scf.yield_(list(body(*after.arguments)))
    return list(op.results)


def _pointer(ref: ir.Value, index: ir.Value) -> ir.Value:
    """Address of an element of an array of ``float32``."""
    i64, f32 = ir.IntegerType.get_signless(64), ir.F32Type.get()
    base, no_flags = mgpu.utils.memref_ptr(ref), llvm.GEPNoWrapFlags.none
    index = arith.extsi(i64, index)
    return llvm.getelementptr(base.type, base, [index], [-2147483648], f32, no_flags)
