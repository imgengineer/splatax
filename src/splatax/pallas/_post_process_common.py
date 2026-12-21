# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared PTX and loop helpers for Pallas post-processing kernels."""

from __future__ import annotations

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    llvm,
    scf,
)

_BLOCK = 256


_WARPS = _BLOCK // 32


def _clamp_f32(val: ir.Value, lo: ir.Value, hi: ir.Value) -> ir.Value:
    """NaN-safe float32 clamp returning ``lo`` when ``val`` is NaN."""
    v = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, val, lo), val, lo)
    return arith.select(arith.cmpf(arith.CmpFPredicate.OLT, v, hi), v, hi)


def _make_while(tys: list[ir.Type], inits: list[ir.Value]):
    op = scf.WhileOp(tys, inits)
    return op, op.before.blocks.append(*tys), op.after.blocks.append(*tys)


def _ptx_red_shared_add_f32(s_addr_u32: ir.Value, val: ir.Value) -> None:
    """Emit CTA-scoped relaxed ``red.relaxed.cta.shared::cta.add.f32 [$0], $1;``."""
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [s_addr_u32, val],
        "red.relaxed.cta.shared::cta.add.f32 [$0], $1;",
        "r,f",
        has_side_effects=True,
    )


def _ptx_redux_or_b32(val: ir.Value) -> ir.Value:
    """Full-warp bitwise OR reduction via Hopper/Blackwell ``redux.sync.or.b32``."""
    i32 = ir.IntegerType.get_signless(32)
    return llvm.inline_asm(
        i32,
        [val],
        "redux.sync.or.b32 $0, $1, 0xffffffff;",
        "=r,r",
        has_side_effects=True,
    )


def _ptx_ctz_b32(val: ir.Value) -> ir.Value:
    """Count trailing zero bits of a non-zero 32-bit integer."""
    i32 = ir.IntegerType.get_signless(32)
    return llvm.inline_asm(
        i32,
        [val],
        "brev.b32 $0, $1;\nclz.b32 $0, $0;",
        "=r,r",
        has_side_effects=False,
    )
