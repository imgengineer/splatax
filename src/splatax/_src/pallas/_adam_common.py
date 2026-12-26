# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared scalar MLIR element updater of SelectiveAdam."""

from __future__ import annotations

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    math as math_d,
    memref as memref_d,
    scf,
)

from ._ptx import _ptx_ld_global_cs_f32, _ptx_rcp_approx, _ptx_st_global_cs_f32


def _mlir_adam_elem(
    op_r: ir.Value,
    om_r: ir.Value,
    ov_r: ir.Value,
    idx_v: ir.Value,
    gv: ir.Value,
    lr_val: ir.Value,
    b1_c: ir.Value,
    omb1_c: ir.Value,
    b2_c: ir.Value,
    omb2_c: ir.Value,
    eps_c: ir.Value,
    *,
    cop_cs: bool = False,
    skip_zero_state: bool = True,
    pv_pre_val: ir.Value | None = None,
) -> None:
    """In-place Adam step with fast ``rcp.approx``, FMA, streaming ``cs`` & exact zero-state skip.

    By default the parameter is loaded inside the zero-state branch, so elements whose gradient
    and moments are all zero cost no parameter read. ``pv_pre_val`` supplies a value that was
    already loaded together with the moments, which removes a dependent global round trip where the
    update almost always runs (visibility-gated rows).
    """
    f32 = ir.F32Type.get()
    c0_f32 = arith.constant(f32, 0.0)

    def _ld(r: ir.Value) -> ir.Value:
        return _ptx_ld_global_cs_f32(r, idx_v) if cop_cs else memref_d.load(r, [idx_v])

    def _st(v: ir.Value, r: ir.Value) -> None:
        if cop_cs:
            _ptx_st_global_cs_f32(v, r, idx_v)
        else:
            memref_d.store(v, r, [idx_v])

    mv_old, vv_old = _ld(om_r), _ld(ov_r)

    def _emit_update() -> None:
        pv = pv_pre_val if pv_pre_val is not None else _ld(op_r)
        m_new = math_d.fma(omb1_c, gv, arith.mulf(b1_c, mv_old))
        v_new = math_d.fma(omb2_c, arith.mulf(gv, gv), arith.mulf(b2_c, vv_old))
        inv_den = _ptx_rcp_approx(arith.addf(math_d.sqrt(v_new), eps_c))
        p_new = math_d.fma(arith.negf(arith.mulf(lr_val, m_new)), inv_den, pv)
        _st(p_new, op_r)
        _st(m_new, om_r)
        _st(v_new, ov_r)

    if skip_zero_state:
        nz = arith.ori(
            arith.cmpf(arith.CmpFPredicate.UNE, gv, c0_f32),
            arith.cmpf(arith.CmpFPredicate.UNE, mv_old, c0_f32),
        )
        nz = arith.ori(nz, arith.cmpf(arith.CmpFPredicate.UNE, vv_old, c0_f32))
        if_nz = scf.IfOp(nz)
        with ir.InsertionPoint(if_nz.then_block):
            _emit_update()
            scf.yield_([])
    else:
        _emit_update()
