# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared SelectiveAdam constants and scalar MLIR element updater."""

from __future__ import annotations

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    math as math_d,
    memref as memref_d,
    scf,
)

from .._constants import SH_C0
from ._mgpu import (
    _ptx_ld_global_bf16_as_f32,
    _ptx_ld_global_cs_f32,
    _ptx_rcp_approx,
    _ptx_st_global_cs_f32,
    _ptx_st_global_f32_as_bf16,
)

_INV_SH_C0 = 1.0 / SH_C0


_SHN_CS_MAX_ROWS_BLACKWELL = 524_288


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
    need_p_ret: bool = False,
    hoist_p: bool = False,
    pv_pre_val: ir.Value | None = None,
    mv_pre_val: ir.Value | None = None,
    vv_pre_val: ir.Value | None = None,
    moment_bf16: bool = False,
    m_bf16_only: bool = False,
    inv_den_override: ir.Value | None = None,
    v_sr_seed: ir.Value | None = None,
) -> ir.Value | None:
    """In-place Adam step with fast ``rcp.approx``, FMA, streaming ``cs`` & exact zero-state skip.

    By default the parameter is loaded inside the zero-state branch, so elements whose gradient
    and moments are all zero cost no parameter read. ``hoist_p`` loads it together with the
    moments instead, which removes a dependent global round trip where the update almost always
    runs (visibility-gated rows). ``pv_pre_val`` / ``mv_pre_val`` / ``vv_pre_val`` supply values
    that were already loaded (e.g. staged in SMEM); results are bit-identical either way.
    """
    f32 = ir.F32Type.get()
    c0_f32 = arith.constant(f32, 0.0)
    m_is_bf16 = moment_bf16 or m_bf16_only

    def _ld(r: ir.Value) -> ir.Value:
        return _ptx_ld_global_cs_f32(r, idx_v) if cop_cs else memref_d.load(r, [idx_v])

    def _ld_m(r: ir.Value, is_bf16: bool) -> ir.Value:
        if is_bf16:
            return _ptx_ld_global_bf16_as_f32(r, idx_v, cop_cs=cop_cs)
        return _ld(r)

    def _st(v: ir.Value, r: ir.Value) -> None:
        if cop_cs:
            _ptx_st_global_cs_f32(v, r, idx_v)
        else:
            memref_d.store(v, r, [idx_v])

    pv_pre = (
        pv_pre_val if pv_pre_val is not None else (_ld(op_r) if (need_p_ret or hoist_p) else None)
    )
    mv_old = mv_pre_val if mv_pre_val is not None else _ld_m(om_r, m_is_bf16)
    vv_old = (
        None
        if inv_den_override is not None
        else (vv_pre_val if vv_pre_val is not None else _ld_m(ov_r, moment_bf16))
    )

    def _emit_update() -> None:
        pv = pv_pre if pv_pre is not None else _ld(op_r)
        m_new = math_d.fma(omb1_c, gv, arith.mulf(b1_c, mv_old))
        if inv_den_override is not None:
            inv_den = inv_den_override
            v_new = None
        else:
            assert vv_old is not None
            v_new = math_d.fma(omb2_c, arith.mulf(gv, gv), arith.mulf(b2_c, vv_old))
            inv_den = _ptx_rcp_approx(arith.addf(math_d.sqrt(v_new), eps_c))
        p_new = math_d.fma(arith.negf(arith.mulf(lr_val, m_new)), inv_den, pv)
        _st(p_new, op_r)
        if m_is_bf16:
            _ptx_st_global_f32_as_bf16(m_new, om_r, idx_v, cop_cs=cop_cs)
        else:
            _st(m_new, om_r)
        if v_new is not None:
            if moment_bf16:
                _ptx_st_global_f32_as_bf16(v_new, ov_r, idx_v, cop_cs=cop_cs, sr_seed_i32=v_sr_seed)
            else:
                _st(v_new, ov_r)

    if skip_zero_state:
        nz = arith.ori(
            arith.cmpf(arith.CmpFPredicate.UNE, gv, c0_f32),
            arith.cmpf(arith.CmpFPredicate.UNE, mv_old, c0_f32),
        )
        if vv_old is not None:
            nz = arith.ori(nz, arith.cmpf(arith.CmpFPredicate.UNE, vv_old, c0_f32))
        if_nz = scf.IfOp(nz)
        with ir.InsertionPoint(if_nz.then_block):
            _emit_update()
            scf.yield_([])
    else:
        _emit_update()
    return pv_pre
