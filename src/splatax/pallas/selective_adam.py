# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU SelectiveAdam (single-tensor and fused 6-tensor + trainer tail) kernels."""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, math as math_d, memref as memref_d, scf

from .._constants import SH_C0
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _inline_ptx,
    _is_blackwell,
    _mlir_sigmoid,
    _ptx_ex2_approx,
    _ptx_fns_b32,
    _ptx_ld_global_bf16_as_f32,
    _ptx_ld_global_cs_f32,
    _ptx_ld_global_l2_last_f32,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v8_f32,
    _ptx_lg2_approx,
    _ptx_popc,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_sqrt_approx,
    _ptx_st_global_cs_f32,
    _ptx_st_global_cs_v4_f32,
    _ptx_st_global_cs_v8_f32,
    _ptx_st_global_f32_as_bf16,
    _ptx_st_global_v4_f32,
    _ptx_vote_any,
    _ptx_vote_ballot,
    mgpu_call,
)
from .sh import _mlir_sh_bases_eval, _mlir_sh_deriv_accum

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


def _mlir_adam_vec(
    op_r: ir.Value,
    om_r: ir.Value,
    ov_r: ir.Value,
    b_i64: ir.Value,
    gs: tuple[ir.Value, ...],
    lr_val: ir.Value,
    b1_c: ir.Value,
    omb1_c: ir.Value,
    b2_c: ir.Value,
    omb2_c: ir.Value,
    eps_c: ir.Value,
    *,
    stream_hint: str = "",
) -> None:
    """Update a full aligned vector, including gradients produced in registers."""
    vec = len(gs)
    load = _ptx_ld_global_v8_f32 if vec == 8 else _ptx_ld_global_v4_f32
    if stream_hint:
        store = _ptx_st_global_cs_v8_f32 if vec == 8 else _ptx_st_global_cs_v4_f32
        ps = None
    else:
        # Reload the quaternion alongside the moments rather than keeping four
        # values live across the Jacobian.
        assert vec == 4
        store = _ptx_st_global_v4_f32
        ps = load(op_r, b_i64)
    ms = load(om_r, b_i64, cache_hint=stream_hint)
    vs = load(ov_r, b_i64, cache_hint=stream_hint)
    c0_f32 = arith.constant(ir.F32Type.get(), 0.0)
    nz_list = [
        arith.ori(
            arith.ori(
                arith.cmpf(arith.CmpFPredicate.UNE, gs[k], c0_f32),
                arith.cmpf(arith.CmpFPredicate.UNE, ms[k], c0_f32),
            ),
            arith.cmpf(arith.CmpFPredicate.UNE, vs[k], c0_f32),
        )
        for k in range(vec)
    ]
    any_nz = nz_list[0]
    for k in range(1, vec):
        any_nz = arith.ori(any_nz, nz_list[k])
    if_nz = scf.IfOp(any_nz)
    with ir.InsertionPoint(if_nz.then_block):
        if ps is None:
            ps = load(op_r, b_i64, cache_hint=stream_hint)
        p_out, m_out, v_out = [], [], []
        for k in range(vec):
            m_new = math_d.fma(omb1_c, gs[k], arith.mulf(b1_c, ms[k]))
            v_new = math_d.fma(omb2_c, arith.mulf(gs[k], gs[k]), arith.mulf(b2_c, vs[k]))
            inv_den = _ptx_rcp_approx(arith.addf(math_d.sqrt(v_new), eps_c))
            p_new = math_d.fma(arith.negf(arith.mulf(lr_val, m_new)), inv_den, ps[k])
            p_out.append(arith.select(nz_list[k], p_new, ps[k]))
            m_out.append(arith.select(nz_list[k], m_new, ms[k]))
            v_out.append(arith.select(nz_list[k], v_new, vs[k]))
        store(*p_out, op_r, b_i64)
        store(*m_out, om_r, b_i64)
        store(*v_out, ov_r, b_i64)
        scf.yield_([])


def _mlir_adam_vec_dense(
    g_r: ir.Value,
    op_r: ir.Value,
    om_r: ir.Value,
    ov_r: ir.Value,
    base_i32: ir.Value,
    e_dim: int,
    vec: int,
    lr_val: ir.Value,
    b1_c: ir.Value,
    omb1_c: ir.Value,
    b2_c: ir.Value,
    omb2_c: ir.Value,
    eps_c: ir.Value,
) -> None:
    """Vectorized 256-bit (Blackwell v8) / 128-bit (Hopper v4) dense SelectiveAdam chunk."""
    assert vec in (4, 8)
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    c_edim = arith.constant(i32, e_dim)
    stream_hint = ".L1::evict_first.L2::256B"

    in_start = arith.cmpi(arith.CmpIPredicate.slt, base_i32, c_edim)
    if_wa = scf.IfOp(_ptx_vote_any(in_start))
    with ir.InsertionPoint(if_wa.then_block):
        if_in = scf.IfOp(in_start)
        with ir.InsertionPoint(if_in.then_block):
            full_vec = arith.cmpi(
                arith.CmpIPredicate.sle,
                arith.addi(base_i32, arith.constant(i32, vec)),
                c_edim,
            )
            if_fv = scf.IfOp(full_vec, has_else=True)
            with ir.InsertionPoint(if_fv.then_block):
                b_i64 = arith.extsi(i64, base_i32)
                load = _ptx_ld_global_v8_f32 if vec == 8 else _ptx_ld_global_v4_f32
                gs = load(g_r, b_i64, cache_hint=stream_hint)
                _mlir_adam_vec(
                    op_r,
                    om_r,
                    ov_r,
                    b_i64,
                    gs,
                    lr_val,
                    b1_c,
                    omb1_c,
                    b2_c,
                    omb2_c,
                    eps_c,
                    stream_hint=stream_hint,
                )
                scf.yield_([])
            with ir.InsertionPoint(if_fv.else_block):
                for k in range(vec):
                    off_k = base_i32 if k == 0 else arith.addi(base_i32, arith.constant(i32, k))
                    if_ak = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, off_k, c_edim))
                    with ir.InsertionPoint(if_ak.then_block):
                        idx_k = arith.index_cast(idx_ty, off_k)
                        gv_k = _ptx_ld_global_cs_f32(g_r, idx_k)
                        _mlir_adam_elem(
                            op_r,
                            om_r,
                            ov_r,
                            idx_k,
                            gv_k,
                            lr_val,
                            b1_c,
                            omb1_c,
                            b2_c,
                            omb2_c,
                            eps_c,
                            cop_cs=True,
                            skip_zero_state=True,
                        )
                        scf.yield_([])
                scf.yield_([])
            scf.yield_([])
        scf.yield_([])


def selective_adam_pallas(
    param: Array,
    param_grad: Array,
    exp_avg: Array,
    exp_avg_sq: Array,
    valid: Array | None,
    lr: float | Array,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[Array, Array, Array]:
    """Run in-place aliased 256-thread Mosaic GPU selective Adam update on a float32 tensor."""
    n_rows = int(param.shape[0])
    n_elems = int(param.size)
    if n_elems == 0:
        return param, exp_avg, exp_avg_sq
    row_dim = n_elems // max(n_rows, 1)
    has_valid = valid is not None
    use_cs = row_dim >= 16
    vec_w = (8 if _is_blackwell() else 4) if (not has_valid and n_elems >= 8) else 1
    valid_arg = (
        jnp.zeros((1,), dtype=jnp.int8) if not has_valid else valid.astype(jnp.int8).reshape(-1)
    )
    lr_arr = jnp.asarray(lr, dtype=jnp.float32).reshape(1)
    b1_py = float(b1)
    b2_py = float(b2)
    om_b1_py = float(1.0 - b1)
    om_b2_py = float(1.0 - b2)
    eps_py = float(eps)
    block = 256
    cta_elems = block * vec_w

    def kernel(p_ref, g_ref, m_ref, v_ref, val_ref, lr_ref, op_ref, om_ref, ov_ref):
        del p_ref, m_ref, v_ref

        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RO,
                _REF_RO,
                _REF_RW,
                _REF_RW,
                _REF_RW,
            ),
            return_type=(),
        )
        def _run(ctx, gr, valr, lrr, opr, omr, ovr):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            if vec_w > 1:
                base_i32 = arith.addi(
                    arith.muli(bid_i32, arith.constant(i32, cta_elems)),
                    arith.muli(tid_i32, arith.constant(i32, vec_w)),
                )
                lr_s = memref_d.load(lrr, [arith.constant(idx_ty, 0)])
                _mlir_adam_vec_dense(
                    gr,
                    opr,
                    omr,
                    ovr,
                    base_i32,
                    n_elems,
                    vec_w,
                    lr_s,
                    arith.constant(f32, b1_py),
                    arith.constant(f32, om_b1_py),
                    arith.constant(f32, b2_py),
                    arith.constant(f32, om_b2_py),
                    arith.constant(f32, eps_py),
                )
                return
            off = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)
            in_b = arith.cmpi(arith.CmpIPredicate.slt, off, arith.constant(i32, n_elems))
            if has_valid:
                if_in = scf.IfOp(in_b, [i1], has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    row = off if row_dim == 1 else arith.divui(off, arith.constant(i32, row_dim))
                    vv = memref_d.load(valr, [arith.index_cast(idx_ty, row)])
                    scf.yield_(
                        [
                            arith.cmpi(
                                arith.CmpIPredicate.ne,
                                arith.extsi(i32, vv),
                                arith.constant(i32, 0),
                            )
                        ]
                    )
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([arith.constant(i1, 0)])
                act = if_in.results[0]
            else:
                act = in_b

            if_wa = scf.IfOp(_ptx_vote_any(act))
            with ir.InsertionPoint(if_wa.then_block):
                if_a = scf.IfOp(act)
                with ir.InsertionPoint(if_a.then_block):
                    off_idx = arith.index_cast(idx_ty, off)
                    gv = (
                        _ptx_ld_global_cs_f32(gr, off_idx)
                        if use_cs
                        else memref_d.load(gr, [off_idx])
                    )
                    lr_s = memref_d.load(lrr, [arith.constant(idx_ty, 0)])
                    _mlir_adam_elem(
                        opr,
                        omr,
                        ovr,
                        off_idx,
                        gv,
                        lr_s,
                        arith.constant(f32, b1_py),
                        arith.constant(f32, om_b1_py),
                        arith.constant(f32, b2_py),
                        arith.constant(f32, om_b2_py),
                        arith.constant(f32, eps_py),
                        cop_cs=use_cs,
                        skip_zero_state=True,
                    )
                    scf.yield_([])
                scf.yield_([])

        _run(g_ref, val_ref, lr_ref, op_ref, om_ref, ov_ref)

    op, om, ov = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
            jax.ShapeDtypeStruct((n_elems,), jnp.float32),
        ),
        grid=(cdiv(n_elems, cta_elems),),
        input_output_aliases={0: 0, 2: 1, 3: 2},
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        param.astype(jnp.float32).reshape(-1),
        param_grad.astype(jnp.float32).reshape(-1),
        exp_avg.astype(jnp.float32).reshape(-1),
        exp_avg_sq.astype(jnp.float32).reshape(-1),
        valid_arg,
        lr_arr,
    )
    return op.reshape(param.shape), om.reshape(exp_avg.shape), ov.reshape(exp_avg_sq.shape)


def selective_adam_fused6_pallas(
    params: tuple[Array, Array, Array, Array, Array, Array],
    grads: tuple[Array, Array, Array, Array, Array, Array],
    exp_avgs: tuple[Array, Array, Array, Array, Array, Array],
    exp_avg_sqs: tuple[Array, Array, Array, Array, Array, Array],
    valid: Array | None,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
]:
    """Fused 6-tensor 256-thread Mosaic GPU SelectiveAdam with warp skip, cs streaming & aliasing."""
    n_rows = int(params[0].shape[0])
    if n_rows == 0:
        return params, exp_avgs, exp_avg_sqs

    active_ids = [i for i in range(6) if int(params[i].size) > 0]
    if not active_ids:
        return params, exp_avgs, exp_avg_sqs

    k_act = len(active_ids)
    shapes = tuple(p.shape for p in params)
    elems_act = tuple(int(params[i].size) for i in active_ids)
    cols_act = tuple(elems_act[s] // n_rows for s in range(k_act))
    has_valid = valid is not None
    block = 256
    bw_vec = 8 if _is_blackwell() else 4
    vecs_act = tuple(bw_vec if (not has_valid and elems_act[s] >= 8) else 1 for s in range(k_act))
    blks_act = tuple(cdiv(elems_act[s], block * vecs_act[s]) for s in range(k_act))
    blk_starts: list[int] = [0]
    for b_cnt in blks_act:
        blk_starts.append(blk_starts[-1] + b_cnt)
    total_blks = blk_starts[-1]

    valid_arg = (
        jnp.zeros((1,), dtype=jnp.int8) if not has_valid else valid.astype(jnp.int8).reshape(-1)
    )
    lrs_arr = jnp.asarray(lrs, dtype=jnp.float32).reshape(6)
    b1_py = float(b1)
    b2_py = float(b2)
    om_b1_py = float(1.0 - b1)
    om_b2_py = float(1.0 - b2)
    eps_py = float(eps)

    def kernel(*refs):
        gs = refs[k_act : 2 * k_act]
        val_ref = refs[4 * k_act]
        lrs_ref = refs[4 * k_act + 1]
        out_base = 4 * k_act + 2
        ops = refs[out_base : out_base + k_act]
        oms = refs[out_base + k_act : out_base + 2 * k_act]
        ovs = refs[out_base + 2 * k_act : out_base + 3 * k_act]

        arg_types = (
            *(_REF_RO,) * k_act,
            _REF_RO,
            _REF_RO,
            *(_REF_RW,) * (3 * k_act),
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_fused6(ctx, *ir_args):
            del ctx
            g_irs = ir_args[:k_act]
            val_ir = ir_args[k_act]
            lrs_ir = ir_args[k_act + 1]
            o_base = k_act + 2
            op_irs = ir_args[o_base : o_base + k_act]
            om_irs = ir_args[o_base + k_act : o_base + 2 * k_act]
            ov_irs = ir_args[o_base + 2 * k_act : o_base + 3 * k_act]

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            c0_i32 = arith.constant(i32, 0)
            c0_i1 = arith.constant(i1, 0)
            b1_c = arith.constant(f32, b1_py)
            omb1_c = arith.constant(f32, om_b1_py)
            b2_c = arith.constant(f32, b2_py)
            omb2_c = arith.constant(f32, om_b2_py)
            eps_c = arith.constant(f32, eps_py)

            def _emit_slot(slot: int) -> None:
                e_dim = elems_act[slot]
                c_dim = cols_act[slot]
                v_w = vecs_act[slot]
                orig_i = active_ids[slot]
                use_cs = c_dim >= 16
                local_pid = (
                    bid_i32
                    if blk_starts[slot] == 0
                    else arith.subi(bid_i32, arith.constant(i32, blk_starts[slot]))
                )
                if v_w > 1:
                    base_i32 = arith.addi(
                        arith.muli(local_pid, arith.constant(i32, block * v_w)),
                        arith.muli(tid_i32, arith.constant(i32, v_w)),
                    )
                    lr_i = memref_d.load(lrs_ir, [arith.constant(idx_ty, orig_i)])
                    _mlir_adam_vec_dense(
                        g_irs[slot],
                        op_irs[slot],
                        om_irs[slot],
                        ov_irs[slot],
                        base_i32,
                        e_dim,
                        v_w,
                        lr_i,
                        b1_c,
                        omb1_c,
                        b2_c,
                        omb2_c,
                        eps_c,
                    )
                    return
                off = arith.addi(arith.muli(local_pid, arith.constant(i32, block)), tid_i32)
                in_b = arith.cmpi(arith.CmpIPredicate.slt, off, arith.constant(i32, e_dim))
                if has_valid:
                    if_in = scf.IfOp(in_b, [i1], has_else=True)
                    with ir.InsertionPoint(if_in.then_block):
                        row = off if c_dim == 1 else arith.divui(off, arith.constant(i32, c_dim))
                        vv = memref_d.load(val_ir, [arith.index_cast(idx_ty, row)])
                        scf.yield_(
                            [arith.cmpi(arith.CmpIPredicate.ne, arith.extsi(i32, vv), c0_i32)]
                        )
                    with ir.InsertionPoint(if_in.else_block):
                        scf.yield_([c0_i1])
                    act = if_in.results[0]
                else:
                    act = in_b

                if_wa = scf.IfOp(_ptx_vote_any(act))
                with ir.InsertionPoint(if_wa.then_block):
                    if_a = scf.IfOp(act)
                    with ir.InsertionPoint(if_a.then_block):
                        off_idx = arith.index_cast(idx_ty, off)
                        gv = (
                            _ptx_ld_global_cs_f32(g_irs[slot], off_idx)
                            if use_cs
                            else memref_d.load(g_irs[slot], [off_idx])
                        )
                        lr_i = memref_d.load(lrs_ir, [arith.constant(idx_ty, orig_i)])
                        _mlir_adam_elem(
                            op_irs[slot],
                            om_irs[slot],
                            ov_irs[slot],
                            off_idx,
                            gv,
                            lr_i,
                            b1_c,
                            omb1_c,
                            b2_c,
                            omb2_c,
                            eps_c,
                            cop_cs=use_cs,
                            skip_zero_state=True,
                        )
                        scf.yield_([])
                    scf.yield_([])

            def _emit_dispatch(lo: int, hi: int) -> None:
                if lo + 1 == hi:
                    _emit_slot(lo)
                    return
                mid = (lo + hi) // 2
                if_lt = scf.IfOp(
                    arith.cmpi(
                        arith.CmpIPredicate.slt, bid_i32, arith.constant(i32, blk_starts[mid])
                    ),
                    has_else=True,
                )
                with ir.InsertionPoint(if_lt.then_block):
                    _emit_dispatch(lo, mid)
                    scf.yield_([])
                with ir.InsertionPoint(if_lt.else_block):
                    _emit_dispatch(mid, hi)
                    scf.yield_([])

            _emit_dispatch(0, k_act)

        _run_fused6(*gs, val_ref, lrs_ref, *ops, *oms, *ovs)

    out_specs = tuple(
        jax.ShapeDtypeStruct((elems_act[s],), jnp.float32) for _ in range(3) for s in range(k_act)
    )
    aliases: dict[int, int] = {}
    for s in range(k_act):
        aliases[s] = s
        aliases[2 * k_act + s] = k_act + s
        aliases[3 * k_act + s] = 2 * k_act + s

    outs = mgpu_call(
        kernel,
        out_shape=out_specs,
        grid=(total_blks,),
        input_output_aliases=aliases,
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        *(params[i].astype(jnp.float32).reshape(-1) for i in active_ids),
        *(grads[i].astype(jnp.float32).reshape(-1) for i in active_ids),
        *(exp_avgs[i].astype(jnp.float32).reshape(-1) for i in active_ids),
        *(exp_avg_sqs[i].astype(jnp.float32).reshape(-1) for i in active_ids),
        valid_arg,
        lrs_arr,
    )
    new_p = list(params)
    new_m = list(exp_avgs)
    new_v = list(exp_avg_sqs)
    for s, orig_i in enumerate(active_ids):
        new_p[orig_i] = outs[s].reshape(shapes[orig_i])
        new_m[orig_i] = outs[k_act + s].reshape(shapes[orig_i])
        new_v[orig_i] = outs[2 * k_act + s].reshape(shapes[orig_i])
    return (
        tuple(new_p),  # type: ignore[return-value]
        tuple(new_m),  # type: ignore[return-value]
        tuple(new_v),  # type: ignore[return-value]
    )


def prep_scales_opacities_pallas(scales_raw: Array, opacities_raw: Array) -> tuple[Array, Array]:
    """Compute ``(exp(scales_raw), sigmoid(opacities_raw))`` via vectorized v4 Mosaic GPU."""
    n_rows = int(opacities_raw.size)
    if n_rows == 0:
        return jnp.exp(scales_raw), jax.nn.sigmoid(opacities_raw)

    sc_flat = (
        scales_raw if scales_raw.dtype == jnp.float32 else scales_raw.astype(jnp.float32)
    ).reshape(-1)
    op_flat = (
        opacities_raw if opacities_raw.dtype == jnp.float32 else opacities_raw.astype(jnp.float32)
    ).reshape(-1)
    n_sc = n_rows * 3
    block = 256

    def kernel(sc_ref, op_ref, osc_ref, oop_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RO,
                _REF_WO,
                _REF_WO,
            ),
            return_type=(),
        )
        def _run_prep(ctx, scr, opr, oscr, oopr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            base_i32 = arith.shli(
                arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32),
                arith.constant(i32, 2),
            )
            c_nsc = arith.constant(i32, n_sc)
            c_nr = arith.constant(i32, n_rows)
            c4_i32 = arith.constant(i32, 4)

            if_sc4 = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.sle, arith.addi(base_i32, c4_i32), c_nsc),
                has_else=True,
            )
            with ir.InsertionPoint(if_sc4.then_block):
                b64 = arith.extsi(i64, base_i32)
                s0, s1, s2, s3 = _ptx_ld_global_v4_f32(scr, b64)
                _ptx_st_global_v4_f32(
                    math_d.exp(s0), math_d.exp(s1), math_d.exp(s2), math_d.exp(s3), oscr, b64
                )
                scf.yield_([])
            with ir.InsertionPoint(if_sc4.else_block):
                for k in range(4):
                    gi = base_i32 if k == 0 else arith.addi(base_i32, arith.constant(i32, k))
                    if_k = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, gi, c_nsc))
                    with ir.InsertionPoint(if_k.then_block):
                        g_idx = arith.index_cast(idx_ty, gi)
                        memref_d.store(math_d.exp(memref_d.load(scr, [g_idx])), oscr, [g_idx])
                        scf.yield_([])
                scf.yield_([])

            if_op4 = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.sle, arith.addi(base_i32, c4_i32), c_nr),
                has_else=True,
            )
            with ir.InsertionPoint(if_op4.then_block):
                b64 = arith.extsi(i64, base_i32)
                o0, o1, o2, o3 = _ptx_ld_global_v4_f32(opr, b64)
                _ptx_st_global_v4_f32(
                    _mlir_sigmoid(o0),
                    _mlir_sigmoid(o1),
                    _mlir_sigmoid(o2),
                    _mlir_sigmoid(o3),
                    oopr,
                    b64,
                )
                scf.yield_([])
            with ir.InsertionPoint(if_op4.else_block):
                for k in range(4):
                    gi = base_i32 if k == 0 else arith.addi(base_i32, arith.constant(i32, k))
                    if_k = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, gi, c_nr))
                    with ir.InsertionPoint(if_k.then_block):
                        g_idx = arith.index_cast(idx_ty, gi)
                        memref_d.store(_mlir_sigmoid(memref_d.load(opr, [g_idx])), oopr, [g_idx])
                        scf.yield_([])
                scf.yield_([])

        _run_prep(sc_ref, op_ref, osc_ref, oop_ref)

    osc, oop = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_sc,), jnp.float32),
            jax.ShapeDtypeStruct((n_rows,), jnp.float32),
        ),
        grid=(cdiv(n_sc, block * 4),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(sc_flat, op_flat)
    return osc.reshape(scales_raw.shape), oop.reshape(opacities_raw.shape)


def selective_adam_trainer_tail_pallas(
    params: tuple[Array, Array, Array, Array, Array, Array],
    grads: tuple[Array, Array, Array, Array, Array, Array],
    exp_avgs: tuple[Array, Array, Array, Array, Array, Array],
    exp_avg_sqs: tuple[Array, Array, Array, Array, Array, Array],
    *,
    scales_act: Array | None,
    opacities_act: Array | None,
    radii: Array,
    o_cam_plus: Array,
    raw_2d: Array,
    grad2d: Array,
    count: Array,
    radii_stat: Array,
    n_active: Array,
    lrs: Array,
    sh_degree: int,
    b1: float,
    b2: float,
    eps: float,
    scale_x: float,
    scale_y: float,
    inv_max_wh: float,
    apply_exp_sigmoid: bool = True,
    fuse_shN: bool = True,
    fuse_stats: bool = True,
    need_radii_stat: bool = False,
    is_bucketed: bool = False,
    g_means_extra: Array | None = None,
    sh_colors: Array | None = None,
    sh_grad_masked: bool = False,
    projection_updated: bool = False,
    dense_scales: bool = False,
    dense_opacities: bool = False,
    scale_reg: float = 0.0,
    opacity_reg: float = 0.0,
    active_sh_degree: Array | None = None,
    sr_seed: Array | None = None,
    shn_v_thr: Array | None = None,
    vis_words: Array | None = None,
) -> tuple[
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    Array,
    Array,
    Array,
]:
    """Single-launch 256-thread Mosaic GPU trainer tail with fused SH bwd & compacted shN.

    With ``apply_exp_sigmoid``, use the supplied activations for the chain rule. When the
    projection fused their computation, ``None`` recomputes them from the pre-update values.
    For deferred SH, supply either the clamped ``sh_colors`` or ``sh_grad_masked=True``
    when the rasterizer already applied the clamp derivative to the RGB gradient.
    With ``projection_updated``, forward the updated quaternions, log-scales and
    moments unchanged; only opacity remains in the first pass.
    ``vis_words`` (one ``int32`` per 32 rows, bit ``j`` = ``radii[32 * w + j] > 0``) replaces
    the radii read when ``need_radii_stat`` is off.
    """
    n_rows = int(params[0].shape[0])
    if n_rows == 0:
        return params, exp_avgs, exp_avg_sqs, grad2d, count, radii_stat
    use_words = bool(
        vis_words is not None and not need_radii_stat and int(vis_words.size) == -(-n_rows // 32)
    )

    shapes = tuple(p.shape for p in params)
    d_shN = int(params[5].size) // max(n_rows, 1)
    has_shN = d_shN > 0
    m5_is_bf16 = has_shN and exp_avgs[5].dtype == jnp.bfloat16
    v5_is_bf16 = has_shN and exp_avg_sqs[5].dtype == jnp.bfloat16
    shn_row_v = bool(
        has_shN
        and m5_is_bf16
        and exp_avg_sqs[5].dtype == jnp.float32
        and int(exp_avg_sqs[5].size) == n_rows
        and d_shN > 1
    )
    shn_rms_row = bool(
        has_shN
        and int(exp_avgs[5].size) == 0
        and exp_avg_sqs[5].dtype == jnp.float32
        and int(exp_avg_sqs[5].size) == n_rows
        and d_shN > 1
    )
    shn_any_row_v = bool(shn_row_v or shn_rms_row)
    has_shn_v_thr = bool(shn_v_thr is not None and shn_any_row_v and fuse_shN and has_shN)
    if m5_is_bf16 != v5_is_bf16 and not shn_row_v:
        raise ValueError(
            "shN exp_avgs and exp_avg_sqs must share dtype (both float32 or both bfloat16), "
            "or use bfloat16/empty exp_avg with row-wise float32 exp_avg_sq"
        )
    if shn_any_row_v and not fuse_shN:
        raise ValueError("row-wise float32 exp_avg_sq for shN requires fuse_shN=True")
    shn_bf16 = bool(m5_is_bf16 and v5_is_bf16)
    shn_m_bf16 = bool(shn_bf16 or shn_row_v)
    num_shn_bands = d_shN // 3
    active_bands = min((sh_degree + 1) ** 2 - 1, num_shn_bands)
    active_elems = active_bands * 3
    bv_stride = active_bands | 1
    c_stride = active_elems | 1
    need_shn_recon = bool(fuse_shN and has_shN and active_bands > 0)
    has_dyn_sh = bool(active_sh_degree is not None and need_shn_recon)
    load_sh_colors = sh_colors is not None
    fuse_sh_bwd = load_sh_colors or sh_grad_masked
    need_dir_grad = bool(fuse_sh_bwd and need_shn_recon)
    has_means_extra = g_means_extra is not None
    load_scales = apply_exp_sigmoid and scales_act is not None and not projection_updated
    load_opacities = apply_exp_sigmoid and opacities_act is not None
    scale_reg_py = float(scale_reg)
    opacity_reg_py = float(opacity_reg)
    has_dense_reg = bool(
        dense_scales or dense_opacities or scale_reg_py > 0.0 or opacity_reg_py > 0.0
    )
    rows_per_cta = 32
    # On Blackwell's large L2, scalar streaming (evict-first) on 180B shN rows
    # thrashes shared cache-line sectors across neighboring visible rows at scale.
    use_shn_cs = (not _is_blackwell()) or n_rows <= _SHN_CS_MAX_ROWS_BLACKWELL
    cache_means = not use_shn_cs and d_shN == 45 and not (shn_bf16 or shn_any_row_v)

    # Phase 4 (fused SH bwd) updates the means of the CTA's rows on warp 0 alone. Warps 5..7
    # (96 threads) are idle in Pass 2, so they stage those 96 elements' gradient (+ extra
    # gradient), moments and parameter in SMEM: [g0 | gm_ex? | m | v | p], 96 floats each.
    mpre_n = rows_per_cta * 3
    mpre_fields = 5 if has_means_extra else 4

    b1_py = float(b1)
    b2_py = float(b2)
    om_b1_py = float(1.0 - b1)
    om_b2_py = float(1.0 - b2)
    eps_py = float(eps)

    def kernel(*refs):
        gs = [refs[4 * k + 1] for k in range(6)]
        sa_ref, oa_ref, rad_ref, ocp_ref, raw2d_ref = (
            refs[24],
            refs[25],
            refs[26],
            refs[27],
            refs[28],
        )
        n_act_ref, lrs_ref, gm_extra_ref, sh_col_ref = refs[32], refs[33], refs[34], refs[35]
        out_base = 36
        ops = [refs[out_base + 3 * k] for k in range(5)]
        oms = [refs[out_base + 3 * k + 1] for k in range(5)]
        ovs = [refs[out_base + 3 * k + 2] for k in range(5)]
        cur = out_base + 15
        if has_shN:
            if shn_rms_row:
                op_shn, om_shn, ov_shn = refs[cur], None, refs[cur + 1]
                cur += 2
            else:
                op_shn, om_shn, ov_shn = refs[cur], refs[cur + 1], refs[cur + 2]
                cur += 3
        else:
            op_shn = om_shn = ov_shn = None
        if fuse_stats:
            og2d_ref, ocnt_ref = refs[cur], refs[cur + 1]
            cur += 2
            orstat_ref = refs[cur] if need_radii_stat else None
            if need_radii_stat:
                cur += 1
        else:
            og2d_ref = ocnt_ref = orstat_ref = None
        s_rows_ref = None
        if not use_words:
            s_rows_ref = refs[cur]
            cur += 1
        need_s_meta = (not use_words) or need_shn_recon
        s_meta_ref = None
        if need_s_meta:
            s_meta_ref = refs[cur]
            cur += 1
        s_means_ref = s_vo_ref = s_bv_ref = s_dir_ref = s_c_ref = s_mpre_ref = s_vden_ref = None
        if need_shn_recon:
            s_vo_ref, s_bv_ref = refs[cur], refs[cur + 1]
            cur += 2
            if need_dir_grad:
                s_dir_ref, s_c_ref, s_mpre_ref = refs[cur], refs[cur + 1], refs[cur + 2]
                cur += 3
            else:
                s_means_ref = refs[cur]
                cur += 1
        if shn_any_row_v:
            s_vden_ref = refs[cur]
            cur += 1

        active_refs: list[Any] = []
        active_ref_types: list[Any] = []
        ridx: dict[str, int] = {}

        def _add_ref(name: str, ref: Any, *, writable: bool = False) -> None:
            ridx[name] = len(active_refs)
            active_refs.append(ref)
            active_ref_types.append(_REF_RW if writable else _REF_RO)

        for k in range(5):
            if projection_updated and k in (1, 2):
                continue
            _add_ref(f"g{k}", gs[k], writable=False)
            _add_ref(f"op{k}", ops[k], writable=True)
            _add_ref(f"om{k}", oms[k], writable=True)
            _add_ref(f"ov{k}", ovs[k], writable=True)
        _add_ref("rad", rad_ref, writable=False)
        _add_ref("lrs", lrs_ref, writable=False)
        if not use_words:
            _add_ref("s_rows", s_rows_ref, writable=True)
        if need_s_meta:
            _add_ref("s_meta", s_meta_ref, writable=True)
        if load_scales:
            _add_ref("sa", sa_ref, writable=False)
        if load_opacities:
            _add_ref("oa", oa_ref, writable=False)
        if fuse_stats:
            _add_ref("raw2d", raw2d_ref, writable=False)
            _add_ref("og2d", og2d_ref, writable=True)
            _add_ref("ocnt", ocnt_ref, writable=True)
            if need_radii_stat:
                _add_ref("orstat", orstat_ref, writable=True)
        if is_bucketed or has_dyn_sh or shn_bf16 or has_shn_v_thr:
            _add_ref("n_act", n_act_ref, writable=False)
        if has_means_extra:
            _add_ref("gm_ex", gm_extra_ref, writable=False)
        if load_sh_colors:
            _add_ref("sh_col", sh_col_ref, writable=False)
        if has_shN:
            _add_ref("op5", op_shn, writable=True)
            if not shn_rms_row:
                _add_ref("om5", om_shn, writable=True)
            _add_ref("ov5", ov_shn, writable=True)
            if not fuse_shN:
                _add_ref("g5", gs[5], writable=False)
            if need_shn_recon:
                _add_ref("ocp", ocp_ref, writable=False)
                _add_ref("s_vo", s_vo_ref, writable=True)
                _add_ref("s_bv", s_bv_ref, writable=True)
                if need_dir_grad:
                    _add_ref("s_dir", s_dir_ref, writable=True)
                    _add_ref("s_c", s_c_ref, writable=True)
                    _add_ref("s_mpre", s_mpre_ref, writable=True)
                else:
                    _add_ref("s_means", s_means_ref, writable=True)
            if shn_any_row_v:
                _add_ref("s_vden", s_vden_ref, writable=True)

        @plgpu.inline_mgpu(arg_types=tuple(active_ref_types), return_type=())
        def _tail_mgpu(ctx, *refs_ir):
            del ctx

            def ir_r(name: str) -> ir.Value:
                return refs_ir[ridx[name]]

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            pid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c3_i32 = arith.constant(i32, 3)
            c32_i32 = arith.constant(i32, 32)
            c96_i32 = arith.constant(i32, 96)
            c128_i32 = arith.constant(i32, 128)
            c160_i32 = arith.constant(i32, 160)
            c224_i32 = arith.constant(i32, 224)
            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)
            c4_idx = arith.constant(idx_ty, 4)
            c5_idx = arith.constant(idx_ty, 5)
            c0_f32 = arith.constant(f32, 0.0)
            c1_f32 = arith.constant(f32, 1.0)
            c_eps_n = arith.constant(f32, 1e-24)

            b1_c = arith.constant(f32, b1_py)
            omb1_c = arith.constant(f32, om_b1_py)
            b2_c = arith.constant(f32, b2_py)
            omb2_c = arith.constant(f32, om_b2_py)
            eps_c = arith.constant(f32, eps_py)
            k_sx = arith.constant(f32, float(scale_x))
            k_sy = arith.constant(f32, float(scale_y))
            k_inv_max_wh = arith.constant(f32, float(inv_max_wh))
            k_sh_c0 = arith.constant(f32, float(SH_C0))
            k_inv_sh_c0 = arith.constant(f32, float(_INV_SH_C0))

            g_base_i32 = arith.muli(pid_i32, c32_i32)
            g_base_idx = arith.index_cast(idx_ty, g_base_i32)
            c_n_rows_i32 = arith.constant(i32, n_rows)

            s_rows_r = None if use_words else ir_r("s_rows")
            s_meta_r = ir_r("s_meta") if need_s_meta else None
            lrs_r = ir_r("lrs")

            # Phase 0: build vis_mask, n_act_cta & act_mask.
            # When vis_words is provided, every thread loads the single CTA word directly
            # (uniform broadcast) and empty CTAs exit immediately with ZERO barriers and ZERO s_rows!
            if use_words:
                raw_word = memref_d.load(ir_r("rad"), [arith.index_cast(idx_ty, pid_i32)])
                n_lim = c_n_rows_i32
                if is_bucketed:
                    n_lim = arith.minsi(n_lim, memref_d.load(ir_r("n_act"), [c0_idx]))
                rem_c = arith.maxsi(arith.subi(n_lim, g_base_i32), c0_i32)
                full32 = arith.cmpi(arith.CmpIPredicate.sge, rem_c, c32_i32)
                sh_amt = arith.andi(rem_c, arith.constant(i32, 31))
                part_mask = arith.subi(arith.shli(c1_i32, sh_amt), c1_i32)
                act_mask_all = arith.select(full32, arith.constant(i32, -1), part_mask)
                vis_mask = arith.andi(raw_word, act_mask_all)
                n_act_cta = _ptx_popc(vis_mask)
                act_mask = act_mask_all if has_dense_reg else vis_mask
            else:
                assert s_rows_r is not None and s_meta_r is not None
                # Warp 0 checks radii, builds vis_mask & compacts active row indices.
                if_t32 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
                with ir.InsertionPoint(if_t32.then_block):
                    g_i32 = arith.addi(g_base_i32, tid_i32)
                    in_act = arith.cmpi(arith.CmpIPredicate.slt, g_i32, c_n_rows_i32)
                    if is_bucketed:
                        n_act_v = memref_d.load(ir_r("n_act"), [c0_idx])
                        in_act = arith.andi(
                            in_act, arith.cmpi(arith.CmpIPredicate.slt, g_i32, n_act_v)
                        )
                    if_in = scf.IfOp(in_act, [i1], has_else=True)
                    with ir.InsertionPoint(if_in.then_block):
                        g2_idx = arith.muli(arith.index_cast(idx_ty, g_i32), c2_idx)
                        rx = memref_d.load(ir_r("rad"), [g2_idx])
                        ry = memref_d.load(ir_r("rad"), [arith.addi(g2_idx, c1_idx)])
                        scf.yield_(
                            [
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                                )
                            ]
                        )
                    with ir.InsertionPoint(if_in.else_block):
                        scf.yield_([c0_i1])
                    v_out = if_in.results[0]
                    vmask = _ptx_vote_ballot(v_out)
                    amask = _ptx_vote_ballot(in_act) if has_dense_reg else None
                    below = arith.subi(arith.shli(c1_i32, tid_i32), c1_i32)
                    rank = _ptx_popc(arith.andi(vmask, below))
                    if_vr = scf.IfOp(v_out)
                    with ir.InsertionPoint(if_vr.then_block):
                        memref_d.store(tid_i32, s_rows_r, [arith.index_cast(idx_ty, rank)])
                        scf.yield_([])
                    if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                    with ir.InsertionPoint(if_l0.then_block):
                        memref_d.store(vmask, s_meta_r, [c0_idx])
                        memref_d.store(_ptx_popc(vmask), s_meta_r, [c1_idx])
                        if amask is not None:
                            memref_d.store(amask, s_meta_r, [c3_idx])
                        scf.yield_([])
                    scf.yield_([])
                gpu_d.barrier()

                vis_mask = memref_d.load(s_meta_r, [c0_idx])
                n_act_cta = memref_d.load(s_meta_r, [c1_idx])
                act_mask = memref_d.load(s_meta_r, [c3_idx]) if has_dense_reg else vis_mask

            def _row_visible(row_i32: ir.Value) -> ir.Value:
                return arith.cmpi(
                    arith.CmpIPredicate.ne,
                    arith.andi(arith.shrui(vis_mask, row_i32), c1_i32),
                    c0_i32,
                )

            def _row_active(row_i32: ir.Value) -> ir.Value:
                return arith.cmpi(
                    arith.CmpIPredicate.ne,
                    arith.andi(arith.shrui(act_mask, row_i32), c1_i32),
                    c0_i32,
                )

            def _load_sh_grad(idx: ir.Value) -> ir.Value:
                grad = memref_d.load(ir_r("g4"), [idx])
                if load_sh_colors:
                    color = memref_d.load(ir_r("sh_col"), [idx])
                    grad = arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, color, c0_f32), grad, c0_f32
                    )
                return grad

            def _emit_opacity() -> None:
                r_o = arith.subi(tid_i32, c224_i32)
                if_vo_p = scf.IfOp(
                    _row_active(r_o)
                    if (dense_opacities or opacity_reg_py > 0.0)
                    else _row_visible(r_o)
                )
                with ir.InsertionPoint(if_vo_p.then_block):
                    idx_o = arith.addi(g_base_idx, arith.index_cast(idx_ty, r_o))
                    gv_o = memref_d.load(ir_r("g3"), [idx_o])
                    if opacity_reg_py > 0.0:
                        n_eff_o = (
                            arith.sitofp(f32, memref_d.load(ir_r("n_act"), [c0_idx]))
                            if is_bucketed
                            else arith.constant(f32, float(n_rows))
                        )
                        denom_o = arith.maximumf(n_eff_o, c1_f32)
                        gv_o = arith.addf(
                            gv_o,
                            arith.mulf(
                                arith.constant(f32, opacity_reg_py),
                                _ptx_rcp_approx(denom_o),
                            ),
                        )
                    pv_o = memref_d.load(ir_r("op3"), [idx_o])
                    if apply_exp_sigmoid:
                        oa_v = (
                            memref_d.load(ir_r("oa"), [idx_o])
                            if load_opacities
                            else _mlir_sigmoid(pv_o)
                        )
                        gv_o = arith.mulf(gv_o, arith.mulf(oa_v, arith.subf(c1_f32, oa_v)))
                    _mlir_adam_elem(
                        ir_r("op3"),
                        ir_r("om3"),
                        ir_r("ov3"),
                        idx_o,
                        gv_o,
                        memref_d.load(lrs_r, [c3_idx]),
                        b1_c,
                        omb1_c,
                        b2_c,
                        omb2_c,
                        eps_c,
                        skip_zero_state=True,
                        pv_pre_val=pv_o,
                    )
                    scf.yield_([])

            def _emit_pass1(base_3_v: ir.Value, base_4_v: ir.Value) -> None:
                if projection_updated:
                    if_op = scf.IfOp(arith.cmpi(arith.CmpIPredicate.uge, tid_i32, c224_i32))
                    with ir.InsertionPoint(if_op.then_block):
                        _emit_opacity()
                        scf.yield_([])
                    return
                # Parallel Pass 1 (ALL 256 threads busy!):
                #   quats (0..127) + scales (128..223) + opacities (224..255)
                if_p1_q = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c128_i32), has_else=True
                )
                with ir.InsertionPoint(if_p1_q.then_block):
                    r_q = arith.shrui(tid_i32, arith.constant(i32, 2))
                    if_vq = scf.IfOp(_row_visible(r_q))
                    with ir.InsertionPoint(if_vq.then_block):
                        idx_q = arith.addi(base_4_v, tid)
                        _mlir_adam_elem(
                            ir_r("op2"),
                            ir_r("om2"),
                            ir_r("ov2"),
                            idx_q,
                            memref_d.load(ir_r("g2"), [idx_q]),
                            memref_d.load(lrs_r, [c2_idx]),
                            b1_c,
                            omb1_c,
                            b2_c,
                            omb2_c,
                            eps_c,
                            skip_zero_state=True,
                            hoist_p=True,
                        )
                        scf.yield_([])
                    scf.yield_([])
                with ir.InsertionPoint(if_p1_q.else_block):
                    if_p1_s = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c224_i32), has_else=True
                    )
                    with ir.InsertionPoint(if_p1_s.then_block):
                        loc_s = arith.subi(tid_i32, c128_i32)
                        r_s = arith.divui(loc_s, c3_i32)
                        if_vs_p = scf.IfOp(
                            _row_active(r_s)
                            if (dense_scales or scale_reg_py > 0.0)
                            else _row_visible(r_s)
                        )
                        with ir.InsertionPoint(if_vs_p.then_block):
                            idx_s = arith.addi(base_3_v, arith.index_cast(idx_ty, loc_s))
                            gv_s = memref_d.load(ir_r("g1"), [idx_s])
                            if scale_reg_py > 0.0:
                                n_eff_s = (
                                    arith.sitofp(f32, memref_d.load(ir_r("n_act"), [c0_idx]))
                                    if is_bucketed
                                    else arith.constant(f32, float(n_rows))
                                )
                                denom_s = arith.maximumf(
                                    arith.mulf(arith.constant(f32, 3.0), n_eff_s), c1_f32
                                )
                                gv_s = arith.addf(
                                    gv_s,
                                    arith.mulf(
                                        arith.constant(f32, scale_reg_py), _ptx_rcp_approx(denom_s)
                                    ),
                                )
                            pv_s = memref_d.load(ir_r("op1"), [idx_s])
                            if apply_exp_sigmoid:
                                sa_v = (
                                    memref_d.load(ir_r("sa"), [idx_s])
                                    if load_scales
                                    else math_d.exp(pv_s)
                                )
                                gv_s = arith.mulf(gv_s, sa_v)
                            _mlir_adam_elem(
                                ir_r("op1"),
                                ir_r("om1"),
                                ir_r("ov1"),
                                idx_s,
                                gv_s,
                                memref_d.load(lrs_r, [c1_idx]),
                                b1_c,
                                omb1_c,
                                b2_c,
                                omb2_c,
                                eps_c,
                                skip_zero_state=True,
                                pv_pre_val=pv_s,
                            )
                            scf.yield_([])
                        scf.yield_([])
                    with ir.InsertionPoint(if_p1_s.else_block):
                        _emit_opacity()
                        scf.yield_([])
                    scf.yield_([])

            if has_dense_reg:
                if_act_outer = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, act_mask, c0_i32))
                with ir.InsertionPoint(if_act_outer.then_block):
                    _emit_pass1(arith.muli(g_base_idx, c3_idx), arith.muli(g_base_idx, c4_idx))
                    scf.yield_([])

            if_any = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, vis_mask, c0_i32))
            with ir.InsertionPoint(if_any.then_block):
                base_3 = arith.muli(g_base_idx, c3_idx)
                if not has_dense_reg:
                    _emit_pass1(base_3, arith.muli(g_base_idx, c4_idx))

                # Parallel Pass 2 (NO barrier needed after Pass 1!):
                #   - tid 0..95:   sh0 Adam (+ clamp & store s_vo)
                #   - tid 96..127: DefaultStrategy stats (hidden in parallel!)
                #   - tid 128..159 (if need_dir_grad): Warp 4 computes s_bv, s_dir & hvo_mask in parallel!
                #   - tid 128..223 (if not need_dir_grad): means Adam (+ store s_means if need_shn_recon)
                if_p2_0 = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c96_i32), has_else=True
                )
                with ir.InsertionPoint(if_p2_0.then_block):
                    r_0 = arith.divui(tid_i32, c3_i32)
                    if_v0 = scf.IfOp(_row_visible(r_0))
                    with ir.InsertionPoint(if_v0.then_block):
                        idx_0 = arith.addi(base_3, tid)
                        gv_0 = _load_sh_grad(idx_0)
                        if fuse_sh_bwd:
                            if need_shn_recon:
                                memref_d.store(gv_0, ir_r("s_vo"), [tid])
                            gv_0 = arith.mulf(gv_0, k_sh_c0)
                        elif need_shn_recon:
                            memref_d.store(arith.mulf(gv_0, k_inv_sh_c0), ir_r("s_vo"), [tid])
                        _mlir_adam_elem(
                            ir_r("op4"),
                            ir_r("om4"),
                            ir_r("ov4"),
                            idx_0,
                            gv_0,
                            memref_d.load(lrs_r, [c4_idx]),
                            b1_c,
                            omb1_c,
                            b2_c,
                            omb2_c,
                            eps_c,
                            skip_zero_state=True,
                            hoist_p=True,
                        )
                        scf.yield_([])
                    scf.yield_([])
                with ir.InsertionPoint(if_p2_0.else_block):
                    if_p2_st = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c128_i32), has_else=True
                    )
                    with ir.InsertionPoint(if_p2_st.then_block):
                        if fuse_stats:
                            r_st = arith.subi(tid_i32, c96_i32)
                            if_vst = scf.IfOp(_row_visible(r_st))
                            with ir.InsertionPoint(if_vst.then_block):
                                g_idx = arith.addi(g_base_idx, arith.index_cast(idx_ty, r_st))
                                g2_idx = arith.muli(g_idx, c2_idx)
                                r2_r = ir_r("raw2d")
                                g2d_r = ir_r("og2d")
                                cnt_r = ir_r("ocnt")
                                gx = arith.mulf(memref_d.load(r2_r, [g2_idx]), k_sx)
                                gy = arith.mulf(
                                    memref_d.load(r2_r, [arith.addi(g2_idx, c1_idx)]), k_sy
                                )
                                gnorm = math_d.sqrt(math_d.fma(gy, gy, arith.mulf(gx, gx)))
                                memref_d.store(
                                    arith.addf(memref_d.load(g2d_r, [g_idx]), gnorm),
                                    g2d_r,
                                    [g_idx],
                                )
                                memref_d.store(
                                    arith.addf(memref_d.load(cnt_r, [g_idx]), c1_f32),
                                    cnt_r,
                                    [g_idx],
                                )
                                if need_radii_stat:
                                    rst_r = ir_r("orstat")
                                    rx = memref_d.load(ir_r("rad"), [g2_idx])
                                    ry = memref_d.load(ir_r("rad"), [arith.addi(g2_idx, c1_idx)])
                                    rmax_f = arith.mulf(
                                        arith.sitofp(f32, arith.maxsi(rx, ry)), k_inv_max_wh
                                    )
                                    memref_d.store(
                                        arith.maximumf(memref_d.load(rst_r, [g_idx]), rmax_f),
                                        rst_r,
                                        [g_idx],
                                    )
                                scf.yield_([])
                        scf.yield_([])
                    with ir.InsertionPoint(if_p2_st.else_block):
                        if need_dir_grad:
                            # Warp 4 (tid 128..159) evaluates SH bases & s_dir in parallel with sh0/stats!
                            # op0 (means) is read-only here because means Adam runs in Pass 4.
                            if_w4 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c160_i32),
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_w4.then_block):
                                lane_r = arith.subi(tid_i32, c128_i32)
                                lane_r_idx = arith.index_cast(idx_ty, lane_r)
                                if_v4 = scf.IfOp(_row_visible(lane_r), [i1], has_else=True)
                                with ir.InsertionPoint(if_v4.then_block):
                                    row3_g = arith.addi(base_3, arith.muli(lane_r_idx, c3_idx))
                                    nz_vo = c0_i1
                                    for d_i in range(3):
                                        off_d = (
                                            row3_g
                                            if d_i == 0
                                            else arith.addi(row3_g, arith.constant(idx_ty, d_i))
                                        )
                                        vo_d = _load_sh_grad(off_d)
                                        nz_vo = arith.ori(
                                            nz_vo, arith.cmpf(arith.CmpFPredicate.UNE, vo_d, c0_f32)
                                        )
                                    scf.yield_([nz_vo])
                                with ir.InsertionPoint(if_v4.else_block):
                                    scf.yield_([c0_i1])
                                has_vo_r = if_v4.results[0]
                                hvo_m = _ptx_vote_ballot(has_vo_r)
                                if_l0_4 = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.eq, lane_r, c0_i32)
                                )
                                with ir.InsertionPoint(if_l0_4.then_block):
                                    memref_d.store(hvo_m, s_meta_r, [c2_idx])
                                    scf.yield_([])
                                if_hvo4 = scf.IfOp(has_vo_r)
                                with ir.InsertionPoint(if_hvo4.then_block):
                                    ocp_r = ir_r("ocp")
                                    op0_r = ir_r("op0")
                                    row3_g = arith.addi(base_3, arith.muli(lane_r_idx, c3_idx))
                                    dx = arith.addf(
                                        memref_d.load(op0_r, [row3_g]),
                                        memref_d.load(ocp_r, [c0_idx]),
                                    )
                                    dy = arith.addf(
                                        memref_d.load(op0_r, [arith.addi(row3_g, c1_idx)]),
                                        memref_d.load(ocp_r, [c1_idx]),
                                    )
                                    dz = arith.addf(
                                        memref_d.load(op0_r, [arith.addi(row3_g, c2_idx)]),
                                        memref_d.load(ocp_r, [c2_idx]),
                                    )
                                    r2 = math_d.fma(dz, dz, math_d.fma(dy, dy, arith.mulf(dx, dx)))
                                    ok_n = arith.cmpf(arith.CmpFPredicate.OGT, r2, c_eps_n)
                                    inv_n = arith.select(
                                        ok_n,
                                        _ptx_rsqrt_approx(arith.select(ok_n, r2, c_eps_n)),
                                        c0_f32,
                                    )
                                    x = arith.mulf(dx, inv_n)
                                    y = arith.mulf(dy, inv_n)
                                    z = arith.mulf(dz, inv_n)
                                    bv = _mlir_sh_bases_eval(x, y, z, sh_degree)
                                    s_bv_r = ir_r("s_bv")
                                    bv_row_base = arith.muli(
                                        lane_r_idx, arith.constant(idx_ty, bv_stride)
                                    )
                                    for k_b in range(1, active_bands + 1):
                                        sm_off = (
                                            bv_row_base
                                            if k_b == 1
                                            else arith.addi(
                                                bv_row_base, arith.constant(idx_ty, k_b - 1)
                                            )
                                        )
                                        memref_d.store(bv[k_b], s_bv_r, [sm_off])
                                    s_dir_r = ir_r("s_dir")
                                    d_base = arith.muli(lane_r_idx, c4_idx)
                                    memref_d.store(x, s_dir_r, [d_base])
                                    memref_d.store(y, s_dir_r, [arith.addi(d_base, c1_idx)])
                                    memref_d.store(z, s_dir_r, [arith.addi(d_base, c2_idx)])
                                    memref_d.store(inv_n, s_dir_r, [arith.addi(d_base, c3_idx)])
                                    scf.yield_([])
                                scf.yield_([])
                            with ir.InsertionPoint(if_w4.else_block):
                                # Warps 5..7 (tid 160..255): stage the means gradient, moments and
                                # parameter of element (tid - 160) for Phase 4, which then reads them
                                # from SMEM instead of waiting on global memory on warp 0 alone. The
                                # barrier before Phase 3 orders these SMEM writes before Phase 4 reads.
                                loc_p = arith.subi(tid_i32, c160_i32)
                                if_vp = scf.IfOp(_row_visible(arith.divui(loc_p, c3_i32)))
                                with ir.InsertionPoint(if_vp.then_block):
                                    loc_p_idx = arith.index_cast(idx_ty, loc_p)
                                    idx_p = arith.addi(base_3, loc_p_idx)
                                    s_mp_r = ir_r("s_mpre")
                                    mp_srcs = [ir_r("g0")]
                                    if has_means_extra:
                                        mp_srcs.append(ir_r("gm_ex"))
                                    mp_srcs.extend((ir_r("om0"), ir_r("ov0")))
                                    mp_vals = [memref_d.load(r_src, [idx_p]) for r_src in mp_srcs]
                                    # Keep means hot for the next projection and SH pass, not the
                                    # much larger stream of coefficients and Adam moments.
                                    mp_vals.append(
                                        _ptx_ld_global_l2_last_f32(ir_r("op0"), idx_p)
                                        if cache_means
                                        else memref_d.load(ir_r("op0"), [idx_p])
                                    )
                                    for f_i, v_f in enumerate(mp_vals):
                                        mp_off = (
                                            loc_p_idx
                                            if f_i == 0
                                            else arith.addi(
                                                loc_p_idx, arith.constant(idx_ty, f_i * mpre_n)
                                            )
                                        )
                                        memref_d.store(v_f, s_mp_r, [mp_off])
                                    scf.yield_([])
                                scf.yield_([])
                        else:
                            if_p2_m = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c224_i32)
                            )
                            with ir.InsertionPoint(if_p2_m.then_block):
                                loc_m = arith.subi(tid_i32, c128_i32)
                                r_m = arith.divui(loc_m, c3_i32)
                                if_vm = scf.IfOp(_row_visible(r_m))
                                with ir.InsertionPoint(if_vm.then_block):
                                    loc_m_idx = arith.index_cast(idx_ty, loc_m)
                                    idx_m = arith.addi(base_3, loc_m_idx)
                                    gv_m = memref_d.load(ir_r("g0"), [idx_m])
                                    if has_means_extra:
                                        gv_m = arith.addf(
                                            gv_m, memref_d.load(ir_r("gm_ex"), [idx_m])
                                        )
                                    pv_m = _mlir_adam_elem(
                                        ir_r("op0"),
                                        ir_r("om0"),
                                        ir_r("ov0"),
                                        idx_m,
                                        gv_m,
                                        memref_d.load(lrs_r, [c0_idx]),
                                        b1_c,
                                        omb1_c,
                                        b2_c,
                                        omb2_c,
                                        eps_c,
                                        skip_zero_state=True,
                                        need_p_ret=need_shn_recon,
                                        hoist_p=True,
                                    )
                                    if need_shn_recon:
                                        assert pv_m is not None
                                        memref_d.store(pv_m, ir_r("s_means"), [loc_m_idx])
                                    scf.yield_([])
                                scf.yield_([])
                        scf.yield_([])
                    scf.yield_([])

                # Phase 3: Compacted 256-thread streaming shN update over ONLY n_act_cta visible rows!
                hvo_mask = c0_i32
                if has_shN:
                    if need_shn_recon:
                        gpu_d.barrier()
                        if not need_dir_grad:
                            s_mn_r = ir_r("s_means")
                            s_vo_r = ir_r("s_vo")
                            s_bv_r = ir_r("s_bv")
                            ocp_r = ir_r("ocp")
                            if_sh_w = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32)
                            )
                            with ir.InsertionPoint(if_sh_w.then_block):
                                if_vsh = scf.IfOp(_row_visible(tid_i32), [i1], has_else=True)
                                with ir.InsertionPoint(if_vsh.then_block):
                                    row3_idx = arith.muli(tid, c3_idx)
                                    vo0 = memref_d.load(s_vo_r, [row3_idx])
                                    vo1 = memref_d.load(s_vo_r, [arith.addi(row3_idx, c1_idx)])
                                    vo2 = memref_d.load(s_vo_r, [arith.addi(row3_idx, c2_idx)])
                                    scf.yield_(
                                        [
                                            arith.ori(
                                                arith.ori(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.UNE, vo0, c0_f32
                                                    ),
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.UNE, vo1, c0_f32
                                                    ),
                                                ),
                                                arith.cmpf(arith.CmpFPredicate.UNE, vo2, c0_f32),
                                            )
                                        ]
                                    )
                                with ir.InsertionPoint(if_vsh.else_block):
                                    scf.yield_([c0_i1])
                                has_vo_r = if_vsh.results[0]
                                hvo_m = _ptx_vote_ballot(has_vo_r)
                                if_l0_sh = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32)
                                )
                                with ir.InsertionPoint(if_l0_sh.then_block):
                                    memref_d.store(hvo_m, s_meta_r, [c2_idx])
                                    scf.yield_([])
                                if_nz = scf.IfOp(has_vo_r)
                                with ir.InsertionPoint(if_nz.then_block):
                                    row3_idx = arith.muli(tid, c3_idx)
                                    dx = arith.addf(
                                        memref_d.load(s_mn_r, [row3_idx]),
                                        memref_d.load(ocp_r, [c0_idx]),
                                    )
                                    dy = arith.addf(
                                        memref_d.load(s_mn_r, [arith.addi(row3_idx, c1_idx)]),
                                        memref_d.load(ocp_r, [c1_idx]),
                                    )
                                    dz = arith.addf(
                                        memref_d.load(s_mn_r, [arith.addi(row3_idx, c2_idx)]),
                                        memref_d.load(ocp_r, [c2_idx]),
                                    )
                                    r2 = math_d.fma(dz, dz, math_d.fma(dy, dy, arith.mulf(dx, dx)))
                                    ok_n = arith.cmpf(arith.CmpFPredicate.OGT, r2, c_eps_n)
                                    inv_n = arith.select(
                                        ok_n,
                                        _ptx_rsqrt_approx(arith.select(ok_n, r2, c_eps_n)),
                                        c0_f32,
                                    )
                                    bv = _mlir_sh_bases_eval(
                                        arith.mulf(dx, inv_n),
                                        arith.mulf(dy, inv_n),
                                        arith.mulf(dz, inv_n),
                                        sh_degree,
                                    )
                                    bv_row_base = arith.muli(tid, arith.constant(idx_ty, bv_stride))
                                    for k_b in range(1, active_bands + 1):
                                        sm_off = (
                                            bv_row_base
                                            if k_b == 1
                                            else arith.addi(
                                                bv_row_base, arith.constant(idx_ty, k_b - 1)
                                            )
                                        )
                                        memref_d.store(bv[k_b], s_bv_r, [sm_off])
                                    scf.yield_([])
                                scf.yield_([])
                            gpu_d.barrier()
                        hvo_mask = memref_d.load(s_meta_r, [c2_idx])

                    lr_shn = memref_d.load(lrs_r, [c5_idx])
                    c_d_shn_i32 = arith.constant(i32, d_shN)
                    c_d_shn_idx = arith.constant(idx_ty, d_shN)
                    act_elems_cta = arith.muli(n_act_cta, c_d_shn_i32)
                    base_off = arith.muli(g_base_idx, c_d_shn_idx)
                    op5_r = ir_r("op5")
                    om5_r = None if shn_rms_row else ir_r("om5")
                    ov5_r = ir_r("ov5")
                    sr_seed_slot = 2 if has_dyn_sh else 1
                    shn_sr_seed = (
                        memref_d.load(ir_r("n_act"), [arith.constant(idx_ty, sr_seed_slot)])
                        if shn_bf16
                        else None
                    )
                    if has_dyn_sh:
                        adeg_raw = memref_d.load(ir_r("n_act"), [c1_idx])
                        adeg_p1 = arith.addi(arith.maxsi(adeg_raw, c0_i32), c1_i32)
                        abands_dyn = arith.minsi(
                            arith.subi(arith.muli(adeg_p1, adeg_p1), c1_i32),
                            arith.constant(i32, active_bands),
                        )
                        act_elems_lim = arith.muli(abands_dyn, c3_i32)
                    else:
                        abands_dyn = None
                        act_elems_lim = arith.constant(i32, active_elems)

                    if shn_any_row_v:
                        # Exploit rank-1 SH outer product g[b, c] = bv[b] * vo[c] on warp 0 to update
                        # one FP32 second moment per visible Gaussian and broadcast inv_den in SMEM.
                        s_vden_r = ir_r("s_vden")
                        inv_eps_c = _ptx_rcp_approx(eps_c)
                        v_thr_slot = 1 + int(has_dyn_sh) + int(shn_bf16)
                        if_rv_w = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
                        with ir.InsertionPoint(if_rv_w.then_block):
                            v_thr_rv = (
                                arith.bitcast(
                                    f32,
                                    memref_d.load(
                                        ir_r("n_act"), [arith.constant(idx_ty, v_thr_slot)]
                                    ),
                                )
                                if has_shn_v_thr
                                else c0_f32
                            )
                            if_rv_vis = (
                                scf.IfOp(_row_visible(tid_i32), [i1], has_else=True)
                                if has_shn_v_thr
                                else scf.IfOp(_row_visible(tid_i32))
                            )
                            with ir.InsertionPoint(if_rv_vis.then_block):
                                v_idx = arith.addi(g_base_idx, tid)
                                v_old_r = memref_d.load(ov5_r, [v_idx])
                                if need_shn_recon:
                                    s_vo_r2 = ir_r("s_vo")
                                    s_bv_r2 = ir_r("s_bv")
                                    has_vr = arith.cmpi(
                                        arith.CmpIPredicate.ne,
                                        arith.andi(arith.shrui(hvo_mask, tid_i32), c1_i32),
                                        c0_i32,
                                    )
                                    if_mg2 = scf.IfOp(has_vr, [f32], has_else=True)
                                    with ir.InsertionPoint(if_mg2.then_block):
                                        r3_i = arith.muli(tid, c3_idx)
                                        vo0_r = memref_d.load(s_vo_r2, [r3_i])
                                        vo1_r = memref_d.load(s_vo_r2, [arith.addi(r3_i, c1_idx)])
                                        vo2_r = memref_d.load(s_vo_r2, [arith.addi(r3_i, c2_idx)])
                                        vo_sq = math_d.fma(
                                            vo2_r,
                                            vo2_r,
                                            math_d.fma(vo1_r, vo1_r, arith.mulf(vo0_r, vo0_r)),
                                        )
                                        bv_base_r = arith.muli(
                                            tid, arith.constant(idx_ty, bv_stride)
                                        )
                                        bv_sq = c0_f32
                                        for kb_i in range(active_bands):
                                            bv_off_r = (
                                                bv_base_r
                                                if kb_i == 0
                                                else arith.addi(
                                                    bv_base_r, arith.constant(idx_ty, kb_i)
                                                )
                                            )
                                            bv_v = memref_d.load(s_bv_r2, [bv_off_r])
                                            if has_dyn_sh:
                                                assert abands_dyn is not None
                                                bv_v = arith.select(
                                                    arith.cmpi(
                                                        arith.CmpIPredicate.slt,
                                                        arith.constant(i32, kb_i),
                                                        abands_dyn,
                                                    ),
                                                    bv_v,
                                                    c0_f32,
                                                )
                                            bv_sq = (
                                                arith.mulf(bv_v, bv_v)
                                                if kb_i == 0
                                                else math_d.fma(bv_v, bv_v, bv_sq)
                                            )
                                        inv_act_e = (
                                            _ptx_rcp_approx(
                                                arith.sitofp(
                                                    f32, arith.maxsi(act_elems_lim, c1_i32)
                                                )
                                            )
                                            if has_dyn_sh
                                            else arith.constant(
                                                f32, 1.0 / float(max(active_elems, 1))
                                            )
                                        )
                                        scf.yield_(
                                            [arith.mulf(arith.mulf(bv_sq, vo_sq), inv_act_e)]
                                        )
                                    with ir.InsertionPoint(if_mg2.else_block):
                                        scf.yield_([c0_f32])
                                    mean_g2_r = if_mg2.results[0]
                                else:
                                    mean_g2_r = c0_f32
                                nz_vr = arith.ori(
                                    arith.cmpf(arith.CmpFPredicate.UNE, mean_g2_r, c0_f32),
                                    arith.cmpf(arith.CmpFPredicate.UNE, v_old_r, c0_f32),
                                )
                                if_nzv = scf.IfOp(nz_vr, [f32], has_else=True)
                                with ir.InsertionPoint(if_nzv.then_block):
                                    v_new_r = math_d.fma(
                                        omb2_c, mean_g2_r, arith.mulf(b2_c, v_old_r)
                                    )
                                    memref_d.store(v_new_r, ov5_r, [v_idx])
                                    scf.yield_(
                                        [_ptx_rcp_approx(arith.addf(math_d.sqrt(v_new_r), eps_c))]
                                    )
                                with ir.InsertionPoint(if_nzv.else_block):
                                    scf.yield_([inv_eps_c])
                                s_scale_r = (
                                    arith.negf(arith.mulf(lr_shn, if_nzv.results[0]))
                                    if shn_rms_row
                                    else if_nzv.results[0]
                                )
                                memref_d.store(s_scale_r, s_vden_r, [tid])
                                if has_shn_v_thr:
                                    scf.yield_(
                                        [arith.cmpf(arith.CmpFPredicate.OGT, v_old_r, v_thr_rv)]
                                    )
                                else:
                                    scf.yield_([])
                            if has_shn_v_thr:
                                with ir.InsertionPoint(if_rv_vis.else_block):
                                    scf.yield_([c0_i1])
                                g_mask_rv = _ptx_vote_ballot(if_rv_vis.results[0])
                                if_l0_rv = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32)
                                )
                                with ir.InsertionPoint(if_l0_rv.then_block):
                                    memref_d.store(
                                        arith.andi(hvo_mask, g_mask_rv), s_meta_r, [c2_idx]
                                    )
                                    scf.yield_([])
                            scf.yield_([])
                        if not (shn_rms_row and not need_shn_recon):
                            gpu_d.barrier()
                            if has_shn_v_thr and need_shn_recon:
                                hvo_mask = memref_d.load(s_meta_r, [c2_idx])

                    def _emit_rms_store(
                        idx_p: ir.Value,
                        pv_v: ir.Value,
                        gv_v: ir.Value,
                        neg_lr_inv: ir.Value,
                        *,
                        cop_cs: bool,
                    ) -> None:
                        nz_g = arith.cmpf(arith.CmpFPredicate.UNE, gv_v, c0_f32)
                        if_nzg = scf.IfOp(nz_g)
                        with ir.InsertionPoint(if_nzg.then_block):
                            p_new = math_d.fma(gv_v, neg_lr_inv, pv_v)
                            if cop_cs:
                                _ptx_st_global_cs_f32(p_new, op5_r, idx_p)
                            else:
                                memref_d.store(p_new, op5_r, [idx_p])
                            scf.yield_([])

                    def _emit_shn_generic_loop(*, zero_sh: bool = False) -> None:
                        while_op = scf.WhileOp([i32], [tid_i32])
                        before_b = while_op.before.blocks.append(i32)
                        after_b = while_op.after.blocks.append(i32)
                        with ir.InsertionPoint(before_b):
                            k_b = before_b.arguments[0]
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.slt, k_b, act_elems_cta), [k_b]
                            )
                        with ir.InsertionPoint(after_b):
                            k_val = after_b.arguments[0]
                            ai = arith.divui(k_val, c_d_shn_i32)
                            col_n = arith.subi(k_val, arith.muli(ai, c_d_shn_i32))
                            if use_words:
                                r_n = _ptx_fns_b32(vis_mask, arith.addi(ai, c1_i32))
                            else:
                                assert s_rows_r is not None
                                r_n = memref_d.load(s_rows_r, [arith.index_cast(idx_ty, ai)])
                            r_n_idx = arith.index_cast(idx_ty, r_n)
                            col_n_idx = arith.index_cast(idx_ty, col_n)
                            g_idx_n = arith.addi(
                                base_off, arith.addi(arith.muli(r_n_idx, c_d_shn_idx), col_n_idx)
                            )
                            inv_den_n = (
                                memref_d.load(ir_r("s_vden"), [r_n_idx]) if shn_any_row_v else None
                            )
                            if need_shn_recon and not zero_sh:
                                has_v = arith.cmpi(
                                    arith.CmpIPredicate.ne,
                                    arith.andi(arith.shrui(hvo_mask, r_n), c1_i32),
                                    c0_i32,
                                )
                                in_e = arith.cmpi(
                                    arith.CmpIPredicate.slt,
                                    col_n,
                                    act_elems_lim,
                                )
                                stage_elem = arith.andi(has_v, in_e)
                                if shn_rms_row:
                                    # Without a first moment, zero-grad / inactive elements need no read or write.
                                    if_stg = scf.IfOp(stage_elem)
                                    with ir.InsertionPoint(if_stg.then_block):
                                        band_n = arith.divui(col_n, c3_i32)
                                        ch_n = arith.subi(col_n, arith.muli(band_n, c3_i32))
                                        bv_off = arith.addi(
                                            arith.muli(r_n_idx, arith.constant(idx_ty, bv_stride)),
                                            arith.index_cast(idx_ty, band_n),
                                        )
                                        vo_off = arith.addi(
                                            arith.muli(r_n_idx, c3_idx),
                                            arith.index_cast(idx_ty, ch_n),
                                        )
                                        gv_n = arith.mulf(
                                            memref_d.load(ir_r("s_bv"), [bv_off]),
                                            memref_d.load(ir_r("s_vo"), [vo_off]),
                                        )
                                        pv_c = (
                                            _ptx_ld_global_cs_f32(op5_r, g_idx_n)
                                            if use_shn_cs
                                            else memref_d.load(op5_r, [g_idx_n])
                                        )
                                        if need_dir_grad:
                                            sc_off = arith.addi(
                                                arith.muli(
                                                    r_n_idx, arith.constant(idx_ty, c_stride)
                                                ),
                                                col_n_idx,
                                            )
                                            memref_d.store(pv_c, ir_r("s_c"), [sc_off])
                                        assert inv_den_n is not None
                                        _emit_rms_store(
                                            g_idx_n, pv_c, gv_n, inv_den_n, cop_cs=use_shn_cs
                                        )
                                        scf.yield_([])
                                else:
                                    assert om5_r is not None
                                    # All visible rows consume their old moments, even at zero gradient.
                                    # Only staging for the direction derivative depends on stage_elem.
                                    pv_c = (
                                        _ptx_ld_global_cs_f32(op5_r, g_idx_n)
                                        if use_shn_cs
                                        else memref_d.load(op5_r, [g_idx_n])
                                    )
                                    if_gv = scf.IfOp(stage_elem, [f32], has_else=True)
                                    with ir.InsertionPoint(if_gv.then_block):
                                        if need_dir_grad:
                                            sc_off = arith.addi(
                                                arith.muli(
                                                    r_n_idx, arith.constant(idx_ty, c_stride)
                                                ),
                                                col_n_idx,
                                            )
                                            memref_d.store(pv_c, ir_r("s_c"), [sc_off])
                                        band_n = arith.divui(col_n, c3_i32)
                                        ch_n = arith.subi(col_n, arith.muli(band_n, c3_i32))
                                        bv_off = arith.addi(
                                            arith.muli(r_n_idx, arith.constant(idx_ty, bv_stride)),
                                            arith.index_cast(idx_ty, band_n),
                                        )
                                        vo_off = arith.addi(
                                            arith.muli(r_n_idx, c3_idx),
                                            arith.index_cast(idx_ty, ch_n),
                                        )
                                        scf.yield_(
                                            [
                                                arith.mulf(
                                                    memref_d.load(ir_r("s_bv"), [bv_off]),
                                                    memref_d.load(ir_r("s_vo"), [vo_off]),
                                                )
                                            ]
                                        )
                                    with ir.InsertionPoint(if_gv.else_block):
                                        scf.yield_([c0_f32])
                                    _mlir_adam_elem(
                                        op5_r,
                                        om5_r,
                                        ov5_r,
                                        g_idx_n,
                                        if_gv.results[0],
                                        lr_shn,
                                        b1_c,
                                        omb1_c,
                                        b2_c,
                                        omb2_c,
                                        eps_c,
                                        cop_cs=use_shn_cs,
                                        skip_zero_state=True,
                                        pv_pre_val=pv_c,
                                        moment_bf16=shn_bf16,
                                        m_bf16_only=shn_row_v,
                                        inv_den_override=inv_den_n,
                                        v_sr_seed=shn_sr_seed,
                                    )
                            elif not shn_rms_row:
                                assert om5_r is not None
                                gv_n = (
                                    c0_f32
                                    if fuse_shN
                                    else (
                                        _ptx_ld_global_cs_f32(ir_r("g5"), g_idx_n)
                                        if use_shn_cs
                                        else memref_d.load(ir_r("g5"), [g_idx_n])
                                    )
                                )
                                _mlir_adam_elem(
                                    op5_r,
                                    om5_r,
                                    ov5_r,
                                    g_idx_n,
                                    gv_n,
                                    lr_shn,
                                    b1_c,
                                    omb1_c,
                                    b2_c,
                                    omb2_c,
                                    eps_c,
                                    cop_cs=use_shn_cs,
                                    skip_zero_state=True,
                                    hoist_p=not zero_sh,
                                    moment_bf16=shn_bf16,
                                    m_bf16_only=shn_row_v,
                                    inv_den_override=inv_den_n,
                                    v_sr_seed=shn_sr_seed,
                                )
                            scf.yield_([arith.addi(k_val, arith.constant(i32, 256))])

                    def _emit_shn_phase3_body() -> None:
                        if need_shn_recon and d_shN == 45 and active_elems == 45:
                            # Contiguous 32x45 = 1,440-float slab (128B-aligned) dominates after Morton
                            # reordering. Keep 3 coalesced 256-thread waves in flight, using the
                            # same cache policy as partial blocks for FP32 parameters and moments.
                            is_full = arith.cmpi(arith.CmpIPredicate.eq, n_act_cta, c32_i32)
                            if has_dyn_sh:
                                is_full = arith.andi(
                                    is_full,
                                    arith.cmpi(arith.CmpIPredicate.eq, act_elems_lim, c_d_shn_i32),
                                )
                            c_bv_st = arith.constant(idx_ty, bv_stride)
                            c_c_st = arith.constant(idx_ty, c_stride)
                            c_160_i32 = arith.constant(i32, 160)

                            wave_cs = use_shn_cs or shn_m_bf16

                            def _ld_wave_f32(src: ir.Value, idx: ir.Value) -> ir.Value:
                                if wave_cs:
                                    return _ptx_ld_global_cs_f32(src, idx)
                                return memref_d.load(src, [idx])

                            def _ld_wave_state(g_idx: ir.Value) -> list[ir.Value]:
                                assert om5_r is not None
                                vals_w = [
                                    _ld_wave_f32(op5_r, g_idx),
                                    _ptx_ld_global_bf16_as_f32(om5_r, g_idx, cop_cs=True)
                                    if shn_m_bf16
                                    else _ld_wave_f32(om5_r, g_idx),
                                ]
                                if not shn_row_v:
                                    vals_w.append(
                                        _ptx_ld_global_bf16_as_f32(ov5_r, g_idx, cop_cs=True)
                                        if shn_bf16
                                        else _ld_wave_f32(ov5_r, g_idx)
                                    )
                                return vals_w

                            def _emit_wave_batch(waves: tuple[int, ...]) -> None:
                                staged = []
                                for w_i in waves:
                                    k_w = (
                                        tid_i32
                                        if w_i == 0
                                        else arith.addi(tid_i32, arith.constant(i32, w_i * 256))
                                    )
                                    g_w = arith.addi(base_off, arith.index_cast(idx_ty, k_w))
                                    partial = w_i == 5
                                    if shn_rms_row:
                                        r_w = arith.divui(k_w, c_d_shn_i32)
                                        has_vw = arith.cmpi(
                                            arith.CmpIPredicate.ne,
                                            arith.andi(arith.shrui(hvo_mask, r_w), c1_i32),
                                            c0_i32,
                                        )
                                        in_w = (
                                            arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.slt, tid_i32, c_160_i32
                                                ),
                                                has_vw,
                                            )
                                            if partial
                                            else has_vw
                                        )
                                        if_ld = scf.IfOp(in_w, [f32], has_else=True)
                                        with ir.InsertionPoint(if_ld.then_block):
                                            scf.yield_([_ptx_ld_global_cs_f32(op5_r, g_w)])
                                        with ir.InsertionPoint(if_ld.else_block):
                                            scf.yield_([c0_f32])
                                        staged.append(
                                            (k_w, g_w, in_w, if_ld.results[0], None, None)
                                        )
                                        continue
                                    if partial:
                                        in_w = arith.cmpi(
                                            arith.CmpIPredicate.slt, tid_i32, c_160_i32
                                        )
                                        res_tys = [f32, f32] if shn_row_v else [f32, f32, f32]
                                        if_ld = scf.IfOp(in_w, res_tys, has_else=True)
                                        with ir.InsertionPoint(if_ld.then_block):
                                            scf.yield_(_ld_wave_state(g_w))
                                        with ir.InsertionPoint(if_ld.else_block):
                                            scf.yield_([c0_f32] * len(res_tys))
                                        vals_ld = list(if_ld.results)
                                    else:
                                        in_w = None
                                        vals_ld = _ld_wave_state(g_w)
                                    pv_w, mv_w = vals_ld[0], vals_ld[1]
                                    vv_w = None if shn_row_v else vals_ld[2]
                                    staged.append((k_w, g_w, in_w, pv_w, mv_w, vv_w))

                                for k_w, g_w, in_w, pv_w, mv_w, vv_w in staged:

                                    def _finish_wave(
                                        _k=k_w, _g=g_w, _pv=pv_w, _mv=mv_w, _vv=vv_w
                                    ) -> None:
                                        r_w = arith.divui(_k, c_d_shn_i32)
                                        col_w = arith.subi(_k, arith.muli(r_w, c_d_shn_i32))
                                        r_idx = arith.index_cast(idx_ty, r_w)
                                        if shn_rms_row:
                                            if need_dir_grad:
                                                sc_o = arith.addi(
                                                    arith.muli(r_idx, c_c_st),
                                                    arith.index_cast(idx_ty, col_w),
                                                )
                                                memref_d.store(_pv, ir_r("s_c"), [sc_o])
                                            band_w = arith.divui(col_w, c3_i32)
                                            ch_w = arith.subi(col_w, arith.muli(band_w, c3_i32))
                                            bv_o = arith.addi(
                                                arith.muli(r_idx, c_bv_st),
                                                arith.index_cast(idx_ty, band_w),
                                            )
                                            vo_o = arith.addi(
                                                arith.muli(r_idx, c3_idx),
                                                arith.index_cast(idx_ty, ch_w),
                                            )
                                            gv_w = arith.mulf(
                                                memref_d.load(ir_r("s_bv"), [bv_o]),
                                                memref_d.load(ir_r("s_vo"), [vo_o]),
                                            )
                                            _emit_rms_store(
                                                _g,
                                                _pv,
                                                gv_w,
                                                memref_d.load(ir_r("s_vden"), [r_idx]),
                                                cop_cs=True,
                                            )
                                            return
                                        assert om5_r is not None
                                        has_vw = arith.cmpi(
                                            arith.CmpIPredicate.ne,
                                            arith.andi(arith.shrui(hvo_mask, r_w), c1_i32),
                                            c0_i32,
                                        )
                                        if_gv = scf.IfOp(has_vw, [f32], has_else=True)
                                        with ir.InsertionPoint(if_gv.then_block):
                                            if need_dir_grad:
                                                sc_o = arith.addi(
                                                    arith.muli(r_idx, c_c_st),
                                                    arith.index_cast(idx_ty, col_w),
                                                )
                                                memref_d.store(_pv, ir_r("s_c"), [sc_o])
                                            band_w = arith.divui(col_w, c3_i32)
                                            ch_w = arith.subi(col_w, arith.muli(band_w, c3_i32))
                                            bv_o = arith.addi(
                                                arith.muli(r_idx, c_bv_st),
                                                arith.index_cast(idx_ty, band_w),
                                            )
                                            vo_o = arith.addi(
                                                arith.muli(r_idx, c3_idx),
                                                arith.index_cast(idx_ty, ch_w),
                                            )
                                            scf.yield_(
                                                [
                                                    arith.mulf(
                                                        memref_d.load(ir_r("s_bv"), [bv_o]),
                                                        memref_d.load(ir_r("s_vo"), [vo_o]),
                                                    )
                                                ]
                                            )
                                        with ir.InsertionPoint(if_gv.else_block):
                                            scf.yield_([c0_f32])
                                        _mlir_adam_elem(
                                            op5_r,
                                            om5_r,
                                            ov5_r,
                                            _g,
                                            if_gv.results[0],
                                            lr_shn,
                                            b1_c,
                                            omb1_c,
                                            b2_c,
                                            omb2_c,
                                            eps_c,
                                            cop_cs=wave_cs,
                                            skip_zero_state=True,
                                            pv_pre_val=_pv,
                                            mv_pre_val=_mv,
                                            vv_pre_val=_vv,
                                            moment_bf16=shn_bf16,
                                            m_bf16_only=shn_row_v,
                                            inv_den_override=(
                                                memref_d.load(ir_r("s_vden"), [r_idx])
                                                if shn_row_v
                                                else None
                                            ),
                                            v_sr_seed=shn_sr_seed,
                                        )

                                    if in_w is not None:
                                        if_inw = scf.IfOp(in_w)
                                        with ir.InsertionPoint(if_inw.then_block):
                                            _finish_wave()
                                            scf.yield_([])
                                    else:
                                        _finish_wave()

                            if_full = scf.IfOp(is_full, has_else=True)
                            with ir.InsertionPoint(if_full.then_block):
                                _emit_wave_batch((0, 1, 2))
                                _emit_wave_batch((3, 4, 5))
                                scf.yield_([])
                            with ir.InsertionPoint(if_full.else_block):
                                _emit_shn_generic_loop()
                                scf.yield_([])
                        else:
                            _emit_shn_generic_loop()

                    if shn_rms_row:
                        if need_shn_recon:
                            if_any_hvo = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.ne, hvo_mask, c0_i32)
                            )
                            with ir.InsertionPoint(if_any_hvo.then_block):
                                _emit_shn_phase3_body()
                                scf.yield_([])
                    elif has_dyn_sh:
                        # Zero-gradient bands may still carry moments. Defer the parameter
                        # read until the Adam update actually needs it.
                        enabled = scf.IfOp(
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sgt, act_elems_lim, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.ne, hvo_mask, c0_i32),
                            ),
                            has_else=True,
                        )
                        with ir.InsertionPoint(enabled.then_block):
                            _emit_shn_phase3_body()
                            scf.yield_([])
                        with ir.InsertionPoint(enabled.else_block):
                            _emit_shn_generic_loop(zero_sh=True)
                            scf.yield_([])
                    else:
                        _emit_shn_phase3_body()

                # Phase 4 (fused SH bwd only): Warp 0 computes view-dir grad & updates means!
                # Warps 1..7 have no remaining work and exit immediately (ZERO Barrier 4!).
                if need_dir_grad:
                    if_hvo_sync = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, hvo_mask, c0_i32))
                    with ir.InsertionPoint(if_hvo_sync.then_block):
                        gpu_d.barrier()
                        scf.yield_([])
                    if_p4 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
                    with ir.InsertionPoint(if_p4.then_block):
                        if_v4_m = scf.IfOp(_row_visible(tid_i32))
                        with ir.InsertionPoint(if_v4_m.then_block):
                            has_v_r = arith.cmpi(
                                arith.CmpIPredicate.ne,
                                arith.andi(arith.shrui(hvo_mask, tid_i32), c1_i32),
                                c0_i32,
                            )
                            if_dir = scf.IfOp(has_v_r, [f32, f32, f32], has_else=True)
                            with ir.InsertionPoint(if_dir.then_block):
                                s_dir_r = ir_r("s_dir")
                                d_base = arith.muli(tid, c4_idx)
                                inv_n = memref_d.load(s_dir_r, [arith.addi(d_base, c3_idx)])
                                if_inv = scf.IfOp(
                                    arith.cmpf(arith.CmpFPredicate.OGT, inv_n, c0_f32),
                                    [f32, f32, f32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_inv.then_block):
                                    x = memref_d.load(s_dir_r, [d_base])
                                    y = memref_d.load(s_dir_r, [arith.addi(d_base, c1_idx)])
                                    z = memref_d.load(s_dir_r, [arith.addi(d_base, c2_idx)])
                                    s_vo_r = ir_r("s_vo")
                                    vo_b = arith.muli(tid, c3_idx)
                                    vo0 = memref_d.load(s_vo_r, [vo_b])
                                    vo1 = memref_d.load(s_vo_r, [arith.addi(vo_b, c1_idx)])
                                    vo2 = memref_d.load(s_vo_r, [arith.addi(vo_b, c2_idx)])
                                    s_c_r = ir_r("s_c")
                                    sc_row = arith.muli(tid, arith.constant(idx_ty, c_stride))
                                    vc_sums: list[ir.Value] = [c0_f32]
                                    abands_dir = None
                                    if has_dyn_sh:
                                        adeg_d = memref_d.load(ir_r("n_act"), [c1_idx])
                                        adeg_dp1 = arith.addi(arith.maxsi(adeg_d, c0_i32), c1_i32)
                                        abands_dir = arith.minsi(
                                            arith.subi(arith.muli(adeg_dp1, adeg_dp1), c1_i32),
                                            arith.constant(i32, active_bands),
                                        )
                                    for kb in range(1, active_bands + 1):
                                        bk3 = (kb - 1) * 3
                                        off0 = (
                                            sc_row
                                            if bk3 == 0
                                            else arith.addi(sc_row, arith.constant(idx_ty, bk3))
                                        )
                                        off1 = arith.addi(sc_row, arith.constant(idx_ty, bk3 + 1))
                                        off2 = arith.addi(sc_row, arith.constant(idx_ty, bk3 + 2))
                                        if abands_dir is not None:
                                            if_kb = scf.IfOp(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.sle,
                                                    arith.constant(i32, kb),
                                                    abands_dir,
                                                ),
                                                [f32],
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_kb.then_block):
                                                scf.yield_(
                                                    [
                                                        math_d.fma(
                                                            vo2,
                                                            memref_d.load(s_c_r, [off2]),
                                                            math_d.fma(
                                                                vo1,
                                                                memref_d.load(s_c_r, [off1]),
                                                                arith.mulf(
                                                                    vo0,
                                                                    memref_d.load(s_c_r, [off0]),
                                                                ),
                                                            ),
                                                        )
                                                    ]
                                                )
                                            with ir.InsertionPoint(if_kb.else_block):
                                                scf.yield_([c0_f32])
                                            vc_k = if_kb.results[0]
                                        else:
                                            vc_k = math_d.fma(
                                                vo2,
                                                memref_d.load(s_c_r, [off2]),
                                                math_d.fma(
                                                    vo1,
                                                    memref_d.load(s_c_r, [off1]),
                                                    arith.mulf(vo0, memref_d.load(s_c_r, [off0])),
                                                ),
                                            )
                                        vc_sums.append(vc_k)
                                    vgx, vgy, vgz = _mlir_sh_deriv_accum(
                                        x, y, z, vc_sums, sh_degree
                                    )
                                    dot = math_d.fma(vgz, z, math_d.fma(vgy, y, arith.mulf(vgx, x)))
                                    gd0 = arith.mulf(math_d.fma(arith.negf(dot), x, vgx), inv_n)
                                    gd1 = arith.mulf(math_d.fma(arith.negf(dot), y, vgy), inv_n)
                                    gd2 = arith.mulf(math_d.fma(arith.negf(dot), z, vgz), inv_n)
                                    scf.yield_([gd0, gd1, gd2])
                                with ir.InsertionPoint(if_inv.else_block):
                                    scf.yield_([c0_f32, c0_f32, c0_f32])
                                scf.yield_(list(if_inv.results))
                            with ir.InsertionPoint(if_dir.else_block):
                                scf.yield_([c0_f32, c0_f32, c0_f32])
                            gds = list(if_dir.results)
                            lr_m = memref_d.load(lrs_r, [c0_idx])
                            row3_g = arith.addi(base_3, arith.muli(tid, c3_idx))
                            op0_r, om0_r, ov0_r = ir_r("op0"), ir_r("om0"), ir_r("ov0")
                            s_mp_r = ir_r("s_mpre")
                            e_base = arith.muli(tid, c3_idx)
                            f_m = 2 if has_means_extra else 1

                            def _mpre(f_i: int, e_idx: ir.Value) -> ir.Value:
                                off = (
                                    e_idx
                                    if f_i == 0
                                    else arith.addi(e_idx, arith.constant(idx_ty, f_i * mpre_n))
                                )
                                return memref_d.load(s_mp_r, [off])

                            for d_i in range(3):
                                idx_m = (
                                    row3_g
                                    if d_i == 0
                                    else arith.addi(row3_g, arith.constant(idx_ty, d_i))
                                )
                                e_idx = (
                                    e_base
                                    if d_i == 0
                                    else arith.addi(e_base, arith.constant(idx_ty, d_i))
                                )
                                # Same association order as before: (g0 + view-dir grad) + extra.
                                gv_m = arith.addf(_mpre(0, e_idx), gds[d_i])
                                if has_means_extra:
                                    gv_m = arith.addf(gv_m, _mpre(1, e_idx))
                                _mlir_adam_elem(
                                    op0_r,
                                    om0_r,
                                    ov0_r,
                                    idx_m,
                                    gv_m,
                                    lr_m,
                                    b1_c,
                                    omb1_c,
                                    b2_c,
                                    omb2_c,
                                    eps_c,
                                    skip_zero_state=True,
                                    mv_pre_val=_mpre(f_m, e_idx),
                                    vv_pre_val=_mpre(f_m + 1, e_idx),
                                    pv_pre_val=_mpre(f_m + 2, e_idx),
                                )
                            scf.yield_([])
                        scf.yield_([])
                scf.yield_([])

        _tail_mgpu(*active_refs)

    scratch_list: list[Any] = []
    if not use_words:
        scratch_list.append(plgpu.SMEM((rows_per_cta,), jnp.int32))
    if (not use_words) or need_shn_recon:
        scratch_list.append(plgpu.SMEM((4 if has_dense_reg else 3,), jnp.int32))
    if need_shn_recon:
        scratch_list.extend(
            (
                plgpu.SMEM((rows_per_cta * 3,), jnp.float32),
                plgpu.SMEM((rows_per_cta * bv_stride,), jnp.float32),
            )
        )
        if need_dir_grad:
            scratch_list.extend(
                (
                    plgpu.SMEM((rows_per_cta * 4,), jnp.float32),
                    plgpu.SMEM((rows_per_cta * c_stride,), jnp.float32),
                    plgpu.SMEM((mpre_fields * mpre_n,), jnp.float32),
                )
            )
        else:
            scratch_list.append(plgpu.SMEM((rows_per_cta * 3,), jnp.float32))
    if shn_any_row_v:
        scratch_list.append(plgpu.SMEM((rows_per_cta,), jnp.float32))

    out_specs_list = []
    aliases: dict[int, int] = {}
    out_idx = 0
    for k in range(5):
        n_el = int(params[k].size)
        out_specs_list.extend(jax.ShapeDtypeStruct((n_el,), jnp.float32) for _ in range(3))
        aliases[4 * k] = out_idx
        aliases[4 * k + 2] = out_idx + 1
        aliases[4 * k + 3] = out_idx + 2
        out_idx += 3
    if has_shN:
        n_el = int(params[5].size)
        if shn_rms_row:
            out_specs_list.extend(
                (
                    jax.ShapeDtypeStruct((n_el,), jnp.float32),
                    jax.ShapeDtypeStruct((n_rows,), jnp.float32),
                )
            )
            aliases[20] = out_idx
            aliases[23] = out_idx + 1
            out_idx += 2
        else:
            shn_m_dtype = jnp.bfloat16 if shn_m_bf16 else jnp.float32
            shn_v_dtype = jnp.bfloat16 if shn_bf16 else jnp.float32
            shn_v_size = n_rows if shn_row_v else n_el
            out_specs_list.extend(
                (
                    jax.ShapeDtypeStruct((n_el,), jnp.float32),
                    jax.ShapeDtypeStruct((n_el,), shn_m_dtype),
                    jax.ShapeDtypeStruct((shn_v_size,), shn_v_dtype),
                )
            )
            aliases[20] = out_idx
            aliases[22] = out_idx + 1
            aliases[23] = out_idx + 2
            out_idx += 3
    if fuse_stats:
        out_specs_list.append(jax.ShapeDtypeStruct((n_rows,), jnp.float32))
        aliases[29] = out_idx
        out_idx += 1
        out_specs_list.append(jax.ShapeDtypeStruct((n_rows,), jnp.float32))
        aliases[30] = out_idx
        out_idx += 1
        if need_radii_stat:
            out_specs_list.append(jax.ShapeDtypeStruct((n_rows,), jnp.float32))
            aliases[31] = out_idx
            out_idx += 1

    dummy1 = jnp.zeros((1,), dtype=jnp.float32)
    flat_args: list[Array] = []
    for k, (p, g, m, v) in enumerate(zip(params, grads, exp_avgs, exp_avg_sqs, strict=True)):
        if k == 5 and not has_shN:
            flat_args.extend((dummy1, dummy1, dummy1, dummy1))
        else:
            g_arg = (
                dummy1
                if (k == 5 and fuse_shN) or (projection_updated and k in (1, 2))
                else (g if g.dtype == jnp.float32 else g.astype(jnp.float32)).reshape(-1)
            )
            m_tgt = jnp.bfloat16 if (k == 5 and shn_m_bf16) else jnp.float32
            v_tgt = jnp.bfloat16 if (k == 5 and shn_bf16) else jnp.float32
            m_arg = (
                dummy1
                if (k == 5 and shn_rms_row)
                else (m if m.dtype == m_tgt else m.astype(m_tgt)).reshape(-1)
            )
            flat_args.extend(
                (
                    (p if p.dtype == jnp.float32 else p.astype(jnp.float32)).reshape(-1),
                    g_arg,
                    m_arg,
                    (v if v.dtype == v_tgt else v.astype(v_tgt)).reshape(-1),
                )
            )
    flat_args.append(scales_act.astype(jnp.float32).reshape(-1) if load_scales else dummy1)
    flat_args.append(opacities_act.astype(jnp.float32).reshape(-1) if load_opacities else dummy1)
    if use_words:
        assert vis_words is not None
        flat_args.append(vis_words.astype(jnp.int32).reshape(-1))
    else:
        flat_args.append(
            (radii if radii.dtype == jnp.int32 else radii.astype(jnp.int32)).reshape(-1)
        )
    flat_args.append(o_cam_plus.astype(jnp.float32).reshape(3))
    flat_args.append(
        (raw_2d if raw_2d.dtype == jnp.float32 else raw_2d.astype(jnp.float32)).reshape(-1)
        if fuse_stats
        else dummy1
    )
    flat_args.append(
        (grad2d if grad2d.dtype == jnp.float32 else grad2d.astype(jnp.float32)).reshape(-1)
        if fuse_stats
        else dummy1
    )
    flat_args.append(
        (count if count.dtype == jnp.float32 else count.astype(jnp.float32)).reshape(-1)
        if fuse_stats
        else dummy1
    )
    flat_args.append(
        (radii_stat if radii_stat.dtype == jnp.float32 else radii_stat.astype(jnp.float32)).reshape(
            -1
        )
        if (fuse_stats and need_radii_stat)
        else dummy1
    )
    meta_items = [jnp.asarray(n_active, dtype=jnp.int32).reshape(())]
    if has_dyn_sh:
        assert active_sh_degree is not None
        meta_items.append(jnp.asarray(active_sh_degree, dtype=jnp.int32).reshape(()))
    if shn_bf16:
        meta_items.append(
            jnp.asarray(sr_seed, dtype=jnp.int32).reshape(())
            if sr_seed is not None
            else jnp.asarray(0, dtype=jnp.int32)
        )
    if has_shn_v_thr:
        assert shn_v_thr is not None
        meta_items.append(
            jax.lax.bitcast_convert_type(
                jnp.asarray(shn_v_thr, dtype=jnp.float32).reshape(()), jnp.int32
            )
        )
    flat_args.append(jnp.stack(meta_items))
    flat_args.append(jnp.asarray(lrs, dtype=jnp.float32).reshape(6))
    flat_args.append(
        (
            g_means_extra
            if g_means_extra.dtype == jnp.float32
            else g_means_extra.astype(jnp.float32)
        ).reshape(-1)
        if g_means_extra is not None
        else dummy1
    )
    flat_args.append(
        (sh_colors if sh_colors.dtype == jnp.float32 else sh_colors.astype(jnp.float32)).reshape(-1)
        if sh_colors is not None
        else dummy1
    )

    outs = mgpu_call(
        kernel,
        out_shape=tuple(out_specs_list),
        grid=(cdiv(n_rows, rows_per_cta),),
        input_output_aliases=aliases,
        scratch_types=tuple(scratch_list),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(*flat_args)

    p_outs, m_outs, v_outs = [], [], []
    out_idx = 0
    for k in range(6):
        if k == 5 and not has_shN:
            p_outs.append(params[5])
            m_outs.append(exp_avgs[5])
            v_outs.append(exp_avg_sqs[5])
        elif k == 5 and shn_rms_row:
            p_outs.append(outs[out_idx].reshape(shapes[5]))
            m_outs.append(exp_avgs[5])
            v_outs.append(outs[out_idx + 1].reshape(exp_avg_sqs[5].shape))
            out_idx += 2
        else:
            p_outs.append(outs[out_idx].reshape(shapes[k]))
            m_outs.append(outs[out_idx + 1].reshape(shapes[k]))
            v_outs.append(outs[out_idx + 2].reshape(exp_avg_sqs[k].shape))
            out_idx += 3
    if fuse_stats:
        new_grad2d = outs[out_idx]
        new_count = outs[out_idx + 1]
        new_rstat = outs[out_idx + 2] if need_radii_stat else radii_stat
    else:
        new_grad2d = grad2d
        new_count = count
        new_rstat = radii_stat
    return (
        tuple(p_outs),  # type: ignore[return-value]
        tuple(m_outs),  # type: ignore[return-value]
        tuple(v_outs),  # type: ignore[return-value]
        new_grad2d,
        new_count,
        new_rstat,
    )


def mcmc_inject_noise_pallas(
    means: Array,
    log_scales: Array,
    quats: Array,
    opacities_logit: Array,
    seed_u32: Array,
    noise_scale: Array,
    n_active: Array | None = None,
    *,
    t: float = 0.005,
    k: float = 100.0,
) -> Array:
    """Fused in-place MCMC SGLD Gaussian perturbation using Philox4x32-10 + Box-Muller.

    Matches the exact per-Gaussian covariance ``w^2 * Sigma^2`` of ``_inject_noise_means``
    (exploiting rotational invariance ``R^T z ~ N(0, I)``) in a single aliased launch while
    skipping opaque entries whose logistic weight underflows.
    """
    n_rows = int(means.shape[0])
    if n_rows == 0:
        return means
    has_n_act = n_active is not None
    n_act_1d = (
        jnp.asarray(n_active, dtype=jnp.int32).reshape(1)
        if n_active is not None
        else jnp.asarray([n_rows], dtype=jnp.int32)
    )
    seed_1d = jnp.asarray(seed_u32, dtype=jnp.uint32).reshape(2)
    ns_1d = jnp.asarray(noise_scale, dtype=jnp.float32).reshape(1)
    m_1d = means.reshape(-1)
    s_1d = log_scales.reshape(-1)
    q_1d = quats.reshape(-1)
    o_1d = opacities_logit.reshape(-1)
    t_py = float(t)
    k_py = float(k)

    def kernel(m_in, s_in, q_in, o_in, sd_in, ns_in, na_in, m_out):
        del m_in

        @plgpu.inline_mgpu(
            arg_types=(_REF_RO,) * 6 + (_REF_RW,),
            return_type=(),
        )
        def _run(ctx, s_ir, q_ir, o_ir, sd_ir, ns_ir, na_ir, mo_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            cta_base = arith.muli(bid_i32, arith.constant(i32, 256))
            c0_idx = arith.constant(idx_ty, 0)
            ns_v = memref_d.load(ns_ir, [c0_idx])
            n_lim = (
                arith.minsi(memref_d.load(na_ir, [c0_idx]), arith.constant(i32, n_rows))
                if has_n_act
                else arith.constant(i32, n_rows)
            )
            cta_ok = arith.andi(
                arith.cmpf(arith.CmpFPredicate.OGT, ns_v, arith.constant(f32, 0.0)),
                arith.cmpi(arith.CmpIPredicate.slt, cta_base, n_lim),
            )
            if_cta = scf.IfOp(cta_ok)
            with ir.InsertionPoint(if_cta.then_block):
                gid_i32 = arith.addi(cta_base, tid_i32)
                if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, gid_i32, n_lim))
                with ir.InsertionPoint(if_in.then_block):
                    c1_idx = arith.constant(idx_ty, 1)
                    c3_idx = arith.constant(idx_ty, 3)
                    c1_f = arith.constant(f32, 1.0)
                    c2_f = arith.constant(f32, 2.0)
                    c_log2e = arith.constant(f32, 1.4426950408889634)
                    gid_idx = arith.index_cast(idx_ty, gid_i32)
                    ol = memref_d.load(o_ir, [gid_idx])

                    # Logit-space early skip: sigmoid(ol) < t + 80/k iff ol < logit(t + 80/k).
                    p_cut = t_py + (80.0 / k_py) if k_py > 0.0 else 1.0
                    use_ol_skip = k_py > 0.0 and 0.0 < p_cut < 1.0
                    if use_ol_skip:
                        ol_cut = math.log(p_cut / (1.0 - p_cut)) + 1e-4
                        if_ol = scf.IfOp(
                            arith.cmpf(arith.CmpFPredicate.OLT, ol, arith.constant(f32, ol_cut))
                        )
                        ol_ip = ir.InsertionPoint(if_ol.then_block)
                    else:
                        if_ol = None
                        ol_ip = None

                    def _emit_body() -> None:
                        ol_c = arith.minimumf(
                            arith.maximumf(arith.negf(ol), arith.constant(f32, -80.0)),
                            arith.constant(f32, 80.0),
                        )
                        opa = _ptx_rcp_approx(
                            arith.addf(c1_f, _ptx_ex2_approx(arith.mulf(ol_c, c_log2e)))
                        )
                        k_arg = arith.mulf(
                            arith.constant(f32, k_py), arith.subf(opa, arith.constant(f32, t_py))
                        )
                        if_live = scf.IfOp(
                            arith.cmpf(arith.CmpFPredicate.OLT, k_arg, arith.constant(f32, 80.0))
                        )
                        with ir.InsertionPoint(if_live.then_block):
                            k_cl = arith.maximumf(k_arg, arith.constant(f32, -80.0))
                            w = arith.mulf(
                                ns_v,
                                _ptx_rcp_approx(
                                    arith.addf(c1_f, _ptx_ex2_approx(arith.mulf(k_cl, c_log2e)))
                                ),
                            )
                            # Philox4x32-10
                            c0 = gid_i32
                            c1 = arith.constant(i32, 0)
                            c2 = c1
                            c3 = c1
                            k0 = memref_d.load(sd_ir, [c0_idx])
                            k1 = memref_d.load(sd_ir, [c1_idx])
                            m0 = arith.constant(i64, 0xD2511F53)
                            m1 = arith.constant(i64, 0xCD9E8D57)
                            w0 = arith.constant(i32, -0x61C88647)  # 0x9E3779B9
                            w1 = arith.constant(i32, -0x4498517B)  # 0xBB67AE85
                            c32_64 = arith.constant(i64, 32)
                            for rnd in range(10):
                                p0 = arith.muli(arith.extui(i64, c0), m0)
                                p1 = arith.muli(arith.extui(i64, c2), m1)
                                lo0 = arith.trunci(i32, p0)
                                hi0 = arith.trunci(i32, arith.shrui(p0, c32_64))
                                lo1 = arith.trunci(i32, p1)
                                hi1 = arith.trunci(i32, arith.shrui(p1, c32_64))
                                c0 = arith.xori(arith.xori(hi1, c1), k0)
                                c1 = lo1
                                c2 = arith.xori(arith.xori(hi0, c3), k1)
                                c3 = lo0
                                if rnd < 9:
                                    k0 = arith.addi(k0, w0)
                                    k1 = arith.addi(k1, w1)
                            inv_u32 = arith.constant(f32, 2.3283064365386963e-10)
                            c_half = arith.constant(f32, 0.5)
                            c_u_min = arith.constant(f32, 1e-12)
                            c_neg2ln2 = arith.constant(f32, -1.3862943611198906)
                            c_twopi = arith.constant(f32, 6.283185307179586)

                            def _u01(u_i32: ir.Value) -> ir.Value:
                                return arith.mulf(
                                    arith.addf(arith.uitofp(f32, u_i32), c_half), inv_u32
                                )

                            def _cos_approx(v: ir.Value) -> ir.Value:
                                return _inline_ptx(
                                    "cos.approx.ftz.f32 $0, $1;", v, result_types=f32
                                )

                            def _sin_approx(v: ir.Value) -> ir.Value:
                                return _inline_ptx(
                                    "sin.approx.ftz.f32 $0, $1;", v, result_types=f32
                                )

                            u0 = arith.maximumf(_u01(c0), c_u_min)
                            u1 = _u01(c1)
                            u2 = arith.maximumf(_u01(c2), c_u_min)
                            u3 = _u01(c3)
                            r01 = _ptx_sqrt_approx(
                                arith.maximumf(
                                    arith.mulf(c_neg2ln2, _ptx_lg2_approx(u0)),
                                    arith.constant(f32, 0.0),
                                )
                            )
                            a01 = arith.mulf(c_twopi, u1)
                            z0 = arith.mulf(r01, _cos_approx(a01))
                            z1 = arith.mulf(r01, _sin_approx(a01))
                            r23 = _ptx_sqrt_approx(
                                arith.maximumf(
                                    arith.mulf(c_neg2ln2, _ptx_lg2_approx(u2)),
                                    arith.constant(f32, 0.0),
                                )
                            )
                            z2 = arith.mulf(r23, _cos_approx(arith.mulf(c_twopi, u3)))

                            g3 = arith.muli(gid_idx, c3_idx)
                            c_s_lo = arith.constant(f32, -80.0)
                            c_s_hi = arith.constant(f32, 40.0)
                            c_2log2e = arith.constant(f32, 2.8853900817779268)
                            sz = []
                            for d_i, z_v in enumerate((z0, z1, z2)):
                                off_d = (
                                    g3 if d_i == 0 else arith.addi(g3, arith.constant(idx_ty, d_i))
                                )
                                ls = arith.minimumf(
                                    arith.maximumf(memref_d.load(s_ir, [off_d]), c_s_lo), c_s_hi
                                )
                                s2 = _ptx_ex2_approx(arith.mulf(ls, c_2log2e))
                                sz.append(arith.mulf(arith.mulf(s2, w), z_v))
                            sz0, sz1, sz2 = sz

                            g4_i64 = arith.shli(arith.extsi(i64, gid_i32), arith.constant(i64, 2))
                            qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, g4_i64)
                            qn2 = math_d.fma(
                                qw,
                                qw,
                                math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz))),
                            )
                            inv_q = _ptx_rsqrt_approx(
                                arith.maximumf(qn2, arith.constant(f32, 1e-24))
                            )
                            qw = arith.mulf(qw, inv_q)
                            qx = arith.mulf(qx, inv_q)
                            qy = arith.mulf(qy, inv_q)
                            qz = arith.mulf(qz, inv_q)
                            xx = arith.mulf(c2_f, arith.mulf(qx, qx))
                            yy = arith.mulf(c2_f, arith.mulf(qy, qy))
                            zz = arith.mulf(c2_f, arith.mulf(qz, qz))
                            xy = arith.mulf(c2_f, arith.mulf(qx, qy))
                            xz = arith.mulf(c2_f, arith.mulf(qx, qz))
                            yz = arith.mulf(c2_f, arith.mulf(qy, qz))
                            wx = arith.mulf(c2_f, arith.mulf(qw, qx))
                            wy = arith.mulf(c2_f, arith.mulf(qw, qy))
                            wz = arith.mulf(c2_f, arith.mulf(qw, qz))
                            d0 = math_d.fma(
                                arith.subf(c1_f, arith.addf(yy, zz)),
                                sz0,
                                math_d.fma(
                                    arith.subf(xy, wz), sz1, arith.mulf(arith.addf(xz, wy), sz2)
                                ),
                            )
                            d1 = math_d.fma(
                                arith.addf(xy, wz),
                                sz0,
                                math_d.fma(
                                    arith.subf(c1_f, arith.addf(xx, zz)),
                                    sz1,
                                    arith.mulf(arith.subf(yz, wx), sz2),
                                ),
                            )
                            d2 = math_d.fma(
                                arith.subf(xz, wy),
                                sz0,
                                math_d.fma(
                                    arith.addf(yz, wx),
                                    sz1,
                                    arith.mulf(arith.subf(c1_f, arith.addf(xx, yy)), sz2),
                                ),
                            )
                            for d_i, dv in enumerate((d0, d1, d2)):
                                off_d = (
                                    g3 if d_i == 0 else arith.addi(g3, arith.constant(idx_ty, d_i))
                                )
                                memref_d.store(
                                    arith.addf(memref_d.load(mo_ir, [off_d]), dv), mo_ir, [off_d]
                                )
                            scf.yield_([])

                    if ol_ip is not None:
                        with ol_ip:
                            _emit_body()
                            scf.yield_([])
                    else:
                        _emit_body()
                    scf.yield_([])
                scf.yield_([])

        _run(s_in, q_in, o_in, sd_in, ns_in, na_in, m_out)

    out = mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_rows * 3,), jnp.float32),
        grid=(cdiv(n_rows, 256),),
        input_output_aliases={0: 0},
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(m_1d, s_1d, q_1d, o_1d, seed_1d, ns_1d, n_act_1d)
    return out.reshape(means.shape)


__all__ = [
    "mcmc_inject_noise_pallas",
    "prep_scales_opacities_pallas",
    "selective_adam_fused6_pallas",
    "selective_adam_pallas",
    "selective_adam_trainer_tail_pallas",
]
