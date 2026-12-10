# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU SelectiveAdam (single-tensor and fused 6-tensor + trainer tail) kernels."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.experimental import pallas as pl
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import math as math_d
from jaxlib.mlir.dialects import memref as memref_d

from .._constants import SH_C0
from ._mgpu import (
    _is_blackwell,
    _ptx_abs,
    _ptx_ld_global_cs_f32,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v8_f32,
    _ptx_popc,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_st_global_cs_f32,
    _ptx_st_global_cs_v4_f32,
    _ptx_st_global_cs_v8_f32,
    _ptx_st_global_v4_f32,
    _ptx_vote_any,
    _ptx_vote_ballot,
    mgpu_call,
)
from .sh import _mlir_sh_bases_eval, _mlir_sh_deriv_accum

_INV_SH_C0 = 1.0 / SH_C0
_NO_REDUCE = plgpu.CompilerParams(reduction_scratch_bytes=0)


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

    def _ld(r: ir.Value) -> ir.Value:
        return _ptx_ld_global_cs_f32(r, idx_v) if cop_cs else memref_d.load(r, [idx_v])

    def _st(v: ir.Value, r: ir.Value) -> None:
        if cop_cs:
            _ptx_st_global_cs_f32(v, r, idx_v)
        else:
            memref_d.store(v, r, [idx_v])

    pv_pre = (
        pv_pre_val if pv_pre_val is not None else (_ld(op_r) if (need_p_ret or hoist_p) else None)
    )
    mv_old = mv_pre_val if mv_pre_val is not None else _ld(om_r)
    vv_old = vv_pre_val if vv_pre_val is not None else _ld(ov_r)

    def _emit_update() -> None:
        pv = pv_pre if pv_pre is not None else _ld(op_r)
        m_new = math_d.fma(omb1_c, gv, arith.mulf(b1_c, mv_old))
        v_new = math_d.fma(omb2_c, arith.mulf(gv, gv), arith.mulf(b2_c, vv_old))
        inv_den = _ptx_rcp_approx(arith.addf(math_d.sqrt(v_new), eps_c))
        p_new = math_d.fma(arith.negf(arith.mulf(lr_val, m_new)), inv_den, pv)
        _st(p_new, op_r)
        _st(m_new, om_r)
        _st(v_new, ov_r)

    if skip_zero_state:
        nz = arith.ori(
            arith.ori(
                arith.cmpf(arith.CmpFPredicate.UNE, gv, c0_f32),
                arith.cmpf(arith.CmpFPredicate.UNE, mv_old, c0_f32),
            ),
            arith.cmpf(arith.CmpFPredicate.UNE, vv_old, c0_f32),
        )
        if_nz = scf.IfOp(nz)
        with ir.InsertionPoint(if_nz.then_block):
            _emit_update()
            scf.yield_([])
    else:
        _emit_update()
    return pv_pre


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
    f32 = ir.F32Type.get()
    c0_f32 = arith.constant(f32, 0.0)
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
                if vec == 8:
                    gs = _ptx_ld_global_v8_f32(g_r, b_i64, cache_hint=stream_hint)
                    ms = _ptx_ld_global_v8_f32(om_r, b_i64, cache_hint=stream_hint)
                    vs = _ptx_ld_global_v8_f32(ov_r, b_i64, cache_hint=stream_hint)
                else:
                    gs = _ptx_ld_global_v4_f32(g_r, b_i64, cache_hint=stream_hint)
                    ms = _ptx_ld_global_v4_f32(om_r, b_i64, cache_hint=stream_hint)
                    vs = _ptx_ld_global_v4_f32(ov_r, b_i64, cache_hint=stream_hint)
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
                    ps = (
                        _ptx_ld_global_v8_f32(op_r, b_i64, cache_hint=stream_hint)
                        if vec == 8
                        else _ptx_ld_global_v4_f32(op_r, b_i64, cache_hint=stream_hint)
                    )
                    p_out, m_out, v_out = [], [], []
                    for k in range(vec):
                        m_new = math_d.fma(omb1_c, gs[k], arith.mulf(b1_c, ms[k]))
                        v_new = math_d.fma(
                            omb2_c, arith.mulf(gs[k], gs[k]), arith.mulf(b2_c, vs[k])
                        )
                        inv_den = _ptx_rcp_approx(arith.addf(math_d.sqrt(v_new), eps_c))
                        p_new = math_d.fma(arith.negf(arith.mulf(lr_val, m_new)), inv_den, ps[k])
                        p_out.append(arith.select(nz_list[k], p_new, ps[k]))
                        m_out.append(arith.select(nz_list[k], m_new, ms[k]))
                        v_out.append(arith.select(nz_list[k], v_new, vs[k]))
                    if vec == 8:
                        _ptx_st_global_cs_v8_f32(*p_out, op_r, b_i64)
                        _ptx_st_global_cs_v8_f32(*m_out, om_r, b_i64)
                        _ptx_st_global_cs_v8_f32(*v_out, ov_r, b_i64)
                    else:
                        _ptx_st_global_cs_v4_f32(*p_out, op_r, b_i64)
                        _ptx_st_global_cs_v4_f32(*m_out, om_r, b_i64)
                        _ptx_st_global_cs_v4_f32(*v_out, ov_r, b_i64)
                    scf.yield_([])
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
                plgpu.RefType(write=False),
                plgpu.RefType(write=False),
                plgpu.RefType(write=False),
                plgpu.RefType(),
                plgpu.RefType(),
                plgpu.RefType(),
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
        grid=(pl.cdiv(n_elems, cta_elems),),
        input_output_aliases={0: 0, 2: 1, 3: 2},
        num_threads=2,
        compiler_params=_NO_REDUCE,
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
    blks_act = tuple(pl.cdiv(elems_act[s], block * vecs_act[s]) for s in range(k_act))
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
            *(plgpu.RefType(write=False),) * k_act,
            plgpu.RefType(write=False),
            plgpu.RefType(write=False),
            *(plgpu.RefType(),) * (3 * k_act),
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
        compiler_params=_NO_REDUCE,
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
                plgpu.RefType(write=False),
                plgpu.RefType(write=False),
                plgpu.RefType(read=False),
                plgpu.RefType(read=False),
            ),
            return_type=(),
        )
        def _run_prep(ctx, scr, opr, oscr, oopr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            base_i32 = arith.shli(
                arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32),
                arith.constant(i32, 2),
            )
            c_nsc = arith.constant(i32, n_sc)
            c_nr = arith.constant(i32, n_rows)
            c0_f = arith.constant(f32, 0.0)
            c1_f = arith.constant(f32, 1.0)
            c4_i32 = arith.constant(i32, 4)

            def _sig(op: ir.Value) -> ir.Value:
                e_m = math_d.exp(arith.negf(_ptx_abs(op)))
                inv_d = _ptx_rcp_approx(arith.addf(c1_f, e_m))
                return arith.select(
                    arith.cmpf(arith.CmpFPredicate.OGE, op, c0_f), inv_d, arith.mulf(e_m, inv_d)
                )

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
                _ptx_st_global_v4_f32(_sig(o0), _sig(o1), _sig(o2), _sig(o3), oopr, b64)
                scf.yield_([])
            with ir.InsertionPoint(if_op4.else_block):
                for k in range(4):
                    gi = base_i32 if k == 0 else arith.addi(base_i32, arith.constant(i32, k))
                    if_k = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, gi, c_nr))
                    with ir.InsertionPoint(if_k.then_block):
                        g_idx = arith.index_cast(idx_ty, gi)
                        memref_d.store(_sig(memref_d.load(opr, [g_idx])), oopr, [g_idx])
                        scf.yield_([])
                scf.yield_([])

        _run_prep(sc_ref, op_ref, osc_ref, oop_ref)

    osc, oop = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_sc,), jnp.float32),
            jax.ShapeDtypeStruct((n_rows,), jnp.float32),
        ),
        grid=(pl.cdiv(n_sc, block * 4),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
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
    scales_act: Array,
    opacities_act: Array,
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
    dense_scales: bool = False,
    dense_opacities: bool = False,
    active_sh_degree: Array | None = None,
) -> tuple[
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array, Array],
    Array,
    Array,
    Array,
]:
    """Single-launch 256-thread Mosaic GPU trainer tail with fused SH bwd & compacted shN."""
    n_rows = int(params[0].shape[0])
    if n_rows == 0:
        return params, exp_avgs, exp_avg_sqs, grad2d, count, radii_stat

    shapes = tuple(p.shape for p in params)
    d_shN = int(params[5].size) // max(n_rows, 1)
    has_shN = d_shN > 0
    num_shn_bands = d_shN // 3
    active_bands = min((sh_degree + 1) ** 2 - 1, num_shn_bands)
    active_elems = active_bands * 3
    bv_stride = active_bands | 1
    c_stride = active_elems | 1
    need_shn_recon = bool(fuse_shN and has_shN and active_bands > 0)
    has_dyn_sh = bool(active_sh_degree is not None and need_shn_recon)
    fuse_sh_bwd = sh_colors is not None
    need_dir_grad = bool(fuse_sh_bwd and need_shn_recon)
    has_means_extra = g_means_extra is not None
    has_dense_reg = bool(dense_scales or dense_opacities)
    rows_per_cta = 32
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
        s_rows_ref = refs[cur]
        s_meta_ref = refs[cur + 1]
        cur += 2
        s_means_ref = s_vo_ref = s_bv_ref = s_dir_ref = s_c_ref = s_mpre_ref = None
        if need_shn_recon:
            s_vo_ref, s_bv_ref = refs[cur], refs[cur + 1]
            cur += 2
            if need_dir_grad:
                s_dir_ref, s_c_ref, s_mpre_ref = refs[cur], refs[cur + 1], refs[cur + 2]
                cur += 3
            else:
                s_means_ref = refs[cur]
                cur += 1

        active_refs: list[Any] = []
        active_ref_types: list[Any] = []
        ridx: dict[str, int] = {}

        def _add_ref(name: str, ref: Any, *, writable: bool = False) -> None:
            ridx[name] = len(active_refs)
            active_refs.append(ref)
            active_ref_types.append(plgpu.RefType() if writable else plgpu.RefType(write=False))

        for k in range(5):
            _add_ref(f"g{k}", gs[k], writable=False)
            _add_ref(f"op{k}", ops[k], writable=True)
            _add_ref(f"om{k}", oms[k], writable=True)
            _add_ref(f"ov{k}", ovs[k], writable=True)
        _add_ref("rad", rad_ref, writable=False)
        _add_ref("lrs", lrs_ref, writable=False)
        _add_ref("s_rows", s_rows_ref, writable=True)
        _add_ref("s_meta", s_meta_ref, writable=True)
        if apply_exp_sigmoid:
            _add_ref("sa", sa_ref, writable=False)
            _add_ref("oa", oa_ref, writable=False)
        if fuse_stats:
            _add_ref("raw2d", raw2d_ref, writable=False)
            _add_ref("og2d", og2d_ref, writable=True)
            _add_ref("ocnt", ocnt_ref, writable=True)
            if need_radii_stat:
                _add_ref("orstat", orstat_ref, writable=True)
        if is_bucketed or has_dyn_sh:
            _add_ref("n_act", n_act_ref, writable=False)
        if has_means_extra:
            _add_ref("gm_ex", gm_extra_ref, writable=False)
        if fuse_sh_bwd:
            _add_ref("sh_col", sh_col_ref, writable=False)
        if has_shN:
            _add_ref("op5", op_shn, writable=True)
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

            s_rows_r = ir_r("s_rows")
            s_meta_r = ir_r("s_meta")
            lrs_r = ir_r("lrs")

            # Phase 0: Warp 0 ONLY checks radii, builds vis_mask & compacts active row indices.
            # Stats are moved into Pass 2 (Warp 3) so Warps 1..7 don't wait on stats before Pass 1!
            if_t32 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
            with ir.InsertionPoint(if_t32.then_block):
                g_i32 = arith.addi(g_base_i32, tid_i32)
                in_act = arith.cmpi(arith.CmpIPredicate.slt, g_i32, c_n_rows_i32)
                if is_bucketed:
                    n_act_v = memref_d.load(ir_r("n_act"), [c0_idx])
                    in_act = arith.andi(in_act, arith.cmpi(arith.CmpIPredicate.slt, g_i32, n_act_v))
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

            def _emit_pass1(base_3_v: ir.Value, base_4_v: ir.Value) -> None:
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
                        if_vs_p = scf.IfOp(_row_active(r_s) if dense_scales else _row_visible(r_s))
                        with ir.InsertionPoint(if_vs_p.then_block):
                            idx_s = arith.addi(base_3_v, arith.index_cast(idx_ty, loc_s))
                            gv_s = memref_d.load(ir_r("g1"), [idx_s])
                            if apply_exp_sigmoid:
                                gv_s = arith.mulf(gv_s, memref_d.load(ir_r("sa"), [idx_s]))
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
                                hoist_p=True,
                            )
                            scf.yield_([])
                        scf.yield_([])
                    with ir.InsertionPoint(if_p1_s.else_block):
                        r_o = arith.subi(tid_i32, c224_i32)
                        if_vo_p = scf.IfOp(
                            _row_active(r_o) if dense_opacities else _row_visible(r_o)
                        )
                        with ir.InsertionPoint(if_vo_p.then_block):
                            idx_o = arith.addi(g_base_idx, arith.index_cast(idx_ty, r_o))
                            gv_o = memref_d.load(ir_r("g3"), [idx_o])
                            if apply_exp_sigmoid:
                                oa_v = memref_d.load(ir_r("oa"), [idx_o])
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
                                hoist_p=True,
                            )
                            scf.yield_([])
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
                        gv_0 = memref_d.load(ir_r("g4"), [idx_0])
                        if fuse_sh_bwd:
                            shc_v = memref_d.load(ir_r("sh_col"), [idx_0])
                            gv_0 = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, shc_v, c0_f32), gv_0, c0_f32
                            )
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
                                    g4_r = ir_r("g4")
                                    shc_r = ir_r("sh_col")
                                    nz_vo = c0_i1
                                    for d_i in range(3):
                                        off_d = (
                                            row3_g
                                            if d_i == 0
                                            else arith.addi(row3_g, arith.constant(idx_ty, d_i))
                                        )
                                        gv_d = memref_d.load(g4_r, [off_d])
                                        sc_d = memref_d.load(shc_r, [off_d])
                                        vo_d = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, sc_d, c0_f32),
                                            gv_d,
                                            c0_f32,
                                        )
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
                                    mp_srcs.extend((ir_r("om0"), ir_r("ov0"), ir_r("op0")))
                                    mp_vals = [memref_d.load(r_src, [idx_p]) for r_src in mp_srcs]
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
                    op5_r, om5_r, ov5_r = ir_r("op5"), ir_r("om5"), ir_r("ov5")
                    # On Blackwell's large L2, scalar streaming (evict-first) on 180B shN rows
                    # thrashes shared cache-line sectors across neighboring visible rows at scale.
                    use_shn_cs = (not _is_blackwell()) or n_rows <= 524_288
                    if has_dyn_sh:
                        adeg_raw = memref_d.load(ir_r("n_act"), [c1_idx])
                        adeg_p1 = arith.addi(arith.maxsi(adeg_raw, c0_i32), c1_i32)
                        abands_dyn = arith.minsi(
                            arith.subi(arith.muli(adeg_p1, adeg_p1), c1_i32),
                            arith.constant(i32, active_bands),
                        )
                        act_elems_lim = arith.muli(abands_dyn, c3_i32)
                    else:
                        act_elems_lim = arith.constant(i32, active_elems)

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
                        r_n = memref_d.load(s_rows_r, [arith.index_cast(idx_ty, ai)])
                        r_n_idx = arith.index_cast(idx_ty, r_n)
                        col_n_idx = arith.index_cast(idx_ty, col_n)
                        g_idx_n = arith.addi(
                            base_off, arith.addi(arith.muli(r_n_idx, c_d_shn_idx), col_n_idx)
                        )
                        if need_shn_recon:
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
                            if need_dir_grad:
                                if_stg = scf.IfOp(stage_elem, has_else=True)
                                with ir.InsertionPoint(if_stg.then_block):
                                    band_n = arith.divui(col_n, c3_i32)
                                    ch_n = arith.subi(col_n, arith.muli(band_n, c3_i32))
                                    bv_off = arith.addi(
                                        arith.muli(r_n_idx, arith.constant(idx_ty, bv_stride)),
                                        arith.index_cast(idx_ty, band_n),
                                    )
                                    vo_off = arith.addi(
                                        arith.muli(r_n_idx, c3_idx), arith.index_cast(idx_ty, ch_n)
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
                                    sc_off = arith.addi(
                                        arith.muli(r_n_idx, arith.constant(idx_ty, c_stride)),
                                        col_n_idx,
                                    )
                                    memref_d.store(pv_c, ir_r("s_c"), [sc_off])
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
                                        pv_pre_val=pv_c,
                                    )
                                    scf.yield_([])
                                with ir.InsertionPoint(if_stg.else_block):
                                    _mlir_adam_elem(
                                        op5_r,
                                        om5_r,
                                        ov5_r,
                                        g_idx_n,
                                        c0_f32,
                                        lr_shn,
                                        b1_c,
                                        omb1_c,
                                        b2_c,
                                        omb2_c,
                                        eps_c,
                                        cop_cs=use_shn_cs,
                                        skip_zero_state=True,
                                    )
                                    scf.yield_([])
                            else:
                                if_gv = scf.IfOp(stage_elem, [f32], has_else=True)
                                with ir.InsertionPoint(if_gv.then_block):
                                    band_n = arith.divui(col_n, c3_i32)
                                    ch_n = arith.subi(col_n, arith.muli(band_n, c3_i32))
                                    bv_off = arith.addi(
                                        arith.muli(r_n_idx, arith.constant(idx_ty, bv_stride)),
                                        arith.index_cast(idx_ty, band_n),
                                    )
                                    vo_off = arith.addi(
                                        arith.muli(r_n_idx, c3_idx), arith.index_cast(idx_ty, ch_n)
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
                                )
                        else:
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
                            )
                        scf.yield_([arith.addi(k_val, arith.constant(i32, 256))])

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

    scratch_list: list[Any] = [
        plgpu.SMEM((rows_per_cta,), jnp.int32),
        plgpu.SMEM((4 if has_dense_reg else 3,), jnp.int32),
    ]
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
        out_specs_list.extend(jax.ShapeDtypeStruct((n_el,), jnp.float32) for _ in range(3))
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
    for k, (p, g, m, v) in enumerate(zip(params, grads, exp_avgs, exp_avg_sqs)):
        if k == 5 and not has_shN:
            flat_args.extend((dummy1, dummy1, dummy1, dummy1))
        else:
            g_arg = (
                dummy1
                if (k == 5 and fuse_shN)
                else (g if g.dtype == jnp.float32 else g.astype(jnp.float32)).reshape(-1)
            )
            flat_args.extend(
                (
                    (p if p.dtype == jnp.float32 else p.astype(jnp.float32)).reshape(-1),
                    g_arg,
                    (m if m.dtype == jnp.float32 else m.astype(jnp.float32)).reshape(-1),
                    (v if v.dtype == jnp.float32 else v.astype(jnp.float32)).reshape(-1),
                )
            )
    flat_args.append(
        (scales_act if scales_act.dtype == jnp.float32 else scales_act.astype(jnp.float32)).reshape(
            -1
        )
        if apply_exp_sigmoid
        else dummy1
    )
    flat_args.append(
        (
            opacities_act
            if opacities_act.dtype == jnp.float32
            else opacities_act.astype(jnp.float32)
        ).reshape(-1)
        if apply_exp_sigmoid
        else dummy1
    )
    flat_args.append((radii if radii.dtype == jnp.int32 else radii.astype(jnp.int32)).reshape(-1))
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
    if has_dyn_sh:
        assert active_sh_degree is not None
        flat_args.append(
            jnp.stack(
                [
                    jnp.asarray(n_active, dtype=jnp.int32).reshape(()),
                    jnp.asarray(active_sh_degree, dtype=jnp.int32).reshape(()),
                ]
            )
        )
    else:
        flat_args.append(jnp.asarray(n_active, dtype=jnp.int32).reshape(1))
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
        grid=(pl.cdiv(n_rows, rows_per_cta),),
        input_output_aliases=aliases,
        scratch_types=tuple(scratch_list),
        num_threads=2,
        compiler_params=_NO_REDUCE,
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
        else:
            p_outs.append(outs[out_idx].reshape(shapes[k]))
            m_outs.append(outs[out_idx + 1].reshape(shapes[k]))
            v_outs.append(outs[out_idx + 2].reshape(shapes[k]))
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


__all__ = [
    "prep_scales_opacities_pallas",
    "selective_adam_fused6_pallas",
    "selective_adam_pallas",
    "selective_adam_trainer_tail_pallas",
]
