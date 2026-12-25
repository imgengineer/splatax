# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU SelectiveAdam (single-tensor and fused 6-tensor + trainer tail) kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import (
    cdiv,
    mosaic_gpu as plgpu,
)
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    math as math_d,
    memref as memref_d,
    scf,
)

from ._adam_common import (
    _INV_SH_C0 as _INV_SH_C0,
    _SHN_CS_MAX_ROWS_BLACKWELL as _SHN_CS_MAX_ROWS_BLACKWELL,
    _mlir_adam_elem as _mlir_adam_elem,
)
from ._adam_tail import selective_adam_trainer_tail_pallas as selective_adam_trainer_tail_pallas
from ._mcmc_noise import mcmc_inject_noise_pallas as mcmc_inject_noise_pallas
from ._mgpu import _is_blackwell, mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _check_i32_offsets
from ._ptx import (
    _mlir_sigmoid,
    _ptx_ld_global_cs_f32,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v8_f32,
    _ptx_rcp_approx,
    _ptx_st_global_cs_v4_f32,
    _ptx_st_global_cs_v8_f32,
    _ptx_st_global_v4_f32,
    _ptx_vote_any,
)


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
    _check_i32_offsets(n_elems)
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
    _check_i32_offsets(*elems_act)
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


__all__ = [
    "mcmc_inject_noise_pallas",
    "prep_scales_opacities_pallas",
    "selective_adam_fused6_pallas",
    "selective_adam_pallas",
    "selective_adam_trainer_tail_pallas",
]
