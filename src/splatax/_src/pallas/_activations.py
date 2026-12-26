# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU kernel for the activations of scales and opacities."""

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

from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_WO
from ._ptx import (
    _mlir_sigmoid,
    _ptx_ld_global_v4_f32,
    _ptx_st_global_v4_f32,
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
