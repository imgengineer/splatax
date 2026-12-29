# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU kernel for the colors of the visible Gaussians in a training step."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, memref as memref_d, scf

from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_WO, _check_i32_offsets, _extract_splat, inline_mgpu
from ._ptx import _ptx_ld_global_v2_i32
from ._sh_common import _mlir_sh_color, _mlir_view_sh_bases

_THREADS = 256


def sh_colors_pallas(
    means: Array,
    centers: Array,
    sh0: Array,
    shN: Array,
    radii: Array,
    degree: Array,
    gate: tuple[Array, Array] | None,
) -> Array:
    """See :func:`splatax._src.ops.sh_colors.sh_colors`."""
    n, bands, num_cameras = means.shape[0], shN.shape[1], centers.shape[0]
    max_degree = math.isqrt(bands + 1) - 1
    _check_i32_offsets(shN.size, 3 * num_cameras * n)
    gates = () if gate is None else (gate[0].reshape(-1), jnp.reshape(gate[1], (1,)))
    arrays = (means, centers, sh0, shN, radii.astype(jnp.int32), degree, *gates)

    def kernel(*refs):
        @inline_mgpu(
            arg_types=(
                *(_REF_RO,) * len(arrays),
                _REF_WO,
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def body(ctx, *args):
            del ctx
            means_r, centers_r, sh0_r, shN_r, radii_r, degree_r, *gate_r, out_r, camera, block = (
                args
            )
            index = ir.IndexType.get()
            i32, i64 = (ir.IntegerType.get_signless(bits) for bits in (32, 64))
            f32 = ir.F32Type.get()
            camera, block = _extract_splat(camera), _extract_splat(block)
            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            row = arith.addi(arith.muli(block, arith.constant(i32, _THREADS)), tid)
            zero = arith.constant(f32, 0.0)

            def at(i: ir.Value, columns: int, k: int = 0) -> ir.Value:
                first = arith.muli(arith.index_cast(index, i), arith.constant(index, columns))
                return arith.addi(first, arith.constant(index, k))

            if_row = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, row, arith.constant(i32, n)))
            with ir.InsertionPoint(if_row.then_block):
                cell = arith.addi(arith.muli(camera, arith.constant(i32, n)), row)
                address = arith.shli(arith.extsi(i64, cell), arith.constant(i64, 1))
                radius_x, radius_y = _ptx_ld_global_v2_i32(radii_r, address)
                smaller = arith.minsi(radius_x, radius_y)
                is_seen = arith.cmpi(arith.CmpIPredicate.sgt, smaller, arith.constant(i32, 0))
                if_seen = scf.IfOp(is_seen, [f32] * 3, has_else=True)
                with ir.InsertionPoint(if_seen.then_block):
                    active = memref_d.load(degree_r, [arith.constant(index, 0)])
                    if gate_r:
                        moment = memref_d.load(gate_r[0], [arith.index_cast(index, row)])
                        limit = memref_d.load(gate_r[1], [arith.constant(index, 0)])
                        is_kept = arith.cmpf(arith.CmpFPredicate.OGT, moment, limit)
                        active = arith.select(is_kept, active, arith.constant(i32, 0))
                    color = _mlir_sh_color(
                        [memref_d.load(sh0_r, [at(row, 3, c)]) for c in range(3)],
                        shN_r,
                        arith.index_cast(index, row),
                        lambda: _mlir_view_sh_bases(
                            means_r, at(row, 3), centers_r, camera, False, max_degree
                        ),
                        bands,
                        active,
                    )
                    scf.yield_(color)
                with ir.InsertionPoint(if_seen.else_block):
                    scf.yield_([zero] * 3)
                for c, x in enumerate(if_seen.results):
                    memref_d.store(x, out_r, [at(cell, 3, c)])
                scf.yield_([])

        body(*refs, mgpu_program_id(0), mgpu_program_id(1))

    colors = mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((num_cameras * n * 3,), jnp.float32),
        grid=(num_cameras, cdiv(n, _THREADS)),
        uninit_outputs=True,
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(*(x.reshape(-1) for x in arrays))
    return colors.reshape(num_cameras, n, 3)
