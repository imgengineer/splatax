# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Kernel that writes a number to the memory of the host."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, llvm, memref as memref_d

from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, inline_mgpu
from ._mlir_flow import _compare, _if, _int


def write_to_host_pallas(count: Array, required: Array, address: Array) -> Array:
    """``count``, from a kernel that writes the report of ``required`` for ``PairReports``.

    Args:
        count: ``int32`` array ``(1,)``, which the kernel does not touch.
        required: Number to write, ``int32``, ``(1,)``.
        address: ``Slot.address``.
    """

    def kernel(count_ref, required_ref, address_ref, out_ref):
        del count_ref

        # JAX does not see the store. It keeps the kernel for a result that this function could change.
        @inline_mgpu(arg_types=(_REF_RO, _REF_RO, _REF_RW), return_type=())
        def _write(ctx, required, address, out):
            del ctx, out
            i32, i64, index = *map(ir.IntegerType.get_signless, (32, 64)), ir.IndexType.get()
            thread = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))

            def write() -> None:
                pairs, low, high = (
                    arith.extui(i64, memref_d.load(x, [arith.constant(index, i)]))
                    for x, i in ((required, 0), (address, 0), (address, 1))
                )
                bits = arith.constant(i64, 32)
                pointer = llvm.inttoptr(
                    llvm.PointerType.get(address_space=1), arith.ori(low, arith.shli(high, bits))
                )
                # A single store, so that the host never sees one half without the other.
                report = arith.ori(pairs, arith.shli(arith.constant(i64, 1), bits))
                llvm.store(report, pointer, alignment=8)

            _if(_compare("eq", thread, _int(0)), write)

        _write(required_ref, address_ref, out_ref)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((1,), jnp.int32),
        grid=(1,),
        input_output_aliases={0: 0},
    )(count, required, address)
