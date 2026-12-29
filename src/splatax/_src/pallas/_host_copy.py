# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Copy of an array from the memory of the host, as a kernel."""

from __future__ import annotations

import jax
from jax import Array, pallas as pl
from jax.extend.core import Primitive
from jax.interpreters import mlir
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, llvm

from ._mgpu import _is_blackwell, mgpu_call
from ._mgpu_mem import _REF_RO, _REF_WO, inline_mgpu
from ._mlir_flow import _compare, _if, _int, _while
from ._ptx import (
    _global_address,
    _ptx_ld_global_v4_i32,
    _ptx_ld_global_v8_i32,
    _ptx_st_global_v4_i32,
    _ptx_st_global_v8_i32,
)

#: Threads of a block, and the largest number of blocks. Each thread waits for one vector at a time,
#: which is just enough for the bandwidth of PCIe. With more, the kernels that run at the same time
#: would wait longer for their own memory.
_NUM_THREADS = 256
_MAX_BLOCKS = 8

# The same array, but JAX does not know that it is in the memory of the host. Otherwise, it would
# refuse to pass it on together with other arrays.
_as_operand = Primitive("as_operand")
_as_operand.def_abstract_eval(lambda x: x.update(memory_space=jax.memory.Space.Device))
mlir.register_lowering(_as_operand, lambda _, x: [x])


def copy_from_host_pallas(x: Array, into: Array, after: Array) -> Array:
    """Copy ``x``, which is in ``pinned_host`` memory, to the memory of ``into``.

    The kernel does not read ``after``, but it starts only when this array is ready.

    ``jax.device_put`` within ``jax.jit`` copies as well, but XLA then ends the CUDA graph, and the
    GPU has nothing to do until the next one starts.
    """
    num_bytes = x.size * x.dtype.itemsize
    words = 8 if _is_blackwell() else 4  # of a vector
    num_vectors, num_left = divmod(num_bytes, 4 * words)
    blocks = min(max(pl.cdiv(num_vectors, _NUM_THREADS), 1), _MAX_BLOCKS)

    def kernel(x_ref, into_ref, after_ref, copy_ref):
        del into_ref, after_ref

        @inline_mgpu(arg_types=(_REF_RO, _REF_WO), return_type=())
        def _copy(ctx, source, target):
            del ctx
            i8, i32, i64 = (ir.IntegerType.get_signless(n) for n in (8, 32, 64))
            thread = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            block = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            first = arith.addi(arith.muli(block, _int(_NUM_THREADS)), thread)

            def copy_vector(i: ir.Value) -> list[ir.Value]:
                at = arith.muli(arith.extui(i64, i), arith.constant(i64, words))
                if words == 8:
                    _ptx_st_global_v8_i32(_ptx_ld_global_v8_i32(source, at), target, at)
                else:
                    _ptx_st_global_v4_i32(*_ptx_ld_global_v4_i32(source, at), target, at)
                return [arith.addi(i, _int(blocks * _NUM_THREADS))]

            def copy_byte() -> None:
                end = arith.constant(i64, num_bytes - num_left)
                at = arith.addi(end, arith.extui(i64, first))
                byte = llvm.load(i8, _global_address(source, at, i8))
                llvm.store(byte, _global_address(target, at, i8))

            _while([i32], [first], lambda i: _compare("ult", i, _int(num_vectors)), copy_vector)
            if num_left:
                _if(_compare("ult", first, _int(num_left)), copy_byte)

        _copy(x_ref, copy_ref)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct(x.shape, x.dtype),
        grid=(blocks,),
        input_output_aliases={1: 0},
        num_threads=_NUM_THREADS // 128,
    )(_as_operand.bind(x), into, after)
