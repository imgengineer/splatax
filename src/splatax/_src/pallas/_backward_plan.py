# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tasks of the backward rasterizer, the longest first."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array, pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, llvm, memref as memref_d, scf

from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO
from ._mlir_flow import _compare, _if, _int, _pointer
from ._mlir_math import _mlir_lanes_with_same
from ._ptx import (
    _ptx_bar_warp_sync,
    _ptx_lanemask_lt,
    _ptx_ld_shared_i32,
    _ptx_popc,
    _ptx_red_shared_add_u32_1,
    _ptx_shfl_idx_i32,
    _ptx_st_global_v4_i32,
    _ptx_st_shared_i32,
    _smem_addr_u32,
    _smem_base_u32,
)

_WARPS: int = 32
_CLASSES: int = 32

#: Rows of 32 segments that a warp loads at once.
_ROWS: int = 8

#: A segment is long if it has more than this share of all pairs. With two tasks for each segment,
#: that is about 0.6 of the mean work of the 4,000 to 5,000 warps that run at once on a large GPU.
_LONG_SHARE: int = 3413


def mgpu_plan_backward(
    tails_1d: Array,
    ck_count: Array | None,
    ck_meta: Array | None,
    *,
    total_tiles: int,
    max_ckpts: int,
    stride: int,
) -> tuple[Array, Array]:
    """Sort the segments of the tile lists by their number of pairs, in half powers of two.

    Each list ends with the segment in ``tails_1d``, ``(first step, end)`` for each tile. Each of
    the ``ck_count`` checkpoints ends another one, with the tile and the end in ``ck_meta``. The
    lowest bits of the end say how often to double ``stride`` for its length. Segments without
    pairs are left out.

    Returns:
        ``(segments, counts)``: rows ``(tile, first step, end, checkpoint or -1)``, and the numbers
        of long segments, which come first and consist of four tasks, and of all tasks. The other
        segments consist of two.
    """
    n_max = total_tiles + max_ckpts
    block = 32 * _WARPS
    rows_at_once = min(_ROWS, pl.cdiv(n_max, block))
    in_arrays = [tails_1d, *([ck_count, ck_meta] if max_ckpts else [])]
    n_in = len(in_arrays)

    def kernel(*refs):
        @plgpu.inline_mgpu(
            arg_types=(*((_REF_RO,) * n_in), _REF_WO, _REF_WO, _REF_RW), return_type=()
        )
        def _run(ctx, *ir_args):
            del ctx
            _emit(ir_args[:n_in], *ir_args[n_in:])

        _run(*refs)

    def _emit(inputs, segments: ir.Value, counts: ir.Value, smem: ir.Value) -> None:
        index, i32 = ir.IndexType.get(), ir.IntegerType.get_signless(32)
        i64, none = ir.IntegerType.get_signless(64), _int(0)
        thread = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
        lane, warp = arith.andi(thread, _int(31)), arith.shrui(thread, _int(5))
        # Per warp and class, the number of segments, then their first place; places of the
        # classes; number of pairs.
        places = _smem_base_u32(smem)
        starts, total = (arith.addi(places, _int(4 * k)) for k in (block, block + _CLASSES))

        n_items = _int(total_tiles)
        if max_ckpts:
            count = memref_d.load(inputs[1], [arith.constant(index, 0)])
            n_items = arith.addi(n_items, arith.minui(count, _int(max_ckpts)))
        _ptx_st_shared_i32(none, _smem_addr_u32(places, thread))
        _if(_compare("eq", thread, none), lambda: _ptx_st_shared_i32(none, total))
        gpu_d.barrier()

        def load(item: ir.Value) -> tuple[ir.Value, ir.Value]:
            """The two numbers of a segment."""
            item = arith.minsi(item, arith.subi(n_items, _int(1)))
            at = _pointer(inputs[0], arith.shli(item, _int(1)))
            if max_ckpts:
                inner = arith.shli(arith.subi(item, _int(total_tiles)), _int(1))
                is_tail = _compare("slt", item, _int(total_tiles))
                at = llvm.select(is_tail, at, _pointer(inputs[2], inner))
            pair = llvm.inline_asm(
                ir.Type.parse("!llvm.struct<(i32, i32)>"),
                [at],
                "ld.global.v2.s32 {$0, $1}, [$2];",
                "=r,=r,l",
                has_side_effects=True,
            )
            return tuple(llvm.extractvalue(i32, pair, [k]) for k in range(2))

        def decode(item: ir.Value, x: ir.Value, y: ir.Value) -> list[ir.Value]:
            """Tile, first step, end, and checkpoint of a segment."""
            tile, first, end, checkpoint = item, x, y, _int(-1)
            if max_ckpts:
                inner_end = arith.andi(y, _int(-stride))
                length = arith.shli(_int(stride), arith.andi(y, _int(stride - 1)))
                is_tail = _compare("slt", item, _int(total_tiles))
                inner = (
                    x,
                    arith.subi(inner_end, length),
                    inner_end,
                    arith.subi(item, _int(total_tiles)),
                )
                tail = (tile, first, end, checkpoint)
                return [arith.select(is_tail, a, b) for a, b in zip(tail, inner, strict=True)]
            return [tile, first, end, checkpoint]

        def class_of(pairs: ir.Value) -> ir.Value:
            """From 0 to 30, two for each power of two, and 31 without pairs."""
            f32 = ir.F32Type.get()
            bits = arith.bitcast(i32, arith.sitofp(f32, arith.maxsi(pairs, _int(2))))
            kind = arith.maxsi(arith.subi(_int(286), arith.shrui(bits, _int(22))), none)
            return arith.select(_compare("sgt", pairs, none), kind, _int(_CLASSES - 1))

        def for_all_segments(body, state):
            """Loop over the segments of each lane. The loads of several rows overlap."""
            loop = scf.ForOp(thread, n_items, _int(_ROWS * block), state)
            with ir.InsertionPoint(loop.body):
                items = [
                    arith.addi(loop.induction_variable, _int(r * block))
                    for r in range(rows_at_once)
                ]
                loaded = [load(item) for item in items]
                state = list(loop.inner_iter_args)
                for item, (x, y) in zip(items, loaded, strict=True):
                    segment = decode(item, x, y)
                    pairs = arith.maxsi(arith.subi(segment[2], segment[1]), none)
                    pairs = arith.select(_compare("slt", item, n_items), pairs, none)
                    state = body(segment, pairs, class_of(pairs), state)
                scf.yield_(state)
            return list(loop.results)

        own_places = _smem_addr_u32(places, arith.shli(warp, _int(5)))

        def count_one(segment, pairs, kind, state):
            del segment
            _ptx_red_shared_add_u32_1(_smem_addr_u32(own_places, kind))
            return [arith.addi(state[0], pairs)]

        (pairs,) = for_all_segments(count_one, [none])
        for delta in (16, 8, 4, 2, 1):
            pairs = arith.addi(pairs, _shuffled(pairs, arith.xori(lane, _int(delta))))
        _if(_compare("eq", lane, none), lambda: _shared_add(total, pairs))
        gpu_d.barrier()

        def add_up():
            """The first warp turns the numbers into places, each lane for a class."""
            column, before = _smem_addr_u32(places, lane), none
            for w in range(_WARPS):
                here = _ptx_ld_shared_i32(column, 4 * w * _CLASSES)
                _ptx_st_shared_i32(before, column, 4 * w * _CLASSES)
                before = arith.addi(before, here)
            up_to = before
            for delta in (1, 2, 4, 8, 16):
                other = _shuffled(up_to, arith.maxsi(arith.subi(lane, _int(delta)), none))
                is_after = _compare("sge", lane, _int(delta))
                up_to = arith.addi(up_to, arith.select(is_after, other, none))
            start = arith.subi(up_to, before)
            _ptx_st_shared_i32(start, _smem_addr_u32(starts, lane))
            least = class_of(arith.divui(_ptx_ld_shared_i32(total), _int(_LONG_SHARE)))
            n_long, n_segments = _shuffled(start, least), _shuffled(start, _int(_CLASSES - 1))
            n_tasks = arith.shli(arith.addi(n_segments, n_long), _int(1))

            def store():
                memref_d.store(n_long, counts, [arith.constant(index, 0)])
                memref_d.store(n_tasks, counts, [arith.constant(index, 1)])

            _if(_compare("eq", lane, none), store)

        _if(_compare("eq", warp, none), add_up)
        gpu_d.barrier()

        lanes_below = _ptx_lanemask_lt()

        def place(segment, pairs, kind, state):
            has_pairs = _compare("sgt", pairs, none)
            same = _mlir_lanes_with_same(kind, 5, has_pairs)
            below = arith.andi(same, lanes_below)
            at = _smem_addr_u32(own_places, kind)
            first = _ptx_ld_shared_i32(at)
            _ptx_bar_warp_sync()
            is_leader = arith.andi(has_pairs, _compare("eq", below, none))
            _if(is_leader, lambda: _ptx_st_shared_i32(arith.addi(first, _ptx_popc(same)), at))
            _ptx_bar_warp_sync()

            def store():
                row = arith.addi(
                    _ptx_ld_shared_i32(_smem_addr_u32(starts, kind)),
                    arith.addi(first, _ptx_popc(below)),
                )
                offset = arith.shli(arith.extsi(i64, row), arith.constant(i64, 2))
                _ptx_st_global_v4_i32(*segment, segments, offset)

            _if(has_pairs, store)
            return state

        for_all_segments(place, [])

    def _shuffled(x: ir.Value, lane: ir.Value) -> ir.Value:
        return _ptx_shfl_idx_i32(x, lane)

    def _shared_add(address: ir.Value, x: ir.Value) -> None:
        mgpu.utils.inline_ptx(
            "red.relaxed.cta.shared::cta.add.u32 [$0], $1;", address, x, has_side_effects=True
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((4 * n_max,), jnp.int32),
            jax.ShapeDtypeStruct((2,), jnp.int32),
        ),
        grid=(1,),
        scratch_types=(plgpu.SMEM((block + _CLASSES + 1,), jnp.int32),),
        uninit_outputs=True,
        num_threads=_WARPS // 4,
        pdl_wait=True,
        pdl_launch=True,
    )(*in_arrays)
