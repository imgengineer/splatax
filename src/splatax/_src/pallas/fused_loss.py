# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU kernels for the L1 + SSIM loss and the geometry losses of 2DGS."""

from __future__ import annotations

import functools
import itertools
import math
from collections.abc import Callable, Sequence

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, math as math_d, memref as memref_d, scf

from ..loss_tiles import (
    _OUTPUTS,
    _PAIRS,
    _ROWS,
    _THREADS,
    _VECTORS,
    LOSS_3DGS,
    LossTerms,
    _shared_memory,
    _tile_size,
    _window,
)
from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat, inline_mgpu
from ._mlir_math import _mlir_warp_sum_f32
from ._ptx import (
    _ptx_abs,
    _ptx_copy_i32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_v2_f32,
    _ptx_ld_shared_v4_f32,
    _ptx_rcp_approx,
    _ptx_rcp_rn,
    _ptx_st_shared_f32,
    _ptx_st_shared_v2_f32,
    _ptx_st_shared_v4_f32,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._worklist import mgpu_planar_snake_2d


def _fixed_order_sum_pallas(vals_1d: Array) -> Array:
    """Single-CTA bit-exact reproducible sum over a 1D FP32 tile-loss array."""
    n = int(vals_1d.shape[0])
    if n <= 1:
        return vals_1d.reshape(1) if n == 1 else jnp.zeros((1,), dtype=jnp.float32)

    def kernel(in_ref, out_ref, wsum_sm):
        @inline_mgpu(arg_types=(_REF_RO, _REF_WO, _REF_RW), return_type=())
        def _run_sum(ctx, ir_in, ir_out, s_w):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            c0_i32 = arith.constant(i32, 0)
            c0_f32 = arith.constant(f32, 0.0)
            c_n = arith.constant(i32, n)
            c_step = arith.constant(i32, 256)
            b_sw = _smem_base_u32(s_w)

            loop = scf.ForOp(tid_i32, c_n, c_step, [c0_f32])
            with ir.InsertionPoint(loop.body):
                i_v = loop.induction_variable
                v = memref_d.load(ir_in, [arith.index_cast(idx_ty, i_v)])
                scf.yield_([arith.addf(loop.inner_iter_args[0], v)])
            w_acc = _mlir_warp_sum_f32(loop.results[0])
            if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32))
            with ir.InsertionPoint(if_l0.then_block):
                _ptx_st_shared_f32(w_acc, _smem_addr_u32(b_sw, warp_i32))
                scf.yield_([])
            gpu_d.barrier()
            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                tot = _ptx_ld_shared_f32(b_sw, 0)
                for w in range(1, 8):
                    tot = arith.addf(tot, _ptx_ld_shared_f32(b_sw, w * 4))
                memref_d.store(tot, ir_out, [arith.constant(idx_ty, 0)])
                scf.yield_([])

        _run_sum(in_ref, out_ref, wsum_sm)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((1,), jnp.float32),
        grid=(1,),
        uninit_outputs=True,
        scratch_types=(plgpu.SMEM((8,), jnp.float32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(vals_1d)


def _single_pass_fused_loss_pallas(
    pred_1d: Array,
    targets_1d: Sequence[Array],
    num_images: int,
    height: int,
    width: int,
    uint8_target: bool,
    pred_stride: int = 3,
    terms: LossTerms = LOSS_3DGS,
) -> tuple[Array, Array]:
    """Mean of the ``terms`` for flat images and its gradient, in one pass.

    There is one target for each image, or a single one with all of them.

    A block goes through a tile of the image from top to bottom, four rows of the three channels in
    a step. With x the prediction and y the target, a step has three phases:

    1. Along the rows, the weighted means of x, y, x^2 + y^2 and x y.
    2. Along the columns, the means of these means, which give the SSIM of a pixel and its
       derivatives by the four, and then the means of the derivatives.
    3. Along the rows, the means of these, which give the gradient.

    Along the columns, a thread keeps the sums that are not complete yet in registers, 10 for a
    window of 11 pixels, and adds each new row to all of them. Shared memory therefore only holds
    the rows of one step. Loads from global memory start one or two phases before the values are
    used, and wait in registers as well. A block takes nearly all registers of an SM.
    """
    taps, radius = terms.window_size, terms.window_size // 2
    tile_w, tile_h = _tile_size(height, width, radius, num_images)
    columns, rows = cdiv(width, tile_w), cdiv(height, tile_h)
    num_tiles = rows * columns
    stats_w, input_w = tile_w + 2 * radius, tile_w + 4 * radius
    stats_groups, tile_groups = cdiv(stats_w, _OUTPUTS), cdiv(tile_w, _OUTPUTS)
    inputs, slots = _OUTPUTS + taps - 1, 3 * _ROWS
    vectors_at, num_bytes = _shared_memory(tile_w, radius)
    size = float(num_images * width * height * 3)

    def kernel(pred_ref, *refs):
        *target_refs, loss_ref, grad_ref, scratch = refs
        block = mgpu_program_id(0)
        image = block // num_tiles
        tile_y, tile_x = mgpu_planar_snake_2d(block % num_tiles, rows, columns, tile_width=8)

        @inline_mgpu(
            arg_types=(
                *(_REF_RO, _REF_WO, _REF_WO, _REF_RW),
                *[plgpu.Layout.WG_SPLAT] * 3,
                *[_REF_RO] * len(target_refs),
            ),
            return_type=(),
        )
        def _run_loss(ctx, pred_r, loss_r, grad_r, scratch_r, tile_x, tile_y, image, *target_rs):
            del ctx
            index = ir.IndexType.get()
            i32, f32 = ir.IntegerType.get_signless(32), ir.F32Type.get()

            def ci(v: int) -> ir.Value:
                return arith.constant(i32, v)

            def cf(v: float) -> ir.Value:
                return arith.constant(f32, v)

            def add(a: ir.Value, b: ir.Value | int) -> ir.Value:
                return arith.addi(a, ci(b) if isinstance(b, int) else b)

            def mul(a: ir.Value, b: int) -> ir.Value:
                return arith.muli(a, ci(b))

            def split(a: ir.Value, b: int) -> tuple[ir.Value, ir.Value]:
                """Quotient and remainder."""
                quotient = arith.divui(a, ci(b))
                return quotient, arith.subi(a, mul(quotient, b))

            def is_(relation: str, a: ir.Value, b: ir.Value | int) -> ir.Value:
                b = ci(b) if isinstance(b, int) else b
                return arith.cmpi(getattr(arith.CmpIPredicate, relation), a, b)

            def both(a: ir.Value, *others: ir.Value) -> ir.Value:
                return functools.reduce(arith.andi, others, a)

            fma, weights = math_d.fma, [cf(w) for w in _window(taps)]
            zero, one = cf(0.0), cf(1.0)
            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            tile_x, tile_y, image = map(_extract_splat, (tile_x, tile_y, image))
            target_r, first_target = target_rs[0], mul(image, height * width * 3)
            if len(target_rs) > 1:
                first_target = ci(0)
                for k, other in enumerate(target_rs[1:], 1):
                    target_r = arith.select(is_("eq", image, k), other, target_r)
            first_pred = mul(image, height * width * pred_stride)
            x0, y0 = mul(tile_x, tile_w), mul(tile_y, tile_h)
            tile_rows = arith.minsi(ci(tile_h), arith.subi(ci(height), y0))
            last_row = arith.minsi(add(add(y0, tile_rows), 2 * radius), ci(height))
            num_steps = arith.divui(add(tile_rows, 4 * radius + _ROWS - 1), ci(_ROWS))

            # Along the rows, a thread works on one row of a channel and on a group of outputs.
            smem = _smem_base_u32(scratch_r)
            group, slot = split(tid, slots)
            pairs_r = add(smem, mul(add(mul(group, _OUTPUTS * _PAIRS), slot), 8))
            vectors_r = add(smem, mul(add(mul(group, _OUTPUTS * _VECTORS), slot), 16))
            # Along the columns, it works on one column of a channel, or on none.
            is_column = is_("ult", tid, 3 * stats_w)
            channel, column = split(arith.select(is_column, tid, ci(0)), stats_w)
            vectors_c = add(smem, mul(add(mul(column, _VECTORS), mul(channel, _ROWS)), 16))
            in_image = both(is_column, is_("ult", add(add(x0, column), -radius), width))
            in_tile = both(in_image, is_("ult", add(column, -radius), tile_w))

            def load_pixels(x: ir.Value, y: ir.Value, channel: ir.Value, exists, offsets):
                """Start to load pixels of both images, 0 where they do not exist.

                ``offsets`` are their distances to ``(x, y)``. Also returns the index of ``(x, y)``
                in the prediction.
                """
                pixel = add(mul(y, width), x)
                pred_i, target_i = (
                    arith.index_cast(index, add(first, add(mul(pixel, n), channel)))
                    for first, n in ((first_pred, pred_stride), (first_target, 3))
                )
                images = (pred_r, pred_i, pred_stride), (target_r, target_i, 3)
                no_target = ci(0) if uint8_target else zero
                pixels = []
                for is_there, offset in zip(exists, offsets, strict=True):
                    if_there = scf.IfOp(is_there, [f32, no_target.type], has_else=True)
                    with ir.InsertionPoint(if_there.then_block):
                        a, b = (
                            memref_d.load(ref, [arith.addi(i, arith.constant(index, offset * n))])
                            for ref, i, n in images
                        )
                        scf.yield_([a, arith.extui(i32, b) if uint8_target else b])
                    with ir.InsertionPoint(if_there.else_block):
                        scf.yield_([zero, no_target])
                    pixels.append(tuple(if_there.results))
                return pred_i, pixels

            def to_float(target: ir.Value) -> ir.Value:
                if not uint8_target:
                    return target
                # Without the copy, the conversion follows the load and waits for the memory.
                return arith.mulf(arith.uitofp(f32, _ptx_copy_i32(target)), cf(1.0 / 255.0))

            def load_rows(step: ir.Value) -> list[tuple[ir.Value, ir.Value, list]]:
                """Start to load the rows of a step. A thread loads one column of a channel.

                The first threads also load a pixel of the up to 30 columns that are left over.
                """
                parts, tid_ = [], _ptx_copy_i32(tid)
                y = add(add(y0, mul(step, _ROWS)), -2 * radius)
                for k in range(cdiv(3 * input_w, _THREADS)):
                    i, row, num_rows = tid_, ci(0), _ROWS
                    if k > 0:
                        row, i = split(tid_, 32)
                        i, num_rows = add(i, _THREADS), 1
                    is_mine = both(is_("ult", i, 3 * input_w), is_("ult", row, _ROWS))
                    column, channel = split(i, 3)
                    x, y_k = add(add(x0, column), -2 * radius), add(y, row)
                    is_inside = both(is_mine, is_("ult", x, width))
                    exists = [
                        both(is_inside, is_("ult", add(y_k, r), last_row)) for r in range(num_rows)
                    ]
                    offsets = [r * width for r in range(num_rows)]
                    _, pixels = load_pixels(x, y_k, channel, exists, offsets)
                    at = add(mul(column, _PAIRS), add(mul(channel, _ROWS), row))
                    parts.append((is_mine, add(smem, mul(at, 8)), pixels))
                return parts

            def store_rows(parts: list[tuple[ir.Value, ir.Value, list]]) -> None:
                for is_mine, address, pixels in parts:
                    if_mine = scf.IfOp(is_mine)
                    with ir.InsertionPoint(if_mine.then_block):
                        for r, (x, y) in enumerate(pixels):
                            _ptx_st_shared_v2_f32(x, to_float(y), address, 8 * r)
                        scf.yield_([])

            def output_pixels(step: ir.Value):
                """Position of the first output of this thread, and which of the outputs exist."""
                group, slot = split(_ptx_copy_i32(tid), slots)
                channel, row = split(slot, _ROWS)
                row = add(add(mul(step, _ROWS), row), -4 * radius)
                first = mul(group, _OUTPUTS)
                x = add(x0, first)
                left = arith.minsi(arith.subi(ci(tile_w), first), arith.subi(ci(width), x))
                is_row = is_("ult", row, tile_rows)
                exists = [both(is_row, is_("sgt", left, o)) for o in range(_OUTPUTS)]
                return (x, add(y0, row), channel), exists

            def means_along_rows(load_input: Callable[[int], tuple], num_values: int) -> list[list]:
                """Weighted means of 11 neighbors in a row, for each value and output."""
                sums: list[list] = [[None] * _OUTPUTS for _ in range(num_values)]
                for i in range(inputs):
                    values = load_input(i)
                    for o in range(max(0, i - taps + 1), min(i + 1, _OUTPUTS)):
                        for q, v in enumerate(values):
                            w, old = weights[i - o], sums[q][o]
                            sums[q][o] = arith.mulf(v, w) if old is None else fma(v, w, old)
                return sums

            def add_row(sums: list[list[ir.Value]], values: Sequence[ir.Value]) -> list[ir.Value]:
                """Add a row to the sums along the columns, and return those that are complete.

                ``sums[q][k]`` is the sum so far around the row ``k`` rows after the next one that
                becomes complete.
                """
                complete = []
                for s, v in zip(sums, values, strict=True):
                    complete.append(fma(v, weights[0], s[0]))
                    s[:] = [fma(v, weights[k], s[k]) for k in range(1, taps - 1)]
                    s.append(arith.mulf(v, weights[0]))
                return complete

            def ssim_and_derivatives(mx, my, squares, xy, exists) -> tuple[ir.Value, ...]:
                """SSIM and its derivatives by the means of x, x^2 + y^2 and x y.

                The first and the third lack a factor 2. The second gets the same factor from the
                derivative of x^2, so the gradient is multiplied by it at the end.
                """
                mean_squares, product = fma(mx, mx, arith.mulf(my, my)), arith.mulf(mx, my)
                inv_a = _ptx_rcp_approx(arith.addf(mean_squares, cf(1e-4)))
                inv_b = _ptx_rcp_approx(arith.addf(arith.subf(squares, mean_squares), cf(9e-4)))
                c = fma(cf(2.0), product, cf(1e-4))
                d = fma(cf(2.0), arith.subf(xy, product), cf(9e-4))
                inv_ab = arith.select(exists, arith.mulf(inv_a, inv_b), zero)
                by_xy = arith.mulf(c, inv_ab)
                ssim = arith.mulf(by_xy, d)
                by_x = fma(
                    arith.mulf(my, arith.subf(d, c)),
                    inv_ab,
                    arith.mulf(arith.mulf(mx, ssim), arith.subf(inv_b, inv_a)),
                )
                return ssim, by_x, arith.negf(arith.mulf(ssim, inv_b)), by_xy

            store_rows(load_rows(ci(0)))
            gpu_d.barrier()
            num_sums = taps - 1
            loop = scf.ForOp(ci(0), num_steps, ci(1), [zero] * (7 * num_sums + 1))
            with ir.InsertionPoint(loop.body):
                step, args = loop.induction_variable, list(loop.inner_iter_args)
                sums = [args[q * num_sums : (q + 1) * num_sums] for q in range(7)]
                loss = args[-1]
                next_rows = load_rows(add(step, 1))

                # 1. The means of x, y, x^2 + y^2 and x y along the rows.
                if_group = scf.IfOp(is_("ult", group, stats_groups))
                with ir.InsertionPoint(if_group.then_block):

                    def products(i: int) -> tuple[ir.Value, ...]:
                        x, y = _ptx_ld_shared_v2_f32(pairs_r, i * _PAIRS * 8)
                        return x, y, fma(x, x, arith.mulf(y, y)), arith.mulf(x, y)

                    for o, means in enumerate(zip(*means_along_rows(products, 4), strict=True)):
                        _ptx_st_shared_v4_f32(*means, vectors_r, vectors_at + o * _VECTORS * 16)
                    scf.yield_([])
                gpu_d.barrier()

                # 2. These along the columns, and then the derivatives, which take their place.
                position, exists = output_pixels(step)
                pred_i, pixels = load_pixels(*position, exists, range(_OUTPUTS))
                has_ssim = is_("sge", step, cdiv(2 * radius + 1 - _ROWS, _ROWS))
                first_row = add(mul(step, _ROWS), -3 * radius)
                for j in range(_ROWS):
                    offset = vectors_at + 16 * j
                    means = add_row(sums[:4], _ptx_ld_shared_v4_f32(vectors_c, offset))
                    if_ssim = scf.IfOp(has_ssim, [f32] * (3 * num_sums + 1), has_else=True)
                    with ir.InsertionPoint(if_ssim.then_block):
                        row = add(first_row, j)
                        is_there = both(in_image, is_("ult", add(row, y0), height))
                        ssim, *derivatives = ssim_and_derivatives(*means, is_there)
                        counts = both(in_tile, is_("ult", row, tile_rows))
                        weight = arith.select(counts, cf(terms.ssim), zero)
                        new_loss = fma(weight, arith.subf(one, ssim), loss)
                        new_sums = [list(s) for s in sums[4:]]
                        complete = add_row(new_sums, derivatives)
                        if_column = scf.IfOp(is_column)
                        with ir.InsertionPoint(if_column.then_block):
                            _ptx_st_shared_v4_f32(*complete, zero, vectors_c, offset)
                            scf.yield_([])
                        scf.yield_([*itertools.chain(*new_sums), new_loss])
                    with ir.InsertionPoint(if_ssim.else_block):
                        scf.yield_([*itertools.chain(*sums[4:]), loss])
                    *new, loss = if_ssim.results
                    sums[4:] = [new[q * num_sums : (q + 1) * num_sums] for q in range(3)]
                store_rows(next_rows)
                gpu_d.barrier()

                # 3. The derivatives along the rows, and the gradient.
                has_outputs = is_("sge", step, cdiv(4 * radius + 1 - _ROWS, _ROWS))
                is_output = both(has_outputs, is_("ult", group, tile_groups))
                if_output = scf.IfOp(is_output, [f32], has_else=True)
                with ir.InsertionPoint(if_output.then_block):

                    def derivatives_of(i: int) -> tuple[ir.Value, ...]:
                        return _ptx_ld_shared_v4_f32(vectors_r, vectors_at + i * _VECTORS * 16)[:3]

                    total, means = loss, means_along_rows(derivatives_of, 3)
                    for o, (by_x, by_squares, by_xy) in enumerate(zip(*means, strict=True)):
                        x, y = pixels[o][0], to_float(pixels[o][1])
                        difference = arith.subf(x, y)
                        total = fma(cf(terms.l1), _ptx_abs(difference), total)
                        # The weight with the sign of the difference, and 0 without a difference.
                        most = terms.l1 / size
                        direct = arith.maximumf(arith.mulf(difference, cf(1e30)), cf(-most))
                        direct = arith.minimumf(direct, cf(most))
                        if terms.l2:
                            total = fma(arith.mulf(cf(terms.l2), difference), difference, total)
                            direct = fma(cf(2.0 * terms.l2 / size), difference, direct)
                        by_x = fma(y, by_xy, fma(x, by_squares, by_x))
                        grad = fma(cf(-2.0 * terms.ssim / size), by_x, direct)
                        if_there = scf.IfOp(exists[o])
                        with ir.InsertionPoint(if_there.then_block):
                            at = arith.addi(pred_i, arith.constant(index, o * pred_stride))
                            memref_d.store(grad, grad_r, [at])
                            if pred_stride == 4:
                                if_red = scf.IfOp(is_("ult", slot, _ROWS))
                                with ir.InsertionPoint(if_red.then_block):
                                    at = arith.addi(at, arith.constant(index, 3))
                                    memref_d.store(zero, grad_r, [at])
                                    scf.yield_([])
                            scf.yield_([])
                    scf.yield_([total])
                with ir.InsertionPoint(if_output.else_block):
                    scf.yield_([loss])
                gpu_d.barrier()
                scf.yield_([*itertools.chain(*sums), if_output.results[0]])

            # The loss of the tile, always added in the same order.
            total, (warp, lane) = _mlir_warp_sum_f32(loop.results[-1]), split(tid, 32)
            if_lane = scf.IfOp(is_("eq", lane, 0))
            with ir.InsertionPoint(if_lane.then_block):
                _ptx_st_shared_f32(total, add(smem, mul(warp, 4)))
                scf.yield_([])
            gpu_d.barrier()
            if_thread = scf.IfOp(is_("eq", tid, 0))
            with ir.InsertionPoint(if_thread.then_block):
                warp_sums = [_ptx_ld_shared_f32(smem, 4 * w) for w in range(_THREADS // 32)]
                total = arith.mulf(functools.reduce(arith.addf, warp_sums), cf(1.0 / size))
                tile = add(mul(add(mul(image, rows), tile_y), columns), tile_x)
                memref_d.store(total, loss_r, [arith.index_cast(index, tile)])
                scf.yield_([])

        _run_loss(pred_ref, loss_ref, grad_ref, scratch, tile_x, tile_y, image, *target_refs)

    losses, grad = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((num_images * num_tiles,), jnp.float32),
            jax.ShapeDtypeStruct(pred_1d.shape, jnp.float32),
        ),
        grid=(num_images * num_tiles,),
        uninit_outputs=True,
        scratch_types=(plgpu.SMEM((num_bytes // 4,), jnp.float32),),
        num_threads=_THREADS // 128,
        pdl_wait=True,
        pdl_launch=True,
    )(pred_1d, *targets_1d)
    return _fixed_order_sum_pallas(losses), grad


def fused_loss_and_grad_pallas(
    prediction: Array, target: Array | Sequence[Array], terms: LossTerms = LOSS_3DGS
) -> tuple[Array, Array]:
    """Mean of the ``terms`` and its image gradient via single-pass Mosaic GPU.

    Accepts ``prediction`` of shape ``(..., H, W, 3)`` (RGB) or ``(..., H, W, 4)`` (2DGS RGBD, where
    channel 3 is ignored in the loss and receives exact zero gradient) with RGB ``target``
    of shape ``(..., H, W, 3)``, or a sequence with a target for each image.
    """
    *batch, height, width, channels = prediction.shape
    targets = target if isinstance(target, (list, tuple)) else (target,)
    num_images = math.prod(batch)
    size = num_images * height * width * 3
    if (
        channels not in (3, 4)
        or any(x.shape[-3:] != (height, width, 3) for x in targets)
        or sum(x.size for x in targets) != size
        or len(targets) not in (1, num_images)
    ):
        raise ValueError("L1+SSIM expects HWC RGB(D) prediction and matching HWC RGB target")
    if size == 0:
        return jnp.float32(0.0), jnp.zeros_like(prediction, dtype=jnp.float32)
    uint8_target = targets[0].dtype == jnp.uint8
    p_1d = prediction.astype(jnp.float32).reshape(-1)
    ts_1d = [x if uint8_target else x.astype(jnp.float32) for x in targets]

    loss_1, grad = _single_pass_fused_loss_pallas(
        p_1d,
        [x.reshape(-1) for x in ts_1d],
        num_images,
        height,
        width,
        uint8_target,
        pred_stride=channels,
        terms=terms,
    )
    return loss_1[0], grad.reshape(prediction.shape)


def fused_2dgs_geom_loss_and_grad_pallas(
    raw_colors: Array,
    alphas: Array,
    normals_cam: Array,
    distort: Array,
    Ks: Array,
    weights: Array,
    *,
    expected: bool,
) -> tuple[Array, Array, Array, Array]:
    """Single-pass 32x8 SMEM fused 2DGS camera-space normal consistency + distortion loss & grad.

    Returns the loss and its flat gradients for ``normals_cam``, the depth in channel 3 of
    ``raw_colors``, and ``alphas`` (one unused element unless ``expected``). The gradient of
    ``distort`` is constant.

    The depth normal of a pixel reads the depth of its four neighbors. A block therefore stages
    depth with a 2-pixel halo, evaluates the normals of its pixels and of a 1-pixel halo, keeps the
    four partial derivatives of each in SMEM and gathers the depth gradient of its own pixels.
    """
    height, width = alphas.shape[-3:-1]
    color_stride = int(raw_colors.shape[-1])
    tw_b, th_b = 32, 8
    d_w, d_h = tw_b + 4, th_b + 4  # 36, 12
    d_stride = d_w + 1  # 37 (odd strides: zero SMEM bank conflicts)
    p_stride = tw_b + 3  # 35 (34x10 pixels, 4 partials each)
    n_ring = 2 * (tw_b + th_b)  # 80 halo pixels, the corners are not needed
    vn_elems = 256 * 3  # 768 (per-warp 96-f32 coalesced store staging)
    # Offsets inside one packed SMEM allocation. The partials come first (16B aligned).
    off_sd_b = (th_b + 2) * p_stride * 16
    off_svn_b = cdiv(off_sd_b + d_h * d_stride * 4, 16) * 16
    off_swl_b = off_svn_b + vn_elems * 4
    geom_smem_f32 = off_swl_b // 4 + 8
    gx_tiles = cdiv(width, tw_b)
    gy_tiles = cdiv(height, th_b)
    n_tiles = gy_tiles * gx_tiles
    n_pix = height * width
    inv_hw = 1.0 / float(max(n_pix, 1))

    def kernel(
        col_ref,
        alp_ref,
        nrm_ref,
        dst_ref,
        k_ref,
        w_ref,
        tile_loss_ref,
        vn_out_ref,
        vd_out_ref,
        va_out_ref,
        s_work_ref,
    ):
        bx_arg, by_arg = mgpu_planar_snake_2d(mgpu_program_id(0), gx_tiles, gy_tiles)

        @inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 6,
                *(_REF_WO,) * 4,
                _REF_RW,
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_geom(
            ctx,
            colr,
            alpr,
            nrmr,
            dstr,
            kr,
            wr,
            tlossr,
            vnoutr,
            vdoutr,
            vaoutr,
            sworkr,
            bx_fa,
            by_fa,
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            fma = math_d.fma
            mul, add, sub, neg = arith.mulf, arith.addf, arith.subf, arith.negf
            c0_f32 = arith.constant(f32, 0.0)
            c1_f32 = arith.constant(f32, 1.0)
            c_eps_a = arith.constant(f32, 1e-10)
            c_eps_n = arith.constant(f32, 1e-12)
            c0_i32 = arith.constant(i32, 0)

            def _ci(v: int) -> ir.Value:
                return arith.constant(i32, v)

            def _lt(x: ir.Value, y: ir.Value) -> ir.Value:
                return arith.cmpi(arith.CmpIPredicate.slt, x, y)

            def _within(x: ir.Value, y: ir.Value, border: int) -> ir.Value:
                """Pixel (x, y) lies in the image and at least ``border`` pixels from its edge."""
                lo = _ci(border - 1)
                return arith.andi(
                    arith.andi(_lt(lo, x), _lt(x, _ci(width - border))),
                    arith.andi(_lt(lo, y), _lt(y, _ci(height - border))),
                )

            def _at(ref: ir.Value, i: ir.Value) -> ir.Value:
                return memref_d.load(ref, [arith.index_cast(idx_ty, i)])

            def _put(val: ir.Value, ref: ir.Value, i: ir.Value) -> None:
                memref_d.store(val, ref, [arith.index_cast(idx_ty, i)])

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            lane_i32 = arith.andi(tid_i32, _ci(31))
            warp_i32 = arith.shrui(tid_i32, _ci(5))
            bx = _extract_splat(bx_fa)
            by = _extract_splat(by_fa)
            x0 = arith.muli(bx, _ci(tw_b))
            y0 = arith.muli(by, _ci(th_b))

            b_sp = _smem_base_u32(sworkr)
            b_sd = arith.addi(b_sp, _ci(off_sd_b))
            b_svn = arith.addi(b_sp, _ci(off_svn_b))
            b_swl = arith.addi(b_sp, _ci(off_swl_b))

            # Camera intrinsics & positive-clamped loss weights (branchless NaN-safe).
            cx, cy = _at(kr, _ci(2)), _at(kr, _ci(5))
            inv_fx = _ptx_rcp_rn(_at(kr, _ci(0)))
            inv_fy = _ptx_rcp_rn(_at(kr, _ci(4)))
            inv_fxfy = mul(inv_fx, inv_fy)

            w_n_raw, w_d_raw = _at(wr, _ci(0)), _at(wr, _ci(1))
            wn_on = arith.cmpf(arith.CmpFPredicate.OGT, w_n_raw, c0_f32)
            wd_on = arith.cmpf(arith.CmpFPredicate.OGT, w_d_raw, c0_f32)
            c_inv_hw = arith.constant(f32, inv_hw)
            wn_scale = mul(arith.select(wn_on, w_n_raw, c0_f32), c_inv_hw)
            wd_scale = mul(arith.select(wd_on, w_d_raw, c0_f32), c_inv_hw)
            neg_wn_scale = neg(wn_scale)

            # Stage the 36x12 depth tile into SMEM, divided by max(alpha, 1e-10) for expected depth.
            def _load_halo(k_i32: ir.Value) -> None:
                sy = arith.divui(k_i32, _ci(d_w))
                sx = arith.subi(k_i32, arith.muli(sy, _ci(d_w)))
                gy = arith.subi(arith.addi(y0, sy), _ci(2))
                gx = arith.subi(arith.addi(x0, sx), _ci(2))
                if_h = scf.IfOp(_within(gx, gy, 0), [f32], has_else=True)
                with ir.InsertionPoint(if_h.then_block):
                    pix = arith.addi(arith.muli(gy, _ci(width)), gx)
                    d_v = _at(colr, arith.addi(arith.muli(pix, _ci(color_stride)), _ci(3)))
                    if expected:
                        d_v = arith.divf(d_v, arith.maxnumf(_at(alpr, pix), c_eps_a))
                    scf.yield_([d_v])
                with ir.InsertionPoint(if_h.else_block):
                    scf.yield_([c0_f32])
                s_off = arith.addi(arith.muli(sy, _ci(d_stride)), sx)
                _ptx_st_shared_f32(if_h.results[0], _smem_addr_u32(b_sd, s_off))

            _load_halo(tid_i32)
            k_hi = arith.addi(tid_i32, _ci(256))
            if_hi = scf.IfOp(_lt(k_hi, _ci(d_w * d_h)))
            with ir.InsertionPoint(if_hi.then_block):
                _load_halo(k_hi)
                scf.yield_([])
            gpu_d.barrier()

            def _eval_pixel(px: ir.Value, py: ir.Value) -> list[ir.Value]:
                """Weighted depth normal (3), its product with the rendered one; store partials."""
                gx, gy = arith.addi(x0, px), arith.addi(y0, py)
                if_in = scf.IfOp(arith.andi(wn_on, _within(gx, gy, 1)), [f32] * 8, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    pix = arith.addi(arith.muli(gy, _ci(width)), gx)
                    p3 = arith.muli(pix, _ci(3))
                    a_v = _at(alpr, pix)
                    ncx, ncy, ncz = (_at(nrmr, arith.addi(p3, _ci(j))) for j in range(3))
                    s_c = arith.addi(arith.muli(arith.addi(py, _ci(2)), _ci(d_stride)), px)
                    s_c = _smem_addr_u32(b_sd, s_c)
                    d_up = _ptx_ld_shared_f32(s_c, (2 - d_stride) * 4)
                    d_dn = _ptx_ld_shared_f32(s_c, (2 + d_stride) * 4)
                    d_lt = _ptx_ld_shared_f32(s_c, 1 * 4)
                    d_rt = _ptx_ld_shared_f32(s_c, 3 * 4)
                    dd_y, s_y = sub(d_dn, d_up), add(d_dn, d_up)
                    dd_x, s_x = sub(d_rt, d_lt), add(d_rt, d_lt)
                    c05 = arith.constant(f32, 0.5)
                    u_v = mul(sub(add(arith.sitofp(f32, gx), c05), cx), inv_fx)
                    v_v = mul(sub(add(arith.sitofp(f32, gy), c05), cy), inv_fy)
                    cx_n = mul(mul(inv_fy, s_y), dd_x)
                    cy_n = mul(mul(inv_fx, s_x), dd_y)
                    cz_n = neg(fma(u_v, cx_n, fma(v_v, cy_n, mul(inv_fxfy, mul(s_x, s_y)))))
                    norm = math_d.sqrt(fma(cz_n, cz_n, fma(cy_n, cy_n, mul(cx_n, cx_n))))
                    inv_n = arith.divf(c1_f32, arith.maxnumf(norm, c_eps_n))
                    ux, uy, uz = mul(cx_n, inv_n), mul(cy_n, inv_n), mul(cz_n, inv_n)
                    n_u = fma(ncz, uz, fma(ncy, uy, mul(ncx, ux)))
                    # dL/dN of the unnormalized normal N (zero where N vanishes), then the chain
                    # rule to the four neighbors.
                    g_s = arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, norm, c_eps_n),
                        mul(mul(neg_wn_scale, a_v), inv_n),
                        c0_f32,
                    )
                    neg_nu = neg(n_u)
                    g_nx = mul(g_s, fma(neg_nu, ux, ncx))
                    g_ny = mul(g_s, fma(neg_nu, uy, ncy))
                    g_nz = mul(g_s, fma(neg_nu, uz, ncz))
                    neg_gnz = neg(g_nz)
                    g_cx = mul(fma(u_v, neg_gnz, g_nx), inv_fy)
                    g_cy = mul(fma(v_v, neg_gnz, g_ny), inv_fx)
                    g_ss = mul(inv_fxfy, neg_gnz)
                    g_sx = fma(g_cy, dd_y, mul(g_ss, s_y))
                    g_sy = fma(g_cx, dd_x, mul(g_ss, s_x))
                    g_dx, g_dy = mul(g_cx, s_y), mul(g_cy, s_x)
                    scf.yield_(
                        [
                            *(mul(a_v, x) for x in (ux, uy, uz, n_u)),
                            add(g_sx, g_dx),
                            sub(g_sx, g_dx),
                            add(g_sy, g_dy),
                            sub(g_sy, g_dy),
                        ]
                    )
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c0_f32] * 8)
                out = list(if_in.results)
                _ptx_st_shared_v4_f32(*out[4:], _partials_addr(px, py))
                return out[:4]

            def _partials_addr(px: ir.Value, py: ir.Value) -> ir.Value:
                s_i = arith.addi(arith.muli(arith.addi(py, _ci(1)), _ci(p_stride)), px)
                return _smem_addr_u32(b_sp, arith.addi(s_i, _ci(1)), 4)

            # The 32x8 pixels of the block, one row per warp.
            gx, gy = arith.addi(x0, lane_i32), arith.addi(y0, warp_i32)
            nwx, nwy, nwz, ndot = _eval_pixel(lane_i32, warp_i32)
            w_vn_off = arith.muli(warp_i32, _ci(96))
            vn_addr = _smem_addr_u32(b_svn, arith.addi(w_vn_off, arith.muli(lane_i32, _ci(3))))
            for j, nw in enumerate((nwx, nwy, nwz)):
                _ptx_st_shared_f32(mul(neg_wn_scale, nw), vn_addr, j * 4)

            # The halo: rows -1 and 8, then columns -1 and 32.
            if_ring = scf.IfOp(_lt(tid_i32, _ci(n_ring)))
            with ir.InsertionPoint(if_ring.then_block):
                in_rows = _lt(tid_i32, _ci(64))
                col = arith.select(_lt(tid_i32, _ci(72)), _ci(-1), _ci(tw_b))
                row = arith.select(_lt(tid_i32, _ci(32)), _ci(-1), _ci(th_b))
                _eval_pixel(
                    arith.select(in_rows, lane_i32, col),
                    arith.select(in_rows, row, arith.andi(tid_i32, _ci(7))),
                )
                scf.yield_([])
            gpu_d.barrier()

            in_row = _lt(gy, _ci(height))
            if_p = scf.IfOp(arith.andi(in_row, _lt(gx, _ci(width))), [f32], has_else=True)
            with ir.InsertionPoint(if_p.then_block):
                pix = arith.addi(arith.muli(gy, _ci(width)), gx)
                s_i = _partials_addr(lane_i32, warp_i32)
                g_d = add(
                    add(
                        _ptx_ld_shared_f32(s_i, -16),
                        _ptx_ld_shared_f32(s_i, 16 + 4),
                    ),
                    add(
                        _ptx_ld_shared_f32(s_i, -16 * p_stride + 8),
                        _ptx_ld_shared_f32(s_i, 16 * p_stride + 12),
                    ),
                )
                if expected:
                    a_v = _at(alpr, pix)
                    g_d = arith.divf(g_d, arith.maxnumf(a_v, c_eps_a))
                    s_c = arith.addi(arith.muli(warp_i32, _ci(d_stride)), lane_i32)
                    d_v = _ptx_ld_shared_f32(_smem_addr_u32(b_sd, s_c), (2 * d_stride + 2) * 4)
                    a_on = arith.cmpf(arith.CmpFPredicate.OGT, a_v, c_eps_a)
                    _put(arith.select(a_on, neg(mul(g_d, d_v)), c0_f32), vaoutr, pix)
                _put(g_d, vdoutr, pix)
                l_n = mul(wn_scale, arith.select(wn_on, sub(c1_f32, ndot), c0_f32))
                l_d = arith.select(wd_on, _at(dstr, pix), c0_f32)
                scf.yield_([fma(wd_scale, l_d, l_n)])
            with ir.InsertionPoint(if_p.else_block):
                scf.yield_([c0_f32])

            # Coalesced row flush of v_normals from warp SMEM to global memory.
            if_fl = scf.IfOp(in_row)
            with ir.InsertionPoint(if_fl.then_block):
                row_n = arith.minsi(_ci(tw_b), arith.subi(_ci(width), x0))
                g_row_base = arith.muli(arith.addi(arith.muli(gy, _ci(width)), x0), _ci(3))
                fl_for = scf.ForOp(lane_i32, arith.muli(row_n, _ci(3)), _ci(32))
                with ir.InsertionPoint(fl_for.body):
                    fv_i = fl_for.induction_variable
                    val_vn = _ptx_ld_shared_f32(_smem_addr_u32(b_svn, arith.addi(w_vn_off, fv_i)))
                    _put(val_vn, vnoutr, arith.addi(g_row_base, fv_i))
                    scf.yield_([])
                scf.yield_([])

            # Deterministic tile loss reduction (warp sum -> SMEM -> thread 0).
            w_sum = _mlir_warp_sum_f32(if_p.results[0])
            if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32))
            with ir.InsertionPoint(if_l0.then_block):
                _ptx_st_shared_f32(w_sum, _smem_addr_u32(b_swl, warp_i32))
                scf.yield_([])
            gpu_d.barrier()
            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                tot = _ptx_ld_shared_f32(b_swl)
                for w_i in range(1, 8):
                    tot = add(tot, _ptx_ld_shared_f32(b_swl, w_i * 4))
                _put(tot, tlossr, arith.addi(arith.muli(by, _ci(gx_tiles)), bx))
                scf.yield_([])

        _run_geom(
            col_ref,
            alp_ref,
            nrm_ref,
            dst_ref,
            k_ref,
            w_ref,
            tile_loss_ref,
            vn_out_ref,
            vd_out_ref,
            va_out_ref,
            s_work_ref,
            bx_arg,
            by_arg,
        )

    tile_losses, g_normals, g_depth, g_alphas = mgpu_call(
        kernel,
        out_shape=tuple(
            jax.ShapeDtypeStruct((sz,), jnp.float32)
            for sz in (n_tiles, n_pix * 3, n_pix, n_pix if expected else 1)
        ),
        grid=(n_tiles,),
        uninit_outputs=True,
        scratch_types=(plgpu.SMEM((geom_smem_f32,), jnp.float32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        *(
            x.astype(jnp.float32).reshape(-1)
            for x in (raw_colors, alphas, normals_cam, distort, Ks, weights)
        )
    )
    return _fixed_order_sum_pallas(tile_losses)[0], g_normals, g_depth, g_alphas
