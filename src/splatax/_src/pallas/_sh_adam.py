# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU kernel for several Adam updates of the higher SH coefficients at once."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, math as math_d, memref as memref_d, scf

from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _check_i32_offsets
from ._ptx import (
    _bits_of,
    _from_bits,
    _load_as_f32,
    _load_four_bits,
    _packed_moments,
    _ptx_brev,
    _ptx_clz,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_sqrt_approx,
    _ptx_st_shared_f32,
    _ptx_st_shared_i32,
    _random_bits,
    _smem_base_u32,
    _store_four_bits,
    _to_bits,
    _unpacked_moments,
)
from ._sh_common import _mlir_sh_bases_eval

_ROWS = 32
_THREADS = 128
_WARPS = _THREADS // 32
_LOADED_WORDS = 12  # Registers that a thread fills with coefficients and moments at once.


def merged_sh_adam_pallas(
    shN: Array,
    exp_avg: Array,
    exp_avg_sq: Array,
    means: Array,
    color_grads: Array,
    visible: Array,
    offsets: Array,
    degrees: Array,
    rates: Array,
    count: Array,
    rounding_seed: Array,
    threshold: Array | None,
    *,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[Array, Array, Array]:
    """See :func:`splatax._src.ops.adam.merged_sh_adam`.

    A block updates 32 rows. It prepares the two factors of each gradient, a basis function and the
    gradient of a color, and loads and stores every coefficient and its moments once.

    A thread loads groups of four coefficients, which follow each other in the memory, before the
    block prepares the factors, and updates the four together. Enough loads are then on their way for
    the full bandwidth of the memory, and the computation does not wait for single results.
    """
    num_steps, num_cameras, n = color_grads.shape[:3]
    k = num_steps * num_cameras
    bands = shN.shape[1]
    width = 3 * bands
    max_degree = math.isqrt(bands + 1) - 1
    stride = bands | 1  # With an odd stride, the rows start in different banks of the memory.
    num_words = visible.shape[-1]
    is_packed = exp_avg_sq.dtype == jnp.uint16  # Both moments are in this array.
    has_m, has_row_v = is_packed or exp_avg.size > 0, exp_avg_sq.size != shN.size
    # The mean squared gradient of a row then needs the products of all pairs of its cameras.
    has_pairs = has_row_v and num_cameras > 1
    _check_i32_offsets(color_grads.size, shN.size)

    state = [shN, exp_avg, exp_avg_sq] if exp_avg.size > 0 else [shN, exp_avg_sq]
    num_state = len(state)
    num_arrays = num_state - has_row_v  # Those with a number for each coefficient.
    words_per_group = sum(x.dtype.itemsize for x in state[:num_arrays])
    num_waves = cdiv(_ROWS * width, 4 * _THREADS)
    waves_at_once = max(_LOADED_WORDS // words_per_group, 1)

    # The shared memory has for each step: the basis functions and the color gradients of all rows
    # for each camera, and the learning rate. With one second moment per row, the latter is divided
    # by the root of that. After all steps come the bits of the steps that see each row.
    colors_at = num_cameras * _ROWS * stride
    rates_at = colors_at + num_cameras * _ROWS * 3
    step_size = rates_at + (_ROWS if has_row_v else 1)
    masks_at = num_steps * step_size

    def kernel(*refs):
        # The first arguments share their memory with the outputs.
        refs = refs[num_state:]

        @plgpu.inline_mgpu(arg_types=(_REF_RO,) * 5 + (_REF_RW,) * (len(refs) - 5), return_type=())
        def body(ctx, means_r, colors_r, words_r, floats_r, ints_r, *writable):
            del ctx
            *state_r, shared_r = writable
            kinds = [ir.MemRefType(ref.type).element_type for ref in state_r]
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

            def load(ref: ir.Value, i: ir.Value) -> ir.Value:
                return _load_as_f32(ref, arith.index_cast(index, i))

            def is_(relation: str, a: ir.Value, b: ir.Value) -> ir.Value:
                return arith.cmpi(getattr(arith.CmpIPredicate, relation), a, b)

            def has(word: ir.Value, row: ir.Value) -> ir.Value:
                return is_("ne", arith.andi(arith.shrui(word, row), one), zero)

            def num_coefficients(degree: ir.Value) -> ir.Value:
                side = add(degree, 1)
                return mul(arith.subi(arith.muli(side, side), one), 3)

            def updated_v(v: ir.Value, g2: ir.Value) -> ir.Value:
                return math_d.fma(rest_b2, g2, arith.mulf(b2_c, v))

            def scale_of(rate: ir.Value, v: ir.Value) -> ir.Value:
                """Learning rate over the root of the second moment."""
                root = arith.addf(_ptx_sqrt_approx(v), eps_c)
                return arith.mulf(rate, _ptx_rcp_approx(root))

            shared = _smem_base_u32(shared_r)

            def address(i: ir.Value) -> ir.Value:
                """Address of number ``i`` in the shared memory."""
                return add(shared, mul(i, 4))

            zero, one, zero_f = ci(0), ci(1), cf(0.0)
            b1_c, b2_c, eps_c = cf(b1), cf(b2), cf(eps)
            rest_b1, rest_b2 = cf(1.0 - b1), cf(1.0 - b2)
            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            block = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            first_row = mul(block, _ROWS)
            row, warp = arith.andi(tid, ci(31)), arith.shrui(tid, ci(5))

            # Bits of the rows that each camera sees. `t` counts the cameras of all steps.
            count_v = load(ints_r, ci(k))
            in_use = [is_("slt", ci(t), count_v) for t in range(k)]
            seen = []
            for t in range(k):
                word = load(words_r, add(block, t * num_words))
                seen.append(arith.select(in_use[t], word, zero))
            seen_in = [
                functools.reduce(arith.ori, seen[s * num_cameras : (s + 1) * num_cameras])
                for s in range(num_steps)
            ]
            any_seen = functools.reduce(arith.ori, seen_in)

            def load_groups(waves: range, *, is_first: bool) -> list:
                """Bits of four coefficients and their moments per wave, if a row of them is seen.

                The last group can end up to three values behind the array. They belong to it, since
                XLA aligns all arrays to 64 bytes, and the kernel does not change them.
                """
                groups = []
                for w in waves:
                    e = mul(add(tid, w * _THREADS), 4)
                    rows = [arith.andi(arith.divui(add(e, j), ci(width)), ci(31)) for j in (0, 3)]
                    if is_first:
                        is_seen = arith.ori(*(has(any_seen, x) for x in rows))
                    else:
                        masks = [_ptx_ld_shared_i32(address(add(x, masks_at))) for x in rows]
                        is_seen = is_("ne", arith.ori(*masks), zero)
                    is_mine = arith.andi(is_("slt", e, ci(_ROWS * width)), is_seen)
                    at = arith.index_cast(index, add(mul(first_row, width), e))
                    if_mine = scf.IfOp(is_mine, [i32] * words_per_group, has_else=True)
                    with ir.InsertionPoint(if_mine.then_block):
                        words = [_load_four_bits(ref, at) for ref in state_r[:num_arrays]]
                        scf.yield_([x for group in words for x in group])
                    with ir.InsertionPoint(if_mine.else_block):
                        scf.yield_([zero] * words_per_group)
                    results = iter(if_mine.results)
                    groups.append((e, at, is_mine, [[next(results) for _ in x] for x in words]))
                return groups

            def prepare_factors() -> None:
                """Each thread does so for one row and some of the cameras."""
                # It loads all numbers before it uses the first ones.
                cells, sees_any = [], arith.constant(ir.IntegerType.get_signless(1), 0)
                position_at = mul(add(first_row, row), 3)
                for start in range(0, k, _WARPS):
                    word = zero
                    for t in range(start, min(start + _WARPS, k)):
                        word = arith.select(is_("eq", warp, ci(t - start)), seen[t], word)
                    camera, is_seen = add(warp, start), has(word, row)
                    if_seen = scf.IfOp(is_seen, [f32] * 6, has_else=True)
                    with ir.InsertionPoint(if_seen.then_block):
                        color_at = add(mul(camera, 3 * n), position_at)
                        offset = [load(floats_r, add(mul(camera, 3), i)) for i in range(3)]
                        scf.yield_(offset + [load(colors_r, add(color_at, c)) for c in range(3)])
                    with ir.InsertionPoint(if_seen.else_block):
                        scf.yield_([zero_f] * 6)
                    cells.append((start, camera, is_seen, if_seen.results))
                    sees_any = arith.ori(sees_any, is_seen)
                if_any = scf.IfOp(sees_any, [f32] * 3, has_else=True)
                with ir.InsertionPoint(if_any.then_block):
                    scf.yield_([load(means_r, add(position_at, i)) for i in range(3)])
                with ir.InsertionPoint(if_any.else_block):
                    scf.yield_([zero_f] * 3)

                for start, camera, is_seen, values in cells:
                    step = arith.divui(camera, ci(num_cameras))
                    cell = add(mul(arith.subi(camera, mul(step, num_cameras)), _ROWS), row)
                    step_at = mul(step, step_size)
                    bases_at = address(add(step_at, mul(cell, stride)))
                    grads_at = address(add(step_at, add(mul(cell, 3), colors_at)))
                    if_seen = scf.IfOp(is_seen, has_else=num_cameras > 1)
                    with ir.InsertionPoint(if_seen.then_block):
                        dirs = [arith.addf(if_any.results[i], values[i]) for i in range(3)]
                        r2 = math_d.fma(
                            dirs[2],
                            dirs[2],
                            math_d.fma(dirs[1], dirs[1], arith.mulf(dirs[0], dirs[0])),
                        )
                        tiny = cf(1e-24)
                        is_valid = arith.cmpf(arith.CmpFPredicate.OGT, r2, tiny)
                        inverse = _ptx_rsqrt_approx(arith.select(is_valid, r2, tiny))
                        inverse = arith.select(is_valid, inverse, zero_f)
                        bases = _mlir_sh_bases_eval(
                            *(arith.mulf(x, inverse) for x in dirs), max_degree
                        )
                        step_degree = load(ints_r, camera)
                        bases_2 = colors_2 = zero_f
                        for j in range(bands):
                            is_on = is_("sge", step_degree, ci(math.isqrt(j + 1)))
                            x = arith.select(is_on, bases[j + 1], zero_f)
                            _ptx_st_shared_f32(x, bases_at, 4 * j)
                            bases_2 = math_d.fma(x, x, bases_2)
                        for c in range(3):
                            x = values[3 + c]
                            _ptx_st_shared_f32(x, grads_at, 4 * c)
                            colors_2 = math_d.fma(x, x, colors_2)
                        if has_row_v and not has_pairs:
                            # The mean over the active coefficients of the squared gradient.
                            size = arith.sitofp(
                                f32, arith.maxsi(num_coefficients(step_degree), one)
                            )
                            mean = arith.mulf(arith.mulf(bases_2, colors_2), _ptx_rcp_approx(size))
                            _ptx_st_shared_f32(mean, address(add(step_at, add(row, rates_at))))
                        scf.yield_([])
                    if num_cameras > 1:
                        # The gradient of the step is the sum over all of its cameras.
                        with ir.InsertionPoint(if_seen.else_block):
                            if_step = scf.IfOp(is_("slt", warp, ci(min(_WARPS, k - start))))
                            with ir.InsertionPoint(if_step.then_block):
                                for j in range(bands):
                                    _ptx_st_shared_f32(zero_f, bases_at, 4 * j)
                                for c in range(3):
                                    _ptx_st_shared_f32(zero_f, grads_at, 4 * c)
                                scf.yield_([])
                            scf.yield_([])

                if_row = scf.IfOp(is_("ult", tid, ci(_ROWS)))
                with ir.InsertionPoint(if_row.then_block):
                    mask = zero
                    for s, word in enumerate(seen_in):
                        bit = arith.andi(arith.shrui(word, row), one)
                        mask = arith.ori(mask, arith.shli(bit, ci(s)))
                    _ptx_st_shared_i32(mask, address(add(row, masks_at)))
                    if not has_row_v:
                        if_step = scf.IfOp(is_("slt", tid, ci(num_steps)))
                        with ir.InsertionPoint(if_step.then_block):
                            rate = load(floats_r, add(tid, 3 * k))
                            _ptx_st_shared_f32(rate, address(add(mul(tid, step_size), rates_at)))
                            scf.yield_([])
                    scf.yield_([])

            def mean_of_pairs(s: int, degree: ir.Value) -> ir.Value:
                """Mean squared gradient of ``row`` in step ``s``, a sum over its cameras."""
                total = zero_f
                for a in range(num_cameras):
                    for b in range(a, num_cameras):
                        product = cf(1.0 if a == b else 2.0)
                        for first, size, count_ in ((0, stride, bands), (colors_at, 3, 3)):
                            at = [
                                address(add(mul(add(row, t * _ROWS), size), s * step_size + first))
                                for t in (a, b)
                            ]
                            dot = zero_f
                            for j in range(count_):
                                x, y = (_ptx_ld_shared_f32(i, 4 * j) for i in at)
                                dot = math_d.fma(x, y, dot)
                            product = arith.mulf(product, dot)
                        total = arith.addf(total, product)
                size_f = arith.sitofp(f32, arith.maxsi(num_coefficients(degree), one))
                return arith.mulf(total, _ptx_rcp_approx(size_f))

            def update_row_v() -> None:
                """One thread per row updates its second moment for all steps."""
                if_row = scf.IfOp(arith.andi(is_("ult", tid, ci(_ROWS)), has(any_seen, row)))
                with ir.InsertionPoint(if_row.then_block):
                    at_v = arith.index_cast(index, add(first_row, row))
                    first_v = v = _load_as_f32(state_r[-1], at_v)
                    for s, word in enumerate(seen_in):
                        rate = load(floats_r, ci(3 * k + s))
                        if_seen = scf.IfOp(has(word, row), [f32], has_else=True)
                        with ir.InsertionPoint(if_seen.then_block):
                            scale_at = address(add(row, s * step_size + rates_at))
                            if has_pairs:
                                mean = mean_of_pairs(s, load(ints_r, ci(s * num_cameras)))
                            else:
                                mean = _ptx_ld_shared_f32(scale_at)
                            new_v = updated_v(v, mean)
                            _ptx_st_shared_f32(scale_of(rate, new_v), scale_at)
                            scf.yield_([new_v])
                        with ir.InsertionPoint(if_seen.else_block):
                            scf.yield_([v])
                        v = if_seen.results[0]
                    memref_d.store(v, state_r[-1], [at_v])
                    if threshold is not None:
                        limit = load(floats_r, ci(3 * k + num_steps))
                        is_kept = arith.cmpf(arith.CmpFPredicate.OGT, first_v, limit)
                        mask_at = address(add(row, masks_at))
                        mask = arith.select(is_kept, _ptx_ld_shared_i32(mask_at), zero)
                        _ptx_st_shared_i32(mask, mask_at)
                    scf.yield_([])

            def updated(steps: list, values: list, bases_at: list, grads_at: list, scales_at: list):
                """Numbers of four coefficients after the ``steps``, bits for each of them."""
                size = len(values[0])
                types = [i32] + [f32] * (4 * size)
                any_step = arith.ori(steps[0], steps[3])  # They belong to at most two rows.
                loop = scf.WhileOp(types, [any_step, *(x for value in values for x in value)])
                before, after = (r.blocks.append(*types) for r in (loop.before, loop.after))
                with ir.InsertionPoint(before):
                    rest, *flat = before.arguments
                    lowest = arith.andi(rest, arith.subi(zero, rest))
                    step_at = mul(_ptx_clz(_ptx_brev(rest)), 4 * step_size)
                    if not has_row_v:
                        rate = _ptx_ld_shared_f32(add(shared, step_at), 4 * rates_at)
                    grads = []
                    for i in range(4):
                        basis_at, grad_at = add(bases_at[i], step_at), add(grads_at[i], step_at)
                        products = [
                            arith.mulf(
                                _ptx_ld_shared_f32(basis_at, 4 * c * _ROWS * stride),
                                _ptx_ld_shared_f32(grad_at, 4 * c * _ROWS * 3),
                            )
                            for c in range(num_cameras)
                        ]
                        grads.append(functools.reduce(arith.addf, products))
                    results = []
                    for i, g in enumerate(grads):
                        old = flat[i * size : (i + 1) * size]
                        m, new = g, []
                        if has_m:
                            m = math_d.fma(rest_b1, g, arith.mulf(b1_c, old[1]))
                            new.append(m)
                        if has_row_v:
                            scale = _ptx_ld_shared_f32(add(scales_at[i], step_at))
                        else:
                            v = updated_v(old[-1], arith.mulf(g, g))
                            scale = scale_of(rate, v)
                            new.append(v)
                        new.insert(0, math_d.fma(arith.negf(scale), m, old[0]))
                        is_seen = is_("ne", arith.andi(steps[i], lowest), zero)
                        results += [
                            arith.select(is_seen, x, y) for x, y in zip(new, old, strict=True)
                        ]
                    rest = arith.xori(rest, lowest)
                    scf.ConditionOp(is_("ne", rest, zero), [rest, *results])
                with ir.InsertionPoint(after):
                    scf.yield_(list(after.arguments))
                flat = list(loop.results[1:])
                return [flat[i * size : (i + 1) * size] for i in range(4)]

            def update_group(
                e: ir.Value, at: ir.Value, words: list, num_active: ir.Value, seed: ir.Value
            ) -> None:
                """Update coefficients ``e`` to ``e + 3`` of the block, and store them ``at``."""
                steps, values, old, bases_at, grads_at, scales_at = [], [], [], [], [], []
                for i in range(4):
                    e_row = arith.divui(add(e, i), ci(width))
                    column = arith.subi(add(e, i), mul(e_row, width))
                    band = arith.divui(column, ci(3))
                    color = arith.subi(column, mul(band, 3))
                    mask = _ptx_ld_shared_i32(address(add(e_row, masks_at)))
                    steps.append(arith.select(is_("slt", column, num_active), mask, zero))
                    bases_at.append(address(add(mul(e_row, stride), band)))
                    grads_at.append(address(add(add(mul(e_row, 3), color), colors_at)))
                    scales_at.append(address(add(e_row, rates_at)))
                    bits = [_bits_of(x, i) for x in words]
                    old.append(bits)
                    value = [_from_bits(bits[0], kinds[0])]
                    if is_packed:
                        value += _unpacked_moments(bits[1])
                    else:
                        value += [_from_bits(bits[j], kinds[j]) for j in range(1, num_arrays)]
                    values.append(value)

                if_seen = scf.IfOp(is_("ne", arith.ori(steps[0], steps[3]), zero))
                with ir.InsertionPoint(if_seen.then_block):
                    values = updated(steps, values, bases_at, grads_at, scales_at)
                    new = []
                    for i, value in enumerate(values):
                        random = _random_bits(add(add(mul(first_row, width), e), i), seed)
                        # Rounding to the nearest value would undo small updates, such as the decay
                        # of the second moments. The first moments change more.
                        bits = [_to_bits(value[0], kinds[0], random)]
                        if is_packed:
                            bits.append(_packed_moments(*value[1:], random))
                        else:
                            for j in range(1, num_arrays):
                                bits.append(
                                    _to_bits(value[j], kinds[j], random if j == 2 else None)
                                )
                        is_new = is_("ne", steps[i], zero)
                        new.append(
                            [arith.select(is_new, x, y) for x, y in zip(bits, old[i], strict=True)]
                        )
                    for j, ref in enumerate(state_r[:num_arrays]):
                        _store_four_bits([bits[j] for bits in new], ref, at)
                    scf.yield_([])

            if_any = scf.IfOp(is_("ne", any_seen, zero))
            with ir.InsertionPoint(if_any.then_block):
                # Coefficients above the highest degree of these steps have no moments yet.
                degree = zero
                for t in range(k):
                    step_degree = arith.select(in_use[t], load(ints_r, ci(t)), zero)
                    degree = arith.maxsi(degree, step_degree)
                seed = load(ints_r, ci(k + 1))
                waves = [
                    range(num_waves)[i : i + waves_at_once]
                    for i in range(0, num_waves, waves_at_once)
                ]
                groups = [] if has_row_v else load_groups(waves[0], is_first=True)
                prepare_factors()
                gpu_d.barrier()
                if has_row_v:
                    update_row_v()
                    gpu_d.barrier()
                for i, some in enumerate(waves):
                    if i or has_row_v:
                        groups = load_groups(some, is_first=False)
                    for e, at, is_mine, words in groups:
                        if_mine = scf.IfOp(is_mine)
                        with ir.InsertionPoint(if_mine.then_block):
                            update_group(e, at, words, num_coefficients(degree), seed)
                            scf.yield_([])
                scf.yield_([])

        body(*refs)

    floats = [offsets.reshape(-1), rates.reshape(-1)]
    if threshold is not None:
        floats.append(jnp.reshape(threshold, (1,)))
    ints = [
        jnp.repeat(jnp.asarray(degrees), num_cameras),
        jnp.reshape(count * num_cameras, (1,)),
        jnp.reshape(rounding_seed, (1,)),
    ]
    outputs = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((x.size,), x.dtype) for x in state),
        grid=(cdiv(n, _ROWS),),
        input_output_aliases={i: i for i in range(num_state)},
        scratch_types=(plgpu.SMEM((masks_at + _ROWS,), jnp.float32),),
        pdl_wait=True,
        pdl_launch=True,
    )(
        *(x.reshape(-1) for x in state),
        means.reshape(-1),
        color_grads.reshape(-1),
        visible.reshape(-1),
        jnp.concatenate([x.astype(jnp.float32) for x in floats]),
        jnp.concatenate([x.astype(jnp.int32) for x in ints]),
    )
    new_state = [x.reshape(old.shape) for x, old in zip(outputs, state, strict=True)]
    return new_state[0], new_state[1] if exp_avg.size > 0 else exp_avg, new_state[-1]
