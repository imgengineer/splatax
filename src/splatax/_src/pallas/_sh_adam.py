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
    _ptx_ld_global_bf16_as_f32,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_st_global_f32_as_bf16,
    _ptx_vote_ballot,
)
from ._sh_common import _mlir_sh_bases_eval

_ROWS = 32
_THREADS = 256
_WARPS = _THREADS // 32
_WAVES = 3  # Elements that a thread loads before it waits for the first of them.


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

    A block updates 32 rows. It first prepares the two factors of each gradient, a basis function
    and the gradient of a color, and then loads and stores every coefficient and its moments once.
    """
    num_steps, num_cameras, n = color_grads.shape[:3]
    k = num_steps * num_cameras
    bands = shN.shape[1]
    width = 3 * bands
    max_degree = math.isqrt(bands + 1) - 1
    stride = bands | 1  # With an odd stride, the rows start in different banks of the memory.
    num_words = visible.shape[-1]
    num_waves = cdiv(_ROWS * width, _THREADS)
    has_m, has_row_v = exp_avg.size > 0, exp_avg_sq.size != shN.size
    has_threshold = threshold is not None
    # The mean squared gradient of a row then needs the products of all pairs of its cameras.
    has_pairs = has_row_v and num_cameras > 1
    _check_i32_offsets(color_grads.size, shN.size)

    state = [shN, exp_avg, exp_avg_sq] if has_m else [shN, exp_avg_sq]
    num_state = len(state)

    def kernel(*refs):
        # The first arguments share their memory with the outputs.
        refs = refs[num_state:]

        @plgpu.inline_mgpu(arg_types=(_REF_RO,) * 5 + (_REF_RW,) * (len(refs) - 5), return_type=())
        def body(ctx, means_r, colors_r, words_r, floats_r, ints_r, *writable):
            del ctx
            state_r, (s_bases, s_colors, *rows_r) = writable[:num_state], writable[num_state:]
            index = ir.IndexType.get()
            i1, i32 = (ir.IntegerType.get_signless(bits) for bits in (1, 32))
            f32, bf16 = ir.F32Type.get(), ir.BF16Type.get()

            def ci(v: int) -> ir.Value:
                return arith.constant(i32, v)

            def cf(v: float) -> ir.Value:
                return arith.constant(f32, v)

            def add(a: ir.Value, b: ir.Value | int) -> ir.Value:
                return arith.addi(a, ci(b) if isinstance(b, int) else b)

            def mul(a: ir.Value, b: int) -> ir.Value:
                return arith.muli(a, ci(b))

            def load(ref: ir.Value, i: ir.Value) -> ir.Value:
                at = arith.index_cast(index, i)
                if ir.MemRefType(ref.type).element_type == bf16:
                    return _ptx_ld_global_bf16_as_f32(ref, at, cop_cs=False)
                return memref_d.load(ref, [at])

            def store(
                x: ir.Value, ref: ir.Value, i: ir.Value, seed: ir.Value | None = None
            ) -> None:
                at = arith.index_cast(index, i)
                if ir.MemRefType(ref.type).element_type == bf16:
                    _ptx_st_global_f32_as_bf16(x, ref, at, cop_cs=False, sr_seed_i32=seed)
                else:
                    memref_d.store(x, ref, [at])

            def is_(relation: str, a: ir.Value, b: ir.Value) -> ir.Value:
                return arith.cmpi(getattr(arith.CmpIPredicate, relation), a, b)

            def has(word: ir.Value, row: ir.Value) -> ir.Value:
                return is_("ne", arith.andi(arith.shrui(word, row), one), zero)

            def num_coefficients(degree: ir.Value) -> ir.Value:
                side = add(degree, 1)
                return mul(arith.subi(arith.muli(side, side), one), 3)

            def updated_v(v: ir.Value, g2: ir.Value) -> ir.Value:
                return math_d.fma(rest_b2, g2, arith.mulf(b2_c, v))

            def scale_of(s: int, v: ir.Value) -> ir.Value:
                """Learning rate over the root of the second moment."""
                return arith.mulf(rates_v[s], _ptx_rcp_approx(arith.addf(math_d.sqrt(v), eps_c)))

            def is_seen_in(s: int, row: ir.Value) -> ir.Value:
                """Whether a camera of step ``s`` sees the row."""
                words = seen[s * num_cameras : (s + 1) * num_cameras]
                return has(functools.reduce(arith.ori, words), row)

            zero, one, zero_f = ci(0), ci(1), cf(0.0)
            b1_c, b2_c, eps_c = cf(b1), cf(b2), cf(eps)
            rest_b1, rest_b2 = cf(1.0 - b1), cf(1.0 - b2)
            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            block = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            first_row = mul(block, _ROWS)

            # Bits of the rows that each camera sees. `t` counts the cameras of all steps.
            count_v = load(ints_r, ci(k))
            in_use = [is_("slt", ci(t), count_v) for t in range(k)]
            seen, any_seen = [], zero
            for t in range(k):
                word = load(words_r, add(block, t * num_words))
                seen.append(arith.select(in_use[t], word, zero))
                any_seen = arith.ori(any_seen, seen[t])

            if_any = scf.IfOp(is_("ne", any_seen, zero))
            with ir.InsertionPoint(if_any.then_block):
                # Each thread prepares the factors for one row and one camera.
                row, warp = arith.andi(tid, ci(31)), arith.shrui(tid, ci(5))
                for start in range(0, k, _WARPS):
                    word = zero
                    for t in range(start, min(start + _WARPS, k)):
                        word = arith.select(is_("eq", warp, ci(t - start)), seen[t], word)
                    camera = add(warp, start)
                    cell = add(mul(camera, _ROWS), row)
                    if_seen = scf.IfOp(has(word, row), has_else=has_pairs)
                    if has_pairs:
                        with ir.InsertionPoint(if_seen.else_block):
                            if_step = scf.IfOp(is_("slt", warp, ci(min(_WARPS, k - start))))
                            with ir.InsertionPoint(if_step.then_block):
                                for j in range(bands):
                                    store(zero_f, s_bases, add(mul(cell, stride), j))
                                for c in range(3):
                                    store(zero_f, s_colors, add(mul(cell, 3), c))
                                scf.yield_([])
                            scf.yield_([])
                    with ir.InsertionPoint(if_seen.then_block):
                        xyz = mul(add(first_row, row), 3)
                        dirs = [
                            arith.addf(
                                load(means_r, add(xyz, i)), load(floats_r, add(mul(camera, 3), i))
                            )
                            for i in range(3)
                        ]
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
                        degree = load(ints_r, camera)
                        bases_2 = colors_2 = zero_f
                        for j in range(bands):
                            is_on = is_("sge", degree, ci(math.isqrt(j + 1)))
                            x = arith.select(is_on, bases[j + 1], zero_f)
                            store(x, s_bases, add(mul(cell, stride), j))
                            bases_2 = math_d.fma(x, x, bases_2)
                        for c in range(3):
                            x = load(colors_r, add(add(mul(camera, 3 * n), xyz), c))
                            store(x, s_colors, add(mul(cell, 3), c))
                            colors_2 = math_d.fma(x, x, colors_2)
                        if has_row_v and not has_pairs:
                            # The mean over the active coefficients of the squared gradient.
                            size = arith.sitofp(f32, arith.maxsi(num_coefficients(degree), one))
                            mean = arith.mulf(arith.mulf(bases_2, colors_2), _ptx_rcp_approx(size))
                            store(mean, rows_r[0], cell)
                        scf.yield_([])
                gpu_d.barrier()

                rates_v = [load(floats_r, ci(3 * k + s)) for s in range(num_steps)]
                updated = any_seen

                def mean_of_pairs(s: int) -> ir.Value:
                    """Mean squared gradient of row ``tid`` in step ``s``."""
                    end = ci((s + 1) * num_cameras)
                    outer = scf.ForOp(ci(s * num_cameras), end, one, [zero_f])
                    with ir.InsertionPoint(outer.body):
                        a = outer.induction_variable
                        inner = scf.ForOp(a, end, one, [outer.inner_iter_args[0]])
                        with ir.InsertionPoint(inner.body):
                            b = inner.induction_variable
                            product = arith.select(is_("eq", a, b), cf(1.0), cf(2.0))
                            for ref, width_, size in ((s_bases, stride, bands), (s_colors, 3, 3)):
                                at = [mul(add(mul(t, _ROWS), tid), width_) for t in (a, b)]
                                total = zero_f
                                for j in range(size):
                                    x, y = (load(ref, add(i, j)) for i in at)
                                    total = math_d.fma(x, y, total)
                                product = arith.mulf(product, total)
                            scf.yield_([arith.addf(inner.inner_iter_args[0], product)])
                        scf.yield_([inner.results[0]])
                    degree = load(ints_r, ci(s * num_cameras))
                    size_f = arith.sitofp(f32, arith.maxsi(num_coefficients(degree), one))
                    return arith.mulf(outer.results[0], _ptx_rcp_approx(size_f))

                if has_row_v:
                    # One thread per row updates its second moment for all steps.
                    s_scales, s_updated = rows_r
                    if_row = scf.IfOp(is_("ult", tid, ci(_ROWS)))
                    with ir.InsertionPoint(if_row.then_block):
                        at_v = add(first_row, tid)
                        if_seen = scf.IfOp(has(any_seen, tid), [i1], has_else=True)
                        with ir.InsertionPoint(if_seen.then_block):
                            first_v = v = load(state_r[-1], at_v)
                            for s in range(num_steps):
                                if_s = scf.IfOp(is_seen_in(s, tid), [f32], has_else=True)
                                with ir.InsertionPoint(if_s.then_block):
                                    cell = add(tid, s * _ROWS)
                                    mean = mean_of_pairs(s) if has_pairs else load(s_scales, cell)
                                    new_v = updated_v(v, mean)
                                    store(scale_of(s, new_v), s_scales, cell)
                                    scf.yield_([new_v])
                                with ir.InsertionPoint(if_s.else_block):
                                    scf.yield_([v])
                                v = if_s.results[0]
                            store(v, state_r[-1], at_v)
                            is_kept = arith.constant(i1, 1)
                            if has_threshold:
                                limit = load(floats_r, ci(3 * k + num_steps))
                                is_kept = arith.cmpf(arith.CmpFPredicate.OGT, first_v, limit)
                            scf.yield_([is_kept])
                        with ir.InsertionPoint(if_seen.else_block):
                            scf.yield_([arith.constant(i1, 0)])
                        word = _ptx_vote_ballot(if_seen.results[0])
                        if_zero = scf.IfOp(is_("eq", tid, zero))
                        with ir.InsertionPoint(if_zero.then_block):
                            store(word, s_updated, zero)
                            scf.yield_([])
                        scf.yield_([])
                    gpu_d.barrier()
                    updated = load(s_updated, zero)

                # Coefficients above the highest degree of these steps have no moments yet.
                degree = zero
                for t in range(k):
                    step_degree = arith.select(in_use[t], load(ints_r, ci(t)), zero)
                    degree = arith.maxsi(degree, step_degree)
                num_active = num_coefficients(degree)
                elements_r = state_r[:-1] if has_row_v else state_r
                seed = load(ints_r, ci(k + 1))
                types = [f32] * len(elements_r)

                # Element `tid + 256 w` of the block is coefficient `column` of row `e_row`.
                for start in range(0, num_waves, _WAVES):
                    waves = []
                    for w in range(start, min(start + _WAVES, num_waves)):
                        e = add(tid, w * _THREADS)
                        e_row = arith.divui(e, ci(width))
                        column = arith.subi(e, mul(e_row, width))
                        is_mine = arith.andi(
                            is_("slt", e, ci(_ROWS * width)), is_("slt", column, num_active)
                        )
                        is_mine = arith.andi(is_mine, has(updated, arith.andi(e_row, ci(31))))
                        at_e = add(mul(first_row, width), e)
                        if_mine = scf.IfOp(is_mine, types, has_else=True)
                        with ir.InsertionPoint(if_mine.then_block):
                            scf.yield_([load(ref, at_e) for ref in elements_r])
                        with ir.InsertionPoint(if_mine.else_block):
                            scf.yield_([zero_f] * len(types))
                        waves.append((at_e, e_row, column, is_mine, list(if_mine.results)))
                    for at_e, e_row, column, is_mine, values in waves:
                        if_mine = scf.IfOp(is_mine)
                        with ir.InsertionPoint(if_mine.then_block):
                            band = arith.divui(column, ci(3))
                            at_basis = add(mul(e_row, stride), band)
                            at_color = add(mul(e_row, 3), arith.subi(column, mul(band, 3)))
                            for s in range(num_steps):
                                cameras = range(s * num_cameras, (s + 1) * num_cameras)
                                if_seen = scf.IfOp(is_seen_in(s, e_row), types, has_else=True)
                                with ir.InsertionPoint(if_seen.then_block):
                                    products = [
                                        arith.mulf(
                                            load(s_bases, add(at_basis, t * _ROWS * stride)),
                                            load(s_colors, add(at_color, t * _ROWS * 3)),
                                        )
                                        for t in cameras
                                    ]
                                    if num_cameras > 1:
                                        products = [
                                            arith.select(has(seen[t], e_row), x, zero_f)
                                            for t, x in zip(cameras, products, strict=True)
                                        ]
                                    g = m = functools.reduce(arith.addf, products)
                                    new = []
                                    if has_m:
                                        m = math_d.fma(rest_b1, g, arith.mulf(b1_c, values[1]))
                                        new.append(m)
                                    if has_row_v:
                                        scale = load(s_scales, add(e_row, s * _ROWS))
                                    else:
                                        v = updated_v(values[2], arith.mulf(g, g))
                                        scale = scale_of(s, v)
                                        new.append(v)
                                    p = math_d.fma(arith.negf(scale), m, values[0])
                                    scf.yield_([p, *new])
                                with ir.InsertionPoint(if_seen.else_block):
                                    scf.yield_(values)
                                values = list(if_seen.results)
                            for i, ref in enumerate(elements_r):
                                # Rounding to the nearest value would stop the decay of the second
                                # moments, which changes them by less than half of a step.
                                store(values[i], ref, at_e, seed if i == 2 else None)
                            scf.yield_([])
                scf.yield_([])

        body(*refs)

    floats = [offsets.reshape(-1), rates.reshape(-1)]
    if has_threshold:
        floats.append(jnp.reshape(threshold, (1,)))
    ints = [
        jnp.repeat(jnp.asarray(degrees), num_cameras),
        jnp.reshape(count * num_cameras, (1,)),
        jnp.reshape(rounding_seed, (1,)),
    ]
    scratch = [(k * _ROWS * stride, jnp.float32), (k * _ROWS * 3, jnp.float32)]
    if has_row_v:
        scratch += [(num_steps * _ROWS, jnp.float32), (1, jnp.int32)]
    outputs = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((x.size,), x.dtype) for x in state),
        grid=(cdiv(n, _ROWS),),
        input_output_aliases={i: i for i in range(num_state)},
        scratch_types=tuple(plgpu.SMEM((size,), dtype) for size, dtype in scratch),
        num_threads=2,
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
    return new_state[0], new_state[1] if has_m else exp_avg, new_state[-1]
