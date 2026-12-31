# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU kernel for the last part of a training step."""

from __future__ import annotations

import functools
from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, math as math_d, memref as memref_d, scf

from ..constants import SH_C0
from ._adam_common import _mlir_adam_elem
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _check_i32_offsets, inline_mgpu
from ._ptx import (
    _load_as_f32,
    _mlir_sigmoid,
    _ptx_rcp_approx,
    _ptx_vote_ballot,
    _store_f32,
)
from ._rasterize_3dgs_fused_bwd import _mlir_load_numbers

#: Names of arrays, and a function of the index of an element and its values in these arrays.
_Job = tuple[list[str], Callable[..., None]]


def selective_adam_trainer_tail_pallas(
    params: tuple[Array, Array, Array, Array, Array],
    grads: tuple[Array | None, Array | None, Array | None, Array | None, Array | None],
    exp_avgs: tuple[Array, Array, Array, Array, Array],
    exp_avg_sqs: tuple[Array, Array, Array, Array, Array],
    *,
    scales_act: Array | None,
    opacities_act: Array | None,
    radii: Array | None,
    raw_2d: Array,
    grad2d: Array,
    count: Array,
    radii_stat: Array,
    n_active: Array,
    lrs: Array,
    b1: float,
    b2: float,
    eps: float,
    scale_x: float,
    scale_y: float,
    inv_max_wh: float,
    fuse_stats: bool = True,
    need_radii_stat: bool = False,
    is_bucketed: bool = False,
    sh_colors: Array | None = None,
    sh_grad_masked: bool = False,
    projection_updated: bool = False,
    scale_reg: float = 0.0,
    opacity_reg: float = 0.0,
    vis_words: Array | None = None,
    pending: tuple[Array, Array, Array] | None = None,
    rounding_seed: Array | None = None,
    grad_rows: Array | None = None,
    absgrad: bool = False,
    num_cameras: int = 1,
) -> tuple[
    tuple[Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array],
    tuple[Array, Array, Array, Array, Array],
    Array,
    Array,
    Array,
    tuple[Array, Array] | None,
]:
    """Update means, log scales, quaternions, opacity logits and ``sh0`` of the visible Gaussians.

    The gradients of the scales and opacities are those of the activated values. The kernel applies
    the chain rule, with ``scales_act`` and ``opacities_act`` or, without them, the activations of
    the old parameters. The regularization adds ``scale_reg / (3 n)`` and ``opacity_reg / n`` to
    them, also for the Gaussians that are not visible.

    With ``sh_colors`` or ``sh_grad_masked``, ``grads[4]`` is the gradient of the colors instead of
    ``sh0``. It then still lacks the derivative of the clamping of ``sh_colors``, or includes it.
    ``pending`` holds the gradients of the colors of several steps ``(K, 1, N, 3)`` and the bits of
    the visible Gaussians ``(K, 1, ceil(N / 32))`` for :func:`merged_sh_adam_pallas`, and the row to
    which this step writes its own.

    With ``projection_updated``, the scales and quaternions stay as they are, and without a gradient
    also the means. ``vis_words`` (one ``int32`` per 32 rows, bit ``j`` = ``radii[32 * w + j] > 0``)
    replaces reading the radii. Moments in bfloat16 need ``rounding_seed``.

    ``grad_rows``, those of ``GaussianGradients`` for three colors, replace the gradients of the
    opacities and colors and ``raw_2d``. The backward projection has written the gradients of the 2D
    means to the first two numbers, unless the last two are the sums for ``absgrad``.

    With several cameras, ``grad_rows`` ``(C, N, …)`` and ``vis_words`` ``(C, ceil(N / 32))`` hold
    the gradients and the bits for each, and ``pending`` has ``C`` instead of the 1. The kernel adds
    up the gradients, and the statistics count every camera.
    """
    n = params[0].shape[0]
    num_words = cdiv(n, 32)
    if n == 0:
        return (
            params, exp_avgs, exp_avg_sqs, grad2d, count, radii_stat,
            None if pending is None else pending[:2],
        )  # fmt: skip
    has_color_grad = sh_grad_masked or sh_colors is not None
    has_words = vis_words is not None and not need_radii_stat
    has_reg = scale_reg > 0.0 or opacity_reg > 0.0
    has_means = grads[0] is not None
    assert has_means or projection_updated
    assert num_cameras == 1 or (grad_rows is not None and has_words and not has_means)
    indices = [*([0] if has_means else []), *([] if projection_updated else [1, 2]), 3, 4]
    # Each block updates several times 32 rows. Otherwise it would mostly wait for the memory.
    # Without the means, half of the threads are enough, and each has registers for more rows.
    words_per_block, num_threads = (4, 2) if has_means else (8, 1)

    # Arrays that the kernel overwrites, and those that it only reads.
    updated: dict[str, Array] = {}
    for i in indices:
        updated |= {f"p{i}": params[i], f"m{i}": exp_avgs[i], f"v{i}": exp_avg_sqs[i]}
    if fuse_stats:
        updated |= {"grad2d": grad2d, "count": count}
        if need_radii_stat:
            updated["max_radii"] = radii_stat
    arrays = {f"g{i}": g for i, g in enumerate(grads) if i in indices and g is not None}
    arrays |= {"lrs": jnp.asarray(lrs, jnp.float32), "n_active": jnp.reshape(n_active, (1,))}
    arrays["seed"] = jnp.reshape(0 if rounding_seed is None else rounding_seed, (1,))
    if has_words:
        assert vis_words is not None
        arrays["words"] = vis_words.astype(jnp.int32)
    else:
        arrays["radii"] = radii.astype(jnp.int32)
    if fuse_stats and grad_rows is None:
        arrays["raw_2d"] = raw_2d
    # Numbers of the rows
    in_rows, row_size = {}, 0
    if grad_rows is not None:
        arrays["rows"], row_size = grad_rows, grad_rows.size // (num_cameras * n)
        in_rows = {"g3": 5, "g4": 6, "raw_2d.0": 0, "raw_2d.1": 1}
        if absgrad:
            in_rows |= {"raw_2d.0": 9, "raw_2d.1": 10}
    if scales_act is not None and not projection_updated:
        arrays["scales"] = scales_act
    if opacities_act is not None:
        arrays["opacities"] = opacities_act
    if sh_colors is not None:
        arrays["colors"] = sh_colors
    if pending is not None:
        updated |= {"color_grads": pending[0], "visible": pending[1]}
        arrays["slot"] = jnp.reshape(pending[2], (1,))
        _check_i32_offsets(pending[0].size)
    names = (*updated, *arrays)

    def kernel(*refs):
        # The outputs share the memory of the first arguments.
        @inline_mgpu(arg_types=(_REF_RW,) * len(updated) + (_REF_RO,) * len(arrays), return_type=())
        def body(ctx, *refs_ir):
            del ctx
            ref = dict(zip(names, refs_ir, strict=True))
            index = ir.IndexType.get()
            i1, i32 = (ir.IntegerType.get_signless(bits) for bits in (1, 32))
            f32 = ir.F32Type.get()

            def ci(v: int) -> ir.Value:
                return arith.constant(i32, v)

            def cf(v: float) -> ir.Value:
                return arith.constant(f32, v)

            def load(name: str, i: ir.Value) -> ir.Value:
                return memref_d.load(ref[name], [arith.index_cast(index, i)])

            def store(x: ir.Value, name: str, i: ir.Value) -> None:
                memref_d.store(x, ref[name], [arith.index_cast(index, i)])

            def is_(relation: str, a: ir.Value, b: ir.Value) -> ir.Value:
                return arith.cmpi(getattr(arith.CmpIPredicate, relation), a, b)

            def has(word: ir.Value, row: ir.Value) -> ir.Value:
                return is_("ne", arith.andi(arith.shrui(word, row), one), zero)

            zero, one = ci(0), ci(1)
            betas = tuple(cf(x) for x in (b1, 1.0 - b1, b2, 1.0 - b2, eps))
            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            block = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            words = [
                arith.addi(arith.muli(block, ci(words_per_block)), ci(w))
                for w in range(words_per_block)
            ]
            firsts = [arith.muli(word, ci(32)) for word in words]
            seed = load("seed", zero)

            # Bits of the rows of this block that hold Gaussians, and of the visible ones.
            num_rows = ci(n)
            if is_bucketed:
                num_rows = arith.minsi(num_rows, load("n_active", zero))
            active = []
            for first in firsts:
                left = arith.maxsi(arith.subi(num_rows, first), zero)
                partial = arith.subi(arith.shli(one, arith.andi(left, ci(31))), one)
                active.append(arith.select(is_("sge", left, ci(32)), ci(-1), partial))
            seen_by = []  # Bits of the rows that each camera sees, for several cameras
            if has_words:
                # The last block can have less words, whose rows are not active.
                for c in range(num_cameras):
                    at = [arith.minsi(word, ci(num_words - 1)) for word in words]
                    at = [arith.addi(i, ci(c * num_words)) if c else i for i in at]
                    seen_by.append([load("words", i) for i in at])
                seen = [functools.reduce(arith.ori, bits) for bits in zip(*seen_by, strict=True)]
            else:
                row, are_seen = arith.andi(tid, ci(31)), []
                for first, rows in zip(firsts, active, strict=True):
                    if_row = scf.IfOp(has(rows, row), [i1], has_else=True)
                    with ir.InsertionPoint(if_row.then_block):
                        i = arith.muli(arith.addi(first, row), ci(2))
                        x, y = load("radii", i), load("radii", arith.addi(i, one))
                        scf.yield_([is_("sgt", arith.minsi(x, y), zero)])
                    with ir.InsertionPoint(if_row.else_block):
                        scf.yield_([arith.constant(i1, 0)])
                    are_seen.append(if_row.results[0])
                seen = [_ptx_vote_ballot(x) for x in are_seen]
            seen = [arith.andi(x, y) for x, y in zip(seen, active, strict=True)]

            def per_camera(name: str) -> list[str]:
                """Names of a number of the rows for each camera."""
                if num_cameras == 1 or name not in in_rows:
                    return [name]
                return [f"{name}@{c}" for c in range(num_cameras)]

            def value(name: str, i: ir.Value) -> ir.Value:
                """Element ``i`` of an array, or with a name like "radii.1" one of its rows."""
                name, _, camera = name.partition("@")
                if name in in_rows:
                    number, color = in_rows[name], None
                    if name == "g4":  # Three elements for each row.
                        row = arith.divui(i, ci(3))
                        i, color = row, arith.subi(i, arith.muli(row, ci(3)))
                    if camera not in ("", "0"):
                        i = arith.addi(i, ci(int(camera) * n))
                    if number > 1:
                        return _mlir_load_numbers(ref["rows"], i, row_size, [number], color)[0]
                    # The projection has written floats there.
                    return load("rows", arith.addi(arith.muli(i, ci(row_size)), ci(number)))
                name, _, column = name.partition(".")
                if column:
                    i = arith.addi(arith.muli(i, ci(2)), ci(int(column)))
                x = _load_as_f32(ref[name], arith.index_cast(index, i))
                return arith.sitofp(f32, x) if x.type == i32 else x

            def for_elements(thread: int, columns: int, rows: list[ir.Value], job: _Job) -> None:
                """Run ``emit(i, *values)`` for the elements ``i`` in ``rows`` of the named arrays.

                Each element of 32 rows has its own thread, starting with ``thread``. It loads the
                values for all words before it waits for those of the first one.
                """
                names, emit = job
                element = arith.subi(tid, ci(thread))
                if_mine = scf.IfOp(is_("ult", element, ci(32 * columns)))
                with ir.InsertionPoint(if_mine.then_block):
                    row, loaded = arith.divui(element, ci(columns)), []
                    for w, (first, word, visible) in enumerate(
                        zip(firsts, rows, seen, strict=True)
                    ):
                        i = arith.addi(arith.muli(first, ci(columns)), element)

                        def seen_value(name: str, i: ir.Value, w: int = w) -> ir.Value:
                            """``value``, but 0 for a camera that does not see the Gaussian."""
                            _, _, camera = name.partition("@")
                            if not camera:
                                return value(name, i)
                            is_seen = has(seen_by[int(camera)][w], row)
                            if name.startswith("seen"):
                                return arith.select(is_seen, cf(1.0), cf(0.0))
                            if_seen = scf.IfOp(is_seen, [f32], has_else=True)
                            with ir.InsertionPoint(if_seen.then_block):
                                scf.yield_([value(name, i)])
                            with ir.InsertionPoint(if_seen.else_block):
                                scf.yield_([cf(0.0)])
                            return if_seen.results[0]

                        if_row = scf.IfOp(has(word, row), [f32] * len(names), has_else=True)
                        with ir.InsertionPoint(if_row.then_block):
                            values = [seen_value(name, i) for name in names]
                            if rows is not seen and in_rows:
                                # Only the rows of visible Gaussians start with zeros.
                                values = [
                                    arith.select(has(visible, row), x, cf(0.0))
                                    if name in in_rows
                                    else x
                                    for name, x in zip(names, values, strict=True)
                                ]
                            scf.yield_(values)
                        with ir.InsertionPoint(if_row.else_block):
                            scf.yield_([cf(0.0)] * len(names))
                        loaded.append((has(word, row), i, if_row.results))
                    for is_on, i, values in loaded:
                        if_row = scf.IfOp(is_on)
                        with ir.InsertionPoint(if_row.then_block):
                            emit(i, *values)
                            scf.yield_([])
                    scf.yield_([])

            def regularized(g: ir.Value, weight: float, values_per_row: float) -> ir.Value:
                if weight == 0.0:
                    return g
                size = arith.sitofp(f32, num_rows)
                size = arith.maximumf(arith.mulf(cf(values_per_row), size), cf(1.0))
                return arith.addf(g, arith.mulf(cf(weight), _ptx_rcp_approx(size)))

            def both(a: _Job, b: _Job) -> _Job:
                """One job that loads the values of two before it waits."""

                def emit(i, *values) -> None:
                    a[1](i, *values[: len(a[0])])
                    b[1](i, *values[len(a[0]) :])

                return [*a[0], *b[0]], emit

            def adam(k: int, gradient, *others: str) -> _Job:
                """Adam for ``params[k]``.

                ``gradient`` gets the index, value, gradients from each camera, and others.
                """
                names = per_camera(f"g{k}")

                def emit(i, p, m, v, *values) -> None:
                    _mlir_adam_elem(
                        *(ref[f"{kind}{k}"] for kind in "pmv"),
                        arith.index_cast(index, i),
                        gradient(i, p, values[: len(names)], *values[len(names) :]),
                        load("lrs", ci(k)),
                        *betas,
                        seed=seed,
                        p=p,
                        moments=(m, v),
                    )

                return [f"p{k}", f"m{k}", f"v{k}", *names, *others], emit

            def of_opacity(i, p, gs, a=None) -> ir.Value:
                g = functools.reduce(arith.addf, gs)
                a = _mlir_sigmoid(p) if a is None else a
                rest = arith.subf(cf(1.0), a)
                if in_rows:
                    # The sum of v is the negative gradient times the opacity.
                    total = arith.negf(g)
                    if opacity_reg != 0.0:
                        total = math_d.fma(regularized(cf(0.0), opacity_reg, 1.0), a, total)
                    return arith.mulf(total, rest)
                g = regularized(g, opacity_reg, 1.0)
                return arith.mulf(g, arith.mulf(a, rest))

            def of_scale(i, p, gs, a=None) -> ir.Value:
                g = regularized(gs[0], scale_reg, 3.0)
                return arith.mulf(g, math_d.exp(p) if a is None else a)

            def of_color(i, p, gs, color=None) -> ir.Value:
                if color is not None:
                    is_kept = arith.cmpf(arith.CmpFPredicate.OGT, color, cf(0.0))
                    gs = [arith.select(is_kept, gs[0], cf(0.0))]
                if pending is not None:
                    first = arith.addi(arith.muli(load("slot", zero), ci(3 * num_cameras * n)), i)
                    for c, g in enumerate(gs):
                        at = arith.addi(first, ci(3 * c * n)) if c else first
                        _store_f32(g, ref["color_grads"], arith.index_cast(index, at))
                g = functools.reduce(arith.addf, gs)
                return arith.mulf(g, cf(SH_C0)) if has_color_grad else g

            def norm_of(gx: ir.Value, gy: ir.Value) -> ir.Value:
                gx, gy = arith.mulf(gx, cf(scale_x)), arith.mulf(gy, cf(scale_y))
                return math_d.sqrt(math_d.fma(gy, gy, arith.mulf(gx, gx)))

            def update_all_stats(i, *values) -> None:
                """``update_stats`` for several cameras."""
                *values, old_grad2d, old_count = values
                gx, gy, is_seen = (values[k * num_cameras :][:num_cameras] for k in range(3))
                norms = [norm_of(x, y) for x, y in zip(gx, gy, strict=True)]
                store(functools.reduce(arith.addf, norms, old_grad2d), "grad2d", i)
                store(functools.reduce(arith.addf, is_seen, old_count), "count", i)

            def update_stats(i, gx, gy, old_grad2d, old_count, *radii) -> None:
                store(arith.addf(old_grad2d, norm_of(gx, gy)), "grad2d", i)
                store(arith.addf(old_count, cf(1.0)), "count", i)
                if need_radii_stat:
                    x, y, old_radius = radii
                    radius = arith.mulf(arith.maximumf(x, y), cf(inv_max_wh))
                    store(arith.maximumf(old_radius, radius), "max_radii", i)

            if pending is not None:
                if_writes = scf.IfOp(is_("ult", tid, ci(words_per_block)))
                with ir.InsertionPoint(if_writes.then_block):
                    word = arith.addi(words[0], tid)
                    if_exists = scf.IfOp(is_("slt", word, ci(num_words)))
                    with ir.InsertionPoint(if_exists.then_block):
                        at = arith.muli(load("slot", zero), ci(num_cameras * num_words))
                        for c, of_words in enumerate([seen] if num_cameras == 1 else seen_by):
                            bits = of_words[0]
                            for w in range(1, words_per_block):
                                bits = arith.select(is_("eq", tid, ci(w)), of_words[w], bits)
                            place = arith.addi(at, word)
                            place = arith.addi(place, ci(c * num_words)) if c else place
                            store(bits, "visible", place)
                        scf.yield_([])
                    scf.yield_([])

            # No two threads write to the same element, so there are no barriers.
            any_row = functools.reduce(arith.ori, active if has_reg else seen)
            if_any = scf.IfOp(is_("ne", any_row, zero))
            with ir.InsertionPoint(if_any.then_block):
                if not projection_updated:
                    for_elements(0, 4, seen, adam(2, lambda i, p, gs: gs[0]))
                    rows = active if scale_reg > 0.0 else seen
                    others = ["scales"] if "scales" in arrays else []
                    for_elements(128, 3, rows, adam(1, of_scale, *others))
                others = ["colors"] if "colors" in arrays else []
                for_elements(0, 3, seen, adam(4, of_color, *others))
                if has_means:
                    for_elements(128, 3, seen, adam(0, lambda i, p, gs: gs[0]))
                others = ["opacities"] if "opacities" in arrays else []
                opacity: _Job | None = adam(3, of_opacity, *others)
                if fuse_stats:
                    loaded = ["raw_2d.0", "raw_2d.1", "grad2d", "count"]
                    loaded += ["radii.0", "radii.1", "max_radii"] if need_radii_stat else []
                    stats: _Job = loaded, update_stats
                    if num_cameras > 1:
                        loaded = [*per_camera("raw_2d.0"), *per_camera("raw_2d.1")]
                        loaded += [f"seen@{c}" for c in range(num_cameras)]
                        stats = [*loaded, "grad2d", "count"], update_all_stats
                    if not has_means and opacity_reg == 0.0:
                        stats, opacity = both(stats, opacity), None
                    for_elements(96, 1, seen, stats)
                if opacity is not None:
                    rows = active if opacity_reg > 0.0 else seen
                    for_elements(224 if has_means else 96, 1, rows, opacity)
                scf.yield_([])

        body(*refs[: len(names)])

    outputs = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((x.size,), x.dtype) for x in updated.values()),
        grid=(cdiv(n, 32 * words_per_block),),
        input_output_aliases={i: i for i in range(len(updated))},
        num_threads=num_threads,
        pdl_wait=True,
        pdl_launch=True,
    )(*(x.reshape(-1) for x in (*updated.values(), *arrays.values())))
    new = {name: x.reshape(updated[name].shape) for name, x in zip(updated, outputs, strict=True)}

    def group(kind: str, old: tuple[Array, ...]) -> tuple[Array, Array, Array, Array, Array]:
        return tuple(new.get(f"{kind}{i}", x) for i, x in enumerate(old))  # type: ignore[return-value]

    return (
        group("p", params),
        group("m", exp_avgs),
        group("v", exp_avg_sqs),
        new.get("grad2d", grad2d),
        new.get("count", count),
        new.get("max_radii", radii_stat),
        None if pending is None else (new["color_grads"], new["visible"]),
    )
