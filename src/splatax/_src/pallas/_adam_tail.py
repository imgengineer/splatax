# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU kernel for the last part of a training step."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, math as math_d, memref as memref_d, scf

from ..constants import SH_C0
from ._adam_common import _mlir_adam_elem
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _check_i32_offsets
from ._ptx import (
    _mlir_sigmoid,
    _ptx_rcp_approx,
    _ptx_vote_ballot,
    _store_f32,
)

_ROWS = 32


def selective_adam_trainer_tail_pallas(
    params: tuple[Array, Array, Array, Array, Array],
    grads: tuple[Array, Array, Array, Array, Array],
    exp_avgs: tuple[Array, Array, Array, Array, Array],
    exp_avg_sqs: tuple[Array, Array, Array, Array, Array],
    *,
    scales_act: Array | None,
    opacities_act: Array | None,
    radii: Array,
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

    With ``projection_updated``, the scales and quaternions stay as they are. ``vis_words`` (one
    ``int32`` per 32 rows, bit ``j`` = ``radii[32 * w + j] > 0``) replaces reading the radii.
    Moments in bfloat16 need ``rounding_seed``.
    """
    n = params[0].shape[0]
    if n == 0:
        return (
            params, exp_avgs, exp_avg_sqs, grad2d, count, radii_stat,
            None if pending is None else pending[:2],
        )  # fmt: skip
    has_color_grad = sh_grad_masked or sh_colors is not None
    has_words = vis_words is not None and not need_radii_stat
    has_reg = scale_reg > 0.0 or opacity_reg > 0.0
    indices = [i for i in range(5) if not (projection_updated and i in (1, 2))]

    # Arrays that the kernel overwrites, and those that it only reads.
    updated: dict[str, Array] = {}
    for i in indices:
        updated |= {f"p{i}": params[i], f"m{i}": exp_avgs[i], f"v{i}": exp_avg_sqs[i]}
    if fuse_stats:
        updated |= {"grad2d": grad2d, "count": count}
        if need_radii_stat:
            updated["max_radii"] = radii_stat
    arrays = {f"g{i}": grads[i] for i in indices}
    arrays |= {"lrs": jnp.asarray(lrs, jnp.float32), "n_active": jnp.reshape(n_active, (1,))}
    arrays["seed"] = jnp.reshape(0 if rounding_seed is None else rounding_seed, (1,))
    if has_words:
        assert vis_words is not None
        arrays["words"] = vis_words.astype(jnp.int32)
    else:
        arrays["radii"] = radii.astype(jnp.int32)
    if fuse_stats:
        arrays["raw_2d"] = raw_2d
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
        @plgpu.inline_mgpu(
            arg_types=(_REF_RW,) * len(updated) + (_REF_RO,) * len(arrays), return_type=()
        )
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
            first = arith.muli(block, ci(_ROWS))

            # Bits of the rows of this block that hold Gaussians, and of the visible ones.
            num_rows = ci(n)
            if is_bucketed:
                num_rows = arith.minsi(num_rows, load("n_active", zero))
            left = arith.maxsi(arith.subi(num_rows, first), zero)
            partial = arith.subi(arith.shli(one, arith.andi(left, ci(31))), one)
            active = arith.select(is_("sge", left, ci(_ROWS)), ci(-1), partial)
            if has_words:
                seen = load("words", block)
            else:
                row = arith.andi(tid, ci(31))
                if_row = scf.IfOp(has(active, row), [i1], has_else=True)
                with ir.InsertionPoint(if_row.then_block):
                    i = arith.muli(arith.addi(first, row), ci(2))
                    radius_x, radius_y = load("radii", i), load("radii", arith.addi(i, one))
                    is_seen = arith.andi(is_("sgt", radius_x, zero), is_("sgt", radius_y, zero))
                    scf.yield_([is_seen])
                with ir.InsertionPoint(if_row.else_block):
                    scf.yield_([arith.constant(i1, 0)])
                seen = _ptx_vote_ballot(if_row.results[0])
            seen = arith.andi(seen, active)

            def regularized(g: ir.Value, weight: float, values_per_row: float) -> ir.Value:
                if weight == 0.0:
                    return g
                size = arith.sitofp(f32, num_rows)
                size = arith.maximumf(arith.mulf(cf(values_per_row), size), cf(1.0))
                return arith.addf(g, arith.mulf(cf(weight), _ptx_rcp_approx(size)))

            def update(k: int, i: ir.Value, g: ir.Value, p: ir.Value | None = None) -> None:
                _mlir_adam_elem(
                    *(ref[f"{kind}{k}"] for kind in "pmv"),
                    arith.index_cast(index, i),
                    g,
                    load("lrs", ci(k)),
                    *betas,
                    seed=load("seed", zero),
                    p=load(f"p{k}", i) if p is None else p,
                )

            def for_elements(thread: int, columns: int, rows: ir.Value, emit) -> None:
                """Run ``emit(i)`` for all elements ``i`` in ``rows`` of an array with ``columns``.

                Each has its own thread, starting with ``thread``.
                """
                element = arith.subi(tid, ci(thread))
                if_mine = scf.IfOp(is_("ult", element, ci(_ROWS * columns)))
                with ir.InsertionPoint(if_mine.then_block):
                    if_row = scf.IfOp(has(rows, arith.divui(element, ci(columns))))
                    with ir.InsertionPoint(if_row.then_block):
                        emit(arith.addi(arith.muli(first, ci(columns)), element))
                        scf.yield_([])
                    scf.yield_([])

            def update_opacity(i: ir.Value) -> None:
                g = regularized(load("g3", i), opacity_reg, 1.0)
                p = load("p3", i)
                a = load("opacities", i) if "opacities" in arrays else _mlir_sigmoid(p)
                update(3, i, arith.mulf(g, arith.mulf(a, arith.subf(cf(1.0), a))), p)

            def update_scale(i: ir.Value) -> None:
                g = regularized(load("g1", i), scale_reg, 3.0)
                p = load("p1", i)
                a = load("scales", i) if "scales" in arrays else math_d.exp(p)
                update(1, i, arith.mulf(g, a), p)

            def update_color(i: ir.Value) -> None:
                g = load("g4", i)
                if sh_colors is not None:
                    is_kept = arith.cmpf(arith.CmpFPredicate.OGT, load("colors", i), cf(0.0))
                    g = arith.select(is_kept, g, cf(0.0))
                if pending is not None:
                    at = arith.addi(arith.muli(load("slot", zero), ci(3 * n)), i)
                    _store_f32(g, ref["color_grads"], arith.index_cast(index, at))
                if has_color_grad:
                    g = arith.mulf(g, cf(SH_C0))
                update(4, i, g)

            def update_stats(i: ir.Value) -> None:
                x, y = arith.muli(i, ci(2)), arith.addi(arith.muli(i, ci(2)), one)
                gx = arith.mulf(load("raw_2d", x), cf(scale_x))
                gy = arith.mulf(load("raw_2d", y), cf(scale_y))
                norm = math_d.sqrt(math_d.fma(gy, gy, arith.mulf(gx, gx)))
                store(arith.addf(load("grad2d", i), norm), "grad2d", i)
                store(arith.addf(load("count", i), cf(1.0)), "count", i)
                if need_radii_stat:
                    radius = arith.sitofp(f32, arith.maxsi(load("radii", x), load("radii", y)))
                    radius = arith.mulf(radius, cf(inv_max_wh))
                    store(arith.maximumf(load("max_radii", i), radius), "max_radii", i)

            if pending is not None:
                if_zero = scf.IfOp(is_("eq", tid, zero))
                with ir.InsertionPoint(if_zero.then_block):
                    at = arith.muli(load("slot", zero), ci(pending[1].shape[-1]))
                    store(seen, "visible", arith.addi(at, block))
                    scf.yield_([])

            # No two threads write to the same element, so there are no barriers.
            if_any = scf.IfOp(is_("ne", active if has_reg else seen, zero))
            with ir.InsertionPoint(if_any.then_block):
                if not projection_updated:
                    for_elements(0, 4, seen, lambda i: update(2, i, load("g2", i)))
                    for_elements(128, 3, active if scale_reg > 0.0 else seen, update_scale)
                for_elements(224, 1, active if opacity_reg > 0.0 else seen, update_opacity)
                for_elements(0, 3, seen, update_color)
                if fuse_stats:
                    for_elements(96, 1, seen, update_stats)
                for_elements(128, 3, seen, lambda i: update(0, i, load("g0", i)))
                scf.yield_([])

        body(*refs[: len(names)])

    outputs = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((x.size,), x.dtype) for x in updated.values()),
        grid=(cdiv(n, _ROWS),),
        input_output_aliases={i: i for i in range(len(updated))},
        num_threads=2,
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
