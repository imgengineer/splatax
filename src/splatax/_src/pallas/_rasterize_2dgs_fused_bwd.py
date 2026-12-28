# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU backward rasterization of surfels for tiles of 16 x 16 pixels."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
from jax.experimental.mosaic import gpu as mgpu
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    llvm,
    math as math_d,
    memref as memref_d,
    scf,
)

from ..constants import ALPHA_THRESHOLD, FILTER_INV_SQUARE_2DGS, MAX_ALPHA, MIN_ONE_MINUS_ALPHA
from . import _rasterize_2dgs_aux as aux
from ._mgpu import mgpu_call, mgpu_zero_buffers, mgpu_zero_buffers_warp32
from ._mgpu_mem import _REF_RO, _REF_RW, _check_i32_offsets
from ._mlir_math import _mlir_warp_sum_f32
from ._ptx import (
    _ptx_abs,
    _ptx_atom_global_add_u32,
    _ptx_clz,
    _ptx_copy_i32,
    _ptx_ex2_approx,
    _ptx_ld_global_v4_f32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v4_f32,
    _ptx_popc,
    _ptx_rcp_approx,
    _ptx_redux_max_s32,
    _ptx_shfl_idx_i32,
    _ptx_st_shared_v4_f32,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._rasterize_2dgs_aux import _NEG_LOG2E, _mlir_2dgs_reaches_rect, _mlir_compute_cofactors
from ._splitk import _mlir_splitk_dispatch_bwd, _mlir_splitk_load_planes

#: Surfels that a warp tests at once, one per lane.
_CHUNK: int = 32

#: Lanes whose numbers fit into the shared memory at once, see ``reduce`` in the kernel. With 16, a
#: block needs at most 15 KB, so that six of them fit into the shared memory of an SM.
_COLUMNS: int = 16

#: The warps take their tasks from a queue. More blocks than fit on the GPU find it empty.
_MAX_BLOCKS: int = 2048

#: Tiles with the longest lists that come before the inner segments of the split lists.
_FIRST_TILES: int = 256


def gradient_row(has_geometry: bool) -> int:
    """Length of the rows of ``SurfelGradients``, with or without the fourth feature and normal."""
    return 16 if has_geometry else 12


class SurfelGradients(NamedTuple):
    """Gradients of the surfels, flat and in ``float32``.

    Attributes:
        rows: ``(N, 12)``, or ``(N, 16)`` if there are four features or the normal has a gradient.
            With ``z = c0 + (mx - px) c1 - (my - py) c2``, the intersection of a ray with a surfel
            in homogeneous coordinates (see ``_mlir_compute_cofactors``), the first 9 numbers are
            the gradients of ``c0``, ``c1``, and ``c2`` for a constant point ``(mx, my)``. Then
            follow those of the 2D mean from the low-pass filter (2) and of the fourth feature (1).
            The longer rows end with those of the normal (3) and an unused number.
        opacities: ``(N,)``.
        colors: ``(N, 3)``, the gradients of the first three features.
        screen: ``(N, 2)`` with ``absgrad``, sums of the absolute screen-space gradients of the
            pixels, otherwise ``None``.
        background: ``(n_imgs, cdim)`` if there is one, otherwise ``None``.
    """

    rows: Array
    opacities: Array
    colors: Array
    screen: Array | None
    background: Array | None


def _int(x: int) -> ir.Value:
    return arith.constant(ir.IntegerType.get_signless(32), x)


def _float(x: float) -> ir.Value:
    return arith.constant(ir.F32Type.get(), float(x))


def _compare(kind: str, a: ir.Value, b: ir.Value) -> ir.Value:
    """Compare two integers (``"slt"``, ...) or two floats (``"OLT"``, ...)."""
    if kind.islower():
        return arith.cmpi(getattr(arith.CmpIPredicate, kind), a, b)
    return arith.cmpf(getattr(arith.CmpFPredicate, kind), a, b)


def _if(
    condition: ir.Value,
    then: Callable[[], Sequence[ir.Value] | None],
    otherwise: Callable[[], Sequence[ir.Value]] | Sequence[ir.Value] = (),
    types: Sequence[ir.Type] = (),
) -> list[ir.Value]:
    op = scf.IfOp(condition, list(types), has_else=bool(types))
    with ir.InsertionPoint(op.then_block):
        scf.yield_(list(then() or ()))
    if types:
        with ir.InsertionPoint(op.else_block):
            scf.yield_(list(otherwise() if callable(otherwise) else otherwise))
    return list(op.results)


def _while(
    types: Sequence[ir.Type],
    initial: Sequence[ir.Value],
    condition: Callable[..., ir.Value],
    body: Callable[..., Sequence[ir.Value]],
) -> list[ir.Value]:
    op = scf.WhileOp(list(types), list(initial))
    before, after = op.before.blocks.append(*types), op.after.blocks.append(*types)
    with ir.InsertionPoint(before):
        scf.condition(condition(*before.arguments), list(before.arguments))
    with ir.InsertionPoint(after):
        scf.yield_(list(body(*after.arguments)))
    return list(op.results)


def _store_v4_if(
    condition: ir.Value, values: Sequence[ir.Value], address: ir.Value, offset: int
) -> None:
    """Store four numbers in the shared memory, without a branch."""
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [address, *values, condition],
        f"@$5 st.shared.v4.b32 [$0+{offset}], {{$1, $2, $3, $4}};",
        "r,f,f,f,f,b",
        has_side_effects=True,
    )


def _pointer(ref: ir.Value, index: ir.Value) -> ir.Value:
    """Address of an element of an array of ``float32``."""
    i64, f32 = ir.IntegerType.get_signless(64), ir.F32Type.get()
    base, no_flags = mgpu.utils.memref_ptr(ref), llvm.GEPNoWrapFlags.none
    index = arith.extsi(i64, index)
    return llvm.getelementptr(base.type, base, [index], [-2147483648], f32, no_flags)


def _atomic_add_if(condition: ir.Value, pointer: ir.Value, value: ir.Value) -> None:
    """Add a number to the one at an address, without a branch."""
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [pointer, value, condition],
        "@$2 red.relaxed.gpu.global.add.f32 [$0], $1;",
        "l,f,b",
        has_side_effects=True,
    )


def _lanes_below(lane: ir.Value) -> ir.Value:
    """Bits of the lanes below ``lane``."""
    return mgpu.utils.inline_ptx("bmsk.clamp.b32 $0, 0, $1;", lane, result_types=lane.type)


def _backward_2dgs_pallas_fused(
    packed_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    awz_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    v_dist_1d: Array,
    *,
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    distloss: bool,
    absgrad: bool,
    aos_stride: int,
    has_normal_grad: bool = True,
    has_alpha_grad: bool = True,
    gid_slot: int | None = None,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = aux._BWD_SPLIT_STRIDE,
    ckpt_has_dist: bool = False,
    ckpt_has_nor: bool = True,
    zero_radii_1d: Array | None = None,
    zero_words: bool = False,
    mask_sh_grad: bool = False,
) -> SurfelGradients:
    """Gradients of the images with respect to the rows of ``_mlir_row_2dgs``.

    Each warp works on its own, without barriers. It takes a task from a queue, one of the four
    quadrants of a tile (or of a segment of its list), and goes through the list from the back, in
    chunks of 32 surfels:

    1. Each lane loads one surfel and tests whether it reaches the quadrant. If it does, the surfel
       goes to the shared memory of the warp.
    2. For each of these surfels, each lane evaluates its two pixels, which are four rows apart, and
       undoes the blending of those that the surfel covers.
    3. Few lanes have a gradient, since most surfels only cover a few pixels. These lanes write it to
       the shared memory, where each lane then adds up one of the numbers and adds the sum to the
       gradients. These numbers are neighbors in the memory, so that few requests reach the cache.

    With ``mask_sh_grad``, the gradients of colors that are 0 are left out. With ``gid_slot``, this
    number of a row is the index of the surfel in the gradients.
    """
    use_split = split_state is not None and split_max_ckpts > 0 and n_isects > 0
    total_tiles = n_imgs * tw * th

    # Gradients per surfel: the rows and, together, the opacity and the colors.
    is_wide = has_normal_grad or cdim > 3
    n_row = gradient_row(is_wide)
    sizes = {"rows": m_count * n_row, "opacities": m_count, "colors": m_count * 3}
    row_mults = [n_row, -1, 3]
    if absgrad:
        sizes["screen"] = m_count * 2
        row_mults.append(2)
    if has_bg:
        sizes["background"] = n_imgs * cdim
        row_mults.append(0)
    if n_isects == 0 and not has_bg:
        empty = {name: jnp.zeros((size,), jnp.float32) for name, size in sizes.items()}
        return SurfelGradients(
            empty["rows"], empty["opacities"], empty["colors"], empty.get("screen"), None
        )
    # The number of tasks taken so far, as an int32, whose zero is that of a float32.
    sizes["queue"] = 1
    row_mults.append(0)
    _check_i32_offsets(*sizes.values())
    if zero_radii_1d is not None:
        # The memory of the gradients is not needed before those of the image are known.
        zero_radii_1d, v_rgb_1d = jax.lax.optimization_barrier((zero_radii_1d, v_rgb_1d))
        zeros = mgpu_zero_buffers_warp32(
            [*sizes.values()], row_mults, zero_radii_1d, m_count, vis_words=zero_words
        )
    else:
        zeros = mgpu_zero_buffers([*sizes.values()])

    arrays = {
        "off": off_1d,
        "fid": fid_1d,
        "ft": ft_1d,
        "last": ll_1d,
        "v_rgb": v_rgb_1d,
        "surfels": packed_1d,
    }
    if has_bg:
        arrays["bg"] = bg_1d
    if has_mask:
        arrays["mask"] = msk_1d
    if has_alpha_grad:
        arrays["v_alpha"] = v_alpha_1d
    if has_normal_grad:
        arrays["v_normal"] = v_rnor_1d
    if distloss:
        arrays |= {"depth_sum": awz_1d, "v_dist": v_dist_1d}
    if use_split:
        assert split_state is not None
        out_rgb, out_normal, out_dist, ck_count, ck_meta, ck_planes, last_segment = split_state
        arrays |= {
            "out_rgb": out_rgb,
            "ck_count": ck_count,
            "ck_meta": ck_meta,
            "ck_planes": ck_planes,
            "last_segment": last_segment,
        }
        if has_normal_grad:
            arrays["out_normal"] = out_normal
        if distloss:
            arrays["out_dist"] = out_dist
    if tile_order_1d is not None:
        arrays["order"] = tile_order_1d

    n_state = 4 if distloss else 2
    n_normal = 3 if has_normal_grad else 0
    # A surfel in the shared memory: cofactors (9), 2D mean (2), opacity, features, index. With
    # normals or four features: features (4), normal (3), index. ``absgrad`` needs the transform.
    slot = (20 if is_wide else 16) + (8 if absgrad else 0)
    index_at = 19 if is_wide else 15
    # The sums of a surfel: its row of the gradients, opacity, and three features. ``absgrad`` adds
    # two numbers and two unused ones.
    n_sums = n_row + 4 + (4 if absgrad else 0)
    warp_floats = _CHUNK * slot + _COLUMNS * n_sums
    names, n_ro, n_out = list(arrays), len(arrays), len(sizes)

    def kernel(*k_args):
        @plgpu.inline_mgpu(
            arg_types=(*((_REF_RO,) * n_ro), *((_REF_RW,) * (n_out + 1))), return_type=()
        )
        def _run(ctx, *ir_args):
            del ctx
            ref = dict(zip(names, ir_args[:n_ro], strict=True))
            out = dict(zip(sizes, ir_args[n_ro : n_ro + n_out], strict=True))
            _emit(ref, out, ir_args[-1])

        # The outputs share the memory of the arguments before them.
        _run(*k_args[:n_ro], *k_args[n_ro + n_out :])

    def _emit(ref: dict[str, ir.Value], out: dict[str, ir.Value], smem: ir.Value) -> None:
        index, i1 = ir.IndexType.get(), ir.IntegerType.get_signless(1)
        i32, i64, f32 = _int(0).type, ir.IntegerType.get_signless(64), _float(0.0).type
        add, sub, mul, neg, fma = arith.addf, arith.subf, arith.mulf, arith.negf, math_d.fma
        zero, one, none = _float(0.0), _float(1.0), _int(0)
        false, true = arith.constant(i1, 0), arith.constant(i1, 1)

        thread = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
        hoisted_lane = arith.andi(thread, _int(31))
        slots = _smem_addr_u32(
            _smem_base_u32(smem),
            arith.muli(arith.shrui(thread, _int(5)), _int(warp_floats)),
        )
        columns = _CHUNK * slot * 4

        def lane_here() -> ir.Value:
            """The lane, in a way that nothing that depends on it leaves a loop.

            Otherwise, the compiler keeps many such numbers in registers during the whole kernel.
            """
            return _ptx_copy_i32(hoisted_lane)

        def load(name: str, first: ir.Value, n: int = 1) -> list[ir.Value]:
            """``n`` numbers of an array from an index on."""
            return [
                memref_d.load(
                    ref[name], [arith.addi(first, arith.constant(index, j)) if j else first]
                )
                for j in range(n)
            ]

        def surfel_row(gid: ir.Value, *fours: int) -> list[ir.Value]:
            """Groups of four numbers of a row of the rasterizers."""
            first = arith.muli(arith.extsi(i64, gid), arith.constant(i64, aos_stride))
            values: list[ir.Value] = []
            for j in fours:
                at = arith.addi(first, arith.constant(i64, 4 * j))
                values += _ptx_ld_global_v4_f32(ref["surfels"], at)
            return values

        def segments() -> ir.Value:
            """Number of inner segments of the lists."""
            if not use_split:
                return none
            count = memref_d.load(ref["ck_count"], [arith.constant(index, 0)])
            return arith.minui(count, _int(split_max_ckpts))

        def segment_of(task: ir.Value) -> tuple[ir.Value, ...]:
            """Tile, first step, end, and checkpoint (or -1) of a segment."""
            if not use_split:
                tile = task
                if tile_order_1d is not None:
                    tile = memref_d.load(ref["order"], [arith.index_cast(index, task)])
                return tile, none, _int(n_isects), _int(-1)
            # The longest tiles, then the inner segments, then the other tiles from the longest to
            # the shortest, so that the last tasks are short.
            count, n_first = segments(), min(_FIRST_TILES, total_tiles)
            inner = arith.subi(task, _int(n_first))
            block = arith.select(
                _compare("slt", inner, none),
                task,
                arith.select(
                    _compare("slt", inner, count),
                    arith.addi(inner, _int(total_tiles)),
                    arith.subi(task, count),
                ),
            )
            return _mlir_splitk_dispatch_bwd(
                block,
                ref.get("order"),
                none,
                ref["ck_count"],
                ref["ck_meta"],
                ref["last_segment"],
                split_max_ckpts,
                split_stride,
                n_isects,
                total_tiles,
            )[1:]

        def process(task: ir.Value) -> None:
            """Go through the list of a segment for the pixels of one quadrant."""
            lane = lane_here()
            quadrant = arith.andi(task, _int(3))
            tile, step_min, step_end, checkpoint = segment_of(arith.shrui(task, _int(2)))
            image = arith.divui(tile, _int(tw * th))
            tile_in_image = arith.subi(tile, arith.muli(image, _int(tw * th)))
            ty = arith.divui(tile_in_image, _int(tw))
            tx = arith.subi(tile_in_image, arith.muli(ty, _int(tw)))
            # Lane l has the pixels (l % 8, l // 8) and (l % 8, l // 8 + 4) of the quadrant.
            x = arith.addi(
                arith.shli(arith.andi(quadrant, _int(1)), _int(3)), arith.andi(lane, _int(7))
            )
            y = arith.addi(
                arith.shli(arith.shrui(quadrant, _int(1)), _int(3)), arith.shrui(lane, _int(3))
            )
            px_i = arith.addi(arith.shli(tx, _int(4)), x)
            py_i = arith.addi(arith.shli(ty, _int(4)), y)
            list_start = memref_d.load(ref["off"], [arith.index_cast(index, tile)])
            is_in_image = _compare("slt", px_i, _int(width))
            if has_mask:
                kept = memref_d.load(ref["mask"], [arith.index_cast(index, tile)])
                if kept.type != i1:
                    kept = _compare("ne", kept, arith.constant(kept.type, 0))
            if has_bg:
                first = arith.index_cast(index, arith.muli(image, _int(cdim)))
                bg = load("bg", first, cdim)

            def pixel(p: int) -> tuple[ir.Value, list[ir.Value], list[ir.Value]]:
                """Last step, cotangents, and state behind the segment of a pixel of the lane.

                The cotangents are those of the features and the normal, and twice that of the
                distortion. The state is the transmittance ``T`` and ``-dL / d log T``, which has
                the weights of the surfels behind times their gradients, and the terms of alpha and
                the background. With the distortion, also the sum of these weights, and
                ``2 D - D_all`` with the sums ``D`` and ``D_all`` of weights times depths, behind
                the segment and of the whole pixel.
                """
                row = arith.addi(py_i, _int(4 * p))
                at = arith.addi(
                    arith.muli(
                        arith.addi(
                            arith.muli(
                                arith.index_cast(index, image), arith.constant(index, height)
                            ),
                            arith.index_cast(index, row),
                        ),
                        arith.constant(index, width),
                    ),
                    arith.index_cast(index, px_i),
                )
                at_rgb = arith.muli(at, arith.constant(index, cdim))
                at_normal = arith.muli(at, arith.constant(index, 3))

                def read() -> list[ir.Value]:
                    (last,), (final_t,) = load("last", at), load("ft", at)
                    cot = load("v_rgb", at_rgb, cdim)
                    if has_normal_grad:
                        cot += load("v_normal", at_normal, 3)
                    of_t = load("v_alpha", at)[0] if has_alpha_grad else zero
                    v_dist, depth_sum = zero, zero
                    if distloss:
                        (v_dist,), (depth_sum,) = load("v_dist", at), load("depth_sum", at)
                    has_grad = false
                    for v in (*cot, of_t, v_dist):
                        has_grad = arith.ori(has_grad, _compare("UNE", v, zero))
                    if has_mask:
                        has_grad = arith.andi(has_grad, kept)
                    last = arith.select(has_grad, last, _int(-1))
                    if has_bg:
                        for b, v in zip(bg, cot[:cdim], strict=True):
                            of_t = fma(neg(b), v, of_t)
                    rest = mul(final_t, of_t) if has_alpha_grad or has_bg else zero
                    behind = [final_t, rest, zero, neg(depth_sum)][:n_state]

                    def from_checkpoint() -> list[ir.Value]:
                        """What is behind the segment is the image without what is before it."""
                        planes = [*range(1 + cdim)]
                        if has_normal_grad:
                            planes += range(1 + cdim, 4 + cdim)
                        n_planes = 1 + cdim + (3 if ckpt_has_nor else 0)
                        if distloss:
                            planes.append(n_planes)
                        in_tile = arith.addi(
                            arith.shli(arith.addi(y, _int(4 * p)), _int(4)),
                            x,
                        )
                        t, *before = _mlir_splitk_load_planes(
                            ref["ck_planes"], checkpoint, in_tile, n_planes + ckpt_has_dist, planes
                        )
                        total = load("out_rgb", at_rgb, cdim)
                        if has_bg:
                            total = [
                                sub(o, mul(final_t, b)) for o, b in zip(total, bg, strict=True)
                            ]
                        if has_normal_grad:
                            total += load("out_normal", at_normal, 3)
                        r = rest
                        for all_, a, v in zip(total, before, cot, strict=False):
                            r = fma(sub(a, all_), v, r)
                        if not distloss:
                            return [t, r]
                        depth_before = before[cdim - 1]
                        w, d = sub(t, final_t), sub(depth_sum, depth_before)
                        dist = sub(load("out_dist", at)[0], before[-1])
                        cross = sub(mul(sub(one, t), d), mul(depth_before, w))
                        r = fma(mul(_float(-2.0), v_dist), sub(dist, cross), r)
                        return [t, r, w, fma(_float(2.0), d, neg(depth_sum))]

                    if use_split:
                        is_covered = arith.andi(
                            _compare("sge", checkpoint, none), _compare("sge", last, step_end)
                        )
                        behind = _if(is_covered, from_checkpoint, behind, [f32] * n_state)
                    if distloss:
                        cot.append(mul(_float(2.0), v_dist))
                    return [last, *cot, *behind]

                n_cot = cdim + n_normal + distloss
                last, *rest = _if(
                    arith.andi(is_in_image, _compare("slt", row, _int(height))),
                    read,
                    [_int(-1), *([zero] * (n_cot + n_state))],
                    [i32, *([f32] * (n_cot + n_state))],
                )
                return last, rest[:n_cot], rest[n_cot:]

            pixels = [pixel(0), pixel(1)]
            lasts, cots = [q[0] for q in pixels], [q[1] for q in pixels]
            state = [*pixels[0][2], *pixels[1][2]]
            if has_bg:

                def add_background() -> None:
                    for c in range(cdim):
                        v = fma(state[0], cots[0][c], mul(state[n_state], cots[1][c]))
                        v, at = _mlir_warp_sum_f32(v), arith.muli(image, _int(cdim))
                        is_first = _compare("eq", lane_here(), none)
                        at = arith.addi(at, _int(c))
                        _atomic_add_if(is_first, _pointer(out["background"], at), v)

                _if(_compare("slt", checkpoint, none), add_background)

            px = add(arith.sitofp(f32, px_i), _float(0.5))
            py = add(arith.sitofp(f32, py_i), _float(0.5))
            last = _ptx_redux_max_s32(arith.maxsi(*lasts))
            step_max = arith.minsi(last, arith.subi(step_end, _int(1)))

            def chunk(top: ir.Value, *state: ir.Value) -> list[ir.Value]:
                """The surfels ``top - 31`` to ``top`` of the list, one per lane."""
                lane = lane_here()
                first = arith.subi(top, _int(_CHUNK - 1))
                step = arith.addi(first, lane)

                def test() -> list[ir.Value]:
                    at = arith.addi(list_start, step)
                    row = memref_d.load(ref["fid"], [arith.index_cast(index, at)])
                    v = surfel_row(row, 0, 1, 2)
                    *cof, mx, my = _mlir_compute_cofactors(*v[:11], width=width, height=height)
                    mean, opacity = (mx, my), v[11]
                    to = _smem_addr_u32(slots, arith.muli(lane, _int(slot)))
                    fours = {0: cof[:4], 4: cof[4:8], 8: (cof[8], *mean, opacity)}
                    if absgrad:
                        fours |= {slot - 8: (*v[:2], *v[3:5]), slot - 4: (*v[6:9], zero)}
                    for j, four in fours.items():
                        _ptx_st_shared_v4_f32(*four, to, 4 * j)
                    is_live = true
                    if aux._CULL_2DGS:
                        cx, cy = (
                            add(q, sub(_float(3.5), arith.sitofp(f32, in_quadrant)))
                            for q, in_quadrant in (
                                (px, arith.andi(lane, _int(7))),
                                (py, arith.shrui(lane, _int(3))),
                            )
                        )
                        is_live = _mlir_2dgs_reaches_rect(cof, *mean, opacity, cx, cy, 3.5, 3.5)

                    def store_features() -> None:
                        w = surfel_row(row, 3, 4) if aos_stride > 16 else surfel_row(row, 3)
                        normal, features = w[:3], [*w[3:7], *([zero] * 3)][:4]
                        gid = arith.bitcast(f32, row) if gid_slot is None else w[gid_slot - 12]
                        w = [*features, *normal, gid] if is_wide else [*features[:3], gid]
                        for j in range(0, len(w), 4):
                            _ptx_st_shared_v4_f32(*w[j : j + 4], to, 48 + 4 * j)

                    _if(is_live, store_features)
                    return [is_live]

                (is_live,) = _if(_compare("sge", step, step_min), test, [false], [i1])

                def next_surfel(bits: ir.Value, *state: ir.Value) -> list[ir.Value]:
                    k = arith.subi(_int(31), _ptx_clz(bits))
                    at = _smem_addr_u32(slots, arith.muli(k, _int(slot)))
                    state = blend(arith.addi(first, k), at, list(state))
                    return [arith.xori(bits, arith.shli(_int(1), k)), *state]

                _, *state = _while(
                    [i32, *([f32] * len(state))],
                    [_ptx_vote_ballot(is_live), *state],
                    lambda bits, *_: _compare("ne", bits, none),
                    next_surfel,
                )
                return [arith.subi(top, _int(_CHUNK)), *state]

            def blend(step: ir.Value, at: ir.Value, state: list[ir.Value]) -> list[ir.Value]:
                """Undo the blending of the surfel at the address ``at`` and add its gradients."""
                c0x, c0y, c0z, c1x = _ptx_ld_shared_v4_f32(at, 0)
                c1y, c1z, c2x, c2y = _ptx_ld_shared_v4_f32(at, 16)
                c2z, mx, my, opacity = _ptx_ld_shared_v4_f32(at, 32)
                dx = sub(mx, px)
                dx2 = mul(dx, dx)
                line = [fma(dx, b, a) for a, b in ((c0x, c1x), (c0y, c1y), (c0z, c1z))]
                # Sums over the pixels of the lane: gradient of z (3), the same times -dy (3),
                # gradient of the filter, the same times dy, gradients of the opacity and of the
                # depth, and the absolute screen-space gradients (2)
                sums = [zero] * (10 + 2 * absgrad)
                new_state, weights, is_hit = [], [], false
                for p in range(2):
                    old = state[p * n_state : (p + 1) * n_state]
                    # The same operations as in the forward kernel, so that both find the same
                    # pixels.
                    row = py if p == 0 else add(py, _float(4.0))
                    dy = sub(my, row)
                    zx, zy, zz = (
                        fma(neg(dy), c2, a) for c2, a in zip((c2x, c2y, c2z), line, strict=True)
                    )
                    inv_zz = _ptx_rcp_approx(zz)
                    u, v = mul(zx, inv_zz), mul(zy, inv_zz)
                    r2 = fma(u, u, mul(v, v))
                    r2_filter = mul(_float(FILTER_INV_SQUARE_2DGS), fma(dy, dy, dx2))
                    is_surfel = _compare("OLE", r2, r2_filter)
                    exponent = arith.select(is_surfel, r2, r2_filter)
                    falloff = _ptx_ex2_approx(mul(_float(0.5 * _NEG_LOG2E), exponent))
                    raw = mul(opacity, falloff)
                    is_covered = arith.andi(
                        arith.andi(
                            _compare("sle", step, lasts[p]),
                            _compare("OGT", _ptx_abs(zz), _float(1e-12)),
                        ),
                        _compare("OGE", raw, _float(ALPHA_THRESHOLD)),
                    )

                    def shade() -> list[ir.Value]:
                        """New state, weight, and sums of a pixel that the surfel covers."""
                        t, r, *distortion = old
                        cot, new_sums, new = cots[p], list(sums), []
                        is_free = _compare("OLE", raw, _float(MAX_ALPHA))
                        alpha = arith.select(is_free, raw, _float(MAX_ALPHA))
                        inv = _ptx_rcp_approx(
                            arith.maxnumf(_float(MIN_ONE_MINUS_ALPHA), sub(one, alpha))
                        )
                        t = mul(t, inv)
                        weight = mul(alpha, t)
                        values = list(_ptx_ld_shared_v4_f32(at, 48)[:cdim])
                        if has_normal_grad:
                            values += _ptx_ld_shared_v4_f32(at, 64)[:3]
                        g_weight = mul(values[0], cot[0])
                        for a, b in zip(values[1:], cot[1:], strict=False):
                            g_weight = fma(a, b, g_weight)
                        if distloss:
                            # The distortion is the sum of w_i w_j |z_i - z_j| over all i and j. The
                            # surfels are sorted by depth.
                            behind, d = distortion
                            depth, v_dist = values[cdim - 1], cot[-1]
                            before = sub(sub(one, t), behind)
                            g_weight = fma(v_dist, fma(depth, add(before, weight), d), g_weight)
                            new_sums[9] = fma(v_dist, mul(weight, before), new_sums[9])
                            new = [add(behind, weight), fma(add(weight, weight), depth, d)]
                        g_alpha = arith.select(is_free, fma(t, g_weight, mul(inv, r)), zero)
                        g_exponent = neg(mul(raw, g_alpha))
                        # Gradients of z = zz (u, v, 1), or of the filter around the 2D mean
                        g_z = arith.select(is_surfel, mul(g_exponent, inv_zz), zero)
                        g_mean = arith.select(
                            is_surfel, zero, mul(g_exponent, _float(FILTER_INV_SQUARE_2DGS))
                        )
                        g_zy = neg(mul(g_z, dy))
                        for j, x in enumerate((u, v, neg(r2))):
                            new_sums[j] = fma(g_z, x, new_sums[j])
                            new_sums[3 + j] = fma(g_zy, x, new_sums[3 + j])
                        new_sums[6] = add(new_sums[6], g_mean)
                        new_sums[7] = fma(g_mean, dy, new_sums[7])
                        new_sums[8] = fma(falloff, g_alpha, new_sums[8])
                        if absgrad:
                            # As in ``_from_gradient_rows``, but for one pixel
                            m00, m01, m10, m11 = _ptx_ld_shared_v4_f32(at, 4 * (slot - 8))
                            m20, m21, m22, _ = _ptx_ld_shared_v4_f32(at, 4 * (slot - 4))
                            scale = _ptx_abs(mul(g_z, m22))
                            for j, (a0, a1, q) in enumerate(((m10, m11, row), (m00, m01, px))):
                                h0, h1 = fma(q, m20, neg(a0)), fma(q, m21, neg(a1))
                                x = _ptx_abs(fma(h0, v, neg(mul(h1, u))))
                                new_sums[10 + j] = fma(scale, x, new_sums[10 + j])
                        return [true, t, fma(neg(weight), g_weight, r), *new, weight, *new_sums]

                    is_covered, *values = _if(
                        is_covered,
                        shade,
                        [false, *old, zero, *sums],
                        [i1, *([f32] * (n_state + 1 + len(sums)))],
                    )
                    is_hit = arith.ori(is_hit, is_covered)
                    new_state += values[:n_state]
                    weights.append(values[n_state])
                    sums = values[n_state + 1 :]
                hits = _ptx_vote_ballot(is_hit)
                _if(
                    _compare("ne", hits, none),
                    lambda: reduce(at, hits, is_hit, dx, weights, sums),
                )
                return new_state

            def reduce(
                at: ir.Value,
                hits: ir.Value,
                is_hit: ir.Value,
                dx: ir.Value,
                weights: list[ir.Value],
                sums: list[ir.Value],
            ) -> None:
                """Add the sums over all lanes to the gradients of the surfel.

                The lanes with a gradient write it to the first columns in the shared memory, and
                other lanes fill them with zeros up to a multiple of four. Then, lane ``l`` adds up
                the number ``l`` of all columns.
                """
                lane = lane_here()
                n = _ptx_popc(hits)
                n_below = _ptx_popc(arith.andi(hits, _lanes_below(lane)))
                column = arith.select(is_hit, n_below, arith.addi(n, arith.subi(lane, n_below)))
                end = arith.andi(arith.addi(n, _int(3)), _int(-4))
                scratch = arith.addi(slots, _int(columns))
                # Lanes without a number of their own read another one instead.
                number = _smem_addr_u32(scratch, arith.minui(lane, _int(n_sums - 1)))

                features = [
                    fma(weights[0], cots[0][c], mul(weights[1], cots[1][c]))
                    for c in range(cdim + n_normal)
                ]
                if distloss:
                    features[cdim - 1] = add(features[cdim - 1], sums[9])
                values = [
                    *sums[:3],
                    *(mul(dx, s) for s in sums[:3]),
                    *sums[3:6],
                    mul(dx, sums[6]),
                    sums[7],
                    features[3] if cdim > 3 else zero,
                ]
                if is_wide:
                    values += [*(features[cdim:] or [zero] * 3), zero]
                values += [sums[8], *([*features[: min(cdim, 3)], zero, zero][:3])]
                if absgrad:
                    values += [*sums[10:], zero, zero]

                def fill(first: int, stop: ir.Value) -> None:
                    """Write the columns ``first`` to ``first + stop``."""
                    at = arith.subi(column, _int(first)) if first else column
                    to = _smem_addr_u32(scratch, arith.muli(at, _int(n_sums)))
                    for j in range(0, n_sums, 4):
                        _store_v4_if(_compare("ult", at, stop), values[j : j + 4], to, 4 * j)

                def total(stop: ir.Value, j: int = 0) -> ir.Value:
                    """Sum of the number of this lane over the columns ``j`` to ``stop``."""
                    a, b, c, d = (
                        _ptx_ld_shared_f32(number, 4 * n_sums * (j + i)) for i in range(4)
                    )
                    x = add(add(a, b), add(c, d))
                    if j + 4 == _COLUMNS:
                        return x
                    has_more = _compare("sgt", stop, _int(j + 4))
                    return _if(has_more, lambda: [add(x, total(stop, j + 4))], [x], [f32])[0]

                def batch(first: int) -> ir.Value:
                    """Sum over the columns from ``first`` on."""
                    rest = arith.subi(end, _int(first)) if first else end
                    stop = arith.minsi(rest, _int(_COLUMNS))
                    fill(first, stop)
                    x = total(stop)
                    first += _COLUMNS
                    if first >= 32:
                        return x
                    has_more = _compare("sgt", end, _int(first))
                    return _if(has_more, lambda: [add(x, batch(first))], [x], [f32])[0]

                value = batch(0)
                gid = _ptx_ld_shared_i32(at, 4 * index_at)
                # One instruction for all lanes. With one per array, each gets a branch.
                c = arith.subi(lane, _int(n_row + 1))
                pointer = _pointer(out["colors"], arith.addi(arith.muli(gid, _int(3)), c))
                is_added = _compare("slt", c, _int(3))
                if mask_sh_grad:
                    color = _ptx_ld_shared_f32(_smem_addr_u32(at, arith.andi(c, _int(3))), 48)
                    is_kept = arith.ori(_compare("slt", c, none), _compare("OGT", color, zero))
                    is_added = arith.andi(is_added, is_kept)
                if absgrad:
                    j = arith.subi(lane, _int(n_row + 4))
                    is_screen = _compare("ult", j, _int(2))
                    to_screen = _pointer(out["screen"], arith.addi(arith.shli(gid, _int(1)), j))
                    pointer = arith.select(is_screen, to_screen, pointer)
                    is_added = arith.ori(is_added, is_screen)
                to_row = _pointer(out["rows"], arith.addi(arith.muli(gid, _int(n_row)), lane))
                pointer = arith.select(
                    _compare("eq", lane, _int(n_row)), _pointer(out["opacities"], gid), pointer
                )
                pointer = arith.select(_compare("slt", lane, _int(n_row)), to_row, pointer)
                _atomic_add_if(is_added, pointer, value)

            _while(
                [i32, *([f32] * len(state))],
                [step_max, *state],
                lambda top, *_: _compare("sge", top, step_min),
                chunk,
            )

        # Take tasks until the queue is empty.
        loop = scf.WhileOp([i32], [])
        before, after = loop.before.blocks.append(), loop.after.blocks.append(i32)
        with ir.InsertionPoint(before):
            (task,) = _if(
                _compare("eq", lane_here(), none),
                lambda: [_ptx_atom_global_add_u32(out["queue"], arith.constant(i64, 0), _int(1))],
                [none],
                [i32],
            )
            task = _ptx_shfl_idx_i32(task, none)
            n_tasks = arith.shli(arith.addi(segments(), _int(total_tiles)), _int(2))
            scf.condition(_compare("slt", task, n_tasks), [task])
        with ir.InsertionPoint(after):
            process(after.arguments[0])
            scf.yield_([])

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((n,), jnp.float32) for n in sizes.values()),
        grid=(min(total_tiles + (split_max_ckpts if use_split else 0), _MAX_BLOCKS),),
        input_output_aliases={n_ro + i: i for i in range(n_out)},
        scratch_types=(plgpu.SMEM((4 * warp_floats,), jnp.int32),),
        pdl_wait=True,
        pdl_launch=True,
    )(*arrays.values(), *zeros)
    grads = dict(zip(sizes, res, strict=True))
    return SurfelGradients(
        grads["rows"],
        grads["opacities"],
        grads["colors"],
        grads.get("screen"),
        grads.get("background"),
    )
