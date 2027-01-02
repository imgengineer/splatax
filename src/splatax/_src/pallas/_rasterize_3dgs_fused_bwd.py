# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU backward rasterization of 3D Gaussians for tiles of 16 x 16 pixels."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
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

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA
from . import _rasterize_3dgs_aux as aux
from ._backward_plan import mgpu_plan_backward
from ._integer_sums import (
    Scale,
    _add_integer_if,
    _mlir_extents,
    _mlir_limit,
    _mlir_load_sums,
    _mlir_scaled,
    _packed,
    factor_for,
    integer_row,
    mgpu_integers_to_floats,
)
from ._isect_accutile import _mlir_row_conic
from ._mgpu import mgpu_call, mgpu_zero_buffers, mgpu_zero_buffers_warp32
from ._mgpu_mem import _REF_RO, _REF_RW, _check_i32_offsets, inline_mgpu
from ._mlir_flow import _compare, _float, _if, _int, _pointer, _while
from ._ptx import (
    _ptx_abs,
    _ptx_atom_global_add_u32,
    _ptx_bar_warp_sync,
    _ptx_clz,
    _ptx_copy_i32,
    _ptx_ex2_approx,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v4_i32,
    _ptx_ld_shared_v4_f32,
    _ptx_rcp_approx,
    _ptx_redux_max_s32,
    _ptx_shfl_idx_i32,
    _ptx_st_shared_v4_f32,
    _ptx_vote_ballot,
    _shfl_bfly,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._splitk import _mlir_splitk_load_planes
from ._tile_blocks import _INDEX_BITS, _pairs_have_groups

#: Gaussians that a warp tests at once, one per lane.
_CHUNK: int = 32

#: The warps take their tasks from a queue. More of them than fit on the GPU find it empty.
_MAX_WARPS: int = 8192

#: Groups of 8 x 4 pixels, one per lane, from the top to the bottom of half a tile.
_GROUPS: int = 4


def gradient_row(cdim: int, absgrad: bool, deterministic: bool = False) -> int:
    """Length of the rows of ``GaussianGradients``."""
    n = 6 + cdim + (2 if absgrad else 0)
    return integer_row(n) if deterministic else n


class GaussianGradients(NamedTuple):
    """Gradients of the 2D Gaussians, flat and in ``float32``.

    Attributes:
        rows: ``(N, 6 + cdim)``. With ``v``, the derivative of the loss with respect to the
            exponent ``-q / 2`` of the Gaussian at a pixel times -1, where ``q = d^T C d`` for the
            conic ``C`` and the distance ``d = (dx, dy)`` of the mean from the pixel, the first
            numbers are the sums over the pixels of ``v dx``, ``v dy``, ``v dx^2``, ``v dx dy``,
            ``v dy^2`` and ``v``. The gradients of the colors follow. With ``absgrad``, the last
            two numbers are the sums of the absolute gradients of the mean. Those of deterministic
            gradients are integers. ``_mlir_load_numbers`` reads both.
        means2d: ``(N, 2)``. This and the others are ``None`` if there are rows.
        conics: ``(N, 3)``.
        colors: ``(N, cdim)``.
        opacities: ``(N,)``.
        screen: ``(N, 2)`` with ``absgrad``, the sums of the absolute gradients of the mean.
    """

    rows: Array | None
    means2d: Array | None = None
    conics: Array | None = None
    colors: Array | None = None
    opacities: Array | None = None
    screen: Array | None = None


class _Sums(NamedTuple):
    """How a warp adds up the numbers of a Gaussian, see ``_plan_sums``.

    Attributes:
        inputs: For each number that a lane has after the first step, the input of the lanes in the
            upper and in the lower half of the pixels. Both keep it if the second one is ``None``.
        columns: For each number that a lane has before the sums over the columns and each of the
            four rows of lanes: the position among the numbers of the lane, and the power of ``dx``
            to multiply it with.
        lane_of: The lane that ends up with each number of the row.
    """

    inputs: list[tuple[int, int | None]]
    columns: list[list[tuple[int, int] | None]]
    lane_of: dict[int, int]


def _scales(cdim: int, absgrad: bool, as_rows: bool) -> list[Scale]:
    """What limits the numbers of a row, or the gradients that replace them without ``as_rows``."""
    if as_rows:
        mean, opacity = [(1, 1, 0, 0, 0), (1, 0, 1, 0, 0)], (1, 0, 0, 0, 0)
    else:
        # A Gaussian that any pixel sees has at least the opacity 1 / 255.
        mean, opacity = [(1, 0, 0, 1, 0)] * 2, (1, 0, 0, 0, 8)
    conic = [(1, 2, 0, 0, 0), (1, 1, 1, 0, 0), (1, 0, 2, 0, 0)]
    return [
        *mean,
        *conic,
        opacity,
        *([(1, 0, 0, 0, 0)] * cdim),
        *([(1, 0, 0, 1, 0)] * (2 if absgrad else 0)),
    ]


def _mlir_load_numbers(
    rows: ir.Value,
    row: ir.Value,
    row_size: int,
    numbers: Sequence[int],
    color: ir.Value | None = None,
) -> list[ir.Value]:
    """Numbers of a row of ``GaussianGradients`` for three colors, as floats.

    ``row_size`` is that of ``gradient_row``. ``color`` is added to the numbers, for the gradient of
    any of the colors instead of the first one.
    """
    for absgrad in (False, True):
        n = gradient_row(3, absgrad)
        if row_size == gradient_row(3, absgrad, deterministic=True):
            scales = _scales(3, absgrad, as_rows=True)
            return _mlir_load_sums(rows, row, n, {k: scales[k] for k in numbers}, color)
    first, f32 = arith.muli(row, _int(row_size)), _float(0.0).type
    if color is not None:
        first = arith.addi(first, color)
    return [llvm.load(f32, _pointer(rows, arith.addi(first, _int(k)))) for k in numbers]


def _plan_sums(n_others: int) -> _Sums:
    """Plan the sums over the lanes of a warp, which have 4 rows with 8 columns of pixels.

    The inputs are ``v``, ``v dy``, ``v dy^2``, and ``n_others`` numbers that are already those of
    the row of gradients. All pixels of a column have the same ``dx``. So the four lanes of a column
    add up the inputs first, each lane some of them, before ``v dx``, ``v dx^2``, and ``v dx dy``
    follow for the whole column. Then come the sums over the columns. For three colors, that takes
    9 shuffles instead of 12.
    """
    number_of = {0: 5, 1: 1, 2: 4} | {k: 3 + k for k in range(3, 3 + n_others)}
    half = (3 + n_others + 1) // 2
    upper, lower = [0, 1, *range(3, 1 + half)], [2, *range(1 + half, 3 + n_others)]
    inputs = list(itertools.zip_longest(upper, lower))
    # In the second step, each of the two rows of a half keeps one number of each pair, and both
    # keep the last one of an odd number: (input, position).
    held: list[list[tuple[int, int]]] = [
        [
            (inputs[k + row % 2][row // 2], k // 2)
            for k in range(0, half - half % 2, 2)
            if inputs[k + row % 2][row // 2] is not None
        ]
        for row in range(4)
    ]
    # What each row of lanes adds up over the columns: (number of the row, position, power of dx).
    wanted = []
    for row in held:
        numbers = [(number_of[x], position, 0) for x, position in row]
        if row and row[0][0] == 0:
            numbers[1:1] = [(0, 0, 1), (2, 0, 2)]
        elif row and row[0][0] == 1:
            numbers[1:1] = [(3, 0, 1)]
        wanted.append(numbers)
    if half % 2:
        for k, x in enumerate(inputs[-1]):
            if x is not None:
                least = min(wanted[2 * k : 2 * k + 2], key=len)
                least.append((number_of[x], half // 2, 0))
    size = max(map(len, wanted))
    columns = [[w[k][1:] if k < len(w) else None for w in wanted] for k in range(size)]
    # Follow the numbers through the last three steps.
    lanes = [
        [w[k][0] if k < len(w) else None for w in wanted for _ in range(8)] for k in range(size)
    ]
    for delta in (4, 2, 1):
        k = len(lanes) // 2
        pairs = zip(lanes[:k], lanes[k : 2 * k], strict=True)
        merged = [[(b if i & delta else a)[i] for i in range(32)] for a, b in pairs]
        lanes = merged + lanes[2 * k :]
    lane_of = {number: lanes[0].index(number) for number in range(6 + n_others)}
    return _Sums(inputs, columns, lane_of)


def _add_up(plan: _Sums, inputs: Sequence[ir.Value], dx: ir.Value, lane: ir.Value) -> ir.Value:
    """Sum of one number over the warp, see ``_plan_sums``."""
    add, mul, select = arith.addf, arith.mulf, arith.select
    is_set = {d: _compare("ne", arith.andi(lane, _int(d)), _int(0)) for d in (16, 8, 4, 2, 1)}

    def exchange(a: ir.Value, b: ir.Value, delta: int) -> ir.Value:
        """Sum of ``a`` in half of the lanes and of ``b`` in the others."""
        keep, send = select(is_set[delta], b, a), select(is_set[delta], a, b)
        return add(keep, _shfl_bfly(send, delta))

    def add_partner(a: ir.Value, delta: int) -> ir.Value:
        return add(a, _shfl_bfly(a, delta))

    numbers = [
        add_partner(inputs[a], 16) if b is None else exchange(inputs[a], inputs[b], 16)
        for a, b in plan.inputs
    ]
    numbers = [
        exchange(*numbers[k : k + 2], 8) if k + 1 < len(numbers) else add_partner(numbers[k], 8)
        for k in range(0, len(numbers), 2)
    ]
    powers = {(k, 0): x for k, x in enumerate(numbers)}

    def power(key: tuple[int, int]) -> ir.Value:
        if key not in powers:
            powers[key] = mul(dx, power((key[0], key[1] - 1)))
        return powers[key]

    def of_rows(keys: list) -> ir.Value:
        """The number of each row of lanes. ``None`` stands for any."""
        for delta in (8, 16):
            merged = []
            for a, b in zip(keys[::2], keys[1::2], strict=True):
                if a is None or b is None or a == b:
                    merged.append(b if a is None else a)
                else:
                    a, b = (power(x) if isinstance(x, tuple) else x for x in (a, b))
                    merged.append(select(is_set[delta], b, a))
            keys = merged
        return power(keys[0]) if isinstance(keys[0], tuple) else keys[0]

    numbers = [of_rows(keys) for keys in plan.columns]
    for delta in (4, 2, 1):
        k = len(numbers) // 2
        merged = [exchange(numbers[i], numbers[k + i], delta) for i in range(k)]
        numbers = merged + [add_partner(x, delta) for x in numbers[2 * k :]]
    return numbers[0]


def _backward_3dgs_pallas_fused(
    packed_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    ft_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    tails_1d: Array,
    groups_1d: Array,
    *,
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    cdim: int,
    has_bg: bool,
    compute_absgrad: bool,
    has_alpha_grad: bool,
    aos_stride: int,
    gid_slot: int | None = None,
    split_state: tuple[Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = aux._BWD_SPLIT_STRIDE,
    zero_radii_1d: Array | None = None,
    zero_words: bool = False,
    mask_sh_grad: bool = False,
    as_rows: bool = False,
    brightest: Array | None = None,
) -> GaussianGradients:
    """Gradients of the images with respect to the rows of ``_mlir_row_3dgs``.

    Each warp works on its own, without barriers. It takes a task from a queue, one half of a tile
    with 8 x 16 pixels for one segment of its list, and goes through the segment from the back, in
    chunks of 32 Gaussians:

    1. Each lane loads one Gaussian if it reaches one of the four groups of 8 x 4 pixels.
    2. For each Gaussian that reaches any, each lane evaluates its pixel in these groups and undoes
       the blending. The state of a pixel is the transmittance and the color behind the Gaussian
       times the cotangents.
    3. The lanes add up the numbers of the Gaussian, see ``_plan_sums``. With one atomic
       instruction, each lane then adds one of them to the gradients.

    ``fid_1d`` and ``groups_1d`` are the pairs and their groups of pixels as the forward kernel
    returns them. ``tails_1d`` has the first step and the end of the last segment of each list.
    Behind it, the state is that of the final pixel. ``split_state`` has the colors of the images,
    and the number, the tiles with steps, and the state of the checkpoints that end the other
    segments.

    With ``mask_sh_grad``, the gradients of colors that are 0 are left out. With ``gid_slot``, this
    number of a row is the index of the Gaussian in the gradients. With ``as_rows``, the gradients
    are those of ``GaussianGradients.rows``.

    With ``brightest``, the gradients do not depend on the order in which the warps run. The lanes
    then add integers, see ``_integer_sums``. Without ``as_rows``, another kernel turns the sums
    into floats. No color of the Gaussians and the background may have a larger absolute value. If
    no color is negative, the one of the brightest pixel is enough.
    """
    use_split = split_state is not None and split_max_ckpts > 0
    is_deterministic = brightest is not None
    n_row = gradient_row(cdim, compute_absgrad)

    # The arrays that the lanes add their numbers to, with the numbers of a row that belong there
    if as_rows or is_deterministic:
        targets = {"rows": range(n_row)}
    else:
        targets = {
            "means2d": range(2),
            "conics": range(2, 5),
            "opacities": range(5, 6),
            "colors": range(6, 6 + cdim),
        }
        if compute_absgrad:
            targets["screen"] = range(6 + cdim, n_row)
    # The 32-bit words of each number and of the rows of each array
    words = 2 if is_deterministic else 1
    strides = {name: words * len(numbers) for name, numbers in targets.items()}
    if is_deterministic:
        strides["rows"] = integer_row(n_row)
    # Outputs that start with zeros, and how `mgpu_zero_buffers_warp32` finds those in use
    outputs = {name: m_count * stride for name, stride in strides.items()}
    row_mults = list(strides.values())
    if not as_rows:
        # Regularized opacities have a gradient without being visible.
        dense = "rows" if is_deterministic else "opacities"
        row_mults[list(targets).index(dense)] *= -1
    # The number of tasks taken so far, as an int32, whose zero is that of a float32
    outputs["queue"] = 1
    row_mults.append(0)
    _check_i32_offsets(*outputs.values())
    if zero_radii_1d is not None:
        # The memory of the gradients is not needed before those of the image are known.
        zeros = mgpu_zero_buffers_warp32(
            [*outputs.values()],
            row_mults,
            zero_radii_1d,
            m_count,
            vis_words=zero_words,
            after=v_rgb_1d,
        )
    else:
        zeros = mgpu_zero_buffers([*outputs.values()])

    arrays = {
        "off": off_1d,
        "fid": fid_1d,
        "ft": ft_1d,
        "last": ll_1d,
        "v_rgb": v_rgb_1d,
        "gaussians": packed_1d,
    }
    in_pairs = _pairs_have_groups(packed_1d.size // aos_stride)
    if not in_pairs:
        arrays["groups"] = groups_1d
    if has_bg:
        arrays["bg"] = bg_1d
    if has_alpha_grad:
        arrays["v_alpha"] = v_alpha_1d
    if brightest is not None:
        # One array for both would let XLA find the largest cotangent in a single thread.
        arrays["factor"] = factor_for(v_rgb_1d, v_alpha_1d, brightest, cdim)
        arrays["brightest"] = brightest.reshape(1)
    ck_count = ck_meta = None
    if use_split:
        assert split_state is not None
        arrays["out_rgb"], ck_count, ck_meta, arrays["ck_planes"] = split_state
    arrays["segments"], arrays["counts"] = mgpu_plan_backward(
        tails_1d,
        ck_count,
        ck_meta,
        total_tiles=n_imgs * tw * th,
        max_ckpts=split_max_ckpts if use_split else 0,
        stride=split_stride,
    )

    plan = _plan_sums(n_row - 6)
    scales = _scales(cdim, compute_absgrad, as_rows)
    extents_lane = min(set(range(32)) - set(plan.lane_of.values()))
    cull_slot = aux._aos_cull_slot_3dgs(cdim, aos_stride)
    # A Gaussian in the shared memory: mean (2), conic (3), opacity, colors, index, and the lanes
    # that add their number. The extents come last.
    index_at = 6 + cdim
    slot = 4 * ((index_at + 2 + int(is_deterministic) + 3) // 4)
    # One block per SM. The compiler gives each thread at most the registers of an SM divided by
    # the threads of a block, which takes few more instructions here.
    n_warps = 28 if cdim <= 3 else 24 if cdim == 4 else 20 if cdim <= 6 else 16
    names, n_ro, n_out = list(arrays), len(arrays), len(outputs)

    def kernel(*k_args):
        types = [_REF_RO] * n_ro + [_REF_RW] * (n_out + 1)

        @inline_mgpu(arg_types=tuple(types), return_type=())
        def _run(ctx, *ir_args):
            del ctx
            ref = dict(zip(names, ir_args[:n_ro], strict=True))
            out = dict(zip(outputs, ir_args[n_ro : n_ro + n_out], strict=True))
            _emit(ref, out, ir_args[-1])

        # The outputs share the memory of the arguments before them.
        _run(*k_args[:n_ro], *k_args[n_ro + n_out :])

    def _emit(ref: dict[str, ir.Value], out: dict[str, ir.Value], smem: ir.Value) -> None:
        index, i1 = ir.IndexType.get(), ir.IntegerType.get_signless(1)
        i32, i64, f32 = _int(0).type, ir.IntegerType.get_signless(64), _float(0.0).type
        add, sub, mul, neg, fma = arith.addf, arith.subf, arith.mulf, arith.negf, math_d.fma
        zero, one, none, false = _float(0.0), _float(1.0), _int(0), arith.constant(i1, 0)

        thread = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
        hoisted_lane = arith.andi(thread, _int(31))
        slots = _smem_addr_u32(
            _smem_base_u32(smem), arith.muli(arith.shrui(thread, _int(5)), _int(_CHUNK * slot))
        )

        def lane_here() -> ir.Value:
            """The lane, in a way that nothing that depends on it leaves a loop.

            Otherwise, the compiler keeps many such numbers in registers during the whole kernel.
            """
            return _ptx_copy_i32(hoisted_lane)

        def of_lane(numbers: dict[int, int] | dict[int, float], other: float) -> ir.Value:
            """A number for each lane."""
            constant = _int if isinstance(other, int) else _float
            result = constant(other)
            for lane, number in numbers.items():
                is_lane = _compare("eq", hoisted_lane, _int(lane))
                result = arith.select(is_lane, constant(number), result)
            return result

        def load(name: str, first: ir.Value, n: int = 1) -> list[ir.Value]:
            """``n`` numbers of an array from an index on."""
            return [
                memref_d.load(
                    ref[name], [arith.addi(first, arith.constant(index, j)) if j else first]
                )
                for j in range(n)
            ]

        # Where each lane adds its number for the first Gaussian, and the bytes between Gaussians
        my_place, my_strides = None, {}
        for name, numbers in targets.items():
            offsets = {plan.lane_of[k]: words * (k - numbers.start) for k in numbers}
            if is_deterministic:
                offsets[extents_lane] = words * n_row
            place = _pointer(out[name], of_lane(offsets, 0))
            if my_place is not None:
                lanes = _int(sum(1 << lane for lane in offsets))
                is_mine = _compare(
                    "ne", arith.andi(arith.shrui(lanes, hoisted_lane), _int(1)), none
                )
                place = llvm.select(is_mine, place, my_place)
            my_place = place
            my_strides |= dict.fromkeys(offsets, 4 * strides[name])
        my_stride = _int(4 * strides["rows"]) if len(targets) == 1 else of_lane(my_strides, 4)
        my_bit = arith.shli(_int(1), hoisted_lane)
        bit_of = {k: 1 << lane for k, lane in plan.lane_of.items()}
        my_factor = None if as_rows else of_lane({plan.lane_of[k]: 0.5 for k in (2, 4)}, 1.0)
        if is_deterministic:
            (factor,), (light,) = (
                load(name, arith.constant(index, 0)) for name in ("factor", "brightest")
            )
            light = arith.maxnumf(light, _float(1e-30))
            of_number = {plan.lane_of[k]: scale for k, scale in enumerate(scales)}
            my_scale = of_lane({lane: _packed(x) for lane, x in of_number.items()}, 1)
            my_constant = of_lane({lane: x[4] for lane, x in of_number.items() if x[4]}, 0)

        def segment_of(task: ir.Value, n_long: ir.Value) -> tuple[ir.Value, ...]:
            """Segment of a task, half of the tile, and groups of pixels."""
            others = arith.subi(task, arith.shli(n_long, _int(2)))
            is_long = _compare("slt", others, none)
            segment = arith.select(
                is_long,
                arith.shrui(task, _int(2)),
                arith.addi(n_long, arith.shrsi(others, _int(1))),
            )
            half = arith.select(is_long, arith.shrui(task, _int(1)), others)
            two = arith.shli(_int(3), arith.shli(arith.andi(task, _int(1)), _int(1)))
            return (
                segment,
                arith.andi(half, _int(1)),
                arith.select(is_long, two, _int((1 << _GROUPS) - 1)),
            )

        def process(task: ir.Value, n_long: ir.Value) -> None:
            """Go through a segment for the pixels of a task."""
            lane = lane_here()
            segment, half, groups = segment_of(task, n_long)
            offset = arith.shli(arith.extsi(i64, segment), arith.constant(i64, 2))
            tile, step_min, step_end, checkpoint = _ptx_ld_global_v4_i32(ref["segments"], offset)
            image = arith.divui(tile, _int(tw * th))
            tile_in_image = arith.subi(tile, arith.muli(image, _int(tw * th)))
            ty = arith.divui(tile_in_image, _int(tw))
            tx = arith.subi(tile_in_image, arith.muli(ty, _int(tw)))
            # Lane l has the pixels (l % 8, l // 8 + 4 j) of a half of the tile.
            x = arith.addi(arith.shli(half, _int(3)), arith.andi(lane, _int(7)))
            y = arith.shrui(lane, _int(3))
            px_i = arith.addi(arith.shli(tx, _int(4)), x)
            py_i = arith.addi(arith.shli(ty, _int(4)), y)
            list_start = memref_d.load(ref["off"], [arith.index_cast(index, tile)])
            if has_bg:
                bg = load("bg", arith.index_cast(index, arith.muli(image, _int(cdim))), cdim)

            def pixel(j: int) -> tuple[ir.Value, list[ir.Value], list[ir.Value]]:
                """Last step, cotangents, and state behind the segment of a pixel of the lane.

                The state is the transmittance ``T``, and the color behind times the cotangents,
                with ``dL / dT`` of the final alpha.
                """
                row = arith.addi(py_i, _int(4 * j))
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

                def read() -> list[ir.Value]:
                    (last,), (final_t,) = load("last", at), load("ft", at)
                    cot = load("v_rgb", at_rgb, cdim)
                    has_grad, behind = false, zero
                    for v in cot:
                        has_grad = arith.ori(has_grad, _compare("UNE", v, zero))
                    if has_alpha_grad:
                        (v_alpha,) = load("v_alpha", at)
                        has_grad = arith.ori(has_grad, _compare("UNE", v_alpha, zero))
                        if is_deterministic:
                            v_alpha = mul(v_alpha, factor)
                        behind = neg(v_alpha)
                    if is_deterministic:
                        cot = [mul(v, factor) for v in cot]
                    if has_bg:
                        for a, b in zip(bg, cot, strict=True):
                            behind = fma(a, b, behind)
                    last = arith.select(has_grad, last, _int(-1))

                    def from_checkpoint() -> list[ir.Value]:
                        in_tile = arith.addi(arith.shli(arith.addi(y, _int(4 * j)), _int(4)), x)
                        t, *front = _mlir_splitk_load_planes(
                            ref["ck_planes"], checkpoint, in_tile, 1 + cdim, [*range(1 + cdim)]
                        )
                        rest = neg(mul(v_alpha, final_t)) if has_alpha_grad else zero
                        for a, b, v in zip(load("out_rgb", at_rgb, cdim), front, cot, strict=True):
                            rest = fma(sub(a, b), v, rest)
                        return [t, mul(rest, _ptx_rcp_approx(t))]

                    state = [final_t, behind]
                    if use_split:
                        is_inner = arith.andi(
                            _compare("sge", checkpoint, none), _compare("sge", last, step_end)
                        )
                        state = _if(is_inner, from_checkpoint, state, [f32] * 2)
                    return [last, *cot, *state]

                is_inside = arith.andi(
                    _compare("slt", px_i, _int(width)), _compare("slt", row, _int(height))
                )
                last, *rest = _if(
                    is_inside,
                    read,
                    [_int(-1), *([zero] * (cdim + 2))],
                    [i32, *([f32] * (cdim + 2))],
                )
                return last, rest[:cdim], rest[cdim:]

            pixels = [pixel(j) for j in range(_GROUPS)]
            cots = [q[1] for q in pixels]
            lasts = [
                arith.select(_compare("ne", arith.andi(groups, _int(1 << k)), none), q[0], _int(-1))
                for k, q in enumerate(pixels)
            ]
            state = [v for q in pixels for v in q[2]]
            px = add(arith.sitofp(f32, px_i), _float(0.5))
            py = add(arith.sitofp(f32, py_i), _float(0.5))
            lasts_of_warp = [_ptx_redux_max_s32(last) for last in lasts]
            top = lasts_of_warp[0]
            for last in lasts_of_warp[1:]:
                top = arith.maxsi(top, last)
            step_max = arith.minsi(top, arith.subi(step_end, _int(1)))

            def load_pairs(top: ir.Value) -> list[ir.Value]:
                """Row of the Gaussian and groups of pixels of each pair of a chunk.

                Steps before the segment have those of its first one.
                """
                step = arith.addi(arith.subi(top, _int(_CHUNK - 1)), lane_here())
                at = arith.index_cast(index, arith.addi(list_start, arith.maxsi(step, step_min)))
                pair = memref_d.load(ref["fid"], [at])
                if in_pairs:
                    bits = arith.shrui(pair, _int(_INDEX_BITS))
                    pair = arith.andi(pair, _int((1 << _INDEX_BITS) - 1))
                else:
                    bits = arith.extui(i32, memref_d.load(ref["groups"], [at]))
                return [pair, arith.shrui(bits, half)]

            def chunk(
                top: ir.Value, ids: ir.Value, bits: ir.Value, *state: ir.Value
            ) -> list[ir.Value]:
                lane = lane_here()
                first = arith.subi(top, _int(_CHUNK - 1))
                step = arith.addi(first, lane)
                next_pairs = load_pairs(arith.subi(top, _int(_CHUNK)))

                def load_row() -> None:
                    at = arith.muli(arith.extsi(i64, ids), arith.constant(i64, aos_stride))
                    row = [
                        x
                        for j in range(0, aos_stride, 4)
                        for x in _ptx_ld_global_v4_f32(
                            ref["gaussians"], arith.addi(at, arith.constant(i64, j))
                        )
                    ]
                    mean, conic, opacity, colors = row[:2], row[2:5], row[5], row[6 : 6 + cdim]
                    if cull_slot is not None:
                        limit = row[cull_slot]
                    elif is_deterministic:
                        limit = mul(aux._mlir_cull_limit(*conic, opacity), _float(aux._NEG_LOG2E))
                    if cull_slot is None:
                        conic = _mlir_row_conic(conic)
                    adding = _int(sum(bit for k, bit in bit_of.items() if not 6 <= k < 6 + cdim))
                    for c, color in enumerate(colors):
                        bit = _int(bit_of[6 + c])
                        if mask_sh_grad:
                            bit = arith.select(_compare("OGT", color, zero), bit, none)
                        adding = arith.ori(adding, bit)
                    gid = arith.bitcast(f32, ids) if gid_slot is None else row[gid_slot]
                    values = [*mean, *conic, opacity, *colors, gid, arith.bitcast(f32, adding)]
                    if is_deterministic:
                        gaussian = [*mean, *conic, opacity, *colors]
                        extents = _mlir_extents(gaussian, limit, light, width, height)
                        values.append(arith.bitcast(f32, extents))
                    values += [zero] * (slot - len(values))
                    to = _smem_addr_u32(slots, arith.muli(lane, _int(slot)))
                    for j in range(0, slot, 4):
                        _ptx_st_shared_v4_f32(*values[j : j + 4], to, 4 * j)

                # In a half of a tile, every second bit belongs to its groups.
                is_step, is_any = _compare("sge", step, step_min), false
                hits = []
                for j, last in enumerate(lasts_of_warp):
                    is_hit = _compare("ne", arith.andi(bits, _int(1 << 2 * j)), none)
                    is_hit = arith.andi(is_hit, _compare("sle", step, last))
                    hits.append(arith.andi(is_hit, is_step))
                    is_any = arith.ori(is_any, hits[-1])
                _if(is_any, load_row)
                _ptx_bar_warp_sync()  # Every lane reads the rows of the others.
                masks = [_ptx_vote_ballot(hit) for hit in hits]
                bits = masks[0]
                for mask in masks[1:]:
                    bits = arith.ori(bits, mask)

                def next_gaussian(bits: ir.Value, *state: ir.Value) -> list[ir.Value]:
                    k = arith.subi(_int(31), _ptx_clz(bits))
                    at, bit = (
                        _smem_addr_u32(slots, arith.muli(k, _int(slot))),
                        arith.shli(_int(1), k),
                    )
                    is_reached = [_compare("ne", arith.andi(mask, bit), none) for mask in masks]
                    state = blend(arith.addi(first, k), at, is_reached, state)
                    return [arith.xori(bits, bit), *state]

                _, *state = _while(
                    [i32, *([f32] * len(state))],
                    [bits, *state],
                    lambda bits, *_: _compare("ne", bits, none),
                    next_gaussian,
                )
                return [arith.subi(top, _int(_CHUNK)), *next_pairs, *state]

            def blend(
                step: ir.Value,
                at: ir.Value,
                is_reached: Sequence[ir.Value],
                state: Sequence[ir.Value],
            ) -> list[ir.Value]:
                """Undo the blending of a Gaussian and add its gradients to those of the images."""
                row = [x for j in range(0, slot, 4) for x in _ptx_ld_shared_v4_f32(at, 4 * j)]
                (mx, my, c0, c1, c2, opacity), colors = row[:6], row[6 : 6 + cdim]
                gid, adding = (arith.bitcast(i32, x) for x in row[index_at : index_at + 2])
                dx, dy_first = sub(mx, px), sub(my, py)
                # The same operations as in the forward kernel, whose blending this undoes
                e_dx2, e_dx = mul(c0, mul(dx, dx)), mul(c1, dx)
                # As it was before `_mlir_row_conic`
                conic = [
                    mul(c0, _float(aux._NEG_2LN2)),
                    mul(c1, _float(aux._NEG_LN2)),
                    mul(c2, _float(aux._NEG_2LN2)),
                ]

                def shade(k: int, old: list[ir.Value]) -> list[ir.Value]:
                    """State of a pixel in front of the Gaussian, and the sums with this pixel.

                    Branchless per-lane shading: setting ``alpha = 0`` when not covered leaves
                    ``new_t``, ``behind``, and all gradient sums unchanged without ``BSSY``/``BSYNC``
                    reconvergence overhead on divergent Gaussian edges.
                    """
                    t, behind, *sums = old
                    dy = sub(dy_first, _float(4.0 * k)) if k else dy_first
                    e = fma(dy, fma(c2, dy, e_dx), e_dx2)
                    raw = mul(opacity, _ptx_ex2_approx(e))
                    is_covered = arith.andi(
                        arith.andi(_compare("sle", step, lasts[k]), _compare("OLE", e, zero)),
                        _compare("OGE", raw, _float(ALPHA_THRESHOLD)),
                    )
                    alpha = arith.select(is_covered, arith.minnumf(raw, _float(MAX_ALPHA)), zero)
                    new_t = mul(t, _ptx_rcp_approx(sub(one, alpha)))
                    weight = mul(alpha, new_t)
                    # The color of the Gaussian minus that behind, times the cotangents
                    change = neg(behind)
                    for a, b in zip(colors, cots[k], strict=True):
                        change = fma(a, b, change)
                    is_free = arith.andi(is_covered, _compare("OLE", raw, _float(MAX_ALPHA)))
                    # When is_free holds, alpha == raw so raw * new_t == weight.
                    v = arith.select(is_free, neg(mul(weight, change)), zero)
                    v_dy = mul(v, dy)
                    if k == 0:
                        new = [v, v_dy, mul(v_dy, dy)]
                        new += [mul(weight, cot) for cot in cots[0]]
                        if compute_absgrad:
                            v_dx = mul(v, dx)
                            new += [
                                _ptx_abs(fma(a, v_dx, mul(b, v_dy)))
                                for a, b in zip(conic[:2], conic[1:], strict=True)
                            ]
                    else:
                        new = [add(sums[0], v), add(sums[1], v_dy), fma(v_dy, dy, sums[2])]
                        new += [
                            fma(weight, cot, x)
                            for cot, x in zip(cots[k], sums[3 : 3 + cdim], strict=True)
                        ]
                        if compute_absgrad:
                            v_dx = mul(v, dx)
                            new += [
                                add(x, _ptx_abs(fma(a, v_dx, mul(b, v_dy))))
                                for x, a, b in zip(sums[-2:], conic[:2], conic[1:], strict=True)
                            ]
                    return [new_t, fma(alpha, change, behind), *new]

                # Of the lane: sums of v, v dy, v dy^2, gradients of the colors, and with
                # ``absgrad`` sums of the absolute gradients of the mean
                sums, new_state = [zero] * (n_row - 3), []
                for k in range(_GROUPS):
                    old = [*state[2 * k : 2 * k + 2], *sums]
                    t, behind, *sums = _if(
                        is_reached[k],
                        lambda k=k, old=old: shade(k, old),
                        old,
                        [f32] * len(old),
                    )
                    new_state += [t, behind]
                value = _add_up(plan, sums, dx, lane_here())
                if not as_rows:
                    value = as_gradient(value, conic, opacity)
                is_mine = _compare("ne", arith.andi(adding, my_bit), none)
                place = _place_of(my_place, gid, my_stride)
                if is_deterministic:
                    extents = arith.bitcast(i32, row[index_at + 2])
                    value = _mlir_scaled(value, _mlir_limit(extents, my_scale, my_constant))
                    _add_integer_if(is_mine, place, value)
                    is_free = _compare("eq", lane_here(), _int(extents_lane))
                    _store_v2_if(is_free, place, row[index_at + 2], factor)
                else:
                    _add_if(is_mine, place, value)
                return new_state

            _while(
                [i32, i32, i32, *([f32] * len(state))],
                [step_max, *load_pairs(step_max), *state],
                lambda top, *_: _compare("sge", top, step_min),
                chunk,
            )

        def as_gradient(value: ir.Value, conic: Sequence[ir.Value], opacity: ir.Value) -> ir.Value:
            """Gradient of the mean, the conic, the opacity or a color from a number of the row."""
            lane = lane_here()
            at_x, at_y, at_opacity = (_int(plan.lane_of[k]) for k in (0, 1, 5))
            is_x, is_y = _compare("eq", lane, at_x), _compare("eq", lane, at_y)
            partner = arith.select(is_x, at_y, arith.select(is_y, at_x, lane))
            other = arith.bitcast(f32, _ptx_shfl_idx_i32(arith.bitcast(i32, value), partner))
            own = arith.select(is_x, conic[0], arith.select(is_y, conic[2], my_factor))
            is_opacity = _compare("eq", lane, at_opacity)
            # No pixel sees a Gaussian with less than the threshold, even if the culling keeps it.
            least = arith.maxnumf(opacity, _float(ALPHA_THRESHOLD))
            own = arith.select(is_opacity, neg(_ptx_rcp_approx(least)), own)
            crossed = arith.select(arith.ori(is_x, is_y), conic[1], zero)
            return fma(own, value, mul(crossed, other))

        # Take tasks until none are left. The first lane asks for the whole warp.
        n_long, n_tasks = load("counts", arith.constant(index, 0), 2)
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
            scf.condition(_compare("slt", task, n_tasks), [task])
        with ir.InsertionPoint(after):
            process(after.arguments[0], n_long)
            scf.yield_([])

    results = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((n,), jnp.float32) for n in outputs.values()),
        grid=(_MAX_WARPS // n_warps,),
        input_output_aliases={n_ro + i: i for i in range(n_out)},
        scratch_types=(plgpu.SMEM((n_warps * _CHUNK * slot,), jnp.int32),),
        uninit_outputs=True,
        num_threads=n_warps // 4,
        pdl_wait=True,
        pdl_launch=True,
    )(*arrays.values(), *zeros)
    found = dict(zip(outputs, results, strict=True))
    if is_deterministic and not as_rows:
        ends = {"means2d": 2, "conics": 5, "opacities": 6, "colors": 6 + cdim, "screen": n_row}
        pairs = itertools.pairwise([0, *ends.values()])
        columns = {k: range(*pair) for k, pair in zip(ends, pairs, strict=True) if range(*pair)}
        floats = mgpu_integers_to_floats(found["rows"], scales, m_count, [*columns.values()])
        found = dict(zip(columns, floats, strict=True))
    return GaussianGradients(
        found.get("rows"),
        *(found.get(name) for name in ("means2d", "conics", "colors", "opacities", "screen")),
    )


def _place_of(first: ir.Value, gid: ir.Value, stride: ir.Value) -> ir.Value:
    """Address of a number of a row, whose place in the first one is ``first``."""
    i64 = ir.IntegerType.get_signless(64)
    return llvm.inline_asm(i64, [first, gid, stride], "mad.wide.s32 $0, $2, $3, $1;", "=l,l,r,r")


def _store_v2_if(condition: ir.Value, address: ir.Value, x: ir.Value, y: ir.Value) -> None:
    _run_if(condition, "st.global.v2.f32 [$0], {$1, $2};", address, x, y)


def _add_if(condition: ir.Value, address: ir.Value, x: ir.Value) -> None:
    _run_if(condition, "red.relaxed.gpu.global.add.f32 [$0], $1;", address, x)


def _run_if(condition: ir.Value, ptx: str, address: ir.Value, *numbers: ir.Value) -> None:
    """Run an instruction that writes to the global memory, without a branch."""
    void, kinds = ir.Type.parse("!llvm.void"), ",".join(["l", *["f" for _ in numbers], "b"])
    ptx = f"@${1 + len(numbers)} {ptx}"
    llvm.inline_asm(void, [address, *numbers, condition], ptx, kinds, has_side_effects=True)
