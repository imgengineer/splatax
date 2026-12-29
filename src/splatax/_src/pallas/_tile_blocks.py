# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Which pixels of a tile of 16 x 16 pixels a Gaussian reaches.

The forward rasterizers find the blocks of 4 x 4 pixels, 16 bits from left to right first. The
backward rasterizers get the groups of 8 x 4 pixels, 8 bits, together with the pairs of tiles and
Gaussians.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, math as math_d

from ._mlir_flow import _float, _int
from ._ptx import _ptx_sqrt_approx

#: Distance in pixels that keeps the tests below, and those for rectangles, on the safe side in
#: ``float32``.
_CULL_EXTENT_ABS: float = 1.0e-3


#: Lower bits of a pair with the index of its Gaussian, if the others say which pixels it reaches.
_INDEX_BITS: int = 24


def _pairs_have_groups(n_rows: int) -> bool:
    """Whether the forward kernel for tiles of 16 pixels leaves its groups of pixels in the pairs.

    The 8 upper bits of a pair say which of the 8 groups of 8 x 4 pixels of the tile the Gaussian
    reaches. With more rows of Gaussians, their indices need these bits, and the groups an array.
    """
    return n_rows <= 1 << _INDEX_BITS


def _mlir_groups_of_blocks(blocks: ir.Value) -> ir.Value:
    """Which groups of 8 x 4 pixels have a block: 8 bits, from left to right first."""
    bits = blocks
    # Join the blocks that are next to each other, and then their bits.
    for shift, mask in ((1, 0x5555), (1, 0x3333), (2, 0x0F0F), (4, 0x00FF)):
        bits = arith.andi(arith.ori(bits, arith.shrui(bits, _int(shift))), _int(mask))
    return bits


def _mlir_blocks_of_ellipse(
    center: Sequence[ir.Value], s: ir.Value, k: ir.Value, size: ir.Value, farthest: ir.Value
) -> ir.Value:
    """Which blocks of 4 x 4 pixels of a tile reach ``|dx + s dy| <= sqrt(size - k dy^2)``.

    ``dx`` and ``dy`` are the center of the ellipse, relative to the corner of the tile, minus the
    pixel. ``farthest`` is ``dy`` at the end with the largest ``x``, and its negative that at the
    other end. For each row of blocks, this function finds the range of ``x`` of the ellipse between
    the centers of the first and the last pixels. The result has 16 bits, from left to right first.
    """
    add, sub, mul, fma = arith.addf, arith.subf, arith.mulf, math_d.fma
    mx, my = center
    blocks = _int(0)
    for row in range(4):
        low = sub(my, _float(4 * row + 3.5 + _CULL_EXTENT_ABS))
        high = sub(my, _float(4 * row + 0.5 - _CULL_EXTENT_ABS))

        def end_of_range(dy: ir.Value, combine: Callable[..., ir.Value]) -> ir.Value:
            """Least or largest ``x`` in this row, NaN if the ellipse does not reach it."""
            dy = arith.minnumf(arith.maxnumf(dy, low), high)
            width = _ptx_sqrt_approx(fma(mul(arith.negf(k), dy), dy, size))
            return combine(fma(s, dy, mx), width)

        left = end_of_range(arith.negf(farthest), sub)
        right = end_of_range(farthest, add)
        # Columns of blocks, none if they are NaN
        quarter, edge = _float(0.25), _CULL_EXTENT_ABS
        first = arith.minnumf(fma(left, quarter, _float(-(3.5 + edge) / 4)), _float(8.0))
        last = arith.maxnumf(fma(right, quarter, _float(-(0.5 - edge) / 4)), _float(-8.0))
        i32 = blocks.type
        first = arith.maxsi(arith.fptosi(i32, math_d.ceil(first)), _int(0))
        last = arith.minsi(arith.fptosi(i32, math_d.floor(last)), _int(3))
        columns = arith.andi(
            arith.shli(_int(15), first), arith.shrui(_int(15), arith.subi(_int(3), last))
        )
        blocks = arith.ori(blocks, arith.shli(columns, _int(4 * row)))
    return blocks


def _mlir_blocks_of_box(center: Sequence[ir.Value], radius: ir.Value) -> ir.Value:
    """Which blocks of 4 x 4 pixels of a tile reach the square around a disk.

    ``center`` is relative to the corner of the tile.
    """
    radius = arith.addf(radius, _float(_CULL_EXTENT_ABS))
    ranges = []
    for x in center:
        # First and last of the four columns or rows, between the centers of their pixels
        first = math_d.fma(arith.subf(x, radius), _float(0.25), _float(-3.5 / 4))
        last = math_d.fma(arith.addf(x, radius), _float(0.25), _float(-0.5 / 4))
        first = arith.minnumf(arith.maxnumf(first, _float(0.0)), _float(4.0))
        last = arith.minnumf(arith.maxnumf(last, _float(-1.0)), _float(3.0))
        i32 = _int(0).type
        first = arith.fptosi(i32, math_d.ceil(first))
        ranges.append((first, arith.subi(_int(3), arith.fptosi(i32, math_d.floor(last)))))
    (left, right), (top, bottom) = ranges
    columns = arith.andi(arith.shli(_int(15), left), arith.shrui(_int(15), right))
    rows = arith.andi(
        arith.shli(_int(0xFFFF), arith.shli(top, _int(2))),
        arith.shrui(_int(0xFFFF), arith.shli(bottom, _int(2))),
    )
    return arith.andi(rows, arith.muli(columns, _int(0x1111)))
