# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""The window of SSIM and the tiles of the L1 + SSIM kernels, which both GPU backends share."""

from __future__ import annotations

import jax

_GAUSS = (
    0.001028380123898387,
    0.0075987582094967365,
    0.036000773310661316,
    0.10936068743467331,
    0.21300552785396576,
    0.26601171493530273,
    0.21300552785396576,
    0.10936068743467331,
    0.036000773310661316,
    0.0075987582094967365,
    0.001028380123898387,
)
_RADIUS = 5
_TAPS = 2 * _RADIUS + 1  # 11
_THREADS = 384
_ROWS = 4  # Rows of the image that a block of the loss kernel takes in at once
_OUTPUTS = 4  # Neighboring means along a row that a thread computes at once
# A column in shared memory holds the rows of the three channels. With these distances between the
# columns, in pairs and in vectors of four numbers, the threads of a warp use different banks.
_PAIRS, _VECTORS = 15, 13


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _tile_size(height: int, width: int) -> tuple[int, int]:
    """Width and height of the tiles with which the loss kernel should end first.

    An SM has room for one block, so the tiles run in waves of as many as there are SMs.
    """
    columns = _cdiv(width, _THREADS // 3 // _OUTPUTS * _OUTPUTS - 2 * _RADIUS)
    wave = int(getattr(jax.devices()[0], "core_count", 0) or 128)

    def num_steps(rows: int) -> int:
        return _cdiv(_cdiv(height, rows) + 4 * _RADIUS, _ROWS)

    rows = min(
        range(1, _cdiv(height, _ROWS) + 1), key=lambda r: _cdiv(columns * r, wave) * num_steps(r)
    )
    return _cdiv(width, columns), min(num_steps(rows) * _ROWS - 4 * _RADIUS, height)


def _shared_memory(tile_w: int) -> tuple[int, int]:
    """Where the vectors begin, behind the pairs of x and y, and the size of both in bytes.

    There is a pair for each pixel that a step loads, and a vector of four numbers for each pixel
    that the gradient of a row of the tile depends on.
    """
    stats_groups, tile_groups = _cdiv(tile_w + 2 * _RADIUS, _OUTPUTS), _cdiv(tile_w, _OUTPUTS)
    vectors_at = max(tile_w + 4 * _RADIUS, _OUTPUTS * stats_groups + _TAPS - 1) * _PAIRS * 8
    vectors_at += -vectors_at % 16
    num_columns = max(_OUTPUTS * stats_groups, _OUTPUTS * tile_groups + _TAPS - 1)
    return vectors_at, vectors_at + num_columns * _VECTORS * 16
