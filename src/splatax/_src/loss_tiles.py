# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Settings and tiles of the L1 + SSIM kernels, which both GPU backends share."""

from __future__ import annotations

import functools
from typing import NamedTuple

import jax
import numpy as np

_THREADS = 384
_ROWS = 4  # Rows of the image that a block of the loss kernel takes in at once
_OUTPUTS = 4  # Neighboring means along a row that a thread computes at once
# A column in shared memory holds the rows of the three channels. With these distances between the
# columns, in pairs and in vectors of four numbers, the threads of a warp use different banks.
_PAIRS, _VECTORS = 15, 13


class LossTerms(NamedTuple):
    """Weights of L1, ``1 - SSIM`` and L2, and the size of the window of SSIM."""

    l1: float
    ssim: float
    l2: float = 0.0
    window_size: int = 11


#: The loss of 3DGS
LOSS_3DGS = LossTerms(0.8, 0.2)
#: Sizes of the window that the kernels can use
WINDOW_SIZES = (3, 5, 7, 9, 11)


@functools.lru_cache(maxsize=None)
def _window(size: int) -> tuple[float, ...]:
    """Gaussian window of SSIM with a standard deviation of 1.5 pixels."""
    weights = np.exp(-((np.arange(size) - size // 2) ** 2) / (2 * 1.5**2))
    return tuple((weights / weights.sum()).tolist())


def _cdiv(a: int, b: int) -> int:
    return -(-a // b)


def _tile_size(height: int, width: int, radius: int, num_images: int = 1) -> tuple[int, int]:
    """Width and height of the tiles with which the loss kernel should end first.

    An SM has room for one block, so the tiles run in waves of as many as there are SMs. ``radius``
    is that of the window of SSIM.
    """
    columns = _cdiv(width, _THREADS // 3 // _OUTPUTS * _OUTPUTS - 2 * radius)
    num_columns = columns * num_images
    wave = int(getattr(jax.devices()[0], "core_count", 0) or 128)

    def num_steps(rows: int) -> int:
        return _cdiv(_cdiv(height, rows) + 4 * radius, _ROWS)

    rows = min(
        range(1, _cdiv(height, _ROWS) + 1),
        key=lambda r: _cdiv(num_columns * r, wave) * num_steps(r),
    )
    return _cdiv(width, columns), min(num_steps(rows) * _ROWS - 4 * radius, height)


def _shared_memory(tile_w: int, radius: int) -> tuple[int, int]:
    """Where the vectors begin, behind the pairs of x and y, and the size of both in bytes.

    There is a pair for each pixel that a step loads, and a vector of four numbers for each pixel
    that the gradient of a row of the tile depends on.
    """
    stats_groups, tile_groups = _cdiv(tile_w + 2 * radius, _OUTPUTS), _cdiv(tile_w, _OUTPUTS)
    vectors_at = max(tile_w + 4 * radius, _OUTPUTS * stats_groups + 2 * radius) * _PAIRS * 8
    vectors_at += -vectors_at % 16
    num_columns = max(_OUTPUTS * stats_groups, _OUTPUTS * tile_groups + 2 * radius)
    return vectors_at, vectors_at + num_columns * _VECTORS * 16
