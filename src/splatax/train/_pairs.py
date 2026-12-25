# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Size of the buffer that a training step reserves for the (tile, Gaussian) pairs."""

from __future__ import annotations

import functools
import math
import warnings
from typing import NamedTuple

import jax
import numpy as np
from jax import Array

from .._src.cameras import Cameras
from .._src.constants import MAX_ISECTS
from .._src.kernel_utils import _check_isects
from ._config import TrainConfig


class PairBuffer(NamedTuple):
    """What the steps so far tell about the number of pairs.

    Attributes:
        record: Largest number of pairs and whether some were dropped, over the steps since the last
            :func:`check_pairs`, which spares the host from waiting for each step. The third number
            holds the bits of the last loss.
        size: Buffer that leaves room for the largest known number of pairs, 0 if the initial size
            does.
        demand: Buffer that an overflow asked for, 0 if there was none.
    """

    record: Array
    size: int = 0
    demand: int = 0


class PairLimits(NamedTuple):
    """Sizes of the buffer for one step.

    Attributes:
        reserved: ``RenderConfig.max_intersections`` of the step.
        default: Size that the renderer selects itself, for ``reserved=None``.
        bound: Number of pairs if every Gaussian covers every tile.
    """

    reserved: int | None
    default: int
    bound: int


@functools.lru_cache(maxsize=16)
def empty_record(device: jax.Device) -> Array:
    return jax.device_put(np.zeros((3,), dtype=np.int32), device)


def _round_up(n: int) -> int:
    """1 or 1.5 times a power of two, so that few different sizes are compiled."""
    if n <= 1024:
        return 1024
    power = 1 << (n - 1).bit_length()
    between = 3 * (power >> 2)
    return min(between if n <= between else power, MAX_ISECTS)


def pair_limits(buffer: PairBuffer, config: TrainConfig, cameras: Cameras, rows: int) -> PairLimits:
    """Sizes for a step that renders ``rows`` Gaussians.

    It reserves a small buffer at first, and a larger one when that fills up.
    """
    tile_size = config.tile_size
    projected = rows * cameras.num_cameras
    bound = projected * math.ceil(cameras.width / tile_size) * math.ceil(cameras.height / tile_size)
    default = min(bound, max(projected * (64 if tile_size <= 8 else 32), 8192))
    reserved = None
    if rows > 8192:
        first = max(projected * (8 if config.method == "2dgs" else 4), 1 << 20)
        reserved = min(_round_up(max(first, buffer.size)), default)
    if buffer.demand > 0:
        reserved = min(max(buffer.demand, reserved or default), bound)
    return PairLimits(reserved, default, bound)


def check_pairs(buffer: PairBuffer, limits: PairLimits) -> PairBuffer:
    """Read the record of the last steps, enlarge the buffer if necessary, and start a new record.

    Warns if steps dropped pairs.
    """
    record = np.asarray(buffer.record)
    required, dropped = _check_isects(int(record[0])), bool(record[1])
    size, demand = buffer.size, buffer.demand
    if dropped:
        demand = max(demand, min(_round_up(2 * required), max(limits.bound, required)))
        reserved = f"{limits.reserved or limits.default:,}"
        warnings.warn(
            f"The last training steps dropped (tile, Gaussian) pairs: they needed {required:,}, "
            f"and {reserved} were reserved. The next steps reserve {demand:,}.",
            RuntimeWarning,
            stacklevel=3,
        )
    if (
        limits.reserved is not None
        and limits.reserved < limits.default
        and required >= int(0.75 * limits.reserved)
    ):
        size = min(_round_up(max(2 * required, int(1.5 * limits.reserved))), limits.default)
    return PairBuffer(empty_record(next(iter(buffer.record.devices()))), size, demand)
