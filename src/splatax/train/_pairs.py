# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Size of the buffer that a training step reserves for the (tile, Gaussian) pairs."""

from __future__ import annotations

import functools
import math
import warnings
from collections.abc import Sequence
from typing import NamedTuple

import jax
import numpy as np
from jax import Array

from .._src.kernel_utils import _check_isects, round_up_isects
from ._batch import Batch, num_cameras
from ._config import TrainConfig


class PairBuffer(NamedTuple):
    """What the steps so far tell about the number of pairs.

    Attributes:
        record: Largest number of pairs and whether some were dropped, over the steps since the last
            :func:`check_pairs`, which spares the host from waiting for each step.
        size: Buffer that leaves room for the largest known number of pairs, 0 if the initial size
            does.
        demand: Buffer that an overflow asked for, 0 if there was none.
        required: Largest number of pairs before the last :func:`check_pairs`.
    """

    record: Array
    size: int = 0
    demand: int = 0
    required: int = 0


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
    return jax.device_put(np.zeros((2,), dtype=np.int32), device)


def pair_limits(
    buffer: PairBuffer, config: TrainConfig, batches: Sequence[Batch], rows: int
) -> PairLimits:
    """Sizes for a step that renders ``rows`` Gaussians for the cameras of ``batches``.

    It reserves a small buffer at first, and a larger one when that fills up.
    """
    tile_size, cameras = config.tile_size, batches[0].cameras
    projected = rows * num_cameras(batches)
    bound = projected * math.ceil(cameras.width / tile_size) * math.ceil(cameras.height / tile_size)
    default = min(bound, max(projected * (64 if tile_size <= 8 else 32), 8192))
    reserved = None
    if rows > 8192:
        first = max(projected * (8 if config.method == "2dgs" else 4), 1 << 20)
        reserved = min(round_up_isects(max(first, buffer.size)), default)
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
        demand = max(demand, min(round_up_isects(2 * required), max(limits.bound, required)))
        reserved = f"{limits.reserved or limits.default:,}"
        warnings.warn(
            f"The last training steps dropped (tile, Gaussian) pairs: they needed {required:,}, "
            f"and {reserved} were reserved. The next steps reserve {demand:,}.",
            RuntimeWarning,
            stacklevel=3,
        )
    if limits.reserved is not None:
        enlarged = _with_room(limits, required)
        size = enlarged if enlarged > limits.reserved else size
    return PairBuffer(empty_record(next(iter(buffer.record.devices()))), size, demand, required)


def expected_size(buffer: PairBuffer, limits: PairLimits) -> int | None:
    """``RenderConfig.max_intersections`` when there are 25 % more pairs than now."""
    return None if limits.reserved is None else _with_room(limits, int(1.25 * buffer.required))


def _with_room(limits: PairLimits, required: int) -> int:
    """The reserved size, or the first larger one of which ``required`` pairs fill less than 75 %."""
    size = limits.reserved or 0
    while size < limits.default and required >= 0.75 * size:
        size = min(round_up_isects(size + 1), limits.default)
    return size
