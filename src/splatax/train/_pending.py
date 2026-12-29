# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Updates of ``shN`` that several steps leave to one pass over the memory."""

from __future__ import annotations

import functools
import math
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.backend import use_cute, use_pallas
from .._src.compilation import jit, zeros
from .._src.ops.adam import merged_sh_adam
from ._config import B1, B2, EPS, TrainConfig, current_sh_degree, learning_rates, random_seed

#: The kernels keep the factors of the gradients of all images in shared memory.
_MAX_IMAGES = 32


class PendingUpdates(NamedTuple):
    """Gradients of ``shN`` that the optimizer has not used yet.

    The gradient of a coefficient is the product of its basis function in the viewing direction and
    the gradient of the color, so it is enough to keep the latter and the position of the camera.
    The arrays have room for ``K`` steps with ``C`` cameras.

    Attributes:
        num_steps: Number of steps that they come from, which are the last ones.
        color_grads: Gradients of the colors, ``(K, C, N, 3)`` as bfloat16.
        visible: Bits of the Gaussians that each camera sees, ``(K, C, ceil(N / 32))`` as int32.
        offsets: Minus the camera positions, ``(K, C, 3)``.
    """

    num_steps: int = 0
    color_grads: Array | None = None
    visible: Array | None = None
    offsets: Array | None = None

    @property
    def slots(self) -> tuple[int, int]:
        """Number of steps, and of cameras in each, that the arrays have room for."""
        return (0, 0) if self.offsets is None else self.offsets.shape[:2]


def num_merged_steps(config: TrainConfig, num_cameras: int) -> int:
    """Number of steps with ``num_cameras`` cameras that share one update of ``shN``."""
    return max(config.shN_update_every // num_cameras, 1)


def empty_updates(
    config: TrainConfig, capacity: int, num_cameras: int, device: jax.Device
) -> PendingUpdates:
    """Memory for the gradients of the steps that share an update."""
    slots = num_merged_steps(config, num_cameras), num_cameras
    color_grads = (*slots, capacity, 3), jnp.bfloat16
    visible = (*slots, -(-capacity // 32)), jnp.int32
    offsets = (*slots, 3), jnp.float32
    return PendingUpdates(0, *zeros(device, color_grads, visible, offsets))


def apply_updates(
    pending: PendingUpdates,
    config: TrainConfig,
    step: int,
    params: dict[str, Array],
    exp_avgs: dict[str, Array],
    exp_avg_sqs: dict[str, Array],
    threshold: float,
    *,
    donate: bool,
) -> None:
    """Replace ``shN`` and its moments by those after the updates that wait after ``step`` steps.

    ``threshold`` is ``TrainState.shn_threshold``. With ``donate``, the new arrays take over the
    memory of the old ones.
    """
    if pending.num_steps == 0:
        return
    num_steps, num_slots, sharding = pending.num_steps, pending.slots[0], params["means"].sharding
    numbers = _numbers(config, step - num_steps, num_steps, num_slots, sharding)
    # The next update then finds its numbers on the device, see `step_numbers`.
    _numbers(config, step, num_slots, num_slots, sharding)
    backend: Literal["pallas", "cute", "jax"] = "jax"
    if use_pallas(jnp.float32):
        backend = "pallas"
    elif use_cute(jnp.float32):
        backend = "cute"
    groups = (params, exp_avgs, exp_avg_sqs)
    updated = (_updated_in_place if donate else _updated)(
        backend,
        tuple(group["shN"] for group in groups),
        params["means"],
        pending.color_grads,
        pending.visible,
        pending.offsets,
        *numbers,
        np.float32(threshold) if threshold >= 0.0 else None,
    )
    for group, x in zip(groups, updated, strict=True):
        group["shN"] = x


@functools.lru_cache(maxsize=16)
def _numbers(
    config: TrainConfig, start: int, num_steps: int, num_slots: int, sharding: jax.sharding.Sharding
) -> tuple[Array, Array, Array, Array]:
    """Degrees and learning rates of the steps from ``start`` on, their number, and a seed."""
    steps = [max(s, 0) for s in range(start, start + num_steps)]
    degrees, rates = np.zeros(num_slots, dtype=np.int32), np.zeros(num_slots, dtype=np.float32)
    degrees[:num_steps] = [current_sh_degree(config, s) for s in steps]
    rates[:num_steps] = [learning_rates(config, 0.0, s)[-1] for s in steps]
    seed = random_seed(config, steps[-1], 0x9E3779B9)
    return jax.device_put((degrees, rates, np.int32(num_steps), seed), sharding)


def _update(
    backend: Literal["pallas", "cute", "jax"],
    old: tuple[Array, Array, Array],
    means: Array,
    color_grads: Array,
    *args: Any,
) -> tuple[Array, Array, Array]:
    update: Any = merged_sh_adam
    if math.prod(color_grads.shape[:2]) > _MAX_IMAGES:
        backend = "jax"
    if backend == "pallas":
        from .._src.pallas._sh_adam import merged_sh_adam_pallas as update
    elif backend == "cute":
        from .._src.cute._sh_adam import merged_sh_adam_cute as update
    return update(*old, means, color_grads, *args, b1=B1, b2=B2, eps=EPS)


_updated = jit(_update, static_argnames=("backend",))
_updated_in_place = jit(_update, static_argnames=("backend",), donate_argnums=1)
