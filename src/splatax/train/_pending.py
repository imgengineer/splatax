# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Updates of ``shN`` that several steps leave to one pass over the memory."""

from __future__ import annotations

import math
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.backend import use_cute, use_pallas
from .._src.compilation import jit, zeros
from .._src.ops.adam import merged_sh_adam
from ._config import B1, B2, EPS, TrainConfig

#: The kernels keep the factors of the gradients of all images in shared memory.
_MAX_IMAGES = 32


class UpdateNumbers(NamedTuple):
    """What a step tells the later update of ``shN``. All of it is on the device already.

    Attributes:
        slot: Position of the step in the arrays of ``PendingUpdates``.
        learning_rates: Learning rates of the parameters. That of ``shN`` is the last one.
        sh_degree: Degree of the spherical harmonics.
        rounding_seed: Seed of the stochastic rounding, or ``None`` for float32 parameters.
    """

    slot: Array
    learning_rates: Array
    sh_degree: Array
    rounding_seed: Array | None


class PendingUpdates(NamedTuple):
    """Gradients of ``shN`` that the optimizer has not used yet.

    The gradient of a coefficient is the product of its basis function in the viewing direction and
    the gradient of the color, so it is enough to keep the latter and the position of the camera.
    The arrays have room for ``K`` steps with ``C`` cameras.

    Attributes:
        numbers: Learning rates, degree of the spherical harmonics, and seed of each step that they
            come from. These are the last steps.
        color_grads: Gradients of the colors, ``(K, C, N, 3)`` as bfloat16.
        visible: Bits of the Gaussians that each camera sees, ``(K, C, ceil(N / 32))`` as int32.
        offsets: Minus the camera positions, ``(K, C, 3)``.
    """

    numbers: tuple[UpdateNumbers, ...] = ()
    color_grads: Array | None = None
    visible: Array | None = None
    offsets: Array | None = None

    @property
    def num_steps(self) -> int:
        """Number of steps that the gradients come from."""
        return len(self.numbers)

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
    return PendingUpdates((), *zeros(device, color_grads, visible, offsets))


def apply_updates(
    pending: PendingUpdates,
    params: dict[str, Array],
    exp_avgs: dict[str, Array],
    exp_avg_sqs: dict[str, Array],
    threshold: float,
    *,
    donate: bool,
) -> None:
    """Replace ``shN`` and its moments by those after the updates that wait.

    ``threshold`` is ``TrainState.shn_threshold``. With ``donate``, the new arrays take over the
    memory of the old ones.
    """
    if pending.num_steps == 0:
        return
    numbers, num_unused = pending.numbers, pending.slots[0] - pending.num_steps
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
        (*numbers, *numbers[-1:] * num_unused),
        np.float32(threshold) if threshold >= 0.0 else None,
    )
    for group, x in zip(groups, updated, strict=True):
        group["shN"] = x


def _update(
    backend: Literal["pallas", "cute", "jax"],
    old: tuple[Array, Array, Array],
    means: Array,
    color_grads: Array,
    visible: Array,
    offsets: Array,
    numbers: tuple[UpdateNumbers, ...],
    threshold: Array | None,
) -> tuple[Array, Array, Array]:
    """``numbers`` repeats the last one for unused slots."""
    update: Any = merged_sh_adam
    if math.prod(color_grads.shape[:2]) > _MAX_IMAGES:
        backend = "jax"
    if backend == "pallas":
        from .._src.pallas._sh_adam import merged_sh_adam_pallas as update
    elif backend == "cute":
        from .._src.cute._sh_adam import merged_sh_adam_cute as update
    last = numbers[-1]
    return update(
        *old,
        means,
        color_grads,
        visible,
        offsets,
        degrees=jnp.stack([x.sh_degree for x in numbers]),
        rates=jnp.stack([x.learning_rates[-1] for x in numbers]),
        count=last.slot + 1,
        rounding_seed=jnp.int32(0) if last.rounding_seed is None else last.rounding_seed,
        threshold=threshold,
        b1=B1,
        b2=B2,
        eps=EPS,
    )


_updated = jit(_update, static_argnames=("backend",))
_updated_in_place = jit(_update, static_argnames=("backend",), donate_argnums=1)
