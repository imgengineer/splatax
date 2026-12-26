# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Updates of ``shN`` that several steps leave to one pass over the memory."""

from __future__ import annotations

from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.backend import use_cute, use_pallas
from .._src.compilation import jit, zeros
from .._src.ops.adam import merged_sh_adam
from ._config import B1, B2, EPS, TrainConfig, current_sh_degree, learning_rates, random_seed


class PendingUpdates(NamedTuple):
    """Gradients of ``shN`` that the optimizer has not used yet.

    The gradient of a coefficient is the product of its basis function in the viewing direction and
    the gradient of the color, so it is enough to keep the latter and the position of the camera.

    Attributes:
        num_steps: Number of steps that they come from, which are the last ones.
        color_grads: Gradients of the colors in each step, ``(K, N, 3)`` as bfloat16.
        visible: Bits of the visible Gaussians in each step, ``(K, ceil(N / 32))`` as int32.
        offsets: Minus the camera position of each step, ``(K, 3)``.
    """

    num_steps: int = 0
    color_grads: Array | None = None
    visible: Array | None = None
    offsets: Array | None = None

    @property
    def num_slots(self) -> int:
        """Number of steps that the arrays have memory for."""
        return 0 if self.color_grads is None else self.color_grads.shape[0]


def empty_updates(config: TrainConfig, capacity: int, device: jax.Device) -> PendingUpdates:
    """Memory for the gradients of ``config.shN_update_every`` steps."""
    k = config.shN_update_every
    color_grads = (k, capacity, 3), jnp.bfloat16
    visible = (k, -(-capacity // 32)), jnp.int32
    offsets = (k, 3), jnp.float32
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
    steps = range(step - pending.num_steps, step)
    rates = np.zeros(pending.num_slots, dtype=np.float32)
    rates[: pending.num_steps] = [learning_rates(config, 0.0, s)[-1] for s in steps]
    degrees = np.zeros(pending.num_slots, dtype=np.int32)
    degrees[: pending.num_steps] = [current_sh_degree(config, s) for s in steps]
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
        degrees,
        rates,
        np.int32(pending.num_steps),
        random_seed(config, step - 1, 0x9E3779B9),
        np.float32(threshold) if threshold >= 0.0 else None,
    )
    for group, x in zip(groups, updated, strict=True):
        group["shN"] = x


def _update(
    backend: Literal["pallas", "cute", "jax"], old: tuple[Array, Array, Array], *args: Any
) -> tuple[Array, Array, Array]:
    update: Any = merged_sh_adam
    if backend == "pallas":
        from .._src.pallas._sh_adam import merged_sh_adam_pallas as update
    elif backend == "cute":
        from .._src.cute._sh_adam import merged_sh_adam_cute as update
    return update(*old, *args, b1=B1, b2=B2, eps=EPS)


_updated = jit(_update, static_argnames=("backend",))
_updated_in_place = jit(_update, static_argnames=("backend",), donate_argnums=1)
