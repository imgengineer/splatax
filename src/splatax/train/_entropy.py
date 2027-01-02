# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Scheduled opacity entropy penalty for short trainings."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..densify import FastStrategy
from ._config import B1, B2, EPS, TrainConfig

if TYPE_CHECKING:
    from ._step import StepState


def entropy_rates(config: TrainConfig, step: int, rate: float) -> np.ndarray:
    """Multiplier of the entropy gradient divided by sqrt(v), and limit of the logit change."""
    strategy = config.strategy
    assert isinstance(strategy, FastStrategy)
    period = strategy.prune_every
    if not strategy.prune_fraction:
        return np.zeros(2, dtype=np.float32)
    last = step - step % period
    elapsed = step - last
    if not (
        last > 0
        and strategy.refines_at(last)
        and step < strategy.refine_stop_iter
        and 0 < elapsed <= period // 2
        and elapsed % 2 == 1
    ):
        return np.zeros(2, dtype=np.float32)
    # The penalty uses the bias-corrected second moment but has no first moment of its own.
    if config.adam_bias_correction:
        rate *= 1 - B1 ** (step + 1)
        raw_rate = rate / math.sqrt(1 - B2 ** (step + 1))
    else:
        raw_rate = rate
    return np.array([config.opacity_entropy * rate, 10 * raw_rate], dtype=np.float32)


def penalize_entropy(
    state: StepState,
    rates: Array,
    num_gaussians: Array,
    radii: Array | None,
    words: Array | None = None,
) -> StepState:
    """Reduce the mean Bernoulli entropy of the visible opacities after Adam.

    Each view has equal weight. Keeping the penalty out of Adam's moments preserves the
    pruning score, which estimates the effect of a Gaussian on the image loss.
    """

    def adjust(logits: Array) -> Array:
        if words is None:
            assert radii is not None
            active = jnp.arange(logits.size) < num_gaussians
            visible = jnp.all(radii > 0, axis=-1) & active
            counts = visible.sum(axis=1, keepdims=True)
        else:
            visible, counts = _visibility(words, logits.size, num_gaussians)
        weight = jnp.mean(visible.astype(jnp.float32) / jnp.maximum(counts, 1), axis=0)
        # -dH(sigmoid(x))/dx = x * sigmoid(x) * (1 - sigmoid(x)).
        p = jax.nn.sigmoid(logits)
        root = jnp.sqrt(state.exp_avg_sqs["opacities"].astype(jnp.float32))
        change = rates[0] * weight * logits * p * (1 - p) / (root + EPS)
        updated = logits + jnp.clip(change, -rates[1], rates[1])
        return jnp.where((weight > 0) & (p > 0) & (p < 1), updated, logits)

    logits = state.params["opacities"]
    new = jax.lax.cond(rates[0] > 0, adjust, lambda x: x, logits)
    return state._replace(params=state.params | {"opacities": new})


def _visibility(words: Array, capacity: int, n: Array) -> tuple[Array, Array]:
    """Per-camera visibility and counts, with padding masked out before counting the bits."""
    # Fused projection packs 32 consecutive Gaussians into one word per camera.
    packed = words.reshape(-1, (capacity + 31) // 32)
    live = jnp.clip(n - 32 * jnp.arange(packed.shape[1]), 0, 32).astype(jnp.uint32)
    mask = (jnp.uint32(1) << live) - jnp.uint32(1)
    packed = packed.astype(jnp.uint32) & mask
    counts = jax.lax.population_count(packed).sum(axis=1, keepdims=True, dtype=jnp.int32)
    indices = jnp.arange(capacity, dtype=jnp.int32)
    visible = (packed[:, indices // 32] >> (indices % 32).astype(jnp.uint32)) & 1
    return visible, counts
