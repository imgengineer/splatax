# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""One step of the training."""

from __future__ import annotations

from collections.abc import Sequence
from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from .._src.compilation import step_sent
from ..densify import DefaultStats
from ..densify._ops_common import KeySequence
from ._ahead import compile_ahead, planned_capacity
from ._batch import Batch, prepared
from ._config import TrainConfig, means_learning_rate
from ._inputs import step_arguments, step_numbers, step_spec, update_numbers
from ._pairs import check_pairs, pair_limits
from ._pending import PendingUpdates, apply_updates, empty_updates, num_merged_steps
from ._refine import Arrays, refine, refines_at, shrink, sort, sorts_at, start_refinement
from ._state import (
    TrainState,
    array_device,
    empty_stats,
    final_capacity,
    from_dict,
    up_to_date,
    uses_stats,
)
from ._step import StepSpec, compiled_step


class Metrics(NamedTuple):
    """What :func:`train_step` returns besides the new state.

    Attributes:
        loss: Loss of the images before the update. A scalar that the device may still be computing:
            ``float(metrics.loss)`` waits for it.
        num_gaussians: Number of Gaussians after the step.
    """

    loss: Array
    num_gaussians: int


def train_step(state: TrainState, batch: Batch | Sequence[Batch]) -> tuple[TrainState, Metrics]:
    """Update the Gaussians with one step of Adam, and densify or prune them if that is due.

    The new state takes over the memory of the old one, whose arrays can not be used afterwards::

        state, metrics = train_step(state, batch)

    This function compiles its work itself. Call it outside ``jax.jit``, because the number of
    Gaussians changes. The first step and images of another size take a compilation. A larger
    capacity (see ``TrainConfig.use_bucketing``) and the start of a loss term do as well, but on a
    GPU, other threads compile for them in advance.

    Args:
        state: State of :func:`create_state` or of the last step.
        batch: Training images. A step also takes several batches with images of the same size, which
            it trains with together.

    Returns:
        The new state and the metrics of the step.
    """
    config, step, n = state.config, int(state.step), int(state.num_gaussians)
    images = prepared(batch, config, step)
    if step % 100 == 0:
        compile_ahead(state, batch)
    capacity, device = state.params.means.shape[0], array_device(state.params.means)
    limits = pair_limits(state.pairs, config, images, capacity)
    spec = step_spec(state, images, limits.reserved)
    num_merged = num_merged_steps(config, spec.num_cameras)
    has_slots = state.pending.slots == (num_merged, spec.num_cameras)
    # All slots are in use if the caller has changed the number of the step.
    is_full = state.pending.num_steps >= num_merged
    if not (spec.defers_shN and has_slots) or is_full or _updates_threshold(state, spec, step):
        state = up_to_date(state, donate=True)
    threshold = _shn_threshold(state, spec, step, n)
    pending = state.pending
    if spec.defers_shN and not has_slots:
        pending = empty_updates(config, capacity, spec.num_cameras, device)
    state = state.replace(pending=pending, shn_threshold=threshold)
    run, numbers = compiled_step(spec), step_numbers(config, state.scene_scale, step, device)
    loss, new, key, record, aux = run(*step_arguments(state, images, spec, numbers))
    step_sent(loss)

    stats = DefaultStats(new.grad2d, new.count, new.radii, state.stats.num_initial)
    arrays = Arrays(new.params, new.exp_avgs, new.exp_avg_sqs, dict(state.extras))
    if new.pending is not None:
        waits = update_numbers(config, step, pending.num_steps, numbers, device)
        pending = PendingUpdates((*pending.numbers, waits), *new.pending)
    del new
    refines, ends_stats = refines_at(config, step), _ends_stats_at(config, step)
    keys = KeySequence(state.key if key is None else key)
    plan = start_refinement(config, step, arrays, stats, n, keys, scene_scale=state.scene_scale)
    moves_rows = (
        refines or ends_stats or sorts_at(config, step, arrays, n, state.sorted_at, refined=False)
    )
    if moves_rows or (step + 1) % num_merged == 0 or step + 1 == config.max_steps:
        apply_updates(pending, *arrays[:3], threshold, donate=True)
        # A refinement needs memory for new arrays, so it should not find the old ones.
        pending = PendingUpdates() if moves_rows else pending._replace(numbers=())
    num_before = n
    stats, n, sorted_at = refine(
        config,
        step,
        arrays,
        stats,
        n,
        keys,
        plan,
        scene_scale=state.scene_scale,
        means_lr=means_learning_rate(config, state.scene_scale, step),
        planned_capacity=int(state.planned_capacity),
        sorted_at=state.sorted_at,
    )
    if sorts_at(config, step, arrays, n, sorted_at, refined=refines):
        stats, sorted_at = sort(arrays, stats, n), step
    pairs = state.pairs._replace(record=record)
    if refines or _checks_pairs_at(config, step):
        pairs = check_pairs(pairs, limits)
    if ends_stats:
        stats = empty_stats(config, step + 1, 1, device, stats.num_initial)
        if (size := final_capacity(config, n, arrays.capacity)) < arrays.capacity:
            shrink(arrays, size)
    state = state.replace(
        step=step + 1,
        num_gaussians=n,
        params=from_dict(arrays.params),
        exp_avg=from_dict(arrays.exp_avgs),
        exp_avg_sq=from_dict(arrays.exp_avg_sqs),
        pending=pending,
        stats=stats,
        key=keys.key,
        aux=aux,
        extras=arrays.extras,
        shn_threshold=threshold,
        sorted_at=sorted_at,
        pairs=pairs,
    )
    if refines:
        state = state.replace(planned_capacity=planned_capacity(state, n - num_before))
    if arrays.capacity != capacity or refines_at(config, step - 1):
        # If the shapes are the same, the device should get the step after a refinement first.
        compile_ahead(state, batch)
    return state, Metrics(loss, n)


def _shn_threshold(state: TrainState, spec: StepSpec, step: int, n: int) -> float:
    """Second moment up to which this step leaves out rows of ``shN``, or -1."""
    if not spec.shn_gate:
        # This step trains all rows, so an evaluation must not leave out any.
        return -1.0
    if not _updates_threshold(state, spec, step):
        return float(state.shn_threshold)
    assert state.exp_avg_sq.shN is not None
    moments = state.exp_avg_sq.shN[:n].reshape(-1)
    return float(jnp.quantile(moments, 1.0 - state.config.shn_active_ratio))


def _updates_threshold(state: TrainState, spec: StepSpec, step: int) -> bool:
    """Whether :func:`_shn_threshold` computes a new one, for which it needs all updates."""
    config = state.config
    since_start = step - config.shn_active_start_iter
    is_due = state.shn_threshold < 0.0 or since_start % max(config.shn_active_update_every, 1) == 0
    return spec.shn_gate and since_start >= 0 and is_due


def _ends_stats_at(config: TrainConfig, step: int) -> bool:
    """Whether step ``step`` is the last one that collects statistics."""
    return uses_stats(config, step) and not uses_stats(config, step + 1)


def _checks_pairs_at(config: TrainConfig, step: int) -> bool:
    """Whether the host waits for step ``step`` to read the number of pairs."""
    return (
        step < 20
        or (step < 500 and step % 50 == 0)
        or step % 500 == 0
        or step == config.max_steps - 1
    )
