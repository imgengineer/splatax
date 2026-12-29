# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compilation of the next programs in other threads, while the training goes on."""

from __future__ import annotations

import dataclasses
import warnings
from collections.abc import Sequence

import jax
import numpy as np

from .._src.compilation import compile_soon, shapes
from ..data._loading import Frame
from ..gaussians import Gaussians
from ._batch import Batch, prepared
from ._config import TrainConfig
from ._eval import compile_evaluation
from ._inputs import compile_numbers, numbers_shapes, step_arguments, step_spec
from ._pairs import expected_size, pair_limits
from ._pending import PendingUpdates, empty_updates
from ._refine import Arrays, compile_refinement, refines_at
from ._state import (
    TrainState,
    array_device,
    create_state,
    empty_stats,
    first_capacity,
    most_gaussians,
    to_dict,
    training_capacity,
    up_to_date,
    uses_stats,
)
from ._step import StepSpec, compiled_step

#: Number of steps to look ahead.
_NUM_STEPS = 1000
#: On the CPU, a step takes about as long as a compilation, and both need all cores.
_PLATFORMS = ("gpu",)


def _looks_ahead(config: TrainConfig, device: jax.Device) -> bool:
    return config.use_bucketing and device.platform in _PLATFORMS


def planned_capacity(state: TrainState, growth: int) -> int:
    """New value of ``TrainState.planned_capacity`` after a refinement added ``growth`` Gaussians.

    If the next refinements add as many, and the arrays are full within 1,000 steps, they get room
    for 2,000 steps, so that a scene that grows quickly skips some capacities.
    """
    config, step, n = state.config, int(state.step), int(state.num_gaussians)
    capacity = state.params.means.shape[0]
    device = array_device(state.params.means)
    if not _looks_ahead(config, device) or state.planned_capacity > capacity:
        return state.planned_capacity

    def expected(num_steps: int) -> int:
        every = config.strategy.refine_every
        steps = range(-(-step // every) * every, min(step + num_steps, config.max_steps), every)
        total = n + growth * sum(map(config.strategy.refines_at, steps))
        return min(total, most_gaussians(config.strategy))

    if expected(_NUM_STEPS) <= capacity:
        return 0
    return training_capacity(config, expected(2 * _NUM_STEPS))


def compile_first_steps(
    config: TrainConfig,
    n: int,
    batch: Batch,
    *,
    scene_scale: float,
    num_views: int,
    num_cameras: int,
) -> None:
    """Compile what a training that starts with ``n`` points will need, before its state exists.

    ``batch`` has the shapes of the training images. The other arguments are those of
    :func:`create_state`.
    """
    device, point = jax.devices()[0], np.zeros((1, 3), dtype=np.float32)
    if not _looks_ahead(config, device):
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # They come again with the real state.
        # Apart from the number of rows, any state has the right shapes.
        state = create_state(
            Gaussians.from_points(point, point, sh_degree=config.sh_degree),
            dataclasses.replace(config, bucket_min_size=1),
            scene_scale=scene_scale,
            num_views=num_views,
            num_cameras=num_cameras,
        )
    state = _shapes_at(state, 0, first_capacity(config, n, 0, device))
    stats = state.stats.replace(num_initial=n)
    compile_ahead(state.replace(config=config, num_gaussians=n, stats=stats), batch)
    compile_soon(("numbers", config), compile_numbers, config, device)


def compile_ahead(state: TrainState, batch: Batch) -> None:
    """Compile what the next 1,000 steps after ``state`` will probably need, in other threads."""
    config, step, n = state.config, int(state.step), int(state.num_gaussians)
    last = min(step + _NUM_STEPS, config.max_steps - 1)
    if not _looks_ahead(config, array_device(state.params.means)) or step > last:
        return
    capacity, planned = state.params.means.shape[0], int(state.planned_capacity)
    sizes = [capacity, planned] if planned > capacity else [capacity]
    for size in sizes:
        spec = _compile_step_soon(state, batch, step, size)
        if spec.defers_shN:
            key = ("updates", config, size, spec.num_cameras)
            compile_soon(key, _compile_updates, _shapes_at(state, step, size), spec.num_cameras)
    if any(refines_at(config, s) for s in range(step, last + 1)):
        for size in sizes:
            key = ("refinement", config, capacity, size)
            compile_soon(key, _compile_refinements, _shapes_at(state, step, capacity), size)
    # The statistics can end until then, a loss term start, or the degree of the harmonics rise.
    ends_stats = uses_stats(config, step) and not uses_stats(config, last)
    size = min(training_capacity(config, n), capacity) if ends_stats else capacity
    _compile_step_soon(state, batch, last, size)


def compile_evaluations(state: TrainState, frames: Sequence[Frame], steps: Sequence[int]) -> None:
    """Compile what an evaluation with ``frames`` after one of ``steps`` in the next 1,000 needs."""
    step, means = int(state.step), state.params.means
    if step % 100 != 0 or not frames or not any(step < s <= step + _NUM_STEPS for s in steps):
        return
    if state.pairs.required > 0 and _looks_ahead(state.config, array_device(means)):
        # The other images usually have the same size.
        key = ("evaluation", state.config, means.shape[0])
        compile_soon(key, compile_evaluation, _shapes_at(state, step, means.shape[0]), frames[0])


def _compile_step_soon(state: TrainState, batch: Batch, step: int, capacity: int) -> StepSpec:
    config = state.config
    later, images = _shapes_at(state, step, capacity), prepared(batch, config, step)
    limits = pair_limits(state.pairs, config, images.cameras, capacity)
    sizes = (limits.reserved, expected_size(state.pairs, limits))
    specs = [step_spec(later, images, size) for size in sizes]
    for spec in specs:
        compile_soon(spec, _compile_step, later, shapes(images), spec)
    return specs[0]


def _shapes_at(state: TrainState, step: int, capacity: int) -> TrainState:
    """``state`` before step ``step``, with ``capacity`` rows, as ``jax.ShapeDtypeStruct``."""
    params, exp_avg, exp_avg_sq, extras = shapes(
        (state.params, state.exp_avg, state.exp_avg_sq, state.extras), capacity
    )
    return state.replace(
        step=step,
        params=params,
        exp_avg=exp_avg,
        exp_avg_sq=exp_avg_sq,
        pending=PendingUpdates(),
        key=shapes(state.key),
        aux=shapes(state.aux),
        extras=extras,
        pairs=state.pairs._replace(record=shapes(state.pairs.record)),
    )


def _compile_step(state: TrainState, batch: Batch, spec: StepSpec) -> None:
    config, device = state.config, array_device(state.params.means)
    stats = empty_stats(config, state.step, spec.capacity, device, state.stats.num_initial)
    if spec.defers_shN:
        pending = empty_updates(config, spec.capacity, spec.num_cameras, device)
        state = state.replace(pending=pending)
    numbers = numbers_shapes(config, device)
    compiled_step(spec)(*step_arguments(state.replace(stats=stats), batch, spec, numbers))


def _compile_updates(state: TrainState, num_cameras: int) -> None:
    device, capacity = array_device(state.params.means), state.params.means.shape[0]
    pending = empty_updates(state.config, capacity, num_cameras, device)
    num_steps = pending.slots[0]
    state = state.replace(step=num_steps, pending=pending._replace(num_steps=num_steps))
    up_to_date(state, donate=True)


def _compile_refinements(state: TrainState, capacity: int) -> None:
    """Compile a refinement that enlarges the arrays to ``capacity`` rows, and the next one."""
    config, n = state.config, state.num_gaussians
    params, exp_avgs, exp_avg_sqs = map(to_dict, (state.params, state.exp_avg, state.exp_avg_sq))
    arrays = Arrays(params, exp_avgs, exp_avg_sqs, dict(state.extras))
    device = array_device(state.params.means)
    for _ in range(1 if capacity == arrays.capacity else 2):
        stats = empty_stats(config, state.step, arrays.capacity, device, state.stats.num_initial)
        compile_refinement(
            config,
            state.step,
            arrays,
            stats,
            n,
            state.key,
            capacity,
            scene_scale=state.scene_scale,
        )
