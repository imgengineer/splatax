# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""One step of the training."""

from __future__ import annotations

import functools
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.backend import use_cute, use_pallas
from ..densify import DefaultStats, MCMCStrategy
from ._batch import Batch, prepared
from ._config import (
    TrainConfig,
    current_sh_degree,
    geometry_weights,
    learning_rates,
    means_learning_rate,
    random_seed,
)
from ._loss import loss_config
from ._pairs import check_pairs, pair_limits
from ._pending import PendingUpdates, apply_updates, empty_updates
from ._refine import Arrays, refine, refines_at, shrink, sort, sorts_at
from ._render import render_config
from ._state import (
    TrainState,
    array_device,
    empty_stats,
    from_dict,
    post_learning_rate,
    to_dict,
    training_capacity,
    up_to_date,
    uses_radii,
    uses_stats,
)
from ._step import StepInputs, StepSpec, StepState, compiled_step


class Metrics(NamedTuple):
    """What :func:`train_step` returns besides the new state.

    Attributes:
        loss: Loss of the images before the update. A scalar that the device may still be computing:
            ``float(metrics.loss)`` waits for it.
        num_gaussians: Number of Gaussians after the step.
    """

    loss: Array
    num_gaussians: int


def train_step(state: TrainState, batch: Batch) -> tuple[TrainState, Metrics]:
    """Update the Gaussians with one step of Adam, and densify or prune them if that is due.

    The new state takes over the memory of the old one, whose arrays can not be used afterwards::

        state, metrics = train_step(state, batch)

    This function compiles its work itself. Call it outside ``jax.jit``, because the number of
    Gaussians changes. The first step, the start of a loss term, a larger capacity (see
    ``TrainConfig.use_bucketing``), and images of another size take a compilation.

    Args:
        state: State of :func:`create_state` or of the last step.
        batch: Training images.

    Returns:
        The new state and the metrics of the step.
    """
    config, step, n = state.config, int(state.step), int(state.num_gaussians)
    batch = prepared(batch, config, step)
    capacity, device = state.params.means.shape[0], array_device(state.params.means)
    limits = pair_limits(state.pairs, config, batch.cameras, capacity)
    spec, sh_degree = _spec(state, batch, step, limits.reserved)
    has_slots = state.pending.num_slots == config.shN_update_every
    if not (spec.defers_shN and has_slots) or _updates_threshold(state, spec, step):
        state = up_to_date(state, donate=True)
    threshold = _shn_threshold(state, spec, step, n)
    pending = state.pending
    if spec.defers_shN and not has_slots:
        pending = empty_updates(config, capacity, device)
    means_lr = means_learning_rate(config, state.scene_scale, step)
    scalar = functools.partial(_scalar, device=device)

    noise_scale = None
    if isinstance(config.strategy, MCMCStrategy):
        # After a refinement, `refine` adds the noise.
        has_noise = config.strategy.adds_noise_at(step) and not refines_at(config, step)
        noise_scale = np.float32(means_lr * config.strategy.noise_lr if has_noise else 0.0)
    weights = geometry_weights(config, step)
    loss, new, key, record, aux = compiled_step(spec)(
        StepState(
            to_dict(state.params),
            to_dict(state.exp_avg),
            to_dict(state.exp_avg_sq),
            pending[1:] if spec.defers_shN else None,
            state.stats.grad2d,
            state.stats.count,
            state.stats.radii,
        ),
        batch,
        StepInputs(
            learning_rates=learning_rates(config, means_lr, step),
            num_gaussians=scalar(n, "int32"),
            slot=scalar(pending.num_steps, "int32") if spec.defers_shN else None,
            noise_scale=noise_scale,
            key=None if noise_scale is None else state.key,
            aux=state.aux,
            geometry_weights=(scalar(weights[0]), scalar(weights[1]))
            if spec.render.normals
            else None,
            sh_degree=scalar(sh_degree, "int32") if spec.dynamic_sh_degree else None,
            rounding_seed=random_seed(config, step, 0x9E3779B9)
            if spec.shN_moments == "bfloat16"
            else None,
            tile_keep_ratio=scalar(_tile_keep_ratio(config, step)) if spec.tile_sampling else None,
            tile_seed=random_seed(config, step, 0x85EBCA6B) if spec.tile_sampling else None,
            shn_threshold=scalar(threshold) if spec.shn_gate else None,
            record=state.pairs.record,
        ),
    )

    stats = DefaultStats(new.grad2d, new.count, new.radii, state.stats.num_initial)
    arrays = Arrays(new.params, new.exp_avgs, new.exp_avg_sqs, dict(state.extras))
    if new.pending is not None:
        pending = PendingUpdates(pending.num_steps + 1, *new.pending)
    del new
    refines, ends_stats = refines_at(config, step), _ends_stats_at(config, step)
    moves_rows = (
        refines or ends_stats or sorts_at(config, step, arrays, n, state.sorted_at, refined=False)
    )
    if moves_rows or (step + 1) % config.shN_update_every == 0 or step + 1 == config.max_steps:
        apply_updates(pending, config, step + 1, *arrays[:3], threshold, donate=True)
        # A refinement can make the arrays larger, so it should not find the old ones.
        pending = PendingUpdates() if moves_rows else pending._replace(num_steps=0)
    pairs = state.pairs._replace(record=record)
    if refines or _checks_pairs_at(config, step):
        pairs = check_pairs(pairs, limits)
    stats, n, key = refine(
        config,
        step,
        arrays,
        stats,
        n,
        state.key if key is None else key,
        scene_scale=state.scene_scale,
        means_lr=means_lr,
    )
    sorted_at = state.sorted_at
    if sorts_at(config, step, arrays, n, sorted_at, refined=refines):
        stats, sorted_at = sort(arrays, stats, n), step
    if ends_stats:
        stats = empty_stats(config, step + 1, 1, device, stats.num_initial)
        if training_capacity(config, n) < arrays.capacity:
            shrink(arrays, training_capacity(config, n))
    state = state.replace(
        step=step + 1,
        num_gaussians=n,
        params=from_dict(arrays.params),
        exp_avg=from_dict(arrays.exp_avgs),
        exp_avg_sq=from_dict(arrays.exp_avg_sqs),
        pending=pending,
        stats=stats,
        key=key,
        aux=aux,
        extras=arrays.extras,
        shn_threshold=threshold,
        sorted_at=sorted_at,
        pairs=pairs,
    )
    return state, Metrics(loss, n)


def _spec(
    state: TrainState, batch: Batch, step: int, max_intersections: int | None
) -> tuple[StepSpec, int]:
    """What to compile for step ``step``, and its spherical harmonics degree."""
    config, cameras = state.config, batch.cameras
    backend: Literal["pallas", "cute", "jax"] = "jax"
    if use_pallas(jnp.float32):
        backend = "pallas"
    elif use_cute(jnp.float32):
        backend = "cute"
    num_depths = 0 if batch.depth_values is None else batch.depth_values.shape[-1]
    has_geometry = max(geometry_weights(config, step)) > 0
    has_post = config.post_processing != "none"
    has_shN = config.sh_degree > 0
    has_stats = uses_stats(config, step)
    strategy = config.strategy

    sh_degree = current_sh_degree(config, step)
    # The kernels of this back end take the degree as an argument.
    is_dynamic = (
        backend == "pallas"
        and has_shN
        and cameras.num_cameras == 1
        and not config.pose_opt
        and not jax.config.jax_enable_x64
    )
    spec = StepSpec(
        backend=backend,
        render=render_config(
            config,
            cameras,
            config.sh_degree if is_dynamic else sh_degree,
            depth="expected"
            if num_depths > 0
            else (config.normal_loss_depth if has_geometry else None),
            geometry=has_geometry,
            max_intersections=max_intersections,
        ),
        loss=loss_config(config, state.scene_scale, has_depth=num_depths > 0),
        capacity=state.params.means.shape[0],
        is_padded=config.use_bucketing,
        num_cameras=cameras.num_cameras,
        height=cameras.height,
        width=cameras.width,
        num_depths=num_depths,
        has_aux=config.pose_opt or has_post or num_depths > 0 or not cameras.is_plain_pinhole,
        has_stats=has_stats,
        has_radii=uses_radii(config, step),
        noise=(strategy.noise_opacity_t, strategy.noise_opacity_k)
        if isinstance(strategy, MCMCStrategy)
        else None,
        pose_opt=(config.pose_opt_lr, config.pose_opt_reg) if config.pose_opt else None,
        post_opt=post_learning_rate(config) if has_post else None,
        shN_moments=config.shN_moments if has_shN else "float32",
        dynamic_sh_degree=is_dynamic,
        shn_gate=config.shn_active_ratio < 1.0
        and has_shN
        and backend == "pallas"
        and cameras.num_cameras == 1
        and not config.pose_opt,
        tile_sampling=config.tile_bwd_keep_ratio < 1.0,
    )
    return spec, sh_degree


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


def _tile_keep_ratio(config: TrainConfig, step: int) -> float:
    stop = config.tile_bwd_stop_iter
    is_on = config.tile_bwd_start_iter <= step and (stop is None or step < stop)
    return config.tile_bwd_keep_ratio if is_on else 1.0


@functools.lru_cache(maxsize=256)
def _scalar(value: Any, dtype: str = "float32", *, device: jax.Device) -> Array:
    """A constant on the device, so that not every step has to transfer it."""
    return jax.device_put(np.asarray(value, dtype=dtype), device)


def _checks_pairs_at(config: TrainConfig, step: int) -> bool:
    """Whether the host waits for step ``step`` to read the number of pairs."""
    return (
        step < 20
        or (step < 500 and step % 50 == 0)
        or step % 500 == 0
        or step == config.max_steps - 1
    )
