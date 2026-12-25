# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""One step of the training."""

from __future__ import annotations

import functools
import math
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.backend import use_cute, use_pallas
from ..densify import DefaultStats, MCMCStrategy
from ._batch import Batch, prepared
from ._config import TrainConfig, geometry_weights, means_learning_rate
from ._loss import loss_config
from ._pairs import check_pairs, pair_limits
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
    threshold = _shn_threshold(state, spec, step, n)
    means_lr = means_learning_rate(config, state.scene_scale, step)
    scalar = functools.partial(_scalar, device=device)

    noise_scale = None
    if isinstance(config.strategy, MCMCStrategy):
        # After a refinement, `refine` adds the noise.
        has_noise = config.strategy.adds_noise_at(step) and not refines_at(config, step)
        noise_scale = np.float32(means_lr * config.strategy.noise_lr if has_noise else 0.0)
    weights = geometry_weights(config, step)
    out = compiled_step(spec)(
        StepState(
            to_dict(state.params),
            to_dict(state.exp_avg),
            to_dict(state.exp_avg_sq),
            state.stats.grad2d,
            state.stats.count,
            state.stats.radii,
        ),
        batch,
        StepInputs(
            learning_rates=_learning_rates(config, means_lr, step),
            num_gaussians=scalar(n, "int32"),
            noise_scale=noise_scale,
            key=None if noise_scale is None else state.key,
            aux=state.aux,
            geometry_weights=(scalar(weights[0]), scalar(weights[1]))
            if spec.render.normals
            else None,
            sh_degree=scalar(sh_degree, "int32") if spec.dynamic_sh_degree else None,
            rounding_seed=_seed(config, step, 0x9E3779B9)
            if spec.shN_moments == "bfloat16"
            else None,
            tile_keep_ratio=scalar(_tile_keep_ratio(config, step)) if spec.tile_sampling else None,
            tile_seed=_seed(config, step, 0x85EBCA6B) if spec.tile_sampling else None,
            shn_threshold=scalar(threshold) if spec.shn_gate else None,
            record=state.pairs.record,
        ),
    )

    stats = DefaultStats(
        out.state.grad2d, out.state.count, out.state.radii, state.stats.num_initial
    )
    arrays = Arrays(out.state.params, out.state.exp_avgs, out.state.exp_avg_sqs, dict(state.extras))
    refines = refines_at(config, step)
    pairs = state.pairs._replace(record=out.record)
    if refines or _checks_pairs_at(config, step):
        pairs = check_pairs(pairs, limits)
    stats, n, key = refine(
        config,
        step,
        arrays,
        stats,
        n,
        state.key if out.key is None else out.key,
        scene_scale=state.scene_scale,
        means_lr=means_lr,
    )
    sorted_at = state.sorted_at
    if sorts_at(config, step, arrays, n, sorted_at, refined=refines):
        stats, sorted_at = sort(arrays, stats, n), step
    if uses_stats(config, step) and not uses_stats(config, step + 1):
        stats = empty_stats(config, step + 1, 1, device, stats.num_initial)
        if training_capacity(config, n) < arrays.capacity:
            shrink(arrays, training_capacity(config, n))
    state = state.replace(
        step=step + 1,
        num_gaussians=n,
        params=from_dict(arrays.params),
        exp_avg=from_dict(arrays.exp_avgs),
        exp_avg_sq=from_dict(arrays.exp_avg_sqs),
        stats=stats,
        key=key,
        aux=out.aux,
        extras=arrays.extras,
        shn_threshold=threshold,
        sorted_at=sorted_at,
        pairs=pairs,
    )
    return state, Metrics(out.loss, n)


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

    sh_degree = min(step // max(config.sh_degree_interval, 1), config.sh_degree)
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
    config, threshold = state.config, float(state.shn_threshold)
    if not spec.shn_gate:
        # This step trains all rows, so an evaluation must not leave out any.
        return -1.0
    since_start = step - config.shn_active_start_iter
    if since_start < 0:
        return threshold
    if threshold < 0.0 or since_start % max(config.shn_active_update_every, 1) == 0:
        assert state.exp_avg_sq.shN is not None
        moments = state.exp_avg_sq.shN[:n].reshape(-1)
        threshold = float(jnp.quantile(moments, 1.0 - config.shn_active_ratio))
    return threshold


def _learning_rates(config: TrainConfig, means_lr: float, step: int) -> np.ndarray:
    """Learning rates of the parameters in the order of ``NAMES``, with the bias correction."""
    rates = [
        means_lr,
        config.scales_lr,
        config.quats_lr,
        config.opacities_lr,
        config.sh0_lr,
        config.shN_lr,
    ]
    if config.adam_bias_correction:
        second = math.sqrt(1.0 - 0.999 ** (step + 1))
        first = [1.0 - 0.9 ** (step + 1)] * len(rates)
        if config.shN_moments == "rmsprop_row" and config.sh_degree > 0:
            first[-1] = 1.0  # There are no first moments.
        rates = [rate * (second / f) for rate, f in zip(rates, first, strict=True)]
    return np.asarray(rates, dtype=np.float32)


def _tile_keep_ratio(config: TrainConfig, step: int) -> float:
    stop = config.tile_bwd_stop_iter
    is_on = config.tile_bwd_start_iter <= step and (stop is None or step < stop)
    return config.tile_bwd_keep_ratio if is_on else 1.0


def _seed(config: TrainConfig, step: int, factor: int) -> np.int32:
    """Another seed for each step."""
    return np.uint32((step ^ (config.seed * factor)) & 0xFFFFFFFF).astype(np.int32)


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
