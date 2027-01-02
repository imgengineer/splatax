# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Settings and arguments of the compiled step."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.backend import use_cute, use_pallas
from .._src.compilation import CONCURRENT, jit
from .._src.numerics import NO_AUTOTUNING
from ..densify import DefaultStrategy, FastStrategy, MCMCStrategy
from ._batch import Batch, is_on_host, num_cameras
from ._config import (
    TrainConfig,
    current_sh_degree,
    geometry_weights,
    learning_rates,
    means_learning_rate,
    random_seed,
)
from ._entropy import entropy_rates
from ._loss import loss_config
from ._pending import UpdateNumbers
from ._refine import refines_at
from ._render import render_config
from ._state import (
    TrainState,
    array_device,
    post_learning_rate,
    to_dict,
    uses_radii,
    uses_stats,
)
from ._step import StepInputs, StepSpec, StepState

#: Number of steps whose :class:`StepNumbers` are transferred together.
_NUM_STEPS = 64


class StepNumbers(NamedTuple):
    """The arguments that change in every step."""

    learning_rates: Array
    noise_scale: Array | None
    rounding_seed: Array | None
    tile_seed: Array | None
    opacity_entropy: Array | None = None


def step_numbers(
    config: TrainConfig, scene_scale: float, step: int, device: jax.Device
) -> StepNumbers:
    """The numbers of step ``step``, which are on the device long before the step starts.

    XLA starts a transfer only after the work that is already queued. If the numbers came in every
    step, that would be while the image of the next step is copied, and the GPU would wait for them.
    """
    part, i = divmod(step, _NUM_STEPS)
    if i == _NUM_STEPS // 2:
        _numbers_of_part(config, scene_scale, part + 1, device)
    return _numbers_of_part(config, scene_scale, part, device)[i]


def numbers_shapes(config: TrainConfig, device: jax.Device) -> StepNumbers:
    """The results of :func:`step_numbers` as ``jax.ShapeDtypeStruct``."""
    sharding = jax.sharding.make_single_device_sharding(device)
    return jax.tree.map(
        lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding),
        _numbers_at(config, 1.0, 0),
    )


def compile_numbers(config: TrainConfig, device: jax.Device) -> None:
    """Compile what :func:`step_numbers` needs, in ``compile_soon``."""
    numbers = numbers_shapes(config, device)
    _split(jax.tree.map(lambda x: x.update(shape=(_NUM_STEPS, *x.shape)), numbers))


@functools.lru_cache(maxsize=16)
def _numbers_of_part(
    config: TrainConfig, scene_scale: float, part: int, device: jax.Device
) -> list[StepNumbers]:
    steps = range(part * _NUM_STEPS, (part + 1) * _NUM_STEPS)
    rows = [_numbers_at(config, scene_scale, step) for step in steps]
    # One transfer and a program that splits it take the host less time than many transfers.
    return _split(jax.device_put(jax.tree.map(lambda *x: np.stack(x), *rows), device))


@functools.partial(jit, compiler_options=NO_AUTOTUNING | CONCURRENT)
def _split(numbers: StepNumbers) -> list[StepNumbers]:
    return [jax.tree.map(lambda x: x[i], numbers) for i in range(_NUM_STEPS)]


def _numbers_at(config: TrainConfig, scene_scale: float, step: int) -> StepNumbers:
    means_lr = means_learning_rate(config, scene_scale, step)
    noise_scale = None
    if isinstance(config.strategy, MCMCStrategy):
        # After a refinement, `refine` adds the noise.
        has_noise = config.strategy.adds_noise_at(step) and not refines_at(config, step)
        noise_scale = np.float32(means_lr * config.strategy.noise_lr if has_noise else 0.0)
    rates = learning_rates(config, means_lr, step)
    return StepNumbers(
        rates,
        noise_scale,
        random_seed(config, step, 0x9E3779B9) if config.storage != "float32" else None,
        random_seed(config, step, 0x85EBCA6B) if config.tile_bwd_keep_ratio < 1.0 else None,
        entropy_rates(config, step, float(rates[3])) if config.opacity_entropy else None,
    )


def step_spec(
    state: TrainState, batches: Sequence[Batch], max_intersections: int | None
) -> StepSpec:
    """What to compile for the next step of ``state``."""
    batch, num_images = batches[0], num_cameras(batches)
    config, step, cameras = state.config, int(state.step), batch.cameras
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
    absgrad = isinstance(strategy, FastStrategy) or (
        isinstance(strategy, DefaultStrategy) and strategy.absgrad
    )

    sh_degree = current_sh_degree(config, step)
    has_aux = config.pose_opt or has_post or num_depths > 0 or not cameras.is_plain_pinhole
    capacity, has_one_camera = state.params.means.shape[0], num_images == 1
    fuses_cameras = (
        not has_one_camera
        and not has_aux
        and (
            (backend == "pallas" and _fuses_cameras(config, step, capacity))
            or (backend == "cute" and _fuses_cameras_cute(config))
        )
    )
    # The kernels of this back end take the degree as an argument.
    is_dynamic = (
        backend == "pallas"
        and has_shN
        and (has_one_camera or fuses_cameras)
        and not jax.config.jax_enable_x64
    )
    return StepSpec(
        backend=backend,
        render=render_config(
            config,
            cameras,
            config.sh_degree if is_dynamic else sh_degree,
            depth="expected"
            if num_depths > 0
            else (config.normal_loss_depth if has_geometry else None),
            geometry=has_geometry,
            # Only the statistics need these gradients.
            absgrad=absgrad and has_stats,
            max_intersections=max_intersections,
        ),
        loss=loss_config(config, state.scene_scale, has_depth=num_depths > 0),
        capacity=capacity,
        is_padded=config.use_bucketing,
        num_cameras=num_images,
        height=cameras.height,
        width=cameras.width,
        num_depths=num_depths,
        copies_images=is_on_host(batch.target_rgb),
        fuses_cameras=fuses_cameras,
        has_aux=has_aux,
        has_stats=has_stats,
        has_radii=uses_radii(config, step),
        has_entropy=has_stats and config.opacity_entropy > 0,
        noise=(strategy.noise_opacity_t, strategy.noise_opacity_k)
        if isinstance(strategy, MCMCStrategy)
        else None,
        pose_opt=(config.pose_opt_lr, config.pose_opt_reg) if config.pose_opt else None,
        post_opt=post_learning_rate(config) if has_post else None,
        storage=config.storage,
        dynamic_sh_degree=is_dynamic,
        shn_gate=config.shn_active_ratio < 1.0
        and has_shN
        and backend == "pallas"
        and has_one_camera,
        tile_sampling=config.tile_bwd_keep_ratio < 1.0,
        min_transmittance=config.min_transmittance,
    )


def _fuses_cameras(config: TrainConfig, step: int, capacity: int) -> bool:
    """Whether the kernels of the Pallas backend can take several cameras of a step at once."""
    from .._src.pallas._mgpu import _is_blackwell
    from .._src.pallas.isect import _COMPACT_VIS_IDS_MIN

    return (
        _is_blackwell()
        and config.method == "3dgs"
        and config.sh_degree == 3
        and config.shn_active_ratio == 1.0
        and config.tile_bwd_keep_ratio == 1.0
        and config.tile_size == 16
        and not config.deterministic
        and not uses_radii(config, step)
        and not jax.config.jax_enable_x64
        # The words with a bit for each Gaussian must not contain two cameras.
        and capacity % 32 == 0
        and capacity >= _COMPACT_VIS_IDS_MIN
    )


def _fuses_cameras_cute(config: TrainConfig) -> bool:
    """Whether the CuTe backend can fuse projection and quats/scales Adam across cameras."""
    return (
        config.method == "3dgs"
        and config.sh_degree > 0
        and not config.deterministic
        and not jax.config.jax_enable_x64
    )


def step_arguments(
    state: TrainState, batches: tuple[Batch, ...], spec: StepSpec, numbers: StepNumbers
) -> tuple[StepState, tuple[Batch, ...], StepInputs]:
    """Arguments of ``compiled_step(spec)`` for the next step of ``state``."""
    config, step = state.config, int(state.step)
    scalar = functools.partial(_scalar, device=array_device(state.params.means))
    weights = geometry_weights(config, step)
    arrays = StepState(
        to_dict(state.params),
        to_dict(state.exp_avg),
        to_dict(state.exp_avg_sq),
        state.pending[1:] if spec.defers_shN else None,
        state.stats.grad2d,
        state.stats.count,
        state.stats.radii,
    )
    inputs = StepInputs(
        learning_rates=numbers.learning_rates,
        num_gaussians=scalar(int(state.num_gaussians), "int32"),
        slot=scalar(state.pending.num_steps, "int32") if spec.defers_shN else None,
        noise_scale=numbers.noise_scale,
        key=None if numbers.noise_scale is None else state.key,
        aux=state.aux,
        geometry_weights=(scalar(weights[0]), scalar(weights[1])) if spec.render.normals else None,
        sh_degree=scalar(current_sh_degree(config, step), "int32")
        if spec.dynamic_sh_degree
        else None,
        rounding_seed=numbers.rounding_seed,
        tile_keep_ratio=scalar(_tile_keep_ratio(config, step)) if spec.tile_sampling else None,
        tile_seed=numbers.tile_seed,
        shn_threshold=scalar(state.shn_threshold) if spec.shn_gate else None,
        record=state.pairs.record,
        opacity_entropy=numbers.opacity_entropy if spec.has_entropy else None,
    )
    return arrays, batches, inputs


def update_numbers(
    config: TrainConfig, step: int, slot: int, numbers: StepNumbers, device: jax.Device
) -> UpdateNumbers:
    """What step ``step`` tells the later update of ``shN``."""
    scalar = functools.partial(_scalar, dtype="int32", device=device)
    degree = scalar(current_sh_degree(config, step))
    return UpdateNumbers(scalar(slot), numbers.learning_rates, degree, numbers.rounding_seed)


def _tile_keep_ratio(config: TrainConfig, step: int) -> float:
    stop = config.tile_bwd_stop_iter
    is_on = config.tile_bwd_start_iter <= step and (stop is None or step < stop)
    return config.tile_bwd_keep_ratio if is_on else 1.0


@functools.lru_cache(maxsize=256)
def _scalar(value: Any, dtype: str = "float32", *, device: jax.Device) -> Array:
    """A constant on the device, so that not every step has to transfer it."""
    return jax.device_put(np.asarray(value, dtype=dtype), device)
