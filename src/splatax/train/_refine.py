# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Densification, pruning and sorting between two compiled steps."""

from __future__ import annotations

from collections.abc import Callable, Iterator
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from ..densify import DefaultStats, DefaultStrategy, MCMCStrategy
from ..densify._default import refinement_limits
from ..densify._ops_common import (
    KeySequence,
    PaddedChange,
    RowChange,
    _gpu_gather_bucket_moment,
    _gpu_gather_bucket_param,
    _gpu_morton_order_bucket,
    _gpu_permute_bucket_array,
    _gpu_reset_bucket_opacity,
    max_logit,
)
from ..densify._ops_default import (
    compile_refinement_plan,
    plan_refinement,
    plan_refinement_on_device,
)
from ..densify._ops_mcmc import (
    InPlaceChange,
    _gpu_mcmc_inplace_moment,
    _gpu_mcmc_inplace_param,
    _inject_noise_means_bucket_jit,
    compile_mcmc_plan,
    plan_mcmc_refinement,
    plan_mcmc_refinement_on_device,
)
from ..densify._padding import resized
from ._config import TrainConfig
from ._state import FIELDS, array_device, empty_stats, from_dict, training_capacity


class Arrays(NamedTuple):
    """Dictionaries of the arrays with one row per Gaussian.

    The functions below replace the arrays one after the other, so that the device never holds the
    model twice. Nothing else may refer to the old arrays, whose memory some functions reuse.
    """

    params: dict[str, Array]
    exp_avgs: dict[str, Array]
    exp_avg_sqs: dict[str, Array]
    extras: dict[str, Array]

    @property
    def capacity(self) -> int:
        return self.params["means"].shape[0]

    def moments(self) -> Iterator[tuple[dict[str, Array], str]]:
        """The dictionary and the name of each moment."""
        for name in self.params:
            yield self.exp_avgs, name
            yield self.exp_avg_sqs, name


def refines_at(config: TrainConfig, step: int) -> bool:
    """Whether the strategy can change the number of Gaussians after step ``step``."""
    strategy = config.strategy
    if isinstance(strategy, MCMCStrategy):
        return strategy.refines_at(step)
    return strategy.refines_at(step) or strategy.prunes_at(step)


def refine(
    config: TrainConfig,
    step: int,
    arrays: Arrays,
    stats: DefaultStats,
    n: int,
    key: Array,
    *,
    scene_scale: float,
    means_lr: float,
    planned_capacity: int = 0,
) -> tuple[DefaultStats, int, Array]:
    """Change the Gaussians as the strategy asks for after step ``step``.

    Arrays that are full get ``planned_capacity`` rows if that is enough. Returns the new
    statistics, the new number of Gaussians and the next random key.
    """
    keys = KeySequence(key)
    if isinstance(config.strategy, MCMCStrategy):
        if config.strategy.refines_at(step):
            n = _refine_mcmc(
                config, config.strategy, step, arrays, n, keys, means_lr, planned_capacity
            )
    else:
        stats, n = _refine_default(
            config, config.strategy, step, arrays, stats, n, keys, scene_scale, planned_capacity
        )
    return stats, n, keys.key


def _refine_default(
    config: TrainConfig,
    strategy: DefaultStrategy,
    step: int,
    arrays: Arrays,
    stats: DefaultStats,
    n: int,
    keys: KeySequence,
    scene_scale: float,
    planned_capacity: int,
) -> tuple[DefaultStats, int]:
    params, capacity = arrays.params, arrays.capacity
    device = array_device(params["means"])
    resets = strategy.resets_at(step) and config.opacities_lr > 0
    largest = max_logit(2.0 * strategy.prune_opa)
    if refines_at(config, step):
        only_prunes = strategy.prunes_at(step)
        grad2d, count = stats.grad2d, stats.count
        if only_prunes:
            grad2d = count = jnp.zeros(capacity, dtype=jnp.float32, device=device)
        radii = stats.radii if step < strategy.refine_scale2d_stop_iter else None
        limits = refinement_limits(strategy, step, scene_scale, stats.num_initial)
        change: PaddedChange | RowChange | None
        if config.use_bucketing:
            change, n = plan_refinement_on_device(
                params,
                grad2d,
                count,
                radii,
                n,
                # A smaller capacity would soon have to grow again, except when only pruning.
                lambda size: _next_capacity(
                    config, size, 0 if only_prunes else capacity, planned_capacity
                ),
                limits,
                keys.next(),
                max_logit=float(largest) if resets else None,
                revised_opacity=strategy.revised_opacity,
            )
        else:
            change = plan_refinement(
                from_dict(params),
                grad2d,
                count,
                radii,
                limits,
                keys.next(),
                revised_opacity=strategy.revised_opacity,
            )
        if isinstance(change, PaddedChange):
            _gather(arrays, change, zero_moments=("opacities",) if resets else ())
            resets = False
        elif change is not None:
            _take_rows(arrays, change)
            n = change.parents.size
        if not only_prunes:
            stats = empty_stats(config, step, arrays.capacity, device, stats.num_initial)
    if resets:
        params["opacities"] = _gpu_reset_bucket_opacity(
            params["opacities"], jnp.asarray(n, dtype=jnp.int32), largest
        )
        for moments in (arrays.exp_avgs, arrays.exp_avg_sqs):
            moments["opacities"] = jnp.zeros_like(moments["opacities"])
    return stats, n


def _next_capacity(config: TrainConfig, n: int, previous: int, planned: int) -> int:
    if previous < n <= planned:
        return planned
    return training_capacity(config, n, previous)


def _refine_mcmc(
    config: TrainConfig,
    strategy: MCMCStrategy,
    step: int,
    arrays: Arrays,
    n: int,
    keys: KeySequence,
    means_lr: float,
    planned_capacity: int,
) -> int:
    params, capacity = arrays.params, arrays.capacity
    change: PaddedChange | InPlaceChange | RowChange | None
    if config.use_bucketing:
        change, n = plan_mcmc_refinement_on_device(
            params["scales"],
            params["opacities"],
            n,
            lambda size: _next_capacity(config, size, capacity, planned_capacity),
            keys,
            cap_max=strategy.cap_max,
            min_opacity=strategy.min_opacity,
        )
    else:
        change = plan_mcmc_refinement(
            from_dict(params), keys, cap_max=strategy.cap_max, min_opacity=strategy.min_opacity
        )
    if isinstance(change, PaddedChange):
        _gather(arrays, change)
    elif isinstance(change, InPlaceChange):
        _overwrite(arrays, change)
    elif change is not None:
        _take_rows(arrays, change)
        n = change.parents.size
    if strategy.adds_noise_at(step):
        _add_noise(arrays, strategy, n, keys.next(), means_lr)
    return n


def _add_noise(arrays: Arrays, strategy: MCMCStrategy, n: int, key: Array, means_lr: float) -> None:
    params = arrays.params
    params["means"] = _inject_noise_means_bucket_jit(
        params["means"],
        params["scales"],
        params["quats"],
        params["opacities"],
        key,
        jnp.asarray(means_lr * strategy.noise_lr, dtype=jnp.float32),
        jnp.asarray(n, dtype=jnp.int32),
        t=strategy.noise_opacity_t,
        k=strategy.noise_opacity_k,
    )


def compile_refinement(
    config: TrainConfig,
    step: int,
    arrays: Arrays,
    stats: DefaultStats,
    n: int,
    key: Array,
    capacity: int,
    *,
    scene_scale: float,
) -> None:
    """Compile what :func:`refine` and :func:`sort` do when the arrays get ``capacity`` rows.

    For ``compile_soon``. ``arrays``, ``stats`` and ``key`` consist of ``jax.ShapeDtypeStruct``,
    and those of the new arrays replace those in ``arrays``.
    """
    params, strategy, keys = arrays.params, config.strategy, KeySequence(key)
    if isinstance(strategy, MCMCStrategy):
        change = compile_mcmc_plan(
            params["scales"],
            params["opacities"],
            n,
            capacity,
            keys,
            cap_max=strategy.cap_max,
            min_opacity=strategy.min_opacity,
        )
        if isinstance(change, InPlaceChange):
            _overwrite(arrays, change)
        elif change is not None:
            _gather(arrays, change)
        _add_noise(arrays, strategy, n, keys.next(), 0.0)
    else:
        change = compile_refinement_plan(
            params,
            stats.grad2d,
            stats.count,
            stats.radii if step < strategy.refine_scale2d_stop_iter else None,
            n,
            capacity,
            refinement_limits(strategy, step, scene_scale, stats.num_initial),
            keys.next(),
            revised_opacity=strategy.revised_opacity,
        )
        _gather(arrays, change)
    if not config.deterministic:
        sort(arrays, stats, n)


def _overwrite(arrays: Arrays, change: InPlaceChange) -> None:
    params = arrays.params
    params.update(change.values)
    for group in (params, arrays.extras):
        for name in group:
            if group is not params or name not in change.values:
                group[name] = _gpu_mcmc_inplace_param(group[name], change)
    for moments, name in arrays.moments():
        moments[name] = _gpu_mcmc_inplace_moment(moments[name], change)


def _gather(arrays: Arrays, change: PaddedChange, zero_moments: tuple[str, ...] = ()) -> None:
    params = arrays.params
    params.update(change.values)
    for name in params:
        if name not in change.values:
            params[name] = _gpu_gather_bucket_param(
                params[name], change.param_rows, change.valid, pad_kind=name
            )
    for name, x in arrays.extras.items():
        arrays.extras[name] = _gpu_gather_bucket_moment(x, change.param_rows, change.valid)
    for moments, name in arrays.moments():
        x = moments[name]
        if name in zero_moments:
            shape = (change.valid.shape[0], *x.shape[1:])
            moments[name] = jnp.zeros(shape, dtype=x.dtype, device=array_device(x))
        else:
            moments[name] = _gpu_gather_bucket_moment(x, change.moment_rows, change.keep_moments)
        del x


def _take_rows(arrays: Arrays, change: RowChange) -> None:
    """Carry out ``change`` with NumPy, which has nothing to compile for each new shape."""
    device = array_device(arrays.params["means"])

    def moment(x: np.ndarray) -> np.ndarray:
        rows = x[change.moment_rows]
        rows[change.new_moments] = 0
        return rows

    for name, field in FIELDS.items():
        values = change.values.get(field)
        if values is None:
            _replace(arrays.params, name, lambda x: x[change.parents])
        else:
            arrays.params[name] = jax.device_put(values, device)
    for name in list(arrays.extras):
        _replace(arrays.extras, name, lambda x: x[change.parents])
    for moments, name in arrays.moments():
        _replace(moments, name, moment)


def _replace(group: dict[str, Array], name: str, fn: Callable[[np.ndarray], np.ndarray]) -> None:
    """``group[name] = fn(group[name])`` with NumPy, freeing the old array before."""
    device = array_device(group[name])
    x = np.asarray(group[name])
    del group[name]
    group[name] = jax.device_put(fn(x), device)


def shrink(arrays: Arrays, capacity: int) -> None:
    """Drop the padding from row ``capacity`` on."""
    for group in arrays:
        for name in list(group):
            _replace(group, name, lambda x: resized(x, capacity))


def sorts_at(
    config: TrainConfig, step: int, arrays: Arrays, n: int, sorted_at: int, *, refined: bool
) -> bool:
    """Whether to :func:`sort` the Gaussians after step ``step``.

    Neighbors in the arrays that are also neighbors in space make the kernels faster. New
    Gaussians, which are appended, gradually undo that.
    """
    if not config.use_bucketing or config.deterministic or n < 65_536:
        return False
    if array_device(arrays.params["means"]).platform != "gpu":
        return False
    return (
        # Not at once, because other threads still compile for it.
        (sorted_at < 0 and step % 100 == 99)
        or (refined and step - sorted_at >= 500)
        or sorted_at < config.strategy.refine_stop_iter <= step
    )


def sort(arrays: Arrays, stats: DefaultStats, n: int) -> DefaultStats:
    """Sort the Gaussians along a space-filling curve. Returns their statistics."""
    capacity = arrays.capacity
    order = _gpu_morton_order_bucket(arrays.params["means"], jnp.asarray(n, dtype=jnp.int32))
    for group in arrays:
        for name in list(group):
            group[name] = _gpu_permute_bucket_array(group.pop(name), order)
    grad2d, count, radii = (
        x if x is None or x.shape[0] != capacity else _gpu_permute_bucket_array(x, order)
        for x in (stats.grad2d, stats.count, stats.radii)
    )
    return DefaultStats(grad2d, count, radii, stats.num_initial)
