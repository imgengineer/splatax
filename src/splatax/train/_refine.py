# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Densification, pruning and sorting between two compiled steps."""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.compilation import jit, zeros
from ..densify import DefaultStats, DefaultStrategy, FastStrategy, MCMCStrategy
from ..densify._default import refinement_limits
from ..densify._fast import fast_limits
from ..densify._ops_common import (
    KeySequence,
    PaddedChange,
    RowChange,
    _gpu_reset_bucket_opacity,
    in_morton_order,
    max_logit,
    morton_order,
)
from ..densify._ops_default import (
    RefinementLimits,
    decide_refinement,
    plan_refinement,
)
from ..densify._ops_fast import decide_fast_refinement, plan_fast_refinement
from ..densify._ops_mcmc import (
    InPlaceChange,
    _inject_noise_means_bucket_jit,
    compile_mcmc_plan,
    count_transparent,
    plan_mcmc_refinement,
    plan_mcmc_refinement_on_device,
)
from ..densify._ops_split import lay_out_refinement
from ..densify._padding import _INVISIBLE, resized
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
    return config.strategy.refines_at(step) or _only_prunes(config, step)


def _only_prunes(config: TrainConfig, step: int) -> bool:
    """Whether the strategy removes Gaussians after step ``step``, but adds none."""
    return isinstance(config.strategy, DefaultStrategy) and config.strategy.prunes_at(step)


class _Plan(NamedTuple):
    """A refinement of padded arrays with ``DefaultStrategy`` or ``FastStrategy``.

    Attributes:
        counts: Numbers of Gaussians that are duplicated, split and removed.
        change: The new rows if the capacity stays the same.
        with_capacity: Function that returns the new rows for another capacity.
    """

    counts: Array
    change: PaddedChange
    with_capacity: Callable[[int], PaddedChange]


def start_refinement(
    config: TrainConfig,
    step: int,
    arrays: Arrays,
    stats: DefaultStats,
    n: int,
    keys: KeySequence,
    *,
    scene_scale: float,
) -> _Plan | Array | None:
    """Send the work of :func:`refine` that does not change the arrays to the device.

    The host then has to wait until it knows the new number of Gaussians. So that the device is not
    idle meanwhile, it should get other work between the two functions.
    """
    strategy = config.strategy
    if not config.use_bucketing or not refines_at(config, step):
        return None
    if isinstance(strategy, MCMCStrategy):
        return count_transparent(arrays.params["opacities"], n, strategy.min_opacity)
    return _plan(strategy, step, arrays, stats, n, keys.next(), scene_scale)


def _plan(
    strategy: DefaultStrategy | FastStrategy,
    step: int,
    arrays: Arrays,
    stats: DefaultStats,
    n: int,
    key: Array,
    scene_scale: float,
) -> _Plan:
    if isinstance(strategy, FastStrategy):
        limits = fast_limits(strategy, step, n)
        moments = arrays.exp_avg_sqs["opacities"]
        code, counts = decide_fast_refinement(
            arrays.params, moments, stats.grad2d, stats.count, n, limits
        )
        with_capacity = functools.partial(
            lay_out_refinement,
            arrays.params,
            code,
            key,
            keeps_moments=limits.num_pruned == 0,
            along_axis=True,
        )
        return _Plan(counts, with_capacity(arrays.capacity), with_capacity)
    statistics, thresholds = _statistics_and_limits(strategy, step, arrays, stats, scene_scale)
    revised = strategy.revised_opacity
    code, counts = decide_refinement(
        arrays.params, *statistics, n, thresholds, revised_opacity=revised
    )
    with_capacity = functools.partial(
        lay_out_refinement, arrays.params, code, key, revised_opacity=revised
    )
    return _Plan(counts, with_capacity(arrays.capacity), with_capacity)


def _statistics_and_limits(
    strategy: DefaultStrategy, step: int, arrays: Arrays, stats: DefaultStats, scene_scale: float
) -> tuple[tuple[Array, Array, Array | None], RefinementLimits]:
    """Summed gradients, numbers of views, largest radii, and thresholds of a refinement."""
    grad2d, count = stats.grad2d, stats.count
    if strategy.prunes_at(step):
        device = array_device(arrays.params["means"])
        grad2d = count = jnp.zeros(arrays.capacity, dtype=jnp.float32, device=device)
    radii = stats.radii if step < strategy.refine_scale2d_stop_iter else None
    limits = refinement_limits(strategy, step, scene_scale, stats.num_initial)
    return (grad2d, count, radii), limits


def refine(
    config: TrainConfig,
    step: int,
    arrays: Arrays,
    stats: DefaultStats,
    n: int,
    keys: KeySequence,
    plan: _Plan | Array | None,
    *,
    scene_scale: float,
    means_lr: float,
    planned_capacity: int = 0,
    sorted_at: int = -1,
) -> tuple[DefaultStats, int, int]:
    """Change the Gaussians as the strategy asks for after step ``step``.

    ``plan`` is the result of :func:`start_refinement`. Arrays that are full get
    ``planned_capacity`` rows if that is enough. Returns the new statistics, the new number of
    Gaussians, and the step after which they were last sorted, which was ``sorted_at`` before.
    """
    strategy = config.strategy
    if isinstance(strategy, MCMCStrategy):
        if strategy.refines_at(step):
            n = _refine_mcmc(
                config, strategy, step, arrays, n, keys, plan, means_lr, planned_capacity
            )
        return stats, n, sorted_at
    if refines_at(config, step):
        only_prunes = _only_prunes(config, step)
        if isinstance(plan, _Plan):
            num_copied, num_split, num_removed = np.asarray(plan.counts).tolist()
            n += num_copied + num_split - num_removed
            # A smaller capacity would soon have to grow again, except when only pruning.
            previous = 0 if only_prunes else arrays.capacity
            capacity = _next_capacity(config, n, previous, planned_capacity)
            if num_copied or num_split or num_removed or capacity != arrays.capacity:
                change = plan.change
                if capacity != arrays.capacity:
                    change = plan.with_capacity(capacity)
                if sorts_at(config, step, arrays, n, sorted_at, refined=True):
                    # In the same pass over the arrays
                    change, sorted_at = in_morton_order(change, n), step
                _gather(arrays, change)
        else:
            n = _refine_with_numpy(strategy, step, arrays, stats, n, keys.next(), scene_scale)
        if not only_prunes:
            device = array_device(arrays.params["means"])
            stats = empty_stats(config, step, arrays.capacity, device, stats.num_initial)
    if isinstance(strategy, DefaultStrategy) and strategy.resets_at(step):
        if config.opacities_lr > 0:
            _lower_opacities(arrays, strategy, n)
    return stats, n, sorted_at


def _refine_with_numpy(
    strategy: DefaultStrategy | FastStrategy,
    step: int,
    arrays: Arrays,
    stats: DefaultStats,
    n: int,
    key: Array,
    scene_scale: float,
) -> int:
    params = from_dict(arrays.params)
    if isinstance(strategy, FastStrategy):
        limits = fast_limits(strategy, step, n)
        moments = arrays.exp_avg_sqs["opacities"]
        change = plan_fast_refinement(params, moments, stats.grad2d, stats.count, limits)
    else:
        statistics, thresholds = _statistics_and_limits(strategy, step, arrays, stats, scene_scale)
        revised = strategy.revised_opacity
        change = plan_refinement(params, *statistics, thresholds, key, revised_opacity=revised)
    if change is None:
        return n
    _take_rows(arrays, change)
    return change.parents.size


def _lower_opacities(arrays: Arrays, strategy: DefaultStrategy, n: int) -> None:
    params, *moments, _ = arrays
    params["opacities"] = _gpu_reset_bucket_opacity(
        params["opacities"], jnp.asarray(n, dtype=jnp.int32), max_logit(2.0 * strategy.prune_opa)
    )
    specs = [(group["opacities"].shape, group["opacities"].dtype) for group in moments]
    new = zeros(array_device(params["means"]), *specs)
    for group, x in zip(moments, new, strict=True):
        group["opacities"] = x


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
    counts: Any,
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
            counts,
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
    """Compile :func:`sort`, and what :func:`refine` does when the arrays get ``capacity`` rows.

    For ``compile_soon``. ``arrays``, ``stats`` and ``key`` consist of ``jax.ShapeDtypeStruct``,
    and those of the new arrays replace those in ``arrays``.
    """
    sort(arrays, stats, n)  # A training needs it first.
    params, strategy, keys = arrays.params, config.strategy, KeySequence(key)
    if isinstance(strategy, MCMCStrategy):
        count_transparent(params["opacities"], n, strategy.min_opacity)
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
        if isinstance(strategy, FastStrategy) and strategy.final_prune_iter is not None:
            # The last prune uses a separate program after gradient statistics end.
            limits = fast_limits(strategy, strategy.final_prune_iter, n)
            decide_fast_refinement(
                params, arrays.exp_avg_sqs["opacities"], stats.grad2d, stats.count, n, limits
            )
        plan = _plan(strategy, step, arrays, stats, n, keys.next(), scene_scale)
        _gather(arrays, in_morton_order(plan.with_capacity(capacity), n))
        if isinstance(strategy, DefaultStrategy):
            _lower_opacities(arrays, strategy, n)


def _gather(arrays: Arrays, change: PaddedChange) -> None:
    """Carry out ``change`` in a few passes, so that the device never holds the model twice."""
    arrays.params.update(change.values)
    names = [
        (i, name)
        for i, group in enumerate(arrays)
        for name in group
        if group is not arrays.params or name not in change.values
    ]
    # The arrays of the higher spherical harmonics are as large as all others together.
    large = [(i, name) for i, name in names if name == "shN" and arrays[i][name].size > 0]
    change = change._replace(values={})
    for selected in ([x for x in names if x not in large], *([x] for x in large)):
        old = Arrays({}, {}, {}, {})
        for i, name in selected:
            old[i][name] = arrays[i].pop(name)
        for group, new in zip(arrays, _rows_of(old, change), strict=True):
            group.update(new)


@jit
def _rows_of(arrays: Arrays, change: PaddedChange) -> Arrays:
    """The arrays after ``change``, except for its ``values``."""

    def taken(x: Array, rows: Array, is_used: Array, unused: Any = 0.0) -> Array:
        mask = is_used.reshape(-1, *(1,) * (x.ndim - 1))
        return jnp.where(mask, x[rows], jnp.asarray(unused, dtype=x.dtype))

    params = {
        name: taken(x, change.param_rows, change.valid, _INVISIBLE.get(FIELDS[name], 0.0))
        for name, x in arrays.params.items()
    }
    exp_avgs, exp_avg_sqs = (
        {name: taken(x, change.moment_rows, change.keep_moments) for name, x in group.items()}
        for group in (arrays.exp_avgs, arrays.exp_avg_sqs)
    )
    extras = {name: taken(x, change.param_rows, change.valid) for name, x in arrays.extras.items()}
    return Arrays(params, exp_avgs, exp_avg_sqs, extras)


def _overwrite(arrays: Arrays, change: InPlaceChange) -> None:
    arrays.params.update(change.values)
    params = {name: x for name, x in arrays.params.items() if name not in change.values}
    new = arrays._replace(params=params)
    for rows in change.copies:
        new = _overwritten(new, *rows)
    for group, x in zip(arrays, new, strict=True):
        group.update(x)


@functools.partial(jit, donate_argnums=(0,))
def _overwritten(arrays: Arrays, rows: Array, sources: Array, restarted: Array) -> Arrays:
    """Copy ``sources`` to ``rows``, and set the moments of the rows ``restarted`` to zero."""

    def copied(x: Array) -> Array:
        return x.at[rows].set(x.at[sources].get(mode="clip"), mode="drop")

    def moment(x: Array) -> Array:
        return x.at[restarted].set(jnp.zeros((), dtype=x.dtype), mode="drop")

    params, extras = jax.tree.map(copied, (arrays.params, arrays.extras))
    exp_avgs, exp_avg_sqs = jax.tree.map(moment, (arrays.exp_avgs, arrays.exp_avg_sqs))
    return Arrays(params, exp_avgs, exp_avg_sqs, extras)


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
    if not config.use_bucketing or n < 65_536:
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
    # Those that are not in use have a single element.
    used = {
        name: x
        for name in ("grad2d", "count", "radii")
        if (x := getattr(stats, name)) is not None and x.shape[0] == arrays.capacity
    }
    new, order = _sorted(arrays, jnp.asarray(n, dtype=jnp.int32))
    for group, x in zip(arrays, new, strict=True):
        group.update(x)
    return stats.replace(**_rows(used, order)) if used else stats


@functools.partial(jit, donate_argnums=(0,))
def _sorted(arrays: Arrays, n: Array) -> tuple[Arrays, Array]:
    """``arrays`` after :func:`sort`, in the memory of the old ones, and the old rows."""
    order = morton_order(arrays.params["means"], n)
    return jax.tree.map(lambda x: x[order], arrays), order


@jit
def _rows(arrays: dict[str, Array], rows: Array) -> dict[str, Array]:
    return jax.tree.map(lambda x: x[rows], arrays)
