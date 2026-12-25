# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compiled calls with memory for (tile, Gaussian) pairs, whose number depends on the inputs."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Hashable
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .._src.backend import get_backend
from .._src.kernel_utils import _check_isects
from ._config import RenderConfig

_capacities: dict[Hashable, int] = {}


@functools.cache
def _compiled(fn: Callable[..., Any]) -> Callable[..., Any]:
    def call(inputs: Any, config: RenderConfig, static: tuple[Hashable, ...], backend: str) -> Any:
        del backend  # Part of the cache key, because it is chosen while tracing.
        return fn(inputs, config, *static)

    call.__name__ = fn.__name__.strip("_")
    return jax.jit(call, static_argnums=(1, 2, 3))


def _round_up(required: int) -> int:
    """Power of two, so that views with similar counts share a compiled function."""
    return 1 << max(_check_isects(required) - 1, 4095).bit_length()


def render_compiled(
    render: Callable[..., Any],
    count: Callable[..., Array],
    inputs: Any,
    config: RenderConfig,
    *static: Hashable,
) -> Any:
    """``render(inputs, config, *static)``, compiled and with room for all pairs.

    Inside ``jax.jit``, where values are unknown, this is a plain call. Otherwise ``count`` gives
    the number of pairs of the first call, and a call that drops pairs is repeated with more
    memory. The memory found is used for further calls with the same settings and shapes. Raises
    ``ValueError`` for more pairs than any buffer can hold.

    Args:
        render: Returns an object with the attributes ``overflow`` and
            ``required_intersections``.
        count: Returns the number of pairs for the same arguments.
        inputs: Pytree of arrays.
        config: Settings, whose ``max_intersections`` is replaced if it is ``None``.
        static: Further static arguments of both functions.
    """
    # Values under differentiation alone are known, and stop_gradient gives access to them.
    known = jax.lax.stop_gradient(inputs)
    leaves, treedef = jax.tree.flatten(known)
    if any(isinstance(leaf, jax.core.Tracer) for leaf in leaves):
        return render(inputs, config, *static)
    backend = get_backend()
    compiled = _compiled(render)
    if config.max_intersections is not None:
        return compiled(inputs, config, static, backend)

    shapes = tuple((jnp.shape(leaf), jnp.result_type(leaf)) for leaf in leaves)
    key = (render, config, static, backend, treedef, shapes)
    capacity = _capacities.get(key)
    if capacity is None:
        one_pair = dataclasses.replace(config, max_intersections=1)
        required = _compiled(count)(known, one_pair, static, backend)
        if isinstance(required, jax.core.Tracer):  # Known inputs inside an enclosing jax.jit.
            return render(inputs, config, *static)
        capacity = _round_up(int(required))
    while True:
        enough = dataclasses.replace(config, max_intersections=capacity)
        out = compiled(inputs, enough, static, backend)
        if not bool(out.overflow):
            _capacities[key] = capacity
            return out
        capacity = _round_up(int(out.required_intersections))


__all__ = ["render_compiled"]
