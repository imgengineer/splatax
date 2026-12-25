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

from .._src.backend import get_backend
from .._src.kernel_utils import _check_isects, round_up_isects
from .._src.numerics import REPRODUCIBLE
from ._config import RenderConfig

_capacities: dict[Hashable, int] = {}


@functools.cache
def _compiled(
    render: Callable[..., Any], *, count: bool = False, deterministic: bool = False
) -> Callable[..., Any]:
    """``render``, or with ``count`` only its number of pairs, whose program contains no more."""

    def call(inputs: Any, config: RenderConfig, static: tuple[Hashable, ...], backend: str) -> Any:
        del backend  # Part of the cache key, because it is chosen while tracing.
        out = render(inputs, config, *static)
        return out.required_intersections if count else out

    call.__name__ = "count" if count else "render"
    options = REPRODUCIBLE if deterministic else None
    return jax.jit(call, static_argnums=(1, 2, 3), compiler_options=options)


def _capacity_for(required: int) -> int:
    """Memory for half as many pairs again, enough for almost all other views of a scene."""
    return round_up_isects(max(_check_isects(required) * 3 // 2, 4096))


def render_compiled(
    render: Callable[..., Any], inputs: Any, config: RenderConfig, *static: Hashable
) -> Any:
    """``render(inputs, config, *static)``, compiled and with room for all pairs.

    Inside ``jax.jit``, where values are unknown, this is a plain call. Otherwise the first call
    counts the pairs, and a call that drops pairs is repeated with more memory. The memory found
    is used for further calls with the same settings and shapes. Raises ``ValueError`` for more
    pairs than any buffer can hold.

    Args:
        render: Returns an object with the attributes ``overflow`` and
            ``required_intersections``.
        inputs: Pytree of arrays.
        config: Settings, whose ``max_intersections`` is replaced if it is ``None``.
        static: Further static arguments of ``render``.
    """
    # Values under differentiation alone are known, and stop_gradient gives access to them. Inside
    # jax.jit, it returns tracers even for constants.
    known = jax.lax.stop_gradient(inputs)
    leaves, treedef = jax.tree.flatten(known)
    if any(isinstance(leaf, jax.core.Tracer) for leaf in leaves):
        return render(inputs, config, *static)
    backend = get_backend()
    compiled = _compiled(render, deterministic=config.deterministic)
    if config.max_intersections is not None:
        return compiled(inputs, config, static, backend)

    shapes = tuple((jnp.shape(leaf), jnp.result_type(leaf)) for leaf in leaves)
    key = (render, config, static, backend, treedef, shapes)
    capacity = _capacities.get(key)
    if capacity is None:
        one_pair = dataclasses.replace(config, max_intersections=1)
        required = _compiled(render, count=True)(known, one_pair, static, backend)
        capacity = _capacity_for(int(required))
    while True:
        enough = dataclasses.replace(config, max_intersections=capacity)
        out = compiled(inputs, enough, static, backend)
        if not bool(out.overflow):
            _capacities[key] = capacity
            return out
        capacity = _capacity_for(int(out.required_intersections))


__all__ = ["render_compiled"]
