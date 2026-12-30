# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compiled calls with memory for (tile, Gaussian) pairs, whose number depends on the inputs."""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Hashable
from typing import Any

import jax
from jax import Array

from .._src.backend import get_backend
from .._src.compilation import compile_in_threads, jit
from .._src.kernel_utils import _check_isects, round_up_isects
from .._src.numerics import NO_AUTOTUNING, REPRODUCIBLE
from ._config import RenderConfig

# Settings with enough memory, for further calls with the same settings and shapes.
_configs: dict[Hashable, RenderConfig] = {}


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
    options = REPRODUCIBLE if deterministic else NO_AUTOTUNING
    return jit(call, static_argnames=("config", "static", "backend"), compiler_options=options)


def _with_room(config: RenderConfig, required: Array | int) -> RenderConfig:
    """Reserve memory for half as many pairs again, enough for almost all other views of a scene."""
    capacity = round_up_isects(max(_check_isects(int(required)) * 3 // 2, 4096))
    return dataclasses.replace(config, max_intersections=capacity)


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
            ``required_intersections``. It also checks its arguments, which therefore happens
            only when it is compiled.
        inputs: Pytree of arrays.
        config: Settings, whose ``max_intersections`` is replaced if it is ``None``.
        static: Further static arguments of ``render``.
    """
    # Values under differentiation alone are known, and stop_gradient gives access to them. Inside
    # jax.jit, it returns tracers even for constants. Testing only one array for that saves time.
    leaves, treedef = jax.tree.flatten(inputs)
    known = [
        jax.lax.stop_gradient(x) if i == 0 or isinstance(x, jax.core.Tracer) else x
        for i, x in enumerate(leaves)
    ]
    if any(isinstance(x, jax.core.Tracer) for x in known):
        return render(inputs, config, *static)
    backend = get_backend()
    compiled = _compiled(render, deterministic=config.deterministic)
    if config.max_intersections is not None:
        return compiled(inputs, config, static, backend)

    key = (render, config, static, backend, treedef, *map(jax.typeof, known))
    enough = _configs.get(key)
    is_new = enough is None
    if enough is None:
        one_pair = dataclasses.replace(config, max_intersections=1)
        count = _compiled(render, count=True)
        arguments = jax.tree.unflatten(treedef, known), one_pair, static, backend
        compile_in_threads(count, *arguments)
        enough = _configs[key] = _with_room(config, count(*arguments))
    # Under differentiation, JAX compiles other programs.
    has_tracers = any(isinstance(x, jax.core.Tracer) for x in leaves)
    while True:
        if is_new and not has_tracers:
            compile_in_threads(compiled, inputs, enough, static, backend)
        out = compiled(inputs, enough, static, backend)
        if not bool(out.overflow):
            return out
        enough, is_new = _with_room(config, out.required_intersections), True
        _configs[key] = enough


def compile_render(
    render: Callable[..., Any],
    inputs: Any,
    config: RenderConfig,
    required: int,
    *static: Hashable,
) -> Any:
    """Compile :func:`render_compiled` for views with about ``required`` pairs.

    For the threads of ``compile_soon``. ``inputs`` consists of ``jax.ShapeDtypeStruct``. Returns
    those of the results.
    """
    leaves, treedef = jax.tree.flatten(inputs)
    backend = get_backend()
    key = (render, config, static, backend, treedef, *map(jax.typeof, leaves))
    enough = _configs.setdefault(key, _with_room(config, required))
    compiled = _compiled(render, deterministic=config.deterministic)
    return compiled(inputs, enough, static, backend)


__all__ = ["compile_render", "render_compiled"]
