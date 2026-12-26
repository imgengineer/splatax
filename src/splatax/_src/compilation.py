# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Functions that other threads compile before they are needed."""

from __future__ import annotations

import contextlib
import functools
import inspect
import threading
from collections.abc import Callable, Hashable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .numerics import NO_AUTOTUNING

_thread = threading.local()
_jobs: dict[Hashable, Future[Any]] = {}


def jit(function: Callable[..., Any] | None = None, **options: Any) -> Callable[..., Any]:
    """``jax.jit``, but in the threads of :func:`compile_soon`, a call only compiles the function.

    It then takes ``jax.ShapeDtypeStruct`` instead of arrays and returns those of the results. A
    later call with such arrays finds the program, and waits for it if it is being compiled.
    ``compiler_options`` are ``NO_AUTOTUNING`` unless they are given. Static arguments need
    ``static_argnames``.
    """
    if function is None:
        return functools.partial(jit, **options)
    return _Jitted(function, {"compiler_options": NO_AUTOTUNING} | options)


class _Jitted:
    def __init__(self, function: Callable[..., Any], options: dict[str, Any]) -> None:
        functools.update_wrapper(self, function)
        self._jitted = jax.jit(function, **options)
        self._signature = inspect.signature(function)
        self._static_argnames = options.get("static_argnames", ())
        self._running: dict[Hashable, threading.Event] = {}
        self._was_called = False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        only_compiles = getattr(_thread, "only_compiles", False)
        if self._was_called and not self._running and not only_compiles:
            return self._jitted(*args, **kwargs)
        with self._no_other_thread_compiling(args, kwargs):
            if not only_compiles:
                self._was_called = True
                return self._jitted(*args, **kwargs)
            lowered = self._jitted.lower(*args, **kwargs)
            shardings = lowered.compile().output_shardings
        return jax.tree.map(
            lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s),
            lowered.out_info,
            shardings,
        )

    @contextlib.contextmanager
    def _no_other_thread_compiling(self, args: Any, kwargs: Any) -> Iterator[None]:
        """Let only one thread at a time work on the program for these arguments."""
        arguments = self._signature.bind(*args, **kwargs).arguments
        static = tuple(arguments[name] for name in self._static_argnames)
        arrays = [x for x in jax.tree.leaves((args, kwargs)) if hasattr(x, "shape")]
        program, done = (static, *((x.shape, x.dtype) for x in arrays)), threading.Event()
        while (other := self._running.setdefault(program, done)) is not done:
            other.wait()
        try:
            yield
        finally:
            del self._running[program]
            done.set()


def compile_soon(key: Hashable, function: Callable[..., Any], *args: Any) -> None:
    """Call ``function`` in another thread, where the functions of :func:`jit` only compile.

    Only the first call for each ``key`` does something. An error has no effect: it occurs again
    when the program is needed.
    """
    if key not in _jobs:
        while len(_jobs) >= 64:
            del _jobs[next(iter(_jobs))]
        _jobs[key] = _executor().submit(function, *args)


@functools.lru_cache(maxsize=1)
def _executor() -> ThreadPoolExecutor:
    def start() -> None:
        _thread.only_compiles = True

    return ThreadPoolExecutor(2, "splatax-compile", start)


def shapes(tree: Any, num_rows: int | None = None) -> Any:
    """The arrays of ``tree`` as ``jax.ShapeDtypeStruct``, with ``num_rows`` rows if it is given."""

    def shape(x: Any) -> jax.ShapeDtypeStruct:
        size = x.shape if num_rows is None else (num_rows, *x.shape[1:])
        # JAX compiles again for an array that is not committed to its device.
        is_committed = getattr(x, "committed", hasattr(x, "sharding"))
        return jax.ShapeDtypeStruct(size, x.dtype, sharding=x.sharding if is_committed else None)

    return jax.tree.map(shape, tree)


def zeros(device: jax.Device, *specs: tuple[tuple[int, ...], Any]) -> tuple[Array, ...]:
    """Arrays of zeros on ``device`` with these shapes and types, from one program."""
    return _zeros_on(device)(specs)


@functools.lru_cache(maxsize=16)
def _zeros_on(device: jax.Device) -> Callable[..., tuple[Array, ...]]:
    def zeros(specs: tuple[tuple[tuple[int, ...], Any], ...]) -> tuple[Array, ...]:
        return tuple(jnp.zeros(shape, dtype) for shape, dtype in specs)

    # The sharding commits them to the device, like the results of a training step.
    sharding = jax.sharding.make_single_device_sharding(device)
    return jit(zeros, static_argnames=("specs",), out_shardings=sharding)
