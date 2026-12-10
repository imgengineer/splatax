# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight profiling/tracing ranges matching gsplat.trace."""

from __future__ import annotations

from collections.abc import Callable
from contextlib import AbstractContextManager, ContextDecorator, nullcontext
from typing import Any, TypeVar

import jax

_F = TypeVar("_F", bound=Callable[..., Any])

try:
    import nvtx as _nvtx  # type: ignore[import-not-found]
except ImportError:
    _nvtx = None


def trace_push(name: str, **kwargs: Any) -> None:
    """Open an NVTX range named ``name``, without a ``jax.named_scope``.

    The range is opened only when the optional ``nvtx`` package is installed and reports itself
    as enabled; otherwise the call does nothing. Extra keyword arguments are accepted and
    ignored. Close the range with :func:`trace_pop`.
    """
    if _nvtx is not None and getattr(_nvtx, "enabled", lambda: False)():
        _nvtx.push_range(name)


def trace_pop() -> None:
    """Close the innermost open NVTX range.

    Does nothing unless the optional ``nvtx`` package is installed and reports itself as enabled.
    """
    if _nvtx is not None and getattr(_nvtx, "enabled", lambda: False)():
        _nvtx.pop_range()


class _Trace(ContextDecorator):
    def __init__(self, name: str, **kwargs: Any):
        self.name = name
        self.kwargs = kwargs
        self._scope: Any = None

    def __enter__(self) -> None:
        trace_push(self.name, **self.kwargs)
        self._scope = jax.named_scope(self.name)
        self._scope.__enter__()

    def __exit__(self, exc_type, exc, tb) -> None:
        try:
            if self._scope is not None:
                self._scope.__exit__(exc_type, exc, tb)
        finally:
            trace_pop()


def trace_range(name: str, **kwargs: Any) -> AbstractContextManager[None]:
    """Return a context manager that marks a code region for profilers.

    Inside the region, ``jax.named_scope(name)`` is active and, as with :func:`trace_push`, an
    NVTX range named ``name`` is open when ``nvtx`` is installed and enabled. An empty ``name``
    gives a context manager that does nothing. Extra keyword arguments are accepted and ignored.
    """
    if not name:
        return nullcontext()
    return _Trace(name, **kwargs)


def trace_function(name: str, **kwargs: Any) -> Callable[[_F], _F]:
    """Return a decorator that marks every call of the decorated function for profilers.

    Each call runs inside ``jax.named_scope(name)`` and, when ``nvtx`` is installed and enabled,
    inside an NVTX range named ``name``, as with :func:`trace_range`. Extra keyword arguments
    are accepted and ignored.
    """
    return _Trace(name, **kwargs)  # type: ignore[return-value]


__all__ = ["trace_function", "trace_pop", "trace_push", "trace_range"]
