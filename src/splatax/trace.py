# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Lightweight profiling/tracing ranges matching gsplat.trace."""

from __future__ import annotations

from contextlib import ContextDecorator, nullcontext
from typing import Any, Callable, ContextManager, TypeVar

import jax

_F = TypeVar("_F", bound=Callable[..., Any])

try:
    import nvtx as _nvtx  # type: ignore[import-not-found]
except ImportError:
    _nvtx = None


def trace_push(name: str, **kwargs: Any) -> None:
    if _nvtx is not None and getattr(_nvtx, "enabled", lambda: False)():
        _nvtx.push_range(name)


def trace_pop() -> None:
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


def trace_range(name: str, **kwargs: Any) -> ContextManager[None]:
    if not name:
        return nullcontext()
    return _Trace(name, **kwargs)


def trace_function(name: str, **kwargs: Any) -> Callable[[_F], _F]:
    return _Trace(name, **kwargs)  # type: ignore[return-value]


__all__ = ["trace_push", "trace_pop", "trace_range", "trace_function"]
