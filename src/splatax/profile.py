# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Profiling, input capture, and replay utilities matching gsplat.profile."""

from __future__ import annotations

import argparse
import functools
import inspect
import os
import pickle
import warnings
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import numpy as np

_F = TypeVar("_F", bound=Callable[..., Any])

#: Accumulated wall-clock time in seconds for each :class:`~splatax.profile.timeit` name. Only
#: timers created while the ``TIMEIT`` environment variable is ``"1"`` add to it.
profiler: dict[str, float] = {}


@jax.jit
def _device_sync_op(x: jax.Array) -> jax.Array:
    return x + jnp.int32(1)


def _sync_device() -> None:
    """Block until prior queued JAX device computations and effects complete."""
    jax.effects_barrier()
    jax.block_until_ready(_device_sync_op(jnp.zeros((), dtype=jnp.int32)))


class timeit:
    """Synchronized JAX wall-clock timer (context manager & decorator) gated by TIMEIT=1."""

    def __init__(self, name: str = "unnamed"):
        self.name = name
        self.enabled = os.environ.get("TIMEIT", "0") == "1"
        self._start = 0.0

    def __enter__(self) -> timeit:
        if self.enabled:
            _sync_device()
            self._start = perf_counter()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        if self.enabled:
            _sync_device()
            elapsed = perf_counter() - self._start
            profiler[self.name] = profiler.get(self.name, 0.0) + elapsed

    def __call__(self, fn: _F) -> _F:
        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            if not self.enabled:
                return fn(*args, **kwargs)
            _sync_device()
            start = perf_counter()
            res = fn(*args, **kwargs)
            jax.block_until_ready(res)
            _sync_device()
            profiler[self.name] = profiler.get(self.name, 0.0) + (perf_counter() - start)
            return res

        return wrapped  # type: ignore[return-value]


def _parse_capture_spec(spec: str) -> list[tuple[Path, range]]:
    entries = []
    base_dir = Path(os.environ.get("GSPLAT_INPUT_CAPTURE_DIR", "."))
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        parts = item.split(":")
        if len(parts) < 2 or len(parts) > 4:
            raise ValueError(f"Invalid capture spec: {item!r}")
        raw_path = Path(parts[0])
        if not raw_path.suffix:
            raw_path = raw_path.with_suffix(".pkl")
        out_path = raw_path if raw_path.is_absolute() else base_dir / raw_path
        nums = [int(p) for p in parts[1:]]
        if len(nums) == 1:
            call_range = range(0, nums[0], 1)
        elif len(nums) == 2:
            call_range = range(nums[0], nums[1], 1)
        else:
            call_range = range(nums[0], nums[1], nums[2])
        entries.append((out_path, call_range))
    return entries


def capture_inputs(*, envvar: str) -> Callable[[_F], _F]:
    """Decorator that captures bound arguments to disk when `envvar` is set.

    The value of ``envvar`` is ``path:stop``, ``path:start:stop`` or ``path:start:stop:step``, or
    several of these separated by commas, and selects the calls to capture by their index. Calls
    inside ``jax.jit`` or ``jax.vmap`` have no values to save: they are skipped with a warning and
    not counted.
    """

    def decorator(fn: _F) -> _F:
        spec = os.environ.get(envvar, "").strip()
        if not spec:
            return fn
        entries = _parse_capture_spec(spec)
        sig = inspect.signature(fn)
        counter = [0]

        @functools.wraps(fn)
        def wrapped(*args, **kwargs):
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            # stop_gradient returns the concrete values of a call inside jax.grad.
            inputs = jax.tree.map(
                lambda x: jax.lax.stop_gradient(x) if isinstance(x, jax.Array) else x,
                dict(bound.arguments),
            )
            if any(isinstance(x, jax.core.Tracer) for x in jax.tree.leaves(inputs)):
                warnings.warn(
                    f"{envvar}: skipped a call of {fn.__name__} inside jax.jit or jax.vmap, where "
                    "the inputs have no values to save.",
                    stacklevel=2,
                )
                return fn(*args, **kwargs)
            idx = counter[0]
            counter[0] += 1
            for out_path, call_range in entries:
                if idx in call_range:
                    payload = jax.tree.map(
                        lambda x: np.asarray(x) if isinstance(x, jax.Array) else x, inputs
                    )
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    dest = out_path.with_name(
                        f"{out_path.stem}_p{os.getpid()}_{idx:06d}{out_path.suffix}"
                    )
                    with dest.open("wb") as f:
                        pickle.dump(payload, f)
            return fn(*args, **kwargs)

        return wrapped  # type: ignore[return-value]

    return decorator


@dataclass
class ProfileWorkload:
    """Description of one profiling workload: an operator and the inputs to replay it with.

    This is a plain data container; the replay command :func:`~splatax.profile.main` does not
    use it.

    Attributes:
        name: Name of the workload.
        operator_name: Name of the operator.
        operator: Callable to profile.
        replay_inputs: Arguments for ``operator``, keyed by parameter name.
        losses: Names of the losses included in the workload; empty by default.
        loss_contribution: Optional callable that computes a loss term from the output of
            ``operator``; ``None`` by default.
        expected_kernel_families: Names of the kernel families the workload is expected to
            launch; empty by default.
        notes: Free-form notes; empty by default.
    """

    name: str
    operator_name: str
    operator: Callable[..., Any]
    replay_inputs: dict[str, Any]
    losses: list[str] = field(default_factory=list)
    loss_contribution: Callable[[Any], Any] | None = None
    expected_kernel_families: list[str] = field(default_factory=list)
    notes: str = ""


def main(argv: list[str] | None = None) -> None:
    """Standalone replay profiler CLI matching `python -m gsplat.profile`."""
    from ._src.rendering.gaussians_2d import rasterization_2dgs
    from ._src.rendering.gaussians_3d import rasterization

    parser = argparse.ArgumentParser(description="Replay captured splatax/gsplat workloads.")
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument("--grad", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--jit", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--2dgs", dest="use_2dgs", action="store_true")
    parser.add_argument("--describe", action="store_true")
    args = parser.parse_args(argv)

    with args.input.open("rb") as f:
        raw = pickle.load(f)
    inputs = jax.tree.map(lambda x: jnp.asarray(x) if isinstance(x, np.ndarray) else x, raw)
    if args.describe:
        for k, v in inputs.items():
            shape = getattr(v, "shape", type(v).__name__)
            dtype = getattr(v, "dtype", "")
            print(f"  {k}: {shape} {dtype}")
        return

    op = rasterization_2dgs if args.use_2dgs else rasterization
    if args.jit:
        if inputs.get("packed"):
            print("Replaying with packed=False: packed=True cannot be compiled (see --no-jit).")
        inputs.update(packed=False, sparse_grad=False)

    array_keys = [
        k
        for k, v in inputs.items()
        if isinstance(v, jax.Array)
        or (isinstance(v, tuple) and all(isinstance(x, jax.Array) for x in v))  # (sh0, shN)
    ]
    static_kwargs = {k: v for k, v in inputs.items() if k not in array_keys}
    array_inputs = {k: inputs[k] for k in array_keys}
    grad_keys = [k for k in ("means", "quats", "scales", "opacities", "colors") if k in inputs]

    def _run_arrays(arr_dict: dict[str, jax.Array]):
        if args.grad:
            params = {k: arr_dict[k] for k in grad_keys if k in arr_dict}
            other = {k: v for k, v in arr_dict.items() if k not in params}

            def loss_fn(p):
                out = op(**static_kwargs, **other, **p)
                return jnp.sum(out[0])

            return jax.value_and_grad(loss_fn)(params)
        return op(**static_kwargs, **arr_dict)

    run_fn = jax.jit(_run_arrays) if args.jit else _run_arrays
    try:
        for _ in range(args.warmup):
            jax.block_until_ready(run_fn(array_inputs))
    except jax.errors.ConcretizationTypeError:
        args.jit = False
        run_fn = _run_arrays
        for _ in range(args.warmup):
            jax.block_until_ready(run_fn(array_inputs))

    start = perf_counter()
    for i in range(args.iterations):
        with jax.profiler.StepTraceAnnotation("iteration", step_num=i):
            jax.block_until_ready(run_fn(array_inputs))
    elapsed = (perf_counter() - start) * 1000.0 / max(args.iterations, 1)
    print(
        f"Mean latency over {args.iterations} iters (grad={args.grad}, jit={args.jit}): "
        f"{elapsed:.3f} ms"
    )


__all__ = ["ProfileWorkload", "capture_inputs", "main", "profiler", "timeit"]
