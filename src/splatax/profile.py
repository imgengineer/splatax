# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Timers, and capture and replay of the inputs of :func:`~splatax.render`."""

from __future__ import annotations

import argparse
import dataclasses
import functools
import inspect
import os
import pickle
import warnings
from collections.abc import Callable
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
    base_dir = Path(os.environ.get("SPLATAX_CAPTURE_DIR", "."))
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


def main(argv: list[str] | None = None) -> None:
    """Time calls of :func:`~splatax.render` whose inputs :func:`capture_inputs` saved."""
    from .gaussians import ActivatedGaussians
    from .rendering import RenderOutput, render

    parser = argparse.ArgumentParser(
        description="Repeat a call of splatax.render saved with SPLATAX_CAPTURE_RENDER and time it."
    )
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--iterations", type=int, default=20)
    parser.add_argument(
        "--grad",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also compute the gradients of the Gaussians",
    )
    parser.add_argument("--describe", action="store_true", help="only show the inputs")
    args = parser.parse_args(argv)

    with args.input.open("rb") as f:
        inputs = pickle.load(f)
    config = inputs.pop("config")
    if args.describe:
        for path, x in jax.tree_util.tree_leaves_with_path(inputs):
            print(f"  {jax.tree_util.keystr(path)}: {jnp.shape(x)} {jnp.result_type(x)}")
        print(f"  {config}")
        return

    gaussians = inputs.pop("gaussians")
    # Reserve the memory that the capture needs, as the compiled steps of a training do.
    if config.max_intersections is None:
        required = render(gaussians, config=config, **inputs).required_intersections
        config = dataclasses.replace(config, max_intersections=int(required))

    def images(g: ActivatedGaussians) -> RenderOutput:
        return render(g, config=config, **inputs)

    def loss(g: ActivatedGaussians) -> jax.Array:
        out = images(g)
        return jnp.stack(
            [jnp.sum(x) for x in (out.rgb, out.depth, out.extras) if x is not None]
        ).sum()

    run = jax.jit(jax.value_and_grad(loss) if args.grad else images)
    gaussians = jax.tree.map(jnp.asarray, gaussians)
    for _ in range(max(args.warmup, 1)):
        jax.block_until_ready(run(gaussians))
    start = perf_counter()
    for i in range(args.iterations):
        with jax.profiler.StepTraceAnnotation("iteration", step_num=i):
            jax.block_until_ready(run(gaussians))
    elapsed = (perf_counter() - start) * 1000.0 / max(args.iterations, 1)
    print(f"Mean latency over {args.iterations} iterations (grad={args.grad}): {elapsed:.3f} ms")


__all__ = ["capture_inputs", "main", "profiler", "timeit"]
