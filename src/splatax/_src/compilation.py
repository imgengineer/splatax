# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Functions that other threads compile before they are needed."""

from __future__ import annotations

import contextlib
import functools
import gc
import inspect
import io
import os
import threading
import time
from collections import deque
from collections.abc import Callable, Hashable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.extend.backend import get_backend
from jaxlib import xla_client
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import func

from .numerics import NO_AUTOTUNING

#: Compiler option for programs whose kernels can run at the same time. In a CUDA graph, each kernel
#: otherwise waits for the one before. With it, a kernel waits for those that write what it reads,
#: and for those that have used its memory before.
CONCURRENT = {"xla_gpu_command_buffer_scheduling_mode": "CONCURRENT"}

_thread = threading.local()
_jobs: dict[Hashable, Future[Any]] = {}
#: For the threads of :func:`compile_soon`. Only one thread can run Python at a time, and each one
#: that traces leaves less time for the training loop.
_tracing = threading.Lock()
#: Results of the last steps that the training loop has sent to the device
_sent: deque[Array] = deque(maxlen=16)
#: Number of threads that compile, and whether the garbage collector ran before.
_compiling = [0, False]
_compiling_lock = threading.Lock()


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
        #: What the calls in the threads of :func:`compile_soon` have returned
        self._results: dict[Hashable, Any] = {}
        self._was_called = False

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        only_compiles = getattr(_thread, "only_compiles", False)
        if self._was_called and not self._running and not only_compiles:
            return self._jitted(*args, **kwargs)
        arguments = self._signature.bind(*args, **kwargs).arguments
        static = tuple(arguments[name] for name in self._static_argnames)
        leaves, structure = jax.tree.flatten((args, kwargs))
        # Static arguments can contain types, which have only one of the two.
        arrays = [(x.shape, x.dtype) for x in leaves if hasattr(x, "shape") and hasattr(x, "dtype")]
        program = static, structure, *arrays
        with self._no_other_thread_compiling(program):
            if only_compiles:
                if program not in self._results:
                    self._results[program] = self._compile(args, kwargs)
                return self._results[program]
            self._was_called = True
            with _paused_collector():
                return self._jitted(*args, **kwargs)

    def _compile(self, args: Any, kwargs: Any) -> Any:
        with _tracing, _paused_collector():
            lowered = self._jitted.lower(*args, **kwargs)
        return jax.tree.map(
            lambda x, s: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=s),
            lowered.out_info,
            _compiled(lowered).output_shardings,
        )

    @contextlib.contextmanager
    def _no_other_thread_compiling(self, program: Hashable) -> Iterator[None]:
        """Let only one thread at a time work on ``program``, until it is compiled."""
        done = threading.Event()
        while program not in self._results:
            if (other := self._running.setdefault(program, done)) is done:
                break
            other.wait()
        try:
            yield
        finally:
            if self._running.get(program) is done:
                del self._running[program]
                done.set()


@contextlib.contextmanager
def _paused_collector() -> Iterator[None]:
    """Without the garbage collector of Python.

    Tracing makes so many objects that the collector would look at all those of the process several
    times. This takes about 0.1 s each time, in which no other thread can go on.
    """
    with _compiling_lock:
        if _compiling[0] == 0:
            _compiling[1] = gc.isenabled()
            gc.disable()
        _compiling[0] += 1
    try:
        yield
    finally:
        with _compiling_lock:
            _compiling[0] -= 1
            if _compiling[0] == 0 and _compiling[1]:
                gc.enable()


def step_sent(result: Array) -> None:
    """The training loop calls this with a result of each step, for :func:`let_loop_go_on`."""
    _sent.append(result)


def let_loop_go_on() -> None:
    """In the threads of :func:`compile_soon`, wait until the device has 16 steps to do.

    Calls into JAX release the lock of the interpreter, some 30 times in each step of the training
    loop. A thread that traces then keeps it for up to 5 ms, longer than the device takes for several
    steps, and the device runs out of work. So the Pallas kernels call this while they are traced.
    """
    if not getattr(_thread, "only_compiles", False):
        return
    for _ in range(100):
        if not _sent or not _sent[0].is_ready():
            return
        time.sleep(5e-4)
    _sent.clear()  # The loop does something else.


def compile_in_threads(jitted: Any, *args: Any) -> None:
    """Compile a function of ``jax.jit`` faster than its first call with these arguments would."""
    with _paused_collector():
        lowered = jitted.lower(*args)
    _compiled(lowered)


def _compiled(lowered: jax.stages.Lowered) -> jax.stages.Compiled:
    """``lowered.compile()``, while other threads compile the Pallas kernels of the program.

    XLA compiles the kernels of a program one after the other, which takes most of its time, but it
    looks each of them up in a table of all kernels that the process has compiled.
    """
    jobs = [_kernel_executor().submit(_compile_module, x) for x in _kernel_modules(lowered)]
    try:
        return lowered.compile()
    finally:
        for job in jobs:  # The program may come from the persistent cache.
            job.cancel()


def _kernel_modules(lowered: jax.stages.Lowered) -> list[bytes]:
    """A program for each of the Pallas kernels in ``lowered``, the last kernel first.

    XLA starts with the first ones itself.
    """
    module, modules = lowered.compiler_ir("stablehlo"), {}
    for op in _operations(module.operation):
        names = op.attributes
        if op.name != "stablehlo.custom_call" or "mosaic_gpu" not in str(names["call_target_name"]):
            continue
        inputs, results = ([x.type for x in values] for values in (op.operands, op.results))
        with module.context, ir.Location.unknown():
            program = ir.Module.create()
            with ir.InsertionPoint(program.body):
                main = func.FuncOp("main", (inputs, results), visibility="public")
            with ir.InsertionPoint(main.add_entry_block()):
                attributes = {name: names[name] for name in names}
                kernel = ir.Operation.create(
                    op.name,
                    results=results,
                    operands=list(main.entry_block.arguments),
                    attributes=attributes,
                )
                func.ReturnOp(kernel.results)
            code = io.BytesIO()
            program.operation.write_bytecode(code)
        modules[str(names["mhlo.backend_config"]["kernel_hash"])] = code.getvalue()
    return list(modules.values())[::-1]


def _operations(op: Any) -> Iterator[Any]:
    for region in op.regions:
        for block in region:
            for inner in block:
                yield inner.operation
                yield from _operations(inner.operation)


def _compile_module(code: bytes) -> None:
    client = get_backend()
    devices = xla_client.DeviceList(tuple(client.local_devices()[:1]))
    client.compile_and_load(code, devices, xla_client.CompileOptions())


@functools.lru_cache(maxsize=1)
def _kernel_executor() -> ThreadPoolExecutor:
    # More than 16 threads do not make it faster.
    return ThreadPoolExecutor(min(max((os.cpu_count() or 1) // 2, 1), 16), "splatax-kernels")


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
