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
import sys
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
#: Compilations of the programs that these jobs have traced
_compilations: deque[Future[Any]] = deque(maxlen=64)
#: Results of the last steps that the training loop has sent to the device
_sent: deque[Array] = deque(maxlen=16)
#: Number of threads that trace, and the settings of the interpreter before: whether the garbage
#: collector runs, and the time after which a thread gives way to the others
_tracing: tuple[int, bool, float] = (0, True, 0.005)
_tracing_lock = threading.Lock()


def jit(function: Callable[..., Any] | None = None, **options: Any) -> Callable[..., Any]:
    """``jax.jit``, but in the thread of :func:`compile_soon`, a call only compiles the function.

    It then takes ``jax.ShapeDtypeStruct`` instead of arrays and returns those of the results,
    without waiting for the compilation, so that a job can go on with the next function. A later
    call with such arrays finds the program, and waits for it if it is being compiled.
    ``compiler_options`` are ``NO_AUTOTUNING`` unless they are given. Static arguments need
    ``static_argnames``. The arrays of such a call have to be on a single device.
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
        self._out_sharding = options.get("out_shardings")
        #: Programs that some thread traces or compiles
        self._running: dict[Hashable, threading.Event] = {}
        #: What the calls in the thread of :func:`compile_soon` have returned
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
        arrays = [x for x in leaves if hasattr(x, "shape") and hasattr(x, "dtype")]
        program = static, structure, *((x.shape, x.dtype) for x in arrays)
        done = threading.Event()
        while (other := self._running.setdefault(program, done)) is not done:
            if only_compiles and program in self._results:
                return self._results[program]
            other.wait()
        if only_compiles and program not in self._results:
            return self._compile(program, arrays, args, kwargs)
        try:
            if only_compiles:
                return self._results[program]
            self._was_called = True
            with _settings_for_tracing():
                return self._jitted(*args, **kwargs)
        finally:
            self._finish(program)

    def _compile(self, program: Hashable, arrays: list[Any], args: Any, kwargs: Any) -> Any:
        """Trace the function and let another thread compile it. Returns the shapes of the results."""
        try:
            sharding = self._out_sharding
            for x in arrays:
                if getattr(x, "sharding", None) is not None:
                    (device,) = x.sharding.device_set
                    sharding = jax.sharding.make_single_device_sharding(device)
                    break
            with _settings_for_tracing():
                lowered = self._jitted.lower(*args, **kwargs)
            self._results[program] = results = jax.tree.map(
                lambda x: jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=sharding),
                lowered.out_info,
            )
            compilation = _compilers().submit(_compiled, lowered)
        except BaseException:
            self._finish(program)
            raise
        _compilations.append(compilation)
        compilation.add_done_callback(lambda _: self._finish(program))
        return results

    def _finish(self, program: Hashable) -> None:
        """Let the threads go on that wait for ``program``."""
        self._running.pop(program).set()


@contextlib.contextmanager
def _settings_for_tracing() -> Iterator[None]:
    """Without the garbage collector of Python, and with short turns of the threads.

    Tracing makes so many objects that the collector would look at all those of the process several
    times. This takes about 0.1 s each time, in which no other thread can go on. And every time that
    another thread has released the lock of the interpreter, for example to read a file or to copy an
    array, it would wait 5 ms to get it back. A training would start one second later.
    """
    global _tracing
    with _tracing_lock:
        if _tracing[0] == 0:
            _tracing = 0, gc.isenabled(), sys.getswitchinterval()
            gc.disable()
            sys.setswitchinterval(1e-4)
        num, collects, interval = _tracing
        _tracing = num + 1, collects, interval
    try:
        yield
    finally:
        with _tracing_lock:
            _tracing = _tracing[0] - 1, collects, interval
            if _tracing[0] == 0:
                sys.setswitchinterval(interval)
                if collects:
                    gc.enable()


def step_sent(result: Array) -> None:
    """The training loop calls this with a result of each step, for :func:`let_loop_go_on`."""
    _sent.append(result)


def let_loop_go_on() -> None:
    """In the thread of :func:`compile_soon`, wait until the device has 16 steps to do.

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
    """Compile a function of :func:`jit` faster than its first call with these arguments would."""
    with _settings_for_tracing():
        lowered = jitted._jitted.lower(*args)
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


@functools.lru_cache(maxsize=1)
def _compilers() -> ThreadPoolExecutor:
    # The kernels of a program get threads of their own. More programs at a time delay the first one.
    return ThreadPoolExecutor(2, "splatax-xla")


def compile_soon(key: Hashable, function: Callable[..., Any], *args: Any) -> None:
    """Call ``function`` in another thread, where the functions of :func:`jit` only compile.

    It traces one function after the other, so the programs that are needed first should come first.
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

    # Only one thread can run Python at a time, and others leave less time for the training loop.
    return ThreadPoolExecutor(1, "splatax-compile", start)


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
