# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the compilation in other threads, before the training needs a program."""

from __future__ import annotations

import dataclasses
import functools
import gc
import re
import sys
import threading
import time
from collections import deque
from collections.abc import Iterator
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from _pallas_helpers import ALL_BACKENDS as _BACKENDS, _backend_env
from _training import finish_compilations, seen_from, small_scene, state_arrays
from splatax import RenderConfig, render
from splatax._src import compilation
from splatax._src.compilation import compile_soon, jit, shapes, zeros
from splatax.data import ColmapCamera, Frame, pinned_host_sharding
from splatax.densify import DefaultStrategy, FastStrategy, MCMCStrategy, bucket_capacity
from splatax.train import (
    Batch,
    TrainConfig,
    TrainState,
    _ahead,
    _loop,
    create_state,
    train_and_evaluate,
    train_step,
)
from splatax.train._config import learning_rates, means_learning_rate, random_seed
from splatax.train._inputs import numbers_shapes, step_numbers
from splatax.train._pairs import PairBuffer, PairLimits, check_pairs, expected_size
from splatax.train._refine import Arrays, _next_capacity, refines_at, sort
from splatax.train._state import empty_stats, first_capacity, to_dict, training_capacity
from splatax.train._step import StepSpec

_BACKENDS_AND_IMAGES = [
    *_BACKENDS,
    pytest.param("pallas-host", marks=[pytest.mark.gpu, pytest.mark.pallas]),
]


def _batch_for(batch: Batch, backend: str) -> tuple[Batch, str]:
    """``batch`` with its images where the training expects them, and the name of the back end."""
    if backend != "pallas-host":
        return batch, backend
    images = jax.device_put(batch.target_rgb, pinned_host_sharding()[0])
    return batch._replace(target_rgb=images), "pallas"


@pytest.fixture
def compiled_here() -> Iterator[list[str]]:
    """Names of the functions that the thread of the test compiles."""
    names, thread = [], threading.get_ident()

    def listener(event: str, duration: float, **kwargs: str) -> None:
        is_here = threading.get_ident() == thread
        if is_here and event == "/jax/core/compile/backend_compile_duration":
            names.append(kwargs["fun_name"])

    jax.monitoring.register_event_duration_secs_listener(listener)
    yield names
    jax.monitoring.unregister_event_duration_listener(listener)


@pytest.fixture(autouse=True)
def no_earlier_jobs(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(compilation, "_jobs", {})
    compilation._compilations.clear()


def _wait_for_other_threads() -> None:
    finish_compilations()
    jobs = (*compilation._jobs.values(), *compilation._compilations)
    assert not [job for job in jobs if job.exception() is not None]


def test_functions_find_the_programs_of_other_threads(compiled_here):
    @jit
    def split(key):
        return tuple(jax.random.split(key))

    @functools.partial(jit, static_argnames=("m",))
    def chosen(tree, key, n, limits, *, m):
        rows = jax.random.permutation(key, tree["x"].shape[0])[:m]
        return {"x": tree["x"][rows] * n + limits[0]}, rows

    @functools.partial(jit, donate_argnums=(0,))
    def doubled(tree):
        return jax.tree.map(lambda x: 2 * x, tree)

    def both(key, tree, n):
        key, rest = split(key)
        tree, rows = chosen(tree, key, n, (0.5, True), m=5)
        return rest, doubled(tree), rows

    device = jax.devices()[0]
    key = jax.device_put(jax.random.key(1), device)
    tree = {"x": jax.device_put(np.arange(12, dtype=np.float32).reshape(6, 2), device)}
    compile_soon(object(), both, *shapes((key, tree)), 3)
    job = next(reversed(compilation._jobs.values()))
    rest, result, rows = job.result()
    assert rest.dtype == key.dtype and rows.shape == (5,)
    assert (result["x"].shape, result["x"].dtype) == ((5, 2), jnp.float32)

    compiled_here.clear()
    _, result, rows = both(key, tree, 7)
    assert compiled_here == []
    # Another static argument is another program.
    chosen(tree, key, 3, (0.5, True), m=4)
    assert compiled_here == ["jit(chosen)"]
    np.testing.assert_allclose(result["x"][:, 0], 2 * (np.asarray(rows) * 2 * 7 + 0.5))


def test_a_call_waits_for_the_thread_that_compiles_the_same_program():
    threads, started = [], threading.Event()

    @jit
    def slow(x):
        threads.append(threading.current_thread().name)
        started.set()
        time.sleep(0.2)
        return x + 1

    compile_soon(object(), slow, jax.ShapeDtypeStruct((3,), jnp.float32))
    assert started.wait(30)
    np.testing.assert_array_equal(slow(jnp.zeros(3, jnp.float32)), 1.0)
    assert len(threads) == 1 and threads[0].startswith("splatax-compile")


def test_a_job_goes_on_while_its_programs_are_compiled(monkeypatch):
    compiling, finish = threading.Event(), threading.Event()

    def compiled(lowered):
        compiling.set()
        assert finish.wait(30)
        return lowered.compile()

    @jit
    def first(x):
        return x[:2]

    @jit
    def second(x):
        return x + 1

    def job(x):
        return second(first(x))

    monkeypatch.setattr(compilation, "_compiled", compiled)
    compile_soon(object(), job, jax.ShapeDtypeStruct((3,), jnp.float32))
    result = next(reversed(compilation._jobs.values())).result(30)
    assert result.shape == (2,) and compiling.wait(30)
    assert first._running and second._running
    finish.set()
    finish_compilations()
    assert not first._running and not second._running
    np.testing.assert_array_equal(job(jnp.zeros(3, jnp.float32)), [1.0, 1.0])


def test_programs_for_the_same_shapes_with_other_names():
    @jit
    def doubled(tree):
        return jax.tree.map(lambda x: 2 * x, tree)

    trees = [{name: jax.ShapeDtypeStruct((3,), jnp.float32)} for name in ("a", "b")]
    compile_soon(object(), lambda: [doubled(tree) for tree in trees])
    assert [list(tree) for tree in next(reversed(compilation._jobs.values())).result()] == [
        ["a"],
        ["b"],
    ]


def test_programs_that_are_known_do_not_wait():
    """The other thread traces in the order of the jobs, and each program once."""
    traced, tracing, finish = [], threading.Event(), threading.Event()

    @jit
    def function(x):
        traced.append(x.shape)
        if x.shape == (4,):
            tracing.set()
            assert finish.wait(30)
        return x + 1

    def compiled(n):
        compile_soon(object(), function, jax.ShapeDtypeStruct((n,), jnp.float32))
        return next(reversed(compilation._jobs.values()))

    assert compiled(3).result().shape == (3,)
    jobs = [compiled(n) for n in (4, 3, 5)]
    assert tracing.wait(30)
    np.testing.assert_array_equal(function(jnp.zeros(3, jnp.float32)), 1.0)
    assert not any(job.done() for job in jobs) and traced == [(3,), (4,)]
    finish.set()
    assert [job.result(30).shape for job in jobs] == [(4,), (3,), (5,)]
    assert traced == [(3,), (4,), (5,)]
    finish_compilations()
    assert not function._running


def test_other_threads_wait_until_the_device_has_work(monkeypatch):
    class Step:
        def __init__(self, done):
            self.is_ready = lambda: done

    def sleep(seconds):
        sleeps.append(seconds)
        if len(sleeps) == 3:
            for _ in range(16):
                compilation.step_sent(Step(done=False))

    def in_other_thread():
        compile_soon(object(), compilation.let_loop_go_on)
        next(reversed(compilation._jobs.values())).result()

    sleeps = []
    monkeypatch.setattr(compilation, "_sent", deque(maxlen=16))
    monkeypatch.setattr(compilation, "time", SimpleNamespace(sleep=sleep))
    in_other_thread()
    compilation.step_sent(Step(done=True))
    compilation.let_loop_go_on()
    assert not sleeps  # because there is no training loop, or this is its thread
    for _ in range(2):
        in_other_thread()
        assert len(sleeps) == 3
    # The loop can do something else instead of sending steps.
    compilation._sent[0] = Step(done=True)
    in_other_thread()
    assert len(sleeps) == 103 and not compilation._sent

    gaussians, batch = small_scene(8, sh_degree=3)
    state = create_state(gaussians, TrainConfig(max_steps=5), scene_scale=1.0)
    _, metrics = train_step(state, batch)
    assert compilation._sent[-1] is metrics.loss


def test_errors_of_other_threads_occur_again():
    @jit
    def wrong(x):
        raise ValueError("wrong shape")

    compile_soon(object(), wrong, jax.ShapeDtypeStruct((3,), jnp.float32))
    job = next(reversed(compilation._jobs.values()))
    assert isinstance(job.exception(), ValueError)
    with pytest.raises(ValueError, match="wrong shape"):
        wrong(jnp.zeros(3))


def test_settings_of_the_interpreter_while_a_function_is_traced():
    """The garbage collector pauses, and the threads take short turns."""
    ran, interval = [], sys.getswitchinterval()

    def compiled(fails=False):
        @jit
        def traced(x):
            ran.append((gc.isenabled(), sys.getswitchinterval()))
            if fails:
                raise ValueError("wrong shape")
            return x + 1

        return traced

    assert gc.isenabled()
    compiled()(jnp.zeros(3))
    compile_soon(object(), compiled(), jax.ShapeDtypeStruct((3,), jnp.float32))
    next(reversed(compilation._jobs.values())).result()
    with pytest.raises(ValueError, match="wrong shape"):
        compiled(fails=True)(jnp.zeros(3))
    assert ran == [(False, pytest.approx(1e-4))] * 3
    assert gc.isenabled() and sys.getswitchinterval() == interval
    gc.disable()
    try:
        compiled()(jnp.zeros(3))
        assert not gc.isenabled()
    finally:
        gc.enable()


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("method", ["3dgs", "2dgs"])
def test_the_kernels_of_a_step_have_no_layouts(monkeypatch, method):
    """To infer them, JAX looks at all operations of a kernel in Python, which takes the most time."""
    from jax.experimental.mosaic.gpu import layout_inference

    from splatax._src.pallas import _mgpu, _mgpu_mem

    def infer_layout(module, **kwargs):
        raise AssertionError(f"{module.operation.attributes['sym_name']} has layouts")

    pauses = []
    monkeypatch.setattr(layout_inference, "infer_layout", infer_layout)
    for module in (_mgpu, _mgpu_mem):
        monkeypatch.setattr(module, "let_loop_go_on", lambda name=module: pauses.append(name))
    with _backend_env("pallas"):
        # A size for which no other test compiles anything
        gaussians, batch = small_scene(130, sh_degree=3, size=(88, 56))
        state = create_state(gaussians, TrainConfig(method=method), scene_scale=1.0)
        state, metrics = train_step(state, batch)
        _wait_for_other_threads()
    assert np.isfinite(float(metrics.loss))
    assert min(map(pauses.count, (_mgpu, _mgpu_mem))) > 10  # one for each kernel


def test_programs_without_kernels_compile_as_usual():
    lowered = jax.jit(lambda x: jnp.sort(2 * x)).lower(jnp.arange(4.0))
    assert compilation._kernel_modules(lowered) == []
    np.testing.assert_array_equal(
        compilation._compiled(lowered)(jnp.array([3.0, 1, 2, 0])), [0, 2, 4, 6]
    )


@pytest.mark.gpu
@pytest.mark.pallas
def test_xla_finds_the_kernels_that_other_threads_compile():
    """Without them, a program would only take longer to compile, which no other test shows."""
    gaussians, batch = small_scene(120, sh_degree=1)

    def gradient(gaussians, max_intersections):
        config = RenderConfig(max_intersections=max_intersections)
        return jax.grad(lambda g: render(g, batch.cameras, config).rgb.sum())(gaussians)

    def seconds(function, *args):
        start = time.perf_counter()
        function(*args)
        return time.perf_counter() - start

    with _backend_env("pallas"):
        first, second, third = (
            jax.jit(gradient, static_argnums=1).lower(gaussians, n) for n in (4096, 4128, 4160)
        )
        modules = compilation._kernel_modules(first)
        assert len(modules) == len(set(re.findall(r'kernel_hash = "(.*?)"', first.as_text()))) > 5
        for module in modules:
            compilation._compile_module(module)
        # 2.3 to 2.9 times on an RTX 5090, and 2 while other tests run
        assert 1.5 * seconds(first.compile) < seconds(second.compile)
        actual, expected = compilation._compiled(third)(gaussians), gradient(gaussians, 4160)
    assert compilation._kernel_modules(third)
    jax.tree.map(
        functools.partial(np.testing.assert_allclose, rtol=1e-4, atol=1e-4), actual, expected
    )


@pytest.mark.parametrize("backend", _BACKENDS)
def test_the_first_render_compiles_each_program_once(backend, compiled_here):
    """It does so in advance, with several threads for the kernels, and then finds the programs."""
    gaussians, batch = small_scene(140, size=(56, 88))
    with _backend_env(backend):
        first, second = (render(gaussians, batch.cameras).rgb for _ in range(2))
    assert [name for name in compiled_here if name in ("jit(count)", "jit(render)")] == [
        "jit(count)",
        "jit(render)",
    ]
    np.testing.assert_array_equal(first, second)


def test_zeros_are_like_the_results_of_a_step():
    device = jax.devices()[0]
    a, b = zeros(device, ((3, 2), jnp.float32), ((5,), jnp.dtype(jnp.bfloat16)))
    assert (a.shape, a.dtype, b.shape, b.dtype) == ((3, 2), jnp.float32, (5,), jnp.bfloat16)
    # Another placement of the same array would compile the step again.
    placed = jax.device_put(np.zeros(1), device)
    assert a.committed and b.committed and a.sharding == placed.sharding
    assert not np.any(a) and not np.any(np.asarray(b, np.float32))


def _strategy(name: str):
    if name == "mcmc":
        return MCMCStrategy(cap_max=300, refine_start_iter=2, refine_every=3, refine_stop_iter=40)
    return DefaultStrategy(
        grow_grad2d=2e-3, refine_start_iter=2, refine_every=3, refine_stop_iter=40, reset_every=99
    )


def _train(state: TrainState, batch, num_steps: int, compiled_here: list[str]):
    """The state after ``num_steps`` steps, the capacities, and what each step had to compile."""
    capacities, compiled = [], []
    for _ in range(num_steps):
        _wait_for_other_threads()
        compiled_here.clear()
        state, _ = train_step(state, batch)
        capacities.append(state.params.means.shape[0])
        compiled.append(list(compiled_here))
    return state, capacities, compiled


@pytest.mark.parametrize("backend", _BACKENDS_AND_IMAGES)
@pytest.mark.parametrize("name, cameras", [("default", 1), ("default", 2), ("mcmc", 1)])
def test_training_does_not_wait_for_larger_arrays(
    name, cameras, backend, compiled_here, monkeypatch
):
    gaussians, batch = small_scene(120, sh_degree=1)
    batch = seen_from(batch, *np.linspace(0.0, 0.2, cameras))
    batch, backend = _batch_for(batch, backend)
    config = TrainConfig(
        sh_degree=1,
        sh_degree_interval=1000,
        max_steps=60,
        strategy=_strategy(name),
        bucket_min_size=64,
        shN_update_every=4,
    )

    def run(platforms: tuple[str, ...]):
        monkeypatch.setattr(_ahead, "_PLATFORMS", platforms)
        state = create_state(gaussians, config)
        return _train(state, batch, 45, compiled_here)

    with _backend_env(backend):
        state, capacities, compiled = run(("cpu", "gpu"))
        assert [i for i, names in enumerate(compiled) if names and i > 6] == []
        reference, tight, _ = run(())
    assert capacities[-1] >= state.num_gaussians > 200
    if name == "default":
        # A plan can skip a capacity.
        assert 1 < len(set(capacities)) <= len(set(tight))
    if jax.default_backend() == "cpu":
        # The programs are the same, and sums over more rows of zeros only round differently.
        assert state.num_gaussians == reference.num_gaussians
        actual, expected = state_arrays(state), state_arrays(reference)
        for key, x in expected.items():
            np.testing.assert_allclose(actual[key], x, rtol=2e-3, atol=1e-5, err_msg=key)


def test_the_last_sort_finds_the_program_of_the_ones_before(compiled_here):
    """It comes when the statistics are no longer in use."""
    state = create_state(small_scene(321)[0], TrainConfig(sh_degree=2))
    capacity, device = state.params.means.shape[0], jax.devices()[0]
    arrays = Arrays(*map(to_dict, (state.params, state.exp_avg, state.exp_avg_sq)), {})
    compile_soon(object(), sort, *shapes((arrays, state.stats)), 321)
    _wait_for_other_threads()
    compiled_here.clear()
    unused = empty_stats(state.config, state.config.max_steps, 1, device, 321)
    compiled_here.clear()
    stats = sort(arrays, unused, 321)
    assert stats is unused and arrays.capacity == capacity
    assert [name for name in compiled_here if "sort" in name] == []


@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("name", ["default", "fast", "fewer"])
def test_a_training_compiles_its_steps_and_the_evaluation_in_other_threads(
    name, backend, compiled_here, monkeypatch, tmp_path
):
    """The first step while it prepares the Gaussians, and the others while it trains."""
    monkeypatch.setattr(_ahead, "_PLATFORMS", ("cpu", "gpu"))
    # Sizes for which no other test compiles anything
    frames, width, height = [], 74, 70
    for i in range(4):
        path = tmp_path / f"{i}.png"
        pixels = np.random.default_rng(i).integers(0, 256, (height, width, 3), np.uint8)
        Image.fromarray(pixels).save(path)
        camera = ColmapCamera(np.eye(4), 60.0, 60.0, width / 2, height / 2, width, height)
        frames.append(Frame(path, camera, i))
    points = np.random.default_rng(0).normal(size=(157, 3)) * 0.4 + [0.0, 0.0, 3.0]
    config = TrainConfig(max_steps=102, sh_degree=1, num_workers=0)
    if name in ("fast", "fewer"):
        # All changes of the images, of the number of Gaussians and of the statistics
        strategy = FastStrategy(refine_start_iter=0, refine_every=2, prune_every=4, cap_max=4000)
        config = TrainConfig.fast(
            20,
            fewer_gaussians=name == "fewer",
            strategy=dataclasses.replace(
                strategy,
                refine_stop_iter=14,
                grow_grad2d=1e-9,
                final_prune_iter=15 if name == "fewer" else None,
                final_prune_metric="importance" if name == "fewer" else "opacity",
            ),
            sh_degree=1,
            num_workers=0,
        )

    def after_other_threads(function):
        def call(*args):
            _wait_for_other_threads()
            return function(*args)

        return call

    for function in ("train_step", "evaluate"):
        monkeypatch.setattr(_loop, function, after_other_threads(getattr(_loop, function)))
    with _backend_env(backend):
        state, scores = train_and_evaluate(
            frames[:3],
            points,
            np.full((157, 3), 0.5),
            config,
            val_frames=frames[3:],
            eval_steps=[config.max_steps],
        )
    assert np.isfinite(scores[config.max_steps]["psnr"])
    programs = {"_compiled_step", "_split", "render", "_final_images", "image_metrics"}
    if name in ("fast", "fewer"):
        assert state.num_gaussians > 157
        # The training is too short to compile for the evaluation.
        programs = {"_split", "_gpu_fast_refine_code"}
        if jax.default_backend() == "gpu":  # Otherwise, the arrays grow.
            # Three rounds can split, so 157 points can produce at most 1,256 rows.
            assert state.params.means.shape[0] == 2048
            programs |= {"_compiled_step", "_rows_of", "_updated_in_place"}
            if name == "fewer":
                programs.add("_final_prune_code")
    assert not programs & {name.removeprefix("jit(").removesuffix(")") for name in compiled_here}


def test_training_does_not_wait_for_changes_of_the_step(compiled_here, monkeypatch):
    monkeypatch.setattr(_ahead, "_PLATFORMS", ("cpu", "gpu"))
    monkeypatch.setattr(_ahead, "_NUM_STEPS", 5)
    gaussians, batch = small_scene(120, sh_degree=2)
    # Statistics until step 6, which only refinements before step 6 need, and degree 1 at step 9.
    strategy = DefaultStrategy(refine_start_iter=99, refine_every=1, refine_stop_iter=6)
    config = TrainConfig(sh_degree=2, sh_degree_interval=9, max_steps=20, strategy=strategy)
    # The training looks ahead every 100 steps and one step after a refinement: at the end of the
    # steps 2, 5 and 11.
    monkeypatch.setattr(
        "splatax.train._train_step.refines_at", lambda config, step: step in (1, 4, 10)
    )
    with _backend_env("jax"):
        state, _, compiled = _train(create_state(gaussians, config), batch, 15, compiled_here)
    assert not any(compiled[1:]) and state.stats.count.shape == (1,)
    specs = [key for key in compilation._jobs if isinstance(key, StepSpec)]
    assert {(spec.has_stats, spec.render.sh_degree) for spec in specs} == {
        (True, 0),
        (False, 0),
        (False, 1),
    }


@pytest.mark.parametrize("strategy", [DefaultStrategy(), MCMCStrategy(refine_every=2)])
def test_numbers_that_come_before_their_steps(strategy):
    config = TrainConfig(strategy=strategy, tile_bwd_keep_ratio=0.5, seed=7)
    device = jax.devices()[0]
    expected_shapes = numbers_shapes(config, device)
    for step in (0, 63, 64, 1_001, 29_999):
        numbers = step_numbers(config, 2.5, step, device)
        assert shapes(numbers) == expected_shapes
        means_lr = means_learning_rate(config, 2.5, step)
        rates = learning_rates(config, means_lr, step)
        np.testing.assert_array_equal(numbers.learning_rates, rates)
        assert numbers.rounding_seed == random_seed(config, step, 0x9E3779B9)
        assert numbers.tile_seed == random_seed(config, step, 0x85EBCA6B)
        if isinstance(strategy, MCMCStrategy):
            has_noise = strategy.adds_noise_at(step) and not refines_at(config, step)
            assert numbers.noise_scale == np.float32(means_lr * strategy.noise_lr * has_noise)
        else:
            assert numbers.noise_scale is None


@pytest.mark.parametrize("backend", _BACKENDS_AND_IMAGES)
def test_steps_transfer_nothing_from_the_host(backend):
    """Small transfers wait behind the copy of the next image, and the step for them."""
    gaussians, batch = small_scene(120, sh_degree=2)
    batch, backend = _batch_for(batch, backend)
    strategy = MCMCStrategy()  # It needs one more number.
    config = TrainConfig(sh_degree=2, sh_degree_interval=1, strategy=strategy, max_steps=1_000)
    with _backend_env(backend):
        state = create_state(gaussians, config)
        # After step 20, not every step reads the number of pairs. The higher harmonics are updated
        # after the steps 19 and 29, and the numbers of step 64 and later come in step 32.
        for _ in range(21):
            state, _ = train_step(state, batch)
        with jax.transfer_guard_host_to_device("disallow_explicit"):
            for _ in range(11):
                state, metrics = train_step(state, batch)
    assert state.step == 32 and np.isfinite(float(metrics.loss))


def test_the_evaluation_is_compiled_for_images_of_its_size(monkeypatch):
    """The number of pairs of smaller images, or of several images, tells nothing about it."""
    jobs = []
    monkeypatch.setattr(_ahead, "_PLATFORMS", ("cpu", "gpu"))
    monkeypatch.setattr(_ahead, "compile_soon", lambda key, _, *args: jobs.append(args[-1]))
    gaussians, _ = small_scene(100, sh_degree=0)
    config = TrainConfig.fast(1000, sh_degree=0, strategy=FastStrategy(cap_max=1000))
    state = create_state(gaussians, config)
    state = state.replace(pairs=state.pairs._replace(required=1_000_003))
    for step in (100, 600, 650):  # The images have their full size from step 600 on.
        _ahead.compile_evaluations(state.replace(step=step), [object()], [1000])
    assert not jobs
    for step in (700, 900):  # These numbers belong to steps with 4 images, and with 2.
        _ahead.compile_evaluations(state.replace(step=step), [object()], [1000])
    assert jobs == [250_000, 500_001]
    _ahead.compile_evaluations(state.replace(step=900), [object()], [900, 2000])
    assert len(jobs) == 2


def test_the_first_steps_are_compiled_without_memory_for_the_gaussians(monkeypatch):
    """Only the shapes of the state matter, and its arrays can take most of the memory."""
    sizes, states = [], []

    def small_state(*args, **options):
        state = create_state(*args, **options)
        sizes.append(state.params.means.shape[0])
        return state

    monkeypatch.setattr(_ahead, "_PLATFORMS", ("cpu", "gpu"))
    monkeypatch.setattr(_ahead, "create_state", small_state)
    monkeypatch.setattr(_ahead, "compile_soon", lambda *args: None)
    monkeypatch.setattr(_ahead, "compile_ahead", lambda state, batch: states.append(state))
    config, batch = TrainConfig.fast(), small_scene(8)[1]
    options = {"scene_scale": 1.0, "num_views": 3, "num_cameras": 1}
    _ahead.compile_first_steps(config, 5000, {0: batch}, **options)
    (state,) = states
    capacity = first_capacity(config, 5000, 0, jax.devices()[0])
    assert sizes == [1] and state.params.means.shape == (capacity, 3)
    assert state.config == config and state.num_gaussians == state.stats.num_initial == 5000


@pytest.mark.parametrize(
    "growth, planned, max_steps, expected",
    [
        (1, 0, 30_000, 0),  # 1,010 of 1,024 rows in 1,000 steps
        (10, 0, 30_000, 2048),  # 1,100, and 1,200 in 2,000 steps
        (200, 0, 30_000, 8192),  # 3,000, and 5,000 in 2,000 steps
        (200, 0, 601, 4096),  # No refinements after step 600
        (-50, 0, 30_000, 0),
        (1, 4096, 30_000, 4096),  # The plan stays until the arrays are full
        (10, 1024, 30_000, 2048),
    ],
)
def test_planned_capacity(growth, planned, max_steps, expected, monkeypatch):
    gaussians, _ = small_scene(1000, sh_degree=0)
    strategy = DefaultStrategy(refine_start_iter=0, refine_every=100, refine_stop_iter=25_000)
    config = TrainConfig(sh_degree=0, max_steps=max_steps, strategy=strategy)
    monkeypatch.setattr(_ahead, "_PLATFORMS", ())
    state = create_state(gaussians, config).replace(step=1, planned_capacity=planned)
    state = state.replace(params=jax.tree.map(lambda x: x[:1024], state.params))
    assert _ahead.planned_capacity(state, growth) == planned
    monkeypatch.setattr(_ahead, "_PLATFORMS", ("cpu", "gpu"))
    assert _ahead.planned_capacity(state, growth) == expected
    # MCMC knows its last number.
    config = TrainConfig(sh_degree=0, max_steps=max_steps, strategy=MCMCStrategy(cap_max=1020))
    assert _ahead.planned_capacity(state.replace(config=config), growth) in (0, planned)


def test_first_capacity_has_room_for_the_gaussians_of_the_strategy():
    gpu, cpu = (SimpleNamespace(platform=name) for name in ("gpu", "cpu"))
    strategy = MCMCStrategy(cap_max=5000, refine_stop_iter=2500)
    config = TrainConfig(strategy=strategy, max_steps=3000)
    # The numbers of the 19 refinements between steps 600 and 2,400
    n = numbers = 1000
    numbers = [n := min(5000, int(1.05 * n)) for _ in range(19)]
    assert first_capacity(config, 1000, 0, gpu) == -(-numbers[-1] // 1024) * 1024
    # A resumed training gets the same capacity.
    assert first_capacity(config, numbers[4], 1050, gpu) == first_capacity(config, 1000, 0, gpu)
    assert first_capacity(config, 5000, 0, gpu) == 5120
    assert first_capacity(config, 1000, 0, cpu) == bucket_capacity(1000)

    config = TrainConfig()
    assert first_capacity(config, 1000, 0, gpu) == 4096
    assert first_capacity(config, 400_000, 0, gpu) == 1 << 20
    assert first_capacity(config, 1_500_000, 0, gpu) == bucket_capacity(1_500_000)
    assert first_capacity(config, 1000, 15_000, gpu) == bucket_capacity(1000)
    assert first_capacity(TrainConfig(max_steps=500), 1000, 0, gpu) == bucket_capacity(1000)
    assert first_capacity(TrainConfig(use_bucketing=False), 1000, 0, gpu) == 1000
    budget = TrainConfig(strategy=DefaultStrategy(grow_budget_max=1500))
    assert first_capacity(budget, 1000, 0, gpu) == 2048
    # A short training has no time to compile again, so its arrays never change their size.
    fast = TrainConfig(strategy=FastStrategy(cap_max=100_000))
    assert first_capacity(fast, 1000, 0, gpu) == 100_352
    assert _next_capacity(fast, 1100, 100_352, 0) == 100_352
    assert _next_capacity(TrainConfig(), 1100, 100_352, 0) == 2048


def test_fast_first_capacity_reserves_only_possible_splits():
    gpu = SimpleNamespace(platform="gpu")
    # Steps 2, 3, 4, 6 and 7 can split. Step 5 and the last prune cannot.
    config = TrainConfig.fast(12, fewer_gaussians=True)
    assert first_capacity(config, 16, 0, gpu) == 1024
    assert first_capacity(config, 100, 0, gpu) == 4096
    # At resume, step 6 itself and step 7 still lie ahead.
    assert first_capacity(config, 300, 6, gpu) == 2048
    assert first_capacity(config, 300, 8, gpu) == 1024
    strategy = dataclasses.replace(config.strategy, prune_fraction=0, prune_every=0)
    unpruned = dataclasses.replace(config, strategy=strategy)
    assert first_capacity(unpruned, 100, 0, gpu) == 7168
    # Existing points cannot be discarded to meet a lower cap.
    limited = dataclasses.replace(config, strategy=dataclasses.replace(strategy, cap_max=500))
    assert first_capacity(limited, 1234, 0, gpu) == 2048


def test_capacity_stays_while_it_suffices():
    config = TrainConfig()
    assert training_capacity(config, 900, 1000) == 1000
    assert training_capacity(config, 1000, 1000) == 1000
    assert training_capacity(config, 1001, 1000) == 1024
    assert training_capacity(config, 5000, 80_000) == 8192
    assert training_capacity(config, 5001, 80_000) == 80_000


def test_pair_buffer_grows_in_steps_that_are_known_before():
    record = jnp.zeros(2, jnp.int32)
    limits = PairLimits(1 << 20, 1 << 23, 1 << 30)

    def checked(required: int) -> PairBuffer:
        return check_pairs(PairBuffer(record.at[0].set(required), size=7), limits)

    buffer = checked(600_000)
    assert (buffer.size, buffer.required) == (7, 600_000)
    assert expected_size(buffer, limits) == 1 << 20
    buffer = checked(700_000)
    assert buffer.size == 7 and expected_size(buffer, limits) == 3 << 19
    assert checked(800_000).size == 3 << 19
    assert checked(1_500_000).size == 1 << 21
    assert checked(100_000_000).size == limits.default
    assert expected_size(buffer, PairLimits(None, 8192, 8192)) is None


def test_resume_triggers_compile_ahead_for_current_and_upcoming_phases(tmp_path, monkeypatch):
    """Resuming mid-schedule pre-compiles numbers, active phase, and upcoming phases right away."""
    from splatax.train import _ahead, save_checkpoint

    config = TrainConfig(
        max_steps=10,
        sh_degree=1,
        batch_schedule=((6, 2),),
        resolution_schedule=((4, 2),),
        cache_images=False,
        num_workers=0,
    )
    img_path = tmp_path / "img.png"
    Image.fromarray(np.full((32, 32, 3), 120, dtype=np.uint8)).save(img_path)
    cam = ColmapCamera(np.eye(4, dtype=np.float32), 40.0, 40.0, 16.0, 16.0, 32, 32)
    frames = [Frame(img_path, cam, image_id=i) for i in range(4)]
    points = np.array([[0.0, 0.0, 3.0], [0.2, 0.0, 3.0], [0.0, 0.2, 3.0], [-0.2, 0.0, 3.0]])
    rgb = np.full_like(points, 0.5)

    # Save a checkpoint at step 3 (not a multiple of 100) and resume to step 10.
    ckpt_dir = tmp_path / "ckpt_step3"
    init_state = create_state(
        _loop.Gaussians.from_points(points, rgb, sh_degree=1),
        dataclasses.replace(config, max_steps=3),
    )
    save_checkpoint(ckpt_dir, init_state.replace(step=3))

    resume_calls: list[tuple[int, tuple[int, ...]]] = []
    orig_resume = _loop.compile_resume

    def spy_resume(state, phases):
        resume_calls.append((int(state.step), tuple(sorted(phases))))
        return orig_resume(state, phases)

    monkeypatch.setattr(_loop, "compile_resume", spy_resume)
    state, _ = train_and_evaluate(frames, points, rgb, config, resume_from=ckpt_dir, log_every=0)
    assert state.step == 10
    assert resume_calls == [(3, (0, 4, 6))]

    # Verify compile_resume schedules numbers, active phase, and forced upcoming phases even on CPU
    # by monkeypatching _looks_ahead to simulate GPU lookahead behavior.
    scheduled: list[tuple[str, object]] = []
    monkeypatch.setattr(_ahead, "_looks_ahead", lambda _cfg, _dev: True)
    monkeypatch.setattr(
        _ahead,
        "compile_soon",
        lambda key, *_args, **_kw: scheduled.append(("soon", key)),
    )
    monkeypatch.setattr(
        _ahead,
        "compile_ahead",
        lambda st, batch: scheduled.append(("ahead", (int(st.step), batch))),
    )
    monkeypatch.setattr(
        _ahead,
        "compile_phases",
        lambda st, ph, *, force=False: scheduled.append(("phases", (int(st.step), force, len(ph)))),
    )
    fake_phases = {0: "b0", 4: "b4", 6: "b6"}
    resumed_state = init_state.replace(config=config, step=3)
    _ahead.compile_resume(resumed_state, fake_phases)
    assert scheduled == [
        ("soon", ("numbers", config)),
        ("ahead", (3, "b0")),
        ("phases", (3, True, 3)),
    ]

    # At or past max_steps (or empty phases), compile_resume is a no-op.
    scheduled.clear()
    _ahead.compile_resume(init_state.replace(config=config, step=10), fake_phases)
    _ahead.compile_resume(resumed_state, {})
    assert scheduled == []
