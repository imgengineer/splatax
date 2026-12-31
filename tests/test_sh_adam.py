# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the merged Adam updates of the higher spherical harmonics coefficients."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest

from _pallas_helpers import _backend_env
from _training import seen_from, small_scene, state_arrays
from splatax import Gaussians
from splatax._src.numerics import pack_moments
from splatax._src.ops import spherical_harmonics
from splatax._src.ops.adam import merged_sh_adam
from splatax.densify import DefaultStrategy, MCMCStrategy
from splatax.optim import selective_adam
from splatax.optim._selective_adam import moment_specs
from splatax.train import (
    PendingUpdates,
    TrainConfig,
    TrainState,
    _train_step,
    create_state,
    load_checkpoint,
    save_checkpoint,
    train_step,
)
from splatax.train._inputs import step_numbers, update_numbers

_BACKENDS = [
    pytest.param("pallas", marks=pytest.mark.pallas),
    pytest.param("cute", marks=pytest.mark.cute),
]
_STORAGES = ("float32", "packed", "rmsprop_row")  # of the moments
_ADAM = {"b1": 0.9, "b2": 0.999, "eps": 1e-15}


def _packed_bits(is_visible: np.ndarray) -> jax.Array:
    """Booleans ``(..., n)`` as the bits of int32, ``(..., ceil(n / 32))``."""
    *slots, n = is_visible.shape
    padded = np.zeros((*slots, -(-n // 32) * 32), dtype=np.bool_)
    padded[..., :n] = is_visible
    bits = np.packbits(padded, axis=-1, bitorder="little")
    return jnp.asarray(np.ascontiguousarray(bits).view(np.int32))


def _inputs(
    storage: str,
    n: int,
    steps: int,
    degree: int,
    *,
    cameras: int = 1,
    seed: int = 0,
    dtype: Any = jnp.float32,
) -> tuple[dict, np.ndarray]:
    """Random arguments of ``merged_sh_adam``, and the bits as booleans ``(steps, cameras, n)``."""
    rng = np.random.default_rng(seed)

    def normal(*shape: int, scale: float = 1.0) -> jax.Array:
        return jnp.asarray(scale * rng.standard_normal(shape), jnp.float32)

    shN = normal(n, (degree + 1) ** 2 - 1, 3)
    m_spec, v_spec = moment_specs(shN, storage)
    slots = steps, cameras
    is_visible = rng.random((*slots, n)) < 0.4
    is_visible[..., 40:75] = False  # A whole block of the kernels
    exp_avg = normal(*m_spec.shape, scale=1e-3)
    exp_avg_sq = normal(*v_spec.shape, scale=1e-3) ** 2
    if storage == "packed":
        moments = normal(*shN.shape, scale=1e-3) * jnp.sqrt(exp_avg_sq) * 300.0, exp_avg_sq
        exp_avg_sq = pack_moments(*moments, jnp.int32(1))
    return {
        "shN": shN.astype(dtype),
        "exp_avg": exp_avg.astype(m_spec.dtype),
        "exp_avg_sq": exp_avg_sq.astype(v_spec.dtype),
        "means": normal(n, 3),
        "color_grads": normal(*slots, n, 3, scale=1e-3).astype(jnp.bfloat16),
        "visible": _packed_bits(is_visible),
        "offsets": normal(*slots, 3, scale=3.0),
        "degrees": jnp.full(steps, degree, jnp.int32),
        "rates": jnp.asarray(rng.uniform(1e-4, 1e-3, steps), jnp.float32),
        "count": jnp.int32(steps),
        "rounding_seed": jnp.int32(7),
        "threshold": None,
    }, is_visible


@pytest.mark.parametrize("cameras", [1, 3])
@pytest.mark.parametrize("storage", _STORAGES)
def test_merged_updates_match_single_ones(storage, cameras):
    """The updates are those of ``selective_adam`` with the gradients of ``spherical_harmonics``."""
    # Packed moments are rounded after each single step, but only once after merged ones.
    steps = 1 if storage == "packed" else 4
    args, is_visible = _inputs(storage, n=100, steps=steps, degree=2, cameras=cameras)
    params, moments = args["shN"], (args["exp_avg"], args["exp_avg_sq"])
    for t in range(steps):
        viewmats = jnp.tile(jnp.eye(4), (cameras, 1, 1)).at[:, :3, 3].set(args["offsets"][t])

        def colors(shN, viewmats=viewmats):
            sh0 = jnp.zeros((shN.shape[0], 1, 3))
            return spherical_harmonics(2, args["means"], viewmats, (sh0, shN))

        with _backend_env("jax"):
            color_grads = args["color_grads"][t].astype(jnp.float32) * is_visible[t, ..., None]
            grads = jax.vjp(colors, params)[1](color_grads)[0]
        optimizer = selective_adam(float(args["rates"][t]), moments=storage, **_ADAM)
        state = optimizer.init(params)._replace(
            exp_avg=moments[0], exp_avg_sq=moments[1], step=args["rounding_seed"]
        )
        visibility = jnp.asarray(is_visible[t].any(axis=0))
        updates, state = optimizer.update(grads, state, visibility=visibility)
        params, moments = optax.apply_updates(params, updates), (state.exp_avg, state.exp_avg_sq)

    for got, expected in zip(merged_sh_adam(**args, **_ADAM), (params, *moments), strict=True):
        assert got.shape == expected.shape and got.dtype == expected.dtype
        np.testing.assert_allclose(
            got.astype(jnp.float32), expected.astype(jnp.float32), rtol=2e-5, atol=1e-9
        )


def test_merged_updates_of_fewer_steps_and_degrees():
    """Steps from ``count`` on and coefficients above the degree of a step do not count."""
    args, _ = _inputs("float32", n=100, steps=5, degree=3)
    args["degrees"] = jnp.asarray([1, 1, 2, 3, 3], jnp.int32)
    args["count"] = jnp.int32(3)
    first = {name: args[name][:3] for name in ("color_grads", "visible", "offsets", "rates")}
    expected = merged_sh_adam(**{**args, **first, "degrees": args["degrees"][:3]}, **_ADAM)
    got = merged_sh_adam(**args, **_ADAM)
    for x, y, name in zip(got, expected, ("shN", "exp_avg", "exp_avg_sq"), strict=True):
        np.testing.assert_array_equal(x, y)
        np.testing.assert_array_equal(x[:, 8:], args[name][:, 8:])


def _kernel(backend: str):
    if backend == "pallas":
        from splatax._src.pallas._sh_adam import merged_sh_adam_pallas as kernel
    else:
        from splatax._src.cute._sh_adam import merged_sh_adam_cute as kernel
    return kernel


@pytest.mark.gpu
@pytest.mark.parametrize(
    "storage,degree,cameras",
    [
        *((storage, degree, 1) for storage in _STORAGES for degree in (1, 2, 3, 4)),
        *(("packed", degree, cameras) for degree, cameras in ((1, 2), (3, 3))),
        *((storage, 3, 2) for storage in _STORAGES),
    ],
)
@pytest.mark.parametrize("backend", _BACKENDS)
def test_kernels_match_the_reference(backend, storage, degree, cameras):
    """All rows, more steps than warps, and unused steps with bits of an earlier use."""
    dtype = jnp.float32 if storage == "float32" else jnp.float16
    options = {"cameras": cameras, "seed": degree, "dtype": dtype}
    args, is_visible = _inputs(storage, n=1003, steps=11, degree=degree, **options)
    args["count"] = jnp.int32(9)
    degrees = np.minimum([1, 1, 2, 2, 3, 3, 4, 4, 4, 4, 4], degree)
    if degree == 2:
        degrees[:9] = 1  # The kernels then leave out some coefficients.
    args["degrees"] = jnp.asarray(degrees, jnp.int32)
    if cameras > 1:
        # Some rows of a step are not seen by any camera, and others by some of them.
        is_visible[3, :, 100:600] = False
        args["visible"] = _packed_bits(is_visible)
    is_visible = is_visible[:9].any(axis=(0, 1))
    for threshold in (None, 5e-7) if storage == "rmsprop_row" else (None,):
        args["threshold"] = None if threshold is None else jnp.float32(threshold)
        expected = merged_sh_adam(**args, **_ADAM)
        got = _kernel(backend)(**args, **_ADAM)
        for name, x, y in zip(("shN", "exp_avg", "exp_avg_sq"), got, expected, strict=True):
            assert x.shape == y.shape and x.dtype == y.dtype, name
            np.testing.assert_array_equal(x[~is_visible], args[name][~is_visible])
            # A shorter number can round to the other neighbor.
            if x.dtype == jnp.uint16:
                assert np.mean(x != y) < 1e-3
                continue
            tolerance = 1e-3 if x.dtype == jnp.float16 else 2e-6
            x, y = (np.asarray(a, dtype=np.float32) for a in (x, y))
            assert np.abs(x - y).max(initial=0.0) <= tolerance * np.abs(y).max(initial=0.0), name
        if threshold is not None:
            is_kept = np.asarray(args["exp_avg_sq"])[:, 0, 0] > threshold
            assert 0.2 < is_kept.mean() < 0.8
            np.testing.assert_array_equal(got[0][~is_kept], args["shN"][~is_kept])
            assert np.all(got[2][is_visible] != args["exp_avg_sq"][is_visible])


def _assert_same_arrays(a: TrainState, b: TrainState) -> None:
    """Equal apart from the order of the sums in the renderer."""
    expected = state_arrays(b)
    for name, x in state_arrays(a).items():
        scale = np.abs(expected[name]).max(initial=0.0)
        if name in ("exp_avg.shN", "exp_avg_sq.shN"):
            # With another order, a color gradient can round to the other neighbor in bfloat16.
            scale = scale + 1e3 * np.abs(expected[name]).max(axis=(1, 2), keepdims=True)
        error = np.abs(x - expected[name])
        assert np.all(error <= 1e-4 * np.abs(expected[name]) + 1e-5 * scale), (name, error.max())


def _state_with_waiting_updates(gaussians: Gaussians, config: TrainConfig) -> TrainState:
    """A state after seven steps, the last three of which left their updates of ``shN``."""
    state = create_state(gaussians, config)
    args, is_visible = _inputs("float32", state.params.means.shape[0], config.shN_update_every, 2)
    assert not np.any(is_visible[:, state.num_gaussians :])
    device = jax.devices()[0]
    numbers = [
        update_numbers(config, step, slot, step_numbers(config, 1.0, step, device), device)
        for slot, step in enumerate((4, 5, 6))
    ]
    pending = PendingUpdates(tuple(numbers), args["color_grads"], args["visible"], args["offsets"])
    return state.replace(step=7, pending=pending)


@pytest.mark.usefixtures("tight_capacities")
def test_waiting_updates_belong_to_the_model(tmp_path: Path):
    """``TrainState.gaussians`` and checkpoints include them, and leave the state as it is."""
    gaussians, batch = small_scene(40, sh_degree=2)
    config = TrainConfig(
        sh_degree=2,
        sh_degree_interval=5,
        shN_lr=0.01,
        storage="float32",
        shN_update_every=4,
        bucket_min_size=64,
    )
    state = _state_with_waiting_updates(gaussians, config)
    waiting = state.pending
    rates = config.shN_lr * np.sqrt(1 - 0.999 ** np.arange(5.0, 8)) / (1 - 0.9 ** np.arange(5.0, 8))
    expected = merged_sh_adam(
        state.params.shN,
        state.exp_avg.shN,
        state.exp_avg_sq.shN,
        state.params.means,
        *waiting[1:],
        degrees=jnp.asarray([0, 1, 1, 9]),  # those of the steps 4, 5 and 6
        rates=jnp.asarray([*rates, np.nan], jnp.float32),
        count=jnp.int32(3),
        rounding_seed=jnp.int32(0),
        threshold=None,
        **_ADAM,
    )
    with _backend_env("jax"):
        np.testing.assert_allclose(state.gaussians.shN, expected[0][:40], rtol=1e-5)
        assert jnp.any(state.gaussians.shN != state.params.shN[:40])

        path = save_checkpoint(tmp_path / "ckpt", state)
        resumed = load_checkpoint(path, create_state(gaussians, config))
        assert resumed.pending == PendingUpdates() and state.pending is waiting
        moments = state_arrays(resumed)["exp_avg.shN"], state_arrays(resumed)["exp_avg_sq.shN"]
        for x, y in zip(moments, expected[1:], strict=True):
            np.testing.assert_allclose(x, y[:40], rtol=1e-5)

        # A step that updates the coefficients itself first makes up for the others.
        (after, _), (after_resume, _) = (train_step(s, batch) for s in (state, resumed))
    assert after.pending.num_steps == 0
    _assert_same_arrays(after, after_resume)


def _states(config: TrainConfig) -> tuple[TrainState, TrainState]:
    """Two states of constant coefficients, whose updates wait for one and for five steps."""
    gaussians, _ = small_scene(60, sh_degree=2)
    gaussians = gaussians.replace(shN=0.1 * jax.random.normal(jax.random.key(0), (60, 8, 3)))
    config = dataclasses.replace(config, sh_degree=2, means_lr=0.0, shN_lr=0.0, bucket_min_size=64)
    if config.storage == "compact":
        # The moments would be rounded more often if they do not wait.
        config = dataclasses.replace(config, storage="float32")
    single, merged = (
        create_state(gaussians, dataclasses.replace(config, shN_update_every=k)) for k in (1, 5)
    )
    return single, merged


@pytest.mark.gpu
@pytest.mark.parametrize("backend", _BACKENDS)
@pytest.mark.parametrize("strategy", ["default", "mcmc"])
def test_updates_can_wait(monkeypatch, backend, strategy):
    """If the coefficients stay as they are, the moments do not depend on the time of the updates.

    The steps in between sort, refine and shrink the arrays, use another number of cameras, and wait
    for another number of steps.
    """
    schedule = {"refine_start_iter": 1, "refine_every": 7, "refine_stop_iter": 12}
    options = {"strategy": DefaultStrategy(grow_grad2d=1e-6, **schedule)}
    if strategy == "mcmc":
        options = {"strategy": MCMCStrategy(**schedule), "opacity_reg": 0.01, "scale_reg": 0.01}
    monkeypatch.setattr(_train_step, "sorts_at", lambda _, step, *args, refined: step == 2)
    config = TrainConfig(max_steps=17, sh_degree_interval=1, **options)
    batch = small_scene(60)[1]
    num_waiting = []
    with _backend_env(backend):
        single, merged = _states(config)
        for step in range(17):
            if step == 13:
                config = dataclasses.replace(merged.config, shN_update_every=3)
                merged = merged.replace(config=config)
            views = seen_from(batch, 0.1 * step, *([-0.2] if step == 9 else []))
            single, metrics = train_step(single, views)
            merged, merged_metrics = train_step(merged, views)
            np.testing.assert_allclose(merged_metrics.loss, metrics.loss, rtol=1e-6)
            assert merged_metrics.num_gaussians == metrics.num_gaussians
            _assert_same_arrays(merged, single)
            assert single.pending.num_steps == 0
            num_waiting.append(merged.pending.num_steps)
    assert single.num_gaussians > 60 and jnp.any(single.exp_avg_sq.shN > 0)
    # The CuTe kernels leave out the degree 0 of step 0. Rows move after the steps 2 and 7, step 9
    # has two cameras, and step 16 is the last one. The statistics of the default strategy end after
    # step 11, which also moves the rows.
    first = {"pallas": [1, 2], "cute": [0, 1]}[backend]
    after_stats = {"default": [0, 1], "mcmc": [2, 3]}[strategy]
    assert num_waiting == [*first, 0, 1, 0, 1, 2, 0, 1, 0, 1, *after_stats, 1, 0, 1, 0]


@pytest.mark.gpu
@pytest.mark.parametrize("backend", _BACKENDS)
def test_updates_of_several_cameras_can_wait(backend):
    """With two cameras, half as many steps wait."""
    batch = small_scene(60)[1]
    num_waiting = []
    with _backend_env(backend):
        single, merged = _states(TrainConfig(sh_degree_interval=1))
        for step in range(5):
            views = seen_from(batch, 0.1 * step, -0.2)
            (single, _), (merged, _) = (train_step(s, views) for s in (single, merged))
            _assert_same_arrays(merged, single)
            num_waiting.append(merged.pending.num_steps)
    assert num_waiting == [0, 0, 1, 0, 1]
    assert merged.pending.slots == (2, 2) and jnp.any(single.exp_avg_sq.shN > 0)


@pytest.mark.gpu
@pytest.mark.pallas
def test_threshold_includes_the_waiting_updates():
    """A new threshold for ``shn_active_ratio`` is a quantile of the second moments."""
    config = TrainConfig(
        sh_degree_interval=1,
        storage="rmsprop_row",
        shn_active_ratio=0.5,
        shn_active_start_iter=7,
    )
    batch = small_scene(60)[1]
    with _backend_env("pallas"):
        single, merged = _states(config)
        for step in range(8):
            views = seen_from(batch, 0.1 * step)
            (single, _), (merged, _) = (train_step(s, views) for s in (single, merged))
    assert merged.pending.num_steps == 1 and single.shn_threshold > 0
    np.testing.assert_allclose(merged.shn_threshold, single.shn_threshold, rtol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", _BACKENDS)
def test_a_repeated_step_applies_the_waiting_updates(backend):
    """There is memory for ten steps, also if their numbers never pass a multiple of ten."""
    gaussians, batch = small_scene(60)
    with _backend_env(backend):
        state = create_state(gaussians, TrainConfig(sh_degree=2, sh_degree_interval=1))
        for _ in range(12):
            state, _ = train_step(state.replace(step=6), batch)
            assert state.pending.num_steps <= state.pending.slots[0]
        assert state.pending.num_steps == 2
        assert jnp.isfinite(state.gaussians.shN).all()


@pytest.mark.parametrize("value", [0, 33])
def test_number_of_waiting_updates_is_checked(value):
    with pytest.raises(ValueError, match="shN_update_every"):
        TrainConfig(shN_update_every=value)
