# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared fixtures and helpers for Pallas GPU parity and fallback tests."""

from __future__ import annotations

import contextlib
import dataclasses
import os
from collections.abc import Iterable

import jax.numpy as jnp
import numpy as np
import pytest

from _training import finish_compilations, run_steps, state_arrays
from splatax import Gaussians
from splatax._src.backend import cute_available, pallas_available
from splatax._src.numerics import unpack_moments
from splatax.train import Batch, TrainConfig, create_state

GPU_BACKENDS = [
    pytest.param("cute", marks=[pytest.mark.gpu, pytest.mark.cute]),
    pytest.param("pallas", marks=[pytest.mark.gpu, pytest.mark.pallas]),
]
ALL_BACKENDS = ["jax", *GPU_BACKENDS]


def _available_backends() -> list[str]:
    backends = ["jax"]
    if cute_available():
        backends.append("cute")
    if pallas_available():
        backends.append("pallas")
    return backends


@contextlib.contextmanager
def _backend_env(value: str | None):
    old = os.environ.get("SPLATAX_BACKEND")
    if value is None:
        os.environ.pop("SPLATAX_BACKEND", None)
    else:
        os.environ["SPLATAX_BACKEND"] = value
    try:
        yield
    finally:
        finish_compilations()
        if old is None:
            os.environ.pop("SPLATAX_BACKEND", None)
        else:
            os.environ["SPLATAX_BACKEND"] = old


def _rel_l2(a, b) -> float:
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a_f - b_f) / max(np.linalg.norm(b_f), 1e-12))


def _make_scene(seed: int = 0, n: int = 128, c: int = 2, sh_degree: int = 3):
    rng = np.random.default_rng(seed)
    means = jnp.asarray(rng.uniform(-0.8, 0.8, size=(n, 3)), dtype=jnp.float32)
    means = means.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 5.5, size=(n,)), dtype=jnp.float32))
    quats = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jnp.asarray(np.exp(rng.uniform(-3.0, -1.6, size=(n, 3))), dtype=jnp.float32)
    opacities = jnp.asarray(rng.uniform(0.15, 0.9, size=(n,)), dtype=jnp.float32)
    k_sh = (sh_degree + 1) ** 2
    coeffs = jnp.asarray(rng.standard_normal((n, k_sh, 3)) * 0.25, dtype=jnp.float32)
    vm = np.tile(np.eye(4, dtype=np.float32)[None], (c, 1, 1))
    if c > 1:
        vm[1, :3, 3] = np.array([0.2, -0.15, 0.3], dtype=np.float32)
    viewmats = jnp.asarray(vm)
    Ks = jnp.asarray(
        np.tile(
            np.array([[120.0, 0.0, 48.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float32)[
                None
            ],
            (c, 1, 1),
        )
    )
    bg = jnp.asarray(rng.uniform(0.1, 0.9, size=(c, 3)), dtype=jnp.float32)
    return means, quats, scales, opacities, coeffs, viewmats, Ks, bg


def _train_on(
    backend: str,
    gaussians: Gaussians,
    batch: Batch,
    config: TrainConfig,
    steps: Iterable[int],
) -> tuple[list[float], dict[str, np.ndarray]]:
    """Losses, and the arrays of ``state_arrays`` after the steps, which do not defer updates."""
    config = dataclasses.replace(config, shN_update_every=1)
    with _backend_env(backend):
        state, losses = run_steps(create_state(gaussians, config), batch, steps)
    return losses, state_arrays(state)


def _assert_training_close(
    ref, cand, rel_tol: float = 5e-5, loss_tol: float = 1e-5, shN_tol: float = 1e-2
):
    """The kernels keep the gradients of the colors for ``shN`` only with the 8 bits of bfloat16.
    Arrays with fewer bits than float32 can round to the other neighbor. Those of ``shN`` are
    rounded after each step by the JAX back end, and after all steps by the kernels."""
    (ref_losses, ref_arrays), (losses, arrays) = ref, cand
    np.testing.assert_allclose(losses, ref_losses, rtol=0.0, atol=loss_tol)
    assert arrays.keys() == ref_arrays.keys()
    for name, x in arrays.items():
        y = ref_arrays[name]
        if x.dtype == y.dtype == np.uint16:
            moments = zip(unpack_moments(x), unpack_moments(y), (0.05, 0.02), strict=True)
            for a, b, tol in moments:
                assert _rel_l2(a, b) < tol, name
            continue
        tol = {jnp.bfloat16: 5e-3, jnp.float16: 1e-3}.get(x.dtype.type, 0.0)
        tol = max(tol, shN_tol if name.endswith("shN") else rel_tol)
        error = _rel_l2(x, y)
        assert error < tol, f"{name}: {error}"
