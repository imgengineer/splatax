# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""A small scene and helpers for tests of the training."""

from __future__ import annotations

import dataclasses
from collections.abc import Iterable
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax import Array

from splatax import Cameras, Gaussians
from splatax._src import compilation
from splatax.data import ColmapCamera
from splatax.densify import unpad
from splatax.train import Batch, TrainState, _step, _train_step, train_step
from splatax.train._state import up_to_date
from splatax.train._step import StepSpec


def finish_compilations() -> None:
    """Wait for the threads that compile ahead. They use the back end of the moment."""
    for jobs in (compilation._jobs.values(), compilation._compilations):
        for job in list(jobs):
            job.exception()


def small_scene(
    n: int = 73,
    *,
    seed: int = 404,
    sh_degree: int = 2,
    size: tuple[int, int] = (48, 40),
    focal: float = 64.0,
) -> tuple[Gaussians, Batch]:
    """Random Gaussians in front of a camera, and a random image of ``size`` (width, height)."""
    rng = np.random.default_rng(seed)
    points = rng.uniform(-0.7, 0.7, size=(n, 3))
    points[:, 2] = rng.uniform(2.5, 4.5, size=n)
    rgb = rng.uniform(0.1, 0.9, size=(n, 3))
    log_scales = rng.uniform(-3.0, -1.6, size=(n, 3))
    quats = rng.standard_normal((n, 4))
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    gaussians = Gaussians.from_points(points, rgb, sh_degree=sh_degree).replace(
        log_scales=jnp.asarray(log_scales, dtype=jnp.float32),
        quats=jnp.asarray(quats, dtype=jnp.float32),
    )
    width, height = size
    K = [[focal, 0.0, width / 2], [0.0, focal, height / 2], [0.0, 0.0, 1.0]]
    cameras = Cameras(jnp.eye(4)[None], jnp.array([K], dtype=jnp.float32), width, height)
    image = rng.uniform(size=(1, height, width, 3))
    return gaussians, Batch(cameras, jnp.asarray(image, dtype=jnp.float32))


def seen_from(batch: Batch, *angles: float) -> Batch:
    """The same image from cameras that turned around the scene by these angles."""
    viewmats = np.tile(np.eye(4, dtype=np.float32), (len(angles), 1, 1))
    for viewmat, a in zip(viewmats, angles, strict=True):
        viewmat[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
        viewmat[:3, 3] = [-3 * np.sin(a), 0.1 * a, 3 - 3 * np.cos(a)]
    cameras = dataclasses.replace(
        batch.cameras,
        viewmats=jnp.asarray(viewmats),
        Ks=jnp.repeat(batch.cameras.Ks, len(angles), axis=0),
    )
    return Batch(cameras, jnp.repeat(batch.target_rgb, len(angles), axis=0))


def held_out_frame(camera: ColmapCamera, image: Array, camera_idx: int = 0) -> Any:
    """A frame for ``evaluate`` whose 8-bit image is ``image``, ``(H, W, 3)``, without a file."""
    pixels = np.rint(255 * np.clip(np.asarray(image), 0, 1)).astype(np.uint8)
    return SimpleNamespace(camera=camera, camera_idx=camera_idx, mask=None, load_rgb=lambda: pixels)


def run_steps(
    state: TrainState, batch: Batch, steps: Iterable[int]
) -> tuple[TrainState, list[float]]:
    """Train with the steps of these numbers. Returns the new state and the losses."""
    losses = []
    for step in steps:
        state, metrics = train_step(state.replace(step=step), batch)
        losses.append(float(metrics.loss))
    return state, losses


def state_arrays(state: TrainState) -> dict[str, np.ndarray]:
    """Parameters, moments, statistics and extras as NumPy arrays without the padding.

    Their names are such as ``"params.means"``. They include the updates that wait in the state.
    """
    state = up_to_date(state)
    names = ("params", "exp_avg", "exp_avg_sq", "stats", "extras")
    trees = {name: getattr(state, name) for name in names}
    leaves = jax.tree_util.tree_leaves_with_path(unpad(trees, state.num_gaussians))
    return {jax.tree_util.keystr(p, simple=True, separator="."): x for p, x in leaves}


def record_compiled_steps(monkeypatch: pytest.MonkeyPatch) -> dict[StepSpec, Any]:
    """Let the training compile every step anew, and collect them by what they are compiled for."""
    steps: dict[StepSpec, Any] = {}

    def compiled_step(spec: StepSpec) -> Any:
        if spec not in steps:
            steps[spec] = _step.compiled_step.__wrapped__(spec)
        return steps[spec]

    monkeypatch.setattr(_train_step, "compiled_step", compiled_step)
    return steps
