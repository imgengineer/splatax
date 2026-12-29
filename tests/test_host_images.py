# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Training with images in the memory of the host, from where a kernel of the step copies them."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import _backend_env
from _training import record_compiled_steps, run_steps, seen_from, small_scene, state_arrays
from splatax.data import pinned_host_sharding
from splatax.train import Batch, TrainConfig, create_state

pytestmark = pytest.mark.gpu


def _on_host(batch: Batch) -> Batch:
    return batch._replace(target_rgb=jax.device_put(batch.target_rgb, pinned_host_sharding()[0]))


@pytest.mark.pallas
@pytest.mark.parametrize(
    "shape, dtype",
    [
        ((1, 1, 1, 3), np.uint8),  # less than a vector
        ((1, 64, 64, 3), np.uint8),
        ((2, 337, 541, 3), np.uint8),  # a rest after the vectors, and several turns of the threads
        ((1, 30, 50, 3), np.float32),
    ],
)
def test_copy_from_host(shape, dtype):
    from splatax._src.pallas._host_copy import copy_from_host_pallas
    from splatax._src.pallas._mgpu import mgpu_empty

    @jax.jit
    def copy(x, after):
        return copy_from_host_pallas(x, mgpu_empty(x.shape, x.dtype, after=()), after)

    x = np.random.default_rng(3).integers(0, 256, shape).astype(dtype)
    y = copy(jax.device_put(x, pinned_host_sharding()[0]), jnp.zeros(1, dtype=jnp.int32))
    assert y.sharding.memory_kind == "device" and y.dtype == dtype
    np.testing.assert_array_equal(y, x)


@pytest.mark.pallas
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"method": "2dgs", "normal_loss_weight": 0.05},
        {"method": "3dgut"},
        {"cameras": 2},
        {"mask": True},
        {"resolution_schedule": ((2, 2),)},
        {"post_processing": "ppisp"},
        {"pose_opt": True},
        {"tile_bwd_keep_ratio": 0.5},
    ],
    ids=["3dgs", "2dgs", "3dgut", "cameras", "mask", "resolution", "ppisp", "poses", "tiles"],
)
def test_training_with_images_on_the_host(options, monkeypatch):
    gaussians, batch = small_scene(60, sh_degree=1)
    options = dict(options)
    image = jnp.round(255 * batch.target_rgb).astype(jnp.uint8)
    batch = seen_from(
        batch._replace(target_rgb=image), *np.linspace(0.0, 0.1, options.pop("cameras", 1))
    )
    if options.pop("mask", False):
        batch = batch._replace(mask=jnp.asarray(np.arange(48 * 40).reshape(1, 40, 48) % 7 > 0))
    config = TrainConfig(sh_degree=1, shN_update_every=2, **options)
    results = []
    with _backend_env("pallas"):
        for images in (batch, _on_host(batch)):
            steps = record_compiled_steps(monkeypatch)
            state, losses = run_steps(create_state(gaussians, config), images, range(4))
            results.append(state_arrays(state) | {"losses": np.asarray(losses)})
            # The images of a lower resolution are computed on the GPU.
            on_host = images is not batch
            sizes = {(spec.height, spec.copies_images) for spec in steps}
            assert sizes == {(40, on_host)} | (
                {(20, False)} if config.resolution_schedule else set()
            )
    for name, x in results[0].items():
        np.testing.assert_allclose(results[1][name], x, rtol=2e-3, atol=2e-5, err_msg=name)


@pytest.mark.parametrize("backend", ["jax", pytest.param("cute", marks=pytest.mark.cute)])
def test_other_kernels_take_images_on_the_host(backend):
    gaussians, batch = small_scene(60, sh_degree=1)
    config = TrainConfig(sh_degree=1, shN_update_every=2)
    with _backend_env(backend):
        expected, actual = (
            state_arrays(run_steps(create_state(gaussians, config), images, range(3))[0])
            for images in (batch, _on_host(batch))
        )
    for name, x in expected.items():
        np.testing.assert_allclose(actual[name], x, rtol=2e-3, atol=2e-5, err_msg=name)
