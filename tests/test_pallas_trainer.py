# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Pallas training parity over several steps and with bucketing."""

from __future__ import annotations

import dataclasses

import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import _assert_training_close, _backend_env, _rel_l2, _train_on
from _training import run_steps, seen_from, small_scene, state_arrays
from splatax.densify import MCMCStrategy
from splatax.train import TrainConfig, create_state

_BACKENDS = ("jax", "cute", "pallas")


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_trainer_multistep_sh_ramp_and_sh0():
    """CuTe, Pallas, and pure JAX steps agree across SH ramp 0..4 and sh_degree=0."""
    gaussians, batch = small_scene(96, seed=101, sh_degree=4, size=(80, 64), focal=120.0)
    # The kernels update `shN` with the new positions. Those should not cross a zero of a basis
    # function, because the first steps of Adam only depend on the signs of the gradients.
    config = TrainConfig(opacity_reg=0.01, scale_reg=0.01, means_lr=1e-7, use_bucketing=False)

    # Ramp active SH degree 0 -> 1 -> 2 -> 3 -> 4 (inactive bands remain zeroed/untouched)
    ramp = dataclasses.replace(config, sh_degree=4, sh_degree_interval=1)
    results = {b: _train_on(b, gaussians, batch, ramp, range(3)) for b in _BACKENDS}
    _assert_training_close(results["jax"], results["cute"])
    _assert_training_close(results["jax"], results["pallas"])
    # Steps 0..2 reach active_sh_degree=2 -> bands 3,4 (shN[:, 8:]) must stay untouched zeros
    for _, arrays in results.values():
        for name in ("params.shN", "exp_avg.shN", "exp_avg_sq.shN"):
            assert not np.any(arrays[name][:, 8:]) and np.any(arrays[name][:, :8]), name

    # Continue full ramp through active degree 3 and 4 for cute vs pallas
    results = {b: _train_on(b, gaussians, batch, ramp, range(5)) for b in ("cute", "pallas")}
    _assert_training_close(results["cute"], results["pallas"])

    # sh_degree = 0 edge case (empty shN with shape (n, 0, 3))
    constant = dataclasses.replace(config, sh_degree=0)
    colored = gaussians.replace(shN=None)
    results = {b: _train_on(b, colored, batch, constant, range(2)) for b in _BACKENDS}
    _assert_training_close(results["jax"], results["cute"])
    _assert_training_close(results["jax"], results["pallas"])


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
@pytest.mark.parametrize("method", ["3dgs", "2dgs", "3dgut"])
@pytest.mark.filterwarnings("ignore:DefaultStrategy does not add Gaussians")
def test_trainer_multistep_modes_reg(method):
    """Multi-step parity of the back ends for 3DGS/2DGS/3DGUT with regularization."""
    gaussians, batch = small_scene(96, seed=202, sh_degree=3, size=(80, 64), focal=120.0)
    config = TrainConfig(method=method, opacity_reg=0.01, scale_reg=0.01, use_bucketing=False)
    cute = _train_on("cute", gaussians, batch, config, range(2))
    _assert_training_close(cute, _train_on("pallas", gaussians, batch, config, range(2)))
    if method != "3dgut":
        _assert_training_close(_train_on("jax", gaussians, batch, config, range(2)), cute)


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
@pytest.mark.parametrize(
    "pose_opt,depth", [(False, "expected"), (True, "expected"), (True, "accumulated")]
)
def test_geometry_losses_and_learned_poses_agree(pose_opt, depth):
    """Without learned poses, one kernel computes the losses. With them, the cameras get gradients."""
    gaussians, batch = small_scene(96, seed=202, sh_degree=1, size=(80, 64), focal=120.0)
    config = TrainConfig(
        method="2dgs",
        sh_degree=1,
        normal_loss_weight=0.05,
        normal_loss_depth=depth,
        normal_start_iter=0,
        dist_loss_weight=0.01,
        dist_start_iter=0,
        pose_opt=pose_opt,
        pose_opt_lr=1e-2,
        use_bucketing=False,
    )
    results = {}
    for backend in _BACKENDS:
        with _backend_env(backend):
            state, losses = run_steps(create_state(gaussians, config), batch, (1, 2, 3))
        arrays = state_arrays(state)
        if pose_opt:
            arrays["pose_embeds"] = state.aux.pose_embeds
            assert jnp.all(state.aux.pose_embeds != 0)
        results[backend] = losses, arrays
    rel_tol = 1e-3 if pose_opt else 5e-5  # The poses of the next step amplify rounding errors.
    _assert_training_close(results["jax"], results["cute"], rel_tol)
    _assert_training_close(results["jax"], results["pallas"], rel_tol)


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
@pytest.mark.parametrize("storage", ["float32", "bfloat16", "bfloat16_row", "rmsprop_row"])
def test_learned_poses_with_every_storage_of_the_moments(storage):
    gaussians, batch = small_scene(96, seed=203, sh_degree=2, size=(80, 64), focal=120.0)
    config = TrainConfig(
        sh_degree=2,
        sh_degree_interval=1,
        shN_moments=storage,
        pose_opt=True,
        pose_opt_lr=1e-3,
        use_bucketing=False,
    )
    results = {b: _train_on(b, gaussians, batch, config, range(3)) for b in _BACKENDS}
    assert np.any(results["jax"][1]["params.shN"] != np.asarray(gaussians.shN))
    _assert_training_close(results["jax"], results["cute"], rel_tol=1e-3)
    _assert_training_close(results["jax"], results["pallas"], rel_tol=1e-3)


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
@pytest.mark.filterwarnings("ignore:DefaultStrategy does not add Gaussians")
@pytest.mark.parametrize(
    "options",
    [
        {"shN_moments": "float32"},
        {"shN_moments": "bfloat16"},
        {"shN_moments": "bfloat16_row"},
        {"shN_moments": "rmsprop_row"},
        {"method": "2dgs", "normal_loss_weight": 0.05, "normal_start_iter": 0},
        {"method": "3dgut"},
        {"opacity_reg": 0.01, "scale_reg": 0.01},
    ],
    ids=lambda options: "-".join(map(str, options.values())),
)
def test_several_cameras_agree(options):
    gaussians, batch = small_scene(96, seed=204, sh_degree=2, size=(80, 64), focal=120.0)
    config = TrainConfig(
        sh_degree=2, sh_degree_interval=1, means_lr=1e-7, use_bucketing=False, **options
    )
    views = seen_from(batch, 0.1, -0.2, 0.3)
    results = {b: _train_on(b, gaussians, views, config, range(4)) for b in _BACKENDS}
    # If the gradients of the cameras cancel, the sign of the sum can depend on the rounding of
    # those of the colors. The first updates of Adam only depend on this sign.
    shN = {b: arrays.pop("params.shN") for b, (_, arrays) in results.items()}
    assert np.any(shN["jax"])
    for backend in ("cute", "pallas"):
        _assert_training_close(results["jax"], results[backend], rel_tol=2e-4)
        assert _rel_l2(shN[backend], shN["jax"]) < 2e-2


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_trainer_multistep_mcmc():
    """The back ends agree without the noise of MCMC, and the kernels also with it."""
    gaussians, batch = small_scene(96, seed=202, sh_degree=3, size=(80, 64), focal=120.0)

    def run(backend: str, **strategy):
        config = TrainConfig(
            strategy=MCMCStrategy(**strategy), opacity_reg=0.01, scale_reg=0.01, use_bucketing=False
        )
        return _train_on(backend, gaussians, batch, config, range(2))

    # Both Pallas and CuTe use in-kernel Philox4x32-10 + Box-Muller for MCMC noise
    # (distinct PRNG stream from JAX Threefry): check CuTe vs Pallas parity directly,
    # exact state parity with JAX at noise_lr=0, and verify noisy paths perturb means.
    noisy = {b: run(b) for b in _BACKENDS}
    still = {b: run(b, noise_lr=0.0) for b in _BACKENDS}
    _assert_training_close(noisy["pallas"], noisy["cute"])
    _assert_training_close(noisy["pallas"], run("pallas"), rel_tol=1e-5)
    _assert_training_close(still["jax"], still["cute"])
    _assert_training_close(still["jax"], still["pallas"])
    for backend in ("cute", "pallas"):
        assert abs(noisy[backend][0][0] - noisy["jax"][0][0]) < 1e-5
        means, still_means = (x[backend][1]["params.means"] for x in (noisy, still))
        assert _rel_l2(means, still_means) > 0.0


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_trainer_bucketing_parity():
    """The back ends also agree with rows of padding."""
    gaussians, batch = small_scene(73, seed=303, sh_degree=3, size=(80, 64), focal=120.0)
    config = TrainConfig(opacity_reg=0.01, scale_reg=0.01, bucket_min_size=128)
    results = {b: _train_on(b, gaussians, batch, config, range(2)) for b in _BACKENDS}
    _assert_training_close(results["jax"], results["cute"])
    _assert_training_close(results["jax"], results["pallas"])
