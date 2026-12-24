# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""P1.2 Trainer MCMC bucketing fusion, bounded JIT cache, and async Grain train() tests."""

from __future__ import annotations

import dataclasses
import gc
import inspect
import os
import re
from collections import OrderedDict
from pathlib import Path
from types import SimpleNamespace

import grain
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from PIL import Image

from splatax.data import (
    DEFAULT_NUM_WORKERS,
    ColmapCamera,
    Frame,
    make_u8_to_f32_transfer,
    parse_cache_images_arg,
    pinned_host_sharding,
    prefetch_to_device,
    resolve_cache_images,
    training_frame_dataloader,
)
from splatax.io_manager.colmap import ColmapDataset, ColmapParser
from splatax.scene import GaussianScene
from splatax.strategy.ops import (
    DEFAULT_MCMC_OPACITY_K,
    DEFAULT_MCMC_OPACITY_T,
    inject_noise_to_position,
)
from splatax.training import (
    TrainConfig,
    Trainer,
    apply_ppisp,
    create_splats_from_points,
    train,
    trainer as trainer_module,
)
from splatax.utils import normalized_quat_to_rotmat


def _make_trainer_inputs(n: int = 73, seed: int = 404):
    rng = np.random.default_rng(seed)
    pts = jnp.asarray(rng.uniform(-0.7, 0.7, size=(n, 3)), dtype=jnp.float32)
    pts = pts.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 4.5, size=(n,)), dtype=jnp.float32))
    cols = jnp.asarray(rng.uniform(0.1, 0.9, size=(n, 3)), dtype=jnp.float32)
    aniso_scales = jnp.asarray(rng.uniform(-3.0, -1.6, size=(n, 3)), dtype=jnp.float32)
    quats = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.array([[[64.0, 0.0, 24.0], [0.0, 64.0, 20.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 40, 48, 3)), dtype=jnp.float32)
    return pts, cols, aniso_scales, quats, viewmats, Ks, tgt


def _build_scene(pts, cols, scales, quats, sh_degree: int = 2):
    scene = create_splats_from_points(pts, cols, sh_degree=sh_degree)
    scene.splats["scales"].set_value(scales)
    scene.splats["quats"].set_value(quats)
    return scene


@pytest.mark.parametrize("bucket", [False, True])
@pytest.mark.parametrize("strategy", ["default", "mcmc"])
def test_frozen_splats_survive_donation_and_refinement(bucket, strategy):
    pts, cols, scales, quats, vm, ks, target = _make_trainer_inputs(n=22)
    state = _build_scene(pts, cols, scales, quats).state_dict()
    frozen = ("means", "sh0", "shN")
    for name in frozen:
        state["splats_requires_grad"][name] = False
    scene = GaussianScene.from_state_dict(state)
    trainer = Trainer(
        scene,
        TrainConfig(
            strategy=strategy,
            use_bucketing=bucket,
            bucket_min_size=32,
            sh_degree=2,
            sh_degree_interval=1,
        ),
    )
    assert not set(frozen).intersection(trainer.optimizers)
    trainer.strategy.refine_start_iter = 0
    trainer.strategy.refine_every = 3
    if strategy == "default":
        trainer.strategy.grow_grad2d = -1.0
        trainer.strategy.grow_scale3d = 10.0
    for step in range(1, 5):
        metrics = trainer.train_step(step, vm, ks, target)
        if step in (2, 4):
            for name in frozen:
                values = scene.splats[name].get_value()
                assert len(values) == metrics["num_gaussians"]
                np.testing.assert_array_equal(values[:22], state["splats"][name])
            scene.validate()
    assert scene.num_gaussians() > 22


def test_training_empty_scene_is_rejected_before_compilation():
    pts, cols, _, _, vm, ks, target = _make_trainer_inputs(n=0)
    trainer = Trainer(create_splats_from_points(pts, cols))
    with pytest.raises(ValueError, match="empty Gaussian"):
        trainer.train_step(0, vm, ks, target)
    assert not trainer._jit_step_cache


@pytest.mark.parametrize("options", [{}, {"strategy": "mcmc", "pose_opt": True}])
@pytest.mark.parametrize("bucket", [False, True])
@pytest.mark.parametrize("committed", [False, True])
def test_training_step_compiles_once_per_shape(monkeypatch, bucket, committed, options):
    """A step reads the intersection record of the last one, or an empty record after a check."""
    monkeypatch.setattr(trainer_module, "_SHARED_JIT_STEP_CACHE", OrderedDict())
    pts, cols, _, _, viewmats, Ks, target = _make_trainer_inputs(n=64)
    if committed:  # as the data loader does on a GPU
        mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("host",))
        target = jax.device_put(target, jax.NamedSharding(mesh, jax.sharding.PartitionSpec()))
    config = TrainConfig(use_bucketing=bucket, **options)
    trainer = Trainer(create_splats_from_points(pts, cols), config, num_views=1)
    image_ids = jnp.zeros(1, dtype=jnp.int32)
    for step in (0, 21, 22, 23):  # only step 0 is checked
        trainer.train_step(step, viewmats, Ks, target, image_ids=image_ids, sync_loss=False)
    (compiled,) = trainer._jit_step_cache.values()
    assert compiled._cache_size() == 1


def test_checked_steps_reuse_the_empty_intersection_record(monkeypatch):
    """Sending a new empty record to the GPU for every checked step costs about 0.07 ms."""
    pts, cols, _, _, *batch = _make_trainer_inputs(n=64)
    trainer = Trainer(create_splats_from_points(pts, cols), TrainConfig())
    trainer.train_step(0, *batch)
    put, transfers = trainer_module._put_on_device, []
    monkeypatch.setattr(trainer_module, "_put_on_device", lambda *a: transfers.append(a) or put(*a))
    for step in (1, 2, 3):  # with sync_loss=True, every step is checked
        trainer.train_step(step, *batch)
    assert not transfers


@pytest.mark.parametrize("depth", ["expected", "accumulated"])
def test_2dgs_geometry_schedule_parity(depth):
    pts = jnp.array([[0.0, 0.0, 2.0], [0.1, 0.0, 3.0]])
    vm = jnp.eye(4)[None]
    K = jnp.array([[[16.0, 0, 8], [0, 16.0, 8], [0, 0, 1]]])
    target = jnp.ones((1, 16, 16, 3))

    def losses(jit, packed):
        cfg = TrainConfig(
            mode="2dgs",
            use_jit=jit,
            packed=packed,
            sh_degree=1,
            normal_loss_weight=0.5,
            normal_loss_depth=depth,
            normal_start_iter=2,
            dist_loss_weight=1.0,
            dist_start_iter=1,
        )
        scene = create_splats_from_points(pts, jnp.ones_like(pts), sh_degree=1, init_opacity=0.7)
        trainer = Trainer(scene, cfg)
        return [trainer.train_step(i, vm, K, target)["loss"] for i in (1, 2, 3)]

    reference = losses(True, False)
    np.testing.assert_allclose(losses(False, False), reference, atol=1e-5)
    np.testing.assert_allclose(losses(True, True), reference, atol=1e-5)


def test_inject_noise_to_position_jit_matches_explicit_covar():
    """JITted inject_noise_to_position matches explicit Sigma = R diag(s^2) R^T formulation."""
    rng = np.random.default_rng(17)
    n = 64
    means = jnp.asarray(rng.standard_normal((n, 3)), dtype=jnp.float32)
    log_scales = jnp.asarray(rng.uniform(-3.0, -0.5, size=(n, 3)), dtype=jnp.float32)
    quats = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    opas_logit = jnp.asarray(rng.uniform(-5.0, 2.0, size=(n,)), dtype=jnp.float32)

    key0 = jax.random.key(99)
    # Reference formula
    _, sub_ref = jax.random.split(key0)
    opas = jax.nn.sigmoid(opas_logit)
    scales = jnp.exp(log_scales)
    rot = normalized_quat_to_rotmat(quats)
    rs = rot * scales[:, None, :]
    covar = jnp.einsum("nij,nkj->nik", rs, rs)
    w = jax.nn.sigmoid(-DEFAULT_MCMC_OPACITY_K * (opas - DEFAULT_MCMC_OPACITY_T)) * 0.25
    eps = jax.random.normal(sub_ref, means.shape, dtype=jnp.float32)
    ref_means = means + jnp.einsum("nij,nj->ni", covar, w[:, None] * eps)

    params = {
        "means": means,
        "scales": log_scales,
        "quats": quats,
        "opacities": opas_logit,
    }
    state = {"_rng_key": key0}
    inject_noise_to_position(params, {}, state, noise_scale=0.25)

    np.testing.assert_allclose(
        np.asarray(params["means"]), np.asarray(ref_means), atol=1e-5, rtol=1e-5
    )
    assert not bool(
        jnp.array_equal(jax.random.key_data(state["_rng_key"]), jax.random.key_data(key0))
    )


@pytest.mark.parametrize("mode", ["3dgs", "3dgut"])
def test_trainer_mcmc_bucketing_fused_zero_flush_and_parity(mode: str):
    """MCMC + use_bucketing=True stays in-bucket on non-refine steps, protects tail, matches unbucketed."""
    pts, cols, scales, quats, viewmats, Ks, tgt = _make_trainer_inputs(n=73, seed=505)

    cfg_b = TrainConfig(
        mode=mode,
        strategy="mcmc",
        sh_degree=2,
        opacity_reg=0.01,
        scale_reg=0.01,
        use_jit=True,
        packed=False,
        tile_size=16,
        use_bucketing=True,
        bucket_min_size=128,
    )
    cfg_u = TrainConfig(
        mode=mode,
        strategy="mcmc",
        sh_degree=2,
        opacity_reg=0.01,
        scale_reg=0.01,
        use_jit=True,
        packed=False,
        tile_size=16,
        use_bucketing=False,
    )

    tr_b = Trainer(_build_scene(pts, cols, scales, quats, sh_degree=2), cfg_b)
    tr_u = Trainer(_build_scene(pts, cols, scales, quats, sh_degree=2), cfg_u)

    # Trigger MCMC refinement at step 4 only (steps 0,1,2,3,5 are non-refine!)
    for tr in (tr_b, tr_u):
        tr.strategy.refine_start_iter = 1
        tr.strategy.refine_every = 4
        tr.strategy.refine_stop_iter = 10

    flush_drop_calls = []
    orig_flush_drop = tr_b._flush_and_drop_bucket

    def _spy_flush_drop():
        if tr_b._bucket is not None:
            flush_drop_calls.append(True)
        return orig_flush_drop()

    tr_b._flush_and_drop_bucket = _spy_flush_drop  # type: ignore[method-assign]

    # Steps 0..3: non-refine -> bucket MUST stay hot with ZERO flush-and-drop calls!
    for step in range(4):
        m_b = tr_b.train_step(step, viewmats, Ks, tgt)
        m_u = tr_u.train_step(step, viewmats, Ks, tgt)
        np.testing.assert_allclose(m_b["loss"], m_u["loss"], atol=1e-4, rtol=1e-4)
        assert tr_b._bucket is not None
        assert len(flush_drop_calls) == 0, f"Unexpected bucket flush on non-refine MCMC step {step}"
        # Sentinel padded tail [73:128] MUST remain untouched at 1e12 despite SGLD noise!
        tail_means = np.asarray(tr_b._bucket["params"]["means"][73:])
        np.testing.assert_array_equal(tail_means, np.full((128 - 73, 3), 1e12, dtype=np.float32))

    # Step 4: refine step -> in-bucket GPU gather refine with ZERO full bucket flush-and-drop
    m_b4 = tr_b.train_step(4, viewmats, Ks, tgt)
    m_u4 = tr_u.train_step(4, viewmats, Ks, tgt)
    np.testing.assert_allclose(m_b4["loss"], m_u4["loss"], atol=1e-4, rtol=1e-4)
    assert len(flush_drop_calls) == 0, (
        f"Expected 0 full bucket flushes on in-bucket MCMC refine step 4, got {len(flush_drop_calls)}"
    )
    assert m_b4["num_gaussians"] == m_u4["num_gaussians"]
    assert m_b4["num_gaussians"] > 73

    # Step 5: non-refine again -> keeps bucket hot with zero flush-drop
    m_b5 = tr_b.train_step(5, viewmats, Ks, tgt)
    m_u5 = tr_u.train_step(5, viewmats, Ks, tgt)
    np.testing.assert_allclose(m_b5["loss"], m_u5["loss"], atol=5e-4, rtol=5e-4)
    assert tr_b._bucket is not None
    assert len(flush_drop_calls) == 0

    # Sync bucket and verify full parameter + RNG parity
    tr_b.sync_bucket()
    for k in ("means", "scales", "quats", "opacities", "sh0", "shN"):
        np.testing.assert_allclose(
            np.asarray(tr_b.scene.splats[k].get_value()),
            np.asarray(tr_u.scene.splats[k].get_value()),
            atol=2e-3,
            rtol=2e-3,
            err_msg=f"Bucketed vs unbucketed MCMC mismatch on {k} ({mode})",
        )
    assert bool(
        jnp.array_equal(
            jax.random.key_data(tr_b.strategy_state["_rng_key"]),
            jax.random.key_data(tr_u.strategy_state["_rng_key"]),
        )
    )


def _spy_calls(obj, name: str) -> list:
    """Wrap ``obj.name`` so that the result of every call is recorded in the returned list."""
    calls: list = []
    orig = getattr(obj, name)

    def _spy(*args, **kwargs):
        calls.append(orig(*args, **kwargs))
        return calls[-1]

    setattr(obj, name, _spy)
    return calls


def _assert_splats_and_rng_match(tr_b: Trainer, tr_u: Trainer) -> None:
    tr_b.sync_bucket()
    for k in ("means", "scales", "quats", "opacities", "sh0", "shN"):
        np.testing.assert_allclose(
            np.asarray(tr_b.scene.splats[k].get_value()),
            np.asarray(tr_u.scene.splats[k].get_value()),
            atol=2e-3,
            rtol=2e-3,
            err_msg=f"Exactly full bucket vs unbucketed mismatch on {k}",
        )
    assert bool(
        jnp.array_equal(
            jax.random.key_data(tr_b.strategy_state["_rng_key"]),
            jax.random.key_data(tr_u.strategy_state["_rng_key"]),
        )
    )


def test_trainer_mcmc_exactly_full_bucket_stays_resident_and_matches_unbucketed():
    """A count that exactly fills its bucket keeps the in-bucket refine (no host fallback)."""
    n0, cap = 61, 64
    pts, cols, scales, quats, viewmats, Ks, tgt = _make_trainer_inputs(n=n0, seed=515)
    # Twelve faint Gaussians (opacity 0.018): alive at the default min_opacity, dead once it is
    # raised to 0.05. The tiny opacity learning rate keeps them there until the second refine.
    opacities = jnp.asarray(np.where(np.arange(n0) < 12, -4.0, 0.0), dtype=jnp.float32)
    common = dict(
        mode="3dgs",
        strategy="mcmc",
        sh_degree=2,
        opacities_lr=1e-4,
        opacity_reg=0.01,
        scale_reg=0.01,
        use_jit=True,
        packed=False,
        tile_size=16,
        cap_max=cap,
    )
    trainers = []
    for bucket_kw in ({"use_bucketing": True, "bucket_min_size": cap}, {"use_bucketing": False}):
        scene = _build_scene(pts, cols, scales, quats, sh_degree=2)
        scene.splats["opacities"].set_value(opacities)
        tr = Trainer(scene, TrainConfig(**common, **bucket_kw))  # type: ignore[arg-type]
        tr.strategy.refine_start_iter = 1
        tr.strategy.refine_every = 4
        tr.strategy.refine_stop_iter = 10
        trainers.append(tr)
    tr_b, tr_u = trainers
    host_refines = _spy_calls(tr_b.strategy, "step_post_backward")
    bucket_builds = _spy_calls(tr_b, "_pad_splats_and_moments")

    def _num_faint_unbucketed() -> int:
        opa = jax.nn.sigmoid(tr_u.scene.splats["opacities"].get_value())
        return int(jnp.sum(opa < 0.03))

    # Step 4 grows 61 -> 64 (the bucket becomes exactly full); step 8 relocates while it is full.
    for step in range(10):
        if step == 8:
            assert _num_faint_unbucketed() >= 12
            for tr in (tr_b, tr_u):
                tr.strategy.min_opacity = 0.05
        m_b = tr_b.train_step(step, viewmats, Ks, tgt)
        m_u = tr_u.train_step(step, viewmats, Ks, tgt)
        np.testing.assert_allclose(m_b["loss"], m_u["loss"], atol=5e-4, rtol=5e-4)
        assert m_b["num_gaussians"] == m_u["num_gaussians"] == (n0 if step < 4 else cap)
        assert tr_b._bucket is not None and tr_b._bucket["cap"] == cap, f"bucket lost at {step}"
        if step == 8:
            assert _num_faint_unbucketed() == 0, "the faint Gaussians were not relocated"
    assert not host_refines, "exactly full bucket fell back to the strategy's host refine"
    assert len(bucket_builds) == 1, "the bucket was rebuilt from the scene"
    _assert_splats_and_rng_match(tr_b, tr_u)


def test_trainer_default_exactly_full_bucket_refines_in_bucket_and_matches_unbucketed():
    """A scene that starts exactly at a bucket capacity trains and densifies in the bucket."""
    n0 = 64
    pts, cols, scales, quats, viewmats, Ks, tgt = _make_trainer_inputs(n=n0, seed=616)
    common = dict(
        mode="3dgs",
        strategy="default",
        sh_degree=2,
        use_jit=True,
        packed=False,
        tile_size=16,
    )
    trainers = []
    for bucket_kw in ({"use_bucketing": True, "bucket_min_size": n0}, {"use_bucketing": False}):
        scene = _build_scene(pts, cols, scales, quats, sh_degree=2)
        tr = Trainer(scene, TrainConfig(**common, **bucket_kw))  # type: ignore[arg-type]
        tr.strategy.refine_start_iter = 1
        tr.strategy.refine_every = 4
        tr.strategy.grow_grad2d = 1e-6
        trainers.append(tr)
    tr_b, tr_u = trainers
    host_refines = _spy_calls(tr_b.strategy, "_refine_and_reset_fused")
    bucket_builds = _spy_calls(tr_b, "_pad_splats_and_moments")

    # Steps 0..3 run exactly full (64 of 64); step 4 densifies out of that bucket.
    for step in range(6):
        m_b = tr_b.train_step(step, viewmats, Ks, tgt)
        m_u = tr_u.train_step(step, viewmats, Ks, tgt)
        np.testing.assert_allclose(m_b["loss"], m_u["loss"], atol=5e-4, rtol=5e-4)
        assert m_b["num_gaussians"] == m_u["num_gaussians"]
        assert tr_b._bucket is not None, f"bucket lost at {step}"
        if step < 4:
            assert tr_b._bucket["n"] == tr_b._bucket["cap"] == n0
    assert m_b["num_gaussians"] > n0
    assert not host_refines, "exactly full bucket fell back to the strategy's host refine"
    assert len(bucket_builds) == 1, "the bucket was rebuilt from the scene"
    _assert_splats_and_rng_match(tr_b, tr_u)


def test_trainer_default_bucketed_refines_match_unbucketed_host_refines():
    """Growing, pruning, an opacity reset and the scene bookkeeping agree over three refines."""
    n0 = 61
    pts, cols, scales, quats, viewmats, Ks, tgt = _make_trainer_inputs(n=n0, seed=717)
    common = dict(
        mode="3dgs",
        strategy="default",
        sh_degree=2,
        use_jit=True,
        packed=False,
        tile_size=16,
    )
    trainers = []
    for bucket_kw in ({"use_bucketing": True, "bucket_min_size": 64}, {"use_bucketing": False}):
        scene = _build_scene(pts, cols, scales, quats, sh_degree=2)
        # Eight Gaussians far below prune_opa, and a tag per Gaussian for the scene hooks to carry.
        opacities = scene.splats["opacities"].get_value()
        scene.splats["opacities"].set_value(opacities.at[:8].set(-6.0))
        scene.signal = {"tag": jnp.arange(n0, dtype=jnp.float32)}
        tr = Trainer(scene, TrainConfig(**common, **bucket_kw))  # type: ignore[arg-type]
        tr.strategy.refine_start_iter = 1
        tr.strategy.refine_every = 3
        tr.strategy.reset_every = 6
        tr.strategy.refine_scale2d_stop_iter = 100  # the screen-size statistic takes part
        tr.strategy.revised_opacity = True
        tr.strategy.grow_grad2d = 1e-3
        tr.strategy.grow_scale3d = 0.14  # duplicates below, splits above
        tr.strategy.grow_scale2d = 0.16
        tr.strategy.prune_opa = 0.08
        tr.strategy.prune_scale3d = 0.17
        tr.strategy.prune_scale2d = 0.13
        trainers.append(tr)
    tr_b, tr_u = trainers
    bucket_host_refines = _spy_calls(tr_b.strategy, "_refine_and_reset_fused")
    host_refines = _spy_calls(tr_u.strategy, "_refine_and_reset_fused")

    # Refines at steps 3, 6 (together with the opacity reset) and 9 (oversized ones are pruned too).
    for step in range(11):
        m_b = tr_b.train_step(step, viewmats, Ks, tgt)
        m_u = tr_u.train_step(step, viewmats, Ks, tgt)
        np.testing.assert_allclose(m_b["loss"], m_u["loss"], atol=5e-4, rtol=5e-4)
        assert m_b["num_gaussians"] == m_u["num_gaussians"], f"count differs at {step}"
    # (n_dupli, n_split, n_prune) of the three host refines: each one duplicates and splits,
    # the first prunes by opacity and the last by size.
    assert len(host_refines) == 3
    assert all(n_dupli > 0 and n_split > 0 for n_dupli, n_split, _ in host_refines)
    assert host_refines[0][2] > 0 and host_refines[2][2] > 0
    assert not bucket_host_refines, "the bucketed trainer fell back to the strategy's host refine"
    _assert_splats_and_rng_match(tr_b, tr_u)
    np.testing.assert_array_equal(
        np.asarray(tr_b.scene.signal["tag"]), np.asarray(tr_u.scene.signal["tag"])
    )
    np.testing.assert_array_equal(
        np.asarray(tr_b.scene.component_index), np.asarray(tr_u.scene.component_index)
    )


def _live_bytes() -> int:
    """Bytes of every array that is alive on the default backend."""
    gc.collect()
    return sum(a.nbytes for a in jax.live_arrays())


@pytest.mark.parametrize("strategy,stop", [("default", 10), ("default", 1), ("mcmc", 10)])
def test_failed_step_keeps_live_bucket_and_can_retry(strategy, stop):
    pts, cols, scales, quats, vm, ks, target = _make_trainer_inputs(n=12)
    cfg = TrainConfig(strategy=strategy, sh_degree=2, use_bucketing=True, bucket_min_size=16)
    tr = Trainer(_build_scene(pts, cols, scales, quats), cfg)
    tr.strategy.refine_stop_iter = stop
    tr.train_step(0, vm, ks, target)
    before = tr._bucket
    assert before is not None and tr._bucket_dirty
    with pytest.raises((TypeError, ValueError)):
        tr.train_step(1, vm, ks, target[..., :2])
    assert tr._bucket is before and tr._bucket_dirty
    assert tr._raw_num_gaussians() == 12
    assert tr.train_step(1, vm, ks, target)["num_gaussians"] == 12
    tr.sync_bucket()
    tr.scene.validate()


def test_error_after_donation_keeps_completed_step(monkeypatch):
    pts, cols, scales, quats, vm, ks, target = _make_trainer_inputs(n=12)
    cfg = TrainConfig(sh_degree=2, use_bucketing=True, bucket_min_size=16)
    tr = Trainer(_build_scene(pts, cols, scales, quats), cfg)
    tr.train_step(0, vm, ks, target)
    before = np.asarray(tr._bucket["params"]["means"][:12]).copy()

    def fail_check(*args):
        raise RuntimeError("post-step check failed")

    with monkeypatch.context() as mp:
        mp.setattr(tr, "_note_isect_stat", fail_check)
        with pytest.raises(RuntimeError, match="post-step check failed"):
            tr.train_step(1, vm, ks, target)
    tr.sync_bucket()
    after = np.asarray(tr.scene.splats["means"].get_value())
    assert after.shape == before.shape and not np.array_equal(before, after)
    assert tr.train_step(2, vm, ks, target)["num_gaussians"] == 12


@pytest.mark.parametrize("failing", ["first step", "evaluation"])
def test_failed_upload_keeps_the_model(monkeypatch, failing):
    """The model survives if there is no device memory for the arrays that replace the others."""
    pts, cols, scales, quats, *batch = _make_trainer_inputs(n=12)
    cfg = TrainConfig(sh_degree=2, use_bucketing=True, bucket_min_size=16)
    tr = Trainer(_build_scene(pts, cols, scales, quats), cfg)
    if failing == "evaluation":
        tr.train_step(0, *batch)
        want = {k: np.asarray(v)[:12].copy() for k, v in tr._bucket["params"].items()}
    else:
        want = {k: np.asarray(p.get_value()).copy() for k, p in tr.scene.splats.items()}
    put, uploads = trainer_module._put_on_device, []

    def out_of_memory(x, device):
        uploads.append(x)
        if len(uploads) == 5:
            raise RuntimeError("RESOURCE_EXHAUSTED")
        return put(x, device)

    with monkeypatch.context() as mp:
        mp.setattr(trainer_module, "_put_on_device", out_of_memory)
        with pytest.raises(RuntimeError, match="RESOURCE_EXHAUSTED"):
            if failing == "evaluation":
                tr.evaluate([SimpleNamespace()])
            else:
                tr.train_step(0, *batch)
    for name, values in want.items():
        np.testing.assert_array_equal(tr.scene.splats[name].get_value(), values)
    assert tr.train_step(1, *batch)["num_gaussians"] == 12


def test_compiled_step_combines_optional_inputs_without_recompiling():
    pts, cols, scales, quats, vm, ks, target = _make_trainer_inputs(n=12)
    cfg = TrainConfig(
        strategy="mcmc",
        sh_degree=2,
        use_bucketing=True,
        bucket_min_size=16,
        pose_opt=True,
        post_processing="ppisp",
        depth_loss=True,
        shN_moment_dtype="bfloat16",
        tile_bwd_keep_ratio=0.75,
        tile_bwd_start_iter=1,
    )
    tr = Trainer(_build_scene(pts, cols, scales, quats), cfg)
    for step in range(2):
        result = tr.train_step(
            step,
            vm,
            ks,
            target,
            depth_points=jnp.array([[24.0, 20.0]]),
            depth_values=jnp.array([3.0]),
        )
        assert np.isfinite(result["loss"])
    assert len(tr._jit_step_cache) == 1
    assert tr._bucket["exp_avg_sqs"]["shN"].dtype == jnp.bfloat16
    assert tr._bucket["mcmc_rng_key"] is not None
    assert jnp.any(tr.pose_module.embeds.get_value() != 0)
    assert jnp.any(tr.ppisp.exposure.get_value() != 0)


@pytest.mark.parametrize("strategy", ["default", "mcmc"])
def test_trainer_bucketed_keeps_no_copy_of_the_state_next_to_the_bucket(strategy: str):
    """While it trains, a bucketed trainer holds the bucket and no second copy of the state."""
    base = _live_bytes()
    n0 = 500
    inputs = _make_trainer_inputs(n=n0, seed=818)
    pts, cols, scales, quats, viewmats, Ks, tgt = inputs
    cfg = TrainConfig(
        mode="3dgs",
        strategy=strategy,  # type: ignore[arg-type]
        sh_degree=2,
        use_jit=True,
        packed=False,
        tile_size=16,
        use_bucketing=True,
        bucket_min_size=64,
        cap_max=3 * n0,
    )
    tr = Trainer(_build_scene(pts, cols, scales, quats, sh_degree=2), cfg)
    tr.strategy.refine_start_iter = 1
    tr.strategy.refine_every = 3
    if strategy == "default":
        tr.strategy.grow_grad2d = 1e-6

    def bucket_and_rest() -> tuple[int, int]:
        """Bytes of the bucket's parameters and moments, and of all else this test keeps alive."""
        b = tr._bucket
        bucket = sum(
            a.nbytes for d in (b["params"], b["exp_avgs"], b["exp_avg_sqs"]) for a in d.values()
        )
        return bucket, _live_bytes() - base - sum(a.nbytes for a in inputs) - bucket

    tr.train_step(0, viewmats, Ks, tgt)
    bucket, rest = bucket_and_rest()
    assert rest < 0.2 * bucket, "the initial arrays stayed next to the bucket"

    for step in range(1, 6):
        tr.train_step(step, viewmats, Ks, tgt)
    tr.sync_bucket()
    means = tr.scene.splats["means"].get_value()
    means_np = np.asarray(means).copy()
    bucket, rest = bucket_and_rest()
    assert rest > 0.2 * bucket, "the measurement does not see the arrays of the sync"

    metrics = tr.train_step(6, viewmats, Ks, tgt)  # a refine step
    np.testing.assert_array_equal(np.asarray(means), means_np)  # an array handed out stays valid
    del means
    bucket, rest = bucket_and_rest()
    assert rest < 0.2 * bucket, "the synced arrays stayed next to the bucket"
    # nnx.state does not run the hooks that synchronize. It must not return empty arrays silently.
    with pytest.raises(RuntimeError, match="deleted"):
        jax.device_get(nnx.state(tr.scene))
    tr.sync_bucket()
    state = jax.device_get(nnx.state(tr.scene))
    assert {len(x) for x in jax.tree.leaves(state)} == {metrics["num_gaussians"]}


@pytest.mark.parametrize("strategy", ["default", "mcmc"])
def test_bucketed_training_and_evaluation_hold_the_model_once(monkeypatch, strategy):
    """The padded arrays and those of the scene never take up memory at the same time."""
    pts, cols, scales, quats, *batch = _make_trainer_inputs(n=900, seed=819)
    base = _live_bytes()
    cfg = TrainConfig(strategy=strategy, sh_degree=2, use_bucketing=True)
    tr = Trainer(_build_scene(pts, cols, scales, quats), cfg)
    model = 3 * sum(p.get_value().nbytes for p in tr.scene.splats.values())  # with both moments
    copies = []

    def recording(function):
        def call(*args):
            copies.append((_live_bytes() - base) / model)
            return function(*args)

        return call

    get_step = Trainer._get_jit_step
    monkeypatch.setattr(Trainer, "_get_jit_step", lambda *args: recording(get_step(*args)))
    if jax.default_backend() == "gpu":  # On the CPU, an upload can share the memory of its source.
        put = recording(trainer_module._put_on_device)
        monkeypatch.setattr(trainer_module, "_put_on_device", put)

    def lpips_fn(*_):
        assert tr._bucket is None
        return jnp.float32(0.0)

    camera = ColmapCamera(np.eye(4), 64.0, 64.0, 24.0, 20.0, 48, 40)
    frame = SimpleNamespace(camera=camera, camera_idx=0, mask=None, load_image=lambda: batch[2][0])
    tr.train_step(0, *batch)
    tr.evaluate([frame], lpips_fn=lpips_fn)
    tr.train_step(1, *batch)
    tr.export(os.devnull)
    assert len(copies) >= 2 and max(copies) < 1.5, copies


def test_trainer_bounded_lru_jit_step_cache():
    """_jit_step_cache enforces jit_cache_maxsize with LRU eviction."""
    pts, cols, scales, quats, viewmats, Ks, _ = _make_trainer_inputs(n=32, seed=606)
    cfg = TrainConfig(
        mode="3dgs",
        strategy="default",
        sh_degree=2,
        sh_degree_interval=1,
        use_jit=True,
        use_bucketing=False,
        jit_cache_maxsize=2,
    )
    tr = Trainer(_build_scene(pts, cols, scales, quats, sh_degree=2), cfg)

    tgt_a = jnp.full((1, 16, 16, 3), 0.5, dtype=jnp.float32)
    tgt_b = jnp.full((1, 16, 32, 3), 0.5, dtype=jnp.float32)
    tgt_c = jnp.full((1, 32, 16, 3), 0.5, dtype=jnp.float32)
    # 3 distinct image shapes -> 3 distinct keys, cache maxsize=2
    tr.train_step(0, viewmats, Ks, tgt_a)
    assert len(tr._jit_step_cache) == 1
    key0 = next(iter(tr._jit_step_cache.keys()))

    tr.train_step(1, viewmats, Ks, tgt_b)
    assert len(tr._jit_step_cache) == 2

    # Touch tgt_a again so key0 becomes MRU and key1 becomes LRU
    tr.train_step(0, viewmats, Ks, tgt_a)
    assert list(tr._jit_step_cache.keys())[-1] == key0

    # Insert 3rd key (tgt_c) -> evicts key1, keeps key0 and key2
    tr.train_step(2, viewmats, Ks, tgt_c)
    assert len(tr._jit_step_cache) == 2
    assert key0 in tr._jit_step_cache


def test_train_helper_uses_grain_and_async_sync_loss(tmp_path: Path, monkeypatch):
    """train() decodes via Grain image_dataset and only syncs loss on log steps."""
    W, H = 32, 24
    frames: list[Frame] = []
    for i in range(3):
        img_path = tmp_path / f"frame_{i}.png"
        arr = np.full((H, W, 3), 60 + 40 * i, dtype=np.uint8)
        Image.fromarray(arr).save(img_path)
        cam = ColmapCamera(
            world_to_camera=np.eye(4, dtype=np.float32),
            fx=32.0,
            fy=32.0,
            cx=W * 0.5,
            cy=H * 0.5,
            width=W,
            height=H,
        )
        frames.append(Frame(image_path=img_path, camera=cam))

    pts, cols, _, _, _, _, _ = _make_trainer_inputs(n=24, seed=707)
    sync_flags: list[bool] = []
    orig_train_step = Trainer.train_step

    def _spy_train_step(self, step, viewmats, Ks, target_rgb, *, sync_loss=True):
        sync_flags.append(bool(sync_loss))
        return orig_train_step(self, step, viewmats, Ks, target_rgb, sync_loss=sync_loss)

    monkeypatch.setattr(Trainer, "train_step", _spy_train_step)

    cfg = TrainConfig(
        max_steps=6,
        sh_degree=1,
        strategy="mcmc",
        use_jit=True,
        use_bucketing=True,
        bucket_min_size=32,
    )
    trainer = train(frames, pts, cols, cfg, log_every=4)
    assert sync_flags == [True, False, False, False, True, True]
    assert trainer.scene.num_gaussians() == 24
    assert bool(jnp.all(jnp.isfinite(trainer.scene.splats["means"].get_value())))


def _make_tiny_frames(
    tmp_path: Path, count: int = 7, width: int = 24, height: int = 16
) -> list[Frame]:
    frames: list[Frame] = []
    for i in range(count):
        img_path = tmp_path / f"img_{i:02d}.png"
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[..., 0] = (i * 31 + 10) % 256
        arr[..., 1] = (i * 53 + 20) % 256
        arr[..., 2] = (i * 71 + 30) % 256
        Image.fromarray(arr).save(img_path)
        cam = ColmapCamera(
            world_to_camera=np.eye(4, dtype=np.float32),
            fx=32.0,
            fy=32.0,
            cx=width * 0.5,
            cy=height * 0.5,
            width=width,
            height=height,
        )
        frames.append(Frame(image_path=img_path, camera=cam, image_id=i))
    return frames


def test_grain_index_sampler_dataloader_parity_resume_and_cache(tmp_path: Path):
    """IndexSampler + DataLoader matches raw IndexSampler across w=4 disk, cache=True, and resume."""
    assert DEFAULT_NUM_WORKERS == 4
    assert TrainConfig().num_workers == 4
    assert parse_cache_images_arg("true") is True
    assert parse_cache_images_arg("false") is False
    assert parse_cache_images_arg("auto") == "auto"
    assert resolve_cache_images("auto", 1024, auto_max_bytes=2048) is True
    assert resolve_cache_images("auto", 4096, auto_max_bytes=2048) is False

    frames = _make_tiny_frames(tmp_path, count=7)
    steps = 17
    start_step = 9
    raw_sampler = grain.samplers.IndexSampler(
        num_records=len(frames), shuffle=True, seed=123, num_epochs=3
    )
    expected_idxs = [int(raw_sampler[i].record_key) for i in range(steps)]
    u8_to_f32 = make_u8_to_f32_transfer()

    # 1. Default streaming mode (cache_images=False, worker_count=4 multiprocessing)
    dl_mp = training_frame_dataloader(frames, steps=steps, seed=123, cache_images=False)
    assert dl_mp._multiprocessing_options.num_workers == 4
    mp_items = list(dl_mp)
    assert [idx for idx, _ in mp_items] == expected_idxs

    # Exact resume parity with worker_count=4
    dl_mp_res = training_frame_dataloader(
        frames, steps=steps, start_step=start_step, seed=123, cache_images=False
    )
    res_mp_items = list(dl_mp_res)
    assert [idx for idx, _ in res_mp_items] == expected_idxs[start_step:]

    # 2. Cached Host RAM / pinned_host mode (in-process worker_count=0, zero IPC copy)
    dl_cache = training_frame_dataloader(
        frames, steps=steps, seed=123, cache_images=True, pin_memory=True
    )
    assert dl_cache._multiprocessing_options.num_workers == 0
    cache_items = list(dl_cache)
    assert [idx for idx, _ in cache_items] == expected_idxs

    # Verify pixel & GPU u8->f32 transfer parity between disk mp and pinned_host cached modes
    for (idx_mp, img_mp), (idx_c, img_c) in zip(mp_items, cache_items, strict=True):
        assert idx_mp == idx_c
        np.testing.assert_array_equal(np.asarray(img_mp), np.asarray(img_c))
        np.testing.assert_allclose(
            np.asarray(u8_to_f32(img_mp)),
            np.asarray(u8_to_f32(img_c)),
            atol=1e-6,
            rtol=1e-6,
        )

    # Exact resume parity in cached mode
    dl_cache_res = training_frame_dataloader(
        frames, steps=steps, start_step=start_step, seed=123, cache_images="auto"
    )
    assert [idx for idx, _ in dl_cache_res] == expected_idxs[start_step:]


def test_prefetch_to_device_keeps_the_items_and_uploads_one_item_early():
    """The loop gets the same images in the same order; on a GPU each one is uploaded, and
    taken from the loader, one item before the loop asks for it."""
    ahead = 0 if pinned_host_sharding()[1] is None else 1
    rng = np.random.default_rng(0)
    u8_to_f32 = make_u8_to_f32_transfer()

    def counted(items, taken):
        for item in items:
            taken.append(item[0])
            yield item

    for count in (0, 1, 2, 5):
        items = [(7 * i + 3, rng.integers(0, 256, (4, 6, 3), dtype=np.uint8)) for i in range(count)]
        taken: list[int] = []
        out = prefetch_to_device(counted(items, taken))
        for position, (src_index, src_image) in enumerate(items, start=1):
            index, image = next(out)
            assert index == src_index
            assert len(taken) == min(position + ahead, count)
            assert isinstance(image, jax.Array) == bool(ahead)
            np.testing.assert_array_equal(np.asarray(image), src_image)
            np.testing.assert_array_equal(
                np.asarray(u8_to_f32(image)), np.asarray(u8_to_f32(src_image))
            )
        assert next(out, None) is None


def test_colmap_dataset_preload_images_and_grain_dataloader(tmp_path: Path):
    """ColmapDataset.preload_images + to_grain_dataloader parity across disk w=4 and cached modes."""
    sparse = tmp_path / "sparse" / "0"
    imgs = tmp_path / "images"
    sparse.mkdir(parents=True)
    imgs.mkdir(parents=True)
    W, H, n_views = 20, 16, 6
    (sparse / "cameras.txt").write_text(
        f"1 PINHOLE {W} {H} 30.0 30.0 {W / 2} {H / 2}\n", encoding="utf-8"
    )
    img_lines = []
    for i in range(n_views):
        arr = np.full((H, W, 3), 25 + 35 * i, dtype=np.uint8)
        name = f"img_{i:02d}.png"
        Image.fromarray(arr).save(imgs / name)
        img_lines.append(f"{i + 1} 1 0 0 0 {0.1 * i:.3f} 0 0 1 {name}\n0 0 -1\n")
    (sparse / "images.txt").write_text("".join(img_lines), encoding="utf-8")
    (sparse / "points3D.txt").write_text("1 0 0 3 128 128 128 0.1\n", encoding="utf-8")

    parser = ColmapParser(tmp_path, factor=1, normalize=False, test_every=8)
    ds_uncached = ColmapDataset(parser, split="all", normalize_image=True)
    ds_cached = ColmapDataset(parser, split="all", normalize_image=True)
    assert ds_cached.estimate_cache_bytes() == n_views * W * H * 3

    # Uncached mp DataLoader (worker_count=4 default) with full metadata dicts
    dl_mp = ds_uncached.to_grain_dataloader(
        shuffle=True, seed=7, steps=11, cache_images=False, include_metadata=True
    )
    assert dl_mp._multiprocessing_options.num_workers == 4
    samples_mp = list(dl_mp)
    assert len(samples_mp) == 11

    # Preload images (pinned_host on GPU) & verify __getitem__ parity + DataLoader parity
    ds_cached.preload_images(num_workers=2, pin_memory=True)
    assert ds_cached.images is not None and len(ds_cached.images) == n_views
    if jax.devices()[0].platform == "gpu":
        assert getattr(ds_cached.images[0].sharding, "memory_kind", None) == "pinned_host"
    for i in range(n_views):
        np.testing.assert_allclose(
            np.asarray(ds_cached[i]["image"]),
            np.asarray(ds_uncached[i]["image"]),
            atol=1e-6,
        )

    dl_cached = ds_cached.to_grain_dataloader(
        shuffle=True, seed=7, steps=11, cache_images=True, include_metadata=False
    )
    assert dl_cached._multiprocessing_options.num_workers == 0
    pairs_cached = list(dl_cached)
    assert [s["image_id"] for s in samples_mp] == [idx for idx, _ in pairs_cached]
    for s_mp, (_, img_c) in zip(samples_mp, pairs_cached, strict=True):
        np.testing.assert_array_equal(np.asarray(s_mp["image"]), np.asarray(img_c))


def test_colmap_parser_prefer_png_downscale(tmp_path: Path):
    """ColmapParser(prefer_png=True) creates/uses lossless images_{f}_png over JPEG images_{f}."""
    sparse = tmp_path / "sparse" / "0"
    imgs = tmp_path / "images"
    imgs2 = tmp_path / "images_2"
    sparse.mkdir(parents=True)
    imgs.mkdir(parents=True)
    imgs2.mkdir(parents=True)
    W, H = 32, 24
    (sparse / "cameras.txt").write_text(
        f"1 PINHOLE {W} {H} 40.0 40.0 {W / 2} {H / 2}\n", encoding="utf-8"
    )
    arr = np.full((H, W, 3), 120, dtype=np.uint8)
    Image.fromarray(arr).save(imgs / "frame_00.jpg", quality=95)
    Image.fromarray(arr[::2, ::2]).save(imgs2 / "frame_00.jpg", quality=75)
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 frame_00.jpg\n0 0 -1\n", encoding="utf-8")
    (sparse / "points3D.txt").write_text("1 0 0 3 128 128 128 0.1\n", encoding="utf-8")

    p_png = ColmapParser(tmp_path, factor=2, normalize=False, prefer_png=True)
    assert p_png.image_paths[0].parent.name == "images_2_png"
    assert p_png.image_paths[0].suffix == ".png"
    assert p_png.imsize_dict[1] == (16, 12)

    p_jpg = ColmapParser(tmp_path, factor=2, normalize=False, prefer_png=False)
    assert p_jpg.image_paths[0].parent.name == "images_2"
    assert p_jpg.image_paths[0].suffix == ".jpg"


@pytest.mark.parametrize("bias_correction", [False, True])
def test_trainer_learning_rates_follow_group_names_and_edits(bias_correction: bool):
    pts, cols, scales, quats, vm, ks, target = _make_trainer_inputs()
    scene = _build_scene(pts, cols, scales, quats, sh_degree=1)
    cfg = TrainConfig(sh_degree=1, use_jit=True, adam_bias_correction=bias_correction)
    tr = Trainer(scene, cfg)
    # Deliberately differ from the fused Adam tail's parameter order.
    tr.optimizers = dict(reversed(tr.optimizers.items()))
    for step, active in enumerate(("opacities", "scales", "scales")):
        for name, opt in tr.optimizers.items():
            opt.param_groups[0]["lr"] = 1e-2 if name == active else 0.0
        before = {k: np.asarray(v.get_value()).copy() for k, v in scene.splats.items()}
        tr.train_step(step, vm, ks, target)
        changed = {
            k for k, v in scene.splats.items() if not np.array_equal(before[k], v.get_value())
        }
        assert changed == {active}
    assert len(tr._jit_step_cache) == 1


def test_trainer_reg_updates_invisible_gaussians_and_bias_correction():
    """Regularized opacities/scales update invisible active Gaussians and match across modes."""
    W, H = 32, 32
    rng = np.random.default_rng(77)
    n_vis, n_inv = 16, 16
    n = n_vis + n_inv
    pts = np.zeros((n, 3), dtype=np.float32)
    pts[:n_vis, :2] = rng.uniform(-0.4, 0.4, size=(n_vis, 2))
    pts[:n_vis, 2] = rng.uniform(2.5, 4.0, size=(n_vis,))
    # Place second half strictly behind the camera (z < 0 -> radii == (0, 0)).
    pts[n_vis:, :2] = rng.uniform(-0.4, 0.4, size=(n_inv, 2))
    pts[n_vis:, 2] = rng.uniform(-6.0, -3.0, size=(n_inv,))
    cols = rng.uniform(0.2, 0.8, size=(n, 3)).astype(np.float32)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.array([[[40.0, 0.0, W / 2.0], [0.0, 40.0, H / 2.0], [0.0, 0.0, 1.0]]], jnp.float32)
    target = jnp.full((1, H, W, 3), 0.5, dtype=jnp.float32)

    def _run(use_jit: bool, use_bucketing: bool, bias_corr: bool):
        scene = create_splats_from_points(
            jnp.asarray(pts), jnp.asarray(cols), sh_degree=1, init_opacity=0.5, init_scale=0.1
        )
        init_opa = np.asarray(scene.splats["opacities"].get_value()).copy()
        init_scl = np.asarray(scene.splats["scales"].get_value()).copy()
        init_means = np.asarray(scene.splats["means"].get_value()).copy()
        cfg = TrainConfig(
            mode="3dgs",
            strategy="mcmc",
            sh_degree=1,
            max_steps=100,
            opacity_reg=0.05,
            scale_reg=0.05,
            adam_bias_correction=bias_corr,
            use_jit=use_jit,
            use_bucketing=use_bucketing,
            bucket_min_size=64,
            cap_max=64,
        )
        tr = Trainer(scene, cfg)
        for s in range(3):
            tr.train_step(s, viewmats, Ks, target, sync_loss=True)
        out = {k: np.asarray(v.get_value()).copy() for k, v in scene.splats.items()}
        return init_opa, init_scl, init_means, out

    init_opa, init_scl, _init_means, out_eager = _run(False, False, True)
    _, _, _, out_jit = _run(True, False, True)
    _, _, _, out_bkt = _run(True, True, True)
    _, _, _, out_nobc = _run(True, True, False)

    # Invisible Gaussians MUST decay in opacity and scale due to opacity_reg / scale_reg!
    assert np.all(out_bkt["opacities"][n_vis:] < init_opa[n_vis:] - 1e-3)
    assert np.all(out_bkt["scales"][n_vis:] < init_scl[n_vis:] - 1e-4)
    # Invisible Gaussians keep unregularized sh0/quats untouched (means gets MCMC noise).
    np.testing.assert_allclose(
        out_bkt["quats"][n_vis:], np.tile([1, 0, 0, 0], (n_inv, 1)), atol=0.0
    )
    # Bias correction scales down early step magnitude relative to no-bias-correction.
    assert np.mean(np.abs(out_bkt["opacities"][n_vis:] - init_opa[n_vis:])) < np.mean(
        np.abs(out_nobc["opacities"][n_vis:] - init_opa[n_vis:])
    )
    # Eager, unbucketed JIT, and bucketed JIT agree closely across all params.
    for k in ("scales", "opacities", "quats", "sh0", "shN"):
        np.testing.assert_allclose(out_jit[k], out_eager[k], atol=1e-4, rtol=1e-4)
        np.testing.assert_allclose(out_bkt[k], out_eager[k], atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("options", [{"use_jit": False}, {}, {"use_bucketing": True}])
def test_depth_loss_samples_every_camera_at_its_own_points(options):
    """The depth loss of a batch is the mean of the depth losses of its cameras."""
    pts, cols, scales, quats, vm, ks, target = _make_trainer_inputs(n=40)
    viewmats = jnp.concatenate([vm, vm.at[0, 2, 3].set(2.0)])  # the second camera is farther away
    points = jnp.array([[[20.0, 18.0], [24.0, 20.0]], [[26.0, 22.0], [22.0, 21.0]]])
    depths = jnp.full((2, 2), 3.0)

    def depth_term(cameras, depth_points, depth_values):
        losses = []
        for weight in (1.0, 0.0):
            cfg = TrainConfig(sh_degree=2, depth_loss=True, depth_lambda=weight, **options)
            trainer = Trainer(_build_scene(pts, cols, scales, quats), cfg)
            batch = (viewmats[cameras], ks[0 * cameras], target[0 * cameras])
            metrics = trainer.train_step(
                0, *batch, depth_points=depth_points, depth_values=depth_values
            )
            losses.append(metrics["loss"])
        return losses[0] - losses[1]

    cameras = np.arange(2)
    first, second = (depth_term(cameras[[i]], points[i], depths[i]) for i in cameras)
    assert abs(first - second) > 0.01
    assert depth_term(cameras[:1], points[:1], depths[:1]) == pytest.approx(first, abs=1e-5)
    both = depth_term(cameras, points, depths)
    assert both == pytest.approx((first + second) / 2, abs=1e-5)
    with pytest.raises(ValueError, match="depth_points"):
        depth_term(cameras, points[0], depths[0])


@pytest.mark.parametrize("options", [{"use_jit": False}, {}, {"use_bucketing": True}])
def test_depth_loss_leaves_out_samples_without_a_depth(options):
    """Samples padded with the depth 0 train like the samples alone, and only padding like none."""
    pts, cols, scales, quats, *batch = _make_trainer_inputs(n=40)
    points, depths = jnp.array([[20.0, 18.0], [24.0, 20.0]]), jnp.array([3.0, 2.0])

    def run(depth_values, weight=1.0):
        cfg = TrainConfig(sh_degree=2, depth_loss=True, depth_lambda=weight, **options)
        trainer = Trainer(_build_scene(pts, cols, scales, quats), cfg)
        padding = len(depth_values) - len(points)
        samples = {
            "depth_points": jnp.pad(points, ((0, padding), (0, 0)), constant_values=22.0),
            "depth_values": depth_values,
        }
        losses = [trainer.train_step(step, *batch, **samples)["loss"] for step in range(3)]
        trainer.sync_bucket()
        return losses, trainer.scene.splats["means"].get_value()

    losses, means = run(depths)
    padded_losses, padded_means = run(jnp.pad(depths, (0, 3)))
    np.testing.assert_allclose(padded_losses, losses, rtol=1e-5)
    np.testing.assert_allclose(padded_means, means, atol=1e-6)
    no_depth, _ = run(depths, weight=0.0)
    assert losses[0] > no_depth[0] + 0.01
    np.testing.assert_allclose(run(jnp.zeros(5))[0], no_depth, rtol=1e-5)


def test_images_with_different_numbers_of_depth_samples_share_a_step(tmp_path: Path):
    frames = [
        frame
        if count is None
        else dataclasses.replace(
            frame,
            depth_points=np.full((count, 2), 8.0, dtype=np.float32),
            depth_values=np.full(count, 3.0, dtype=np.float32),
        )
        for frame, count in zip(_make_tiny_frames(tmp_path, 4), (5, 3, 0, None), strict=True)
    ]
    pts, cols, *_ = _make_trainer_inputs(n=24)
    trainer = train(frames, pts, cols, TrainConfig(max_steps=8, sh_degree=1, depth_loss=True))
    assert len(trainer._jit_step_cache) == 1


def test_checkpoint_restores_the_shn_threshold(tmp_path: Path):
    """Evaluation and export drop the rows of shN below the threshold, also after a resume."""
    pts, cols, *batch = _make_trainer_inputs(n=8)
    batch = batch[2:]
    gated, resumed = (Trainer(create_splats_from_points(pts, cols)) for _ in range(2))
    gated._set_shn_threshold(0.5)
    resumed.load_checkpoint(gated.save_checkpoint(tmp_path / "gated"))
    assert resumed._shn_v_thr == float(resumed._shn_v_thr_arr) == 0.5
    # A step without the gate trains all rows, so that evaluation must keep them all.
    resumed.train_step(0, *batch)
    assert resumed._shn_v_thr == float(resumed._shn_v_thr_arr) == -1.0


@pytest.mark.parametrize("umask", [0o022, 0o002])
def test_checkpoint_directory_follows_the_umask(tmp_path: Path, umask: int):
    pts, cols, *_ = _make_trainer_inputs(n=8)
    trainer = Trainer(create_splats_from_points(pts, cols))
    plain = tmp_path / "plain"
    previous = os.umask(umask)
    try:
        plain.mkdir()  # shows the expected mode, also where a default ACL replaces the umask
        for _ in range(2):  # new, then replacing the first one
            path = trainer.save_checkpoint(tmp_path / "ckpt")
            assert path.stat().st_mode == plain.stat().st_mode
    finally:
        os.umask(previous)
    plain.rmdir()
    assert list(tmp_path.iterdir()) == [path]


def test_options_that_need_the_pallas_backend_warn(monkeypatch):
    monkeypatch.setattr(trainer_module, "_use_pallas", lambda dtype: False)
    pts, cols, _, _, *batch = _make_trainer_inputs(n=8)
    with pytest.warns(UserWarning, match="shn_active_ratio"):
        Trainer(
            create_splats_from_points(pts, cols),
            TrainConfig(shN_moment_dtype="rmsprop_row", shn_active_ratio=0.5),
        )
    trainer = Trainer(create_splats_from_points(pts, cols), TrainConfig(packed=True))
    with pytest.warns(UserWarning, match="packed=False"):
        trainer.train_step(0, *batch)


def test_trainer_refuses_changes_of_its_configuration():
    """The compiled step has the weights of the configuration built in, so a change had no effect."""
    pts, cols, *_ = _make_trainer_inputs(n=8)
    cfg = TrainConfig()
    trainer = Trainer(create_splats_from_points(pts, cols), cfg)
    with pytest.raises(AttributeError, match="ssim_lambda"):
        trainer.cfg.ssim_lambda = 0.9
    cfg.ssim_lambda = 0.9  # for the next trainer
    assert trainer.cfg.ssim_lambda == 0.2
    changed = dataclasses.replace(trainer.cfg, ssim_lambda=0.5)
    changed.ssim_lambda = 0.6


def test_every_configuration_field_is_documented():
    documented = re.findall(r"^ {4}(\w+): ", inspect.getdoc(TrainConfig), re.MULTILINE)
    assert documented == [field.name for field in dataclasses.fields(TrainConfig)]


def test_post_pruning_keeps_large_opaque_gaussians():
    pts, cols, _, quats, *batch = _make_trainer_inputs(n=20)
    scales = jnp.full((20, 3), jnp.log(0.05)).at[:5].set(jnp.log(0.5))
    cfg = TrainConfig(
        sh_degree=2,
        use_bucketing=True,
        bucket_min_size=32,
        post_prune_every=100,
        post_prune_stop_iter=20_000,
    )
    scene = _build_scene(pts, cols, scales, quats)
    # The last Gaussian is the only one below post_prune_opa.
    scene.splats["opacities"].set_value(jnp.full(20, 3.0).at[-1].set(-6.0))
    trainer = Trainer(scene, cfg)
    assert trainer.train_step(16_000, *batch)["num_gaussians"] == 19
    assert float(scene.splats["scales"].get_value().max()) > jnp.log(0.4)


@pytest.mark.parametrize("bucket", [False, True])
def test_seed_sets_the_random_numbers_of_the_strategy(bucket: bool):
    pts, cols, scales, quats, *batch = _make_trainer_inputs(n=30)

    def means(seed: int) -> np.ndarray:
        cfg = TrainConfig(strategy="mcmc", sh_degree=2, use_bucketing=bucket, seed=seed)
        trainer = Trainer(_build_scene(pts, cols, scales, quats), cfg)
        trainer.train_step(1, *batch)
        return np.asarray(trainer.scene.splats["means"].get_value())

    np.testing.assert_allclose(means(7), means(7), atol=1e-6)
    assert np.abs(means(7) - means(8)).max() > 1e-4


def test_default_seed_keeps_the_random_numbers_of_earlier_versions():
    pts, cols, *_ = _make_trainer_inputs(n=8)
    trainer = Trainer(create_splats_from_points(pts, cols), TrainConfig(strategy="mcmc"))
    key = jax.random.key_data(trainer.strategy_state["_rng_key"])
    np.testing.assert_array_equal(key, jax.random.key_data(jax.random.key(0)))


def test_trainer_never_donates_an_array_that_reuses_the_address_of_its_own():
    """The trainer donates the arrays it made. A freed one leaves its id to an array of the caller."""
    pts, cols, scales, quats, *batch = _make_trainer_inputs(n=12)
    trainer = Trainer(_build_scene(pts, cols, scales, quats), TrainConfig(sh_degree=2))
    means = trainer.scene.splats["means"]
    source = np.asarray(pts)
    for step in range(50):
        trainer.train_step(step, *batch)
        old_id = id(means.get_value())
        means.set_value(jnp.zeros((1, 3)))  # frees the array of the trainer
        mine = [jnp.array(source) for _ in range(8)]
        reused = next((a for a in mine if id(a) == old_id), None)
        means.set_value(mine[0] if reused is None else reused)
        if reused is not None:
            break
    assert reused is not None, "no array got the id of a freed one"
    trainer.train_step(step + 1, *batch)
    np.testing.assert_array_equal(reused, source)


@pytest.mark.parametrize("use_jit", [False, True])
def test_evaluation_applies_the_isp_of_the_camera_but_not_of_training_images(use_jit: bool):
    """A held-out view has a known camera, but no exposure or color correction of its own."""
    pts, cols, scales, quats, viewmats, Ks, _ = _make_trainer_inputs(n=60)
    scene = _build_scene(pts, cols, scales, quats)
    # Raw colors above 1 show that the image is clipped after the ISP, as in training.
    scene.splats["sh0"].set_value(4.0 * cols[:, None])
    scene.splats["opacities"].set_value(jnp.full(60, 3.0))
    cfg = TrainConfig(sh_degree=2, post_processing="ppisp", use_jit=use_jit)
    trainer = Trainer(scene, cfg, num_views=3, num_cameras=2)
    isp = trainer.ppisp.param_dict()
    isp["vignetting"] = isp["vignetting"].at[1, 0].set(-0.4)
    isp["crf_gamma_delta"] = isp["crf_gamma_delta"].at[1].set(0.3)
    trainer.ppisp.set_param_dict(
        isp | {k: isp[k] + 0.5 for k in ("exposure", "color_bias", "color_matrix_delta")}
    )
    raw = trainer._render_splats(
        splats=scene.splats, viewmats=viewmats, Ks=Ks, width=48, height=40, sh_degree=2
    )[0][..., :3]
    assert float(raw.max()) > 1.1
    camera = ColmapCamera(np.eye(4), 64.0, 64.0, 24.0, 20.0, 48, 40)
    images = {
        0: jnp.clip(raw, 0.0, 1.0),
        1: apply_ppisp(isp, raw, jnp.array([0]), jnp.array([1])),
        2: jnp.clip(raw, 0.0, 1.0),  # a camera without training images
    }
    for camera_idx, image in images.items():
        frame = SimpleNamespace(
            camera=camera, camera_idx=camera_idx, mask=None, load_image=lambda image=image: image[0]
        )
        metrics = trainer.evaluate([frame], lpips_fn=lambda a, b: jnp.float32(0.0))
        assert metrics["psnr"] > 80.0, camera_idx
