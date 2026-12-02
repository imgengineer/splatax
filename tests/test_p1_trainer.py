"""P1.2 Trainer MCMC bucketing fusion, bounded JIT cache, and async Grain train() tests."""

from __future__ import annotations

from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from splatax.data import ColmapCamera, Frame
from splatax.strategy.ops import (
    DEFAULT_MCMC_OPACITY_K,
    DEFAULT_MCMC_OPACITY_T,
    inject_noise_to_position,
)
from splatax.training import TrainConfig, Trainer, create_splats_from_points, train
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
    # 3 distinct sh_degree values (0, 1, 2) -> 3 distinct keys, cache maxsize=2
    tr.train_step(0, viewmats, Ks, tgt_a)
    assert len(tr._jit_step_cache) == 1
    key0 = next(iter(tr._jit_step_cache.keys()))

    tr.train_step(1, viewmats, Ks, tgt_a)
    assert len(tr._jit_step_cache) == 2

    # Touch step 0 (sh_degree=0) again so key0 becomes MRU and key1 becomes LRU
    tr.train_step(0, viewmats, Ks, tgt_a)
    assert list(tr._jit_step_cache.keys())[-1] == key0

    # Insert 3rd key (sh_degree=2) -> evicts key1, keeps key0 and key2
    tr.train_step(2, viewmats, Ks, tgt_a)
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
