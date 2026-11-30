"""Tests for SelectiveAdam, compute_relocation, DefaultStrategy, MCMCStrategy, TwoStageScheduler."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest
from flax import nnx

from splatax import DefaultStrategy, MCMCStrategy, SelectiveAdam, adam, compute_relocation
from splatax.optimizers import selective_adam
from splatax.scene import GaussianScene
from splatax.training import TwoStageScheduler


def test_compute_relocation_values():
    opacities = jnp.array([0.5, 0.8, 0.2], dtype=jnp.float32)
    scales = jnp.array([[0.1, 0.2, 0.3], [0.5, 0.5, 0.5], [0.2, 0.2, 0.2]], dtype=jnp.float32)
    ratios = jnp.array([1, 2, 3], dtype=jnp.int32)
    n_max = 10
    binoms = jnp.zeros((n_max, n_max), dtype=jnp.float32)
    import math

    for n in range(n_max):
        for k in range(n + 1):
            binoms = binoms.at[n, k].set(float(math.comb(n, k)))

    new_opa, new_scales = compute_relocation(opacities, scales, ratios, binoms, min_opacity=0.005)
    assert jnp.allclose(new_opa[0], opacities[0], atol=1e-5)
    assert jnp.allclose(new_scales[0], scales[0], atol=1e-5)
    # Ratio > 1 must reduce opacity and scale
    assert float(new_opa[1]) < float(opacities[1])
    assert jnp.all(new_scales[1] < scales[1])


@pytest.mark.gpu
def test_selective_adam_cute_vs_jax_and_optax(monkeypatch):
    k1, k2 = jax.random.split(jax.random.key(50))
    p0 = jax.random.normal(k1, (64, 3), dtype=jnp.float32)
    g = jax.random.normal(k2, (64, 3), dtype=jnp.float32)
    vis = jnp.arange(64) % 2 == 0
    m0 = jnp.zeros_like(p0)
    v0 = jnp.zeros_like(p0)

    monkeypatch.setenv("SPLATAX_BACKEND", "jax")
    p_jax, m_jax, v_jax = adam(p0, g, m0, v0, vis, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8)

    monkeypatch.setenv("SPLATAX_BACKEND", "cute")
    p_cute, m_cute, v_cute = adam(p0, g, m0, v0, vis, lr=1e-2, b1=0.9, b2=0.999, eps=1e-8)

    assert jnp.allclose(p_cute, p_jax, atol=1e-5)
    assert jnp.allclose(m_cute, m_jax, atol=1e-5)
    assert jnp.allclose(v_cute, v_jax, atol=1e-5)
    # Invisible rows must remain untouched
    assert jnp.allclose(p_cute[~vis], p0[~vis])

    # Stateful SelectiveAdam + Optax transform
    param = nnx.Param(p0)
    opt = SelectiveAdam([param], lr=1e-2, betas=(0.9, 0.999), eps=1e-8)
    opt.step(visibility=vis, grads=[g])
    assert jnp.allclose(param.get_value()[~vis], p0[~vis])
    assert not jnp.allclose(param.get_value()[vis], p0[vis])

    tx = selective_adam(learning_rate=1e-2)
    st = tx.init(p0)
    updates, st = tx.update(g, st, p0, visibility=vis)
    assert jnp.allclose(updates[~vis], 0.0)


def _make_splats_and_opts(N: int = 32):
    k = jax.random.key(60)
    splats = {
        "means": nnx.Param(jax.random.normal(k, (N, 3), dtype=jnp.float32)),
        "scales": nnx.Param(jnp.full((N, 3), -2.0, dtype=jnp.float32)),
        "quats": nnx.Param(
            jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (N, 4)).copy()
        ),
        "opacities": nnx.Param(jnp.full((N,), 0.5, dtype=jnp.float32)),
        "sh0": nnx.Param(jnp.zeros((N, 1, 3), dtype=jnp.float32)),
    }
    scene = GaussianScene.from_splats(
        splats, id="main", signal={"tag": jnp.arange(N, dtype=jnp.float32)}
    )
    opts = {k: SelectiveAdam([v], lr=1e-3) for k, v in scene.splats.items()}
    return scene, opts


def test_default_strategy_densify_prune_reset():
    scene, opts = _make_splats_and_opts(N=20)
    # Make a few small high-grad (duplicate), big high-grad (split), and low-opacity (prune)
    scales = scene.splats["scales"].get_value().at[0:3].set(-4.0).at[3:6].set(0.0)
    opas = scene.splats["opacities"].get_value().at[15:20].set(-10.0)
    scene.splats["scales"].set_value(scales)
    scene.splats["opacities"].set_value(opas)

    strategy = DefaultStrategy(
        prune_opa=0.01,
        grow_grad2d=0.0002,
        grow_scale3d=0.05,
        refine_start_iter=0,
        refine_stop_iter=100,
        refine_every=1,
        reset_every=5,
        verbose=False,
    )
    strategy.check_sanity(scene.splats, opts)
    state = strategy.initialize_state(scene_scale=1.0)

    grads2d = jnp.zeros((1, 20, 2), dtype=jnp.float32).at[0, 0:6, 0].set(0.05)
    info = {
        "means2d": jnp.zeros((1, 20, 2), dtype=jnp.float32),
        "means2d_grad": grads2d,
        "radii": jnp.full((1, 20, 2), 5.0, dtype=jnp.float32),
        "width": 64,
        "height": 64,
        "n_cameras": 1,
    }
    strategy.step_pre_backward(scene.splats, opts, state, step=1, info=info)
    strategy.step_post_backward(scene.splats, opts, state, step=1, info=info, scene=scene)

    n_after = scene.num_gaussians()
    assert n_after != 20
    scene.validate()
    assert scene.signal["tag"].shape[0] == n_after

    # Trigger opacity reset at step=5
    info2 = {
        "means2d": jnp.zeros((1, n_after, 2), dtype=jnp.float32),
        "means2d_grad": jnp.zeros((1, n_after, 2), dtype=jnp.float32),
        "radii": jnp.full((1, n_after, 2), 5.0, dtype=jnp.float32),
        "width": 64,
        "height": 64,
        "n_cameras": 1,
    }
    strategy.step_post_backward(scene.splats, opts, state, step=5, info=info2, scene=scene)
    assert float(jnp.max(jax.nn.sigmoid(scene.splats["opacities"].get_value()))) <= 0.03


def test_mcmc_strategy_relocate_add_noise_and_scheduler():
    scene, opts = _make_splats_and_opts(N=20)
    opas = scene.splats["opacities"].get_value().at[0:4].set(-10.0)
    scene.splats["opacities"].set_value(opas)

    strategy = MCMCStrategy(
        cap_max=30,
        noise_lr=1e2,
        refine_start_iter=0,
        refine_stop_iter=100,
        refine_every=1,
        min_opacity=0.01,
        verbose=False,
    )
    strategy.check_sanity(scene.splats, opts)
    state = strategy.initialize_state()
    means_before = scene.splats["means"].get_value().copy()
    strategy.step_post_backward(scene.splats, opts, state, step=1, info={}, lr=1e-3, scene=scene)
    assert scene.num_gaussians() > 20
    assert scene.num_gaussians() <= 30
    assert not jnp.allclose(scene.splats["means"].get_value()[:20], means_before)
    scene.validate()

    # TwoStageScheduler (coarse-to-fine frame scheduler matching gsplat.training)
    sched = TwoStageScheduler(
        coarse_steps=10,
        fine_steps=90,
        coarse_frame_index=0,
    )
    s0 = sched.step(0, num_frames=5)
    assert s0.stage == "coarse" and s0.frame_index == 0 and not s0.shuffle
    s10 = sched.step(10, num_frames=5)
    assert s10.stage == "fine" and s10.frame_index == 0 and s10.shuffle
    s13 = sched.step(13, num_frames=5)
    assert s13.stage == "fine" and s13.frame_index == 3 and s13.shuffle
