# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for SelectiveAdam, compute_relocation, DefaultStrategy, MCMCStrategy, TwoStageScheduler."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from splatax._src.ops.adam import adam
from splatax._src.scene.gaussian_scene import GaussianScene
from splatax.densify import DefaultStrategy, MCMCStrategy, compute_relocation
from splatax.optim import SelectiveAdam, selective_adam
from splatax.train import Trainer, TwoStageScheduler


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
@pytest.mark.cute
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


@pytest.mark.parametrize("n_cols", [1, 2, 3])
def test_np_max_scale_is_bit_identical_to_trailing_axis_max(n_cols):
    from splatax.densify._ops_common import _np_max_scale

    log_scales = np.random.default_rng(0).normal(-4.0, 3.0, size=(4099, n_cols)).astype(np.float32)
    log_scales[7, 0] = np.nan
    log_scales[8, -1] = np.nan
    log_scales[9, 0] = np.inf
    log_scales[10] = -np.inf
    got = _np_max_scale(log_scales)
    assert got.dtype == np.float32
    np.testing.assert_array_equal(got, np.max(np.exp(log_scales), axis=-1))
    # Device arrays are accepted directly (the non-bucketed DefaultStrategy path passes them).
    np.testing.assert_array_equal(_np_max_scale(jnp.asarray(log_scales)), got)


@pytest.mark.parametrize(
    "case",
    [
        # Before the first opacity reset: growth by gradient, pruning by opacity only.
        dict(step=700, revised_opacity=False, use_radii=False, should_reset=False),
        # After it: oversized Gaussians are pruned too (a split parent can be too big, its children not).
        dict(step=3500, revised_opacity=False, use_radii=False, should_reset=False),
        # Screen-size growth and pruning, revised child opacity, refine and reset in the same step.
        dict(step=3500, revised_opacity=True, use_radii=True, should_reset=True),
        # The screen-size statistic exists but its window is over.
        dict(step=9000, revised_opacity=True, use_radii=True, should_reset=False),
        # Nothing to do: every row stays where it is.
        dict(step=700, revised_opacity=False, use_radii=False, should_reset=False, idle=True),
    ],
)
def test_default_refine_device_plan_matches_host_refine(case):
    """The in-bucket device refine gives what ``refine_default_host_arrays`` gives on the host."""
    from splatax.densify import refine_default_host_arrays
    from splatax.densify._ops_common import _gpu_gather_bucket_moment, _gpu_gather_bucket_param
    from splatax.densify._ops_default import plan_default_refine_device

    rng = np.random.default_rng(11)
    n, cap, spare = 700, 1024, 37
    idle = case.get("idle", False)

    def f32(a):
        return np.asarray(a, dtype=np.float32)

    params = {
        "means": f32(rng.normal(size=(n, 3))),
        "scales": f32(rng.normal(-3.0, 1.0, size=(n, 3))),
        "quats": f32(rng.normal(size=(n, 4))),
        "opacities": f32(rng.normal(-3.0, 2.5, size=(n,))),
        "sh0": f32(rng.normal(size=(n, 1, 3))),
        "shN": f32(rng.normal(size=(n, 8, 3))),
    }
    exp_avgs = {k: f32(rng.normal(size=v.shape)) for k, v in params.items()}
    exp_avg_sqs = {k: f32(rng.uniform(size=v.shape)) for k, v in params.items()}
    state = {
        "grad2d": f32(rng.uniform(0.0, 4e-3, size=(n,))),
        "count": f32(rng.integers(0, 6, size=(n,))),
    }
    if case["use_radii"]:
        state["radii"] = f32(rng.uniform(0.0, 0.08, size=(n,)))
    kw = dict(
        scene_scale=1.3,
        step=case["step"],
        should_reset=case["should_reset"],
        grow_grad2d=1.0 if idle else 2e-4,
        grow_scale3d=0.04,
        grow_scale2d=0.05,
        prune_opa=0.0 if idle else 0.02,
        prune_scale3d=0.12,
        prune_scale2d=0.07,
        refine_scale2d_stop_iter=5000 if case["use_radii"] else 0,
        reset_every=3000,
        revised_opacity=case["revised_opacity"],
        rng_seed=1234,
    )
    p_ref, m_ref, v_ref, _, n_dupli, n_split, n_prune, ev_ref = refine_default_host_arrays(
        params, exp_avgs, exp_avg_sqs, state, should_refine=True, **kw
    )
    n_ref = int(p_ref["means"].shape[0])
    if idle:
        assert (n_dupli, n_split, n_prune) == (0, 0, 0)
    else:
        assert min(n_dupli, n_split, n_prune) > 0
        # Some children are dropped right away, some survive.
        child_removed = ev_ref["remove"][-2 * n_split :]
        assert child_removed.any() and not child_removed.all()

    def bucket(a):
        # Rows past n are inactive. They hold values that would be refined if they were read.
        out = np.ones((cap, *a.shape[1:]), dtype=np.float32)
        out[:n] = a
        return jnp.asarray(out)

    b_params = {k: bucket(v) for k, v in params.items()}
    plan = plan_default_refine_device(
        b_params["means"],
        b_params["scales"],
        b_params["quats"],
        b_params["opacities"],
        bucket(state["grad2d"]),
        bucket(state["count"]),
        bucket(state["radii"]) if "radii" in state else None,
        n,
        lambda m: m + spare,
        **kw,
    )
    means, scales, opacities, src_idx, valid, keep_mom, *counts, events = plan
    assert counts == [n_ref, n_dupli, n_split, n_prune]
    assert src_idx.shape == (n_ref + spare,)

    b_params.update(means=means, scales=scales, opacities=opacities)
    for k in ("quats", "sh0", "shN"):
        b_params[k] = _gpu_gather_bucket_param(b_params[k], src_idx, valid, pad_kind=k)
    for k, got in b_params.items():
        want = Trainer._pad_param_host(k, p_ref[k], n_ref + spare)
        if k in ("means", "scales", "opacities"):
            np.testing.assert_allclose(np.asarray(got), want, rtol=1e-5, atol=1e-5, err_msg=k)
        else:
            np.testing.assert_array_equal(np.asarray(got), want, err_msg=k)
        if case["should_reset"] and k == "opacities":
            continue  # a reset clears these moments, outside the plan
        for mom, mom_ref in ((exp_avgs, m_ref), (exp_avg_sqs, v_ref)):
            np.testing.assert_array_equal(
                np.asarray(_gpu_gather_bucket_moment(bucket(mom[k]), src_idx, keep_mom)),
                Trainer._pad_zeros_host(mom_ref[k], n_ref + spare),
                err_msg=k,
            )

    assert set(events) == set(ev_ref)
    if not idle:
        np.testing.assert_array_equal(events["duplicate"], ev_ref["duplicate"])
        np.testing.assert_array_equal(events["split"][0], ev_ref["split"][0])
        np.testing.assert_array_equal(events["split"][1], ev_ref["split"][1])
        np.testing.assert_array_equal(events["remove"], ev_ref["remove"])


@pytest.mark.parametrize(
    "n_dead,cap_max",
    [(40, 2000), (40, 400), (0, 2000), (0, 400)],
    ids=["relocate+add", "relocate", "add", "idle"],
)
def test_mcmc_refine_device_plan_matches_host_relocate_and_sample_add(n_dead, cap_max):
    """The in-bucket MCMC refine gives what ``relocate`` + ``sample_add`` give on the host."""
    from splatax.densify import relocate, sample_add
    from splatax.densify._ops_common import _gpu_gather_bucket_moment, _gpu_gather_bucket_param
    from splatax.densify._ops_mcmc import plan_mcmc_refine_device

    rng = np.random.default_rng(23)
    n, cap, spare, min_opacity = 400, 512, 21, 0.01

    def f32(a):
        return np.asarray(a, dtype=np.float32)

    params = {
        "means": f32(rng.normal(size=(n, 3))),
        "scales": f32(rng.normal(-3.0, 1.0, size=(n, 3))),
        "quats": f32(rng.normal(size=(n, 4))),
        "opacities": f32(rng.normal(0.0, 1.5, size=(n,))),
        "sh0": f32(rng.normal(size=(n, 1, 3))),
        "shN": f32(rng.normal(size=(n, 8, 3))),
    }
    params["opacities"][rng.choice(n, size=n_dead, replace=False)] = -9.0
    exp_avgs = {k: f32(rng.normal(size=v.shape)) for k, v in params.items()}
    exp_avg_sqs = {k: f32(rng.uniform(size=v.shape)) for k, v in params.items()}
    binoms = MCMCStrategy(cap_max=cap_max).initialize_state()["binoms"]
    tags = jnp.arange(n, dtype=jnp.float32)

    # Host reference: the strategy's ops on a scene with its optimizers.
    scene = GaussianScene.from_splats(
        {k: nnx.Param(jnp.asarray(v)) for k, v in params.items()}, id="main", signal={"tag": tags}
    )
    opts = {k: SelectiveAdam([v], lr=1e-3) for k, v in scene.splats.items()}
    for k, opt in opts.items():
        st = opt._ensure_state(scene.splats[k], scene.splats[k].get_value())
        st["exp_avg"] = jnp.asarray(exp_avgs[k])
        st["exp_avg_sq"] = jnp.asarray(exp_avg_sqs[k])
    state_ref = {"_rng_key": jax.random.key(0)}
    is_dead = jax.nn.sigmoid(jnp.asarray(params["opacities"])) <= min_opacity
    assert int(jnp.sum(is_dead)) == n_dead
    n_add = max(0, min(cap_max, int(1.05 * n)) - n)
    relocate(scene.splats, opts, state_ref, is_dead, binoms, min_opacity, scene=scene)
    sample_add(scene.splats, opts, state_ref, n_add, binoms, min_opacity, scene=scene)
    n_ref = scene.num_gaussians()
    assert n_ref == n + n_add

    def bucket(a):
        # Rows past n are inactive. They hold values that would be sampled if they were read.
        out = np.ones((cap, *a.shape[1:]), dtype=np.float32)
        out[:n] = a
        return jnp.asarray(out)

    state = {"_rng_key": jax.random.key(0)}
    plan = plan_mcmc_refine_device(
        bucket(params["scales"]),
        bucket(params["opacities"]),
        np.asarray(binoms),
        n,
        lambda m: m + spare,
        cap_max=cap_max,
        min_opacity=min_opacity,
        state=state,
    )
    scales, opacities, src_idx_p, src_idx_m, valid, keep_mom, *counts, events = plan
    assert counts == [n_ref, n_dead, n_add]
    assert src_idx_p.shape == (n_ref + spare,)
    assert bool(
        jnp.array_equal(
            jax.random.key_data(state["_rng_key"]), jax.random.key_data(state_ref["_rng_key"])
        )
    )

    b_params = {"scales": scales, "opacities": opacities}
    for k in ("means", "quats", "sh0", "shN"):
        b_params[k] = _gpu_gather_bucket_param(bucket(params[k]), src_idx_p, valid, pad_kind=k)
    for k, got in b_params.items():
        want = Trainer._pad_param_host(k, np.asarray(scene.splats[k].get_value()), n_ref + spare)
        if k in ("scales", "opacities"):
            np.testing.assert_allclose(np.asarray(got), want, rtol=1e-5, atol=1e-5, err_msg=k)
        else:
            np.testing.assert_array_equal(np.asarray(got), want, err_msg=k)
        st = opts[k].state[opts[k]._param_key(scene.splats[k])]
        for mom, name in ((exp_avgs, "exp_avg"), (exp_avg_sqs, "exp_avg_sq")):
            np.testing.assert_array_equal(
                np.asarray(_gpu_gather_bucket_moment(bucket(mom[k]), src_idx_m, keep_mom)),
                Trainer._pad_zeros_host(np.asarray(st[name]), n_ref + spare),
                err_msg=k,
            )

    # The events drive the scene hooks: replayed on a fresh scene they give the same lineage.
    assert set(events) == {k for k, m in (("relocate", n_dead), ("sample_add", n_add)) if m > 0}
    replay = GaussianScene.from_splats(
        {k: nnx.Param(jnp.asarray(v)) for k, v in params.items()}, id="main", signal={"tag": tags}
    )
    if n_dead > 0:
        dead, sampled = events["relocate"]
        assert len(np.unique(sampled)) < len(sampled), "no Gaussian was sampled twice"
        replay.on_relocate(jnp.asarray(dead), jnp.asarray(sampled))
    if n_add > 0:
        if n_dead > 0:
            relocated = np.concatenate(events["relocate"])
            assert np.isin(events["sample_add"], relocated).any(), "growth missed the relocated"
        replay.on_sample_add(jnp.asarray(events["sample_add"]))
    np.testing.assert_array_equal(np.asarray(replay.signal["tag"]), np.asarray(scene.signal["tag"]))
    np.testing.assert_array_equal(
        np.asarray(src_idx_p)[:n_ref], np.asarray(scene.signal["tag"]).astype(np.int32)
    )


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


def test_check_sanity_skips_splats_restored_as_frozen():
    scene, _ = _make_splats_and_opts(N=8)
    strategy = DefaultStrategy(verbose=False)
    restored = GaussianScene.from_state_dict(scene.state_dict())
    strategy.check_sanity(
        restored.splats, {k: SelectiveAdam([v], lr=1e-3) for k, v in restored.splats.items()}
    )

    # A splat that ``state_dict`` marks frozen comes back as ``nnx.BatchStat`` and, as in
    # gsplat for ``requires_grad=False``, must not have an optimizer.
    splats = dict(scene.splats.items())
    splats["sh0"] = nnx.BatchStat(splats["sh0"].get_value())
    state = GaussianScene.from_splats(splats, id="main").state_dict()
    assert state["splats_requires_grad"]["sh0"] is False
    frozen = GaussianScene.from_state_dict(state)
    opts = {k: SelectiveAdam([v], lr=1e-3) for k, v in frozen.splats.items() if k != "sh0"}
    strategy.check_sanity(frozen.splats, opts)
    opts["sh0"] = SelectiveAdam([frozen.splats["sh0"]], lr=1e-3)
    with pytest.raises(ValueError, match="do not match optimizers"):
        strategy.check_sanity(frozen.splats, opts)


def test_state_dict_keeps_splats_frozen_by_requires_grad_false():
    scene, _ = _make_splats_and_opts(N=8)
    splats = dict(scene.splats.items())
    splats["sh0"] = nnx.Param(splats["sh0"].get_value(), requires_grad=False)
    frozen_param = GaussianScene.from_splats(splats, id="main")
    state = frozen_param.state_dict()
    assert state["splats_requires_grad"]["sh0"] is False

    # ``check_sanity`` accepts the same optimizers before and after the round trip.
    strategy = DefaultStrategy(verbose=False)
    opts = {k: SelectiveAdam([v], lr=1e-3) for k, v in splats.items() if k != "sh0"}
    strategy.check_sanity(frozen_param.splats, opts)
    restored = GaussianScene.from_state_dict(state)
    opts = {k: SelectiveAdam([v], lr=1e-3) for k, v in restored.splats.items() if k != "sh0"}
    strategy.check_sanity(restored.splats, opts)


def _jax_selective_adam_ref(
    param: jax.Array,
    grad: jax.Array,
    exp_avg: jax.Array,
    exp_avg_sq: jax.Array,
    valid: jax.Array | None,
    lr: float,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-15,
) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Pure JAX SelectiveAdam reference for one leaf."""
    if param.size == 0:
        return param, exp_avg, exp_avg_sq
    m_new = b1 * exp_avg + (1.0 - b1) * grad
    v_new = b2 * exp_avg_sq + (1.0 - b2) * (grad * grad)
    p_new = param - lr * m_new / (jnp.sqrt(v_new) + eps)
    if valid is not None:
        mask = jnp.asarray(valid, dtype=jnp.bool_).reshape((-1,) + (1,) * (param.ndim - 1))
        return (
            jnp.where(mask, p_new, param),
            jnp.where(mask, m_new, exp_avg),
            jnp.where(mask, v_new, exp_avg_sq),
        )
    return p_new, m_new, v_new


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.parametrize("shape_tail", [(), (3,), (4,), (15, 3), (24, 3)])
def test_selective_adam_cute_warp_row_and_scalar(shape_tail):
    """CuTe SelectiveAdam matches pure JAX across scalar (<16) and warp-row (>=16) paths."""
    from splatax._src.cute.selective_adam import selective_adam_cute

    rng = np.random.default_rng(7 + len(shape_tail) + (shape_tail[0] if shape_tail else 1))
    n = 259
    shape = (n,) + shape_tail
    p0 = jnp.asarray(rng.standard_normal(shape), dtype=jnp.float32)
    g = jnp.asarray(rng.standard_normal(shape) * 0.1, dtype=jnp.float32)
    m0 = jnp.asarray(rng.standard_normal(shape) * 0.05, dtype=jnp.float32)
    v0 = jnp.asarray(rng.uniform(0.0, 0.02, size=shape), dtype=jnp.float32)
    lr, b1, b2, eps = 2e-3, 0.9, 0.999, 1e-8

    vis_half = jnp.asarray(rng.uniform(0.0, 1.0, size=(n,)) > 0.5, dtype=jnp.bool_)
    vis_none = jnp.zeros((n,), dtype=jnp.bool_)
    vis_all = jnp.ones((n,), dtype=jnp.bool_)

    for valid in (vis_half, vis_none, vis_all, None):
        pc, mc, vc = selective_adam_cute(p0, g, m0, v0, valid, lr, b1, b2, eps)
        pr, mr, vr = _jax_selective_adam_ref(p0, g, m0, v0, valid, lr, b1, b2, eps)
        assert float(jnp.max(jnp.abs(pc - pr))) < 1e-5
        assert float(jnp.max(jnp.abs(mc - mr))) < 1e-5
        assert float(jnp.max(jnp.abs(vc - vr))) < 1e-5


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.parametrize("shN_tail", [(0, 3), (3,), (15, 3), (24, 3)])
@pytest.mark.parametrize("vis_mode", ["half", "zero", "all"])
def test_selective_adam_fused6_cute_parity(shN_tail, vis_mode):
    """Fused 6-tensor CuTe SelectiveAdam matches pure JAX including empty shN and all vis modes."""
    from splatax._src.cute.selective_adam import selective_adam_fused6_cute

    rng = np.random.default_rng(19 + (shN_tail[0] if shN_tail else 0))
    n = 261
    shapes = (
        (n, 3),
        (n, 3),
        (n, 4),
        (n, 3),
        (n, 3),
        (n,) + shN_tail,
    )
    params = tuple(jnp.asarray(rng.standard_normal(s), dtype=jnp.float32) for s in shapes)
    grads = tuple(jnp.asarray(rng.standard_normal(s) * 0.1, dtype=jnp.float32) for s in shapes)
    ms = tuple(jnp.asarray(rng.standard_normal(s) * 0.05, dtype=jnp.float32) for s in shapes)
    vs = tuple(jnp.asarray(rng.uniform(0.0, 0.02, size=s), dtype=jnp.float32) for s in shapes)
    lrs = jnp.array([1.6e-4, 5e-3, 5e-2, 1e-3, 2.5e-3, 1.25e-4], dtype=jnp.float32)
    b1, b2, eps = 0.9, 0.999, 1e-15

    if vis_mode == "half":
        valid = jnp.asarray(rng.uniform(0.0, 1.0, size=(n,)) > 0.5, dtype=jnp.bool_)
    elif vis_mode == "zero":
        valid = jnp.zeros((n,), dtype=jnp.bool_)
    else:
        valid = jnp.ones((n,), dtype=jnp.bool_)

    p_c, m_c, v_c = selective_adam_fused6_cute(params, grads, ms, vs, valid, lrs, b1, b2, eps)
    for k in range(6):
        pr, mr, vr = _jax_selective_adam_ref(
            params[k], grads[k], ms[k], vs[k], valid, float(lrs[k]), b1, b2, eps
        )
        assert p_c[k].shape == pr.shape
        if pr.size > 0:
            assert float(jnp.max(jnp.abs(p_c[k] - pr))) < 1e-5
            assert float(jnp.max(jnp.abs(m_c[k] - mr))) < 1e-5
            assert float(jnp.max(jnp.abs(v_c[k] - vr))) < 1e-5


@pytest.mark.parametrize("idle", [False, True], ids=["active_overlap", "idle"])
def test_default_refine_device_no_events_and_idle_short_circuit(idle):
    """``need_events=False`` matches ``need_events=True`` bit-for-bit and short-circuits idle."""
    from splatax.densify._ops_common import _gpu_reset_bucket_opacity
    from splatax.densify._ops_default import plan_default_refine_device

    rng = np.random.default_rng(77)
    n, cap = 512, 640
    means = jnp.asarray(rng.normal(size=(cap, 3)), dtype=jnp.float32)
    scales = jnp.asarray(rng.normal(-3.5, 1.2, size=(cap, 3)), dtype=jnp.float32)
    quats = jnp.asarray(rng.normal(size=(cap, 4)), dtype=jnp.float32)
    opas = jnp.asarray(rng.normal(-1.0, 2.5, size=(cap,)), dtype=jnp.float32)
    grad2d = jnp.asarray(rng.uniform(0.0, 5e-3, size=(cap,)), dtype=jnp.float32)
    count = jnp.asarray(rng.integers(1, 5, size=(cap,)), dtype=jnp.float32)
    # Include radii > grow_scale2d so some small high-grad rows overlap is_dupli & is_split.
    radii = jnp.asarray(rng.uniform(0.0, 0.12, size=(cap,)), dtype=jnp.float32)

    kw = dict(
        scene_scale=1.2,
        step=3500,
        should_reset=not idle,
        grow_grad2d=10.0 if idle else 2e-4,
        grow_scale3d=0.04,
        grow_scale2d=10.0 if idle else 0.05,
        prune_opa=0.0 if idle else 0.02,
        prune_scale3d=1e6 if idle else 0.12,
        prune_scale2d=1e6 if idle else 0.08,
        refine_scale2d_stop_iter=5000,
        reset_every=3000,
        revised_opacity=True,
        rng_key=jax.random.key(99),
    )
    cap_fn = (lambda _m: cap) if idle else (lambda m: m + 31)
    res_ev = plan_default_refine_device(
        means, scales, quats, opas, grad2d, count, radii, n, cap_fn, need_events=True, **kw
    )
    res_fast = plan_default_refine_device(
        means, scales, quats, opas, grad2d, count, radii, n, cap_fn, need_events=False, **kw
    )
    assert res_fast[6:10] == res_ev[6:10]
    assert res_fast[10] == {}
    if idle:
        assert res_fast[3] is None and res_fast[4] is None and res_fast[5] is None
        np.testing.assert_array_equal(np.asarray(res_fast[0]), np.asarray(means))
    else:
        for i in range(6):
            np.testing.assert_array_equal(np.asarray(res_fast[i]), np.asarray(res_ev[i]))

    # Also verify donated GPU opacity-only reset keeps padded tail at -100.
    opas_reset = _gpu_reset_bucket_opacity(opas.copy(), jnp.int32(n), jnp.float32(-2.0))
    got_r = np.asarray(opas_reset)
    np.testing.assert_allclose(got_r[:n], np.minimum(np.asarray(opas)[:n], -2.0))
    np.testing.assert_array_equal(got_r[n:], np.full((cap - n,), -100.0, dtype=np.float32))


def test_gpu_multinomial_sample_2level_exactness_and_distribution():
    """2-level GPU multinomial never samples dead/zero rows, is cap-invariant, and matches weights."""
    from splatax.densify._ops_mcmc import _gpu_multinomial_sample_2level

    rng = np.random.default_rng(101)
    n = 2500
    w = rng.uniform(0.01, 1.0, size=(n,)).astype(np.float32)
    dead_mask = (np.arange(n) % 3 == 0) | (np.arange(n) > 2100)
    w[dead_mask] = 0.0
    key = jax.random.key(314)

    # Bit-exact across cap sizes crossing 1024-block boundaries and varying k_samples
    s_ref = np.asarray(_gpu_multinomial_sample_2level(jnp.asarray(w), 4096, key, jnp.int32(n)))
    assert not np.any(dead_mask[s_ref]), "Zero-weight/dead row was sampled!"
    for cap in (3072, 8192):
        w_pad = np.zeros((cap,), dtype=np.float32)
        w_pad[:n] = w
        s_pad = np.asarray(
            _gpu_multinomial_sample_2level(jnp.asarray(w_pad), 16384, key, jnp.int32(n))
        )[:4096]
        np.testing.assert_array_equal(s_pad, s_ref)

    # Single nonzero element at index n - 1
    w_single = np.zeros((3000,), dtype=np.float32)
    w_single[2999] = 1.0
    s_single = np.asarray(
        _gpu_multinomial_sample_2level(jnp.asarray(w_single), 512, key, jnp.int32(3000))
    )
    assert np.all(s_single == 2999)

    # All-zero weights fallback stays within [0, n_active)
    w_zero = np.zeros((2048,), dtype=np.float32)
    s_zero = np.asarray(
        _gpu_multinomial_sample_2level(jnp.asarray(w_zero), 256, key, jnp.int32(137))
    )
    assert np.all((s_zero >= 0) & (s_zero < 137))

    # Distribution sanity check over 4 weighted buckets
    w4 = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32)
    draws = np.asarray(_gpu_multinomial_sample_2level(w4, 40000, key, jnp.int32(4)))
    freqs = np.bincount(draws, minlength=4) / 40000.0
    np.testing.assert_allclose(freqs, [0.1, 0.2, 0.3, 0.4], atol=0.01)


@pytest.mark.parametrize(
    "n_dead,cap_max,grow",
    [
        (0, 400, False),
        (40, 400, False),
        (40, 2000, False),
        (40, 2000, True),
    ],
    ids=["idle", "inplace_reloc", "inplace_reloc+add", "grow_reloc+add"],
)
def test_mcmc_refine_gpu_matches_host_across_modes(n_dead, cap_max, grow):
    """``plan_mcmc_refine_gpu`` matches host ``relocate`` + ``sample_add`` across idle/inplace/grow."""
    from splatax.densify import relocate, sample_add
    from splatax.densify._ops_common import _gpu_gather_bucket_moment, _gpu_gather_bucket_param
    from splatax.densify._ops_mcmc import (
        _gpu_mcmc_inplace_moment,
        _gpu_mcmc_inplace_param,
        plan_mcmc_refine_gpu,
    )

    rng = np.random.default_rng(29)
    n, cap, min_opacity = 400, 512, 0.01
    next_cap_target = 640 if grow else cap

    def f32(a):
        return np.asarray(a, dtype=np.float32)

    params = {
        "means": f32(rng.normal(size=(n, 3))),
        "scales": f32(rng.normal(-3.0, 1.0, size=(n, 3))),
        "quats": f32(rng.normal(size=(n, 4))),
        "opacities": f32(rng.normal(0.0, 1.5, size=(n,))),
        "sh0": f32(rng.normal(size=(n, 1, 3))),
        "shN": f32(rng.normal(size=(n, 8, 3))),
    }
    if n_dead > 0:
        params["opacities"][rng.choice(n, size=n_dead, replace=False)] = -9.0
    exp_avgs = {k: f32(rng.normal(size=v.shape)) for k, v in params.items()}
    exp_avg_sqs = {k: f32(rng.uniform(size=v.shape)) for k, v in params.items()}
    binoms = MCMCStrategy(cap_max=cap_max).initialize_state()["binoms"]
    cum_binoms = jnp.cumsum(jnp.asarray(binoms, dtype=jnp.float32), axis=0)

    # Host reference
    scene = GaussianScene.from_splats(
        {k: nnx.Param(jnp.asarray(v)) for k, v in params.items()}, id="main"
    )
    opts = {k: SelectiveAdam([v], lr=1e-3) for k, v in scene.splats.items()}
    for k, opt in opts.items():
        st = opt._ensure_state(scene.splats[k], scene.splats[k].get_value())
        st["exp_avg"] = jnp.asarray(exp_avgs[k])
        st["exp_avg_sq"] = jnp.asarray(exp_avg_sqs[k])
    state_ref = {"_rng_key": jax.random.key(0)}
    is_dead = jax.nn.sigmoid(jnp.asarray(params["opacities"])) <= min_opacity
    n_add = max(0, min(cap_max, int(1.05 * n)) - n)
    relocate(scene.splats, opts, state_ref, is_dead, binoms, min_opacity, scene=scene)
    sample_add(scene.splats, opts, state_ref, n_add, binoms, min_opacity, scene=scene)
    n_ref = scene.num_gaussians()

    # GPU bucket path
    b_params = {k: jnp.asarray(Trainer._pad_param_host(k, v, cap)) for k, v in params.items()}
    b_m = {k: jnp.asarray(Trainer._pad_zeros_host(v, cap)) for k, v in exp_avgs.items()}
    b_v = {k: jnp.asarray(Trainer._pad_zeros_host(v, cap)) for k, v in exp_avg_sqs.items()}
    state = {"_rng_key": jax.random.key(0)}

    mode, arrs, n_new, got_reloc, got_add = plan_mcmc_refine_gpu(
        b_params.pop("scales"),
        b_params.pop("opacities"),
        cum_binoms,
        n,
        lambda _m: next_cap_target,
        cap_max=cap_max,
        min_opacity=min_opacity,
        state=state,
    )
    assert (n_new, got_reloc, got_add) == (n_ref, n_dead, n_add)
    assert bool(
        jnp.array_equal(
            jax.random.key_data(state["_rng_key"]), jax.random.key_data(state_ref["_rng_key"])
        )
    )

    if n_dead == 0 and n_add == 0 and not grow:
        assert mode == "idle"
        out_p = {**b_params, "scales": arrs[0], "opacities": arrs[1]}
        out_m, out_v = b_m, b_v
    elif not grow:
        assert mode == "inplace"
        sc, op, d_i, s_i, ad_i, as_i = arrs
        out_p = {"scales": sc, "opacities": op}
        for k in list(b_params.keys()):
            out_p[k] = _gpu_mcmc_inplace_param(b_params.pop(k), d_i, s_i, ad_i, as_i)
        out_m = {k: _gpu_mcmc_inplace_moment(b_m.pop(k), s_i, ad_i) for k in list(b_m.keys())}
        out_v = {k: _gpu_mcmc_inplace_moment(b_v.pop(k), s_i, ad_i) for k in list(b_v.keys())}
    else:
        assert mode == "grow"
        sc, op, src_p, src_m, valid, keep_mom = arrs
        out_p = {"scales": sc, "opacities": op}
        for k in list(b_params.keys()):
            out_p[k] = _gpu_gather_bucket_param(b_params.pop(k), src_p, valid, pad_kind=k)
        out_m = {
            k: _gpu_gather_bucket_moment(b_m.pop(k), src_m, keep_mom) for k in list(b_m.keys())
        }
        out_v = {
            k: _gpu_gather_bucket_moment(b_v.pop(k), src_m, keep_mom) for k in list(b_v.keys())
        }

    for k in params:
        want = Trainer._pad_param_host(k, np.asarray(scene.splats[k].get_value()), next_cap_target)
        if k in ("scales", "opacities"):
            np.testing.assert_allclose(np.asarray(out_p[k]), want, rtol=1e-5, atol=1e-5, err_msg=k)
        else:
            np.testing.assert_array_equal(np.asarray(out_p[k]), want, err_msg=k)
        st = opts[k].state[opts[k]._param_key(scene.splats[k])]
        np.testing.assert_array_equal(
            np.asarray(out_m[k]),
            Trainer._pad_zeros_host(np.asarray(st["exp_avg"]), next_cap_target),
            err_msg=f"{k}.exp_avg",
        )
        np.testing.assert_array_equal(
            np.asarray(out_v[k]),
            Trainer._pad_zeros_host(np.asarray(st["exp_avg_sq"]), next_cap_target),
            err_msg=f"{k}.exp_avg_sq",
        )


def test_gaussian_scene_trivial_topology_fast_path():
    """Single-component scenes without signal arrays update component_index directly on device."""
    splats = {
        "means": nnx.Param(jnp.zeros((16, 3), dtype=jnp.float32)),
        "scales": nnx.Param(jnp.zeros((16, 3), dtype=jnp.float32)),
        "quats": nnx.Param(jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0]), (16, 4)).copy()),
        "opacities": nnx.Param(jnp.zeros((16,), dtype=jnp.float32)),
    }
    scene = GaussianScene.from_splats(splats, id="main")
    assert scene._is_trivial_topology()
    scene.on_duplicate(jnp.array([0, 1, 2], dtype=jnp.int32))
    assert scene.component_index.shape == (19,) and int(jnp.sum(scene.component_index)) == 0
    scene.on_split(jnp.array([0, 1], dtype=jnp.int32), jnp.arange(2, 19, dtype=jnp.int32))
    assert scene.component_index.shape == (21,) and int(jnp.sum(scene.component_index)) == 0
    scene.on_remove(jnp.arange(21) < 5)
    assert scene.component_index.shape == (16,) and int(jnp.sum(scene.component_index)) == 0
    scene.on_sample_add(jnp.array([0, 2, 4], dtype=jnp.int32))
    assert scene.component_index.shape == (19,) and int(jnp.sum(scene.component_index)) == 0
    scene.on_relocate(jnp.array([0, 1], dtype=jnp.int32), jnp.array([2, 3], dtype=jnp.int32))
    assert scene.component_index.shape == (19,)
    scene.resize_trivial_topology(100)
    assert scene.component_index.shape == (100,) and int(jnp.sum(scene.component_index)) == 0

    # Adding a signal or a second component disables the trivial fast path.
    scene.signal = {"tag": jnp.arange(100, dtype=jnp.float32)}
    assert not scene._is_trivial_topology()


def test_gaussian_scene_subclass_trivial_topology_hooks_resize_component_index():
    """Subclasses do not take the fast path, so their hooks must replay the topology events."""

    class SubScene(GaussianScene):
        pass

    splats = {
        "means": nnx.Param(jnp.zeros((16, 3), dtype=jnp.float32)),
        "scales": nnx.Param(jnp.zeros((16, 3), dtype=jnp.float32)),
        "quats": nnx.Param(jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0]), (16, 4)).copy()),
        "opacities": nnx.Param(jnp.zeros((16,), dtype=jnp.float32)),
    }
    scene = SubScene.from_splats(splats, id="main")
    assert scene._is_trivial_topology()
    scene.on_duplicate(jnp.array([0, 1, 2], dtype=jnp.int32))
    assert scene.component_index.shape == (19,) and int(jnp.sum(scene.component_index)) == 0
    scene.on_split(jnp.array([0, 1], dtype=jnp.int32), jnp.arange(2, 19, dtype=jnp.int32))
    assert scene.component_index.shape == (21,) and int(jnp.sum(scene.component_index)) == 0
    scene.on_remove(jnp.arange(21) < 5)
    assert scene.component_index.shape == (16,) and int(jnp.sum(scene.component_index)) == 0
    scene.on_sample_add(jnp.array([0, 2, 4], dtype=jnp.int32))
    assert scene.component_index.shape == (19,) and int(jnp.sum(scene.component_index)) == 0


def test_bf16_moments_stochastic_rounding_unbiased():
    """Stochastic rounding prevents b2=0.999 second-moment stalling in bfloat16."""
    from splatax.optim._selective_adam import _f32_to_bf16_sr

    v = jnp.full((8192,), 1e-8, dtype=jnp.bfloat16)
    v0 = float(v[0].astype(jnp.float32))
    for step in range(200):
        v = _f32_to_bf16_sr(v.astype(jnp.float32) * jnp.float32(0.999), jnp.asarray(step))
    ratio = float(jnp.mean(v.astype(jnp.float32))) / v0
    assert abs(ratio - (0.999**200)) < 0.01
    assert jnp.all(_f32_to_bf16_sr(jnp.zeros((64,), jnp.float32), jnp.asarray(7)) == 0)
    assert jnp.all(
        jnp.isfinite(_f32_to_bf16_sr(jnp.full((64,), 3.38953139e38, jnp.float32), jnp.asarray(7)))
    )

    p = nnx.Param(jnp.ones((16, 3), dtype=jnp.float32))
    opt = SelectiveAdam([p], lr=1e-3, moment_dtype=jnp.bfloat16)
    opt.step(visibility=jnp.ones((16,), dtype=jnp.bool_), grads=jnp.full((16, 3), 0.1, jnp.float32))
    st = opt.state[opt._param_key(p)]
    assert p.get_value().dtype == jnp.float32
    assert st["exp_avg"].dtype == jnp.bfloat16
    assert st["exp_avg_sq"].dtype == jnp.bfloat16


def test_bf16_row_second_moment_optimizer():
    """Row-wise FP32 second moment with BF16 first moment keeps (N, 1, 1) state & exact FP32 decay."""
    p = nnx.Param(jnp.ones((16, 15, 3), dtype=jnp.float32))
    opt = SelectiveAdam(
        [p], lr=1e-3, betas=(0.9, 0.999), moment_dtype=jnp.bfloat16, row_second_moment=True
    )
    vis = jnp.arange(16) < 12
    g = jnp.full((16, 15, 3), 0.1, dtype=jnp.float32)
    opt.step(visibility=vis, grads=g)
    st = opt.state[opt._param_key(p)]
    assert p.get_value().dtype == jnp.float32
    assert st["exp_avg"].dtype == jnp.bfloat16 and st["exp_avg"].shape == (16, 15, 3)
    assert st["exp_avg_sq"].dtype == jnp.float32 and st["exp_avg_sq"].shape == (16, 1, 1)
    np.testing.assert_allclose(np.asarray(st["exp_avg_sq"][:12]), 0.001 * 0.01, rtol=1e-6)
    np.testing.assert_array_equal(np.asarray(st["exp_avg_sq"][12:]), 0.0)
    # Zero-grad step decays FP32 scalar second moment without stalling
    v_prev = np.asarray(st["exp_avg_sq"][:12]).copy()
    opt.step(visibility=vis, grads=jnp.zeros_like(g))
    st = opt.state[opt._param_key(p)]
    np.testing.assert_allclose(np.asarray(st["exp_avg_sq"][:12]), v_prev * 0.999, rtol=1e-6)


def test_rmsprop_row_second_moment_optimizer():
    """Dropped first moment + row-wise FP32 second moment skips param writes when grad is zero."""
    p = nnx.Param(jnp.ones((16, 15, 3), dtype=jnp.float32))
    opt = SelectiveAdam(
        [p], lr=1e-3, betas=(0.9, 0.999), row_second_moment=True, drop_first_moment=True
    )
    vis = jnp.arange(16) < 12
    g = jnp.full((16, 15, 3), 0.1, dtype=jnp.float32)
    opt.step(visibility=vis, grads=g)
    st = opt.state[opt._param_key(p)]
    assert st["exp_avg"].shape == (16, 0, 1) and st["exp_avg"].size == 0
    assert st["exp_avg_sq"].dtype == jnp.float32 and st["exp_avg_sq"].shape == (16, 1, 1)
    p_after = np.asarray(p.get_value()).copy()
    v_prev = np.asarray(st["exp_avg_sq"][:12]).copy()
    opt.step(visibility=vis, grads=jnp.zeros_like(g))
    np.testing.assert_array_equal(np.asarray(p.get_value()), p_after)
    np.testing.assert_allclose(np.asarray(st["exp_avg_sq"][:12]), v_prev * 0.999, rtol=1e-6)


def test_tile_grad_mask_and_downsample_view():
    """Verify Horvitz-Thompson tile mask unbiasedness/identity and box-downsampled intrinsics."""
    from splatax.losses._losses import _mask_tile_gradients_unbiased
    from splatax.train._config import _downsample_view

    rng = np.random.default_rng(1)
    g = jnp.asarray(rng.normal(0.0, 1.0, (1, 32, 48, 3)).astype(np.float32))
    x = jnp.zeros_like(g)
    g_id = jax.vjp(lambda z: _mask_tile_gradients_unbiased(z, jnp.float32(1.0), jnp.int32(0)), x)[
        1
    ](g)[0]
    np.testing.assert_array_equal(np.asarray(g_id), np.asarray(g))
    vjp_ht = jax.jit(
        lambda s: jax.vjp(lambda z: _mask_tile_gradients_unbiased(z, jnp.float32(0.5), s), x)[1](g)[
            0
        ]
    )
    est = np.mean([np.asarray(vjp_ht(jnp.int32(s))) for s in range(400)], axis=0)
    assert np.linalg.norm(est - np.asarray(g)) / np.linalg.norm(np.asarray(g)) < 0.08
    g_uw = jax.vjp(
        lambda z: _mask_tile_gradients_unbiased(z, jnp.float32(0.5), jnp.int32(3), reweight=False),
        x,
    )[1](g)[0]
    assert np.all((np.asarray(g_uw) == 0.0) | np.isclose(np.asarray(g_uw), np.asarray(g)))

    img = jnp.ones((1, 65, 97, 3), dtype=jnp.uint8) * jnp.uint8(255)
    K = jnp.array([[[200.0, 0.0, 48.0], [0.0, 160.0, 32.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    ds, ks_ds = _downsample_view(img, K, 2)
    assert ds.shape == (1, 32, 48, 3) and ds.dtype == jnp.float32
    np.testing.assert_allclose(np.asarray(ds), 1.0, atol=1e-6)
    np.testing.assert_allclose(
        np.asarray(ks_ds[0]), [[100.0, 0.0, 24.0], [0.0, 80.0, 16.0], [0.0, 0.0, 1.0]], atol=1e-6
    )


def test_default_refine_target_budget_caps_growth():
    """plan_default_refine_device with target_budget keeps at most target_budget Gaussians."""
    from splatax.densify._ops_default import plan_default_refine_device

    n = 32
    means = jnp.zeros((n, 3), dtype=jnp.float32)
    scales = jnp.full((n, 3), -5.0, dtype=jnp.float32)
    quats = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4)).copy()
    opas = jnp.full((n,), 2.0, dtype=jnp.float32)
    grad2d = jnp.linspace(0.01, 1.0, n, dtype=jnp.float32)
    count = jnp.ones((n,), dtype=jnp.float32)
    *_, n_new, n_dup, n_spl, n_pru, _ = plan_default_refine_device(
        means,
        scales,
        quats,
        opas,
        grad2d,
        count,
        None,
        n,
        lambda m: max(m, n),
        scene_scale=1.0,
        step=100,
        should_reset=False,
        grow_grad2d=0.001,
        grow_scale3d=0.1,
        grow_scale2d=0.05,
        prune_opa=0.005,
        prune_scale3d=1.0,
        prune_scale2d=0.15,
        refine_scale2d_stop_iter=0,
        reset_every=3000,
        revised_opacity=False,
        target_budget=40,
        need_events=False,
    )
    assert n_new == 40 and n_dup == 8 and n_spl == 0 and n_pru == 0


def test_opt_in_training_cli_validation_and_snapshot_mask(tmp_path, monkeypatch):
    """Verify resolution schedule parser, DefaultStrategy config checks, CLI wiring, and shN snapshot mask."""
    import importlib.util
    from pathlib import Path
    from types import SimpleNamespace

    import splatax.train._trainer as trainer_mod
    from splatax.train import (
        TrainConfig,
        Trainer,
        create_splats_from_points,
        parse_resolution_schedule_arg,
    )

    assert parse_resolution_schedule_arg("") == ()
    assert parse_resolution_schedule_arg(" 10000:2 , 4000:4 ") == ((4000, 4), (10000, 2))
    for bad in ("4000", "4000:2:1", "4000:4,", "-1:2", "4000:0", "abc:2"):
        with pytest.raises(ValueError):
            parse_resolution_schedule_arg(bad)

    pts = jnp.zeros((8, 3), dtype=jnp.float32)
    cols = jnp.full((8, 3), 0.5, dtype=jnp.float32)
    scene = create_splats_from_points(pts, cols, sh_degree=1)
    tr = Trainer(
        scene,
        TrainConfig(
            use_bucketing=True,
            grow_budget_max=100,
            post_prune_every=50,
            post_prune_stop_iter=200,
            post_prune_opa=0.02,
        ),
    )
    assert isinstance(tr.strategy, DefaultStrategy)
    assert tr.strategy.grow_budget_max == 100
    assert tr.strategy.post_prune_every == 50
    assert tr.strategy.post_prune_stop_iter == 200
    assert tr.strategy.post_prune_opa == pytest.approx(0.02)

    for bad_cfg in (
        TrainConfig(use_bucketing=False, grow_budget_max=100),
        TrainConfig(use_bucketing=True, strategy="mcmc", grow_budget_max=100),
        TrainConfig(use_bucketing=True, grow_budget_max=0),
        TrainConfig(use_bucketing=True, post_prune_every=50, post_prune_stop_iter=0),
    ):
        with pytest.raises(ValueError):
            Trainer(scene, bad_cfg)

    captured: dict[str, TrainConfig] = {}
    monkeypatch.setattr(trainer_mod, "load_colmap_images", lambda *a, **kw: ["frame"])
    monkeypatch.setattr(trainer_mod, "load_colmap_points", lambda *a, **kw: (pts, cols))
    monkeypatch.setattr(
        trainer_mod, "train", lambda frames, p, c, cfg, **kw: captured.setdefault("cfg", cfg)
    )
    trainer_mod.main(
        [
            str(tmp_path),
            "--steps",
            "1000",
            "--bucket-step",
            "1048576",
            "--shN-moment-dtype",
            "rmsprop_row",
            "--shn-active-ratio",
            "0.3",
            "--shn-active-start-iter",
            "500",
            "--shn-active-update-every",
            "100",
            "--tile-bwd-keep-ratio",
            "0.5",
            "--tile-bwd-start-iter",
            "400",
            "--tile-bwd-stop-iter",
            "900",
            "--resolution-schedule",
            "200:4,600:2",
            "--grow-budget-max",
            "250000",
            "--post-prune-every",
            "100",
            "--post-prune-stop-iter",
            "800",
            "--post-prune-opa",
            "0.02",
        ]
    )
    cfg = captured["cfg"]
    assert cfg.use_bucketing is True
    assert cfg.bucket_step == 1 << 20
    assert cfg.shN_moment_dtype == "rmsprop_row"
    assert cfg.shn_active_ratio == pytest.approx(0.3)
    assert cfg.shn_active_start_iter == 500
    assert cfg.shn_active_update_every == 100
    assert cfg.tile_bwd_keep_ratio == pytest.approx(0.5)
    assert cfg.tile_bwd_start_iter == 400
    assert cfg.tile_bwd_stop_iter == 900
    assert cfg.resolution_schedule == ((200, 4), (600, 2))
    assert cfg.grow_budget_max == 250000
    assert cfg.post_prune_every == 100
    assert cfg.post_prune_stop_iter == 800
    assert cfg.post_prune_opa == pytest.approx(0.02)

    for options, bucketing in (
        ([], True),
        (["--use-bucketing"], True),
        (["--no-use-bucketing"], False),
    ):
        captured.clear()
        trainer_mod.main([str(tmp_path), *options])
        assert captured["cfg"].use_bucketing is bucketing and captured["cfg"].bucket_step is None
    for options in (["--bucket-step", "0"], ["--no-use-bucketing", "--bucket-step", "1048576"]):
        with pytest.raises(SystemExit, match="2"):
            trainer_mod.main([str(tmp_path), *options])

    eval_path = Path(__file__).resolve().parents[1] / "examples" / "benchmarks" / "eval_m360.py"
    spec = importlib.util.spec_from_file_location("eval_m360_mod", eval_path)
    assert spec is not None and spec.loader is not None
    eval_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(eval_mod)
    stub = SimpleNamespace(
        _shn_v_thr=0.5,
        _bucket={
            "params": {"shN": np.ones((4, 3, 3), dtype=np.float32)},
            "exp_avg_sqs": {
                "shN": np.array([[[0.1]], [[0.6]], [[0.5]], [[0.9]]], dtype=np.float32)
            },
        },
    )
    snap_path = tmp_path / "snap.npz"
    eval_mod._snapshot_active_splats(stub, 3, snap_path)
    with np.load(snap_path) as data:
        shn = data["shN"]
        assert shn.shape == (3, 3, 3) and shn.dtype == np.float32
        np.testing.assert_array_equal(shn[:, 0, 0], np.array([0.0, 1.0, 0.0], dtype=np.float32))


def test_empty_bucket_moment_ops_preserve_sharding():
    """Zero-width rmsprop_row moment placeholders skip gather/permute/MCMC scatter and keep device commitment."""
    from splatax.densify._ops_common import _gpu_gather_bucket_moment, _gpu_permute_bucket_array
    from splatax.densify._ops_mcmc import _gpu_mcmc_inplace_moment

    dev = jax.devices()[0]
    empty_m = jnp.zeros((16, 0, 1), dtype=jnp.float32, device=dev)
    src_idx = jnp.arange(32, dtype=jnp.int32, device=dev) % 16
    keep = jnp.ones((32,), dtype=jnp.bool_, device=dev)
    gathered = _gpu_gather_bucket_moment(empty_m, src_idx, keep)
    assert gathered.shape == (32, 0, 1) and gathered.dtype == jnp.float32
    assert gathered.is_fully_addressable and gathered.sharding == empty_m.sharding
    assert gathered._committed is True

    order = jnp.arange(32, dtype=jnp.int32, device=dev)
    permuted = _gpu_permute_bucket_array(gathered, order)
    assert permuted is gathered

    scattered = _gpu_mcmc_inplace_moment(gathered, jnp.array([0, 1], dtype=jnp.int32), None)
    assert scattered is gathered
