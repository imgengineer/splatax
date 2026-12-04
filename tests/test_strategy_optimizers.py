"""Tests for SelectiveAdam, compute_relocation, DefaultStrategy, MCMCStrategy, TwoStageScheduler."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from splatax import DefaultStrategy, MCMCStrategy, SelectiveAdam, adam, compute_relocation
from splatax.optimizers import selective_adam
from splatax.scene import GaussianScene
from splatax.training import Trainer, TwoStageScheduler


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


@pytest.mark.parametrize("n_cols", [1, 2, 3])
def test_np_max_scale_is_bit_identical_to_trailing_axis_max(n_cols):
    from splatax.strategy.ops import _np_max_scale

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
    from splatax.strategy.ops import (
        _gpu_gather_bucket_moment,
        _gpu_gather_bucket_param,
        plan_default_refine_device,
        refine_default_host_arrays,
    )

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
    from splatax.strategy.ops import (
        _gpu_gather_bucket_moment,
        _gpu_gather_bucket_param,
        plan_mcmc_refine_device,
        relocate,
        sample_add,
    )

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
    state_ref = {"_rng_key": jax.random.key(5)}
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

    state = {"_rng_key": jax.random.key(5)}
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
@pytest.mark.parametrize("shape_tail", [(), (3,), (4,), (15, 3), (24, 3)])
def test_selective_adam_cute_warp_row_and_scalar(shape_tail):
    """CuTe SelectiveAdam matches pure JAX across scalar (<16) and warp-row (>=16) paths."""
    from splatax.kernels.selective_adam import selective_adam_cute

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
@pytest.mark.parametrize("shN_tail", [(0, 3), (3,), (15, 3), (24, 3)])
@pytest.mark.parametrize("vis_mode", ["half", "zero", "all"])
def test_selective_adam_fused6_cute_parity(shN_tail, vis_mode):
    """Fused 6-tensor CuTe SelectiveAdam matches pure JAX including empty shN and all vis modes."""
    from splatax.kernels.selective_adam import selective_adam_fused6_cute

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
