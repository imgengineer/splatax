# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Pallas training parity over several steps, bucketing, and tail ops."""

from __future__ import annotations

import dataclasses

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax._src.ops as ops
from _pallas_helpers import _assert_training_close, _backend_env, _rel_l2, _train_on
from _training import run_steps, small_scene, state_arrays
from splatax.densify import MCMCStrategy
from splatax.train import TrainConfig, create_state

_BACKENDS = ("jax", "cute", "pallas")


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_trainer_multistep_sh_ramp_and_sh0():
    """CuTe, Pallas, and pure JAX steps agree across SH ramp 0..4 and sh_degree=0."""
    gaussians, batch = small_scene(96, seed=101, sh_degree=4, size=(80, 64), focal=120.0)
    config = TrainConfig(opacity_reg=0.01, scale_reg=0.01, use_bucketing=False)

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

    # Non-zero moments on inactive SH bands when active_sh_degree=1 < max_sh_degree=3
    rng = np.random.default_rng(101)
    moments = (
        jnp.asarray(rng.standard_normal((96, 15, 3)) * 0.05, dtype=jnp.float32),
        jnp.asarray(rng.uniform(0.001, 0.02, size=(96, 15, 3)), dtype=jnp.float32),
    )
    gaussians = gaussians.replace(shN=gaussians.shN[:, :15])
    decay = TrainConfig(sh_degree=3, sh_degree_interval=1, use_bucketing=False)
    results = {b: _train_on(b, gaussians, batch, decay, [1], moments) for b in _BACKENDS}
    _assert_training_close(results["jax"], results["cute"])
    _assert_training_close(results["jax"], results["pallas"])
    # Inactive bands [:, 3:, :] on visible Gaussians must strictly decay from seeded moments
    after = results["cute"][1]["exp_avg.shN"]
    assert np.linalg.norm(after[:, 3:]) < np.linalg.norm(moments[0][:, 3:])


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
def test_trainer_bucketing_parity_and_tail_untouched(monkeypatch):
    """Bucketed steps match on all back ends, and tail kernels never modify padded rows."""
    from splatax._src.cute._adam_tail import selective_adam_trainer_tail_cute
    from splatax._src.pallas import _adam_tail as adam
    from splatax._src.pallas.selective_adam import prep_scales_opacities_pallas

    gaussians, batch = small_scene(73, seed=303, sh_degree=3, size=(80, 64), focal=120.0)
    config = TrainConfig(opacity_reg=0.01, scale_reg=0.01, bucket_min_size=128)
    results = {b: _train_on(b, gaussians, batch, config, range(2)) for b in _BACKENDS}
    _assert_training_close(results["jax"], results["cute"])
    _assert_training_close(results["jax"], results["pallas"])

    # Direct tail kernel test: sentinel padded rows [n_act:cap] must stay bit-for-bit untouched
    rng = np.random.default_rng(303)
    cap, n_act = 128, 73
    shapes = ((cap, 3), (cap, 3), (cap, 4), (cap,), (cap, 1, 3), (cap, 15, 3))
    params = tuple(jnp.asarray(rng.standard_normal(s), dtype=jnp.float32) for s in shapes)
    grads = tuple(jnp.asarray(rng.standard_normal(s) * 0.1, dtype=jnp.float32) for s in shapes)
    ms = tuple(jnp.asarray(rng.standard_normal(s) * 0.05, dtype=jnp.float32) for s in shapes)
    vs = tuple(jnp.asarray(rng.uniform(0.0, 0.02, size=s), dtype=jnp.float32) for s in shapes)
    activations = prep_scales_opacities_pallas(params[1], params[3])
    # Give padded rows non-zero radii too so only `i < n_active` guards them
    radii = jnp.asarray(rng.integers(0, 16, size=(cap, 2)), dtype=jnp.int32)
    # One full SH3 slab, including a zero-gradient row with nonzero Adam history.
    radii = radii.at[:32].set(1)
    grads = (*grads[:4], grads[4].at[0].set(0), grads[5])
    o_cam_plus = jnp.array([0.1, -0.2, -3.5], dtype=jnp.float32)
    raw_2d = jnp.asarray(rng.standard_normal((cap, 2)) * 0.1, dtype=jnp.float32)
    grad2d = jnp.asarray(rng.uniform(1.0, 2.0, size=(cap,)), dtype=jnp.float32)
    count = jnp.asarray(rng.uniform(1.0, 5.0, size=(cap,)), dtype=jnp.float32)
    radii_stat = jnp.asarray(rng.uniform(1.0, 8.0, size=(cap,)), dtype=jnp.float32)
    n_act_arr = jnp.array([n_act], dtype=jnp.int32)
    lrs = jnp.array([1.6e-4, 5e-3, 5e-2, 1e-3, 2.5e-3, 1.25e-4], dtype=jnp.float32)

    def _run_tail(fn, sh_colors=None, acts=activations, **kwargs):
        p_o, m_o, v_o, g2_o, cnt_o, rs_o = fn(
            params,
            grads,
            ms,
            vs,
            scales_act=acts[0],
            opacities_act=acts[1],
            radii=radii,
            o_cam_plus=o_cam_plus,
            raw_2d=raw_2d,
            grad2d=grad2d,
            count=count,
            radii_stat=radii_stat,
            n_active=n_act_arr,
            lrs=lrs,
            sh_degree=3,
            b1=0.9,
            b2=0.999,
            eps=1e-15,
            scale_x=40.0,
            scale_y=32.0,
            inv_max_wh=1.0 / 80.0,
            apply_exp_sigmoid=True,
            fuse_shN=True,
            fuse_stats=True,
            need_radii_stat=True,
            is_bucketed=True,
            sh_colors=sh_colors,
            **kwargs,
        )
        for k in range(6):
            np.testing.assert_array_equal(np.asarray(p_o[k][n_act:]), np.asarray(params[k][n_act:]))
            np.testing.assert_array_equal(np.asarray(m_o[k][n_act:]), np.asarray(ms[k][n_act:]))
            np.testing.assert_array_equal(np.asarray(v_o[k][n_act:]), np.asarray(vs[k][n_act:]))
        np.testing.assert_array_equal(np.asarray(g2_o[n_act:]), np.asarray(grad2d[n_act:]))
        np.testing.assert_array_equal(np.asarray(cnt_o[n_act:]), np.asarray(count[n_act:]))
        np.testing.assert_array_equal(np.asarray(rs_o[n_act:]), np.asarray(radii_stat[n_act:]))
        return p_o, m_o, v_o

    _run_tail(selective_adam_trainer_tail_cute)
    # Passing colors also exercises the fused SH backward's pre-update means load.
    for colors in (None, jnp.ones((cap, 3), jnp.float32)):
        streaming = _run_tail(adam.selective_adam_trainer_tail_pallas, colors)
        # Exercise the large Blackwell path without allocating half a million rows.
        with monkeypatch.context() as patch:
            patch.setattr(adam, "_is_blackwell", lambda: True)
            patch.setattr(adam, "_SHN_CS_MAX_ROWS_BLACKWELL", 0)
            cached = _run_tail(adam.selective_adam_trainer_tail_pallas, colors)
        for actual, expected in zip(
            jax.tree.leaves(cached), jax.tree.leaves(streaming), strict=True
        ):
            np.testing.assert_array_equal(actual, expected)
        np.testing.assert_allclose(cached[1][5][0], 0.9 * ms[5][0], rtol=1e-6)

        recomputed = _run_tail(adam.selective_adam_trainer_tail_pallas, colors, (None, None))
        for x, y in zip(jax.tree.leaves(recomputed), jax.tree.leaves(streaming), strict=True):
            np.testing.assert_array_equal(x, y)

    # A zero active degree or a fully clamped CTA must still apply historical moments.
    for degree, color in ((0, 1.0), (3, 0.0)):
        p, m, v = _run_tail(
            adam.selective_adam_trainer_tail_pallas,
            jnp.full((cap, 3), color, jnp.float32),
            active_sh_degree=jnp.int32(degree),
        )
        visible = np.all(np.asarray(radii) > 0, axis=1) & (np.arange(cap) < n_act)
        np.testing.assert_allclose(m[5][visible], 0.9 * ms[5][visible], rtol=1e-6)
        np.testing.assert_allclose(v[5][visible], 0.999 * vs[5][visible], rtol=1e-6)
        assert np.any(np.asarray(p[5][visible]) != np.asarray(params[5][visible]))
        for actual, original in zip((p, m, v), (params, ms, vs), strict=True):
            np.testing.assert_array_equal(actual[5][~visible], original[5][~visible])

    # Explicit activations, even if unrelated to params, must still control the chain rule.
    zeros = tuple(jnp.zeros_like(x) for x in activations)
    _, moments, _ = _run_tail(adam.selective_adam_trainer_tail_pallas, acts=zeros)
    for k in (1, 3):
        np.testing.assert_allclose(moments[k][:32], 0.9 * ms[k][:32], rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_trainer_tail_uses_pre_update_means():
    """SH-N gradient reconstruction must read pre-update means even under large lr_means + jit donate."""
    from splatax._src.cute._adam_tail import selective_adam_trainer_tail_cute
    from splatax._src.pallas._adam_tail import selective_adam_trainer_tail_pallas

    rng = np.random.default_rng(77)
    cap = 96
    shapes = ((cap, 3), (cap, 3), (cap, 4), (cap,), (cap, 1, 3), (cap, 24, 3))
    params = tuple(jnp.asarray(rng.standard_normal(s), dtype=jnp.float32) for s in shapes)
    grads = tuple(jnp.asarray(rng.standard_normal(s) * 0.1, dtype=jnp.float32) for s in shapes)
    ms = tuple(jnp.asarray(rng.standard_normal(s) * 0.05, dtype=jnp.float32) for s in shapes)
    vs = tuple(jnp.asarray(rng.uniform(0.001, 0.02, size=s), dtype=jnp.float32) for s in shapes)
    vm = jnp.eye(4, dtype=jnp.float32).at[2, 3].set(-3.0)[None]
    ocp = jnp.array([0.0, 0.0, -3.0], dtype=jnp.float32)
    sh_c0 = 0.28209479177387814
    vo = grads[4].reshape(1, cap, 3) / sh_c0

    for deg in (1, 2, 3, 4):

        def _sh_loss(c_n, _deg=deg):
            with _backend_env("jax"):
                rgb = ops.spherical_harmonics(_deg, params[0], vm, (params[4], c_n))
            return jnp.sum(rgb * vo)

        g_shn_ref = jax.grad(_sh_loss)(params[5])
        m_shn_ref = 0.9 * ms[5] + 0.1 * g_shn_ref

        kw = dict(
            scales_act=jnp.exp(params[1]),
            opacities_act=jax.nn.sigmoid(params[3]),
            radii=jnp.ones((cap, 2), dtype=jnp.int32) * 5,
            o_cam_plus=ocp,
            raw_2d=jnp.ones((cap, 2), dtype=jnp.float32),
            grad2d=jnp.zeros((cap,), dtype=jnp.float32),
            count=jnp.zeros((cap,), dtype=jnp.float32),
            radii_stat=jnp.zeros((cap,), dtype=jnp.float32),
            n_active=jnp.array([cap], dtype=jnp.int32),
            lrs=jnp.array([100.0, 5e-3, 5e-2, 1e-3, 2.5e-3, 1.25e-4], dtype=jnp.float32),
            sh_degree=deg,
            b1=0.9,
            b2=0.999,
            eps=1e-15,
            scale_x=40.0,
            scale_y=32.0,
            inv_max_wh=1.0 / 80.0,
            apply_exp_sigmoid=True,
            fuse_shN=True,
            fuse_stats=True,
            need_radii_stat=False,
            is_bucketed=False,
        )
        rc = selective_adam_trainer_tail_cute(params, grads, ms, vs, **kw)
        assert float(jnp.max(jnp.abs(rc[1][5] - m_shn_ref))) < 1e-5

        for jit_donate in (False, True):
            if jit_donate:
                p_in = tuple(jnp.array(x) for x in params)
                m_in = tuple(jnp.array(x) for x in ms)
                v_in = tuple(jnp.array(x) for x in vs)
                fn = jax.jit(
                    lambda p, g, m, v, _kw=kw: selective_adam_trainer_tail_pallas(
                        p, g, m, v, **_kw
                    ),
                    donate_argnums=(0, 2, 3),
                )
                rp = fn(p_in, grads, m_in, v_in)
            else:
                rp = selective_adam_trainer_tail_pallas(params, grads, ms, vs, **kw)
            assert float(jnp.max(jnp.abs(rp[1][5] - m_shn_ref))) < 1e-5


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_trainer_tail_dense_reg_pallas_matches_cute():
    """dense_scales / dense_opacities update invisible active rows (incl. all-invisible CTAs)."""
    from splatax._src.cute._adam_tail import selective_adam_trainer_tail_cute
    from splatax._src.pallas._adam_tail import selective_adam_trainer_tail_pallas

    rng = np.random.default_rng(193)
    cap, n_active = 96, 80
    shapes = ((cap, 3), (cap, 3), (cap, 4), (cap,), (cap, 1, 3), (cap, 15, 3))
    params = tuple(jnp.asarray(rng.standard_normal(s), dtype=jnp.float32) for s in shapes)
    grads = tuple(jnp.asarray(rng.standard_normal(s) * 0.1, dtype=jnp.float32) for s in shapes)
    ms = tuple(jnp.asarray(rng.standard_normal(s) * 0.05, dtype=jnp.float32) for s in shapes)
    vs = tuple(jnp.asarray(rng.uniform(0.001, 0.02, size=s), dtype=jnp.float32) for s in shapes)
    # CTA 0 (0..31): half visible; CTA 1 (32..63): ALL invisible (active); CTA 2 (64..95): partial active/padded.
    radii_np = np.zeros((cap, 2), dtype=np.int32)
    radii_np[:16] = 5
    radii_np[64:70] = 3
    kw = dict(
        scales_act=jnp.exp(params[1]),
        opacities_act=jax.nn.sigmoid(params[3]),
        radii=jnp.asarray(radii_np),
        o_cam_plus=jnp.array([0.0, 0.0, -3.0], dtype=jnp.float32),
        raw_2d=jnp.ones((cap, 2), dtype=jnp.float32),
        grad2d=jnp.zeros((cap,), dtype=jnp.float32),
        count=jnp.zeros((cap,), dtype=jnp.float32),
        radii_stat=jnp.zeros((cap,), dtype=jnp.float32),
        n_active=jnp.array([n_active], dtype=jnp.int32),
        lrs=jnp.array([1e-3, 5e-3, 1e-3, 5e-2, 2.5e-3, 1.25e-4], dtype=jnp.float32),
        sh_degree=3,
        b1=0.9,
        b2=0.999,
        eps=1e-15,
        scale_x=40.0,
        scale_y=32.0,
        inv_max_wh=1.0 / 80.0,
        apply_exp_sigmoid=True,
        fuse_shN=True,
        fuse_stats=False,
        need_radii_stat=False,
        is_bucketed=True,
        dense_scales=True,
        dense_opacities=True,
    )
    rc = selective_adam_trainer_tail_cute(params, grads, ms, vs, **kw)
    rp = selective_adam_trainer_tail_pallas(params, grads, ms, vs, **kw)
    for k in range(6):
        np.testing.assert_allclose(np.asarray(rp[0][k]), np.asarray(rc[0][k]), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(rp[1][k]), np.asarray(rc[1][k]), atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(np.asarray(rp[2][k]), np.asarray(rc[2][k]), atol=1e-5, rtol=1e-5)
    # CTA 1 (32..63, all invisible but active): scales & opacities changed; means/quats/sh0/shN unchanged.
    assert float(jnp.max(jnp.abs(rp[0][1][32:64] - params[1][32:64]))) > 1e-4
    assert float(jnp.max(jnp.abs(rp[0][3][32:64] - params[3][32:64]))) > 1e-4
    for k in (0, 2, 4, 5):
        np.testing.assert_array_equal(np.asarray(rp[0][k][32:64]), np.asarray(params[k][32:64]))
    # Inactive padded tail (80..96) must remain strictly untouched for ALL tensors.
    for k in range(6):
        np.testing.assert_array_equal(
            np.asarray(rp[0][k][n_active:]), np.asarray(params[k][n_active:])
        )


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_trainer_tail_g_means_extra_parity():
    """g_means_extra fused addition matches pre-summed g_means across CuTe and Pallas tails."""
    from splatax._src.cute._adam_tail import selective_adam_trainer_tail_cute
    from splatax._src.pallas._adam_tail import selective_adam_trainer_tail_pallas

    rng = np.random.default_rng(333)
    cap, n_act = 128, 91
    shapes = ((cap, 3), (cap, 3), (cap, 4), (cap,), (cap, 1, 3), (cap, 15, 3))
    params = tuple(jnp.asarray(rng.standard_normal(s), dtype=jnp.float32) for s in shapes)
    g_proj = tuple(jnp.asarray(rng.standard_normal(s) * 0.1, dtype=jnp.float32) for s in shapes)
    g_sh = jnp.asarray(rng.standard_normal((cap, 3)) * 0.07, dtype=jnp.float32)
    g_sum = (g_proj[0] + g_sh, *g_proj[1:])
    ms = tuple(jnp.asarray(rng.standard_normal(s) * 0.05, dtype=jnp.float32) for s in shapes)
    vs = tuple(jnp.asarray(rng.uniform(0.0, 0.02, size=s), dtype=jnp.float32) for s in shapes)
    kw = dict(
        scales_act=jnp.exp(params[1]),
        opacities_act=jax.nn.sigmoid(params[3]),
        radii=jnp.asarray(rng.integers(0, 16, size=(cap, 2)), dtype=jnp.int32),
        o_cam_plus=jnp.array([0.2, -0.1, -2.5], dtype=jnp.float32),
        raw_2d=jnp.asarray(rng.standard_normal((cap, 2)) * 0.1, dtype=jnp.float32),
        grad2d=jnp.zeros((cap,), dtype=jnp.float32),
        count=jnp.zeros((cap,), dtype=jnp.float32),
        radii_stat=jnp.zeros((cap,), dtype=jnp.float32),
        n_active=jnp.array([n_act], dtype=jnp.int32),
        lrs=jnp.array([1.6e-4, 5e-3, 5e-2, 1e-3, 2.5e-3, 1.25e-4], dtype=jnp.float32),
        sh_degree=3,
        b1=0.9,
        b2=0.999,
        eps=1e-15,
        scale_x=40.0,
        scale_y=32.0,
        inv_max_wh=1.0 / 80.0,
        apply_exp_sigmoid=True,
        fuse_shN=True,
        fuse_stats=True,
        need_radii_stat=True,
        is_bucketed=True,
    )
    for fn in (selective_adam_trainer_tail_cute, selective_adam_trainer_tail_pallas):
        ref = fn(params, g_sum, ms, vs, g_means_extra=None, **kw)
        got = fn(params, g_proj, ms, vs, g_means_extra=g_sh, **kw)
        for grp in range(3):
            for k in range(6):
                assert float(jnp.max(jnp.abs(ref[grp][k] - got[grp][k]))) < 1e-6


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
@pytest.mark.parametrize("sh_degree", [0, 1, 2, 3, 4])
def test_trainer_tail_sh_backward_matches_the_separate_kernel(sh_degree: int):
    """Check the deferred SH backward, with and without an upstream clamp derivative."""
    from splatax._src.cute._adam_tail import selective_adam_trainer_tail_cute
    from splatax._src.pallas._adam_tail import selective_adam_trainer_tail_pallas

    rng = np.random.default_rng(4100 + sh_degree)
    cap, n_act = 200, 157
    n_bands = 24 if sh_degree == 4 else 15
    shapes = ((cap, 3), (cap, 3), (cap, 4), (cap,), (cap, 1, 3), (cap, n_bands, 3))
    params = [jnp.asarray(rng.standard_normal(s), dtype=jnp.float32) for s in shapes]
    params[4] = params[4] - 0.5 / 0.2820948  # colors around zero: about half of them are clamped
    params = tuple(params)
    grads = tuple(jnp.asarray(rng.standard_normal(s) * 0.1, dtype=jnp.float32) for s in shapes)
    ms = tuple(jnp.asarray(rng.standard_normal(s) * 0.05, dtype=jnp.float32) for s in shapes)
    vs = tuple(jnp.asarray(rng.uniform(0.0, 0.02, size=s), dtype=jnp.float32) for s in shapes)
    radii = jnp.asarray(rng.integers(0, 4, size=(cap, 2)), dtype=jnp.int32)
    viewmat = np.eye(4, dtype=np.float32)
    viewmat[:3, :3] = np.linalg.qr(rng.standard_normal((3, 3)))[0]
    viewmat[:3, 3] = (0.2, -0.1, 2.5)
    viewmats = jnp.asarray(viewmat[None])
    # dL/dcolors: no gradient at all for some rows, none in single channels of others
    v_colors = rng.standard_normal((cap, 3)).astype(np.float32)
    v_colors[rng.random(cap) < 0.25] = 0.0
    v_colors[rng.random((cap, 3)) < 0.1] = 0.0
    v_colors = jnp.asarray(v_colors)

    def colors_fn(means, sh0, shN):
        return ops.spherical_harmonics(
            sh_degree,
            means,
            viewmats,
            (sh0, shN),
            masks=jnp.all(radii > 0, axis=-1)[None],
            clamp_rgb=True,
            _skip_shN_grad=True,
            _compute_cam_grad=False,
        )

    colors, vjp = jax.vjp(colors_fn, params[0], params[4], params[5])
    clamped = np.asarray(colors[0] <= 0.0)[np.all(np.asarray(radii) > 0, axis=-1)]
    assert 0.2 < clamped.mean() < 0.8, "the clamp mask is not exercised"
    g_means_sh, g_sh0, _ = vjp(v_colors[None])
    kw = dict(
        scales_act=jnp.exp(params[1]),
        opacities_act=jax.nn.sigmoid(params[3]),
        radii=radii,
        o_cam_plus=jnp.asarray(viewmat[:3, :3].T @ viewmat[:3, 3]),
        raw_2d=jnp.asarray(rng.standard_normal((cap, 2)) * 0.1, dtype=jnp.float32),
        grad2d=jnp.zeros((cap,), dtype=jnp.float32),
        count=jnp.zeros((cap,), dtype=jnp.float32),
        radii_stat=jnp.zeros((cap,), dtype=jnp.float32),
        n_active=jnp.array([n_act], dtype=jnp.int32),
        lrs=jnp.array([1.6e-4, 5e-3, 5e-2, 1e-3, 2.5e-3, 1.25e-4], dtype=jnp.float32),
        sh_degree=sh_degree,
        b1=0.9,
        b2=0.999,
        eps=1e-15,
        scale_x=40.0,
        scale_y=32.0,
        inv_max_wh=1.0 / 80.0,
        fuse_stats=False,
        is_bucketed=True,
    )
    ref = selective_adam_trainer_tail_cute(
        params,
        (*grads[:4], g_sh0, grads[5]),
        ms,
        vs,
        g_means_extra=g_means_sh if sh_degree > 0 else None,
        **kw,
    )
    got = selective_adam_trainer_tail_cute(
        params, (*grads[:4], v_colors[:, None, :], grads[5]), ms, vs, sh_colors=colors[0], **kw
    )
    assert float(jnp.max(jnp.abs(ref[0][0] - params[0]))) > 1e-5, "the means were not updated"
    for grp in range(3):
        for k in range(6):
            np.testing.assert_allclose(
                np.asarray(got[grp][k]), np.asarray(ref[grp][k]), rtol=1e-5, atol=1e-6
            )

    # Both Pallas paths must update the same historical moments, even for zero gradients.
    masked = jnp.where(colors[0] > 0, v_colors, 0.0)
    old = selective_adam_trainer_tail_pallas(
        params, (*grads[:4], v_colors[:, None, :], grads[5]), ms, vs, sh_colors=colors[0], **kw
    )
    new = selective_adam_trainer_tail_pallas(
        params, (*grads[:4], masked[:, None, :], grads[5]), ms, vs, sh_grad_masked=True, **kw
    )
    for x, y in zip(jax.tree.leaves(new), jax.tree.leaves(old), strict=True):
        np.testing.assert_array_equal(np.asarray(x).view(np.uint32), np.asarray(y).view(np.uint32))
