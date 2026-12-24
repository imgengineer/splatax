# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Pallas Trainer multistep parity, bucketing, persistent buffers, and tail ops."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax._ops as ops
from _pallas_helpers import (
    _assert_trainer_state_close,
    _backend_env,
    _rel_l2,
    _run_trainer_multistep,
)
from splatax.training import TrainConfig, Trainer, create_splats_from_points


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_trainer_multistep_sh_ramp_and_sh0():
    """CuTe, Pallas, and pure JAX Trainer agree across SH ramp 0..4 and sh_degree=0."""
    rng = np.random.default_rng(101)
    n = 96
    pts = jnp.asarray(rng.uniform(-0.8, 0.8, size=(n, 3)), dtype=jnp.float32)
    pts = pts.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 5.0, size=(n,)), dtype=jnp.float32))
    cols = jnp.asarray(rng.uniform(0.1, 0.9, size=(n, 3)), dtype=jnp.float32)
    aniso_scales = jnp.asarray(rng.uniform(-3.0, -1.5, size=(n, 3)), dtype=jnp.float32)
    rand_quats = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    rand_quats = rand_quats / jnp.linalg.norm(rand_quats, axis=-1, keepdims=True)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.array([[[120.0, 0.0, 40.0], [0.0, 120.0, 32.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 64, 80, 3)), dtype=jnp.float32)

    # Ramp active SH degree 0 -> 1 -> 2 -> 3 -> 4 (inactive bands remain zeroed/untouched)
    cfg_ramp = TrainConfig(
        mode="3dgs",
        sh_degree=4,
        sh_degree_interval=1,
        opacity_reg=0.01,
        scale_reg=0.01,
        use_jit=True,
        packed=False,
        tile_size=16,
    )
    res_ramp = {
        b: _run_trainer_multistep(
            pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg_ramp, [0, 1, 2], b
        )
        for b in ("jax", "cute", "pallas")
    }
    _assert_trainer_state_close(res_ramp["jax"], res_ramp["cute"])
    _assert_trainer_state_close(res_ramp["jax"], res_ramp["pallas"])
    # Steps 0..2 reach active_sh_degree=2 -> bands 3,4 (shN[:, 8:]) must stay untouched zeros
    for b in ("jax", "cute", "pallas"):
        _, sp, mom, _ = res_ramp[b]
        assert float(np.max(np.abs(sp["shN"][:, 8:, :]))) == 0.0
        assert float(np.max(np.abs(mom["shN"][0][:, 8:, :]))) == 0.0
        assert float(np.max(np.abs(mom["shN"][1][:, 8:, :]))) == 0.0

    # Continue full ramp through active degree 3 and 4 for cute vs pallas
    res_full = {
        b: _run_trainer_multistep(
            pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg_ramp, [0, 1, 2, 3, 4], b
        )
        for b in ("cute", "pallas")
    }
    _assert_trainer_state_close(res_full["cute"], res_full["pallas"])

    # sh_degree = 0 edge case (empty shN with shape (n, 0, 3))
    cfg_sh0 = TrainConfig(
        mode="3dgs",
        sh_degree=0,
        opacity_reg=0.01,
        scale_reg=0.01,
        use_jit=True,
        packed=False,
        tile_size=16,
    )
    res_sh0 = {
        b: _run_trainer_multistep(
            pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg_sh0, [0, 1], b
        )
        for b in ("jax", "cute", "pallas")
    }
    _assert_trainer_state_close(res_sh0["jax"], res_sh0["cute"])
    _assert_trainer_state_close(res_sh0["jax"], res_sh0["pallas"])

    # Non-zero moments on inactive SH bands when active_sh_degree=1 < max_sh_degree=3
    cfg_decay = TrainConfig(
        mode="3dgs",
        sh_degree=3,
        sh_degree_interval=1,
        use_jit=True,
        packed=False,
        tile_size=16,
    )
    m_seed = jnp.asarray(rng.standard_normal((n, 15, 3)) * 0.05, dtype=jnp.float32)
    v_seed = jnp.asarray(rng.uniform(0.001, 0.02, size=(n, 15, 3)), dtype=jnp.float32)
    res_decay = {
        b: _run_trainer_multistep(
            pts,
            cols,
            aniso_scales,
            rand_quats,
            viewmats,
            Ks,
            tgt,
            cfg_decay,
            [1],
            b,
            init_shn_moments=(m_seed, v_seed),
        )
        for b in ("jax", "cute", "pallas")
    }
    _assert_trainer_state_close(res_decay["jax"], res_decay["cute"])
    _assert_trainer_state_close(res_decay["jax"], res_decay["pallas"])
    # Inactive bands [:, 3:, :] on visible Gaussians must strictly decay from seeded moments
    assert float(np.linalg.norm(res_decay["cute"][2]["shN"][0][:, 3:, :])) < float(
        np.linalg.norm(np.asarray(m_seed[:, 3:, :]))
    )


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
@pytest.mark.parametrize("mode", ["3dgs", "2dgs", "3dgut"])
def test_trainer_multistep_modes_reg_and_mcmc(mode):
    """Multi-step Trainer parity for 3DGS/2DGS/3DGUT with regularization and MCMC strategy."""
    rng = np.random.default_rng(202)
    n = 96
    pts = jnp.asarray(rng.uniform(-0.8, 0.8, size=(n, 3)), dtype=jnp.float32)
    pts = pts.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 5.0, size=(n,)), dtype=jnp.float32))
    cols = jnp.asarray(rng.uniform(0.1, 0.9, size=(n, 3)), dtype=jnp.float32)
    aniso_scales = jnp.asarray(rng.uniform(-3.0, -1.5, size=(n, 3)), dtype=jnp.float32)
    rand_quats = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    rand_quats = rand_quats / jnp.linalg.norm(rand_quats, axis=-1, keepdims=True)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.array([[[120.0, 0.0, 40.0], [0.0, 120.0, 32.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 64, 80, 3)), dtype=jnp.float32)

    cfg = TrainConfig(
        mode=mode,
        sh_degree=3,
        opacity_reg=0.01,
        scale_reg=0.01,
        strategy="default",
        use_jit=True,
        packed=False,
        tile_size=16,
    )
    res_c = _run_trainer_multistep(
        pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg, [0, 1], "cute"
    )
    res_p = _run_trainer_multistep(
        pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg, [0, 1], "pallas"
    )
    _assert_trainer_state_close(res_c, res_p)
    if mode != "3dgut":
        res_j = _run_trainer_multistep(
            pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg, [0, 1], "jax"
        )
        _assert_trainer_state_close(res_j, res_c)

    if mode == "3dgs":
        cfg_mcmc = TrainConfig(
            mode="3dgs",
            sh_degree=3,
            opacity_reg=0.01,
            scale_reg=0.01,
            strategy="mcmc",
            use_jit=True,
            packed=False,
            tile_size=16,
        )
        mc = _run_trainer_multistep(
            pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg_mcmc, [0, 1], "cute"
        )
        mp = _run_trainer_multistep(
            pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg_mcmc, [0, 1], "pallas"
        )
        mj = _run_trainer_multistep(
            pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg_mcmc, [0, 1], "jax"
        )
        # Both Pallas and CuTe use in-kernel Philox4x32-10 + Box-Muller for MCMC noise
        # (distinct PRNG stream from JAX Threefry): check CuTe vs Pallas parity directly,
        # exact state parity with JAX at noise_lr=0, and verify noisy paths perturb means.
        _assert_trainer_state_close(mp, mc)
        mj0 = _run_trainer_multistep(
            pts,
            cols,
            aniso_scales,
            rand_quats,
            viewmats,
            Ks,
            tgt,
            cfg_mcmc,
            [0, 1],
            "jax",
            mcmc_noise_lr=0.0,
        )
        mc0 = _run_trainer_multistep(
            pts,
            cols,
            aniso_scales,
            rand_quats,
            viewmats,
            Ks,
            tgt,
            cfg_mcmc,
            [0, 1],
            "cute",
            mcmc_noise_lr=0.0,
        )
        mp0 = _run_trainer_multistep(
            pts,
            cols,
            aniso_scales,
            rand_quats,
            viewmats,
            Ks,
            tgt,
            cfg_mcmc,
            [0, 1],
            "pallas",
            mcmc_noise_lr=0.0,
        )
        _assert_trainer_state_close(mj0, mc0)
        _assert_trainer_state_close(mj0, mp0)
        mp2 = _run_trainer_multistep(
            pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg_mcmc, [0, 1], "pallas"
        )
        _assert_trainer_state_close(mp, mp2, rel_tol=1e-5)
        assert abs(mc[0][0] - mj[0][0]) < 1e-5
        assert abs(mp[0][0] - mj[0][0]) < 1e-5
        assert _rel_l2(mc[1]["means"], mc0[1]["means"]) > 0.0
        assert _rel_l2(mp[1]["means"], mp0[1]["means"]) > 0.0


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_trainer_bucketing_parity_and_tail_untouched(monkeypatch):
    """Bucketed Trainer matches unbucketed and tail kernels never modify padded rows."""
    from splatax.kernels.selective_adam import selective_adam_trainer_tail_cute
    from splatax.pallas import selective_adam as adam

    rng = np.random.default_rng(303)
    n = 73
    pts = jnp.asarray(rng.uniform(-0.8, 0.8, size=(n, 3)), dtype=jnp.float32)
    pts = pts.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 5.0, size=(n,)), dtype=jnp.float32))
    cols = jnp.asarray(rng.uniform(0.1, 0.9, size=(n, 3)), dtype=jnp.float32)
    aniso_scales = jnp.asarray(rng.uniform(-3.0, -1.5, size=(n, 3)), dtype=jnp.float32)
    rand_quats = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    rand_quats = rand_quats / jnp.linalg.norm(rand_quats, axis=-1, keepdims=True)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.array([[[120.0, 0.0, 40.0], [0.0, 120.0, 32.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 64, 80, 3)), dtype=jnp.float32)

    cfg_b = TrainConfig(
        mode="3dgs",
        sh_degree=3,
        opacity_reg=0.01,
        scale_reg=0.01,
        use_jit=True,
        packed=False,
        tile_size=16,
        use_bucketing=True,
        bucket_min_size=128,
    )
    res_b_c = _run_trainer_multistep(
        pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg_b, [0, 1], "cute"
    )
    res_b_p = _run_trainer_multistep(
        pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg_b, [0, 1], "pallas"
    )
    res_b_j = _run_trainer_multistep(
        pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg_b, [0, 1], "jax"
    )
    _assert_trainer_state_close(res_b_j, res_b_c)
    _assert_trainer_state_close(res_b_j, res_b_p)

    # Direct tail kernel test: sentinel padded rows [n_act:cap] must stay bit-for-bit untouched
    cap, n_act = 128, 73
    shapes = ((cap, 3), (cap, 3), (cap, 4), (cap,), (cap, 1, 3), (cap, 15, 3))
    params = tuple(jnp.asarray(rng.standard_normal(s), dtype=jnp.float32) for s in shapes)
    grads = tuple(jnp.asarray(rng.standard_normal(s) * 0.1, dtype=jnp.float32) for s in shapes)
    ms = tuple(jnp.asarray(rng.standard_normal(s) * 0.05, dtype=jnp.float32) for s in shapes)
    vs = tuple(jnp.asarray(rng.uniform(0.0, 0.02, size=s), dtype=jnp.float32) for s in shapes)
    activations = adam.prep_scales_opacities_pallas(params[1], params[3])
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
    from splatax.kernels.selective_adam import selective_adam_trainer_tail_cute
    from splatax.pallas.selective_adam import selective_adam_trainer_tail_pallas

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
    from splatax.kernels.selective_adam import selective_adam_trainer_tail_cute
    from splatax.pallas.selective_adam import selective_adam_trainer_tail_pallas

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
def test_trainer_persistent_bucket_lazy_sync_and_mutation():
    """Persistent bucket skips per-step pad/slice while honoring lazy read/write/refine sync."""
    rng = np.random.default_rng(142)
    n = 73
    pts = jnp.asarray(rng.uniform(-0.8, 0.8, size=(n, 3)), dtype=jnp.float32)
    pts = pts.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 5.0, size=(n,)), dtype=jnp.float32))
    cols = jnp.asarray(rng.uniform(0.1, 0.9, size=(n, 3)), dtype=jnp.float32)
    aniso_scales = jnp.asarray(rng.uniform(-3.0, -1.5, size=(n, 3)), dtype=jnp.float32)
    rand_quats = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    rand_quats = rand_quats / jnp.linalg.norm(rand_quats, axis=-1, keepdims=True)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.array([[[120.0, 0.0, 40.0], [0.0, 120.0, 32.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 64, 80, 3)), dtype=jnp.float32)

    cfg = TrainConfig(
        mode="3dgs",
        sh_degree=3,
        use_jit=True,
        packed=False,
        tile_size=16,
        use_bucketing=True,
        bucket_min_size=128,
    )
    scene = create_splats_from_points(pts, cols, sh_degree=cfg.sh_degree)
    scene.splats["scales"].set_value(aniso_scales)
    scene.splats["quats"].set_value(rand_quats)
    trainer = Trainer(scene, cfg)
    flush_calls = 0
    orig_flush = trainer._flush_bucket

    def _counted_flush(**kwargs):
        nonlocal flush_calls
        if trainer._bucket_dirty and not trainer._syncing_bucket:
            flush_calls += 1
        orig_flush(**kwargs)

    trainer._flush_bucket = _counted_flush  # type: ignore[method-assign]

    with _backend_env("cute"):
        for s in (0, 1, 2, 3):
            metrics = trainer.train_step(s, viewmats, Ks, tgt, sync_loss=False)
            assert metrics["num_gaussians"] == n
        assert flush_calls == 0

        # Reading any splat, optimizer moment, or strategy state flushes exact (n, ...) view once.
        m_val = scene.splats["means"].get_value()
        assert flush_calls == 1
        assert m_val.shape == (n, 3)
        st_m = trainer.optimizers["means"].state[
            trainer.optimizers["means"]._param_key(
                trainer.optimizers["means"].param_groups[0]["params"][0]
            )
        ]
        assert st_m["exp_avg"].shape == (n, 3)
        assert trainer.strategy_state["grad2d"].shape == (n,)
        assert flush_calls == 1

        # External mutation invalidates the persistent bucket without dropping other updated splats.
        ref_opac = np.asarray(scene.splats["opacities"].get_value())
        new_means = m_val + 0.05
        scene.splats["means"].set_value(new_means)
        assert trainer._bucket is None
        np.testing.assert_allclose(np.asarray(scene.splats["opacities"].get_value()), ref_opac)
        trainer.train_step(4, viewmats, Ks, tgt, sync_loss=False)
        assert trainer._bucket is not None
        assert not jnp.allclose(scene.splats["means"].get_value(), new_means)

        # Densification / prune step flushes cleanly, updates n, and stays consistent with JAX ref.
        trainer.strategy.refine_start_iter = 0
        trainer.strategy.refine_every = 5
        trainer.strategy.grow_grad2d = 1e-6
        m_ref = trainer.train_step(5, viewmats, Ks, tgt, sync_loss=True)
        assert m_ref["num_gaussians"] != n
        assert scene.splats["means"].get_value().shape[0] == m_ref["num_gaussians"]
        assert trainer.strategy_state["grad2d"].shape[0] == m_ref["num_gaussians"]


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_trainer_tail_g_means_extra_parity():
    """g_means_extra fused addition matches pre-summed g_means across CuTe and Pallas tails."""
    from splatax.kernels.selective_adam import selective_adam_trainer_tail_cute
    from splatax.pallas.selective_adam import selective_adam_trainer_tail_pallas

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
    from splatax.kernels.selective_adam import selective_adam_trainer_tail_cute
    from splatax.pallas.selective_adam import selective_adam_trainer_tail_pallas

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
