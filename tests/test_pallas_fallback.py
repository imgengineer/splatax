"""Tests for CuTe -> Pallas -> Pure JAX fallback dispatch and Pallas GPU parity."""

from __future__ import annotations

import contextlib
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax._ops as ops
from splatax import (
    UnscentedTransformParameters,
    fused_l1_ssim_loss,
    rasterization,
    rasterization_2dgs,
)
from splatax.experimental.render import GaussianInferenceRenderer
from splatax.scene import GaussianInferenceScene, GaussianScene
from splatax.training import TrainConfig, Trainer, create_splats_from_points


@contextlib.contextmanager
def _backend_env(value: str | None):
    old = os.environ.get("SPLATAX_BACKEND")
    if value is None:
        os.environ.pop("SPLATAX_BACKEND", None)
    else:
        os.environ["SPLATAX_BACKEND"] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("SPLATAX_BACKEND", None)
        else:
            os.environ["SPLATAX_BACKEND"] = old


def _rel_l2(a, b) -> float:
    a_f = np.asarray(a, dtype=np.float64)
    b_f = np.asarray(b, dtype=np.float64)
    return float(np.linalg.norm(a_f - b_f) / max(np.linalg.norm(b_f), 1e-12))


def _make_scene(seed: int = 0, n: int = 128, c: int = 2, sh_degree: int = 3):
    rng = np.random.default_rng(seed)
    means = jnp.asarray(rng.uniform(-0.8, 0.8, size=(n, 3)), dtype=jnp.float32)
    means = means.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 5.5, size=(n,)), dtype=jnp.float32))
    quats = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jnp.asarray(np.exp(rng.uniform(-3.0, -1.6, size=(n, 3))), dtype=jnp.float32)
    opacities = jnp.asarray(rng.uniform(0.15, 0.9, size=(n,)), dtype=jnp.float32)
    k_sh = (sh_degree + 1) ** 2
    coeffs = jnp.asarray(rng.standard_normal((n, k_sh, 3)) * 0.25, dtype=jnp.float32)
    vm = np.tile(np.eye(4, dtype=np.float32)[None], (c, 1, 1))
    if c > 1:
        vm[1, :3, 3] = np.array([0.2, -0.15, 0.3], dtype=np.float32)
    viewmats = jnp.asarray(vm)
    Ks = jnp.asarray(
        np.tile(
            np.array([[120.0, 0.0, 48.0], [0.0, 120.0, 40.0], [0.0, 0.0, 1.0]], dtype=np.float32)[
                None
            ],
            (c, 1, 1),
        )
    )
    bg = jnp.asarray(rng.uniform(0.1, 0.9, size=(c, 3)), dtype=jnp.float32)
    return means, quats, scales, opacities, coeffs, viewmats, Ks, bg


def test_backend_dispatch_priority(monkeypatch):
    """Verify strict Priority 1 (CuTe) -> Priority 2 (Pallas) -> Priority 3 (JAX) dispatch."""
    # Case 1: Both CuTe and Pallas available -> auto selects CuTe
    monkeypatch.setattr(ops, "_cute_available", lambda: True)
    monkeypatch.setattr(ops, "_pallas_available", lambda: True)
    with _backend_env("auto"):
        assert ops._use_cute(jnp.float32) is True
        assert ops._use_pallas(jnp.float32) is False
        assert ops._use_cute(jnp.float64) is False
        assert ops._use_pallas(jnp.float64) is False
    with _backend_env("pallas"):
        assert ops._use_cute(jnp.float32) is False
        assert ops._use_pallas(jnp.float32) is True
        assert ops._use_pallas(jnp.float64) is False
    with _backend_env("cute"):
        assert ops._use_cute(jnp.float32) is True
        assert ops._use_pallas(jnp.float32) is False
    with _backend_env("jax"):
        assert ops._use_cute(jnp.float32) is False
        assert ops._use_pallas(jnp.float32) is False

    # Case 2: CuTe unavailable, Pallas available -> auto falls back to Pallas
    monkeypatch.setattr(ops, "_cute_available", lambda: False)
    monkeypatch.setattr(ops, "_pallas_available", lambda: True)
    with _backend_env("auto"):
        assert ops._use_cute(jnp.float32) is False
        assert ops._use_pallas(jnp.float32) is True
    with _backend_env("cute"):
        with pytest.raises(RuntimeError, match="SPLATAX_BACKEND=cute"):
            ops._use_cute(jnp.float32)

    # Case 3: Neither CuTe nor Pallas available -> auto falls back to pure JAX
    monkeypatch.setattr(ops, "_cute_available", lambda: False)
    monkeypatch.setattr(ops, "_pallas_available", lambda: False)
    with _backend_env("auto"):
        assert ops._use_cute(jnp.float32) is False
        assert ops._use_pallas(jnp.float32) is False
    with _backend_env("pallas"):
        with pytest.raises(RuntimeError, match="SPLATAX_BACKEND=pallas"):
            ops._use_pallas(jnp.float32)

    # Case 4: Invalid SPLATAX_BACKEND raises ValueError
    with _backend_env("unknown_backend"):
        with pytest.raises(ValueError, match="Unknown SPLATAX_BACKEND"):
            ops._use_cute(jnp.float32)
        with pytest.raises(ValueError, match="Unknown SPLATAX_BACKEND"):
            ops._use_pallas(jnp.float32)


@pytest.mark.gpu
def test_auto_fallback_cute_to_pallas_end_to_end(monkeypatch):
    """When CuTe is unavailable under SPLATAX_BACKEND=auto, rendering falls back to Pallas."""
    import splatax.pallas.rasterize as pl_rast

    means, quats, scales, opacities, coeffs, viewmats, Ks, bg = _make_scene(seed=7, n=96, c=1)
    width, height = 96, 80
    rng = np.random.default_rng(11)
    w_rgb = jnp.asarray(rng.standard_normal((1, height, width, 4)), dtype=jnp.float32)

    def _run(m, q, s, op, co, vm):
        rgb, alpha, _ = rasterization(
            m,
            q,
            s,
            op,
            co,
            vm,
            Ks,
            width,
            height,
            sh_degree=3,
            packed=False,
            backgrounds=bg,
            render_mode="RGB+ED",
        )
        return jnp.sum(rgb * w_rgb) + jnp.sum(alpha), (rgb, alpha)

    with _backend_env("cute"):
        (lc, (rc, ac)), gc = jax.value_and_grad(_run, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
            means, quats, scales, opacities, coeffs, viewmats
        )

    called = {"pallas_rasterize": 0}
    orig_rast = pl_rast.rasterize_3dgs_pallas

    def _spy(*args, **kwargs):
        called["pallas_rasterize"] += 1
        return orig_rast(*args, **kwargs)

    monkeypatch.setattr(ops, "_cute_available", lambda: False)
    monkeypatch.setattr(pl_rast, "rasterize_3dgs_pallas", _spy)
    with _backend_env("auto"):
        assert ops._use_cute(jnp.float32) is False
        assert ops._use_pallas(jnp.float32) is True
        (lp, (rp, ap)), gp = jax.value_and_grad(_run, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
            means, quats, scales, opacities, coeffs, viewmats
        )

    assert called["pallas_rasterize"] == 1
    assert abs(float(lc) - float(lp)) / max(abs(float(lc)), 1.0) < 1e-5
    assert _rel_l2(rp, rc) < 1e-5
    assert _rel_l2(ap, ac) < 1e-5
    for g_p, g_c in zip(gp, gc):
        assert _rel_l2(g_p, g_c) < 2e-5


@pytest.mark.gpu
@pytest.mark.parametrize("rasterize_mode", ["classic", "antialiased"])
@pytest.mark.parametrize("tile_size", [8, 16])
@pytest.mark.parametrize("split_sh", [False, True])
def test_pallas_3dgs_parity_fwd_bwd(rasterize_mode, tile_size, split_sh):
    """Pallas 3DGS forward & backward under @jax.jit match CuTe and pure JAX."""
    means, quats, scales, opacities, coeffs, viewmats, Ks, bg = _make_scene(seed=13, n=128, c=2)
    width, height = 96, 80
    rng = np.random.default_rng(19)
    w_rgb = jnp.asarray(rng.standard_normal((2, height, width, 4)), dtype=jnp.float32)
    carrier = jnp.zeros((2, 128, 2), dtype=jnp.float32)
    sh0, shN = coeffs[:, :1, :], coeffs[:, 1:, :]

    def _eval(backend: str):
        with _backend_env(backend):

            @jax.jit
            def _step(m, q, s, op, c0, cN, vm, car):
                def _loss(m_, q_, s_, op_, c0_, cN_, vm_, car_):
                    c_in = (c0_, cN_) if split_sh else jnp.concatenate([c0_, cN_], axis=1)
                    rgb, alpha, _ = rasterization(
                        m_,
                        q_,
                        s_,
                        op_,
                        c_in,
                        vm_,
                        Ks,
                        width,
                        height,
                        sh_degree=3,
                        packed=False,
                        tile_size=tile_size,
                        backgrounds=bg,
                        render_mode="RGB+ED",
                        rasterize_mode=rasterize_mode,
                        absgrad=True,
                        means2d_grad_carrier=car_,
                    )
                    return jnp.sum(rgb * w_rgb) + jnp.sum(alpha), (rgb, alpha)

                return jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7), has_aux=True)(
                    m, q, s, op, c0, cN, vm, car
                )

            return _step(means, quats, scales, opacities, sh0, shN, viewmats, carrier)

    (lc, (rc, ac)), gc = _eval("cute")
    (lp, (rp, ap)), gp = _eval("pallas")
    assert _rel_l2(rp, rc) < 1e-5
    assert _rel_l2(ap, ac) < 1e-5
    for g_p, g_c in zip(gp, gc):
        assert _rel_l2(g_p, g_c) < 5e-5

    if rasterize_mode == "antialiased" and tile_size == 16 and not split_sh:
        (_, (rj, aj)), gj = _eval("jax")
        assert _rel_l2(rp, rj) < 1e-5
        assert _rel_l2(ap, aj) < 1e-5
        for g_p, g_j in zip(gp, gj):
            assert _rel_l2(g_p, g_j) < 3e-5


@pytest.mark.gpu
def test_pallas_2dgs_parity_fwd_bwd():
    """Pallas 2DGS projection + rasterizer (distloss, normals, absgrad) match CuTe."""
    means, quats, scales, opacities, coeffs, viewmats, Ks, bg = _make_scene(
        seed=23, n=128, c=2, sh_degree=2
    )
    width, height = 96, 80
    rng = np.random.default_rng(29)
    w_rgb = jnp.asarray(rng.standard_normal((2, height, width, 4)), dtype=jnp.float32)
    w_nor = jnp.asarray(rng.standard_normal((2, height, width, 3)), dtype=jnp.float32)
    w_dist = jnp.asarray(rng.standard_normal((2, height, width, 1)), dtype=jnp.float32)
    carrier = jnp.zeros((2, 128, 2), dtype=jnp.float32)

    def _eval(backend: str):
        with _backend_env(backend):

            @jax.jit
            def _step(m, q, s, op, co, vm, car):
                def _loss(m_, q_, s_, op_, co_, vm_, car_):
                    rc, ra, rn, _, rd, rmed, _ = rasterization_2dgs(
                        m_,
                        q_,
                        s_,
                        op_,
                        co_,
                        vm_,
                        Ks,
                        width,
                        height,
                        sh_degree=2,
                        packed=False,
                        tile_size=16,
                        backgrounds=bg,
                        render_mode="RGB+ED",
                        absgrad=True,
                        distloss=True,
                        gradient_2dgs_carrier=car_,
                    )
                    loss = (
                        jnp.sum(rc * w_rgb)
                        + jnp.sum(ra)
                        + jnp.sum(rn * w_nor)
                        + jnp.sum(rd * w_dist)
                    )
                    return loss, (rc, ra, rn, rd, rmed)

                return jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6), has_aux=True)(
                    m, q, s, op, co, vm, car
                )

            return _step(means, quats, scales, opacities, coeffs, viewmats, carrier)

    (_, out_c), gc = _eval("cute")
    (_, out_p), gp = _eval("pallas")
    for op_, oc_ in zip(out_p, out_c):
        assert _rel_l2(op_, oc_) < 5e-5
    for g_p, g_c in zip(gp, gc):
        assert _rel_l2(g_p, g_c) < 5e-5


@pytest.mark.gpu
@pytest.mark.parametrize("camera_model", ["pinhole", "fisheye"])
def test_pallas_3dgut_eval3d_parity_fwd_bwd(camera_model):
    """Pallas UT projection + Eval3D rasterizer (inline pinhole & fisheye rays) match CuTe."""
    means, quats, scales, opacities, coeffs, viewmats, Ks, bg = _make_scene(
        seed=31, n=96, c=1, sh_degree=1
    )
    width, height = 64, 64
    rng = np.random.default_rng(37)
    w_rgb = jnp.asarray(rng.standard_normal((1, height, width, 4)), dtype=jnp.float32)
    w_nor = jnp.asarray(rng.standard_normal((1, height, width, 3)), dtype=jnp.float32)

    def _eval(backend: str):
        with _backend_env(backend):

            @jax.jit
            def _step(m, q, s, op, co):
                def _loss(m_, q_, s_, op_, co_):
                    rgb, alpha, meta = rasterization(
                        m_,
                        q_,
                        s_,
                        op_,
                        co_,
                        viewmats,
                        Ks,
                        width,
                        height,
                        sh_degree=1,
                        packed=False,
                        tile_size=8,
                        backgrounds=bg,
                        render_mode="RGB-Ed",
                        camera_model=camera_model,
                        with_ut=True,
                        with_eval3d=True,
                        return_normals=True,
                        ut_params=UnscentedTransformParameters(require_all_sigma_points_valid=True),
                    )
                    nor = meta["normals"]
                    return jnp.sum(rgb * w_rgb) + jnp.sum(alpha) + jnp.sum(nor * w_nor), (
                        rgb,
                        alpha,
                        nor,
                    )

                return jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4), has_aux=True)(
                    m, q, s, op, co
                )

            return _step(means, quats, scales, opacities, coeffs)

    (_, out_c), gc = _eval("cute")
    (_, out_p), gp = _eval("pallas")
    for op_, oc_ in zip(out_p, out_c):
        assert _rel_l2(op_, oc_) < 5e-5
    for g_p, g_c in zip(gp, gc):
        assert _rel_l2(g_p, g_c) < 5e-5


@pytest.mark.gpu
def test_pallas_fused_loss_and_trainer_step():
    """Pallas fused L1+SSIM loss and Trainer.train_step (fused6 SelectiveAdam) match CuTe."""
    rng = np.random.default_rng(41)
    pred = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 64, 80, 3)), dtype=jnp.float32)
    tgt_f = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 64, 80, 3)), dtype=jnp.float32)
    tgt_u8 = jnp.asarray(rng.integers(0, 256, size=(1, 64, 80, 3)), dtype=jnp.uint8)

    for tgt in (tgt_f, tgt_u8):
        with _backend_env("cute"):
            lc, gc = jax.value_and_grad(lambda p: fused_l1_ssim_loss(p, tgt, 0.2))(pred)
        with _backend_env("pallas"):
            lp, gp = jax.value_and_grad(lambda p: fused_l1_ssim_loss(p, tgt, 0.2))(pred)
        assert abs(float(lc) - float(lp)) < 1e-5
        assert _rel_l2(gp, gc) < 1e-5

    # End-to-end Trainer.train_step parity (3DGS + 2DGS) with fused6 SelectiveAdam
    n = 128
    pts = jnp.asarray(rng.uniform(-0.8, 0.8, size=(n, 3)), dtype=jnp.float32)
    pts = pts.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 5.0, size=(n,)), dtype=jnp.float32))
    cols = jnp.asarray(rng.uniform(0.1, 0.9, size=(n, 3)), dtype=jnp.float32)
    aniso_scales = jnp.asarray(rng.uniform(-3.0, -1.5, size=(n, 3)), dtype=jnp.float32)
    rand_quats = jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32)
    rand_quats = rand_quats / jnp.linalg.norm(rand_quats, axis=-1, keepdims=True)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.array([[[120.0, 0.0, 40.0], [0.0, 120.0, 32.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)

    for mode in ("3dgs", "2dgs"):
        cfg = TrainConfig(mode=mode, sh_degree=2, use_jit=True, packed=False, tile_size=16)

        def _run_trainer(backend: str):
            scene: GaussianScene = create_splats_from_points(pts, cols, sh_degree=2)
            scene.splats["scales"].set_value(aniso_scales)
            scene.splats["quats"].set_value(rand_quats)
            trainer = Trainer(scene, cfg)
            with _backend_env(backend):
                m0 = trainer.train_step(0, viewmats, Ks, tgt_f)
                m1 = trainer.train_step(1, viewmats, Ks, tgt_f)
            return m0["loss"], m1["loss"], {k: v.get_value() for k, v in scene.splats.items()}

        l0_c, l1_c, sp_c = _run_trainer("cute")
        l0_p, l1_p, sp_p = _run_trainer("pallas")
        assert abs(l0_c - l0_p) < 1e-5
        assert abs(l1_c - l1_p) < 1e-5
        for k in sp_c:
            assert _rel_l2(sp_p[k], sp_c[k]) < 2e-5


@pytest.mark.gpu
@pytest.mark.parametrize("sh_compression", ["none", "32b", "16b"])
def test_pallas_inference_renderer(sh_compression):
    """GaussianInferenceRenderer works seamlessly under SPLATAX_BACKEND=pallas."""
    means, quats, scales, opacities, coeffs, viewmats, Ks, bg = _make_scene(seed=53, n=128, c=1)
    inf_scene = GaussianInferenceScene.from_gaussian_tensors(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=coeffs,
        sh_degree=3,
        sh_compression=sh_compression,
        id="pallas_inf",
    )
    with _backend_env("cute"):
        with GaussianInferenceRenderer(inf_scene, tile_size=16) as r_c:
            f_c = r_c.render(
                viewmat=viewmats[0], K=Ks[0], width=96, height=80, background=bg[0]
            ).frame
    with _backend_env("pallas"):
        with GaussianInferenceRenderer(inf_scene, tile_size=16) as r_p:
            f_p = r_p.render(
                viewmat=viewmats[0], K=Ks[0], width=96, height=80, background=bg[0]
            ).frame
    assert f_p.shape == (1, 80, 96, 4)
    assert f_p.dtype == jnp.float16
    assert float(jnp.max(jnp.abs(f_p.astype(jnp.float32) - f_c.astype(jnp.float32)))) < 5e-3
