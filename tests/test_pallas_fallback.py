# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Pallas -> CuTe -> Pure JAX fallback dispatch, inference, and fused loss."""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax._src.ops as ops
from _pallas_helpers import (
    _backend_env,
    _make_scene,
    _rel_l2,
)
from splatax._src import backend
from splatax._src.cameras import UnscentedTransformParameters
from splatax._src.rendering.gaussians_3d import rasterization
from splatax._src.rendering.inference_renderer import GaussianInferenceRenderer
from splatax._src.scene.gaussian_scene import GaussianScene
from splatax._src.scene.inference_scene import GaussianInferenceScene
from splatax.losses import fused_l1_ssim_loss
from splatax.train import TrainConfig, Trainer, create_splats_from_points


def test_backend_dispatch_priority(monkeypatch):
    """Verify strict backend-level selection: Pallas Mosaic GPU (sm_90+) -> CuTe DSL -> JAX."""
    # Case 1: Both Pallas and CuTe available -> auto selects Pallas EXCLUSIVELY (no CuTe fallback)
    monkeypatch.setattr(backend, "pallas_available", lambda: True)
    monkeypatch.setattr(backend, "cute_available", lambda: True)
    with _backend_env("auto"):
        assert backend.use_pallas(jnp.float32) is True
        assert backend.use_cute(jnp.float32) is False
        assert backend.use_pallas(jnp.float64) is False
        assert backend.use_cute(jnp.float64) is False
    with _backend_env("pallas"):
        assert backend.use_pallas(jnp.float32) is True
        assert backend.use_cute(jnp.float32) is False
        assert backend.use_pallas(jnp.float64) is False
    with _backend_env("cute"):
        assert backend.use_pallas(jnp.float32) is False
        assert backend.use_cute(jnp.float32) is True
    with _backend_env("jax"):
        assert backend.use_pallas(jnp.float32) is False
        assert backend.use_cute(jnp.float32) is False

    # Case 2: Pallas unavailable (e.g. pre-Hopper GPU), CuTe available -> auto falls back to CuTe
    monkeypatch.setattr(backend, "pallas_available", lambda: False)
    monkeypatch.setattr(backend, "cute_available", lambda: True)
    with _backend_env("auto"):
        assert backend.use_pallas(jnp.float32) is False
        assert backend.use_cute(jnp.float32) is True
    with _backend_env("pallas"):
        with pytest.raises(RuntimeError, match="SPLATAX_BACKEND=pallas"):
            backend.use_pallas(jnp.float32)

    # Case 3: CuTe unavailable, Pallas available -> auto uses Pallas
    monkeypatch.setattr(backend, "pallas_available", lambda: True)
    monkeypatch.setattr(backend, "cute_available", lambda: False)
    with _backend_env("auto"):
        assert backend.use_pallas(jnp.float32) is True
        assert backend.use_cute(jnp.float32) is False
    with _backend_env("cute"):
        with pytest.raises(RuntimeError, match="SPLATAX_BACKEND=cute"):
            backend.use_cute(jnp.float32)

    # Case 4: Neither Pallas nor CuTe available -> auto falls back to pure JAX
    monkeypatch.setattr(backend, "pallas_available", lambda: False)
    monkeypatch.setattr(backend, "cute_available", lambda: False)
    monkeypatch.setattr(jax, "default_backend", lambda: "cpu")
    with _backend_env("auto"), warnings.catch_warnings():
        warnings.simplefilter("error")
        assert backend.use_pallas(jnp.float32) is False
        assert backend.use_cute(jnp.float32) is False
    # On a GPU, that fallback is slow and only a missing package away from CuTe: say so, once.
    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    backend._warn_cute_missing.cache_clear()
    with _backend_env("auto"), pytest.warns(RuntimeWarning, match="`cute` extra") as record:
        assert backend.use_cute(jnp.float64) is False
        assert len(record) == 0
        assert backend.use_cute(jnp.float32) is False
        assert backend.use_cute(jnp.float32) is False
    assert len(record) == 1

    # Case 5: Invalid SPLATAX_BACKEND raises ValueError
    with _backend_env("unknown_backend"):
        with pytest.raises(ValueError, match="Unknown SPLATAX_BACKEND"):
            backend.use_pallas(jnp.float32)
        with pytest.raises(ValueError, match="Unknown SPLATAX_BACKEND"):
            backend.use_cute(jnp.float32)


def test_pallas_available_checks_compute_capability(monkeypatch):
    """Pallas Mosaic GPU auto-selection requires Hopper (CC >= 9.0); older GPUs fall back to CuTe."""

    class _FakeDev:
        def __init__(self, cc: str):
            self.compute_capability = cc

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    try:
        backend.pallas_available.cache_clear()
        monkeypatch.setattr(jax, "devices", lambda backend=None: [_FakeDev("8.9")])
        assert backend.pallas_available() is False

        backend.pallas_available.cache_clear()
        monkeypatch.setattr(jax, "devices", lambda backend=None: [_FakeDev("8.0")])
        assert backend.pallas_available() is False

        backend.pallas_available.cache_clear()
        monkeypatch.setattr(jax, "devices", lambda backend=None: [_FakeDev("9.0")])
        assert backend.pallas_available() is True

        backend.pallas_available.cache_clear()
        monkeypatch.setattr(jax, "devices", lambda backend=None: [_FakeDev("12.0")])
        assert backend.pallas_available() is True
    finally:
        backend.pallas_available.cache_clear()


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_auto_priority_pallas_to_cute_end_to_end(monkeypatch):
    """Under SPLATAX_BACKEND=auto, Pallas runs completely without CuTe on sm_90+, else CuTe."""
    import splatax._src.cute._inference_proj as cute_infer
    import splatax._src.cute._sparse_contrib as cute_sparse
    import splatax._src.cute.projection as cute_proj
    import splatax._src.cute.projection_ut as cute_ut
    import splatax._src.cute.rasterize as cute_rast
    import splatax._src.pallas._inference_proj as pl_infer
    import splatax._src.pallas._sparse_contrib_dense as pl_sparse
    import splatax._src.pallas.projection as pl_proj
    import splatax._src.pallas.projection_ut as pl_ut
    import splatax._src.pallas.rasterize as pl_rast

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

    called = {
        "pallas_rasterize": 0,
        "pallas_proj": 0,
        "pallas_ut": 0,
        "pallas_sparse": 0,
        "pallas_infer": 0,
        "cute_any": 0,
    }
    orig_pl_rast = pl_rast.rasterize_3dgs_pallas
    orig_pl_proj = pl_proj.fully_fused_projection_pallas
    orig_pl_ut = pl_ut.fully_fused_projection_ut_pallas
    orig_pl_sparse = pl_sparse.rasterize_num_contributing_gaussians_pallas
    orig_pl_infer = pl_infer.infer_proj_sh_pallas

    orig_cu_rast = cute_rast.rasterize_3dgs_cute
    orig_cu_proj = cute_proj.fully_fused_projection_cute
    orig_cu_ut = cute_ut.fully_fused_projection_ut_cute
    orig_cu_sparse = cute_sparse.rasterize_num_contributing_gaussians_cute
    orig_cu_infer = cute_infer.infer_proj_sh_cute

    def _wrap(orig, key_name):
        def _spy(*args, **kwargs):
            called[key_name] += 1
            return orig(*args, **kwargs)

        return _spy

    monkeypatch.setattr(pl_rast, "rasterize_3dgs_pallas", _wrap(orig_pl_rast, "pallas_rasterize"))
    monkeypatch.setattr(
        pl_proj, "fully_fused_projection_pallas", _wrap(orig_pl_proj, "pallas_proj")
    )
    monkeypatch.setattr(pl_ut, "fully_fused_projection_ut_pallas", _wrap(orig_pl_ut, "pallas_ut"))
    monkeypatch.setattr(
        pl_sparse,
        "rasterize_num_contributing_gaussians_pallas",
        _wrap(orig_pl_sparse, "pallas_sparse"),
    )
    monkeypatch.setattr(pl_infer, "infer_proj_sh_pallas", _wrap(orig_pl_infer, "pallas_infer"))

    monkeypatch.setattr(cute_rast, "rasterize_3dgs_cute", _wrap(orig_cu_rast, "cute_any"))
    monkeypatch.setattr(cute_proj, "fully_fused_projection_cute", _wrap(orig_cu_proj, "cute_any"))
    monkeypatch.setattr(cute_ut, "fully_fused_projection_ut_cute", _wrap(orig_cu_ut, "cute_any"))
    monkeypatch.setattr(
        cute_sparse,
        "rasterize_num_contributing_gaussians_cute",
        _wrap(orig_cu_sparse, "cute_any"),
    )
    monkeypatch.setattr(cute_infer, "infer_proj_sh_cute", _wrap(orig_cu_infer, "cute_any"))

    # 1. Both available -> auto runs ALL ops exclusively on Pallas with ZERO CuTe calls
    with _backend_env("auto"):
        (lp, (rp, ap)), gp = jax.value_and_grad(_run, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
            means, quats, scales, opacities, coeffs, viewmats
        )
        # Packed 3DGS + FP16 SH
        rasterization(
            means,
            quats,
            scales,
            opacities,
            coeffs.astype(jnp.float16),
            viewmats,
            Ks,
            width,
            height,
            sh_degree=3,
            packed=True,
            tile_size=16,
            backgrounds=bg,
        )
        # Non-pinhole (fisheye) general UT
        ops.project_3dgut(
            means,
            quats,
            scales,
            opacities,
            viewmats,
            Ks,
            width,
            height,
            camera_model="fisheye",
            ut_params=UnscentedTransformParameters(),
        )
        # High-channel (cdim=32) + non-power-of-two low-level tile_size=12 + contributing query
        feats32 = jnp.ones((96, 32), dtype=jnp.float32)
        rasterization(
            means,
            quats,
            scales,
            opacities,
            feats32,
            viewmats,
            Ks,
            width,
            height,
            sh_degree=None,
            packed=False,
            tile_size=16,
        )
        rad_q, m2d_q, dep_q, con_q, _ = ops.project_3dgs(
            means, None, quats, scales, viewmats, Ks, width, height
        )
        _, isect_12, fids_12 = ops.intersect_tiles(m2d_q, rad_q, dep_q, 12, 8, 7)
        offs_12 = ops.encode_tile_offsets(isect_12, 1, 8, 7)
        ops.rasterize_3dgs(
            m2d_q,
            con_q,
            jnp.broadcast_to(feats32, (1, 96, 32)),
            jnp.broadcast_to(opacities, (1, 96)),
            width,
            height,
            12,
            offs_12,
            fids_12,
        )
        _, isect_q, fids_q = ops.intersect_tiles(m2d_q, rad_q, dep_q, 16, 6, 5)
        offs_q = ops.encode_tile_offsets(isect_q, 1, 6, 5)
        ops.count_contributing_gaussians(
            m2d_q, con_q, jnp.broadcast_to(opacities, (1, 96)), width, height, 16, offs_q, fids_q
        )
        # Fused inference renderer
        inf_scene = GaussianInferenceScene.from_gaussian_tensors(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=coeffs,
            sh_degree=3,
            sh_compression="32b",
            id="auto_inf",
        )
        renderer = GaussianInferenceRenderer(inf_scene)
        _ = renderer.render(viewmat=viewmats[0], K=Ks[0], width=width, height=height, tile_size=8)

    assert called["pallas_rasterize"] >= 3
    assert called["pallas_proj"] >= 4
    assert called["pallas_ut"] == 1
    assert called["pallas_sparse"] == 1
    assert called["pallas_infer"] == 1
    assert called["cute_any"] == 0
    assert abs(float(lc) - float(lp)) / max(abs(float(lc)), 1.0) < 1e-5
    assert _rel_l2(rp, rc) < 1e-5
    assert _rel_l2(ap, ac) < 1e-5
    for g_p, g_c in zip(gp, gc, strict=True):
        assert _rel_l2(g_p, g_c) < 2e-5

    # 2. Pallas unavailable (e.g. pre-Hopper GPU) -> auto falls back cleanly & completely to CuTe
    pallas_before = sum(v for k, v in called.items() if k.startswith("pallas_"))
    monkeypatch.setattr(backend, "pallas_available", lambda: False)
    with _backend_env("auto"):
        (_l2, (r2, a2)), _ = jax.value_and_grad(_run, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
            means, quats, scales, opacities, coeffs, viewmats
        )
    pallas_after = sum(v for k, v in called.items() if k.startswith("pallas_"))
    assert pallas_after == pallas_before
    assert called["cute_any"] >= 2
    assert _rel_l2(r2, rc) < 1e-5
    assert _rel_l2(a2, ac) < 1e-5


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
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
@pytest.mark.cute
@pytest.mark.pallas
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


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_pallas_fused_loss_shapes_and_uint8(monkeypatch):
    """Single-pass 2D SMEM Pallas L1+SSIM matches CuTe and pure JAX for float32/uint8 targets."""
    from splatax._src.cute.fused_loss import fused_loss_and_grad as fused_loss_cute
    from splatax._src.pallas.fused_loss import fused_loss_and_grad_pallas
    from splatax.losses import fused_l1_ssim_loss

    rng = np.random.default_rng(702)
    for height, width in ((17, 23), (64, 80), (128, 160)):
        pred = jnp.asarray(rng.uniform(0.0, 1.0, size=(height, width, 3)), dtype=jnp.float32)
        tgt_f32 = jnp.asarray(rng.uniform(0.0, 1.0, size=(height, width, 3)), dtype=jnp.float32)
        tgt_u8 = jnp.asarray(rng.integers(0, 256, size=(height, width, 3)), dtype=jnp.uint8)
        for tgt in (tgt_f32, tgt_u8):
            lp, gp = jax.jit(fused_loss_and_grad_pallas)(pred, tgt)
            lc, gc = jax.jit(fused_loss_cute)(pred, tgt)
            monkeypatch.setenv("SPLATAX_BACKEND", "jax")
            lj, gj = jax.jit(lambda x, y: jax.value_and_grad(fused_l1_ssim_loss)(x, y))(pred, tgt)
            np.testing.assert_allclose(float(lp), float(lc), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(float(lp), float(lj), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(np.asarray(gp), np.asarray(gc), atol=1e-5, rtol=1e-5)
            np.testing.assert_allclose(np.asarray(gp), np.asarray(gj), atol=1e-5, rtol=1e-5)
