# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Pallas -> CuTe -> Pure JAX fallback dispatch, inference, and fused loss."""

from __future__ import annotations

import importlib
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax._src.ops as raw_ops
from _pallas_helpers import (
    _assert_training_close,
    _backend_env,
    _make_scene,
    _rel_l2,
    _train_on,
)
from _training import small_scene
from splatax import ActivatedGaussians, Cameras, RenderConfig, inference, ops, render
from splatax._src import backend
from splatax.losses import fused_l1_ssim_loss, ssim_loss
from splatax.train import TrainConfig

_GPU_BACKENDS = [
    pytest.param("cute", marks=pytest.mark.cute),
    pytest.param("pallas", marks=pytest.mark.pallas),
]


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

    *splats, coeffs, viewmats, Ks, bg = _make_scene(seed=7, n=96, c=1)
    gaussians = ActivatedGaussians(*splats, coeffs[:, :1], coeffs[:, 1:])
    width, height = 96, 80
    cameras = Cameras(viewmats, Ks, width, height)
    rng = np.random.default_rng(11)
    w_rgb = jnp.asarray(rng.standard_normal((1, height, width, 4)), dtype=jnp.float32)

    def _run(gaussians, viewmats):
        out = render(
            gaussians,
            cameras.replace(viewmats=viewmats),
            RenderConfig(depth="expected"),
            background=bg,
        )
        image = jnp.concatenate([out.rgb, out.depth], axis=-1)
        return jnp.sum(image * w_rgb) + jnp.sum(out.alpha), (image, out.alpha)

    grad = jax.value_and_grad(_run, argnums=(0, 1), has_aux=True)
    with _backend_env("cute"):
        (lc, (rc, ac)), gc = grad(gaussians, viewmats)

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
        (lp, (rp, ap)), gp = grad(gaussians, viewmats)
        # Spherical harmonics in half precision
        half = gaussians.replace(sh0=gaussians.sh0.astype(jnp.float16), shN=coeffs[:, 1:] / 2)
        render(half, cameras, RenderConfig(tile_size=16), background=bg)
        # Another camera model, projected with the unscented transform
        ops.project_3dgut(*splats[:3], cameras.replace(model="fisheye"))
        # 32 channels, tiles of 12 pixels (not a power of two), and a query
        features = jnp.ones((96, 32), dtype=jnp.float32)
        render(gaussians, cameras, RenderConfig(tile_size=16), colors=features)
        p = ops.project_3dgs(*splats[:3], cameras)
        opacities = splats[3][None]
        _, isect_12, fids_12 = raw_ops.intersect_tiles(p.means2d, p.radii, p.depths, 12, 8, 7)
        offs_12 = raw_ops.encode_tile_offsets(isect_12, 1, 8, 7)
        raw_ops.rasterize_3dgs(
            p.means2d, p.conics, features[None], opacities, width, height, 12, offs_12, fids_12
        )
        tiles = ops.intersect_tiles(p.means2d, p.radii, p.depths, width, height)
        ops.count_contributing(p.means2d, p.conics, opacities, tiles)
        # Kernels for fixed Gaussians
        inference.render(inference.pack(gaussians, sh_compression="32b"), cameras)

    assert called["pallas_rasterize"] >= 3
    assert called["pallas_proj"] >= 4
    assert called["pallas_ut"] == 1
    assert called["pallas_sparse"] == 1
    assert called["pallas_infer"] == 2  # once to count the intersections
    assert called["cute_any"] == 0
    assert abs(float(lc) - float(lp)) / max(abs(float(lc)), 1.0) < 1e-5
    assert _rel_l2(rp, rc) < 1e-5
    assert _rel_l2(ap, ac) < 1e-5
    for g_p, g_c in zip(jax.tree.leaves(gp), jax.tree.leaves(gc), strict=True):
        assert _rel_l2(g_p, g_c) < 2e-5

    # 2. Pallas unavailable (e.g. pre-Hopper GPU) -> auto falls back cleanly & completely to CuTe
    pallas_before = sum(v for k, v in called.items() if k.startswith("pallas_"))
    monkeypatch.setattr(backend, "pallas_available", lambda: False)
    with _backend_env("auto"):
        # Seven more Gaussians that nobody sees, because what is compiled is not traced again.
        more = jax.tree.map(lambda x: jnp.concatenate([x, x[:7]]), gaussians)
        more = more.replace(opacities=more.opacities.at[96:].set(0.0))
        (_l2, (r2, a2)), _ = grad(more, viewmats)
    pallas_after = sum(v for k, v in called.items() if k.startswith("pallas_"))
    assert pallas_after == pallas_before
    assert called["cute_any"] >= 2
    assert _rel_l2(r2, rc) < 1e-5
    assert _rel_l2(a2, ac) < 1e-5


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_pallas_fused_loss_and_trainer_step():
    """Pallas fused L1+SSIM loss and the training step match CuTe."""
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

    # End-to-end parity of the training step (3DGS + 2DGS)
    # With seed 41, rounding decides whether a Gaussian still reaches one of its pixels.
    gaussians, batch = small_scene(128, seed=42, sh_degree=2, size=(80, 64), focal=120.0)
    for method in ("3dgs", "2dgs"):
        config = TrainConfig(method=method, sh_degree=2, use_bucketing=False)
        cute, pallas = (
            _train_on(b, gaussians, batch, config, range(2)) for b in ("cute", "pallas")
        )
        _assert_training_close(cute, pallas, rel_tol=2e-5)


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
@pytest.mark.parametrize("sh_compression", ["none", "32b", "16b"])
def test_inference_same_on_both_backends(sh_compression):
    *splats, coeffs, viewmats, Ks, bg = _make_scene(seed=53, n=128, c=1)
    gaussians = ActivatedGaussians(*splats, coeffs[:, :1], coeffs[:, 1:])
    packed = inference.pack(gaussians, sh_compression=sh_compression)
    cameras, config = Cameras(viewmats, Ks, 96, 80), RenderConfig(tile_size=16)
    images = {}
    for name in ("cute", "pallas"):
        with _backend_env(name):
            images[name] = inference.render(packed, cameras, config, background=bg[0]).rgbt
        assert images[name].shape == (1, 80, 96, 4) and images[name].dtype == jnp.float16
    difference = images["pallas"].astype(jnp.float32) - images["cute"].astype(jnp.float32)
    assert jnp.max(jnp.abs(difference)) < 5e-3


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.pallas
def test_pallas_fused_loss_shapes_and_uint8(monkeypatch):
    """Single-pass Pallas L1+SSIM matches CuTe and pure JAX for float32/uint8 targets."""
    from splatax._src.cute.fused_loss import fused_loss_and_grad as fused_loss_cute
    from splatax._src.pallas.fused_loss import fused_loss_and_grad_pallas
    from splatax.losses import fused_l1_ssim_loss

    rng = np.random.default_rng(702)
    for height, width in ((33, 1), (17, 23), (64, 80), (128, 160)):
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
            assert _rel_l2(gp, gc) < 1e-5
            assert _rel_l2(gp, gj) < 1e-5


def _fused_loss_module(backend):
    """Module of the L1 + SSIM kernel of a backend, and its function."""
    module = importlib.import_module(f"splatax._src.{backend}.fused_loss")
    return module, getattr(module, f"fused_loss_and_grad{'_pallas' * (backend == 'pallas')}")


@pytest.mark.gpu
@pytest.mark.parametrize("backend", _GPU_BACKENDS)
@pytest.mark.parametrize("dtype", ["float32", "uint8"])
def test_fused_loss_with_a_fourth_channel_and_equal_pixels(dtype, backend):
    """The fourth channel has no gradient, and equal pixels have none of the L1 loss."""
    _, fused_loss_and_grad = _fused_loss_module(backend)

    rng = np.random.default_rng(704)
    target = rng.integers(0, 256, size=(60, 130, 3)).astype(np.uint8)
    target_f32 = target * np.float32(1 / 255)
    pred = rng.uniform(size=(60, 130, 4)).astype(np.float32)
    pred[:30, :, :3] = target_f32[:30]
    loss, grad = fused_loss_and_grad(
        jnp.asarray(pred), jnp.asarray(target if dtype == "uint8" else target_f32)
    )
    with _backend_env("jax"):
        ssim, ssim_grad = jax.value_and_grad(ssim_loss)(pred[..., :3], target_f32)
    difference = pred[..., :3] - target_f32
    np.testing.assert_allclose(loss, 0.8 * np.abs(difference).mean() + 0.2 * ssim, rtol=1e-5)
    # In JAX, the derivative of the absolute value at 0 is 1.
    expected = 0.8 / difference.size * np.sign(difference) + 0.2 * ssim_grad
    assert _rel_l2(grad[..., :3], expected) < 1e-5
    np.testing.assert_array_equal(grad[..., 3], 0)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", _GPU_BACKENDS)
@pytest.mark.parametrize("window_size", [3, 7, 11])
@pytest.mark.parametrize("channels", [3, 4])
def test_fused_loss_with_other_weights_and_windows(channels, window_size, backend):
    rng = np.random.default_rng(705)
    target = jnp.asarray(rng.integers(0, 256, size=(61, 140, 3)), dtype=jnp.uint8)
    pred = jnp.asarray(rng.uniform(size=(61, 140, channels)), dtype=jnp.float32)
    settings = {"ssim_lambda": 0.65, "l2_lambda": 6.0, "window_size": window_size}
    results = {}
    for name in (backend, "jax"):
        with _backend_env(name):
            results[name] = jax.value_and_grad(fused_l1_ssim_loss)(pred, target, **settings)
    (loss, grad), (expected_loss, expected_grad) = results[backend], results["jax"]
    np.testing.assert_allclose(loss, expected_loss, rtol=1e-5)
    assert _rel_l2(grad, expected_grad) < 1e-5


@pytest.mark.gpu
@pytest.mark.parametrize("backend", _GPU_BACKENDS)
def test_fused_loss_does_not_depend_on_the_tiles(monkeypatch, backend):
    fused_loss, fused_loss_and_grad = _fused_loss_module(backend)
    rng = np.random.default_rng(703)
    pred = jnp.asarray(rng.uniform(size=(250, 100, 3)), dtype=jnp.float32)
    target = jnp.asarray(rng.integers(0, 256, size=(250, 100, 3)), dtype=jnp.uint8)
    loss, grad = fused_loss_and_grad(pred, target)
    for tile_size in ((100, 16), (100, 250), (50, 48), (31, 7)):
        monkeypatch.setattr(fused_loss, "_tile_size", lambda *_, size=tile_size: size)
        other_loss, other_grad = fused_loss_and_grad(pred, target)
        np.testing.assert_allclose(other_loss, loss, rtol=1e-6)
        np.testing.assert_array_equal(other_grad, grad)
