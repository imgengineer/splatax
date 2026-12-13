# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Pallas -> CuTe -> Pure JAX fallback dispatch and Pallas GPU parity."""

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
    """Verify strict backend-level selection: Pallas Mosaic GPU (sm_90+) -> CuTe DSL -> JAX."""
    # Case 1: Both Pallas and CuTe available -> auto selects Pallas EXCLUSIVELY (no CuTe fallback)
    monkeypatch.setattr(ops, "_pallas_available", lambda: True)
    monkeypatch.setattr(ops, "_cute_available", lambda: True)
    with _backend_env("auto"):
        assert ops._use_pallas(jnp.float32) is True
        assert ops._use_cute(jnp.float32) is False
        assert ops._use_pallas(jnp.float64) is False
        assert ops._use_cute(jnp.float64) is False
    with _backend_env("pallas"):
        assert ops._use_pallas(jnp.float32) is True
        assert ops._use_cute(jnp.float32) is False
        assert ops._use_pallas(jnp.float64) is False
    with _backend_env("cute"):
        assert ops._use_pallas(jnp.float32) is False
        assert ops._use_cute(jnp.float32) is True
    with _backend_env("jax"):
        assert ops._use_pallas(jnp.float32) is False
        assert ops._use_cute(jnp.float32) is False

    # Case 2: Pallas unavailable (e.g. pre-Hopper GPU), CuTe available -> auto falls back to CuTe
    monkeypatch.setattr(ops, "_pallas_available", lambda: False)
    monkeypatch.setattr(ops, "_cute_available", lambda: True)
    with _backend_env("auto"):
        assert ops._use_pallas(jnp.float32) is False
        assert ops._use_cute(jnp.float32) is True
    with _backend_env("pallas"):
        with pytest.raises(RuntimeError, match="SPLATAX_BACKEND=pallas"):
            ops._use_pallas(jnp.float32)

    # Case 3: CuTe unavailable, Pallas available -> auto uses Pallas
    monkeypatch.setattr(ops, "_pallas_available", lambda: True)
    monkeypatch.setattr(ops, "_cute_available", lambda: False)
    with _backend_env("auto"):
        assert ops._use_pallas(jnp.float32) is True
        assert ops._use_cute(jnp.float32) is False
    with _backend_env("cute"):
        with pytest.raises(RuntimeError, match="SPLATAX_BACKEND=cute"):
            ops._use_cute(jnp.float32)

    # Case 4: Neither Pallas nor CuTe available -> auto falls back to pure JAX
    monkeypatch.setattr(ops, "_pallas_available", lambda: False)
    monkeypatch.setattr(ops, "_cute_available", lambda: False)
    with _backend_env("auto"):
        assert ops._use_pallas(jnp.float32) is False
        assert ops._use_cute(jnp.float32) is False

    # Case 5: Invalid SPLATAX_BACKEND raises ValueError
    with _backend_env("unknown_backend"):
        with pytest.raises(ValueError, match="Unknown SPLATAX_BACKEND"):
            ops._use_pallas(jnp.float32)
        with pytest.raises(ValueError, match="Unknown SPLATAX_BACKEND"):
            ops._use_cute(jnp.float32)


def test_pallas_available_checks_compute_capability(monkeypatch):
    """Pallas Mosaic GPU auto-selection requires Hopper (CC >= 9.0); older GPUs fall back to CuTe."""

    class _FakeDev:
        def __init__(self, cc: str):
            self.compute_capability = cc

    monkeypatch.setattr(jax, "default_backend", lambda: "gpu")
    try:
        ops._pallas_available.cache_clear()
        monkeypatch.setattr(jax, "devices", lambda backend=None: [_FakeDev("8.9")])
        assert ops._pallas_available() is False

        ops._pallas_available.cache_clear()
        monkeypatch.setattr(jax, "devices", lambda backend=None: [_FakeDev("8.0")])
        assert ops._pallas_available() is False

        ops._pallas_available.cache_clear()
        monkeypatch.setattr(jax, "devices", lambda backend=None: [_FakeDev("9.0")])
        assert ops._pallas_available() is True

        ops._pallas_available.cache_clear()
        monkeypatch.setattr(jax, "devices", lambda backend=None: [_FakeDev("12.0")])
        assert ops._pallas_available() is True
    finally:
        ops._pallas_available.cache_clear()


@pytest.mark.gpu
def test_auto_priority_pallas_to_cute_end_to_end(monkeypatch):
    """Under SPLATAX_BACKEND=auto, Pallas runs completely without CuTe on sm_90+, else CuTe."""
    import splatax.kernels.inference_fused as cute_infer
    import splatax.kernels.projection as cute_proj
    import splatax.kernels.projection_ut as cute_ut
    import splatax.kernels.rasterize as cute_rast
    import splatax.kernels.sparse as cute_sparse
    import splatax.pallas.inference_fused as pl_infer
    import splatax.pallas.projection as pl_proj
    import splatax.pallas.projection_ut as pl_ut
    import splatax.pallas.rasterize as pl_rast
    import splatax.pallas.sparse as pl_sparse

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
        ops.fully_fused_projection_with_ut(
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
        rad_q, m2d_q, dep_q, con_q, _ = ops.fully_fused_projection(
            means, None, quats, scales, viewmats, Ks, width, height
        )
        _, isect_12, fids_12 = ops.isect_tiles(m2d_q, rad_q, dep_q, 12, 8, 7)
        offs_12 = ops.isect_offset_encode(isect_12, 1, 8, 7)
        ops.rasterize_to_pixels(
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
        _, isect_q, fids_q = ops.isect_tiles(m2d_q, rad_q, dep_q, 16, 6, 5)
        offs_q = ops.isect_offset_encode(isect_q, 1, 6, 5)
        ops.rasterize_num_contributing_gaussians(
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
    for g_p, g_c in zip(gp, gc):
        assert _rel_l2(g_p, g_c) < 2e-5

    # 2. Pallas unavailable (e.g. pre-Hopper GPU) -> auto falls back cleanly & completely to CuTe
    pallas_before = sum(v for k, v in called.items() if k.startswith("pallas_"))
    monkeypatch.setattr(ops, "_pallas_available", lambda: False)
    with _backend_env("auto"):
        (l2, (r2, a2)), _ = jax.value_and_grad(_run, argnums=(0, 1, 2, 3, 4, 5), has_aux=True)(
            means, quats, scales, opacities, coeffs, viewmats
        )
    pallas_after = sum(v for k, v in called.items() if k.startswith("pallas_"))
    assert pallas_after == pallas_before
    assert called["cute_any"] >= 2
    assert _rel_l2(r2, rc) < 1e-5
    assert _rel_l2(a2, ac) < 1e-5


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
def test_trainer_conic_vjp_thin_gaussian():
    """Check cancellation along the long axis against a float64 inverse VJP."""
    from splatax.pallas.projection import fully_fused_projection_pallas

    means = jnp.array([[0.0, 0.0, 1.0]], jnp.float32)
    quats = jnp.array([[1.0, 0.0, 0.0, 0.0]], jnp.float32)
    scales = jnp.array([[0.5, 1e-5, 0.01]], jnp.float32)
    rot = np.array([[0.8, -0.6], [0.6, 0.8]], dtype=np.float32)
    vm = jnp.eye(4, dtype=jnp.float32).at[:2, :2].set(rot)
    k = jnp.array([[1024, 0, 64], [0, 1024, 64], [0, 0, 1]], jnp.float32)

    def project(q, s):
        return fully_fused_projection_pallas(
            means,
            None,
            q,
            s,
            vm[None],
            k[None],
            128,
            128,
            compute_cam_grad=False,
            visible_only=True,
        )[3][0, 0]

    c, pullback = jax.vjp(project, quats, scales)
    # Use the saved FP32 conic so the reference isolates backward rounding.
    conic = np.asarray(c, np.float64)[[0, 1, 1, 2]].reshape(2, 2)
    assert np.linalg.cond(conic) > 1e5
    jac = 1024 * rot.astype(np.float64)
    sx, sy, _ = np.asarray(scales[0], np.float64)
    for xy in (np.float32(0.48), np.nextafter(np.float32(0.48), np.float32(1.0))):
        g = np.array([[0.64, xy], [xy, 0.36]], np.float32)
        dq, ds = pullback(jnp.array([g[0, 0], 2 * xy, g[1, 1]], jnp.float32))
        v = -jac.T @ (conic @ g @ conic) @ jac
        # At identity, only the z quaternion component rotates the projected axes.
        np.testing.assert_allclose(ds[0], [2 * sx * v[0, 0], 2 * sy * v[1, 1], 0], atol=1e-6)
        np.testing.assert_allclose(dq[0], [0, 0, 0, 4 * (sx**2 - sy**2) * v[0, 1]], atol=1e-6)


@pytest.mark.gpu
def test_trainer_projection_activations():
    """The fused projection must hand the same values and activated-space VJP to Adam."""
    from splatax.pallas.projection import fully_fused_projection_pallas
    from splatax.pallas.selective_adam import prep_scales_opacities_pallas

    means, quats, scales, _, _, vm, ks, _ = _make_scene(seed=83, n=131, c=1)
    means = means.at[::7, 2].set(-1.0)
    means = means.at[5].set(jnp.array([100.0, 100.0, 2.0], jnp.float32))  # outside frustum
    log_scales = jnp.log(scales)
    logits = jnp.linspace(-6.0, 5.0, len(means), dtype=jnp.float32)
    # Straddle the 1/255 cull threshold and exercise both sigmoid branches.
    cutoff = -np.log(254.0)
    logits = logits.at[1:5].set(
        jnp.array([cutoff - 1e-4, cutoff + 1e-4, -100.0, 100.0], jnp.float32)
    )

    def run(fused):
        def loss(m, q, s, op):
            rad, xy, z, con, projected_op = fully_fused_projection_pallas(
                m,
                None,
                q,
                s,
                vm,
                ks,
                96,
                80,
                opacities=op,
                compute_cam_grad=False,
                defer_activation_bwd=fused,
            )
            opacity = projected_op if fused else op[None]
            opacity = jnp.where(jnp.all(rad > 0, axis=-1), opacity, 0.0)
            values = (xy, z, con, opacity)
            return sum(jnp.sum(v) for v in values), (rad, *values)

        raw = (log_scales, logits)
        inputs = raw if fused else prep_scales_opacities_pallas(*raw)
        return jax.value_and_grad(loss, argnums=(0, 1, 2, 3), has_aux=True)(means, quats, *inputs)

    expected = run(False)
    actual = run(True)
    assert jnp.any(expected[1][2]) and jnp.any(expected[1][3])
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(x).view(np.uint32), np.asarray(y).view(np.uint32))

    # Also verify calc_compensations=True with defer_activation_bwd=True (antialiased training).
    def run_aa(fused):
        def loss_aa(m, q, s, op):
            rad, xy, z, con, comp_or_op = fully_fused_projection_pallas(
                m,
                None,
                q,
                s,
                vm,
                ks,
                96,
                80,
                opacities=op,
                calc_compensations=True,
                compute_cam_grad=False,
                defer_activation_bwd=fused,
            )
            opacity = comp_or_op if fused else op[None] * comp_or_op
            opacity = jnp.where(jnp.all(rad > 0, axis=-1), opacity, 0.0)
            values = (xy, z, con, opacity)
            return sum(jnp.sum(v) for v in values), (rad, *values)

        raw = (log_scales, logits)
        inputs = raw if fused else prep_scales_opacities_pallas(*raw)
        return jax.value_and_grad(loss_aa, argnums=(0, 1, 2, 3), has_aux=True)(
            means, quats, *inputs
        )

    expected_aa = run_aa(False)
    actual_aa = run_aa(True)
    assert jnp.any(expected_aa[1][2]) and jnp.any(expected_aa[1][3])
    for x, y in zip(jax.tree.leaves(actual_aa), jax.tree.leaves(expected_aa), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-5, atol=1e-6, equal_nan=False)
    # Dense fused projection zeros culled opacities (behind camera, out of frustum, low opacity).
    rad_raw, _, _, _, op_raw = fully_fused_projection_pallas(
        means,
        None,
        quats,
        log_scales,
        vm,
        ks,
        96,
        80,
        opacities=logits,
        compute_cam_grad=False,
        visible_only=False,
        defer_activation_bwd=True,
    )
    culled = ~jnp.all(rad_raw > 0, axis=-1)
    assert bool(culled[0, 0]) and bool(culled[0, 1]) and bool(culled[0, 5])
    np.testing.assert_array_equal(np.asarray(op_raw[culled]), 0.0)


@pytest.mark.gpu
def test_trainer_visible_only_projection(monkeypatch):
    """Poison culled rows: neither compact rasterization nor the Adam tail may use them."""
    from collections import OrderedDict

    from splatax.pallas import _mgpu, isect, projection, rasterize, sh
    from splatax.training import trainer

    pts, _, _, _, _, vm, ks, _ = _make_scene(seed=91, n=97, c=1)
    pts = pts.at[::3, 2].set(-1.0)
    colors = jnp.full_like(pts, 0.5)
    target = jnp.full((1, 80, 96, 3), 0.25, jnp.float32)
    orig_fwd = projection._proj_3dgs_fwd_pallas
    orig_bwd = projection._proj_3dgs_bwd_pallas
    calls = []
    orig_sh = sh._sh_dense_fwd_coalesced_pallas
    orig_pack = rasterize._pack_aos_3dgs_pallas
    orig_raster = rasterize._backward_3dgs_pallas
    fused = []

    def poison(x, radii):
        visible = jnp.all(radii.reshape(-1, 2) > 0, axis=1)
        return jnp.where(visible[:, None], x.reshape(len(visible), -1), jnp.nan).reshape(-1)

    def fwd(*args, **kwargs):
        rad, xy, z, con, comp, *rest = orig_fwd(*args, **kwargs)
        fused.append(kwargs["fuse_activations"])
        if kwargs.get("visible_only"):
            calls.append("fwd")
            return rad, poison(xy, rad), poison(z, rad), poison(con, rad), poison(comp, rad), *rest
        return rad, xy, z, con, comp, *rest

    def bwd(*args, **kwargs):
        result = orig_bwd(*args, **kwargs)
        fused.append(kwargs["fuse_activations"])
        if kwargs.get("adam") is not None:
            calls.append("adam")
            # Only d(means) is a partially written gradient; the rest is live state.
            return poison(result[0], args[6]), *result[1:]
        gm, gq, gs, gcov, gvm, *rest = result
        if kwargs.get("visible_only"):
            calls.append("bwd")
            rad = args[6]
            return poison(gm, rad), poison(gq, rad), poison(gs, rad), gcov, gvm, *rest
        return gm, gq, gs, gcov, gvm, *rest

    def sh_fwd(*args, **kwargs):
        rgb = orig_sh(*args, **kwargs)
        if kwargs["visible_only"]:
            calls.append("sh")
            return poison(rgb, args[4])
        return rgb

    def pack(*args, **kwargs):
        if kwargs.get("sh3") is not None:
            calls.append("pack_sh3")
        return orig_pack(*args, **kwargs)

    def raster_bwd(*args, **kwargs):
        if kwargs["mask_sh_grad"]:
            calls.append("mask")
        return orig_raster(*args, **kwargs)

    def run(
        scale_reg=0.0,
        opacity_reg=0.0,
        antialiased=False,
        absgrad=False,
        strategy="default",
    ):
        monkeypatch.setattr(trainer, "_SHARED_JIT_STEP_CACHE", OrderedDict())
        cfg = TrainConfig(
            strategy=strategy,
            use_bucketing=True,
            bucket_min_size=65_536,
            scale_reg=scale_reg,
            opacity_reg=opacity_reg,
            antialiased=antialiased,
            absgrad=absgrad,
        )
        scene = create_splats_from_points(pts, colors)
        sh0 = scene.splats["sh0"]
        sh0.set_value(sh0.get_value().at[1::2, :, 0].set(-3.0))  # clamp red for half the rows
        tr = Trainer(scene, cfg)
        losses = [
            tr.train_step(i, view, ks, target)["loss"]
            for i, view in enumerate((vm, vm.at[0, 0, 3].set(1.5)))
        ]
        assert set(fused) == {True}
        fused.clear()
        b = tr._bucket
        return losses, b["params"], b["exp_avgs"], b["exp_avg_sqs"], b["grad2d"], b["count"]

    with _backend_env("pallas"):
        monkeypatch.setattr(projection, "_proj_3dgs_fwd_pallas", fwd)
        monkeypatch.setattr(projection, "_proj_3dgs_bwd_pallas", bwd)
        monkeypatch.setattr(sh, "_sh_dense_fwd_coalesced_pallas", sh_fwd)
        monkeypatch.setattr(rasterize, "_pack_aos_3dgs_pallas", pack)
        monkeypatch.setattr(rasterize, "_backward_3dgs_pallas", raster_bwd)
        cases = [
            dict(),
            dict(scale_reg=0.01, opacity_reg=0.01),
            dict(strategy="mcmc", scale_reg=0.01, opacity_reg=0.01),
            dict(antialiased=True),
            dict(antialiased=True, scale_reg=0.01, opacity_reg=0.01),
            dict(absgrad=True),
            dict(absgrad=True, antialiased=True, scale_reg=0.01, opacity_reg=0.01),
        ]
        refs = []
        for kw in cases:
            refs.append(run(**kw))
            assert not calls  # dense depth sort
        monkeypatch.setattr(isect, "_COMPACT_VIS_IDS_MIN", 65_536)
        paths = ("pack_sh3", "sh") if _mgpu._is_blackwell() else ("sh",)
        for path in paths:
            with monkeypatch.context() as m:
                if path == "sh":
                    m.setattr(_mgpu, "_is_blackwell", lambda: False)
                out = run()
            assert set(calls) == {"fwd", "adam", path, "mask"}
            for actual, expected in zip(
                jax.tree.leaves(out), jax.tree.leaves(refs[0]), strict=True
            ):
                np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-6, equal_nan=False)
            calls.clear()
        expected_path = "pack_sh3" if _mgpu._is_blackwell() else "sh"
        for kw, ref in zip(cases[1:], refs[1:], strict=True):
            out = run(**kw)
            assert set(calls) == {"fwd", "adam", expected_path, "mask"}
            for actual, expected in zip(jax.tree.leaves(out), jax.tree.leaves(ref), strict=True):
                np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-6, equal_nan=False)
            calls.clear()


@pytest.mark.gpu
def test_trainer_compact_sh3_records():
    """Every live AoS field must match separate SH + packing, including gid and cull extents."""
    from splatax.pallas.rasterize import _pack_aos_3dgs_pallas

    n = 269
    xyz, _, _, op, coeffs, vm, _, _ = _make_scene(seed=123, n=n, c=1)
    vm = vm.at[0, 0, 3].set(0.25)
    xyz = xyz.at[-1].set(jnp.array([-0.25, 0.0, 0.0]))  # zero-length direction
    sh0 = coeffs[:, :1].at[::2, 0, 0].set(-4.0)
    shn = coeffs[:, 1:]
    xy = xyz[:, :2].reshape(-1)
    con = jnp.tile(jnp.array([0.5, 0.125, 0.75], jnp.float32), n)

    @jax.jit
    def run(degree, count):
        ids = jnp.arange(n - 1, -1, -1, dtype=jnp.int32)
        ids = jnp.where(jnp.arange(n) < count, ids, -1)
        rgb = ops.spherical_harmonics(
            3, xyz, vm, (sh0, shn), clamp_rgb=True, _defer_bwd=True, _active_sh_degree=degree
        )

        def pack(colors, sh3=None):
            return _pack_aos_3dgs_pallas(
                xy,
                con,
                colors.reshape(-1),
                op,
                m_count=n,
                cdim=3,
                aos_stride=12,
                vis_order_1d=ids,
                vis_count_1d=count.reshape(1),
                gid_slot=9,
                sh3=sh3,
            ).reshape(n, 12)

        return pack(rgb), pack(
            sh0, (xyz.reshape(-1), vm.reshape(-1), shn.reshape(-1), degree.reshape(1))
        )

    with _backend_env("pallas"):
        for degree in range(4):
            for count in (0, 1, 257, n):
                ref, got = run(jnp.int32(degree), jnp.int32(count))
                np.testing.assert_array_equal(
                    np.asarray(got[:count]).view(np.uint32), np.asarray(ref[:count]).view(np.uint32)
                )

    with _backend_env("jax"), pytest.raises(ValueError, match="Pallas backend"):
        ops.rasterize_to_pixels(
            xyz[None, :4, :2],
            con.reshape(1, n, 3)[:, :4],
            sh0[None, :4, 0],
            op[None, :4],
            16,
            16,
            16,
            jnp.zeros((1, 1, 1), jnp.int32),
            jnp.zeros((0,), jnp.int32),
            _pack_sh3=(
                xyz[:4].reshape(-1),
                vm.reshape(-1),
                shn[:4].reshape(-1),
                jnp.array([3], jnp.int32),
            ),
        )


@pytest.mark.gpu
def test_trainer_projection_adam(monkeypatch):
    """Compare both complete steps on identical raster cotangents, including visible padding."""
    from splatax.pallas import isect, projection, rasterize
    from splatax.training._step import build_compiled_train_step
    from splatax.training.trainer import _make_pure_render_splats_fn

    n, cap = 259, 269  # partial last CTA; even the padding projects into the image
    xyz, q, s, _, sh, vm, ks, _ = _make_scene(seed=119, n=cap, c=1)
    params = {
        "quats": q,
        "shN": sh[:, 1:],
        "opacities": jnp.zeros((cap,), jnp.float32),
        "scales": jnp.log(s),
        "sh0": sh[:, :1],
        "means": xyz.at[:n:7, 2].set(-1.0),
    }
    m = {k: jnp.full_like(x, 0.03).at[2].set(0.0) for k, x in params.items()}
    v = {k: jnp.full_like(x, 0.01).at[2].set(0.0) for k, x in params.items()}
    # A single zero-state component in an otherwise nonzero vector must stay untouched.
    for state in (m, v):
        state["quats"] = state["quats"].at[1, 0].set(0.0)
    rates = jnp.array([0.007, 0.001, 0.05, 0.003, 0.002, 0.0001], jnp.float32)
    target = jnp.full((1, 80, 96, 3), 0.4, jnp.float32)
    calls = []
    orig_bwd = projection._proj_3dgs_bwd_pallas

    def bwd(*args, **kw):
        calls.append(kw.get("adam") is not None)
        return orig_bwd(*args, **kw)

    def raster_grads(*args, **kw):
        # Avoid the order dependence of FP32 atomics; rows 1 and 2 have no cotangents.
        assert kw["mask_sh_grad"]
        g = jnp.linspace(-0.03, 0.03, cap * 3, dtype=jnp.float32).at[3:9].set(0.0)
        return g[: cap * 2].at[2:6].set(0.0), g, g, g[:cap], g[:1], g[:1]

    monkeypatch.setattr(isect, "_COMPACT_VIS_IDS_MIN", 1)
    monkeypatch.setattr(projection, "_proj_3dgs_bwd_pallas", bwd)
    monkeypatch.setattr(rasterize, "_backward_3dgs_pallas", raster_grads)
    render = _make_pure_render_splats_fn(
        mode="3dgs",
        packed=False,
        absgrad=False,
        tile_size=16,
        antialiased=False,
        deterministic=False,
        near_plane=None,
        far_plane=None,
        visible_only_projection=True,
    )

    def original(**kw):
        kw.pop("_projection_grad_carriers")
        return render(**kw)

    def run(fn):
        step = build_compiled_train_step(
            render_splats_fn=fn,
            is_2dgs=False,
            cap=cap,
            c=1,
            height=80,
            width=96,
            sh_degree=3,
            ssim_lambda=0.2,
            opacity_reg=0.0,
            scale_reg=0.0,
            update_default_stats=True,
            need_radii_stat=True,
            use_g2d_grad=False,
            is_bucketed=True,
            fused6_backend="pallas",
            opt_hparams=tuple((k, 0.83, 0.97, 1e-7) for k in params),
            max_isects=65536,
            fuse_projection_activations=True,
        )
        stats = [jnp.zeros(cap, jnp.float32) for _ in range(3)]
        inputs = jax.tree.map(lambda x: x.copy(), (params, m, v))
        return step(*inputs, rates, vm, ks, target, *stats, jnp.int32(n))

    with _backend_env("pallas"):
        expected, actual = run(original), run(render)
    assert calls == [False, True]
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_array_equal(np.asarray(x).view(np.uint32), np.asarray(y).view(np.uint32))
    for k in ("scales", "quats"):
        assert jnp.any(actual[1][k][1] != params[k][1])
        for old, new in zip((params, m, v), actual[1:4], strict=True):
            np.testing.assert_array_equal(new[k][2], old[k][2])
            np.testing.assert_array_equal(new[k][:n:7], old[k][:n:7])
            np.testing.assert_array_equal(new[k][n:], old[k][n:])


@pytest.mark.gpu
@pytest.mark.parametrize(
    "scale_reg,opacity_reg,antialiased,absgrad",
    [
        (0.01, 0.01, False, False),
        (0.01, 0.01, True, False),
        (0.0, 0.0, False, True),
        (0.01, 0.01, True, True),
    ],
    ids=["reg", "reg+aa", "absgrad", "reg+aa+absgrad"],
)
def test_trainer_projection_adam_extended(
    monkeypatch, scale_reg, opacity_reg, antialiased, absgrad
):
    """Verify fused projection Adam + compact_vis + mask_sh_grad across reg, AA, and absgrad."""
    from splatax.pallas import isect, projection, rasterize
    from splatax.training._step import build_compiled_train_step
    from splatax.training.trainer import _make_pure_render_splats_fn

    n, cap = 259, 269
    xyz, q, s, _, sh, vm, ks, _ = _make_scene(seed=127, n=cap, c=1)
    params = {
        "quats": q,
        "shN": sh[:, 1:],
        "opacities": jnp.linspace(-1.5, 1.5, cap, dtype=jnp.float32),
        "scales": jnp.log(s),
        "sh0": jnp.abs(sh[:, :1]) + 1.0,
        "means": xyz.at[:n:7, 2].set(-1.0),
    }
    m = {k: jnp.full_like(x, 0.02).at[2].set(0.0) for k, x in params.items()}
    v = {k: jnp.full_like(x, 0.01).at[2].set(0.0) for k, x in params.items()}
    rates = jnp.array([0.007, 0.001, 0.05, 0.003, 0.002, 0.0001], jnp.float32)
    target = jnp.full((1, 80, 96, 3), 0.4, jnp.float32)
    calls = []
    orig_bwd = projection._proj_3dgs_bwd_pallas

    def bwd(*args, **kw):
        calls.append(kw.get("adam") is not None)
        return orig_bwd(*args, **kw)

    def raster_grads(*args, **kw):
        g = jnp.linspace(-0.03, 0.03, cap * 3, dtype=jnp.float32).at[3:9].set(0.0)
        gm = g[: cap * 2].at[2:6].set(0.0)
        gop = g[:cap].at[1:3].set(0.0)
        # Keep invisible rows strictly zero on gop, matching dense rasterizer zeroing.
        gop = jnp.where(jnp.arange(cap) % 7 == 0, 0.0, gop)
        gop = jnp.where(jnp.arange(cap) >= n, 0.0, gop)
        gabs = jnp.abs(gm) * 1.5 if kw["compute_absgrad"] else g[:1]
        return gm, g, g, gop, g[:1], gabs

    monkeypatch.setattr(projection, "_proj_3dgs_bwd_pallas", bwd)
    monkeypatch.setattr(rasterize, "_backward_3dgs_pallas", raster_grads)

    def run(fast: bool):
        with monkeypatch.context() as mp:
            mp.setattr(isect, "_COMPACT_VIS_IDS_MIN", 1 if fast else 1_000_000)
            render = _make_pure_render_splats_fn(
                mode="3dgs",
                packed=False,
                absgrad=absgrad,
                tile_size=16,
                antialiased=antialiased,
                deterministic=False,
                near_plane=None,
                far_plane=None,
                visible_only_projection=fast,
            )
            step = build_compiled_train_step(
                render_splats_fn=render,
                is_2dgs=False,
                cap=cap,
                c=1,
                height=80,
                width=96,
                sh_degree=3,
                ssim_lambda=0.2,
                opacity_reg=opacity_reg,
                scale_reg=scale_reg,
                update_default_stats=True,
                need_radii_stat=True,
                use_g2d_grad=False,
                is_bucketed=True,
                fused6_backend="pallas",
                opt_hparams=tuple((k, 0.83, 0.97, 1e-7) for k in params),
                max_isects=65536,
                fuse_projection_activations=fast,
                antialiased=antialiased,
                absgrad=absgrad,
            )
            stats = [jnp.zeros(cap, jnp.float32) for _ in range(3)]
            inputs = jax.tree.map(lambda x: x.copy(), (params, m, v))
            return step(*inputs, rates, vm, ks, target, *stats, jnp.int32(n))

    with _backend_env("pallas"):
        expected, actual = run(False), run(True)
    assert calls == [False, True]
    for x, y in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        np.testing.assert_allclose(x, y, rtol=1e-4, atol=1e-6, equal_nan=False)
    # Padding rows [n, cap) must remain untouched even when scale_reg/opacity_reg > 0.
    for k in ("scales", "quats", "opacities"):
        for old, new in zip((params, m, v), actual[1:4], strict=True):
            np.testing.assert_array_equal(new[k][n:], old[k][n:])
    if scale_reg > 0.0:
        # Invisible active rows (:n:7) must still move for scales due to scale_reg.
        assert jnp.any(actual[1]["scales"][:n:7] != params["scales"][:n:7])
        # Invisible active rows must NOT move for quats.
        np.testing.assert_array_equal(actual[1]["quats"][:n:7], params["quats"][:n:7])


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


def _run_trainer_multistep(
    pts: jax.Array,
    cols: jax.Array,
    aniso_scales: jax.Array,
    rand_quats: jax.Array,
    viewmats: jax.Array,
    Ks: jax.Array,
    tgt: jax.Array,
    cfg: TrainConfig,
    steps: list[int],
    backend: str,
    init_shn_moments: tuple[jax.Array, jax.Array] | None = None,
    mcmc_noise_lr: float | None = None,
):
    scene: GaussianScene = create_splats_from_points(pts, cols, sh_degree=cfg.sh_degree)
    scene.splats["scales"].set_value(aniso_scales)
    scene.splats["quats"].set_value(rand_quats)
    trainer = Trainer(scene, cfg)
    if mcmc_noise_lr is not None:
        from splatax.strategy import MCMCStrategy

        if isinstance(trainer.strategy, MCMCStrategy):
            trainer.strategy.noise_lr = float(mcmc_noise_lr)
    if init_shn_moments is not None:
        opt_shn = trainer.optimizers["shN"]
        p_shn = opt_shn.param_groups[0]["params"][0]
        st_shn = opt_shn._ensure_state(p_shn, p_shn.get_value())
        st_shn["exp_avg"] = jnp.array(init_shn_moments[0], copy=True)
        st_shn["exp_avg_sq"] = jnp.array(init_shn_moments[1], copy=True)
    losses = []
    with _backend_env(backend):
        for s in steps:
            metrics = trainer.train_step(s, viewmats, Ks, tgt, sync_loss=True)
            losses.append(float(metrics["loss"]))
    splats = {k: np.asarray(v.get_value()) for k, v in scene.splats.items()}
    moments = {}
    for k, opt in trainer.optimizers.items():
        p = opt.param_groups[0]["params"][0]
        st = opt.state[opt._param_key(p)]
        moments[k] = (np.asarray(st["exp_avg"]), np.asarray(st["exp_avg_sq"]))
    strat = {
        sk: np.asarray(sv)
        for sk, sv in trainer.strategy_state.items()
        if sk in ("grad2d", "count", "radii") and sv is not None
    }
    return losses, splats, moments, strat


def _assert_trainer_state_close(ref, cand, rel_tol: float = 5e-5, loss_tol: float = 1e-5):
    losses_r, sp_r, mom_r, st_r = ref
    losses_c, sp_c, mom_c, st_c = cand
    for lr, lc in zip(losses_r, losses_c, strict=True):
        assert abs(lr - lc) < loss_tol
    for k in sp_r:
        assert _rel_l2(sp_c[k], sp_r[k]) < rel_tol, f"splat {k} mismatch"
        mr, vr = mom_r[k]
        mc, vc = mom_c[k]
        assert _rel_l2(mc, mr) < rel_tol, f"exp_avg {k} mismatch"
        assert _rel_l2(vc, vr) < rel_tol, f"exp_avg_sq {k} mismatch"
    assert set(st_r.keys()) == set(st_c.keys())
    for sk in st_r:
        assert _rel_l2(st_c[sk], st_r[sk]) < rel_tol, f"strategy_state {sk} mismatch"


@pytest.mark.gpu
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
        _assert_trainer_state_close(mj, mc)
        # Pallas uses in-kernel Philox4x32-10 + Box-Muller for MCMC noise (distinct PRNG stream
        # from JAX/CuTe Threefry): check exact state parity with noise_lr=0 and verify the noisy
        # Pallas path actually perturbs means while matching step-0 loss.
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
        _assert_trainer_state_close(mj0, mp0)
        mp2 = _run_trainer_multistep(
            pts, cols, aniso_scales, rand_quats, viewmats, Ks, tgt, cfg_mcmc, [0, 1], "pallas"
        )
        _assert_trainer_state_close(mp, mp2, rel_tol=1e-5)
        assert abs(mp[0][0] - mj[0][0]) < 1e-5
        assert _rel_l2(mp[1]["means"], mp0[1]["means"]) > 0.0


@pytest.mark.gpu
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

    def _run_tail(fn, sh_colors=None, acts=activations):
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

    # Explicit activations, even if unrelated to params, must still control the chain rule.
    zeros = tuple(jnp.zeros_like(x) for x in activations)
    _, moments, _ = _run_tail(adam.selective_adam_trainer_tail_pallas, acts=zeros)
    for k in (1, 3):
        np.testing.assert_allclose(moments[k][:32], 0.9 * ms[k][:32], rtol=1e-6)


@pytest.mark.gpu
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

    def _counted_flush():
        nonlocal flush_calls
        if trainer._bucket_dirty and not trainer._syncing_bucket:
            flush_calls += 1
        orig_flush()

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
@pytest.mark.parametrize("backend", ["cute", "pallas"])
def test_compute_cam_grad_false_parity(backend: str):
    """_compute_cam_grad=False preserves all param grads and zeroes viewmats grad."""
    w, h = 80, 64
    for c in (1, 2):
        means, quats, scales, _opa, sh_c, viewmats, Ks, _bg = _make_scene(seed=7 + c, n=96, c=c)
        masks = jnp.ones((c, 96), dtype=jnp.bool_)

        def _proj_loss(m, q, s, vm, *, ccg: bool):
            rad, m2d, dep, con, _ = ops.fully_fused_projection(
                m,
                None,
                q,
                s,
                vm,
                Ks,
                w,
                h,
                _compute_cam_grad=ccg,
            )
            msk = jnp.all(rad > 0, axis=-1)
            return jnp.sum(
                jnp.where(msk[..., None], m2d * 0.1 + con[..., :2] * 0.2, 0.0)
            ) + jnp.sum(jnp.where(msk, dep * 0.05, 0.0))

        def _proj2d_loss(m, q, s, vm, *, ccg: bool):
            rad, m2d, dep, rt, nor = ops.fully_fused_projection_2dgs(
                m,
                q,
                s,
                vm,
                Ks,
                w,
                h,
                _compute_cam_grad=ccg,
            )
            msk = jnp.all(rad > 0, axis=-1)
            return (
                jnp.sum(jnp.where(msk[..., None], m2d * 0.1, 0.0))
                + jnp.sum(jnp.where(msk, dep * 0.05, 0.0))
                + jnp.sum(jnp.where(msk[..., None, None], rt * 0.03, 0.0))
                + jnp.sum(jnp.where(msk[..., None], nor * 0.07, 0.0))
            )

        with _backend_env(backend):
            gm_t, gq_t, gs_t, gvm_t = jax.grad(
                lambda m, q, s, vm: _proj_loss(m, q, s, vm, ccg=True), argnums=(0, 1, 2, 3)
            )(means, quats, scales, viewmats)
            gm_f, gq_f, gs_f, gvm_f = jax.grad(
                lambda m, q, s, vm: _proj_loss(m, q, s, vm, ccg=False), argnums=(0, 1, 2, 3)
            )(means, quats, scales, viewmats)
            assert float(jnp.max(jnp.abs(gvm_t))) > 0.0
            assert float(jnp.max(jnp.abs(gvm_f))) == 0.0
            assert float(jnp.max(jnp.abs(gm_t - gm_f))) < 1e-5
            assert float(jnp.max(jnp.abs(gq_t - gq_f))) < 1e-5
            assert float(jnp.max(jnp.abs(gs_t - gs_f))) < 1e-5

            gm2_t, gq2_t, gs2_t, gvm2_t = jax.grad(
                lambda m, q, s, vm: _proj2d_loss(m, q, s, vm, ccg=True), argnums=(0, 1, 2, 3)
            )(means, quats, scales, viewmats)
            gm2_f, gq2_f, gs2_f, gvm2_f = jax.grad(
                lambda m, q, s, vm: _proj2d_loss(m, q, s, vm, ccg=False), argnums=(0, 1, 2, 3)
            )(means, quats, scales, viewmats)
            assert float(jnp.max(jnp.abs(gvm2_t))) > 0.0
            assert float(jnp.max(jnp.abs(gvm2_f))) == 0.0
            assert float(jnp.max(jnp.abs(gm2_t - gm2_f))) < 1e-5
            assert float(jnp.max(jnp.abs(gq2_t - gq2_f))) < 1e-5
            assert float(jnp.max(jnp.abs(gs2_t - gs2_f))) < 1e-5

            for deg in (0, 3):
                for split in (False, True):
                    c_arg = (sh_c[:, :1, :], sh_c[:, 1:, :]) if split else sh_c

                    def _sh_loss(m, vm, coef, *, _d=deg, ccg: bool):
                        out = ops.spherical_harmonics(
                            _d,
                            m,
                            vm,
                            coef,
                            masks=masks,
                            clamp_rgb=True,
                            _compute_cam_grad=ccg,
                        )
                        return jnp.sum(out * 0.25)

                    g_t = jax.grad(lambda m, vm, coef: _sh_loss(m, vm, coef, ccg=True), (0, 1, 2))(
                        means, viewmats, c_arg
                    )
                    g_f = jax.grad(lambda m, vm, coef: _sh_loss(m, vm, coef, ccg=False), (0, 1, 2))(
                        means, viewmats, c_arg
                    )
                    assert float(jnp.max(jnp.abs(g_f[1]))) == 0.0
                    assert float(jnp.max(jnp.abs(g_t[0] - g_f[0]))) < 1e-5
                    if split:
                        assert float(jnp.max(jnp.abs(g_t[2][0] - g_f[2][0]))) < 1e-5
                        assert float(jnp.max(jnp.abs(g_t[2][1] - g_f[2][1]))) < 1e-5
                    else:
                        assert float(jnp.max(jnp.abs(g_t[2] - g_f[2]))) < 1e-5


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cute", "pallas"])
def test_has_alpha_grad_false_parity(backend: str):
    """_has_alpha_grad=False matches _has_alpha_grad=True when loss only depends on rgb."""
    w, h, tile_size = 64, 48, 16
    tw, th = (w + tile_size - 1) // tile_size, (h + tile_size - 1) // tile_size
    means, quats, scales, opa, sh_c, viewmats, Ks, _bg = _make_scene(seed=21, n=96, c=2)
    with _backend_env(backend):
        rad, m2d, dep, con, _ = ops.fully_fused_projection(
            means, None, quats, scales, viewmats, Ks, w, h
        )
        col = ops.spherical_harmonics(3, means, viewmats, sh_c, masks=jnp.all(rad > 0, axis=-1))
        _, isect_ids, fids, pc = ops.isect_tiles(
            m2d, rad, dep, tile_size, tw, th, sort=True, _return_pair_count=True
        )
        offs = ops.isect_offset_encode(isect_ids, 2, tw, th, _pair_count=pc)
        bcast_op = jnp.broadcast_to(opa[None, :], (2, 96))
        rng = np.random.default_rng(22)
        wt = jnp.asarray(rng.uniform(0.1, 1.0, size=(2, h, w, 3)), dtype=jnp.float32)

        for bg in (None, jnp.array([[0.2, 0.4, 0.6], [0.1, 0.3, 0.5]], dtype=jnp.float32)):

            def _rast_loss(m, c, cl, op, *, hag: bool, _bg=bg):
                rgb, _alpha = ops.rasterize_to_pixels(
                    m,
                    c,
                    cl,
                    op,
                    w,
                    h,
                    tile_size,
                    offs,
                    fids,
                    backgrounds=_bg,
                    _pair_count=pc,
                    _has_alpha_grad=hag,
                )
                return jnp.sum(rgb * wt)

            gt = jax.grad(lambda m, c, cl, op: _rast_loss(m, c, cl, op, hag=True), (0, 1, 2, 3))(
                m2d, con, col, bcast_op
            )
            gf = jax.grad(lambda m, c, cl, op: _rast_loss(m, c, cl, op, hag=False), (0, 1, 2, 3))(
                m2d, con, col, bcast_op
            )
            for a, b in zip(gt, gf, strict=True):
                np.testing.assert_allclose(np.asarray(a), np.asarray(b), rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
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


@pytest.mark.gpu
def test_pallas_radix_sort_all_bit_widths():
    """Pallas radix sort matches CuTe bit-for-bit across 1/2/3-pass tile counts, empty, and ties."""
    from splatax.kernels.isect import isect_tiles_cute
    from splatax.pallas.isect import isect_tiles_pallas

    rng = np.random.default_rng(701)
    ts = 16

    # Empty intersection case (cnt == 0)
    m_empty = jnp.zeros((1, 16, 2), dtype=jnp.float32)
    r_empty = jnp.zeros((1, 16, 2), dtype=jnp.int32)
    d_empty = jnp.ones((1, 16), dtype=jnp.float32)
    c_e = jax.jit(lambda: isect_tiles_cute(m_empty, r_empty, d_empty, ts, 8, 8))()
    p_e = jax.jit(lambda: isect_tiles_pallas(m_empty, r_empty, d_empty, ts, 8, 8))()
    for a, b in zip(c_e, p_e, strict=True):
        assert np.array_equal(np.asarray(a), np.asarray(b))

    m_count = 128
    for tw, th in ((2, 1), (8, 8), (16, 16), (60, 60), (256, 256), (500, 400)):
        w_px, h_px = tw * ts, th * ts
        m2d_np = np.stack([rng.uniform(0, w_px, m_count), rng.uniform(0, h_px, m_count)], axis=-1)[
            None
        ].astype(np.float32)
        # Inject duplicate coordinates and duplicate depths to stress tie stability.
        m2d_np[0, :16] = m2d_np[0, 0]
        dep_np = rng.uniform(0.5, 20.0, size=(1, m_count)).astype(np.float32)
        dep_np[0, :32] = 2.5
        rad = jnp.full((1, m_count, 2), 18, dtype=jnp.int32)
        m2d = jnp.asarray(m2d_np)
        dep = jnp.asarray(dep_np)
        c_res = jax.jit(
            lambda m=m2d, r=rad, d=dep, x=tw, y=th: isect_tiles_cute(m, r, d, ts, x, y)
        )()
        p_res = jax.jit(
            lambda m=m2d, r=rad, d=dep, x=tw, y=th: isect_tiles_pallas(m, r, d, ts, x, y)
        )()
        for ca, pa in zip(c_res, p_res, strict=True):
            assert np.array_equal(np.asarray(ca), np.asarray(pa))


@pytest.mark.gpu
def test_pallas_fused_loss_shapes_and_uint8(monkeypatch):
    """Single-pass 2D SMEM Pallas L1+SSIM matches CuTe and pure JAX for float32/uint8 targets."""
    from splatax.kernels.fused_loss import fused_loss_and_grad as fused_loss_cute
    from splatax.losses import fused_l1_ssim_loss
    from splatax.pallas.fused_loss import fused_loss_and_grad_pallas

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


@pytest.mark.gpu
def test_pallas_3dgs_fused_bwd_variants():
    """Fused MLIR 3DGS backward matches CuTe across cdim=1..4, flags, and empty has_bg."""
    from splatax._ops import isect_offset_encode, isect_tiles
    from splatax.kernels.rasterize import rasterize_3dgs_cute
    from splatax.pallas.rasterize import rasterize_3dgs_pallas

    ts = 16
    configs = [
        (1, 37, 53, 250, 1, False, False, False, True, False),
        (1, 48, 64, 300, 2, True, True, False, True, False),
        (2, 64, 80, 400, 3, True, True, True, True, False),
        (1, 64, 80, 300, 3, False, False, False, False, False),
        (1, 50, 70, 300, 4, True, True, True, False, False),
        (2, 32, 48, 40, 3, True, True, False, True, True),
    ]
    for idx, (
        n_imgs,
        h_px,
        w_px,
        m_cnt,
        cdim,
        absgrad,
        has_bg,
        has_mask,
        has_ag,
        empty,
    ) in enumerate(configs):
        rng = np.random.default_rng(710 + idx)
        tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts
        m2d = jnp.asarray(rng.uniform(0, w_px, size=(n_imgs, m_cnt, 2)), dtype=jnp.float32)
        m2d = m2d.at[..., 1].set(rng.uniform(0, h_px, size=(n_imgs, m_cnt)))
        ca = rng.uniform(0.05, 0.4, size=(n_imgs, m_cnt))
        cb = rng.uniform(-0.08, 0.08, size=(n_imgs, m_cnt))
        cc = rng.uniform(0.05, 0.4, size=(n_imgs, m_cnt))
        con = jnp.asarray(np.stack([ca, cb, cc], axis=-1), dtype=jnp.float32)
        col = jnp.asarray(rng.uniform(0.0, 1.0, size=(n_imgs, m_cnt, cdim)), dtype=jnp.float32)
        opa = jnp.asarray(rng.uniform(0.1, 1.0, size=(n_imgs, m_cnt)), dtype=jnp.float32)
        bg = (
            jnp.asarray(rng.uniform(0.0, 1.0, size=(n_imgs, cdim)), dtype=jnp.float32)
            if has_bg
            else None
        )
        mask = None
        if has_mask:
            mk = rng.uniform(size=(n_imgs, th, tw)) > 0.25
            mk[0, 0, 0] = False
            mask = jnp.asarray(mk, dtype=jnp.bool_)
        if empty:
            offsets = jnp.zeros((n_imgs, th, tw), dtype=jnp.int32)
            fids = jnp.zeros((0,), dtype=jnp.int32)
        else:
            radii = jnp.full((n_imgs, m_cnt, 2), 6, dtype=jnp.int32)
            depths = jnp.asarray(rng.uniform(0.5, 10.0, size=(n_imgs, m_cnt)), dtype=jnp.float32)
            _, isect_ids, fids = isect_tiles(
                m2d, radii, depths, tile_size=ts, tile_width=tw, tile_height=th
            )
            offsets = isect_offset_encode(isect_ids, n_imgs, tw, th)

        v_rgb = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, cdim)), dtype=jnp.float32)
        v_alp = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, 1)), dtype=jnp.float32)
        carrier0 = jnp.zeros_like(m2d) if absgrad else None

        def _make_run(fn):
            def _call(m2, co, cl, op, bg_i, car_i):
                return fn(
                    m2,
                    co,
                    cl,
                    op,
                    w_px,
                    h_px,
                    ts,
                    offsets,
                    fids,
                    backgrounds=bg_i,
                    masks=mask,
                    absgrad=absgrad,
                    absgrad_carrier=car_i,
                    has_alpha_grad=has_ag,
                )

            fwd_out, vjp_fn = jax.vjp(_call, m2d, con, col, opa, bg, carrier0)
            return fwd_out, vjp_fn((v_rgb, v_alp))

        c_fwd, c_bwd = jax.jit(lambda: _make_run(rasterize_3dgs_cute))()
        p_fwd, p_bwd = jax.jit(lambda: _make_run(rasterize_3dgs_pallas))()
        for cf, pf in zip(c_fwd, p_fwd, strict=True):
            np.testing.assert_allclose(np.asarray(pf), np.asarray(cf), rtol=1e-4, atol=1e-4)
        for cg, pg in zip(c_bwd, p_bwd, strict=True):
            if cg is None and pg is None:
                continue
            np.testing.assert_allclose(np.asarray(pg), np.asarray(cg), rtol=2e-4, atol=2e-4)
        if empty and has_bg:
            ana_bg = np.asarray(v_rgb.sum(axis=(1, 2)))
            np.testing.assert_allclose(np.asarray(p_bwd[4]), ana_bg, rtol=1e-4, atol=1e-4)
            np.testing.assert_allclose(np.asarray(c_bwd[4]), ana_bg, rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("slots", [385, 8192], ids=["single", "split-k"])
def test_pallas_trainer_rgb_backward(slots):
    """Compare scalar and RGB accumulators on a partial tile with long, occluded rays."""
    from splatax.pallas.rasterize import rasterize_3dgs_pallas

    rng = np.random.default_rng(719)
    # Only the first 385 slots are live. A padded capacity of 8192 enables Split-K.
    n, w, h = 65_536, 15, 13
    m2d = jnp.asarray(rng.uniform(4, 10, size=(1, n, 2)), jnp.float32)
    con = jnp.broadcast_to(jnp.array([0.04, 0.0, 0.04], jnp.float32), (1, n, 3))
    # Pass quadrant culling but miss every pixel centre across chunk and split boundaries.
    misses = jnp.array([31, 32, 127, 128, 255, 256])
    m2d = m2d.at[:, misses].set(4.0)
    con = con.at[:, misses].set(jnp.array([50.0, 0.0, 50.0]))
    # Reverse traversal reuses the same partial sums. Follow a live chunk with
    # fully culled rows, then rows reaching only one of the four quadrants.
    m2d = m2d.at[:, 288:352].set(-32.0)
    misses = jnp.concatenate([misses, jnp.arange(288, 352)])
    quadrants = jnp.array([[4, 4], [11, 4], [4, 11], [11, 11]], jnp.float32)
    m2d = m2d.at[:, 64:96].set(jnp.tile(quadrants, (8, 1)))
    con = con.at[:, 64:96].set(jnp.array([1.0, 0.0, 1.0]))
    col = jnp.asarray(rng.random((1, n, 3)), jnp.float32)
    col = col.at[:, ::3, 0].set(0.0).at[:, 1::3, 1].set(-0.1).at[:, 2::3, 2].set(0.0)
    opa = jnp.asarray(rng.uniform(0.012, 0.025, size=(1, n)), jnp.float32)
    opa = opa.at[:, 160:168].set(0.98)
    grad = jnp.asarray(rng.normal(size=(1, h, w, 3)), jnp.float32)

    def loss(m, c, rgb, op, fast, mask):
        pixels, _ = rasterize_3dgs_pallas(
            m,
            c,
            rgb,
            op,
            w,
            h,
            16,
            jnp.zeros((1, 1, 1), jnp.int32),
            jnp.arange(slots, dtype=jnp.int32),
            pair_count=jnp.array([385], jnp.int32),
            radii=jnp.ones((1, n, 2), jnp.int32),
            has_alpha_grad=False,
            skip_invisible_zero=fast,
            mask_sh_grad=mask,
        )
        return jnp.sum(pixels * grad)

    run = jax.jit(jax.value_and_grad(loss, argnums=(0, 1, 2, 3)), static_argnums=(4, 5))
    ref, ref_grads = run(m2d, con, col, opa, False, False)
    out, grads = run(m2d, con, col, opa, True, False)
    assert np.any(np.asarray(ref_grads[2][0, 384]))  # some rays reach the final segment
    assert np.all(np.any(np.asarray(ref_grads[2][0, 64:96]) != 0, axis=-1))
    np.testing.assert_array_equal(out, ref)
    for actual, expected in zip(grads, ref_grads, strict=True):
        np.testing.assert_array_equal(np.asarray(actual[0, misses]), 0.0)
        np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=1e-5, equal_nan=False)

    masked, masked_grads = run(m2d, con, col, opa, True, True)
    np.testing.assert_array_equal(masked, out)
    assert np.any(np.asarray(grads[2])[np.asarray(col <= 0)] != 0)
    for i, (actual, expected) in enumerate(zip(masked_grads, grads, strict=True)):
        if i == 2:
            expected = jnp.where(col > 0, expected, 0.0)
        np.testing.assert_array_equal(actual, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("max_ckpts", [1, 512], ids=["overflow", "spare-slots"])
def test_trainer_split_k_short_tail_and_overflow(monkeypatch, max_ckpts):
    """Reserve slots for long tiles; an overflowing tail still produces all gradients."""
    from splatax.pallas import rasterize as rast

    # 65,536 live pairs (twice that allocated) give a tail budget of 32. Tile 0
    # has 32 entries after its first boundary, tile 1 has 33 after its second.
    n, tw, th = 65_536, 32, 16
    first, active = 128 + 32, (128 + 32) + (256 + 33)
    offsets = np.empty(tw * th, np.int32)
    offsets[:2] = [0, first]
    offsets[2:] = np.linspace(active, n, offsets.size - 2, endpoint=False, dtype=np.int32)
    # Give every tile distinct contributors so skipped or repeated tails are detectable.
    tiles = np.repeat(np.arange(offsets.size), np.diff(np.append(offsets, n)))
    xy = jnp.asarray(np.stack((tiles % tw, tiles // tw), axis=-1) * 16 + 8, jnp.float32)[None]
    con = jnp.broadcast_to(jnp.array([0.015, 0.0, 0.015], jnp.float32), (1, n, 3))
    rgb = jnp.asarray(np.random.default_rng(17).random((1, n, 3)), jnp.float32)
    opa = jnp.full((1, n), 0.006, jnp.float32)

    def loss(m, c, col, op):
        pixels, _ = rast.rasterize_3dgs_pallas(
            m,
            c,
            col,
            op,
            tw * 16,
            th * 16,
            16,
            jnp.asarray(offsets.reshape(1, th, tw)),
            jnp.tile(jnp.arange(n, dtype=jnp.int32), 2),
            pair_count=jnp.array([n], jnp.int32),
            radii=jnp.ones((1, n, 2), jnp.int32),
            has_alpha_grad=False,
            skip_invisible_zero=True,
        )
        return pixels.sum()

    run = jax.value_and_grad(loss, argnums=(0, 1, 2, 3))
    monkeypatch.setattr(rast, "_BWD_MAX_CKPTS_CAP", 0)
    ref, ref_grads = run(xy, con, rgb, opa)
    forward = rast._forward_3dgs_pallas
    saved = []

    def capture(*args, **kwargs):
        out = forward(*args, **kwargs)
        saved.append((out[4], out[7]))
        return out

    monkeypatch.setattr(rast, "_BWD_MAX_CKPTS_CAP", max_ckpts)
    monkeypatch.setattr(rast, "_forward_3dgs_pallas", capture)
    actual, grads = run(xy, con, rgb, opa)
    requests, tail_start = saved[0]
    np.testing.assert_array_equal(requests, [2])
    np.testing.assert_array_equal(tail_start[:2], [0, 128 * min(2, max_ckpts)])
    np.testing.assert_array_equal(actual, ref)
    assert np.all(np.asarray(grads[2]) > 0)
    for g, expected in zip(grads, ref_grads, strict=True):
        np.testing.assert_allclose(g, expected, rtol=2e-4, atol=1e-5, equal_nan=False)


@pytest.mark.gpu
def test_cute_3dgs_aos_forward_determinism():
    """CuTe AoS double-buffered forward rasterizer is deterministic and matches Pallas."""
    from splatax._ops import isect_offset_encode, isect_tiles
    from splatax.kernels.rasterize import rasterize_3dgs_cute
    from splatax.pallas.rasterize import rasterize_3dgs_pallas

    rng = np.random.default_rng(720)
    m_cnt, h_px, w_px, ts = 450, 64, 64, 16
    tw, th = w_px // ts, h_px // ts
    m2d = jnp.asarray(rng.uniform(16.0, 48.0, size=(1, m_cnt, 2)), dtype=jnp.float32)
    rad = jnp.full((1, m_cnt, 2), 32, dtype=jnp.int32)
    dep = jnp.asarray(rng.uniform(1.0, 10.0, size=(1, m_cnt)), dtype=jnp.float32)
    con = jnp.asarray(np.broadcast_to(np.array([0.02, 0.0, 0.02], dtype=np.float32), (1, m_cnt, 3)))
    col = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, m_cnt, 3)), dtype=jnp.float32)
    opa = jnp.asarray(rng.uniform(0.05, 0.25, size=(1, m_cnt)), dtype=jnp.float32)

    _, isect_ids, fids, pc = isect_tiles(
        m2d, rad, dep, tile_size=ts, tile_width=tw, tile_height=th, _return_pair_count=True
    )
    offs = isect_offset_encode(isect_ids, 1, tw, th, _pair_count=pc)
    assert int(np.asarray(pc).item()) >= 2 * m_cnt

    j_cute_pc = jax.jit(
        lambda: rasterize_3dgs_cute(m2d, con, col, opa, w_px, h_px, ts, offs, fids, pair_count=pc)
    )
    runs = [tuple(np.asarray(x) for x in j_cute_pc()) for _ in range(5)]
    for i in range(1, 5):
        assert np.array_equal(runs[0][0], runs[i][0])
        assert np.array_equal(runs[0][1], runs[i][1])

    pc_i = int(np.asarray(pc).item())
    rc2, ac2 = jax.jit(
        lambda: rasterize_3dgs_cute(m2d, con, col, opa, w_px, h_px, ts, offs, fids[:pc_i])
    )()
    assert np.array_equal(runs[0][0], np.asarray(rc2))
    assert np.array_equal(runs[0][1], np.asarray(ac2))

    rp, ap = jax.jit(
        lambda: rasterize_3dgs_pallas(m2d, con, col, opa, w_px, h_px, ts, offs, fids, pair_count=pc)
    )()
    np.testing.assert_allclose(runs[0][0], np.asarray(rp), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(runs[0][1], np.asarray(ap), rtol=1e-4, atol=1e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["cute", "pallas"])
@pytest.mark.parametrize("seed", [730, 731])
def test_3dgs_aos_forward_culling_is_exact(seed: int, backend: str):
    """The AoS forward, which skips Gaussians per warp, is bit-identical to the SoA forward.

    The Pallas AoS forward culls with extents precomputed by the AoS pack kernel, while its SoA
    forward computes them in every warp.
    """
    if backend == "cute":
        from splatax.kernels.rasterize import _should_use_aos, rasterize_3dgs_cute

        rasterize = rasterize_3dgs_cute

        def uses_aos(m_rows: int, n_pairs: int) -> bool:
            return _should_use_aos(3, m_rows, n_pairs, False)

    else:
        from splatax.pallas.rasterize import _should_use_aos_3dgs, rasterize_3dgs_pallas

        rasterize = rasterize_3dgs_pallas

        def uses_aos(m_rows: int, n_pairs: int) -> bool:
            return _should_use_aos_3dgs(16, 3, m_rows, n_pairs, False)

    rng = np.random.default_rng(seed)
    m_cnt, w_px, h_px, ts = 3000, 96, 64, 16
    tw, th = w_px // ts, h_px // ts
    # Sizes from a twentieth of a pixel to the whole image, needles, opacities around the alpha
    # threshold, means on pixel centres and pixel borders, and a few broken conics.
    means = rng.uniform(-8.0, [w_px + 8.0, h_px + 8.0], size=(m_cnt, 2))
    snap = rng.random(m_cnt) < 0.3
    means[snap] = np.round(means[snap] * 2.0) / 2.0
    major = np.exp(rng.uniform(np.log(0.05), np.log(60.0), size=m_cnt))
    minor = np.maximum(major / np.exp(rng.uniform(0.0, np.log(1e3), size=m_cnt)), 1e-3)
    ang = rng.uniform(0.0, np.pi, size=m_cnt)
    c, s = np.cos(ang), np.sin(ang)
    cxx = c * c * major**2 + s * s * minor**2
    cxy = c * s * (major**2 - minor**2)
    cyy = s * s * major**2 + c * c * minor**2
    det = cxx * cyy - cxy * cxy
    conics = np.stack([cyy / det, -cxy / det, cxx / det], axis=-1)
    conics[:8] = [
        [np.nan, 0.0, 1.0],
        [np.inf, 0.0, 1.0],
        [-1.0, 0.0, -1.0],
        [0.0, 0.0, 0.0],
        [1.0, 2.0, 1.0],
        [1e30, 0.0, 1e30],
        [1.0, 0.0, -1.0],
        [1e-12, 0.0, 1.0],
    ]
    opac = np.where(
        rng.random(m_cnt) < 0.5,
        rng.uniform(0.8, 3.0, size=m_cnt) / 255.0,
        rng.uniform(0.004, 0.3, size=m_cnt),
    )
    colors = rng.uniform(0.0, 1.0, size=(m_cnt, 3))

    # Every tile lists, in index order, all Gaussians within four standard deviations of it.
    reach = 4.0 * major + 2.0
    reach[:8] = np.inf
    lists = [
        np.flatnonzero(
            (means[:, 0] + reach > tx * ts)
            & (means[:, 0] - reach < (tx + 1) * ts)
            & (means[:, 1] + reach > ty * ts)
            & (means[:, 1] - reach < (ty + 1) * ts)
        )
        for ty in range(th)
        for tx in range(tw)
    ]
    sizes = np.asarray([len(ids) for ids in lists])
    offs = jnp.asarray((np.cumsum(sizes) - sizes).reshape(1, th, tw), dtype=jnp.int32)
    fids = jnp.asarray(np.concatenate(lists), dtype=jnp.int32)
    n_isects = int(fids.shape[0])

    def render(m_rows: int) -> tuple[np.ndarray, np.ndarray]:
        """Rasterize with the Gaussian arrays padded to ``m_rows`` rows that no tile lists."""

        def pad(arr: np.ndarray) -> jax.Array:
            out = np.zeros((1, m_rows, *arr.shape[1:]), dtype=np.float32)
            out[0, :m_cnt] = arr
            return jnp.asarray(out)

        rgb, alpha = jax.jit(
            lambda: rasterize(
                pad(means), pad(conics), pad(colors), pad(opac), w_px, h_px, ts, offs, fids
            )
        )()
        return np.asarray(rgb), np.asarray(alpha)

    # The forward pass takes the AoS kernel when the pairs are at least twice the Gaussians.
    assert uses_aos(m_cnt, n_isects)
    assert not uses_aos(n_isects, n_isects)
    rgb_aos, alpha_aos = render(m_cnt)
    rgb_soa, alpha_soa = render(n_isects)
    assert float(alpha_aos.min()) > 0.5
    assert np.array_equal(rgb_aos, rgb_soa)
    assert np.array_equal(alpha_aos, alpha_soa)


@pytest.mark.gpu
def test_pallas_2dgs_fused_bwd_variants():
    """Fused MLIR 2DGS fwd+bwd matches CuTe across cdim=1..4, distloss, absgrad, and empty bg."""
    from splatax._ops import isect_offset_encode, isect_tiles
    from splatax.kernels.rasterize_2dgs import rasterize_2dgs_cute
    from splatax.pallas.rasterize_2dgs import rasterize_2dgs_pallas

    ts = 16
    configs = [
        (1, 37, 53, 250, 1, False, False, False, False, False),
        (2, 48, 64, 300, 3, True, True, True, True, False),
        (1, 50, 70, 300, 4, True, True, False, True, False),
        (2, 32, 48, 40, 3, True, True, False, True, True),
    ]
    for idx, (
        n_imgs,
        h_px,
        w_px,
        m_cnt,
        cdim,
        distloss,
        absgrad,
        has_mask,
        has_bg,
        empty,
    ) in enumerate(configs):
        rng = np.random.default_rng(900 + idx)
        tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts
        m2_np = np.stack(
            [rng.uniform(0, w_px, (n_imgs, m_cnt)), rng.uniform(0, h_px, (n_imgs, m_cnt))], axis=-1
        ).astype(np.float32)
        m2d = jnp.asarray(m2_np)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=(n_imgs, m_cnt))
        su = rng.uniform(1.0, 4.0, size=(n_imgs, m_cnt))
        sv = rng.uniform(1.0, 4.0, size=(n_imgs, m_cnt))
        ca, sa = np.cos(ang), np.sin(ang)
        rt_np = np.zeros((n_imgs, m_cnt, 3, 3), dtype=np.float32)
        rt_np[..., 0, 0] = ca / su
        rt_np[..., 0, 1] = -sa / sv
        rt_np[..., 0, 2] = m2_np[..., 0]
        rt_np[..., 1, 0] = sa / su
        rt_np[..., 1, 1] = ca / sv
        rt_np[..., 1, 2] = m2_np[..., 1]
        rt_np[..., 2, 0] = rng.uniform(-0.002, 0.002, size=(n_imgs, m_cnt))
        rt_np[..., 2, 1] = rng.uniform(-0.002, 0.002, size=(n_imgs, m_cnt))
        rt_np[..., 2, 2] = 1.0
        rt = jnp.asarray(rt_np)

        col = jnp.asarray(rng.uniform(0.1, 1.0, size=(n_imgs, m_cnt, cdim)), dtype=jnp.float32)
        opa = jnp.asarray(rng.uniform(0.1, 0.9, size=(n_imgs, m_cnt)), dtype=jnp.float32)
        nor = jnp.asarray(rng.normal(size=(n_imgs, m_cnt, 3)), dtype=jnp.float32)
        den = jnp.zeros((n_imgs, m_cnt, 2), dtype=jnp.float32)
        bg = (
            jnp.asarray(rng.uniform(0.0, 1.0, size=(n_imgs, cdim)), dtype=jnp.float32)
            if has_bg
            else None
        )
        mask = None
        if has_mask:
            mk = rng.uniform(size=(n_imgs, th, tw)) > 0.25
            mk[0, 0, 0] = False
            mask = jnp.asarray(mk, dtype=jnp.bool_)
        if empty:
            offs = jnp.zeros((n_imgs, th, tw), dtype=jnp.int32)
            fids = jnp.zeros((0,), dtype=jnp.int32)
            pc = jnp.array([0], dtype=jnp.int32)
        else:
            rad = jnp.full((n_imgs, m_cnt, 2), 6, dtype=jnp.int32)
            dep = jnp.asarray(rng.uniform(0.5, 10.0, size=(n_imgs, m_cnt)), dtype=jnp.float32)
            _, isect_ids, fids, pc_arr = isect_tiles(
                m2d, rad, dep, ts, tw, th, _return_pair_count=True
            )
            offs = isect_offset_encode(isect_ids, n_imgs, tw, th, _pair_count=pc_arr)
            pc = pc_arr if idx % 2 == 1 else None
            if pc is None:
                fids = fids[: int(pc_arr[0])]

        v_rgb = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, cdim)), dtype=jnp.float32)
        v_alp = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, 1)), dtype=jnp.float32)
        v_nor = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, 3)), dtype=jnp.float32)
        v_dst = jnp.asarray(rng.normal(size=(n_imgs, h_px, w_px, 1)), dtype=jnp.float32)
        v_med = jnp.zeros((n_imgs, h_px, w_px, 1), dtype=jnp.float32)

        def _fwd_only(fn):
            return fn(
                m2d,
                rt,
                col,
                opa,
                nor,
                den,
                w_px,
                h_px,
                ts,
                offs,
                fids,
                backgrounds=bg,
                masks=mask,
                absgrad=absgrad,
                distloss=distloss,
                pair_count=pc,
            )

        cf0 = jax.jit(lambda: _fwd_only(rasterize_2dgs_cute))()
        j_p0 = jax.jit(lambda: _fwd_only(rasterize_2dgs_pallas))
        pf0, pf0_2 = j_p0(), j_p0()
        for cf_v, pf_v, pf2_v in zip(cf0, pf0, pf0_2, strict=True):
            np.testing.assert_array_equal(np.asarray(pf_v), np.asarray(pf2_v))
            np.testing.assert_allclose(np.asarray(pf_v), np.asarray(cf_v), rtol=1e-4, atol=1e-4)

        def _vjp_run(fn):
            def _c(m2, r, cl, op, nr, dn, bg_i):
                return fn(
                    m2,
                    r,
                    cl,
                    op,
                    nr,
                    dn,
                    w_px,
                    h_px,
                    ts,
                    offs,
                    fids,
                    backgrounds=bg_i,
                    masks=mask,
                    absgrad=absgrad,
                    distloss=distloss,
                    pair_count=pc,
                )

            f_out, vfn = jax.vjp(_c, m2d, rt, col, opa, nor, den, bg)
            return f_out, vfn((v_rgb, v_alp, v_nor, v_dst, v_med))

        cf, cg = jax.jit(lambda: _vjp_run(rasterize_2dgs_cute))()
        pf, pg = jax.jit(lambda: _vjp_run(rasterize_2dgs_pallas))()
        for cf_v, pf_v in zip(cf, pf, strict=True):
            np.testing.assert_allclose(np.asarray(pf_v), np.asarray(cf_v), rtol=1e-4, atol=1e-4)
        if empty and has_bg:
            for p_non_bg in pg[:6]:
                np.testing.assert_array_equal(np.asarray(p_non_bg), 0.0)
            ana_bg = np.asarray(v_rgb.sum(axis=(1, 2)))
            np.testing.assert_allclose(np.asarray(pg[6]), ana_bg, rtol=1e-4, atol=1e-4)
        else:
            for c_g, p_g in zip(cg, pg, strict=True):
                if c_g is None and p_g is None:
                    continue
                np.testing.assert_allclose(np.asarray(p_g), np.asarray(c_g), rtol=5e-4, atol=2e-4)


@pytest.mark.gpu
@pytest.mark.parametrize("seed", [750, 751])
def test_pallas_2dgs_warp_culling_is_exact(seed: int, monkeypatch: pytest.MonkeyPatch):
    """Per-warp culling in the fused 2DGS kernels never drops a contributing surfel.

    With culling on and off, the forward outputs are bit-identical on the AoS and the SoA path,
    and the gradients agree up to the summation order of the float atomics.
    """
    import splatax.pallas.rasterize_2dgs as r2d

    rng = np.random.default_rng(seed)
    m_cnt, w_px, h_px, ts, cdim = 1200, 96, 64, 16, 4
    tw, th = w_px // ts, h_px // ts
    k_mat = np.array([[70.0, 0.0, w_px / 2.0], [0.0, 70.0, h_px / 2.0], [0.0, 0.0, 1.0]])

    def unit(v: np.ndarray) -> np.ndarray:
        return v / np.linalg.norm(v, axis=-1, keepdims=True)

    # Surfels from 0.15 to 6 units away, sizes over three orders of magnitude, a third of them
    # within two degrees of edge-on, and opacities around the alpha threshold.
    depth = np.exp(rng.uniform(np.log(0.15), np.log(6.0), m_cnt))
    mean = np.stack(
        [rng.uniform(-0.8, 0.8, m_cnt) * depth, rng.uniform(-0.6, 0.6, m_cnt) * depth, depth],
        axis=-1,
    )
    view = unit(mean)
    normal = unit(rng.normal(size=(m_cnt, 3)))
    edge_on = rng.random(m_cnt) < 1.0 / 3.0
    tilt = np.deg2rad(rng.uniform(0.0, 2.0, m_cnt))[:, None]
    in_plane = unit(np.cross(view, rng.normal(size=(m_cnt, 3))))
    normal[edge_on] = (np.cos(tilt) * in_plane + np.sin(tilt) * view)[edge_on]
    t_u = unit(np.cross(normal, rng.normal(size=(m_cnt, 3))))
    t_v = np.cross(normal, t_u)
    s_uv = np.exp(rng.uniform(np.log(1e-3), np.log(0.6), size=(m_cnt, 2)))
    rt = k_mat @ np.stack([s_uv[:, :1] * t_u, s_uv[:, 1:] * t_v, mean], axis=-1)
    # A few broken ray transforms.
    rt[0] = np.nan
    rt[1] = np.inf
    rt[2] = 0.0
    rt[3] = np.outer([1.0, 2.0, 3.0], [1.0, -1.0, 40.0])
    rt[4] *= 1e30
    rt[5, :, 2] *= -1.0
    # Projected centres as in fully_fused_projection_2dgs.
    sign = np.array([1.0, 1.0, -1.0])
    with np.errstate(all="ignore"):
        dist = np.sum(sign * rt[:, 2] * rt[:, 2], axis=-1)
        f = sign / np.where(np.abs(dist) > 1e-12, dist, 1.0)[:, None]
        m2d = np.stack(
            [np.sum(f * rt[:, 0] * rt[:, 2], -1), np.sum(f * rt[:, 1] * rt[:, 2], -1)], -1
        )
    opac = np.where(
        rng.random(m_cnt) < 0.5,
        rng.uniform(0.8, 3.0, m_cnt) / 255.0,
        rng.uniform(0.02, 0.95, m_cnt),
    )
    colors = rng.uniform(0.0, 1.0, size=(m_cnt, cdim))

    # Every tile lists every surfel, so the per-warp culling is the only filter.
    n_isects = th * tw * m_cnt
    offs = jnp.asarray((np.arange(th * tw) * m_cnt).reshape(1, th, tw), dtype=jnp.int32)
    fids = jnp.asarray(np.tile(np.arange(m_cnt), th * tw), dtype=jnp.int32)
    cts = tuple(
        jnp.asarray(rng.normal(size=(1, h_px, w_px, c)), dtype=jnp.float32) for c in (cdim, 1, 3, 1)
    ) + (jnp.zeros((1, h_px, w_px, 1), dtype=jnp.float32),)

    def inputs(m_rows: int) -> tuple[jax.Array, ...]:
        """Surfel arrays padded with ``m_rows - m_cnt`` rows that no tile lists."""

        def pad(arr: np.ndarray) -> jax.Array:
            out = np.zeros((1, m_rows, *arr.shape[1:]), dtype=np.float32)
            out[0, :m_cnt] = arr
            return jnp.asarray(out)

        return pad(m2d), pad(rt), pad(colors), pad(opac), pad(normal), pad(np.zeros((m_cnt, 2)))

    def render(*args: jax.Array) -> tuple[jax.Array, ...]:
        return r2d.rasterize_2dgs_pallas(*args, w_px, h_px, ts, offs, fids, distloss=True)

    def run(cull: bool) -> tuple[str, list[np.ndarray], list[np.ndarray]]:
        monkeypatch.setattr(r2d, "_CULL_2DGS", cull)
        hlo = jax.jit(lambda: render(*inputs(m_cnt))).lower().as_text()
        # The forward pass takes the AoS kernel when the pairs are at least twice the surfels.
        assert r2d._should_use_aos_2dgs(ts, cdim, m_cnt, n_isects, False)
        assert not r2d._should_use_aos_2dgs(ts, cdim, n_isects, n_isects, False)
        fwd = [
            np.asarray(v)
            for m_rows in (m_cnt, n_isects)
            for v in jax.jit(lambda m=m_rows: render(*inputs(m)))()
        ]
        grads = jax.jit(lambda: jax.vjp(render, *inputs(m_cnt))[1](cts))()
        return hlo, fwd, [np.asarray(g) for g in grads[:5]]

    hlo_on, fwd_on, grads_on = run(True)
    hlo_off, fwd_off, grads_off = run(False)
    assert hlo_on != hlo_off  # the switch really rebuilt the kernels
    assert float(fwd_off[1].max()) > 0.5
    for got, ref in zip(fwd_on, fwd_off, strict=True):
        assert np.array_equal(got, ref, equal_nan=True)
    for got, ref in zip(grads_on, grads_off, strict=True):
        scale = float(np.nanmax(np.abs(ref))) if np.isfinite(ref).any() else 1.0
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5 * max(scale, 1.0))


@pytest.mark.gpu
@pytest.mark.parametrize("pinhole", [True, False])
@pytest.mark.parametrize("ts", [8, 16])
def test_pallas_eval3d_warp_culling_is_exact(
    ts: int, pinhole: bool, monkeypatch: pytest.MonkeyPatch
):
    """Per-warp culling in the fused Eval3D kernels never drops a contributing Gaussian.

    With culling on and off, the forward outputs are bit-identical on the AoS and the SoA path,
    and the gradients agree up to the summation order of the float atomics.
    """
    import splatax.pallas.rasterize_eval3d as r3d

    rng = np.random.default_rng(760 + ts + int(pinhole))
    n_pts, w_px, h_px, cdim, focal = 900, 64, 48, 3, 50.0
    tw, th = w_px // ts, h_px // ts
    # Gaussians from 0.2 to 6 units away, sizes over three orders of magnitude, a quarter of them
    # needles, opacities around the alpha threshold, and a few broken ones.
    depth = np.exp(rng.uniform(np.log(0.2), np.log(6.0), n_pts))
    means = np.stack(
        [rng.uniform(-0.7, 0.7, n_pts) * depth, rng.uniform(-0.5, 0.5, n_pts) * depth, depth], -1
    )
    quats = rng.normal(size=(n_pts, 4))
    scales = np.exp(rng.uniform(np.log(1e-3), np.log(0.5), size=(n_pts, 3)))
    scales[rng.random(n_pts) < 0.25, 1:] *= 1e-3
    opac = np.where(
        rng.random(n_pts) < 0.5,
        rng.uniform(0.8, 3.0, n_pts) / 255.0,
        rng.uniform(0.02, 0.95, n_pts),
    )
    means[0] = np.nan
    means[1, 2] = -1.0
    scales[2] = 0.0
    scales[3] = np.inf
    quats[4] = 0.0
    colors = rng.uniform(0.0, 1.0, size=(n_pts, cdim))

    if pinhole:
        cam = np.zeros(16)
        cam[3:12] = np.eye(3).reshape(-1)
        cam[12:14] = 1.0 / focal
        cam[14:16] = (w_px / 2.0, h_px / 2.0)
        pin_cam = jnp.asarray(cam.reshape(1, 1, 16), dtype=jnp.float32)
        rays: tuple[jax.Array | None, ...] = (None, None, None)
    else:
        # Per-pixel ray origins, as with a rolling shutter, and a few invalid rays.
        pin_cam = None
        yy, xx = np.mgrid[0:h_px, 0:w_px]
        rd = np.stack(
            [(xx + 0.5 - w_px / 2.0) / focal, (yy + 0.5 - h_px / 2.0) / focal, np.ones(xx.shape)],
            axis=-1,
        )
        rd /= np.linalg.norm(rd, axis=-1, keepdims=True)
        rays = (
            jnp.asarray(rng.uniform(-0.02, 0.02, size=(1, h_px, w_px, 3)), dtype=jnp.float32),
            jnp.asarray(rd[None], dtype=jnp.float32),
            jnp.asarray(rng.random((1, h_px, w_px)) > 0.1),
        )

    # Every tile lists every Gaussian, so the per-warp culling is the only filter.
    n_isects = th * tw * n_pts
    offs = jnp.asarray((np.arange(th * tw) * n_pts).reshape(1, 1, th, tw), dtype=jnp.int32)
    fids = jnp.asarray(np.tile(np.arange(n_pts), th * tw), dtype=jnp.int32)
    cts = tuple(
        jnp.asarray(rng.normal(size=(1, 1, h_px, w_px, c)), dtype=jnp.float32) for c in (cdim, 1, 3)
    )

    def inputs(m_rows: int) -> tuple[jax.Array, ...]:
        """Gaussian arrays padded with ``m_rows - n_pts`` rows that no tile lists."""

        def pad(arr: np.ndarray, n_lead: int) -> jax.Array:
            out = np.zeros((*(1,) * n_lead, m_rows, *arr.shape[1:]), dtype=np.float32)
            out[(0,) * n_lead + (slice(0, n_pts),)] = arr
            return jnp.asarray(out)

        return pad(means, 1), pad(quats, 1), pad(scales, 1), pad(colors, 2), pad(opac, 2)

    def render(*args: jax.Array) -> tuple[jax.Array, ...]:
        out = r3d.rasterize_eval3d_pallas(
            *args,
            *rays,
            w_px,
            h_px,
            ts,
            offs,
            fids,
            return_normals=True,
            return_last_ids=False,
            pinhole_cam=pin_cam,
        )
        return tuple(x for x in out if x is not None)

    def run(cull: bool) -> tuple[str, list[np.ndarray], list[np.ndarray]]:
        monkeypatch.setattr(r3d, "_CULL_EVAL3D", cull)
        hlo = jax.jit(lambda: render(*inputs(n_pts))).lower().as_text()
        # The forward pass takes the AoS kernel when the pairs are at least twice the Gaussians.
        assert r3d._should_use_aos_eval3d(ts, cdim, n_pts, n_pts, n_isects, False)
        assert not r3d._should_use_aos_eval3d(ts, cdim, n_isects, n_isects, n_isects, False)
        fwd = [
            np.asarray(v)
            for m_rows in (n_pts, n_isects)
            for v in jax.jit(lambda m=m_rows: render(*inputs(m)))()
        ]
        grads = jax.jit(lambda: jax.vjp(render, *inputs(n_pts))[1](cts))()
        return hlo, fwd, [np.asarray(g) for g in grads]

    hlo_on, fwd_on, grads_on = run(True)
    hlo_off, fwd_off, grads_off = run(False)
    assert hlo_on != hlo_off  # the switch really rebuilt the kernels
    assert float(fwd_off[1].max()) > 0.5
    for got, ref in zip(fwd_on, fwd_off, strict=True):
        assert np.array_equal(got, ref, equal_nan=True)
    for got, ref in zip(grads_on, grads_off, strict=True):
        scale = float(np.nanmax(np.abs(ref))) if np.isfinite(ref).any() else 1.0
        np.testing.assert_allclose(got, ref, rtol=1e-4, atol=1e-5 * max(scale, 1.0))


@pytest.mark.gpu
def test_pallas_eval3d_fused_bwd_variants():
    """Fused MLIR Eval3D fwd+bwd matches CuTe across pinhole/dense rays, hit_dist, normals, bg."""
    from splatax._ops import isect_offset_encode, isect_tiles
    from splatax.kernels.rasterize_eval3d import rasterize_eval3d_cute
    from splatax.pallas.rasterize_eval3d import rasterize_eval3d_pallas

    ts = 16
    configs = [
        (2, 2, 37, 53, 250, 4, True, True, True, True, True, False),
        (1, 2, 48, 64, 200, 3, False, False, False, False, True, False),
        (1, 1, 50, 70, 200, 1, True, False, True, True, False, False),
        (1, 2, 32, 48, 40, 3, True, True, True, False, True, True),
    ]
    for idx, (
        b_sz,
        c_sz,
        h_px,
        w_px,
        n_pts,
        cdim,
        pinhole,
        hit_dist,
        ret_nor,
        has_mask,
        has_bg,
        empty,
    ) in enumerate(configs):
        rng = np.random.default_rng(950 + idx)
        n_imgs = b_sz * c_sz
        tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts
        means = jnp.asarray(rng.uniform(-0.8, 0.8, size=(b_sz, n_pts, 3)), dtype=jnp.float32)
        means = means.at[..., 2].set(
            jnp.asarray(rng.uniform(2.0, 5.0, size=(b_sz, n_pts)), dtype=jnp.float32)
        )
        quats = jnp.asarray(rng.standard_normal((b_sz, n_pts, 4)), dtype=jnp.float32)
        scales = jnp.asarray(rng.uniform(0.03, 0.25, size=(b_sz, n_pts, 3)), dtype=jnp.float32)
        cols = jnp.asarray(rng.uniform(0.1, 1.0, size=(b_sz, c_sz, n_pts, cdim)), dtype=jnp.float32)
        opas = jnp.asarray(rng.uniform(0.1, 0.9, size=(b_sz, c_sz, n_pts)), dtype=jnp.float32)
        bg = (
            jnp.asarray(rng.uniform(0.0, 1.0, size=(b_sz, c_sz, cdim)), dtype=jnp.float32)
            if has_bg
            else None
        )

        if pinhole:
            pcam = np.zeros((b_sz, c_sz, 16), dtype=np.float32)
            pcam[..., 0:3] = rng.uniform(-0.05, 0.05, size=(b_sz, c_sz, 3))
            pcam[..., 3:12] = np.eye(3, dtype=np.float32).reshape(1, 1, 9)
            pcam[..., 12] = 1.0 / 60.0
            pcam[..., 13] = 1.0 / 60.0
            pcam[..., 14] = w_px * 0.5
            pcam[..., 15] = h_px * 0.5
            pin_cam = jnp.asarray(pcam, dtype=jnp.float32)
            ro = rd = rv = None
        else:
            pin_cam = None
            ro = jnp.asarray(
                rng.uniform(-0.1, 0.1, size=(n_imgs, h_px, w_px, 3)), dtype=jnp.float32
            )
            rd_np = np.zeros((n_imgs, h_px, w_px, 3), dtype=np.float32)
            yy, xx = np.mgrid[0:h_px, 0:w_px]
            rd_np[..., 0] = (xx + 0.5 - w_px * 0.5) / 60.0
            rd_np[..., 1] = (yy + 0.5 - h_px * 0.5) / 60.0
            rd_np[..., 2] = 1.0
            rd_np /= np.linalg.norm(rd_np, axis=-1, keepdims=True)
            rd = jnp.asarray(rd_np, dtype=jnp.float32)
            rv = jnp.asarray(rng.uniform(size=(n_imgs, h_px, w_px)) > 0.15, dtype=jnp.bool_)

        mask = None
        if has_mask:
            mk = rng.uniform(size=(b_sz, c_sz, th, tw)) > 0.25
            mk[0, 0, 0, 0] = False
            mask = jnp.asarray(mk, dtype=jnp.bool_)

        if empty:
            offs = jnp.zeros((b_sz, c_sz, th, tw), dtype=jnp.int32)
            fids = jnp.zeros((0,), dtype=jnp.int32)
            pc = jnp.array([0], dtype=jnp.int32)
        else:
            m2d = jnp.stack(
                [
                    means[..., 0] / means[..., 2] * 60.0 + w_px * 0.5,
                    means[..., 1] / means[..., 2] * 60.0 + h_px * 0.5,
                ],
                axis=-1,
            )
            m2d_bc = jnp.broadcast_to(m2d[:, None, :, :], (b_sz, c_sz, n_pts, 2))
            rad = jnp.full((b_sz, c_sz, n_pts, 2), 6, dtype=jnp.int32)
            dep = jnp.broadcast_to(means[:, None, :, 2], (b_sz, c_sz, n_pts))
            _, isect_ids, fids, pc_arr = isect_tiles(
                m2d_bc, rad, dep, ts, tw, th, _return_pair_count=True
            )
            offs = isect_offset_encode(isect_ids, n_imgs, tw, th, _pair_count=pc_arr).reshape(
                b_sz, c_sz, th, tw
            )
            pc = pc_arr if idx % 2 == 0 else None
            if pc is None:
                fids = fids[: int(pc_arr[0])]

        v_rgb = jnp.asarray(rng.normal(size=(b_sz, c_sz, h_px, w_px, cdim)), dtype=jnp.float32)
        v_alp = jnp.asarray(rng.normal(size=(b_sz, c_sz, h_px, w_px, 1)), dtype=jnp.float32)
        v_nor = (
            jnp.asarray(rng.normal(size=(b_sz, c_sz, h_px, w_px, 3)), dtype=jnp.float32)
            if ret_nor
            else jnp.zeros((1,), dtype=jnp.float32)
        )

        def _fwd_only(fn):
            return fn(
                means,
                quats,
                scales,
                cols,
                opas,
                ro,
                rd,
                rv,
                w_px,
                h_px,
                ts,
                offs,
                fids,
                backgrounds=bg,
                masks=mask,
                use_hit_distance=hit_dist,
                return_normals=ret_nor,
                return_sample_counts=True,
                return_last_ids=True,
                pinhole_cam=pin_cam,
                pair_count=pc,
            )

        cf0 = jax.jit(lambda: _fwd_only(rasterize_eval3d_cute))()
        j_p0 = jax.jit(lambda: _fwd_only(rasterize_eval3d_pallas))
        pf0, pf0_2 = j_p0(), j_p0()
        for cf_v, pf_v, pf2_v in zip(cf0, pf0, pf0_2, strict=True):
            if cf_v is None and pf_v is None:
                continue
            np.testing.assert_array_equal(np.asarray(pf_v), np.asarray(pf2_v))
            np.testing.assert_allclose(np.asarray(pf_v), np.asarray(cf_v), rtol=1e-4, atol=1e-4)

        def _vjp_run(fn):
            def _c(m, q, s, cl, op, bg_i):
                rgb, alp, _lid, _cnt, nor = fn(
                    m,
                    q,
                    s,
                    cl,
                    op,
                    ro,
                    rd,
                    rv,
                    w_px,
                    h_px,
                    ts,
                    offs,
                    fids,
                    backgrounds=bg_i,
                    masks=mask,
                    use_hit_distance=hit_dist,
                    return_normals=ret_nor,
                    return_sample_counts=True,
                    return_last_ids=True,
                    pinhole_cam=pin_cam,
                    pair_count=pc,
                )
                return rgb, alp, (nor if ret_nor else jnp.zeros((1,), dtype=jnp.float32))

            f_out, vfn = jax.vjp(_c, means, quats, scales, cols, opas, bg)
            return f_out, vfn((v_rgb, v_alp, v_nor))

        cf, cg = jax.jit(lambda: _vjp_run(rasterize_eval3d_cute))()
        pf, pg = jax.jit(lambda: _vjp_run(rasterize_eval3d_pallas))()
        for cf_v, pf_v in zip(cf, pf, strict=True):
            np.testing.assert_allclose(np.asarray(pf_v), np.asarray(cf_v), rtol=1e-4, atol=1e-4)
        if empty and has_bg:
            for p_non_bg in pg[:5]:
                np.testing.assert_array_equal(np.asarray(p_non_bg), 0.0)
            ana_bg = np.asarray(v_rgb.sum(axis=(2, 3)))
            np.testing.assert_allclose(np.asarray(pg[5]), ana_bg, rtol=1e-4, atol=1e-4)
        else:
            for c_g, p_g in zip(cg, pg, strict=True):
                if c_g is None and p_g is None:
                    continue
                np.testing.assert_allclose(np.asarray(p_g), np.asarray(c_g), rtol=5e-4, atol=2e-4)


@pytest.mark.gpu
def test_3dgs_aos_cp_async_fwd_bwd_parity_and_determinism():
    """Verify CuTe and Pallas 3DGS AoS/cp.async and SoA paths match pure JAX across features."""
    from splatax.kernels.rasterize import rasterize_3dgs_cute
    from splatax.pallas.rasterize import rasterize_3dgs_pallas

    rng = np.random.default_rng(2026)

    def _build_scene(cdim: int, *, m_count: int, n_isects: int, h_px: int, w_px: int):
        ts = 16
        th, tw = (h_px + ts - 1) // ts, (w_px + ts - 1) // ts
        n_tiles = th * tw
        m2d = jnp.asarray(rng.uniform(0.0, float(w_px), size=(m_count, 2)), dtype=jnp.float32)
        m2d = m2d.at[:, 1].set(
            jnp.asarray(rng.uniform(0.0, float(h_px), size=(m_count,)), dtype=jnp.float32)
        )
        con = jnp.asarray(rng.uniform(0.04, 0.25, size=(m_count, 3)), dtype=jnp.float32)
        con = con.at[:, 1].set(
            jnp.asarray(rng.uniform(-0.03, 0.03, size=(m_count,)), dtype=jnp.float32)
        )
        col = jnp.asarray(rng.uniform(0.05, 0.95, size=(m_count, cdim)), dtype=jnp.float32)
        opa = jnp.asarray(rng.uniform(0.15, 0.9, size=(m_count,)), dtype=jnp.float32)
        if n_isects > 0:
            fids = jnp.asarray(rng.integers(0, m_count, size=(n_isects,)), dtype=jnp.int32)
            base_c = n_isects // n_tiles
            counts = np.full((n_tiles,), base_c, dtype=np.int32)
            counts[-1] += n_isects - int(counts.sum())
            offs = jnp.asarray(
                np.concatenate([np.zeros((1,), dtype=np.int32), np.cumsum(counts)[:-1]]).reshape(
                    1, th, tw
                ),
                dtype=jnp.int32,
            )
        else:
            fids = jnp.zeros((0,), dtype=jnp.int32)
            offs = jnp.zeros((1, th, tw), dtype=jnp.int32)
        bg = jnp.asarray(rng.uniform(0.1, 0.8, size=(1, cdim)), dtype=jnp.float32)
        msk = jnp.asarray((rng.random((1, th, tw)) > 0.2), dtype=jnp.bool_)
        return m2d, con, col, opa, offs, fids, bg, msk, ts

    # 1. Sparse forward (use_aos=False, n_isects < 2 * M) across cdim=1..4 on non-multiple dims
    for cdim in (1, 2, 3, 4):
        h_px, w_px, m_count, n_isects = 37, 53, 64, 48
        m2d, con, col, opa, offs, fids, bg, _msk, ts = _build_scene(
            cdim, m_count=m_count, n_isects=n_isects, h_px=h_px, w_px=w_px
        )
        jr, ja = jax.jit(
            lambda m, c, cl, o, b: ops._rasterize_to_pixels(
                m, c, cl, o, w_px, h_px, ts, offs, fids, backgrounds=b
            )
        )(m2d, con, col, opa, bg)
        for fn in (rasterize_3dgs_cute, rasterize_3dgs_pallas):
            fr, fa = jax.jit(
                lambda m, c, cl, o, b: fn(m, c, cl, o, w_px, h_px, ts, offs, fids, backgrounds=b)
            )(m2d, con, col, opa, bg)
            np.testing.assert_allclose(np.asarray(fr), np.asarray(jr), rtol=2e-4, atol=2e-4)
            np.testing.assert_allclose(np.asarray(fa), np.asarray(ja), rtol=2e-4, atol=2e-4)

    # 2. Dense AoS/cp.async fwd + VJP parity across cdim=1..4, bg, mask, absgrad, alpha_grad=False, pair_count, empty+bg
    variants = [
        # (cdim, h_px, w_px, m_count, n_isects, has_bg, has_mask, absgrad, has_alpha_grad, trim_pc)
        (1, 37, 53, 64, 480, False, False, False, True, 0),
        (2, 37, 53, 64, 480, True, False, True, True, 0),
        (3, 37, 53, 64, 480, True, True, True, True, 7),
        (4, 37, 53, 64, 480, True, True, False, False, 5),
        (3, 32, 32, 16, 0, True, False, True, True, 0),
    ]
    for (
        cdim,
        h_px,
        w_px,
        m_count,
        n_isects,
        has_bg,
        has_mask,
        use_abs,
        alpha_grad,
        trim_pc,
    ) in variants:
        m2d, con, col, opa, offs, fids, bg, msk, ts = _build_scene(
            cdim, m_count=m_count, n_isects=n_isects, h_px=h_px, w_px=w_px
        )
        car = jnp.zeros_like(m2d)
        bg_in = bg if has_bg else jnp.zeros((1, cdim), dtype=jnp.float32)
        msk_in = msk if has_mask else None
        pc_val = max(n_isects - trim_pc, 0)
        pc_in = jnp.array(pc_val, dtype=jnp.int32) if (trim_pc > 0 and n_isects > 0) else None
        fids_ref = fids[:pc_val] if trim_pc > 0 else fids

        v_rgb = jnp.asarray(rng.standard_normal((1, h_px, w_px, cdim)), dtype=jnp.float32)
        v_alp = jnp.asarray(rng.standard_normal((1, h_px, w_px, 1)), dtype=jnp.float32)

        def _ref_run(m, c, cl, o, b, cr):
            r, a = ops._rasterize_to_pixels(
                m,
                c,
                cl,
                o,
                w_px,
                h_px,
                ts,
                offs,
                fids_ref,
                backgrounds=b if has_bg else None,
                masks=msk_in,
                absgrad=use_abs,
                absgrad_carrier=cr if use_abs else None,
            )
            return r, a

        def _kern_run(fn, m, c, cl, o, b, cr):
            return fn(
                m,
                c,
                cl,
                o,
                w_px,
                h_px,
                ts,
                offs,
                fids,
                backgrounds=b if has_bg else None,
                masks=msk_in,
                absgrad=use_abs,
                absgrad_carrier=cr if use_abs else None,
                pair_count=pc_in,
                has_alpha_grad=alpha_grad,
            )

        v_alp_ref = v_alp if alpha_grad else jnp.zeros_like(v_alp)
        jr, jvjp = jax.jit(lambda: jax.vjp(_ref_run, m2d, con, col, opa, bg_in, car))()
        jg = jax.jit(lambda: jvjp((v_rgb, v_alp_ref)))()

        for fn in (rasterize_3dgs_cute, rasterize_3dgs_pallas):
            fr, fvjp = jax.jit(
                lambda: jax.vjp(lambda *x: _kern_run(fn, *x), m2d, con, col, opa, bg_in, car)
            )()
            fg = jax.jit(lambda: fvjp((v_rgb, v_alp)))()
            np.testing.assert_allclose(np.asarray(fr[0]), np.asarray(jr[0]), rtol=2e-4, atol=2e-4)
            np.testing.assert_allclose(np.asarray(fr[1]), np.asarray(jr[1]), rtol=2e-4, atol=2e-4)
            if n_isects == 0 and has_bg:
                for g_non_bg in (*fg[:4], fg[5]):
                    np.testing.assert_array_equal(np.asarray(g_non_bg), 0.0)
                np.testing.assert_allclose(
                    np.asarray(fg[4]), np.asarray(v_rgb.sum(axis=(1, 2))), rtol=2e-4, atol=2e-4
                )
            else:
                for idx_g, (cg_i, jg_i) in enumerate(zip(fg, jg, strict=True)):
                    if not has_bg and idx_g == 4:
                        continue
                    if not use_abs and idx_g == 5:
                        continue
                    np.testing.assert_allclose(
                        np.asarray(cg_i), np.asarray(jg_i), rtol=5e-4, atol=2e-4
                    )

    # 3. 5-run determinism on dense cdim=3 AoS fwd+bwd
    h_px, w_px = 37, 53
    m2d, con, col, opa, offs, fids, bg, msk, ts = _build_scene(
        3, m_count=64, n_isects=480, h_px=h_px, w_px=w_px
    )
    car = jnp.zeros_like(m2d)
    v_rgb = jnp.asarray(rng.standard_normal((1, h_px, w_px, 3)), dtype=jnp.float32)
    v_alp = jnp.asarray(rng.standard_normal((1, h_px, w_px, 1)), dtype=jnp.float32)
    for fn in (rasterize_3dgs_cute, rasterize_3dgs_pallas):

        def _det_step(m, c, cl, o, b, cr):
            out, vfn = jax.vjp(
                lambda *x: fn(
                    *x[:4],
                    w_px,
                    h_px,
                    ts,
                    offs,
                    fids,
                    backgrounds=x[4],
                    masks=msk,
                    absgrad=True,
                    absgrad_carrier=x[5],
                ),
                m,
                c,
                cl,
                o,
                b,
                cr,
            )
            return out, vfn((v_rgb, v_alp))

        j_det = jax.jit(_det_step)
        out0, grad0 = j_det(m2d, con, col, opa, bg, car)
        for _ in range(4):
            out_i, grad_i = j_det(m2d, con, col, opa, bg, car)
            for a0, ai in zip(out0, out_i, strict=True):
                np.testing.assert_array_equal(np.asarray(a0), np.asarray(ai))
            for g0, gi in zip(grad0, grad_i, strict=True):
                np.testing.assert_allclose(np.asarray(g0), np.asarray(gi), rtol=1e-5, atol=1e-5)


@pytest.mark.gpu
def test_isect_inline_footprint_parity(monkeypatch):
    """3x3 inline tile-footprint encoding, SMEM coalesced emit, and iota radix sort must be bit-exact."""
    from splatax.pallas import isect

    rng = np.random.default_rng(2026)
    n = 4_321  # non-multiple of 256 / 2048 so partial tail CTAs are exercised
    w_px, h_px, ts = 192, 160, 16
    tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts

    # Mix invisible (cnt=0), tiny 1x1, elongated horizontal/vertical 1x2..3x3 (both is_y=True/False),
    # medium (10..31 tiles, Phase A fallback), and huge (>=32 tiles, Phase B warp-coop fallback).
    m2d = rng.uniform(0.0, 1.0, (1, n, 2)).astype(np.float32)
    m2d[..., 0] *= w_px
    m2d[..., 1] *= h_px
    depths = rng.uniform(0.5, 25.0, (1, n)).astype(np.float32)
    opa = rng.uniform(0.1, 0.99, (1, n)).astype(np.float32)
    rad = np.full((1, n, 2), 64, dtype=np.int32)
    rad[0, ::7] = 0  # invisible Gaussians

    # Build rotated/anisotropic conics across size regimes
    sx = np.full(n, 3.0, dtype=np.float32)
    sy = np.full(n, 3.0, dtype=np.float32)
    sx[1::4], sy[1::4] = 12.0, 4.0  # horizontal elongated (is_y=True)
    sx[2::4], sy[2::4] = 4.0, 12.0  # vertical elongated (is_y=False)
    sx[3::19], sy[3::19] = 28.0, 14.0  # medium (> 3x3)
    sx[::97], sy[::97] = 55.0, 45.0  # huge (>= 32 tiles)
    ang = rng.uniform(0.0, np.pi, n).astype(np.float32)
    ca, sa = np.cos(ang), np.sin(ang)
    ix, iy = 1.0 / (sx * sx), 1.0 / (sy * sy)
    c0 = ca * ca * ix + sa * sa * iy
    c1 = ca * sa * (ix - iy)
    c2 = sa * sa * ix + ca * ca * iy
    con = np.stack([c0, c1, c2], axis=-1)[None].astype(np.float32)

    m2d_j, rad_j, dep_j = jnp.asarray(m2d), jnp.asarray(rad), jnp.asarray(depths)
    con_j, opa_j = jnp.asarray(con), jnp.asarray(opa)

    # Lower compaction thresholds so inline_meta + compact_vis + onesweep all activate on n=4321
    monkeypatch.setattr(isect, "_COMPACT_VIS_IDS_MIN", 1024)
    monkeypatch.setattr(isect, "_COMPACT_DEPTH_MIN", 1024)
    max_isects = 65_536

    for compact_vis, det_perm in ((True, False), (False, False), (False, True)):
        kw = dict(
            conics=con_j,
            opacities=opa_j,
            max_isects=max_isects,
            skip_tail=True,
            return_pair_count=True,
            return_compact_vis=compact_vis,
            return_det_perm=det_perm,
        )
        # Default uses inline_meta=True; coalesced_emit=True disables inline_meta as reference.
        out_inl = jax.jit(lambda: isect.isect_tiles_pallas(m2d_j, rad_j, dep_j, ts, tw, th, **kw))()
        out_ref = jax.jit(
            lambda: isect.isect_tiles_pallas(
                m2d_j, rad_j, dep_j, ts, tw, th, coalesced_emit=True, **kw
            )
        )()
        cnt_i, keys_i, fids_i, pc_i = out_inl[:4]
        cnt_r, keys_r, fids_r, pc_r = out_ref[:4]
        np.testing.assert_array_equal(np.asarray(cnt_i), np.asarray(cnt_r))
        np.testing.assert_array_equal(np.asarray(pc_i), np.asarray(pc_r))
        pc = int(pc_i[0])
        assert pc > 0
        # Verify coverage of small (<=9), medium (10..31), and huge (>=32) Gaussians
        cnt_np = np.asarray(cnt_i).reshape(-1)
        assert (cnt_np == 0).any() and ((cnt_np >= 1) & (cnt_np <= 9)).any()
        assert ((cnt_np >= 10) & (cnt_np < 32)).any() and (cnt_np >= 32).any()
        np.testing.assert_array_equal(np.asarray(keys_i[:pc]), np.asarray(keys_r[:pc]))
        np.testing.assert_array_equal(np.asarray(fids_i[:pc]), np.asarray(fids_r[:pc]))
        if compact_vis:
            vids_i, vcnt_i = out_inl[4]
            vids_r, vcnt_r = out_ref[4]
            np.testing.assert_array_equal(np.asarray(vcnt_i), np.asarray(vcnt_r))
            vc = int(vcnt_i[0])
            np.testing.assert_array_equal(np.asarray(vids_i[:vc]), np.asarray(vids_r[:vc]))


@pytest.mark.gpu
def test_rasterize_3dgs_absgrad_scalar_back_parity():
    """scalar_back + 11-field butterfly + in-place flush zeroing must match non-scalar_back absgrad."""
    from splatax.pallas.isect import isect_offset_encode_pallas, isect_tiles_pallas
    from splatax.pallas.rasterize import rasterize_3dgs_pallas

    rng = np.random.default_rng(777)
    n = 384  # > _BWD_SPLIT_STRIDE=128 per dense tile so split-k + multi-chunk in-place zeroing run
    w_px, h_px, ts = 64, 48, 16
    tw, th = w_px // ts, h_px // ts

    m2d = jnp.asarray(rng.uniform([4.0, 4.0], [w_px - 4.0, h_px - 4.0], (1, n, 2)), jnp.float32)
    depths = jnp.asarray(rng.uniform(1.0, 10.0, (1, n)), jnp.float32)
    con = jnp.asarray(
        np.stack(
            [
                rng.uniform(0.01, 0.08, (1, n)),
                rng.uniform(-0.005, 0.005, (1, n)),
                rng.uniform(0.01, 0.08, (1, n)),
            ],
            axis=-1,
        ),
        jnp.float32,
    )
    opa = jnp.asarray(rng.uniform(0.02, 0.25, (1, n)), jnp.float32)
    col = jnp.asarray(rng.uniform(0.0, 1.0, (1, n, 3)), jnp.float32)
    # Clamp some channels to exact 0.0 to verify mask_sh_grad gating on balanced warps
    col = col.at[0, ::3, 0].set(0.0).at[0, 1::3, 1].set(0.0).at[0, 2::3, 2].set(0.0)
    rad = jnp.full((1, n, 2), 32, dtype=jnp.int32)
    rad = rad.at[0, -17:].set(0)  # invisible tail

    _, isect_ids, fids, pc = isect_tiles_pallas(
        m2d,
        rad,
        depths,
        ts,
        tw,
        th,
        conics=con,
        opacities=opa,
        max_isects=32_768,
        skip_tail=True,
        return_pair_count=True,
    )
    offs = isect_offset_encode_pallas(isect_ids, 1, tw, th, pair_count=pc)
    vis_ids = jnp.arange(n, dtype=jnp.int32)
    vis_cnt = jnp.array([n], dtype=jnp.int32)
    v_rgb = jnp.asarray(rng.standard_normal((1, h_px, w_px, 3)), jnp.float32)
    car = jnp.zeros_like(m2d)

    def _run(use_scalar_back: bool):
        def _fwd(m, c, cl, o, cr):
            rgb, _ = rasterize_3dgs_pallas(
                m,
                c,
                cl,
                o,
                w_px,
                h_px,
                ts,
                offs,
                fids,
                absgrad=True,
                absgrad_carrier=cr,
                pair_count=pc,
                has_alpha_grad=False,
                compact_vis=(vis_ids, vis_cnt) if use_scalar_back else None,
                radii=rad if use_scalar_back else None,
                skip_invisible_zero=use_scalar_back,
                mask_sh_grad=use_scalar_back,
            )
            return rgb

        rgb, vjp_fn = jax.vjp(_fwd, m2d, con, col, opa, car)
        return rgb, vjp_fn(v_rgb)

    rgb_sb, grads_sb = jax.jit(lambda: _run(True))()
    rgb_ref, grads_ref = jax.jit(lambda: _run(False))()
    np.testing.assert_allclose(np.asarray(rgb_sb), np.asarray(rgb_ref), rtol=1e-5, atol=1e-5)
    # Compare means2d, conics, opacities, and absgrad (colors masked where col == 0 in scalar_back)
    for idx_g in (0, 1, 3, 4):
        np.testing.assert_allclose(
            np.asarray(grads_sb[idx_g]), np.asarray(grads_ref[idx_g]), rtol=5e-4, atol=2e-4
        )
    expected_gcol = jnp.where(col > 0.0, grads_ref[2], 0.0)
    np.testing.assert_allclose(
        np.asarray(grads_sb[2]), np.asarray(expected_gcol), rtol=5e-4, atol=2e-4
    )


@pytest.mark.gpu
def test_rasterize_3dgs_halfwarp_4x4_and_topbot_8x4_parity():
    """4x4 half-warp lockstep fwd (+ Split-K) and Top/Bot 8x4 bwd match pure-JAX reference."""
    from splatax._impl.rasterize import _rasterize_to_pixels
    from splatax.pallas.isect import isect_offset_encode_pallas, isect_tiles_pallas
    from splatax.pallas.rasterize import rasterize_3dgs_pallas

    ts = 16
    # Non-multiple-of-16 dims (53x41) exercise partial OOB 4x4 half-warps, empty tiles,
    # and dense (>128/tile) Split-K checkpoints in both AoS (cdim=3,4) and non-RGB modes.
    configs = [
        (53, 41, 3, False, False, False, False),
        (53, 41, 3, True, True, True, True),
        (53, 41, 4, True, False, True, False),
    ]
    for cfg_i, (w_px, h_px, cdim, has_bg, has_mask, has_alpha_grad, absgrad) in enumerate(configs):
        rng = np.random.default_rng(1200 + cfg_i)
        tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts
        n = 320
        # Place all Gaussians in x >= 20 so tile column 0 is completely empty (empty-tile barrier test)
        # while tiles in x >= 20 exceed _BWD_SPLIT_STRIDE=128 (Split-K half_warp_4x4 test).
        m2d = jnp.asarray(
            rng.uniform([20.0, 2.0], [w_px - 1.0, h_px - 1.0], (1, n, 2)), jnp.float32
        )
        depths = jnp.asarray(rng.uniform(1.0, 10.0, (1, n)), jnp.float32)
        con = jnp.asarray(
            np.stack(
                [
                    rng.uniform(0.015, 0.08, (1, n)),
                    rng.uniform(-0.005, 0.005, (1, n)),
                    rng.uniform(0.015, 0.08, (1, n)),
                ],
                axis=-1,
            ),
            jnp.float32,
        )
        opa = jnp.asarray(rng.uniform(0.02, 0.25, (1, n)), jnp.float32)
        col = jnp.asarray(rng.uniform(0.05, 1.0, (1, n, cdim)), jnp.float32)
        rad = jnp.full((1, n, 2), 28, dtype=jnp.int32)
        bg = jnp.asarray(rng.uniform(0.0, 1.0, (1, cdim)), jnp.float32) if has_bg else None
        msk = (
            jnp.asarray(rng.uniform(0.0, 1.0, (1, th, tw)) > 0.25, jnp.bool_) if has_mask else None
        )

        _, isect_ids, fids, pc = isect_tiles_pallas(
            m2d,
            rad,
            depths,
            ts,
            tw,
            th,
            conics=con,
            opacities=opa,
            max_isects=32_768,
            skip_tail=True,
            return_pair_count=True,
        )
        offs = isect_offset_encode_pallas(isect_ids, 1, tw, th, pair_count=pc)
        v_rgb = jnp.asarray(rng.standard_normal((1, h_px, w_px, cdim)), jnp.float32)
        v_alp = (
            jnp.asarray(rng.standard_normal((1, h_px, w_px, 1)), jnp.float32)
            if has_alpha_grad
            else jnp.zeros((1, h_px, w_px, 1), jnp.float32)
        )
        car = jnp.zeros_like(m2d)

        def _pallas_vjp(m, c, cl, o, b, cr):
            def _f(m_, c_, cl_, o_, b_, cr_):
                return rasterize_3dgs_pallas(
                    m_,
                    c_,
                    cl_,
                    o_,
                    w_px,
                    h_px,
                    ts,
                    offs,
                    fids,
                    backgrounds=b_ if has_bg else None,
                    masks=msk,
                    absgrad=absgrad,
                    absgrad_carrier=cr_ if absgrad else None,
                    pair_count=pc,
                    has_alpha_grad=has_alpha_grad,
                    radii=rad,
                    skip_invisible_zero=not absgrad,
                )

            out, vjp_fn = jax.vjp(_f, m, c, cl, o, b, cr)
            return out, vjp_fn((v_rgb, v_alp))

        fids_trim = fids[: int(pc[0])]

        def _jax_vjp(m, c, cl, o, b, cr):
            def _f(m_, c_, cl_, o_, b_, cr_):
                return _rasterize_to_pixels(
                    m_,
                    c_,
                    cl_,
                    o_,
                    w_px,
                    h_px,
                    ts,
                    offs,
                    fids_trim,
                    backgrounds=b_ if has_bg else None,
                    masks=msk,
                    absgrad=absgrad,
                    absgrad_carrier=cr_ if absgrad else None,
                )

            out, vjp_fn = jax.vjp(_f, m, c, cl, o, b, cr)
            return out, vjp_fn((v_rgb, v_alp))

        bg_arg = bg if bg is not None else jnp.zeros((1, cdim), jnp.float32)
        (p_rgb, p_alp), p_grads = jax.jit(_pallas_vjp)(m2d, con, col, opa, bg_arg, car)
        (j_rgb, j_alp), j_grads = jax.jit(_jax_vjp)(m2d, con, col, opa, bg_arg, car)
        np.testing.assert_allclose(np.asarray(p_rgb), np.asarray(j_rgb), rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(np.asarray(p_alp), np.asarray(j_alp), rtol=2e-4, atol=2e-4)
        check_idxs = [0, 1, 2, 3]
        if has_bg:
            check_idxs.append(4)
        if absgrad:
            check_idxs.append(5)
        for idx_g in check_idxs:
            np.testing.assert_allclose(
                np.asarray(p_grads[idx_g]), np.asarray(j_grads[idx_g]), rtol=2e-3, atol=5e-4
            )


@pytest.mark.gpu
def test_fused_projection_3dgs_count_tiles_parity():
    """Fused projection_3dgs_fwd + count_tiles is bit-exact on counts/outputs and matches VJP."""
    from splatax.pallas.isect import _count_tiles_pallas, isect_tiles_pallas
    from splatax.pallas.projection import fully_fused_projection_pallas
    from splatax.rendering import rasterization

    rng = np.random.default_rng(1201)
    n, w_px, h_px, ts = 512, 96, 64, 16
    tw, th = (w_px + ts - 1) // ts, (h_px + ts - 1) // ts
    means = jnp.asarray(
        np.stack(
            [
                rng.uniform(-1.5, 1.5, n),
                rng.uniform(-1.0, 1.0, n),
                rng.uniform(0.5, 6.0, n),
            ],
            axis=-1,
        ),
        jnp.float32,
    )
    quats = jnp.asarray(rng.standard_normal((n, 4)), jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jnp.asarray(np.exp(rng.uniform(-3.5, -1.2, (n, 3))), jnp.float32)
    opacities = jnp.asarray(rng.uniform(0.002, 0.98, (n,)), jnp.float32)
    vm0 = np.eye(4, dtype=np.float32)
    vm1 = np.eye(4, dtype=np.float32)
    vm1[0, 3] = 0.2
    viewmats = jnp.asarray(np.stack([vm0, vm1], axis=0))
    Ks = jnp.asarray(
        np.broadcast_to(
            np.array(
                [[90.0, 0.0, w_px / 2.0], [0.0, 90.0, h_px / 2.0], [0.0, 0.0, 1.0]], np.float32
            ),
            (2, 3, 3),
        ).copy()
    )
    # Build explicit symmetric 3x3 covars for the use_covars=True check.
    a_mat = rng.standard_normal((n, 3, 3)).astype(np.float32) * 0.04
    covars = jnp.asarray(
        np.einsum("nij,nkj->nik", a_mat, a_mat) + np.eye(3, dtype=np.float32) * 1e-4
    )

    for inline_meta in (False, True):
        for calc_comp in (False, True):
            for cam_model in ("pinhole", "ortho"):
                for defer_act in (False, True):
                    vm_c = viewmats[:1] if defer_act else viewmats
                    k_c = Ks[:1] if defer_act else Ks
                    c_cnt = 1 if defer_act else 2
                    sc_in = jnp.log(scales) if defer_act else scales
                    op_in = jnp.log(opacities / (1.0 - opacities)) if defer_act else opacities
                    ref = fully_fused_projection_pallas(
                        means,
                        None,
                        quats,
                        sc_in,
                        vm_c,
                        k_c,
                        w_px,
                        h_px,
                        calc_compensations=calc_comp,
                        camera_model=cam_model,
                        opacities=op_in,
                        defer_activation_bwd=defer_act,
                    )
                    fused = fully_fused_projection_pallas(
                        means,
                        None,
                        quats,
                        sc_in,
                        vm_c,
                        k_c,
                        w_px,
                        h_px,
                        calc_compensations=calc_comp,
                        camera_model=cam_model,
                        opacities=op_in,
                        defer_activation_bwd=defer_act,
                        tile_count_spec=(ts, tw, th, inline_meta),
                    )
                    assert len(fused) == 6
                    for r_arr, f_arr in zip(ref, fused[:5], strict=True):
                        np.testing.assert_array_equal(np.asarray(f_arr), np.asarray(r_arr))
                    if defer_act:
                        opa_bc = ref[4]
                    else:
                        opa_bc = jnp.broadcast_to(opacities[None], (c_cnt, n))
                        if calc_comp:
                            opa_bc = opa_bc * ref[4]
                    ref_cnt = _count_tiles_pallas(
                        ref[1].reshape(-1),
                        ref[0].reshape(-1),
                        ref[3].reshape(-1),
                        opa_bc.reshape(-1),
                        n_entries=c_cnt * n,
                        tile_size=ts,
                        tile_width=tw,
                        tile_height=th,
                        use_accutile=True,
                        inline_meta=inline_meta,
                    ).reshape(c_cnt, n)
                    np.testing.assert_array_equal(np.asarray(fused[5]), np.asarray(ref_cnt))

                    # Verify isect_tiles_pallas with precomputed_counts matches unfused bit-for-bit.
                    isect_ref = isect_tiles_pallas(
                        ref[1],
                        ref[0],
                        ref[2],
                        ts,
                        tw,
                        th,
                        conics=ref[3],
                        opacities=opa_bc,
                        return_pair_count=True,
                    )
                    isect_pre = isect_tiles_pallas(
                        fused[1],
                        fused[0],
                        fused[2],
                        ts,
                        tw,
                        th,
                        conics=fused[3],
                        opacities=opa_bc,
                        return_pair_count=True,
                        precomputed_counts=(fused[5], inline_meta),
                    )
                    for a_r, a_p in zip(isect_ref, isect_pre, strict=True):
                        np.testing.assert_array_equal(np.asarray(a_p), np.asarray(a_r))

    # Explicit covars path + bit-exact counts.
    ref_cov = fully_fused_projection_pallas(
        means, covars, None, None, viewmats[:1], Ks[:1], w_px, h_px, opacities=opacities
    )
    fused_cov = fully_fused_projection_pallas(
        means,
        covars,
        None,
        None,
        viewmats[:1],
        Ks[:1],
        w_px,
        h_px,
        opacities=opacities,
        tile_count_spec=(ts, tw, th, True),
    )
    ref_cov_cnt = _count_tiles_pallas(
        ref_cov[1].reshape(-1),
        ref_cov[0].reshape(-1),
        ref_cov[3].reshape(-1),
        opacities.reshape(-1),
        n_entries=n,
        tile_size=ts,
        tile_width=tw,
        tile_height=th,
        use_accutile=True,
        inline_meta=True,
    ).reshape(1, n)
    np.testing.assert_array_equal(np.asarray(fused_cov[5]), np.asarray(ref_cov_cnt))

    # Empty N=0 edge case.
    empty_out = fully_fused_projection_pallas(
        jnp.zeros((0, 3), jnp.float32),
        None,
        jnp.zeros((0, 4), jnp.float32),
        jnp.zeros((0, 3), jnp.float32),
        viewmats[:1],
        Ks[:1],
        w_px,
        h_px,
        opacities=jnp.zeros((0,), jnp.float32),
        tile_count_spec=(ts, tw, th, True),
    )
    assert len(empty_out) == 6 and empty_out[5].shape == (1, 0)

    # Full VJP gradient parity between fused and unfused projection.
    def _proj_loss(m, q, s, vm, fused_flag: bool):
        out = fully_fused_projection_pallas(
            m,
            None,
            q,
            s,
            vm,
            Ks,
            w_px,
            h_px,
            calc_compensations=True,
            opacities=opacities,
            tile_count_spec=(ts, tw, th, True) if fused_flag else None,
        )
        return (
            jnp.sum(out[1] ** 2)
            + jnp.sum(out[2] ** 2)
            + jnp.sum(out[3] ** 2)
            + jnp.sum(out[4] ** 2)
        )

    g_ref = jax.jit(jax.grad(_proj_loss, argnums=(0, 1, 2, 3)), static_argnums=(4,))(
        means, quats, scales, viewmats, False
    )
    g_fus = jax.jit(jax.grad(_proj_loss, argnums=(0, 1, 2, 3)), static_argnums=(4,))(
        means, quats, scales, viewmats, True
    )
    for gr, gf in zip(g_ref, g_fus, strict=True):
        np.testing.assert_allclose(np.asarray(gf), np.asarray(gr), rtol=1e-6, atol=1e-6)

    # End-to-end rendering.py automatic fusion plumbing check vs JAX backend.
    cols = jnp.asarray(rng.uniform(0.05, 0.95, (n, 3)), jnp.float32)
    for calc_comp in (False, True):
        with _backend_env("pallas"):
            p_rgb, p_alp, _ = rasterization(
                means,
                quats,
                scales,
                opacities,
                cols,
                viewmats,
                Ks,
                w_px,
                h_px,
                packed=False,
                rasterize_mode="antialiased" if calc_comp else "classic",
            )
        with _backend_env("jax"):
            j_rgb, j_alp, _ = rasterization(
                means,
                quats,
                scales,
                opacities,
                cols,
                viewmats,
                Ks,
                w_px,
                h_px,
                packed=False,
                rasterize_mode="antialiased" if calc_comp else "classic",
            )
        np.testing.assert_allclose(np.asarray(p_rgb), np.asarray(j_rgb), rtol=2e-4, atol=2e-4)
        np.testing.assert_allclose(np.asarray(p_alp), np.asarray(j_alp), rtol=2e-4, atol=2e-4)


@pytest.mark.gpu
def test_isect_radix_sort_packed_ranks_and_implicit_iota_parity():
    """Packed 8-bit ranks and Pass-0 implicit iota match stable lexsort on OneSweep & standard paths."""
    from splatax.pallas.isect import (
        _radix_sort_pairs_onesweep_pallas,
        _radix_sort_pairs_pallas,
    )

    rng = np.random.default_rng(1202)
    for n_items, n_alloc in ((137, 256), (4321, 5000), (9001, 10240)):
        keys_np = np.zeros(n_alloc, dtype=np.uint32)
        vals_np = np.zeros(n_alloc, dtype=np.int32)
        keys_np[:n_items] = rng.integers(0, 1 << 31, size=n_items, dtype=np.uint32)
        # Inject duplicate keys to verify strict stability across 8-bit rank packing.
        keys_np[: min(64, n_items)] = keys_np[0]
        vals_np[:n_items] = rng.integers(0, 100_000, size=n_items, dtype=np.int32)

        order_exp = np.argsort(keys_np[:n_items], kind="stable")
        ref_k = keys_np[:n_items][order_exp]
        ref_v = vals_np[:n_items][order_exp]
        ref_iota = order_exp.astype(np.int32)

        keys_j = jnp.asarray(keys_np)
        vals_j = jnp.asarray(vals_np)
        pc_j = jnp.array([n_items], dtype=jnp.int32)

        # 1. OneSweep with explicit values and with Pass-0 implicit_iota_vals=True.
        ok1, ov1 = jax.jit(
            lambda k, v, p: _radix_sort_pairs_onesweep_pallas(
                k, v, p, n_alloc, 4, 8, implicit_iota_vals=False
            )
        )(keys_j, vals_j, pc_j)
        np.testing.assert_array_equal(np.asarray(ok1)[:n_items], ref_k)
        np.testing.assert_array_equal(np.asarray(ov1)[:n_items], ref_v)

        ok2, ov2 = jax.jit(
            lambda k, v, p: _radix_sort_pairs_onesweep_pallas(
                k, v, p, n_alloc, 4, 8, implicit_iota_vals=True
            )
        )(keys_j, vals_j, pc_j)
        np.testing.assert_array_equal(np.asarray(ok2)[:n_items], ref_k)
        np.testing.assert_array_equal(np.asarray(ov2)[:n_items], ref_iota)

        # 2. Non-OneSweep 8-bit radix sort with packed ranks (explicit and implicit iota).
        sk1, sv1 = jax.jit(
            lambda k, v, p: _radix_sort_pairs_pallas(
                k, v, p, n_alloc, 1 << 31, force_passes=(4, 8), implicit_iota_vals=False
            )
        )(keys_j, vals_j, pc_j)
        np.testing.assert_array_equal(np.asarray(sk1)[:n_items], ref_k)
        np.testing.assert_array_equal(np.asarray(sv1)[:n_items], ref_v)

        sk2, sv2 = jax.jit(
            lambda k, v, p: _radix_sort_pairs_pallas(
                k, v, p, n_alloc, 1 << 31, force_passes=(4, 8), implicit_iota_vals=True
            )
        )(keys_j, vals_j, pc_j)
        np.testing.assert_array_equal(np.asarray(sk2)[:n_items], ref_k)
        np.testing.assert_array_equal(np.asarray(sv2)[:n_items], ref_iota)


@pytest.mark.gpu
def test_pallas_2dgs_fused_bwd_splitk_soa_and_partial_cotangents(monkeypatch: pytest.MonkeyPatch):
    """2DGS fused backward matches CuTe on Split-K, SoA, and zero normal/alpha cotangents."""
    import splatax.pallas.rasterize_2dgs as r2d
    from splatax._ops import isect_offset_encode, isect_tiles
    from splatax.kernels.rasterize_2dgs import rasterize_2dgs_cute

    ts, h_px, w_px, cdim = 16, 48, 64, 4
    tw, th = w_px // ts, h_px // ts
    rng = np.random.default_rng(1203)

    def _make_scene(m_cnt: int, rad_val: int):
        m2_np = np.stack(
            [rng.uniform(0, w_px, (1, m_cnt)), rng.uniform(0, h_px, (1, m_cnt))], axis=-1
        ).astype(np.float32)
        ang = rng.uniform(0.0, 2.0 * np.pi, size=(1, m_cnt))
        su = rng.uniform(1.5, 5.0, size=(1, m_cnt))
        sv = rng.uniform(1.5, 5.0, size=(1, m_cnt))
        ca, sa = np.cos(ang), np.sin(ang)
        rt_np = np.zeros((1, m_cnt, 3, 3), dtype=np.float32)
        rt_np[..., 0, 0] = ca / su
        rt_np[..., 0, 1] = -sa / sv
        rt_np[..., 0, 2] = m2_np[..., 0]
        rt_np[..., 1, 0] = sa / su
        rt_np[..., 1, 1] = ca / sv
        rt_np[..., 1, 2] = m2_np[..., 1]
        rt_np[..., 2, 0] = rng.uniform(-0.002, 0.002, size=(1, m_cnt))
        rt_np[..., 2, 1] = rng.uniform(-0.002, 0.002, size=(1, m_cnt))
        rt_np[..., 2, 2] = 1.0
        m2d = jnp.asarray(m2_np)
        rt = jnp.asarray(rt_np)
        col = jnp.asarray(rng.uniform(0.1, 1.0, (1, m_cnt, cdim)), jnp.float32)
        opa = jnp.asarray(rng.uniform(0.05, 0.35, (1, m_cnt)), jnp.float32)
        nor = jnp.asarray(rng.normal(size=(1, m_cnt, 3)), jnp.float32)
        den = jnp.zeros((1, m_cnt, 2), jnp.float32)
        rad = jnp.full((1, m_cnt, 2), rad_val, dtype=jnp.int32)
        dep = jnp.asarray(rng.uniform(0.5, 8.0, (1, m_cnt)), jnp.float32)
        _, ids, fids, pc = isect_tiles(m2d, rad, dep, ts, tw, th, _return_pair_count=True)
        offs = isect_offset_encode(ids, 1, tw, th, _pair_count=pc)
        return m2d, rt, col, opa, nor, den, offs, fids, pc

    v_rgb = jnp.asarray(rng.normal(size=(1, h_px, w_px, cdim)), jnp.float32)
    v_alp_nz = jnp.asarray(rng.normal(size=(1, h_px, w_px, 1)), jnp.float32)
    v_nor_nz = jnp.asarray(rng.normal(size=(1, h_px, w_px, 3)), jnp.float32)
    v_dst_nz = jnp.asarray(rng.normal(size=(1, h_px, w_px, 1)), jnp.float32)
    v_med = jnp.zeros((1, h_px, w_px, 1), jnp.float32)

    # 1. Split-K AoS backward across (distloss, absgrad, has_bg, has_normal/alpha_grad).
    m2d, rt, col, opa, nor, den, offs, fids, pc = _make_scene(m_cnt=240, rad_val=24)
    n_pairs = int(pc[0])
    assert n_pairs >= 16 * 64
    bg_val = jnp.asarray(rng.uniform(0.0, 1.0, (1, cdim)), jnp.float32)

    with monkeypatch.context() as mp:
        mp.setattr(r2d, "_BWD_SPLIT_STRIDE", 64)
        for distloss, absgrad, has_bg, has_aux in (
            (True, False, False, True),
            (True, True, True, True),
            (False, False, True, False),
            (False, True, False, False),
        ):
            assert r2d._bwd_split_max_ckpts(ts, cdim, True, n_pairs) > 0
            bg = bg_val if has_bg else jnp.zeros((1, cdim), jnp.float32)

            def _grad_fn(fn, _hbg=has_bg, _dl=distloss, _ag=absgrad, _aux=has_aux):
                def _loss(m2, r, cl, op, nr, dn, b):
                    rc, ra, rn, rs, _ = fn(
                        m2,
                        r,
                        cl,
                        op,
                        nr,
                        dn,
                        w_px,
                        h_px,
                        ts,
                        offs,
                        fids,
                        backgrounds=b if _hbg else None,
                        absgrad=_ag,
                        distloss=_dl,
                        pair_count=pc,
                        **(
                            {"skip_aux_outputs": not _aux}
                            if fn is r2d.rasterize_2dgs_pallas
                            else {}
                        ),
                    )
                    loss = jnp.sum(rc * v_rgb)
                    if _aux:
                        loss = loss + jnp.sum(ra * v_alp_nz) + jnp.sum(rn * v_nor_nz)
                    if _dl:
                        loss = loss + jnp.sum(rs * v_dst_nz)
                    return loss

                return jax.grad(_loss, argnums=(0, 1, 2, 3, 4, 5, 6))(
                    m2d, rt, col, opa, nor, den, bg
                )

            cg = jax.jit(lambda: _grad_fn(rasterize_2dgs_cute))()
            pg = jax.jit(lambda: _grad_fn(r2d.rasterize_2dgs_pallas))()
            for idx_g, (c_g, p_g) in enumerate(zip(cg, pg, strict=True)):
                if idx_g == 6 and not has_bg:
                    continue
                if idx_g == 4 and not has_aux:
                    np.testing.assert_array_equal(np.asarray(p_g), 0.0)
                    continue
                np.testing.assert_allclose(np.asarray(p_g), np.asarray(c_g), rtol=5e-4, atol=2e-4)

    # 2. SoA backward path (use_aos=False via sparse pair density < 2x m_cnt).
    m2d_s, rt_s, col_s, opa_s, nor_s, den_s, offs_s, fids_s, pc_s = _make_scene(
        m_cnt=600, rad_val=2
    )
    fids_trim = fids_s[: int(pc_s[0])]
    assert not r2d._should_use_aos_2dgs(ts, cdim, 600, int(pc_s[0]), False)
    with monkeypatch.context() as mp:
        mp.setattr(r2d, "_should_use_aos_2dgs", lambda *a, **kw: False)
        for absgrad in (False, True):

            def _vjp_soa(fn, _ag=absgrad):
                def _c(m2, r, cl, op, nr, dn):
                    return fn(
                        m2,
                        r,
                        cl,
                        op,
                        nr,
                        dn,
                        w_px,
                        h_px,
                        ts,
                        offs_s,
                        fids_trim,
                        absgrad=_ag,
                        distloss=True,
                    )

                return jax.vjp(_c, m2d_s, rt_s, col_s, opa_s, nor_s, den_s)[1](
                    (v_rgb, v_alp_nz, v_nor_nz, v_dst_nz, v_med)
                )

            cg = jax.jit(lambda: _vjp_soa(rasterize_2dgs_cute))()
            pg = jax.jit(lambda: _vjp_soa(r2d.rasterize_2dgs_pallas))()
            for c_g, p_g in zip(cg, pg, strict=True):
                np.testing.assert_allclose(np.asarray(p_g), np.asarray(c_g), rtol=5e-4, atol=2e-4)
