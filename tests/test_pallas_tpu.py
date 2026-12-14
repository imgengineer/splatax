# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests, end-to-end Trainer parity, and TPU v6e AOT lowering tests for ``splatax.pallas.tpu``."""

from __future__ import annotations

import contextlib
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from jax.sharding import AbstractDevice, AbstractMesh

from _pallas_helpers import (
    _assert_trainer_state_close,
    _backend_env,
    _make_scene,
    _rel_l2,
    _run_trainer_multistep,
)
from splatax import (
    adam,
    fully_fused_projection,
    fused_l1_ssim_loss,
    isect_offset_encode,
    isect_tiles,
    quat_scale_to_covar_preci,
    rasterization,
    rasterize_to_pixels,
    spherical_harmonics,
)
from splatax._ops import _pallas_tpu_available, _use_pallas_tpu
from splatax.pallas.tpu import (
    fully_fused_projection_tpu,
    fused_loss_and_grad_tpu,
    isect_offset_encode_tpu,
    isect_tiles_tpu,
    rasterize_3dgs_tpu,
    selective_adam_tpu,
    spherical_harmonics_tpu,
)
from splatax.training import TrainConfig


@contextlib.contextmanager
def _tpu_backend_env(backend: str = "pallas_tpu"):
    """Enable Pallas TPU backend (using interpret mode automatically on non-TPU hosts)."""
    old_interp = os.environ.get("SPLATAX_TPU_INTERPRET")
    if jax.default_backend() != "tpu":
        os.environ["SPLATAX_TPU_INTERPRET"] = "1"
    try:
        with _backend_env(backend):
            yield
    finally:
        if old_interp is None:
            os.environ.pop("SPLATAX_TPU_INTERPRET", None)
        else:
            os.environ["SPLATAX_TPU_INTERPRET"] = old_interp


def _v6e_mesh() -> AbstractMesh:
    return AbstractMesh((1,), ("x",), abstract_device=AbstractDevice("TPU v6 lite", 1, "tpu"))


def test_pallas_tpu_backend_selection():
    with _tpu_backend_env("pallas_tpu"):
        assert _pallas_tpu_available()
        assert _use_pallas_tpu(jnp.float32)
        assert not _use_pallas_tpu(jnp.float16)
    with _tpu_backend_env("jax"):
        assert not _use_pallas_tpu(jnp.float32)


@pytest.mark.parametrize("tile_size", [8, 16])
@pytest.mark.parametrize("cdim", [1, 3, 10])
def test_rasterize_3dgs_tpu_parity(tile_size: int, cdim: int):
    rng = np.random.default_rng(10 + tile_size + cdim)
    n, c, w, h = 160, 2, 77, 61
    tw, th = (w + tile_size - 1) // tile_size, (h + tile_size - 1) // tile_size
    means, quats, scales, opas, _, viewmats, Ks, _ = _make_scene(seed=3, n=n, c=c)
    cols = jnp.asarray(rng.uniform(0.0, 1.0, (c, n, cdim)), jnp.float32)
    bg = jnp.asarray(rng.uniform(0.1, 0.9, (c, cdim)), jnp.float32)
    tile_mask = jnp.asarray(rng.uniform(0.0, 1.0, (c, th, tw)) > 0.2)

    with _backend_env("jax"):
        rad, m2d, dep, con, _ = fully_fused_projection(
            means, None, quats, scales, viewmats, Ks, w, h
        )
        _, isect_ids, fids = isect_tiles(m2d, rad, dep, tile_size, tw, th)
        offs = isect_offset_encode(isect_ids, c, tw, th)
    opas_c = jnp.broadcast_to(opas[None], (c, n))

    v_rgb = jnp.asarray(rng.standard_normal((c, h, w, cdim)), jnp.float32)
    v_alp = jnp.asarray(rng.standard_normal((c, h, w, 1)), jnp.float32)
    car0 = jnp.zeros_like(m2d)

    def _run(backend: str):
        def _loss(m, cn, cl, op, b, car):
            rgb, alp = rasterize_to_pixels(
                m,
                cn,
                cl,
                op,
                w,
                h,
                tile_size,
                offs,
                fids,
                backgrounds=b,
                masks=tile_mask,
                absgrad=True,
                absgrad_carrier=car,
                deterministic=(backend == "pallas_tpu"),
            )
            return jnp.sum(rgb * v_rgb) + jnp.sum(alp * v_alp)

        ctx = _tpu_backend_env(backend) if backend == "pallas_tpu" else _backend_env(backend)
        with ctx:
            rgb, alp = rasterize_to_pixels(
                m2d, con, cols, opas_c, w, h, tile_size, offs, fids, backgrounds=bg, masks=tile_mask
            )
            val, grads = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4, 5))(
                m2d, con, cols, opas_c, bg, car0
            )
        return rgb, alp, val, grads

    rgb_r, alp_r, val_r, g_r = _run("jax")
    rgb_t, alp_t, val_t, g_t = _run("pallas_tpu")

    assert _rel_l2(rgb_t, rgb_r) < 1e-5
    assert _rel_l2(alp_t, alp_r) < 1e-5
    assert abs(float(val_t - val_r)) / max(abs(float(val_r)), 1e-12) < 1e-5
    for gr, gt in zip(g_r, g_t, strict=True):
        assert _rel_l2(gt, gr) < 5e-5


def test_rasterize_3dgs_tpu_empty_isects():
    m2d = jnp.zeros((1, 4, 2), jnp.float32)
    con = jnp.zeros((1, 4, 3), jnp.float32)
    col = jnp.zeros((1, 4, 3), jnp.float32)
    opa = jnp.zeros((1, 4), jnp.float32)
    bg = jnp.array([[0.2, 0.4, 0.6]], jnp.float32)
    offs = jnp.zeros((1, 2, 2), jnp.int32)
    fids = jnp.zeros((0,), jnp.int32)
    with _tpu_backend_env("pallas_tpu"):
        rgb, alp = rasterize_to_pixels(m2d, con, col, opa, 32, 32, 16, offs, fids, backgrounds=bg)
    assert np.allclose(np.asarray(rgb), np.broadcast_to(np.asarray(bg)[:, None, None, :], (1, 32, 32, 3)))
    assert np.all(np.asarray(alp) == 0.0)


@pytest.mark.parametrize("camera_model", ["pinhole", "ortho"])
@pytest.mark.parametrize("calc_comp", [False, True])
def test_projection_tpu_parity(camera_model: str, calc_comp: bool):
    rng = np.random.default_rng(21)
    means, quats, scales, opas, _, viewmats, Ks, _ = _make_scene(seed=5, n=1200, c=2)
    w, h = 96, 80
    wm = jnp.asarray(rng.standard_normal((2, 1200, 2)), jnp.float32)
    wd = jnp.asarray(rng.standard_normal((2, 1200)), jnp.float32)
    wc = jnp.asarray(rng.standard_normal((2, 1200, 3)), jnp.float32)
    wp = jnp.asarray(rng.standard_normal((2, 1200)), jnp.float32)

    def _run(backend: str):
        def _loss(m, q, s, v):
            _, m2d, dep, con, cmp = fully_fused_projection(
                m,
                None,
                q,
                s,
                v,
                Ks,
                w,
                h,
                calc_compensations=calc_comp,
                camera_model=camera_model,
                opacities=opas,
            )
            tot = jnp.sum(m2d * wm) + jnp.sum(dep * wd) + jnp.sum(con * wc)
            return tot + jnp.sum(cmp * wp) if calc_comp else tot

        ctx = _tpu_backend_env(backend) if backend == "pallas_tpu" else _backend_env(backend)
        with ctx:
            rad = fully_fused_projection(
                means,
                None,
                quats,
                scales,
                viewmats,
                Ks,
                w,
                h,
                calc_compensations=calc_comp,
                camera_model=camera_model,
                opacities=opas,
            )[0]
            val, grads = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3))(
                means, quats, scales, viewmats
            )
        return rad, val, grads

    rad_r, vr, gr = _run("jax")
    rad_t, vt, gt = _run("pallas_tpu")
    assert int(jnp.max(jnp.abs(rad_r - rad_t))) == 0
    assert abs(float(vt - vr)) / max(abs(float(vr)), 1e-12) < 1e-5
    for a, b in zip(gt, gr, strict=True):
        assert _rel_l2(a, b) < 5e-5


def test_projection_tpu_covars_triu6_and_3x3():
    rng = np.random.default_rng(29)
    means, quats, scales, _, _, viewmats, Ks, _ = _make_scene(seed=6, n=300, c=2)
    w, h = 96, 80
    wm = jnp.asarray(rng.standard_normal((2, 300, 2)), jnp.float32)
    wc = jnp.asarray(rng.standard_normal((2, 300, 3)), jnp.float32)
    for triu in (False, True):
        cov, _ = quat_scale_to_covar_preci(quats, scales, triu=triu)

        def _f(m, cv, v):
            _, m2d, _, con, _ = fully_fused_projection(m, cv, None, None, v, Ks, w, h)
            return jnp.sum(m2d * wm) + jnp.sum(con * wc)

        with _backend_env("jax"):
            vr, gr = jax.value_and_grad(_f, argnums=(0, 1, 2))(means, cov, viewmats)
        with _tpu_backend_env("pallas_tpu"):
            vt, gt = jax.value_and_grad(_f, argnums=(0, 1, 2))(means, cov, viewmats)
        assert abs(float(vt - vr)) / max(abs(float(vr)), 1e-12) < 1e-5
        for a, b in zip(gt, gr, strict=True):
            assert _rel_l2(a, b) < 5e-5


@pytest.mark.parametrize("deg", [0, 1, 2, 3, 4])
def test_sh_tpu_parity(deg: int):
    rng = np.random.default_rng(30 + deg)
    n, c = 1100, 2
    means = jnp.asarray(rng.standard_normal((n, 3)), jnp.float32)
    vm = jnp.asarray(np.tile(np.eye(4, dtype=np.float32)[None], (c, 1, 1)))
    vm = vm.at[1, :3, 3].set(jnp.array([0.2, -0.3, 0.4], jnp.float32))
    vm_rs = vm.at[:, :3, 3].add(0.05)
    k = (deg + 1) ** 2
    sh0 = jnp.asarray(rng.standard_normal((n, 1, 3)) * 0.3, jnp.float32)
    shn = jnp.asarray(rng.standard_normal((n, max(k - 1, 1), 3)) * 0.2, jnp.float32)
    masks = jnp.asarray(rng.uniform(0.0, 1.0, (c, n)) > 0.2)
    wt = jnp.asarray(rng.standard_normal((c, n, 3)), jnp.float32)

    def _f(m, v, vr, a, b):
        out = spherical_harmonics(deg, m, v, (a, b), masks=masks, viewmats_rs=vr, clamp_rgb=True)
        return jnp.sum(out * wt)

    with _backend_env("jax"):
        vr, gr = jax.value_and_grad(_f, argnums=(0, 1, 2, 3, 4))(means, vm, vm_rs, sh0, shn)
    with _tpu_backend_env("pallas_tpu"):
        vt, gt = jax.value_and_grad(_f, argnums=(0, 1, 2, 3, 4))(means, vm, vm_rs, sh0, shn)
    assert abs(float(vt - vr)) / max(abs(float(vr)), 1e-12) < 1e-5
    for a, b in zip(gt, gr, strict=True):
        assert _rel_l2(a, b) < 1e-5


@pytest.mark.parametrize("use_accutile", [False, True])
def test_isect_tpu_parity(use_accutile: bool):
    means, quats, scales, opas, _, viewmats, Ks, _ = _make_scene(seed=9, n=400, c=2)
    w, h, ts = 96, 80, 16
    tw, th = w // ts, h // ts
    with _backend_env("jax"):
        rad, m2d, dep, con, _ = fully_fused_projection(
            means, None, quats, scales, viewmats, Ks, w, h
        )
        kw = {"conics": con, "opacities": jnp.broadcast_to(opas[None], (2, 400))} if use_accutile else {}
        tpg_r, ids_r, fids_r = isect_tiles(m2d, rad, dep, ts, tw, th, **kw)
        off_r = isect_offset_encode(ids_r, 2, tw, th)
    with _tpu_backend_env("pallas_tpu"):
        tpg_t, ids_t, fids_t = isect_tiles(m2d, rad, dep, ts, tw, th, **kw)
        off_t = isect_offset_encode(ids_t, 2, tw, th)
    assert np.array_equal(np.asarray(tpg_t), np.asarray(tpg_r))
    assert np.array_equal(np.asarray(ids_t), np.asarray(ids_r))
    assert np.array_equal(np.asarray(fids_t), np.asarray(fids_r))
    assert np.array_equal(np.asarray(off_t), np.asarray(off_r))


@pytest.mark.parametrize("target_uint8", [False, True])
def test_fused_l1_ssim_tpu_parity(target_uint8: bool):
    rng = np.random.default_rng(44)
    p = jnp.asarray(rng.uniform(0.0, 1.0, (73, 145, 3)), jnp.float32)
    t = (
        jnp.asarray(rng.integers(0, 256, (73, 145, 3), dtype=np.uint8))
        if target_uint8
        else jnp.asarray(rng.uniform(0.0, 1.0, (73, 145, 3)), jnp.float32)
    )
    with _backend_env("jax"):
        lr, gr = jax.value_and_grad(lambda x: fused_l1_ssim_loss(x, t, 0.2))(p)
    with _tpu_backend_env("pallas_tpu"):
        lt, gt = jax.value_and_grad(lambda x: fused_l1_ssim_loss(x, t, 0.2))(p)
    assert abs(float(lt - lr)) < 1e-6
    assert _rel_l2(gt, gr) < 5e-6


def test_selective_adam_tpu_parity():
    rng = np.random.default_rng(51)
    for shape in [(1500,), (1500, 3), (1500, 15, 3)]:
        p = jnp.asarray(rng.standard_normal(shape), jnp.float32)
        g = jnp.asarray(rng.standard_normal(shape) * 0.1, jnp.float32)
        m = jnp.asarray(rng.standard_normal(shape) * 0.01, jnp.float32)
        v = jnp.asarray(np.abs(rng.standard_normal(shape)) * 0.01, jnp.float32)
        vis = jnp.asarray(rng.uniform(0.0, 1.0, (shape[0],)) > 0.3)
        with _backend_env("jax"):
            pr, mr, vr = adam(p, g, m, v, vis, 1e-3, 0.9, 0.999, 1e-15)
        with _tpu_backend_env("pallas_tpu"):
            pt, mt, vt = adam(p, g, m, v, vis, 1e-3, 0.9, 0.999, 1e-15)
        assert _rel_l2(pt, pr) < 1e-6
        assert _rel_l2(mt, mr) < 1e-6
        assert _rel_l2(vt, vr) < 1e-6


def test_end_to_end_rasterization_tpu_parity():
    rng = np.random.default_rng(63)
    means, quats, scales, opas, coeffs, viewmats, Ks, bg = _make_scene(seed=12, n=128, c=2)
    w, h = 64, 48
    wt = jnp.asarray(rng.standard_normal((2, h, w, 4)), jnp.float32)

    def _loss(m, q, s, o, sh, v):
        renders, alphas, _ = rasterization(
            m,
            q,
            s,
            o,
            sh,
            v,
            Ks,
            w,
            h,
            sh_degree=3,
            backgrounds=bg,
            rasterize_mode="antialiased",
            render_mode="RGB+ED",
            packed=False,
        )
        return jnp.sum(renders * wt) + jnp.sum(alphas)

    with _backend_env("jax"):
        vr, gr = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4, 5))(
            means, quats, scales, opas, coeffs, viewmats
        )
    with _tpu_backend_env("pallas_tpu"):
        vt, gt = jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4, 5))(
            means, quats, scales, opas, coeffs, viewmats
        )
    assert abs(float(vt - vr)) / max(abs(float(vr)), 1e-12) < 1e-5
    for a, b in zip(gt, gr, strict=True):
        assert _rel_l2(a, b) < 1e-4


def test_end_to_end_trainer_3dgs_tpu_parity():
    rng = np.random.default_rng(71)
    n, w, h = 128, 64, 48
    means, quats, scales, _, coeffs, viewmats, Ks, _ = _make_scene(seed=15, n=n, c=1)
    cols = jnp.clip(coeffs[:, 0, :] + 0.5, 0.0, 1.0)
    log_scales = jnp.log(scales)
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, (1, h, w, 3)), jnp.float32)
    cfg = TrainConfig(
        mode="3dgs",
        strategy="default",
        sh_degree=3,
        max_steps=4000,
        use_bucketing=False,
    )
    steps = [3001, 3002, 3003]
    ref = _run_trainer_multistep(
        means, cols, log_scales, quats, viewmats, Ks, tgt, cfg, steps, backend="jax"
    )
    with _tpu_backend_env("pallas_tpu"):
        cand = _run_trainer_multistep(
            means, cols, log_scales, quats, viewmats, Ks, tgt, cfg, steps, backend="pallas_tpu"
        )
    _assert_trainer_state_close(ref, cand, rel_tol=1e-4, loss_tol=1e-5)


def test_tpu_v6e_aot_mlir_lowering_all_ops():
    """Verify every Pallas TPU kernel lowers cleanly to real TPU v6 lite (v6e) Mosaic MLIR."""
    old_interp = os.environ.pop("SPLATAX_TPU_INTERPRET", None)
    try:
        with jax.sharding.use_abstract_mesh(_v6e_mesh()):
            # 1. Projection fwd+bwd
            def proj_fb(m, q, s, vm, K, opa):
                return jax.value_and_grad(
                    lambda m_, q_, s_, v_: sum(
                        jnp.sum(x)
                        for x in fully_fused_projection_tpu(
                            m_, None, q_, s_, v_, K, 1280, 720, calc_compensations=True, opacities=opa
                        )[1:]
                    ),
                    argnums=(0, 1, 2, 3),
                )(m, q, s, vm)

            e_proj = jax.export.export(jax.jit(proj_fb), platforms=("tpu",))(
                jax.ShapeDtypeStruct((4096, 3), jnp.float32),
                jax.ShapeDtypeStruct((4096, 4), jnp.float32),
                jax.ShapeDtypeStruct((4096, 3), jnp.float32),
                jax.ShapeDtypeStruct((1, 4, 4), jnp.float32),
                jax.ShapeDtypeStruct((1, 3, 3), jnp.float32),
                jax.ShapeDtypeStruct((4096,), jnp.float32),
            )
            assert len(e_proj.mlir_module()) > 0

            # 2. Isect + AccuTile + Offset encode
            def isect_fn(m2d, rad, dep, con, opa):
                tpg, ids, fids, pc = isect_tiles_tpu(
                    m2d, rad, dep, 16, 80, 45, conics=con, opacities=opa, max_isects=32768, return_pair_count=True
                )
                return tpg, isect_offset_encode_tpu(ids, 1, 80, 45, pair_count=pc), fids

            e_isect = jax.export.export(jax.jit(isect_fn), platforms=("tpu",))(
                jax.ShapeDtypeStruct((1, 4096, 2), jnp.float32),
                jax.ShapeDtypeStruct((1, 4096, 2), jnp.int32),
                jax.ShapeDtypeStruct((1, 4096), jnp.float32),
                jax.ShapeDtypeStruct((1, 4096, 3), jnp.float32),
                jax.ShapeDtypeStruct((1, 4096), jnp.float32),
            )
            assert len(e_isect.mlir_module()) > 0

            # 3. SH3 fwd+bwd
            def sh_fb(m, vm, s0, sN, msk):
                return jax.value_and_grad(
                    lambda m_, v_, a_, b_: jnp.sum(
                        spherical_harmonics_tpu(3, m_, v_, (a_, b_), masks=msk, clamp_rgb=True)
                    ),
                    argnums=(0, 1, 2, 3),
                )(m, vm, s0, sN)

            e_sh = jax.export.export(jax.jit(sh_fb), platforms=("tpu",))(
                jax.ShapeDtypeStruct((4096, 3), jnp.float32),
                jax.ShapeDtypeStruct((1, 4, 4), jnp.float32),
                jax.ShapeDtypeStruct((4096, 1, 3), jnp.float32),
                jax.ShapeDtypeStruct((4096, 15, 3), jnp.float32),
                jax.ShapeDtypeStruct((1, 4096), jnp.bool_),
            )
            assert len(e_sh.mlir_module()) > 0

            # 4. 3DGS Rasterize fwd+bwd
            def rast_fb(m, con, col, opa, bg, car, off, fids):
                def _l(m_, c_, cl_, o_, b_, cr_):
                    rgb, alp = rasterize_3dgs_tpu(
                        m_, c_, cl_, o_, 128, 96, 16, off, fids, backgrounds=b_, absgrad=True, absgrad_carrier=cr_
                    )
                    return jnp.sum(rgb) + jnp.sum(alp)

                return jax.value_and_grad(_l, argnums=(0, 1, 2, 3, 4, 5))(m, con, col, opa, bg, car)

            e_rast = jax.export.export(jax.jit(rast_fb), platforms=("tpu",))(
                jax.ShapeDtypeStruct((1, 1024, 2), jnp.float32),
                jax.ShapeDtypeStruct((1, 1024, 3), jnp.float32),
                jax.ShapeDtypeStruct((1, 1024, 3), jnp.float32),
                jax.ShapeDtypeStruct((1, 1024), jnp.float32),
                jax.ShapeDtypeStruct((1, 3), jnp.float32),
                jax.ShapeDtypeStruct((1, 1024, 2), jnp.float32),
                jax.ShapeDtypeStruct((1, 6, 8), jnp.int32),
                jax.ShapeDtypeStruct((4096,), jnp.int32),
            )
            assert len(e_rast.mlir_module()) > 0

            # 5. Fused L1+SSIM fwd+bwd
            e_loss = jax.export.export(jax.jit(fused_loss_and_grad_tpu), platforms=("tpu",))(
                jax.ShapeDtypeStruct((720, 1280, 3), jnp.float32),
                jax.ShapeDtypeStruct((720, 1280, 3), jnp.float32),
            )
            assert len(e_loss.mlir_module()) > 0

            # 6. SelectiveAdam
            e_adam = jax.export.export(
                jax.jit(lambda p, g, m, v, vis: selective_adam_tpu(p, g, m, v, vis, 1e-3, 0.9, 0.999, 1e-15)),
                platforms=("tpu",),
            )(
                jax.ShapeDtypeStruct((4096, 15, 3), jnp.float32),
                jax.ShapeDtypeStruct((4096, 15, 3), jnp.float32),
                jax.ShapeDtypeStruct((4096, 15, 3), jnp.float32),
                jax.ShapeDtypeStruct((4096, 15, 3), jnp.float32),
                jax.ShapeDtypeStruct((4096,), jnp.bool_),
            )
            assert len(e_adam.mlir_module()) > 0

            # 7. Full end-to-end 3DGS render + loss + backward graph (all 9 custom calls)
            from splatax import _ops as _ops_mod

            orig_avail = _ops_mod._pallas_tpu_available
            _ops_mod._pallas_tpu_available = lambda: True
            try:
                with _backend_env("pallas_tpu"):

                    def full_step(m, q, s, o, s0, sN, vm, K, tgt):
                        def _loss(m_, q_, s_, o_, s0_, sN_):
                            renders, _, _ = rasterization(
                                m_,
                                q_,
                                jnp.exp(s_),
                                jax.nn.sigmoid(o_),
                                (s0_, sN_),
                                vm,
                                K,
                                128,
                                96,
                                sh_degree=3,
                                packed=False,
                                max_isects=16384,
                            )
                            return fused_l1_ssim_loss(renders, tgt, ssim_lambda=0.2)

                        return jax.value_and_grad(_loss, argnums=(0, 1, 2, 3, 4, 5))(
                            m, q, s, o, s0, sN
                        )

                    e_full = jax.export.export(jax.jit(full_step), platforms=("tpu",))(
                        jax.ShapeDtypeStruct((4096, 3), jnp.float32),
                        jax.ShapeDtypeStruct((4096, 4), jnp.float32),
                        jax.ShapeDtypeStruct((4096, 3), jnp.float32),
                        jax.ShapeDtypeStruct((4096,), jnp.float32),
                        jax.ShapeDtypeStruct((4096, 1, 3), jnp.float32),
                        jax.ShapeDtypeStruct((4096, 15, 3), jnp.float32),
                        jax.ShapeDtypeStruct((1, 4, 4), jnp.float32),
                        jax.ShapeDtypeStruct((1, 3, 3), jnp.float32),
                        jax.ShapeDtypeStruct((1, 96, 128, 3), jnp.float32),
                    )
                    mlir_full = e_full.mlir_module()
                    for kname in (
                        "splatax_proj_3dgs_pinhole_fwd_tpu",
                        "splatax_proj_3dgs_pinhole_bwd_tpu",
                        "splatax_isect_aabb_bounds_tpu",
                        "splatax_isect_accutile_emit_tpu",
                        "splatax_rasterize_3dgs_fwd_fused_tpu",
                        "splatax_rasterize_3dgs_bwd_fused_tpu",
                        "splatax_fused_l1_ssim_tpu",
                    ):
                        assert kname in mlir_full, f"Missing Mosaic TPU kernel {kname}"
            finally:
                _ops_mod._pallas_tpu_available = orig_avail
    finally:
        if old_interp is not None:
            os.environ["SPLATAX_TPU_INTERPRET"] = old_interp


def test_rasterize_3dgs_tpu_bf16_and_deterministic_override():
    rng = np.random.default_rng(81)
    means, quats, scales, opas, coeffs, viewmats, Ks, bg = _make_scene(seed=8, n=128, c=2)
    w, h, ts = 64, 48, 16
    tw, th = w // ts, h // ts
    with _backend_env("jax"):
        rad, m2d, dep, con, cmp = fully_fused_projection(
            means, None, quats, scales, viewmats, Ks, w, h, calc_compensations=True
        )
        opas_c = jnp.broadcast_to(opas[None], (2, 128)) * cmp
        cols = spherical_harmonics(2, means, viewmats, coeffs[:, :9, :], clamp_rgb=True)
        _, ids, fids = isect_tiles(m2d, rad, dep, ts, tw, th, conics=con, opacities=opas_c)
        offs = isect_offset_encode(ids, 2, tw, th)
        v_rgb = jnp.asarray(rng.standard_normal((2, h, w, 3)), jnp.float32)
        v_alp = jnp.asarray(rng.standard_normal((2, h, w, 1)), jnp.float32)

        def _loss_ref(m, cn, cl, op):
            rgb, alp = rasterize_to_pixels(m, cn, cl, op, w, h, ts, offs, fids, backgrounds=bg)
            return jnp.sum(rgb * v_rgb) + jnp.sum(alp * v_alp)

        rgb_r, alp_r = rasterize_to_pixels(m2d, con, cols, opas_c, w, h, ts, offs, fids, backgrounds=bg)
        val_r, g_r = jax.value_and_grad(_loss_ref, argnums=(0, 1, 2, 3))(m2d, con, cols, opas_c)

    old_bf16 = os.environ.get("SPLATAX_TPU_BF16")
    os.environ["SPLATAX_TPU_BF16"] = "1"
    try:
        with _tpu_backend_env("pallas_tpu"):
            # BF16 fast path (deterministic=False) stays accurate for RGB/alpha and finite grads.
            rgb_bf, alp_bf = rasterize_to_pixels(
                m2d, con, cols, opas_c, w, h, ts, offs, fids, backgrounds=bg, deterministic=False
            )

            def _loss_bf(m, cn, cl, op):
                rgb, alp = rasterize_to_pixels(
                    m, cn, cl, op, w, h, ts, offs, fids, backgrounds=bg, deterministic=False
                )
                return jnp.sum(rgb * v_rgb) + jnp.sum(alp * v_alp)

            val_bf, g_bf = jax.value_and_grad(_loss_bf, argnums=(0, 1, 2, 3))(m2d, con, cols, opas_c)

            # deterministic=True always forces exact FP32 even when SPLATAX_TPU_BF16=1.
            rgb_det, alp_det = rasterize_to_pixels(
                m2d, con, cols, opas_c, w, h, ts, offs, fids, backgrounds=bg, deterministic=True
            )
    finally:
        if old_bf16 is None:
            os.environ.pop("SPLATAX_TPU_BF16", None)
        else:
            os.environ["SPLATAX_TPU_BF16"] = old_bf16

    assert _rel_l2(rgb_bf, rgb_r) < 1e-2
    assert _rel_l2(alp_bf, alp_r) < 1e-2
    assert abs(float(val_bf - val_r)) / max(abs(float(val_r)), 1e-12) < 1e-2
    for g in g_bf:
        assert bool(jnp.all(jnp.isfinite(g)))
    assert _rel_l2(g_bf[2], g_r[2]) < 5e-2  # color grads
    assert _rel_l2(g_bf[3], g_r[3]) < 5e-2  # opacity grads
    assert _rel_l2(rgb_det, rgb_r) < 1e-5
    assert _rel_l2(alp_det, alp_r) < 1e-5


def test_fused_l1_ssim_tpu_bf16_parity():
    rng = np.random.default_rng(82)
    p = jnp.asarray(rng.uniform(0.0, 1.0, (73, 145, 3)), jnp.float32)
    t = jnp.asarray(rng.uniform(0.0, 1.0, (73, 145, 3)), jnp.float32)
    with _backend_env("jax"):
        lr, gr = jax.value_and_grad(lambda x: fused_l1_ssim_loss(x, t, 0.2))(p)
    old_bf16 = os.environ.get("SPLATAX_TPU_BF16")
    os.environ["SPLATAX_TPU_BF16"] = "1"
    try:
        with _tpu_backend_env("pallas_tpu"):
            lt, gt = jax.value_and_grad(lambda x: fused_l1_ssim_loss(x, t, 0.2))(p)
    finally:
        if old_bf16 is None:
            os.environ.pop("SPLATAX_TPU_BF16", None)
        else:
            os.environ["SPLATAX_TPU_BF16"] = old_bf16
    assert abs(float(lt - lr)) < 5e-5
    assert _rel_l2(gt, gr) < 2e-4


def test_single_key_bitonic_sort_duplicate_depths():
    """Exact depth ties must never duplicate or drop Gaussians under single_key_sort."""
    from jax.experimental import pallas as pl

    from splatax.pallas.tpu._common import _bitonic_sort_128_axis0, pallas_tpu_call

    def _run_sort(k_arr: jnp.ndarray, v_arr: jnp.ndarray, asc: bool) -> tuple[jnp.ndarray, jnp.ndarray]:
        def _kern(k_ref, v_ref, ok_ref, ov_ref):
            ks, vs = _bitonic_sort_128_axis0(k_ref[...], v_ref[...], asc, single_key=True)
            ok_ref[...] = ks
            ov_ref[...] = vs

        spec = pl.BlockSpec((128, 128), lambda: (0, 0))
        return pallas_tpu_call(
            _kern,
            out_shape=(
                jax.ShapeDtypeStruct((128, 128), jnp.int32),
                jax.ShapeDtypeStruct((128, 128), jnp.int32),
            ),
            in_specs=[spec, spec],
            out_specs=[spec, spec],
            grid=(),
            name=f"test_bitonic_single_key_{int(asc)}",
        )(k_arr, v_arr)

    k_tie = jnp.full((128, 128), 0x3F800000, dtype=jnp.int32)
    k_mix = k_tie.at[0:32, 1].set(0x3F000000).at[96:128, 1].set(0x40000000)
    v_in = jnp.broadcast_to(jnp.arange(128, dtype=jnp.int32)[:, None], (128, 128))
    ks, vs = _run_sort(k_mix, v_in, True)
    assert np.array_equal(np.sort(np.asarray(vs[:, 0])), np.arange(128, dtype=np.int32))
    assert np.all(np.diff(np.asarray(ks[:, 1])) >= 0)
    assert np.array_equal(np.sort(np.asarray(vs[:, 1])), np.arange(128, dtype=np.int32))
    ks_d, vs_d = _run_sort(k_mix, v_in, False)
    assert np.all(np.diff(np.asarray(ks_d[:, 1])) <= 0)
    assert np.array_equal(np.sort(np.asarray(vs_d[:, 0])), np.arange(128, dtype=np.int32))
    assert np.array_equal(np.sort(np.asarray(vs_d[:, 1])), np.arange(128, dtype=np.int32))
