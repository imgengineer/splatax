# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Batch 1 Critical/High CuTe DSL & Pallas Mosaic GPU bug fixes."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import _backend_env as backend_override
from splatax import Cameras, ops
from splatax._src.backend import cute_available, pallas_available
from splatax._src.constants import (
    ALPHA_THRESHOLD,
    ANGLE_TO_PIXEL_SCALING_FACTOR,
    GAUSSIAN_EXTEND,
)
from splatax._src.ops.intersection import (
    encode_tile_offsets,
    intersect_tiles,
    intersect_tiles_lidar,
)
from splatax._src.ops.projection import (
    project_2dgs,
    project_3dgs,
    project_3dgut,
    spherical_harmonics,
)
from splatax._src.ops.rasterization import rasterize_2dgs, rasterize_3dgs, rasterize_3dgut
from splatax.cameras import SpinningDirection, SpinningLidar

_HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
_HAS_CUTE = cute_available()
_HAS_PALLAS = pallas_available()


pytestmark = pytest.mark.skipif(not _HAS_GPU, reason="GPU required for kernel bugfix tests")


def _make_scene(seed: int = 0, N: int = 24, C: int = 1, W: int = 32, H: int = 32):
    rng = np.random.default_rng(seed)
    means = jnp.asarray(rng.uniform([-0.8, -0.8, 2.5], [0.8, 0.8, 5.5], (N, 3)), dtype=jnp.float32)
    quats = jnp.asarray(rng.normal(size=(N, 4)), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jnp.asarray(rng.uniform(0.08, 0.25, (N, 3)), dtype=jnp.float32)
    opacities = jnp.asarray(rng.uniform(0.2, 0.8, (N,)), dtype=jnp.float32)
    colors = jnp.asarray(rng.uniform(0.1, 0.9, (C, N, 3)), dtype=jnp.float32)
    viewmats = jnp.repeat(jnp.eye(4, dtype=jnp.float32)[None], C, axis=0)
    if C > 1:
        offsets = jnp.linspace(-0.2, 0.2, C, dtype=jnp.float32)
        viewmats = viewmats.at[:, 0, 3].set(offsets)
    K = jnp.array(
        [[W * 0.9, 0.0, W * 0.5], [0.0, H * 0.9, H * 0.5], [0.0, 0.0, 1.0]], dtype=jnp.float32
    )
    Ks = jnp.repeat(K[None], C, axis=0)
    return means, quats, scales, opacities, colors, viewmats, Ks


def _make_lidar() -> SpinningLidar:
    return SpinningLidar.create(
        row_elevations_rad=jnp.linspace(0.25, -0.25, 8, dtype=jnp.float32),
        column_azimuths_rad=jnp.linspace(0.4, -0.4, 16, dtype=jnp.float32),
        row_azimuth_offsets_rad=jnp.zeros((8,), dtype=jnp.float32),
        spinning_direction=SpinningDirection.CLOCKWISE,
    )


# ---------------------------------------------------------------------------
# 1. Spherical Harmonics: origin r2==0 guard, broadcasted coeffs
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_PALLAS, reason="Pallas GPU required")
def test_pallas_sh_zero_direction_grad():
    # means[0] == camera origin [0, 0, 0] -> zero-length view direction (r2 == 0)
    means = jnp.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [1.0, -0.5, 0.25]], dtype=jnp.float32)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    rng = np.random.default_rng(1)
    coeffs = jnp.asarray(rng.normal(size=(3, 16, 3)), dtype=jnp.float32)

    def loss_fn(m, c):
        return jnp.sum(spherical_harmonics(3, m, viewmats, c) ** 2)

    with backend_override("jax"):
        g_m_ref, g_c_ref = jax.grad(loss_fn, argnums=(0, 1))(means, coeffs)
    with backend_override("pallas"):
        g_m_pal, g_c_pal = jax.grad(loss_fn, argnums=(0, 1))(means, coeffs)

    assert jnp.all(jnp.isfinite(g_m_pal))
    assert jnp.all(jnp.isfinite(g_c_pal))
    # Origin direction (r2 == 0) must yield exact zero grad (matching CuTe/gsplat, no 1e6 blowup)
    np.testing.assert_allclose(g_m_pal[0], 0.0, atol=1e-6)
    np.testing.assert_allclose(g_m_pal[1:], g_m_ref[1:], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(g_c_pal, g_c_ref, rtol=1e-3, atol=1e-4)
    if _HAS_CUTE:
        with backend_override("cute"):
            g_m_cute, g_c_cute = jax.grad(loss_fn, argnums=(0, 1))(means, coeffs)
        np.testing.assert_allclose(g_m_pal, g_m_cute, rtol=1e-3, atol=1e-4)
        np.testing.assert_allclose(g_c_pal, g_c_cute, rtol=1e-3, atol=1e-4)


@pytest.mark.parametrize("backend", ["cute", "pallas"])
def test_sh_broadcasted_coeffs_fwd_bwd(backend: str):
    if backend == "cute" and not _HAS_CUTE:
        pytest.skip("CuTe GPU required")
    if backend == "pallas" and not _HAS_PALLAS:
        pytest.skip("Pallas GPU required")

    rng = np.random.default_rng(2)
    means = jnp.asarray(rng.normal(size=(16, 3)), dtype=jnp.float32)
    viewmats = jnp.repeat(jnp.eye(4, dtype=jnp.float32)[None], 2, axis=0)
    viewmats = viewmats.at[1, 0, 3].set(0.5)
    # Broadcasted (1, N, K, D) coeffs across C=2 cameras
    coeffs = jnp.asarray(rng.normal(size=(1, 16, 16, 3)), dtype=jnp.float32)
    sh0 = coeffs[..., :1, :]
    shN = coeffs[..., 1:, :]

    def loss_dense(m, c):
        return jnp.sum(spherical_harmonics(3, m, viewmats, c) ** 2)

    def loss_split(m, c0, cN):
        return jnp.sum(spherical_harmonics(3, m, viewmats, (c0, cN)) ** 2)

    with backend_override("jax"):
        gm_ref, gc_ref = jax.grad(loss_dense, argnums=(0, 1))(means, coeffs)
        gs_ref = jax.grad(loss_split, argnums=(0, 1, 2))(means, sh0, shN)
        y_ref = spherical_harmonics(3, means, viewmats, coeffs)

    with backend_override(backend):
        gm_got, gc_got = jax.grad(loss_dense, argnums=(0, 1))(means, coeffs)
        gs_got = jax.grad(loss_split, argnums=(0, 1, 2))(means, sh0, shN)
        y_got = spherical_harmonics(3, means, viewmats, coeffs)

    np.testing.assert_allclose(y_got, y_ref, rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(gm_got, gm_ref, rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(gc_got, gc_ref, rtol=1e-3, atol=1e-4)
    for got, ref in zip(gs_got, gs_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-4)


# ---------------------------------------------------------------------------
# 2. Pallas Eval3D camera & custom ray gradients + _compute_cam_grad=False
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_PALLAS, reason="Pallas GPU required")
def test_pallas_eval3d_camera_and_ray_grads():
    W, H, ts = 16, 16, 8
    tw, th = W // ts, H // ts
    means, quats, scales, opacities, colors, viewmats, Ks = _make_scene(seed=4, N=12, C=1, W=W, H=H)
    bgs = jnp.array([[0.2, 0.3, 0.4]], dtype=jnp.float32)

    with backend_override("jax"):
        radii, means2d, depths, _, _ = project_3dgut(
            means, quats, scales, opacities, Cameras(viewmats, Ks, W, H)
        )
        _, isect_ids, flatten_ids = intersect_tiles(means2d, radii, depths, ts, tw, th)
        offsets = encode_tile_offsets(isect_ids, 1, tw, th)
    opas_cn = jnp.broadcast_to(opacities[None], (1, means.shape[0]))

    def pinhole_loss(m, q, s, c, o, vm, k, bg):
        rgb, alp, _, _, nrm = rasterize_3dgut(
            m,
            q,
            s,
            c,
            o,
            Cameras(vm, k, W, H),
            ts,
            offsets,
            flatten_ids,
            backgrounds=bg,
            use_hit_distance=True,
            return_normals=True,
            _compute_cam_grad=True,
        )
        return jnp.sum(rgb**2) + 0.5 * jnp.sum(alp**2) + 0.3 * jnp.sum(nrm**2)

    with backend_override("jax"):
        grads_jax = jax.grad(pinhole_loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(
            means, quats, scales, colors, opas_cn, viewmats, Ks, bgs
        )
    with backend_override("pallas"):
        grads_pal = jax.grad(pinhole_loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(
            means, quats, scales, colors, opas_cn, viewmats, Ks, bgs
        )

    assert float(jnp.max(jnp.abs(grads_pal[5]))) > 1e-4, "viewmats grad must be non-zero"
    assert float(jnp.max(jnp.abs(grads_pal[6]))) > 1e-6, "Ks grad must be non-zero"

    # Non-rotation grads match Pure JAX directly; rotation SO(3) tangent matches viewmat_to_pose7
    for idx in (0, 1, 2, 3, 4, 6, 7):
        np.testing.assert_allclose(grads_pal[idx], grads_jax[idx], rtol=2e-2, atol=2e-3)
    np.testing.assert_allclose(grads_pal[5][:, :3, 3], grads_jax[5][:, :3, 3], rtol=2e-2, atol=2e-3)
    gR_pal = grads_pal[5][0, :3, :3]
    gR_skew = 0.5 * (gR_pal - gR_pal.T)
    np.testing.assert_allclose(gR_skew, grads_jax[5][0, :3, :3], rtol=2e-2, atol=2e-3)

    if _HAS_CUTE:
        with backend_override("cute"):
            grads_cute = jax.grad(pinhole_loss, argnums=(0, 1, 2, 3, 4, 5, 6, 7))(
                means, quats, scales, colors, opas_cn, viewmats, Ks, bgs
            )
        for g_pal, g_cute in zip(grads_pal, grads_cute, strict=True):
            np.testing.assert_allclose(g_pal, g_cute, rtol=1e-2, atol=1e-3)

    # Custom rays gradient path (pinhole_inline=False)
    yy, xx = jnp.meshgrid(
        jnp.arange(H, dtype=jnp.float32) + 0.5,
        jnp.arange(W, dtype=jnp.float32) + 0.5,
        indexing="ij",
    )
    fx, fy, cx, cy = Ks[0, 0, 0], Ks[0, 1, 1], Ks[0, 0, 2], Ks[0, 1, 2]
    rd = jnp.stack([(xx - cx) / fx, (yy - cy) / fy, jnp.ones_like(xx)], axis=-1)
    rd = rd / jnp.linalg.norm(rd, axis=-1, keepdims=True)
    ro = jnp.zeros_like(rd)
    rays = jnp.concatenate([ro, rd], axis=-1)[None]

    def rays_loss(r):
        rgb, alp, _, _, _ = rasterize_3dgut(
            means,
            quats,
            scales,
            colors,
            opas_cn,
            Cameras(viewmats, Ks, W, H, rays=r),
            ts,
            offsets,
            flatten_ids,
            _compute_cam_grad=False,
        )
        return jnp.sum(rgb**2) + jnp.sum(alp**2)

    with backend_override("jax"):
        gr_ref = jax.grad(rays_loss)(rays)
    with backend_override("pallas"):
        gr_pal = jax.grad(rays_loss)(rays)

    assert float(jnp.max(jnp.abs(gr_pal))) > 1e-4
    np.testing.assert_allclose(gr_pal, gr_ref, rtol=2e-2, atol=2e-3)

    # _compute_cam_grad=False must zero camera grads across backends
    def no_cam_grad_loss(vm, k):
        rgb, _, _, _, _ = rasterize_3dgut(
            means,
            quats,
            scales,
            colors,
            opas_cn,
            Cameras(vm, k, W, H),
            ts,
            offsets,
            flatten_ids,
            _compute_cam_grad=False,
        )
        return jnp.sum(rgb)

    for bk in ("jax", "pallas", *(["cute"] if _HAS_CUTE else [])):
        with backend_override(bk):
            g_vm, g_k = jax.grad(no_cam_grad_loss, argnums=(0, 1))(viewmats, Ks)
        np.testing.assert_allclose(g_vm, 0.0, atol=0.0)
        np.testing.assert_allclose(g_k, 0.0, atol=0.0)


# ---------------------------------------------------------------------------
# 3. CuTe non-power-of-2 tile_size (6, 10, 12) tail-warp backward parity
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUTE, reason="CuTe GPU required")
@pytest.mark.parametrize("tile_size", [6, 10, 12])
def test_cute_non_pow2_tile_size_3dgs_2dgs_eval3d(tile_size: int):
    W, H = tile_size * 2, tile_size * 2
    tw, th = 2, 2
    means, quats, scales, opacities, colors, viewmats, Ks = _make_scene(seed=5, N=18, C=1, W=W, H=H)

    # 3DGS
    with backend_override("jax"):
        rad, m2d, dep, con, comp = project_3dgs(
            means, None, quats, scales, viewmats, Ks, W, H, calc_compensations=True
        )
        _, isect_ids, fids = intersect_tiles(m2d, rad, dep, tile_size, tw, th)
        offs = encode_tile_offsets(isect_ids, 1, tw, th)
    opas_cn = jnp.broadcast_to(opacities[None], (1, means.shape[0])) * comp

    def loss_3d(xy, cn, col, op):
        rgb, alp = rasterize_3dgs(xy, cn, col, op, W, H, tile_size, offs, fids)
        return jnp.sum(rgb**2) + 0.3 * jnp.sum(alp**2)

    with backend_override("jax"):
        g3_ref = jax.grad(loss_3d, argnums=(0, 1, 2, 3))(m2d, con, colors, opas_cn)
    with backend_override("cute"):
        g3_got = jax.grad(loss_3d, argnums=(0, 1, 2, 3))(m2d, con, colors, opas_cn)
    for got, ref in zip(g3_got, g3_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-3)

    # 2DGS
    with backend_override("jax"):
        rad2, m2d2, dep2, rt2, nor2 = project_2dgs(means, quats, scales, viewmats, Ks, W, H)
        _, isect_ids2, fids2 = intersect_tiles(m2d2, rad2, dep2, tile_size, tw, th)
        offs2 = encode_tile_offsets(isect_ids2, 1, tw, th)
    opas2 = jnp.broadcast_to(opacities[None], (1, means.shape[0]))
    dens = jnp.zeros_like(m2d2)

    def loss_2d(xy, rt, col, op, nr, dn):
        rgb, alp, rnrm, rdist, _ = rasterize_2dgs(
            xy, rt, col, op, nr, dn, W, H, tile_size, offs2, fids2, distloss=True
        )
        return (
            jnp.sum(rgb**2) + 0.2 * jnp.sum(alp**2) + 0.1 * jnp.sum(rnrm**2) + 0.1 * jnp.sum(rdist)
        )

    with backend_override("jax"):
        g2_ref = jax.grad(loss_2d, argnums=(0, 1, 2, 3, 4, 5))(m2d2, rt2, colors, opas2, nor2, dens)
    with backend_override("cute"):
        g2_got = jax.grad(loss_2d, argnums=(0, 1, 2, 3, 4, 5))(m2d2, rt2, colors, opas2, nor2, dens)
    for got, ref in zip(g2_got, g2_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)

    # Eval3D
    def loss_e3(m, q, s, col, op):
        cameras = Cameras(viewmats, Ks, W, H)
        rgb, alp, _, _, _ = rasterize_3dgut(m, q, s, col, op, cameras, tile_size, offs, fids)
        return jnp.sum(rgb**2) + 0.2 * jnp.sum(alp**2)

    with backend_override("jax"):
        ge_ref = jax.grad(loss_e3, argnums=(0, 1, 2, 3, 4))(means, quats, scales, colors, opas2)
    with backend_override("cute"):
        ge_got = jax.grad(loss_e3, argnums=(0, 1, 2, 3, 4))(means, quats, scales, colors, opas2)
    for got, ref in zip(ge_got, ge_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)


# ---------------------------------------------------------------------------
# 4. Pallas 3DGS AoS consistency & zero-size image guards across kernels
# ---------------------------------------------------------------------------


def test_pallas_aos_consistency_and_zero_size_guards():
    W, H, ts = 16, 16, 8
    tw, th = 2, 2
    means, quats, scales, opacities, colors, viewmats, Ks = _make_scene(seed=6, N=20, C=1, W=W, H=H)
    with backend_override("jax"):
        rad, m2d, dep, con, comp = project_3dgs(
            means, None, quats, scales, viewmats, Ks, W, H, calc_compensations=True
        )
        _, isect_ids, fids = intersect_tiles(m2d, rad, dep, ts, tw, th)
        offs = encode_tile_offsets(isect_ids, 1, tw, th)
    opas_cn = jnp.broadcast_to(opacities[None], (1, means.shape[0])) * comp

    def loss_fn(xy, cn, col, op):
        rgb, alp = rasterize_3dgs(xy, cn, col, op, W, H, ts, offs, fids)
        return jnp.sum(rgb**2) + jnp.sum(alp**2)

    if _HAS_PALLAS:
        with backend_override("jax"):
            g_ref = jax.grad(loss_fn, argnums=(0, 1, 2, 3))(m2d, con, colors, opas_cn)
        with backend_override("pallas"):
            for _ in range(3):
                g_pal = jax.grad(loss_fn, argnums=(0, 1, 2, 3))(m2d, con, colors, opas_cn)
                for got, ref in zip(g_pal, g_ref, strict=True):
                    np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-3)

    # Zero-size image guards
    zero_offs = jnp.zeros((1, 0, 0), dtype=jnp.int32)
    zero_fids = jnp.zeros((0,), dtype=jnp.int32)
    for bk in [b for b, ok in (("cute", _HAS_CUTE), ("pallas", _HAS_PALLAS)) if ok]:
        with backend_override(bk):
            rgb0, alp0 = rasterize_3dgs(m2d, con, colors, opas_cn, 0, 0, 8, zero_offs, zero_fids)
            assert rgb0.shape == (1, 0, 0, 3) and alp0.shape == (1, 0, 0, 1)

            rt0 = jnp.zeros((1, means.shape[0], 3, 3), dtype=jnp.float32)
            nr0 = jnp.zeros((1, means.shape[0], 3), dtype=jnp.float32)
            r2, a2, *_ = rasterize_2dgs(
                m2d, rt0, colors, opas_cn, nr0, jnp.zeros_like(m2d), 0, 0, 8, zero_offs, zero_fids
            )
            assert r2.shape == (1, 0, 0, 3) and a2.shape == (1, 0, 0, 1)

            cameras = Cameras(viewmats, Ks, 0, 0)
            e3_args = (means, quats, scales, colors, opas_cn, cameras, 8, zero_offs, zero_fids)
            re, ae, last0, cnt0, nor0 = rasterize_3dgut(
                *e3_args,
                return_last_ids=True,
                return_sample_counts=True,
                return_normals=True,
            )
            assert re.shape == (1, 0, 0, 3) and ae.shape == (1, 0, 0, 1)
            assert last0.shape == cnt0.shape == (1, 0, 0) and nor0.shape == (1, 0, 0, 3)
            assert last0.dtype == cnt0.dtype == jnp.int32

    if _HAS_CUTE:
        from splatax.losses import fused_l1_ssim_loss

        empty_img = jnp.zeros((1, 0, 0, 3), dtype=jnp.float32)
        with backend_override("cute"):
            val, g_img = jax.value_and_grad(fused_l1_ssim_loss)(empty_img, empty_img)
        assert float(val) == 0.0
        assert g_img.shape == (1, 0, 0, 3)


# ---------------------------------------------------------------------------
# 5. Projections: shared Ks=(1, 3, 3), NaN opacity culling
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUTE, reason="CuTe GPU required")
def test_projection_shared_ks_and_nan_opacity():
    W, H = 32, 32
    means, quats, scales, opacities, _, viewmats, Ks_full = _make_scene(seed=7, N=16, C=2, W=W, H=H)
    Ks_shared = Ks_full[:1]

    with backend_override("jax"):
        ref_3d = project_3dgs(means, None, quats, scales, viewmats, Ks_shared, W, H)
    with backend_override("cute"):
        got_3d = project_3dgs(means, None, quats, scales, viewmats, Ks_shared, W, H)
    np.testing.assert_allclose(got_3d[1], ref_3d[1], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got_3d[3], ref_3d[3], rtol=1e-4, atol=1e-4)

    with backend_override("jax"):
        ref_2d = project_2dgs(means, quats, scales, viewmats, Ks_shared, W, H)
    with backend_override("cute"):
        got_2d = project_2dgs(means, quats, scales, viewmats, Ks_shared, W, H)
    np.testing.assert_allclose(got_2d[1], ref_2d[1], rtol=1e-4, atol=1e-4)

    means_b = jnp.stack([means, means], axis=0)
    quats_b = jnp.stack([quats, quats], axis=0)
    scales_b = jnp.stack([scales, scales], axis=0)
    vm_b = jnp.stack([viewmats, viewmats], axis=0)
    cameras_b = Cameras(vm_b, Ks_shared, W, H)
    with backend_override("jax"):
        ref_ut = project_3dgut(means_b, quats_b, scales_b, opacities, cameras_b)
    for bk in ["cute", *(["pallas"] if _HAS_PALLAS else [])]:
        with backend_override(bk):
            got_ut = project_3dgut(means_b, quats_b, scales_b, opacities, cameras_b)
        np.testing.assert_allclose(got_ut[1], ref_ut[1], rtol=1e-3, atol=1e-3)

    opas_nan = opacities.at[0].set(jnp.nan)
    for model in ("pinhole", "fisheye"):
        cameras = Cameras(viewmats, Ks_full, W, H, model=model)
        with backend_override("cute"):
            radii, *_ = project_3dgut(means, quats, scales, opas_nan, cameras)
        assert jnp.all(radii[:, 0] == 0) and jnp.any(radii[:, 1:] > 0)


# ---------------------------------------------------------------------------
# 6. intersect_tiles: negative depth order, power-of-2 bucket, max_isects clamping
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("backend", ["cute", "pallas"])
def test_isect_tiles_negative_depth_and_bounds(backend: str):
    if backend == "cute" and not _HAS_CUTE:
        pytest.skip("CuTe GPU required")
    if backend == "pallas" and not _HAS_PALLAS:
        pytest.skip("Pallas GPU required")

    m2d = jnp.array([[[4.0, 4.0]] * 6], dtype=jnp.float32)
    rad = jnp.array([[[2, 2]] * 6], dtype=jnp.int32)
    dep = jnp.array([[-3.5, 2.0, -0.25, -10.0, 0.5, -1.0]], dtype=jnp.float32)
    expected_order = np.argsort(np.asarray(dep[0]))

    with backend_override(backend):
        _, _, fids = intersect_tiles(m2d, rad, dep, 8, 2, 2, sort=True)
    np.testing.assert_array_equal(np.asarray(fids), expected_order)

    with backend_override(backend):
        tpg0, ids0, fids0 = intersect_tiles(m2d, rad, dep, 8, 2, 2, max_isects=0)
    assert ids0.shape == (0,) and fids0.shape == (0,) and tpg0.shape == (1, 6)

    with backend_override(backend):
        _, ids_cap, _fids_cap, pc_cap = intersect_tiles(
            m2d, rad, dep, 8, 2, 2, max_isects=3, _return_pair_count=True
        )
        offs_cap = encode_tile_offsets(ids_cap, 1, 2, 2, _pair_count=pc_cap)
    assert int(pc_cap[0]) == 3
    assert int(jnp.max(offs_cap)) <= 3

    m2d_16 = jnp.full((1, 16, 2), 4.0, dtype=jnp.float32)
    rad_16 = jnp.full((1, 16, 2), 2, dtype=jnp.int32)
    dep_16 = jnp.linspace(5.0, 1.0, 16, dtype=jnp.float32)[None]
    with backend_override(backend):
        _, ids_16, fids_16 = intersect_tiles(m2d_16, rad_16, dep_16, 8, 2, 2, sort=True)
    np.testing.assert_array_equal(np.asarray(fids_16), np.arange(15, -1, -1))
    assert ids_16.shape == (16,)


def _knife_edge_gaussians(
    edge: str, end: str, bases: int, steps: int, tile_size: int, *, min_offset: float = 0.0
):
    """Ellipses whose AccuTile range changes by one tile within a run of consecutive floats.

    Each of the ``bases`` ellipses is repeated ``steps`` times, with its mean stepping
    through consecutive float32 values around the point where one end of its chord on a
    tile line (the image edge it crosses, or an interior line) lies on a crossing tile line.
    """
    rng = np.random.default_rng(0)
    s_u, s_v = rng.uniform(4.0, 25.0, bases), rng.uniform(25.0, 90.0, bases)
    ang = rng.uniform(-0.3, 0.3, bases)
    cos, sin = np.cos(ang), np.sin(ang)
    cuu = cos * cos * s_u * s_u + sin * sin * s_v * s_v
    cuv = cos * sin * (s_u * s_u - s_v * s_v)
    cvv = sin * sin * s_u * s_u + cos * cos * s_v * s_v
    det = cuu * cvv - cuv * cuv
    a, b, c = (x.astype(np.float32) for x in (cvv / det, -cuv / det, cuu / det))
    opac = rng.uniform(0.3, 1.0, bases).astype(np.float32)
    lo, hi = (300.0, 700.0) if edge == "interior" else (-12.0, -1.0)
    mean_u = rng.uniform(lo, hi, bases).astype(np.float32)
    a64, b64, c64, pu = (x.astype(np.float64) for x in (a, b, c, mean_u - np.float32(0.5)))
    line = (np.floor(pu / tile_size) + 1.0) * tile_size if edge == "interior" else 0.0
    t = np.minimum(GAUSSIAN_EXTEND**2, 2.0 * np.log(opac.astype(np.float64) / ALPHA_THRESHOLD))
    root = np.sqrt(np.maximum((b64 * b64 - a64 * c64) * (line - pu) ** 2 + t * c64, 0.0))
    chord_end = (-b64 * (line - pu) + (root if end == "max" else -root)) / c64
    target_line = tile_size * rng.integers(20, 40, bases) + (min_offset if end == "min" else 0.0)
    mean_v0 = (target_line - chord_end + 0.5).astype(np.float32)
    offsets = np.arange(-(steps // 2), steps - steps // 2, dtype=np.int32)
    mean_v = (mean_v0.view(np.int32)[:, None] + offsets).view(np.float32).reshape(-1)
    means2d, conics = np.stack([np.repeat(mean_u, steps), mean_v], -1), np.stack([a, b, c], -1)
    if edge == "top":  # the same ellipses with x and y swapped
        means2d, conics = means2d[:, ::-1], conics[:, ::-1]
    return means2d, np.repeat(conics, steps, 0), np.repeat(opac, steps)


@pytest.mark.parametrize("backend", ["cute", "pallas"])
def test_isect_tiles_accutile_emits_the_counted_pairs_at_tile_boundaries(backend: str):
    """One kernel counts each Gaussian's tiles to size its slots, another fills them.

    Where the second finds one tile fewer, a slot stays unwritten and the rasterizers
    read a stale Gaussian id from it; one tile more overruns the next Gaussian's slots.
    """
    if backend == "cute" and not _HAS_CUTE:
        pytest.skip("CuTe GPU required")
    if backend == "pallas" and not _HAS_PALLAS:
        pytest.skip("Pallas GPU required")

    bases, steps = 256, 64
    n = bases * steps
    min_offset = 0.0
    if backend == "pallas":
        from splatax._src.kernel_utils import _accutile_tsm1

        min_offset = _accutile_tsm1(16)
    for coalesced in [False, True] if backend == "cute" else [None]:
        for edge in ("left", "top", "interior"):
            for end in ("min", "max"):
                means2d, conics, opac = _knife_edge_gaussians(
                    edge, end, bases, steps, 16, min_offset=min_offset
                )
                with backend_override(backend):
                    counts, _, fids, pair_count = intersect_tiles(
                        jnp.asarray(means2d)[None],
                        jnp.full((1, n, 2), 5, dtype=jnp.int32),
                        jnp.linspace(1.0, 2.0, n, dtype=jnp.float32)[None],
                        16,
                        64,
                        64,
                        conics=jnp.asarray(conics)[None],
                        opacities=jnp.asarray(opac)[None],
                        max_isects=1 << 22,
                        _skip_tail=True,
                        _return_pair_count=True,
                        _coalesced_emit=coalesced,
                    )
                case = f"{edge} edge, chord {end}, coalesced={coalesced}"
                counts = np.asarray(counts).reshape(bases, steps)
                # The sweeps only test anything if the tile range does change inside them.
                assert (counts.min(axis=1) != counts.max(axis=1)).mean() > 0.5, case
                fids = np.asarray(fids)[: int(pair_count[0])]
                assert fids.size == counts.sum() and fids.min() >= 0 and fids.max() < n, case
                np.testing.assert_array_equal(
                    np.bincount(fids, minlength=n).reshape(bases, steps), counts, err_msg=case
                )


# ---------------------------------------------------------------------------
# 7. CuTe inference_fused: tile_size=4 batch loop, N=0, near_plane=0/tz=0
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUTE, reason="CuTe GPU required")
def test_inference_fused_small_tile_empty_and_zero_tz():
    from splatax._src.cute._inference_proj import infer_proj_sh_cute
    from splatax._src.cute.inference_fused import (
        infer_rasterize_macro16_cute,
        infer_rasterize_rgbt_f16_cute,
    )

    W, H, ts = 16, 16, 4
    tw, th = W // ts, H // ts
    means, quats, scales, opacities, colors, viewmats, Ks = _make_scene(seed=8, N=48, C=1, W=W, H=H)

    with backend_override("jax"):
        rad, m2d, dep, con, comp = project_3dgs(
            means, None, quats, scales, viewmats, Ks, W, H, calc_compensations=True
        )
        _, isect_ids, fids = intersect_tiles(m2d, rad, dep, ts, tw, th)
        offs = encode_tile_offsets(isect_ids, 1, tw, th)
        opas_cn = jnp.broadcast_to(opacities[None], (1, means.shape[0])) * comp
        rgb_ref, alp_ref = rasterize_3dgs(m2d, con, colors, opas_cn, W, H, ts, offs, fids)

    rgbt_got = infer_rasterize_rgbt_f16_cute(
        m2d, con, colors, opas_cn, W, H, ts, offs, fids
    ).astype(jnp.float32)
    np.testing.assert_allclose(rgbt_got[..., :3], rgb_ref, rtol=2e-2, atol=1e-2)
    np.testing.assert_allclose(1.0 - rgbt_got[..., 3:4], alp_ref, rtol=2e-2, atol=1e-2)

    # Empty scene N=0
    z_m2d = jnp.zeros((1, 0, 2), dtype=jnp.float32)
    z_con = jnp.zeros((1, 0, 3), dtype=jnp.float32)
    z_col = jnp.zeros((1, 0, 3), dtype=jnp.float32)
    z_opa = jnp.zeros((1, 0), dtype=jnp.float32)
    z_off = jnp.zeros((1, 2, 2), dtype=jnp.int32)
    z_fid = jnp.zeros((0,), dtype=jnp.int32)
    rgbt_empty = infer_rasterize_rgbt_f16_cute(z_m2d, z_con, z_col, z_opa, 16, 16, 8, z_off, z_fid)
    assert rgbt_empty.shape == (1, 16, 16, 4)
    assert float(jnp.max(jnp.abs(rgbt_empty[..., :3]))) == 0.0
    np.testing.assert_allclose(rgbt_empty[..., 3], 1.0, atol=1e-3)

    rgbt_m_empty = infer_rasterize_macro16_cute(
        z_m2d, z_con, z_col, z_opa, 16, 16, jnp.zeros((1, 1, 1), dtype=jnp.int32), z_fid
    )
    assert rgbt_m_empty.shape == (1, 16, 16, 4)
    assert float(jnp.max(jnp.abs(rgbt_m_empty[..., :3]))) == 0.0

    # near_plane=0.0 with tz=0.0 must not produce NaN/Inf in infer_proj_sh_cute
    means_tz0 = means.at[0].set(jnp.array([0.0, 0.0, 0.0], dtype=jnp.float32))
    means_planar = jnp.transpose(means_tz0, (1, 0)).astype(jnp.float32)  # [3, N]
    qso_packed = jnp.concatenate([quats, scales, opacities[:, None]], axis=-1).astype(jnp.float16)
    cols_packed = colors[0].astype(jnp.float16)  # [N, 3] color_mode=0 (RGB)
    rad_p, m2d_p, _dep_p, con_p, _opa_p, _col_p = infer_proj_sh_cute(
        means_planar,
        qso_packed,
        cols_packed,
        viewmats[0],
        Ks[0],
        W,
        H,
        scene_sh_degree=0,
        eff_sh_degree=-1,
        color_mode=0,
        near_plane=0.0,
    )
    assert jnp.all(jnp.isfinite(m2d_p))
    assert jnp.all(jnp.isfinite(con_p))
    assert jnp.all(rad_p[:, 0] == 0)


# ---------------------------------------------------------------------------
# 8. CuTe LiDAR bugfixes: masked/invalid ray g_bg, negative depths, clamped pair_count, wrap
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUTE, reason="CuTe GPU required")
def test_lidar_bugfixes():
    lidar = _make_lidar()
    n_az, n_el = lidar.tiling.n_bins_azimuth, lidar.tiling.n_bins_elevation
    rng = np.random.default_rng(9)
    N = 14
    means = jnp.asarray(rng.uniform([3.5, -1.0, -0.6], [6.5, 1.0, 0.6], (N, 3)), dtype=jnp.float32)
    quats = jnp.asarray(rng.normal(size=(N, 4)), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jnp.asarray(rng.uniform(0.15, 0.35, (N, 3)), dtype=jnp.float32)
    opacities = jnp.asarray(rng.uniform(0.3, 0.8, (N,)), dtype=jnp.float32)
    colors = jnp.asarray(rng.uniform(0.1, 0.9, (1, N, 3)), dtype=jnp.float32)
    cameras = Cameras.from_lidar(jnp.eye(4, dtype=jnp.float32)[None], lidar)
    bgs = jnp.array([[0.25, 0.5, 0.75]], dtype=jnp.float32)

    with backend_override("jax"):
        rad, m2d, dep, _, _ = project_3dgut(means, quats, scales, opacities, cameras)
        tpg_jax, ids_jax, fids_jax = intersect_tiles_lidar(lidar, m2d, rad, dep)
        offs = encode_tile_offsets(ids_jax, 1, n_az, n_el)

    with backend_override("cute"):
        tpg_cute, _ids_cute, _fids_cute = intersect_tiles_lidar(lidar, m2d, rad, dep)
    np.testing.assert_array_equal(np.asarray(tpg_cute), np.asarray(tpg_jax))

    # Partially masked tiles -> g_bg MUST include masked tiles (matching forward & Pure JAX)
    masks = jnp.ones((1, n_el, n_az), dtype=jnp.bool_).at[0, 0, :].set(False)
    opas_cn = jnp.broadcast_to(opacities[None], (1, N))

    def lidar_loss(m, c, bg):
        rgb, alp, _, _, _ = rasterize_3dgut(
            m, quats, scales, c, opas_cn, cameras, 16, offs, fids_jax, backgrounds=bg, masks=masks
        )
        return jnp.sum(rgb**2) + 0.2 * jnp.sum(alp**2)

    with backend_override("jax"):
        g_ref = jax.grad(lidar_loss, argnums=(0, 1, 2))(means, colors, bgs)
    with backend_override("cute"):
        g_cute = jax.grad(lidar_loss, argnums=(0, 1, 2))(means, colors, bgs)
    for got, ref in zip(g_cute, g_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=2e-2, atol=2e-3)

    # Negative depth sort + max_isects=0 + clamped pair_count OOB safety
    neg_dep = jnp.array([[-4.0, 1.0, -0.5, -2.0] + [3.0] * (N - 4)], dtype=jnp.float32)
    with backend_override("jax"):
        _, _, f_neg_ref = intersect_tiles_lidar(lidar, m2d, rad, neg_dep, sort=True)
    with backend_override("cute"):
        _, _, f_neg_cute = intersect_tiles_lidar(lidar, m2d, rad, neg_dep, sort=True)
        _, ids_zero, fids_zero = intersect_tiles_lidar(lidar, m2d, rad, dep, max_isects=0)
        _, ids_cap, fids_cap, pc_cap = intersect_tiles_lidar(
            lidar, m2d, rad, dep, max_isects=4, _return_pair_count=True
        )
        offs_cap = encode_tile_offsets(ids_cap, 1, n_az, n_el, _pair_count=pc_cap)
        rgb_cap, *_ = rasterize_3dgut(
            means,
            quats,
            scales,
            colors,
            opas_cn,
            cameras,
            16,
            offs_cap,
            fids_cap,
            _pair_count=pc_cap,
        )
    np.testing.assert_array_equal(np.asarray(f_neg_cute), np.asarray(f_neg_ref))
    assert ids_zero.shape == (0,) and fids_zero.shape == (0,)
    assert int(pc_cap[0]) <= 4
    assert jnp.all(jnp.isfinite(rgb_cap))

    # Elevation top-margin wrap-around: Gaussian slightly above fov_vert_rad.start with large ry
    scale = ANGLE_TO_PIXEL_SCALING_FACTOR
    el_above = (float(lidar.fov_vert_rad.start) + 0.05) * scale
    az_mid = float(lidar.fov_horiz_rad.start) * scale
    m2d_top = jnp.array([[[az_mid, el_above]]], dtype=jnp.float32)
    rad_top = jnp.array([[[int(0.5 * scale), int(0.15 * scale)]]], dtype=jnp.int32)
    dep_top = jnp.array([[2.0]], dtype=jnp.float32)
    with backend_override("jax"):
        tpg_top_jax, _, _ = intersect_tiles_lidar(lidar, m2d_top, rad_top, dep_top)
    with backend_override("cute"):
        tpg_top_cute, _, _ = intersect_tiles_lidar(lidar, m2d_top, rad_top, dep_top)
    assert int(tpg_top_cute[0, 0]) > 0
    np.testing.assert_array_equal(np.asarray(tpg_top_cute), np.asarray(tpg_top_jax))


# ---------------------------------------------------------------------------
# 9. CuTe Sparse bugfixes: shared bg/masks, M=0/AT=0, duplicate pixels, negative depth, jit guard
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUTE, reason="CuTe GPU required")
def test_sparse_bugfixes():
    W, H, ts = 16, 16, 8
    C = 2
    means, quats, scales, opacities, colors, viewmats, Ks = _make_scene(
        seed=10, N=18, C=C, W=W, H=H
    )
    with backend_override("jax"):
        p = ops.project_3dgs(means, quats, scales, Cameras(viewmats, Ks, W, H), antialiased=True)
    opas_cn = opacities * p.compensations
    projected = p.means2d, p.radii, p.depths

    pixels = jnp.array([[2, 3], [5, 11], [10, 4], [12, 13]], dtype=jnp.int32)
    pix_imgs = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    subset = ops.PixelSubset.create(pixels, pix_imgs, C, W, H, tile_size=ts)
    with backend_override("cute"):
        tiles = ops.intersect_tiles_sparse(*projected, subset)

    # Shared backgrounds (1, 3) and shared masks (1, th, tw) across C=2 images
    bg_shared = jnp.array([[0.2, 0.4, 0.6]], dtype=jnp.float32)
    mask_shared = jnp.array([[[True, False], [True, True]]], dtype=jnp.bool_)

    def sparse_loss(xy, cn, col, op, bg):
        rgb, alp = ops.rasterize_3dgs(xy, cn, col, op, tiles, background=bg, tile_mask=mask_shared)
        return jnp.sum(rgb**2) + 0.3 * jnp.sum(alp**2)

    args = p.means2d, p.conics, colors, opas_cn
    with backend_override("jax"):
        gs_ref = jax.grad(sparse_loss, argnums=(0, 1, 2, 3, 4))(*args, bg_shared)
    with backend_override("cute"):
        gs_cute = jax.grad(sparse_loss, argnums=(0, 1, 2, 3, 4))(*args, bg_shared)
    for got, ref in zip(gs_cute, gs_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-3)

    # M=0 empty Gaussians & AT=0 empty active tiles safety across sparse rasterize & contrib queries
    z_args = jnp.zeros((C, 0, 2)), jnp.zeros((C, 0, 3))
    z_col, z_opa = jnp.zeros((C, 0, 3)), jnp.zeros((C, 0))
    z_radii, z_depths = jnp.zeros((C, 0, 2), dtype=jnp.int32), jnp.zeros((C, 0))
    with backend_override("cute"):
        z_tiles = ops.intersect_tiles_sparse(z_args[0], z_radii, z_depths, subset)
        assert z_tiles.gaussian_ids.shape == (0,) and not jnp.any(z_tiles.offsets)
        r0, a0 = ops.rasterize_3dgs(*z_args, z_col, z_opa, z_tiles, background=bg_shared)
        assert r0.shape == (4, 3) and a0.shape == (4, 1)
        np.testing.assert_allclose(r0, jnp.broadcast_to(bg_shared, (4, 3)), atol=1e-5)

        no_pixels = subset.replace(
            tile_ids=jnp.zeros((0,), dtype=jnp.int32),
            pixel_masks=jnp.zeros((0, subset.pixel_masks.shape[-1]), subset.pixel_masks.dtype),
            last_pixels=jnp.zeros((0,), dtype=jnp.int32),
        )
        no_tiles = z_tiles.replace(offsets=jnp.zeros((1,), dtype=jnp.int32), pixels=no_pixels)
        r_at0, _a_at0 = ops.rasterize_3dgs(*args, no_tiles)
        assert r_at0.shape == (4, 3) and float(jnp.max(jnp.abs(r_at0))) == 0.0

        z_dense = ops.intersect_tiles(z_args[0], z_radii, z_depths, W, H, tile_size=ts)
        for tiles_of, shape in ((z_dense, (C, H, W)), (z_tiles, (4,))):
            counts, alphas = ops.count_contributing(*z_args, z_opa, tiles_of)
            assert counts.shape == shape and alphas.shape == shape
            ids, weights = ops.contributing_gaussians(*z_args, z_opa, tiles_of)
            assert ids.shape == (*shape, 0) and weights.shape == (*shape, 0)
            ids, weights = ops.top_contributing_gaussians(*z_args, z_opa, tiles_of, 3)
            assert ids.shape == (*shape, 3) and weights.shape == (*shape, 3)

    # Duplicate sparse pixels must be deterministic & match Pure JAX (no uninitialized SMEM)
    dup_pixels = jnp.array([[3, 4], [3, 4], [1, 2]], dtype=jnp.int32)
    dup_imgs = jnp.array([0, 0, 0], dtype=jnp.int32)
    dup_subset = ops.PixelSubset.create(dup_pixels, dup_imgs, C, W, H, tile_size=ts)
    with backend_override("jax"):
        dup_tiles = ops.intersect_tiles_sparse(*projected, dup_subset)
        dup_ref = ops.rasterize_3dgs(*args, dup_tiles)
    with backend_override("cute"):
        dup_cute = ops.rasterize_3dgs(*args, dup_tiles)
    for got, ref in zip(dup_cute, dup_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-3, atol=1e-3)

    # intersect_tiles_sparse: negative depths + max_intersections=0 + max_intersections < total
    args_n = (
        jnp.array([[[4.0, 4.0]] * 4], dtype=jnp.float32),
        jnp.array([[[2, 2]] * 4], dtype=jnp.int32),
        jnp.array([[-1.0, -5.0, 2.0, -0.5]], dtype=jnp.float32),
        ops.PixelSubset.create(jnp.array([[4, 4]]), jnp.array([0]), 1, W, H, tile_size=ts),
    )
    with backend_override("cute"):
        neg = ops.intersect_tiles_sparse(*args_n)
        zero = ops.intersect_tiles_sparse(*args_n, max_intersections=0)
        cap = ops.intersect_tiles_sparse(*args_n, max_intersections=2)
    np.testing.assert_array_equal(np.asarray(neg.gaussian_ids), np.array([1, 0, 3, 2]))
    assert zero.gaussian_ids.shape == (0,) and int(zero.offsets[-1]) == 0
    assert cap.gaussian_ids.shape == (2,) and int(cap.offsets[-1]) <= 2

    # contributions_3dgs inside jax.jit raises clean ValueError
    with backend_override("cute"):
        dense = ops.intersect_tiles(*projected, W, H, tile_size=ts)
        with pytest.raises(ValueError, match="cannot be traced"):
            jax.jit(lambda t: ops.contributions_3dgs(p.means2d, p.conics, opas_cn, dense, t, 0, 1))(
                jnp.ones((C, H, W), dtype=jnp.float32)
            )


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cute", marks=pytest.mark.cute),
        pytest.param("pallas", marks=pytest.mark.pallas),
    ],
)
def test_contributions_of_a_huge_range(backend: str):
    """A huge range must not wrap the kernels' int32 offsets ``range * tile_size**2``."""
    W, H = 32, 32
    means, quats, scales, opacities, _, viewmats, Ks = _make_scene(seed=11, W=W, H=H)
    trans = jnp.ones((1, H, W), dtype=jnp.float32)
    cameras = Cameras(viewmats, Ks, W, H)
    with backend_override("jax"):
        p3 = ops.project_3dgs(means, quats, scales, cameras)
        tiles3 = ops.intersect_tiles(p3.means2d, p3.radii, p3.depths, W, H)
        p2 = ops.project_2dgs(means, quats, scales, cameras)
        tiles2 = ops.intersect_tiles(p2.means2d, p2.radii, p2.depths, W, H)

    def run(be: str, start: int, end: int):
        args3 = p3.means2d, p3.conics, opacities[None], tiles3
        args2 = p2.means2d, p2.ray_transforms, opacities[None], tiles2
        with backend_override(be):
            out3 = ops.contributions_3dgs(*args3, trans, start, end)
            out2 = ops.contributions_2dgs(*args2, trans, start, end)
        return [np.asarray(x) for x in (*out3, *out2)]

    # With 24 Gaussians every tile fits in batch 0, so [0, 1) covers all intersections.
    want = run("jax", 0, 1)
    assert want[0].size > 0 and want[3].size > 0
    # In int32, 2**30 * 16**2 wrapped to 0 and (2**23 + 1) * 16**2 to a negative offset, both
    # giving empty output, and 10**10 did not fit the CuTe kernel's Int32 range argument.
    for end in (2**30, 2**23 + 1, 10**10):
        for got, ref in zip(run(backend, 0, end), want, strict=True):
            np.testing.assert_array_equal(got, ref)
    # A wrapped range_start made the kernels read flatten_ids at negative offsets.
    assert all(x.size == 0 for x in run(backend, 2**23 + 1, 2**23 + 3))


def test_cute_compact_sort_scan_by_depth_and_fill_tail():
    """Verify CuTe compact_sort_scan_by_depth and single-pass sort_pairs_by_tile."""
    if not _HAS_CUTE:
        pytest.skip("CuTe GPU required")

    from splatax._src.cute.pair_sort import compact_sort_scan_by_depth, sort_pairs_by_tile

    # Multi-block (> 2048) with negative depths, -0.0/+0.0 ties, zero counts, and tail block.
    rng = np.random.default_rng(7)
    n = 5137
    depths_np = rng.uniform(-10.0, 20.0, size=(n,)).astype(np.float32)
    depths_np[10:20] = np.float32(-0.0)
    depths_np[20:30] = np.float32(0.0)
    depths_np[100:120] = np.float32(3.5)
    counts_np = np.where(rng.uniform(size=(n,)) < 0.4, rng.integers(1, 9, size=(n,)), 0).astype(
        np.int32
    )

    order_vis, counts_ord, end_offsets, vis_count, pair_count = jax.jit(compact_sort_scan_by_depth)(
        jnp.asarray(depths_np), jnp.asarray(counts_np)
    )
    vis_n = int(vis_count[0])
    vis_idx = np.flatnonzero(counts_np > 0)
    # Canonicalize -0.0 to +0.0 before stable argsort to match _float_to_sortable_u32
    exp_order = vis_idx[np.argsort(depths_np[vis_idx] + np.float32(0.0), kind="stable")]
    exp_counts = counts_np[exp_order]
    exp_offsets = np.cumsum(exp_counts, dtype=np.int32)
    assert vis_n == len(exp_order)
    assert int(pair_count[0]) == int(exp_offsets[-1])
    np.testing.assert_array_equal(np.asarray(order_vis)[:vis_n], exp_order)
    np.testing.assert_array_equal(np.asarray(counts_ord)[:vis_n], exp_counts)
    np.testing.assert_array_equal(np.asarray(end_offsets)[:vis_n], exp_offsets)

    # All-zero counts edge case
    _, _, _, z_vis, z_pairs = jax.jit(compact_sort_scan_by_depth)(
        jnp.asarray(depths_np[:17]), jnp.zeros((17,), dtype=jnp.int32)
    )
    assert int(z_vis[0]) == 0 and int(z_pairs[0]) == 0

    # Single-pass sort_pairs_by_tile with fill_tail=True (u16 and u32, 1/2/3 passes)
    for dtype, num_tiles, sentinel in [
        (jnp.uint16, 16, 0xFFFF),
        (jnp.uint16, 4096, 0xFFFF),
        (jnp.uint32, 70000, 0xFFFFFFFF),
    ]:
        keys = jnp.array([5, 2, 7, 1, 2, 9, 9], dtype=dtype)
        vals = jnp.array([10, 20, 30, 40, 50, 60, 70], dtype=jnp.int32)
        sk, sv = jax.jit(
            lambda k, v: sort_pairs_by_tile(k, v, jnp.int32(5), num_tiles, fill_tail=True)
        )(keys, vals)
        np.testing.assert_array_equal(np.asarray(sk[:5]), np.array([1, 2, 2, 5, 7], dtype=dtype))
        np.testing.assert_array_equal(np.asarray(sv[:5]), np.array([40, 20, 50, 10, 30]))
        np.testing.assert_array_equal(np.asarray(sk[5:]), np.array([sentinel, sentinel]))
        np.testing.assert_array_equal(np.asarray(sv[5:]), np.array([-1, -1]))


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend, block",
    [
        pytest.param("cute", 128, marks=pytest.mark.cute),
        pytest.param("pallas", 256, marks=pytest.mark.pallas),
    ],
)
def test_projection_above_65535_gaussian_blocks(backend: str, block: int):
    """CuTe 2DGS and Pallas UT had the Gaussians on a grid axis that CUDA caps at 65,535 blocks."""
    n_small = 100
    *scene, _, viewmats, Ks = _make_scene(seed=12, N=n_small)
    n_pad = 65_535 * block

    def project(means, quats, scales, opacities):
        if backend == "cute":
            return project_2dgs(means, quats, scales, viewmats, Ks, 32, 32)
        cameras = Cameras(viewmats, Ks, 32, 32, model="fisheye")
        return project_3dgut(means, quats, scales, opacities, cameras)[:4]

    def project_padded(*scene):
        padded = (jnp.concatenate([jnp.zeros((n_pad, *x.shape[1:])), x]) for x in scene)
        return [x[:, n_pad:] for x in project(*padded)]

    with backend_override(backend):
        want = [np.asarray(x) for x in project(*scene)]
        got = [np.asarray(x) for x in jax.jit(project_padded)(*scene)]
    assert np.any(want[0] > 0)
    for a, b in zip(got, want, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cute", marks=pytest.mark.cute),
        pytest.param("pallas", marks=pytest.mark.pallas),
    ],
)
@pytest.mark.parametrize("case", ["sh", "image", "adam"])
def test_arrays_beyond_32bit_offsets_raise(backend: str, case: str):
    """Element offsets of arrays with 2**31 elements or more wrapped around without an error."""

    def spec(*shape, dtype=jnp.float32):
        return jax.ShapeDtypeStruct(shape, dtype)

    n = 50_000_000  # 48 SH coefficients each: 2.4e9 floats
    C, W, H, D = 17, 1920, 1080, 64  # 2.3e9 output floats
    with backend_override(backend), pytest.raises(ValueError, match="32-bit element offsets"):
        # Shapes only: nothing is allocated or launched.
        if case == "sh":
            viewmats = jnp.tile(jnp.eye(4)[None], (2, 1, 1))
            jax.eval_shape(
                lambda m, c: spherical_harmonics(3, m, viewmats, c), spec(n, 3), spec(n, 16, 3)
            )
        elif case == "image":
            jax.eval_shape(
                lambda *a: rasterize_3dgs(*a[:4], W, H, 16, *a[4:]),
                spec(C, 100, 2),
                spec(C, 100, 3),
                spec(C, 100, D),
                spec(C, 100),
                spec(C, 68, 120, dtype=jnp.int32),
                spec(1000, dtype=jnp.int32),
            )
        else:
            if backend == "pallas":
                from splatax._src.pallas._sh_adam import merged_sh_adam_pallas as merged_sh_adam
            else:
                from splatax._src.cute._sh_adam import merged_sh_adam_cute as merged_sh_adam
            jax.eval_shape(
                functools.partial(merged_sh_adam, threshold=None, b1=0.9, b2=0.999, eps=1e-15),
                *[spec(n, 15, 3)] * 3,
                spec(n, 3),
                spec(1, 1, n, 3, dtype=jnp.bfloat16),
                spec(1, 1, -(-n // 32), dtype=jnp.int32),
                spec(1, 1, 3),
                *(spec(1, dtype=dtype) for dtype in (jnp.int32, jnp.float32)),
                *[spec(dtype=jnp.int32)] * 2,
            )


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_rasterizers_reject_unsupported_tile_sizes():
    """One block shades at most 16x16 pixels: a larger tile would be left partly unshaded."""
    from splatax._src.cute.inference_fused import infer_rasterize_rgbt_f16_cute
    from splatax._src.cute.rasterize import rasterize_3dgs_cute
    from splatax._src.cute.rasterize_2dgs import rasterize_2dgs_cute
    from splatax._src.cute.rasterize_eval3d import rasterize_eval3d_cute

    # The size is checked before the arrays are used.
    for rasterize, n_arrays in (
        (rasterize_3dgs_cute, 4),
        (rasterize_2dgs_cute, 6),
        (rasterize_eval3d_cute, 8),
    ):
        with pytest.raises(ValueError, match="supports tile_size <= 16, got 32"):
            rasterize(*(None,) * n_arrays, 64, 64, 32, None, None)
    with pytest.raises(ValueError, match="packed_aos requires tile_size=16, got 8"):
        infer_rasterize_rgbt_f16_cute(
            *(None,) * 4, 64, 64, 8, None, None, packed_aos=jnp.zeros((8,))
        )


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cute", marks=pytest.mark.cute),
        pytest.param("pallas", marks=pytest.mark.pallas),
    ],
)
def test_lidar_isect_edge_cases_and_x64_parity(backend: str):
    """Cover empty, zero-hit, max_isects=0, unsorted, jitted, dynamic-radix, and x64 LiDAR isect."""
    from splatax._src.lidar import SpinningDirection, SpinningLidar

    lidar = SpinningLidar.create(
        row_elevations_rad=jnp.linspace(0.25, -0.25, 8, dtype=jnp.float32),
        column_azimuths_rad=jnp.linspace(0.35, -0.35, 16, dtype=jnp.float32),
        row_azimuth_offsets_rad=jnp.zeros(8, dtype=jnp.float32),
        spinning_direction=SpinningDirection.CLOCKWISE,
        n_bins_elevation=4,
        max_rays_per_tile=16,
    )
    n_az, n_el = lidar.tiling.n_bins_azimuth, lidar.tiling.n_bins_elevation

    # 1. Empty inputs (m_entries == 0) across return flags
    m2d_e = jnp.zeros((1, 0, 2), dtype=jnp.float32)
    rad_e = jnp.zeros((1, 0, 2), dtype=jnp.int32)
    dep_e = jnp.zeros((1, 0), dtype=jnp.float32)
    with backend_override(backend):
        tpg, ids, fids = intersect_tiles_lidar(lidar, m2d_e, rad_e, dep_e)
        assert tpg.shape == (1, 0) and ids.shape == (0,) and fids.shape == (0,)
        _, _, _, pc = intersect_tiles_lidar(lidar, m2d_e, rad_e, dep_e, _return_pair_count=True)
        _, _, _, pc2, req, ovf = intersect_tiles_lidar(
            lidar, m2d_e, rad_e, dep_e, _return_overflow=True
        )
        assert int(pc[0]) == 0 and int(pc2[0]) == 0 and int(req[0]) == 0 and not bool(ovf[0])

    # 2. Zero hits (nonzero N, all radii == 0)
    m2d_z = jnp.zeros((1, 6, 2), dtype=jnp.float32)
    rad_z = jnp.zeros((1, 6, 2), dtype=jnp.int32)
    dep_z = jnp.ones((1, 6), dtype=jnp.float32)
    with backend_override(backend):
        tpg, ids, fids = intersect_tiles_lidar(lidar, m2d_z, rad_z, dep_z)
        assert int(tpg.sum()) == 0 and ids.shape == (0,) and fids.shape == (0,)
        _, _, _, pc = intersect_tiles_lidar(lidar, m2d_z, rad_z, dep_z, _return_pair_count=True)
        _, _, _, pc2, req, ovf = intersect_tiles_lidar(
            lidar, m2d_z, rad_z, dep_z, _return_overflow=True
        )
        assert int(pc[0]) == 0 and int(pc2[0]) == 0 and int(req[0]) == 0 and not bool(ovf[0])

    # 3. Non-empty scene: max_isects=0, sort=False, jitted max_isects=None, dynamic radix, and x64
    rng = np.random.default_rng(17)
    N = 12
    means = jnp.asarray(rng.uniform([3.5, -0.8, -0.4], [6.0, 0.8, 0.4], (N, 3)), dtype=jnp.float32)
    quats = jnp.asarray(rng.normal(size=(N, 4)), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jnp.asarray(rng.uniform(0.15, 0.3, (N, 3)), dtype=jnp.float32)
    opas = jnp.asarray(rng.uniform(0.4, 0.8, (N,)), dtype=jnp.float32)
    cameras = Cameras.from_lidar(jnp.eye(4, dtype=jnp.float32)[None], lidar)
    with backend_override("jax"):
        rad, m2d, dep, _, _ = project_3dgut(means, quats, scales, opas, cameras)
        tpg_ref, _, fids_ref = intersect_tiles_lidar(lidar, m2d, rad, dep, sort=True)

    n_ref = int(fids_ref.shape[0])
    assert n_ref > 0

    with backend_override(backend):
        # max_isects=0 across return modes
        _, ids0, fids0, pc0 = intersect_tiles_lidar(
            lidar, m2d, rad, dep, max_isects=0, _return_pair_count=True
        )
        _, _, _, pc0_r, req0, ovf0 = intersect_tiles_lidar(
            lidar, m2d, rad, dep, max_isects=0, _return_overflow=True
        )
        assert ids0.shape == (0,) and fids0.shape == (0,)
        assert int(pc0[0]) == 0 and int(pc0_r[0]) == 0 and int(req0[0]) == n_ref and bool(ovf0[0])

        # sort=False eager and padded
        tpg_u, ids_u, fids_u = intersect_tiles_lidar(lidar, m2d, rad, dep, sort=False)
        np.testing.assert_array_equal(tpg_u, tpg_ref)
        assert ids_u.shape == (n_ref,) and fids_u.shape == (n_ref,)
        _, ids_up, fids_up, pc_up = intersect_tiles_lidar(
            lidar, m2d, rad, dep, sort=False, max_isects=n_ref + 8, _return_pair_count=True
        )
        assert int(pc_up[0]) == n_ref and int(ids_up[-1]) == 0xFFFFFFFF and int(fids_up[-1]) == -1

        # Traced max_isects=None under jax.jit
        _, _, fids_jit, pc_jit, req_jit, ovf_jit = jax.jit(
            lambda m, r, d: intersect_tiles_lidar(lidar, m, r, d, sort=True, _return_overflow=True)
        )(m2d, rad, dep)
        assert int(pc_jit[0]) == n_ref and int(req_jit[0]) == n_ref and not bool(ovf_jit[0])
        np.testing.assert_array_equal(fids_jit[:n_ref], fids_ref)

        # Large padded arena (alloc_pairs >= 16384 triggers dynamic radix sort on Pallas)
        for skip_tail in (False, True):
            _, _, fids_big, pc_big = intersect_tiles_lidar(
                lidar,
                m2d,
                rad,
                dep,
                sort=True,
                max_isects=16384,
                _skip_tail=skip_tail,
                _return_pair_count=True,
            )
            assert int(pc_big[0]) == n_ref
            np.testing.assert_array_equal(fids_big[:n_ref], fids_ref)
            if not skip_tail:
                assert int(fids_big[n_ref]) == -1

    # x64 fallback paths (sort=True and sort=False -> 64-bit tile|depth keys)
    with jax.enable_x64(True):
        with backend_override("jax"):
            _, ids64_ref, fids64_ref = intersect_tiles_lidar(lidar, m2d, rad, dep, sort=True)
        with backend_override(backend):
            _, ids64, fids64 = intersect_tiles_lidar(lidar, m2d, rad, dep, sort=True)
            _, ids64_u, fids64_u = intersect_tiles_lidar(lidar, m2d, rad, dep, sort=False)
            assert ids64.dtype == jnp.int64 and ids64_u.dtype == jnp.int64
            np.testing.assert_array_equal(ids64, ids64_ref)
            np.testing.assert_array_equal(fids64, fids64_ref)
            assert fids64_u.shape == (n_ref,)
            assert n_az * n_el > 0


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_isect_edge_cases_and_x64_parity():
    """Cover empty, zero-hit, max_isects=0, unsorted, jitted, and x64 paths in isect_tiles_cute."""
    from splatax._src.cute.isect import isect_tiles_cute

    # 1. n_entries == 0
    m2d_e = jnp.zeros((1, 0, 2), dtype=jnp.float32)
    rad_e = jnp.zeros((1, 0, 2), dtype=jnp.int32)
    dep_e = jnp.zeros((1, 0), dtype=jnp.float32)
    tpg, ids, fids = isect_tiles_cute(m2d_e, rad_e, dep_e, 16, 4, 4)
    assert tpg.shape == (1, 0) and ids.shape == (0,) and fids.shape == (0,)
    _, _, _, pc = isect_tiles_cute(m2d_e, rad_e, dep_e, 16, 4, 4, return_pair_count=True)
    _, _, _, pc2, req = isect_tiles_cute(m2d_e, rad_e, dep_e, 16, 4, 4, return_required=True)
    assert int(pc[0]) == 0 and int(pc2[0]) == 0 and int(req[0]) == 0

    # 2. total_isects == 0
    m2d_z = jnp.zeros((1, 8, 2), dtype=jnp.float32)
    rad_z = jnp.zeros((1, 8, 2), dtype=jnp.int32)
    dep_z = jnp.ones((1, 8), dtype=jnp.float32)
    tpg, ids, fids = isect_tiles_cute(m2d_z, rad_z, dep_z, 16, 4, 4)
    assert int(tpg.sum()) == 0 and ids.shape == (0,) and fids.shape == (0,)
    _, _, _, pc = isect_tiles_cute(m2d_z, rad_z, dep_z, 16, 4, 4, return_pair_count=True)
    _, _, _, pc2, req = isect_tiles_cute(m2d_z, rad_z, dep_z, 16, 4, 4, return_required=True)
    assert int(pc[0]) == 0 and int(pc2[0]) == 0 and int(req[0]) == 0

    # 3. Non-empty: max_isects=0, sort=False (eager + padded), jitted max_isects=None, x64
    m2d = jnp.array([[[24.0, 24.0], [40.0, 20.0], [10.0, 50.0]]], dtype=jnp.float32)
    rad = jnp.array([[[12, 12], [10, 10], [8, 8]]], dtype=jnp.int32)
    dep = jnp.array([[3.0, 1.5, 2.2]], dtype=jnp.float32)
    tpg_ref, _, fids_ref = isect_tiles_cute(m2d, rad, dep, 16, 4, 4, sort=True)
    n_ref = int(fids_ref.shape[0])
    assert n_ref > 0

    _, ids0, fids0, pc0 = isect_tiles_cute(
        m2d, rad, dep, 16, 4, 4, max_isects=0, return_pair_count=True
    )
    _, _, _, pc0_r, req0 = isect_tiles_cute(
        m2d, rad, dep, 16, 4, 4, max_isects=0, return_required=True
    )
    assert ids0.shape == (0,) and fids0.shape == (0,)
    assert int(pc0[0]) == 0 and int(pc0_r[0]) == 0 and int(req0[0]) == n_ref

    tpg_u, ids_u, fids_u = isect_tiles_cute(m2d, rad, dep, 16, 4, 4, sort=False)
    np.testing.assert_array_equal(tpg_u, tpg_ref)
    assert ids_u.shape == (n_ref,) and fids_u.shape == (n_ref,)
    _, ids_up, fids_up, pc_up = isect_tiles_cute(
        m2d, rad, dep, 16, 4, 4, sort=False, max_isects=n_ref + 4, return_pair_count=True
    )
    assert int(pc_up[0]) == n_ref and int(ids_up[-1]) == 0xFFFFFFFF and int(fids_up[-1]) == -1

    _, _, fids_jit, pc_jit, req_jit = jax.jit(
        lambda m, r, d: isect_tiles_cute(m, r, d, 16, 4, 4, sort=True, return_required=True)
    )(m2d, rad, dep)
    assert int(pc_jit[0]) == n_ref and int(req_jit[0]) == n_ref
    np.testing.assert_array_equal(fids_jit[:n_ref], fids_ref)

    with jax.enable_x64(True):
        _, ids64, fids64 = isect_tiles_cute(m2d, rad, dep, 16, 4, 4, sort=True)
        _, ids64_p, fids64_p, pc64 = isect_tiles_cute(
            m2d, rad, dep, 16, 4, 4, sort=True, max_isects=n_ref + 4, return_pair_count=True
        )
        assert ids64.dtype == jnp.int64 and ids64_p.dtype == jnp.int64
        np.testing.assert_array_equal(fids64, fids_ref)
        np.testing.assert_array_equal(fids64_p[: int(pc64[0])], fids_ref)
        assert int(fids64_p[-1]) == -1
