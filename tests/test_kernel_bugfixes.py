# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests for Batch 1 Critical/High CuTe DSL & Pallas Mosaic GPU bug fixes."""

from __future__ import annotations

import contextlib
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax
from splatax import (
    RowOffsetStructuredSpinningLidarModelParameters,
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
    build_sparse_tile_layout,
    compute_lidar_angles_to_columns_map,
    compute_lidar_tiling,
    fully_fused_projection,
    fully_fused_projection_2dgs,
    fully_fused_projection_with_ut,
    isect_offset_encode,
    isect_tiles,
    isect_tiles_lidar,
    isect_tiles_sparse,
    rasterize_contributing_gaussian_ids,
    rasterize_contributing_gaussian_ids_sparse,
    rasterize_num_contributing_gaussians,
    rasterize_num_contributing_gaussians_sparse,
    rasterize_to_indices_in_range,
    rasterize_to_indices_in_range_2dgs,
    rasterize_to_pixels,
    rasterize_to_pixels_2dgs,
    rasterize_to_pixels_sparse,
    rasterize_top_contributing_gaussian_ids,
    rasterize_top_contributing_gaussian_ids_sparse,
    spherical_harmonics,
)
from splatax._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND
from splatax._ops import (
    _cute_available,
    _pallas_available,
    adam,
    rasterize_to_pixels_eval3d_extra,
)

_HAS_GPU = any(d.platform == "gpu" for d in jax.devices())
_HAS_CUTE = _cute_available()
_HAS_PALLAS = _pallas_available()


@contextlib.contextmanager
def backend_override(value: str):
    old = os.environ.get("SPLATAX_BACKEND")
    os.environ["SPLATAX_BACKEND"] = value
    try:
        yield
    finally:
        if old is None:
            os.environ.pop("SPLATAX_BACKEND", None)
        else:
            os.environ["SPLATAX_BACKEND"] = old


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


def _make_lidar():
    rows = jnp.linspace(0.25, -0.25, 8, dtype=jnp.float32)
    cols = jnp.linspace(0.4, -0.4, 16, dtype=jnp.float32)
    offsets = jnp.zeros((8,), dtype=jnp.float32)
    base = RowOffsetStructuredSpinningLidarModelParameters(
        row_elevations_rad=rows,
        column_azimuths_rad=cols,
        row_azimuth_offsets_rad=offsets,
        spinning_frequency_hz=10.0,
        spinning_direction=SpinningDirection.CLOCKWISE,
    )
    return RowOffsetStructuredSpinningLidarModelParametersExt(
        params=base,
        angles_to_columns_map=compute_lidar_angles_to_columns_map(base),
        tiling=compute_lidar_tiling(base),
    )


# ---------------------------------------------------------------------------
# 1. Spherical Harmonics: origin r2==0 guard, broadcasted coeffs, skip_shN_grad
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


@pytest.mark.parametrize("backend", ["cute", "pallas"])
def test_sh_skip_shN_grad_packed_and_dense(backend: str):
    if backend == "cute" and not _HAS_CUTE:
        pytest.skip("CuTe GPU required")
    if backend == "pallas" and not _HAS_PALLAS:
        pytest.skip("Pallas GPU required")

    rng = np.random.default_rng(3)
    means = jnp.asarray(rng.normal(size=(12, 3)), dtype=jnp.float32)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    sh0 = jnp.asarray(rng.normal(size=(12, 1, 3)), dtype=jnp.float32)
    shN = jnp.asarray(rng.normal(size=(12, 15, 3)), dtype=jnp.float32)
    c_ids = jnp.zeros((10,), dtype=jnp.int32)
    g_ids = jnp.arange(10, dtype=jnp.int32)

    def loss_dense(c0, cN):
        out = spherical_harmonics(0, means, viewmats, (c0, cN), _skip_shN_grad=True)
        return jnp.sum(out**2)

    def loss_packed(c0, cN):
        out = spherical_harmonics(
            0, means, viewmats, (c0, cN), camera_ids=c_ids, gaussian_ids=g_ids, _skip_shN_grad=True
        )
        return jnp.sum(out**2)

    with backend_override(backend):
        g0_d, gN_d = jax.grad(loss_dense, argnums=(0, 1))(sh0, shN)
        g0_p, gN_p = jax.grad(loss_packed, argnums=(0, 1))(sh0[:10], shN[:10])

    assert float(jnp.max(jnp.abs(g0_d))) > 1e-4
    assert float(jnp.max(jnp.abs(g0_p))) > 1e-4
    np.testing.assert_allclose(gN_d, 0.0, atol=0.0)
    np.testing.assert_allclose(gN_p, 0.0, atol=0.0)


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
        radii, means2d, depths, _, _ = fully_fused_projection_with_ut(
            means, quats, scales, opacities, viewmats, Ks, W, H
        )
        _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, ts, tw, th)
        offsets = isect_offset_encode(isect_ids, 1, tw, th)
    opas_cn = jnp.broadcast_to(opacities[None], (1, means.shape[0]))

    def pinhole_loss(m, q, s, c, o, vm, k, bg):
        rgb, alp, _, _, nrm = rasterize_to_pixels_eval3d_extra(
            m,
            q,
            s,
            c,
            o,
            vm,
            k,
            W,
            H,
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
        rgb, alp, _, _, _ = rasterize_to_pixels_eval3d_extra(
            means,
            quats,
            scales,
            colors,
            opas_cn,
            viewmats,
            Ks,
            W,
            H,
            ts,
            offsets,
            flatten_ids,
            rays=r,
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
        rgb, _, _, _, _ = rasterize_to_pixels_eval3d_extra(
            means,
            quats,
            scales,
            colors,
            opas_cn,
            vm,
            k,
            W,
            H,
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
        rad, m2d, dep, con, comp = fully_fused_projection(
            means, None, quats, scales, viewmats, Ks, W, H, calc_compensations=True
        )
        _, isect_ids, fids = isect_tiles(m2d, rad, dep, tile_size, tw, th)
        offs = isect_offset_encode(isect_ids, 1, tw, th)
    opas_cn = jnp.broadcast_to(opacities[None], (1, means.shape[0])) * comp

    def loss_3d(xy, cn, col, op):
        rgb, alp = rasterize_to_pixels(xy, cn, col, op, W, H, tile_size, offs, fids)
        return jnp.sum(rgb**2) + 0.3 * jnp.sum(alp**2)

    with backend_override("jax"):
        g3_ref = jax.grad(loss_3d, argnums=(0, 1, 2, 3))(m2d, con, colors, opas_cn)
    with backend_override("cute"):
        g3_got = jax.grad(loss_3d, argnums=(0, 1, 2, 3))(m2d, con, colors, opas_cn)
    for got, ref in zip(g3_got, g3_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-3)

    # 2DGS
    with backend_override("jax"):
        rad2, m2d2, dep2, rt2, nor2 = fully_fused_projection_2dgs(
            means, quats, scales, viewmats, Ks, W, H
        )
        _, isect_ids2, fids2 = isect_tiles(m2d2, rad2, dep2, tile_size, tw, th)
        offs2 = isect_offset_encode(isect_ids2, 1, tw, th)
    opas2 = jnp.broadcast_to(opacities[None], (1, means.shape[0]))
    dens = jnp.zeros_like(m2d2)

    def loss_2d(xy, rt, col, op, nr, dn):
        rgb, alp, rnrm, rdist, _ = rasterize_to_pixels_2dgs(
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
        rgb, alp, _, _, _ = rasterize_to_pixels_eval3d_extra(
            m, q, s, col, op, viewmats, Ks, W, H, tile_size, offs, fids
        )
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
        rad, m2d, dep, con, comp = fully_fused_projection(
            means, None, quats, scales, viewmats, Ks, W, H, calc_compensations=True
        )
        _, isect_ids, fids = isect_tiles(m2d, rad, dep, ts, tw, th)
        offs = isect_offset_encode(isect_ids, 1, tw, th)
    opas_cn = jnp.broadcast_to(opacities[None], (1, means.shape[0])) * comp

    def loss_fn(xy, cn, col, op):
        rgb, alp = rasterize_to_pixels(xy, cn, col, op, W, H, ts, offs, fids)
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
            rgb0, alp0 = rasterize_to_pixels(
                m2d, con, colors, opas_cn, 0, 0, 8, zero_offs, zero_fids
            )
            assert rgb0.shape == (1, 0, 0, 3) and alp0.shape == (1, 0, 0, 1)

            rt0 = jnp.zeros((1, means.shape[0], 3, 3), dtype=jnp.float32)
            nr0 = jnp.zeros((1, means.shape[0], 3), dtype=jnp.float32)
            r2, a2, *_ = rasterize_to_pixels_2dgs(
                m2d, rt0, colors, opas_cn, nr0, jnp.zeros_like(m2d), 0, 0, 8, zero_offs, zero_fids
            )
            assert r2.shape == (1, 0, 0, 3) and a2.shape == (1, 0, 0, 1)

            e3_args = (means, quats, scales, colors, opas_cn, viewmats, Ks, 0, 0, 8, zero_offs)
            re, ae, last0, cnt0, nor0 = rasterize_to_pixels_eval3d_extra(
                *e3_args,
                zero_fids,
                return_last_ids=True,
                return_sample_counts=True,
                return_normals=True,
            )
            assert re.shape == (1, 0, 0, 3) and ae.shape == (1, 0, 0, 1)
            assert last0.shape == cnt0.shape == (1, 0, 0) and nor0.shape == (1, 0, 0, 3)
            assert last0.dtype == cnt0.dtype == jnp.int32

    if _HAS_CUTE:
        from splatax import fused_l1_ssim_loss

        empty_img = jnp.zeros((1, 0, 0, 3), dtype=jnp.float32)
        with backend_override("cute"):
            val, g_img = jax.value_and_grad(fused_l1_ssim_loss)(empty_img, empty_img)
        assert float(val) == 0.0
        assert g_img.shape == (1, 0, 0, 3)


# ---------------------------------------------------------------------------
# 5. Projections: shared Ks=(1, 3, 3), NaN opacity culling, packed-under-jit
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUTE, reason="CuTe GPU required")
def test_projection_shared_ks_nan_opacity_and_packed_jit():
    W, H = 32, 32
    means, quats, scales, opacities, _, viewmats, Ks_full = _make_scene(seed=7, N=16, C=2, W=W, H=H)
    Ks_shared = Ks_full[:1]

    with backend_override("jax"):
        ref_3d = fully_fused_projection(means, None, quats, scales, viewmats, Ks_shared, W, H)
    with backend_override("cute"):
        got_3d = fully_fused_projection(means, None, quats, scales, viewmats, Ks_shared, W, H)
    np.testing.assert_allclose(got_3d[1], ref_3d[1], rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(got_3d[3], ref_3d[3], rtol=1e-4, atol=1e-4)

    with backend_override("jax"):
        ref_2d = fully_fused_projection_2dgs(means, quats, scales, viewmats, Ks_shared, W, H)
    with backend_override("cute"):
        got_2d = fully_fused_projection_2dgs(means, quats, scales, viewmats, Ks_shared, W, H)
    np.testing.assert_allclose(got_2d[1], ref_2d[1], rtol=1e-4, atol=1e-4)

    means_b = jnp.stack([means, means], axis=0)
    quats_b = jnp.stack([quats, quats], axis=0)
    scales_b = jnp.stack([scales, scales], axis=0)
    vm_b = jnp.stack([viewmats, viewmats], axis=0)
    with backend_override("jax"):
        ref_ut = fully_fused_projection_with_ut(
            means_b, quats_b, scales_b, opacities, vm_b, Ks_shared, W, H
        )
    for bk in ["cute", *(["pallas"] if _HAS_PALLAS else [])]:
        with backend_override(bk):
            got_ut = fully_fused_projection_with_ut(
                means_b, quats_b, scales_b, opacities, vm_b, Ks_shared, W, H
            )
        np.testing.assert_allclose(got_ut[1], ref_ut[1], rtol=1e-3, atol=1e-3)

    opas_nan = opacities.at[0].set(jnp.nan)
    with backend_override("cute"):
        rad_pin, *_ = fully_fused_projection_with_ut(
            means, quats, scales, opas_nan, viewmats, Ks_full, W, H, camera_model="pinhole"
        )
        rad_fish, *_ = fully_fused_projection_with_ut(
            means, quats, scales, opas_nan, viewmats, Ks_full, W, H, camera_model="fisheye"
        )
    assert jnp.all(rad_pin[:, 0] == 0)
    assert jnp.all(rad_fish[:, 0] == 0)

    with backend_override("cute"):
        with pytest.raises(ValueError, match="packed=True"):
            jax.jit(
                lambda m: fully_fused_projection(
                    m, None, quats, scales, viewmats, Ks_full, W, H, packed=True
                )
            )(means)
        with pytest.raises(ValueError, match="packed=True"):
            jax.jit(
                lambda m: fully_fused_projection_2dgs(
                    m, quats, scales, viewmats, Ks_full, W, H, packed=True
                )
            )(means)


# ---------------------------------------------------------------------------
# 6. isect_tiles: negative depth order, power-of-2 bucket, max_isects clamping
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
        _, _, fids = isect_tiles(m2d, rad, dep, 8, 2, 2, sort=True)
    np.testing.assert_array_equal(np.asarray(fids), expected_order)

    with backend_override(backend):
        tpg0, ids0, fids0 = isect_tiles(m2d, rad, dep, 8, 2, 2, max_isects=0)
    assert ids0.shape == (0,) and fids0.shape == (0,) and tpg0.shape == (1, 6)

    with backend_override(backend):
        _, ids_cap, _fids_cap, pc_cap = isect_tiles(
            m2d, rad, dep, 8, 2, 2, max_isects=3, _return_pair_count=True
        )
        offs_cap = isect_offset_encode(ids_cap, 1, 2, 2, _pair_count=pc_cap)
    assert int(pc_cap[0]) == 3
    assert int(jnp.max(offs_cap)) <= 3

    m2d_16 = jnp.full((1, 16, 2), 4.0, dtype=jnp.float32)
    rad_16 = jnp.full((1, 16, 2), 2, dtype=jnp.int32)
    dep_16 = jnp.linspace(5.0, 1.0, 16, dtype=jnp.float32)[None]
    with backend_override(backend):
        _, ids_16, fids_16 = isect_tiles(m2d_16, rad_16, dep_16, 8, 2, 2, sort=True)
    np.testing.assert_array_equal(np.asarray(fids_16), np.arange(15, -1, -1))
    assert ids_16.shape == (16,)

    if backend == "cute":
        with backend_override("cute"):
            with pytest.raises(ValueError, match="packed=True"):
                isect_tiles(m2d[0], rad[0], dep[0], 8, 2, 2, packed=True)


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
        from splatax.pallas.isect import _accutile_tsm1

        min_offset = _accutile_tsm1(16)
    for coalesced in [False, True] if backend == "cute" else [None]:
        for edge in ("left", "top", "interior"):
            for end in ("min", "max"):
                means2d, conics, opac = _knife_edge_gaussians(
                    edge, end, bases, steps, 16, min_offset=min_offset
                )
                with backend_override(backend):
                    counts, _, fids, pair_count = isect_tiles(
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
    from splatax.kernels.inference_fused import (
        infer_proj_sh_cute,
        infer_rasterize_macro16_cute,
        infer_rasterize_rgbt_f16_cute,
    )

    W, H, ts = 16, 16, 4
    tw, th = W // ts, H // ts
    means, quats, scales, opacities, colors, viewmats, Ks = _make_scene(seed=8, N=48, C=1, W=W, H=H)

    with backend_override("jax"):
        rad, m2d, dep, con, comp = fully_fused_projection(
            means, None, quats, scales, viewmats, Ks, W, H, calc_compensations=True
        )
        _, isect_ids, fids = isect_tiles(m2d, rad, dep, ts, tw, th)
        offs = isect_offset_encode(isect_ids, 1, tw, th)
        opas_cn = jnp.broadcast_to(opacities[None], (1, means.shape[0])) * comp
        rgb_ref, alp_ref = rasterize_to_pixels(m2d, con, colors, opas_cn, W, H, ts, offs, fids)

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
# 8. CuTe SelectiveAdam preserves float16 / bfloat16 dtypes
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUTE, reason="CuTe GPU required")
@pytest.mark.parametrize("dtype", [jnp.float16, jnp.bfloat16])
def test_selective_adam_preserves_dtypes(dtype):
    from splatax.kernels.selective_adam import (
        selective_adam_cute,
        selective_adam_fused6_cute,
        selective_adam_trainer_tail_cute,
    )

    N = 16
    p = jnp.ones((N, 3), dtype=dtype)
    g = jnp.full((N, 3), 0.01, dtype=dtype)
    m = jnp.zeros((N, 3), dtype=dtype)
    v = jnp.zeros((N, 3), dtype=dtype)
    vis = jnp.ones((N,), dtype=jnp.bool_)

    p1, m1, v1 = selective_adam_cute(p, g, m, v, vis, 1e-3, 0.9, 0.999, 1e-8)
    assert p1.dtype == dtype and m1.dtype == dtype and v1.dtype == dtype

    params = (
        jnp.ones((N, 3), dtype=dtype),
        jnp.ones((N, 3), dtype=dtype),
        jnp.ones((N, 4), dtype=dtype),
        jnp.ones((N,), dtype=dtype),
        jnp.ones((N, 1, 3), dtype=dtype),
        jnp.ones((N, 3, 3), dtype=dtype),
    )
    grads = tuple(jnp.full_like(x, 0.01) for x in params)
    ms = tuple(jnp.zeros_like(x) for x in params)
    vs = tuple(jnp.zeros_like(x) for x in params)
    lrs = jnp.full((6,), 1e-3, dtype=jnp.float32)

    np6, nm6, nv6 = selective_adam_fused6_cute(params, grads, ms, vs, vis, lrs, 0.9, 0.999, 1e-8)
    for out_p, out_m, out_v in zip(np6, nm6, nv6, strict=True):
        assert out_p.dtype == dtype and out_m.dtype == dtype and out_v.dtype == dtype

    npt, nmt, nvt, *_ = selective_adam_trainer_tail_cute(
        params,
        grads,
        ms,
        vs,
        scales_act=jnp.ones((N, 3), dtype=jnp.float32),
        opacities_act=jnp.full((N,), 0.5, dtype=jnp.float32),
        radii=jnp.ones((1, N, 2), dtype=jnp.int32),
        o_cam_plus=jnp.zeros((3,), dtype=jnp.float32),
        raw_2d=jnp.zeros((1, N, 2), dtype=jnp.float32),
        grad2d=jnp.zeros((N,), dtype=jnp.float32),
        count=jnp.zeros((N,), dtype=jnp.float32),
        radii_stat=jnp.zeros((N,), dtype=jnp.float32),
        n_active=jnp.array(N, dtype=jnp.int32),
        lrs=lrs,
        sh_degree=1,
        b1=0.9,
        b2=0.999,
        eps=1e-8,
        scale_x=0.5,
        scale_y=0.5,
        inv_max_wh=1.0 / 16.0,
        apply_exp_sigmoid=False,
        fuse_shN=False,
        fuse_stats=False,
    )
    for out_p, out_m, out_v in zip(npt, nmt, nvt, strict=True):
        assert out_p.dtype == dtype and out_m.dtype == dtype and out_v.dtype == dtype


# ---------------------------------------------------------------------------
# 9. CuTe LiDAR bugfixes: masked/invalid ray g_bg, negative depths, clamped pair_count, wrap
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUTE, reason="CuTe GPU required")
def test_lidar_bugfixes():
    lidar = _make_lidar()
    W, H = lidar.n_columns, lidar.n_rows
    n_az, n_el = lidar.tiling.n_bins_azimuth, lidar.tiling.n_bins_elevation
    rng = np.random.default_rng(9)
    N = 14
    means = jnp.asarray(rng.uniform([3.5, -1.0, -0.6], [6.5, 1.0, 0.6], (N, 3)), dtype=jnp.float32)
    quats = jnp.asarray(rng.normal(size=(N, 4)), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jnp.asarray(rng.uniform(0.15, 0.35, (N, 3)), dtype=jnp.float32)
    opacities = jnp.asarray(rng.uniform(0.3, 0.8, (N,)), dtype=jnp.float32)
    colors = jnp.asarray(rng.uniform(0.1, 0.9, (1, N, 3)), dtype=jnp.float32)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.eye(3, dtype=jnp.float32)[None]
    bgs = jnp.array([[0.25, 0.5, 0.75]], dtype=jnp.float32)

    with backend_override("jax"):
        rad, m2d, dep, _, _ = fully_fused_projection_with_ut(
            means,
            quats,
            scales,
            opacities,
            viewmats,
            Ks,
            W,
            H,
            camera_model="lidar",
            lidar_coeffs=lidar,
        )
        tpg_jax, ids_jax, fids_jax = isect_tiles_lidar(lidar, m2d, rad, dep)
        offs = isect_offset_encode(ids_jax, 1, n_az, n_el)

    with backend_override("cute"):
        tpg_cute, _ids_cute, _fids_cute = isect_tiles_lidar(lidar, m2d, rad, dep)
    np.testing.assert_array_equal(np.asarray(tpg_cute), np.asarray(tpg_jax))

    # Partially masked tiles -> g_bg MUST include masked tiles (matching forward & Pure JAX)
    masks = jnp.ones((1, n_el, n_az), dtype=jnp.bool_).at[0, 0, :].set(False)
    opas_cn = jnp.broadcast_to(opacities[None], (1, N))

    def lidar_loss(m, c, bg):
        rgb, alp, _, _, _ = rasterize_to_pixels_eval3d_extra(
            m,
            quats,
            scales,
            c,
            opas_cn,
            viewmats,
            Ks,
            W,
            H,
            16,
            offs,
            fids_jax,
            backgrounds=bg,
            masks=masks,
            camera_model="lidar",
            lidar_coeffs=lidar,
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
        _, _, f_neg_ref = isect_tiles_lidar(lidar, m2d, rad, neg_dep, sort=True)
    with backend_override("cute"):
        _, _, f_neg_cute = isect_tiles_lidar(lidar, m2d, rad, neg_dep, sort=True)
        _, ids_zero, fids_zero = isect_tiles_lidar(lidar, m2d, rad, dep, max_isects=0)
        _, ids_cap, fids_cap, pc_cap = isect_tiles_lidar(
            lidar, m2d, rad, dep, max_isects=4, _return_pair_count=True
        )
        offs_cap = isect_offset_encode(ids_cap, 1, n_az, n_el, _pair_count=pc_cap)
        rgb_cap, *_ = rasterize_to_pixels_eval3d_extra(
            means,
            quats,
            scales,
            colors,
            opas_cn,
            viewmats,
            Ks,
            W,
            H,
            16,
            offs_cap,
            fids_cap,
            camera_model="lidar",
            lidar_coeffs=lidar,
            _pair_count=pc_cap,
        )
    np.testing.assert_array_equal(np.asarray(f_neg_cute), np.asarray(f_neg_ref))
    assert ids_zero.shape == (0,) and fids_zero.shape == (0,)
    assert int(pc_cap[0]) <= 4
    assert jnp.all(jnp.isfinite(rgb_cap))

    # Elevation top-margin wrap-around: Gaussian slightly above fov_vert_rad.start with large ry
    scale = splatax._constants.ANGLE_TO_PIXEL_SCALING_FACTOR
    el_above = (float(lidar.fov_vert_rad.start) + 0.05) * scale
    az_mid = float(lidar.fov_horiz_rad.start) * scale
    m2d_top = jnp.array([[[az_mid, el_above]]], dtype=jnp.float32)
    rad_top = jnp.array([[[int(0.5 * scale), int(0.15 * scale)]]], dtype=jnp.int32)
    dep_top = jnp.array([[2.0]], dtype=jnp.float32)
    with backend_override("jax"):
        tpg_top_jax, _, _ = isect_tiles_lidar(lidar, m2d_top, rad_top, dep_top)
    with backend_override("cute"):
        tpg_top_cute, _, _ = isect_tiles_lidar(lidar, m2d_top, rad_top, dep_top)
    assert int(tpg_top_cute[0, 0]) > 0
    np.testing.assert_array_equal(np.asarray(tpg_top_cute), np.asarray(tpg_top_jax))


# ---------------------------------------------------------------------------
# 10. CuTe Sparse bugfixes: shared bg/masks, M=0/AT=0, duplicate pixels, negative depth, jit guard
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not _HAS_CUTE, reason="CuTe GPU required")
def test_sparse_bugfixes():
    W, H, ts = 16, 16, 8
    tw, th = W // ts, H // ts
    C = 2
    means, quats, scales, opacities, colors, viewmats, Ks = _make_scene(
        seed=10, N=18, C=C, W=W, H=H
    )

    with backend_override("jax"):
        rad, m2d, dep, con, comp = fully_fused_projection(
            means, None, quats, scales, viewmats, Ks, W, H, calc_compensations=True
        )
    opas_cn = jnp.broadcast_to(opacities[None], (C, means.shape[0])) * comp

    pixels = jnp.array([[2, 3], [5, 11], [10, 4], [12, 13]], dtype=jnp.int32)
    pix_imgs = jnp.array([0, 0, 1, 1], dtype=jnp.int32)
    active_tiles, tile_mask, tpm, tpc, pmap = build_sparse_tile_layout(
        pixels, pix_imgs, C, ts, tw, th
    )

    with backend_override("cute"):
        t_offs, fids = isect_tiles_sparse(m2d, rad, dep, tile_mask, active_tiles, C, ts, tw, th)

    # Shared backgrounds (1, 3) and shared masks (1, th, tw) across C=2 images
    bg_shared = jnp.array([[0.2, 0.4, 0.6]], dtype=jnp.float32)
    mask_shared = jnp.array([[[True, False], [True, True]]], dtype=jnp.bool_)

    def sparse_loss(xy, cn, col, op, bg):
        rgb, alp = rasterize_to_pixels_sparse(
            xy,
            cn,
            col,
            op,
            pix_imgs,
            active_tiles,
            t_offs,
            fids,
            tpm,
            tpc,
            pmap,
            W,
            H,
            ts,
            tw,
            th,
            backgrounds=bg,
            masks=mask_shared,
        )
        return jnp.sum(rgb**2) + 0.3 * jnp.sum(alp**2)

    with backend_override("jax"):
        gs_ref = jax.grad(sparse_loss, argnums=(0, 1, 2, 3, 4))(
            m2d, con, colors, opas_cn, bg_shared
        )
    with backend_override("cute"):
        gs_cute = jax.grad(sparse_loss, argnums=(0, 1, 2, 3, 4))(
            m2d, con, colors, opas_cn, bg_shared
        )
    for got, ref in zip(gs_cute, gs_ref, strict=True):
        np.testing.assert_allclose(got, ref, rtol=1e-2, atol=1e-3)

    # M=0 empty Gaussians & AT=0 empty active tiles safety across sparse rasterize & contrib queries
    z_m2d = jnp.zeros((C, 0, 2), dtype=jnp.float32)
    z_con = jnp.zeros((C, 0, 3), dtype=jnp.float32)
    z_col = jnp.zeros((C, 0, 3), dtype=jnp.float32)
    z_opa = jnp.zeros((C, 0), dtype=jnp.float32)
    z_off_s = jnp.zeros((active_tiles.shape[0] + 1,), dtype=jnp.int32)
    z_fid = jnp.zeros((0,), dtype=jnp.int32)
    with backend_override("cute"):
        r0, a0 = rasterize_to_pixels_sparse(
            z_m2d,
            z_con,
            z_col,
            z_opa,
            pix_imgs,
            active_tiles,
            z_off_s,
            z_fid,
            tpm,
            tpc,
            pmap,
            W,
            H,
            ts,
            tw,
            th,
            backgrounds=bg_shared,
        )
        assert r0.shape == (4, 3) and a0.shape == (4, 1)
        np.testing.assert_allclose(r0, jnp.broadcast_to(bg_shared, (4, 3)), atol=1e-5)

        r_at0, _a_at0 = rasterize_to_pixels_sparse(
            m2d,
            con,
            colors,
            opas_cn,
            pix_imgs,
            jnp.zeros((0,), dtype=jnp.int32),
            jnp.zeros((1,), dtype=jnp.int32),
            z_fid,
            jnp.zeros((0, tpm.shape[-1]), dtype=tpm.dtype),
            jnp.zeros((0,), dtype=jnp.int32),
            pmap,
            W,
            H,
            ts,
            tw,
            th,
        )
        assert r_at0.shape == (4, 3) and float(jnp.max(jnp.abs(r_at0))) == 0.0

        z_off_d = jnp.zeros((C, th, tw), dtype=jnp.int32)
        nc_d, al_d = rasterize_num_contributing_gaussians(
            z_m2d, z_con, z_opa, W, H, ts, z_off_d, z_fid
        )
        assert nc_d.shape == (C, H, W) and al_d.shape == (C, H, W)
        ids_d, ws_d = rasterize_contributing_gaussian_ids(
            z_m2d, z_con, z_opa, W, H, ts, z_off_d, z_fid, nc_d
        )
        assert ids_d.shape == (C, H, W, 0) and ws_d.shape == (C, H, W, 0)
        tid_d, tws_d = rasterize_top_contributing_gaussian_ids(
            z_m2d, z_con, z_opa, W, H, ts, z_off_d, z_fid, 3
        )
        assert tid_d.shape == (C, H, W, 3) and tws_d.shape == (C, H, W, 3)

        nc_s, al_s = rasterize_num_contributing_gaussians_sparse(
            z_m2d, z_con, z_opa, active_tiles, z_off_s, z_fid, tpm, tpc, pmap, W, H, ts, tw, th
        )
        assert nc_s.shape == (4,) and al_s.shape == (4,)
        ids_s, ws_s = rasterize_contributing_gaussian_ids_sparse(
            z_m2d,
            z_con,
            z_opa,
            active_tiles,
            z_off_s,
            z_fid,
            tpm,
            tpc,
            pmap,
            nc_s,
            W,
            H,
            ts,
            tw,
            th,
        )
        assert ids_s.shape == (4, 0) and ws_s.shape == (4, 0)
        tid_s, tws_s = rasterize_top_contributing_gaussian_ids_sparse(
            z_m2d, z_con, z_opa, active_tiles, z_off_s, z_fid, tpm, tpc, pmap, 3, W, H, ts, tw, th
        )
        assert tid_s.shape == (4, 3) and tws_s.shape == (4, 3)

    # Duplicate sparse pixels must be deterministic & match Pure JAX (no uninitialized SMEM)
    dup_pixels = jnp.array([[3, 4], [3, 4], [1, 2]], dtype=jnp.int32)
    dup_imgs = jnp.array([0, 0, 0], dtype=jnp.int32)
    at_d, tm_d, tpm_d, tpc_d, pmap_d = build_sparse_tile_layout(dup_pixels, dup_imgs, C, ts, tw, th)
    with backend_override("jax"):
        to_d, fi_d = isect_tiles_sparse(m2d, rad, dep, tm_d, at_d, C, ts, tw, th)
        rgb_dup_ref, alp_dup_ref = rasterize_to_pixels_sparse(
            m2d,
            con,
            colors,
            opas_cn,
            dup_imgs,
            at_d,
            to_d,
            fi_d,
            tpm_d,
            tpc_d,
            pmap_d,
            W,
            H,
            ts,
            tw,
            th,
        )
    with backend_override("cute"):
        rgb_dup_cute, alp_dup_cute = rasterize_to_pixels_sparse(
            m2d,
            con,
            colors,
            opas_cn,
            dup_imgs,
            at_d,
            to_d,
            fi_d,
            tpm_d,
            tpc_d,
            pmap_d,
            W,
            H,
            ts,
            tw,
            th,
        )
    np.testing.assert_allclose(rgb_dup_cute, rgb_dup_ref, rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(alp_dup_cute, alp_dup_ref, rtol=1e-3, atol=1e-3)

    # isect_tiles_sparse: negative depths + max_isects=0 + max_isects < total
    m2d_n = jnp.array([[[4.0, 4.0]] * 4], dtype=jnp.float32)
    rad_n = jnp.array([[[2, 2]] * 4], dtype=jnp.int32)
    dep_n = jnp.array([[-1.0, -5.0, 2.0, -0.5]], dtype=jnp.float32)
    at_1, tm_1, _, _, _ = build_sparse_tile_layout(
        jnp.array([[4, 4]], dtype=jnp.int32), jnp.array([0], dtype=jnp.int32), 1, ts, tw, th
    )
    with backend_override("cute"):
        _, f_neg = isect_tiles_sparse(m2d_n, rad_n, dep_n, tm_1, at_1, 1, ts, tw, th)
        o_zero, f_zero = isect_tiles_sparse(
            m2d_n, rad_n, dep_n, tm_1, at_1, 1, ts, tw, th, max_isects=0
        )
        o_cap, f_cap = isect_tiles_sparse(
            m2d_n, rad_n, dep_n, tm_1, at_1, 1, ts, tw, th, max_isects=2
        )
    np.testing.assert_array_equal(np.asarray(f_neg), np.array([1, 0, 3, 2]))
    assert f_zero.shape == (0,) and int(o_zero[-1]) == 0
    assert f_cap.shape == (2,) and int(o_cap[-1]) <= 2

    # rasterize_to_indices_in_range inside jax.jit raises clean ValueError
    with backend_override("cute"):
        trans = jnp.ones((1, H, W), dtype=jnp.float32)
        _, isect_ids_1, fids_1 = isect_tiles(m2d[:1], rad[:1], dep[:1], ts, tw, th)
        offs_1 = isect_offset_encode(isect_ids_1, 1, tw, th)
        with pytest.raises(ValueError, match="cannot be traced"):
            jax.jit(
                lambda t: rasterize_to_indices_in_range(
                    0, 1, t, m2d[:1], con[:1], opas_cn[:1], W, H, ts, offs_1, fids_1
                )
            )(trans)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cute", marks=pytest.mark.cute),
        pytest.param("pallas", marks=pytest.mark.pallas),
    ],
)
def test_rasterize_to_indices_in_range_huge_range(backend: str):
    """A huge range must not wrap the kernels' int32 offsets ``range * tile_size**2``."""
    W, H, ts = 32, 32, 16
    means, quats, scales, opacities, _, viewmats, Ks = _make_scene(seed=11, W=W, H=H)
    trans = jnp.ones((1, H, W), dtype=jnp.float32)
    with backend_override("jax"):
        rad, m2d, dep, con, _ = fully_fused_projection(
            means, None, quats, scales, viewmats, Ks, W, H
        )
        _, ids3, fids3 = isect_tiles(m2d, rad, dep, ts, 2, 2)
        r2, m2, d2, rt2, _ = fully_fused_projection_2dgs(means, quats, scales, viewmats, Ks, W, H)
        _, ids2, fids2 = isect_tiles(m2, r2, d2, ts, 2, 2)
        offs3 = isect_offset_encode(ids3, 1, 2, 2)
        offs2 = isect_offset_encode(ids2, 1, 2, 2)

    def run(be: str, start: int, end: int):
        with backend_override(be):
            out3 = rasterize_to_indices_in_range(
                start, end, trans, m2d, con, opacities[None], W, H, ts, offs3, fids3
            )
            out2 = rasterize_to_indices_in_range_2dgs(
                start, end, trans, m2, rt2, opacities[None], W, H, ts, offs2, fids2
            )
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

    from splatax.kernels.pair_sort import compact_sort_scan_by_depth, sort_pairs_by_tile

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
            return fully_fused_projection_2dgs(means, quats, scales, viewmats, Ks, 32, 32)
        return fully_fused_projection_with_ut(
            means, quats, scales, opacities, viewmats, Ks, 32, 32, camera_model="fisheye"
        )[:4]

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
                lambda *a: rasterize_to_pixels(*a[:4], W, H, 16, *a[4:]),
                spec(C, 100, 2),
                spec(C, 100, 3),
                spec(C, 100, D),
                spec(C, 100),
                spec(C, 68, 120, dtype=jnp.int32),
                spec(1000, dtype=jnp.int32),
            )
        else:
            x = spec(n, 15, 3)
            jax.eval_shape(lambda *a: adam(*a, None, 1e-3, 0.9, 0.999, 1e-15), x, x, x, x)


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_rasterizers_reject_unsupported_tile_sizes():
    """One block shades at most 16x16 pixels: a larger tile would be left partly unshaded."""
    from splatax.kernels.inference_fused import infer_rasterize_rgbt_f16_cute
    from splatax.kernels.rasterize import rasterize_3dgs_cute
    from splatax.kernels.rasterize_2dgs import rasterize_2dgs_cute
    from splatax.kernels.rasterize_eval3d import rasterize_eval3d_cute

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
