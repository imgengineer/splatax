# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""P1.3 GPU kernel & inference optimization tests (packed proj, FP16 SH, sparse/IDs, HiGS macro-tile)."""

from __future__ import annotations

import contextlib
import os

import jax
import jax.numpy as jnp
import numpy as np
import pytest

import splatax.experimental.render.functional.gaussian_inference as gi_mod
from splatax import (
    build_sparse_tile_layout,
    fully_fused_projection,
    fully_fused_projection_2dgs,
    isect_offset_encode,
    isect_tiles,
    isect_tiles_sparse,
    rasterization,
    rasterization_2dgs,
    rasterize_contributing_gaussian_ids,
    rasterize_contributing_gaussian_ids_sparse,
    rasterize_num_contributing_gaussians,
    rasterize_num_contributing_gaussians_sparse,
    rasterize_to_indices_in_range,
    rasterize_to_indices_in_range_2dgs,
    rasterize_to_pixels_sparse,
    rasterize_top_contributing_gaussian_ids,
    rasterize_top_contributing_gaussian_ids_sparse,
    spherical_harmonics,
)
from splatax._ops import _cute_available
from splatax.experimental.render import (
    GaussianInferenceRenderer,
    rasterize_gaussian_inference_scene,
)
from splatax.scene import GaussianInferenceScene

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.cute,
    pytest.mark.skipif(not _cute_available(), reason="CuTe GPU backend required"),
]


@contextlib.contextmanager
def use_backend(name: str):
    prev = os.environ.get("SPLATAX_BACKEND")
    os.environ["SPLATAX_BACKEND"] = name
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("SPLATAX_BACKEND", None)
        else:
            os.environ["SPLATAX_BACKEND"] = prev


def _make_scene(seed: int = 10, B: int = 2, C: int = 2, N: int = 32, W: int = 64, H: int = 48):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    means = jax.random.uniform(k1, (B, N, 3), minval=-1.0, maxval=1.0, dtype=jnp.float32)
    means = means.at[..., 2].set(
        jax.random.uniform(k2, (B, N), minval=-0.4, maxval=4.5, dtype=jnp.float32)
    )
    quats = jax.random.normal(k3, (B, N, 4), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jax.random.uniform(k4, (B, N, 3), minval=0.06, maxval=0.2, dtype=jnp.float32)
    opas = jax.random.uniform(k5, (B, N), minval=0.05, maxval=0.85, dtype=jnp.float32)
    vm = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (B, C, 4, 4)).copy()
    vm = vm.at[..., 0, 3].set(jnp.linspace(-0.2, 0.2, C, dtype=jnp.float32)[None, :])
    Ks = jnp.broadcast_to(
        jnp.array([[W * 0.8, 0.0, W * 0.5], [0.0, H * 0.8, H * 0.5], [0.0, 0.0, 1.0]], jnp.float32),
        (B, C, 3, 3),
    ).copy()
    return means, quats, scales, opas, vm, Ks


@pytest.mark.parametrize("B,C", [(1, 1), (2, 3)])
@pytest.mark.parametrize("camera_model", ["pinhole", "ortho"])
@pytest.mark.parametrize("use_covars", [False, True])
def test_packed_projection_3dgs_cute_parity(B: int, C: int, camera_model: str, use_covars: bool):
    W, H = 64, 48
    means, quats, scales, opas, vm, Ks = _make_scene(seed=101 + B + C, B=B, C=C, N=36, W=W, H=H)
    covars = None
    if use_covars:
        # Build valid SPD [B, N, 3, 3] covariances
        a = jax.random.normal(jax.random.PRNGKey(5), (B, 36, 3, 3), dtype=jnp.float32) * 0.08
        covars = jnp.einsum("...ij,...kj->...ik", a, a) + 0.01 * jnp.eye(3, dtype=jnp.float32)

    def _loss(m, q, s, cov, v):
        b_i, c_i, g_i, ind, r, m2d, d, con, comp = fully_fused_projection(
            m,
            cov if use_covars else None,
            None if use_covars else q,
            None if use_covars else s,
            v,
            Ks,
            W,
            H,
            packed=True,
            calc_compensations=True,
            camera_model=camera_model,
            opacities=opas,
        )
        val = (
            jnp.sum(m2d * m2d) * 1e-3
            + jnp.sum(d * d)
            + jnp.sum(con * con) * 1e-2
            + jnp.sum(comp * comp)
        )
        return val, (b_i, c_i, g_i, ind, r, m2d, d, con, comp)

    argnums = (0, 3, 4) if use_covars else (0, 1, 2, 4)
    with use_backend("jax"):
        (_, aux_j), g_j = jax.value_and_grad(_loss, argnums=argnums, has_aux=True)(
            means, quats, scales, covars, vm
        )
    with use_backend("cute"):
        (_, aux_c), g_c = jax.value_and_grad(_loss, argnums=argnums, has_aux=True)(
            means, quats, scales, covars, vm
        )

    for i in range(5):
        np.testing.assert_array_equal(np.asarray(aux_c[i]), np.asarray(aux_j[i]))
    for i in range(5, 9):
        np.testing.assert_allclose(np.asarray(aux_c[i]), np.asarray(aux_j[i]), atol=2e-3, rtol=2e-3)
    for gc, gj in zip(g_c, g_j, strict=True):
        np.testing.assert_allclose(np.asarray(gc), np.asarray(gj), atol=5e-3, rtol=5e-3)


@pytest.mark.parametrize("B,C", [(1, 1), (2, 2)])
def test_packed_projection_2dgs_and_e2e_rasterization_cute_parity(B: int, C: int):
    W, H = 48, 40
    means, quats, scales, opas, vm, Ks = _make_scene(seed=202 + C, B=B, C=C, N=30, W=W, H=H)
    colors = jax.random.uniform(jax.random.PRNGKey(203), (B, 30, 4, 3), dtype=jnp.float32)

    def _loss_proj(m, q, s, v):
        b_i, c_i, g_i, ind, r, m2d, d, rt, nor = fully_fused_projection_2dgs(
            m, q, s, v, Ks, W, H, packed=True
        )
        val = jnp.sum(m2d**2) * 1e-3 + jnp.sum(d**2) + jnp.sum(rt**2) * 1e-3 + jnp.sum(nor**2)
        return val, (b_i, c_i, g_i, ind, r, m2d, d, rt, nor)

    with use_backend("jax"):
        (_, aux_j), g_j = jax.value_and_grad(_loss_proj, argnums=(0, 1, 2, 3), has_aux=True)(
            means, quats, scales, vm
        )
    with use_backend("cute"):
        (_, aux_c), g_c = jax.value_and_grad(_loss_proj, argnums=(0, 1, 2, 3), has_aux=True)(
            means, quats, scales, vm
        )
    for i in range(5):
        np.testing.assert_array_equal(np.asarray(aux_c[i]), np.asarray(aux_j[i]))
    for i in range(5, 9):
        np.testing.assert_allclose(np.asarray(aux_c[i]), np.asarray(aux_j[i]), atol=2e-3, rtol=2e-3)
    for gc, gj in zip(g_c, g_j, strict=True):
        np.testing.assert_allclose(np.asarray(gc), np.asarray(gj), atol=5e-3, rtol=5e-3)

    # End-to-end rasterization(..., packed=True) and rasterization_2dgs(..., packed=True)
    for fn in (rasterization, rasterization_2dgs):

        def _loss_e2e(m, q, s, o, c, v):
            out = fn(m, q, s, o, c, v, Ks, W, H, sh_degree=1, packed=True)
            return jnp.sum(out[0] ** 2) + 0.5 * jnp.sum(out[1])

        with use_backend("jax"):
            vj, gj = jax.value_and_grad(_loss_e2e, argnums=(0, 1, 2, 3, 4, 5))(
                means, quats, scales, opas, colors, vm
            )
        with use_backend("cute"):
            vc, gc = jax.value_and_grad(_loss_e2e, argnums=(0, 1, 2, 3, 4, 5))(
                means, quats, scales, opas, colors, vm
            )
        np.testing.assert_allclose(float(vc), float(vj), atol=1e-2, rtol=1e-2)
        for a, b in zip(gc, gj, strict=True):
            np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("c_dtype", [jnp.float16, jnp.bfloat16])
@pytest.mark.parametrize("deg", [0, 2, 3, 4])
def test_sh_fp16_bf16_cute_parity(c_dtype, deg: int):
    means = jax.random.normal(jax.random.PRNGKey(301), (1, 96, 3), dtype=jnp.float32)
    vm = jnp.eye(4, dtype=jnp.float32)[None, None]
    coeffs = jax.random.normal(jax.random.PRNGKey(302), (1, 96, 25, 3), dtype=jnp.float32).astype(
        c_dtype
    )
    sh0, shN = coeffs[:, :, :1, :], coeffs[:, :, 1:, :]

    # Dense + split
    def _f_split(m, c0, cN, v):
        out = spherical_harmonics(deg, m, v, (c0, cN), clamp_rgb=True)
        return jnp.sum(out * out), out

    with use_backend("jax"):
        (_vj, oj), gj = jax.value_and_grad(_f_split, argnums=(0, 1, 2, 3), has_aux=True)(
            means, sh0, shN, vm
        )
    with use_backend("cute"):
        (_vc, oc), gc = jax.value_and_grad(_f_split, argnums=(0, 1, 2, 3), has_aux=True)(
            means, sh0, shN, vm
        )
    assert oc.dtype == jnp.float32
    assert gc[1].dtype == c_dtype and gc[2].dtype == c_dtype
    np.testing.assert_allclose(np.asarray(oc), np.asarray(oj), atol=2e-2, rtol=2e-2)
    for a, b in zip(gc, gj, strict=True):
        np.testing.assert_allclose(
            np.asarray(a, np.float32), np.asarray(b, np.float32), atol=5e-2, rtol=2e-2
        )

    # Packed
    gids = jnp.arange(0, 96, 3, dtype=jnp.int32)
    bids = jnp.zeros_like(gids)
    cids = jnp.zeros_like(gids)
    cp = coeffs[0, gids]

    def _f_packed(m, c, v):
        out = spherical_harmonics(deg, m, v, c, batch_ids=bids, camera_ids=cids, gaussian_ids=gids)
        return jnp.sum(out * out), out

    with use_backend("jax"):
        (_, opj), gpj = jax.value_and_grad(_f_packed, argnums=(0, 1, 2), has_aux=True)(
            means, cp, vm
        )
    with use_backend("cute"):
        (_, opc), gpc = jax.value_and_grad(_f_packed, argnums=(0, 1, 2), has_aux=True)(
            means, cp, vm
        )
    assert gpc[1].dtype == c_dtype
    np.testing.assert_allclose(np.asarray(opc), np.asarray(opj), atol=2e-2, rtol=2e-2)
    for a, b in zip(gpc, gpj, strict=True):
        np.testing.assert_allclose(
            np.asarray(a, np.float32), np.asarray(b, np.float32), atol=5e-2, rtol=2e-2
        )


def test_sparse_and_contributing_ids_and_indices_cute_vs_jax_parity():
    """Verify all 10 CuTe sparse / contributing-ID / indices-in-range kernels match Pure JAX."""
    W, H, ts = 48, 36, 16
    tw, th = (W + ts - 1) // ts, (H + ts - 1) // ts
    means, quats, scales, opas, vm, Ks = _make_scene(seed=401, B=1, C=2, N=40, W=W, H=H)
    means, quats, scales, opas, vm, Ks = means[0], quats[0], scales[0], opas[0], vm[0], Ks[0]
    colors = jax.random.uniform(jax.random.PRNGKey(402), (2, 40, 3), dtype=jnp.float32)
    bg = jnp.array([[0.1, 0.2, 0.3], [0.4, 0.1, 0.2]], dtype=jnp.float32)
    masks = jnp.ones((2, th, tw), dtype=jnp.bool_).at[1, 0, 0].set(False)

    with use_backend("cute"):
        rad, m2d, dep, con, _ = fully_fused_projection(
            means, None, quats, scales, vm, Ks, W, H, packed=False
        )
        _, isect_ids, fids = isect_tiles(m2d, rad, dep, ts, tw, th)
        offsets = isect_offset_encode(isect_ids, 2, tw, th)

    opas_2 = jnp.broadcast_to(opas[None], (2, 40))
    pixels = jnp.array([[2, 3], [10, 12], [18, 22], [30, 40], [5, 7], [25, 35]], dtype=jnp.int32)
    img_ids = jnp.array([0, 0, 0, 1, 1, 1], dtype=jnp.int32)
    active, tmask, tpm, tpc, pmap = build_sparse_tile_layout(pixels, img_ids, 2, ts, tw, th)

    # 1. isect_tiles_sparse
    with use_backend("jax"):
        off_j, fids_j = isect_tiles_sparse(m2d, rad, dep, tmask, active, 2, ts, tw, th)
    with use_backend("cute"):
        off_c, fids_c = isect_tiles_sparse(m2d, rad, dep, tmask, active, 2, ts, tw, th)
    np.testing.assert_array_equal(np.asarray(off_c), np.asarray(off_j))
    np.testing.assert_array_equal(np.asarray(fids_c), np.asarray(fids_j))

    # 2. rasterize_to_pixels_sparse fwd + bwd (with backgrounds & masks)
    def _sp_loss(m2, cn, cl, op, b):
        rgb, alp = rasterize_to_pixels_sparse(
            m2,
            cn,
            cl,
            op,
            img_ids,
            active,
            off_j,
            fids_j,
            tpm,
            tpc,
            pmap,
            W,
            H,
            ts,
            tw,
            th,
            backgrounds=b,
            masks=masks,
        )
        return jnp.sum(rgb * rgb) + 0.5 * jnp.sum(alp), (rgb, alp)

    with use_backend("jax"):
        (_, (rj, aj)), gj = jax.value_and_grad(_sp_loss, argnums=(0, 1, 2, 3, 4), has_aux=True)(
            m2d, con, colors, opas_2, bg
        )
    with use_backend("cute"):
        (_, (rc, ac)), gc = jax.value_and_grad(_sp_loss, argnums=(0, 1, 2, 3, 4), has_aux=True)(
            m2d, con, colors, opas_2, bg
        )
    np.testing.assert_allclose(np.asarray(rc), np.asarray(rj), atol=2e-4, rtol=2e-4)
    np.testing.assert_allclose(np.asarray(ac), np.asarray(aj), atol=2e-4, rtol=2e-4)
    for a, b in zip(gc, gj, strict=True):
        np.testing.assert_allclose(np.asarray(a), np.asarray(b), atol=2e-3, rtol=2e-3)

    # 3. Dense & sparse contributing Gaussian queries (num, all-ids, top-k)
    with use_backend("jax"):
        num_dj, alp_dj = rasterize_num_contributing_gaussians(
            m2d, con, opas_2, W, H, ts, offsets, fids
        )
        ids_dj, w_dj = rasterize_contributing_gaussian_ids(
            m2d, con, opas_2, W, H, ts, offsets, fids, num_dj
        )
        top_dj, tw_dj = rasterize_top_contributing_gaussian_ids(
            m2d, con, opas_2, W, H, ts, offsets, fids, 4
        )
        num_sj, alp_sj = rasterize_num_contributing_gaussians_sparse(
            m2d, con, opas_2, active, off_j, fids_j, tpm, tpc, pmap, W, H, ts, tw, th
        )
        ids_sj, w_sj = rasterize_contributing_gaussian_ids_sparse(
            m2d, con, opas_2, active, off_j, fids_j, tpm, tpc, pmap, num_sj, W, H, ts, tw, th
        )
        top_sj, tw_sj = rasterize_top_contributing_gaussian_ids_sparse(
            m2d, con, opas_2, active, off_j, fids_j, tpm, tpc, pmap, 4, W, H, ts, tw, th
        )
    with use_backend("cute"):
        num_dc, alp_dc = rasterize_num_contributing_gaussians(
            m2d, con, opas_2, W, H, ts, offsets, fids
        )
        ids_dc, w_dc = rasterize_contributing_gaussian_ids(
            m2d, con, opas_2, W, H, ts, offsets, fids, num_dc
        )
        top_dc, tw_dc = rasterize_top_contributing_gaussian_ids(
            m2d, con, opas_2, W, H, ts, offsets, fids, 4
        )
        num_sc, alp_sc = rasterize_num_contributing_gaussians_sparse(
            m2d, con, opas_2, active, off_c, fids_c, tpm, tpc, pmap, W, H, ts, tw, th
        )
        ids_sc, w_sc = rasterize_contributing_gaussian_ids_sparse(
            m2d, con, opas_2, active, off_c, fids_c, tpm, tpc, pmap, num_sc, W, H, ts, tw, th
        )
        top_sc, tw_sc = rasterize_top_contributing_gaussian_ids_sparse(
            m2d, con, opas_2, active, off_c, fids_c, tpm, tpc, pmap, 4, W, H, ts, tw, th
        )

    np.testing.assert_array_equal(np.asarray(num_dc), np.asarray(num_dj))
    np.testing.assert_allclose(np.asarray(alp_dc), np.asarray(alp_dj), atol=2e-4)
    np.testing.assert_array_equal(np.asarray(ids_dc), np.asarray(ids_dj))
    np.testing.assert_allclose(np.asarray(w_dc), np.asarray(w_dj), atol=2e-4)
    np.testing.assert_array_equal(np.asarray(top_dc), np.asarray(top_dj))
    np.testing.assert_allclose(np.asarray(tw_dc), np.asarray(tw_dj), atol=2e-4)

    np.testing.assert_array_equal(np.asarray(num_sc), np.asarray(num_sj))
    np.testing.assert_allclose(np.asarray(alp_sc), np.asarray(alp_sj), atol=2e-4)
    np.testing.assert_array_equal(np.asarray(ids_sc), np.asarray(ids_sj))
    np.testing.assert_allclose(np.asarray(w_sc), np.asarray(w_sj), atol=2e-4)
    np.testing.assert_array_equal(np.asarray(top_sc), np.asarray(top_sj))
    np.testing.assert_allclose(np.asarray(tw_sc), np.asarray(tw_sj), atol=2e-4)

    # 4. rasterize_to_indices_in_range (3DGS & 2DGS)
    trans = jnp.ones((2, H, W), dtype=jnp.float32)
    with use_backend("jax"):
        g3j, p3j, i3j = rasterize_to_indices_in_range(
            0, 1, trans, m2d, con, opas_2, W, H, ts, offsets, fids
        )
    with use_backend("cute"):
        g3c, p3c, i3c = rasterize_to_indices_in_range(
            0, 1, trans, m2d, con, opas_2, W, H, ts, offsets, fids
        )
    np.testing.assert_array_equal(np.asarray(g3c), np.asarray(g3j))
    np.testing.assert_array_equal(np.asarray(p3c), np.asarray(p3j))
    np.testing.assert_array_equal(np.asarray(i3c), np.asarray(i3j))

    rad2, m2d2, dep2, rt2, _ = fully_fused_projection_2dgs(means, quats, scales, vm, Ks, W, H)
    _, ids2, fids2 = isect_tiles(m2d2, rad2, dep2, ts, tw, th)
    off2 = isect_offset_encode(ids2, 2, tw, th)
    with use_backend("jax"):
        g2j, p2j, i2j = rasterize_to_indices_in_range_2dgs(
            0, 1, trans, m2d2, rt2, opas_2, W, H, ts, off2, fids2
        )
    with use_backend("cute"):
        g2c, p2c, i2c = rasterize_to_indices_in_range_2dgs(
            0, 1, trans, m2d2, rt2, opas_2, W, H, ts, off2, fids2
        )
    np.testing.assert_array_equal(np.asarray(g2c), np.asarray(g2j))
    np.testing.assert_array_equal(np.asarray(p2c), np.asarray(p2j))
    np.testing.assert_array_equal(np.asarray(i2c), np.asarray(i2j))


@pytest.mark.parametrize("sh_comp", ["none", "32b", "16b"])
@pytest.mark.parametrize("with_bg", [False, True])
def test_experimental_render_higs_macro16_sh3_cache_and_backend_key(
    sh_comp: str, with_bg: bool, monkeypatch
):
    """Verify HiGS two-level macro-16 parity, SH3 compression caching, and backend-aware JIT cache."""
    # Use non-multiple-of-16 dimensions to stress boundary handling in 4-warp macro-16 kernel!
    W, H = 53, 37
    means, quats, scales, opas, vm, Ks = _make_scene(seed=501, B=1, C=1, N=48, W=W, H=H)
    means, quats, scales, opas, vm, Ks = means[0], quats[0], scales[0], opas[0], vm[0, 0], Ks[0, 0]
    sh_coeffs = jax.random.normal(jax.random.PRNGKey(502), (48, 16, 3), dtype=jnp.float32) * 0.4
    bg = jnp.array([0.2, 0.3, 0.4], dtype=jnp.float32) if with_bg else None

    scene = GaussianInferenceScene.from_gaussian_tensors(
        id="higs_test",
        means=means,
        quats=quats,
        scales=scales,
        opacities=opas,
        colors=sh_coeffs,
        sh_degree=3,
        sh_compression=sh_comp,
    )

    # Spy compress_sh3 to verify it runs AT MOST ONCE per scene snapshot across stateless + stateful!
    compress_calls = []
    orig_compress = gi_mod.compress_sh3

    def _spy_compress(*args, **kwargs):
        compress_calls.append(True)
        return orig_compress(*args, **kwargs)

    monkeypatch.setattr(gi_mod, "compress_sh3", _spy_compress)

    # 1. Stateless rasterize_gaussian_inference_scene (tile_size=8 -> HiGS macro-16 on CuTe)
    with use_backend("jax"):
        ret_j = rasterize_gaussian_inference_scene(
            scene, viewmat=vm, K=Ks, width=W, height=H, tile_size=8, background=bg
        )
    with use_backend("cute"):
        ret_c1 = rasterize_gaussian_inference_scene(
            scene, viewmat=vm, K=Ks, width=W, height=H, tile_size=8, background=bg
        )
        ret_c2 = rasterize_gaussian_inference_scene(
            scene, viewmat=vm, K=Ks, width=W, height=H, tile_size=8, background=bg
        )
    np.testing.assert_allclose(
        np.asarray(ret_c1.frame), np.asarray(ret_j.frame), atol=5e-3, rtol=5e-3
    )
    np.testing.assert_allclose(
        np.asarray(ret_c1.metadata["alpha"]),
        np.asarray(ret_j.metadata["alpha"]),
        atol=5e-3,
        rtol=5e-3,
    )
    np.testing.assert_array_equal(np.asarray(ret_c1.frame), np.asarray(ret_c2.frame))

    # 2. Stateful GaussianInferenceRenderer (tile_size=8 -> HiGS macro-16 FP16 RGBT) + backend key
    renderer = GaussianInferenceRenderer(scene, tile_size=8)
    with use_backend("cute"):
        st_c = renderer.render(viewmat=vm, K=Ks, width=W, height=H, background=bg)
    with use_backend("jax"):
        st_j = renderer.render(viewmat=vm, K=Ks, width=W, height=H, background=bg)
    assert len(renderer._jit_cache) == 2, "Expected distinct JIT cache entries per backend"
    assert st_c.frame.dtype == jnp.float16
    np.testing.assert_allclose(
        np.asarray(st_c.frame, np.float32), np.asarray(st_j.frame, np.float32), atol=1e-2, rtol=1e-2
    )

    if sh_comp == "none":
        assert len(compress_calls) == 0
    else:
        assert len(compress_calls) == 1, (
            f"Expected compress_sh3 once (cached), got {len(compress_calls)}"
        )
