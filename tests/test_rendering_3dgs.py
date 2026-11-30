"""Tests for 3DGS rendering: CuTe vs JAX parity, all RenderModes, absgrad, JIT, BucketedSplats."""

from __future__ import annotations

import warnings

import jax
import jax.numpy as jnp
import pytest

from splatax import (
    RendererConfig,
    RendererConfig_MixedBatch,
    RendererConfig_ParallelBatch,
    accumulate,
    fully_fused_projection,
    isect_offset_encode,
    isect_tiles,
    quat_scale_to_covar_preci,
    rasterization,
    rasterization_inria_wrapper,
    rasterize_to_indices_in_range,
    rasterize_to_pixels,
    spherical_harmonics,
    spherical_harmonics_l0,
    spherical_harmonics_l1_plus,
    world_to_cam,
)
from splatax.training import BucketedSplats, pad_splats_to_bucket, unpad_grads_from_bucket


def _make_scene(N: int = 48, C: int = 2, sh_degree: int = 3, seed: int = 0):
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(seed), 5)
    means = jax.random.uniform(k1, (N, 3), minval=-1.2, maxval=1.2, dtype=jnp.float32)
    means = means.at[:, 2].add(4.0)
    quats = jax.random.normal(k2, (N, 4), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jax.random.uniform(k3, (N, 3), minval=0.05, maxval=0.25, dtype=jnp.float32)
    opacities = jax.random.uniform(k4, (N,), minval=0.2, maxval=0.9, dtype=jnp.float32)
    K_sh = (sh_degree + 1) ** 2
    colors = jax.random.normal(k5, (N, K_sh, 3), dtype=jnp.float32) * 0.25
    colors = colors.at[:, 0, :].add(0.5)

    viewmats = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (C, 4, 4)).copy()
    if C > 1:
        viewmats = viewmats.at[1, 0, 3].set(0.35)
    Ks = jnp.broadcast_to(
        jnp.array([[48.0, 0.0, 32.0], [0.0, 48.0, 24.0], [0.0, 0.0, 1.0]], dtype=jnp.float32),
        (C, 3, 3),
    )
    return means, quats, scales, opacities, colors, viewmats, Ks


@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("render_mode", ["RGB", "D", "ED", "RGB+D", "RGB+ED"])
@pytest.mark.parametrize("rasterize_mode", ["classic", "antialiased"])
def test_rasterization_modes_and_grads(packed, render_mode, rasterize_mode):
    means, quats, scales, opacities, colors, viewmats, Ks = _make_scene(N=32, C=2, sh_degree=2)
    width, height = 64, 48

    def fn(m, q, s, o, c):
        renders, alphas, meta = rasterization(
            means=m,
            quats=q,
            scales=s,
            opacities=o,
            colors=c,
            viewmats=viewmats,
            Ks=Ks,
            width=width,
            height=height,
            sh_degree=2,
            packed=packed,
            render_mode=render_mode,
            rasterize_mode=rasterize_mode,
        )
        return jnp.sum(renders**2) + jnp.sum(alphas**2), (renders, alphas, meta)

    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        (loss, (renders, alphas, meta)), grads = jax.value_and_grad(
            fn, argnums=(0, 1, 2, 3, 4), has_aux=True
        )(means, quats, scales, opacities, colors)

    expected_c = {"RGB": 3, "D": 1, "ED": 1, "RGB+D": 4, "RGB+ED": 4}[render_mode]
    assert renders.shape == (2, height, width, expected_c)
    assert alphas.shape == (2, height, width, 1)
    assert jnp.isfinite(loss)
    assert all(jnp.all(jnp.isfinite(g)) for g in grads)


@pytest.mark.gpu
@pytest.mark.parametrize("packed", [False, True])
@pytest.mark.parametrize("absgrad", [False, True])
def test_cute_vs_jax_3dgs_parity(packed, absgrad, monkeypatch):
    means, quats, scales, opacities, colors, viewmats, Ks = _make_scene(N=40, C=2, sh_degree=2)
    width, height = 64, 48
    bg = jnp.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]], dtype=jnp.float32)

    def run_backend(backend_name: str):
        monkeypatch.setenv("SPLATAX_BACKEND", backend_name)
        carrier = jnp.zeros((2, 40, 2), dtype=jnp.float32) if not packed else None

        def loss_fn(m, q, s, o, c, car):
            renders, alphas, _ = rasterization(
                means=m,
                quats=q,
                scales=s,
                opacities=o,
                colors=c,
                viewmats=viewmats,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=2,
                packed=packed,
                absgrad=absgrad,
                backgrounds=bg,
                means2d_grad_carrier=car,
            )
            return jnp.sum(renders**2) + 0.5 * jnp.sum(alphas**2), (renders, alphas)

        return jax.value_and_grad(
            loss_fn, argnums=(0, 1, 2, 3, 4, 5), has_aux=True, allow_int=True
        )(means, quats, scales, opacities, colors, carrier)

    (_, (r_jax, a_jax)), g_jax = run_backend("jax")
    (_, (r_cute, a_cute)), g_cute = run_backend("cute")

    assert jnp.allclose(r_cute, r_jax, atol=2e-4, rtol=1e-3)
    assert jnp.allclose(a_cute, a_jax, atol=2e-4, rtol=1e-3)
    for gj, gc in zip(g_jax[:5], g_cute[:5]):
        assert jnp.allclose(gc, gj, atol=2e-3, rtol=2e-2)
    if not packed:
        assert jnp.allclose(g_cute[5], g_jax[5], atol=2e-3, rtol=2e-2)
        if absgrad:
            assert jnp.all(g_cute[5] >= -1e-6)


def test_sh_degrees_0_to_4_and_split_l0_l1():
    k1, k2 = jax.random.split(jax.random.key(7))
    means = jax.random.normal(k1, (32, 3), dtype=jnp.float32)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    for deg in range(5):
        K = (deg + 1) ** 2
        coeffs = jax.random.normal(k2, (32, K, 3), dtype=jnp.float32)
        rgb = spherical_harmonics(deg, means, viewmats, coeffs)
        assert rgb.shape == (1, 32, 3)
        assert jnp.all(jnp.isfinite(rgb))

        l0 = spherical_harmonics_l0(coeffs[:, :1, :])
        if deg == 0:
            assert jnp.allclose(rgb[0], l0, atol=1e-6)
        else:
            l1p = spherical_harmonics_l1_plus(deg, means, viewmats, coeffs[:, 1:, :])
            assert jnp.allclose(rgb, l0[None] + l1p, atol=1e-5)


def test_extra_signals_masks_and_inria_wrapper():
    means, quats, scales, opacities, colors, viewmats, Ks = _make_scene(N=24, C=1, sh_degree=1)
    width, height = 32, 32
    extra = jax.random.uniform(jax.random.key(9), (24, 4), dtype=jnp.float32)

    renders, alphas, meta = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=1,
        extra_signals=extra,
    )
    assert renders.shape == (1, height, width, 3)
    assert "render_extra_signals" in meta and meta["render_extra_signals"].shape == (
        1,
        height,
        width,
        4,
    )

    # Tile masks on rasterize_to_pixels
    radii, means2d, depths, conics, _ = fully_fused_projection(
        means, None, quats, scales, viewmats, Ks, width, height, packed=False
    )
    _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, 16, 2, 2)
    isect_offsets = isect_offset_encode(isect_ids, 1, 2, 2)
    masks = jnp.ones((1, 2, 2), dtype=jnp.bool_).at[0, 0, 0].set(False)
    r_masked, _ = rasterize_to_pixels(
        means2d,
        conics,
        jnp.ones((1, 24, 3), dtype=jnp.float32),
        opacities[None],
        width,
        height,
        16,
        isect_offsets,
        flatten_ids,
        masks=masks,
    )
    assert jnp.allclose(r_masked[0, :16, :16, :], 0.0)

    # INRIA wrapper
    rgb_inria, alpha_inria, _ = rasterization_inria_wrapper(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        sh_degree=1,
    )
    assert rgb_inria.shape == (1, height, width, 3)
    assert alpha_inria.shape == (1, height, width, 1)


def test_primitives_accumulate_jit_and_bucketed_splats():
    means, quats, scales, opacities, colors, viewmats, Ks = _make_scene(N=20, C=1, sh_degree=0)
    width, height = 32, 32
    covars, precis = quat_scale_to_covar_preci(quats, scales)
    assert covars.shape == (20, 3, 3) and precis.shape == (20, 3, 3)
    mc, cc = world_to_cam(means, covars, viewmats)
    assert mc.shape == (1, 20, 3) and cc.shape == (1, 20, 3, 3)

    # Accumulate helper via rasterize_to_indices_in_range
    radii, means2d, depths, conics, _ = fully_fused_projection(
        means, None, quats, scales, viewmats, Ks, width, height, packed=False
    )
    _, isect_ids, flatten_ids = isect_tiles(means2d, radii, depths, 16, 2, 2)
    offsets = isect_offset_encode(isect_ids, 1, 2, 2)
    g_ids, px_ids, im_ids = rasterize_to_indices_in_range(
        0,
        5,
        jnp.ones((1, height, width), dtype=jnp.float32),
        means2d,
        conics,
        opacities[None],
        width,
        height,
        16,
        offsets,
        flatten_ids,
    )
    rgb0 = spherical_harmonics(0, means, viewmats, colors)
    acc_r, acc_a = accumulate(
        means2d,
        conics,
        opacities[None],
        rgb0,
        g_ids,
        px_ids,
        im_ids,
        width,
        height,
    )
    assert acc_r.shape == (1, height, width, 3) and acc_a.shape == (1, height, width, 1)

    # Static max_isects under @jax.jit
    @jax.jit
    def jit_render(m, q, s, o, c):
        r, m2d, d, cn, _ = fully_fused_projection(
            m, None, q, s, viewmats, Ks, width, height, packed=False
        )
        t_w = (width + 15) // 16
        t_h = (height + 15) // 16
        _, isect_i, flat_i = isect_tiles(m2d, r, d, 16, t_w, t_h, max_isects=4096)
        offs = isect_offset_encode(isect_i, 1, t_w, t_h)
        return rasterize_to_pixels(m2d, cn, c[None], o[None], width, height, 16, offs, flat_i)

    out_rgb, out_a = jit_render(means, quats, scales, opacities, jnp.ones((20, 3)))
    assert out_rgb.shape == (1, height, width, 3) and jnp.all(jnp.isfinite(out_rgb))
    assert out_a.shape == (1, height, width, 1)

    # BucketedSplats
    bucketed = pad_splats_to_bucket({"means": means, "opacities": opacities}, min_bucket=32)
    assert isinstance(bucketed, BucketedSplats)
    assert bucketed.capacity == 32
    assert bucketed.n_active == 20
    unpacked = unpad_grads_from_bucket(bucketed.padded, bucketed.n_active)
    assert jnp.allclose(unpacked["means"], means)

    # RendererConfig dataclasses
    with pytest.raises(TypeError):
        RendererConfig()
    cfg_m = RendererConfig_MixedBatch()
    cfg_p = RendererConfig_ParallelBatch()
    assert isinstance(cfg_m, RendererConfig) and isinstance(cfg_p, RendererConfig)
