# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for rendering packed Gaussians."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from splatax import ActivatedGaussians, Cameras, Gaussians, RenderConfig, inference, render


def _gaussians(n: int, seed: int) -> Gaussians:
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(seed), 5)
    means = jax.random.uniform(k1, (n, 3), minval=-0.8, maxval=0.8, dtype=jnp.float32)
    return Gaussians(
        means=means.at[:, 2].add(3.5),
        quats=jax.random.normal(k2, (n, 4), dtype=jnp.float32),
        log_scales=jax.random.uniform(k3, (n, 3), minval=-2.5, maxval=-1.2, dtype=jnp.float32),
        logit_opacities=jax.random.uniform(k4, (n,), minval=-0.5, maxval=1.5, dtype=jnp.float32),
        sh0=jax.random.normal(k5, (n, 1, 3), dtype=jnp.float32) * 0.2,
        shN=jax.random.normal(k1, (n, 15, 3), dtype=jnp.float32) * 0.05,
    )


def _camera(size: int = 32) -> Cameras:
    K = jnp.array([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    return Cameras(jnp.eye(4, dtype=jnp.float32)[None], K[None], size, size)


@pytest.mark.parametrize("sh_compression", ["none", "32b", "16b"])
def test_inference_matches_render(sh_compression):
    gaussians, camera = _gaussians(24, seed=4), _camera()
    if sh_compression == "16b":  # keeps the luminance only
        gray = jnp.mean(gaussians.shN, axis=-1, keepdims=True)
        gaussians = gaussians.replace(shN=jnp.repeat(gray, 3, axis=-1))
    packed = inference.pack(gaussians, sh_compression=sh_compression)
    assert packed.means.shape == (3, 24) and packed.means.dtype == jnp.float32
    assert packed.quats_scales_opacities.shape == (24, 8)
    assert packed.quats_scales_opacities.dtype == jnp.float16
    colors = {"none": (24, 16, 3), "32b": (48, 4), "16b": (24, 4)}[sh_compression]
    assert packed.colors.shape == colors

    background = jnp.array([0.2, 0.5, 0.9])
    want = render(gaussians, camera, background=background)
    for dtype in (jnp.float16, jnp.float32):
        for tile_size in (None, 8, 16):
            config = RenderConfig(tile_size=tile_size)
            out = inference.render(packed, camera, config, background=background, dtype=dtype)
            assert out.rgbt.shape == (1, 32, 32, 4) and out.rgbt.dtype == dtype
            assert not out.overflow
            np.testing.assert_allclose(out.rgbt[..., :3], want.rgb, atol=2e-2)
            np.testing.assert_allclose(out.rgbt[..., 3:], 1.0 - want.alpha, atol=5e-3)
    traced = jax.jit(inference.render, static_argnums=2)(
        packed, camera, RenderConfig(), background=background
    )
    np.testing.assert_allclose(traced.rgbt[..., :3], want.rgb, atol=2e-2)


@pytest.mark.gpu
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("cute", marks=pytest.mark.cute),
        pytest.param("pallas", marks=pytest.mark.pallas),
    ],
)
def test_inference_of_a_crowded_tile(monkeypatch, backend):
    """With Pallas, several blocks share the work of a tile with more than 3,072 Gaussians."""
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    gaussians, camera = _gaussians(5000, seed=6), _camera(128)
    # Small and faint, so that the last ones in the tile still contribute.
    gaussians = gaussians.replace(
        log_scales=gaussians.log_scales - 1, logit_opacities=jnp.full((5000,), -3.5)
    )
    camera = camera.replace(Ks=camera.Ks.at[:, :2, 2].set(24.0))  # middle of the tile
    want = render(gaussians, camera, RenderConfig(tile_size=16, info=True))
    tiles = want.info.tiles
    assert jnp.diff(tiles.offsets.ravel(), append=tiles.num_pairs).max() > 4500
    assert want.alpha[0, 24, 24] < 0.95
    packed = inference.pack(gaussians)
    for tile_size in (8, 16):
        got = inference.render(packed, camera, RenderConfig(tile_size=tile_size))
        np.testing.assert_allclose(got.rgbt[..., :3], want.rgb, atol=5e-3)
        np.testing.assert_allclose(got.rgbt[..., 3:], 1.0 - want.alpha, atol=5e-3)
    if backend == "pallas":  # One kernel writes both types.
        exact = inference.render(packed, camera, dtype=jnp.float32).rgbt
        assert exact.dtype == jnp.float32
        np.testing.assert_array_equal(np.asarray(exact).astype(np.float16), got.rgbt)


@pytest.mark.gpu
@pytest.mark.pallas
def test_inference_culling_is_exact(monkeypatch):
    """Leaving out blocks of pixels that a Gaussian does not reach changes no pixel."""
    from splatax._src.pallas import _inference_common

    monkeypatch.setenv("SPLATAX_BACKEND", "pallas")
    n, rng = 4000, np.random.default_rng(0)
    gaussians, camera = _gaussians(n, seed=5), _camera(160)
    # From tiny ones to needles as long as the image, with opacities around the threshold
    sizes = np.exp(rng.uniform(np.log(1e-3), np.log(1.0), (n, 3)))
    faint = np.log(rng.uniform(0.8, 3.0, n) / 255.0)
    gaussians = gaussians.replace(
        means=gaussians.means * jnp.array([2.5, 2.5, 1.0]),
        log_scales=jnp.asarray(np.log(sizes), jnp.float32),
        logit_opacities=jnp.asarray(
            np.where(rng.random(n) < 0.5, faint, rng.uniform(-5.0, -1.0, n)), jnp.float32
        ),
    )
    camera = camera.replace(Ks=camera.Ks.at[:, :2, 2].set(80.0))
    packed = inference.pack(gaussians)

    def image():
        return np.asarray(jax.jit(lambda: inference.render(packed, camera).rgbt)())

    got = image()
    want = np.asarray(render(gaussians, camera, RenderConfig(tile_size=16)).rgb)
    np.testing.assert_allclose(got[..., :3], want, atol=1e-2)
    assert 0.01 < got[..., 3].min() < 0.9  # No pixel ends early.
    # Without a known ellipse, each Gaussian gets all pixels of its tiles.
    monkeypatch.setattr(_inference_common, "_CULL_Q_MAX", 0.0)
    np.testing.assert_array_equal(image(), got)


def test_inference_of_lower_degrees_and_plain_colors():
    gaussians, camera = _gaussians(24, seed=4), _camera()
    for sh_degree in range(4):
        config = RenderConfig(sh_degree=sh_degree)
        want = render(gaussians, camera, config).rgb
        kept = inference.pack(gaussians, sh_degree=sh_degree)
        np.testing.assert_allclose(inference.render(kept, camera).rgbt[..., :3], want, atol=5e-3)
        limited = inference.render(inference.pack(gaussians), camera, config)
        np.testing.assert_allclose(limited.rgbt[..., :3], want, atol=5e-3)
    with pytest.raises(ValueError, match="sh_degree"):
        inference.render(inference.pack(gaussians, sh_degree=1), camera, RenderConfig(sh_degree=2))

    colors = jax.random.uniform(jax.random.key(0), (24, 3))
    want = render(gaussians, camera, colors=colors).rgb
    plain = inference.pack(gaussians, colors=colors)
    np.testing.assert_allclose(inference.render(plain, camera).rgbt[..., :3], want, atol=5e-3)


def test_inference_rejects_what_it_cannot_render():
    gaussians, camera = _gaussians(8, seed=4), _camera()
    packed = inference.pack(gaussians)
    for config, message in (
        (RenderConfig(method="2dgs"), "cannot change method"),
        (RenderConfig(depth="expected"), "cannot change depth"),
        (RenderConfig(antialiased=True), "cannot change antialiased"),
        (RenderConfig(tile_size=4), "tile_size=4"),
    ):
        with pytest.raises(ValueError, match=message):
            inference.render(packed, camera, config)
    two = jax.tree.map(lambda x: jnp.concatenate([x, x]), camera)
    for bad in (two, camera.replace(model="fisheye")):
        with pytest.raises(ValueError, match="one pinhole camera"):
            inference.render(packed, bad)
    with pytest.raises(ValueError, match="neither float16 nor float32"):
        inference.render(packed, camera, dtype=jnp.float64)
    with pytest.raises(ValueError, match="degree 3"):
        inference.pack(gaussians, sh_degree=2, sh_compression="32b")
    g = gaussians
    g = ActivatedGaussians(g.means, g.quats, g.scales, g.opacities, g.sh0, g.shN)
    for name, value in (("means", jnp.nan), ("scales", -0.1), ("opacities", 1.5)):
        values = getattr(g, name)
        broken = g.replace(**{name: values.at[(3, 1)[: values.ndim]].set(value)})
        with pytest.raises(ValueError, match=f"not finite.*'{name}': 1"):
            inference.pack(broken)
    large = g.replace(scales=g.scales.at[3, 1].set(1e6))
    with pytest.warns(UserWarning, match="range of float16.*'scales': 1"):
        assert jnp.isfinite(inference.pack(large).quats_scales_opacities).all()
