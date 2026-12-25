# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for scenes of several components and for rendering packed Gaussians."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from splatax import ActivatedGaussians, Cameras, Gaussians, RenderConfig, inference, render
from splatax._src.scene.gaussian_scene import GaussianScene


def _make_raw_splats(N: int = 20, sh_degree: int = 3, seed: int = 80):
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(seed), 5)
    means = jax.random.uniform(k1, (N, 3), minval=-0.8, maxval=0.8, dtype=jnp.float32)
    means = means.at[:, 2].add(3.5)
    quats = jax.random.normal(k2, (N, 4), dtype=jnp.float32)
    scales = jax.random.uniform(k3, (N, 3), minval=-2.5, maxval=-1.2, dtype=jnp.float32)
    opacities = jax.random.uniform(k4, (N,), minval=-0.5, maxval=1.5, dtype=jnp.float32)
    sh0 = jax.random.normal(k5, (N, 1, 3), dtype=jnp.float32) * 0.2
    K_rest = (sh_degree + 1) ** 2 - 1
    shN = jax.random.normal(k1, (N, K_rest, 3), dtype=jnp.float32) * 0.05
    return {
        "means": nnx.Param(means),
        "quats": nnx.Param(quats),
        "scales": nnx.Param(scales),
        "opacities": nnx.Param(opacities),
        "sh0": nnx.Param(sh0),
        "shN": nnx.Param(shN),
    }


def test_gaussian_scene_components_hooks_and_state_dict():
    s1 = GaussianScene.from_splats(
        _make_raw_splats(10, seed=1),
        id="bg",
        signal={"score": jnp.arange(10, dtype=jnp.float32)},
    )
    s1.put("fg", _make_raw_splats(6, seed=2))
    assert s1.num_gaussians() == 16
    assert s1.component_names == ["bg", "fg"]

    bg = s1.get("bg")
    assert bg["splats"]["means"].shape == (10, 3)
    assert s1.get(1)["name"] == "fg"

    # Topology hooks
    s1.on_duplicate(jnp.array([0, 1], dtype=jnp.int32))
    assert s1.component_index.shape == (18,) and s1.signal["score"].shape == (18,)
    s1.on_remove(jnp.zeros((18,), dtype=jnp.bool_).at[-2:].set(True))
    assert s1.component_index.shape == (16,)
    s1.on_relocate(jnp.array([0], dtype=jnp.int32), jnp.array([15], dtype=jnp.int32))
    assert int(s1.component_index[0]) == 1

    # State dict roundtrip
    sd = s1.state_dict()
    s2 = GaussianScene.from_state_dict(sd)
    assert s2.id == s1.id and s2.num_gaussians() == 16
    assert jnp.allclose(s2.splats["means"].get_value(), s1.splats["means"].get_value())


def test_rejected_component_leaves_the_scene_unchanged():
    broken = _make_raw_splats(3, seed=2)
    broken["scales"] = nnx.Param(broken["scales"][:2])  # one row is missing
    empty = GaussianScene("empty")
    filled = GaussianScene.from_splats(
        _make_raw_splats(5, seed=1), id="bg", signal={"score": jnp.arange(5, dtype=jnp.float32)}
    )
    for scene in (empty, filled):
        before = scene.state_dict()
        with pytest.raises(ValueError, match="leading dim"):
            scene.put("fg", broken)
        assert jax.tree.all(jax.tree.map(np.array_equal, before, scene.state_dict()))
        scene.put("fg", _make_raw_splats(3, seed=2))
        scene.validate()


def _gaussians(N: int, seed: int) -> Gaussians:
    p = {k: v.get_value() for k, v in _make_raw_splats(N, seed=seed).items()}
    return Gaussians(p["means"], p["quats"], p["scales"], p["opacities"], p["sh0"], p["shN"])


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
