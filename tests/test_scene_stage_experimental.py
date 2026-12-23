# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for splatax.scene, splatax.stage, and splatax.experimental.render."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from splatax.experimental.render import (
    GaussianInferenceRenderer,
    RenderReturn,
    rasterize_gaussian_inference_scene,
    render_scene,
)
from splatax.rendering import rasterization
from splatax.scene import GaussianInferenceScene, GaussianScene, SHCompressionMode
from splatax.stage import Stage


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


def test_stage_dispatches_render():
    scene = GaussianScene.from_splats(_make_raw_splats(12, seed=3), id="main")
    stage = Stage()

    def my_render(*, splats, viewmats, Ks, width, height):
        means = splats["means"].get_value()
        quats = splats["quats"].get_value()
        scales = jnp.exp(splats["scales"].get_value())
        opas = jax.nn.sigmoid(splats["opacities"].get_value())
        colors = jnp.concatenate([splats["sh0"].get_value(), splats["shN"].get_value()], axis=1)
        return rasterization(
            means, quats, scales, opas, colors, viewmats, Ks, width, height, sh_degree=3
        )

    stage.add_scene(scene, my_render)
    assert stage.scene_ids() == ["main"]
    assert stage.get_scene("main") is scene

    vm = jnp.eye(4, dtype=jnp.float32)[None]
    K = jnp.array([[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    renders, alphas, _ = stage.render("main", viewmats=vm, Ks=K, width=32, height=32)
    assert renders.shape == (1, 32, 32, 3) and alphas.shape == (1, 32, 32, 1)


@pytest.mark.parametrize("sh_compression", ["none", "32b", "16b"])
def test_gaussian_inference_scene_and_experimental_render(sh_compression):
    train_scene = GaussianScene.from_splats(_make_raw_splats(24, sh_degree=3, seed=4), id="train")
    inf_scene = GaussianInferenceScene.from_gaussian_scene(
        train_scene, id="inf", sh_compression=sh_compression
    )
    assert not inf_scene.is_empty()
    assert inf_scene.num_gaussians == 24
    assert inf_scene.means_planar.shape == (3, 24) and inf_scene.means_planar.dtype == jnp.float32
    assert inf_scene.qso_packed.shape == (24, 8) and inf_scene.qso_packed.dtype == jnp.float16
    if sh_compression == "none":
        assert inf_scene.colors_packed.shape == (24, 16, 3)
        assert inf_scene.sh_compression_mode == SHCompressionMode.NONE
    else:
        assert inf_scene.colors_packed.shape == (24, 48)

    vm = jnp.eye(4, dtype=jnp.float32)
    K = jnp.array([[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)

    # Stateless render_scene (float32 RGB + alpha + render_path="inference")
    ret_stateless = render_scene(inf_scene, viewmat=vm, K=K, width=32, height=32, tile_size=16)
    assert isinstance(ret_stateless, RenderReturn)
    assert ret_stateless.frame.shape == (1, 32, 32, 3)
    assert ret_stateless.frame.dtype == jnp.float32
    assert ret_stateless.metadata["alpha"].shape == (1, 32, 32, 1)
    assert ret_stateless.metadata["render_path"] == "inference"

    # Stateful GaussianInferenceRenderer (float16 RGBT where ch3 = T = 1 - alpha)
    with GaussianInferenceRenderer(inf_scene, tile_size=16) as renderer:
        assert renderer.num_gaussians == 24 and not renderer.is_released
        ret_stateful = renderer.render(viewmat=vm, K=K, width=32, height=32)
        assert ret_stateful.frame.shape == (1, 32, 32, 4)
        assert ret_stateful.frame.dtype == jnp.float16
        assert ret_stateful.metadata == {"format": "RGBT", "channels": "RGBT"}
        # Check RGB and T = 1 - alpha parity
        assert jnp.allclose(
            ret_stateful.frame[..., :3].astype(jnp.float32),
            ret_stateless.frame,
            atol=5e-3,
        )
        assert jnp.allclose(
            ret_stateful.frame[..., 3:4].astype(jnp.float32),
            1.0 - ret_stateless.metadata["alpha"],
            atol=5e-3,
        )
    assert renderer.is_released

    # Unsupported kwargs raise TypeError
    with pytest.raises(TypeError):
        rasterize_gaussian_inference_scene(
            inf_scene, viewmat=vm, K=K, width=32, height=32, packed=True
        )

    component = inf_scene.get(0)
    stale = GaussianInferenceRenderer(inf_scene)
    inf_scene.release()
    inf_scene.put("replacement", component)
    with pytest.raises(RuntimeError, match="mutated"):
        stale.render(viewmat=vm, K=K, width=32, height=32)
    inf_scene.release()
    assert inf_scene.is_empty()
