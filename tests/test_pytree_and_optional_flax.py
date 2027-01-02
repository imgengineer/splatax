# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for pure-JAX PyTreeNode registration and optional Flax decoupling."""

from __future__ import annotations

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from splatax import Cameras, Gaussians, nn
from splatax._src.pytree import PyTreeNode, field, register_flax_serialization


class _SampleNode(PyTreeNode):
    values: jax.Array
    label: str = field(pytree_node=False, default="default")
    scale: float = field(pytree_node=False, default=1.0)


def test_pytree_node_immutability_replace_and_jax_transforms():
    node = _SampleNode(jnp.array([1.0, 2.0, 3.0], dtype=jnp.float32), label="a", scale=2.0)
    with pytest.raises(dataclasses.FrozenInstanceError):
        node.label = "b"  # type: ignore[misc]

    updated = node.replace(scale=3.0)
    assert updated.scale == 3.0 and node.scale == 2.0
    assert updated.label == "a"

    leaves = jax.tree.leaves(node)
    assert len(leaves) == 1
    np.testing.assert_array_equal(np.asarray(leaves[0]), [1.0, 2.0, 3.0])

    paths_and_leaves = jax.tree_util.tree_leaves_with_path(node)
    assert len(paths_and_leaves) == 1
    assert paths_and_leaves[0][0] == (jax.tree_util.GetAttrKey("values"),)

    @jax.jit
    def loss_fn(n: _SampleNode) -> jax.Array:
        return jnp.sum((n.values * n.scale) ** 2)

    grad_node = jax.grad(loss_fn)(node)
    assert isinstance(grad_node, _SampleNode)
    assert grad_node.label == "a" and grad_node.scale == 2.0
    np.testing.assert_allclose(np.asarray(grad_node.values), [8.0, 16.0, 24.0])

    batched = _SampleNode(jnp.ones((4, 3), dtype=jnp.float32), label="batch", scale=2.0)
    vmapped = jax.vmap(lambda x: x.values * x.scale)(batched)
    assert vmapped.shape == (4, 3)
    np.testing.assert_allclose(np.asarray(vmapped), 2.0)


def test_pytree_node_flax_serialization_roundtrip():
    flax_ser = pytest.importorskip("flax.serialization")
    register_flax_serialization()

    points = np.array([[0.0, 0.0, 2.0], [0.5, 0.0, 2.0]], dtype=np.float32)
    rgb = np.array([[0.2, 0.4, 0.6], [0.8, 0.5, 0.1]], dtype=np.float32)
    g = Gaussians.from_points(points, rgb, sh_degree=1)
    sd = flax_ser.to_state_dict(g)
    assert set(sd) == {"means", "quats", "log_scales", "logit_opacities", "sh0", "shN"}

    zeros = jax.tree.map(jnp.zeros_like, g)
    restored = flax_ser.from_state_dict(zeros, sd)
    assert isinstance(restored, Gaussians)
    for a, b in zip(jax.tree.leaves(g), jax.tree.leaves(restored), strict=True):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    # Error handling for missing or unknown fields matches flax.struct.PyTreeNode.
    missing = dict(sd)
    missing.pop("means")
    with pytest.raises(ValueError, match="Missing field means"):
        flax_ser.from_state_dict(zeros, missing)
    extra = {**sd, "unexpected": np.zeros(1)}
    with pytest.raises(ValueError, match='Unknown field\\(s\\) "unexpected"'):
        flax_ser.from_state_dict(zeros, extra)

    # Cameras static metadata (width, height, model) stay outside state_dict.
    cam = Cameras(
        jnp.eye(4, dtype=jnp.float32)[None],
        jnp.array([[[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32),
        width=16,
        height=16,
    )
    cam_sd = flax_ser.to_state_dict(cam)
    assert "viewmats" in cam_sd and "width" not in cam_sd
    restored_cam = flax_ser.from_state_dict(
        cam.replace(viewmats=jnp.zeros_like(cam.viewmats)), cam_sd
    )
    assert restored_cam.width == 16 and restored_cam.height == 16
    np.testing.assert_array_equal(np.asarray(restored_cam.viewmats), np.asarray(cam.viewmats))


def test_nn_dir_and_unknown_attr():
    exported = set(dir(nn))
    assert set(nn.__all__).issubset(exported)
    with pytest.raises(AttributeError, match="has no attribute 'NoSuchModule'"):
        _ = nn.NoSuchModule  # type: ignore[attr-defined]


def test_core_splatax_and_training_work_without_flax(tmp_path: Path):
    """Run core render, training (with pose_opt + BG/PPISP), checkpoints, and nn ops with flax blocked."""
    script = f"""
import sys

class _BlockFlax:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "flax" or fullname.startswith("flax."):
            raise ModuleNotFoundError("No module named 'flax'", name="flax")
        return None

sys.meta_path.insert(0, _BlockFlax())

import jax.numpy as jnp
import numpy as np
import splatax
from splatax import Cameras, Gaussians, RenderConfig, inference, nn, render, train

assert "flax" not in sys.modules

points = np.array([[0.0, 0.0, 2.5], [0.2, 0.0, 2.5], [-0.2, 0.0, 2.5], [0.0, 0.2, 2.5]], dtype=np.float32)
rgb = np.full_like(points, 0.5)
g = Gaussians.from_points(points, rgb, sh_degree=1)
cam = Cameras(
    jnp.eye(4, dtype=jnp.float32)[None],
    jnp.array([[[20.0, 0.0, 8.0], [0.0, 20.0, 8.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32),
    width=16,
    height=16,
)
out = render(g, cam, RenderConfig())
assert out.rgb.shape == (1, 16, 16, 3)

packed = inference.pack(g, sh_compression="none")
inf_out = inference.render(packed, cam)
assert inf_out.rgbt.shape == (1, 16, 16, 4)

# Pure-JAX functions in splatax.nn work without flax.
moved = nn.correct_poses(jnp.zeros((2, 9), dtype=jnp.float32), cam, jnp.array([0], dtype=jnp.int32))
assert moved.viewmats.shape == (1, 4, 4)

img = jnp.full((1, 16, 16, 3), 0.4, dtype=jnp.float32)
batch = train.Batch(cam, img, image_ids=jnp.array([0], dtype=jnp.int32), camera_ids=jnp.array([0], dtype=jnp.int32))
for post_kind in ("bilateral_grid", "ppisp"):
    cfg = train.TrainConfig(
        max_steps=2,
        sh_degree=1,
        pose_opt=True,
        post_processing=post_kind,
        use_bucketing=False,
    )
    st = train.create_state(g, cfg, num_views=2, num_cameras=1)
    st, metrics = train.train_step(st, batch)
    assert st.step == 1 and np.isfinite(float(metrics.loss))
    ckpt = {str(tmp_path)!r} + f"/ckpt_{{post_kind}}"
    train.save_checkpoint(ckpt, st)
    restored = train.load_checkpoint(ckpt, train.create_state(g, cfg, num_views=2, num_cameras=1))
    assert restored.step == 1

# Optional Flax NNX classes raise an actionable ImportError when flax is absent.
for cls_name in ("BilateralGrid", "PoseCorrection", "PPISP", "HexPlaneField", "DeformNetwork"):
    try:
        getattr(nn, cls_name)
    except ImportError as exc:
        assert "splatax[nn]" in str(exc), str(exc)
    else:
        raise AssertionError(f"Expected ImportError for splatax.nn.{{cls_name}}")

assert "flax" not in sys.modules
print("FLAX_FREE_OK")
"""
    env = {**os.environ, "JAX_PLATFORMS": "cpu", "SPLATAX_BACKEND": "jax"}
    proc = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "FLAX_FREE_OK" in proc.stdout
