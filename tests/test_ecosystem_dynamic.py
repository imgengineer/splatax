# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for file formats, color correction, initialization, dynamic scenes, training, viewer."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from splatax import Cameras, Gaussians, io
from splatax._src.numerics import _quat_to_rotmat
from splatax.data import knn_scale_init, multi_frame_depth_unprojection
from splatax.densify import DefaultStrategy
from splatax.io._png import _inverse_log_transform, _log_transform
from splatax.metrics import color_correct_affine, color_correct_quadratic
from splatax.nn import DeformNetwork, HexPlaneField, hexplane_regularization
from splatax.ops import depth_to_normals, depth_to_points
from splatax.optim import selective_adam
from splatax.train import Batch, TrainConfig, create_state, train_step
from splatax.viewer import SplatViewRenderer, initial_view, view_camera


def _gaussians(n: int, seed: int) -> Gaussians:
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(seed), 5)
    return Gaussians(
        means=jax.random.normal(k1, (n, 3), dtype=jnp.float32),
        quats=jax.random.normal(k3, (n, 4), dtype=jnp.float32),
        log_scales=jax.random.uniform(k2, (n, 3), minval=-3.0, maxval=-0.5, dtype=jnp.float32),
        logit_opacities=jax.random.uniform(k4, (n,), minval=0.0, maxval=2.0, dtype=jnp.float32),
        sh0=jax.random.normal(k5, (n, 1, 3), dtype=jnp.float32),
        shN=jax.random.normal(k1, (n, 15, 3), dtype=jnp.float32) * 0.1,
    )


def test_ply_roundtrip_and_other_formats(tmp_path):
    gaussians = _gaussians(16, seed=90)
    path = tmp_path / "model.ply"
    io.save(path, gaussians)
    assert path.read_bytes() == io.to_bytes(gaussians)
    loaded = io.load_ply(path)
    for got, want in zip(jax.tree.leaves(loaded), jax.tree.leaves(gaussians), strict=True):
        np.testing.assert_array_equal(got, want)

    assert io.to_bytes(gaussians, "ply_compressed").startswith(b"ply\n")
    assert len(io.to_bytes(gaussians, "splat")) == 16 * 32
    with pytest.raises(ValueError, match="Unsupported format"):
        io.to_bytes(gaussians, "obj")

    # A Gaussian with a value that is not finite is left out.
    broken = gaussians.replace(shN=gaussians.shN.at[3, 2, 1].set(jnp.nan))
    io.save(path, broken)
    kept = np.delete(np.arange(16), 3)
    np.testing.assert_array_equal(io.load_ply(path).means, gaussians.means[kept])
    batch = jax.tree.map(lambda x: x[None], gaussians)
    with pytest.raises(ValueError, match="without batch dimensions"):
        io.to_bytes(batch)


def test_png_roundtrip(tmp_path):
    gaussians = _gaussians(16, seed=91)
    label = jnp.arange(16, dtype=jnp.float32)
    io.save_png(tmp_path / "compressed", gaussians, extras={"label": label})
    restored, extras = io.load_png(tmp_path / "compressed")
    assert set(extras) == {"label"}
    order = np.asarray(extras["label"], dtype=np.int64)
    np.testing.assert_array_equal(np.sort(order), np.arange(16))
    unit = gaussians.quats / jnp.linalg.norm(gaussians.quats, axis=-1, keepdims=True)
    want = jax.tree.map(lambda x: x[order], gaussians.replace(quats=unit))
    for name, atol in (
        ("means", 1e-3),
        ("quats", 5e-3),
        ("log_scales", 1e-2),
        ("logit_opacities", 1e-2),
        ("sh0", 1e-2),
        ("shN", 1e-2),
    ):
        np.testing.assert_allclose(getattr(restored, name), getattr(want, name), atol=atol)

    # Without a square number, the most transparent Gaussians are left out.
    with pytest.warns(UserWarning, match="not a square number"):
        io.save_png(tmp_path / "nine", jax.tree.map(lambda x: x[:11], gaussians), sort=False)
    restored, _ = io.load_png(tmp_path / "nine")
    kept = np.argsort(-gaussians.logit_opacities[:11])[:9]
    np.testing.assert_allclose(restored.means, gaussians.means[kept], atol=1e-3)


def test_color_correct_quadratic_recovers_a_quadratic_change_at_image_size():
    img = np.random.default_rng(0).uniform(0.2, 0.8, (400, 500, 3)).astype(np.float32)
    ref = 0.1 + 0.6 * img + 0.15 * img**2 + 0.05 * img * np.roll(img, 1, axis=-1)
    np.testing.assert_allclose(color_correct_quadratic(img, ref), ref, atol=1e-4)


def test_color_correct_init_utils_and_utils():
    k1 = jax.random.key(92)
    ref = jax.random.uniform(k1, (16, 16, 3), dtype=jnp.float32)
    shifted = jnp.clip(ref * 0.8 + 0.1, 0.0, 1.0)
    corr_aff = color_correct_affine(shifted, ref)
    corr_quad = color_correct_quadratic(shifted, ref)
    assert float(jnp.mean(jnp.abs(corr_aff - ref))) < float(jnp.mean(jnp.abs(shifted - ref)))
    assert float(jnp.mean(jnp.abs(corr_quad - ref))) < float(jnp.mean(jnp.abs(shifted - ref)))

    # log_transform roundtrip
    x = jnp.array([-10.0, -0.5, 0.0, 0.5, 10.0], dtype=jnp.float32)
    assert jnp.allclose(_inverse_log_transform(_log_transform(x)), x, atol=1e-5)

    # depth_to_points & depth_to_normals
    K = jnp.array([[32.0, 0.0, 8.0], [0.0, 32.0, 8.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    c2w = jnp.eye(4, dtype=jnp.float32)
    depths = jnp.ones((1, 16, 16, 1), dtype=jnp.float32) * 2.0
    cameras = Cameras(c2w[None], K[None], 16, 16)
    pts = depth_to_points(depths, cameras)
    normals = depth_to_normals(depths, cameras)
    assert pts.shape == (1, 16, 16, 3) and normals.shape == (1, 16, 16, 3)

    # init_utils
    log_dists = knn_scale_init(pts.reshape(-1, 3), k=3)
    assert log_dists.shape == (256,) and bool(jnp.all(jnp.isfinite(log_dists)))
    images = jnp.ones((2, 8, 8, 3), dtype=jnp.float32) * 0.5
    depth_maps = jnp.ones((2, 8, 8), dtype=jnp.float32) * 2.0
    valid_masks = jnp.ones((2, 8, 8), dtype=jnp.uint8)
    unproj_pts, unproj_cols = multi_frame_depth_unprojection(
        images,
        depth_maps,
        valid_masks,
        jnp.broadcast_to(c2w[None], (2, 4, 4)),
        jnp.broadcast_to(K[None], (2, 3, 3)),
        max_points=32,
    )
    assert unproj_pts.shape == (32, 3) and unproj_cols.shape == (32, 3)

    # normalized_quat_to_rotmat
    q = jnp.array([[1.0, 0.0, 0.0, 0.0]], dtype=jnp.float32)
    assert jnp.allclose(_quat_to_rotmat(q)[0], jnp.eye(3), atol=1e-6)


def test_contrib_dynamic_4dgs():
    field = HexPlaneField(
        bounds=1.6,
        planes_config={
            "grid_dimensions": 2,
            "input_coordinate_dim": 4,
            "output_coordinate_dim": 8,
            "resolution": [8, 8, 8, 5],
        },
        multires=(1, 2),
        rngs=nnx.Rngs(0),
    )
    assert field.feat_dim == 16
    xyzt = jax.random.uniform(
        jax.random.key(93), (12, 4), minval=-1.0, maxval=1.0, dtype=jnp.float32
    )
    feats = field(xyzt)
    assert feats.shape == (12, 16) and jnp.all(jnp.isfinite(feats))

    # Zero-initialized DeformNetwork is exact identity
    net = DeformNetwork(feature_dim=field.feat_dim, hidden_dim=16, num_layers=2, rngs=nnx.Rngs(1))
    means = xyzt[:, :3]
    quats = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (12, 4))
    opas = jnp.zeros((12, 1), dtype=jnp.float32)
    m_out, q_out, o_out = net(means, quats, opas, xyzt[:, 3:4], feats)
    assert jnp.allclose(m_out, means)
    assert jnp.allclose(q_out, quats)
    assert jnp.allclose(o_out, opas)

    # Regularization & gradients
    reg = hexplane_regularization(field)
    assert jnp.isfinite(reg) and float(reg) >= 0.0

    # A mask of the Gaussians that move follows them through the densification.
    gaussians = Gaussians(
        means, quats, jnp.full((12, 3), -4.0), jnp.ones(12), jnp.zeros((12, 1, 3))
    )
    params = {"gaussians": gaussians, "is_dynamic": jnp.arange(12) % 3 == 0}
    opt_state = selective_adam(1e-3).init(gaussians)
    strategy = DefaultStrategy(refine_start_iter=0, refine_every=1)
    stats = strategy.accumulate(
        strategy.init(params),
        jnp.full((1, 12, 2), 0.05),
        jnp.full((1, 12, 2), 5.0),
        width=32,
        height=32,
    )
    params, _, _, parents = strategy.refine(1, params, opt_state, stats, jax.random.key(0))
    assert parents.shape == (24,)
    np.testing.assert_array_equal(params["is_dynamic"], parents % 3 == 0)


def test_training_export_and_viewer_smoke(tmp_path):
    k1, k2 = jax.random.split(jax.random.key(94))
    pts = jax.random.uniform(k1, (24, 3), minval=-0.6, maxval=0.6, dtype=jnp.float32)
    pts = pts.at[:, 2].add(3.5)
    cols = jax.random.uniform(k2, (24, 3), minval=0.1, maxval=0.9, dtype=jnp.float32)
    K = jnp.array([[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    batch = Batch(Cameras(jnp.eye(4)[None], K, 32, 32), jnp.full((1, 32, 32, 3), 0.5))

    state = create_state(Gaussians.from_points(pts, cols, sh_degree=1), TrainConfig(sh_degree=1))
    for _ in range(2):
        state, metrics = train_step(state, batch)
        assert np.isfinite(metrics.loss)

    io.save(tmp_path / "trained.ply", state.gaussians)
    loaded = io.load_ply(tmp_path / "trained.ply")
    assert loaded.num_gaussians == 24

    # Viewer renderer smoke test across all 3 visualization modes
    vr = SplatViewRenderer(loaded)
    pos, _look_at, _up, fov = initial_view(loaded)
    cam = view_camera(np.array([1.0, 0.0, 0.0, 0.0]), pos, fov, 1.0, 32, 32)
    for mode in ("RGB", "Expected Depth", "Alpha"):
        img = vr.render(cam, mode=mode)
        assert img.shape == (32, 32, 3) and img.dtype == np.uint8
