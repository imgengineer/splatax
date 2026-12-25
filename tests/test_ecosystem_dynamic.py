# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for file formats, color correction, initialization, dynamic scenes, training, viewer."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx

from _training import small_scene
from splatax import Cameras, Gaussians, RenderConfig, io, render
from splatax._src.numerics import _quat_to_rotmat
from splatax.data import knn_scale_init, multi_frame_depth_unprojection
from splatax.densify import DefaultStrategy, MCMCStrategy
from splatax.io._png import _inverse_log_transform, _log_transform
from splatax.metrics import color_correct_affine, color_correct_quadratic
from splatax.nn import DeformNetwork, HexPlaneField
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


def test_hexplane_field():
    field = HexPlaneField(8, (6, 5, 4, 3), (1, 2), bounds=2.0, rngs=nnx.Rngs(0))
    shapes = [[plane.shape for plane in level] for level in field.planes]
    assert shapes[0] == [(5, 6, 8), (4, 6, 8), (3, 6, 8), (4, 5, 8), (3, 5, 8), (3, 4, 8)]
    assert shapes[1] == [(10, 12, 8), (8, 12, 8), (3, 12, 8), (8, 10, 8), (3, 10, 8), (3, 8, 8)]

    # A point of the grid, the middle between two, and a point outside.
    points = jnp.array([[-2.0, 2.0, -2.0], [-1.6, 2.0, -2.0], [-9.0, 9.0, -9.0]])
    features = field(points, 1.0)
    assert features.shape == (3, field.out_features) == (3, 16)
    xy, xz, _, yz, *_ = (plane.get_value() for plane in field.planes[0])
    at_corner = xy[4, 0] * xz[0, 0] * yz[0, 4]  # The planes with the time are one.
    in_between = 0.25 * (xy[4, 0] + xy[4, 1]) * (xz[0, 0] + xz[0, 1]) * yz[0, 4]
    np.testing.assert_allclose(features[:, :8], [at_corner, in_between, at_corner], rtol=1e-5)
    np.testing.assert_array_equal(field(points, jnp.array([-1.0, 0.3, 1.0])), features)

    # Only the spatial planes are rough at first.
    assert field.regularization_loss() > 0
    assert field.regularization_loss(spatial_smoothness=0.0) == 0
    field.planes[0][2].set_value(2.0 + jnp.arange(3.0)[:, None, None] ** 2 * jnp.ones((3, 6, 8)))
    np.testing.assert_allclose(field.regularization_loss(0.0, 1.0, 0.0), 2.0**2)
    np.testing.assert_allclose(field.regularization_loss(0.0, 0.0, 1.0), (1 + 2 + 5) / 3, rtol=1e-6)


def test_networks_move_gaussians_in_a_compiled_step():
    field = HexPlaneField(4, (4, 4, 4, 3), rngs=nnx.Rngs(0))
    network = DeformNetwork(field.out_features, 16, num_layers=2, rngs=nnx.Rngs(1))
    gaussians, _ = small_scene(12)
    moved = network(gaussians, field(gaussians.means, 0.5))
    jax.tree.map(np.testing.assert_array_equal, moved, gaussians)

    modules = nnx.List([field, network])
    optimizer = nnx.Optimizer(modules, optax.adam(1e-2), wrt=nnx.Param)

    @nnx.jit
    def step(modules, optimizer, t):
        def loss_fn(modules):
            field, network = modules
            moved = network(gaussians, field(gaussians.means, t))
            change = jax.tree.map(lambda a, b: jnp.mean((a - b - 0.1) ** 2), moved, gaussians)
            return change.means + change.quats + change.logit_opacities

        loss, grads = nnx.value_and_grad(loss_fn)(modules)
        optimizer.update(modules, grads)
        return loss

    first, *_, last = (float(step(modules, optimizer, 0.5)) for _ in range(20))
    assert last < 0.1 * first


def test_mask_of_moving_gaussians_follows_the_densification():
    means = jax.random.uniform(jax.random.key(93), (12, 3), minval=-1.0, maxval=1.0)
    quats = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0]), (12, 4))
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


def test_nnx_network_and_gaussians_train_in_one_step():
    gaussians, batch = small_scene(60, sh_degree=0, size=(32, 24), focal=40.0)
    network = nnx.Linear(3, 3, rngs=nnx.Rngs(0))
    network_optimizer = nnx.Optimizer(network, optax.adam(1e-3), wrt=nnx.Param)
    optimizer = optax.adam(5e-3)

    @nnx.jit
    def step(network, network_optimizer, gaussians, opt_state):
        def loss_fn(network, gaussians):
            moved = gaussians.replace(means=gaussians.means + 0.1 * network(gaussians.means))
            out = render(moved, batch.cameras, RenderConfig(sh_degree=0))
            return jnp.mean(jnp.abs(out.rgb - batch.target_rgb))

        loss, (network_grads, grads) = nnx.value_and_grad(loss_fn, argnums=(0, 1))(
            network, gaussians
        )
        network_optimizer.update(network, network_grads)
        updates, opt_state = optimizer.update(grads, opt_state, gaussians)
        return optax.apply_updates(gaussians, updates), opt_state, loss

    kernel = np.array(network.kernel)
    opt_state = optimizer.init(gaussians)
    losses = []
    for i in range(12):
        gaussians, opt_state, loss = step(network, network_optimizer, gaussians, opt_state)
        losses.append(float(loss))
        if i == 5:  # the refinement adds Gaussians and leaves the network alone
            strategy = MCMCStrategy(refine_start_iter=0, refine_every=1)
            gaussians, opt_state, _ = strategy.refine(1, gaussians, opt_state, jax.random.key(0))
            assert gaussians.num_gaussians == 63
    assert losses[5] < losses[0] and losses[11] < losses[6]
    assert not np.array_equal(network.kernel, kernel)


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
