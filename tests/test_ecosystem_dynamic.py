# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for exporter, PngCompression, color_correct, init_utils, utils, contrib.dynamic, trainer, viewer."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx

from splatax import (
    PngCompression,
    color_correct_affine,
    color_correct_quadratic,
    export_splats,
    load_ply_to_splats,
)
from splatax.contrib.dynamic import (
    DeformationTable,
    DeformNetwork,
    DynamicStrategy,
    HexPlaneField,
    hexplane_regularization,
)
from splatax.init_utils import knn_scale_init, multi_frame_depth_unprojection
from splatax.optimizers import SelectiveAdam
from splatax.training import TrainConfig, Trainer, create_splats_from_points
from splatax.utils import (
    depth_to_normal,
    depth_to_points,
    get_projection_matrix,
    inverse_log_transform,
    log_transform,
    normalized_quat_to_rotmat,
)
from splatax.viewer import SplatViewRenderer, initial_view, view_camera


def test_exporter_and_load_ply_roundtrip(tmp_path):
    N = 16
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(90), 5)
    means = jax.random.normal(k1, (N, 3), dtype=jnp.float32)
    scales = jax.random.uniform(k2, (N, 3), minval=-3.0, maxval=-0.5, dtype=jnp.float32)
    quats = jax.random.normal(k3, (N, 4), dtype=jnp.float32)
    opacities = jax.random.uniform(k4, (N,), minval=0.0, maxval=2.0, dtype=jnp.float32)
    sh0 = jax.random.normal(k5, (N, 1, 3), dtype=jnp.float32)
    shN = jax.random.normal(k1, (N, 15, 3), dtype=jnp.float32) * 0.1

    ply_path = tmp_path / "model.ply"
    ply_bytes = export_splats(
        means, scales, quats, opacities, sh0, shN, format="ply", save_to=str(ply_path)
    )
    assert len(ply_bytes) > 0 and ply_path.exists()

    loaded = load_ply_to_splats(str(ply_path))
    assert jnp.allclose(loaded["means"], means, atol=1e-6)
    assert jnp.allclose(loaded["scales"], scales, atol=1e-6)
    assert jnp.allclose(loaded["quats"], quats, atol=1e-6)
    assert jnp.allclose(loaded["opacities"], opacities, atol=1e-6)
    assert jnp.allclose(loaded["sh0"], sh0, atol=1e-6)
    assert jnp.allclose(loaded["shN"], shN, atol=1e-6)

    # Compressed PLY & .splat formats
    cply = export_splats(means, scales, quats, opacities, sh0, shN, format="ply_compressed")
    assert cply.startswith(b"ply\n")
    splat_b = export_splats(means, scales, quats, opacities, sh0, shN, format="splat")
    assert len(splat_b) == N * 32


def test_png_compression_roundtrip(tmp_path):
    N = 16  # 4x4 square
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(91), 5)
    splats = {
        "means": jax.random.normal(k1, (N, 3), dtype=jnp.float32),
        "scales": jax.random.uniform(k2, (N, 3), minval=-3.0, maxval=-1.0, dtype=jnp.float32),
        "quats": jax.random.normal(k3, (N, 4), dtype=jnp.float32),
        "opacities": jax.random.uniform(k4, (N,), minval=-1.0, maxval=2.0, dtype=jnp.float32),
        "sh0": jax.random.normal(k5, (N, 1, 3), dtype=jnp.float32) * 0.5,
        "shN": jax.random.normal(k1, (N, 15, 3), dtype=jnp.float32) * 0.1,
        "extra": jnp.arange(N, dtype=jnp.float32),
    }
    comp = PngCompression(use_sort=True, verbose=False)
    comp_dir = str(tmp_path / "compressed")
    comp.compress(comp_dir, splats)
    restored = comp.decompress(comp_dir)
    assert set(restored.keys()) == set(splats.keys())
    for k in splats:
        assert restored[k].shape == splats[k].shape
        assert jnp.all(jnp.isfinite(restored[k]))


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
    assert jnp.allclose(inverse_log_transform(log_transform(x)), x, atol=1e-5)

    # depth_to_points & depth_to_normal & projection matrix
    K = jnp.array([[32.0, 0.0, 8.0], [0.0, 32.0, 8.0], [0.0, 0.0, 1.0]], dtype=jnp.float32)
    c2w = jnp.eye(4, dtype=jnp.float32)
    depths = jnp.ones((16, 16, 1), dtype=jnp.float32) * 2.0
    pts = depth_to_points(depths, c2w, K)
    normals = depth_to_normal(depths, c2w, K)
    assert pts.shape == (16, 16, 3) and normals.shape == (16, 16, 3)
    P = get_projection_matrix(0.1, 100.0, 1.0, 1.0)
    assert P.shape == (4, 4)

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
    assert jnp.allclose(normalized_quat_to_rotmat(q)[0], jnp.eye(3), atol=1e-6)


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

    # DeformationTable resize ops
    tbl = DeformationTable(10)
    tbl.set_indices(jnp.array([0, 2, 4]), True)
    tbl.duplicate(jnp.array([0, 1]))
    assert len(tbl) == 12
    tbl.split(jnp.array([2, 3]), factor=2)
    assert len(tbl) == 14
    tbl.prune(jnp.ones((14,), dtype=jnp.bool_).at[0].set(False))
    assert len(tbl) == 13

    # DynamicStrategy tracks dynamic_mask in lock-step
    strat = DynamicStrategy(refine_start_iter=0, refine_stop_iter=10, refine_every=1, verbose=False)
    params = {
        "means": nnx.Param(means),
        "scales": nnx.Param(jnp.full((12, 3), -4.0, dtype=jnp.float32)),
        "quats": nnx.Param(quats.copy()),
        "opacities": nnx.Param(jnp.full((12,), 1.0, dtype=jnp.float32)),
        "sh0": nnx.Param(jnp.zeros((12, 1, 3), dtype=jnp.float32)),
    }
    opts = {k: SelectiveAdam([v], lr=1e-3) for k, v in params.items()}
    st = strat.initialize_state(scene_scale=1.0, num_gaussians=12, init_dynamic=True)
    info = {
        "means2d": jnp.zeros((1, 12, 2), dtype=jnp.float32),
        "means2d_grad": jnp.full((1, 12, 2), 0.05, dtype=jnp.float32),
        "radii": jnp.full((1, 12, 2), 5.0, dtype=jnp.float32),
        "width": 32,
        "height": 32,
        "n_cameras": 1,
    }
    strat.step_post_backward(params, opts, st, step=1, info=info)
    assert st["dynamic_mask"].shape[0] == params["means"].get_value().shape[0]


def test_dynamic_strategy_rejects_dynamic_mask_of_wrong_length():
    """A ``dynamic_mask`` sized by the default ``num_gaussians=0`` is rejected, not left stale."""
    strat = DynamicStrategy(refine_start_iter=0, refine_stop_iter=10, refine_every=1, verbose=False)
    params = {
        "means": nnx.Param(jnp.zeros((12, 3), dtype=jnp.float32)),
        "scales": nnx.Param(jnp.full((12, 3), -4.0, dtype=jnp.float32)),
        "quats": nnx.Param(
            jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (12, 4)).copy()
        ),
        "opacities": nnx.Param(jnp.full((12,), 1.0, dtype=jnp.float32)),
    }
    opts = {k: SelectiveAdam([v], lr=1e-3) for k, v in params.items()}
    st = strat.initialize_state(scene_scale=1.0)
    info = {
        "means2d": jnp.zeros((1, 12, 2), dtype=jnp.float32),
        "means2d_grad": jnp.full((1, 12, 2), 0.05, dtype=jnp.float32),
        "radii": jnp.full((1, 12, 2), 5.0, dtype=jnp.float32),
        "width": 32,
        "height": 32,
        "n_cameras": 1,
    }
    with pytest.raises(ValueError, match="num_gaussians=12"):
        strat.step_post_backward(params, opts, st, step=1, info=info)
    assert params["means"].get_value().shape[0] == 12


def test_trainer_and_viewer_smoke(tmp_path):
    k1, k2 = jax.random.split(jax.random.key(94))
    pts = jax.random.uniform(k1, (24, 3), minval=-0.6, maxval=0.6, dtype=jnp.float32)
    pts = pts.at[:, 2].add(3.5)
    cols = jax.random.uniform(k2, (24, 3), minval=0.1, maxval=0.9, dtype=jnp.float32)

    scene = create_splats_from_points(pts, cols, sh_degree=1)
    trainer = Trainer(scene, TrainConfig(max_steps=3, sh_degree=1, mode="3dgs"))
    vm = jnp.eye(4, dtype=jnp.float32)[None]
    K = jnp.array([[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    target = jnp.full((1, 32, 32, 3), 0.5, dtype=jnp.float32)

    m0 = trainer.train_step(0, vm, K, target)
    m1 = trainer.train_step(1, vm, K, target)
    assert np.isfinite(m0["loss"]) and np.isfinite(m1["loss"])

    out_ply = tmp_path / "trained.ply"
    trainer.export(out_ply)
    loaded = load_ply_to_splats(str(out_ply))

    # Viewer renderer smoke test across all 3 visualization modes
    vr = SplatViewRenderer(loaded)
    pos, _look_at, _up, fov = initial_view(loaded)
    cam = view_camera(np.array([1.0, 0.0, 0.0, 0.0]), pos, fov, 1.0, 32, 32)
    for mode in ("RGB", "Expected Depth", "Alpha"):
        img = vr.render(cam, mode=mode)
        assert img.shape == (32, 32, 3) and img.dtype == np.uint8
