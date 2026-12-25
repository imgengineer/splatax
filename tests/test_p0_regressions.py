# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Regression tests covering P0 correctness fixes across optimizers, rendering, Trainer, and examples."""

from __future__ import annotations

import os
import pickle
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import optax
import pytest
from flax import nnx
from PIL import Image

from splatax import ActivatedGaussians, Cameras, RenderConfig, ops, render
from splatax._src.backend import cute_available, pallas_available
from splatax.densify import split as strategy_split
from splatax.losses import fused_l1_ssim_loss, identity_distance
from splatax.nn import DeformationTable, DeformNetwork
from splatax.optim import SelectiveAdam, selective_adam
from splatax.profile import main as profile_main, profiler, timeit
from splatax.train import TrainConfig, Trainer, create_splats_from_points


def _make_scene_tensors(B: int = 1, C: int = 2, N: int = 16, sh_degree: int = 2, seed: int = 0):
    rng = np.random.default_rng(seed)
    prefix = (B,) if B > 1 else ()
    means = rng.uniform(-0.6, 0.6, size=(*prefix, N, 3)).astype(np.float32)
    means[..., 2] = rng.uniform(2.5, 4.5, size=(*prefix, N)).astype(np.float32)
    quats = rng.standard_normal((*prefix, N, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=-1, keepdims=True)
    scales = rng.uniform(0.06, 0.14, size=(*prefix, N, 3)).astype(np.float32)
    opacities = rng.uniform(0.3, 0.85, size=(*prefix, N)).astype(np.float32)
    K_sh = (sh_degree + 1) ** 2
    sh0 = rng.uniform(-0.5, 0.5, size=(*prefix, N, 1, 3)).astype(np.float32)
    shN = rng.uniform(-0.1, 0.1, size=(*prefix, N, K_sh - 1, 3)).astype(np.float32)

    viewmats = np.broadcast_to(np.eye(4, dtype=np.float32), (*prefix, C, 4, 4)).copy()
    for ci in range(C):
        viewmats[..., ci, 0, 3] = (ci - 0.5 * (C - 1)) * 0.25
    Ks = np.broadcast_to(
        np.array([[48.0, 0.0, 16.0], [0.0, 48.0, 16.0], [0.0, 0.0, 1.0]], dtype=np.float32),
        (*prefix, C, 3, 3),
    ).copy()
    return (
        jnp.asarray(means),
        jnp.asarray(quats),
        jnp.asarray(scales),
        jnp.asarray(opacities),
        jnp.asarray(sh0),
        jnp.asarray(shN),
        jnp.asarray(viewmats),
        jnp.asarray(Ks),
    )


def _gaussians_and_cameras(size: tuple[int, int] = (32, 32), **scene):
    *gaussians, viewmats, Ks = _make_scene_tensors(**scene)
    return ActivatedGaussians(*gaussians), Cameras(viewmats, Ks, *size)


def test_selective_adam_schedule_advances_step():
    sched = optax.exponential_decay(init_value=1.0, transition_steps=1, decay_rate=0.5)
    tx = selective_adam(learning_rate=sched)
    p = jnp.ones((4, 3), dtype=jnp.float32)
    g = jnp.ones((4, 3), dtype=jnp.float32)
    vis = jnp.array([True, False, True, False])
    st = tx.init(p)
    assert int(st.step) == 0

    u0, st1 = tx.update(g, st, p, visibility=vis)
    u1, st2 = tx.update(g, st1, p, visibility=vis)
    assert int(st1.step) == 1
    assert int(st2.step) == 2
    # Decayed LR at step 1 must yield strictly smaller magnitude updates than step 0.
    assert float(jnp.abs(u1[0, 0])) < float(jnp.abs(u0[0, 0]))
    assert jnp.all(u0[1] == 0.0) and jnp.all(u1[1] == 0.0)

    # Stateful SelectiveAdam also increments its step counter.
    param = nnx.Param(jnp.ones((4, 3), dtype=jnp.float32))
    opt = SelectiveAdam([param], lr=1e-2)
    opt.step(visibility=vis, grads=g)
    opt.step(visibility=vis, grads=g)
    assert float(opt.state[opt._param_key(param)]["step"]) == pytest.approx(2.0)


def test_identity_distance_zero_diff_finite_grad():
    eye = jnp.eye(3, 4, dtype=jnp.float32).reshape(1, 12, 1, 1, 1)
    grid_zero = jnp.broadcast_to(eye, (2, 12, 2, 2, 2))
    val, grad = jax.value_and_grad(lambda x: jnp.sum(identity_distance(x)))(grid_zero)
    assert float(val) == pytest.approx(0.0)
    assert bool(jnp.all(jnp.isfinite(grad)))
    assert float(jnp.max(jnp.abs(grad))) == pytest.approx(0.0)

    grid_pert = grid_zero + 0.1
    val_p, grad_p = jax.value_and_grad(lambda x: jnp.sum(identity_distance(x)))(grid_pert)
    assert np.isfinite(float(val_p)) and float(val_p) > 0.0
    assert bool(jnp.all(jnp.isfinite(grad_p))) and float(jnp.max(jnp.abs(grad_p))) > 0.0


def test_fused_l1_ssim_loss_non_f32_target():
    rng = np.random.default_rng(7)
    pred = jnp.asarray(rng.uniform(0.0, 1.0, size=(32, 32, 3)), dtype=jnp.float32)
    tgt_f32 = jnp.asarray(rng.uniform(0.0, 1.0, size=(32, 32, 3)), dtype=jnp.float32)
    tgt_f16 = tgt_f32.astype(jnp.float16)

    l32, g32 = jax.value_and_grad(fused_l1_ssim_loss)(pred, tgt_f32)
    l16, g16 = jax.value_and_grad(fused_l1_ssim_loss)(pred, tgt_f16)
    assert np.isfinite(float(l16)) and bool(jnp.all(jnp.isfinite(g16)))
    np.testing.assert_allclose(np.asarray(l16), np.asarray(l32), atol=2e-3)
    np.testing.assert_allclose(np.asarray(g16), np.asarray(g32), atol=2e-3)


def test_deform_network_1d_opacities_and_table_split_order():
    net = DeformNetwork(feature_dim=8, hidden_dim=16, num_layers=2, rngs=nnx.Rngs(0))
    n = 10
    means = jnp.zeros((n, 3), dtype=jnp.float32)
    quats = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (n, 4))
    opas_1d = jnp.linspace(-1.0, 1.0, n, dtype=jnp.float32)
    opas_2d = opas_1d[:, None]
    t = jnp.zeros((n, 1), dtype=jnp.float32)
    feats = jnp.ones((n, 8), dtype=jnp.float32)

    m1, q1, o1 = net(means, quats, opas_1d, t, feats)
    m2, q2, o2 = net(means, quats, opas_2d, t, feats)
    assert o1.shape == (n,)
    assert o2.shape == (n, 1)
    np.testing.assert_allclose(np.asarray(o1), np.asarray(o2[:, 0]))
    np.testing.assert_allclose(np.asarray(m1), np.asarray(m2))
    np.testing.assert_allclose(np.asarray(q1), np.asarray(q2))

    # DeformationTable.split child ordering must match strategy.ops.split (tiled, not interleaved).
    tbl = DeformationTable(6)
    tbl.set_indices(jnp.array([1, 4]), True)  # mask = [F, T, F, F, T, F]
    sel_mask = jnp.array([False, True, True, False, True, False])  # indices [1, 2, 4] -> [T, F, T]
    tbl.split(jnp.where(sel_mask)[0], factor=2)

    params = {
        "means": nnx.Param(jnp.zeros((6, 3), dtype=jnp.float32)),
        "scales": nnx.Param(jnp.full((6, 3), -3.0, dtype=jnp.float32)),
        "quats": nnx.Param(
            jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (6, 4))
        ),
        "opacities": nnx.Param(jnp.zeros((6,), dtype=jnp.float32)),
    }
    opts = {k: SelectiveAdam([v], lr=1e-3) for k, v in params.items()}
    state = {
        "dynamic_mask": jnp.array([False, True, False, False, True, False]),
        "rng_key": jax.random.PRNGKey(0),
    }
    strategy_split(params, opts, state, sel_mask)
    np.testing.assert_array_equal(np.asarray(tbl.mask), np.asarray(state["dynamic_mask"]))


def test_profile_timeit_sync_and_cli_jit(monkeypatch, tmp_path):
    profiler.clear()
    monkeypatch.setenv("TIMEIT", "1")

    @timeit("p0_test_fn")
    def _work(x):
        return jnp.sum(x * x)

    out = _work(jnp.ones((64, 64), dtype=jnp.float32))
    assert float(out) == pytest.approx(4096.0)
    assert "p0_test_fn" in profiler and profiler["p0_test_fn"] > 0.0

    gaussians, cameras = _gaussians_and_cameras(B=1, C=1, N=8, sh_degree=1)
    payload = {
        **jax.tree.map(np.asarray, {"gaussians": gaussians, "cameras": cameras}),
        "config": RenderConfig(sh_degree=1),
    }
    pkl_path = tmp_path / "capture.pkl"
    with pkl_path.open("wb") as f:
        pickle.dump(payload, f)

    profile_main(["--input", str(pkl_path), "--warmup", "1", "--iterations", "2"])


def _available_backends() -> list[str]:
    backends = ["jax"]
    if cute_available():
        backends.append("cute")
    if pallas_available():
        backends.append("pallas")
    return backends


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("method", ["3dgs", "2dgs", "3dgut"])
def test_broadcast_backgrounds_fwd_bwd(monkeypatch, backend, method):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    gaussians, cameras = _gaussians_and_cameras(B=1, C=2, N=12, sh_degree=1, seed=11)
    config = RenderConfig(method=method, tile_size=16)
    bg_1d = jnp.array([0.2, 0.4, 0.6], dtype=jnp.float32)
    bg_2d = jnp.broadcast_to(bg_1d[None, :], (2, 3))

    def _run_loss(bg):
        return jnp.sum(render(gaussians, cameras, config, background=bg).rgb)

    val_1d, grad_1d = jax.value_and_grad(_run_loss)(bg_1d)
    val_2d, grad_2d = jax.value_and_grad(_run_loss)(bg_2d)
    assert grad_1d.shape == (3,)
    np.testing.assert_allclose(np.asarray(val_1d), np.asarray(val_2d), rtol=1e-4, atol=1e-4)
    np.testing.assert_allclose(
        np.asarray(grad_1d), np.asarray(jnp.sum(grad_2d, axis=0)), rtol=1e-4, atol=1e-4
    )

    # Invalid background shape must raise ValueError rather than reading OOB on GPU.
    with pytest.raises(ValueError):
        _run_loss(jnp.zeros((5, 3), dtype=jnp.float32))


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("method", ["3dgs", "2dgs"])
def test_batched_colors_of_each_camera_match_single_views(monkeypatch, backend, method):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    gaussians, cameras = _gaussians_and_cameras((33, 27), B=2, C=2, N=12, sh_degree=2, seed=23)
    gaussians = gaussians.replace(means=gaussians.means.at[0, 0, 2].set(-1.0))
    colors = jax.random.uniform(jax.random.key(0), (2, 2, 12, 3))
    background = jnp.full((2, 2, 3), 0.25)
    config = RenderConfig(method=method, depth="expected", max_intersections=320, info=True)

    def loss(gaussians, colors, cameras, background):
        out = render(gaussians, cameras, config, colors=colors, background=background)
        return out.rgb.sum() + out.depth.sum(), out

    grad = jax.grad(loss, argnums=(0, 1), has_aux=True)
    grads, out = grad(gaussians, colors, cameras, background)
    assert out.rgb.shape == (2, 2, 27, 33, 3)
    tiles = out.info.tiles
    assert tiles.offsets.shape == (2, 2, 2, 3)
    count = int(tiles.num_pairs)
    assert not bool(out.overflow) and 0 < count <= int(out.required_intersections) < 320
    assert jnp.all(tiles.gaussian_ids[count:] == -1)
    for b in range(2):
        scene = jax.tree.map(lambda x: x[b], gaussians)
        want_grad = jax.tree.map(jnp.zeros_like, scene)
        for c in range(2):
            camera = cameras.replace(
                viewmats=cameras.viewmats[b, c][None], Ks=cameras.Ks[b, c][None]
            )
            view = colors[b, c][None], camera, background[b, c][None]
            (of_scene, of_colors), want = grad(scene, *view)
            np.testing.assert_allclose(out.rgb[b, c], want.rgb[0], atol=1e-4)
            np.testing.assert_allclose(out.depth[b, c], want.depth[0], atol=1e-4)
            np.testing.assert_allclose(out.alpha[b, c], want.alpha[0], atol=1e-5)
            np.testing.assert_allclose(grads[1][b, c], of_colors[0], rtol=1e-4, atol=1e-4)
            want_grad = jax.tree.map(jnp.add, want_grad, of_scene)
        got_grad = jax.tree.map(lambda x: x[b], grads[0])
        for got, want in zip(jax.tree.leaves(got_grad), jax.tree.leaves(want_grad), strict=True):
            atol = 1e-3 * float(jnp.abs(want).max(initial=0))
            np.testing.assert_allclose(got, want, rtol=1e-3, atol=atol)


def test_chunked_absgrad_accumulates_all_chunks():
    gaussians, cameras = _gaussians_and_cameras(B=1, C=1, N=12, sh_degree=0, seed=31)
    rng = np.random.default_rng(31)
    feats_4ch = jnp.asarray(rng.uniform(0.1, 0.9, size=(12, 4)), dtype=jnp.float32)

    def _run_absgrad(channel_chunk: int):
        config = RenderConfig(absgrad=True, channel_chunk=channel_chunk)

        def _loss(perturbation):
            out = render(
                gaussians, cameras, config, colors=feats_4ch, means2d_perturbation=perturbation
            )
            # Only supervise channels 0..1 (chunk 0 when channel_chunk=2).
            return jnp.sum(out.rgb[..., :2])

        return jax.grad(_loss)(jnp.zeros((1, 12, 2), dtype=jnp.float32))

    g_single = _run_absgrad(channel_chunk=4)
    g_chunked = _run_absgrad(channel_chunk=2)
    assert float(jnp.sum(jnp.abs(g_chunked))) > 0.0
    np.testing.assert_allclose(np.asarray(g_chunked), np.asarray(g_single), rtol=1e-4, atol=1e-4)


def test_contributions_ignore_unused_entries():
    g, cameras = _gaussians_and_cameras(B=1, C=1, N=8, sh_degree=0, seed=41)
    ones = jnp.ones((1, 32, 32), dtype=jnp.float32)
    p3 = ops.project_3dgs(g.means, g.quats, g.scales, cameras)
    p2 = ops.project_2dgs(g.means, g.quats, g.scales, cameras)
    for p, shapes, contributions in (
        (p3, p3.conics, ops.contributions_3dgs),
        (p2, p2.ray_transforms, ops.contributions_2dgs),
    ):
        tiles = ops.intersect_tiles(p.means2d, p.radii, p.depths, 32, 32)
        unused = jnp.full((8,), -1, dtype=jnp.int32)
        padded = tiles.replace(gaussian_ids=jnp.concatenate([tiles.gaussian_ids, unused]))
        args = p.means2d, shapes, g.opacities[None]
        want = contributions(*args, tiles, ones, 0, 4)
        assert want[0].size > 0
        for a, b in zip(contributions(*args, padded, ones, 0, 4), want, strict=True):
            np.testing.assert_array_equal(a, b)


def test_unused_entries_under_jit_and_mixed_precision_of_2dgs():
    gaussians, cameras = _gaussians_and_cameras(B=1, C=1, N=12, sh_degree=1, seed=51)
    half = jnp.full((12, 3), 0.5, dtype=jnp.float16)
    for config, colors in (
        (RenderConfig(info=True), None),
        # float32 means and float16 colors must not read uninitialized entries.
        (RenderConfig(method="2dgs", info=True), half),
    ):
        out = jax.jit(render, static_argnums=2)(gaussians, cameras, config, colors=colors)
        assert bool(jnp.all(jnp.isfinite(out.rgb))) and bool(jnp.all(jnp.isfinite(out.alpha)))
        tiles = out.info.tiles
        used = int(tiles.num_pairs)
        assert 0 < used < tiles.gaussian_ids.size
        assert jnp.all(tiles.gaussian_ids[used:] == -1)


def test_trainer_2dgs_geom_and_3dgut_warning():
    rng = np.random.default_rng(61)
    n = 24
    pts = jnp.asarray(rng.uniform(-0.5, 0.5, size=(n, 3)), dtype=jnp.float32)
    pts = pts.at[:, 2].set(jnp.asarray(rng.uniform(2.5, 4.0, size=(n,)), dtype=jnp.float32))
    cols = jnp.asarray(rng.uniform(0.1, 0.9, size=(n, 3)), dtype=jnp.float32)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.array([[[48.0, 0.0, 16.0], [0.0, 48.0, 16.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    tgt = jnp.asarray(rng.uniform(0.0, 1.0, size=(1, 32, 32, 3)), dtype=jnp.float32)

    # 1. mode="2dgs" sets key_for_gradient="gradient_2dgs" and supports normal + dist losses.
    for use_jit in (False, True):
        scene_2d = create_splats_from_points(pts, cols, sh_degree=1)
        tr_2d = Trainer(
            scene_2d,
            TrainConfig(
                mode="2dgs",
                sh_degree=1,
                strategy="default",
                normal_loss_weight=0.05,
                dist_loss_weight=0.01,
                use_jit=use_jit,
            ),
        )
        assert tr_2d.strategy.key_for_gradient == "gradient_2dgs"
        st_2d = tr_2d.train_step(0, viewmats, Ks, tgt)
        assert np.isfinite(st_2d["loss"]) and float(st_2d["loss"]) > 0.0

    # 2. mode="3dgut" + strategy="default" warns user to use strategy="mcmc".
    scene_ut = create_splats_from_points(pts, cols, sh_degree=1)
    with pytest.warns(UserWarning, match="strategy='mcmc'"):
        Trainer(scene_ut, TrainConfig(mode="3dgut", sh_degree=1, strategy="default"))


def _write_mini_colmap_dir(root: Path) -> Path:
    sparse = root / "sparse" / "0"
    imgs = root / "images"
    sparse.mkdir(parents=True, exist_ok=True)
    imgs.mkdir(parents=True, exist_ok=True)

    arr = np.full((32, 32, 3), 128, dtype=np.uint8)
    Image.fromarray(arr).save(imgs / "img0.png")

    (sparse / "cameras.txt").write_text("1 PINHOLE 32 32 48.0 48.0 16.0 16.0\n", encoding="utf-8")
    (sparse / "images.txt").write_text(
        "1 1.0 0.0 0.0 0.0 0.0 0.0 0.0 1 img0.png\n0.0 0.0 -1\n",
        encoding="utf-8",
    )
    pts_lines = [
        f"{i + 1} {0.1 * ((i % 4) - 1.5):.3f} {0.1 * ((i // 4) - 1.5):.3f} 3.0 120 140 160 0.1\n"
        for i in range(12)
    ]
    (sparse / "points3D.txt").write_text("".join(pts_lines), encoding="utf-8")
    return root


def test_examples_colmap_loading_and_ssim_layout(tmp_path):
    examples_dir = str(Path(__file__).resolve().parent.parent / "examples")
    if examples_dir not in sys.path:
        sys.path.insert(0, examples_dir)

    from dynamic_surgical_trainer import Config as DynamicConfig, run_dynamic_training
    from simple_trainer import Config as SimpleConfig, run_training
    from simple_trainer_2dgs import Config2DGS, run_training_2dgs

    colmap_dir = _write_mini_colmap_dir(tmp_path / "colmap_scene")

    res_3d = run_training(
        SimpleConfig(
            data_type="colmap",
            data_dir=colmap_dir,
            resolution=1,
            max_steps=2,
            sh_degree=1,
            log_every=1,
            result_dir=tmp_path / "out_3d",
            save_ply=False,
        )
    )
    assert np.isfinite(res_3d["loss"])
    assert -1.0 <= res_3d["ssim"] <= 1.0

    res_2d = run_training_2dgs(
        Config2DGS(
            data_dir=colmap_dir,
            resolution=1,
            max_steps=2,
            sh_degree=1,
            log_every=1,
            result_dir=tmp_path / "out_2d",
            save_ply=False,
        )
    )
    assert np.isfinite(res_2d["loss"])
    assert -1.0 <= res_2d["ssim"] <= 1.0

    res_4d = run_dynamic_training(
        DynamicConfig(
            coarse_steps=2,
            fine_steps=2,
            log_every=2,
            width=32,
            height=32,
            init_max_points=64,
        )
    )
    assert np.isfinite(res_4d["loss"])


@pytest.mark.gpu
@pytest.mark.cute
def test_cute_backend_respects_float64_dtype(monkeypatch):
    if not cute_available():
        pytest.skip("CUDA/CUTLASS unavailable")
    monkeypatch.setenv("SPLATAX_BACKEND", "cute")
    from splatax._src.backend import use_cute

    assert use_cute(jnp.float32) is True
    assert use_cute(jnp.float64) is False
    assert use_cute(jnp.float16) is False
    # Make sure os import is used / env restored cleanly by monkeypatch
    assert os.environ["SPLATAX_BACKEND"] == "cute"
