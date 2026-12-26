# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Unit tests covering back-end selection, parts of the training, and Pallas extras."""

from __future__ import annotations

import builtins
import json
import sys
import threading
import types
from pathlib import Path
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from flax import nnx
from PIL import Image

from _pallas_helpers import _backend_env
from _training import record_compiled_steps, run_steps, small_scene
from splatax import Cameras, Gaussians, RenderConfig, io, render
from splatax._src import backend
from splatax._src.numerics import _quat_to_rotmat
from splatax.cameras import ShutterType, SpinningDirection, SpinningLidar
from splatax.data import ColmapCamera, Frame
from splatax.densify import DefaultStrategy, MCMCStrategy
from splatax.losses import fused_l1_ssim_loss
from splatax.nn import PPISP, BilateralGrid, PoseCorrection, PPISPConfig
from splatax.rendering._common import Rendered
from splatax.train import (
    AuxState,
    Batch,
    Metrics,
    TrainConfig,
    _checkpoint,
    _loop,
    _step,
    create_state,
    train_and_evaluate,
)
from splatax.train._loss import loss_config
from splatax.train._pairs import empty_record
from splatax.train._step import StepInputs, StepSpec, StepState


def _has_cuda_sm90() -> bool:
    if jax.default_backend() != "gpu":
        return False
    devs = jax.devices("gpu")
    cc = getattr(devs[0], "compute_capability", "0.0") if devs else "0.0"
    parts = tuple(int(p) for p in str(cc).split(".")[:2])
    return parts >= (9, 0)


def test_backend_detection_and_selection(monkeypatch):
    orig_import = builtins.__import__
    try:
        monkeypatch.setattr(jax, "default_backend", lambda: "gpu")

        def block_cutlass(name, *a, **kw):
            if name.startswith("cutlass"):
                raise ImportError("no cutlass")
            return orig_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", block_cutlass)
        backend.cute_available.cache_clear()
        assert backend.cute_available() is False

        fake_cutlass = types.ModuleType("cutlass")
        fake_cutlass_jax = types.ModuleType("cutlass.jax")
        monkeypatch.setattr(builtins, "__import__", orig_import)
        monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)
        monkeypatch.setitem(sys.modules, "cutlass.jax", fake_cutlass_jax)
        backend.cute_available.cache_clear()
        assert backend.cute_available() is True

        def block_mosaic(name, *a, **kw):
            if "mosaic" in name or name == "jax.pallas":
                raise ImportError("no mosaic")
            return orig_import(name, *a, **kw)

        monkeypatch.setattr(builtins, "__import__", block_mosaic)
        backend.pallas_available.cache_clear()
        assert backend.pallas_available() is False

        monkeypatch.setattr(builtins, "__import__", orig_import)
        fake_pl = types.ModuleType("jax.pallas")
        fake_pl.mosaic_gpu = types.ModuleType("jax.pallas.mosaic_gpu")
        monkeypatch.setitem(sys.modules, "jax.pallas", fake_pl)
        monkeypatch.setitem(sys.modules, "jax.pallas.mosaic_gpu", fake_pl.mosaic_gpu)
        monkeypatch.setattr(
            jax, "devices", lambda kind=None: [SimpleNamespace(compute_capability="8.6")]
        )
        backend.pallas_available.cache_clear()
        assert backend.pallas_available() is False
        backend.cute_available.cache_clear()
        assert backend.cute_available() is True

        monkeypatch.setattr(  # Turing, for example the T4: older than CuTe supports
            jax, "devices", lambda kind=None: [SimpleNamespace(compute_capability="7.5")]
        )
        backend.cute_available.cache_clear()
        assert backend.cute_available() is False

        monkeypatch.setattr(
            jax, "devices", lambda kind=None: (_ for _ in ()).throw(RuntimeError("x"))
        )
        backend.pallas_available.cache_clear()
        assert backend.pallas_available() is True

        monkeypatch.setattr(backend, "pallas_available", lambda: False)
        monkeypatch.setattr(backend, "cute_available", lambda: False)
        monkeypatch.setenv("SPLATAX_BACKEND", "pallas")
        with pytest.raises(RuntimeError, match="Pallas GPU is unavailable"):
            backend.use_pallas()
        monkeypatch.setenv("SPLATAX_BACKEND", "cute")
        with pytest.raises(RuntimeError, match="CUTLASS is unavailable"):
            backend.use_cute()
        monkeypatch.setenv("SPLATAX_BACKEND", "invalid_backend")
        with pytest.raises(ValueError, match="Unknown SPLATAX_BACKEND"):
            backend.use_pallas()
        with pytest.raises(ValueError, match="Unknown SPLATAX_BACKEND"):
            backend.use_cute()
        monkeypatch.setenv("SPLATAX_BACKEND", "jax")
        assert backend.use_pallas() is False and backend.use_cute() is False
        with pytest.raises(NotImplementedError, match="deterministic=True"):
            backend.require_deterministic_fallback("test_op")
    finally:
        monkeypatch.undo()
        backend.cute_available.cache_clear()
        backend.pallas_available.cache_clear()


@pytest.mark.parametrize("absgrad", [False, True])
def test_custom_loop_collects_the_statistics_of_the_training(absgrad):
    """``DefaultStrategy.accumulate`` takes the gradients of ``render``, here for two cameras."""
    gaussians, batch = small_scene(sh_degree=0)
    eye = jnp.eye(4)
    # The second camera is farther away, and does not see the Gaussians in front of its plane.
    viewmats = jnp.stack([eye, eye.at[2, 3].set(-3.0)])
    cameras = batch.cameras.replace(viewmats=viewmats, Ks=jnp.tile(batch.cameras.Ks, (2, 1, 1)))
    target = jnp.concatenate([batch.target_rgb, 1.0 - batch.target_rgb])
    strategy = DefaultStrategy(absgrad=absgrad, refine_scale2d_stop_iter=100)
    config = TrainConfig(sh_degree=0, strategy=strategy)
    state, (loss,) = run_steps(create_state(gaussians, config), Batch(cameras, target), [0])

    def loss_fn(perturbation):
        out = render(
            gaussians,
            cameras,
            RenderConfig(absgrad=absgrad, info=True),
            means2d_perturbation=perturbation,
        )
        return fused_l1_ssim_loss(out.rgb, target), out.info.radii

    n = gaussians.num_gaussians
    (want, radii), gradient = jax.value_and_grad(loss_fn, has_aux=True)(jnp.zeros((2, n, 2)))
    assert loss == pytest.approx(float(want), rel=1e-5)
    stats = strategy.accumulate(strategy.init(gaussians), gradient, radii, width=48, height=40)
    assert set(np.asarray(stats.count)) == {1.0, 2.0} and stats.radii.max() > 0.05
    for name in ("grad2d", "count", "radii"):
        got = getattr(state.stats, name)[:n]
        np.testing.assert_allclose(got, getattr(stats, name), rtol=1e-3, atol=1e-7, err_msg=name)


@pytest.mark.usefixtures("tight_capacities")
def test_the_end_of_the_densification_frees_statistics_and_padding():
    gaussians, batch = small_scene(40)
    faint = jnp.arange(40) >= 30
    gaussians = gaussians.replace(logit_opacities=jnp.where(faint, -9.0, 0.0))
    strategy = DefaultStrategy(
        grow_grad2d=1.0, refine_start_iter=0, refine_every=1, refine_stop_iter=3
    )
    shapes, losses = [], []
    for options in ({"bucket_min_size": 1, "bucket_step": 16}, {"use_bucketing": False}):
        state = create_state(gaussians, TrainConfig(sh_degree=2, strategy=strategy, **options))
        for step in range(5):
            state, loss = run_steps(state, batch, [step])
            losses += loss
            shapes.append((state.num_gaussians, len(state.params.means), len(state.stats.count)))
    # The capacity stays while Gaussians may come back.
    assert shapes[:5] == [(40, 48, 48), (30, 48, 48), (30, 32, 1), (30, 32, 1), (30, 32, 1)]
    assert shapes[5:] == [(40, 40, 40), (30, 30, 30), (30, 30, 1), (30, 30, 1), (30, 30, 1)]
    np.testing.assert_allclose(losses[:5], losses[5:], rtol=5e-4)


def test_pose_correction():
    viewmats = jnp.eye(4).at[:3, :3].set(_quat_to_rotmat(jnp.array([0.9, 0.1, -0.3, 0.2])))
    cameras = Cameras(jnp.stack([viewmats, viewmats]), jnp.stack([jnp.eye(3)] * 2), 8, 8)
    same = PoseCorrection(3)
    np.testing.assert_allclose(same(cameras, jnp.array([0, 2])).viewmats, cameras.viewmats)
    assert same.regularization_loss() == 0

    # The first camera moves by (1, 2, 3) in its own frame, where the second one stays.
    poses = PoseCorrection(3, init=nnx.initializers.normal(0.1), rngs=nnx.Rngs(0))
    assert poses.embeds.shape == (3, 9) and poses.regularization_loss() > 0
    poses.embeds.set_value(jnp.zeros((3, 9)).at[2, :3].set(jnp.array([1.0, 2.0, 3.0])))
    moving = cameras.replace(viewmats_end=cameras.viewmats.at[:, 0, 3].add(0.5))
    moved = poses(moving, jnp.array([2, 0]))
    for before, after in (
        (moving.viewmats, moved.viewmats),
        (moving.viewmats_end, moved.viewmats_end),
    ):
        np.testing.assert_allclose(after[1], before[1])
        np.testing.assert_allclose(after[0, :3, :3], before[0, :3, :3])
        np.testing.assert_allclose(before[0, :3, 3] - after[0, :3, 3], [1.0, 2.0, 3.0], atol=1e-6)


@pytest.mark.parametrize(
    ("module", "ids"),
    [
        (BilateralGrid(2, (3, 4, 5)), 1),
        (PPISP(1, 2, PPISPConfig(exposure_reg=0.3)), 2),
    ],
    ids=["bilateral_grid", "ppisp"],
)
def test_color_corrections_start_as_the_identity(module, ids):
    rgb = jax.random.uniform(jax.random.key(0), (1, 4, 6, 3))
    corrected = module(rgb, *[jnp.array([0])] * ids)
    np.testing.assert_allclose(corrected, rgb, atol=1e-6)
    assert module.regularization_loss() == 0


def test_color_corrections_have_a_regularization():
    ppisp = PPISP(1, 2, PPISPConfig(exposure_reg=0.3))
    ppisp.exposure.set_value(jnp.array([1.0, 3.0]))
    np.testing.assert_allclose(ppisp.regularization_loss(), 0.3 * 5)

    grid = BilateralGrid(1, (3, 4, 5))
    assert grid.grids.shape == (1, 12, 5, 4, 3)
    grid.grids.set_value(grid.grids.get_value() * jnp.arange(3.0))
    # The three diagonal entries of the twelve grow by one along the width.
    np.testing.assert_allclose(grid.regularization_loss(), 3 / 12, rtol=1e-6)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("kind", ["bilateral_grid", "ppisp"])
def test_color_corrections_of_the_kernels_agree_with_pure_jax(kind):
    views, cameras = jnp.array([2, 0, 2]), jnp.array([1, 0, 1])
    module, ids = {
        "bilateral_grid": (BilateralGrid(3, (4, 5, 6)), [views]),
        "ppisp": (PPISP(2, 3), [views, cameras]),
    }[kind]
    rng = np.random.default_rng(0)
    graphdef, params = nnx.split(module)
    params = jax.tree.map(lambda x: x + jnp.float32(0.1 * rng.normal(size=x.shape)), params)
    rgb = jnp.float32(rng.uniform(0.05, 0.95, (3, 37, 53, 3)))
    weights = jnp.float32(rng.normal(size=rgb.shape))

    def loss(params, rgb):
        image = nnx.merge(graphdef, params)(rgb, *ids)
        return jnp.sum(image * weights), image

    grad = jax.grad(loss, argnums=(0, 1), has_aux=True)
    with _backend_env("jax"):
        want = grad(params, rgb)
    with _backend_env("pallas"):
        got = grad(params, rgb)
    for (path, w), g in zip(jax.tree.leaves_with_path(want), jax.tree.leaves(got), strict=True):
        atol = 1e-4 * float(jnp.abs(w).max())
        np.testing.assert_allclose(g, w, atol=atol, err_msg=jax.tree_util.keystr(path))


def test_settings_in_checkpoints():
    values = {"path": Path("a/b"), "int": np.int32(3), "float": np.float32(1.5)}
    encoded = json.dumps(values, default=_checkpoint._to_json)
    assert json.loads(encoded) == {"path": "a/b", "int": 3, "float": 1.5}


@pytest.mark.parametrize("has_aux", [False, True])
@pytest.mark.parametrize("method", ["3dgs", "2dgs"])
def test_step_hands_every_gradient_to_the_optimizer_kernel(monkeypatch, method, has_aux):
    """With stand-ins for the renderer and the kernels, so that it runs without a GPU."""
    names = ("means", "scales", "quats", "opacities", "sh0")
    weights = dict(zip(names, (1.0, 2.0, 3.0, 4.0, 5.0), strict=True))
    activated = []

    def activate(scales, opacities):
        activated.append(True)
        return jnp.exp(scales), jax.nn.sigmoid(opacities)

    def optimizer(params, grads, m, v, *, lrs, n_active, grad2d, count, radii_stat, **options):
        assert options["fuse_stats"] and options["need_radii_stat"] and options["is_bucketed"]
        assert (options["scales_act"] is None) == (options["opacities_act"] is None) != has_aux
        params = tuple(p - lrs[i] * g for i, (p, g) in enumerate(zip(params, grads, strict=True)))
        color_grads, visible, slot = options["pending"]
        pending = color_grads.at[slot].set(grads[4][:, 0]), visible.at[slot].set(3)
        radii_stat = radii_stat + options["inv_max_wh"]
        return params, m, v, grad2d + 1.0, count + n_active, radii_stat, pending

    kernels = types.ModuleType("stand-in")
    kernels.prep_scales_opacities_pallas = activate
    kernels.selective_adam_trainer_tail_pallas = optimizer
    for module in ("_activations", "_adam_tail"):
        monkeypatch.setitem(sys.modules, f"splatax._src.pallas.{module}", kernels)

    def renderer(gaussians, cameras, config, *, means2d_perturbation, options):
        assert options.defer_sh_grad and options.active_sh_degree is not None
        assert options.raw_activations != has_aux
        arrays = (
            gaussians.means,
            gaussians.scales,
            gaussians.quats,
            gaussians.opacities,
            gaussians.sh0,
        )
        total = sum(w * jnp.sum(x) for w, x in zip(weights.values(), arrays, strict=True))
        return Rendered(
            image=0.5 + 1e-3 * jnp.broadcast_to(total, (1, 16, 16, 3)),
            alpha=jnp.ones((1, 16, 16, 1)),
            radii=jnp.ones((1, 2, 2), dtype=jnp.int32),
            required=jnp.int32(7),
            overflow=jnp.bool_(False),
        )

    monkeypatch.setattr(_step, "render_2d", renderer)
    monkeypatch.setattr(_step, "render_3d", renderer)
    spec = StepSpec(
        backend="pallas",
        render=RenderConfig(method=method, sh_degree=1),
        loss=loss_config(TrainConfig(sh_degree=1), 1.0, has_depth=False),
        capacity=2,
        is_padded=True,
        num_cameras=1,
        height=16,
        width=16,
        has_aux=has_aux,
        has_stats=True,
        has_radii=True,
        dynamic_sh_degree=True,
    )
    shapes = ((2, 3), (2, 3), (2, 4), (2,), (2, 1, 3))

    def zeros():
        arrays = {name: jnp.zeros(shape) for name, shape in zip(names, shapes, strict=True)}
        return arrays | {"shN": jnp.zeros((2, 3, 3))}

    pending = (
        jnp.zeros((4, 1, 2, 3), jnp.bfloat16),
        jnp.zeros((4, 1, 1), jnp.int32),
        jnp.zeros((4, 1, 3)),
    )
    viewmats = jnp.eye(4).at[:3, 3].set(jnp.asarray([1.0, 2.0, 3.0]))[None]
    cameras = Cameras(viewmats, jnp.eye(3)[None], 16, 16)
    rates = np.array([1.0, 0.5, 2.0, 0.25, 4.0, 8.0], dtype=np.float32)
    values = dict.fromkeys(StepInputs._fields) | {
        "learning_rates": rates,
        "num_gaussians": jnp.int32(2),
        "slot": jnp.int32(1),
        "sh_degree": jnp.int32(0),
        "aux": AuxState(),
        "record": empty_record(jax.devices()[0]),
    }
    out = _step.compiled_step.__wrapped__(spec)(
        StepState(zeros(), zeros(), zeros(), pending, *(jnp.zeros(2) for _ in range(3))),
        Batch(cameras, jnp.zeros((1, 16, 16, 3))),
        StepInputs(**values),
    )
    assert len(activated) == (1 if has_aux else 0)
    assert out.record[0] == 7 and out.record[1] == 0
    assert out.state.grad2d.tolist() == [1.0, 1.0] and out.state.count.tolist() == [2.0, 2.0]
    assert out.state.radii.tolist() == [1 / 16, 1 / 16]
    steps = [
        -np.unique(out.state.params[name]) / (rate * weights[name])
        for name, rate in zip(names, rates, strict=False)
    ]
    np.testing.assert_allclose(np.concatenate(steps), steps[0][0], rtol=1e-5)
    assert steps[0][0] > 0.0
    # The higher coefficients wait for a later step.
    color_grads, visible, offsets = out.state.pending
    np.testing.assert_allclose(color_grads[1], weights["sh0"] * steps[0][0], rtol=2**-8)
    assert visible.flatten().tolist() == [0, 3, 0, 0]
    assert offsets[1].tolist() == [[1.0, 2.0, 3.0]] and not jnp.any(offsets[0])
    assert not jnp.any(out.state.params["shN"])


def _fisheye_frame(tmp_path: Path) -> Frame:
    Image.fromarray(np.full((8, 8, 3), 127, dtype=np.uint8)).save(tmp_path / "0.png")
    camera = ColmapCamera(
        np.eye(4, dtype=np.float32),
        10.0,
        10.0,
        4.0,
        4.0,
        8,
        8,
        camera_model="fisheye",
        radial_coeffs=np.array([0.1, 0.0, 0.0, 0.0], dtype=np.float32),
        tangential_coeffs=np.zeros((2,), dtype=np.float32),
    )
    return Frame(image_path=tmp_path / "0.png", camera=camera, image_id=0)


def test_loop_passes_on_the_frames_and_closes_the_loader(tmp_path: Path, monkeypatch):
    points = jnp.array([[0, 0, 2], [1, 0, 2], [0, 1, 2], [0, 0, 3]], dtype=jnp.float32)
    frames = [_fisheye_frame(tmp_path)]
    config = TrainConfig(
        max_steps=2,
        method="3dgut",
        strategy=MCMCStrategy(),
        pose_opt=True,
        num_workers=0,
        cache_images=True,
    )
    batches = []

    def is_loading() -> bool:
        return any(t.name.startswith("splatax-images") for t in threading.enumerate())

    def train_step(state, batch):
        assert is_loading()
        batches.append(batch)
        return state.replace(step=state.step + 1), Metrics(jnp.float32(0.1), 4)

    monkeypatch.setattr(_loop, "train_step", train_step)
    out_ply = tmp_path / "out.ply"
    train_and_evaluate(frames, points, jnp.full((4, 3), 0.5), config, output_ply=out_ply)
    assert len(batches) == 2 and not is_loading()
    cameras = batches[0].cameras
    assert cameras.model == "fisheye" and cameras.radial_coeffs[0, 0] == jnp.float32(0.1)
    assert batches[0].image_ids.tolist() == batches[0].camera_ids.tolist() == [0]
    assert batches[0].target_rgb.dtype == jnp.uint8 and jnp.all(batches[0].target_rgb == 127)
    np.testing.assert_array_equal(io.load_ply(out_ply).means, points)

    def failing_step(state, batch):
        raise RuntimeError("boom")

    monkeypatch.setattr(_loop, "train_step", failing_step)
    with pytest.raises(RuntimeError, match="boom"):
        train_and_evaluate(frames, points, points, config)
    assert not is_loading()


def test_training_with_a_fisheye_camera(tmp_path: Path):
    """The cameras of the images reach the renderer with their distortion."""
    points = jnp.array([[0, 0, 2], [0.5, 0, 2], [0, 0.5, 2], [0, 0, 3]], dtype=jnp.float32)
    config = TrainConfig(max_steps=2, method="3dgut", strategy=MCMCStrategy(), num_workers=0)
    state, _ = train_and_evaluate([_fisheye_frame(tmp_path)], points, jnp.full((4, 3), 0.5), config)
    assert state.step == 2 and jnp.all(jnp.isfinite(state.gaussians.means))
    assert jnp.any(state.exp_avg.sh0 != 0.0)


@pytest.mark.parametrize("kind", ["rolling shutter", "lidar"])
def test_training_step_with_other_sensors(kind):
    gaussians, batch = small_scene(sh_degree=0)
    if kind == "lidar":
        lidar = SpinningLidar.create(
            row_elevations_rad=jnp.linspace(0.3, -0.3, 8),
            column_azimuths_rad=jnp.linspace(0.3, -0.3, 16),
            row_azimuth_offsets_rad=jnp.zeros(8),
            spinning_direction=SpinningDirection.CLOCKWISE,
        )
        # Its x axis, the middle of the scan, is the z axis of the scene.
        viewmat = jnp.array([[0.0, 0, 1, 0], [-1, 0, 0, 0], [0, -1, 0, 0], [0, 0, 0, 1]])
        cameras = Cameras.from_lidar(viewmat[None], lidar)
    else:
        cameras = batch.cameras.replace(
            shutter=ShutterType.ROLLING_TOP_TO_BOTTOM,
            viewmats_end=batch.cameras.viewmats.at[:, 0, 3].add(0.1),
        )
    moved = gaussians.replace(means=gaussians.means + 0.02)
    target = render(moved, cameras, RenderConfig(method="3dgut")).rgb
    config = TrainConfig(method="3dgut", strategy=MCMCStrategy(), sh_degree=0)
    _, losses = run_steps(create_state(gaussians, config), Batch(cameras, target), range(8))
    assert losses[-1] < 0.8 * losses[0]


# ---------------------------------------------------------------------------
# GPU tests for the silhouette conics of Pallas and the number of compiled steps
# ---------------------------------------------------------------------------


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda_sm90(), reason="Requires sm_90+ CUDA GPU for Pallas Mosaic GPU")
def test_pallas_conics_and_active_degree(monkeypatch):
    from splatax._src.pallas._conics import conics_from_3dgut_pinhole_pallas
    from splatax._src.pallas.sh import spherical_harmonics_pallas

    monkeypatch.setenv("SPLATAX_BACKEND", "pallas")

    # Empty fast path.
    um0, uc0 = conics_from_3dgut_pinhole_pallas(
        jnp.zeros((0, 3)),
        jnp.zeros((0, 4)),
        jnp.zeros((0, 3)),
        jnp.eye(4)[None],
        jnp.eye(3)[None],
        jnp.zeros((1, 0, 2)),
        jnp.zeros((1, 0, 2), jnp.int32),
        jnp.zeros((1, 0)),
    )
    assert um0.shape == (1, 0, 2) and uc0.shape == (1, 0, 3)

    # Batched (B=2, C=2, N=4) exercising std, near-z=0, opa>1, zero-quat, and skewed K fallbacks.
    means = jnp.broadcast_to(
        jnp.array(
            [[0.0, 0.0, 3.0], [0.0, 0.0, 0.05], [0.1, -0.1, 2.5], [0.0, 0.0, 2.0]], jnp.float32
        ),
        (2, 4, 3),
    )
    quats = jnp.broadcast_to(
        jnp.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            jnp.float32,
        ),
        (2, 4, 4),
    )
    scales = jnp.full((2, 4, 3), 0.1, dtype=jnp.float32)
    vm = jnp.broadcast_to(jnp.eye(4, dtype=jnp.float32), (2, 2, 4, 4))
    K_std = jnp.array([[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], jnp.float32)
    K_skew = jnp.array([[40.0, 2.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]], jnp.float32)
    Ks = jnp.broadcast_to(jnp.stack([K_std, K_skew], axis=0), (2, 2, 3, 3))
    m2d = jnp.full((2, 2, 4, 2), 16.0, dtype=jnp.float32)
    rad = jnp.full((2, 2, 4, 2), 8, dtype=jnp.int32).at[0, 0, 3].set(0)
    opa = jnp.broadcast_to(jnp.array([0.8, 0.8, 1.4, 0.8], jnp.float32), (2, 2, 4))
    um, uc = conics_from_3dgut_pinhole_pallas(means, quats, scales, vm, Ks, m2d, rad, opa)
    assert um.shape == (2, 2, 4, 2) and uc.shape == (2, 2, 4, 3)

    # active_degree validation requires defer_bwd=True.
    with pytest.raises(ValueError, match="defer_bwd=True"):
        spherical_harmonics_pallas(
            1,
            means[0],
            vm[0, :1],
            (jnp.zeros((4, 1, 3)), jnp.zeros((4, 3, 3))),
            radii_mask=rad[0, :1],
            active_degree=jnp.int32(0),
            defer_bwd=False,
        )


@pytest.mark.gpu
@pytest.mark.skipif(not _has_cuda_sm90(), reason="Requires sm_90+ CUDA GPU for Pallas Mosaic GPU")
@pytest.mark.parametrize(
    "options,schedule",
    [
        ({"sh_degree": 2}, (0, 1, 2)),
        (
            {
                "method": "2dgs",
                "sh_degree": 1,
                "normal_loss_weight": 0.05,
                "normal_start_iter": 1,
                "dist_loss_weight": 0.01,
                "dist_start_iter": 2,
            },
            (2, 3),
        ),
    ],
    ids=["sh_degree", "geometry"],
)
def test_pallas_schedules_share_one_compiled_step(monkeypatch, options, schedule):
    """Neither the next SH degree nor the start of a second geometry loss needs a compilation."""
    monkeypatch.setenv("SPLATAX_BACKEND", "pallas")
    steps = record_compiled_steps(monkeypatch)
    points = jnp.array([[0, 0, 2], [0.2, 0, 2], [0, 0.2, 2], [0.1, 0.1, 2.5]], dtype=jnp.float32)
    config = TrainConfig(sh_degree_interval=1, use_bucketing=False, **options)
    gaussians = Gaussians.from_points(points, jnp.full((4, 3), 0.5), sh_degree=config.sh_degree)
    K = jnp.array([[[40.0, 0.0, 16.0], [0.0, 40.0, 16.0], [0.0, 0.0, 1.0]]], jnp.float32)
    batch = Batch(Cameras(jnp.eye(4)[None], K, 16, 16), jnp.full((1, 16, 16, 3), 0.5))
    run_steps(create_state(gaussians, config), batch, schedule)
    assert [step._jitted._cache_size() for step in steps.values()] == [1]
