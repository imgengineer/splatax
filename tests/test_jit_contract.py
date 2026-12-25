# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""``jax.jit`` contract of the functional API: pair-arena overflow reporting and ``packed``."""

from __future__ import annotations

import warnings
from types import SimpleNamespace

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from splatax._src.backend import cute_available, pallas_available
from splatax._src.lidar import (
    RowOffsetStructuredSpinningLidarModelParameters,
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
    compute_angles_to_columns_map as compute_lidar_angles_to_columns_map,
    compute_tiling as compute_lidar_tiling,
)
from splatax._src.ops.intersection import intersect_tiles
from splatax._src.rendering.gaussians_2d import rasterization_2dgs
from splatax._src.rendering.gaussians_3d import rasterization
from splatax._src.rendering.inference import rasterize_gaussian_inference_scene
from splatax._src.rendering.inference_renderer import GaussianInferenceRenderer
from splatax._src.rendering.tiles import _render_with_retry
from splatax._src.scene.inference_scene import GaussianInferenceScene
from splatax.data import ColmapCamera
from splatax.train import TrainConfig, Trainer, create_splats_from_points
from splatax.viewer import SplatViewRenderer

W = H = 256
FOCAL = 200.0


def _available_backends() -> list[str]:
    backends = ["jax"]
    if cute_available():
        backends.append("cute")
    if pallas_available():
        backends.append("pallas")
    return backends


def _scene(scales: tuple[float, float, float], n: int = 40, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    means = rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32)
    means[:, 2] += 4.0
    quats = rng.standard_normal((n, 4)).astype(np.float32)
    quats /= np.linalg.norm(quats, axis=1, keepdims=True)
    K = np.array([[FOCAL, 0.0, W / 2], [0.0, FOCAL, H / 2], [0.0, 0.0, 1.0]], np.float32)
    return {
        "means": jnp.asarray(means),
        "quats": jnp.asarray(quats),
        "scales": jnp.asarray(np.tile(np.asarray(scales, np.float32), (n, 1))),
        "opacities": jnp.full((n,), 0.05, dtype=jnp.float32),
        "colors": jnp.asarray(rng.uniform(0.0, 1.0, (n, 3)).astype(np.float32)),
        "viewmats": jnp.eye(4, dtype=jnp.float32)[None],
        "Ks": jnp.asarray(K)[None],
    }


# Every Gaussian covers all 256 tiles: 10,240 pairs, above each backend's static default arena.
_HUGE = (3.0, 3.0, 3.0)
# Thin rotated Gaussians: few pairs, and most bounding-box tiles miss the ellipse.
_THIN = (0.4, 0.02, 0.02)


def _render_fn(mode: str, max_isects: int | None = None):
    fn = rasterization if mode == "3dgs" else rasterization_2dgs

    def render(**scene):
        out = fn(**scene, width=W, height=H, packed=False, max_isects=max_isects)
        return out[0], out[1], out[-1]

    return render


@pytest.mark.parametrize("render", [rasterization, rasterization_2dgs])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_jax_x64_rasterization_and_grad(monkeypatch, render, dtype):
    monkeypatch.setenv("SPLATAX_BACKEND", "jax")
    with jax.enable_x64():
        scene = {k: v.astype(dtype) for k, v in _scene(_HUGE, n=2).items()}
        means = scene.pop("means")

        def loss(m):
            return render(means=m, **scene, width=16, height=16, packed=False)[0].sum()

        value, grad = jax.jit(jax.value_and_grad(loss))(means)
        assert value.dtype == grad.dtype == dtype
        assert value > 0 and jnp.isfinite(grad).all()


@pytest.mark.parametrize("mode", ["2dgs", "eval3d"])
@pytest.mark.parametrize("n", [0, 2])
def test_jax_empty_render_and_background_gradient(monkeypatch, mode, n):
    monkeypatch.setenv("SPLATAX_BACKEND", "jax")
    scene = _scene(_THIN, n=n)
    scene["means"] = scene["means"].at[:, 2].set(-2)
    render = rasterization_2dgs if mode == "2dgs" else rasterization
    options = dict(with_ut=True, with_eval3d=True) if mode == "eval3d" else {}
    bg = jnp.array([[0.25, 0.125, 0.5]])

    def loss(background):
        out = render(**scene, width=16, height=16, backgrounds=background, packed=False, **options)
        return out[0].sum(), out[1]

    (value, alpha), grad = jax.value_and_grad(loss, has_aux=True)(bg)
    assert value == 256 * bg.sum()
    assert not jnp.any(alpha)
    np.testing.assert_array_equal(grad, jnp.full_like(bg, 256))


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("mode", ["3dgs", "2dgs"])
def test_jit_arena_overflow_is_reported_and_recoverable(monkeypatch, backend, mode):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    scene = _scene(_HUGE)
    rgb_e, alpha_e, meta_e = _render_fn(mode)(**scene)
    assert not bool(meta_e["isect_overflow"])

    # Default static arena under jit is too small for this scene: the meta must say so.
    _, alpha_j, meta_j = jax.jit(_render_fn(mode))(**scene)
    assert bool(meta_j["isect_overflow"])
    required = int(meta_j["max_isects_required"])
    assert required > int(meta_j["pair_count"][0])
    assert float(jnp.max(jnp.abs(alpha_j - alpha_e))) > 1e-2

    # Re-tracing with the reported requirement reproduces the exact (eager) render.
    rgb_f, alpha_f, meta_f = jax.jit(_render_fn(mode, max_isects=required))(**scene)
    assert not bool(meta_f["isect_overflow"])
    assert int(meta_f["max_isects_required"]) == required
    np.testing.assert_allclose(np.asarray(rgb_f), np.asarray(rgb_e), atol=1e-5)
    np.testing.assert_allclose(np.asarray(alpha_f), np.asarray(alpha_e), atol=1e-5)


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("mode", ["3dgs", "2dgs"])
def test_jit_arena_no_false_overflow(monkeypatch, backend, mode):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    scene = _scene(_THIN)
    rgb_e, alpha_e, _ = _render_fn(mode)(**scene)
    rgb_j, alpha_j, meta_j = jax.jit(_render_fn(mode))(**scene)
    assert not bool(meta_j["isect_overflow"])
    assert int(meta_j["max_isects_required"]) >= int(meta_j["pair_count"][0]) > 0
    np.testing.assert_allclose(np.asarray(rgb_j), np.asarray(rgb_e), atol=1e-5)
    np.testing.assert_allclose(np.asarray(alpha_j), np.asarray(alpha_e), atol=1e-5)


@pytest.mark.parametrize("backend", _available_backends())
def test_explicit_max_isects_overflow_is_reported_eagerly(monkeypatch, backend):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    scene = _scene(_THIN)
    _, _, meta_ok = _render_fn("3dgs")(**scene)
    required = int(meta_ok["max_isects_required"])
    _, _, meta_small = _render_fn("3dgs", max_isects=required - 1)(**scene)
    assert bool(meta_small["isect_overflow"])
    assert int(meta_small["max_isects_required"]) == required
    _, _, meta_fit = _render_fn("3dgs", max_isects=required)(**scene)
    assert not bool(meta_fit["isect_overflow"])


def _full_screen_isects(n: int, width: int, height: int, *, ellipse: bool, max_isects: int | None):
    """Intersections of ``n`` Gaussians that all cover the whole image; the last is the nearest."""
    return intersect_tiles(
        jnp.broadcast_to(jnp.array([width / 2, height / 2]), (1, n, 2)),
        jnp.full((1, n, 2), 3 * width, dtype=jnp.int32),
        jnp.arange(n, 0, -1, dtype=jnp.float32)[None],
        16,
        width // 16,
        -(-height // 16),
        conics=jnp.broadcast_to(jnp.array([1e-8, 0.0, 1e-8]), (1, n, 3)) if ellipse else None,
        opacities=jnp.full((1, n), 0.9) if ellipse else None,
        max_isects=max_isects,
        _return_overflow=True,
    )


# Above 2**30, 2**31, 2**32 and 2 * 2**32 intersections, the last on the kernels for large scenes.
@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("ellipse", [False, True])
@pytest.mark.parametrize(
    "n, width, height",
    [(33_141, 3840, 2160), (66_283, 3840, 2160), (132_565, 3840, 2160), (1_060_000, 1920, 1080)],
)
def test_more_intersections_than_int32_holds_are_an_overflow(
    monkeypatch, backend, ellipse, n, width, height
):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    max_isects = 40_000
    _, ids, gaussians, count, required, overflow = _full_screen_isects(
        n, width, height, ellipse=ellipse, max_isects=max_isects
    )
    num_tiles = (width // 16) * -(-height // 16)
    assert bool(overflow[0]) and int(required[0]) == 2**30 + 1
    # The buffer is filled as in any other overflow: each entry is a different pair.
    assert int(count[0]) == max_isects
    pairs = np.stack([np.asarray(ids), np.asarray(gaussians)], axis=1)
    assert pairs.min() >= 0 and pairs[:, 0].max() < num_tiles and pairs[:, 1].max() < n
    assert len(np.unique(pairs, axis=0)) == max_isects


@pytest.mark.parametrize("backend", _available_backends())
def test_more_intersections_than_the_largest_buffer_raise(monkeypatch, backend):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    n, size = 530_000, (1920, 1080)  # 2**32 + 29,832,704 intersections

    def render(max_isects):
        out = _full_screen_isects(n, *size, ellipse=False, max_isects=max_isects)
        return out[2], out[4][0], out[5][0]

    with pytest.raises(ValueError, match="2\\*\\*30 tile-Gaussian intersections"):
        render(None)  # exact size
    with pytest.raises(ValueError, match="2\\*\\*30 tile-Gaussian intersections"):
        _render_with_retry(render, max_isects=1 << 20)
    with pytest.raises(ValueError, match="2\\*\\*30 tile-Gaussian intersections"):
        _huge_trainer(4)._note_isect_stat(np.array([2**30 + 1, 1]), None, n * 120 * 68)


@pytest.mark.parametrize("backend", _available_backends())
def test_lidar_arena_overflow_is_reported(monkeypatch, backend):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    n_rows, n_cols = 8, 16
    lidar_params = RowOffsetStructuredSpinningLidarModelParameters(
        row_elevations_rad=jnp.linspace(0.3, -0.3, n_rows, dtype=jnp.float32),
        column_azimuths_rad=jnp.linspace(0.4, -0.4, n_cols, dtype=jnp.float32),
        row_azimuth_offsets_rad=jnp.zeros((n_rows,), dtype=jnp.float32),
        spinning_direction=SpinningDirection.CLOCKWISE,
        spinning_frequency_hz=10.0,
    )
    lidar = RowOffsetStructuredSpinningLidarModelParametersExt(
        params=lidar_params,
        angles_to_columns_map=compute_lidar_angles_to_columns_map(lidar_params),
        tiling=compute_lidar_tiling(lidar_params),
    )
    means = jnp.array(
        [[5.0, 0.0, 0.0], [6.0, 0.5, 0.2], [4.5, -0.4, -0.1], [7.0, 0.1, 0.3]], dtype=jnp.float32
    )

    def render(max_isects=None):
        return rasterization(
            means=means,
            quats=jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (4, 4)),
            scales=jnp.full((4, 3), 0.35, dtype=jnp.float32),
            opacities=jnp.full((4,), 0.8, dtype=jnp.float32),
            colors=jnp.full((4, 3), 0.7, dtype=jnp.float32),
            viewmats=jnp.eye(4, dtype=jnp.float32)[None],
            Ks=jnp.eye(3, dtype=jnp.float32)[None],
            width=n_cols,
            height=n_rows,
            packed=False,
            with_ut=True,
            with_eval3d=True,
            camera_model="lidar",
            lidar_coeffs=lidar,
            render_mode="RGB-Ed",
            max_isects=max_isects,
        )[2]

    meta_ok = render()
    required = int(meta_ok["max_isects_required"])
    assert required == int(jnp.sum(meta_ok["tiles_per_gauss"])) > 1
    assert not bool(meta_ok["isect_overflow"])

    meta_small = render(max_isects=required - 1)
    assert bool(meta_small["isect_overflow"])
    assert int(meta_small["max_isects_required"]) == required
    assert not bool(render(max_isects=required)["isect_overflow"])


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("mode", ["3dgs", "2dgs"])
def test_packed_under_jit_raises_actionable_error(monkeypatch, backend, mode):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    scene = _scene(_THIN, n=8)
    fn = rasterization if mode == "3dgs" else rasterization_2dgs

    # Eager packed rendering keeps working ...
    assert bool(jnp.all(jnp.isfinite(fn(**scene, width=W, height=H, packed=True)[0])))
    # ... but its output length is data dependent, so tracing must fail with a clear message.
    with pytest.raises(ValueError, match="packed=False"):
        jax.jit(lambda **s: fn(**s, width=W, height=H, packed=True)[0])(**scene)


def test_rasterization_default_packed_under_jit_raises_actionable_error(monkeypatch):
    monkeypatch.setenv("SPLATAX_BACKEND", "jax")
    scene = _scene(_THIN, n=8)
    with pytest.raises(ValueError, match="packed=False"):
        jax.jit(lambda **s: rasterization(**s, width=W, height=H)[0])(**scene)


@pytest.mark.parametrize("backend", _available_backends())
def test_viewer_grows_arena_instead_of_dropping_gaussians(monkeypatch, backend):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    scene = _scene(_HUGE)
    n = int(scene["means"].shape[0])
    _, alpha_ref, _ = _render_fn("3dgs")(**scene)
    ref_u8 = np.clip(np.round(np.asarray(alpha_ref[0]) * 255.0), 0.0, 255.0)

    opa = np.asarray(scene["opacities"])
    renderer = SplatViewRenderer(
        {
            "means": scene["means"],
            "quats": scene["quats"],
            "scales": jnp.log(scene["scales"]),
            "opacities": jnp.asarray(np.log(opa / (1.0 - opa))),
            "sh0": jnp.zeros((n, 1, 3), dtype=jnp.float32),
            "shN": jnp.zeros((n, 0, 3), dtype=jnp.float32),
        }
    )
    camera = ColmapCamera(
        world_to_camera=np.eye(4, dtype=np.float32),
        fx=FOCAL,
        fy=FOCAL,
        cx=W / 2,
        cy=H / 2,
        width=W,
        height=H,
    )
    img = renderer.render(camera, mode="Alpha")
    assert img.shape == (H, W, 3) and img.dtype == np.uint8
    np.testing.assert_allclose(img[..., :1].astype(np.float32), ref_u8, atol=1.0)


def _huge_trainer(n: int, **cfg) -> Trainer:
    scene = _scene(_HUGE, n=n)
    splats = create_splats_from_points(scene["means"], scene["colors"], sh_degree=1)
    splats.splats["scales"].set_value(jnp.log(scene["scales"]))
    return Trainer(splats, TrainConfig(max_steps=4, sh_degree=1, **cfg), num_views=1)


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("tile_size", [8, 16])
def test_inference_retries_and_reuses_capacity(monkeypatch, backend, tile_size):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    data = _scene(_HUGE)
    camera = dict(viewmats=data.pop("viewmats"), Ks=data.pop("Ks"), width=W, height=H)
    scene = GaussianInferenceScene.from_gaussian_tensors(
        **data, id="oversized", sh_degree=None, sh_compression="none"
    )
    reference = rasterize_gaussian_inference_scene(scene, **camera, tile_size=tile_size)
    with GaussianInferenceRenderer(scene, tile_size=tile_size) as renderer:

        @jax.jit
        def traced(vm, ks):
            out = renderer.render(viewmats=vm, Ks=ks, width=W, height=H)
            return out.metadata["isect_overflow"], out.metadata["max_isects_required"]

        overflow, required = traced(camera["viewmats"], camera["Ks"])
        assert bool(overflow) and int(required) == int(reference.metadata["max_isects_required"])
        far = dict(camera, viewmats=camera["viewmats"].at[0, 2, 3].set(100.0))
        renderer.render(**far)
        assert next(iter(renderer._jit_cache.values()))[1] is None
        with jax.no_tracing(), jax.transfer_guard_device_to_host("disallow"):
            renderer.render(**far).frame.block_until_ready()
        first = renderer.render(**camera)
        np.testing.assert_allclose(first.frame[..., :3], reference.frame, atol=0.002)
        fn, capacity = next(iter(renderer._jit_cache.values()))
        assert capacity >= int(reference.metadata["max_isects_required"])
        traces = fn._cache_size()
        second = renderer.render(**camera)
        np.testing.assert_array_equal(second.frame, first.frame)
        assert fn._cache_size() == traces


def test_transient_overflow_survives_until_next_training_check(monkeypatch):
    monkeypatch.setenv("SPLATAX_BACKEND", "jax")
    trainer = _huge_trainer(40)
    near = jnp.eye(4)[None]
    far = near.at[0, 2, 3].set(100.0)
    args = (_scene(_HUGE, n=1)["Ks"], jnp.zeros((1, H, W, 3)))
    trainer.train_step(21, near, *args, sync_loss=False)
    trainer.train_step(22, far, *args, sync_loss=False)
    assert trainer._max_isects_demand == 0
    with pytest.warns(RuntimeWarning, match="max_isects"):
        trainer.train_step(50, far, *args, sync_loss=False)
    assert trainer._max_isects_demand >= 40 * 16 * 16
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        trainer.train_step(51, near, *args)


@pytest.mark.parametrize("mode", ["3dgs", "2dgs"])
def test_evaluation_retries_truncated_views(monkeypatch, mode):
    monkeypatch.setenv("SPLATAX_BACKEND", "jax")
    trainer = _huge_trainer(40, mode=mode)
    camera = ColmapCamera(np.eye(4, dtype=np.float32), FOCAL, FOCAL, W / 2, H / 2, W, H)
    ref = trainer._render_splats(
        splats=trainer.scene.splats,
        viewmats=jnp.asarray(camera.viewmat)[None],
        Ks=jnp.asarray(camera.K)[None],
        width=W,
        height=H,
        sh_degree=1,
    )
    frame = SimpleNamespace(camera=camera, mask=None, load_image=lambda: ref[0][0, ..., :3])
    scores = trainer.evaluate([frame, frame], lpips_fn=lambda x, y: jnp.mean(jnp.abs(x - y)))
    assert scores["psnr"] > 90


def _train_twice_expecting_one_overflow_warning(trainer: Trainer, **step_kwargs) -> None:
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = _scene(_HUGE, n=1)["Ks"]
    target = jnp.full((1, H, W, 3), 0.5, dtype=jnp.float32)

    # The first step runs on the default arena, overflows, and must say so ...
    with pytest.warns(RuntimeWarning, match="max_isects"):
        m0 = trainer.train_step(0, viewmats, Ks, target, **step_kwargs)
    # ... after which the arena is large enough for the same view.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        m1 = trainer.train_step(1, viewmats, Ks, target, **step_kwargs)
    assert np.isfinite(float(m0["loss"])) and np.isfinite(float(m1["loss"]))


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("strategy", ["default", "mcmc"])
def test_trainer_grows_arena_after_overflow(monkeypatch, backend, strategy):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    _train_twice_expecting_one_overflow_warning(_huge_trainer(40, strategy=strategy))


@pytest.mark.parametrize("backend", _available_backends())
def test_trainer_aux_path_grows_arena_after_overflow(monkeypatch, backend):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    _train_twice_expecting_one_overflow_warning(
        _huge_trainer(40, pose_opt=True), image_ids=jnp.zeros((1,), dtype=jnp.int32)
    )


@pytest.mark.gpu
def test_trainer_adaptive_arena_grows_past_static_default():
    # cap > 8192 selects the adaptive arena, whose growth used to stop at the static default.
    _train_twice_expecting_one_overflow_warning(_huge_trainer(9000))
