# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""``jax.jit`` contract of the rendering functions: memory for intersections and its overflow."""

from __future__ import annotations

import dataclasses
import warnings

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _training import held_out_frame
from splatax import ActivatedGaussians, Cameras, Gaussians, RenderConfig, inference, render
from splatax._src.backend import cute_available, pallas_available
from splatax._src.ops.intersection import intersect_tiles
from splatax.cameras import SpinningDirection, SpinningLidar
from splatax.data import ColmapCamera
from splatax.densify import DefaultStrategy, MCMCStrategy
from splatax.metrics import LPIPS
from splatax.train import (
    Batch,
    PairBuffer,
    TrainConfig,
    TrainState,
    create_state,
    evaluate,
    train_step,
)
from splatax.train._pairs import PairLimits, check_pairs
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


def _scene(scales: tuple[float, float, float], n: int = 40, seed: int = 0):
    """Gaussians, a camera, and one color for each Gaussian."""
    rng = np.random.default_rng(seed)
    means = rng.uniform(-1.0, 1.0, (n, 3)).astype(np.float32)
    means[:, 2] += 4.0
    gaussians = ActivatedGaussians(
        means=jnp.asarray(means),
        quats=jnp.asarray(rng.standard_normal((n, 4)).astype(np.float32)),
        scales=jnp.asarray(np.tile(np.asarray(scales, np.float32), (n, 1))),
        opacities=jnp.full((n,), 0.05, dtype=jnp.float32),
    )
    K = jnp.array([[FOCAL, 0.0, W / 2], [0.0, FOCAL, H / 2], [0.0, 0.0, 1.0]], jnp.float32)
    camera = Cameras(jnp.eye(4, dtype=jnp.float32)[None], K[None], W, H)
    return gaussians, camera, jnp.asarray(rng.uniform(0.0, 1.0, (n, 3)).astype(np.float32))


# Every Gaussian covers all 256 tiles: 10,240 pairs, above each backend's static default arena.
_HUGE = (3.0, 3.0, 3.0)
# Thin rotated Gaussians: few pairs, and most bounding-box tiles miss the ellipse.
_THIN = (0.4, 0.02, 0.02)
_FAR = jnp.eye(4)[None].at[0, 2, 3].set(100.0)


def _jit(render):
    """Compile ``render`` again for each test, because the back end is chosen while tracing."""
    return jax.jit(lambda *args, **kwargs: render(*args, **kwargs), static_argnums=2)


def _render(scene, method: str = "3dgs", *, jit: bool = False, **settings):
    gaussians, camera, colors = scene
    fn = _jit(render) if jit else render
    config = RenderConfig(method=method, info=True, **settings)
    return fn(gaussians, camera, config, colors=colors)


@pytest.mark.parametrize("method", ["3dgs", "2dgs", "3dgut"])
@pytest.mark.parametrize("dtype", [jnp.float32, jnp.float64])
def test_dtype_of_the_inputs_is_kept(monkeypatch, method, dtype):
    monkeypatch.setenv("SPLATAX_BACKEND", "jax")
    with jax.enable_x64():
        scene = jax.tree.map(lambda x: x.astype(dtype), _scene(_HUGE, n=2))
        gaussians, camera, colors = scene
        K = jnp.array([[[8, 0, 8], [0, 8, 8], [0, 0, 1]]], dtype)
        camera = camera.replace(Ks=K, width=16, height=16)

        def loss(means, config):
            moved = gaussians.replace(means=means)
            return render(moved, camera, config, colors=colors).rgb.sum()

        config = RenderConfig(method=method)
        value, grad = jax.jit(jax.value_and_grad(loss), static_argnums=1)(gaussians.means, config)
        assert value.dtype == grad.dtype == dtype
        assert value > 0 and jnp.isfinite(grad).all()


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("method", ["3dgs", "2dgs", "3dgut"])
@pytest.mark.parametrize("n", [0, 2])
def test_nothing_visible_renders_the_background(monkeypatch, backend, method, n):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    gaussians, camera, colors = _scene(_THIN, n=n)
    gaussians = gaussians.replace(means=gaussians.means.at[:, 2].set(-2))
    camera = camera.replace(width=16, height=16)
    background = jnp.array([[0.25, 0.125, 0.5]])

    def loss(background):
        config = RenderConfig(method=method)
        out = render(gaussians, camera, config, colors=colors, background=background)
        return out.rgb.sum(), out.alpha

    (value, alpha), grad = jax.value_and_grad(loss, has_aux=True)(background)
    assert value == 256 * background.sum()
    assert not jnp.any(alpha)
    np.testing.assert_array_equal(grad, jnp.full_like(background, 256))


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("method", ["3dgs", "2dgs"])
def test_jit_overflow_is_reported_and_recoverable(monkeypatch, backend, method):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    scene = _scene(_HUGE)
    complete = _render(scene, method)
    assert not complete.overflow

    # The default under jit is too small for this scene, which the result must say.
    truncated = _render(scene, method, jit=True)
    assert truncated.overflow
    required = int(truncated.required_intersections)
    assert required > int(truncated.info.tiles.num_pairs)
    assert jnp.max(jnp.abs(truncated.alpha - complete.alpha)) > 1e-2

    # With what it reports, the image is that of the call that finds the number itself.
    again = _render(scene, method, jit=True, max_intersections=required)
    assert not again.overflow and int(again.required_intersections) == required
    np.testing.assert_allclose(again.rgb, complete.rgb, atol=1e-5)
    np.testing.assert_allclose(again.alpha, complete.alpha, atol=1e-5)


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("method", ["3dgs", "2dgs"])
def test_jit_no_false_overflow(monkeypatch, backend, method):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    scene = _scene(_THIN)
    eager, traced = _render(scene, method), _render(scene, method, jit=True)
    assert not traced.overflow
    assert int(traced.required_intersections) >= int(traced.info.tiles.num_pairs) > 0
    np.testing.assert_allclose(traced.rgb, eager.rgb, atol=1e-5)
    np.testing.assert_allclose(traced.alpha, eager.alpha, atol=1e-5)


@pytest.mark.parametrize("backend", _available_backends())
def test_too_small_max_intersections_is_reported(monkeypatch, backend):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    scene = _scene(_THIN)
    required = int(_render(scene).required_intersections)
    small = _render(scene, max_intersections=required - 1)
    assert small.overflow and int(small.required_intersections) == required
    assert not _render(scene, max_intersections=required).overflow


@pytest.mark.parametrize("backend", _available_backends())
def test_render_reuses_what_it_compiled(monkeypatch, backend):
    """A view that needs more memory compiles again. Other views run without the host."""
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    gaussians, camera, colors = _scene(_HUGE, n=41)
    far = camera.replace(viewmats=_FAR)
    first = _render((gaussians, far, colors))
    with jax.no_tracing():
        np.testing.assert_array_equal(_render((gaussians, far, colors)).rgb, first.rgb)
    near = _render((gaussians, camera, colors))
    assert not near.overflow and near.required_intersections > first.required_intersections
    with jax.no_tracing():
        np.testing.assert_array_equal(_render((gaussians, camera, colors)).rgb, near.rgb)
        np.testing.assert_allclose(_render((gaussians, far, colors)).rgb, first.rgb, atol=1e-6)


@pytest.mark.parametrize("backend", _available_backends())
def test_render_has_room_for_similar_views(monkeypatch, backend):
    """A view with up to 1.5 times as many pairs as the first one does not compile again."""
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    gaussians, camera, colors = _scene(_HUGE, n=42)
    far, near = (camera.replace(viewmats=_FAR.at[0, 2, 3].set(z)) for z in (12.0, 10.0))
    first = _render((gaussians, far, colors))
    with jax.no_tracing():
        second = _render((gaussians, near, colors))
    assert not second.overflow
    assert 1.2 < second.required_intersections / first.required_intersections <= 1.5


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
    message = "2\\*\\*30 tile-Gaussian intersections"
    n, size = 530_000, (1920, 1080)  # 2**32 + 29,832,704 intersections
    with pytest.raises(ValueError, match=message):
        _full_screen_isects(n, *size, ellipse=False, max_isects=None)  # exact size
    gaussians, camera, colors = _scene(_HUGE, n=n)
    K = camera.Ks.at[0, :2].set(jnp.array([[4e3, 0.0, 960.0], [0.0, 4e3, 540.0]]))
    camera = camera.replace(Ks=K, width=size[0], height=size[1])
    with pytest.raises(ValueError, match=message):
        render(gaussians, camera, colors=colors)
    pairs = PairBuffer(jnp.array([2**30 + 1, 1], dtype=jnp.int32))
    with pytest.raises(ValueError, match=message):
        check_pairs(pairs, PairLimits(None, 40_000, n * 120 * 68))


@pytest.mark.parametrize("backend", _available_backends())
def test_lidar_overflow_is_reported(monkeypatch, backend):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    lidar = SpinningLidar.create(
        row_elevations_rad=jnp.linspace(0.3, -0.3, 8, dtype=jnp.float32),
        column_azimuths_rad=jnp.linspace(0.4, -0.4, 16, dtype=jnp.float32),
        row_azimuth_offsets_rad=jnp.zeros((8,), dtype=jnp.float32),
        spinning_direction=SpinningDirection.CLOCKWISE,
    )
    means = [[5.0, 0.0, 0.0], [6.0, 0.5, 0.2], [4.5, -0.4, -0.1], [7.0, 0.1, 0.3]]
    gaussians = ActivatedGaussians(
        means=jnp.array(means),
        quats=jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0]), (4, 4)),
        scales=jnp.full((4, 3), 0.35),
        opacities=jnp.full((4,), 0.8),
    )
    scene = gaussians, Cameras.from_lidar(jnp.eye(4)[None], lidar), jnp.full((4, 3), 0.7)
    complete = _render(scene, "3dgut", depth="expected", ray_depth=True)
    required = int(complete.required_intersections)
    assert required == int(jnp.sum(complete.info.tiles.counts)) > 1
    assert not complete.overflow
    small = _render(scene, "3dgut", max_intersections=required - 1)
    assert small.overflow and int(small.required_intersections) == required
    assert not _render(scene, "3dgut", max_intersections=required).overflow


@pytest.mark.parametrize("backend", _available_backends())
def test_viewer_grows_arena_instead_of_dropping_gaussians(monkeypatch, backend):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    scene = _scene(_HUGE)
    alpha = np.asarray(_render(scene).alpha[0])
    ref_u8 = np.clip(np.round(alpha * 255.0), 0.0, 255.0)

    g = scene[0]
    renderer = SplatViewRenderer(
        Gaussians.create(g.means, g.quats, g.scales, g.opacities, scene[2], sh_degree=0)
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


def _huge_state(n: int, **settings) -> TrainState:
    activated, _, colors = _scene(_HUGE, n=n)
    gaussians = Gaussians.from_points(activated.means, colors, sh_degree=1)
    gaussians = gaussians.replace(log_scales=jnp.log(activated.scales))
    config = TrainConfig(max_steps=4, sh_degree=1, use_bucketing=False, **settings)
    return create_state(gaussians, config)


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("tile_size", [8, 16])
def test_inference_finds_and_reuses_capacity(monkeypatch, backend, tile_size):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    gaussians, camera, colors = _scene(_HUGE)
    far = camera.replace(viewmats=_FAR)
    packed = inference.pack(gaussians, colors=colors)
    config = RenderConfig(tile_size=tile_size)
    reference = render(gaussians, camera, config, colors=colors)

    traced = _jit(inference.render)(packed, camera, config)
    assert traced.overflow
    required = int(traced.required_intersections)
    first_far = inference.render(packed, far, config)
    with jax.no_tracing():
        np.testing.assert_array_equal(inference.render(packed, far, config).rgbt, first_far.rgbt)
    near = inference.render(packed, camera, config)
    assert not near.overflow and int(near.required_intersections) == required
    np.testing.assert_allclose(near.rgbt[..., :3], reference.rgb, atol=0.002)
    with jax.no_tracing():
        np.testing.assert_array_equal(inference.render(packed, camera, config).rgbt, near.rgbt)
    # With a fixed capacity, nothing waits for the image.
    fixed = dataclasses.replace(config, max_intersections=required)
    inference.render(packed, camera, fixed)
    with jax.no_tracing(), jax.transfer_guard_device_to_host("disallow"):
        out = jax.block_until_ready(inference.render(packed, camera, fixed))
    np.testing.assert_array_equal(out.rgbt, near.rgbt)


def test_transient_overflow_survives_until_next_training_check(monkeypatch):
    monkeypatch.setenv("SPLATAX_BACKEND", "jax")
    state = _huge_state(40)
    near = Batch(_scene(_HUGE, n=1)[1], jnp.zeros((1, H, W, 3)))
    far = near._replace(cameras=near.cameras.replace(viewmats=_FAR))
    # The host reads the number of pairs after step 50, but not after the steps before.
    state, _ = train_step(state.replace(step=21), near)
    state, _ = train_step(state, far)
    assert state.pairs.demand == 0
    with pytest.warns(RuntimeWarning, match="dropped"):
        state, _ = train_step(state.replace(step=50), far)
    assert state.pairs.demand >= 40 * 16 * 16
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        train_step(state.replace(step=100), near)


@pytest.mark.parametrize("method", ["3dgs", "2dgs"])
def test_evaluation_retries_truncated_views(monkeypatch, method):
    monkeypatch.setenv("SPLATAX_BACKEND", "jax")
    state = _huge_state(40, method=method)
    camera = ColmapCamera(np.eye(4, dtype=np.float32), FOCAL, FOCAL, W / 2, H / 2, W, H)
    image = render(state.gaussians, camera.to_cameras(), RenderConfig(method=method)).rgb[0]
    frame = held_out_frame(camera, image)
    scores = evaluate(state, [frame, frame], lpips_fn=LPIPS(backend="gabor"))
    assert scores["psnr"] > 55  # Only the rounding to 8 bits differs.


def _train_twice_expecting_one_overflow_warning(state: TrainState) -> None:
    batch = Batch(_scene(_HUGE, n=1)[1], jnp.full((1, H, W, 3), 0.5, dtype=jnp.float32))
    # The first step runs on the default arena, overflows, and must say so ...
    with pytest.warns(RuntimeWarning, match="dropped"):
        state, first = train_step(state, batch)
    # ... after which the arena is large enough for the same view.
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _, second = train_step(state, batch)
    assert np.isfinite(float(first.loss)) and np.isfinite(float(second.loss))


@pytest.mark.parametrize("backend", _available_backends())
@pytest.mark.parametrize("strategy", [DefaultStrategy(), MCMCStrategy()], ids=["default", "mcmc"])
def test_trainer_grows_arena_after_overflow(monkeypatch, backend, strategy):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    _train_twice_expecting_one_overflow_warning(_huge_state(40, strategy=strategy))


@pytest.mark.parametrize("backend", _available_backends())
def test_trainer_aux_path_grows_arena_after_overflow(monkeypatch, backend):
    monkeypatch.setenv("SPLATAX_BACKEND", backend)
    _train_twice_expecting_one_overflow_warning(_huge_state(40, pose_opt=True))


@pytest.mark.gpu
def test_trainer_adaptive_arena_grows_past_static_default():
    # cap > 8192 selects the adaptive arena, whose growth used to stop at the static default.
    _train_twice_expecting_one_overflow_warning(_huge_state(9000))
