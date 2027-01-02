# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Training steps with several images, and trainings whose steps change their images."""

from __future__ import annotations

import dataclasses
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from _pallas_helpers import _backend_env
from _training import record_compiled_steps, run_steps, seen_from, small_scene, state_arrays
from splatax import Gaussians
from splatax.data import ColmapCamera, Frame, pinned_host_sharding, training_images
from splatax.densify import DefaultStrategy, FastStrategy
from splatax.train import (
    Batch,
    TrainConfig,
    _inputs,
    _loop,
    create_state,
    train_and_evaluate,
    train_step,
)

_BACKENDS = [
    "jax",
    pytest.param("cute", marks=[pytest.mark.gpu, pytest.mark.cute]),
    pytest.param("pallas", marks=[pytest.mark.gpu, pytest.mark.pallas]),
]
#: The settings of a short training
_FAST = {
    "strategy": FastStrategy(refine_start_iter=0, refine_every=2, prune_every=4, cap_max=2048),
    "ssim_lambda": 0.65,
    "ssim_window": 3,
    "l2_lambda": 6.0,
    "scales_lr": 0.04,
    "scales_lr_final": 0.01,
}


def _three_views(n: int = 60) -> tuple[Gaussians, Batch, list[Batch]]:
    """Gaussians, a batch with three images, and the same images in a batch each."""
    gaussians, batch = small_scene(n, sh_degree=1)
    image = jnp.round(255 * batch.target_rgb).astype(jnp.uint8)
    views = seen_from(batch._replace(target_rgb=image), 0.0, 0.1, -0.1)
    views = views._replace(target_rgb=views.target_rgb.at[1].set(255 - image[0]))
    return gaussians, views, [jax.tree.map(lambda x: x[i : i + 1], views) for i in range(3)]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_images_in_several_batches_are_one_step(backend):
    gaussians, views, parts = _three_views()
    config = TrainConfig(sh_degree=1, shN_update_every=3, **_FAST)
    batches = {"one": views, "several": parts}
    if (pinned := pinned_host_sharding()[0]) is not None:
        batches["on the host"] = [
            x._replace(target_rgb=jax.device_put(x.target_rgb, pinned)) for x in parts
        ]
        batches["mixed"] = [*parts[:1], *batches["on the host"][1:]]
    with _backend_env(backend):
        results = {
            name: run_steps(create_state(gaussians, config), images, range(4))
            for name, images in batches.items()
        }
    state, losses = results.pop("one")
    for name, (other, other_losses) in results.items():
        np.testing.assert_allclose(other_losses, losses, rtol=1e-5, err_msg=name)
        assert other.num_gaussians == state.num_gaussians
        for field, x in state_arrays(state).items():
            y = state_arrays(other)[field]
            np.testing.assert_allclose(y, x, rtol=2e-3, atol=2e-5, err_msg=f"{name}: {field}")


def test_batches_of_a_step_need_the_same_size():
    gaussians, _, parts = _three_views()
    _, other = small_scene(size=(40, 40))
    state = create_state(gaussians, TrainConfig(sh_degree=1))
    with pytest.raises(ValueError, match="at least one batch"):
        run_steps(state, [], [0])
    with pytest.raises(ValueError, match="same fields, image size and cameras"):
        run_steps(state, [parts[0], other], [0])
    with pytest.raises(ValueError, match="downsampled by 2, but step 0 needs 1"):
        run_steps(state, parts[0]._replace(factor=2), [0])


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize("options", [{}, {"absgrad": True}, {"antialiased": True}], ids=str)
def test_kernels_that_take_all_cameras_at_once(options, monkeypatch):
    """They compute the same as the general functions."""
    options = dict(options)
    # Models with at least 16,384 rows use them.
    gaussians, batch = small_scene(20_000, sh_degree=3, size=(200, 160), focal=250.0)
    gaussians = gaussians.replace(log_scales=gaussians.log_scales - 1.5)
    views = seen_from(batch, 0.0, 0.2, -0.2, 0.4)
    strategy = DefaultStrategy(absgrad=options.pop("absgrad", False))
    config = TrainConfig(strategy=strategy, storage="float32", shN_update_every=8, **options)
    fuses, results = _inputs._fuses_cameras, []
    with _backend_env("pallas"):
        for is_fused in (False, True):
            monkeypatch.setattr(_inputs, "_fuses_cameras", fuses if is_fused else lambda *_: False)
            steps = record_compiled_steps(monkeypatch)
            state, losses = run_steps(create_state(gaussians, config), views, range(5001, 5004))
            assert {spec.fuses_cameras for spec in steps} == {is_fused}
            results.append((state_arrays(state), losses))
    (expected, losses), (got, new_losses) = results
    np.testing.assert_allclose(new_losses, losses, rtol=1e-5)
    np.testing.assert_array_equal(got["stats.count"], expected["stats.count"])
    np.testing.assert_allclose(got["stats.grad2d"], expected["stats.grad2d"], rtol=1e-3, atol=1e-8)
    for name, field in (("means", "means"), ("log_scales", "log_scales"), ("shN", "shN")):
        change = expected[f"params.{name}"] - np.asarray(getattr(gaussians, field))
        difference = got[f"params.{name}"] - expected[f"params.{name}"]
        assert np.linalg.norm(difference) < 1e-3 * np.linalg.norm(change), name


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"absgrad": True},
        {"antialiased": True},
        {"scale_reg": 0.01},
        {"opacity_reg": 0.01, "antialiased": True},
    ],
    ids=str,
)
def test_cute_kernels_that_take_all_cameras_at_once(options, monkeypatch):
    """Multi-camera CuTe projection + quats/scales Adam matches the general multi-camera path."""
    options = dict(options)
    gaussians, batch = small_scene(20_000, sh_degree=3, size=(200, 160), focal=250.0)
    gaussians = gaussians.replace(log_scales=gaussians.log_scales - 1.5)
    views = seen_from(batch, 0.0, 0.2, -0.2, 0.4)
    strategy = DefaultStrategy(absgrad=options.pop("absgrad", False))
    config = TrainConfig(strategy=strategy, storage="float32", shN_update_every=8, **options)
    fuses, results = _inputs._fuses_cameras_cute, []
    with _backend_env("cute"):
        for is_fused in (False, True):
            monkeypatch.setattr(
                _inputs, "_fuses_cameras_cute", fuses if is_fused else lambda *_: False
            )
            steps = record_compiled_steps(monkeypatch)
            state, losses = run_steps(create_state(gaussians, config), views, range(5001, 5004))
            assert {spec.fuses_cameras for spec in steps} == {is_fused}
            results.append((state_arrays(state), losses))
    (expected, losses), (got, new_losses) = results
    np.testing.assert_allclose(new_losses, losses, rtol=1e-5)
    np.testing.assert_array_equal(got["stats.count"], expected["stats.count"])
    np.testing.assert_allclose(got["stats.grad2d"], expected["stats.grad2d"], rtol=1e-3, atol=1e-8)
    for name, field in (
        ("means", "means"),
        ("quats", "quats"),
        ("log_scales", "log_scales"),
        ("logit_opacities", "logit_opacities"),
        ("sh0", "sh0"),
        ("shN", "shN"),
    ):
        change = expected[f"params.{name}"] - np.asarray(getattr(gaussians, field))
        difference = got[f"params.{name}"] - expected[f"params.{name}"]
        assert np.linalg.norm(difference) < 1e-3 * np.linalg.norm(change), name


@pytest.mark.gpu
@pytest.mark.cute
@pytest.mark.parametrize("calc_comp", [False, True])
def test_cute_multicam_defer_activation_bwd_parity(calc_comp: bool):
    """Multi-camera CuTe projection with defer_activation_bwd matches activated projection."""
    from splatax._src.cute.projection import fully_fused_projection_cute

    gaussians, batch = small_scene(512, sh_degree=0, size=(96, 80), focal=120.0)
    views = seen_from(batch, 0.0, 0.25, -0.25)
    viewmats = views.cameras.viewmats
    Ks = views.cameras.Ks
    means = gaussians.means
    quats = gaussians.quats
    log_scales = gaussians.log_scales
    logit_opa = gaussians.logit_opacities

    def ref_loss(m, q, ls, lo):
        s = jnp.exp(ls)
        op = jax.nn.sigmoid(lo)
        r, m2d, dep, con, comp = fully_fused_projection_cute(
            m,
            None,
            q,
            s,
            viewmats,
            Ks,
            96,
            80,
            calc_compensations=calc_comp,
            opacities=op,
            compute_cam_grad=False,
        )
        eff_op = op[None, :] * comp if calc_comp else jnp.broadcast_to(op[None, :], dep.shape)
        vis = (jnp.all(r > 0, axis=-1)).astype(jnp.float32)
        return (
            jnp.sum(m2d * vis[..., None] * 0.01)
            + jnp.sum(con * vis[..., None] * 0.1)
            + jnp.sum(eff_op * vis)
        )

    def defer_loss(m, q, ls, lo):
        r, m2d, _, con, eff_op = fully_fused_projection_cute(
            m,
            None,
            q,
            ls,
            viewmats,
            Ks,
            96,
            80,
            calc_compensations=calc_comp,
            opacities=lo,
            compute_cam_grad=False,
            defer_activation_bwd=True,
        )
        vis = (jnp.all(r > 0, axis=-1)).astype(jnp.float32)
        return (
            jnp.sum(m2d * vis[..., None] * 0.01)
            + jnp.sum(con * vis[..., None] * 0.1)
            + jnp.sum(eff_op * vis)
        )

    val_ref, grads_ref = jax.value_and_grad(ref_loss, argnums=(0, 1, 2, 3))(
        means, quats, log_scales, logit_opa
    )
    val_def, grads_def = jax.value_and_grad(defer_loss, argnums=(0, 1, 2, 3))(
        means, quats, log_scales, logit_opa
    )
    np.testing.assert_allclose(val_def, val_ref, rtol=1e-5, atol=1e-5)
    # defer_activation_bwd returns dL/d(activated_scale) and dL/d(activated_opacity).
    expected_grads = (
        grads_ref[0],
        grads_ref[1],
        grads_ref[2] / jnp.exp(log_scales),
        grads_ref[3] / (jax.nn.sigmoid(logit_opa) * (1.0 - jax.nn.sigmoid(logit_opa))),
    )
    for got, exp in zip(grads_def, expected_grads, strict=True):
        np.testing.assert_allclose(got, exp, rtol=1e-4, atol=1e-4)


def _frames(tmp_path: Path, count: int, width: int, height: int) -> list[Frame]:
    """Images of random colors from cameras on an arc."""
    rng, frames = np.random.default_rng(5), []
    for i in range(count):
        path, viewmat = tmp_path / f"{i}_{width}.png", np.eye(4, dtype=np.float32)
        Image.fromarray(rng.integers(0, 256, (height, width, 3), dtype=np.uint8)).save(path)
        viewmat[0, 3] = 0.2 * i
        size = (width / 2, height / 2, width, height)
        frames.append(Frame(path, ColmapCamera(viewmat, 60.0, 60.0, *size), image_id=i))
    return frames


@pytest.mark.parametrize("cache_images", [True, False])
def test_training_images_of_a_lower_resolution(tmp_path: Path, cache_images):
    frames = _frames(tmp_path, 3, 37, 34)
    factors = [2, 2, 1, 4, 1]
    options = {"steps": 6, "start_step": 1, "cache_images": cache_images, "num_workers": 0}
    with training_images(frames, factors=factors, **options) as images:
        images = [(i, np.asarray(x)) for i, x in images]
    with training_images(frames, **options) as full:
        for (i, image), (j, x), factor in zip(images, full, factors, strict=True):
            height, width = 34 // factor, 37 // factor
            assert i == j and image.dtype == np.uint8 and image.shape == (1, height, width, 3)
            blocks = np.asarray(x)[0, : height * factor, : width * factor].astype(float)
            blocks = blocks.reshape(height, factor, width, factor, 3).mean(axis=(1, 3))
            assert np.abs(image[0] - blocks).max() <= 0.5 + 1e-6
    with pytest.raises(ValueError, match="factors needs 5 numbers, got 1"):
        with training_images(frames, factors=[2], **options):
            pass


def test_schedules_change_the_images_of_the_steps(tmp_path: Path, monkeypatch):
    frames = _frames(tmp_path, 5, 72, 66)
    frames = [dataclasses.replace(f, mask=np.ones((66, 72), dtype=np.bool_)) for f in frames]
    config = TrainConfig(
        max_steps=9,
        sh_degree=1,
        batch_schedule=((7, 3), (8, 2)),
        resolution_schedule=((4, 4), (6, 2)),
        **_FAST | {"strategy": FastStrategy(refine_stop_iter=5, cap_max=2048)},
    )
    seen, train_step = [], _loop.train_step

    def recorded(state, batch):
        # The schedule ends before a split is possible, so one bucket always suffices.
        assert state.params.means.shape == (1024, 3)
        batches = [batch] if isinstance(batch, Batch) else batch
        seen.append([(x.target_rgb.shape, x.factor) for x in batches])
        for x in batches:
            assert x.mask.shape == x.target_rgb.shape[:3]
            scale = x.factor or 1
            np.testing.assert_allclose(x.cameras.Ks[0, 0], [60 / scale, 0, 36 / scale])
        return train_step(state, batch)

    monkeypatch.setattr(_loop, "train_step", recorded)
    points = np.random.default_rng(0).uniform(-0.5, 0.5, (40, 3)) + [0, 0, 3]
    state, _ = train_and_evaluate(frames, points, np.full((40, 3), 0.5), config)
    small, half, full = ((1, 16, 18, 3), 4), ((1, 33, 36, 3), 2), ((1, 66, 72, 3), None)
    assert seen == [[small] * 3] * 4 + [[half] * 3] * 2 + [[full] * 3, [full] * 2, [full]]
    assert state.step == 9 and state.num_gaussians == len(points)
    assert state.params.means.shape == (1024, 3)

    # A resumed training goes on with the images that would have come next.
    schedule = _loop._schedule(frames, config)
    makers = {f: _loop._batch_maker(frames, config, f) for f in (1, 2, 4)}
    images = [
        [np.asarray(x.target_rgb) for x in ([batch] if isinstance(batch, Batch) else batch)]
        for batch in _loop._batches(frames, config, 0, schedule, makers)
    ]
    resumed = _loop._batches(frames, config, 6, schedule, makers)
    for batch, expected in zip(resumed, images[6:], strict=True):
        batches = [batch] if isinstance(batch, Batch) else batch
        for x, y in zip(batches, expected, strict=True):
            np.testing.assert_array_equal(x.target_rgb, y)

    with pytest.raises(ValueError, match="num_images >= 1"):
        TrainConfig(batch_schedule=((10, 0),))


@pytest.mark.parametrize("cache_images", [True, False])
def test_batch_schedule_supports_mixed_image_sizes(tmp_path: Path, monkeypatch, cache_images):
    """Multi-image steps group same-size frames together and resume deterministically."""
    frames_a = _frames(tmp_path, 4, 72, 66)
    frames_b = _frames(tmp_path, 2, 80, 66)
    mixed = [
        *frames_a,
        *(dataclasses.replace(f, image_id=len(frames_a) + i) for i, f in enumerate(frames_b)),
    ]
    config = TrainConfig(
        max_steps=8,
        sh_degree=1,
        batch_schedule=((6, 3), (8, 2)),
        resolution_schedule=((4, 2),),
        cache_images=cache_images,
        num_workers=0,
        **_FAST | {"strategy": FastStrategy(refine_stop_iter=5, cap_max=2048)},
    )
    seen_shapes: list[list[tuple[int, ...]]] = []
    orig_train_step = _loop.train_step

    def recorded(state, batch):
        batches = [batch] if isinstance(batch, Batch) else batch
        shapes = [x.target_rgb.shape for x in batches]
        assert len(set(shapes)) == 1
        seen_shapes.append(shapes)
        return orig_train_step(state, batch)

    monkeypatch.setattr(_loop, "train_step", recorded)
    points = np.random.default_rng(0).uniform(-0.5, 0.5, (40, 3)) + [0, 0, 3]
    state, _ = train_and_evaluate(mixed, points, np.full((40, 3), 0.5), config)
    assert state.step == 8
    assert [len(s) for s in seen_shapes] == [3] * 6 + [2] * 2
    widths_seen = {s[0][2] for s in seen_shapes}
    assert widths_seen >= {36, 40} or widths_seen >= {72, 80}

    # Resuming from an intermediate step yields the exact same batches.
    schedule = _loop._schedule(mixed, config)
    makers = {f: _loop._batch_maker(mixed, config, f) for f in {x.factor for x in schedule}}
    full = [
        [np.asarray(x.target_rgb) for x in ([b] if isinstance(b, Batch) else b)]
        for b in _loop._batches(mixed, config, 0, schedule, makers)
    ]
    resumed = _loop._batches(mixed, config, 4, schedule, makers)
    for b, expected in zip(resumed, full[4:], strict=True):
        batches = [b] if isinstance(b, Batch) else b
        for x, y in zip(batches, expected, strict=True):
            np.testing.assert_array_equal(x.target_rgb, y)


def test_small_images_keep_their_size(tmp_path: Path):
    config = TrainConfig(max_steps=2, resolution_schedule=((1, 4),))
    schedule = _loop._schedule(_frames(tmp_path, 2, 60, 40), config)
    assert [x.factor for x in schedule] == [1, 1]


@pytest.mark.parametrize("backend", _BACKENDS)
def test_the_smallest_transmittance_changes_the_images_of_a_step(backend):
    gaussians, _, parts = _three_views()
    gaussians = gaussians.replace(logit_opacities=jnp.full(60, 1.0))
    losses = {}
    with _backend_env(backend):
        for limit in (1e-4, 0.5):
            config = TrainConfig(sh_degree=1, min_transmittance=limit)
            for name, batch in (("one", parts[0]), ("several", parts)):
                state = create_state(gaussians, config)
                losses[limit, name] = float(train_step(state, batch)[1].loss)
    assert losses[0.5, "one"] != losses[1e-4, "one"]
    assert losses[0.5, "several"] != losses[1e-4, "several"]
    assert TrainConfig.fast().min_transmittance == 1e-3
    with pytest.raises(ValueError, match="min_transmittance must be in"):
        TrainConfig(min_transmittance=0.0)


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.cute
@pytest.mark.parametrize("limit", [1e-3, 0.5])
def test_min_transmittance_matches_across_all_backends(limit):
    gaussians, _, parts = _three_views()
    gaussians = gaussians.replace(logit_opacities=jnp.full(60, 1.0))
    config = TrainConfig(sh_degree=1, storage="float32", min_transmittance=limit)
    results = {}
    for backend in ("jax", "cute", "pallas"):
        with _backend_env(backend):
            state, losses = run_steps(create_state(gaussians, config), parts[0], range(2))
            results[backend] = (losses, state_arrays(state))
    ref_losses, ref_state = results["jax"]
    for backend in ("cute", "pallas"):
        losses, arrays = results[backend]
        np.testing.assert_allclose(losses, ref_losses, rtol=1e-4, atol=1e-6, err_msg=backend)
        for field, want in ref_state.items():
            np.testing.assert_allclose(
                arrays[field], want, rtol=2e-3, atol=2e-5, err_msg=f"{backend}: {field}"
            )


def test_opacity_entropy_windows_and_validation():
    config = TrainConfig.fast(fewer_gaussians=True)
    assert _inputs._numbers_at(TrainConfig.fast(), 1.0, 201).opacity_entropy is None
    enabled = [s for s in range(1000) if _inputs._numbers_at(config, 1.0, s).opacity_entropy[0]]
    assert enabled == [s for start in (200, 400, 600) for s in range(start + 1, start + 100, 2)]
    assert config.strategy.refines_at(750)
    for weight in (-0.01, np.inf, np.nan):
        with pytest.raises(ValueError, match="opacity_entropy"):
            TrainConfig.fast(opacity_entropy=weight)
    with pytest.raises(ValueError, match="FastStrategy"):
        TrainConfig(opacity_entropy=0.03)
    with pytest.raises(ValueError, match="final_prune_iter"):
        FastStrategy(final_prune_iter=400)
    with pytest.raises(ValueError, match="final_prune_opa"):
        FastStrategy(final_prune_opa=1.1)
    with pytest.raises(ValueError, match="final_prune_metric"):
        FastStrategy(final_prune_metric="bad")


@pytest.mark.parametrize("packed", [True, False])
def test_opacity_entropy_matches_gradient_of_mean_visible_entropy(packed):
    from splatax.train._entropy import penalize_entropy
    from splatax.train._step import StepState, _packed_bits

    logits = jnp.linspace(-3, 3, 35)
    v = jnp.linspace(0.1, 1.0, 35)
    visible = jnp.zeros((3, 35), bool).at[0, [0, 31, 32, 34]].set(True).at[2, 0].set(True)
    n = jnp.int32(34)

    def entropy(x):
        p = jax.nn.sigmoid(x)
        h = -p * jnp.log(p) - (1 - p) * jnp.log1p(-p)
        return (h[jnp.array([0, 31, 32])].mean() + h[0]) / 3

    state = StepState({"opacities": logits}, {}, {"opacities": v}, None, *([jnp.zeros(1)] * 3))
    weights = jnp.array([0.03, 0.5])
    radii = None if packed else jnp.repeat(visible[..., None], 2, axis=2)
    words = _packed_bits(visible) if packed else None
    new = penalize_entropy(state, weights, n, radii, words)
    expected = logits - weights[0] * jax.grad(entropy)(logits) / jnp.sqrt(v)
    np.testing.assert_allclose(new.params["opacities"], expected, rtol=1e-6)
    np.testing.assert_array_equal(new.exp_avg_sqs["opacities"], v)
    off = penalize_entropy(state, jnp.zeros(2), n, radii, words)
    np.testing.assert_array_equal(off.params["opacities"], logits)


def test_opacity_entropy_counts_only_live_bits_at_word_boundaries():
    from splatax.train._entropy import _visibility
    from splatax.train._step import _packed_bits

    # Nonzero bits in padding, including the sign bit of each full word.
    visible = np.ones((3, 96), dtype=bool)
    visible[1, ::3] = False
    visible[2] = False
    packed = _packed_bits(jnp.asarray(visible))
    for n in (0, 1, 31, 32, 33, 63, 64, 65):
        actual, counts = _visibility(packed.reshape(-1), 65, jnp.int32(n))
        expected = visible[:, :65] & (np.arange(65) < n)
        np.testing.assert_array_equal(actual, expected)
        np.testing.assert_array_equal(counts, expected.sum(axis=1, keepdims=True))


@pytest.mark.parametrize("padded", [False, True])
def test_fast_final_prune_after_statistics_end(padded):
    g, batch = small_scene(5, sh_degree=0, size=(16, 16), focal=16)
    g = g.replace(logit_opacities=jnp.array([-6.0, -1.0, 2.0, -4.0, 0.2]))
    config = TrainConfig.fast(
        fewer_gaussians=True,
        sh_degree=0,
        use_bucketing=padded,
        bucket_min_size=8,
        opacities_lr=0.0,
        opacities_lr_final=None,
        storage="float32",
    )
    config = dataclasses.replace(
        config,
        strategy=dataclasses.replace(config.strategy, cap_max=8, final_prune_metric="opacity"),
    )
    state = create_state(g, config, extras={"id": jnp.arange(5)})
    state, _ = run_steps(state, batch, [699, 700, 750, 751])
    assert state.num_gaussians == 3
    np.testing.assert_array_equal(state.extras["id"][:3], [1, 2, 4])
    assert state.stats.count.shape == (1,)


@pytest.mark.parametrize("backend", _BACKENDS)
def test_fewer_gaussians_entropy_changes_only_visible_logits(backend):
    g, batch = small_scene(40, sh_degree=3)
    g = g.replace(means=g.means.at[0, 2].set(-10))
    views = seen_from(batch, 0.0, 0.1)
    config = TrainConfig.fast(fewer_gaussians=True, resolution_schedule=(), storage="float32")
    # With Pallas, exercise the multi-camera projection with packed visibility.
    config = dataclasses.replace(
        config, strategy=dataclasses.replace(config.strategy, cap_max=16384)
    )
    with _backend_env(backend):
        outputs = []
        for weight in (0.0, config.opacity_entropy):
            start = create_state(g, dataclasses.replace(config, opacity_entropy=weight))
            spec = _inputs.step_spec(start.replace(step=201), [views], None)
            assert spec.has_entropy == bool(weight)
            if backend == "pallas":
                from splatax._src.pallas._mgpu import _is_blackwell

                assert spec.fuses_cameras == _is_blackwell()
            result, _ = run_steps(start, views, [201])
            outputs.append(state_arrays(result))
    before, after = outputs
    opacity = "params.logit_opacities"
    for name in before.keys() - {opacity}:
        np.testing.assert_allclose(before[name], after[name], rtol=1e-5, atol=1e-7, err_msg=name)
    assert before[opacity][0] == after[opacity][0]
    assert np.any(after[opacity][1:] < before[opacity][1:])


def test_final_prune_after_resuming_training(tmp_path):
    from splatax.train import load_checkpoint, save_checkpoint

    g, batch = small_scene(6, sh_degree=0, size=(16, 16), focal=16)
    g = g.replace(logit_opacities=jnp.array([-7.0, 0.1, 1.0, -6.0, -0.1, -1.0]))
    config = TrainConfig.fast(
        fewer_gaussians=True, sh_degree=0, storage="float32", bucket_min_size=8
    )
    config = dataclasses.replace(config, strategy=dataclasses.replace(config.strategy, cap_max=8))
    original, _ = run_steps(create_state(g, config), batch, [699, 749])
    # A large GPU training already sorted the rows when collecting statistics ended.
    original = original.replace(sorted_at=700)
    path = save_checkpoint(tmp_path / "at_750", original)
    resumed = load_checkpoint(path, create_state(g, config))
    assert resumed.step == 750 and resumed.sorted_at == original.sorted_at
    for step in (750, 751):
        assert original.step == resumed.step == step
        resumed, _ = train_step(resumed, batch)
        original, _ = train_step(original, batch)
        assert resumed.num_gaussians == original.num_gaussians == 4
        np.testing.assert_array_equal(resumed.gaussians.means, original.gaussians.means)
