# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests of the training steps, the evaluation, and the loading of images."""

from __future__ import annotations

import dataclasses
import gc
import inspect
import math
import os
import re
import threading
from pathlib import Path
from typing import Any

import grain
import jax
import jax.numpy as jnp
import numpy as np
import pytest
from PIL import Image

from _training import (
    held_out_frame,
    record_compiled_steps,
    run_steps,
    small_scene,
    state_arrays,
)
from splatax import Cameras, Gaussians, render
from splatax._src.backend import use_pallas
from splatax._src.numerics import _quat_to_rotmat
from splatax.data import (
    DEFAULT_NUM_WORKERS,
    ColmapCamera,
    ColmapDataset,
    ColmapParser,
    Frame,
    parse_cache_images_arg,
    pinned_host_sharding,
    resolve_cache_images,
    training_images,
)
from splatax.data._loading import _copied_early, cameras_on_device
from splatax.densify import DefaultStats, DefaultStrategy, MCMCStrategy, add_noise
from splatax.metrics import LPIPS
from splatax.nn import apply_ppisp
from splatax.train import (
    AuxState,
    Batch,
    Metrics,
    PairBuffer,
    PendingUpdates,
    TrainConfig,
    TrainState,
    _eval,
    _refine,
    _train_step,
    create_state,
    evaluate,
    load_checkpoint,
    save_checkpoint,
    train_and_evaluate,
    train_step,
)
from splatax.train._state import FIELDS


def test_create_state_rejects_what_it_cannot_train():
    gaussians, _ = small_scene(4)
    for bad in (
        jax.tree.map(lambda x: x[:0], gaussians),
        jax.tree.map(lambda x: x[None], gaussians),
    ):
        with pytest.raises(ValueError, match="needs Gaussians of shape"):
            create_state(bad)
    with pytest.raises(ValueError, match="sh_degree=3 needs Gaussians"):
        create_state(gaussians)
    with pytest.raises(ValueError, match="'label'.* needs 4 rows"):
        create_state(gaussians, TrainConfig(sh_degree=2), extras={"label": jnp.zeros(5)})


def test_training_leaves_the_arrays_of_the_caller_alone():
    """The steps overwrite their own arrays only: not the initial ones, and not those handed out."""
    gaussians, batch = small_scene(12)
    label = jnp.arange(12.0)
    state = create_state(gaussians, TrainConfig(sh_degree=2), extras={"label": label})
    old = state
    state, _ = train_step(state, batch)
    assert old.params.means.is_deleted()
    result = state.gaussians
    copies = jax.tree.map(np.array, (gaussians, label, batch, result))
    run_steps(state, batch, range(1, 4))
    for x, copy in zip(
        jax.tree.leaves((gaussians, label, batch, result)), jax.tree.leaves(copies), strict=True
    ):
        np.testing.assert_array_equal(x, copy)


def test_an_invalid_batch_leaves_the_state_usable():
    gaussians, batch = small_scene(12)
    state, _ = train_step(create_state(gaussians, TrainConfig(sh_degree=2)), batch)
    rgb = batch.target_rgb
    for bad in (rgb[..., :2], rgb[:, 1:], rgb[0], jnp.concatenate([rgb, rgb])):
        with pytest.raises(ValueError, match="target_rgb has the shape"):
            train_step(state, batch._replace(target_rgb=bad))
    state, metrics = train_step(state, batch)
    assert state.step == 2 and metrics.num_gaussians == 12 and jnp.isfinite(metrics.loss)


@pytest.mark.parametrize("bucket", [False, True])
@pytest.mark.parametrize(
    "strategy",
    [
        DefaultStrategy(
            grow_grad2d=-1.0, grow_scale3d=10.0, refine_start_iter=0, refine_every=3, reset_every=3
        ),
        MCMCStrategy(refine_start_iter=0, refine_every=3),
    ],
    ids=["default", "mcmc"],
)
def test_a_learning_rate_of_zero_keeps_the_values(bucket, strategy):
    """Neither the refinement, nor the opacity reset, nor the noise changes them."""
    gaussians, batch = small_scene(22)
    config = TrainConfig(
        strategy=strategy,
        sh_degree=2,
        sh_degree_interval=1,
        means_lr=0.0,
        opacities_lr=0.0,
        sh0_lr=0.0,
        shN_lr=0.0,
        use_bucketing=bucket,
        bucket_min_size=32,
    )
    state, _ = run_steps(create_state(gaussians, config), batch, range(1, 5))
    assert state.num_gaussians == (44 if isinstance(strategy, DefaultStrategy) else 23)
    kept = {"means", "sh0", "shN"}
    if isinstance(strategy, DefaultStrategy):  # The others share the opacity among copies.
        kept.add("logit_opacities")
    for name, x in vars(state.gaussians).items():
        assert np.array_equal(x[:22], getattr(gaussians, name)) == (name in kept), name


@pytest.mark.parametrize("bias_correction", [False, True])
def test_each_learning_rate_changes_only_its_parameters(monkeypatch, bias_correction):
    steps = record_compiled_steps(monkeypatch)
    gaussians, batch = small_scene(sh_degree=1)
    config = TrainConfig(
        sh_degree=1,
        sh_degree_interval=1,
        adam_bias_correction=bias_correction,
        **{f"{name}_lr": 0.0 for name in FIELDS},
    )
    for name, field in FIELDS.items():
        changed = dataclasses.replace(config, **{f"{name}_lr": 1e-2})
        state, _ = run_steps(create_state(gaussians, changed), batch, [2])
        new = vars(state.gaussians)
        assert {f for f, x in new.items() if jnp.any(x != getattr(gaussians, f))} == {field}
    assert [step._jitted._cache_size() for step in steps.values()] == [1]


@pytest.mark.parametrize("options", [{}, {"strategy": MCMCStrategy(), "pose_opt": True}])
@pytest.mark.parametrize("bucket", [False, True])
@pytest.mark.parametrize("committed", [False, True])
def test_training_step_compiles_once_per_shape(monkeypatch, bucket, committed, options):
    """A step reads the record of pairs of the last one, or an empty record after a check."""
    steps = record_compiled_steps(monkeypatch)
    gaussians, batch = small_scene(64)
    if committed:  # as the data loader does on a GPU
        mesh = jax.sharding.Mesh(np.array(jax.devices()[:1]), ("host",))
        sharding = jax.NamedSharding(mesh, jax.sharding.PartitionSpec())
        batch = batch._replace(target_rgb=jax.device_put(batch.target_rgb, sharding))
    config = TrainConfig(sh_degree=2, use_bucketing=bucket, **options)
    run_steps(create_state(gaussians, config), batch, (0, 21, 22, 23))  # only step 0 is checked
    assert [step._jitted._cache_size() for step in steps.values()] == [1]


def test_optional_inputs_share_one_compiled_step(monkeypatch):
    steps = record_compiled_steps(monkeypatch)
    gaussians, batch = small_scene(12)
    batch = batch._replace(
        depth_points=jnp.array([[[24.0, 20.0]]]), depth_values=jnp.array([[3.0]])
    )
    config = TrainConfig(
        strategy=MCMCStrategy(),
        sh_degree=2,
        bucket_min_size=16,
        pose_opt=True,
        post_processing="ppisp",
        depth_loss=True,
        storage="compact",
        tile_bwd_keep_ratio=0.75,
        tile_bwd_start_iter=1,
    )
    state, losses = run_steps(create_state(gaussians, config), batch, range(2))
    assert np.all(np.isfinite(losses))
    assert [step._jitted._cache_size() for step in steps.values()] == [1]
    assert state.exp_avg_sq.shN.dtype == jnp.uint16
    assert jnp.any(state.aux.pose_embeds != 0)
    assert jnp.any(state.aux.post_params["exposure"] != 0)


def test_checked_steps_reuse_the_empty_record_of_pairs():
    """Sending a new one to the GPU for every checked step costs about 0.07 ms."""
    gaussians, batch = small_scene(64)
    state, _ = train_step(create_state(gaussians, TrainConfig(sh_degree=2)), batch)
    record = state.pairs.record
    state, _ = run_steps(state, batch, (1, 2, 3))
    assert state.pairs.record is record
    state, _ = run_steps(state, batch, [21])  # not checked
    assert state.pairs.record[0] > 0


@pytest.mark.parametrize("depth", ["expected", "accumulated"])
def test_geometry_losses_start_on_schedule(depth):
    points = jnp.array([[0.0, 0.0, 2.0], [0.1, 0.0, 3.0]])
    gaussians = Gaussians.from_points(points, jnp.ones_like(points), sh_degree=1, opacity=0.7)
    K = jnp.array([[[16.0, 0, 8], [0, 16.0, 8], [0, 0, 1]]])
    batch = Batch(Cameras(jnp.eye(4)[None], K, 16, 16), jnp.ones((1, 16, 16, 3)))

    def loss(step: int, **options: Any) -> float:
        config = TrainConfig(method="2dgs", sh_degree=1, normal_loss_depth=depth, **options)
        return run_steps(create_state(gaussians, config), batch, [step])[1][0]

    distortion = {"dist_loss_weight": 1.0}
    both = {"normal_loss_weight": 0.5, **distortion}
    want = [loss(1), loss(1, **distortion), loss(1, **both)]
    assert want[0] + 1e-3 < want[1] < want[2] - 1e-3
    got = [loss(step, **both, dist_start_iter=1, normal_start_iter=2) for step in (1, 2, 3)]
    np.testing.assert_allclose(got, want, atol=1e-6)


def test_add_noise_matches_the_explicit_covariance():
    """The noise of 3DGS-MCMC is R diag(s^2) R^T times a normal sample."""
    rng = np.random.default_rng(17)
    n = 64
    gaussians = Gaussians(
        means=jnp.asarray(rng.standard_normal((n, 3)), dtype=jnp.float32),
        quats=jnp.asarray(rng.standard_normal((n, 4)), dtype=jnp.float32),
        log_scales=jnp.asarray(rng.uniform(-3.0, -0.5, size=(n, 3)), dtype=jnp.float32),
        logit_opacities=jnp.asarray(rng.uniform(-6.0, -4.0, size=n), dtype=jnp.float32),
    )
    key = jax.random.key(99)
    noisy = add_noise(gaussians, key, 0.25)

    rs = _quat_to_rotmat(gaussians.quats) * gaussians.scales[:, None, :]
    covariances = jnp.einsum("nij,nkj->nik", rs, rs)
    weights = jax.nn.sigmoid(-100.0 * (gaussians.opacities - 0.005)) * 0.25
    eps = jax.random.normal(key, (n, 3), dtype=jnp.float32)
    want = gaussians.means + jnp.einsum("nij,nj->ni", covariances, weights[:, None] * eps)
    np.testing.assert_allclose(noisy.means, want, atol=1e-5, rtol=1e-5)
    assert jnp.max(jnp.abs(want - gaussians.means)) > 0.01


def _assert_same_training(padded: TrainState, plain: TrainState) -> None:
    """The padding changes a training only by rounding."""
    assert padded.key == plain.key
    got, want = state_arrays(padded), state_arrays(plain)
    for name, x in want.items():
        if name.startswith("params."):
            np.testing.assert_allclose(got[name], x, atol=2e-3, rtol=2e-3, err_msg=name)
        elif name.startswith("extras."):
            np.testing.assert_array_equal(got[name], x, err_msg=name)


def _padded_and_plain(
    gaussians: Gaussians, config: TrainConfig, **options: Any
) -> tuple[TrainState, TrainState]:
    plain = dataclasses.replace(config, use_bucketing=False)
    return create_state(gaussians, config, **options), create_state(gaussians, plain, **options)


@pytest.mark.usefixtures("tight_capacities")
@pytest.mark.parametrize("method", ["3dgs", "3dgut"])
def test_mcmc_trains_the_same_with_padding(method):
    gaussians, batch = small_scene(73, seed=505)
    config = TrainConfig(
        method=method,
        strategy=MCMCStrategy(refine_start_iter=1, refine_every=4, refine_stop_iter=10),
        sh_degree=2,
        opacity_reg=0.01,
        scale_reg=0.01,
        bucket_min_size=128,
    )
    padded, plain = _padded_and_plain(gaussians, config)
    for step in range(6):
        padded, got = train_step(padded, batch)
        plain, want = train_step(plain, batch)
        np.testing.assert_allclose(got.loss, want.loss, atol=5e-4, rtol=5e-4)
        n = got.num_gaussians
        assert n == want.num_gaussians == (73 if step < 4 else 76)
        assert padded.params.means.shape == (128, 3)
        # The noise does not move the padding.
        assert jnp.all(padded.params.means[n:] == 1e12)
    _assert_same_training(padded, plain)


@pytest.mark.usefixtures("tight_capacities")
def test_mcmc_relocates_in_exactly_full_arrays():
    """A number of Gaussians that is equal to the capacity needs no larger arrays."""
    n, capacity = 61, 64
    gaussians, batch = small_scene(n, seed=515)
    # Twelve faint Gaussians with the opacity 0.018. The small learning rate keeps them there.
    faint = jnp.arange(n) < 12
    gaussians = gaussians.replace(logit_opacities=jnp.where(faint, -4.0, 0.0))
    strategy = MCMCStrategy(
        cap_max=capacity, refine_start_iter=1, refine_every=4, refine_stop_iter=10
    )
    config = TrainConfig(
        strategy=strategy,
        sh_degree=2,
        opacities_lr=1e-4,
        opacity_reg=0.01,
        scale_reg=0.01,
        bucket_min_size=capacity,
    )
    states = _padded_and_plain(gaussians, config)
    # Step 4 adds three, which fills the arrays. In step 8, the faint ones are below the limit.
    for step in range(10):
        if step == 8:
            assert jnp.sum(states[1].params.opacities < 0.03) >= 12
            above = dataclasses.replace(strategy, min_opacity=0.05)
            states = tuple(
                s.replace(config=dataclasses.replace(s.config, strategy=above)) for s in states
            )
        (padded, got), (plain, want) = (train_step(s, batch) for s in states)
        states = padded, plain
        np.testing.assert_allclose(got.loss, want.loss, atol=5e-4, rtol=5e-4)
        assert got.num_gaussians == want.num_gaussians == (n if step < 4 else capacity)
        assert padded.params.means.shape == (capacity, 3)
    assert not jnp.any(plain.params.opacities < 0.03), "the faint Gaussians were not relocated"
    _assert_same_training(padded, plain)


@pytest.mark.usefixtures("tight_capacities")
def test_default_strategy_grows_out_of_exactly_full_arrays():
    n = 64
    gaussians, batch = small_scene(n, seed=616)
    config = TrainConfig(
        strategy=DefaultStrategy(grow_grad2d=1e-6, refine_start_iter=1, refine_every=4),
        sh_degree=2,
        bucket_min_size=n,
    )
    padded, plain = _padded_and_plain(gaussians, config)
    for step in range(6):
        padded, got = train_step(padded, batch)
        plain, want = train_step(plain, batch)
        np.testing.assert_allclose(got.loss, want.loss, atol=5e-4, rtol=5e-4)
        assert got.num_gaussians == want.num_gaussians
        assert (got.num_gaussians == n) == (step < 4)
        assert padded.params.means.shape == (n if step < 4 else 128, 3)
    _assert_same_training(padded, plain)


def test_default_strategy_trains_the_same_with_padding(monkeypatch):
    """Growing, pruning, an opacity reset and the extras agree over three refinements."""
    n = 61
    gaussians, batch = small_scene(n, seed=717)
    # Eight Gaussians far below prune_opa.
    faint = jnp.arange(n) < 8
    gaussians = gaussians.replace(logit_opacities=jnp.where(faint, -6.0, gaussians.logit_opacities))
    strategy = DefaultStrategy(
        refine_start_iter=1,
        refine_every=3,
        reset_every=6,
        refine_scale2d_stop_iter=100,  # the size in the images takes part
        revised_opacity=True,
        grow_grad2d=1e-3,
        grow_scale3d=0.14,  # duplicates below, splits above
        grow_scale2d=0.16,
        prune_opa=0.04,
        prune_scale3d=0.17,
        prune_scale2d=0.13,
    )
    counts = []  # of copied, split and pruned Gaussians
    plan_refinement = _refine.plan_refinement

    def recorded(old, *args, **kwargs):
        change = plan_refinement(old, *args, **kwargs)
        scales = np.asarray(old.log_scales)
        is_half = np.any(change.values["log_scales"] != scales[change.parents], axis=1)
        counts.append(
            (
                np.sum(change.new_moments & ~is_half),
                np.sum(is_half) // 2,
                len(np.setdiff1d(np.arange(len(scales)), change.parents)),
            )
        )
        return change

    monkeypatch.setattr(_refine, "plan_refinement", recorded)
    config = TrainConfig(strategy=strategy, sh_degree=2, bucket_min_size=64)
    padded, plain = _padded_and_plain(gaussians, config, extras={"tag": jnp.arange(n)})
    # Refinements in the steps 3, 6 (together with the opacity reset) and 9 (which also prunes by
    # size).
    for step in range(11):
        padded, got = train_step(padded, batch)
        plain, want = train_step(plain, batch)
        np.testing.assert_allclose(got.loss, want.loss, atol=5e-4, rtol=5e-4)
        assert got.num_gaussians == want.num_gaussians, f"step {step}"
    copied, split, pruned = np.transpose(counts)
    assert len(counts) == 3 and np.all(copied > 0) and np.all(split[:2] > 0)
    assert pruned[0] == 8 and pruned[2] > 0
    _assert_same_training(padded, plain)
    assert not np.any(np.isin(np.arange(8), plain.extras["tag"]))


def _live_bytes() -> int:
    """Bytes of all arrays on the devices."""
    gc.collect()
    return sum(x.nbytes for x in jax.live_arrays())


@pytest.mark.usefixtures("tight_capacities")
@pytest.mark.parametrize(
    "strategy",
    [
        DefaultStrategy(grow_grad2d=-1.0, refine_start_iter=0, refine_every=2),
        MCMCStrategy(refine_start_iter=0, refine_every=2),
    ],
    ids=["default", "mcmc"],
)
def test_training_and_evaluation_hold_the_model_once(monkeypatch, strategy):
    """Parameters and moments never take up memory twice, also not while the capacity grows."""
    gaussians, batch = small_scene(1000, seed=819)
    base = _live_bytes()
    live = []

    def recorded(function):
        def call(*args, **kwargs):
            live.append(_live_bytes() - base)
            return function(*args, **kwargs)

        return call

    steps = record_compiled_steps(monkeypatch)
    compiled_step = _train_step.compiled_step
    monkeypatch.setattr(_train_step, "compiled_step", lambda spec: recorded(compiled_step(spec)))
    for name in ("_rows_of", "_overwritten"):
        monkeypatch.setattr(_refine, name, recorded(getattr(_refine, name)))

    # No updates of `shN` wait after four steps. The evaluation would have to copy the arrays.
    config = TrainConfig(strategy=strategy, sh_degree=2, shN_update_every=2)
    state, _ = run_steps(create_state(gaussians, config), batch, range(4))
    capacity = 2048
    assert state.params.means.shape[0] == capacity and len(steps) == 2
    camera = ColmapCamera(np.eye(4), 64.0, 64.0, 24.0, 20.0, 48, 40)
    frame = held_out_frame(camera, batch.target_rgb[0])
    metrics = recorded(lambda *_, **__: {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0})
    monkeypatch.setattr(_eval, "compute_image_metrics", metrics)
    evaluate(state, [frame], lpips_fn=object())
    arrays = state.params, state.exp_avg, state.exp_avg_sq
    model = sum(x.nbytes for x in jax.tree.leaves(arrays))
    # Four steps, the three passes of a refinement, and the evaluation
    assert len(live) == 4 + 3 + 1 and max(live[:-1]) < 1.2 * model, (live, model)
    # The evaluation needs the coefficients as float32, and some images.
    more = 4 * state.params.shN.size + 8 * batch.target_rgb.nbytes
    assert live[-1] < model + more, (live, model, more)


def test_train_and_evaluate_prints_some_losses(tmp_path: Path, capsys):
    frames = _make_tiny_frames(tmp_path, count=3)
    rng = np.random.default_rng(707)
    points, rgb = rng.uniform(-0.7, 0.7, (24, 3)) + [0.0, 0.0, 3.5], rng.uniform(size=(24, 3))
    config = TrainConfig(
        max_steps=6, sh_degree=1, strategy=MCMCStrategy(), bucket_min_size=32, num_workers=0
    )
    state, evaluations = train_and_evaluate(frames, points, rgb, config, log_every=4)
    line = re.compile(r"^step=(\d+) loss=\d\.\d{4} gaussians=24$", re.MULTILINE)
    assert line.findall(capsys.readouterr().out) == ["0", "4", "5"]
    assert state.step == 6 and evaluations == {}
    assert jnp.all(jnp.isfinite(state.gaussians.means))


def _make_tiny_frames(
    tmp_path: Path, count: int = 7, width: int = 24, height: int = 16
) -> list[Frame]:
    frames: list[Frame] = []
    for i in range(count):
        img_path = tmp_path / f"img_{i:02d}.png"
        arr = np.zeros((height, width, 3), dtype=np.uint8)
        arr[..., 0] = (i * 31 + 10) % 256
        arr[..., 1] = (i * 53 + 20) % 256
        arr[..., 2] = (i * 71 + 30) % 256
        Image.fromarray(arr).save(img_path)
        cam = ColmapCamera(
            world_to_camera=np.eye(4, dtype=np.float32),
            fx=32.0,
            fy=32.0,
            cx=width * 0.5,
            cy=height * 0.5,
            width=width,
            height=height,
        )
        frames.append(Frame(image_path=img_path, camera=cam, image_id=i))
    return frames


def test_options_for_the_loading_of_images():
    assert DEFAULT_NUM_WORKERS == TrainConfig().num_workers == 4
    assert TrainConfig().cache_images == "auto"
    assert parse_cache_images_arg("true") is True
    assert parse_cache_images_arg("false") is False
    assert parse_cache_images_arg("auto") == "auto"
    assert resolve_cache_images("auto", 1024, auto_max_bytes=2048) is True
    assert resolve_cache_images("auto", 4096, auto_max_bytes=2048) is False


def test_training_images(tmp_path: Path):
    """The images are the same from memory, worker processes and threads, and when resumed."""
    frames = _make_tiny_frames(tmp_path, count=7)

    def loaded(**options) -> list[tuple[int, np.ndarray]]:
        with training_images(frames, seed=123, **options) as images:
            return [(index, np.asarray(image)) for index, image in images]

    expected = loaded(steps=17, cache_images=True)
    order = [index for index, _ in expected]
    # Every pass over the frames has another order.
    assert len(order) == 17 and sorted(order[:7]) == sorted(order[7:14]) == list(range(7))
    assert order[:7] != order[7:14]
    sampler = grain.samplers.IndexSampler(num_records=7, shuffle=True, seed=123)
    assert order == [sampler[i].record_key for i in range(17)]
    for index, image in expected:
        assert type(index) is int and image.dtype == np.uint8
        np.testing.assert_array_equal(image, frames[index].load_rgb()[None])

    for start, options in (
        (0, {"cache_images": False}),
        (0, {"cache_images": False, "num_workers": 0}),
        (9, {"cache_images": "auto"}),
        (9, {"cache_images": False, "num_workers": 2}),
        (9, {"cache_images": False, "num_workers": 0, "memory_kind": "pinned_host"}),
        (0, {"cache_images": True, "memory_kind": "pinned_host"}),
        (17, {"cache_images": True}),
    ):
        got = loaded(steps=17, start_step=start, **options)
        assert [index for index, _ in got] == order[start:]
        for (_, image), (_, want) in zip(got, expected[start:], strict=True):
            np.testing.assert_array_equal(image, want)
    # A longer training starts with the same images. Other threads compute parts of the order.
    long = [index for index, _ in loaded(steps=600)]
    assert long[:17] == order and long == [sampler[i].record_key for i in range(600)]
    assert [index for index, _ in loaded(steps=600, start_step=300)] == long[300:]
    assert [index for index, _ in loaded(steps=9, shuffle=False)] == [*range(7), 0, 1]
    with pytest.raises(ValueError, match="non-empty"), training_images([], steps=1):
        pass


def test_cameras_of_all_images_come_in_one_transfer():
    """They are those of ``to_cameras``, and the images of a camera share its intrinsics."""
    rng = np.random.default_rng(0)
    distortion = np.array([0.1, -0.02, 0.0, 0.0])
    cameras = [
        ColmapCamera(rng.normal(size=(4, 4)), 50.0 + i % 2, 60.0, 8.0, 7.0, 16, 14)
        for i in range(4)
    ]
    cameras.append(cameras[0].replace(camera_model="fisheye", radial_coeffs=distortion))
    placed = cameras_on_device(iter(cameras))
    for camera, x in zip(cameras, placed, strict=True):
        assert (x.width, x.height, x.model) == (16, 14, camera.camera_model)
        np.testing.assert_array_equal(x.viewmats, camera.viewmat[None].astype(np.float32))
        np.testing.assert_array_equal(x.Ks, camera.K[None])
        alone = camera.to_cameras()
        assert jax.tree.structure(alone) == jax.tree.structure(x)
        jax.tree.map(np.testing.assert_array_equal, alone, x)
    np.testing.assert_array_equal(placed[4].radial_coeffs, distortion[None].astype(np.float32))
    assert placed[0].Ks is placed[2].Ks is placed[4].Ks and placed[1].Ks is placed[3].Ks
    assert placed[0].viewmats is not placed[2].viewmats
    assert cameras_on_device([]) == []


def test_memory_of_training_images(tmp_path: Path):
    frames = _make_tiny_frames(tmp_path, count=3)

    def kinds(cache_images: bool, **options) -> set[str | None]:
        with training_images(
            frames, steps=4, cache_images=cache_images, num_workers=0, **options
        ) as images:
            # Without a GPU, the images are NumPy arrays.
            arrays = [image if isinstance(image, jax.Array) else None for _, image in images]
        return {None if image is None else image.sharding.memory_kind for image in arrays}

    if pinned_host_sharding()[0] is None:
        assert kinds(True) == kinds(False, memory_kind="pinned_host") == {None}
        return
    for cache_images in (False, True):
        assert kinds(cache_images) == {"device"}
        assert kinds(cache_images, memory_kind="pinned_host") == {"pinned_host"}
    assert kinds(False, memory_kind=None) == {"device"}
    # The kernels of CuTe do not read images from the host.
    fastest = "pinned_host" if use_pallas(jnp.float32) else "device"
    assert kinds(True, memory_kind=None) == {fastest}


def test_training_images_decode_each_frame_once(tmp_path: Path, monkeypatch):
    frames = _make_tiny_frames(tmp_path, count=5)
    decoded = []
    load_rgb = Frame.load_rgb

    def counted(self: Frame) -> np.ndarray:
        decoded.append(self.image_id)
        return load_rgb(self)

    monkeypatch.setattr(Frame, "load_rgb", counted)
    with training_images(frames, steps=50) as images:
        for _ in images:
            pass
    assert sorted(decoded) == list(range(5))
    # The threads end with the training, also if it stops early.
    with training_images(frames, steps=50) as images:
        next(images)
    assert not any(t.name.startswith("splatax-images") for t in threading.enumerate())


def test_images_are_copied_to_the_gpu_one_step_early():
    """The loop gets the same images in the same order; on a GPU each one is copied, and taken from
    the loader, one item before the loop asks for it."""
    sharding = pinned_host_sharding()[1]
    ahead = 0 if sharding is None else 1
    rng = np.random.default_rng(0)

    def counted(items, taken):
        for item in items:
            taken.append(item[0])
            yield item

    for count in (0, 1, 2, 5):
        images = rng.integers(0, 256, (count, 1, 4, 6, 3), dtype=np.uint8)
        items = [(7 * i + 3, image) for i, image in enumerate(images)]
        taken: list[int] = []
        out = _copied_early(counted(items, taken), sharding)
        for position, (src_index, src_image) in enumerate(items, start=1):
            index, image = next(out)
            assert index == src_index
            assert len(taken) == min(position + ahead, count)
            assert isinstance(image, jax.Array) == bool(ahead)
            np.testing.assert_array_equal(np.asarray(image), src_image)
        assert next(out, None) is None


@pytest.mark.parametrize(
    "options",
    [
        {},
        {"mask": True},
        {"resolution_schedule": ((10, 2),)},
        {"post_processing": "ppisp"},
        {"tile_bwd_keep_ratio": 0.5},
    ],
    ids=["plain", "mask", "resolution", "ppisp", "tiles"],
)
def test_training_takes_8_bit_images(options):
    gaussians, batch = small_scene(60, sh_degree=1)
    options = dict(options)
    if options.pop("mask", False):
        batch = batch._replace(mask=jnp.asarray(np.arange(48 * 40).reshape(1, 40, 48) % 7 > 0))
    image = jnp.round(255 * batch.target_rgb).astype(jnp.uint8)
    config = TrainConfig(sh_degree=1, shN_update_every=2, **options)
    states = []
    for target in (image, image.astype(jnp.float32) / 255.0):
        state, losses = run_steps(
            create_state(gaussians, config), batch._replace(target_rgb=target), range(3)
        )
        states.append(state_arrays(state) | {"losses": np.asarray(losses)})
    for name, x in states[1].items():
        np.testing.assert_allclose(states[0][name], x, rtol=2e-3, atol=2e-5, err_msg=name)


def test_colmap_dataset_preload_images_and_grain_dataloader(tmp_path: Path):
    """ColmapDataset.preload_images + to_grain_dataloader parity across disk w=4 and cached modes."""
    sparse = tmp_path / "sparse" / "0"
    imgs = tmp_path / "images"
    sparse.mkdir(parents=True)
    imgs.mkdir(parents=True)
    W, H, n_views = 20, 16, 6
    (sparse / "cameras.txt").write_text(
        f"1 PINHOLE {W} {H} 30.0 30.0 {W / 2} {H / 2}\n", encoding="utf-8"
    )
    img_lines = []
    for i in range(n_views):
        arr = np.full((H, W, 3), 25 + 35 * i, dtype=np.uint8)
        name = f"img_{i:02d}.png"
        Image.fromarray(arr).save(imgs / name)
        img_lines.append(f"{i + 1} 1 0 0 0 {0.1 * i:.3f} 0 0 1 {name}\n0 0 -1\n")
    (sparse / "images.txt").write_text("".join(img_lines), encoding="utf-8")
    (sparse / "points3D.txt").write_text("1 0 0 3 128 128 128 0.1\n", encoding="utf-8")

    parser = ColmapParser(tmp_path, factor=1, normalize=False, test_every=8)
    ds_uncached = ColmapDataset(parser, split="all", normalize_image=True)
    ds_cached = ColmapDataset(parser, split="all", normalize_image=True)
    assert ds_cached.estimate_cache_bytes() == n_views * W * H * 3

    # Uncached mp DataLoader (worker_count=4 default) with full metadata dicts
    dl_mp = ds_uncached.to_grain_dataloader(
        shuffle=True, seed=7, steps=11, cache_images=False, include_metadata=True
    )
    assert dl_mp._multiprocessing_options.num_workers == 4
    samples_mp = list(dl_mp)
    assert len(samples_mp) == 11

    # Preload images (pinned_host on GPU) & verify __getitem__ parity + DataLoader parity
    ds_cached.preload_images(num_workers=2, pin_memory=True)
    assert ds_cached.images is not None and len(ds_cached.images) == n_views
    if jax.devices()[0].platform == "gpu":
        assert getattr(ds_cached.images[0].sharding, "memory_kind", None) == "pinned_host"
    for i in range(n_views):
        np.testing.assert_allclose(
            np.asarray(ds_cached[i]["image"]),
            np.asarray(ds_uncached[i]["image"]),
            atol=1e-6,
        )

    dl_cached = ds_cached.to_grain_dataloader(
        shuffle=True, seed=7, steps=11, cache_images=True, include_metadata=False
    )
    assert dl_cached._multiprocessing_options.num_workers == 0
    pairs_cached = list(dl_cached)
    assert [s["image_id"] for s in samples_mp] == [idx for idx, _ in pairs_cached]
    for s_mp, (_, img_c) in zip(samples_mp, pairs_cached, strict=True):
        np.testing.assert_array_equal(np.asarray(s_mp["image"]), np.asarray(img_c))


def test_colmap_parser_prefer_png_downscale(tmp_path: Path):
    """ColmapParser(prefer_png=True) creates/uses lossless images_{f}_png over JPEG images_{f}."""
    sparse = tmp_path / "sparse" / "0"
    imgs = tmp_path / "images"
    imgs2 = tmp_path / "images_2"
    sparse.mkdir(parents=True)
    imgs.mkdir(parents=True)
    imgs2.mkdir(parents=True)
    W, H = 32, 24
    (sparse / "cameras.txt").write_text(
        f"1 PINHOLE {W} {H} 40.0 40.0 {W / 2} {H / 2}\n", encoding="utf-8"
    )
    arr = np.full((H, W, 3), 120, dtype=np.uint8)
    Image.fromarray(arr).save(imgs / "frame_00.jpg", quality=95)
    Image.fromarray(arr[::2, ::2]).save(imgs2 / "frame_00.jpg", quality=75)
    (sparse / "images.txt").write_text("1 1 0 0 0 0 0 0 1 frame_00.jpg\n0 0 -1\n", encoding="utf-8")
    (sparse / "points3D.txt").write_text("1 0 0 3 128 128 128 0.1\n", encoding="utf-8")

    p_png = ColmapParser(tmp_path, factor=2, normalize=False, prefer_png=True)
    assert p_png.image_paths[0].parent.name == "images_2_png"
    assert p_png.image_paths[0].suffix == ".png"
    assert p_png.imsize_dict[1] == (16, 12)

    p_jpg = ColmapParser(tmp_path, factor=2, normalize=False, prefer_png=False)
    assert p_jpg.image_paths[0].parent.name == "images_2"
    assert p_jpg.image_paths[0].suffix == ".jpg"


@pytest.mark.parametrize("bucket", [False, True])
@pytest.mark.parametrize("bias_correction", [False, True])
def test_regularization_changes_gaussians_that_no_camera_sees(bucket, bias_correction):
    gaussians, batch = small_scene(32, sh_degree=1)
    # The second half is behind the camera.
    behind = jnp.arange(32) >= 16
    means = jnp.where(behind[:, None], -gaussians.means, gaussians.means)
    gaussians = gaussians.replace(means=means)
    config = TrainConfig(
        strategy=MCMCStrategy(),
        sh_degree=1,
        opacity_reg=0.05,
        scale_reg=0.05,
        adam_bias_correction=bias_correction,
        use_bucketing=bucket,
        bucket_min_size=64,
    )
    state, _ = run_steps(create_state(gaussians, config), batch, [0])
    new = state.gaussians
    # The first update of Adam is the learning rate, or 0.1 / sqrt(0.001) times that with the bias.
    factor = 1.0 if bias_correction else 0.1 / math.sqrt(0.001)
    for name, rate in (("log_scales", config.scales_lr), ("logit_opacities", config.opacities_lr)):
        change = getattr(gaussians, name)[16:] - getattr(new, name)[16:]
        np.testing.assert_allclose(change, rate * factor, rtol=1e-3, err_msg=name)
    for name in ("quats", "sh0", "shN"):
        old, trained = getattr(gaussians, name), getattr(new, name)
        np.testing.assert_array_equal(trained[16:], old[16:], err_msg=name)
        assert name == "shN" or jnp.any(trained[:16] != old[:16])


@pytest.mark.parametrize("bucket", [False, True])
def test_depth_loss_samples_every_camera_at_its_own_points(bucket):
    """The depth loss of a batch is the mean of the depth losses of its cameras."""
    gaussians, batch = small_scene(40)
    eye = jnp.eye(4)
    viewmats = jnp.stack([eye, eye.at[2, 3].set(2.0)])  # the second camera is farther away
    points = jnp.array([[[20.0, 18.0], [24.0, 20.0]], [[26.0, 22.0], [22.0, 21.0]]])
    depths = jnp.full((2, 2), 3.0)

    def depth_term(views: list[int]) -> float:
        rows = np.array(views)
        images = Batch(
            batch.cameras.replace(viewmats=viewmats[rows], Ks=batch.cameras.Ks[0 * rows]),
            batch.target_rgb[0 * rows],
            depth_points=points[rows],
            depth_values=depths[rows],
        )
        losses = []
        for weight in (1.0, 0.0):
            config = TrainConfig(
                sh_degree=2, depth_loss=True, depth_lambda=weight, use_bucketing=bucket
            )
            losses += run_steps(create_state(gaussians, config), images, [0])[1]
        return losses[0] - losses[1]

    first, second = depth_term([0]), depth_term([1])
    assert abs(first - second) > 0.01
    assert depth_term([0, 1]) == pytest.approx((first + second) / 2, abs=1e-5)

    state = create_state(gaussians, TrainConfig(sh_degree=2, depth_loss=True))
    with pytest.raises(ValueError, match="depth_points"):
        train_step(state, batch._replace(depth_points=points[0], depth_values=depths[0]))


@pytest.mark.parametrize("bucket", [False, True])
def test_depth_loss_leaves_out_samples_without_a_depth(bucket):
    """Samples padded with the depth 0 train like the samples alone, and only padding like none."""
    gaussians, batch = small_scene(40)
    points, depths = jnp.array([[[20.0, 18.0], [24.0, 20.0]]]), jnp.array([[3.0, 2.0]])

    def run(depth_values, weight=1.0):
        config = TrainConfig(
            sh_degree=2, depth_loss=True, depth_lambda=weight, use_bucketing=bucket
        )
        padding = ((0, 0), (0, depth_values.shape[1] - points.shape[1]), (0, 0))
        samples = batch._replace(
            depth_points=jnp.pad(points, padding, constant_values=22.0), depth_values=depth_values
        )
        state, losses = run_steps(create_state(gaussians, config), samples, range(3))
        return losses, state.gaussians.means

    losses, means = run(depths)
    padded_losses, padded_means = run(jnp.pad(depths, ((0, 0), (0, 3))))
    np.testing.assert_allclose(padded_losses, losses, rtol=1e-5)
    np.testing.assert_allclose(padded_means, means, atol=1e-6)
    no_depth, _ = run(depths, weight=0.0)
    assert losses[0] > no_depth[0] + 0.01
    np.testing.assert_allclose(run(jnp.zeros((1, 5)))[0], no_depth, rtol=1e-5)


def test_images_with_different_numbers_of_depth_samples_share_a_step(tmp_path: Path, monkeypatch):
    steps = record_compiled_steps(monkeypatch)
    frames = [
        frame
        if count is None
        else dataclasses.replace(
            frame,
            depth_points=np.full((count, 2), 8.0, dtype=np.float32),
            depth_values=np.full(count, 3.0, dtype=np.float32),
        )
        for frame, count in zip(_make_tiny_frames(tmp_path, 4), (5, 3, 0, None), strict=True)
    ]
    points = np.random.default_rng(0).uniform(-0.7, 0.7, (24, 3)) + [0.0, 0.0, 3.5]
    config = TrainConfig(max_steps=8, sh_degree=1, depth_loss=True, num_workers=0)
    train_and_evaluate(frames, points, np.full((24, 3), 0.5), config)
    assert [step._jitted._cache_size() for step in steps.values()] == [1]


def test_checkpoint_restores_the_shn_threshold(tmp_path: Path):
    """Evaluation and export drop the rows of shN below the threshold, also after a resume."""
    gaussians, batch = small_scene(8)
    gaussians = gaussians.replace(shN=jnp.ones_like(gaussians.shN))
    config = TrainConfig(sh_degree=2)
    gated = create_state(gaussians, config).replace(shn_threshold=0.5)
    path = save_checkpoint(tmp_path / "gated", gated)
    resumed = load_checkpoint(path, create_state(gaussians, config))
    assert resumed.shn_threshold == 0.5 and not jnp.any(resumed.gaussians.shN)
    # A step without the gate trains all rows, so that evaluation must keep them all.
    resumed, _ = train_step(resumed, batch)
    assert resumed.shn_threshold == -1.0 and jnp.all(resumed.gaussians.shN == 1.0)


@pytest.mark.parametrize("umask", [0o022, 0o002])
def test_checkpoint_directory_follows_the_umask(tmp_path: Path, umask: int):
    state = create_state(small_scene(8)[0], TrainConfig(sh_degree=2))
    plain = tmp_path / "plain"
    previous = os.umask(umask)
    try:
        plain.mkdir()  # shows the expected mode, also where a default ACL replaces the umask
        for _ in range(2):  # new, then replacing the first one
            path = save_checkpoint(tmp_path / "ckpt", state)
            assert path.stat().st_mode == plain.stat().st_mode
    finally:
        os.umask(previous)
    plain.rmdir()
    assert list(tmp_path.iterdir()) == [path]


def test_options_that_need_the_pallas_backend_warn(monkeypatch):
    monkeypatch.setattr("splatax.train._state.use_pallas", lambda dtype: False)
    config = TrainConfig(sh_degree=2, storage="rmsprop_row", shn_active_ratio=0.5)
    with pytest.warns(UserWarning, match="shn_active_ratio"):
        create_state(small_scene(8)[0], config)


@pytest.mark.parametrize(
    "cls",
    [
        AuxState,
        Batch,
        DefaultStats,
        DefaultStrategy,
        MCMCStrategy,
        Metrics,
        PairBuffer,
        PendingUpdates,
        TrainConfig,
        TrainState,
    ],
)
def test_every_field_is_documented(cls):
    documented = re.findall(r"^ {4}(\w+): ", inspect.getdoc(cls), re.MULTILINE)
    names = getattr(cls, "_fields", None) or [field.name for field in dataclasses.fields(cls)]
    assert documented == list(names)


def test_post_pruning_keeps_large_opaque_gaussians():
    gaussians, batch = small_scene(20)
    gaussians = gaussians.replace(
        log_scales=jnp.full((20, 3), jnp.log(0.05)).at[:5].set(jnp.log(0.5)),
        # The last Gaussian is the only one below post_prune_opa.
        logit_opacities=jnp.full(20, 3.0).at[-1].set(-6.0),
    )
    strategy = DefaultStrategy(post_prune_every=100, post_prune_stop_iter=20_000)
    config = TrainConfig(strategy=strategy, sh_degree=2, bucket_min_size=32)
    state, _ = run_steps(create_state(gaussians, config), batch, [16_000])
    assert state.num_gaussians == 19
    assert state.gaussians.scales.max() > 0.4


@pytest.mark.parametrize("bucket", [False, True])
def test_seed_sets_the_random_numbers_of_the_strategy(bucket: bool):
    gaussians, batch = small_scene(30)

    def means(seed: int) -> np.ndarray:
        config = TrainConfig(strategy=MCMCStrategy(), sh_degree=2, use_bucketing=bucket, seed=seed)
        state, _ = run_steps(create_state(gaussians, config), batch, [1])
        return np.asarray(state.gaussians.means)

    np.testing.assert_allclose(means(7), means(7), atol=1e-6)
    assert np.abs(means(7) - means(8)).max() > 1e-4


def test_default_seed_keeps_the_random_numbers_of_earlier_versions():
    state = create_state(small_scene(8)[0], TrainConfig(sh_degree=2))
    assert state.key == jax.random.key(0)


def test_evaluation_applies_the_isp_of_the_camera_but_not_of_training_images():
    """A held-out view has a known camera, but no exposure or color correction of its own."""
    gaussians, batch = small_scene(60)
    # Raw colors above 1 show that the image is clipped after the ISP, as in training.
    rgb = np.random.default_rng(1).uniform(0.1, 0.9, (60, 1, 3))
    gaussians = gaussians.replace(
        sh0=jnp.asarray(4.0 * rgb, dtype=jnp.float32), logit_opacities=jnp.full(60, 3.0)
    )
    config = TrainConfig(sh_degree=2, post_processing="ppisp")
    state = create_state(gaussians, config, num_views=3, num_cameras=2)
    isp = dict(state.aux.post_params)
    isp["vignetting"] = isp["vignetting"].at[1, 0].set(-0.4)
    isp["crf_gamma_delta"] = isp["crf_gamma_delta"].at[1].set(0.3)
    of_images = {k: isp[k] + 0.5 for k in ("exposure", "color_bias", "color_matrix_delta")}
    state = state.replace(aux=state.aux._replace(post_params=isp | of_images))
    raw = render(gaussians, batch.cameras).rgb
    assert float(raw.max()) > 1.1
    camera = ColmapCamera(np.eye(4), 64.0, 64.0, 24.0, 20.0, 48, 40)
    images = {
        0: jnp.clip(raw, 0.0, 1.0),
        1: apply_ppisp(isp, raw, jnp.array([0]), jnp.array([1])),
        2: jnp.clip(raw, 0.0, 1.0),  # a camera without training images
    }
    for camera_idx, image in images.items():
        frame = held_out_frame(camera, image[0], camera_idx)
        metrics = evaluate(state, [frame], lpips_fn=LPIPS(backend="gabor"))
        assert metrics["psnr"] > 55.0, camera_idx  # Only the rounding to 8 bits differs.
