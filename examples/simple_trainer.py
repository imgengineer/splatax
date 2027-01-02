# SPDX-FileCopyrightText: Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""A training loop of your own for 3DGS, 2DGS and 3DGUT.

``splatax-train`` and :func:`splatax.train.train_step` are faster and need less code. This script
shows what such a loop consists of, to change the loss, the data or what is trained:

- one compiled step with :func:`splatax.render`, the loss and an Optax optimizer
- :class:`~splatax.densify.DefaultStrategy` or :class:`~splatax.densify.MCMCStrategy`, which
  change the number of Gaussians between the steps
- padded arrays, so that a new number of Gaussians rarely needs a new compilation
- a bilateral grid for each image as an example of further parameters (``--use_bilateral_grid``)
- checkpoints (``--checkpoint_dir`` and ``--resume_from``)

The images come from a COLMAP scene or an NVIDIA NCore v4 capture, whose cameras can have lens
distortion and a rolling shutter. Without ``--data_dir``, the script renders a small scene itself.

Usage:
    uv run python examples/simple_trainer.py --max_steps 100
    uv run python examples/simple_trainer.py --data_dir data/garden --strategy mcmc --normalize --max_steps 30000
    uv run python examples/simple_trainer.py --data_dir data/garden --method 2dgs --max_steps 30000
    uv run python examples/simple_trainer.py --data_type ncore --data_dir seq.json --ncore_camera_ids camera_front
"""

from __future__ import annotations

import argparse
import contextlib
import functools
import itertools
import math
import time
from collections.abc import Callable, Generator
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import serialization
from jax import Array

from splatax import ActivatedGaussians, Cameras, Gaussians, RenderConfig, ops, render
from splatax.cameras import ShutterType
from splatax.data import (
    DEFAULT_NUM_WORKERS,
    ColmapDataset,
    ColmapParser,
    Frame,
    NCoreDataset,
    NCoreParser,
    parse_cache_images_arg,
    training_images,
)
from splatax.densify import (
    DefaultStats,
    DefaultStrategy,
    MCMCStrategy,
    bucket_capacity,
    pad,
    unpad,
)
from splatax.io import save, save_png
from splatax.losses import fused_l1_ssim_loss, total_variation_loss
from splatax.metrics import psnr, ssim
from splatax.nn import BilateralGrid, apply_bilateral_grid
from splatax.optim import selective_adam
from splatax.train._scaling import StepScaler


@dataclass
class Config:
    data_type: Literal["colmap", "ncore"] = "colmap"
    data_dir: Path | None = None
    images: str = "images"
    resolution: int = 4
    normalize: bool = False
    test_every: int = 0
    data_factor: float = 1.0
    ncore_camera_ids: list[str] = field(default_factory=list)
    ncore_lidar_ids: list[str] = field(default_factory=list)
    ncore_seek_offset_sec: float | None = None
    ncore_duration_sec: float | None = None
    ncore_max_lidar_points: int = 500_000
    ncore_normalize_world_space: bool = False
    ncore_rolling_shutter: bool = False
    result_dir: Path = Path("results/simple_trainer")
    checkpoint_dir: Path | None = None
    save_steps: list[int] = field(default_factory=lambda: [7000])
    resume_from: Path | None = None
    max_steps: int = 1000
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    init_opacity: float = 0.1
    init_scale: float = 1.0
    means_lr: float = 1.6e-4
    means_lr_final: float = 1.6e-6
    scales_lr: float = 5e-3
    opacities_lr: float = 5e-2
    quats_lr: float = 1e-3
    sh0_lr: float = 2.5e-3
    shN_lr: float = 2.5e-3 / 20.0
    ssim_lambda: float = 0.2
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    normal_lambda: float = 0.05
    normal_start_iter: int = 7000
    dist_lambda: float = 0.01
    dist_start_iter: int = 3000
    strategy: Literal["default", "mcmc"] = "default"
    cap_max: int = 1_000_000
    absgrad: bool = False
    antialiased: bool = False
    method: Literal["3dgs", "2dgs", "3dgut"] = "3dgs"
    deterministic: bool = False
    use_bilateral_grid: bool = False
    bilateral_grid_tv_weight: float = 10.0
    compress_png: bool = False
    save_ply: bool = False
    log_every: int = 25
    seed: int = 42
    cache_images: bool | Literal["auto"] = "auto"
    num_workers: int = DEFAULT_NUM_WORKERS
    steps_scaler: float = 1.0


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class View(NamedTuple):
    """A training image ``(1, H, W, 3)`` with values from 0 to 1, or a ``uint8`` image.

    The loss leaves out pixels where ``mask`` is false.
    """

    index: int
    cameras: Cameras
    rgb: Array
    mask: Array | None = None


class Dataset(NamedTuple):
    """What a training needs. ``views`` yields the images of all steps from the given one on."""

    views: Callable[[int], Generator[View, None, None]]
    num_views: int
    points: Array
    colors: Array
    scene_scale: float
    val_frames: list[Frame] = []


def synthetic_dataset(cfg: Config, num_views: int = 8, size: int = 96, n: int = 128) -> Dataset:
    """Renders of random Gaussians from a circle around them."""
    key = jax.random.key(cfg.seed)
    k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
    means = jax.random.uniform(k1, (n, 3), minval=-0.8, maxval=0.8)
    gaussians = ActivatedGaussians(
        means,
        jax.random.normal(k2, (n, 4)),
        jax.random.uniform(k3, (n, 3), minval=0.04, maxval=0.10),
        jax.random.uniform(k4, (n,), minval=0.6, maxval=0.98),
    )
    colors = jax.random.uniform(k5, (n, 3), minval=0.1, maxval=0.95)
    K = np.array([[size, 0, size / 2], [0, size, size / 2], [0, 0, 1]], dtype=np.float32)
    views = []
    for i in range(num_views):
        azimuth = 2.0 * math.pi * i / num_views
        eye = np.array([3.2 * math.sin(azimuth), 0.35, 3.2 * math.cos(azimuth)])
        forward = -eye / np.linalg.norm(eye)
        right = np.cross(forward, [0.0, 1.0, 0.0])
        right /= np.linalg.norm(right)
        rotation = np.stack([right, np.cross(forward, right), forward])  # rows: right, down, front
        viewmat = np.eye(4, dtype=np.float32)
        viewmat[:3, :3], viewmat[:3, 3] = rotation, -rotation @ eye
        cameras = Cameras(jnp.asarray(viewmat[None]), jnp.asarray(K[None]), size, size)
        rgb = render(gaussians, cameras, RenderConfig(method=cfg.method), colors=colors).rgb
        views.append(View(i, cameras, rgb))

    def repeated(start: int):
        yield from (views[step % num_views] for step in itertools.count(start))

    points = means + jax.random.normal(k6, means.shape) * 0.15
    return Dataset(repeated, num_views, points, jnp.full((n, 3), 0.5), scene_scale=3.2)


def colmap_dataset(cfg: Config) -> Dataset:
    """The images of a COLMAP scene in random order."""
    parser = ColmapParser(
        cfg.data_dir,
        factor=max(cfg.resolution, 1),
        normalize=cfg.normalize,
        test_every=max(cfg.test_every, 1),
        images_dir=None if cfg.images == "images" else cfg.images,
    )
    has_val = cfg.test_every > 0 and len(parser.image_names) > 1
    trainset = ColmapDataset(parser, split="train" if has_val else "all")
    frames = trainset.to_frames(load_depths=False)
    views = [
        (f.camera.to_cameras(), None if f.mask is None else jnp.asarray(f.mask[None]))
        for f in frames
    ]

    def loaded(start: int):
        if start >= cfg.max_steps:
            return
        with training_images(
            frames,
            steps=cfg.max_steps,
            seed=cfg.seed,
            start_step=start,
            cache_images=cfg.cache_images,
            num_workers=cfg.num_workers,
        ) as images:
            for index, rgb in images:
                cameras, mask = views[index]
                yield View(index, cameras, jnp.asarray(rgb), mask)

    # Cameras at a single position have no extent.
    extent = float(parser.scene_scale)
    return Dataset(
        loaded,
        len(trainset),
        jnp.asarray(parser.points, dtype=jnp.float32),
        jnp.asarray(parser.points_rgb, dtype=jnp.float32) / 255.0,
        scene_scale=1.1 * extent if extent > 1e-6 else 1.0,
        val_frames=ColmapDataset(parser, split="val").to_frames(load_depths=False)
        if has_val
        else [],
    )


def ncore_dataset(cfg: Config) -> Dataset:
    """The images of an NCore v4 capture in their order."""
    if cfg.cache_images is True:
        raise ValueError("cache_images is not supported for data_type='ncore'.")
    parser = NCoreParser(
        meta_json_path=cfg.data_dir,
        factor=1.0 / cfg.data_factor if cfg.data_factor > 1 else 1.0,
        camera_ids=cfg.ncore_camera_ids or None,
        lidar_ids=cfg.ncore_lidar_ids or None,
        seek_offset_sec=cfg.ncore_seek_offset_sec,
        duration_sec=cfg.ncore_duration_sec,
        max_lidar_points=cfg.ncore_max_lidar_points,
        normalize_world_space=cfg.ncore_normalize_world_space,
        seed=cfg.seed,
    )
    trainset = NCoreDataset(parser, split="train", normalize_image=True)
    all_cameras = [parser.cameras[cid] for cid in parser.camera_ids]
    if not cfg.ncore_rolling_shutter:
        all_cameras = [cameras.replace(shutter=ShutterType.GLOBAL) for cameras in all_cameras]

    def loaded(start: int):
        for step in itertools.count(start):
            sample = trainset[step % len(trainset)]
            cameras = all_cameras[sample["camera_idx"]]
            cameras = cameras.replace(viewmats=jnp.asarray(sample["viewmat"][None]))
            if cameras.shutter != ShutterType.GLOBAL:
                cameras = cameras.replace(viewmats_end=jnp.asarray(sample["viewmat_end"][None]))
            mask = jnp.asarray(sample["mask"][None], dtype=bool) if "mask" in sample else None
            yield View(step % len(trainset), cameras, jnp.asarray(sample["image"][None]), mask)

    return Dataset(
        loaded,
        len(trainset),
        jnp.asarray(parser.points, dtype=jnp.float32),
        jnp.asarray(parser.points_rgb, dtype=jnp.float32) / 255.0,
        scene_scale=max(parser.scene_scale * 1.1, 1.0),
    )


def load_dataset(cfg: Config) -> Dataset:
    if cfg.data_dir is None:
        return synthetic_dataset(cfg)
    return ncore_dataset(cfg) if cfg.data_type == "ncore" else colmap_dataset(cfg)


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class State(NamedTuple):
    """What a step changes. The arrays of the first three fields are padded to a capacity."""

    gaussians: Gaussians
    opt_state: Any
    stats: DefaultStats | None = None
    grids: Array | None = None
    grids_opt_state: Any = None


class Metrics(NamedTuple):
    loss: Array
    rgb: Array
    required_intersections: Array
    overflow: Array


def make_strategy(cfg: Config) -> DefaultStrategy | MCMCStrategy:
    if cfg.strategy == "mcmc":
        return MCMCStrategy(cap_max=cfg.cap_max)
    return DefaultStrategy(
        absgrad=cfg.absgrad,
        # Sums of absolute gradients are larger.
        grow_grad2d=0.0006 if cfg.absgrad else 0.0002,
        # As in gsplat and the official 2DGS code.
        prune_opa=0.05 if cfg.method == "2dgs" else 0.005,
    )


def make_optimizer(cfg: Config, scene_scale: float) -> optax.GradientTransformationExtraArgs:
    """Adam for the visible Gaussians, with a learning rate for each kind of parameter."""
    return selective_adam(
        Gaussians(
            means=means_learning_rate(cfg, scene_scale),
            quats=cfg.quats_lr,
            log_scales=cfg.scales_lr,
            logit_opacities=cfg.opacities_lr,
            sh0=cfg.sh0_lr,
            shN=cfg.shN_lr,
        )
    )


def means_learning_rate(cfg: Config, scene_scale: float) -> optax.Schedule:
    decay = cfg.means_lr_final / cfg.means_lr
    return optax.exponential_decay(cfg.means_lr * scene_scale, max(cfg.max_steps, 1), decay)


def render_config(cfg: Config, cameras: Cameras, sh_degree: int, **settings) -> RenderConfig:
    # Lens distortion and rolling shutters need 3DGUT.
    method = cfg.method if cameras.is_plain_pinhole else "3dgut"
    return RenderConfig(
        method=method,
        sh_degree=sh_degree,
        antialiased=cfg.antialiased and method == "3dgs",
        **settings,
    )


def make_train_step(cfg: Config, strategy: DefaultStrategy | MCMCStrategy, scene_scale: float):
    """Compiled function for one step. ``config`` selects what it renders."""
    optimizer = make_optimizer(cfg, scene_scale)
    grids_optimizer = optax.adam(2e-3)

    def loss_fn(gaussians, grids, means2d_perturbation, view, n, config):
        out = render(gaussians, view.cameras, config, means2d_perturbation=means2d_perturbation)
        rgb, target, loss = out.rgb, view.rgb, 0.0
        if grids is not None:
            rgb = apply_bilateral_grid(grids, rgb, jnp.asarray(view.index)[None])
            loss = cfg.bilateral_grid_tv_weight * total_variation_loss(grids)
        if view.mask is not None:
            rgb = jnp.where(view.mask[..., None], rgb, 0)
            target = jnp.where(view.mask[..., None], target, 0)
        loss += fused_l1_ssim_loss(rgb, target, ssim_lambda=cfg.ssim_lambda)
        if config.normals:
            # Only alpha is a constant. The gradient also flows through the normals of the depth.
            normals = ops.depth_to_normals(out.depth, view.cameras)
            normals = normals * jax.lax.stop_gradient(out.alpha)
            loss += cfg.normal_lambda * jnp.mean(1.0 - jnp.sum(out.normals * normals, axis=-1))
        if config.distortion:
            loss += cfg.dist_lambda * jnp.mean(out.distortion)
        # Means over the Gaussians. The padding adds almost nothing to the sums.
        if cfg.opacity_reg > 0.0:
            loss += cfg.opacity_reg * jnp.sum(gaussians.opacities) / n
        if cfg.scale_reg > 0.0:
            loss += cfg.scale_reg * jnp.sum(gaussians.scales) / (3 * n)
        return loss, (rgb, out)

    options = {"xla_gpu_deterministic_ops": True} if cfg.deterministic else None

    @functools.partial(
        jax.jit, static_argnames="config", donate_argnames="state", compiler_options=options
    )
    def train_step(
        state: State, view: View, n: int, step: int, key: Array, *, config: RenderConfig
    ) -> tuple[State, Metrics]:
        gaussians, opt_state, stats, grids, grids_opt_state = state
        perturbation = jnp.zeros((1, gaussians.num_gaussians, 2))
        (loss, (rgb, out)), grads = jax.value_and_grad(loss_fn, argnums=(0, 1, 2), has_aux=True)(
            gaussians, grids, perturbation, view, n, config
        )

        radii = out.info.radii
        updates, opt_state = optimizer.update(
            grads[0], opt_state, visibility=jnp.all(radii[0] > 0, axis=-1)
        )
        gaussians = optax.apply_updates(gaussians, updates)
        if isinstance(strategy, MCMCStrategy):
            means_lr = means_learning_rate(cfg, scene_scale)(step)
            gaussians = strategy.add_noise(step, gaussians, key, means_lr)
        else:
            size = {"width": view.cameras.width, "height": view.cameras.height}
            stats = strategy.accumulate(stats, grads[2], radii, **size)
        if grids is not None:
            updates, grids_opt_state = grids_optimizer.update(grads[1], grids_opt_state)
            grids = optax.apply_updates(grids, updates)

        # Without enough memory for the (tile, Gaussian) pairs, the image is incomplete. Keep the
        # old state then, so that the step can be repeated.
        new_state = jax.tree.map(
            lambda new, old: jnp.where(out.overflow, old, new),
            State(gaussians, opt_state, stats, grids, grids_opt_state),
            state,
        )
        return new_state, Metrics(loss, rgb, out.required_intersections, out.overflow)

    def init(gaussians: Gaussians, num_views: int) -> State:
        """The state of the first step, without padding."""
        state = State(gaussians, optimizer.init(gaussians))
        if isinstance(strategy, DefaultStrategy):
            state = state._replace(stats=strategy.init(gaussians))
        if cfg.use_bilateral_grid:
            grids = BilateralGrid(num_views).grids.get_value()
            state = state._replace(grids=grids, grids_opt_state=grids_optimizer.init(grids))
        return state

    return init, train_step


def padded(state: State) -> State:
    """``state`` with invisible Gaussians up to a capacity that many numbers of them share."""
    gaussians, *others = state[:3]
    capacity = bucket_capacity(gaussians.num_gaussians)
    gaussians, others = pad(gaussians, others, capacity)
    return State(gaussians, *others, *state[3:])


def refine(state: State, n: int, step: int, strategy, key: Array, scene_scale: float) -> State:
    """Densify and prune the ``n`` Gaussians between two steps."""
    gaussians, opt_state, stats = unpad(state[:3], n)
    if isinstance(strategy, MCMCStrategy):
        gaussians, opt_state, _ = strategy.refine(step, gaussians, opt_state, key)
    else:
        gaussians, opt_state, stats, _ = strategy.refine(
            step, gaussians, opt_state, stats, key, scene_scale=scene_scale
        )
    return State(gaussians, opt_state, stats, *state[3:])


def save_checkpoint(path: Path, state: State, n: int, **settings: Any) -> None:
    """Write the state and the settings that a continued training has to share."""
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = serialization.to_state_dict(State(*unpad(state[:3], n), *jax.device_get(state[3:])))
    path.write_bytes(serialization.msgpack_serialize({"state": arrays, **settings}))


def load_checkpoint(path: Path, **settings: Any) -> dict[str, Any]:
    saved = serialization.msgpack_restore(path.read_bytes())
    for name, value in settings.items():
        if saved[name] != value:
            raise ValueError(f"{path} was trained with {name}={saved[name]!r}, not {value!r}")
    return saved


def run_training(cfg: Config) -> dict[str, float]:
    if cfg.deterministic and cfg.use_bilateral_grid:
        # The bilateral grid's backward scatter-adds every pixel's gradient into its cells.
        raise ValueError("--deterministic does not support --use_bilateral_grid")
    scale = StepScaler(cfg.steps_scaler)
    cfg = replace(
        cfg,
        max_steps=scale.total(cfg.max_steps),
        sh_degree_interval=scale.period(cfg.sh_degree_interval),
        save_steps=list(map(scale, cfg.save_steps)),
        steps_scaler=1.0,
    )
    dataset = load_dataset(cfg)
    normalize = cfg.ncore_normalize_world_space if cfg.data_type == "ncore" else cfg.normalize
    shared = {"method": cfg.method, "strategy": cfg.strategy, "normalize": normalize}
    saved = None if cfg.resume_from is None else load_checkpoint(cfg.resume_from, **shared)

    # A continued training keeps its learning rates.
    scene_scale = dataset.scene_scale if saved is None else saved["scene_scale"]
    strategy = scale.strategy(make_strategy(cfg))
    init, train_step = make_train_step(cfg, strategy, scene_scale)
    gaussians = Gaussians.from_points(
        dataset.points,
        dataset.colors,
        sh_degree=cfg.sh_degree,
        opacity=cfg.init_opacity,
        scale=cfg.init_scale,
    )
    state, start = init(gaussians, dataset.num_views), 0
    if saved is not None:
        state, start = serialization.from_state_dict(state, saved["state"]), saved["step"]
        print(f"Resumed from {cfg.resume_from} (step {start}, N={state.gaussians.num_gaussians})")
    n = state.gaussians.num_gaussians
    state = padded(state)

    key = jax.random.key(cfg.seed)
    max_intersections = None
    result = {"loss": 0.0, "psnr": 0.0, "ssim": 0.0}
    t0 = time.perf_counter()
    with contextlib.closing(dataset.views(start)) as views:
        for step, view in zip(range(start, cfg.max_steps), views, strict=False):
            noise_key, refine_key = jax.random.split(jax.random.fold_in(key, step))
            overflow = True
            while overflow:
                has_normals = cfg.method == "2dgs" and step > cfg.normal_start_iter
                config = render_config(
                    cfg,
                    view.cameras,
                    min(step // max(cfg.sh_degree_interval, 1), cfg.sh_degree),
                    depth="expected" if has_normals else None,
                    normals=has_normals,
                    distortion=cfg.method == "2dgs" and step > cfg.dist_start_iter,
                    absgrad=cfg.absgrad,
                    deterministic=cfg.deterministic,
                    max_intersections=max_intersections,
                    info=True,
                )
                state, metrics = train_step(state, view, n, step, noise_key, config=config)
                overflow = bool(metrics.overflow)
                if overflow:
                    # A compiled function has a fixed capacity for the (tile, Gaussian) pairs.
                    required = int(metrics.required_intersections)
                    max_intersections = 1 << (required - 1).bit_length()

            resets = isinstance(strategy, DefaultStrategy) and strategy.resets_at(step)
            if resets or strategy.refines_at(step):
                state = refine(state, n, step, strategy, refine_key, scene_scale)
                n = state.gaussians.num_gaussians
                state = padded(state)

            is_last = step + 1 == cfg.max_steps
            if (step + 1) % max(cfg.log_every, 1) == 0 or step == start or is_last:
                rgb, target = jnp.clip(metrics.rgb, 0.0, 1.0), view.rgb
                if target.dtype == jnp.uint8:
                    target = target / 255.0
                result = {
                    "loss": float(metrics.loss),
                    "psnr": float(psnr(rgb, target)),
                    "ssim": float(ssim(rgb, target)),
                }
                print(
                    f"Step {step + 1:5d}/{cfg.max_steps} | N={n:7d} | Loss={result['loss']:.4f} | "
                    f"PSNR={result['psnr']:.2f} dB | SSIM={result['ssim']:.4f}"
                )
            if cfg.checkpoint_dir is not None and (step + 1 in cfg.save_steps or is_last):
                save_checkpoint(
                    cfg.checkpoint_dir / f"step_{step + 1:06d}.msgpack",
                    state,
                    n,
                    step=step + 1,
                    scene_scale=scene_scale,
                    **shared,
                )
    elapsed = time.perf_counter() - t0

    result["num_gaussians"] = float(n)
    if dataset.val_frames:
        errors = []
        for frame in dataset.val_frames:
            cameras = frame.camera.to_cameras()
            out = render(state.gaussians, cameras, render_config(cfg, cameras, cfg.sh_degree))
            errors.append(float(psnr(jnp.clip(out.rgb, 0.0, 1.0), frame.load_image()[None])))
        result["val_psnr"] = float(np.mean(errors))
        print(f"Val ({len(errors)} views) | PSNR={result['val_psnr']:.2f} dB")
    if cfg.save_ply:
        save(cfg.result_dir / "splats.ply", unpad(state.gaussians, n))
    if cfg.compress_png:
        save_png(cfg.result_dir / "compressed", unpad(state.gaussians, n))
    print(f"Done in {elapsed:.2f}s | Final N={n} | PSNR={result['psnr']:.2f} dB")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="A training loop for 3DGS, 2DGS and 3DGUT.")
    parser.add_argument("--data_type", choices=["colmap", "ncore"], default="colmap")
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--images", type=str, default="images")
    parser.add_argument("--resolution", type=int, default=4)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--test_every", type=int, default=0)
    parser.add_argument("--data_factor", type=float, default=1.0)
    parser.add_argument("--ncore_camera_ids", nargs="*", default=[])
    parser.add_argument("--ncore_lidar_ids", nargs="*", default=[])
    parser.add_argument("--ncore_seek_offset_sec", type=float, default=None)
    parser.add_argument("--ncore_duration_sec", type=float, default=None)
    parser.add_argument("--ncore_max_lidar_points", type=int, default=500_000)
    parser.add_argument("--ncore_normalize_world_space", action="store_true")
    parser.add_argument("--ncore_rolling_shutter", action="store_true")
    parser.add_argument("--result_dir", type=Path, default=Path("results/simple_trainer"))
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    parser.add_argument(
        "--save_steps",
        type=int,
        nargs="*",
        default=[7000],
        help="Steps after which to save a checkpoint to --checkpoint_dir, in addition to the "
        "last step (default: 7000)",
    )
    parser.add_argument(
        "--resume_from", type=Path, default=None, help="Checkpoint file of an earlier training"
    )
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument(
        "--steps-scaler",
        "--steps_scaler",
        type=float,
        default=1.0,
        help="Multiply the training, SH, refinement, save and evaluation schedules by this "
        "factor after applying the strategy defaults (gsplat convention, default: 1).",
    )

    parser.add_argument("--sh_degree", type=int, default=3)
    parser.add_argument(
        "--means_lr_final",
        type=float,
        default=1.6e-6,
        help="Learning rate of the positions at the last step, after an exponential decay from "
        "1.6e-4 (default: 1.6e-6)",
    )
    parser.add_argument("--strategy", choices=["default", "mcmc"], default="default")
    parser.add_argument(
        "--init_opacity", type=float, default=0.1, help="Default: 0.1, with --strategy mcmc 0.5"
    )
    parser.add_argument(
        "--init_scale",
        type=float,
        default=1.0,
        help="Factor on the initial scales (default: 1.0, with --strategy mcmc 0.1)",
    )
    parser.add_argument(
        "--opacity_reg", type=float, default=0.0, help="Default: 0, with --strategy mcmc 0.01"
    )
    parser.add_argument(
        "--scale_reg", type=float, default=0.0, help="Default: 0, with --strategy mcmc 0.01"
    )
    parser.add_argument(
        "--normal_start_iter",
        type=int,
        default=7000,
        help="Step after which --method 2dgs uses the normal consistency loss (default: 7000)",
    )
    parser.add_argument(
        "--dist_start_iter",
        type=int,
        default=3000,
        help="Step after which --method 2dgs uses the depth distortion loss (default: 3000)",
    )
    parser.add_argument(
        "--cap_max",
        type=int,
        default=1_000_000,
        help="Maximum number of Gaussians with --strategy mcmc (default: 1000000)",
    )
    parser.add_argument("--absgrad", action="store_true")
    parser.add_argument("--antialiased", action="store_true")
    parser.add_argument(
        "--method",
        choices=["3dgs", "2dgs", "3dgut"],
        default="3dgs",
        help="Cameras with lens distortion or a rolling shutter always use 3dgut",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Bitwise-reproducible 3DGS gradients (RenderConfig(deterministic=True))",
    )
    parser.add_argument("--use_bilateral_grid", action="store_true")
    parser.add_argument("--compress_png", action="store_true")
    parser.add_argument("--save_ply", action="store_true")
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cache_images",
        nargs="?",
        const="true",
        default="auto",
        help="Keep the decoded images in host memory (true/false; default: auto, up to 4 GiB)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of processes that decode images that do not stay in memory (default: 4)",
    )
    args = parser.parse_args()
    if args.strategy == "mcmc":
        # The settings of 3DGS-MCMC. Options given on the command line take precedence.
        parser.set_defaults(init_opacity=0.5, init_scale=0.1, opacity_reg=0.01, scale_reg=0.01)
        args = parser.parse_args()
    try:
        StepScaler(args.steps_scaler).total(args.max_steps)
    except ValueError as exc:
        parser.error(str(exc))
    args.cache_images = parse_cache_images_arg(args.cache_images)
    run_training(Config(**vars(args)))


if __name__ == "__main__":
    main()
