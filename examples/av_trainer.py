# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Training on the cameras and LiDARs of a car.

Two kinds of recordings are supported:

- **NCore v4** captures with f-theta, fisheye or pinhole cameras. Cameras with lens distortion are
  rendered with 3DGUT. With ``--lidar-render``, the distances that a spinning LiDAR measured also
  supervise the training: ``Cameras.from_lidar`` renders its sweeps.
- **PandaSet** as an ``.npz`` file with pinhole cameras. The LiDAR points that project into an image
  supervise its depth.

The loss leaves out the sky, where opacity is penalized, and the parts of the images that a mask of
the capture excludes.

Usage:
    uv run python examples/av_trainer.py \\
        --scene /path/to/sequence.json \\
        --cameras camera_front_wide_120fov \\
        --duration 4.0 --downscale 4 --max-steps 10000 \\
        --mcmc --sh-degree 3 --lidar-render
"""

from __future__ import annotations

import argparse
import functools
import json
import time
from pathlib import Path
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
import optax
from jax import Array
from PIL import Image

from splatax import Cameras, Gaussians, RenderConfig, RenderOutput, render
from splatax.cameras import ShutterType
from splatax.data import NCoreDataset, NCoreParser, load_ncore_lidar_gt
from splatax.densify import MCMCStrategy, bucket_capacity, pad, unpad
from splatax.losses import (
    depth_l1_loss,
    gaussian_density_reg,
    gaussian_scale_reg,
    l1_loss,
    lidar_distance_loss,
    reduce_mean,
    ssim_loss,
)
from splatax.metrics import psnr
from splatax.optim import selective_adam

SH_C0 = 0.28209479177387814


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------


class View(NamedTuple):
    """An image ``(1, H, W, 3)`` and what is known about it.

    Attributes:
        cameras: Its camera.
        rgb: Colors.
        sky: Pixels that show the sky, ``(1, H, W)``.
        mask: Pixels that the loss takes into account, ``(1, H, W)``.
        points: Positions of LiDAR points in the image, ``(M, 2)``.
        depths: Their depths, ``(M,)``. Entries of 0 are padding.
    """

    cameras: Cameras
    rgb: Array
    sky: Array
    mask: Array | None = None
    points: Array | None = None
    depths: Array | None = None


class Sweep(NamedTuple):
    """A LiDAR sweep: its rays, the measured distances, and which of them to use."""

    lidar: Cameras
    distances: Array
    mask: Array


class Scene(NamedTuple):
    points: Array
    colors: Array
    train: list[View]
    val: list[View]
    val_names: list[str]
    sweeps: list[Sweep]


def estimate_sky_mask(
    image: Array, height_fraction: float = 0.4, brightness_threshold: float = 0.85
) -> Array:
    """Bright pixels ``(H, W)`` in the upper part of an image."""
    is_upper = jnp.arange(image.shape[0]) < int(image.shape[0] * height_fraction)
    return is_upper[:, None] & (jnp.mean(image, axis=-1) > brightness_threshold)


def load_scene_npz(path: str | Path) -> Scene:
    """Load a PandaSet scene. The LiDAR points of the training frames give the initial Gaussians."""
    data = dict(np.load(path, allow_pickle=False))
    num_frames, num_cameras, height, width, _ = data["images"].shape
    is_test = np.asarray(data["is_test"], dtype=bool)
    lidar_points = np.asarray(data["lidar_points"], dtype=np.float32)
    lidar_frames = np.asarray(data["lidar_frame_indices"])
    names = data.get("camera_names", [f"cam{i}" for i in range(num_cameras)])
    viewmats = np.linalg.inv(data["cam_to_worlds"].astype(np.float64)).astype(np.float32)
    fx, fy, cx, cy = np.asarray(data["cam_intrinsics"], dtype=np.float32).T
    Ks = np.zeros((num_cameras, 3, 3), dtype=np.float32)
    Ks[:, 0, 0], Ks[:, 1, 1], Ks[:, 0, 2], Ks[:, 1, 2], Ks[:, 2, 2] = fx, fy, cx, cy, 1.0

    def projected(frame: int, camera: int) -> tuple[np.ndarray, np.ndarray]:
        """Pixel positions and depths of the LiDAR points that are inside the image."""
        points = lidar_points[lidar_frames == frame, :3]
        viewmat = viewmats[frame, camera]
        points = (points @ viewmat[:3, :3].T + viewmat[:3, 3]) @ Ks[camera].T
        depths = points[:, 2]
        pixels = points[:, :2] / np.where(depths > 1e-6, depths, 1.0)[:, None]
        is_inside = np.all((pixels >= 0.0) & (pixels < (width, height)), axis=-1)
        return pixels[is_inside & (depths > 0.0)], depths[is_inside & (depths > 0.0)]

    indices = [(f, c) for f in range(num_frames) for c in range(num_cameras)]
    pixels = {i: projected(*i) for i in indices if not is_test[i[0]]}
    # All images get the same number of points, so that they share a compiled step.
    size = max((len(depths) for _, depths in pixels.values()), default=0)
    train, val, val_names = [], [], []
    for f, c in indices:
        rgb = jnp.asarray(data["images"][f, c][None], dtype=jnp.float32) / 255.0
        cameras = Cameras(
            jnp.asarray(viewmats[f, c][None]), jnp.asarray(Ks[c][None]), width, height
        )
        view = View(cameras, rgb, estimate_sky_mask(rgb[0])[None])
        if is_test[f]:
            val.append(view)
            val_names.append(f"f{f}_{names[c]}")
            continue
        if size > 0:
            points, depths = pixels[f, c]
            missing = size - len(depths)
            view = view._replace(
                points=jnp.asarray(np.pad(points, ((0, missing), (0, 0)))),
                depths=jnp.asarray(np.pad(depths, (0, missing))),
            )
        train.append(view)

    is_train_point = ~is_test[lidar_frames]
    points = jnp.asarray(lidar_points[is_train_point, :3])
    intensities = jnp.asarray(lidar_points[is_train_point, 3:4])
    return Scene(points, jnp.repeat(intensities, 3, axis=1), train, val, val_names, [])


def load_scene_ncore(
    path: str | Path,
    *,
    cameras: list[str] | None = None,
    lidars: list[str] | None = None,
    duration: float | None = None,
    max_lidar: int = 150_000,
    downscale: int = 1,
    rigid_dynamic_track_class_ids: list[str] | None = None,
    lidar_render: bool = False,
    lidar_render_subsample: int = 112,
    seed: int = 42,
) -> Scene:
    """Load an NCore v4 capture."""
    parser = NCoreParser(
        meta_json_path=path,
        factor=1.0 / downscale if downscale > 1 else 1.0,
        test_every=8,
        camera_ids=cameras or None,
        lidar_ids=lidars or None,
        duration_sec=duration,
        max_lidar_points=max_lidar,
        rigid_dynamic_track_class_ids=rigid_dynamic_track_class_ids,
        seed=seed,
    )
    if rigid_dynamic_track_class_ids is not None:
        num_points = sum(len(track.points_local) for track in parser.rigid_dynamic_tracks)
        print(
            f"  Rigid dynamic: {len(parser.rigid_dynamic_tracks)} tracks ({num_points} local "
            f"points) for class IDs {sorted(rigid_dynamic_track_class_ids)}."
        )
    all_cameras = [
        parser.cameras[cid].replace(shutter=ShutterType.GLOBAL) for cid in parser.camera_ids
    ]

    def view(sample: dict[str, Any]) -> View:
        rgb = jnp.asarray(sample["image"][None], dtype=jnp.float32)
        return View(
            all_cameras[sample["camera_idx"]].replace(
                viewmats=jnp.asarray(sample["viewmat"][None], dtype=jnp.float32)
            ),
            rgb,
            estimate_sky_mask(rgb[0])[None],
            jnp.asarray(sample["mask"][None], dtype=bool) if "mask" in sample else None,
        )

    trainset = NCoreDataset(parser, split="train", normalize_image=True)
    valset = NCoreDataset(parser, split="val", normalize_image=True)
    print(f"  Loading {len(trainset)} training and {len(valset)} test images...")
    val_frames = [parser.frame_list[i] for i in valset.indices]
    return Scene(
        jnp.asarray(parser.points, dtype=jnp.float32),
        jnp.asarray(parser.points_rgb, dtype=jnp.float32) / 255.0,
        train=[view(trainset[i]) for i in range(len(trainset))],
        val=[view(valset[i]) for i in range(len(valset))],
        val_names=[f"f{frame}_{camera}" for camera, frame in val_frames],
        sweeps=_load_sweeps(parser, lidars, duration, lidar_render_subsample)
        if lidar_render
        else [],
    )


def _load_sweeps(
    parser: NCoreParser, lidars: list[str] | None, duration: float | None, subsample: int
) -> list[Sweep]:
    gt = load_ncore_lidar_gt(parser, lidar_id=lidars[0] if lidars else None, duration_sec=duration)
    if gt is None:
        return []
    sweeps = []
    for i, valid in enumerate(gt.valid_mask):
        mask = np.zeros(valid.size, dtype=bool)
        mask[np.flatnonzero(valid)[:: max(subsample, 1)]] = True
        distances = jnp.asarray(gt.gt_distance[i], dtype=jnp.float32)
        sweeps.append(Sweep(gt.cameras(i), distances, jnp.asarray(mask.reshape(valid.shape))))
    print(
        f"  LiDAR {gt.lidar_id}: {gt.lidar.n_rows}x{gt.lidar.n_columns} rays, {len(sweeps)} "
        f"sweeps, one of {subsample} measurements in use"
    )
    return sweeps


# ---------------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------------


class State(NamedTuple):
    """What a step changes. The arrays are padded to a capacity."""

    gaussians: Gaussians
    opt_state: Any


class Metrics(NamedTuple):
    loss: Array
    required_intersections: Array
    overflow: Array


def initial_gaussians(points: Array, colors: Array, sh_degree: int, seed: int) -> Gaussians:
    """Small Gaussians with random rotations."""
    n = len(points)
    quats = jax.random.normal(jax.random.key(seed), (n, 4))
    return Gaussians.create(
        means=points,
        quats=quats / jnp.linalg.norm(quats, axis=-1, keepdims=True),
        scales=jnp.full((n, 3), jnp.exp(-5.0)),
        opacities=jnp.full((n,), 0.1),
        rgb=jnp.clip(colors, 0.0, 1.0),
        sh_degree=sh_degree,
    )


def render_view(gaussians: Gaussians, cameras: Cameras, sh_degree: int, **settings) -> RenderOutput:
    """Render with 3DGS, or with 3DGUT for cameras with lens distortion."""
    method = "3dgs" if cameras.is_plain_pinhole else "3dgut"
    return render(gaussians, cameras, RenderConfig(method=method, sh_degree=sh_degree, **settings))


def sample_depths(depth: Array, points: Array) -> Array:
    """Interpolate a depth map ``(H, W)`` between the pixels at ``points``, ``(M, 2)``."""
    height, width = depth.shape
    coords = [jnp.clip(points[:, 1], 0, height - 1), jnp.clip(points[:, 0], 0, width - 1)]
    return jax.scipy.ndimage.map_coordinates(depth, coords, order=1, mode="nearest")


def make_train_step(max_steps: int, lr: float, max_degree: int, strategy: MCMCStrategy | None):
    """Compiled function for one step, and the optimizer of the Gaussians."""
    means_lr = optax.exponential_decay(lr * 0.032, max(max_steps, 1), 0.01)

    def cosine(rate: float) -> optax.Schedule:
        return optax.cosine_decay_schedule(rate, max(max_steps, 1))

    optimizer = selective_adam(
        Gaussians(
            means=means_lr,
            quats=cosine(lr * 0.2),
            log_scales=cosine(lr),
            logit_opacities=cosine(lr * 10.0),
            # Colors that do not depend on the direction learn as fast as if they were RGB values.
            sh0=cosine(lr * 0.5 if max_degree > 0 else lr * 0.5 / SH_C0),
            shN=cosine(lr * 0.5 / 20.0),
        )
    )

    def loss_fn(gaussians, view, sweep, sweep_weight, n, sh_degree, max_intersections):
        has_depths = view.depths is not None
        out = render_view(
            gaussians,
            view.cameras,
            sh_degree,
            depth="expected" if has_depths else None,
            max_intersections=max_intersections[0],
            info=True,
        )
        required, overflow = [out.required_intersections], [out.overflow]

        is_used = ~view.sky if view.mask is None else ~view.sky & view.mask
        loss = 0.8 * reduce_mean(jnp.mean(l1_loss(out.rgb, view.rgb), axis=-1), mask=is_used)
        loss += 0.2 * ssim_loss(
            jnp.moveaxis(jnp.clip(out.rgb, 0.0, 1.0), -1, 1), jnp.moveaxis(view.rgb, -1, 1)
        )
        loss += 0.001 * jnp.mean(out.alpha[..., 0] * view.sky)
        # Means over the Gaussians without the padding.
        is_active = jnp.arange(gaussians.num_gaussians) < n
        loss += 0.005 * jnp.sum(gaussian_scale_reg(gaussians.scales, is_active)) / (3 * n)
        loss += 0.005 * jnp.sum(gaussian_density_reg(gaussians.opacities, is_active)) / n

        if has_depths:
            is_point = view.depths > 0.0
            depths = jnp.where(is_point, sample_depths(out.depth[0, ..., 0], view.points), 0.0)
            num_points = jnp.maximum(jnp.sum(is_point), 1)
            loss += 0.01 * depth_l1_loss(depths, view.depths) * (is_point.size / num_points)
        if sweep is not None:
            config = RenderConfig(
                method="3dgut",
                color=False,
                depth="expected",
                ray_depth=True,
                far=200.0,
                max_intersections=max_intersections[1],
            )
            rays = render(gaussians, sweep.lidar, config)
            loss += sweep_weight * lidar_distance_loss(
                rays.depth[0], sweep.distances, valid_mask=sweep.mask
            )
            required.append(rays.required_intersections)
            overflow.append(rays.overflow)
        return loss, (out.info.radii, jnp.stack(required), jnp.stack(overflow))

    @functools.partial(
        jax.jit, static_argnames=("sh_degree", "max_intersections"), donate_argnames="state"
    )
    def train_step(
        state: State,
        view: View,
        sweep: Sweep | None,
        sweep_weight: float,
        n: int,
        step: int,
        key: Array,
        *,
        sh_degree: int,
        max_intersections: tuple[int | None, int | None],
    ) -> tuple[State, Metrics]:
        gaussians, opt_state = state
        (loss, (radii, required, overflow)), grads = jax.value_and_grad(loss_fn, has_aux=True)(
            gaussians, view, sweep, sweep_weight, n, sh_degree, max_intersections
        )
        updates, opt_state = optimizer.update(
            grads, opt_state, visibility=jnp.all(radii[0] > 0, axis=-1)
        )
        gaussians = optax.apply_updates(gaussians, updates)
        if strategy is not None:
            gaussians = strategy.add_noise(step, gaussians, key, means_lr(step))
        # Without enough memory for the (tile, Gaussian) pairs, the images are incomplete. Keep the
        # old state then, so that the step can be repeated.
        new_state = jax.tree.map(
            lambda new, old: jnp.where(jnp.any(overflow), old, new),
            State(gaussians, opt_state),
            state,
        )
        return new_state, Metrics(loss, required, overflow)

    return optimizer, train_step


def padded(state: State) -> State:
    """``state`` with invisible Gaussians up to a capacity that many numbers of them share."""
    return State(*pad(*state, bucket_capacity(state.gaussians.num_gaussians)))


def evaluate(
    gaussians: Gaussians, scene: Scene, sh_degree: int, renders_dir: Path | None = None
) -> float:
    """Mean PSNR of the test images. With ``renders_dir``, save them next to their renders."""
    errors = []
    for name, view in zip(scene.val_names, scene.val, strict=True):
        rgb = jnp.clip(render_view(gaussians, view.cameras, sh_degree).rgb, 0.0, 1.0)
        errors.append(float(psnr(rgb, view.rgb)))
        if renders_dir is not None:
            renders_dir.mkdir(parents=True, exist_ok=True)
            pair = np.asarray(jnp.concatenate([view.rgb[0], rgb[0]], axis=1))
            Image.fromarray((255.0 * pair).astype(np.uint8)).save(renders_dir / f"eval_{name}.png")
    result = float(np.mean(errors)) if errors else 0.0
    print(f"  Eval PSNR: {result:.2f} dB ({len(errors)} views)")
    return result


def save_model(path: Path, gaussians: Gaussians, step: int, scene_path: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, step=step, scene_path=scene_path, **vars(gaussians))


def write_json(path: Path, content: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=2), encoding="utf-8")


def train(
    scene_path: str | Path,
    max_steps: int = 15_000,
    lr: float = 0.005,
    log_every: int = 3000,
    eval_every: int = 0,
    result_dir: str | Path = "results/av",
    use_mcmc: bool = False,
    cap_max: int = 300_000,
    sh_degree: int = 0,
    sh_degree_interval: int = 1000,
    save_final: bool = True,
    lidar_render_weight: float = 0.0003,
    seed: int = 42,
    **ncore_options: Any,
) -> tuple[list[float], list[dict[str, Any]]]:
    """Train on an NCore v4 capture or a PandaSet file. ``ncore_options``: load_scene_ncore."""
    result_dir, scene_path = Path(result_dir), str(scene_path)
    is_ncore = scene_path.endswith((".json", ".zarr.itar")) or Path(scene_path).is_dir()
    scene = (
        load_scene_ncore(scene_path, seed=seed, **ncore_options)
        if is_ncore
        else load_scene_npz(scene_path)
    )
    strategy = None
    if use_mcmc:
        strategy = MCMCStrategy(cap_max=cap_max, refine_stop_iter=int(max_steps * 0.8))
    optimizer, train_step = make_train_step(max_steps, lr, sh_degree, strategy)
    gaussians = initial_gaussians(scene.points, scene.colors, sh_degree, seed)
    n = gaussians.num_gaussians
    state = padded(State(gaussians, optimizer.init(gaussians)))
    print(
        f"Backend: {jax.default_backend()} | {len(scene.train)} training, {len(scene.val)} test "
        f"images | {n} Gaussians"
    )

    losses, checkpoints = [], []
    max_intersections: tuple[int | None, int | None] = (None, None)
    key = jax.random.key(seed)
    start = time.perf_counter()
    for step in range(max_steps):
        degree = min(step // max(sh_degree_interval, 1), sh_degree)
        noise_key, refine_key = jax.random.split(jax.random.fold_in(key, step))
        has_overflow = True
        while has_overflow:
            state, metrics = train_step(
                state,
                scene.train[step % len(scene.train)],
                scene.sweeps[step % len(scene.sweeps)] if scene.sweeps else None,
                lidar_render_weight,
                n,
                step,
                noise_key,
                sh_degree=degree,
                max_intersections=max_intersections,
            )
            overflow = np.asarray(metrics.overflow)
            has_overflow = bool(overflow.any())
            if has_overflow:
                # A compiled function has a fixed capacity for the (tile, Gaussian) pairs.
                sizes = list(max_intersections)
                for i in np.flatnonzero(overflow):
                    required = int(metrics.required_intersections[i])
                    sizes[i] = 1 << (required - 1).bit_length()
                max_intersections = (sizes[0], sizes[1])
        losses.append(float(metrics.loss))

        if strategy is not None and strategy.refines_at(step):
            gaussians, opt_state, _ = strategy.refine(step, *unpad(state, n), refine_key)
            n = gaussians.num_gaussians
            state = padded(State(gaussians, opt_state))

        elapsed = time.perf_counter() - start
        if log_every > 0 and step % log_every == 0:
            print(
                f"Step {step}/{max_steps} | loss={losses[-1]:.4f} | N={n} | "
                f"{(step + 1) / elapsed:.1f} it/s"
            )
        is_last = step == max_steps - 1
        if is_last or (eval_every > 0 and step > 0 and step % eval_every == 0):
            path = result_dir / "ckpts" / f"ckpt_{step + 1:05d}.npz"
            save_model(path, unpad(state.gaussians, n), step + 1, scene_path)
            checkpoint = {
                "step": step + 1,
                "loss": losses[-1],
                "elapsed_s": elapsed,
                "num_gaussians": n,
                "mean_psnr": evaluate(
                    state.gaussians, scene, degree, result_dir / "renders" if is_last else None
                ),
                "checkpoint_path": str(path),
            }
            write_json(result_dir / "stats" / f"step{step + 1:05d}.json", checkpoint)
            checkpoints.append(checkpoint)

    elapsed = time.perf_counter() - start
    summary = {
        "max_steps": max_steps,
        "total_time_s": elapsed,
        "initial_loss": losses[0] if losses else None,
        "final_loss": losses[-1] if losses else None,
        "num_gaussians": n,
        "checkpoints": checkpoints,
    }
    write_json(result_dir / "summary.json", summary)
    if save_final:
        save_model(result_dir / "model.npz", unpad(state.gaussians, n), max_steps, scene_path)
    print(f"\nDone: {max_steps} steps in {elapsed:.1f}s, results in {result_dir}/")
    return losses, checkpoints


def evaluate_checkpoint(
    path: str | Path, scene_path: str | None, result_dir: str | Path
) -> dict[str, Any]:
    """Render the test images of a PandaSet scene from a checkpoint."""
    with np.load(path, allow_pickle=False) as data:
        step, saved_path = int(data["step"]), str(data["scene_path"])
        fields = {name: jnp.asarray(data[name]) for name in Gaussians.__dataclass_fields__}
    scene_path = scene_path or saved_path
    if not scene_path.endswith(".npz"):
        raise ValueError("--ckpt evaluation currently supports PandaSet NPZ scenes.")
    gaussians, result_dir = Gaussians(**fields), Path(result_dir)
    start = time.perf_counter()
    scene = load_scene_npz(scene_path)
    result = {
        "step": step,
        "scene_path": scene_path,
        "source_checkpoint": str(path),
        "num_gaussians": gaussians.num_gaussians,
        "mean_psnr": evaluate(gaussians, scene, gaussians.sh_degree, result_dir / "renders"),
        "elapsed_s": time.perf_counter() - start,
    }
    write_json(result_dir / "summary.json", result)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="AV multi-camera trainer with splatax (JAX)")
    p.add_argument("--scene", type=str, default=None, help="NPZ file or NCore v4 JSON manifest")
    p.add_argument("--ckpt", type=str, default=None, help="AV checkpoint (.npz) for eval only")
    p.add_argument("--cameras", type=str, default="", help="comma-separated camera IDs (NCore)")
    p.add_argument("--lidars", type=str, default="", help="comma-separated lidar IDs (NCore)")
    p.add_argument("--duration", type=float, default=None, help="clip duration in seconds (NCore)")
    p.add_argument(
        "--rigid-dynamic-track-class-ids",
        type=str,
        default="",
        help="comma-separated NCore cuboid class IDs to load as rigid dynamic tracks",
    )
    p.add_argument("--max-lidar", type=int, default=150_000)
    p.add_argument("--downscale", type=int, default=1)
    p.add_argument("--max-steps", type=int, default=15_000)
    p.add_argument("--lr", type=float, default=0.005)
    p.add_argument("--log-every", type=int, default=3000)
    p.add_argument("--eval-every", type=int, default=0)
    p.add_argument("--result-dir", type=str, default="results/av")
    p.add_argument("--sh-degree", type=int, default=0)
    p.add_argument("--sh-degree-interval", type=int, default=1000)
    p.add_argument("--no-save-model", action="store_true")
    p.add_argument("--mcmc", action="store_true")
    p.add_argument("--cap-max", type=int, default=300_000)
    p.add_argument("--lidar-render", action="store_true", help="enable native LiDAR distance loss")
    p.add_argument("--lidar-render-subsample", type=int, default=112)
    p.add_argument("--lidar-render-weight", type=float, default=0.0003)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    if args.ckpt is not None:
        evaluate_checkpoint(args.ckpt, args.scene, args.result_dir)
        return
    if args.scene is None:
        p.error("--scene is required for training")

    def names(value: str) -> list[str] | None:
        return [name.strip() for name in value.split(",") if name.strip()] or None

    ncore_options = {}
    if not args.scene.endswith(".npz"):
        ncore_options = {
            "cameras": names(args.cameras),
            "lidars": names(args.lidars),
            "duration": args.duration,
            "max_lidar": args.max_lidar,
            "downscale": args.downscale,
            "rigid_dynamic_track_class_ids": names(args.rigid_dynamic_track_class_ids),
            "lidar_render": args.lidar_render,
            "lidar_render_subsample": args.lidar_render_subsample,
        }
    train(
        scene_path=args.scene,
        max_steps=args.max_steps,
        lr=args.lr,
        log_every=args.log_every,
        eval_every=args.eval_every,
        result_dir=args.result_dir,
        use_mcmc=args.mcmc,
        cap_max=args.cap_max,
        sh_degree=args.sh_degree,
        sh_degree_interval=args.sh_degree_interval,
        save_final=not args.no_save_model,
        lidar_render_weight=args.lidar_render_weight,
        seed=args.seed,
        **ncore_options,
    )


if __name__ == "__main__":
    main()
