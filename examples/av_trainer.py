# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Multi-camera autonomous driving trainer with splatax (JAX + Flax NNX).

Port of upstream ``gsplat/examples/av_trainer.py`` supporting:
- **NCore v4** multi-camera captures (FTheta / Fisheye / Pinhole with 3DGUT),
  ego/frame masking, optional rigid dynamic tracks, and native structured
  spinning LiDAR rendering supervision (``camera_model="lidar"`` with
  ``lidar_distance_loss``).
- **PandaSet NPZ** multi-camera captures (pinhole cameras + sparse projected
  LiDAR depth supervision).
- Sky mask estimation, sky alpha penalty, scale/density regularization,
  optional ``MCMCStrategy``, progressive SH degree scheduling, and checkpoint
  evaluation.

Usage:
    uv run python examples/av_trainer.py \\
        --scene /path/to/sequence.json \\
        --cameras camera_front_wide_120fov \\
        --duration 4.0 --downscale 4 --max-steps 10000 \\
        --mcmc --sh-degree 3 --lidar-render
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array
from PIL import Image

import splatax
from splatax import MCMCStrategy, RollingShutterType, SelectiveAdam
from splatax.io_manager import (
    CameraRenderData,
    NCoreDataset,
    NCoreParser,
    load_ncore_lidar_gt,
)
from splatax.scene import GaussianScene
from splatax.stage import Stage

SH_C0 = 0.28209479177387814


# ---------------------------------------------------------------------------
# PandaSet NPZ loading
# ---------------------------------------------------------------------------


def load_scene_npz(path: str | Path) -> SimpleNamespace:
    """Load a PandaSet-style scene from ``.npz`` and prepare JAX arrays."""
    data = dict(np.load(path, allow_pickle=True))

    scene = SimpleNamespace()
    scene.images = jnp.asarray(data["images"], dtype=jnp.float32) / 255.0
    cam_intrinsics = np.asarray(data["cam_intrinsics"], dtype=np.float32)
    cam_to_worlds = np.asarray(data["cam_to_worlds"], dtype=np.float64)
    scene.lidar_points = jnp.asarray(data["lidar_points"], dtype=jnp.float32)
    scene.lidar_frame_indices = jnp.asarray(data["lidar_frame_indices"], dtype=jnp.int32)
    scene.is_test = np.asarray(data["is_test"], dtype=bool)
    scene.n_frames, scene.n_cams, scene.H, scene.W, _ = scene.images.shape
    scene.camera_names = [
        str(x) for x in data.get("camera_names", [f"cam{i}" for i in range(scene.n_cams)])
    ]

    Ks = np.zeros((scene.n_cams, 1, 3, 3), dtype=np.float32)
    Ks[:, 0, 0, 0] = cam_intrinsics[:, 0]
    Ks[:, 0, 1, 1] = cam_intrinsics[:, 1]
    Ks[:, 0, 0, 2] = cam_intrinsics[:, 2]
    Ks[:, 0, 1, 2] = cam_intrinsics[:, 3]
    Ks[:, 0, 2, 2] = 1.0
    scene.Ks = jnp.asarray(Ks, dtype=jnp.float32)

    viewmats = np.linalg.inv(cam_to_worlds).astype(np.float32)
    scene.viewmats = jnp.asarray(viewmats, dtype=jnp.float32)
    return scene


def load_scene(path: str | Path) -> SimpleNamespace:
    """Compatibility wrapper for PandaSet-style NPZ scenes."""
    return load_scene_npz(path)


# ---------------------------------------------------------------------------
# LiDAR rendering setup (NCore v4)
# ---------------------------------------------------------------------------


def setup_lidar_renderer(
    parser: NCoreParser,
    *,
    lidar_id: str | None = None,
    duration_sec: float | None = None,
    subsample: int = 112,
    weight: float = 0.0003,
) -> SimpleNamespace | None:
    """Build structured LiDAR renderer params and GT distance maps from NCore."""
    gt = load_ncore_lidar_gt(parser, lidar_id=lidar_id, duration_sec=duration_sec)
    if gt is None:
        return None

    n_valid = int(gt.valid_mask[0].sum()) if len(gt.valid_mask) else 0
    n_kept = n_valid // max(subsample, 1)
    print(
        f"  LiDAR renderer ({gt.lidar_id}): {gt.n_rows}x{gt.n_columns}, "
        f"{len(gt.viewmats)} frames, {n_kept}/{n_valid} rays/frame (sub={subsample}), "
        f"weight={weight}, rolling_shutter=True, far_plane=200m"
    )
    return SimpleNamespace(
        coeffs=gt.lidar_coeffs,
        gt_distances=jnp.asarray(gt.gt_distance, dtype=jnp.float32),
        valid_masks=jnp.asarray(gt.valid_mask, dtype=jnp.bool_),
        viewmats=jnp.asarray(gt.viewmats, dtype=jnp.float32),
        viewmats_rs=jnp.asarray(gt.viewmats_rs, dtype=jnp.float32),
        n_frames=int(len(gt.viewmats)),
        n_rows=gt.n_rows,
        n_columns=gt.n_columns,
        subsample=int(subsample),
        loss_weight=float(weight),
    )


# ---------------------------------------------------------------------------
# Gaussian initialization
# ---------------------------------------------------------------------------


def init_gaussians(
    points: Array,
    colors: Array,
    *,
    sh_degree: int = 0,
    seed: int = 42,
) -> dict[str, nnx.Param]:
    """Initialize Flax NNX Gaussian parameter dict from a point cloud."""
    pts = jnp.asarray(points, dtype=jnp.float32)
    cols = jnp.clip(jnp.asarray(colors, dtype=jnp.float32), 0.0, 1.0)
    n = int(pts.shape[0])

    key = jax.random.PRNGKey(seed)
    quats = jax.random.normal(key, (n, 4), dtype=jnp.float32)
    quats = quats / jnp.maximum(jnp.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)
    init_opa_logit = math.log(0.1 / 0.9)

    params: dict[str, nnx.Param] = {
        "means": nnx.Param(pts),
        "scales": nnx.Param(jnp.full((n, 3), -5.0, dtype=jnp.float32)),
        "quats": nnx.Param(quats),
        "opacities": nnx.Param(jnp.full((n,), init_opa_logit, dtype=jnp.float32)),
    }
    if sh_degree > 0:
        k_sh = (sh_degree + 1) ** 2
        sh0 = ((cols - 0.5) / SH_C0)[:, None, :]
        shN = jnp.zeros((n, k_sh - 1, 3), dtype=jnp.float32)
        params["sh0"] = nnx.Param(sh0)
        params["shN"] = nnx.Param(shN)
    else:
        params["colors"] = nnx.Param(cols)
    return params


def init_gaussians_from_lidar(
    scene: SimpleNamespace,
    *,
    sh_degree: int = 0,
    seed: int = 42,
) -> dict[str, nnx.Param]:
    """Initialize one Gaussian per train-frame PandaSet LiDAR point."""
    train_frame_ids = np.where(~scene.is_test)[0]
    lidar_fids = np.asarray(scene.lidar_frame_indices)
    pts_mask = np.isin(lidar_fids, train_frame_ids)
    lidar_pts = np.asarray(scene.lidar_points)[pts_mask]
    points = jnp.asarray(lidar_pts[:, :3], dtype=jnp.float32)
    intensities = jnp.asarray(lidar_pts[:, 3:4], dtype=jnp.float32)
    colors = jnp.broadcast_to(intensities, (points.shape[0], 3))
    return init_gaussians(points, colors, sh_degree=sh_degree, seed=seed)


# ---------------------------------------------------------------------------
# Rendering & geometry helpers
# ---------------------------------------------------------------------------


def estimate_sky_mask(
    image: Array,
    height_fraction: float = 0.4,
    brightness_threshold: float = 0.85,
) -> Array:
    """Estimate boolean sky mask ``(H, W)`` from upper-frame brightness."""
    h = int(image.shape[0])
    upper = int(h * height_fraction)
    gray = jnp.mean(image, axis=-1)
    mask = jnp.zeros_like(gray, dtype=jnp.bool_)
    if upper > 0:
        mask = mask.at[:upper].set(gray[:upper] > brightness_threshold)
    return mask


def compute_psnr(pred: Array, gt: Array) -> float:
    mse = float(jnp.mean((pred - gt) ** 2))
    return float("inf") if mse == 0.0 else float(-10.0 * math.log10(mse))


def _bilinear_sample_depth(depth_hw1: Array, uv: Array) -> Array:
    """Bilinear sample ``depth_hw1`` ``(H, W, 1)`` at pixel coords ``uv`` ``(M, 2)``."""
    h, w = int(depth_hw1.shape[0]), int(depth_hw1.shape[1])
    img = depth_hw1[:, :, 0]
    x = jnp.clip(uv[:, 0], 0.0, float(w - 1))
    y = jnp.clip(uv[:, 1], 0.0, float(h - 1))

    x0 = jnp.floor(x).astype(jnp.int32)
    y0 = jnp.floor(y).astype(jnp.int32)
    x1 = jnp.minimum(x0 + 1, w - 1)
    y1 = jnp.minimum(y0 + 1, h - 1)

    wx = x - x0.astype(jnp.float32)
    wy = y - y0.astype(jnp.float32)

    v00 = img[y0, x0]
    v01 = img[y0, x1]
    v10 = img[y1, x0]
    v11 = img[y1, x1]
    return (1.0 - wy) * ((1.0 - wx) * v00 + wx * v01) + wy * ((1.0 - wx) * v10 + wx * v11)


def _unpack_raw_splats(splats: dict[str, Any]) -> dict[str, Array]:
    return {
        k: v.get_value() if isinstance(v, nnx.Variable) else jnp.asarray(v)
        for k, v in splats.items()
    }


def render_gaussians(
    viewmat: Array,
    K: Array,
    W: int,
    H: int,
    render_mode: str = "RGB",
    sh_degree_to_use: int | None = None,
    camera_model: str = "pinhole",
    ftheta_coeffs: Any = None,
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    viewmats_rs: Array | None = None,
    *,
    splats: dict[str, Any],
) -> tuple[Array, Array, dict[str, Any], Array, Array]:
    """Rasterize Gaussians via ``splatax.rasterization`` (``Stage`` callback).

    Returns ``(renders, alphas, info, activated_scales, activated_opacities)``.
    """
    raw = _unpack_raw_splats(splats)
    if "sh0" in raw:
        colors = jnp.concatenate([raw["sh0"], raw["shN"]], axis=1)
    else:
        colors = raw["colors"]

    use_ut = camera_model in ("ftheta", "fisheye") or any(
        c is not None for c in (ftheta_coeffs, radial_coeffs, tangential_coeffs, thin_prism_coeffs)
    )
    packed = not use_ut

    quats = raw["quats"]
    quats = quats / jnp.maximum(jnp.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)
    activated_scales = jnp.exp(raw["scales"])
    activated_opacities = jax.nn.sigmoid(raw["opacities"])

    renders, alphas, info = splatax.rasterization(
        means=raw["means"],
        quats=quats,
        scales=activated_scales,
        opacities=activated_opacities,
        colors=colors,
        viewmats=viewmat,
        Ks=K,
        width=W,
        height=H,
        camera_model=camera_model,
        sh_degree=sh_degree_to_use,
        packed=packed,
        render_mode=render_mode,
        with_ut=use_ut,
        with_eval3d=use_ut,
        ftheta_coeffs=ftheta_coeffs,
        radial_coeffs=radial_coeffs,
        tangential_coeffs=tangential_coeffs,
        thin_prism_coeffs=thin_prism_coeffs,
        rolling_shutter=rolling_shutter,
        viewmats_rs=viewmats_rs,
    )
    return renders, alphas, info, activated_scales, activated_opacities


# ---------------------------------------------------------------------------
# Optimizers, LR schedule, and checkpoints
# ---------------------------------------------------------------------------


def create_optimizers(
    splats: dict[str, nnx.Param],
    lr: float,
) -> tuple[dict[str, SelectiveAdam], dict[str, float]]:
    """Create per-group ``SelectiveAdam`` optimizers matching ``av_trainer`` LR ratios."""
    base_lrs: dict[str, float] = {
        "means": lr * 0.032,
        "scales": lr,
        "quats": lr * 0.2,
        "opacities": lr * 10.0,
    }
    if "sh0" in splats:
        base_lrs["sh0"] = lr * 0.5
        base_lrs["shN"] = lr * 0.5 / 20.0
    else:
        base_lrs["colors"] = lr * 0.5

    optimizers = {
        name: SelectiveAdam(
            [{"params": [splats[name]], "lr": base_lrs[name], "name": name}], eps=1e-15
        )
        for name in base_lrs
    }
    return optimizers, base_lrs


def _update_learning_rates(
    optimizers: dict[str, SelectiveAdam],
    base_lrs: dict[str, float],
    step: int,
    max_steps: int,
) -> float:
    """Apply ExponentialLR to ``means`` and CosineAnnealingLR to other groups."""
    denom = max(max_steps, 1)
    means_lr = base_lrs["means"] * (0.01 ** (step / denom))
    cos_factor = 0.5 * (1.0 + math.cos(math.pi * min(step, denom) / denom))
    for name, opt in optimizers.items():
        new_lr = means_lr if name == "means" else base_lrs[name] * cos_factor
        opt.param_groups[0]["lr"] = float(new_lr)
    return float(means_lr)


def prepare_output_dirs(
    result_dir: str | Path,
    include_checkpoints: bool = False,
) -> tuple[Path, Path, Path | None]:
    root = Path(result_dir)
    renders_dir = root / "renders"
    stats_dir = root / "stats"
    renders_dir.mkdir(parents=True, exist_ok=True)
    stats_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir: Path | None = None
    if include_checkpoints:
        ckpt_dir = root / "ckpts"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
    return renders_dir, stats_dir, ckpt_dir


def checkpoint_name(step: int) -> str:
    return f"ckpt_{step:05d}.npz"


def save_checkpoint(
    gaussian_scene: GaussianScene,
    scene_path: str,
    ckpt_dir: str | Path,
    step: int,
) -> str:
    ckpt_path = Path(ckpt_dir) / checkpoint_name(step)
    payload: dict[str, Any] = {
        "__step__": np.array(step, dtype=np.int64),
        "__scene_path__": np.array(str(scene_path)),
        "__scene_id__": np.array(str(gaussian_scene.id)),
    }
    for key, param in gaussian_scene.splats.items():
        payload[f"splat_{key}"] = np.asarray(param.get_value())
    np.savez(ckpt_path, **payload)
    return str(ckpt_path)


def gaussian_scene_from_checkpoint(checkpoint: dict[str, Any]) -> GaussianScene:
    splats_state = {k[len("splat_") :]: v for k, v in checkpoint.items() if k.startswith("splat_")}
    if not splats_state or ("colors" not in splats_state and "sh0" not in splats_state):
        raise ValueError(
            "Checkpoint does not contain AV-compatible splats: expected 'colors' or 'sh0' entries."
        )
    if "__scene_id__" not in checkpoint:
        raise ValueError("Checkpoint missing '__scene_id__'.")
    scene_id = str(checkpoint["__scene_id__"].item())
    splats = {key: nnx.Param(jnp.asarray(val)) for key, val in splats_state.items()}
    return GaussianScene.from_splats(splats, id=scene_id)


def load_checkpoint(ckpt_path: str | Path) -> tuple[int, GaussianScene, str | None]:
    with np.load(ckpt_path, allow_pickle=False) as data:
        checkpoint = {k: data[k] for k in data.files}
    if "__step__" not in checkpoint:
        raise ValueError("Checkpoint is missing required '__step__' field.")
    step = int(checkpoint["__step__"].item())
    scene_path = (
        str(checkpoint["__scene_path__"].item()) if "__scene_path__" in checkpoint else None
    )
    return step, gaussian_scene_from_checkpoint(checkpoint), scene_path


def _save_side_by_side_png(path: Path, gt_hwc: Array, pred_hwc: Array) -> None:
    gt_np = (np.clip(np.asarray(gt_hwc), 0.0, 1.0) * 255.0).astype(np.uint8)
    rd_np = (np.clip(np.asarray(pred_hwc), 0.0, 1.0) * 255.0).astype(np.uint8)
    canvas = np.concatenate([gt_np, rd_np], axis=1)
    Image.fromarray(canvas).save(path)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


def evaluate(
    stage: Stage,
    gaussian_scene: GaussianScene,
    scene: SimpleNamespace,
    test_frame_ids: list[int],
    W: int,
    H: int,
    renders_dir: Path | None = None,
    sh_degree: int | None = None,
) -> float:
    """Evaluate a PandaSet scene routed through ``Stage.render``."""
    psnrs: list[float] = []
    for tfid in test_frame_ids:
        for tci in range(scene.n_cams):
            gt = scene.images[tfid, tci][None]
            vm = scene.viewmats[tfid, tci][None]
            K = scene.Ks[tci]
            rd, _, _, _, _ = stage.render(
                scene_id=gaussian_scene.id,
                viewmat=vm,
                K=K,
                W=W,
                H=H,
                sh_degree_to_use=sh_degree,
            )
            psnrs.append(compute_psnr(jnp.clip(rd[0], 0.0, 1.0), gt[0]))
            if renders_dir is not None:
                _save_side_by_side_png(
                    renders_dir / f"eval_f{tfid}_{scene.camera_names[tci]}.png",
                    gt[0],
                    rd[0],
                )
    return float(np.mean(psnrs)) if psnrs else 0.0


def evaluate_checkpoint(
    ckpt_path: str | Path,
    scene_path: str | None,
    result_dir: str | Path,
) -> dict[str, Any]:
    """Load an AV checkpoint and evaluate on a PandaSet NPZ scene."""
    renders_dir, stats_dir, _ = prepare_output_dirs(result_dir)
    step, gaussian_scene, ckpt_scene_path = load_checkpoint(ckpt_path)
    resolved_scene = scene_path or ckpt_scene_path
    if resolved_scene is None:
        raise ValueError("A scene path is required when the checkpoint has none.")
    if (
        resolved_scene.endswith(".json")
        or resolved_scene.endswith(".zarr.itar")
        or Path(resolved_scene).is_dir()
    ):
        raise ValueError("--ckpt evaluation currently supports PandaSet NPZ scenes.")

    scene = load_scene(resolved_scene)
    test_frame_ids = [i for i in range(scene.n_frames) if scene.is_test[i]]
    start_time = time.perf_counter()
    sh_deg = (
        int(round(math.sqrt(gaussian_scene.splats["shN"].get_value().shape[1] + 1))) - 1
        if "shN" in gaussian_scene.splats
        else None
    )
    stage = Stage()
    stage.add_scene(gaussian_scene, render_gaussians)

    result: dict[str, Any] = {
        "step": step,
        "scene_path": resolved_scene,
        "source_checkpoint": str(ckpt_path),
        "num_gaussians": int(gaussian_scene.num_gaussians()),
    }
    if test_frame_ids:
        result["mean_psnr"] = evaluate(
            stage,
            gaussian_scene,
            scene,
            test_frame_ids,
            scene.W,
            scene.H,
            renders_dir=renders_dir,
            sh_degree=sh_deg,
        )
        print(
            f"  Eval PSNR: {result['mean_psnr']:.2f} dB "
            f"({len(test_frame_ids) * scene.n_cams} views)"
        )

    result["elapsed_s"] = time.perf_counter() - start_time
    (stats_dir / f"step{step:05d}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    (Path(result_dir) / "summary.json").write_text(
        json.dumps(
            {
                "loaded_checkpoint": str(ckpt_path),
                "scene_path": resolved_scene,
                "num_gaussians": result["num_gaussians"],
                "checkpoints": [result],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    return result


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------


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
    save_model: bool = True,
    # NCore-specific
    cameras: list[str] | None = None,
    lidars: list[str] | None = None,
    duration: float | None = None,
    max_lidar: int = 150_000,
    downscale: int = 1,
    rigid_dynamic_track_class_ids: list[str] | None = None,
    # LiDAR rendering supervision
    lidar_render: bool = False,
    lidar_render_subsample: int = 112,
    lidar_render_weight: float = 0.0003,
    seed: int = 42,
) -> tuple[list[float], list[dict[str, Any]]]:
    """Train a 3DGS / 3DGUT scene on NCore v4 or PandaSet NPZ driving data."""
    scene_path_str = str(scene_path)
    renders_dir, stats_dir, ckpt_dir = prepare_output_dirs(result_dir, include_checkpoints=True)
    assert ckpt_dir is not None

    is_ncore = (
        scene_path_str.endswith(".json")
        or scene_path_str.endswith(".zarr.itar")
        or Path(scene_path_str).is_dir()
    )

    ncore_camera_data: list[CameraRenderData] | None = None
    lidar_r: SimpleNamespace | None = None
    parser: NCoreParser | None = None
    valset: NCoreDataset | None = None
    scene: SimpleNamespace | None = None

    if is_ncore:
        parser = NCoreParser(
            meta_json_path=scene_path_str,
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
            n_dyn_pts = sum(len(t.points_local) for t in parser.rigid_dynamic_tracks)
            print(
                f"  Rigid dynamic: {len(parser.rigid_dynamic_tracks)} tracks "
                f"({n_dyn_pts} local points) for class IDs "
                f"{sorted(rigid_dynamic_track_class_ids)}."
            )

        cam_sizes = {cid: parser.imsize_dict[cid] for cid in parser.camera_ids}
        if len(set(cam_sizes.values())) > 1:
            raise ValueError(
                f"av_trainer requires uniform (W, H) across selected cameras; "
                f"got {cam_sizes}. Pass a single camera via --cameras, or train per-camera."
            )

        trainset = NCoreDataset(parser, split="train", normalize_image=True)
        valset = NCoreDataset(parser, split="val", normalize_image=True)

        print(f"  Pre-loading {len(trainset)} train + {len(valset)} val frames...")
        t0 = time.perf_counter()
        train_raw = [trainset[i] for i in range(len(trainset))]
        val_raw = [valset[i] for i in range(len(valset))]

        def _stack_samples(samples: list[dict[str, Any]]):
            if not samples:
                return None, None, None, [], None
            images = jnp.asarray(np.stack([d["image"] for d in samples]), dtype=jnp.float32)
            viewmats = jnp.asarray(np.stack([d["viewmat"] for d in samples]), dtype=jnp.float32)
            Ks = jnp.asarray(np.stack([d["K"] for d in samples]), dtype=jnp.float32)
            cam_idx = [int(d["camera_idx"]) for d in samples]
            masks = (
                jnp.asarray(np.stack([d["mask"] for d in samples]), dtype=jnp.bool_)
                if "mask" in samples[0]
                else None
            )
            return images, viewmats, Ks, cam_idx, masks

        train_images, train_viewmats, train_Ks, train_cam_idx, train_masks = _stack_samples(
            train_raw
        )
        val_images, val_viewmats, val_Ks, val_cam_idx, _ = _stack_samples(val_raw)
        assert train_images is not None
        train_sky_masks = jnp.stack(
            [estimate_sky_mask(train_images[i]) for i in range(len(train_raw))]
        )
        print(f"  Pre-loaded in {time.perf_counter() - t0:.1f}s")

        ncore_camera_data = [parser.camera_render_data[cid] for cid in parser.camera_ids]
        points = jnp.asarray(parser.points, dtype=jnp.float32)
        colors = jnp.asarray(parser.points_rgb, dtype=jnp.float32) / 255.0
        params = init_gaussians(points, colors, sh_degree=sh_degree, seed=seed)

        W, H = parser.imsize_dict[parser.camera_ids[0]]
        n_train = len(train_raw)
        n_val = len(val_raw)

        if lidar_render:
            lidar_r = setup_lidar_renderer(
                parser,
                lidar_id=lidars[0] if lidars else None,
                duration_sec=duration,
                subsample=lidar_render_subsample,
                weight=lidar_render_weight,
            )

        print(
            f"Backend: {jax.default_backend()} | NCore {parser.sequence_id} | "
            f"{n_train} train, {n_val} val views, {W}x{H} | "
            f"{len(parser.points)} init pts | {int(params['means'].get_value().shape[0])} Gaussians"
        )
    else:
        scene = load_scene(scene_path_str)
        train_frame_ids = [i for i in range(scene.n_frames) if not scene.is_test[i]]
        params = init_gaussians_from_lidar(scene, sh_degree=sh_degree, seed=seed)
        H, W = scene.H, scene.W
        n_train = len(train_frame_ids) * scene.n_cams
        n_val = (scene.n_frames - len(train_frame_ids)) * scene.n_cams
        print(
            f"Backend: {jax.default_backend()} | PandaSet | "
            f"{n_train} train, {n_val} val views, {W}x{H} | "
            f"{int(scene.lidar_points.shape[0])} init pts | "
            f"{int(params['means'].get_value().shape[0])} Gaussians"
        )

    gaussian_scene = GaussianScene.from_splats(params, id="av_scene")
    stage = Stage()
    stage.add_scene(gaussian_scene, render_gaussians)
    splats = gaussian_scene.splats

    optimizers, base_lrs = create_optimizers(splats, lr)

    strategy: MCMCStrategy | None = None
    strategy_state: dict[str, Any] | None = None
    if use_mcmc:
        strategy = MCMCStrategy(
            cap_max=cap_max,
            noise_lr=5e5,
            refine_start_iter=500,
            refine_stop_iter=int(max_steps * 0.8),
            refine_every=100,
            verbose=True,
        )
        strategy.check_sanity(splats, optimizers)
        strategy_state = strategy.initialize_state()
        print(f"MCMC: cap_max={cap_max}")

    losses_history: list[float] = []
    checkpoints: list[dict[str, Any]] = []
    start_time = time.perf_counter()

    for step in range(max_steps):
        current_means_lr = _update_learning_rates(optimizers, base_lrs, step, max_steps)

        if is_ncore:
            assert train_images is not None and train_viewmats is not None and train_Ks is not None
            assert ncore_camera_data is not None
            idx = step % n_train
            pixels = train_images[idx][None]
            viewmat = train_viewmats[idx][None]
            K = train_Ks[idx][None]
            mask = train_masks[idx] if train_masks is not None else None
            cam_data = ncore_camera_data[train_cam_idx[idx]]
            rp = cam_data.to_rasterization_kwargs(use_rolling_shutter=False)
            cam_model = rp.pop("camera_model")
            sky_mask = train_sky_masks[idx]
            fi = -1
        else:
            assert scene is not None
            train_frames = [i for i in range(scene.n_frames) if not scene.is_test[i]]
            fi_local, ci = divmod(step % n_train, scene.n_cams)
            fi = train_frames[fi_local % len(train_frames)]
            pixels = scene.images[fi, ci][None]
            viewmat = scene.viewmats[fi, ci][None]
            K = scene.Ks[ci]
            mask = None
            cam_model = "pinhole"
            rp = {}
            sky_mask = estimate_sky_mask(pixels[0])

        height, width = int(pixels.shape[1]), int(pixels.shape[2])
        sh_degree_to_use = (
            min(step // max(sh_degree_interval, 1), sh_degree) if sh_degree > 0 else None
        )
        render_mode = "RGB" if is_ncore else "RGB+ED"
        non_sky = (~sky_mask).astype(jnp.int32)[None]
        if mask is not None:
            non_sky = non_sky * mask.astype(jnp.int32)[None]

        # Precompute LiDAR supervision slices for this step (outside grad trace)
        lidar_step_data = None
        if lidar_r is not None:
            lfi = step % lidar_r.n_frames
            lmask = lidar_r.valid_masks[lfi]
            if lidar_r.subsample > 1:
                flat_valid = np.flatnonzero(np.asarray(lmask).reshape(-1))
                keep = flat_valid[:: lidar_r.subsample]
                sub = np.zeros(lmask.size, dtype=bool)
                sub[keep] = True
                lmask = jnp.asarray(sub.reshape(lmask.shape), dtype=jnp.bool_)
            lidar_step_data = (
                lidar_r.viewmats[lfi][None],
                lidar_r.viewmats_rs[lfi][None],
                lidar_r.gt_distances[lfi],
                lmask,
            )

        # Precompute PandaSet sparse LiDAR projected pixels (outside grad trace)
        pandaset_depth_data = None
        if not is_ncore and scene is not None:
            pts_mask = np.asarray(scene.lidar_frame_indices) == fi
            if np.any(pts_mask):
                lidar_world = np.asarray(scene.lidar_points)[pts_mask, :3]
                homog = np.concatenate(
                    [lidar_world, np.ones((len(lidar_world), 1), dtype=np.float32)], axis=-1
                )
                pts_cam = (np.asarray(viewmat[0]) @ homog.T).T[:, :3]
                uv_hom = (np.asarray(K[0]) @ pts_cam.T).T
                z = pts_cam[:, 2]
                safe_z = np.where(z > 1e-6, z, 1.0)
                uv = uv_hom[:, :2] / safe_z[:, None]
                keep = (
                    (uv[:, 0] >= 0.0)
                    & (uv[:, 0] < float(width))
                    & (uv[:, 1] >= 0.0)
                    & (uv[:, 1] < float(height))
                    & (z > 0.0)
                )
                if np.any(keep):
                    pandaset_depth_data = (
                        jnp.asarray(uv[keep], dtype=jnp.float32),
                        jnp.asarray(z[keep], dtype=jnp.float32),
                    )

        raw_params = _unpack_raw_splats(splats)

        def _loss_fn(p_dict: dict[str, Array]):
            renders, alphas, info, act_scales, act_opacities = render_gaussians(
                viewmat=viewmat,
                K=K,
                W=width,
                H=height,
                render_mode=render_mode,
                sh_degree_to_use=sh_degree_to_use,
                camera_model=cam_model,
                splats=p_dict,
                **rp,
            )
            colors_render = renders[..., :3]
            depths_render = None if is_ncore else renders[..., 3:4]

            per_pixel_l1 = jnp.mean(splatax.losses.l1_loss(colors_render, pixels), axis=-1)
            l1loss = splatax.losses.reduce_mean(per_pixel_l1, mask=non_sky)

            pred_nchw = jnp.moveaxis(jnp.clip(colors_render, 0.0, 1.0), -1, 1)
            tgt_nchw = jnp.moveaxis(pixels, -1, 1)
            ssimloss = splatax.losses.ssim_loss(pred_nchw, tgt_nchw)

            total_loss = 0.8 * l1loss + 0.2 * ssimloss
            total_loss = total_loss + 0.005 * jnp.mean(
                splatax.losses.gaussian_scale_reg(act_scales)
            )
            total_loss = total_loss + 0.005 * jnp.mean(
                splatax.losses.gaussian_density_reg(act_opacities)
            )
            coverage = alphas[0, :, :, 0]
            total_loss = total_loss + 0.001 * jnp.mean(coverage * sky_mask.astype(jnp.float32))

            if lidar_r is not None and lidar_step_data is not None:
                l_vm, l_vm_rs, gt_dist, lmask = lidar_step_data
                n_gs = p_dict["means"].shape[0]
                dummy_colors = jnp.zeros((n_gs, 3), dtype=jnp.float32)
                quats_norm = p_dict["quats"] / jnp.maximum(
                    jnp.linalg.norm(p_dict["quats"], axis=-1, keepdims=True), 1e-12
                )
                lidar_renders, _, _ = splatax.rasterization(
                    means=p_dict["means"],
                    quats=quats_norm,
                    scales=act_scales,
                    opacities=act_opacities,
                    colors=dummy_colors,
                    viewmats=l_vm,
                    Ks=jnp.eye(3, dtype=jnp.float32)[None],
                    width=lidar_r.n_columns,
                    height=lidar_r.n_rows,
                    camera_model="lidar",
                    lidar_coeffs=lidar_r.coeffs,
                    with_ut=True,
                    with_eval3d=True,
                    packed=False,
                    render_mode="RGB-Ed",
                    global_z_order=False,
                    far_plane=200.0,
                    rolling_shutter=RollingShutterType.ROLLING_LEFT_TO_RIGHT,
                    viewmats_rs=l_vm_rs,
                )
                pred_dist = lidar_renders[0, :, :, 3:4]
                total_loss = total_loss + lidar_r.loss_weight * splatax.losses.lidar_distance_loss(
                    pred_dist, gt_dist, valid_mask=lmask
                )

            if pandaset_depth_data is not None and depths_render is not None:
                uv_pts, depth_gt = pandaset_depth_data
                depth_pred = _bilinear_sample_depth(depths_render[0], uv_pts)
                total_loss = total_loss + 0.01 * splatax.losses.depth_l1_loss(depth_pred, depth_gt)

            return total_loss, info

        (loss_val, info), grads = jax.value_and_grad(_loss_fn, has_aux=True)(raw_params)

        n_curr = int(splats["means"].get_value().shape[0])
        radii = info.get("radii")
        if radii is not None:
            if info.get("gaussian_ids") is not None:
                vis = jnp.zeros((n_curr,), dtype=jnp.bool_).at[info["gaussian_ids"]].set(True)
            else:
                vis = jnp.any(jnp.all(radii > 0, axis=-1), axis=0)
        else:
            vis = jnp.ones((n_curr,), dtype=jnp.bool_)

        for name, opt in optimizers.items():
            opt.step(visibility=vis, grads=grads[name])

        loss_scalar = float(loss_val)
        losses_history.append(loss_scalar)

        if strategy is not None and strategy_state is not None:
            strategy.step_post_backward(
                splats,
                optimizers,
                strategy_state,
                step,
                info={},
                lr=current_means_lr,
                scene=gaussian_scene,
            )

        n_curr = int(gaussian_scene.num_gaussians())

        if log_every > 0 and step % log_every == 0:
            elapsed = max(time.perf_counter() - start_time, 1e-6)
            print(
                f"Step {step}/{max_steps} | loss={loss_scalar:.4f} | "
                f"N={n_curr} | {max(1, step) / elapsed:.1f} it/s"
            )

        if (eval_every > 0 and step > 0 and step % eval_every == 0) or step == max_steps - 1:
            is_last = step == max_steps - 1
            psnrs: list[float] = []
            if is_ncore:
                assert parser is not None and valset is not None and ncore_camera_data is not None
                for vi in range(n_val):
                    assert (
                        val_images is not None and val_viewmats is not None and val_Ks is not None
                    )
                    gt = val_images[vi][None]
                    vm = val_viewmats[vi][None]
                    Kv = val_Ks[vi][None]
                    cam_data = ncore_camera_data[val_cam_idx[vi]]
                    erp = cam_data.to_rasterization_kwargs(use_rolling_shutter=False)
                    ecm = erp.pop("camera_model")
                    rd, _, _, _, _ = stage.render(
                        scene_id=gaussian_scene.id,
                        viewmat=vm,
                        K=Kv,
                        W=int(gt.shape[2]),
                        H=int(gt.shape[1]),
                        sh_degree_to_use=sh_degree_to_use,
                        camera_model=ecm,
                        **erp,
                    )
                    psnrs.append(compute_psnr(jnp.clip(rd[0], 0.0, 1.0), gt[0]))
                    if is_last:
                        cam_id, frame_idx = parser.frame_list[valset.indices[vi]]
                        _save_side_by_side_png(
                            renders_dir / f"eval_f{frame_idx}_{cam_id}.png", gt[0], rd[0]
                        )
            else:
                assert scene is not None
                test_ids = [i for i in range(scene.n_frames) if scene.is_test[i]]
                mean_psnr = evaluate(
                    stage,
                    gaussian_scene,
                    scene,
                    test_ids,
                    W,
                    H,
                    renders_dir=renders_dir if is_last else None,
                    sh_degree=sh_degree_to_use,
                )
                if test_ids:
                    psnrs = [mean_psnr]

            elapsed = time.perf_counter() - start_time
            mean_psnr = float(np.mean(psnrs)) if psnrs else 0.0
            ckpt_path = save_checkpoint(gaussian_scene, scene_path_str, ckpt_dir, step + 1)
            ckpt_info = {
                "step": step + 1,
                "loss": loss_scalar,
                "elapsed_s": elapsed,
                "num_gaussians": n_curr,
                "mean_psnr": mean_psnr,
                "checkpoint_path": ckpt_path,
            }
            print(f"  Eval PSNR: {mean_psnr:.2f} dB ({len(psnrs)} views)")
            (stats_dir / f"step{step + 1:05d}.json").write_text(
                json.dumps(ckpt_info, indent=2), encoding="utf-8"
            )
            checkpoints.append(ckpt_info)

    elapsed = time.perf_counter() - start_time
    n_final = int(gaussian_scene.num_gaussians())
    summary = {
        "max_steps": max_steps,
        "total_time_s": elapsed,
        "initial_loss": losses_history[0] if losses_history else None,
        "final_loss": losses_history[-1] if losses_history else None,
        "num_gaussians": n_final,
        "checkpoints": checkpoints,
    }
    (Path(result_dir) / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    if save_model:
        model_path = Path(result_dir) / "model.npz"
        np.savez(model_path, **{k: np.asarray(v.get_value()) for k, v in splats.items()})
        print(f"Model saved to {model_path} ({n_final} Gaussians)")

    print(f"\nDone: {max_steps} steps in {elapsed:.1f}s")
    print(f"Results saved to {result_dir}/")
    return losses_history, checkpoints


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> None:
    default_scene_path = os.path.join(os.path.dirname(__file__), "../assets/test_pandaset.npz")
    p = argparse.ArgumentParser(description="AV multi-camera trainer with splatax (JAX)")
    p.add_argument("--scene", type=str, default=None, help="NPZ file or NCore v4 JSON manifest")
    p.add_argument("--ckpt", type=str, default=None, help="AV checkpoint (.npz) for eval only")
    p.add_argument("--cameras", type=str, default=None, help="comma-separated camera IDs (NCore)")
    p.add_argument("--lidars", type=str, default=None, help="comma-separated lidar IDs (NCore)")
    p.add_argument("--duration", type=float, default=None, help="clip duration in seconds (NCore)")
    p.add_argument(
        "--rigid-dynamic-track-class-ids",
        type=str,
        default=None,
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
        evaluate_checkpoint(
            ckpt_path=args.ckpt,
            scene_path=args.scene,
            result_dir=args.result_dir,
        )
        return

    cameras_list = (
        [c.strip() for c in args.cameras.split(",") if c.strip()] if args.cameras else None
    )
    lidars_list = [x.strip() for x in args.lidars.split(",") if x.strip()] if args.lidars else None
    rigid_classes = (
        [c.strip() for c in args.rigid_dynamic_track_class_ids.split(",") if c.strip()]
        if args.rigid_dynamic_track_class_ids
        else None
    )
    train(
        scene_path=args.scene or default_scene_path,
        max_steps=args.max_steps,
        lr=args.lr,
        log_every=args.log_every,
        eval_every=args.eval_every,
        result_dir=args.result_dir,
        use_mcmc=args.mcmc,
        cap_max=args.cap_max,
        sh_degree=args.sh_degree,
        sh_degree_interval=args.sh_degree_interval,
        save_model=not args.no_save_model,
        cameras=cameras_list,
        lidars=lidars_list,
        duration=args.duration,
        max_lidar=args.max_lidar,
        downscale=args.downscale,
        rigid_dynamic_track_class_ids=rigid_classes,
        lidar_render=args.lidar_render,
        lidar_render_subsample=args.lidar_render_subsample,
        lidar_render_weight=args.lidar_render_weight,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
