# SPDX-FileCopyrightText: Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""3DGS & 3DGUT multi-view trainer in JAX + Flax NNX (port of gsplat simple_trainer.py).

Supports:
- COLMAP datasets (``--data_type colmap --data_dir ...``), NVIDIA NCore v4
  captures (``--data_type ncore --data_dir /path/to/sequence.json``), OR a
  built-in synthetic multi-view scene when ``--data_dir`` is omitted.
- ``DefaultStrategy`` and ``MCMCStrategy`` with ``SelectiveAdam``.
- Classic 3DGS (``--with_ut`` off) and 3DGUT / Eval3D (``--with_ut --with_eval3d``;
  auto-enabled for NCore FTheta/Fisheye/distorted cameras).
- Optional per-view 3D Bilateral Grid (``--use_bilateral_grid``) via ``examples/lib_bilagrid.py``.
- Optional ``PngCompression`` export and ``.ply`` / ``.npz`` checkpoint saving.

Usage:
    uv run python examples/simple_trainer.py --max_steps 100
    uv run python examples/simple_trainer.py --data_dir data/garden --strategy mcmc --max_steps 30000
    uv run python examples/simple_trainer.py --data_type ncore --data_dir seq.json --ncore_camera_ids camera_front --with_ut --with_eval3d
    uv run python examples/simple_trainer.py --with_ut --with_eval3d --use_bilateral_grid
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

_EXAMPLES_DIR = Path(__file__).resolve().parent
if str(_EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(_EXAMPLES_DIR))

from lib_bilagrid import BilateralGrid  # noqa: E402
from lib_bilagrid import slice as bilagrid_slice  # noqa: E402

from splatax import (  # noqa: E402
    DefaultStrategy,
    MCMCStrategy,
    PngCompression,
    SelectiveAdam,
    export_splats,
    rasterization,
)
from splatax.io_manager.colmap import load_colmap_images, load_colmap_points  # noqa: E402
from splatax.io_manager.ncore import CameraRenderData, NCoreDataset, NCoreParser  # noqa: E402
from splatax.losses import (  # noqa: E402
    fused_l1_ssim_loss,
    opacity_reg_loss,
    scale_reg_loss,
    ssim_loss,
)
from splatax.training.trainer import create_splats_from_points  # noqa: E402


@dataclass
class Config:
    data_type: Literal["colmap", "ncore"] = "colmap"
    data_dir: Path | None = None
    images: str = "images"
    resolution: int = 4
    data_factor: float = 1.0
    ncore_camera_ids: list[str] = field(default_factory=list)
    ncore_lidar_ids: list[str] = field(default_factory=list)
    ncore_seek_offset_sec: float | None = None
    ncore_duration_sec: float | None = None
    ncore_max_lidar_points: int = 500_000
    ncore_normalize_world_space: bool = False
    ncore_rolling_shutter: bool = False
    result_dir: Path = Path("results/simple_trainer")
    max_steps: int = 1000
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    init_opacity: float = 0.1
    init_scale: float = 1.0
    means_lr: float = 1.6e-4
    scales_lr: float = 5e-3
    opacities_lr: float = 5e-2
    quats_lr: float = 1e-3
    sh0_lr: float = 2.5e-3
    shN_lr: float = 2.5e-3 / 20.0
    ssim_lambda: float = 0.2
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    strategy: Literal["default", "mcmc"] = "default"
    cap_max: int = 1_000_000
    packed: bool = False
    absgrad: bool = False
    antialiased: bool = False
    with_ut: bool = False
    with_eval3d: bool = False
    use_bilateral_grid: bool = False
    bilateral_grid_tv_weight: float = 10.0
    compress_png: bool = False
    save_ply: bool = False
    log_every: int = 25
    seed: int = 42


def _make_synthetic_dataset(
    num_views: int = 8,
    width: int = 96,
    height: int = 96,
    num_gt_splats: int = 128,
    seed: int = 0,
):
    """Create a synthetic multi-view dataset rendered from ground-truth Gaussians."""
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    gt_means = jax.random.uniform(k1, (num_gt_splats, 3), minval=-0.8, maxval=0.8)
    gt_quats = jax.random.normal(k2, (num_gt_splats, 4))
    gt_quats = gt_quats / jnp.maximum(jnp.linalg.norm(gt_quats, axis=-1, keepdims=True), 1e-12)
    gt_scales = jax.random.uniform(k3, (num_gt_splats, 3), minval=0.04, maxval=0.10)
    gt_opas = jax.random.uniform(k4, (num_gt_splats,), minval=0.6, maxval=0.98)
    gt_colors = jax.random.uniform(k5, (num_gt_splats, 3), minval=0.1, maxval=0.95)

    focal = 1.0 * float(width)
    K = jnp.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=jnp.float32,
    )
    views = []
    for i in range(num_views):
        az = 2.0 * math.pi * i / num_views
        eye = np.array([3.2 * math.sin(az), 0.35, 3.2 * math.cos(az)], dtype=np.float32)
        fwd = -eye / np.linalg.norm(eye)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = right
        c2w[:3, 1] = -up
        c2w[:3, 2] = fwd
        c2w[:3, 3] = eye
        vm = jnp.asarray(np.linalg.inv(c2w), dtype=jnp.float32)
        rgb, _, _ = rasterization(
            gt_means, gt_quats, gt_scales, gt_opas, gt_colors, vm[None], K[None], width, height
        )
        views.append((vm[None], K[None], rgb))

    init_pts = gt_means + jax.random.normal(k1, gt_means.shape) * 0.15
    init_rgb = jnp.full((num_gt_splats, 3), 0.5, dtype=jnp.float32)
    return views, init_pts, init_rgb, 3.2


def _load_dataset(cfg: Config):
    if cfg.data_dir is None:
        views, pts, cols, scale = _make_synthetic_dataset(seed=cfg.seed)
        return views, None, None, pts, cols, scale

    if cfg.data_type == "ncore":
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
        cam_data = [parser.camera_render_data[cid] for cid in parser.camera_ids]
        pts = jnp.asarray(parser.points, dtype=jnp.float32)
        cols = jnp.asarray(parser.points_rgb, dtype=jnp.float32) / 255.0
        scene_scale = max(parser.scene_scale * 1.1, 1.0)
        return None, trainset, cam_data, pts, cols, scene_scale

    frames = load_colmap_images(cfg.data_dir, cfg.images, resolution=cfg.resolution)
    pts, cols = load_colmap_points(cfg.data_dir)
    views = []
    cam_centers = []
    for f in frames:
        vm = jnp.asarray(f.camera.viewmat[None], dtype=jnp.float32)
        K = jnp.asarray(f.camera.K[None], dtype=jnp.float32)
        img = f.load_image()[None]
        views.append((vm, K, img))
        cam_centers.append(np.asarray(f.camera.center, dtype=np.float32))
    centers = np.stack(cam_centers, axis=0)
    scene_scale = max(float(np.linalg.norm(centers - centers.mean(axis=0), axis=-1).max()), 1.0)
    return views, None, None, jnp.asarray(pts), jnp.asarray(cols), scene_scale


def run_training(cfg: Config) -> dict[str, float]:
    views, ncore_trainset, ncore_cam_data, init_pts, init_rgb, scene_scale = _load_dataset(cfg)
    num_views = len(ncore_trainset) if ncore_trainset is not None else len(views)
    scene = create_splats_from_points(
        init_pts,
        init_rgb,
        sh_degree=cfg.sh_degree,
        init_opacity=cfg.init_opacity,
        init_scale=cfg.init_scale,
    )

    lr_map = {
        "means": cfg.means_lr * scene_scale,
        "scales": cfg.scales_lr,
        "quats": cfg.quats_lr,
        "opacities": cfg.opacities_lr,
        "sh0": cfg.sh0_lr,
        "shN": cfg.shN_lr,
    }
    optimizers = {
        name: SelectiveAdam([param], lr=lr_map[name], eps=1e-15)
        for name, param in scene.splats.items()
    }
    strategy = (
        MCMCStrategy(cap_max=cfg.cap_max, verbose=False)
        if cfg.strategy == "mcmc"
        else DefaultStrategy(absgrad=cfg.absgrad, verbose=False)
    )
    strategy.check_sanity(scene.splats, optimizers)
    strategy_state = (
        strategy.initialize_state()
        if isinstance(strategy, MCMCStrategy)
        else strategy.initialize_state(scene_scale=scene_scale)
    )

    bil_grids = BilateralGrid(num=num_views) if cfg.use_bilateral_grid else None
    bil_opt = nnx.Optimizer(bil_grids, optax.adam(2e-3), wrt=nnx.Param) if bil_grids else None

    t0 = time.perf_counter()
    last_loss = 0.0
    last_psnr = 0.0
    last_ssim = 0.0

    for step in range(cfg.max_steps):
        view_idx = step % num_views
        cam_render: CameraRenderData | None = None
        viewmats_rs = None
        valid_mask = None
        if ncore_trainset is not None:
            sample = ncore_trainset[view_idx]
            viewmats = jnp.asarray(sample["viewmat"][None], dtype=jnp.float32)
            Ks = jnp.asarray(sample["K"][None], dtype=jnp.float32)
            target_rgb = jnp.asarray(sample["image"][None], dtype=jnp.float32)
            if "mask" in sample:
                valid_mask = jnp.asarray(sample["mask"][None], dtype=jnp.bool_)
            assert ncore_cam_data is not None
            cam_render = ncore_cam_data[sample["camera_idx"]]
            if cfg.ncore_rolling_shutter:
                viewmats_rs = jnp.asarray(sample["viewmat_end"][None], dtype=jnp.float32)
        else:
            assert views is not None
            viewmats, Ks, target_rgb = views[view_idx]

        height, width = int(target_rgb.shape[1]), int(target_rgb.shape[2])
        sh_degree = min(step // max(cfg.sh_degree_interval, 1), cfg.sh_degree)
        n = scene.num_gaussians()

        extra_rast_kwargs = (
            cam_render.to_rasterization_kwargs(use_rolling_shutter=cfg.ncore_rolling_shutter)
            if cam_render is not None
            else {}
        )
        use_ut = cfg.with_ut or (cam_render is not None and cam_render.requires_ut)
        use_eval3d = cfg.with_eval3d or (cam_render is not None and cam_render.requires_ut)
        effective_packed = cfg.packed and not (use_ut or use_eval3d)
        if viewmats_rs is not None:
            extra_rast_kwargs["viewmats_rs"] = viewmats_rs

        raw_params = {k: v.get_value() for k, v in scene.splats.items()}
        carrier = jnp.zeros((1, n, 2), dtype=jnp.float32)
        bil_graphdef, bil_state = (
            nnx.split(bil_grids, nnx.Param) if bil_grids is not None else (None, None)
        )

        yy, xx = jnp.meshgrid(
            jnp.linspace(0.0, 1.0, height, dtype=jnp.float32),
            jnp.linspace(0.0, 1.0, width, dtype=jnp.float32),
            indexing="ij",
        )
        grid_xy = jnp.stack([xx, yy], axis=-1)

        def _loss_fn(p_dict, c_m2d, b_state):
            colors = jnp.concatenate([p_dict["sh0"], p_dict["shN"]], axis=1)
            renders, _alphas, info = rasterization(
                means=p_dict["means"],
                quats=p_dict["quats"],
                scales=jnp.exp(p_dict["scales"]),
                opacities=jax.nn.sigmoid(p_dict["opacities"]),
                colors=colors,
                viewmats=viewmats,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree,
                packed=effective_packed,
                absgrad=cfg.absgrad,
                rasterize_mode="antialiased" if (cfg.antialiased and not use_ut) else "classic",
                with_ut=use_ut,
                with_eval3d=use_eval3d,
                means2d_grad_carrier=c_m2d,
                **extra_rast_kwargs,
            )
            pred = renders
            target = target_rgb
            tv = jnp.zeros((), dtype=jnp.float32)
            if bil_graphdef is not None and b_state is not None:
                bg_mod = nnx.merge(bil_graphdef, b_state)
                sliced = bilagrid_slice(
                    bg_mod, grid_xy, pred[0], jnp.array([view_idx], dtype=jnp.int32)
                )
                pred = sliced["rgb"][None]
                tv = cfg.bilateral_grid_tv_weight * bg_mod.tv_loss()
            if valid_mask is not None:
                pred = jnp.where(valid_mask[..., None], pred, 0.0)
                target = jnp.where(valid_mask[..., None], target, 0.0)
            loss = fused_l1_ssim_loss(pred, target, ssim_lambda=cfg.ssim_lambda) + tv
            if cfg.opacity_reg > 0.0:
                loss = loss + cfg.opacity_reg * opacity_reg_loss(p_dict["opacities"])
            if cfg.scale_reg > 0.0:
                loss = loss + cfg.scale_reg * scale_reg_loss(p_dict["scales"])
            return loss, (info, pred)

        (loss, (info, pred)), (p_grads, m2d_grad, b_grads) = jax.value_and_grad(
            _loss_fn, argnums=(0, 1, 2), has_aux=True
        )(raw_params, carrier, bil_state)

        if m2d_grad is not None:
            info["means2d_absgrad" if cfg.absgrad else "means2d_grad"] = m2d_grad

        strategy.step_pre_backward(scene.splats, optimizers, strategy_state, step, info)

        radii = info.get("radii")
        if radii is not None:
            if effective_packed and info.get("gaussian_ids") is not None:
                vis = jnp.zeros((n,), dtype=jnp.bool_).at[info["gaussian_ids"]].set(True)
            else:
                vis = jnp.any(jnp.all(radii > 0, axis=-1), axis=0)
        else:
            vis = jnp.ones((n,), dtype=jnp.bool_)

        for name, opt in optimizers.items():
            opt.step(visibility=vis, grads=p_grads[name])

        if bil_opt is not None and b_grads is not None:
            bil_opt.update(bil_grids, b_grads)

        if isinstance(strategy, MCMCStrategy):
            strategy.step_post_backward(
                scene.splats,
                optimizers,
                strategy_state,
                step,
                info,
                lr=optimizers["means"].param_groups[0]["lr"],
                scene=scene,
            )
        else:
            strategy.step_post_backward(
                scene.splats,
                optimizers,
                strategy_state,
                step,
                info,
                packed=effective_packed,
                scene=scene,
            )

        last_loss = float(loss)
        if (step + 1) % max(cfg.log_every, 1) == 0 or step == 0 or step == cfg.max_steps - 1:
            pred_clip = jnp.clip(pred, 0.0, 1.0)
            mse = float(jnp.mean((pred_clip - target_rgb) ** 2))
            last_psnr = -10.0 * math.log10(max(mse, 1e-10))
            last_ssim = float(
                1.0
                - ssim_loss(
                    jnp.moveaxis(pred_clip, -1, 1),
                    jnp.moveaxis(target_rgb, -1, 1),
                )
            )
            print(
                f"Step {step + 1:5d}/{cfg.max_steps} | N={scene.num_gaussians():7d} | "
                f"Loss={last_loss:.4f} | PSNR={last_psnr:.2f} dB | SSIM={last_ssim:.4f}"
            )

    elapsed = time.perf_counter() - t0
    if cfg.save_ply or cfg.compress_png:
        cfg.result_dir.mkdir(parents=True, exist_ok=True)
        splats_np = {k: v.get_value() for k, v in scene.splats.items()}
        if cfg.save_ply:
            export_splats(
                means=splats_np["means"],
                scales=splats_np["scales"],
                quats=splats_np["quats"],
                opacities=splats_np["opacities"],
                sh0=splats_np["sh0"],
                shN=splats_np["shN"],
                format="ply",
                save_to=str(cfg.result_dir / "splats.ply"),
            )
        if cfg.compress_png:
            PngCompression().compress(str(cfg.result_dir / "compressed"), splats_np)

    print(f"Done in {elapsed:.2f}s | Final N={scene.num_gaussians()} | PSNR={last_psnr:.2f} dB")
    return {
        "loss": last_loss,
        "psnr": last_psnr,
        "ssim": last_ssim,
        "num_gaussians": float(scene.num_gaussians()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="3DGS / 3DGUT trainer in JAX + Flax NNX.")
    parser.add_argument("--data_type", choices=["colmap", "ncore"], default="colmap")
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--images", type=str, default="images")
    parser.add_argument("--resolution", type=int, default=4)
    parser.add_argument("--data_factor", type=float, default=1.0)
    parser.add_argument("--ncore_camera_ids", nargs="*", default=[])
    parser.add_argument("--ncore_lidar_ids", nargs="*", default=[])
    parser.add_argument("--ncore_seek_offset_sec", type=float, default=None)
    parser.add_argument("--ncore_duration_sec", type=float, default=None)
    parser.add_argument("--ncore_max_lidar_points", type=int, default=500_000)
    parser.add_argument("--ncore_normalize_world_space", action="store_true")
    parser.add_argument("--ncore_rolling_shutter", action="store_true")
    parser.add_argument("--result_dir", type=Path, default=Path("results/simple_trainer"))
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--sh_degree", type=int, default=3)
    parser.add_argument("--strategy", choices=["default", "mcmc"], default="default")
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--absgrad", action="store_true")
    parser.add_argument("--antialiased", action="store_true")
    parser.add_argument("--with_ut", action="store_true")
    parser.add_argument("--with_eval3d", action="store_true")
    parser.add_argument("--use_bilateral_grid", action="store_true")
    parser.add_argument("--compress_png", action="store_true")
    parser.add_argument("--save_ply", action="store_true")
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_training(Config(**vars(args)))


if __name__ == "__main__":
    main()
