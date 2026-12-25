# SPDX-FileCopyrightText: Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""3DGS & 3DGUT multi-view trainer in JAX + Flax NNX (port of gsplat simple_trainer.py).

Supports:
- Full-model COLMAP datasets via :class:`splatax.data.ColmapParser` /
  :class:`splatax.data.ColmapDataset` (``--data_type colmap --data_dir ...``),
  NVIDIA NCore v4 captures (``--data_type ncore --data_dir /path/to/sequence.json``),
  OR a built-in synthetic multi-view scene when ``--data_dir`` is omitted.
- ``DefaultStrategy`` and ``MCMCStrategy`` with ``SelectiveAdam`` and
  exponential ``means_lr`` decay (``--means_lr_final``).
- 3DGS and 3DGUT (``--method 3dgut``), which NCore cameras with lens distortion or a
  rolling shutter always use.
- Optional per-view 3D Bilateral Grid (``--use_bilateral_grid``) via
  :class:`splatax.nn.BilateralGrid`.
- Optional Orbax checkpoint save/resume (``--checkpoint_dir`` / ``--resume_from``),
  PNG compression, and ``.ply`` saving.

Usage:
    uv run python examples/simple_trainer.py --max_steps 100
    uv run python examples/simple_trainer.py --data_dir data/garden --strategy mcmc --normalize --max_steps 30000
    uv run python examples/simple_trainer.py --data_type ncore --data_dir seq.json --ncore_camera_ids camera_front
    uv run python examples/simple_trainer.py --method 3dgut --use_bilateral_grid
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass, field
from functools import partial
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from splatax import ActivatedGaussians, Cameras, Gaussians, RenderConfig, render
from splatax.cameras import ShutterType
from splatax.data import (
    DEFAULT_NUM_WORKERS,
    ColmapDataset,
    ColmapParser,
    Frame,
    NCoreDataset,
    NCoreParser,
    close_dataloader_iterator,
    make_u8_to_f32_transfer,
    parse_cache_images_arg,
    prefetch_to_device,
)
from splatax.densify import DefaultStrategy, MCMCStrategy
from splatax.io import save, save_png
from splatax.losses import fused_l1_ssim_loss, opacity_reg_loss, scale_reg_loss
from splatax.metrics import ssim
from splatax.nn import BilateralGrid
from splatax.optim import SelectiveAdam, exponential_lr_decay
from splatax.train import (
    create_splats_from_points,
    load_checkpoint as load_orbax_checkpoint,
    save_checkpoint as save_orbax_checkpoint,
)
from splatax.train._checkpoint import _restore_optax_adam_state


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
    means_lr_final: float | None = 1.6e-6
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
    absgrad: bool = False
    antialiased: bool = False
    method: Literal["3dgs", "3dgut"] = "3dgs"
    deterministic: bool = False
    use_bilateral_grid: bool = False
    bilateral_grid_tv_weight: float = 10.0
    compress_png: bool = False
    save_ply: bool = False
    log_every: int = 25
    seed: int = 42
    cache_images: bool | Literal["auto"] = False
    num_workers: int = DEFAULT_NUM_WORKERS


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
    gt = ActivatedGaussians(gt_means, gt_quats, gt_scales, gt_opas)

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
        cameras = Cameras(vm[None], K[None], width, height)
        views.append((cameras, render(gt, cameras, colors=gt_colors).rgb, None))

    init_pts = gt_means + jax.random.normal(k1, gt_means.shape) * 0.15
    init_rgb = jnp.full((num_gt_splats, 3), 0.5, dtype=jnp.float32)
    return views, init_pts, init_rgb, 3.2


def _load_dataset(cfg: Config):
    if cfg.data_dir is None:
        views, pts, cols, scale = _make_synthetic_dataset(seed=cfg.seed)
        return views, [], None, None, None, None, pts, cols, scale

    if cfg.data_type == "ncore":
        if cfg.cache_images is not False:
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
        cam_data = [parser.cameras[cid] for cid in parser.camera_ids]
        if not cfg.ncore_rolling_shutter:
            cam_data = [cameras.replace(shutter=ShutterType.GLOBAL) for cameras in cam_data]
        pts = jnp.asarray(parser.points, dtype=jnp.float32)
        cols = jnp.asarray(parser.points_rgb, dtype=jnp.float32) / 255.0
        scene_scale = max(parser.scene_scale * 1.1, 1.0)
        return None, [], None, None, trainset, cam_data, pts, cols, scene_scale

    colmap_parser = ColmapParser(
        cfg.data_dir,
        factor=max(int(cfg.resolution), 1),
        normalize=cfg.normalize,
        test_every=max(int(cfg.test_every), 1),
        images_dir=None if cfg.images == "images" else cfg.images,
    )
    use_split = cfg.test_every > 0 and len(colmap_parser.image_names) > 1
    colmap_trainset = ColmapDataset(colmap_parser, split="train" if use_split else "all")
    train_frames = colmap_trainset.to_frames(load_depths=False)
    val_frames: list[Frame] = (
        ColmapDataset(colmap_parser, split="val").to_frames(load_depths=False) if use_split else []
    )
    colmap_cameras = [
        (
            f.camera.to_cameras(),
            jnp.asarray(f.mask[None], dtype=jnp.bool_) if f.mask is not None else None,
        )
        for f in train_frames
    ]
    pts = jnp.asarray(colmap_parser.points, dtype=jnp.float32)
    cols = jnp.asarray(colmap_parser.points_rgb, dtype=jnp.float32) / 255.0
    # As in gsplat. ColmapParser gives cameras that share one position an extent of 1e-6.
    extent = float(colmap_parser.scene_scale)
    scene_scale = 1.1 * extent if extent > 1e-6 else 1.0
    return None, val_frames, colmap_trainset, colmap_cameras, None, None, pts, cols, scene_scale


# Names of the trained parameters in :class:`splatax.Gaussians`
_FIELDS = {
    "means": "means",
    "quats": "quats",
    "scales": "log_scales",
    "opacities": "logit_opacities",
    "sh0": "sh0",
    "shN": "shN",
}


def _gaussians(splats) -> Gaussians:
    return Gaussians(**{field: splats[name].get_value() for name, field in _FIELDS.items()})


def _render_config(cfg: Config, cameras: Cameras, sh_degree: int, **settings) -> RenderConfig:
    # Lens distortion and rolling shutters need 3DGUT.
    method = cfg.method if cameras.is_plain_pinhole else "3dgut"
    return RenderConfig(
        method=method,
        sh_degree=sh_degree,
        antialiased=cfg.antialiased and method == "3dgs",
        **settings,
    )


def run_training(cfg: Config) -> dict[str, float]:
    if cfg.deterministic and cfg.use_bilateral_grid:
        # The bilateral grid's backward scatter-adds every pixel's gradient into its cells.
        raise ValueError("--deterministic does not support --use_bilateral_grid")
    (
        views,
        val_frames,
        colmap_trainset,
        colmap_cameras,
        ncore_trainset,
        ncore_cam_data,
        init_pts,
        init_rgb,
        scene_scale,
    ) = _load_dataset(cfg)
    if ncore_trainset is not None:
        num_views = len(ncore_trainset)
    elif colmap_trainset is not None:
        num_views = len(colmap_trainset)
    else:
        assert views is not None
        num_views = len(views)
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
        else DefaultStrategy(
            absgrad=cfg.absgrad, grow_grad2d=0.0006 if cfg.absgrad else 0.0002, verbose=False
        )
    )
    strategy.check_sanity(scene.splats, optimizers)
    strategy_state = (
        strategy.initialize_state()
        if isinstance(strategy, MCMCStrategy)
        else strategy.initialize_state(scene_scale=scene_scale)
    )

    bil_grids = BilateralGrid(num_views=num_views) if cfg.use_bilateral_grid else None
    bil_opt = nnx.Optimizer(bil_grids, optax.adam(2e-3), wrt=nnx.Param) if bil_grids else None
    bil_graphdef = nnx.graphdef(bil_grids) if bil_grids is not None else None

    normalize = cfg.ncore_normalize_world_space if cfg.data_type == "ncore" else cfg.normalize
    start_step = 0
    if cfg.resume_from is not None:
        loaded = load_orbax_checkpoint(cfg.resume_from)
        saved_strategy = loaded["metadata"].get("strategy")
        if saved_strategy is not None and saved_strategy != cfg.strategy:
            raise ValueError(
                f"Checkpoint strategy {saved_strategy!r} does not match {cfg.strategy!r}"
            )
        saved_normalize = loaded["metadata"].get("normalize")
        if saved_normalize is not None and saved_normalize != normalize:
            raise ValueError(
                f"The checkpoint was trained with normalize={saved_normalize}, this run has "
                f"normalize={normalize}, so its cameras are in another coordinate frame"
            )
        for name, arr in loaded["splats"].items():
            if name in scene.splats:
                scene.splats[name].set_value(jnp.asarray(arr, dtype=jnp.float32))
        scene.resize_trivial_topology(loaded["num_gaussians"])
        for name, opt in optimizers.items():
            if name in loaded["opt_lrs"]:
                opt.param_groups[0]["lr"] = float(loaded["opt_lrs"][name])
            if name in loaded["opt_exp_avg"] and name in scene.splats:
                p = opt.param_groups[0]["params"][0]
                opt.state[opt._param_key(p)] = {
                    "step": jnp.float32(loaded["opt_steps"].get(name, loaded["step"] + 1)),
                    "exp_avg": jnp.asarray(loaded["opt_exp_avg"][name], dtype=jnp.float32),
                    "exp_avg_sq": jnp.asarray(loaded["opt_exp_avg_sq"][name], dtype=jnp.float32),
                }
        if loaded.get("strategy_state"):
            strategy_state.update(loaded["strategy_state"])
        # The learning rate of the positions goes on with the same scale as the strategy.
        scene_scale = loaded["metadata"].get(
            "scene_scale", strategy_state.get("scene_scale", scene_scale)
        )
        start_step = int(loaded["step"]) + 1
        aux_loaded = loaded.get("aux") or {}
        if bil_grids is not None and "bilateral_grid" in aux_loaded:
            grid_state = aux_loaded["bilateral_grid"]
            bil_grids.grids.set_value(jnp.asarray(grid_state["params"]["grids"], dtype=jnp.float32))
            if bil_opt is not None and "opt_leaves" in grid_state:
                nnx.update(
                    bil_opt, _restore_optax_adam_state(nnx.state(bil_opt), grid_state["opt_leaves"])
                )
        print(
            f"Resumed Orbax checkpoint from {cfg.resume_from} "
            f"(start_step={start_step}, N={scene.num_gaussians()})"
        )

    u8_to_f32 = make_u8_to_f32_transfer() if (colmap_trainset is not None or val_frames) else None
    colmap_iter = None
    if colmap_trainset is not None and cfg.max_steps > start_step:
        colmap_loader = colmap_trainset.to_grain_dataloader(
            shuffle=True,
            seed=cfg.seed,
            steps=cfg.max_steps,
            start_step=start_step,
            cache_images=cfg.cache_images,
            pin_memory=True,
            worker_count=cfg.num_workers,
            include_metadata=False,
        )
        colmap_iter = iter(colmap_loader)
        colmap_iter.start_prefetch()
        colmap_items = prefetch_to_device(colmap_iter)

    t0 = time.perf_counter()
    last_loss = 0.0
    last_psnr = 0.0
    last_ssim = 0.0
    completed_loader = False
    max_intersections = None

    @partial(jax.jit, static_argnames=("config",))
    def _value_and_grad(
        gaussians, perturbation, grids, cameras, target_rgb, view, mask, *, config: RenderConfig
    ):
        def _loss_fn(gaussians, perturbation, grids):
            out = render(gaussians, cameras, config, means2d_perturbation=perturbation)
            pred, target = out.rgb, target_rgb
            loss = jnp.zeros((), dtype=jnp.float32)
            if grids is not None:
                grid = nnx.merge(bil_graphdef, grids)
                pred = grid(pred, view)
                loss = cfg.bilateral_grid_tv_weight * grid.tv_loss()
            if mask is not None:
                pred = jnp.where(mask[..., None], pred, 0.0)
                target = jnp.where(mask[..., None], target, 0.0)
            loss = loss + fused_l1_ssim_loss(pred, target, ssim_lambda=cfg.ssim_lambda)
            if cfg.opacity_reg > 0.0:
                loss = loss + cfg.opacity_reg * opacity_reg_loss(gaussians.logit_opacities)
            if cfg.scale_reg > 0.0:
                loss = loss + cfg.scale_reg * scale_reg_loss(gaussians.log_scales)
            return loss, (pred, out.info.radii, (out.required_intersections, out.overflow))

        return jax.value_and_grad(_loss_fn, argnums=(0, 1, 2), has_aux=True)(
            gaussians, perturbation, grids
        )

    try:
        for step in range(start_step, cfg.max_steps):
            if cfg.means_lr_final is not None:
                optimizers["means"].param_groups[0]["lr"] = exponential_lr_decay(
                    step,
                    cfg.means_lr * scene_scale,
                    cfg.means_lr_final * scene_scale,
                    cfg.max_steps,
                )

            if ncore_trainset is not None:
                assert ncore_cam_data is not None
                view_idx = step % num_views
                sample = ncore_trainset[view_idx]
                cameras = ncore_cam_data[sample["camera_idx"]].replace(
                    viewmats=jnp.asarray(sample["viewmat"][None], dtype=jnp.float32)
                )
                if cameras.shutter != ShutterType.GLOBAL:
                    end = jnp.asarray(sample["viewmat_end"][None], dtype=jnp.float32)
                    cameras = cameras.replace(viewmats_end=end)
                target_rgb = jnp.asarray(sample["image"][None], dtype=jnp.float32)
                mask = jnp.asarray(sample["mask"][None], dtype=bool) if "mask" in sample else None
            elif colmap_iter is not None:
                assert colmap_cameras is not None and u8_to_f32 is not None
                view_idx, rgb_u8 = next(colmap_items)
                cameras, mask = colmap_cameras[int(view_idx)]
                target_rgb = u8_to_f32(rgb_u8)
            else:
                assert views is not None
                view_idx = step % num_views
                cameras, target_rgb, mask = views[view_idx]

            n = scene.num_gaussians()
            sh_degree = min(step // max(cfg.sh_degree_interval, 1), cfg.sh_degree)
            gaussians = _gaussians(scene.splats)
            perturbation = jnp.zeros((1, n, 2), dtype=jnp.float32)
            overflow = True
            while overflow:
                config = _render_config(
                    cfg,
                    cameras,
                    sh_degree,
                    absgrad=cfg.absgrad,
                    deterministic=cfg.deterministic,
                    max_intersections=max_intersections,
                    info=True,
                )
                (loss, (pred, radii, pairs)), (grads, m2d_grad, b_grads) = _value_and_grad(
                    gaussians,
                    perturbation,
                    None if bil_grids is None else nnx.state(bil_grids, nnx.Param),
                    cameras,
                    target_rgb,
                    jnp.array([view_idx], dtype=jnp.int32),
                    mask,
                    config=config,
                )
                required, overflow = (int(value) for value in jax.device_get(pairs))
                if overflow:
                    # A compiled function has a fixed capacity for the (tile, Gaussian) pairs.
                    max_intersections = 1 << (required - 1).bit_length()
            info: dict[str, Any] = {
                "radii": radii,
                "width": cameras.width,
                "height": cameras.height,
                "n_cameras": 1,
                "means2d": perturbation,
                "means2d_absgrad" if cfg.absgrad else "means2d_grad": m2d_grad,
            }

            strategy.step_pre_backward(scene.splats, optimizers, strategy_state, step, info)

            vis = jnp.any(jnp.all(radii > 0, axis=-1), axis=0)
            for name, opt in optimizers.items():
                opt.step(visibility=vis, grads=getattr(grads, _FIELDS[name]))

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
                    scene.splats, optimizers, strategy_state, step, info, scene=scene
                )
            if scene.num_gaussians() != n:
                _value_and_grad.clear_cache()  # each number of Gaussians compiles its own function

            last_loss = float(loss)
            if (
                (step + 1) % max(cfg.log_every, 1) == 0
                or step == start_step
                or step == cfg.max_steps - 1
            ):
                pred_clip = jnp.clip(pred, 0.0, 1.0)
                mse = float(jnp.mean((pred_clip - target_rgb) ** 2))
                last_psnr = -10.0 * math.log10(max(mse, 1e-10))
                last_ssim = float(ssim(pred_clip, target_rgb))
                print(
                    f"Step {step + 1:5d}/{cfg.max_steps} | N={scene.num_gaussians():7d} | "
                    f"Loss={last_loss:.4f} | PSNR={last_psnr:.2f} dB | SSIM={last_ssim:.4f}"
                )
            if cfg.checkpoint_dir is not None and step + 1 in (*cfg.save_steps, cfg.max_steps):
                save_orbax_checkpoint(
                    cfg.checkpoint_dir / f"step_{step + 1:06d}",
                    splats=scene.splats,
                    step=step,
                    optimizers=optimizers,
                    strategy_state=strategy_state,
                    aux_state=(
                        {
                            "bilateral_grid": {
                                "params": {"grids": bil_grids.grids.get_value()},
                                "opt_state": nnx.state(bil_opt),
                            }
                        }
                        if bil_grids is not None and bil_opt is not None
                        else None
                    ),
                    metadata={
                        "sh_degree": cfg.sh_degree,
                        "strategy": cfg.strategy,
                        "normalize": normalize,
                        "scene_scale": scene_scale,
                    },
                )
        if colmap_iter is not None:
            # Exhaust StopIteration so Grain's multiprocessing iterator shuts down cleanly.
            next(colmap_iter, None)
        completed_loader = True
    finally:
        if not completed_loader:
            close_dataloader_iterator(colmap_iter)

    elapsed = time.perf_counter() - t0
    if cfg.save_ply or cfg.compress_png:
        cfg.result_dir.mkdir(parents=True, exist_ok=True)
        if cfg.save_ply:
            save(cfg.result_dir / "splats.ply", _gaussians(scene.splats))
        if cfg.compress_png:
            save_png(cfg.result_dir / "compressed", _gaussians(scene.splats))

    result: dict[str, float] = {
        "loss": last_loss,
        "psnr": last_psnr,
        "ssim": last_ssim,
        "num_gaussians": float(scene.num_gaussians()),
    }

    if val_frames:
        assert u8_to_f32 is not None
        val_psnrs: list[float] = []
        gaussians = _gaussians(scene.splats)
        for f in val_frames:
            cameras, tgt = f.camera.to_cameras(), u8_to_f32(f.load_rgb())
            out = render(gaussians, cameras, _render_config(cfg, cameras, cfg.sh_degree))
            mse_v = float(jnp.mean((jnp.clip(out.rgb, 0.0, 1.0) - tgt) ** 2))
            val_psnrs.append(-10.0 * math.log10(max(mse_v, 1e-10)))
        result["val_psnr"] = float(np.mean(val_psnrs))
        print(f"Val ({len(val_frames)} views) | PSNR={result['val_psnr']:.2f} dB")

    print(f"Done in {elapsed:.2f}s | Final N={scene.num_gaussians()} | PSNR={last_psnr:.2f} dB")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="3DGS / 3DGUT trainer in JAX + Flax NNX.")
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
    parser.add_argument("--resume_from", type=Path, default=None)
    parser.add_argument("--max_steps", type=int, default=200)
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
        "--cap_max",
        type=int,
        default=1_000_000,
        help="Maximum number of Gaussians with --strategy mcmc (default: 1000000)",
    )
    parser.add_argument("--absgrad", action="store_true")
    parser.add_argument("--antialiased", action="store_true")
    parser.add_argument(
        "--method",
        choices=["3dgs", "3dgut"],
        default="3dgs",
        help="NCore cameras with lens distortion or a rolling shutter always use 3dgut",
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
        default="false",
        help="Cache decoded uint8 training images in Host RAM / pinned_host (true/false/auto)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of Grain DataLoader worker processes when streaming from disk (default: 4)",
    )
    args = parser.parse_args()
    if args.strategy == "mcmc":
        # The settings of 3DGS-MCMC. Options given on the command line take precedence.
        parser.set_defaults(init_opacity=0.5, init_scale=0.1, opacity_reg=0.01, scale_reg=0.01)
        args = parser.parse_args()
    cfg_kwargs = vars(args)
    cfg_kwargs["cache_images"] = parse_cache_images_arg(cfg_kwargs["cache_images"])
    run_training(Config(**cfg_kwargs))


if __name__ == "__main__":
    main()
