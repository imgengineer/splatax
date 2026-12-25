# SPDX-FileCopyrightText: Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""2D Gaussian Splatting (2DGS) trainer in JAX + Flax NNX (port of simple_trainer_2dgs.py).

Includes surface normal consistency loss (rendered normals vs depth-derived
surface normals), depth distortion regularization (``distloss=True``), and
``DefaultStrategy(key_for_gradient="gradient_2dgs")`` with ``SelectiveAdam``.
As in gsplat, the two regularizers start after steps 7,000 and 3,000, so a short run needs
``--normal_start_iter`` and ``--dist_start_iter`` to use them.

Usage:
    uv run python examples/simple_trainer_2dgs.py --max_steps 100 --normal_start_iter 50 --dist_start_iter 50
    uv run python examples/simple_trainer_2dgs.py --data_dir data/garden --max_steps 30000
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from splatax._src.rendering.gaussians_2d import rasterization_2dgs
from splatax.data import load_colmap_images, load_colmap_points
from splatax.densify import DefaultStrategy
from splatax.io import export_splats
from splatax.losses import fused_l1_ssim_loss, ssim_loss
from splatax.optim import SelectiveAdam
from splatax.train import create_splats_from_points


@dataclass
class Config2DGS:
    data_dir: Path | None = None
    images: str = "images"
    resolution: int = 4
    result_dir: Path = Path("results/simple_trainer_2dgs")
    max_steps: int = 200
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
    normal_loss: bool = True
    normal_lambda: float = 0.05
    normal_start_iter: int = 7000
    dist_loss: bool = True
    dist_lambda: float = 0.01
    dist_start_iter: int = 3000
    absgrad: bool = False
    save_ply: bool = False
    log_every: int = 25
    seed: int = 42


def _make_synthetic_2dgs_dataset(
    num_views: int = 6,
    width: int = 96,
    height: int = 96,
    num_gt: int = 96,
    seed: int = 7,
):
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    gt_means = jax.random.uniform(k1, (num_gt, 3), minval=-0.7, maxval=0.7)
    gt_quats = jax.random.normal(k2, (num_gt, 4))
    gt_quats = gt_quats / jnp.maximum(jnp.linalg.norm(gt_quats, axis=-1, keepdims=True), 1e-12)
    gt_scales = jax.random.uniform(k3, (num_gt, 3), minval=0.04, maxval=0.10)
    gt_opas = jax.random.uniform(k4, (num_gt,), minval=0.65, maxval=0.95)
    gt_colors = jax.random.uniform(k5, (num_gt, 3), minval=0.15, maxval=0.95)

    focal = 1.0 * float(width)
    K = jnp.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=jnp.float32,
    )
    views = []
    for i in range(num_views):
        az = 2.0 * math.pi * i / num_views
        eye = np.array([3.0 * math.sin(az), 0.3, 3.0 * math.cos(az)], dtype=np.float32)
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
        renders, *_ = rasterization_2dgs(
            gt_means, gt_quats, gt_scales, gt_opas, gt_colors, vm[None], K[None], width, height
        )
        views.append((vm[None], K[None], renders[..., :3], None))

    init_pts = gt_means + jax.random.normal(k1, gt_means.shape) * 0.12
    init_rgb = jnp.full((num_gt, 3), 0.5, dtype=jnp.float32)
    return views, init_pts, init_rgb, 3.0


def run_training_2dgs(cfg: Config2DGS) -> dict[str, float]:
    if cfg.data_dir is None:
        views, init_pts, init_rgb, scene_scale = _make_synthetic_2dgs_dataset(seed=cfg.seed)
    else:
        # The 2DGS rasterizer has no lens distortion. The mask leaves out the pixels of an
        # undistorted image that the original does not show.
        frames = load_colmap_images(
            cfg.data_dir, cfg.images, resolution=cfg.resolution, undistort=True
        )
        pts, cols = load_colmap_points(cfg.data_dir)
        views = [
            (
                jnp.asarray(f.camera.viewmat[None], dtype=jnp.float32),
                jnp.asarray(f.camera.K[None], dtype=jnp.float32),
                f.load_image()[None],
                jnp.asarray(f.mask[None, ..., None]) if f.mask is not None else None,
            )
            for f in frames
        ]
        centers = np.stack([np.asarray(f.camera.center, dtype=np.float32) for f in frames], axis=0)
        extent = float(np.linalg.norm(centers - centers.mean(axis=0), axis=-1).max())
        # As in gsplat. The cameras of a single position have no extent.
        scene_scale = 1.1 * extent if extent > 0.0 else 1.0
        init_pts, init_rgb = jnp.asarray(pts), jnp.asarray(cols)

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
    strategy = DefaultStrategy(
        prune_opa=0.05,  # as in gsplat and the official 2DGS code
        absgrad=cfg.absgrad,
        grow_grad2d=0.0006 if cfg.absgrad else 0.0002,
        key_for_gradient="gradient_2dgs",
        verbose=False,
    )
    strategy.check_sanity(scene.splats, optimizers)
    strategy_state = strategy.initialize_state(scene_scale=scene_scale)

    @partial(jax.jit, static_argnames=("sh_degree", "use_normal", "use_dist", "max_isects"))
    def _value_and_grad(
        params,
        carrier,
        viewmats,
        Ks,
        target_rgb,
        mask,
        *,
        sh_degree: int,
        use_normal: bool,
        use_dist: bool,
        max_isects: int | None,
    ):
        height, width = target_rgb.shape[1:3]

        def _loss_fn(p_dict, c_g2d):
            colors = jnp.concatenate([p_dict["sh0"], p_dict["shN"]], axis=1)
            (
                renders,
                alphas,
                normals,
                surf_normals,
                render_distort,
                _render_median,
                info,
            ) = rasterization_2dgs(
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
                render_mode="RGB+ED",
                packed=False,
                absgrad=cfg.absgrad,
                distloss=use_dist,
                max_isects=max_isects,
                gradient_2dgs_carrier=c_g2d,
            )
            rgb_pred, target = renders[..., :3], target_rgb
            if mask is not None:
                rgb_pred = jnp.where(mask, rgb_pred, 0.0)
                target = jnp.where(mask, target, 0.0)
            loss = fused_l1_ssim_loss(rgb_pred, target, ssim_lambda=cfg.ssim_lambda)
            if use_normal:
                # 2DGS normal consistency. Only alpha is a constant: the gradient also flows through
                # the depth normals.
                n_depth = surf_normals * jax.lax.stop_gradient(alphas)
                n_dot = jnp.sum(normals * n_depth, axis=-1)
                loss = loss + cfg.normal_lambda * jnp.mean(1.0 - n_dot)
            if use_dist and render_distort is not None:
                loss = loss + cfg.dist_lambda * jnp.mean(render_distort)
            isects = (info["max_isects_required"], info["isect_overflow"])
            return loss, (rgb_pred, info["radii"], isects)

        return jax.value_and_grad(_loss_fn, argnums=(0, 1), has_aux=True)(params, carrier)

    t0 = time.perf_counter()
    last_loss = 0.0
    last_psnr = 0.0
    last_ssim = 0.0
    max_isects = None

    for step in range(cfg.max_steps):
        viewmats, Ks, target_rgb, mask = views[step % len(views)]
        n = scene.num_gaussians()

        raw_params = {k: v.get_value() for k, v in scene.splats.items()}
        g2d_carrier = jnp.zeros((1, n, 2), dtype=jnp.float32)
        overflow = True
        while overflow:
            (loss, (rgb_pred, radii, isects)), (p_grads, g2d_grad) = _value_and_grad(
                raw_params,
                g2d_carrier,
                viewmats,
                Ks,
                target_rgb,
                mask,
                sh_degree=min(step // max(cfg.sh_degree_interval, 1), cfg.sh_degree),
                use_normal=cfg.normal_loss and step > cfg.normal_start_iter,
                use_dist=cfg.dist_loss and step > cfg.dist_start_iter,
                max_isects=max_isects,
            )
            required, overflow = (int(value) for value in jax.device_get(isects))
            if overflow:
                # A compiled function has a fixed capacity for the tile-Gaussian intersections.
                max_isects = 1 << (required - 1).bit_length()
        info = {
            "radii": radii,
            "width": target_rgb.shape[2],
            "height": target_rgb.shape[1],
            "n_cameras": 1,
            "gradient_2dgs": g2d_carrier,
            "gradient_2dgs_grad": g2d_grad,
        }

        strategy.step_pre_backward(scene.splats, optimizers, strategy_state, step, info)
        vis = jnp.any(jnp.all(radii > 0, axis=-1), axis=0)
        for name, opt in optimizers.items():
            opt.step(visibility=vis, grads=p_grads[name])
        strategy.step_post_backward(
            scene.splats, optimizers, strategy_state, step, info, packed=False, scene=scene
        )
        if scene.num_gaussians() != n:
            _value_and_grad.clear_cache()  # each number of Gaussians compiles its own function

        last_loss = float(loss)
        if (step + 1) % max(cfg.log_every, 1) == 0 or step == 0 or step == cfg.max_steps - 1:
            rgb_clip = jnp.clip(rgb_pred, 0.0, 1.0)
            mse = float(jnp.mean((rgb_clip - target_rgb) ** 2))
            last_psnr = -10.0 * math.log10(max(mse, 1e-10))
            last_ssim = float(
                1.0
                - ssim_loss(
                    jnp.moveaxis(rgb_clip, -1, 1),
                    jnp.moveaxis(target_rgb, -1, 1),
                )
            )
            print(
                f"2DGS Step {step + 1:5d}/{cfg.max_steps} | N={scene.num_gaussians():7d} | "
                f"Loss={last_loss:.4f} | PSNR={last_psnr:.2f} dB | SSIM={last_ssim:.4f}"
            )

    elapsed = time.perf_counter() - t0
    if cfg.save_ply:
        cfg.result_dir.mkdir(parents=True, exist_ok=True)
        splats_np = {k: v.get_value() for k, v in scene.splats.items()}
        export_splats(
            means=splats_np["means"],
            scales=splats_np["scales"],
            quats=splats_np["quats"],
            opacities=splats_np["opacities"],
            sh0=splats_np["sh0"],
            shN=splats_np["shN"],
            format="ply",
            save_to=str(cfg.result_dir / "splats_2dgs.ply"),
        )
    print(
        f"2DGS done in {elapsed:.2f}s | Final N={scene.num_gaussians()} | PSNR={last_psnr:.2f} dB"
    )
    return {
        "loss": last_loss,
        "psnr": last_psnr,
        "ssim": last_ssim,
        "num_gaussians": float(scene.num_gaussians()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="2DGS trainer in JAX + Flax NNX.")
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--images", type=str, default="images")
    parser.add_argument("--resolution", type=int, default=4)
    parser.add_argument("--result_dir", type=Path, default=Path("results/simple_trainer_2dgs"))
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--sh_degree", type=int, default=3)
    parser.add_argument(
        "--normal_start_iter",
        type=int,
        default=7000,
        help="Step after which the normal consistency loss is used (default: 7000)",
    )
    parser.add_argument(
        "--dist_start_iter",
        type=int,
        default=3000,
        help="Step after which the depth distortion loss is used (default: 3000)",
    )
    parser.add_argument("--absgrad", action="store_true")
    parser.add_argument("--save_ply", action="store_true")
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_training_2dgs(Config2DGS(**vars(args)))


if __name__ == "__main__":
    main()
