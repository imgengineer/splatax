# SPDX-FileCopyrightText: Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Fit random 3D or 2D Gaussians to a single 2D image using splatax + Optax.

Usage:
    uv run python examples/image_fitting.py --iterations 200 --num_points 5000
    uv run python examples/image_fitting.py --img_path photo.png --model_type 2dgs --save_imgs
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from PIL import Image

from splatax._src.rendering.gaussians_2d import rasterization_2dgs
from splatax._src.rendering.gaussians_3d import rasterization
from splatax.losses import mse_loss


class SimpleTrainer:
    """Trains random Gaussians to fit a single 2D target image."""

    def __init__(
        self,
        gt_image: jax.Array,
        num_points: int = 2000,
        seed: int = 42,
    ) -> None:
        self.gt_image = jnp.asarray(gt_image, dtype=jnp.float32)
        self.num_points = int(num_points)

        fov_x = math.pi / 2.0
        self.H, self.W = int(self.gt_image.shape[0]), int(self.gt_image.shape[1])
        self.focal = 0.5 * float(self.W) / math.tan(0.5 * fov_x)

        self.params = self._init_gaussians(jax.random.PRNGKey(seed))
        self.viewmat = jnp.array(
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 8.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            dtype=jnp.float32,
        )
        self.K = jnp.array(
            [
                [self.focal, 0.0, self.W / 2.0],
                [0.0, self.focal, self.H / 2.0],
                [0.0, 0.0, 1.0],
            ],
            dtype=jnp.float32,
        )

    def _init_gaussians(self, key: jax.Array) -> dict[str, jax.Array]:
        k1, k2, k3, k4, k5, k6 = jax.random.split(key, 6)
        bd = 2.0
        means = bd * (jax.random.uniform(k1, (self.num_points, 3)) - 0.5)
        scales = jax.random.uniform(k2, (self.num_points, 3)) * 0.2
        rgbs = jax.random.uniform(k3, (self.num_points, 3))

        u = jax.random.uniform(k4, (self.num_points, 1))
        v = jax.random.uniform(k5, (self.num_points, 1))
        w = jax.random.uniform(k6, (self.num_points, 1))
        quats = jnp.concatenate(
            [
                jnp.sqrt(1.0 - u) * jnp.sin(2.0 * math.pi * v),
                jnp.sqrt(1.0 - u) * jnp.cos(2.0 * math.pi * v),
                jnp.sqrt(u) * jnp.sin(2.0 * math.pi * w),
                jnp.sqrt(u) * jnp.cos(2.0 * math.pi * w),
            ],
            axis=-1,
        )
        opacities = jnp.ones((self.num_points,), dtype=jnp.float32)
        return {
            "means": means,
            "scales": scales,
            "quats": quats,
            "rgbs": rgbs,
            "opacities": opacities,
        }

    def train(
        self,
        iterations: int = 1000,
        lr: float = 0.01,
        save_imgs: bool = False,
        out_dir: str | Path = "results",
        model_type: Literal["3dgs", "2dgs"] = "3dgs",
        log_every: int = 50,
    ) -> tuple[jax.Array, float]:
        optimizer = optax.adam(lr)
        opt_state = optimizer.init(self.params)
        viewmats = self.viewmat[None]
        Ks = self.K[None]
        W, H = self.W, self.H
        gt = self.gt_image
        rasterize_fn = rasterization if model_type == "3dgs" else rasterization_2dgs

        def _render(params: dict[str, jax.Array]) -> jax.Array:
            quats = params["quats"]
            quats = quats / jnp.maximum(jnp.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)
            out = rasterize_fn(
                params["means"],
                quats,
                jnp.abs(params["scales"]) + 1e-4,
                jax.nn.sigmoid(params["opacities"]),
                jax.nn.sigmoid(params["rgbs"]),
                viewmats,
                Ks,
                W,
                H,
                packed=False,
            )
            return out[0][0]

        def _loss_fn(params: dict[str, jax.Array]):
            out_img = _render(params)
            loss = jnp.mean(mse_loss(out_img, gt))
            return loss, out_img

        @jax.jit
        def _train_step(params, state):
            (loss, out_img), grads = jax.value_and_grad(_loss_fn, has_aux=True)(params)
            updates, new_state = optimizer.update(grads, state, params)
            new_params = optax.apply_updates(params, updates)
            return new_params, new_state, loss, out_img

        frames: list[np.ndarray] = []
        total_time = 0.0
        last_img = jnp.zeros_like(gt)
        last_loss = 0.0

        for step in range(iterations):
            t0 = time.perf_counter()
            self.params, opt_state, loss, out_img = _train_step(self.params, opt_state)
            loss.block_until_ready()
            total_time += time.perf_counter() - t0
            last_img = out_img
            last_loss = float(loss)

            if (step + 1) % max(log_every, 1) == 0 or step == 0 or step == iterations - 1:
                psnr = -10.0 * math.log10(max(last_loss, 1e-10))
                print(
                    f"Iteration {step + 1:4d}/{iterations} | Loss: {last_loss:.6f} | PSNR: {psnr:.2f} dB"
                )
            if save_imgs and step % 5 == 0:
                frames.append(np.clip(np.asarray(out_img) * 255.0, 0, 255).astype(np.uint8))

        if save_imgs and frames:
            out_path = Path(out_dir)
            out_path.mkdir(parents=True, exist_ok=True)
            pil_frames = [Image.fromarray(f) for f in frames]
            pil_frames[0].save(
                out_path / "training.gif",
                save_all=True,
                append_images=pil_frames[1:],
                optimize=False,
                duration=40,
                loop=0,
            )
            Image.fromarray(frames[-1]).save(out_path / "final.png")
            print(f"Saved results to {out_path}")

        print(
            f"Total: {total_time:.3f}s | Per step: {total_time / max(iterations, 1) * 1e3:.2f} ms"
        )
        return last_img, last_loss


def image_path_to_array(image_path: Path) -> jax.Array:
    img = Image.open(image_path).convert("RGB")
    return jnp.asarray(np.asarray(img, dtype=np.float32) / 255.0)


def make_default_target(height: int = 256, width: int = 256) -> jax.Array:
    gt = np.ones((height, width, 3), dtype=np.float32)
    gt[: height // 2, : width // 2, :] = [1.0, 0.0, 0.0]
    gt[height // 2 :, width // 2 :, :] = [0.0, 0.0, 1.0]
    return jnp.asarray(gt)


def main() -> None:
    parser = argparse.ArgumentParser(description="Fit Gaussians to a 2D image with splatax.")
    parser.add_argument("--height", type=int, default=256)
    parser.add_argument("--width", type=int, default=256)
    parser.add_argument("--num_points", type=int, default=10000)
    parser.add_argument("--save_imgs", action="store_true")
    parser.add_argument("--out_dir", type=str, default="results/image_fitting")
    parser.add_argument("--img_path", type=Path, default=None)
    parser.add_argument("--iterations", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.01)
    parser.add_argument("--model_type", choices=["3dgs", "2dgs"], default="3dgs")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    gt_image = (
        image_path_to_array(args.img_path)
        if args.img_path is not None
        else make_default_target(args.height, args.width)
    )
    trainer = SimpleTrainer(gt_image=gt_image, num_points=args.num_points, seed=args.seed)
    trainer.train(
        iterations=args.iterations,
        lr=args.lr,
        save_imgs=args.save_imgs,
        out_dir=args.out_dir,
        model_type=args.model_type,
    )


if __name__ == "__main__":
    main()
