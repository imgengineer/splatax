# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Reproducible dataset evaluation benchmark runner (Mip-NeRF 360 / COLMAP / synthetic).

Python counterpart to ``gsplat/examples/benchmarks/{basic,mcmc,basic_2dgs,3dgut/mcmc}.sh``:
trains one or more COLMAP scenes across ``3dgs`` / ``2dgs`` / ``3dgut``, saves Orbax checkpoints,
evaluates validation PSNR / SSIM / LPIPS (and optional color-corrected metrics), and writes
per-scene JSON stats plus an aggregated Markdown summary table.

Usage:
    # Self-contained synthetic smoke test (no external dataset required)
    uv run python examples/benchmarks/bench_dataset.py --synthetic --steps 80

    # Real Mip-NeRF 360 benchmark sweep
    uv run python examples/benchmarks/bench_dataset.py \
        --data-root data/360_v2 --scenes garden bicycle bonsai counter \
        --mode 3dgs --strategy mcmc --steps 30000 --normalize \
        --result-dir results/mipnerf360_mcmc
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
import time
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from PIL import Image

from splatax._src.rendering.gaussians_3d import rasterization
from splatax.data import ColmapDataset, ColmapParser
from splatax.train import TrainConfig, Trainer, create_splats_from_points, train

INDOOR_360_SCENES = {"bonsai", "counter", "kitchen", "room"}
DEFAULT_360_SCENES = ["garden", "bicycle", "stump", "bonsai", "counter", "kitchen", "room"]


def _rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """Convert a 3x3 rotation matrix to COLMAP ``(qw, qx, qy, qz)`` quaternion."""
    tr = float(np.trace(R))
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2.0
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2.0
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s
    else:
        s = math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2.0
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s
    q = np.array([qw, qx, qy, qz], dtype=np.float64)
    return q / max(float(np.linalg.norm(q)), 1e-12)


def build_synthetic_colmap_scene(
    scene_dir: Path,
    *,
    num_views: int = 12,
    width: int = 64,
    height: int = 64,
    num_gt_splats: int = 96,
    seed: int = 0,
) -> Path:
    """Write a complete synthetic COLMAP scene (text sparse + RGB PNGs) for offline benchmarks."""
    (scene_dir / "images").mkdir(parents=True, exist_ok=True)
    sparse = scene_dir / "sparse" / "0"
    sparse.mkdir(parents=True, exist_ok=True)

    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    gt_means = jax.random.uniform(k1, (num_gt_splats, 3), minval=-0.6, maxval=0.6)
    gt_quats = jax.random.normal(k2, (num_gt_splats, 4))
    gt_quats = gt_quats / jnp.maximum(jnp.linalg.norm(gt_quats, axis=-1, keepdims=True), 1e-12)
    gt_scales = jax.random.uniform(k3, (num_gt_splats, 3), minval=0.04, maxval=0.09)
    gt_opas = jax.random.uniform(k4, (num_gt_splats,), minval=0.75, maxval=0.98)
    gt_colors = jax.random.uniform(k5, (num_gt_splats, 3), minval=0.1, maxval=0.95)

    focal = 1.0 * float(width)
    K = jnp.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=jnp.float32,
    )

    (sparse / "cameras.txt").write_text(
        f"# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
        f"1 PINHOLE {width} {height} {focal} {focal} {width / 2.0} {height / 2.0}\n",
        encoding="utf-8",
    )

    img_lines = ["# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME"]
    pts_np = np.asarray(gt_means, dtype=np.float64)
    cols_u8 = np.clip(np.rint(np.asarray(gt_colors) * 255.0), 0, 255).astype(np.uint8)
    tracks: list[list[tuple[int, int]]] = [[] for _ in range(num_gt_splats)]

    for i in range(num_views):
        az = 2.0 * math.pi * i / num_views
        el = 0.2 * math.sin(2.0 * az)
        eye = np.array(
            [2.6 * math.sin(az), 0.35 + el, 2.6 * math.cos(az)],
            dtype=np.float64,
        )
        fwd = -eye / np.linalg.norm(eye)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        c2w = np.eye(4, dtype=np.float64)
        c2w[:3, 0] = right
        c2w[:3, 1] = -up
        c2w[:3, 2] = fwd
        c2w[:3, 3] = eye
        w2c = np.linalg.inv(c2w)
        qvec = _rotmat_to_qvec(w2c[:3, :3])
        tvec = w2c[:3, 3]

        rgb, _, _ = rasterization(
            gt_means,
            gt_quats,
            gt_scales,
            gt_opas,
            gt_colors,
            jnp.asarray(w2c[None], dtype=jnp.float32),
            K[None],
            width,
            height,
            packed=False,
        )
        rgb_u8 = np.clip(np.rint(np.asarray(rgb[0]) * 255.0), 0, 255).astype(np.uint8)
        name = f"frame_{i:04d}.png"
        Image.fromarray(rgb_u8).save(scene_dir / "images" / name)

        img_id = i + 1
        img_lines.append(
            f"{img_id} {qvec[0]:.9f} {qvec[1]:.9f} {qvec[2]:.9f} {qvec[3]:.9f} "
            f"{tvec[0]:.9f} {tvec[1]:.9f} {tvec[2]:.9f} 1 {name}"
        )
        p2d_entries: list[str] = []
        for pid in range(num_gt_splats):
            pc = w2c[:3, :3] @ pts_np[pid] + tvec
            if pc[2] > 0.1:
                u = focal * pc[0] / pc[2] + width / 2.0
                v = focal * pc[1] / pc[2] + height / 2.0
                if 0.0 <= u < width and 0.0 <= v < height:
                    tracks[pid].append((img_id, len(p2d_entries) // 3))
                    p2d_entries.append(f"{u:.3f} {v:.3f} {pid + 1}")
        img_lines.append(" ".join(p2d_entries))

    (sparse / "images.txt").write_text("\n".join(img_lines) + "\n", encoding="utf-8")

    # Perturb initial SfM point positions slightly to simulate realistic SfM initialization
    rng = np.random.default_rng(seed + 100)
    init_pts = pts_np + rng.normal(0.0, 0.06, size=pts_np.shape)
    pt_lines = ["# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[]"]
    for pid in range(num_gt_splats):
        tr_str = " ".join(f"{iid} {pidx}" for iid, pidx in tracks[pid])
        pt_lines.append(
            f"{pid + 1} {init_pts[pid, 0]:.6f} {init_pts[pid, 1]:.6f} {init_pts[pid, 2]:.6f} "
            f"{cols_u8[pid, 0]} {cols_u8[pid, 1]} {cols_u8[pid, 2]} 0.5 {tr_str}"
        )
    (sparse / "points3D.txt").write_text("\n".join(pt_lines) + "\n", encoding="utf-8")
    return scene_dir


def run_scene_benchmark(
    scene_name: str,
    scene_dir: Path,
    result_dir: Path,
    *,
    factor: int,
    normalize: bool,
    test_every: int,
    undistort: bool,
    mode: Literal["3dgs", "2dgs", "3dgut"],
    strategy: Literal["default", "mcmc"],
    steps: int,
    sh_degree: int,
    means_lr_final: float | None,
    pose_opt: bool,
    post_processing: Literal["none", "bilateral_grid", "ppisp"],
    depth_loss: bool,
    eval_color_correct: bool,
    use_bucketing: bool,
    eval_only: bool = False,
    seed: int = 42,
) -> dict[str, Any]:
    """Train (or reload Orbax checkpoint) and evaluate one COLMAP scene."""
    scene_out = result_dir / scene_name
    ckpt_dir = scene_out / "ckpts"
    scene_out.mkdir(parents=True, exist_ok=True)

    parser = ColmapParser(
        scene_dir,
        factor=factor,
        normalize=normalize,
        test_every=test_every,
        undistort=undistort,
    )
    train_frames = ColmapDataset(parser, split="train", load_depths=depth_loss).to_frames()
    val_frames = ColmapDataset(parser, split="val").to_frames()
    if not val_frames:
        val_frames = train_frames[:1]
    points = jnp.asarray(parser.points, dtype=jnp.float32)
    colors = jnp.asarray(parser.points_rgb, dtype=jnp.float32) / 255.0

    cfg = TrainConfig(
        max_steps=steps,
        sh_degree=sh_degree,
        sh_degree_interval=max(1, min(1000, steps // 3)),
        mode=mode,
        strategy=strategy,
        means_lr_final=means_lr_final,
        pose_opt=pose_opt,
        post_processing=post_processing,
        depth_loss=depth_loss,
        eval_color_correct=eval_color_correct,
        use_bucketing=use_bucketing,
        seed=seed,
    )

    final_ckpt = ckpt_dir / f"step_{steps:06d}"
    t0 = time.perf_counter()
    if eval_only:
        scene = create_splats_from_points(points, colors, sh_degree=cfg.sh_degree)
        trainer = Trainer(
            scene,
            cfg,
            scene_scale=max(parser.scene_scale, 1.0),
            num_views=len(train_frames),
            num_cameras=parser.num_cameras,
        )
        trainer.load_checkpoint(final_ckpt)
        train_sec = 0.0
    else:
        trainer = train(
            train_frames,
            points,
            colors,
            cfg,
            val_frames=val_frames,
            checkpoint_dir=ckpt_dir,
            save_steps=(steps,),
            eval_steps=(steps,),
            log_every=max(steps // 4, 1),
        )
        train_sec = time.perf_counter() - t0

    metrics = (
        trainer.last_eval_metrics
        if trainer.last_eval_metrics is not None
        else trainer.evaluate(val_frames)
    )
    summary: dict[str, Any] = {
        "scene": scene_name,
        "mode": mode,
        "strategy": strategy,
        "factor": factor,
        "steps": steps,
        "train_time_s": round(train_sec, 3),
        "num_train_views": len(train_frames),
        "num_val_views": len(val_frames),
        **metrics,
    }
    (scene_out / "stats.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def format_summary_table(rows: list[dict[str, Any]]) -> str:
    header = (
        "| Scene | Mode | Strategy | PSNR ↑ | SSIM ↑ | LPIPS ↓ | #GS | Train (s) | Render (ms) |\n"
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |"
    )
    lines = [header]
    for r in rows:
        lines.append(
            f"| {r['scene']} | `{r['mode']}` | `{r['strategy']}` | "
            f"{r['psnr']:.2f} | {r['ssim']:.4f} | {r['lpips']:.4f} | "
            f"{int(r['num_gaussians'])} | {r['train_time_s']:.1f} | {r['render_time_ms']:.2f} |"
        )
    if len(rows) > 1:
        lines.append(
            f"| **Mean** | — | — | "
            f"**{np.mean([r['psnr'] for r in rows]):.2f}** | "
            f"**{np.mean([r['ssim'] for r in rows]):.4f}** | "
            f"**{np.mean([r['lpips'] for r in rows]):.4f}** | "
            f"**{int(np.mean([r['num_gaussians'] for r in rows]))}** | "
            f"**{np.mean([r['train_time_s'] for r in rows]):.1f}** | "
            f"**{np.mean([r['render_time_ms'] for r in rows]):.2f}** |"
        )
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> list[dict[str, Any]]:
    parser = argparse.ArgumentParser(description="Reproducible dataset benchmark for splatax.")
    parser.add_argument("--data-root", type=Path, default=Path("data/360_v2"))
    parser.add_argument("--scenes", nargs="+", default=DEFAULT_360_SCENES)
    parser.add_argument("--synthetic", action="store_true", help="Run synthetic COLMAP benchmark.")
    parser.add_argument("--result-dir", type=Path, default=Path("results/bench_dataset"))
    parser.add_argument("--factor", type=int, default=0, help="0 = auto (2 indoor / 4 outdoor)")
    parser.add_argument("--test-every", type=int, default=8)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--no-undistort", action="store_true")
    parser.add_argument("--mode", choices=("3dgs", "2dgs", "3dgut"), default="3dgs")
    parser.add_argument("--strategy", choices=("default", "mcmc"), default="default")
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--sh-degree", type=int, default=3)
    parser.add_argument("--means-lr-final", type=float, default=1.6e-6)
    parser.add_argument("--pose-opt", action="store_true")
    parser.add_argument(
        "--post-processing",
        choices=("none", "bilateral_grid", "ppisp"),
        default="none",
    )
    parser.add_argument("--depth-loss", action="store_true")
    parser.add_argument("--eval-color-correct", action="store_true")
    parser.add_argument("--use-bucketing", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rows: list[dict[str, Any]] = []
    if args.synthetic:
        with tempfile.TemporaryDirectory() as td:
            syn_dir = build_synthetic_colmap_scene(Path(td) / "synthetic", seed=args.seed)
            rows.append(
                run_scene_benchmark(
                    "synthetic",
                    syn_dir,
                    args.result_dir,
                    factor=1,
                    normalize=args.normalize,
                    test_every=min(args.test_every, 4),
                    undistort=not args.no_undistort,
                    mode=args.mode,
                    strategy=args.strategy,
                    steps=args.steps,
                    sh_degree=args.sh_degree,
                    means_lr_final=args.means_lr_final,
                    pose_opt=args.pose_opt,
                    post_processing=args.post_processing,
                    depth_loss=args.depth_loss,
                    eval_color_correct=args.eval_color_correct,
                    use_bucketing=args.use_bucketing,
                    eval_only=args.eval_only,
                    seed=args.seed,
                )
            )
    else:
        for scene_name in args.scenes:
            factor = args.factor
            if factor <= 0:
                factor = 2 if scene_name in INDOOR_360_SCENES else 4
            rows.append(
                run_scene_benchmark(
                    scene_name,
                    args.data_root / scene_name,
                    args.result_dir,
                    factor=factor,
                    normalize=args.normalize,
                    test_every=args.test_every,
                    undistort=not args.no_undistort,
                    mode=args.mode,
                    strategy=args.strategy,
                    steps=args.steps,
                    sh_degree=args.sh_degree,
                    means_lr_final=args.means_lr_final,
                    pose_opt=args.pose_opt,
                    post_processing=args.post_processing,
                    depth_loss=args.depth_loss,
                    eval_color_correct=args.eval_color_correct,
                    use_bucketing=args.use_bucketing,
                    eval_only=args.eval_only,
                    seed=args.seed,
                )
            )

    table = format_summary_table(rows)
    print("\n" + table)
    args.result_dir.mkdir(parents=True, exist_ok=True)
    (args.result_dir / "summary.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (args.result_dir / "summary.md").write_text(table + "\n", encoding="utf-8")
    return rows


if __name__ == "__main__":
    main()
