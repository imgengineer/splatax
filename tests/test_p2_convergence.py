# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""P2.3 multi-step convergence quality regression tests (3DGS, 2DGS, 3DGUT)."""

from __future__ import annotations

import sys
from pathlib import Path

import jax.numpy as jnp
import pytest

from splatax._ops import _cute_available, _pallas_available
from splatax.io_manager import ColmapDataset, ColmapParser
from splatax.training import TrainConfig, Trainer, create_splats_from_points, train

_BENCH_DIR = Path(__file__).resolve().parents[1] / "examples" / "benchmarks"
if str(_BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(_BENCH_DIR))

import bench_dataset  # noqa: E402

pytestmark = [
    pytest.mark.gpu,
    pytest.mark.skipif(
        not (_pallas_available() or _cute_available()),
        reason="GPU backend required for convergence tests",
    ),
]


@pytest.mark.parametrize(
    "mode,strategy,min_psnr,min_ssim,extra_cfg",
    [
        ("3dgs", "default", 23.0, 0.85, {"use_bucketing": True}),
        ("3dgs", "mcmc", 23.0, 0.85, {"use_bucketing": True, "cap_max": 256}),
        (
            "2dgs",
            "default",
            21.0,
            0.78,
            {"use_bucketing": True, "normal_loss_weight": 0.02, "dist_loss_weight": 0.005},
        ),
        ("3dgut", "mcmc", 22.0, 0.82, {"use_bucketing": True, "cap_max": 256}),
    ],
)
def test_multiview_convergence_quality(
    tmp_path: Path,
    mode: str,
    strategy: str,
    min_psnr: float,
    min_ssim: float,
    extra_cfg: dict,
):
    """Verify real multi-step optimization converges on held-out novel views."""
    syn_dir = bench_dataset.build_synthetic_colmap_scene(
        tmp_path / f"scene_{mode}_{strategy}",
        num_views=12,
        width=64,
        height=64,
        num_gt_splats=80,
        seed=42,
    )
    parser = ColmapParser(syn_dir, factor=1, normalize=False, test_every=4)
    train_frames = ColmapDataset(parser, split="train").to_frames()
    val_frames = ColmapDataset(parser, split="val").to_frames()
    pts = jnp.asarray(parser.points, dtype=jnp.float32)
    cols = jnp.asarray(parser.points_rgb, dtype=jnp.float32) / 255.0

    cfg = TrainConfig(
        max_steps=200,
        sh_degree=1,
        sh_degree_interval=50,
        init_opacity=0.6,
        init_scale=0.6,
        means_lr=2.5e-3,
        means_lr_final=2.5e-4,
        scales_lr=1.5e-2,
        quats_lr=5e-3,
        opacities_lr=5e-2,
        sh0_lr=1.5e-2,
        shN_lr=1.5e-3,
        mode=mode,  # type: ignore[arg-type]
        strategy=strategy,  # type: ignore[arg-type]
        seed=42,
        **extra_cfg,
    )

    # Measure initial (step-0) validation metrics before training
    init_trainer = Trainer(
        create_splats_from_points(
            pts,
            cols,
            sh_degree=cfg.sh_degree,
            init_opacity=cfg.init_opacity,
            init_scale=cfg.init_scale,
        ),
        cfg,
        scene_scale=max(parser.scene_scale, 1.0),
    )
    ev0 = init_trainer.evaluate(val_frames)

    trained = train(
        train_frames,
        pts,
        cols,
        cfg,
        val_frames=val_frames,
        eval_steps=(cfg.max_steps,),
        log_every=0,
    )
    ev1 = trained.last_eval_metrics
    assert ev1 is not None

    assert ev1["psnr"] > ev0["psnr"] + 4.0, (
        f"{mode}/{strategy}: PSNR did not improve ({ev0['psnr']:.2f} -> {ev1['psnr']:.2f})"
    )
    assert ev1["psnr"] >= min_psnr, f"{mode}/{strategy}: PSNR {ev1['psnr']:.2f} < {min_psnr}"
    assert ev1["ssim"] >= min_ssim, f"{mode}/{strategy}: SSIM {ev1['ssim']:.4f} < {min_ssim}"
    assert ev1["lpips"] < ev0["lpips"] * 0.75, (
        f"{mode}/{strategy}: LPIPS did not decrease sufficiently ({ev0['lpips']:.4f} -> {ev1['lpips']:.4f})"
    )
