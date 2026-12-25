#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Reproducible Mip-NeRF 360 evaluation suite matching gsplat's eval.html tables.

Runs isolated train and eval subprocesses per scene across:
  1. 3DGS Default (7k & 30k)
  2. Feature Ablation (default, absgrad, antialiased, mcmc 1M/2M/3M, absgrad+aa, mcmc+aa)
  3. 2DGS (No Regularization and Normal Consistency + Distortion Regularization)
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from typing import Any, Literal

SCENES: list[str] = ["bicycle", "bonsai", "counter", "garden", "kitchen", "room", "stump"]
SCENE_FACTORS: dict[str, int] = {
    "bicycle": 4,
    "bonsai": 2,
    "counter": 2,
    "garden": 4,
    "kitchen": 2,
    "room": 2,
    "stump": 4,
}

# Benchmark configurations matching gsplat/docs/source/tests/eval.rst
CONFIGS: dict[str, dict[str, Any]] = {
    "default": {
        "label": "default settings",
        "mode": "3dgs",
        "strategy": "default",
        "eval_steps": [7000, 30000],
        "init_opacity": 0.1,
        "init_scale": 1.0,
        "opacity_reg": 0.0,
        "scale_reg": 0.0,
        "absgrad": False,
        "antialiased": False,
        "grow_grad2d": 0.0002,
        "prune_opa": 0.005,
        "cap_max": 1_000_000,
        "normal_loss_weight": 0.0,
        "normal_start_iter": 0,
        "dist_loss_weight": 0.0,
        "dist_start_iter": 0,
    },
    "absgrad": {
        "label": "absgrad",
        "mode": "3dgs",
        "strategy": "default",
        "eval_steps": [30000],
        "init_opacity": 0.1,
        "init_scale": 1.0,
        "opacity_reg": 0.0,
        "scale_reg": 0.0,
        "absgrad": True,
        "antialiased": False,
        "grow_grad2d": 0.0006,
        "prune_opa": 0.005,
        "cap_max": 1_000_000,
        "normal_loss_weight": 0.0,
        "normal_start_iter": 0,
        "dist_loss_weight": 0.0,
        "dist_start_iter": 0,
    },
    "antialiased": {
        "label": "antialiased",
        "mode": "3dgs",
        "strategy": "default",
        "eval_steps": [30000],
        "init_opacity": 0.1,
        "init_scale": 1.0,
        "opacity_reg": 0.0,
        "scale_reg": 0.0,
        "absgrad": False,
        "antialiased": True,
        "grow_grad2d": 0.0002,
        "prune_opa": 0.005,
        "cap_max": 1_000_000,
        "normal_loss_weight": 0.0,
        "normal_start_iter": 0,
        "dist_loss_weight": 0.0,
        "dist_start_iter": 0,
    },
    "mcmc_1m": {
        "label": "mcmc (1 mill)",
        "mode": "3dgs",
        "strategy": "mcmc",
        "eval_steps": [30000],
        "init_opacity": 0.5,
        "init_scale": 0.1,
        "opacity_reg": 0.01,
        "scale_reg": 0.01,
        "absgrad": False,
        "antialiased": False,
        "grow_grad2d": 0.0002,
        "prune_opa": 0.005,
        "cap_max": 1_000_000,
        "normal_loss_weight": 0.0,
        "normal_start_iter": 0,
        "dist_loss_weight": 0.0,
        "dist_start_iter": 0,
    },
    "mcmc_2m": {
        "label": "mcmc (2 mill)",
        "mode": "3dgs",
        "strategy": "mcmc",
        "eval_steps": [30000],
        "init_opacity": 0.5,
        "init_scale": 0.1,
        "opacity_reg": 0.01,
        "scale_reg": 0.01,
        "absgrad": False,
        "antialiased": False,
        "grow_grad2d": 0.0002,
        "prune_opa": 0.005,
        "cap_max": 2_000_000,
        "normal_loss_weight": 0.0,
        "normal_start_iter": 0,
        "dist_loss_weight": 0.0,
        "dist_start_iter": 0,
    },
    "mcmc_3m": {
        "label": "mcmc (3 mill)",
        "mode": "3dgs",
        "strategy": "mcmc",
        "eval_steps": [30000],
        "init_opacity": 0.5,
        "init_scale": 0.1,
        "opacity_reg": 0.01,
        "scale_reg": 0.01,
        "absgrad": False,
        "antialiased": False,
        "grow_grad2d": 0.0002,
        "prune_opa": 0.005,
        "cap_max": 3_000_000,
        "normal_loss_weight": 0.0,
        "normal_start_iter": 0,
        "dist_loss_weight": 0.0,
        "dist_start_iter": 0,
    },
    "absgrad_antialiased": {
        "label": "absgrad & antialiased",
        "mode": "3dgs",
        "strategy": "default",
        "eval_steps": [30000],
        "init_opacity": 0.1,
        "init_scale": 1.0,
        "opacity_reg": 0.0,
        "scale_reg": 0.0,
        "absgrad": True,
        "antialiased": True,
        "grow_grad2d": 0.0006,
        "prune_opa": 0.005,
        "cap_max": 1_000_000,
        "normal_loss_weight": 0.0,
        "normal_start_iter": 0,
        "dist_loss_weight": 0.0,
        "dist_start_iter": 0,
    },
    "mcmc_antialiased": {
        "label": "mcmc & antialiased",
        "mode": "3dgs",
        "strategy": "mcmc",
        "eval_steps": [30000],
        "init_opacity": 0.5,
        "init_scale": 0.1,
        "opacity_reg": 0.01,
        "scale_reg": 0.01,
        "absgrad": False,
        "antialiased": True,
        "grow_grad2d": 0.0002,
        "prune_opa": 0.005,
        "cap_max": 1_000_000,
        "normal_loss_weight": 0.0,
        "normal_start_iter": 0,
        "dist_loss_weight": 0.0,
        "dist_start_iter": 0,
    },
    "2dgs_noreg": {
        "label": "2DGS (No Regularization)",
        "mode": "2dgs",
        "strategy": "default",
        "eval_steps": [30000],
        "init_opacity": 0.1,
        "init_scale": 1.0,
        "opacity_reg": 0.0,
        "scale_reg": 0.0,
        "absgrad": False,
        "antialiased": False,
        "grow_grad2d": 0.0002,
        "prune_opa": 0.05,
        "cap_max": 1_000_000,
        "normal_loss_weight": 0.0,
        "normal_start_iter": 0,
        "dist_loss_weight": 0.0,
        "dist_start_iter": 0,
    },
    "2dgs_reg": {
        "label": "2DGS (Normal + Distortion Reg)",
        "mode": "2dgs",
        "strategy": "default",
        "eval_steps": [30000],
        "init_opacity": 0.1,
        "init_scale": 1.0,
        "opacity_reg": 0.0,
        "scale_reg": 0.0,
        "absgrad": False,
        "antialiased": False,
        "grow_grad2d": 0.0002,
        "prune_opa": 0.05,
        "cap_max": 1_000_000,
        "normal_loss_weight": 0.05,
        # gsplat's simple_trainer_2dgs.py takes the depth normals from the accumulated depth.
        "normal_loss_depth": "accumulated",
        "normal_start_iter": 7_000,
        "dist_loss_weight": 0.01,
        "dist_start_iter": 3_000,
    },
}

# Reference numbers from gsplat's docs/source/tests/eval.rst
GSPLAT_REF_3DGS: dict[str, dict[str, dict[str, float]]] = {
    "mem_gb": {
        "inria-7k": {
            "bicycle": 7.86,
            "bonsai": 7.61,
            "counter": 6.47,
            "garden": 8.99,
            "kitchen": 8.08,
            "room": 7.88,
            "stump": 7.23,
        },
        "gsplat-7k": {
            "bicycle": 6.10,
            "bonsai": 2.20,
            "counter": 1.93,
            "garden": 7.57,
            "kitchen": 2.89,
            "room": 2.04,
            "stump": 6.25,
        },
        "inria-30k": {
            "bicycle": 11.56,
            "bonsai": 7.70,
            "counter": 6.73,
            "garden": 11.04,
            "kitchen": 8.33,
            "room": 8.50,
            "stump": 8.82,
        },
        "gsplat-30k": {
            "bicycle": 10.58,
            "bonsai": 2.29,
            "counter": 2.23,
            "garden": 9.88,
            "kitchen": 3.17,
            "room": 2.79,
            "stump": 8.10,
        },
    },
    "time_s": {
        "inria-7k": {
            "bicycle": 336,
            "bonsai": 340,
            "counter": 364,
            "garden": 427,
            "kitchen": 436,
            "room": 336,
            "stump": 321,
        },
        "gsplat-7k": {
            "bicycle": 319,
            "bonsai": 299,
            "counter": 318,
            "garden": 415,
            "kitchen": 389,
            "room": 301,
            "stump": 304,
        },
        "inria-30k": {
            "bicycle": 2980,
            "bonsai": 1552,
            "counter": 1725,
            "garden": 3092,
            "kitchen": 2144,
            "room": 1773,
            "stump": 2366,
        },
        "gsplat-30k": {
            "bicycle": 2964,
            "bonsai": 1422,
            "counter": 1621,
            "garden": 3013,
            "kitchen": 2020,
            "room": 1708,
            "stump": 2299,
        },
    },
    "psnr": {
        "inria-7k": {
            "bicycle": 23.59,
            "bonsai": 29.75,
            "counter": 27.21,
            "garden": 26.13,
            "kitchen": 29.02,
            "room": 29.26,
            "stump": 25.64,
        },
        "gsplat-7k": {
            "bicycle": 23.71,
            "bonsai": 29.66,
            "counter": 27.14,
            "garden": 26.30,
            "kitchen": 28.86,
            "room": 29.21,
            "stump": 25.62,
        },
        "inria-30k": {
            "bicycle": 25.19,
            "bonsai": 32.21,
            "counter": 29.02,
            "garden": 27.29,
            "kitchen": 31.07,
            "room": 31.31,
            "stump": 26.56,
        },
        "gsplat-30k": {
            "bicycle": 25.22,
            "bonsai": 32.06,
            "counter": 29.02,
            "garden": 27.32,
            "kitchen": 31.16,
            "room": 31.36,
            "stump": 26.53,
        },
    },
    "ssim": {
        "inria-7k": {
            "bicycle": 0.662,
            "bonsai": 0.921,
            "counter": 0.877,
            "garden": 0.824,
            "kitchen": 0.902,
            "room": 0.893,
            "stump": 0.721,
        },
        "gsplat-7k": {
            "bicycle": 0.668,
            "bonsai": 0.922,
            "counter": 0.878,
            "garden": 0.833,
            "kitchen": 0.902,
            "room": 0.893,
            "stump": 0.720,
        },
        "inria-30k": {
            "bicycle": 0.763,
            "bonsai": 0.941,
            "counter": 0.906,
            "garden": 0.863,
            "kitchen": 0.925,
            "room": 0.918,
            "stump": 0.771,
        },
        "gsplat-30k": {
            "bicycle": 0.764,
            "bonsai": 0.941,
            "counter": 0.907,
            "garden": 0.865,
            "kitchen": 0.926,
            "room": 0.918,
            "stump": 0.768,
        },
    },
    "lpips": {
        "inria-7k": {
            "bicycle": 0.329,
            "bonsai": 0.164,
            "counter": 0.207,
            "garden": 0.130,
            "kitchen": 0.125,
            "room": 0.219,
            "stump": 0.254,
        },
        "gsplat-7k": {
            "bicycle": 0.324,
            "bonsai": 0.162,
            "counter": 0.206,
            "garden": 0.123,
            "kitchen": 0.127,
            "room": 0.217,
            "stump": 0.253,
        },
        "inria-30k": {
            "bicycle": 0.177,
            "bonsai": 0.133,
            "counter": 0.157,
            "garden": 0.078,
            "kitchen": 0.096,
            "room": 0.168,
            "stump": 0.155,
        },
        "gsplat-30k": {
            "bicycle": 0.172,
            "bonsai": 0.132,
            "counter": 0.154,
            "garden": 0.075,
            "kitchen": 0.094,
            "room": 0.164,
            "stump": 0.153,
        },
    },
    "num_gs_m": {
        "inria-7k": {
            "bicycle": 3.57,
            "bonsai": 1.16,
            "counter": 1.01,
            "garden": 4.33,
            "kitchen": 1.63,
            "room": 1.11,
            "stump": 3.75,
        },
        "gsplat-7k": {
            "bicycle": 3.62,
            "bonsai": 1.17,
            "counter": 1.02,
            "garden": 4.48,
            "kitchen": 1.63,
            "room": 1.11,
            "stump": 3.71,
        },
        "inria-30k": {
            "bicycle": 6.06,
            "bonsai": 1.24,
            "counter": 1.19,
            "garden": 5.71,
            "kitchen": 1.78,
            "room": 1.55,
            "stump": 4.82,
        },
        "gsplat-30k": {
            "bicycle": 6.26,
            "bonsai": 1.25,
            "counter": 1.21,
            "garden": 5.84,
            "kitchen": 1.79,
            "room": 1.59,
            "stump": 4.81,
        },
    },
}

GSPLAT_REF_ABLATION: dict[str, dict[str, float]] = {
    "default": {
        "psnr": 29.00,
        "ssim": 0.87,
        "lpips": 0.14,
        "num_gs": 3237318,
        "mem_gb": 5.62,
        "time_min": 19.39,
    },
    "absgrad": {
        "psnr": 29.11,
        "ssim": 0.88,
        "lpips": 0.12,
        "num_gs": 2465986,
        "mem_gb": 4.40,
        "time_min": 18.10,
    },
    "antialiased": {
        "psnr": 29.03,
        "ssim": 0.87,
        "lpips": 0.14,
        "num_gs": 3377807,
        "mem_gb": 5.87,
        "time_min": 19.52,
    },
    "mcmc_1m": {
        "psnr": 29.18,
        "ssim": 0.87,
        "lpips": 0.14,
        "num_gs": 1000000,
        "mem_gb": 1.98,
        "time_min": 15.42,
    },
    "mcmc_2m": {
        "psnr": 29.53,
        "ssim": 0.88,
        "lpips": 0.13,
        "num_gs": 2000000,
        "mem_gb": 3.43,
        "time_min": 21.79,
    },
    "mcmc_3m": {
        "psnr": 29.65,
        "ssim": 0.89,
        "lpips": 0.12,
        "num_gs": 3000000,
        "mem_gb": 4.99,
        "time_min": 27.63,
    },
    "absgrad_antialiased": {
        "psnr": 29.14,
        "ssim": 0.88,
        "lpips": 0.13,
        "num_gs": 2563156,
        "mem_gb": 4.57,
        "time_min": 18.43,
    },
    "mcmc_antialiased": {
        "psnr": 29.23,
        "ssim": 0.87,
        "lpips": 0.14,
        "num_gs": 1000000,
        "mem_gb": 2.00,
        "time_min": 15.75,
    },
}

GSPLAT_REF_2DGS: dict[str, dict[str, dict[str, float]]] = {
    "mem_gb": {
        "inria-30k": {
            "bicycle": 6.74,
            "bonsai": 2.27,
            "counter": 2.06,
            "garden": 4.79,
            "kitchen": 2.25,
            "room": 2.40,
            "stump": 5.58,
        },
        "gsplat-30k": {
            "bicycle": 6.89,
            "bonsai": 2.19,
            "counter": 1.93,
            "garden": 4.48,
            "kitchen": 2.14,
            "room": 2.30,
            "stump": 6.00,
        },
    },
    "time_s": {
        "inria-30k": {
            "bicycle": 1463,
            "bonsai": 1237,
            "counter": 1318,
            "garden": 1298,
            "kitchen": 1422,
            "room": 1314,
            "stump": 1252,
        },
        "gsplat-30k": {
            "bicycle": 1231,
            "bonsai": 788,
            "counter": 803,
            "garden": 985,
            "kitchen": 828,
            "room": 789,
            "stump": 1057,
        },
    },
    "psnr": {
        "inria-30k": {
            "bicycle": 24.92,
            "bonsai": 31.87,
            "counter": 28.78,
            "garden": 26.88,
            "kitchen": 31.08,
            "room": 31.21,
            "stump": 26.36,
        },
        "gsplat-30k": {
            "bicycle": 24.97,
            "bonsai": 31.94,
            "counter": 28.76,
            "garden": 26.95,
            "kitchen": 31.08,
            "room": 31.27,
            "stump": 26.37,
        },
    },
    "ssim": {
        "inria-30k": {
            "bicycle": 0.741,
            "bonsai": 0.937,
            "counter": 0.899,
            "garden": 0.847,
            "kitchen": 0.921,
            "room": 0.914,
            "stump": 0.760,
        },
        "gsplat-30k": {
            "bicycle": 0.764,
            "bonsai": 0.937,
            "counter": 0.899,
            "garden": 0.849,
            "kitchen": 0.921,
            "room": 0.915,
            "stump": 0.761,
        },
    },
    "lpips": {
        "inria-30k": {
            "bicycle": 0.199,
            "bonsai": 0.136,
            "counter": 0.164,
            "garden": 0.093,
            "kitchen": 0.101,
            "room": 0.172,
            "stump": 0.168,
        },
        "gsplat-30k": {
            "bicycle": 0.189,
            "bonsai": 0.134,
            "counter": 0.162,
            "garden": 0.091,
            "kitchen": 0.101,
            "room": 0.169,
            "stump": 0.166,
        },
    },
    "num_gs_m": {
        "inria-30k": {
            "bicycle": 3.97,
            "bonsai": 0.91,
            "counter": 0.72,
            "garden": 2.79,
            "kitchen": 0.85,
            "room": 1.01,
            "stump": 3.27,
        },
        "gsplat-30k": {
            "bicycle": 3.88,
            "bonsai": 0.92,
            "counter": 0.73,
            "garden": 2.49,
            "kitchen": 0.87,
            "room": 1.03,
            "stump": 3.40,
        },
    },
}


def _snapshot_active_splats(trainer: Any, n_active: int, out_path: Path) -> None:
    """Write active [:n_active] splat arrays to .npz without mutating GPU bucket state."""
    import numpy as np
    from flax import nnx

    arrays: dict[str, np.ndarray] = {}
    if trainer._bucket is not None:
        for k, v in trainer._bucket["params"].items():
            arrays[k] = np.asarray(v)[:n_active].copy()
    else:
        for k, v in trainer.scene.splats.items():
            val = v.get_value() if isinstance(v, nnx.Variable) else v
            arrays[k] = np.asarray(val)[:n_active].copy()
    if float(getattr(trainer, "_shn_v_thr", -1.0)) >= 0.0 and "shN" in arrays:
        v_row: np.ndarray | None = None
        if trainer._bucket is not None:
            v_shn = trainer._bucket.get("exp_avg_sqs", {}).get("shN")
            if v_shn is not None:
                v_row = np.asarray(v_shn)[:n_active]
        elif "shN" in trainer.optimizers:
            opt_s = trainer.optimizers["shN"]
            p_s = opt_s.param_groups[0]["params"][0]
            st_s = opt_s.state.get(opt_s._param_key(p_s))
            if st_s is not None and "exp_avg_sq" in st_s:
                v_row = np.asarray(st_s["exp_avg_sq"])[:n_active]
        if v_row is not None:
            arrays["shN"] = np.where(
                v_row > np.float32(trainer._shn_v_thr), arrays["shN"], np.float32(0.0)
            )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out_path, **arrays)


def run_train(
    config_name: str,
    scene_name: str,
    data_root: Path,
    out_dir: Path,
    *,
    max_steps: int = 30_000,
    seed: int = 42,
    cache_images: bool | Literal["auto"] = False,
    num_workers: int = 4,
    prefer_png: bool = True,
    shN_moment_dtype: Literal["float32", "bfloat16", "bfloat16_row", "rmsprop_row"] = "float32",
    shn_active_ratio: float = 1.0,
    shn_active_start_iter: int = 15_000,
    shn_active_update_every: int = 500,
    tile_bwd_keep_ratio: float = 1.0,
    tile_bwd_start_iter: int = 0,
    tile_bwd_stop_iter: int | None = None,
    resolution_schedule: tuple[tuple[int, int], ...] = (),
    bucket_step: int | None = None,
    grow_budget_max: int | None = None,
    post_prune_every: int = 0,
    post_prune_stop_iter: int = 0,
    post_prune_opa: float = 0.015,
    stop_step: int | None = None,
) -> dict[str, Any]:
    """Train one scene; ``stop_step`` ends it early on the unchanged ``max_steps`` schedule."""
    import jax
    import jax.numpy as jnp

    from splatax.data import (
        ColmapDataset,
        ColmapParser,
        close_dataloader_iterator,
        make_u8_to_f32_transfer,
        prefetch_to_device,
    )
    from splatax.densify import DefaultStrategy
    from splatax.train import TrainConfig, Trainer, bucket_capacity, create_splats_from_points

    spec = CONFIGS[config_name]
    factor = SCENE_FACTORS[scene_name]
    scene_dir = data_root / scene_name
    scene_out = out_dir / config_name / scene_name
    scene_out.mkdir(parents=True, exist_ok=True)

    t_load0 = time.perf_counter()
    parser = ColmapParser(
        str(scene_dir), factor=factor, normalize=True, test_every=8, prefer_png=prefer_png
    )
    train_ds = ColmapDataset(parser, split="train")
    val_ds = ColmapDataset(parser, split="val")
    n_train = len(train_ds)
    n_val = len(val_ds)

    train_frames = train_ds.to_frames(load_depths=False)
    train_vms = [jnp.asarray(f.camera.viewmat[None], dtype=jnp.float32) for f in train_frames]
    train_Ks = [jnp.asarray(f.camera.K[None], dtype=jnp.float32) for f in train_frames]
    h, w = int(train_frames[0].camera.height), int(train_frames[0].camera.width)

    loader = train_ds.to_grain_dataloader(
        shuffle=True,
        seed=seed,
        steps=stop_step or max_steps,
        cache_images=cache_images,
        pin_memory=True,
        worker_count=num_workers,
        include_metadata=False,
    )
    data_iter = iter(loader)
    data_iter.start_prefetch()
    u8_to_f32 = make_u8_to_f32_transfer()
    load_s = time.perf_counter() - t_load0

    scene_scale = float(parser.scene_scale) * 1.1
    scene = create_splats_from_points(
        parser.points,
        parser.points_rgb / 255.0,
        sh_degree=3,
        init_opacity=float(spec["init_opacity"]),
        init_scale=float(spec["init_scale"]),
        scene_id=scene_name,
    )
    # Every change of capacity bucket recompiles the CuTe kernels (~2.5 s), so skip the early ones
    # where that leaves the reported peak memory alone. MCMC grows to exactly cap_max: start one
    # bucket below the final one (for 1M/2M/3M that is the bucket holding 85% of cap_max). Starting
    # in the final bucket saves one more change, but then every growth refine reallocates
    # full-capacity arrays and the allocator's peak rises (1.30 -> 1.34 GB on garden at 1M). 3DGS
    # default densification reaches the 2**20 bucket on every scene (smallest measured: absgrad
    # counter, 1.05M), so that floor leaves the final bucket unchanged. 2DGS scenes can end below
    # it (counter: 0.74M) and keep the default.
    if spec["strategy"] == "mcmc":
        bucket_min_size = bucket_capacity(int(0.85 * spec["cap_max"]))
    elif spec["mode"] == "3dgs":
        bucket_min_size = 1 << 20
    else:
        bucket_min_size = 1024
    cfg = TrainConfig(
        max_steps=max_steps,
        sh_degree=3,
        sh_degree_interval=1000,
        init_opacity=float(spec["init_opacity"]),
        init_scale=float(spec["init_scale"]),
        means_lr=1.6e-4,
        means_lr_final=1.6e-6,
        scales_lr=5e-3,
        opacities_lr=5e-2,
        quats_lr=1e-3,
        sh0_lr=2.5e-3,
        shN_lr=2.5e-3 / 20.0,
        shN_moment_dtype=shN_moment_dtype,
        shn_active_ratio=shn_active_ratio,
        shn_active_start_iter=shn_active_start_iter,
        shn_active_update_every=shn_active_update_every,
        resolution_schedule=resolution_schedule,
        tile_bwd_keep_ratio=tile_bwd_keep_ratio,
        tile_bwd_start_iter=tile_bwd_start_iter,
        tile_bwd_stop_iter=tile_bwd_stop_iter,
        ssim_lambda=0.2,
        opacity_reg=float(spec["opacity_reg"]),
        scale_reg=float(spec["scale_reg"]),
        normal_loss_weight=float(spec["normal_loss_weight"]),
        normal_loss_depth=spec.get("normal_loss_depth", "expected"),
        normal_start_iter=int(spec["normal_start_iter"]),
        dist_loss_weight=float(spec["dist_loss_weight"]),
        dist_start_iter=int(spec["dist_start_iter"]),
        strategy=spec["strategy"],
        mode=spec["mode"],
        packed=False,
        absgrad=bool(spec["absgrad"]),
        antialiased=bool(spec["antialiased"]),
        cap_max=int(spec["cap_max"]),
        grow_budget_max=grow_budget_max,
        post_prune_every=post_prune_every,
        post_prune_stop_iter=post_prune_stop_iter,
        post_prune_opa=post_prune_opa,
        seed=seed,
        use_jit=True,
        use_bucketing=True,
        bucket_min_size=bucket_min_size,
        bucket_step=bucket_step,
        adaptive_max_isects=True,
        cache_images=cache_images,
        num_workers=num_workers,
    )
    trainer = Trainer(scene, cfg, scene_scale=scene_scale, num_views=n_train)
    if isinstance(trainer.strategy, DefaultStrategy):
        trainer.strategy.grow_grad2d = float(spec["grow_grad2d"])
        trainer.strategy.prune_opa = float(spec["prune_opa"])

    eval_steps = [s for s in spec["eval_steps"] if s <= max_steps]
    if max_steps not in eval_steps:
        eval_steps.append(max_steps)
    save_targets = {s - 1: s for s in eval_steps}
    checkpoints: dict[str, dict[str, Any]] = {}
    gpu = jax.devices()[0]
    print(
        f"[TRAIN {config_name}/{scene_name}] mode={spec['mode']} strat={spec['strategy']} "
        f"res={w}x{h} init_pts={parser.points.shape[0]} scale={scene_scale:.4f} "
        f"cache={cache_images} workers={num_workers} setup={load_s:.1f}s",
        flush=True,
    )

    t0 = time.perf_counter()
    paused_s = 0.0
    last_res: dict[str, Any] = {}
    completed = False
    try:
        for step, (idx, rgb_u8) in enumerate(prefetch_to_device(data_iter)):
            tgt = u8_to_f32(rgb_u8)
            last_res = trainer.train_step(step, train_vms[idx], train_Ks[idx], tgt, sync_loss=False)

            if step in save_targets:
                target_step = save_targets[step]
                jax.block_until_ready(last_res["loss"])
                elapsed_s = (time.perf_counter() - t0) - paused_s
                peak_mem_gb = float(gpu.memory_stats()["peak_bytes_in_use"]) / (1024**3)
                n_gs = int(last_res["num_gaussians"])
                loss_val = float(last_res["loss"])

                t_save0 = time.perf_counter()
                ckpt_path = scene_out / f"ckpt_{target_step}.npz"
                _snapshot_active_splats(trainer, n_gs, ckpt_path)
                save_dt = time.perf_counter() - t_save0
                paused_s += save_dt

                key = f"{target_step // 1000}k" if target_step % 1000 == 0 else str(target_step)
                checkpoints[key] = {
                    "step": target_step,
                    "train_time_s": elapsed_s,
                    "peak_mem_gb": peak_mem_gb,
                    "num_gs": n_gs,
                    "loss": loss_val,
                    "max_isects_cap": int(trainer._max_isects_cap),
                    "ckpt_path": str(ckpt_path),
                }
                print(
                    f"  [{config_name}/{scene_name} @ {key}] time={elapsed_s:.1f}s "
                    f"mem={peak_mem_gb:.2f}GB #GS={n_gs:,} isect_cap={trainer._max_isects_cap:,} "
                    f"loss={loss_val:.4f}",
                    flush=True,
                )
            elif (step + 1) % 10000 == 0:
                jax.block_until_ready(last_res["loss"])
                elapsed_s = (time.perf_counter() - t0) - paused_s
                peak_mem_gb = float(gpu.memory_stats()["peak_bytes_in_use"]) / (1024**3)
                print(
                    f"  [{config_name}/{scene_name} @ {step + 1:5d}] time={elapsed_s:.1f}s "
                    f"mem={peak_mem_gb:.2f}GB #GS={int(last_res['num_gaussians']):,} "
                    f"loss={float(last_res['loss']):.4f}",
                    flush=True,
                )
        completed = True
    finally:
        if not completed:
            close_dataloader_iterator(data_iter)

    train_stats = {
        "config": config_name,
        "scene": scene_name,
        "mode": spec["mode"],
        "strategy": spec["strategy"],
        "antialiased": bool(spec["antialiased"]),
        "factor": factor,
        "width": w,
        "height": h,
        "n_train": n_train,
        "n_val": n_val,
        "init_pts": int(parser.points.shape[0]),
        "scene_scale": scene_scale,
        "cache_images": cache_images,
        "num_workers": num_workers,
        "prefer_png": prefer_png,
        "shN_moment_dtype": shN_moment_dtype,
        "shn_active_ratio": shn_active_ratio,
        "shn_active_start_iter": shn_active_start_iter,
        "shn_active_update_every": shn_active_update_every,
        "tile_bwd_keep_ratio": tile_bwd_keep_ratio,
        "tile_bwd_start_iter": tile_bwd_start_iter,
        "tile_bwd_stop_iter": tile_bwd_stop_iter,
        "resolution_schedule": [list(pair) for pair in resolution_schedule],
        "bucket_step": bucket_step,
        "grow_budget_max": grow_budget_max,
        "post_prune_every": post_prune_every,
        "post_prune_stop_iter": post_prune_stop_iter,
        "post_prune_opa": post_prune_opa,
        "preload_s": load_s,
        # Training times include compilation; a warm persistent cache removes most of it.
        "compilation_cache_dir": jax.config.jax_compilation_cache_dir,
        "checkpoints": checkpoints,
    }
    (scene_out / "train_stats.json").write_text(json.dumps(train_stats, indent=2))
    return train_stats


def run_eval(
    config_name: str,
    scene_name: str,
    data_root: Path,
    out_dir: Path,
    *,
    keep_ckpts: bool = False,
    lpips_backend: str = "pretrained",
) -> dict[str, Any]:
    import jax
    import jax.numpy as jnp
    import numpy as np

    from splatax._src.rendering.gaussians_2d import rasterization_2dgs
    from splatax._src.rendering.gaussians_3d import rasterization
    from splatax._src.rendering.tiles import _render_with_retry as _render_eval_frame
    from splatax.data import ColmapDataset, ColmapParser
    from splatax.metrics import LPIPS, compute_image_metrics

    scene_out = out_dir / config_name / scene_name
    train_stats = json.loads((scene_out / "train_stats.json").read_text())
    factor = int(train_stats["factor"])
    mode = str(train_stats["mode"])
    rasterize_mode = "antialiased" if train_stats.get("antialiased", False) else "classic"

    lp = LPIPS(net="alex", backend=lpips_backend)  # type: ignore[arg-type]

    parser = ColmapParser(
        str(data_root / scene_name),
        factor=factor,
        normalize=True,
        test_every=8,
        prefer_png=bool(train_stats.get("prefer_png", True)),
    )
    val_ds = ColmapDataset(parser, split="val")
    val_items = [val_ds[i] for i in range(len(val_ds))]
    h0, w0 = int(val_items[0]["image"].shape[0]), int(val_items[0]["image"].shape[1])

    eval_results: dict[str, dict[str, Any]] = {}
    for key, ckpt_info in train_stats["checkpoints"].items():
        ckpt_path = Path(ckpt_info["ckpt_path"])
        data = np.load(ckpt_path)
        means = jnp.asarray(data["means"], dtype=jnp.float32)
        scales = jnp.exp(jnp.asarray(data["scales"], dtype=jnp.float32))
        quats = jnp.asarray(data["quats"], dtype=jnp.float32)
        opacities = jax.nn.sigmoid(jnp.asarray(data["opacities"], dtype=jnp.float32))
        sh0 = jnp.asarray(data["sh0"], dtype=jnp.float32)
        shN = jnp.asarray(data["shN"], dtype=jnp.float32)
        colors = jnp.concatenate([sh0, shN], axis=1)
        n_gs = int(means.shape[0])

        @partial(jax.jit, static_argnames=("max_isects",))
        def _render_fixed(
            vm: jax.Array, K: jax.Array, *, max_isects: int | None
        ) -> tuple[jax.Array, jax.Array, jax.Array]:
            if mode == "2dgs":
                out = rasterization_2dgs(
                    means=means,
                    quats=quats,
                    scales=scales,
                    opacities=opacities,
                    colors=colors,
                    viewmats=vm,
                    Ks=K,
                    width=w0,
                    height=h0,
                    near_plane=0.2,
                    far_plane=200.0,
                    sh_degree=3,
                    render_mode="RGB",
                    packed=False,
                    max_isects=max_isects,
                    _skip_aux_outputs=True,
                )
                meta = out[-1]
                return (
                    jnp.clip(out[0][0, ..., :3], 0.0, 1.0),
                    meta["max_isects_required"],
                    meta["isect_overflow"],
                )
            renders, _, meta = rasterization(
                means=means,
                quats=quats,
                scales=scales,
                opacities=opacities,
                colors=colors,
                viewmats=vm,
                Ks=K,
                width=w0,
                height=h0,
                sh_degree=3,
                packed=False,
                max_isects=max_isects,
                rasterize_mode=rasterize_mode,  # type: ignore[arg-type]
            )
            return (
                jnp.clip(renders[0, ..., :3], 0.0, 1.0),
                meta["max_isects_required"],
                meta["isect_overflow"],
            )

        psnrs: list[float] = []
        ssims: list[float] = []
        lpipss: list[float] = []
        render_ms_total = 0.0
        capacity = None
        for i, item in enumerate(val_items):
            gt = jnp.asarray(item["image"], dtype=jnp.float32)
            vm = jnp.asarray(
                np.linalg.inv(np.asarray(item["camtoworld"], dtype=np.float64)).astype(np.float32)[
                    None
                ]
            )
            K = jnp.asarray(np.asarray(item["K"], dtype=np.float32)[None])
            t_r0 = time.perf_counter()
            pred, capacity = _render_eval_frame(_render_fixed, vm, K, max_isects=capacity)
            jax.block_until_ready(pred)
            if i > 0:
                render_ms_total += (time.perf_counter() - t_r0) * 1000.0
            m = compute_image_metrics(pred, gt, lpips_fn=lp)
            psnrs.append(m["psnr"])
            ssims.append(m["ssim"])
            lpipss.append(m["lpips"])

        avg_psnr = float(np.mean(psnrs))
        avg_ssim = float(np.mean(ssims))
        avg_lpips = float(np.mean(lpipss))
        avg_render_ms = render_ms_total / max(len(val_items) - 1, 1)
        eval_results[key] = {
            "step": ckpt_info["step"],
            "psnr": avg_psnr,
            "ssim": avg_ssim,
            "lpips": avg_lpips,
            "num_gs": n_gs,
            "train_time_s": ckpt_info["train_time_s"],
            "peak_mem_gb": ckpt_info["peak_mem_gb"],
            "render_ms_per_img": avg_render_ms,
            "lpips_backend": lp.backend_name,
        }
        print(
            f"  [EVAL {config_name}/{scene_name} @ {key}] PSNR={avg_psnr:.2f} SSIM={avg_ssim:.3f} "
            f"LPIPS={avg_lpips:.3f} #GS={n_gs / 1e6:.2f}M Mem={ckpt_info['peak_mem_gb']:.2f}GB "
            f"Time={ckpt_info['train_time_s']:.1f}s ({avg_render_ms:.2f} ms/img)",
            flush=True,
        )
        if not keep_ckpts and ckpt_path.exists():
            ckpt_path.unlink()

    merged = {**train_stats, "eval": eval_results}
    (scene_out / "stats.json").write_text(json.dumps(merged, indent=2))
    return merged


def _load_cfg_stats(
    out_dir: Path, config_name: str, scenes: list[str]
) -> dict[str, dict[str, Any]]:
    res: dict[str, dict[str, Any]] = {}
    for s in scenes:
        p = out_dir / config_name / s / "stats.json"
        if p.exists():
            res[s] = json.loads(p.read_text())
    return res


def format_report(out_dir: Path, scenes: list[str]) -> str:
    lines: list[str] = []

    def _avg_ref(d: dict[str, float], keys: list[str]) -> float:
        return sum(d[k] for k in keys) / len(keys)

    def _fmt_mmss(sec: float) -> str:
        s = round(sec)
        return f"{s // 60}m{s % 60:02d}s"

    st_def = _load_cfg_stats(out_dir, "default", scenes)
    done_def = [s for s in scenes if s in st_def]
    if done_def:
        lines.append(f"# Table 1: 3DGS Default ({len(done_def)}/{len(scenes)} scenes)")
        lines.append("")
        lines.append(
            "| Method | PSNR | SSIM | LPIPS (alex) | Train Mem (GB) | Train Time | #GS (M) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        for tag in ("inria-7k", "gsplat-7k"):
            t_ref = _avg_ref(GSPLAT_REF_3DGS["time_s"][tag], done_def)
            lines.append(
                f"| {tag} | {_avg_ref(GSPLAT_REF_3DGS['psnr'][tag], done_def):.2f} | "
                f"{_avg_ref(GSPLAT_REF_3DGS['ssim'][tag], done_def):.3f} | "
                f"{_avg_ref(GSPLAT_REF_3DGS['lpips'][tag], done_def):.3f} | "
                f"{_avg_ref(GSPLAT_REF_3DGS['mem_gb'][tag], done_def):.2f} | "
                f"{_fmt_mmss(t_ref)} ({t_ref:.0f}s) | "
                f"{_avg_ref(GSPLAT_REF_3DGS['num_gs_m'][tag], done_def):.2f} |"
            )
        if all("7k" in st_def[s]["eval"] for s in done_def):
            s7 = [st_def[s]["eval"]["7k"] for s in done_def]
            t7 = sum(x["train_time_s"] for x in s7) / len(s7)
            lines.append(
                f"| **splatax-7k** | **{sum(x['psnr'] for x in s7) / len(s7):.2f}** | "
                f"**{sum(x['ssim'] for x in s7) / len(s7):.3f}** | "
                f"**{sum(x['lpips'] for x in s7) / len(s7):.3f}** | "
                f"**{sum(x['peak_mem_gb'] for x in s7) / len(s7):.2f}** | "
                f"**{_fmt_mmss(t7)} ({t7:.1f}s)** | "
                f"**{sum(x['num_gs'] for x in s7) / len(s7) / 1e6:.2f}** |"
            )
        for tag in ("inria-30k", "gsplat-30k"):
            t_ref = _avg_ref(GSPLAT_REF_3DGS["time_s"][tag], done_def)
            lines.append(
                f"| {tag} | {_avg_ref(GSPLAT_REF_3DGS['psnr'][tag], done_def):.2f} | "
                f"{_avg_ref(GSPLAT_REF_3DGS['ssim'][tag], done_def):.3f} | "
                f"{_avg_ref(GSPLAT_REF_3DGS['lpips'][tag], done_def):.3f} | "
                f"{_avg_ref(GSPLAT_REF_3DGS['mem_gb'][tag], done_def):.2f} | "
                f"{_fmt_mmss(t_ref)} ({t_ref:.0f}s) | "
                f"{_avg_ref(GSPLAT_REF_3DGS['num_gs_m'][tag], done_def):.2f} |"
            )
        if all("30k" in st_def[s]["eval"] for s in done_def):
            s30 = [st_def[s]["eval"]["30k"] for s in done_def]
            t30 = sum(x["train_time_s"] for x in s30) / len(s30)
            lines.append(
                f"| **splatax-30k** | **{sum(x['psnr'] for x in s30) / len(s30):.2f}** | "
                f"**{sum(x['ssim'] for x in s30) / len(s30):.3f}** | "
                f"**{sum(x['lpips'] for x in s30) / len(s30):.3f}** | "
                f"**{sum(x['peak_mem_gb'] for x in s30) / len(s30):.2f}** | "
                f"**{_fmt_mmss(t30)} ({t30:.1f}s)** | "
                f"**{sum(x['num_gs'] for x in s30) / len(s30) / 1e6:.2f}** |"
            )

        hdr_scenes = " | ".join(s.capitalize() for s in done_def)
        sep_scenes = " | ".join("---:" for _ in done_def)
        for title, ref_k, stat_k, scale, fmt in (
            ("3DGS Train Mem (GB)", "mem_gb", "peak_mem_gb", 1.0, "{:.2f}"),
            ("3DGS Train Time (s)", "time_s", "train_time_s", 1.0, "{:.1f}"),
            ("3DGS PSNR", "psnr", "psnr", 1.0, "{:.2f}"),
            ("3DGS SSIM", "ssim", "ssim", 1.0, "{:.3f}"),
            ("3DGS LPIPS (alex)", "lpips", "lpips", 1.0, "{:.3f}"),
            ("3DGS Number of GSs (M)", "num_gs_m", "num_gs", 1e-6, "{:.2f}"),
        ):
            lines.extend(
                [
                    "",
                    f"## {title}",
                    "",
                    f"| Method | {hdr_scenes} | Mean |",
                    f"|---|{sep_scenes}|---:|",
                ]
            )
            for ckpt_k, ref_tags in (
                ("7k", ("inria-7k", "gsplat-7k")),
                ("30k", ("inria-30k", "gsplat-30k")),
            ):
                for rt in ref_tags:
                    vals = [GSPLAT_REF_3DGS[ref_k][rt][s] for s in done_def]
                    row = " | ".join(fmt.format(v) for v in vals)
                    lines.append(f"| {rt} | {row} | {fmt.format(sum(vals) / len(vals))} |")
                if all(ckpt_k in st_def[s]["eval"] for s in done_def):
                    vals = [st_def[s]["eval"][ckpt_k][stat_k] * scale for s in done_def]
                    row = " | ".join(fmt.format(v) for v in vals)
                    lines.append(
                        f"| **splatax-{ckpt_k}** | {row} | **{fmt.format(sum(vals) / len(vals))}** |"
                    )

    ablation_keys = [
        "default",
        "absgrad",
        "antialiased",
        "mcmc_1m",
        "mcmc_2m",
        "mcmc_3m",
        "absgrad_antialiased",
        "mcmc_antialiased",
    ]
    lines.extend(["", "# Table 2: Feature Ablation (30k, 7-Scene Mean)", ""])
    lines.append(
        "| Feature | splatax PSNR | gsplat PSNR | splatax SSIM | gsplat SSIM | "
        "splatax LPIPS | gsplat LPIPS | splatax #GS | gsplat #GS | "
        "splatax Mem (GB) | gsplat Mem | splatax Time (min) | gsplat Time (A100 min) |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for ck in ablation_keys:
        st_c = _load_cfg_stats(out_dir, ck, scenes)
        done_c = [s for s in scenes if s in st_c and "30k" in st_c[s]["eval"]]
        ref = GSPLAT_REF_ABLATION[ck]
        if len(done_c) == len(scenes):
            vals = [st_c[s]["eval"]["30k"] for s in done_c]
            lines.append(
                f"| **{CONFIGS[ck]['label']}** | "
                f"**{sum(x['psnr'] for x in vals) / len(vals):.2f}** | {ref['psnr']:.2f} | "
                f"**{sum(x['ssim'] for x in vals) / len(vals):.3f}** | {ref['ssim']:.2f} | "
                f"**{sum(x['lpips'] for x in vals) / len(vals):.3f}** | {ref['lpips']:.2f} | "
                f"**{round(sum(x['num_gs'] for x in vals) / len(vals)):,}** | {int(ref['num_gs']):,} | "
                f"**{sum(x['peak_mem_gb'] for x in vals) / len(vals):.2f}** | {ref['mem_gb']:.2f} | "
                f"**{sum(x['train_time_s'] for x in vals) / len(vals) / 60.0:.2f}** | {ref['time_min']:.2f} |"
            )

    st_2d_nr = _load_cfg_stats(out_dir, "2dgs_noreg", scenes)
    st_2d_rg = _load_cfg_stats(out_dir, "2dgs_reg", scenes)
    done_nr = [s for s in scenes if s in st_2d_nr and "30k" in st_2d_nr[s]["eval"]]
    done_rg = [s for s in scenes if s in st_2d_rg and "30k" in st_2d_rg[s]["eval"]]
    if done_nr or done_rg:
        lines.extend(["", "# Table 3: 2DGS (30k, 7-Scene Mean)", ""])
        lines.append("## No Regularization")
        lines.append("")
        lines.append(
            "| Method | PSNR | SSIM | LPIPS (alex) | Train Mem (GB) | Train Time | #GS (M) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        lines.append(
            "| inria-30k (RTX 4090) | 28.73 | 0.860 | 0.148 | 3.73 | 22m16s (1336s) | 1.93 |"
        )
        lines.append(
            "| gsplat-30k (RTX 4090) | 28.76 | 0.867 | 0.145 | 3.70 | 15m44s (944s) | 1.90 |"
        )
        if done_nr:
            v = [st_2d_nr[s]["eval"]["30k"] for s in done_nr]
            t = sum(x["train_time_s"] for x in v) / len(v)
            lines.append(
                f"| **splatax-30k ({len(done_nr)}/{len(scenes)})** | "
                f"**{sum(x['psnr'] for x in v) / len(v):.2f}** | "
                f"**{sum(x['ssim'] for x in v) / len(v):.3f}** | "
                f"**{sum(x['lpips'] for x in v) / len(v):.3f}** | "
                f"**{sum(x['peak_mem_gb'] for x in v) / len(v):.2f}** | "
                f"**{_fmt_mmss(t)} ({t:.1f}s)** | "
                f"**{sum(x['num_gs'] for x in v) / len(v) / 1e6:.2f}** |"
            )

        lines.extend(["", "## With Normal Consistency and Distortion Regularization", ""])
        lines.append(
            "| Method | PSNR | SSIM | LPIPS (alex) | Train Mem (GB) | Train Time | #GS (M) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|")
        lines.append("| inria-30k (RTX 4090) | 28.05 | 0.848 | 0.186 | 3.76 | 22m06s | - |")
        lines.append("| gsplat-30k (RTX 4090) | 27.80 | 0.842 | 0.169 | 3.61 | 16m44s | - |")
        if done_rg:
            v = [st_2d_rg[s]["eval"]["30k"] for s in done_rg]
            t = sum(x["train_time_s"] for x in v) / len(v)
            lines.append(
                f"| **splatax-30k ({len(done_rg)}/{len(scenes)})** | "
                f"**{sum(x['psnr'] for x in v) / len(v):.2f}** | "
                f"**{sum(x['ssim'] for x in v) / len(v):.3f}** | "
                f"**{sum(x['lpips'] for x in v) / len(v):.3f}** | "
                f"**{sum(x['peak_mem_gb'] for x in v) / len(v):.2f}** | "
                f"**{_fmt_mmss(t)} ({t:.1f}s)** | "
                f"**{sum(x['num_gs'] for x in v) / len(v) / 1e6:.2f}** |"
            )

        if done_nr:
            hdr_scenes = " | ".join(s.capitalize() for s in done_nr)
            sep_scenes = " | ".join("---:" for _ in done_nr)
            for title, ref_k, stat_k, scale, fmt in (
                ("2DGS Train Mem (GB)", "mem_gb", "peak_mem_gb", 1.0, "{:.2f}"),
                ("2DGS Train Time (s)", "time_s", "train_time_s", 1.0, "{:.1f}"),
                ("2DGS PSNR", "psnr", "psnr", 1.0, "{:.2f}"),
                ("2DGS SSIM", "ssim", "ssim", 1.0, "{:.3f}"),
                ("2DGS LPIPS (alex)", "lpips", "lpips", 1.0, "{:.3f}"),
                ("2DGS Number of GSs (M)", "num_gs_m", "num_gs", 1e-6, "{:.2f}"),
            ):
                lines.extend(
                    [
                        "",
                        f"### {title}",
                        "",
                        f"| Method | {hdr_scenes} | Mean |",
                        f"|---|{sep_scenes}|---:|",
                    ]
                )
                for rt in ("inria-30k", "gsplat-30k"):
                    vals = [GSPLAT_REF_2DGS[ref_k][rt][s] for s in done_nr]
                    row = " | ".join(fmt.format(v) for v in vals)
                    lines.append(f"| {rt} | {row} | {fmt.format(sum(vals) / len(vals))} |")
                vals = [st_2d_nr[s]["eval"]["30k"][stat_k] * scale for s in done_nr]
                row = " | ".join(fmt.format(v) for v in vals)
                lines.append(
                    f"| **splatax-30k** | {row} | **{fmt.format(sum(vals) / len(vals))}** |"
                )

    md = "\n".join(lines) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "full_eval_tables.md").write_text(md)
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible Mip-NeRF 360 evaluation suite.")
    ap.add_argument("--mode", choices=["train", "eval", "run-configs", "report"], required=True)
    ap.add_argument("--config", type=str, default="default", choices=list(CONFIGS.keys()))
    ap.add_argument("--configs", nargs="+", default=list(CONFIGS.keys()))
    ap.add_argument("--scene", type=str, default="bonsai", choices=SCENES)
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--data-root", type=Path, default=Path("data/360_v2"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/m360_eval"))
    ap.add_argument("--max-steps", type=int, default=30_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--cache-images",
        nargs="?",
        const="true",
        default="false",
        help="Cache decoded uint8 images in Host RAM / pinned_host (true/false/auto)",
    )
    ap.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of Grain DataLoader worker processes when streaming from disk (default: 4)",
    )
    ap.add_argument(
        "--lpips-backend", choices=["pretrained", "auto", "gabor"], default="pretrained"
    )
    ap.add_argument("--keep-ckpts", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument(
        "--shN-moment-dtype",
        dest="shN_moment_dtype",
        choices=["float32", "bfloat16", "bfloat16_row", "rmsprop_row"],
        default="float32",
        help="shN SelectiveAdam moment storage mode (default: float32)",
    )
    ap.add_argument(
        "--shn-active-ratio",
        type=float,
        default=1.0,
        help="Active higher-order SH fraction via v_row Fisher gating in (0, 1] (default: 1.0)",
    )
    ap.add_argument(
        "--shn-active-start-iter",
        type=int,
        default=15_000,
        help="Iteration to enable v_row Fisher SH gating (default: 15000)",
    )
    ap.add_argument(
        "--shn-active-update-every",
        type=int,
        default=500,
        help="Step interval to refresh the v_row quantile threshold (default: 500)",
    )
    ap.add_argument(
        "--tile-bwd-keep-ratio",
        type=float,
        default=1.0,
        help="Fraction of 16x16 tiles kept in rasterization backward in (0, 1] (default: 1.0)",
    )
    ap.add_argument(
        "--tile-bwd-start-iter",
        type=int,
        default=0,
        help="Iteration to start tile backward sampling (default: 0)",
    )
    ap.add_argument(
        "--tile-bwd-stop-iter",
        type=int,
        default=None,
        help="Exclusive iteration to stop tile backward sampling for full-image cooldown",
    )
    ap.add_argument(
        "--resolution-schedule",
        type=str,
        default="",
        help="Comma-separated 'until_step:factor' box-downsampling schedule, e.g. '4000:4,10000:2'",
    )
    ap.add_argument(
        "--bucket-step",
        type=int,
        help="Fixed capacity increment in Gaussians (e.g. 1048576 for large scenes). "
        "Omit to keep the default geometric buckets.",
    )
    ap.add_argument(
        "--grow-budget-max",
        type=int,
        default=None,
        help="DefaultStrategy quadratic Gaussian budget cap via top-k grad2d (default: disabled)",
    )
    ap.add_argument(
        "--post-prune-every",
        type=int,
        default=0,
        help="Post-densification opacity pruning interval for DefaultStrategy (default: 0)",
    )
    ap.add_argument(
        "--post-prune-stop-iter",
        type=int,
        default=0,
        help="Inclusive stop iteration for post-densification opacity pruning (default: 0)",
    )
    ap.add_argument(
        "--post-prune-opa",
        type=float,
        default=0.015,
        help="Opacity threshold for post-densification pruning (default: 0.015)",
    )
    ap.add_argument(
        "--no-prefer-png",
        action="store_true",
        help="Use raw JPEG images_{factor} instead of gsplat-style lossless images_{factor}_png",
    )
    ap.add_argument(
        "--no-compilation-cache",
        action="store_true",
        help="Compile from scratch (no persistent compilation cache) to time cold runs",
    )
    args = ap.parse_args()
    if args.no_compilation_cache and args.mode in ("train", "eval"):
        import jax

        jax.config.update("jax_enable_compilation_cache", False)
    elif not args.no_compilation_cache:
        from splatax.train import enable_compilation_cache

        enable_compilation_cache()
    if args.bucket_step is not None and args.bucket_step <= 0:
        ap.error("--bucket-step must be positive")

    from splatax.data import parse_cache_images_arg
    from splatax.train import parse_resolution_schedule_arg

    cache_images_val = parse_cache_images_arg(args.cache_images)
    try:
        resolution_schedule = parse_resolution_schedule_arg(args.resolution_schedule)
    except ValueError as exc:
        ap.error(str(exc))

    if args.mode == "train":
        run_train(
            args.config,
            args.scene,
            args.data_root,
            args.out_dir,
            max_steps=args.max_steps,
            seed=args.seed,
            cache_images=cache_images_val,
            num_workers=args.num_workers,
            prefer_png=not args.no_prefer_png,
            shN_moment_dtype=args.shN_moment_dtype,
            shn_active_ratio=args.shn_active_ratio,
            shn_active_start_iter=args.shn_active_start_iter,
            shn_active_update_every=args.shn_active_update_every,
            tile_bwd_keep_ratio=args.tile_bwd_keep_ratio,
            tile_bwd_start_iter=args.tile_bwd_start_iter,
            tile_bwd_stop_iter=args.tile_bwd_stop_iter,
            resolution_schedule=resolution_schedule,
            bucket_step=args.bucket_step,
            grow_budget_max=args.grow_budget_max,
            post_prune_every=args.post_prune_every,
            post_prune_stop_iter=args.post_prune_stop_iter,
            post_prune_opa=args.post_prune_opa,
        )
    elif args.mode == "eval":
        run_eval(
            args.config,
            args.scene,
            args.data_root,
            args.out_dir,
            keep_ckpts=args.keep_ckpts,
            lpips_backend=args.lpips_backend,
        )
    elif args.mode == "report":
        print(format_report(args.out_dir, args.scenes))
    elif args.mode == "run-configs":
        from splatax.metrics import LPIPS

        env = dict(os.environ)
        cache_args = ["--no-compilation-cache"] if args.no_compilation_cache else []
        for cfg_name in args.configs:
            for s in args.scenes:
                stats_file = args.out_dir / cfg_name / s / "stats.json"
                if args.skip_existing and stats_file.exists():
                    print(f"[SKIP] {cfg_name}/{s}", flush=True)
                    continue
                # The evaluation after the training needs the weights: fail before, not after it.
                LPIPS(net="alex", backend=args.lpips_backend)
                print(f"\n================ {cfg_name} / {s} ================", flush=True)
                subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--mode",
                        "train",
                        "--config",
                        cfg_name,
                        "--scene",
                        s,
                        "--data-root",
                        str(args.data_root),
                        "--out-dir",
                        str(args.out_dir),
                        "--max-steps",
                        str(args.max_steps),
                        "--seed",
                        str(args.seed),
                        "--cache-images",
                        str(args.cache_images),
                        "--num-workers",
                        str(args.num_workers),
                        "--shN-moment-dtype",
                        str(args.shN_moment_dtype),
                        "--shn-active-ratio",
                        str(args.shn_active_ratio),
                        "--shn-active-start-iter",
                        str(args.shn_active_start_iter),
                        "--shn-active-update-every",
                        str(args.shn_active_update_every),
                        "--tile-bwd-keep-ratio",
                        str(args.tile_bwd_keep_ratio),
                        "--tile-bwd-start-iter",
                        str(args.tile_bwd_start_iter),
                        *(
                            ["--tile-bwd-stop-iter", str(args.tile_bwd_stop_iter)]
                            if args.tile_bwd_stop_iter is not None
                            else []
                        ),
                        *(
                            ["--resolution-schedule", args.resolution_schedule]
                            if args.resolution_schedule
                            else []
                        ),
                        *(
                            ["--bucket-step", str(args.bucket_step)]
                            if args.bucket_step is not None
                            else []
                        ),
                        *(
                            ["--grow-budget-max", str(args.grow_budget_max)]
                            if args.grow_budget_max is not None
                            else []
                        ),
                        "--post-prune-every",
                        str(args.post_prune_every),
                        "--post-prune-stop-iter",
                        str(args.post_prune_stop_iter),
                        "--post-prune-opa",
                        str(args.post_prune_opa),
                        *(["--no-prefer-png"] if args.no_prefer_png else []),
                        *cache_args,
                    ],
                    check=True,
                    env=env,
                )
                cmd_eval = [
                    sys.executable,
                    __file__,
                    "--mode",
                    "eval",
                    "--config",
                    cfg_name,
                    "--scene",
                    s,
                    "--data-root",
                    str(args.data_root),
                    "--out-dir",
                    str(args.out_dir),
                    "--lpips-backend",
                    args.lpips_backend,
                    *cache_args,
                ]
                if args.keep_ckpts:
                    cmd_eval.append("--keep-ckpts")
                subprocess.run(cmd_eval, check=True, env=env)
            format_report(args.out_dir, args.scenes)
        print("\n" + format_report(args.out_dir, args.scenes), flush=True)


if __name__ == "__main__":
    main()
