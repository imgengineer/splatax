#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Reproducible Mip-NeRF 360 evaluation suite matching gsplat's eval.html tables.

Runs isolated train and eval subprocesses per scene across:
  1. 3DGS Default (7k & 30k)
  2. Feature Ablation (default, absgrad, antialiased, mcmc 1M/2M/3M, absgrad+aa, mcmc+aa)
  3. 2DGS (No Regularization and Normal Consistency + Distortion Regularization)
  4. Fast Training (fast and fast_fewer, 1k steps; opt-in via --configs fast fast_fewer)
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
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
    "fast": {
        "label": "fast (1k)",
        "mode": "3dgs",
        "strategy": "fast",
        "fewer_gaussians": False,
        "default_max_steps": 1_000,
        "eval_steps": [1_000],
        "init_opacity": 0.1,
        "init_scale": 1.0,
        "opacity_reg": 0.0,
        "scale_reg": 0.0,
        "absgrad": True,
        "antialiased": False,
        "grow_grad2d": 0.00045,
        "prune_opa": 0.005,
        "cap_max": 2_500_000,
        "normal_loss_weight": 0.0,
        "normal_start_iter": 0,
        "dist_loss_weight": 0.0,
        "dist_start_iter": 0,
    },
    "fast_fewer": {
        "label": "fast --fewer-gaussians (1k)",
        "mode": "3dgs",
        "strategy": "fast",
        "fewer_gaussians": True,
        "default_max_steps": 1_000,
        "eval_steps": [1_000],
        "init_opacity": 0.1,
        "init_scale": 1.0,
        "opacity_reg": 0.0,
        "scale_reg": 0.0,
        "absgrad": True,
        "antialiased": False,
        "grow_grad2d": 0.00055,
        "prune_opa": 0.005,
        "cap_max": 1_900_000,
        "normal_loss_weight": 0.0,
        "normal_start_iter": 0,
        "dist_loss_weight": 0.0,
        "dist_start_iter": 0,
    },
}

# Classic 10-config 30k gsplat-parity suite (70 runs across the 7 Mip-NeRF 360 scenes).
DEFAULT_CONFIGS: list[str] = [k for k, v in CONFIGS.items() if v["strategy"] != "fast"]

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


def _save_gaussians(state: Any, out_path: Path) -> None:
    """Write the Gaussians of a ``TrainState`` to an .npz file.

    Unlike ``state.gaussians``, this needs no memory on the GPU, which would add to the peak that
    is reported later.
    """
    import numpy as np

    from splatax.densify import unpad

    params, moments = unpad((state.params, state.exp_avg_sq.shN), state.num_gaussians)
    shN = params.shN.astype(np.float32)  # The training can store shorter numbers.
    if state.shn_threshold >= 0.0:  # The training renders without the other rows.
        shN = np.where(moments > np.float32(state.shn_threshold), shN, np.float32(0.0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_path,
        means=params.means,
        quats=params.quats,
        scales=params.log_scales,
        opacities=params.logit_opacities,
        sh0=params.sh0,
        shN=shN,
    )


def run_train(
    config_name: str,
    scene_name: str,
    data_root: Path,
    out_dir: Path,
    *,
    max_steps: int | None = None,
    steps_scaler: float = 1.0,
    seed: int = 42,
    cache_images: bool | Literal["auto"] = "auto",
    num_workers: int = 4,
    prefer_png: bool = True,
    storage: Literal["compact", "float32", "rmsprop_row"] = "compact",
    shN_update_every: int = 10,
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

    from splatax import Gaussians
    from splatax.data import ColmapDataset, ColmapParser, training_images
    from splatax.densify import DefaultStrategy, MCMCStrategy
    from splatax.train import Batch, TrainConfig, _ahead, _loop, create_state, train_step
    from splatax.train._scaling import StepScaler

    spec = CONFIGS[config_name]
    eff_max_steps = int(spec.get("default_max_steps", 30_000)) if max_steps is None else max_steps
    is_fast = spec["strategy"] == "fast"
    if is_fast:
        if grow_budget_max is not None or post_prune_every:
            raise ValueError("grow_budget_max and post_prune_every need the default strategy")
        fast_overrides: dict[str, Any] = {
            "storage": storage,
            "shN_update_every": shN_update_every,
            "shn_active_ratio": shn_active_ratio,
            "shn_active_start_iter": shn_active_start_iter,
            "shn_active_update_every": shn_active_update_every,
            "tile_bwd_keep_ratio": tile_bwd_keep_ratio,
            "tile_bwd_start_iter": tile_bwd_start_iter,
            "tile_bwd_stop_iter": tile_bwd_stop_iter,
            "seed": seed,
            "cache_images": cache_images,
            "num_workers": num_workers,
            "bucket_step": bucket_step,
        }
        if resolution_schedule:
            fast_overrides["resolution_schedule"] = resolution_schedule
        cfg = TrainConfig.fast(
            eff_max_steps,
            fewer_gaussians=bool(spec.get("fewer_gaussians", False)),
            **fast_overrides,
        ).scaled_steps(steps_scaler)
    else:
        strategy: DefaultStrategy | MCMCStrategy
        if spec["strategy"] == "mcmc":
            if grow_budget_max is not None or post_prune_every:
                raise ValueError("grow_budget_max and post_prune_every need the default strategy")
            strategy = MCMCStrategy(cap_max=int(spec["cap_max"]))
        else:
            strategy = DefaultStrategy(
                absgrad=bool(spec["absgrad"]),
                grow_grad2d=float(spec["grow_grad2d"]),
                prune_opa=float(spec["prune_opa"]),
                grow_budget_max=grow_budget_max,
                post_prune_every=post_prune_every,
                post_prune_stop_iter=post_prune_stop_iter,
                post_prune_opa=post_prune_opa,
            )
        # The default densification of 3DGS ends above 2**20 Gaussians on every scene (smallest
        # measured: absgrad on counter, 1.05M), so this floor only skips smaller capacities on the
        # way. 2DGS scenes can end below it (counter: 0.74M). MCMC starts with its final capacity.
        bucket_min_size = (
            1 << 20 if (spec["strategy"], spec["mode"]) == ("default", "3dgs") else 1024
        )
        cfg = TrainConfig(
            method=spec["mode"],
            strategy=strategy,
            max_steps=eff_max_steps,
            sh_degree=3,
            sh_degree_interval=1000,
            means_lr=1.6e-4,
            means_lr_final=1.6e-6,
            scales_lr=5e-3,
            opacities_lr=5e-2,
            quats_lr=1e-3,
            sh0_lr=2.5e-3,
            shN_lr=2.5e-3 / 20.0,
            storage=storage,
            shN_update_every=shN_update_every,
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
            antialiased=bool(spec["antialiased"]),
            seed=seed,
            bucket_min_size=bucket_min_size,
            bucket_step=bucket_step,
        ).scaled_steps(steps_scaler)
    scale = StepScaler(steps_scaler)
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
    h, w = int(train_frames[0].camera.height), int(train_frames[0].camera.width)
    scene_scale = float(parser.scene_scale) * 1.1

    resources = contextlib.ExitStack()
    phases: Any = None
    if is_fast:
        schedule = _loop._schedule(train_frames, cfg)
        if stop_step is not None:
            schedule = schedule[:stop_step]
        makers = {f: _loop._batch_maker(train_frames, cfg, f) for f in {x.factor for x in schedule}}
        phases = _loop._phases(train_frames, cfg, schedule, makers)
        if phases:
            _ahead.compile_first_steps(
                cfg,
                parser.points.shape[0],
                phases,
                scene_scale=scene_scale,
                num_views=n_train,
                num_cameras=max(getattr(f, "camera_idx", 0) for f in train_frames) + 1,
            )
        step_batches: Any = resources.enter_context(
            contextlib.closing(_loop._batches(train_frames, cfg, 0, schedule, makers))
        )
    else:
        train_cameras = [f.camera.to_cameras() for f in train_frames]
        images = resources.enter_context(
            training_images(
                train_frames,
                steps=stop_step or cfg.max_steps,
                seed=seed,
                cache_images=cache_images,
                num_workers=num_workers,
                memory_kind="device" if resolution_schedule else None,
            )
        )
        step_batches = (Batch(train_cameras[idx], image) for idx, image in images)
    load_s = time.perf_counter() - t_load0

    gaussians = Gaussians.from_points(
        parser.points,
        parser.points_rgb / 255.0,
        sh_degree=3,
        opacity=float(spec["init_opacity"]),
        scale=float(spec["init_scale"]),
    )
    state = create_state(gaussians, cfg, scene_scale=scene_scale, num_views=n_train)
    del gaussians

    eval_steps = [s for s in map(scale, spec["eval_steps"]) if 0 < s <= cfg.max_steps]
    if cfg.max_steps not in eval_steps:
        eval_steps.append(cfg.max_steps)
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
    with resources:
        for step, batch in enumerate(step_batches):
            state, metrics = train_step(state, batch)
            if phases:
                _ahead.compile_phases(state, phases)

            if step in save_targets:
                target_step = save_targets[step]
                jax.block_until_ready(metrics.loss)
                elapsed_s = (time.perf_counter() - t0) - paused_s
                peak_mem_gb = float(gpu.memory_stats()["peak_bytes_in_use"]) / (1024**3)
                n_gs = metrics.num_gaussians
                loss_val = float(metrics.loss)

                t_save0 = time.perf_counter()
                ckpt_path = scene_out / f"ckpt_{target_step}.npz"
                _save_gaussians(state, ckpt_path)
                save_dt = time.perf_counter() - t_save0
                paused_s += save_dt

                key = f"{target_step // 1000}k" if target_step % 1000 == 0 else str(target_step)
                checkpoints[key] = {
                    "step": target_step,
                    "train_time_s": elapsed_s,
                    "peak_mem_gb": peak_mem_gb,
                    "num_gs": n_gs,
                    "loss": loss_val,
                    "max_isects_cap": state.pairs.size,
                    "ckpt_path": str(ckpt_path),
                }
                print(
                    f"  [{config_name}/{scene_name} @ {key}] time={elapsed_s:.1f}s "
                    f"mem={peak_mem_gb:.2f}GB #GS={n_gs:,} isect_cap={state.pairs.size:,} "
                    f"loss={loss_val:.4f}",
                    flush=True,
                )
            elif (step + 1) % 10000 == 0:
                jax.block_until_ready(metrics.loss)
                elapsed_s = (time.perf_counter() - t0) - paused_s
                peak_mem_gb = float(gpu.memory_stats()["peak_bytes_in_use"]) / (1024**3)
                print(
                    f"  [{config_name}/{scene_name} @ {step + 1:5d}] time={elapsed_s:.1f}s "
                    f"mem={peak_mem_gb:.2f}GB #GS={metrics.num_gaussians:,} "
                    f"loss={float(metrics.loss):.4f}",
                    flush=True,
                )

    train_stats = {
        "steps_scaler": steps_scaler,
        "max_steps": cfg.max_steps,
        "sh_degree_interval": cfg.sh_degree_interval,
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
        "storage": storage,
        "shN_update_every": shN_update_every,
        "shn_active_ratio": shn_active_ratio,
        "shn_active_start_iter": cfg.shn_active_start_iter,
        "shn_active_update_every": cfg.shn_active_update_every,
        "tile_bwd_keep_ratio": tile_bwd_keep_ratio,
        "tile_bwd_start_iter": cfg.tile_bwd_start_iter,
        "tile_bwd_stop_iter": cfg.tile_bwd_stop_iter,
        "resolution_schedule": [list(pair) for pair in cfg.resolution_schedule],
        "bucket_step": bucket_step,
        "grow_budget_max": grow_budget_max,
        "post_prune_every": getattr(cfg.strategy, "post_prune_every", 0),
        "post_prune_stop_iter": getattr(cfg.strategy, "post_prune_stop_iter", 0),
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

    from splatax import Cameras, Gaussians, RenderConfig, render
    from splatax.data import ColmapDataset, ColmapParser
    from splatax.metrics import LPIPS, compute_image_metrics

    scene_out = out_dir / config_name / scene_name
    train_stats = json.loads((scene_out / "train_stats.json").read_text())
    factor = int(train_stats["factor"])
    near, far = (0.2, 200.0) if train_stats["mode"] == "2dgs" else (0.01, 1e10)  # as in training
    config = RenderConfig(
        method=train_stats["mode"],
        near=near,
        far=far,
        antialiased=bool(train_stats.get("antialiased", False)),
    )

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
        names = ("means", "quats", "scales", "opacities", "sh0", "shN")
        gaussians = Gaussians(*(jnp.asarray(data[name], dtype=jnp.float32) for name in names))
        n_gs = gaussians.num_gaussians

        cameras = []
        for item in val_items:
            vm = np.linalg.inv(np.asarray(item["camtoworld"], dtype=np.float64))[None]
            K = np.asarray(item["K"])[None]
            cameras.append(
                Cameras(jnp.asarray(vm, jnp.float32), jnp.asarray(K, jnp.float32), w0, h0)
            )
            render(gaussians, cameras[-1], config)  # Compiles, with enough memory for every view.

        psnrs: list[float] = []
        ssims: list[float] = []
        lpipss: list[float] = []
        render_ms_total = 0.0
        for camera, item in zip(cameras, val_items, strict=True):
            gt = jnp.asarray(item["image"], dtype=jnp.float32)
            t_r0 = time.perf_counter()
            out = jax.block_until_ready(render(gaussians, camera, config))
            render_ms_total += (time.perf_counter() - t_r0) * 1000.0
            m = compute_image_metrics(jnp.clip(out.rgb[0], 0.0, 1.0), gt, lpips_fn=lp)
            psnrs.append(m["psnr"])
            ssims.append(m["ssim"])
            lpipss.append(m["lpips"])

        avg_psnr = float(np.mean(psnrs))
        avg_ssim = float(np.mean(ssims))
        avg_lpips = float(np.mean(lpipss))
        avg_render_ms = render_ms_total / len(val_items)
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
    # A scaled checkpoint can fall on a published step by coincidence. Use
    # the recorded step numbers whenever the schedules differ from the reference.
    stats = {name: _load_cfg_stats(out_dir, name, scenes) for name in CONFIGS}
    if any(r.get("steps_scaler", 1.0) != 1.0 for group in stats.values() for r in group.values()):
        lines = [
            "# Training schedules",
            "",
            "| Configuration | Scene | Step | PSNR | SSIM | LPIPS | Gaussians | Time (s) |",
            "|---|---|---:|---:|---:|---:|---:|---:|",
        ]
        for name, group in stats.items():
            for scene, result in group.items():
                for m in result["eval"].values():
                    lines.append(
                        f"| {name} | {scene} | {m['step']} | {m['psnr']:.3f} | "
                        f"{m['ssim']:.4f} | {m['lpips']:.4f} | {m['num_gs']} | "
                        f"{m['train_time_s']:.2f} |"
                    )
        report = "\n".join(lines) + "\n"
        (out_dir / "full_eval_tables.md").write_text(report)
        return report

    lines: list[str] = []

    def _avg_ref(d: dict[str, float], keys: list[str]) -> float:
        return sum(d[k] for k in keys) / len(keys)

    def _fmt_mmss(sec: float) -> str:
        s = round(sec)
        return f"{s // 60}m{s % 60:02d}s"

    st_def = stats["default"]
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
        st_c = stats[ck]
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

    st_2d_nr = stats["2dgs_noreg"]
    st_2d_rg = stats["2dgs_reg"]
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

    fast_keys = [k for k in ("fast", "fast_fewer") if any(s in stats[k] for s in scenes)]
    if fast_keys:
        lines.extend(["", "# Table 4: Fast Training (1k, Scene Mean)", ""])
        lines.append(
            "| Config | Scenes | Step | PSNR | SSIM | LPIPS (alex) | Train Mem (GB) | Train Time | #GS (M) | Eval (ms/img) |"
        )
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
        for ck in fast_keys:
            done_f = [s for s in scenes if s in stats[ck] and stats[ck][s].get("eval")]
            if not done_f:
                continue
            vals = [next(reversed(stats[ck][s]["eval"].values())) for s in done_f]
            t = sum(x["train_time_s"] for x in vals) / len(vals)
            r_ms = sum(x.get("render_ms_per_img", 0.0) for x in vals) / len(vals)
            lines.append(
                f"| **{CONFIGS[ck]['label']}** | {len(done_f)}/{len(scenes)} | "
                f"{vals[0]['step']} | "
                f"**{sum(x['psnr'] for x in vals) / len(vals):.2f}** | "
                f"**{sum(x['ssim'] for x in vals) / len(vals):.3f}** | "
                f"**{sum(x['lpips'] for x in vals) / len(vals):.3f}** | "
                f"**{sum(x['peak_mem_gb'] for x in vals) / len(vals):.2f}** | "
                f"**{_fmt_mmss(t)} ({t:.1f}s)** | "
                f"**{sum(x['num_gs'] for x in vals) / len(vals) / 1e6:.2f}** | "
                f"**{r_ms:.2f}** |"
            )

    md = "\n".join(lines) + "\n"
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "full_eval_tables.md").write_text(md)
    return md


def main() -> None:
    ap = argparse.ArgumentParser(description="Reproducible Mip-NeRF 360 evaluation suite.")
    ap.add_argument("--mode", choices=["train", "eval", "run-configs", "report"], required=True)
    ap.add_argument("--config", type=str, default="default", choices=list(CONFIGS.keys()))
    ap.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS, choices=list(CONFIGS.keys()))
    ap.add_argument("--scene", type=str, default="bonsai", choices=SCENES)
    ap.add_argument("--scenes", nargs="+", default=SCENES)
    ap.add_argument("--data-root", type=Path, default=Path("data/360_v2"))
    ap.add_argument("--out-dir", type=Path, default=Path("results/m360_eval"))
    ap.add_argument(
        "--max-steps",
        type=int,
        default=None,
        help="Training steps before scaling (default: 1000 for fast configs, 30000 otherwise)",
    )
    ap.add_argument(
        "--steps-scaler",
        "--steps_scaler",
        type=float,
        default=1.0,
        help="Scale training steps, SH, refinement and checkpoint schedules as in gsplat.",
    )
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--cache-images",
        nargs="?",
        const="true",
        default="auto",
        help="Keep the decoded images in host memory (true/false; default: auto, up to 4 GiB)",
    )
    ap.add_argument(
        "--num-workers",
        type=int,
        default=4,
        help="Number of processes that decode images that do not stay in memory (default: 4)",
    )
    ap.add_argument(
        "--lpips-backend", choices=["pretrained", "auto", "gabor"], default="pretrained"
    )
    ap.add_argument("--keep-ckpts", action="store_true")
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument(
        "--storage",
        choices=["compact", "float32", "rmsprop_row"],
        default="compact",
        help="Types of the parameters and Adam moments between two steps (default: compact)",
    )
    ap.add_argument(
        "--shN-update-every",
        dest="shN_update_every",
        type=int,
        default=10,
        help=(
            "Number of steps whose updates of the higher-order SH the GPU backends apply together, "
            "from 1 (update in every step) to 32 (default: 10)."
        ),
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
    from splatax.train._scaling import StepScaler

    cache_images_val = parse_cache_images_arg(args.cache_images)
    base_steps = (
        args.max_steps
        if args.max_steps is not None
        else (
            int(CONFIGS[args.config].get("default_max_steps", 30_000))
            if args.mode == "train"
            else min(int(CONFIGS[c].get("default_max_steps", 30_000)) for c in args.configs)
        )
    )
    try:
        StepScaler(args.steps_scaler).total(base_steps)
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
            steps_scaler=args.steps_scaler,
            seed=args.seed,
            cache_images=cache_images_val,
            num_workers=args.num_workers,
            prefer_png=not args.no_prefer_png,
            storage=args.storage,
            shN_update_every=args.shN_update_every,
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
                        *(
                            ["--max-steps", str(args.max_steps)]
                            if args.max_steps is not None
                            else []
                        ),
                        "--steps-scaler",
                        str(args.steps_scaler),
                        "--seed",
                        str(args.seed),
                        "--cache-images",
                        str(args.cache_images),
                        "--num-workers",
                        str(args.num_workers),
                        "--storage",
                        args.storage,
                        "--shN-update-every",
                        str(args.shN_update_every),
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
