# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic 4DGS surgical scene trainer in JAX + Flax NNX.

Port of upstream ``examples/dynamic_surgical_trainer.py`` (G-SHARP recipe) wiring:
- :func:`splatax.init_utils.multi_frame_depth_unprojection` & ``knn_scale_init``
- :class:`splatax.contrib.dynamic.HexPlaneField` + ``DeformNetwork``
- :class:`splatax.contrib.dynamic.DynamicStrategy`
- :class:`splatax.training.TwoStageScheduler` (coarse static -> fine dynamic)
- :mod:`splatax.losses` (``masked_l1``, ``masked_ssim``, ``binocular_disparity_l1``,
  ``pearson_depth_loss``) and :mod:`splatax.regularizers` / ``contrib.dynamic`` TV &
  temporal smoothness regularizers.

Usage:
    uv run python examples/dynamic_surgical_trainer.py --coarse_steps 10 --fine_steps 20
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from splatax import SelectiveAdam, rasterization
from splatax.contrib.dynamic import (
    DeformNetwork,
    DynamicStrategy,
    HexPlaneField,
    plane_smoothness,
    time_l1,
    time_smoothness,
)
from splatax.init_utils import knn_scale_init, multi_frame_depth_unprojection
from splatax.io_manager.endonerf import DatasetType, EndoNeRFDataset, EndoNeRFParser
from splatax.losses import (
    binocular_disparity_l1,
    masked_l1,
    masked_ssim,
    pearson_depth_loss,
)
from splatax.regularizers import compute_tv_loss_targeted
from splatax.training import TwoStageScheduler


@dataclass
class Config:
    data_dir: Path | None = None
    dataset_type: DatasetType = "endonerf"
    test_every: int = 8
    max_frames: int = 0
    coarse_steps: int = 10
    fine_steps: int = 20
    num_frames: int = 6
    width: int = 64
    height: int = 64
    init_max_points: int = 512
    init_scale_multiplier: float = 1.0
    init_opacity: float = 0.2
    hex_bounds: float = 1.6
    hex_output_dim: int = 16
    hex_resolution: tuple[int, int, int, int] = (16, 16, 16, 8)
    hex_multires: tuple[int, ...] = (1, 2)
    deform_hidden_dim: int = 32
    deform_num_layers: int = 2
    lambda_l1: float = 0.8
    lambda_ssim: float = 0.2
    lambda_depth: float = 0.5
    lambda_tv: float = 1e-3
    lambda_plane_smooth: float = 1e-4
    lambda_time_smooth: float = 1e-4
    lambda_time_l1: float = 1e-4
    lr_means: float = 1.6e-4
    lr_quats: float = 1e-3
    lr_scales: float = 5e-3
    lr_opacities: float = 5e-2
    lr_colors: float = 2.5e-3
    lr_hexplane: float = 5e-3
    lr_deform_mlp: float = 1.6e-4
    depth_mode: Literal["binocular", "monocular"] = "binocular"
    log_every: int = 5
    seed: int = 42


def _make_synthetic_endoscopic_sequence(num_frames: int, height: int, width: int, seed: int = 42):
    """Build a synthetic deformable RGB-D + tool-mask sequence for self-contained demos."""
    key = jax.random.PRNGKey(seed)
    focal = 1.1 * float(width)
    K = jnp.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=jnp.float32,
    )
    c2w = jnp.eye(4, dtype=jnp.float32).at[2, 3].set(-2.5)
    viewmat = jnp.linalg.inv(c2w)

    yy, xx = jnp.meshgrid(
        jnp.linspace(-1.0, 1.0, height, dtype=jnp.float32),
        jnp.linspace(-1.0, 1.0, width, dtype=jnp.float32),
        indexing="ij",
    )
    images, depths, masks, c2ws, Ks = [], [], [], [], []
    for f in range(num_frames):
        phase = 2.0 * math.pi * f / max(num_frames, 1)
        depth = 2.4 + 0.15 * jnp.sin(2.0 * xx + phase) * jnp.cos(2.0 * yy)
        r = 0.6 + 0.25 * jnp.sin(3.0 * xx + phase)
        g = 0.35 + 0.15 * jnp.cos(3.0 * yy)
        b = 0.4 + 0.2 * jnp.sin(2.0 * (xx + yy))
        rgb = jnp.clip(jnp.stack([r, g, b], axis=-1), 0.0, 1.0)
        # Simulated surgical tool occlusion mask in bottom-right corner
        mask = ~((xx > 0.65) & (yy > 0.65))
        images.append(rgb)
        depths.append(depth)
        masks.append(mask)
        c2ws.append(c2w)
        Ks.append(K)

    del key
    viewmats = jnp.broadcast_to(viewmat[None], (num_frames, 4, 4))
    times = jnp.arange(num_frames, dtype=jnp.float32) / float(max(num_frames, 1))
    return (
        jnp.stack(images, axis=0),  # (T, H, W, 3)
        jnp.stack(depths, axis=0),  # (T, H, W)
        jnp.stack(masks, axis=0),  # (T, H, W)
        jnp.stack(c2ws, axis=0),  # (T, 4, 4)
        jnp.stack(Ks, axis=0),  # (T, 3, 3)
        viewmats,  # (T, 4, 4)
        times,  # (T,)
    )


def _load_endonerf_sequence(cfg: Config):
    """Load real EndoNeRF capture via :class:`EndoNeRFParser` & :class:`EndoNeRFDataset`."""
    assert cfg.data_dir is not None
    parser = EndoNeRFParser(
        data_dir=cfg.data_dir,
        dataset_type=cfg.dataset_type,
        test_every=cfg.test_every,
    )
    dataset = EndoNeRFDataset(parser, split="train")
    n_load = len(dataset) if cfg.max_frames <= 0 else min(len(dataset), cfg.max_frames)
    if n_load == 0:
        raise ValueError(f"EndoNeRF train split at {cfg.data_dir} is empty.")
    samples = [dataset[i] for i in range(n_load)]
    images = jnp.asarray(np.stack([s["image"] for s in samples], axis=0), dtype=jnp.float32)
    depths = jnp.asarray(np.stack([s["depth"] for s in samples], axis=0), dtype=jnp.float32)
    masks = jnp.asarray(np.stack([s["mask"] > 0.5 for s in samples], axis=0), dtype=jnp.bool_)
    c2ws = jnp.asarray(np.stack([s["camtoworld"] for s in samples], axis=0), dtype=jnp.float32)
    viewmats = jnp.asarray(np.stack([s["viewmat"] for s in samples], axis=0), dtype=jnp.float32)
    Ks = jnp.asarray(np.stack([s["K"] for s in samples], axis=0), dtype=jnp.float32)
    times = jnp.asarray(np.array([float(s["time"]) for s in samples], dtype=np.float32))
    return images, depths, masks, c2ws, Ks, viewmats, times


def build_components(cfg: Config):
    """Build splats, HexPlaneField, DeformNetwork, optimizers, DynamicStrategy, and scheduler."""
    if cfg.data_dir is not None:
        images, depths, masks, c2ws, Ks, viewmats, times = _load_endonerf_sequence(cfg)
    else:
        images, depths, masks, c2ws, Ks, viewmats, times = _make_synthetic_endoscopic_sequence(
            cfg.num_frames, cfg.height, cfg.width, seed=cfg.seed
        )
    pts, cols = multi_frame_depth_unprojection(
        images=images,
        depths=depths,
        masks=masks,
        poses=c2ws,
        intrinsics=Ks,
        max_points=cfg.init_max_points,
        key=jax.random.PRNGKey(cfg.seed),
    )
    n = int(pts.shape[0])
    log_knn = knn_scale_init(pts, k=3)
    scales = jnp.broadcast_to(
        (log_knn + math.log(max(cfg.init_scale_multiplier, 1e-6)))[:, None], (n, 3)
    )
    quats = jnp.zeros((n, 4), dtype=jnp.float32).at[:, 0].set(1.0)
    opa_p = max(1e-6, min(1.0 - 1e-6, cfg.init_opacity))
    opacities = jnp.full((n,), math.log(opa_p / (1.0 - opa_p)), dtype=jnp.float32)

    params = {
        "means": nnx.Param(pts.astype(jnp.float32)),
        "quats": nnx.Param(quats),
        "scales": nnx.Param(scales.astype(jnp.float32)),
        "opacities": nnx.Param(opacities),
        "colors": nnx.Param(cols.astype(jnp.float32)),
    }

    derived_bound = float(jnp.max(jnp.abs(pts))) * 2.0 + 0.1
    hex_bounds = max(cfg.hex_bounds, derived_bound)
    rngs = nnx.Rngs(cfg.seed)
    hexplane = HexPlaneField(
        bounds=hex_bounds,
        planes_config={
            "grid_dimensions": 2,
            "input_coordinate_dim": 4,
            "output_coordinate_dim": cfg.hex_output_dim,
            "resolution": list(cfg.hex_resolution),
        },
        multires=cfg.hex_multires,
        rngs=rngs,
    )
    deform_net = DeformNetwork(
        feature_dim=hexplane.feat_dim,
        hidden_dim=cfg.deform_hidden_dim,
        num_layers=cfg.deform_num_layers,
        rngs=rngs,
    )

    lr_map = {
        "means": cfg.lr_means,
        "quats": cfg.lr_quats,
        "scales": cfg.lr_scales,
        "opacities": cfg.lr_opacities,
        "colors": cfg.lr_colors,
    }
    splat_opts = {
        name: SelectiveAdam([p], lr=lr_map[name], eps=1e-15) for name, p in params.items()
    }
    hex_opt = nnx.Optimizer(hexplane, optax.adam(cfg.lr_hexplane), wrt=nnx.Param)
    deform_opt = nnx.Optimizer(deform_net, optax.adam(cfg.lr_deform_mlp), wrt=nnx.Param)

    strategy = DynamicStrategy(verbose=False)
    strategy.check_sanity(params, splat_opts)
    strategy_state = strategy.initialize_state(scene_scale=1.0, num_gaussians=n, init_dynamic=True)
    scheduler = TwoStageScheduler(coarse_steps=cfg.coarse_steps, fine_steps=cfg.fine_steps)

    return {
        "data": (images, depths, masks, Ks, viewmats, times),
        "params": params,
        "hexplane": hexplane,
        "deform_net": deform_net,
        "splat_opts": splat_opts,
        "hex_opt": hex_opt,
        "deform_opt": deform_opt,
        "strategy": strategy,
        "strategy_state": strategy_state,
        "scheduler": scheduler,
    }


def run_dynamic_training(cfg: Config) -> dict[str, float]:
    bundle = build_components(cfg)
    images, depths, masks, Ks, viewmats, times = bundle["data"]
    params = bundle["params"]
    hexplane: HexPlaneField = bundle["hexplane"]
    deform_net: DeformNetwork = bundle["deform_net"]
    splat_opts = bundle["splat_opts"]
    hex_opt = bundle["hex_opt"]
    deform_opt = bundle["deform_opt"]
    strategy: DynamicStrategy = bundle["strategy"]
    strategy_state = bundle["strategy_state"]
    scheduler: TwoStageScheduler = bundle["scheduler"]

    total_steps = cfg.coarse_steps + cfg.fine_steps
    num_frames = int(images.shape[0])
    t0 = time.perf_counter()
    last_loss = 0.0

    for step in range(total_steps):
        sched = scheduler.step(step, num_frames)
        fi = sched.frame_index
        t_val = jnp.full(
            (params["means"].get_value().shape[0], 1),
            float(times[fi]),
            dtype=jnp.float32,
        )
        gt_rgb = images[fi]
        gt_depth = depths[fi]
        gt_mask = masks[fi]
        K = Ks[fi]
        viewmat = viewmats[fi]
        H, W = int(gt_rgb.shape[0]), int(gt_rgb.shape[1])
        n = int(params["means"].get_value().shape[0])

        raw_params = {k: v.get_value() for k, v in params.items()}
        carrier = jnp.zeros((1, n, 2), dtype=jnp.float32)
        hex_graphdef, hex_params, hex_rest = nnx.split(hexplane, nnx.Param, ...)
        def_graphdef, def_params, def_rest = nnx.split(deform_net, nnx.Param, ...)

        def _loss_fn(p_dict, c_m2d, h_state, d_state):
            means = p_dict["means"]
            quats = p_dict["quats"]
            opas_raw = p_dict["opacities"]

            reg = jnp.zeros((), dtype=jnp.float32)
            if sched.stage == "fine":
                hp_mod = nnx.merge(hex_graphdef, h_state, hex_rest)
                dn_mod = nnx.merge(def_graphdef, d_state, def_rest)
                feats = hp_mod(jnp.concatenate([means, t_val], axis=-1))
                means, quats, opas_raw = dn_mod(means, quats, opas_raw[:, None], t_val, feats)
                opas_raw = opas_raw[:, 0]
                sp_planes = hp_mod.spatial_planes()
                tm_planes = hp_mod.temporal_planes()
                reg = (
                    cfg.lambda_plane_smooth * plane_smoothness(sp_planes)
                    + cfg.lambda_time_smooth * time_smoothness(tm_planes)
                    + cfg.lambda_time_l1 * time_l1(tm_planes)
                )

            renders, _alphas, info = rasterization(
                means=means,
                quats=quats,
                scales=jnp.exp(p_dict["scales"]),
                opacities=jax.nn.sigmoid(opas_raw),
                colors=jax.nn.sigmoid(p_dict["colors"]),
                viewmats=viewmat[None],
                Ks=K[None],
                width=W,
                height=H,
                render_mode="RGB+ED",
                packed=False,
                means2d_grad_carrier=c_m2d,
            )
            pred_rgb = renders[0, ..., :3]
            pred_depth = renders[0, ..., 3]

            mask_3c = gt_mask[..., None]
            l_photo = cfg.lambda_l1 * masked_l1(
                pred_rgb, gt_rgb, mask_3c
            ) + cfg.lambda_ssim * masked_ssim(
                jnp.moveaxis(pred_rgb, -1, 0),
                jnp.moveaxis(gt_rgb, -1, 0),
                jnp.moveaxis(mask_3c, -1, 0),
            )
            if cfg.depth_mode == "binocular":
                l_depth = binocular_disparity_l1(pred_depth, gt_depth, gt_mask)
            else:
                l_depth = pearson_depth_loss(pred_depth, gt_depth, gt_mask)
            l_tv = cfg.lambda_tv * compute_tv_loss_targeted(
                pred_depth[None, None], (~gt_mask)[None, None]
            )
            return l_photo + cfg.lambda_depth * l_depth + l_tv + reg, info

        (loss, info), (p_grads, m2d_grad, h_grads, d_grads) = jax.value_and_grad(
            _loss_fn, argnums=(0, 1, 2, 3), has_aux=True
        )(raw_params, carrier, hex_params, def_params)
        info["means2d_grad"] = m2d_grad

        strategy.step_pre_backward(params, splat_opts, strategy_state, step, info)
        radii = info.get("radii")
        vis = (
            jnp.any(jnp.all(radii > 0, axis=-1), axis=0)
            if radii is not None
            else jnp.ones((n,), dtype=jnp.bool_)
        )
        for name, opt in splat_opts.items():
            opt.step(visibility=vis, grads=p_grads[name])
        if sched.stage == "fine":
            hex_opt.update(hexplane, h_grads)
            deform_opt.update(deform_net, d_grads)
        strategy.step_post_backward(params, splat_opts, strategy_state, step, info, packed=False)

        last_loss = float(loss)
        if (step + 1) % max(cfg.log_every, 1) == 0 or step == 0 or step == total_steps - 1:
            print(
                f"4DGS [{sched.stage:6s}] Step {step + 1:4d}/{total_steps} | "
                f"frame={fi} | N={params['means'].get_value().shape[0]} | Loss={last_loss:.4f}"
            )

    elapsed = time.perf_counter() - t0
    print(f"4DGS training finished in {elapsed:.2f}s | Final Loss={last_loss:.4f}")
    return {
        "loss": last_loss,
        "num_gaussians": float(params["means"].get_value().shape[0]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Dynamic 4DGS surgical trainer in JAX + Flax NNX.")
    parser.add_argument(
        "--data_dir", type=Path, default=None, help="Path to EndoNeRF capture directory."
    )
    parser.add_argument("--dataset_type", choices=["endonerf", "scared"], default="endonerf")
    parser.add_argument("--test_every", type=int, default=8)
    parser.add_argument("--max_frames", type=int, default=0, help="Cap frames loaded (0 = all).")
    parser.add_argument("--coarse_steps", type=int, default=10)
    parser.add_argument("--fine_steps", type=int, default=20)
    parser.add_argument("--num_frames", type=int, default=6)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--depth_mode", choices=["binocular", "monocular"], default="binocular")
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_dynamic_training(Config(**vars(args)))


if __name__ == "__main__":
    main()
