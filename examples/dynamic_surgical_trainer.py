# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Dynamic 4DGS surgical scene trainer in JAX + Flax NNX.

Port of ``gsplat/examples/dynamic_surgical_trainer.py`` (G-SHARP recipe) wiring:
- :func:`splatax.data.multi_frame_depth_unprojection` & ``knn_scale_init``
- :class:`splatax.nn.HexPlaneField` + ``DeformNetwork``
- :class:`splatax.densify.DynamicStrategy`
- :class:`splatax.train.TwoStageScheduler` (coarse static -> fine dynamic)
- :mod:`splatax.losses` (``masked_l1``, ``masked_ssim``, ``binocular_disparity_l1``,
  ``pearson_depth_loss``) and the TV & temporal smoothness regularizers of :mod:`splatax.nn`.

Usage:
    uv run python examples/dynamic_surgical_trainer.py --coarse_steps 10 --fine_steps 20
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from PIL import Image

from splatax import ActivatedGaussians, Cameras, RenderConfig, RenderOutput, render
from splatax.data import (
    DatasetType,
    EndoNeRFDataset,
    EndoNeRFParser,
    knn_scale_init,
    multi_frame_depth_unprojection,
)
from splatax.densify import DynamicStrategy
from splatax.losses import (
    binocular_disparity_l1,
    compute_tv_loss_targeted,
    masked_l1,
    masked_ssim,
    pearson_depth_loss,
)
from splatax.metrics import psnr
from splatax.nn import DeformNetwork, HexPlaneField, plane_smoothness, time_l1, time_smoothness
from splatax.optim import SelectiveAdam
from splatax.train import TwoStageScheduler, save_checkpoint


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
    result_dir: Path = Path("results/dynamic_surgical_trainer")
    save_ckpt: bool = False
    save_gif: bool = False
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


def _load_endonerf_frames(parser: EndoNeRFParser, idxs: list[int]):
    """Stack the frames ``idxs`` of a real EndoNeRF capture."""
    dataset = EndoNeRFDataset(parser, split="video")  # all frames in the order of time
    samples = [dataset[i] for i in idxs]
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
    test_frames = None
    if cfg.data_dir is not None:
        parser = EndoNeRFParser(
            data_dir=cfg.data_dir, dataset_type=cfg.dataset_type, test_every=cfg.test_every
        )
        train_idxs, test_idxs = parser.train_idxs, parser.test_idxs
        if not train_idxs:
            raise ValueError(f"EndoNeRF train split at {cfg.data_dir} is empty.")
        if cfg.max_frames > 0:
            train_idxs = train_idxs[: cfg.max_frames]
            test_idxs = [i for i in test_idxs if i < train_idxs[-1]]
        images, depths, masks, c2ws, Ks, viewmats, times = _load_endonerf_frames(parser, train_idxs)
        if test_idxs:
            t_images, _, t_masks, _, *t_cameras = _load_endonerf_frames(parser, test_idxs)
            test_frames = (t_images, t_masks, *t_cameras)
        # As in gsplat: outliers of the stereo depth would stretch the scene and the HexPlane field.
        init_depths = jnp.minimum(depths, 1.5 * float(parser.bounds.max()))
    else:
        images, depths, masks, c2ws, Ks, viewmats, times = _make_synthetic_endoscopic_sequence(
            cfg.num_frames, cfg.height, cfg.width, seed=cfg.seed
        )
        init_depths = depths
    pts, cols = multi_frame_depth_unprojection(
        images=images,
        depths=init_depths,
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
        "test_frames": test_frames,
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


def render_frame(
    params, networks, viewmat, K, t, width, height, *, means2d_perturbation=None, **settings
) -> RenderOutput:
    """Render the Gaussians at the time ``t``, or without motion if ``networks`` is ``None``."""
    means, quats, opacities = params["means"], params["quats"], params["opacities"]
    if networks is not None:
        hexplane, deform_net = networks
        t_val = jnp.full((means.shape[0], 1), t, dtype=jnp.float32)
        feats = hexplane(jnp.concatenate([means, t_val], axis=-1))
        means, quats, opacities = deform_net(means, quats, opacities[:, None], t_val, feats)
        opacities = opacities[:, 0]
    gaussians = ActivatedGaussians(
        means=means,
        quats=quats,
        scales=jnp.exp(params["scales"]),
        opacities=jax.nn.sigmoid(opacities),
    )
    return render(
        gaussians,
        Cameras(viewmat[None], K[None], width, height),
        RenderConfig(depth="expected", **settings),
        colors=jax.nn.sigmoid(params["colors"]),
        means2d_perturbation=means2d_perturbation,
    )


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
    H, W = int(images.shape[1]), int(images.shape[2])
    hex_graphdef, _, hex_rest = nnx.split(hexplane, nnx.Param, ...)
    def_graphdef, _, def_rest = nnx.split(deform_net, nnx.Param, ...)

    # XLA's autotuning would take most of the time of a compilation, which each densification
    # repeats for the new number of Gaussians.
    @partial(
        jax.jit,
        static_argnames=("fine", "max_intersections"),
        compiler_options={"xla_gpu_autotune_level": 0},
    )
    def _value_and_grad(
        raw_params,
        perturbation,
        hex_params,
        def_params,
        frame,
        *,
        fine: bool,
        max_intersections: int | None,
    ):
        gt_rgb, gt_depth, gt_mask, K, viewmat, t = frame

        def _loss_fn(p_dict, perturbation, h_state, d_state):
            reg = jnp.zeros((), dtype=jnp.float32)
            networks = None
            if fine:
                hp_mod = nnx.merge(hex_graphdef, h_state, hex_rest)
                networks = (hp_mod, nnx.merge(def_graphdef, d_state, def_rest))
                sp_planes = hp_mod.spatial_planes()
                tm_planes = hp_mod.temporal_planes()
                reg = (
                    cfg.lambda_plane_smooth * plane_smoothness(sp_planes)
                    + cfg.lambda_time_smooth * time_smoothness(tm_planes)
                    + cfg.lambda_time_l1 * time_l1(tm_planes)
                )

            out = render_frame(
                p_dict,
                networks,
                viewmat,
                K,
                t,
                W,
                H,
                means2d_perturbation=perturbation,
                max_intersections=max_intersections,
                info=True,
            )
            pred_rgb = out.rgb[0]
            pred_depth = out.depth[0, ..., 0]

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
            pairs = (out.required_intersections, out.overflow)
            return l_photo + cfg.lambda_depth * l_depth + l_tv + reg, (out.info.radii, pairs)

        return jax.value_and_grad(_loss_fn, argnums=(0, 1, 2, 3), has_aux=True)(
            raw_params, perturbation, hex_params, def_params
        )

    t0 = time.perf_counter()
    last_loss = 0.0
    max_intersections = None

    update = nnx.jit(lambda optimizer, module, grads: optimizer.update(module, grads))

    for step in range(total_steps):
        sched = scheduler.step(step, num_frames)
        fi = sched.frame_index
        n = int(params["means"].get_value().shape[0])

        raw_params = {k: v.get_value() for k, v in params.items()}
        perturbation = jnp.zeros((1, n, 2), dtype=jnp.float32)
        overflow = True
        while overflow:
            (loss, (radii, pairs)), (p_grads, m2d_grad, h_grads, d_grads) = _value_and_grad(
                raw_params,
                perturbation,
                nnx.state(hexplane, nnx.Param),
                nnx.state(deform_net, nnx.Param),
                (images[fi], depths[fi], masks[fi], Ks[fi], viewmats[fi], times[fi]),
                fine=sched.stage == "fine",
                max_intersections=max_intersections,
            )
            required, overflow = (int(value) for value in jax.device_get(pairs))
            if overflow:
                # A compiled function has a fixed capacity for the (tile, Gaussian) pairs.
                max_intersections = 1 << (required - 1).bit_length()
        info = {
            "radii": radii,
            "width": W,
            "height": H,
            "n_cameras": 1,
            "means2d": perturbation,
            "means2d_grad": m2d_grad,
        }

        strategy.step_pre_backward(params, splat_opts, strategy_state, step, info)
        vis = jnp.any(jnp.all(radii > 0, axis=-1), axis=0)
        for name, opt in splat_opts.items():
            opt.step(visibility=vis, grads=p_grads[name])
        if sched.stage == "fine":
            update(hex_opt, hexplane, h_grads)
            update(deform_opt, deform_net, d_grads)
        strategy.step_post_backward(params, splat_opts, strategy_state, step, info, packed=False)
        if params["means"].get_value().shape[0] != n:
            _value_and_grad.clear_cache()  # each number of Gaussians compiles its own function

        last_loss = float(loss)
        if (step + 1) % max(cfg.log_every, 1) == 0 or step == 0 or step == total_steps - 1:
            print(
                f"4DGS [{sched.stage:6s}] Step {step + 1:4d}/{total_steps} | "
                f"frame={fi} | N={params['means'].get_value().shape[0]} | Loss={last_loss:.4f}"
            )

    elapsed = time.perf_counter() - t0
    print(f"4DGS training finished in {elapsed:.2f}s | Final Loss={last_loss:.4f}")
    result = {
        "loss": last_loss,
        "num_gaussians": float(params["means"].get_value().shape[0]),
    }

    raw_params = {k: v.get_value() for k, v in params.items()}
    networks = (hexplane, deform_net) if cfg.fine_steps > 0 else None
    cameras = [(viewmats, Ks, times)]
    if bundle["test_frames"] is not None:
        t_images, t_masks, t_Ks, t_viewmats, t_times = bundle["test_frames"]
        cameras.append((t_viewmats, t_Ks, t_times))
        psnrs = []
        for i, gt_rgb in enumerate(t_images):
            out = render_frame(raw_params, networks, t_viewmats[i], t_Ks[i], t_times[i], W, H)
            # The mask leaves out the surgical tools.
            rgb = jnp.clip(out.rgb[0], 0.0, 1.0)
            psnrs.append(float(psnr(rgb, gt_rgb, mask=t_masks[i][..., None])))
        result["val_psnr"] = float(np.mean(psnrs))
        print(f"Val ({len(psnrs)} frames) | PSNR={result['val_psnr']:.2f} dB")

    if cfg.save_ckpt:
        path = save_checkpoint(
            cfg.result_dir / "ckpt",
            splats=params,
            step=total_steps - 1,
            aux_state={
                name: {
                    "params": {
                        ".".join(map(str, key)): value.get_value()
                        for key, value in nnx.to_flat_state(nnx.state(module, nnx.Param))
                    }
                }
                for name, module in (("hexplane", hexplane), ("deform_net", deform_net))
            },
            metadata={"config": cfg, "hex_bounds": hexplane.bounds},
        )
        print(f"Saved the model to {path}")
    if cfg.save_gif:
        gif_viewmats, gif_Ks, gif_times = (jnp.concatenate(x) for x in zip(*cameras, strict=True))
        frames = []
        for i in np.argsort(np.asarray(gif_times)):
            out = render_frame(raw_params, networks, gif_viewmats[i], gif_Ks[i], gif_times[i], W, H)
            rgb = np.clip(np.asarray(out.rgb[0]) * 255.0, 0.0, 255.0).astype(np.uint8)
            frames.append(Image.fromarray(rgb))
        cfg.result_dir.mkdir(parents=True, exist_ok=True)
        path = cfg.result_dir / "preview.gif"
        frames[0].save(path, save_all=True, append_images=frames[1:], duration=100, loop=0)
        print(f"Saved {len(frames)} frames to {path}")
    return result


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
    parser.add_argument(
        "--init_max_points",
        type=int,
        default=512,
        help="Largest number of initial Gaussians (default: 512, in gsplat 50000)",
    )
    parser.add_argument("--num_frames", type=int, default=6)
    parser.add_argument("--width", type=int, default=64)
    parser.add_argument("--height", type=int, default=64)
    parser.add_argument("--depth_mode", choices=["binocular", "monocular"], default="binocular")
    parser.add_argument("--result_dir", type=Path, default=Path("results/dynamic_surgical_trainer"))
    parser.add_argument(
        "--save_ckpt",
        action="store_true",
        help="Save the Gaussians, the HexPlane field and the deformation network to "
        "<result_dir>/ckpt",
    )
    parser.add_argument(
        "--save_gif", action="store_true", help="Render all frames to <result_dir>/preview.gif"
    )
    parser.add_argument("--log_every", type=int, default=5)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    run_dynamic_training(Config(**vars(args)))


if __name__ == "__main__":
    main()
