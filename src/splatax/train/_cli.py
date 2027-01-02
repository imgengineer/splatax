# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""The ``splatax-train`` command."""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import functools
import threading
from collections.abc import Callable
from pathlib import Path
from typing import get_args

import jax.numpy as jnp
import numpy as np

from .._src.backend import use_pallas
from ..data._colmap import (
    ColmapDataset,
    ColmapParser,
    _resize_training_frames,
    load_colmap_images,
    load_colmap_points,
)
from ..data._loading import DEFAULT_NUM_WORKERS, Frame, parse_cache_images_arg
from ..densify import DefaultStrategy, FastStrategy, MCMCStrategy
from ._compilation_cache import enable_compilation_cache
from ._config import (
    Storage,
    TrainConfig,
    parse_batch_schedule_arg,
    parse_resolution_schedule_arg,
)
from ._loop import train_and_evaluate
from ._scaling import StepScaler


def main(argv: list[str] | None = None) -> None:
    """Run the ``splatax-train`` command.

    Loads the COLMAP scene given as the positional argument, builds a :class:`TrainConfig` from the
    options and calls :func:`train_and_evaluate`. The trained Gaussians are written as PLY to
    ``--output`` (``splats.ply`` by default). With ``--checkpoint-dir``, a checkpoint is saved
    after each step in ``--save-steps`` (7000 by default) and after the last step; with
    ``--test-every N``, every ``N``-th view is held out and evaluated after the last step.
    ``--strategy mcmc`` also selects the initialization and the regularization of 3DGS-MCMC, and
    ``--strategy fast`` the settings of :meth:`TrainConfig.fast`.
    ``splatax-train --help`` lists all options.

    Args:
        argv: Command-line arguments. ``None`` takes those of the process.
    """
    parser = argparse.ArgumentParser(description="Train 3DGS/2DGS/3DGUT with splatax")
    parser.add_argument("scene", type=Path, help="COLMAP scene directory")
    parser.add_argument("--images", default="images")
    size = parser.add_mutually_exclusive_group()
    size.add_argument(
        "--resolution",
        type=int,
        default=-1,
        help="Downsample by 1, 2, 4 or 8, or set a target width. The default (-1) reduces images "
        "wider than 1600 pixels to that width",
    )
    size.add_argument(
        "--factor",
        type=int,
        default=None,
        help="COLMAP downscale factor (uses ColmapParser); 1 keeps the full size",
    )
    parser.add_argument("--normalize", action="store_true", help="Normalize COLMAP world space")
    parser.add_argument(
        "--test-every", type=int, default=0, help="Hold out every N-th view for validation"
    )
    parser.add_argument(
        "--no-undistort", action="store_true", help="Keep native distortion for 3DGUT"
    )
    parser.add_argument(
        "--steps", type=int, default=30_000, help="Default: 30000, with --strategy fast 1000"
    )
    parser.add_argument(
        "--steps-scaler",
        "--steps_scaler",
        type=float,
        default=1.0,
        help="Multiply the training, SH, refinement, save and evaluation schedules by this "
        "factor after applying the strategy defaults (gsplat convention, default: 1).",
    )
    parser.add_argument("--mode", choices=("3dgs", "2dgs", "3dgut"), default="3dgs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--sh-degree", type=int, choices=range(5), default=3, help="Highest SH degree (default: 3)"
    )
    parser.add_argument(
        "--antialiased", action="store_true", help="Mip-Splatting antialiasing (3DGS only)"
    )
    parser.add_argument(
        "--strategy",
        choices=("default", "mcmc", "fast"),
        default="default",
        help="fast reaches the quality of the default training within 1000 steps with four images "
        "each (see splatax.train.TrainConfig.fast)",
    )
    parser.add_argument(
        "--fewer-gaussians",
        action="store_true",
        help="With --strategy fast, limit growth, penalize opacity entropy and prune at 75%%",
    )
    parser.add_argument(
        "--final-prune-metric",
        choices=("importance", "opacity"),
        help="With --fewer-gaussians, prune by estimated importance (default) or by opacity alone",
    )
    parser.add_argument(
        "--opacity-entropy",
        type=float,
        help="Opacity entropy weight for fast training (0.03 with --fewer-gaussians, otherwise 0)",
    )
    parser.add_argument(
        "--absgrad",
        action="store_true",
        help="Densify by the sum of absolute gradients as in AbsGS (--strategy default)",
    )
    parser.add_argument(
        "--grow-grad2d",
        type=float,
        default=0.0002,
        help="Gradient above which a Gaussian is cloned or split (default: 0.0002, with --absgrad "
        "0.0006, with --strategy fast 0.00045, with --fewer-gaussians 0.00055)",
    )
    parser.add_argument(
        "--prune-opa",
        type=float,
        default=0.005,
        help="Opacity below which a Gaussian is removed (default: 0.005, with --mode 2dgs 0.05)",
    )
    parser.add_argument(
        "--init-opacity",
        type=float,
        default=0.1,
        help="Default: 0.1, with --strategy mcmc 0.5, with --strategy fast 0.2",
    )
    parser.add_argument(
        "--init-scale",
        type=float,
        default=1.0,
        help="Factor on the initial scales (default: 1.0, with --strategy mcmc 0.1)",
    )
    parser.add_argument(
        "--opacity-reg",
        type=float,
        default=0.0,
        help="Weight of the opacity regularization (default: 0, with --strategy mcmc 0.01)",
    )
    parser.add_argument(
        "--scale-reg",
        type=float,
        default=0.0,
        help="Weight of the scale regularization (default: 0, with --strategy mcmc 0.01)",
    )
    parser.add_argument(
        "--normal-loss-weight",
        type=float,
        default=0.0,
        help="Weight of the normal consistency loss of --mode 2dgs (default: 0, typically 0.05)",
    )
    parser.add_argument(
        "--normal-start-iter",
        type=int,
        default=7000,
        help="Step after which the normal consistency loss starts (default: 7000)",
    )
    parser.add_argument(
        "--dist-loss-weight",
        type=float,
        default=0.0,
        help="Weight of the depth distortion loss of --mode 2dgs (default: 0, typically 0.01)",
    )
    parser.add_argument(
        "--dist-start-iter",
        type=int,
        default=3000,
        help="Step after which the depth distortion loss starts (default: 3000)",
    )
    parser.add_argument(
        "--cap-max",
        type=int,
        default=1_000_000,
        help="Largest number of Gaussians with --strategy mcmc (default: 1000000) and --strategy "
        "fast (2500000, or 1900000 with --fewer-gaussians)",
    )
    parser.add_argument(
        "--means-lr-final",
        type=float,
        default=1.6e-6,
        help="Learning rate of the positions at the last step, after an exponential decay from "
        "1.6e-4 (default: 1.6e-6, with --strategy fast 5e-6)",
    )
    parser.add_argument(
        "--storage",
        choices=get_args(Storage),
        default="compact",
        help=(
            "Types of the parameters and Adam moments between two steps: compact (higher-order SH "
            "as float16 with both moments in 16 bits, other moments as bfloat16), float32, or "
            "rmsprop_row (for the higher-order SH only one second moment per Gaussian) "
            "(default: compact)."
        ),
    )
    parser.add_argument(
        "--shN-update-every",
        dest="shN_update_every",
        type=int,
        default=10,
        help=(
            "Number of steps whose updates of the higher-order SH the GPU backends apply together, "
            "from 1 (update in every step) to 32 (default: 10)."
        ),
    )
    parser.add_argument(
        "--shn-active-ratio",
        type=float,
        default=1.0,
        help=(
            "Fraction of Gaussians keeping active higher-order SH via v_row Fisher gating "
            "in (0, 1]; requires --storage rmsprop_row when < 1.0 (default: 1.0)."
        ),
    )
    parser.add_argument(
        "--shn-active-start-iter",
        type=int,
        default=15_000,
        help="Iteration to enable v_row Fisher SH gating (default: 15000).",
    )
    parser.add_argument(
        "--shn-active-update-every",
        type=int,
        default=500,
        help="Refresh interval in steps for the v_row Fisher quantile threshold (default: 500).",
    )
    parser.add_argument(
        "--tile-bwd-keep-ratio",
        type=float,
        default=1.0,
        help=(
            "Fraction of 16x16 tiles retained during rasterization backward via gradient-norm "
            "importance sampling in (0, 1] (default: 1.0)."
        ),
    )
    parser.add_argument(
        "--tile-bwd-start-iter",
        type=int,
        default=0,
        help="Iteration to start tile backward importance sampling (default: 0).",
    )
    parser.add_argument(
        "--tile-bwd-stop-iter",
        type=int,
        default=None,
        help="Exclusive iteration to stop tile backward sampling for full-image cooldown.",
    )
    parser.add_argument(
        "--resolution-schedule",
        type=str,
        default="",
        help=(
            "Comma-separated 'until_step:factor' box-downsampling schedule, e.g. "
            "'4000:4,10000:2'. Disabled by default. At 1000 steps, --strategy fast uses "
            "'400:4,600:2' or '300:4,550:2' with --fewer-gaussians."
        ),
    )
    parser.add_argument(
        "--batch-schedule",
        type=str,
        default=None,
        help=(
            "Comma-separated 'until_step:num_images' multi-image step schedule, e.g. "
            "'800:4,1000:2'. Empty string disables multi-image batching. At 1000 steps, "
            "--strategy fast uses '800:4,1000:2'."
        ),
    )
    parser.add_argument(
        "--ssim-lambda",
        type=float,
        default=0.2,
        help="Weight of the SSIM loss (default: 0.2, with --strategy fast 0.65, "
        "with --fewer-gaussians 0.8)",
    )
    parser.add_argument(
        "--ssim-window",
        type=int,
        default=11,
        help="Odd SSIM window size in pixels, 3..11 on GPU (default: 11, with --strategy fast 3)",
    )
    parser.add_argument(
        "--l2-lambda",
        type=float,
        default=0.0,
        help="Weight of the MSE image loss term (default: 0.0, with --strategy fast 6.0)",
    )
    parser.add_argument(
        "--min-transmittance",
        type=float,
        default=1e-4,
        help="Transmittance cutoff for 3DGS rasterization (default: 1e-4, with --strategy fast 1e-3)",
    )
    parser.add_argument(
        "--tile-size",
        type=int,
        default=16,
        help="Rasterizer tile size in pixels (default: 16)",
    )
    parser.add_argument(
        "--lpips-net",
        choices=("alex", "vgg"),
        default="alex",
        help="Backbone network for LPIPS evaluation (default: alex)",
    )
    parser.add_argument(
        "--eval-color-correct",
        action="store_true",
        help="Apply affine color correction before computing validation metrics",
    )
    parser.add_argument(
        "--use-bucketing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pad per-Gaussian tensors to capacity buckets, so that a new Gaussian count rarely "
        "needs a new compilation (default: enabled).",
    )
    parser.add_argument(
        "--bucket-step",
        type=int,
        help="Use fixed-size capacity buckets (e.g. 1048576 for large scenes). "
        "Larger steps reduce JIT recompilation at the cost of extra padding.",
    )
    parser.add_argument(
        "--grow-budget-max",
        type=int,
        default=None,
        help=(
            "Highest number of Gaussians, which --strategy default approaches along a parabola by "
            "growing only those with the largest gradients (default: no limit)."
        ),
    )
    parser.add_argument(
        "--post-prune-every",
        type=int,
        default=0,
        help=(
            "Number of steps between two removals of transparent Gaussians after the "
            "densification of --strategy default, until --post-prune-stop-iter (default: 0, off)."
        ),
    )
    parser.add_argument(
        "--post-prune-stop-iter",
        type=int,
        default=0,
        help="Inclusive final iteration for post-densification opacity pruning (default: 0).",
    )
    parser.add_argument(
        "--post-prune-opa",
        type=float,
        default=0.015,
        help="Opacity threshold after densification (0.015 with --strategy default). "
        "With --fewer-gaussians it sets how many to remove at the last prune (default: 0.03).",
    )
    parser.add_argument("--pose-opt", action="store_true")
    parser.add_argument("--depth-loss", action="store_true")
    parser.add_argument(
        "--post-processing",
        choices=("none", "bilateral_grid", "ppisp"),
        default="none",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Bitwise-reproducible 3DGS gradients (see TrainConfig.deterministic)",
    )
    parser.add_argument(
        "--cache-images",
        nargs="?",
        const="true",
        default="auto",
        help="Keep the decoded images in host memory (true/false; default: auto, up to 4 GiB)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of processes that decode images that do not stay in memory (default: 4)",
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument(
        "--save-steps",
        type=int,
        nargs="*",
        default=[7000],
        help="Steps after which to save a checkpoint to --checkpoint-dir, in addition to the "
        "last step (default: 7000)",
    )
    parser.add_argument(
        "--eval-steps",
        type=int,
        nargs="*",
        default=[],
        help="Steps after which to evaluate the views held out by --test-every, in addition to the "
        "last step",
    )
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("splats.ply"))
    parser.add_argument(
        "--no-compilation-cache",
        action="store_true",
        help="Do not use the persistent compilation cache (see splatax.train."
        "enable_compilation_cache; SPLATAX_COMPILATION_CACHE=0 does the same)",
    )
    args = parser.parse_args(argv)
    if args.final_prune_metric is not None and not args.fewer_gaussians:
        parser.error("--final-prune-metric requires --fewer-gaussians")
    if args.strategy == "mcmc":
        # The settings of 3DGS-MCMC. Options given on the command line take precedence.
        parser.set_defaults(init_opacity=0.5, init_scale=0.1, opacity_reg=0.01, scale_reg=0.01)
    if args.strategy == "fast":
        fast = TrainConfig.fast(fewer_gaussians=args.fewer_gaussians)
        assert isinstance(fast.strategy, FastStrategy)
        parser.set_defaults(
            steps=fast.max_steps,
            init_opacity=fast.init_opacity,
            means_lr_final=fast.means_lr_final,
            grow_grad2d=fast.strategy.grow_grad2d,
            opacity_entropy=fast.opacity_entropy,
            post_prune_opa=fast.strategy.final_prune_opa,
            final_prune_metric=fast.strategy.final_prune_metric,
            cap_max=fast.strategy.cap_max,
            ssim_lambda=fast.ssim_lambda,
            ssim_window=fast.ssim_window,
            l2_lambda=fast.l2_lambda,
            min_transmittance=fast.min_transmittance,
        )
    elif args.fewer_gaussians or args.opacity_entropy is not None:
        parser.error("--fewer-gaussians and --opacity-entropy require --strategy fast")
    if args.absgrad and not args.fewer_gaussians:
        parser.set_defaults(grow_grad2d=0.0006)
    if args.mode == "2dgs":
        parser.set_defaults(prune_opa=0.05)  # as in gsplat and the official 2DGS code
    args = parser.parse_args(argv)
    if args.antialiased and args.mode != "3dgs":
        parser.error("--antialiased requires --mode 3dgs")
    if args.resolution != -1 and args.resolution <= 0:
        parser.error("--resolution must be -1 or positive")
    if args.bucket_step is not None and args.bucket_step <= 0:
        parser.error("--bucket-step must be positive")
    if args.bucket_step is not None and not args.use_bucketing:
        parser.error("--bucket-step cannot be used with --no-use-bucketing")
    if args.strategy != "default" and (args.grow_budget_max is not None or args.post_prune_every):
        parser.error("--grow-budget-max and --post-prune-every require --strategy default")
    try:
        scale = StepScaler(args.steps_scaler)
        config = _config(args).scaled_steps(scale.factor)
        save_steps = tuple(dict.fromkeys((*map(scale, args.save_steps), config.max_steps)))
        eval_steps = tuple(dict.fromkeys((*map(scale, args.eval_steps), config.max_steps)))
    except ValueError as exc:
        parser.error(str(exc))
    if not args.no_compilation_cache:
        enable_compilation_cache()
    # The GPU gets ready while this thread reads the scene.
    threading.Thread(target=_start_gpu).start()

    val_frames: list[Frame] = []
    if args.factor is not None or args.normalize or args.test_every > 0 or args.depth_loss:
        colmap = ColmapParser(
            args.scene,
            factor=args.factor or 1,
            normalize=args.normalize,
            test_every=args.test_every if args.test_every > 0 else 8,
            undistort=not args.no_undistort,
            images_dir=args.images if args.images != "images" else None,
        )
        frames = ColmapDataset(
            colmap,
            split="train" if args.test_every > 0 else "all",
            load_depths=args.depth_loss,
        ).to_frames()
        if args.test_every > 0:
            val_frames = ColmapDataset(colmap, split="val").to_frames()
        if args.factor is None:
            frames = _resize_training_frames(frames, args.resolution)
            val_frames = _resize_training_frames(val_frames, args.resolution)
        points = jnp.asarray(colmap.points)
        rgb = jnp.asarray(colmap.points_rgb.astype(np.float32) / 255.0)
    else:
        frames = load_colmap_images(
            args.scene,
            args.images,
            resolution=args.resolution,
            undistort=not args.no_undistort,
        )
        points, rgb = load_colmap_points(args.scene)

    train_and_evaluate(
        frames,
        points,
        rgb,
        config,
        val_frames=val_frames,
        output_ply=args.output,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        save_steps=save_steps,
        eval_steps=eval_steps,
    )


def _start_gpu() -> None:
    with contextlib.suppress(Exception):  # It occurs again when the training starts.
        use_pallas()


def _config(args: argparse.Namespace) -> TrainConfig:
    make: Callable[..., TrainConfig] = TrainConfig
    strategy: DefaultStrategy | FastStrategy | MCMCStrategy
    schedule: dict[str, tuple[tuple[int, int], ...]] = {
        "resolution_schedule": parse_resolution_schedule_arg(args.resolution_schedule)
    }
    if args.batch_schedule is not None:
        schedule["batch_schedule"] = parse_batch_schedule_arg(args.batch_schedule)
    if args.strategy == "fast":
        preset = TrainConfig.fast(args.steps, fewer_gaussians=args.fewer_gaussians)
        make = functools.partial(dataclasses.replace, preset)
        fast = preset.strategy
        assert isinstance(fast, FastStrategy)
        strategy = dataclasses.replace(
            fast,
            grow_grad2d=args.grow_grad2d,
            prune_opa=args.prune_opa,
            cap_max=args.cap_max,
            final_prune_opa=args.post_prune_opa,
            final_prune_metric=args.final_prune_metric,
        )
        if not args.resolution_schedule:
            schedule.pop("resolution_schedule", None)
    elif args.strategy == "mcmc":
        strategy = MCMCStrategy(cap_max=args.cap_max)
    else:
        strategy = DefaultStrategy(
            absgrad=args.absgrad,
            grow_grad2d=args.grow_grad2d,
            prune_opa=args.prune_opa,
            grow_budget_max=args.grow_budget_max,
            post_prune_every=args.post_prune_every,
            post_prune_stop_iter=args.post_prune_stop_iter,
            post_prune_opa=args.post_prune_opa,
        )
    return make(
        method=args.mode,
        strategy=strategy,
        max_steps=args.steps,
        seed=args.seed,
        sh_degree=args.sh_degree,
        antialiased=args.antialiased,
        init_opacity=args.init_opacity,
        init_scale=args.init_scale,
        opacity_reg=args.opacity_reg,
        opacity_entropy=args.opacity_entropy or 0.0,
        scale_reg=args.scale_reg,
        normal_loss_weight=args.normal_loss_weight,
        normal_start_iter=args.normal_start_iter,
        dist_loss_weight=args.dist_loss_weight,
        dist_start_iter=args.dist_start_iter,
        means_lr_final=args.means_lr_final,
        storage=args.storage,
        shN_update_every=args.shN_update_every,
        shn_active_ratio=args.shn_active_ratio,
        shn_active_start_iter=args.shn_active_start_iter,
        shn_active_update_every=args.shn_active_update_every,
        tile_bwd_keep_ratio=args.tile_bwd_keep_ratio,
        tile_bwd_start_iter=args.tile_bwd_start_iter,
        tile_bwd_stop_iter=args.tile_bwd_stop_iter,
        ssim_lambda=args.ssim_lambda,
        ssim_window=args.ssim_window,
        l2_lambda=args.l2_lambda,
        min_transmittance=args.min_transmittance,
        tile_size=args.tile_size,
        lpips_net=args.lpips_net,
        eval_color_correct=args.eval_color_correct,
        use_bucketing=args.use_bucketing,
        bucket_step=args.bucket_step,
        pose_opt=args.pose_opt,
        depth_loss=args.depth_loss,
        post_processing=args.post_processing,
        deterministic=args.deterministic,
        cache_images=parse_cache_images_arg(args.cache_images),
        num_workers=args.num_workers,
        normalize=args.normalize,
        **schedule,
    )
