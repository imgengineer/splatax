# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""High-level train() loop and splatax-train CLI entrypoint."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
from jax import Array

from ..data._colmap import _resize_training_frames
from ..data._loading import (
    DEFAULT_NUM_WORKERS,
    Frame,
    close_dataloader_iterator,
    make_u8_to_f32_transfer,
    parse_cache_images_arg,
    prefetch_to_device,
    training_frame_dataloader,
)
from ._config import TrainConfig, create_splats_from_points, parse_resolution_schedule_arg


def train(
    frames: list[Frame],
    points: Array,
    colors: Array,
    config: TrainConfig | None = None,
    *,
    val_frames: list[Frame] | None = None,
    output_ply: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    save_steps: Sequence[int] = (),
    eval_steps: Sequence[int] = (),
    log_every: int = 500,
) -> Any:
    """Train a Gaussian splat scene from COLMAP frames and initial points.

    The scene scale of the :class:`~splatax.training.Trainer` is 1.1 times the largest distance of
    a camera from the mean camera position, as in gsplat. With ``resume_from``, it is that of the
    checkpoint. The image loss leaves out the pixels where ``Frame.mask`` is false.
    """
    cfg = config or TrainConfig()
    if not frames:
        raise ValueError("frames must be non-empty")
    cam_centers = np.stack([f.camera.center for f in frames], axis=0)
    extent = float(np.linalg.norm(cam_centers - cam_centers.mean(axis=0), axis=-1).max())
    # As in gsplat. The cameras of a single position have no extent.
    scene_scale = 1.1 * extent if extent > 0.0 else 1.0
    scene = create_splats_from_points(
        points,
        colors,
        sh_degree=cfg.sh_degree,
        init_opacity=cfg.init_opacity,
        init_scale=cfg.init_scale,
    )
    num_cameras = max((int(f.camera_idx) for f in frames), default=0) + 1
    from . import _trainer as _trainer_mod

    trainer = _trainer_mod.Trainer(
        scene,
        cfg,
        scene_scale=scene_scale,
        num_views=len(frames),
        num_cameras=num_cameras,
    )
    start_step = 0
    if resume_from is not None:
        start_step = trainer.load_checkpoint(resume_from) + 1

    save_set = {int(s) for s in save_steps}
    eval_set = {int(s) for s in eval_steps}

    if cfg.max_steps > start_step:
        viewmats_dev = [jnp.asarray(f.camera.viewmat[None], dtype=jnp.float32) for f in frames]
        Ks_dev = [jnp.asarray(f.camera.K[None], dtype=jnp.float32) for f in frames]
        rad_dev = [
            (
                jnp.asarray(f.camera.radial_coeffs[None], dtype=jnp.float32)
                if f.camera.radial_coeffs is not None
                else None
            )
            for f in frames
        ]
        tan_dev = [
            (
                jnp.asarray(f.camera.tangential_coeffs[None], dtype=jnp.float32)
                if f.camera.tangential_coeffs is not None
                else None
            )
            for f in frames
        ]
        img_ids_dev = [jnp.asarray([i], dtype=jnp.int32) for i in range(len(frames))]
        cam_ids_dev = [jnp.asarray([int(f.camera_idx)], dtype=jnp.int32) for f in frames]
        depths_dev: list[dict[str, Array]] = []
        if cfg.depth_loss:
            # Pad all frames to the same number of samples, so that they share a compiled step.
            # The loss leaves out samples with the depth 0.
            num_samples = max(
                len(f.depth_values) if f.depth_values is not None else 0 for f in frames
            )
            for f in frames:
                depth_points = np.zeros((num_samples, 2), dtype=np.float32)
                depth_values = np.zeros((num_samples,), dtype=np.float32)
                if f.depth_points is not None and f.depth_values is not None:
                    depth_points[: len(f.depth_values)] = f.depth_points
                    depth_values[: len(f.depth_values)] = f.depth_values
                depths_dev.append(
                    {
                        "depth_points": jnp.asarray(depth_points),
                        "depth_values": jnp.asarray(depth_values),
                    }
                )

        masks_dev: list[tuple[Array, int]] = []
        if any(f.mask is not None for f in frames):
            # All frames get a mask, so that they share a compiled step. The frames of a camera
            # have the same one, but every image can have its own camera: store the masks as bits.
            stored: dict[tuple[int, int, int], tuple[Array, int]] = {}
            for f in frames:
                size = (f.camera.height, f.camera.width)
                key = (id(f.mask), *size)
                if key not in stored:
                    mask = np.ones(size, dtype=np.bool_) if f.mask is None else f.mask
                    bits = jnp.asarray(np.packbits(mask, axis=-1)[None])
                    stored[key] = (bits, mask.shape[-1])
                masks_dev.append(stored[key])

        u8_to_f32 = make_u8_to_f32_transfer()
        loader = training_frame_dataloader(
            frames,
            steps=cfg.max_steps,
            seed=cfg.seed,
            start_step=start_step,
            shuffle=True,
            cache_images=cfg.cache_images,
            pin_memory=True,
            worker_count=cfg.num_workers,
        )
        data_iter = iter(loader)
        data_iter.start_prefetch()

        need_view_ids = cfg.pose_opt or cfg.post_processing != "none"
        completed = False
        try:
            for offset, (frame_idx, rgb_u8) in enumerate(prefetch_to_device(data_iter)):
                step = start_step + offset
                target = u8_to_f32(rgb_u8)
                f_i = int(frame_idx)
                frame_obj = frames[f_i]
                should_log = (log_every > 0 and step % log_every == 0) or step == cfg.max_steps - 1
                step_kwargs: dict[str, Any] = {}
                if need_view_ids:
                    step_kwargs["image_ids"] = img_ids_dev[f_i]
                    step_kwargs["camera_ids"] = cam_ids_dev[f_i]
                if cfg.depth_loss:
                    step_kwargs.update(depths_dev[f_i])
                if masks_dev:
                    bits, width = masks_dev[f_i]
                    step_kwargs["mask"] = jnp.unpackbits(bits, axis=-1, count=width)
                if frame_obj.camera.camera_model != "pinhole":
                    step_kwargs["camera_model"] = frame_obj.camera.camera_model
                if rad_dev[f_i] is not None:
                    step_kwargs["radial_coeffs"] = rad_dev[f_i]
                if tan_dev[f_i] is not None:
                    step_kwargs["tangential_coeffs"] = tan_dev[f_i]
                metrics = trainer.train_step(
                    step,
                    viewmats_dev[f_i],
                    Ks_dev[f_i],
                    target,
                    sync_loss=should_log,
                    **step_kwargs,
                )
                if should_log:
                    print(
                        f"step={step} loss={metrics['loss']:.4f} gaussians={metrics['num_gaussians']}",
                        flush=True,
                    )
                if checkpoint_dir is not None and (step + 1) in save_set:
                    trainer.save_checkpoint(
                        Path(checkpoint_dir) / f"step_{step + 1:06d}", step=step
                    )
                if val_frames and (step + 1) in eval_set:
                    ev = trainer.evaluate(val_frames)
                    print(
                        f"[eval step={step + 1}] PSNR={ev['psnr']:.2f} "
                        f"SSIM={ev['ssim']:.4f} LPIPS={ev['lpips']:.4f}",
                        flush=True,
                    )
            completed = True
        finally:
            if not completed:
                close_dataloader_iterator(data_iter)

    if output_ply is not None:
        trainer.export(output_ply)
    return trainer


def main(argv: list[str] | None = None) -> None:
    """Run the ``splatax-train`` command-line trainer.

    Parses ``argv`` (``sys.argv[1:]`` when ``None``), loads the COLMAP scene directory given as
    the positional argument, builds a :class:`~splatax.training.TrainConfig` from the options
    and calls :func:`~splatax.training.train`. The trained splats are written as PLY to
    ``--output`` (``splats.ply`` by default). With ``--checkpoint-dir``, a checkpoint is saved
    after each step in ``--save-steps`` (7000 by default) and after the last step; with
    ``--test-every N``, every ``N``-th view is held out and evaluated after the last step.
    ``--strategy mcmc`` also selects the initialization and the regularization of 3DGS-MCMC.
    ``splatax-train --help`` lists all options.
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
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--mode", choices=("3dgs", "2dgs", "3dgut"), default="3dgs")
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42)")
    parser.add_argument(
        "--sh-degree", type=int, choices=range(5), default=3, help="Highest SH degree (default: 3)"
    )
    parser.add_argument(
        "--antialiased", action="store_true", help="Mip-Splatting antialiasing (3DGS only)"
    )
    parser.add_argument("--strategy", choices=("default", "mcmc"), default="default")
    parser.add_argument(
        "--absgrad",
        action="store_true",
        help="Densify by the sum of absolute gradients as in AbsGS (--strategy default)",
    )
    parser.add_argument(
        "--grow-grad2d",
        type=float,
        default=0.0002,
        help="Gradient above which --strategy default clones or splits a Gaussian (default: "
        "0.0002, with --absgrad 0.0006)",
    )
    parser.add_argument(
        "--prune-opa",
        type=float,
        default=0.005,
        help="Opacity below which --strategy default removes a Gaussian (default: 0.005, with "
        "--mode 2dgs 0.05)",
    )
    parser.add_argument(
        "--init-opacity", type=float, default=0.1, help="Default: 0.1, with --strategy mcmc 0.5"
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
        help="Maximum number of Gaussians with --strategy mcmc (default: 1000000)",
    )
    parser.add_argument(
        "--means-lr-final",
        type=float,
        default=1.6e-6,
        help="Learning rate of the positions at the last step, after an exponential decay from "
        "1.6e-4 (default: 1.6e-6)",
    )
    parser.add_argument(
        "--shN-moment-dtype",
        dest="shN_moment_dtype",
        choices=("float32", "bfloat16", "bfloat16_row", "rmsprop_row"),
        default="float32",
        help=(
            "SelectiveAdam moment storage for higher-order SH (shN): float32 (default), "
            "bfloat16 (BF16 m + stochastic-rounded BF16 v), bfloat16_row "
            "(BF16 m + per-Gaussian FP32 scalar v), or rmsprop_row "
            "(drop m, keep per-Gaussian FP32 scalar v and skip zero-grad shN updates)."
        ),
    )
    parser.add_argument(
        "--shn-active-ratio",
        type=float,
        default=1.0,
        help=(
            "Fraction of Gaussians keeping active higher-order SH via v_row Fisher gating "
            "in (0, 1]; requires bfloat16_row or rmsprop_row when < 1.0 (default: 1.0)."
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
            "'4000:4,10000:2' (default: disabled)."
        ),
    )
    parser.add_argument(
        "--use-bucketing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pad per-Gaussian tensors to capacity buckets, so that a new Gaussian count rarely "
        "needs a new compilation (default: enabled, required by grow-budget/post-prune).",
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
            "Optional DefaultStrategy quadratic Gaussian budget ceiling via top-k grad2d "
            "(requires --strategy default and bucketing)."
        ),
    )
    parser.add_argument(
        "--post-prune-every",
        type=int,
        default=0,
        help=(
            "Opacity pruning interval after refine_stop_iter for DefaultStrategy; "
            "0 disables (requires bucketing and --post-prune-stop-iter)."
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
        help="Opacity threshold used during post-densification pruning (default: 0.015).",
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
        default="false",
        help="Cache decoded uint8 training images in Host RAM / pinned_host (true/false/auto)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of Grain DataLoader worker processes when streaming from disk (default: 4)",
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
        help="Do not use the persistent compilation cache (see splatax.utils."
        "enable_compilation_cache; SPLATAX_COMPILATION_CACHE=0 does the same)",
    )
    args = parser.parse_args(argv)
    if args.strategy == "mcmc":
        # The settings of 3DGS-MCMC. Options given on the command line take precedence.
        parser.set_defaults(init_opacity=0.5, init_scale=0.1, opacity_reg=0.01, scale_reg=0.01)
    if args.absgrad:
        parser.set_defaults(grow_grad2d=0.0006)
    if args.mode == "2dgs":
        parser.set_defaults(prune_opa=0.05)  # as in gsplat and the official 2DGS code
    args = parser.parse_args(argv)
    if not args.no_compilation_cache:
        from ._compilation_cache import enable_compilation_cache

        enable_compilation_cache()
    if args.antialiased and args.mode != "3dgs":
        parser.error("--antialiased requires --mode 3dgs")
    if args.resolution != -1 and args.resolution <= 0:
        parser.error("--resolution must be -1 or positive")
    if args.bucket_step is not None and args.bucket_step <= 0:
        parser.error("--bucket-step must be positive")
    if args.bucket_step is not None and not args.use_bucketing:
        parser.error("--bucket-step cannot be used with --no-use-bucketing")
    try:
        resolution_schedule = parse_resolution_schedule_arg(args.resolution_schedule)
    except ValueError as exc:
        parser.error(str(exc))

    from . import _trainer as _trainer_mod

    val_frames: list[Frame] | None = None
    if args.factor is not None or args.normalize or args.test_every > 0 or args.depth_loss:
        colmap_parser = _trainer_mod.ColmapParser(
            args.scene,
            factor=args.factor or 1,
            normalize=args.normalize,
            test_every=max(args.test_every, 1) if args.test_every > 0 else 8,
            undistort=not args.no_undistort,
            images_dir=args.images if args.images != "images" else None,
        )
        split_train: Literal["train", "all"] = "train" if args.test_every > 0 else "all"
        frames = _trainer_mod.ColmapDataset(
            colmap_parser, split=split_train, load_depths=args.depth_loss
        ).to_frames()
        if args.test_every > 0:
            val_frames = _trainer_mod.ColmapDataset(colmap_parser, split="val").to_frames()
        if args.factor is None:
            frames = _resize_training_frames(frames, args.resolution)
            if val_frames:
                val_frames = _resize_training_frames(val_frames, args.resolution)
        points = jnp.asarray(colmap_parser.points, dtype=jnp.float32)
        colors = jnp.asarray(colmap_parser.points_rgb, dtype=jnp.float32) / 255.0
    else:
        frames = _trainer_mod.load_colmap_images(
            args.scene,
            args.images,
            resolution=args.resolution,
            undistort=not args.no_undistort,
        )
        points, colors = _trainer_mod.load_colmap_points(args.scene)

    cfg = TrainConfig(
        max_steps=args.steps,
        seed=args.seed,
        mode=args.mode,
        sh_degree=args.sh_degree,
        antialiased=args.antialiased,
        strategy=args.strategy,
        absgrad=args.absgrad,
        grow_grad2d=args.grow_grad2d,
        prune_opa=args.prune_opa,
        init_opacity=args.init_opacity,
        init_scale=args.init_scale,
        opacity_reg=args.opacity_reg,
        scale_reg=args.scale_reg,
        normal_loss_weight=args.normal_loss_weight,
        normal_start_iter=args.normal_start_iter,
        dist_loss_weight=args.dist_loss_weight,
        dist_start_iter=args.dist_start_iter,
        cap_max=args.cap_max,
        means_lr_final=args.means_lr_final,
        shN_moment_dtype=args.shN_moment_dtype,
        shn_active_ratio=args.shn_active_ratio,
        shn_active_start_iter=args.shn_active_start_iter,
        shn_active_update_every=args.shn_active_update_every,
        resolution_schedule=resolution_schedule,
        tile_bwd_keep_ratio=args.tile_bwd_keep_ratio,
        tile_bwd_start_iter=args.tile_bwd_start_iter,
        tile_bwd_stop_iter=args.tile_bwd_stop_iter,
        use_bucketing=args.use_bucketing,
        bucket_step=args.bucket_step,
        grow_budget_max=args.grow_budget_max,
        post_prune_every=args.post_prune_every,
        post_prune_stop_iter=args.post_prune_stop_iter,
        post_prune_opa=args.post_prune_opa,
        pose_opt=args.pose_opt,
        depth_loss=args.depth_loss,
        post_processing=args.post_processing,
        deterministic=args.deterministic,
        cache_images=parse_cache_images_arg(args.cache_images),
        num_workers=args.num_workers,
        normalize=args.normalize,
    )
    save_steps = (*args.save_steps, args.steps) if args.checkpoint_dir is not None else ()
    eval_steps = (*args.eval_steps, args.steps) if val_frames else ()
    _trainer_mod.train(
        frames,
        points,
        colors,
        cfg,
        val_frames=val_frames,
        output_ply=args.output,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        save_steps=save_steps,
        eval_steps=eval_steps,
    )
