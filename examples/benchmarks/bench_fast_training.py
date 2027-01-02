# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Measure fast training and score held-out views of one Mip-NeRF 360 scene.

Run each setting in its own process, on an idle GPU. The first run compiles the steps.
The timed loop includes the optimizer, densification and sorting. It excludes input
preparation, initialization, evaluation and saving. All images must fit in host memory.

    uv run python examples/benchmarks/bench_fast_training.py data/counter --factor 2
    uv run python examples/benchmarks/bench_fast_training.py data/counter --factor 2 \\
        --fewer-gaussians --steps 1000 --output-json results/fewer_counter.json

Use --repeats 0 for a single quality check without timing. PSNR, SSIM and AlexNet LPIPS
use the final run and 8-bit RGB to allow a direct comparison with rendered PNG files.
With --fewer-gaussians, --post-prune-opa sets the final pruning budget and
--final-prune-metric selects the rows to remove, as in splatax-train.
The rendering metric is the median of synchronized views over --repeats passes after
a separate warm-up. Pretrained LPIPS weights are required. Use the same dataset and
compilation settings for both cases.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
import time
import warnings
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from splatax import Gaussians, __version__, io, render
from splatax._src.backend import use_cute, use_pallas
from splatax.data import ColmapDataset, ColmapParser, Frame
from splatax.metrics import LPIPS, compute_image_metrics
from splatax.train import TrainConfig, _loop, create_state, enable_compilation_cache, train_step


def _score(
    model: Gaussians, frames: list[Frame], lpips: LPIPS, *, repeats: int
) -> tuple[dict[str, float], list[list[float]]]:
    """Keep image decoding and LPIPS out of the timed rendering passes."""
    cameras = [f.camera.to_cameras() for f in frames]
    if repeats:
        for camera in cameras:
            jax.block_until_ready(render(model, camera))
    render_ms = []
    for _ in range(repeats):
        samples = []
        for camera in cameras:
            start = time.perf_counter()
            jax.block_until_ready(render(model, camera))
            samples.append(1000 * (time.perf_counter() - start))
        render_ms.append(samples)
    scores = []
    for frame, camera in zip(frames, cameras, strict=True):
        image = render(model, camera).rgb
        assert image is not None
        pred = jnp.floor(jnp.clip(image[0], 0, 1) * 255 + 0.5) / 255
        target = jnp.asarray(frame.load_rgb(), dtype=jnp.float32) / 255
        if frame.mask is not None:
            mask = jnp.asarray(frame.mask[..., None])
            pred, target = jnp.where(mask, pred, 0), jnp.where(mask, target, 0)
        scores.append(compute_image_metrics(pred, target, lpips_fn=lpips))
    result = {name: statistics.mean(row[name] for row in scores) for name in scores[0]}
    if render_ms:
        result["median_render_ms"] = statistics.median(t for row in render_ms for t in row)
    return result, render_ms


def _train(
    config: TrainConfig,
    frames: list[Frame],
    initial: Gaussians,
    repeats: int,
) -> tuple[Gaussians, dict]:
    """Use the CLI's camera, resolution and batch schedules, with the batches ready in memory."""
    centers = np.stack([f.camera.center for f in frames])
    extent = float(np.linalg.norm(centers - centers.mean(axis=0), axis=-1).max())
    schedule = _loop._schedule(frames, config)
    makers = {
        factor: _loop._batch_maker(frames, config, factor)
        for factor in {s.factor for s in schedule}
    }
    batches = list(_loop._batches(frames, config, 0, schedule, makers))
    if len(batches) != config.max_steps:
        raise RuntimeError("Training images ended before the last step")
    jax.block_until_ready(batches)
    runs = []
    for run in range(1 + repeats):
        state = create_state(
            initial,
            config,
            scene_scale=1.1 * extent if extent > 0 else 1.0,
            num_views=len(frames),
            num_cameras=1 + max(f.camera_idx for f in frames),
        )
        jax.block_until_ready(state)
        if run:
            start = time.perf_counter()
        for batch in batches:
            state, metrics = train_step(state, batch)
        jax.block_until_ready(state)
        if run:
            elapsed = time.perf_counter() - start
            runs.append({"seconds": elapsed, "gaussians": int(state.num_gaussians)})
        if run != repeats:
            del state
    result = {
        "images_processed": sum(s.num for s in schedule),
        "gaussians": int(state.num_gaussians),
        "loss": float(metrics.loss),
        "timed_runs": runs,
    }
    if runs:
        result["median_seconds"] = statistics.median(item["seconds"] for item in runs)
    memory = jax.devices()[0].memory_stats()
    if memory and "peak_bytes_in_use" in memory:
        result["peak_training_bytes"] = int(memory["peak_bytes_in_use"])
    return state.gaussians, result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--factor", type=int, required=True, help="2 indoors and 4 outdoors")
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument(
        "--steps-scaler",
        "--steps_scaler",
        type=float,
        default=1.0,
        help="Multiply the training, SH, refinement, save and evaluation schedules by this "
        "factor after applying the strategy defaults (gsplat convention, default: 1).",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fewer-gaussians", action="store_true")
    parser.add_argument("--cap-max", type=int, help="Upper limit on Gaussian growth")
    parser.add_argument("--grow-grad2d", type=float, help="Gradient threshold for splitting")
    parser.add_argument("--post-prune-opa", type=float, help="Final opacity threshold")
    parser.add_argument("--final-prune-metric", choices=("importance", "opacity"))
    parser.add_argument("--repeats", type=int, default=3, help="Runs to time after the warm-up")
    parser.add_argument("--output-json", type=Path)
    parser.add_argument("--output-ply", type=Path)
    args = parser.parse_args(argv)
    if args.steps < 1 or args.repeats < 0 or args.factor < 1:
        parser.error("--steps and --factor must be positive and --repeats nonnegative")
    if args.cap_max is not None and args.cap_max < 1:
        parser.error("--cap-max must be positive")
    if not args.fewer_gaussians and (
        args.post_prune_opa is not None or args.final_prune_metric is not None
    ):
        parser.error("--post-prune-opa and --final-prune-metric require --fewer-gaussians")
    config = TrainConfig.fast(
        args.steps,
        fewer_gaussians=args.fewer_gaussians,
        seed=args.seed,
        cache_images=True,
        normalize=args.normalize,
    )
    overrides = {
        "cap_max": args.cap_max,
        "grow_grad2d": args.grow_grad2d,
        "final_prune_opa": args.post_prune_opa,
        "final_prune_metric": args.final_prune_metric,
    }
    try:
        strategy = dataclasses.replace(
            config.strategy, **{k: v for k, v in overrides.items() if v is not None}
        )
        config = dataclasses.replace(config, strategy=strategy).scaled_steps(args.steps_scaler)
    except ValueError as exc:
        parser.error(str(exc))
    enable_compilation_cache()
    lpips = LPIPS("alex", backend="pretrained")
    data = ColmapParser(args.scene, factor=args.factor, normalize=args.normalize, test_every=8)
    train, val = (ColmapDataset(data, split=split).to_frames() for split in ("train", "val"))
    if not train or not val:
        parser.error("The scene must contain both training and held-out views")
    initial = Gaussians.from_points(
        data.points,
        data.points_rgb.astype(np.float32) / 255,
        sh_degree=config.sh_degree,
        opacity=config.init_opacity,
        scale=config.init_scale,
    )
    # create_state copies its inputs from the host. Keep just one pristine CPU
    # copy for the next run, without pinning an extra model in device memory.
    initial = jax.device_get(initial)
    with warnings.catch_warnings():
        # A run which omitted some of the Gaussians is not comparable.
        warnings.filterwarnings("error", message=r".*dropped .*pairs", category=RuntimeWarning)
        model, result = _train(config, train, initial, args.repeats)
    if args.output_ply:
        io.save(args.output_ply, model)
    metrics, render_ms = _score(model, val, lpips, repeats=args.repeats)
    result.update(
        scene=args.scene.name,
        factor=args.factor,
        steps_scaler=args.steps_scaler,
        config=dataclasses.asdict(config),
        device=jax.devices()[0].device_kind,
        backend="pallas" if use_pallas() else "cute" if use_cute() else "jax",
        splatax_version=__version__,
        jax_version=jax.__version__,
        num_train=len(train),
        num_val=len(val),
        metrics=metrics,
        render_ms=render_ms,
        lpips_backend=lpips.backend_name,
    )
    report = json.dumps(result, indent=2, allow_nan=False)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
