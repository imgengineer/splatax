# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Training on the images of a data set."""

from __future__ import annotations

import contextlib
from collections.abc import Generator, Sequence
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import io
from ..data._loading import (
    Frame,
    close_dataloader_iterator,
    make_u8_to_f32_transfer,
    prefetch_to_device,
    training_frame_dataloader,
)
from ..gaussians import Gaussians
from ._batch import Batch
from ._checkpoint import load_checkpoint, save_checkpoint
from ._config import TrainConfig
from ._eval import evaluate
from ._state import TrainState, create_state
from ._train_step import train_step


def train_and_evaluate(
    frames: list[Frame],
    points: Array,
    rgb: Array,
    config: TrainConfig = TrainConfig(),
    *,
    val_frames: Sequence[Frame] = (),
    output_ply: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    save_steps: Sequence[int] = (),
    eval_steps: Sequence[int] = (),
    log_every: int = 500,
) -> tuple[TrainState, dict[int, dict[str, float]]]:
    """Train Gaussians on posed images, starting with one Gaussian for each point.

    The scale of the scene (see :func:`create_state`) is 1.1 times the largest distance of a camera
    from the mean camera position. The image loss leaves out the pixels where ``Frame.mask`` is
    false.

    Args:
        frames: Training images with their cameras, for example of
            :func:`splatax.data.load_colmap_images`.
        points: Points of the scene, ``(N, 3)``.
        rgb: Their colors between 0 and 1, ``(N, 3)``.
        config: Settings.
        val_frames: Held-out images.
        output_ply: PLY file to write at the end.
        checkpoint_dir: Directory for the checkpoints, which are named ``step_000000``.
        resume_from: Checkpoint to continue.
        save_steps: Numbers of steps after which to save a checkpoint to ``checkpoint_dir``.
        eval_steps: Numbers of steps after which to :func:`evaluate` the held-out images.
        log_every: Number of steps between two printed lines; 0 prints only the last step.

    Returns:
        The state after ``config.max_steps`` steps, and the metrics of each evaluation by its number
        of steps.
    """
    if not frames:
        raise ValueError("frames must not be empty")
    centers = np.stack([f.camera.center for f in frames])
    extent = float(np.linalg.norm(centers - centers.mean(axis=0), axis=-1).max())
    gaussians = Gaussians.from_points(
        points,
        rgb,
        sh_degree=config.sh_degree,
        opacity=config.init_opacity,
        scale=config.init_scale,
    )
    state = create_state(
        gaussians,
        config,
        # Cameras at a single position have no extent.
        scene_scale=1.1 * extent if extent > 0.0 else 1.0,
        num_views=len(frames),
        num_cameras=max(f.camera_idx for f in frames) + 1,
    )
    del gaussians
    if resume_from is not None:
        state = load_checkpoint(resume_from, state)

    evaluations = {}
    with contextlib.closing(_batches(frames, config, state.step)) as batches:
        for batch in batches:
            state, metrics = train_step(state, batch)
            step = state.step
            if (log_every > 0 and (step - 1) % log_every == 0) or step == config.max_steps:
                print(
                    f"step={step - 1} loss={float(metrics.loss):.4f} "
                    f"gaussians={metrics.num_gaussians}",
                    flush=True,
                )
            if checkpoint_dir is not None and step in save_steps:
                save_checkpoint(Path(checkpoint_dir) / f"step_{step:06d}", state)
            if val_frames and step in eval_steps:
                evaluations[step] = result = evaluate(state, val_frames)
                print(
                    f"[eval step={step}] PSNR={result['psnr']:.2f} "
                    f"SSIM={result['ssim']:.4f} LPIPS={result['lpips']:.4f}",
                    flush=True,
                )
    if output_ply is not None:
        io.save(output_ply, state.gaussians)
    return state, evaluations


def _batches(frames: list[Frame], config: TrainConfig, start: int) -> Generator[Batch, None, None]:
    """The training images of the steps from ``start`` to ``config.max_steps``, in random order."""
    if start >= config.max_steps:
        return
    cameras = [f.camera.to_cameras() for f in frames]
    ids = [
        (jnp.asarray([i], dtype=jnp.int32), jnp.asarray([f.camera_idx], dtype=jnp.int32))
        for i, f in enumerate(frames)
    ]
    depths = _depth_samples(frames) if config.depth_loss else None
    masks = _packed_masks(frames)
    as_float = make_u8_to_f32_transfer()
    loader = iter(
        training_frame_dataloader(
            frames,
            steps=config.max_steps,
            seed=config.seed,
            start_step=start,
            cache_images=config.cache_images,
            worker_count=config.num_workers,
        )
    )
    loader.start_prefetch()
    try:
        for index, rgb in prefetch_to_device(loader):
            i = int(index)
            batch = Batch(cameras[i], as_float(rgb), *ids[i])
            if depths is not None:
                batch = batch._replace(depth_points=depths[i][0], depth_values=depths[i][1])
            if masks is not None:
                bits, width = masks[i]
                batch = batch._replace(mask=jnp.unpackbits(bits, axis=-1, count=width))
            yield batch
    finally:
        close_dataloader_iterator(loader)


def _depth_samples(frames: list[Frame]) -> list[tuple[Array, Array]]:
    """Points and depths of all frames, padded to the same number of samples.

    The frames then share a compiled step. The loss leaves out samples with the depth 0.
    """
    num_samples = max(0 if f.depth_values is None else len(f.depth_values) for f in frames)
    samples = []
    for f in frames:
        points = np.zeros((1, num_samples, 2), dtype=np.float32)
        depths = np.zeros((1, num_samples), dtype=np.float32)
        if f.depth_points is not None and f.depth_values is not None:
            points[0, : len(f.depth_values)] = f.depth_points
            depths[0, : len(f.depth_values)] = f.depth_values
        samples.append((jnp.asarray(points), jnp.asarray(depths)))
    return samples


def _packed_masks(frames: list[Frame]) -> list[tuple[Array, int]] | None:
    """Bits and width of the mask of each frame, or ``None`` if no frame has a mask.

    All frames get one, so that they share a compiled step. The frames of a camera have the same
    one, but every image can have its own camera, which would take much memory without the packing.
    """
    if all(f.mask is None for f in frames):
        return None
    stored: dict[tuple[int, int, int], tuple[Array, int]] = {}
    masks = []
    for f in frames:
        size = (f.camera.height, f.camera.width)
        key = (id(f.mask), *size)
        if key not in stored:
            mask = np.ones(size, dtype=np.bool_) if f.mask is None else f.mask
            stored[key] = jnp.asarray(np.packbits(mask, axis=-1)[None]), mask.shape[-1]
        masks.append(stored[key])
    return masks
