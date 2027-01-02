# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Training on the images of a data set."""

from __future__ import annotations

import contextlib
import dataclasses
import itertools
from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .. import io
from ..data._loading import (
    Frame,
    _training_images_for_indices,
    cameras_on_device,
    image_shape,
    training_images,
)
from ..gaussians import Gaussians
from ._ahead import Phases, compile_evaluations, compile_first_steps, compile_phases, compile_resume
from ._batch import MIN_SIZE, Batch, downsample_mask
from ._checkpoint import load_checkpoint, save_checkpoint
from ._config import TrainConfig, downsampling, num_images
from ._eval import evaluate
from ._state import TrainState, create_state, rendered_gaussians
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
    # Cameras at a single position have no extent.
    scene_scale = 1.1 * extent if extent > 0.0 else 1.0
    num_views, num_cameras = len(frames), max(f.camera_idx for f in frames) + 1
    schedule = _schedule(frames, config)
    makers = {
        factor: _batch_maker(frames, config, factor) for factor in {x.factor for x in schedule}
    }
    phases = _phases(frames, config, schedule, makers)
    if phases and resume_from is None:
        # Other threads do that while this one prepares the Gaussians.
        compile_first_steps(
            config,
            len(points),
            phases,
            scene_scale=scene_scale,
            num_views=num_views,
            num_cameras=num_cameras,
        )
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
        scene_scale=scene_scale,
        num_views=num_views,
        num_cameras=num_cameras,
    )
    del gaussians
    if resume_from is not None:
        state = load_checkpoint(resume_from, state)
        compile_resume(state, phases)

    evaluations = {}
    with contextlib.closing(_batches(frames, config, state.step, schedule, makers)) as batches:
        for batch in batches:
            state, metrics = train_step(state, batch)
            compile_phases(state, phases)
            compile_evaluations(state, val_frames, eval_steps)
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
        gaussians, n = rendered_gaussians(state), int(state.num_gaussians)
        io.save(output_ply, jax.tree.map(lambda x: np.asarray(x)[:n], gaussians))
    return state, evaluations


class _Images(NamedTuple):
    """Number of images of a step, and the factor by which the host downsamples them."""

    num: int
    factor: int


_BatchMaker = Callable[[int, Array], Batch]


def _schedule(frames: list[Frame], config: TrainConfig) -> list[_Images]:
    """The images of all steps."""
    sizes = {(f.camera.width, f.camera.height) for f in frames}
    images = [
        _Images(num_images(config, step), downsampling(config, step))
        for step in range(config.max_steps)
    ]
    # If it is too much for some of the images, the steps downsample the others themselves.
    smallest = min(map(min, sizes))
    return [x if smallest // x.factor >= MIN_SIZE else x._replace(factor=1) for x in images]


def _phases(
    frames: list[Frame],
    config: TrainConfig,
    schedule: list[_Images],
    makers: dict[int, _BatchMaker],
) -> Phases:
    """Steps where the images or the compiled training program change, and batch shapes."""
    changes = [step for step, _ in (*config.batch_schedule, *config.resolution_schedule)]
    if changes:
        # `compile_ahead` then does not look further than the next of these steps.
        changes.append(config.strategy.refine_stop_iter)
        # A new degree can start inside an image phase. Only some kernels take it
        # as a dynamic argument, in which case compile_soon reuses the same job.
        interval = max(config.sh_degree_interval, 1)
        changes.extend(i * interval for i in range(1, config.sh_degree + 1))
    phases: dict[int, Batch | list[Batch]] = {}
    for step in sorted({0, *changes}):
        if step < len(schedule):
            num, factor = schedule[step]
            image = image_shape(
                frames, cache_images=config.cache_images, memory_kind=None, factor=factor
            )
            batch = makers[factor](0, image)
            phases[step] = batch if num == 1 else [batch] * num
    return phases


def _size_matched_indices(frames: list[Frame], schedule: list[_Images], seed: int) -> list[int]:
    """Frame indices for all steps so every multi-image step uses frames of one size.

    Each step draws an anchor frame from a shuffled epoch order over all frames (selecting each
    size group in proportion to its frame count), then fills the remaining slots of that step from
    the same size group without replacement within the step when possible. Every frame therefore
    has equal expected sampling frequency ``num / len(frames)``.
    """
    rng = np.random.default_rng(seed)
    groups: dict[tuple[int, int], list[int]] = {}
    frame_size: list[tuple[int, int]] = []
    for i, f in enumerate(frames):
        sz = (f.camera.width, f.camera.height)
        frame_size.append(sz)
        groups.setdefault(sz, []).append(i)

    def _cycle(pool: list[int]) -> Generator[int, None, None]:
        arr = np.asarray(pool, dtype=np.int64)
        while True:
            yield from (int(x) for x in rng.permutation(arr))

    anchors = _cycle(list(range(len(frames))))
    group_cycles = {sz: _cycle(idxs) for sz, idxs in groups.items()}
    out: list[int] = []
    for item in schedule:
        first = next(anchors)
        out.append(first)
        if item.num == 1:
            continue
        sz = frame_size[first]
        pool = groups[sz]
        if len(pool) >= item.num:
            chosen = {first}
            cycle = group_cycles[sz]
            while len(chosen) < item.num:
                cand = next(cycle)
                if cand not in chosen:
                    chosen.add(cand)
                    out.append(cand)
        else:
            others = [i for i in pool if i != first]
            rng.shuffle(others)
            ring = [first, *others]
            for k in range(1, item.num):
                out.append(ring[k % len(ring)])
    return out


def _batches(
    frames: list[Frame],
    config: TrainConfig,
    start: int,
    schedule: list[_Images],
    makers: dict[int, _BatchMaker],
) -> Generator[Batch | list[Batch], None, None]:
    """The training images of the steps from ``start`` to ``config.max_steps``, in random order."""
    if start >= config.max_steps:
        return
    sizes = {(f.camera.width, f.camera.height) for f in frames}
    offset = sum(x.num for x in schedule[:start])
    factors = [x.factor for x in schedule[start:] for _ in range(x.num)]
    if len(sizes) > 1 and any(x.num > 1 for x in schedule):
        indices = _size_matched_indices(frames, schedule, config.seed)[offset:]
        source = _training_images_for_indices(
            frames,
            indices,
            cache_images=config.cache_images,
            num_workers=config.num_workers,
            memory_kind=None,
            factors=factors,
        )
    else:
        source = training_images(
            frames,
            steps=sum(x.num for x in schedule),
            seed=config.seed,
            start_step=offset,
            cache_images=config.cache_images,
            num_workers=config.num_workers,
            memory_kind=None,
            factors=factors,
        )
    with source as images:
        for num, factor in schedule[start:]:
            batches = [
                makers[factor](i, image if isinstance(image, Array) else jnp.asarray(image))
                for i, image in itertools.islice(images, num)
            ]
            yield batches[0] if num == 1 else batches


def _batch_maker(frames: list[Frame], config: TrainConfig, factor: int) -> _BatchMaker:
    """A function that combines the image of a frame with everything else that a step needs.

    The images are already downsampled by ``factor``.
    """
    if factor > 1:
        frames = _downsampled_frames(frames, factor)
    cameras = cameras_on_device(f.camera for f in frames)
    ids: list[tuple[Array | None, Array | None]] = [(None, None)] * len(frames)
    if config.pose_opt or config.post_processing != "none":
        numbers = [np.array([[i], [f.camera_idx]], np.int32) for i, f in enumerate(frames)]
        ids = [(jnp.asarray(x[0]), jnp.asarray(x[1])) for x in numbers]
    depths = _depth_samples(frames) if config.depth_loss else None
    masks = _packed_masks(frames)

    def to_batch(i: int, image: Array) -> Batch:
        batch = Batch(cameras[i], image, *ids[i], factor=factor if factor > 1 else None)
        if depths is not None:
            batch = batch._replace(depth_points=depths[i][0], depth_values=depths[i][1])
        if masks is not None:
            bits, width = masks[i]
            batch = batch._replace(mask=jnp.unpackbits(bits, axis=-1, count=width))
        return batch

    return to_batch


def _downsampled_frames(frames: list[Frame], factor: int) -> list[Frame]:
    """The cameras, masks and depth points of images with blocks of ``factor`` pixels as pixels."""
    masks: dict[int, np.ndarray] = {}
    downsampled = []
    for f in frames:
        x, mask = f.camera, f.mask
        camera = x.replace(
            **{name: getattr(x, name) / factor for name in ("fx", "fy", "cx", "cy")},
            width=x.width // factor,
            height=x.height // factor,
        )
        if mask is not None:
            # The frames of a camera still share their mask.
            if id(mask) not in masks:
                masks[id(mask)] = downsample_mask(mask[None], factor)[0]
            mask = masks[id(mask)]
        points = None if f.depth_points is None else f.depth_points / np.float32(factor)
        downsampled.append(dataclasses.replace(f, camera=camera, mask=mask, depth_points=points))
    return downsampled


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
