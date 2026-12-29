# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Comparison of rendered images with held-out ones."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.compilation import jit, shapes
from ..data._loading import Frame, image_shape, training_images
from ..metrics import LPIPS, compute_image_metrics
from ..metrics._metrics import image_metrics, lpips_shapes
from ..nn import apply_ppisp
from ..rendering import render
from ..rendering._render import compile_view
from ._render import render_config
from ._state import TrainState, rendered_gaussians


@jit
def _final_images(
    rgb: Array, image: Array, mask: Array | None, isp: tuple[dict[str, Array], Array] | None
) -> tuple[Array, Array]:
    """One render and the ``uint8`` image that it is compared with, both from 0 to 1.

    The render goes through the camera's part of the PPISP, if any, as in training. The pixels
    where ``mask`` is false are black in both images.
    """
    if isp is not None:
        params, camera_ids = isp
        rgb = apply_ppisp(params, rgb, jnp.zeros_like(camera_ids), camera_ids)
    images = jnp.clip(rgb[0], 0.0, 1.0), image[0].astype(jnp.float32) / 255.0
    if mask is not None:
        images = jnp.where(mask, images[0], 0.0), jnp.where(mask, images[1], 0.0)
    return images


def compile_evaluation(state: TrainState, frame: Frame) -> None:
    """Compile what :func:`evaluate` needs for images like ``frame``, in ``compile_soon``.

    The arrays of ``state`` are ``jax.ShapeDtypeStruct``. ``PairBuffer.required`` tells how many
    pairs the views of the training need.
    """
    config, cameras = state.config, frame.camera.to_cameras()
    gaussians = jax.tree.map(lambda x: x.update(dtype=jnp.float32), state.params)
    settings = render_config(config, cameras, config.sh_degree)
    out = compile_view(gaussians, cameras, settings, state.pairs.required)
    mask = None if frame.mask is None else shapes(jnp.asarray(frame.mask[..., None]))
    pred, target = _final_images(out.rgb, image_shape([frame]), mask, None)
    image_metrics(pred, target, lpips_shapes(config.lpips_net), config.eval_color_correct)


def evaluate(
    state: TrainState,
    frames: Sequence[Frame],
    *,
    sh_degree: int | None = None,
    color_correct: bool | None = None,
    lpips_fn: LPIPS | None = None,
) -> dict[str, float]:
    """Render held-out images and average their metrics. ``state`` stays as it is.

    Pixels where ``Frame.mask`` is false are black in both images. With
    ``post_processing="ppisp"``, the renders get the learned vignetting and response curve of the
    camera ``Frame.camera_idx``. Corrections of single training images (the exposure and colors of
    the PPISP, the bilateral grid and the camera poses) are not applied, because held-out images
    have none.

    Args:
        state: State of the training.
        frames: Held-out images.
        sh_degree: Highest degree of the spherical harmonics. ``None`` is that of the settings.
        color_correct: Whether to add the metrics ``"cc_psnr"``, ``"cc_ssim"`` and ``"cc_lpips"`` of
            the renders after a fit of their colors to the images. ``None`` is
            ``TrainConfig.eval_color_correct``.
        lpips_fn: LPIPS metric. ``None`` uses the network ``TrainConfig.lpips_net``.

    Returns:
        Means of ``"psnr"``, ``"ssim"`` and ``"lpips"``, ``"render_time_ms"`` as the median, so that
        a few compilations do not count, and ``"num_frames"`` and ``"num_gaussians"``.
    """
    if not frames:
        raise ValueError("frames must not be empty")
    config = state.config
    if sh_degree is None:
        sh_degree = config.sh_degree
    if color_correct is None:
        color_correct = config.eval_color_correct
    if lpips_fn is None:
        lpips_fn = LPIPS(config.lpips_net)
    # Training steps that are still running do not count as time of the first render.
    gaussians = jax.block_until_ready(rendered_gaussians(state))
    isp_params: dict[str, Any] = {}
    num_cameras = 0
    if config.post_processing == "ppisp":
        # Held-out views have a known camera, but no exposure or color correction of their own.
        isp_params = {
            name: x if name in ("vignetting", "crf_gamma_delta") else jnp.zeros_like(x[:1])
            for name, x in state.aux.post_params.items()
        }
        num_cameras = isp_params["vignetting"].shape[0]

    totals: dict[str, float] = {}
    render_times: list[float] = []
    # Threads decode the next images meanwhile.
    with training_images(list(frames), steps=len(frames), shuffle=False, num_workers=0) as images:
        for index, image in images:
            frame, isp = frames[index], None
            if frame.camera_idx < num_cameras:
                isp = (isp_params, jnp.asarray([frame.camera_idx], dtype=jnp.int32))
            cameras = frame.camera.to_cameras()
            start = time.perf_counter()
            out = render(gaussians, cameras, render_config(config, cameras, sh_degree))
            jax.block_until_ready(out)
            render_times.append((time.perf_counter() - start) * 1000.0)

            assert out.rgb is not None
            mask = None if frame.mask is None else jnp.asarray(frame.mask[..., None])
            pred, target = _final_images(out.rgb, image, mask, isp)
            metrics = compute_image_metrics(
                pred, target, color_correct=color_correct, lpips_fn=lpips_fn
            )
            for name, value in metrics.items():
                totals[name] = totals.get(name, 0.0) + value

    means = {name: total / len(frames) for name, total in totals.items()}
    return {
        **means,
        "render_time_ms": float(np.median(render_times)),
        "num_frames": float(len(frames)),
        "num_gaussians": float(state.num_gaussians),
    }
