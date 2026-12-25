# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Comparison of rendered images with held-out ones."""

from __future__ import annotations

import functools
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from ..data._loading import Frame
from ..metrics._metrics import LPIPS, LPIPSNet, _resolve_weights_path, compute_image_metrics
from ..nn._image_modules import apply_ppisp
from ..rendering import render
from ._render import render_config
from ._state import TrainState, rendered_gaussians


@functools.lru_cache(maxsize=2)
def _lpips(net: LPIPSNet, weights_path: Path | None) -> LPIPS:
    return LPIPS(net, weights_path=weights_path)


@jax.jit
def _final_image(rgb: Array, isp: tuple[dict[str, Array], Array] | None) -> Array:
    """Apply the camera's part of the PPISP, if any, to one render and clip it, as in training."""
    if isp is not None:
        params, camera_ids = isp
        rgb = apply_ppisp(params, rgb, jnp.zeros_like(camera_ids), camera_ids)
    return jnp.clip(rgb[0], 0.0, 1.0)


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
        Means of ``"psnr"``, ``"ssim"``, ``"lpips"`` and ``"render_time_ms"``, and ``"num_frames"``
        and ``"num_gaussians"``.
    """
    if not frames:
        raise ValueError("frames must not be empty")
    config = state.config
    if sh_degree is None:
        sh_degree = config.sh_degree
    if color_correct is None:
        color_correct = config.eval_color_correct
    if lpips_fn is None:
        lpips_fn = _lpips(config.lpips_net, _resolve_weights_path(config.lpips_net, None))
    gaussians = rendered_gaussians(state)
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
    for frame in frames:
        isp = None
        if frame.camera_idx < num_cameras:
            isp = (isp_params, jnp.asarray([frame.camera_idx], dtype=jnp.int32))
        cameras = frame.camera.to_cameras()
        start = time.perf_counter()
        out = render(gaussians, cameras, render_config(config, cameras, sh_degree))
        jax.block_until_ready(out)
        milliseconds = (time.perf_counter() - start) * 1000.0

        assert out.rgb is not None
        pred, target = _final_image(out.rgb, isp), frame.load_image()
        if frame.mask is not None:  # As in the training loss.
            mask = jnp.asarray(frame.mask[..., None])
            pred, target = jnp.where(mask, pred, 0), jnp.where(mask, target, 0)
        metrics = compute_image_metrics(
            pred, target, color_correct=color_correct, lpips_fn=lpips_fn
        )
        for name, value in {**metrics, "render_time_ms": milliseconds}.items():
            totals[name] = totals.get(name, 0.0) + value

    means = {name: total / len(frames) for name, total in totals.items()}
    return {
        **means,
        "num_frames": float(len(frames)),
        "num_gaussians": float(state.num_gaussians),
    }
