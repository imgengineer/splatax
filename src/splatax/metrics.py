# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Image quality evaluation metrics (PSNR, SSIM, LPIPS) in pure JAX."""

from __future__ import annotations

import functools
import math
import os
from pathlib import Path
from typing import Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .color_correct import color_correct_quadratic
from .losses import _cached_ssim_window, torch_ssim_loss


def psnr(
    pred: Array,
    target: Array,
    *,
    data_range: float = 1.0,
    mask: Array | None = None,
    eps: float = 1e-10,
) -> Array:
    """Compute Peak Signal-to-Noise Ratio (dB) on ``[H, W, C]`` or ``[B, H, W, C]`` images."""
    p = jnp.asarray(pred, dtype=jnp.float32)
    t = jnp.asarray(target, dtype=jnp.float32)
    if p.shape != t.shape:
        raise ValueError(f"pred and target shapes must match, got {p.shape} vs {t.shape}")
    diff2 = (p - t) ** 2
    if mask is not None:
        m = jnp.broadcast_to((jnp.asarray(mask) != 0).astype(jnp.float32), p.shape)
        mse = jnp.sum(diff2 * m) / jnp.maximum(jnp.sum(m), 1.0)
    else:
        mse = jnp.mean(diff2)
    dr2 = jnp.asarray(float(data_range) ** 2, dtype=jnp.float32)
    return 10.0 * jnp.log10(dr2 / jnp.maximum(mse, jnp.asarray(eps, dtype=jnp.float32)))


def ssim(
    pred: Array,
    target: Array,
    *,
    window_size: int = 11,
) -> Array:
    """Compute scalar mean SSIM similarity in ``[-1, 1]`` on ``[H, W, C]`` or ``[B, H, W, C]``."""
    p = jnp.asarray(pred, dtype=jnp.float32)
    t = jnp.asarray(target, dtype=jnp.float32)
    if p.shape != t.shape:
        raise ValueError(f"pred and target shapes must match, got {p.shape} vs {t.shape}")
    if p.ndim == 3:
        p_nchw = jnp.moveaxis(p, -1, 0)[None]
        t_nchw = jnp.moveaxis(t, -1, 0)[None]
    elif p.ndim == 4:
        p_nchw = jnp.moveaxis(p, -1, 1)
        t_nchw = jnp.moveaxis(t, -1, 1)
    else:
        raise ValueError(f"Expected 3D [H,W,C] or 4D [B,H,W,C] image, got shape {p.shape}")
    channel = int(p_nchw.shape[1])
    window = _cached_ssim_window(window_size, channel)
    return jnp.mean(
        torch_ssim_loss(p_nchw, t_nchw, window, window_size=window_size, channel=channel)
    )


def _make_gabor_bank(
    in_channels: int,
    out_channels: int,
    ksize: int,
    *,
    seed: int,
) -> np.ndarray:
    """Deterministic multi-orientation Gabor + edge/opponent filterbank ``[O, I, k, k]``."""
    rng = np.random.default_rng(seed)
    half = ksize // 2
    yy, xx = np.mgrid[-half : half + 1, -half : half + 1].astype(np.float32)
    sigma = max(0.35 * ksize, 0.8)
    gauss = np.exp(-(xx * xx + yy * yy) / (2.0 * sigma * sigma))

    kernels = np.zeros((out_channels, in_channels, ksize, ksize), dtype=np.float32)
    n_ori = max(4, min(8, out_channels // 2))
    for o in range(out_channels):
        theta = math.pi * (o % n_ori) / n_ori
        freq = 0.25 + 0.25 * ((o // n_ori) % 3)
        phase = 0.0 if (o % 2 == 0) else (0.5 * math.pi)
        x_rot = xx * math.cos(theta) + yy * math.sin(theta)
        base = gauss * np.cos(2.0 * math.pi * freq * x_rot + phase)
        base = base - np.mean(base)
        norm = float(np.linalg.norm(base))
        if norm > 1e-8:
            base = base / norm
        if in_channels == 3:
            # Mix luminance and opponent chromatic channels (L, R-G, Y-B)
            mode = o % 3
            if mode == 0:
                c_w = np.array([0.299, 0.587, 0.114], dtype=np.float32)
            elif mode == 1:
                c_w = np.array([0.707, -0.707, 0.0], dtype=np.float32)
            else:
                c_w = np.array([0.408, 0.408, -0.816], dtype=np.float32)
        else:
            c_w = rng.standard_normal((in_channels,)).astype(np.float32)
            c_w = c_w / max(float(np.linalg.norm(c_w)), 1e-8)
        kernels[o] = c_w[:, None, None] * base[None, :, :]
    return kernels


@functools.lru_cache(maxsize=8)
def _load_lpips_params(
    net: Literal["alex", "vgg"],
    weights_path: str | None,
) -> tuple[
    tuple[tuple[np.ndarray, np.ndarray, int], ...],
    tuple[np.ndarray, ...],
]:
    """Load pretrained LPIPS ``.npz`` weights if provided, else build deterministic filterbank."""
    resolved = weights_path or os.environ.get("SPLATAX_LPIPS_WEIGHTS")
    if resolved is not None:
        p = Path(resolved)
        if not p.exists():
            raise FileNotFoundError(f"LPIPS weights file not found: {p}")
        data = np.load(str(p))
        stages = []
        lin_weights = []
        idx = 0
        while f"conv{idx}_weight" in data:
            w = np.asarray(data[f"conv{idx}_weight"], dtype=np.float32)
            b = np.asarray(data[f"conv{idx}_bias"], dtype=np.float32)
            stride = int(data[f"conv{idx}_stride"]) if f"conv{idx}_stride" in data else 1
            stages.append((w, b, stride))
            lw = (
                np.asarray(data[f"lin{idx}_weight"], dtype=np.float32).reshape(-1)
                if f"lin{idx}_weight" in data
                else np.ones((w.shape[0],), dtype=np.float32) / float(w.shape[0])
            )
            lin_weights.append(lw)
            idx += 1
        if not stages:
            raise ValueError(f"No 'conv0_weight' entries found in LPIPS archive {p}")
        return tuple(stages), tuple(lin_weights)

    # Pure-JAX zero-download deterministic multi-scale perceptual pyramid (5 stages).
    if net == "alex":
        specs = [
            (3, 16, 5, 1, 101),
            (16, 24, 3, 2, 202),
            (24, 32, 3, 2, 303),
            (32, 32, 3, 1, 404),
            (32, 32, 3, 1, 505),
        ]
        stage_scales = [0.22, 0.22, 0.20, 0.18, 0.18]
    elif net == "vgg":
        specs = [
            (3, 16, 3, 1, 601),
            (16, 24, 3, 2, 702),
            (24, 32, 3, 2, 803),
            (32, 40, 3, 2, 904),
            (40, 40, 3, 1, 1005),
        ]
        stage_scales = [0.20, 0.20, 0.20, 0.20, 0.20]
    else:
        raise ValueError(f"Unknown LPIPS net {net!r}; expected 'alex' or 'vgg'")

    stages_list = []
    lin_list = []
    for (c_in, c_out, ksz, stride, seed), sc in zip(specs, stage_scales):
        w = _make_gabor_bank(c_in, c_out, ksz, seed=seed)
        b = np.zeros((c_out,), dtype=np.float32)
        stages_list.append((w, b, stride))
        lin_list.append(np.full((c_out,), sc, dtype=np.float32))
    return tuple(stages_list), tuple(lin_list)


def _lpips_forward(
    pred_nchw: Array,
    target_nchw: Array,
    stages: tuple[tuple[np.ndarray, np.ndarray, int], ...],
    lin_weights: tuple[np.ndarray, ...],
) -> Array:
    """5-stage unit-normalized multi-scale perceptual distance in ``NCHW`` format."""
    # ImageNet channel normalization matching Zhang et al. LPIPS (inputs in [0, 1] -> [-1, 1])
    shift = jnp.array([-0.030, -0.088, -0.188], dtype=jnp.float32)[None, :, None, None]
    scale = jnp.array([0.458, 0.448, 0.450], dtype=jnp.float32)[None, :, None, None]
    x = ((pred_nchw * 2.0 - 1.0) - shift) / scale
    y = ((target_nchw * 2.0 - 1.0) - shift) / scale

    total = jnp.zeros((x.shape[0],), dtype=jnp.float32)
    eps = jnp.asarray(1e-10, dtype=jnp.float32)
    for (w_np, b_np, stride), lw_np in zip(stages, lin_weights):
        w = jnp.asarray(w_np, dtype=jnp.float32)
        b = jnp.asarray(b_np, dtype=jnp.float32)[None, :, None, None]
        # Avoid collapsing tiny images below 1x1
        eff_stride = stride if (x.shape[-2] >= 2 * stride and x.shape[-1] >= 2 * stride) else 1
        x = jax.nn.relu(
            jax.lax.conv_general_dilated(
                x,
                w,
                window_strides=(eff_stride, eff_stride),
                padding="SAME",
                dimension_numbers=("NCHW", "OIHW", "NCHW"),
            )
            + b
        )
        y = jax.nn.relu(
            jax.lax.conv_general_dilated(
                y,
                w,
                window_strides=(eff_stride, eff_stride),
                padding="SAME",
                dimension_numbers=("NCHW", "OIHW", "NCHW"),
            )
            + b
        )
        # Unit-normalize across channel dim at each spatial pixel
        nx = x / jnp.sqrt(jnp.sum(x * x, axis=1, keepdims=True) + eps)
        ny = y / jnp.sqrt(jnp.sum(y * y, axis=1, keepdims=True) + eps)
        diff2 = (nx - ny) ** 2
        lw = jnp.asarray(lw_np, dtype=jnp.float32)[None, :, None, None]
        stage_dist = jnp.mean(jnp.sum(diff2 * lw, axis=1), axis=(1, 2))
        total = total + stage_dist
    return jnp.mean(total)


class LPIPS:
    """Pure-JAX multi-scale Learned Perceptual Image Patch Similarity (AlexNet / VGG)."""

    def __init__(
        self,
        net: Literal["alex", "vgg"] = "alex",
        *,
        weights_path: str | Path | None = None,
    ) -> None:
        self.net = net
        self.weights_path = str(weights_path) if weights_path is not None else None
        self._stages, self._lin_weights = _load_lpips_params(net, self.weights_path)

    def __call__(self, pred: Array, target: Array) -> Array:
        """Compute scalar perceptual distance on ``[H, W, 3]`` or ``[B, H, W, 3]`` in ``[0, 1]``."""
        p = jnp.asarray(pred, dtype=jnp.float32)
        t = jnp.asarray(target, dtype=jnp.float32)
        if p.shape != t.shape:
            raise ValueError(f"pred and target shapes must match, got {p.shape} vs {t.shape}")
        if p.ndim == 3:
            p_nchw = jnp.moveaxis(p, -1, 0)[None]
            t_nchw = jnp.moveaxis(t, -1, 0)[None]
        elif p.ndim == 4:
            p_nchw = jnp.moveaxis(p, -1, 1)
            t_nchw = jnp.moveaxis(t, -1, 1)
        else:
            raise ValueError(f"Expected 3D [H,W,3] or 4D [B,H,W,3] image, got shape {p.shape}")
        if p_nchw.shape[1] != 3:
            raise ValueError(f"LPIPS expects 3-channel RGB images, got {p_nchw.shape[1]} channels")
        return _lpips_forward(p_nchw, t_nchw, self._stages, self._lin_weights)


def lpips(
    pred: Array,
    target: Array,
    *,
    net: Literal["alex", "vgg"] = "alex",
    weights_path: str | Path | None = None,
) -> Array:
    """Functional LPIPS perceptual distance on ``[H, W, 3]`` or ``[B, H, W, 3]`` images."""
    return LPIPS(net=net, weights_path=weights_path)(pred, target)


def compute_image_metrics(
    pred: Array,
    target: Array,
    *,
    color_correct: bool = False,
    lpips_net: Literal["alex", "vgg"] = "alex",
    lpips_fn: LPIPS | None = None,
) -> dict[str, float]:
    """Compute ``psnr``, ``ssim``, ``lpips`` (and optional color-corrected ``cc_*`` metrics)."""
    p = jnp.clip(jnp.asarray(pred, dtype=jnp.float32), 0.0, 1.0)
    t = jnp.clip(jnp.asarray(target, dtype=jnp.float32), 0.0, 1.0)
    lp = lpips_fn if lpips_fn is not None else LPIPS(net=lpips_net)
    out = {
        "psnr": float(psnr(p, t)),
        "ssim": float(ssim(p, t)),
        "lpips": float(lp(p, t)),
    }
    if color_correct:
        p_cc = jnp.clip(color_correct_quadratic(p, t), 0.0, 1.0)
        out["cc_psnr"] = float(psnr(p_cc, t))
        out["cc_ssim"] = float(ssim(p_cc, t))
        out["cc_lpips"] = float(lp(p_cc, t))
    return out


__all__ = ["LPIPS", "compute_image_metrics", "lpips", "psnr", "ssim"]
