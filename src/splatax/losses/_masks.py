# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Regularizers and mask utilities matching gsplat.regularizers."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from PIL import Image

from ._losses import ENFORCE_CONTRACTS


def compute_tv_loss_targeted(image: Array, mask: Array | None = None) -> Array:
    """Anisotropic L1 total variation loss on 4D (B, C, H, W) image with optional mask."""
    img = jnp.asarray(image)
    if img.ndim != 4:
        raise ValueError(f"Expected 4D (B, C, H, W) image, got {img.shape}")
    B, C, H, W = img.shape
    dh = jnp.abs(img[:, :, 1:, :] - img[:, :, :-1, :])
    dw = jnp.abs(img[:, :, :, 1:] - img[:, :, :, :-1])
    if mask is None:
        return (jnp.sum(dh) + jnp.sum(dw)) / max(float(B * C * H * W), 1.0)
    m = jnp.asarray(mask, dtype=img.dtype)
    mh = m[:, :, 1:, :]
    mw = m[:, :, :, 1:]
    tv_h = jnp.sum(dh * mh) / (C * jnp.sum(mh) + 1e-8)
    tv_w = jnp.sum(dw * mw) / (C * jnp.sum(mw) + 1e-8)
    return tv_h + tv_w


def dilate_mask(mask: Array, kernel_size: int = 3) -> Array:
    """Morphological dilation via max-pooling on 2D, 3D, or 4D masks."""
    if not isinstance(kernel_size, int) or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd int, got {kernel_size!r}")
    m = jnp.asarray(mask, dtype=jnp.float32)
    orig_ndim = m.ndim
    if orig_ndim not in (2, 3, 4):
        raise ValueError(f"mask must be 2D, 3D, or 4D, got shape {m.shape}")
    if orig_ndim == 2:
        x = m[None, None, :, :]
    elif orig_ndim == 3:
        x = m[None, :, :, :]
    else:
        x = m
    pad = kernel_size // 2
    # reduce_window over spatial dims (2, 3)
    dilated = jax.lax.reduce_window(
        x,
        -jnp.inf,
        jax.lax.max,
        window_dimensions=(1, 1, kernel_size, kernel_size),
        window_strides=(1, 1, 1, 1),
        padding=((0, 0), (0, 0), (pad, pad), (pad, pad)),
    )
    if orig_ndim == 2:
        return dilated[0, 0]
    if orig_ndim == 3:
        return dilated[0]
    return dilated


def create_invisible_mask(masks: Iterable[Array | str | Path]) -> Array:
    """Union tool/occluder masks from disk paths (inverted from tissue=1) or arrays."""
    tensors: list[Array] = []
    expected_shape: tuple[int, ...] | None = None
    for item in masks:
        if isinstance(item, (str, Path)):
            with Image.open(item) as im:
                arr = np.asarray(im, dtype=np.float32) / 255.0
            if arr.ndim == 3:
                arr = arr[:, :, 0]
            t = jnp.asarray(1.0 - arr, dtype=jnp.float32)
        elif isinstance(item, (jax.Array, np.ndarray)):
            t = jnp.asarray(item, dtype=jnp.float32)
        else:
            raise TypeError(f"Expected Array or path string, got {type(item).__name__}")
        if expected_shape is None:
            expected_shape = t.shape
        elif t.shape != expected_shape:
            raise ValueError(f"Mask shape mismatch: {t.shape} vs {expected_shape}")
        tensors.append(t)
    if not tensors:
        raise ValueError("masks iterable must be non-empty")
    return jnp.clip(jnp.max(jnp.stack(tensors, axis=0), axis=0), 0.0, 1.0)


__all__ = [
    "ENFORCE_CONTRACTS",
    "compute_tv_loss_targeted",
    "create_invisible_mask",
    "dilate_mask",
]
