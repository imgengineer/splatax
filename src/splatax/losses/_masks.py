# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Masks, and the total variation of masked images."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from PIL import Image


def masked_total_variation(image: Array, mask: Array | None = None) -> Array:
    """Mean absolute difference between neighboring pixels of images ``(..., H, W, C)``.

    The means over the vertical and over the horizontal neighbors are added.

    Args:
        image: Images, or other maps such as depths.
        mask: Weights ``(..., H, W, 1)``. Each pair counts with the weight of its lower or right
            pixel.
    """
    img = jnp.asarray(image)
    if img.ndim < 3:
        raise ValueError(f"Expected images (..., H, W, C), got {img.shape}")
    dh = jnp.abs(img[..., 1:, :, :] - img[..., :-1, :, :])
    dw = jnp.abs(img[..., :, 1:, :] - img[..., :, :-1, :])
    if mask is None:
        return (jnp.sum(dh) + jnp.sum(dw)) / max(float(img.size), 1.0)
    m = jnp.asarray(mask, dtype=img.dtype)
    mh = m[..., 1:, :, :]
    mw = m[..., :, 1:, :]
    channels = img.shape[-1]
    tv_h = jnp.sum(dh * mh) / (channels * jnp.sum(mh) + 1e-8)
    tv_w = jnp.sum(dw * mw) / (channels * jnp.sum(mw) + 1e-8)
    return tv_h + tv_w


def dilate_mask(mask: Array, kernel_size: int = 3) -> Array:
    """Replace each pixel of masks ``(..., H, W)`` by the maximum over a square around it."""
    if not isinstance(kernel_size, int) or kernel_size <= 0 or kernel_size % 2 == 0:
        raise ValueError(f"kernel_size must be a positive odd int, got {kernel_size!r}")
    m = jnp.asarray(mask, dtype=jnp.float32)
    if m.ndim < 2:
        raise ValueError(f"Expected masks (..., H, W), got {m.shape}")
    window = (1,) * (m.ndim - 2) + (kernel_size, kernel_size)
    return jax.lax.reduce_window(m, -jnp.inf, jax.lax.max, window, (1,) * m.ndim, "SAME")


def create_invisible_mask(masks: Iterable[Array | str | Path]) -> Array:
    """Union of masks ``(H, W)`` of tools or other occluders.

    Args:
        masks: Arrays with 1 at the occluders, or paths of images in which they are black.
    """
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
    "create_invisible_mask",
    "dilate_mask",
    "masked_total_variation",
]
