# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Color correction utilities matching gsplat.color_correct."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array


def color_correct_quadratic(
    img: Array,
    ref: Array,
    num_iters: int = 5,
    eps: float = 0.5 / 255,
) -> Array:
    """Correct colors of `img` to match `ref` via iterative quadratic least squares."""
    img = jnp.asarray(img)
    ref = jnp.asarray(ref, dtype=img.dtype)
    if img.shape != ref.shape:
        raise ValueError(f"img and ref must have identical shapes, got {img.shape} vs {ref.shape}")
    num_channels = img.shape[-1]
    img_mat = img.reshape(-1, num_channels)
    ref_mat = ref.reshape(-1, num_channels)

    def _is_unclipped(z: Array) -> Array:
        return (z >= eps) & (z <= 1.0 - eps)

    mask0 = _is_unclipped(img_mat)
    ones = jnp.ones((img_mat.shape[0], 1), dtype=img.dtype)

    for _ in range(num_iters):
        quad_terms = [
            img_mat[:, i : i + 1] * img_mat[:, j : j + 1]
            for i in range(num_channels)
            for j in range(i, num_channels)
        ]
        a_mat = jnp.concatenate([*quad_terms, img_mat, ones], axis=-1)
        weights = []
        for c in range(num_channels):
            mask = mask0[:, c] & _is_unclipped(img_mat[:, c]) & _is_unclipped(ref_mat[:, c])
            ma = jnp.where(mask[:, None], a_mat, 0.0)
            mb = jnp.where(mask, ref_mat[:, c], 0.0)
            # The default cutoff grows with the number of pixels and drops needed terms.
            w_c, _, _, _ = jnp.linalg.lstsq(ma, mb, rcond=-1)
            weights.append(w_c)
        w_mat = jnp.stack(weights, axis=-1)
        # The default precision of a large product on GPUs is TF32, with an error of about 1e-4.
        img_mat = jnp.clip(jnp.matmul(a_mat, w_mat, precision="highest"), 0.0, 1.0)
    return img_mat.reshape(img.shape)


def color_correct_affine(img: Array, ref: Array) -> Array:
    """Per-channel affine color correction matching gsplat.color_correct_affine."""
    img = jnp.asarray(img)
    ref = jnp.asarray(ref, dtype=img.dtype)
    if img.shape != ref.shape:
        raise ValueError(f"img and ref must have identical shapes, got {img.shape} vs {ref.shape}")
    num_channels = img.shape[-1]
    x = img.reshape(-1, num_channels)
    r = ref.reshape(-1, num_channels)
    mean_r = jnp.mean(r, axis=0)
    mean_x = jnp.mean(x, axis=0)
    mean_rx = jnp.mean(r * x, axis=0)
    mean_r2 = jnp.mean(r * r, axis=0)
    var_r = jnp.maximum(mean_r2 - mean_r * mean_r, 1e-8)
    a = (mean_rx - mean_r * mean_x) / var_r
    b = mean_x - a * mean_r
    safe_a = jnp.where(jnp.abs(a) < 1e-8, 1.0, a)
    corrected = jnp.clip((x - b) / safe_a, 0.0, 1.0)
    return corrected.reshape(img.shape)


__all__ = ["color_correct_affine", "color_correct_quadratic"]
