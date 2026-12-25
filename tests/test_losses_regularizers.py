# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the losses and regularizers, and of the fused L1+SSIM loss (CuTe vs. JAX)."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from splatax.losses import (
    create_invisible_mask,
    depth_l1_loss,
    dilate_mask,
    fused_l1_ssim_loss,
    gaussian_density_reg,
    gaussian_scale_reg,
    gaussian_z_scale_reg,
    l1_loss,
    lidar_background_loss,
    lidar_distance_loss,
    lidar_intensity_loss,
    lidar_raydrop_loss,
    masked_total_variation,
    mse_loss,
    opacity_reg_loss,
    out_of_bound_loss,
    scale_reg_loss,
    ssim_loss,
    ssim_map,
    total_variation_loss,
)


def _reference_ssim(pred, target) -> np.ndarray:
    """SSIM of the pixels of two images ``(H, W)`` whose 11x11 windows lie inside, by definition."""
    window = np.exp(-(np.arange(-5, 6) ** 2) / (2 * 1.5**2))
    window = np.outer(window, window) / window.sum() ** 2
    x, y = (
        np.lib.stride_tricks.sliding_window_view(np.asarray(image, np.float64), (11, 11))
        for image in (pred, target)
    )

    def mean(z):
        return np.sum(z * window, axis=(-2, -1))

    mx, my = mean(x), mean(y)
    vx, vy, cov = mean(x * x) - mx**2, mean(y * y) - my**2, mean(x * y) - mx * my
    c1, c2 = 0.01**2, 0.03**2
    return (2 * mx * my + c1) * (2 * cov + c2) / ((mx**2 + my**2 + c1) * (vx + vy + c2))


def test_photometric_depth_lidar_and_reg_losses():
    k1, k2 = jax.random.split(jax.random.key(70))
    pred = jax.random.uniform(k1, (2, 24, 32, 3), dtype=jnp.float32)
    target = jax.random.uniform(k2, (2, 24, 32, 3), dtype=jnp.float32)

    assert float(jnp.mean(l1_loss(pred, pred))) == pytest.approx(0.0, abs=1e-6)
    assert float(jnp.mean(mse_loss(pred, pred))) == pytest.approx(0.0, abs=1e-6)
    assert float(ssim_loss(pred, pred)) == pytest.approx(0.0, abs=1e-5)

    # Away from the border, the padding makes no difference to the SSIM of the evaluation.
    similarity = ssim_map(pred, target)
    assert similarity.shape == pred.shape
    np.testing.assert_allclose(similarity[0], ssim_map(pred[0], target[0]), rtol=1e-6)
    np.testing.assert_allclose(ssim_loss(pred, target), 1.0 - jnp.mean(similarity), rtol=1e-6)
    np.testing.assert_allclose(
        similarity[1, 5:-5, 5:-5, 2], _reference_ssim(pred[1, ..., 2], target[1, ..., 2]), atol=1e-5
    )
    assert float(total_variation_loss(jnp.moveaxis(pred, -1, 1))) > 0.0

    # Depth L1 (inverse depth)
    d_pred = jnp.ones((1, 16, 16, 1), dtype=jnp.float32) * 2.0
    d_tgt = jnp.ones((1, 16, 16, 1), dtype=jnp.float32) * 4.0
    assert float(depth_l1_loss(d_pred, d_tgt, scene_scale=2.0)) == pytest.approx(0.5, abs=1e-5)

    # Regularizers
    opas = jnp.array([0.2, 0.8], dtype=jnp.float32)
    scales = jnp.array([[0.1, 0.2, 0.3], [0.5, 0.5, 0.5]], dtype=jnp.float32)
    assert float(opacity_reg_loss(opas)) > 0.0
    assert float(scale_reg_loss(scales)) > 0.0
    assert float(jnp.mean(gaussian_scale_reg(scales))) > 0.0
    assert float(jnp.mean(gaussian_density_reg(opas))) > 0.0
    assert float(jnp.mean(gaussian_z_scale_reg(scales[:, 2], threshold=0.2))) > 0.0
    pts = jnp.array([[0.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=jnp.float32)
    cuboid = jnp.array([2.0, 2.0, 2.0], dtype=jnp.float32)
    assert float(jnp.sum(out_of_bound_loss(pts, cuboid))) > 0.0

    # LiDAR losses
    ld_pred = jnp.array([5.0, 10.0], dtype=jnp.float32)
    ld_tgt = jnp.array([5.5, 9.0], dtype=jnp.float32)
    assert float(lidar_distance_loss(ld_pred, ld_tgt)) > 0.0
    assert float(lidar_intensity_loss(jnp.array([0.3, 0.7]), jnp.array([0.4, 0.6]))) > 0.0
    assert float(lidar_raydrop_loss(jnp.array([0.2, 0.8]), jnp.array([0.0, 1.0]))) > 0.0
    assert float(lidar_background_loss(jnp.array([0.2, 0.8]), jnp.array([True, False]))) > 0.0


@pytest.mark.parametrize("density_shape", [(4,), (4, 1)])
def test_density_reg_visibility_keeps_density_shape(density_shape):
    densities = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32).reshape(density_shape)
    visibility = jnp.array([1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
    loss = gaussian_density_reg(densities, visibility=visibility)
    assert loss.shape == density_shape
    np.testing.assert_allclose(loss.reshape(-1), [0.1, 0.0, 0.3, 0.0])


@pytest.mark.gpu
@pytest.mark.cute
def test_fused_l1_ssim_cute_vs_jax(monkeypatch):
    k1, k2 = jax.random.split(jax.random.key(71))
    pred = jax.random.uniform(k1, (48, 64, 3), dtype=jnp.float32)
    target = jax.random.uniform(k2, (48, 64, 3), dtype=jnp.float32)

    monkeypatch.setenv("SPLATAX_BACKEND", "jax")
    v_jax, g_jax = jax.value_and_grad(fused_l1_ssim_loss)(pred, target, ssim_lambda=0.2)

    monkeypatch.setenv("SPLATAX_BACKEND", "cute")
    v_cute, g_cute = jax.value_and_grad(fused_l1_ssim_loss)(pred, target, ssim_lambda=0.2)

    assert jnp.allclose(v_cute, v_jax, atol=2e-3, rtol=2e-2)
    assert jnp.allclose(g_cute, g_jax, atol=5e-3, rtol=5e-2)


def test_masked_total_variation_and_masks():
    img = jax.random.uniform(jax.random.key(72), (1, 16, 16, 3), dtype=jnp.float32)
    mask_2d = jnp.zeros((16, 16), dtype=jnp.float32).at[4:12, 4:12].set(1.0)
    dil = dilate_mask(mask_2d, kernel_size=3)
    assert float(jnp.sum(dil)) > float(jnp.sum(mask_2d))

    mask = mask_2d[None, ..., None]
    inside = np.asarray(img)[0, 3:12, 3:12]
    want = sum(
        np.mean(np.abs(np.diff(x, axis=axis))) for axis, x in enumerate((inside[:, 1:], inside[1:]))
    )
    np.testing.assert_allclose(masked_total_variation(img, mask), want, rtol=1e-5)
    np.testing.assert_allclose(masked_total_variation(img[0], mask[0]), want, rtol=1e-5)
    g = jax.grad(masked_total_variation)(img, mask)
    assert jnp.all(jnp.isfinite(g))

    m1 = jnp.zeros((16, 16), dtype=jnp.float32).at[0:4, 0:4].set(1.0)
    m2 = jnp.zeros((16, 16), dtype=jnp.float32).at[8:12, 8:12].set(1.0)
    inv = create_invisible_mask([m1, m2])
    assert inv.shape == (16, 16)
    assert float(inv[1, 1]) == 1.0 and float(inv[9, 9]) == 1.0 and float(inv[6, 6]) == 0.0
