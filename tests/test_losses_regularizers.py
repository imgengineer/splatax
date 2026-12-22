# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for losses, fused_l1_ssim_loss (CuTe vs JAX), FusedGaussianLosses, and regularizers."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import pytest

from splatax import (
    FusedGaussianLosses,
    create_ssim_window,
    depth_l1_loss,
    fused_l1_ssim_loss,
    gaussian_density_reg,
    gaussian_scale_reg,
    gaussian_z_scale_reg,
    l1_loss,
    lidar_background_loss,
    lidar_distance_loss,
    lidar_intensity_loss,
    lidar_raydrop_loss,
    mse_loss,
    opacity_reg_loss,
    out_of_bound_loss,
    scale_reg_loss,
    ssim_loss,
    torch_ssim_loss,
    total_variation_loss,
)
from splatax.losses import LinearLambdaScheduler
from splatax.regularizers import (
    compute_tv_loss_targeted,
    create_invisible_mask,
    dilate_mask,
)


def test_photometric_depth_lidar_and_reg_losses():
    k1, k2 = jax.random.split(jax.random.key(70))
    pred_nchw = jax.random.uniform(k1, (1, 3, 32, 32), dtype=jnp.float32)
    target_nchw = jax.random.uniform(k2, (1, 3, 32, 32), dtype=jnp.float32)

    assert float(jnp.mean(l1_loss(pred_nchw, pred_nchw))) == pytest.approx(0.0, abs=1e-6)
    assert float(jnp.mean(mse_loss(pred_nchw, pred_nchw))) == pytest.approx(0.0, abs=1e-6)
    assert float(ssim_loss(pred_nchw, pred_nchw)) == pytest.approx(0.0, abs=1e-5)

    win = create_ssim_window(11, 3)
    assert jnp.allclose(
        ssim_loss(pred_nchw, target_nchw),
        1.0 - jnp.mean(torch_ssim_loss(pred_nchw, target_nchw, win)),
        atol=1e-5,
    )
    assert float(total_variation_loss(pred_nchw)) > 0.0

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

    # FusedGaussianLosses + LinearLambdaScheduler
    fused = FusedGaussianLosses(z_scale_threshold=0.2)
    l_s, l_d, l_z, l_o = fused(scales, opas, scales[:, 2], pts, cuboid)
    assert all(jnp.all(jnp.isfinite(x)) for x in (l_s, l_d, l_z, l_o))

    sched = LinearLambdaScheduler(start=10, end=20, lambda_init=0.0, lambda_end=1.0)
    assert sched(0, 5) == pytest.approx(0.0)
    assert sched(0, 15) == pytest.approx(0.5)
    assert sched(0, 25) == pytest.approx(1.0)


@pytest.mark.parametrize("density_shape", [(4,), (4, 1)])
def test_fused_gaussian_losses_visibility_keeps_density_shape(density_shape):
    densities = jnp.array([0.1, 0.2, 0.3, 0.4], dtype=jnp.float32).reshape(density_shape)
    visibility = jnp.array([1.0, 0.0, 1.0, 0.0], dtype=jnp.float32)
    scales = jnp.full((4, 3), 0.5, dtype=jnp.float32)
    fused = FusedGaussianLosses()
    _, l_d, _, _ = fused.forward(scales, densities, scales[:, 2], scales, scales, visibility)
    assert l_d.shape == density_shape
    assert jnp.allclose(l_d, gaussian_density_reg(densities, visibility=visibility))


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


def test_regularizers_targeted_tv_and_masks():
    img = jax.random.uniform(jax.random.key(72), (1, 3, 16, 16), dtype=jnp.float32)
    mask_2d = jnp.zeros((16, 16), dtype=jnp.float32).at[4:12, 4:12].set(1.0)
    dil = dilate_mask(mask_2d, kernel_size=3)
    assert float(jnp.sum(dil)) > float(jnp.sum(mask_2d))

    mask_4d = mask_2d[None, None, :, :]
    tv = compute_tv_loss_targeted(img, mask_4d)
    assert float(tv) > 0.0
    g = jax.grad(compute_tv_loss_targeted)(img, mask_4d)
    assert jnp.all(jnp.isfinite(g))

    m1 = jnp.zeros((16, 16), dtype=jnp.float32).at[0:4, 0:4].set(1.0)
    m2 = jnp.zeros((16, 16), dtype=jnp.float32).at[8:12, 8:12].set(1.0)
    inv = create_invisible_mask([m1, m2])
    assert inv.shape == (16, 16)
    assert float(inv[1, 1]) == 1.0 and float(inv[9, 9]) == 1.0 and float(inv[6, 6]) == 0.0
