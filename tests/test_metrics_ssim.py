# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Image metrics: SSIM as in TorchMetrics (``data_range=1.0``), and calls outside and inside of ``jax.jit``."""

from __future__ import annotations

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from splatax.metrics import LPIPS, psnr, ssim

# TorchMetrics 1.8.2 in float64 on the CPU, for the images built by _pattern below.
_TM_RGB = 0.8571692404
_TM_GRAY = 0.4554573922


def _pattern(h: int, w: int, c: int, phase: float) -> np.ndarray:
    i = np.arange(h, dtype=np.float64)[:, None, None]
    j = np.arange(w, dtype=np.float64)[None, :, None]
    k = np.arange(c, dtype=np.float64)[None, None, :]
    img = (
        0.5
        + 0.35 * np.sin(0.37 * i + 0.23 * j + 1.1 * k + phase)
        + 0.1 * np.cos(0.011 * i * j + phase)
    )
    return img.astype(np.float32)


def test_ssim_matches_torchmetrics() -> None:
    a, b = _pattern(29, 41, 3, 0.0), _pattern(29, 41, 3, 0.4)
    assert float(ssim(a, b)) == pytest.approx(_TM_RGB, abs=5e-6)
    gray = float(ssim(_pattern(29, 41, 1, 0.0), _pattern(29, 41, 1, 0.9)))
    assert gray == pytest.approx(_TM_GRAY, abs=5e-6)
    assert float(ssim(np.stack([a, b]), np.stack([b, a]))) == pytest.approx(_TM_RGB, abs=5e-6)


def test_ssim_rejects_images_too_small_for_reflection_padding() -> None:
    img = np.full((5, 5, 3), 0.5, np.float32)
    with pytest.raises(ValueError, match="more than 5 pixels"):
        ssim(img, img)


@pytest.mark.parametrize("name", ["psnr", "ssim", "lpips"])
@jax.default_matmul_precision("highest")
def test_metrics_inside_and_outside_of_jit(name: str) -> None:
    """Outside of ``jax.jit``, SSIM and LPIPS compile themselves with an option it does not nest."""
    metric = {"psnr": psnr, "ssim": ssim, "lpips": LPIPS(backend="gabor")}[name]
    a, b = (jnp.asarray(_pattern(29, 41, 3, phase)) for phase in (0.0, 0.4))
    value, grad = jax.value_and_grad(metric)(a, b)
    inside, grad_inside = jax.jit(jax.value_and_grad(metric))(a, b)
    others = metric(a, b), jax.jit(lambda: metric(a, b))(), jax.vmap(metric)(a[None], b[None])[0]
    np.testing.assert_allclose([inside, *others], value, rtol=1e-5)
    np.testing.assert_allclose(grad_inside, grad, atol=1e-4 * float(jnp.abs(grad).max()))
