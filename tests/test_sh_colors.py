# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the colors of the visible Gaussians in a training step."""

from __future__ import annotations

import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import _backend_env
from _training import seen_from, small_scene
from splatax._src.ops import spherical_harmonics
from splatax._src.ops.sh_colors import sh_colors
from splatax._src.pure_jax.sh import _camera_offsets


@pytest.mark.gpu
@pytest.mark.parametrize("has_gate", [False, True], ids=["", "gate"])
@pytest.mark.parametrize("dtype", ["float32", "float16"])
@pytest.mark.parametrize("max_degree,degree", [(1, 1), (2, 2), (3, 0), (3, 2), (3, 3), (4, 4)])
@pytest.mark.parametrize(
    "backend",
    [
        pytest.param("pallas", marks=pytest.mark.pallas),
        pytest.param("cute", marks=pytest.mark.cute),
    ],
)
def test_colors_match_spherical_harmonics(backend, max_degree, degree, dtype, has_gate):
    """More than one block for each of two cameras, and Gaussians that none or one of them sees."""
    n = 600
    gaussians, batch = small_scene(n, sh_degree=max_degree)
    viewmats = seen_from(batch, 0.3, -0.5).cameras.viewmats
    rng = np.random.default_rng(degree)
    shN = jnp.asarray(0.3 * rng.standard_normal(gaussians.shN.shape), dtype)
    radii = jnp.asarray(rng.integers(0, 4, size=(2, n, 2)), jnp.int32)
    moments = jnp.asarray(rng.random(n), jnp.float32)
    gate = (moments, jnp.float32(0.4)) if has_gate else None

    # The coefficients that do not count are NaN, and must not be loaded.
    unused = jnp.arange(shN.shape[1])[None] >= (degree + 1) ** 2 - 1
    if has_gate:
        unused = unused | (moments <= 0.4)[:, None]
    stored = jnp.where(unused[..., None], jnp.nan, shN).astype(dtype)
    with _backend_env(backend):
        got = sh_colors(
            gaussians.means,
            -_camera_offsets(viewmats),
            gaussians.sh0,
            stored,
            radii,
            jnp.int32(degree),
            gate,
        )
    coeffs = gaussians.sh0, jnp.where(unused[..., None], 0.0, shN).astype(jnp.float32)
    with _backend_env("jax"):
        want = spherical_harmonics(max_degree, gaussians.means, viewmats, coeffs, clamp_rgb=True)
    is_visible = jnp.all(radii > 0, axis=-1)
    assert 0.4 < is_visible.mean() < 0.7 and (degree == 0 or jnp.any(want == 0))
    np.testing.assert_allclose(got, jnp.where(is_visible[..., None], want, 0.0), atol=1e-6)
