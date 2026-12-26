# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Colors of the visible Gaussians in a training step."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..backend import use_pallas


def sh_colors(
    means: Array,
    centers: Array,
    sh0: Array,
    shN: Array,
    radii: Array,
    degree: Array,
    gate: tuple[Array, Array] | None = None,
) -> Array:
    """Colors in the viewing directions of several cameras ``(C, N, 3)``, clamped to at least 0.

    Without gradients. One thread evaluates a color and only loads the coefficients that it needs,
    so that hidden Gaussians and higher degrees cost almost nothing. Only for GPUs.

    Args:
        means: Positions ``(N, 3)``.
        centers: Positions of the cameras ``(C, 3)``.
        sh0: Coefficients of degree 0, ``(N, 1, 3)``.
        shN: Coefficients of the higher degrees ``(N, B, 3)``, as float32 or float16.
        radii: Radii ``(C, N, 2)`` of the projected Gaussians. The color of those where one is 0
            is 0.
        degree: Degree to evaluate, ``()``. At most the one that ``shN`` is for.
        gate: Values ``(N,)`` and a threshold ``()``. ``shN`` counts only for greater values.
    """
    arrays = means, centers.astype(jnp.float32), sh0, shN, radii, jnp.reshape(degree, (1,)), gate
    if use_pallas(jnp.float32):
        from ..pallas._sh_colors import sh_colors_pallas

        return sh_colors_pallas(*arrays)
    from ..cute._sh_colors import sh_colors_cute

    return sh_colors_cute(*arrays)
