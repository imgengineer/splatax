# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Opacity and size of the copies of a Gaussian (3DGS-MCMC, equation 9)."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

_MAX_COPIES = 51
_EPS = float(np.finfo(np.float32).eps)


@functools.lru_cache(maxsize=1)
def _binomials() -> np.ndarray:
    """Binomial coefficients of ``n + 1`` and ``k + 1`` at ``[n, k]``."""
    size = range(_MAX_COPIES)
    return np.array([[math.comb(n + 1, k + 1) for k in size] for n in size], dtype=np.float64)


def relocation_factors(
    opacities: Array, ratios: Array, min_opacity: float | Array
) -> tuple[Array, Array]:
    """New opacities, and the factors of the scales, of Gaussians that become ``ratios`` copies."""
    binomials = jnp.asarray(_binomials(), dtype=jnp.float32)
    copies = jnp.clip(ratios, 1, _MAX_COPIES)
    new_opacities = jnp.clip(
        1.0
        - jnp.power(
            jnp.maximum(1.0 - opacities, jnp.float32(1e-12)), 1.0 / copies.astype(jnp.float32)
        ),
        jnp.asarray(min_opacity, dtype=jnp.float32),
        jnp.float32(1.0 - _EPS),
    )

    def denominator(n: Array, opacity: Array) -> Array:
        def body(k, carry):
            acc, power = carry
            sign = jnp.where((k & 1) == 0, jnp.float32(1.0), jnp.float32(-1.0))
            term = binomials[n - 1, k] * (sign * jax.lax.rsqrt((k + 1).astype(jnp.float32))) * power
            return acc + term, power * opacity

        return jax.lax.fori_loop(0, n, body, (jnp.float32(0.0), opacity))[0]

    denominators = jax.vmap(denominator)(copies, new_opacities)
    return new_opacities, opacities / jnp.maximum(denominators, jnp.float32(1e-12))


def np_relocation_factors(
    opacities: np.ndarray, ratios: np.ndarray, min_opacity: float
) -> tuple[np.ndarray, np.ndarray]:
    """:func:`relocation_factors` with NumPy, which has nothing to compile for each new shape."""
    copies = np.clip(ratios, 1, _MAX_COPIES)
    new_opacities = np.clip(
        1.0 - np.power(np.maximum(1.0 - opacities, 1e-12), 1.0 / copies.astype(np.float32)),
        min_opacity,
        1.0 - _EPS,
    ).astype(np.float32)
    base = new_opacities.astype(np.float64)
    power = base.copy()
    denominators = np.zeros_like(base)
    for k in range(int(copies.max(initial=0))):
        sign = 1.0 if (k & 1) == 0 else -1.0
        denominators += _binomials()[copies - 1, k] * (sign / math.sqrt(k + 1)) * power
        power *= base
    return new_opacities, opacities / np.maximum(denominators.astype(np.float32), np.float32(1e-12))


def compute_relocation(
    opacities: Array, scales: Array, ratios: Array, *, min_opacity: float = 0.005
) -> tuple[Array, Array]:
    """Opacities and scales with which copies of a Gaussian look like the original.

    See equation 9 of "3D Gaussian Splatting as Markov Chain Monte Carlo".

    Args:
        opacities: Opacities of the originals, ``(N,)``.
        scales: Standard deviations of the originals, ``(N, 3)``.
        ratios: Number of copies that replace each original, ``(N,)``, from 1 to 51.
        min_opacity: Smallest opacity of a copy.

    Returns:
        Opacities, ``(N,)``, and standard deviations, ``(N, 3)``, of the copies.
    """
    new_opacities, factors = relocation_factors(
        opacities.astype(jnp.float32), jnp.asarray(ratios, dtype=jnp.int32), min_opacity
    )
    new_scales = scales.astype(jnp.float32) * factors[:, None]
    return new_opacities.astype(opacities.dtype), new_scales.astype(scales.dtype)
