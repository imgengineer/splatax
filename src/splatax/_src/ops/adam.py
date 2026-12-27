# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Selective Adam updates."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array

from ..numerics import (
    _f32_to_bf16_sr,
    _f32_to_f16_sr,
    pack_moments,
    safe_normalize,
    unpack_moments,
)
from ..pure_jax.sh import _eval_sh_bases


def adam(
    param: Array,
    param_grad: Array,
    exp_avg: Array,
    exp_avg_sq: Array,
    valid: Array | None,
    lr: float | Array,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[Array, Array, Array]:
    """New parameters and moments of the rows for which ``valid`` holds, in the type of ``param``."""
    exp_avg, exp_avg_sq = exp_avg.astype(param.dtype), exp_avg_sq.astype(param.dtype)
    m_new = b1 * exp_avg + (1.0 - b1) * param_grad
    v_new = b2 * exp_avg_sq + (1.0 - b2) * (param_grad * param_grad)
    p_new = param - lr * m_new / (jnp.sqrt(v_new) + eps)
    if valid is not None:
        mask = jnp.asarray(valid, dtype=jnp.bool_).reshape((-1,) + (1,) * (param.ndim - 1))
        return (
            jnp.where(mask, p_new, param),
            jnp.where(mask, m_new, exp_avg),
            jnp.where(mask, v_new, exp_avg_sq),
        )
    return p_new, m_new, v_new


def merged_sh_adam(
    shN: Array,
    exp_avg: Array,
    exp_avg_sq: Array,
    means: Array,
    color_grads: Array,
    visible: Array,
    offsets: Array,
    degrees: Array,
    rates: Array,
    count: Array,
    rounding_seed: Array,
    threshold: Array | None,
    *,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[Array, Array, Array]:
    """Adam updates of the higher spherical harmonics coefficients for ``K`` steps, in their order.

    The gradient of a coefficient is the product of its basis function in the viewing direction and
    the gradient of the color, summed over the ``C`` cameras of a step, so the steps only need to
    keep the gradients of the colors. The GPU kernels load and store the coefficients and moments
    once for all steps, instead of once for each.

    Args:
        shN: Coefficients ``(N, B, 3)``, as float32 or float16.
        exp_avg: First moments, or an empty array for updates without them.
        exp_avg_sq: Second moments of the coefficients, or one for each Gaussian ``(N, 1, 1)``. An
            array of uint16 holds both moments, see :func:`splatax._src.numerics.pack_moments`.
        means: Positions ``(N, 3)``. The gradients use the present ones for all steps.
        color_grads: Gradients of the colors for each step and camera ``(K, C, N, 3)``, as bfloat16.
        visible: Bits of the Gaussians that each camera sees, ``(K, C, ceil(N / 32))`` as int32. A
            step updates the Gaussians that any of its cameras sees.
        offsets: Minus the position of each camera ``(K, C, 3)``.
        degrees: Degree of the spherical harmonics in each step ``(K,)``. Coefficients above the
            highest one stay as they are, together with their moments.
        rates: Learning rate of each step ``(K,)``.
        count: Number of steps to apply. The arrays above can hold more.
        rounding_seed: Seed of the stochastic rounding of float16 coefficients, bfloat16 second
            moments and packed moments. The updates themselves are computed in float32, and rounded
            once.
        threshold: Gaussians whose second moment does not exceed this only update that.
        b1: Decay of the first moments.
        b2: Decay of the second moments.
        eps: Added to the root of the second moments.

    Returns:
        The new coefficients and moments.
    """
    n, bands = shN.shape[:2]
    band_degrees = jnp.asarray([math.isqrt(j) for j in range(1, bands + 1)])[:, None]
    is_counted = jnp.arange(degrees.shape[0]) < count
    is_used = band_degrees <= jnp.max(jnp.where(is_counted, degrees, 0))
    is_packed = exp_avg_sq.dtype == jnp.uint16
    m, v = unpack_moments(exp_avg_sq) if is_packed else (exp_avg, exp_avg_sq)
    has_m, has_row_v = m.size > 0, v.size != shN.size
    bits = jnp.unpackbits(
        jax.lax.bitcast_convert_type(visible, jnp.uint8).reshape(*visible.shape[:2], -1),
        axis=-1,
        count=n,
        bitorder="little",
    ).astype(jnp.bool_)

    def update(t: Array, old: tuple[Array, Array, Array]) -> tuple[Array, Array, Array]:
        p, m, v = old
        grads = jnp.zeros(shN.shape, dtype=jnp.float32)
        for c in range(visible.shape[1]):
            bases = _eval_sh_bases(math.isqrt(bands), safe_normalize(means + offsets[t, c]))
            products = bases[:, 1:, None] * color_grads[t, c].astype(jnp.float32)[:, None, :]
            grads = grads + jnp.where(bits[t, c][:, None, None], products, 0.0)
        grads = jnp.where(band_degrees <= degrees[t], grads, 0.0)
        squares = grads * grads
        if has_row_v:
            num_active = jnp.maximum(3 * ((degrees[t] + 1) ** 2 - 1), 1)
            squares = jnp.sum(squares, axis=(1, 2), keepdims=True) / num_active
        v = b2 * v + (1.0 - b2) * squares
        if has_m:
            grads = m = b1 * m + (1.0 - b1) * grads
        p = p - rates[t] * grads / (jnp.sqrt(v) + eps)
        is_visible = jnp.any(bits[t], axis=0)[:, None, None]
        p, m, v = (jnp.where(is_visible, x, y) for x, y in zip((p, m, v), old, strict=True))
        return p, m, v

    first = tuple(x.astype(jnp.float32) for x in (shN, m, v))
    p, m, v = (
        jnp.where(is_used, x, y) if x.shape == shN.shape else x
        for x, y in zip(jax.lax.fori_loop(0, count, update, first), first, strict=True)
    )
    if threshold is not None:
        is_kept = first[2] > threshold
        p, m = (jnp.where(is_kept, x, y) for x, y in zip((p, m), first[:2], strict=True))
    if shN.dtype == jnp.float16:
        p = _f32_to_f16_sr(p, rounding_seed)
    if is_packed:
        is_seen = jnp.any(bits & is_counted[:, None, None], axis=(0, 1))[:, None, None]
        packed = pack_moments(m, v, rounding_seed)
        return p, exp_avg, jnp.where(is_seen & is_used, packed, exp_avg_sq)
    if exp_avg_sq.dtype == jnp.bfloat16:
        v = _f32_to_bf16_sr(v, rounding_seed)
    return p, m.astype(exp_avg.dtype), v
