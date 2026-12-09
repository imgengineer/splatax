# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""3DGS-MCMC Gaussian relocation math (Eq. 9) matching gsplat.relocation."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array


def compute_relocation(
    opacities: Array,
    scales: Array,
    ratios: Array,
    binoms: Array,
    min_opacity: float = 0.005,
) -> tuple[Array, Array]:
    """Compute opacity- and scale-preserving relocation parameters (3DGS-MCMC Eq. 9).

    Args:
        opacities: [N] or [N, 1] post-sigmoid opacities.
        scales: [N, 3] post-exp scales.
        ratios: [N] integer replication counts (>= 1).
        binoms: [n_max, n_max] Pascal triangle table where binoms[n, k] = comb(n, k).
        min_opacity: minimum clamped opacity.
    Returns:
        (new_opacities matching opacities.shape, new_scales [N, 3]).
    """
    orig_opa_shape = opacities.shape
    opa = jnp.asarray(opacities, dtype=jnp.float32).reshape(-1)
    scl = jnp.asarray(scales, dtype=jnp.float32)
    n_max = int(binoms.shape[0])
    n_clamped = jnp.clip(jnp.asarray(ratios, dtype=jnp.int32).reshape(-1), 1, n_max)
    binoms_f = jnp.asarray(binoms, dtype=jnp.float32)

    eps = float(jnp.finfo(jnp.float32).eps)
    new_opa = jnp.clip(
        1.0 - jnp.power(jnp.maximum(1.0 - opa, 1e-12), 1.0 / n_clamped.astype(jnp.float32)),
        min_opacity,
        1.0 - eps,
    )

    # Vectorized double sum:
    # D(n, o_new) = sum_{i=1..n} sum_{k=0..i-1} binoms[i-1, k] * (-1)^k / sqrt(k+1) * o_new^(k+1)
    def _one_denom(n_val, o_val):
        def outer_body(i, acc):
            # i runs 0 .. n_val - 1 (represents i_1based = i + 1)
            def inner_body(k, inner_acc):
                sign = jnp.where((k & 1) == 0, 1.0, -1.0)
                term = (
                    binoms_f[i, k]
                    * (sign / jnp.sqrt((k + 1).astype(jnp.float32)))
                    * jnp.power(o_val, (k + 1).astype(jnp.float32))
                )
                return inner_acc + term

            return acc + jax.lax.fori_loop(
                0, i + 1, inner_body, jnp.asarray(0.0, dtype=jnp.float32)
            )

        return jax.lax.fori_loop(0, n_val, outer_body, jnp.asarray(0.0, dtype=jnp.float32))

    denom = jax.vmap(_one_denom)(n_clamped, new_opa)
    coeff = opa / jnp.maximum(denom, 1e-12)
    new_scales = scl * coeff[:, None]
    return new_opa.reshape(orig_opa_shape).astype(opacities.dtype), new_scales.astype(scales.dtype)


__all__ = ["compute_relocation"]
