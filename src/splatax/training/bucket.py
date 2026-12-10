# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Optional capacity bucketing to minimize XLA JIT recompilation during dynamic densification.

Variable-length [..., N, ...] splat arrays are transparently padded to the next
bucket capacity (e.g., powers of 2 or fixed step sizes) with invisible dummy
slots (opacity logit = -100, scale = -10). After JIT forward/backward, gradients
are sliced back to exact length N so DefaultStrategy / MCMCStrategy see exact
variable-length gsplat arrays while compiled steps are reused across densifications.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import jax.numpy as jnp
from jax import Array


def bucket_capacity(n: int, *, min_bucket: int = 1024, step: int | None = None) -> int:
    """Round Gaussian count `n` up to the next JIT cache bucket.

    Uses powers of 2 up to 524,288 (eliminating frequent early-densification
    recompilations while padding remains < 0.2 GB) and quarter-octave steps
    (1.0, 1.25, 1.5, 1.75 * 2^k) above 524,288 so large scenes waste <= 25%.
    """
    if n <= 0:
        return min_bucket
    if step is not None and step > 0:
        return max(min_bucket, ((n + step - 1) // step) * step)
    floor = max(min_bucket, 1)
    if n <= floor:
        return floor
    if n <= 524_288:
        return 1 << (n - 1).bit_length()
    lo = 1 << ((n - 1).bit_length() - 1)
    quarter = lo >> 2
    cap = ((n + quarter - 1) // quarter) * quarter
    return max(floor, cap)


@dataclass(frozen=True)
class BucketedSplats:
    """Splat arrays padded to a bucket capacity, as returned by :func:`pad_splats_to_bucket`.

    Attributes:
        padded: Splat arrays keyed by name, each padded along the leading axis to
            ``capacity`` rows. The first ``n_active`` rows hold the input; the padding rows
            are invisible, with an opacity logit of ``-100``, a log-scale of ``-10``, the
            identity quaternion and zeros in all other arrays.
        n_active: Number of real Gaussians, the leading dimension of the input ``means``.
        capacity: Bucket capacity from :func:`bucket_capacity`; at least ``n_active``.
    """

    padded: dict[str, Array]
    n_active: int
    capacity: int


def pad_splats_to_bucket(
    splats: Mapping[str, Array],
    *,
    min_bucket: int = 1024,
    step: int | None = None,
) -> BucketedSplats:
    """Pad raw pre-activation splat dict to a static bucket capacity with invisible tail slots."""
    means = splats["means"]
    n = int(means.shape[0])
    cap = bucket_capacity(n, min_bucket=min_bucket, step=step)
    pad = cap - n
    if pad == 0:
        return BucketedSplats(padded=dict(splats), n_active=n, capacity=cap)

    padded: dict[str, Array] = {}
    for name, arr in splats.items():
        pad_width = ((0, pad),) + ((0, 0),) * (arr.ndim - 1)
        if name == "opacities":
            # Sigmoid(-100) == 0 -> completely culled in projection
            padded[name] = jnp.pad(arr, pad_width, constant_values=-100.0)
        elif name == "quats":
            tail = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=arr.dtype), (pad, 4))
            padded[name] = jnp.concatenate([arr, tail], axis=0)
        elif name == "scales":
            padded[name] = jnp.pad(arr, pad_width, constant_values=-10.0)
        else:
            padded[name] = jnp.pad(arr, pad_width, constant_values=0.0)
    return BucketedSplats(padded=padded, n_active=n, capacity=cap)


def unpad_grads_from_bucket(grads: Mapping[str, Array], n_active: int) -> dict[str, Array]:
    """Slice bucketed gradients back to the exact active Gaussian count `n_active`."""
    return {name: arr[:n_active] for name, arr in grads.items()}


__all__ = [
    "BucketedSplats",
    "bucket_capacity",
    "pad_splats_to_bucket",
    "unpad_grads_from_bucket",
]
