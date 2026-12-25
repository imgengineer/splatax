# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pure Python/JAX helpers shared across the backends."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
from jax import Array

from .constants import MAX_ISECTS


def _accutile_tsm1(tile_size: int) -> float:
    """Discrete pixel-center width ``tile_size - 1`` (plus rounding slack) for power-of-2 tiles."""
    if tile_size >= 1 and (tile_size & (tile_size - 1)) == 0:
        return float(tile_size - 1) + 1e-4
    return float(tile_size)


def _bucket_pairs(n: int) -> int:
    """Round pair buffer capacity up to a small set of power-of-2 / half-step buckets."""
    if n <= 1024:
        return 1024
    bit = 1 << (n - 1).bit_length()
    half = (bit >> 1) + (bit >> 2)
    return half if n <= half else bit


def _check_isects(n: int) -> int:
    """Return a number of tile-Gaussian intersections, or raise if no buffer can hold them."""
    if n > MAX_ISECTS:
        raise ValueError(
            "More than 2**30 tile-Gaussian intersections are not supported. Most Gaussians of "
            "such a view cover a large part of the image: check that the scales are activated "
            "(not log-scales) and that training did not diverge."
        )
    return n


def round_up_isects(n: int) -> int:
    """1 or 1.5 times a power of two, so that few different buffer sizes are compiled."""
    if n <= 1024:
        return 1024
    power = 1 << (n - 1).bit_length()
    between = 3 * (power >> 2)
    return min(between if n <= between else power, MAX_ISECTS)


def _hold_isect_offsets(offsets: Array) -> Array:
    """Hold int32 prefix sums of tile counts at ``MAX_ISECTS + 1`` once they exceed ``MAX_ISECTS``.

    They would wrap around at ``2**31``, and a negative offset passes every ``slot < capacity``
    test. No step is long enough to jump over the range that is detected here.
    """
    index = jnp.arange(offsets.size, dtype=jnp.int32)
    above = (offsets < 0) | (offsets > MAX_ISECTS)
    first = jnp.min(jnp.where(above, index, offsets.size))
    return jnp.where(index < first, offsets, MAX_ISECTS + 1)


def _isect_end_offsets(counts: Array, num_tiles: int) -> Array:
    """Inclusive int32 prefix sum of the tile counts, held as in :func:`_hold_isect_offsets`."""
    ends = jnp.cumsum(counts, dtype=jnp.int32)
    return ends if counts.size * num_tiles <= MAX_ISECTS else _hold_isect_offsets(ends)


def _safe_contrib_inputs(
    means2d: Array, conics: Array, opacities: Array
) -> tuple[Array, Array, Array]:
    """Flatten contributor-query inputs, substituting dummy buffers when ``opacities`` is empty."""
    if int(opacities.size) == 0:
        return (
            jnp.zeros((2,), dtype=jnp.float32),
            jnp.zeros((3,), dtype=jnp.float32),
            jnp.zeros((1,), dtype=jnp.float32),
        )
    return (
        means2d.astype(jnp.float32).reshape(-1),
        conics.astype(jnp.float32).reshape(-1),
        opacities.astype(jnp.float32).reshape(-1),
    )


def _unpack_cot_f32(val: Any) -> tuple[bool, Array]:
    """Return ``(has_grad, flat_f32)`` for a cotangent that may be a ``SymbolicZero``."""
    if isinstance(val, jax.custom_derivatives.SymbolicZero):
        return False, jnp.zeros((1,), dtype=jnp.float32)
    return True, val.astype(jnp.float32).reshape(-1)


def _should_use_aos_2dgs(
    tile_size: int, cdim: int, m_count: int, n_isects: int, save_bwd_state: bool
) -> bool:
    """Gate AoS packing for 16x16 2DGS tiles with cdim <= 4 when reused or dense (>= 2x)."""
    return (
        tile_size == 16
        and cdim <= 4
        and m_count > 0
        and n_isects > 0
        and (save_bwd_state or n_isects >= 2 * m_count)
    )


def _eval3d_fwd_stride(cdim: int, use_hit_distance: bool, return_normals: bool) -> int:
    """16B-aligned float32 stride for precomputed Eval3D forward AoS tuples."""
    n_col = cdim - 1 if use_hit_distance else cdim
    raw = 13 + n_col + (3 if return_normals else 0) + (3 if use_hit_distance else 0)
    return ((raw + 3) // 4) * 4


def _should_use_aos_eval3d(
    tile_size: int,
    cdim: int,
    bn_count: int,
    in_count: int,
    n_isects: int,
    save_bwd_state: bool,
) -> bool:
    """Gate precomputed AoS packing for 8x8 and 16x16 Eval3D tiles with cdim <= 4."""
    return (
        tile_size in (8, 16)
        and cdim <= 4
        and bn_count > 0
        and in_count > 0
        and n_isects > 0
        and (save_bwd_state or n_isects >= 2 * in_count)
    )


def _sh_coeff_mode(
    lead: tuple[int, ...], batch: tuple[int, ...], n_cams: int, n_gauss: int
) -> int | None:
    """How the GPU kernels index spherical harmonics coefficients of shape ``(*lead, K, D)``.

    0: own coefficients for each camera, 1: for each batch element, 2: shared by all. ``None``: the
    kernels cannot broadcast this shape.
    """
    if lead == (*batch, n_cams, n_gauss):
        return 0
    if lead in ((*batch, n_gauss), (*batch, 1, n_gauss)):
        return 1
    if lead[-1:] == (n_gauss,) and all(d == 1 for d in lead[:-1]):
        return 2
    return None
