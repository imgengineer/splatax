# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""HexPlane spatio-temporal regularizers."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import jax.numpy as jnp
from flax import nnx
from jax import Array

if TYPE_CHECKING:
    from .hexplane import HexPlaneField

__all__ = [
    "hexplane_regularization",
    "plane_smoothness",
    "time_l1",
    "time_smoothness",
]


def _unwrap(p: Any) -> Array:
    if isinstance(p, nnx.Variable):
        return jnp.asarray(p.get_value())
    return jnp.asarray(p)


def _second_difference_squared(planes: Sequence[Any]) -> Array:
    total: Array | None = None
    first_dtype = jnp.float32
    for raw_p in planes:
        p = _unwrap(raw_p)
        first_dtype = p.dtype
        if p.ndim != 4:
            raise ValueError(
                f"Expected 4D plane arrays (B, C, H, W); got {p.ndim}D shape {tuple(p.shape)}."
            )
        if p.shape[-2] < 3:
            continue
        first = p[..., 1:, :] - p[..., :-1, :]
        second = first[..., 1:, :] - first[..., :-1, :]
        contribution = jnp.mean(second * second)
        total = contribution if total is None else total + contribution
    if total is None:
        return jnp.zeros((), dtype=first_dtype)
    return total


def plane_smoothness(planes: Sequence[Any]) -> Array:
    """Spatial 2D smoothness — sum of mean squared second-difference along H."""
    return _second_difference_squared(planes)


def time_smoothness(planes: Sequence[Any]) -> Array:
    """Temporal smoothness — mean squared second-difference along H (time axis)."""
    return _second_difference_squared(planes)


def time_l1(planes: Sequence[Any]) -> Array:
    """L1 deviation from 1.0 on spatio-temporal planes."""
    total: Array | None = None
    first_dtype = jnp.float32
    for raw_p in planes:
        p = _unwrap(raw_p)
        first_dtype = p.dtype
        contribution = jnp.mean(jnp.abs(1.0 - p))
        total = contribution if total is None else total + contribution
    if total is None:
        return jnp.zeros((), dtype=first_dtype)
    return total


def hexplane_regularization(
    field: HexPlaneField,
    lambda_plane_smooth: float = 1.0,
    lambda_time_smooth: float = 1.0,
    lambda_time_l1: float = 1.0,
) -> Array:
    """Weighted sum of spatial smoothness, temporal smoothness, and time L1."""
    spatial = field.spatial_planes()
    temporal = field.temporal_planes()
    return (
        lambda_plane_smooth * plane_smoothness(spatial)
        + lambda_time_smooth * time_smoothness(temporal)
        + lambda_time_l1 * time_l1(temporal)
    )
