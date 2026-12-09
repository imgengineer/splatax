# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Common utility functions for camera and LiDAR sensor models."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

from splatax.geometry.functional import pose as _geom_pose


def _index_dtype():
    return jnp.int64 if jax.config.jax_enable_x64 else jnp.int32


def wxyz_to_xyzw(quat: Array) -> Array:
    """Reorder a ``wxyz`` quaternion to ``xyzw`` convention."""
    q = jnp.asarray(quat)
    return jnp.concatenate([q[..., 1:], q[..., :1]], axis=-1)


def xyzw_to_wxyz(quat: Array) -> Array:
    """Reorder an ``xyzw`` quaternion to ``wxyz`` convention."""
    q = jnp.asarray(quat)
    return jnp.concatenate([q[..., 3:], q[..., :3]], axis=-1)


def poses_to_matrix(translations: Array | None, rotations: Array | None) -> Array | None:
    """Build ``(N, 4, 4)`` SE(3) matrices from translations and ``wxyz`` quaternions."""
    if translations is None or rotations is None:
        return None
    return _geom_pose.se3pose_to_matrix(jnp.asarray(translations), wxyz_to_xyzw(rotations))


def valid_flags_to_indices(valid_flags: Array | None) -> Array | None:
    """Convert a boolean valid-ray mask to a flat 1D integer index array."""
    if valid_flags is None:
        return None
    return jnp.nonzero(jnp.asarray(valid_flags, dtype=jnp.bool_))[0].astype(_index_dtype())


def compute_scaled_resolution(
    original_resolution: tuple[int, int],
    scale: float | tuple[float, float],
    new_resolution: tuple[int, int] | None = None,
) -> tuple[int, int]:
    """Compute new ``(width, height)`` after scaling, with optional override."""
    if new_resolution is not None:
        return (int(new_resolution[0]), int(new_resolution[1]))
    if isinstance(scale, tuple):
        sx, sy = scale
    else:
        sx = sy = scale
    return (
        int(round(original_resolution[0] * sx)),
        int(round(original_resolution[1] * sy)),
    )


def filter_by_validity(
    data: Array | None, valid_flags: Array | None, return_all: bool
) -> Array | None:
    """Filter array rows by a boolean validity mask unless ``return_all=True``."""
    if data is None or valid_flags is None or return_all:
        return data
    return data[jnp.asarray(valid_flags, dtype=jnp.bool_)]


__all__ = [
    "compute_scaled_resolution",
    "filter_by_validity",
    "poses_to_matrix",
    "valid_flags_to_indices",
    "wxyz_to_xyzw",
    "xyzw_to_wxyz",
]
