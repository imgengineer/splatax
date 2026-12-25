# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Rotations as unit quaternions ``(w, x, y, z)``.

Leading dimensions broadcast.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array
from jax.typing import ArrayLike


def quat_normalize(quats: Array) -> Array:
    """Quaternions ``(..., 4)`` scaled to unit length.

    Quaternions of almost zero length become the identity and get no gradient.
    """
    q = jnp.asarray(quats)
    sq_norm = jnp.sum(q * q, axis=-1, keepdims=True)
    valid = sq_norm >= (1e-12 if q.dtype == jnp.float64 else 1e-7)
    identity = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=q.dtype)
    return jnp.where(valid, q / jnp.sqrt(jnp.where(valid, sq_norm, 1.0)), identity)


def quat_conjugate(quats: Array) -> Array:
    """Inverse rotations of unit quaternions ``(..., 4)``."""
    q = jnp.asarray(quats)
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def quat_multiply(a: Array, b: Array) -> Array:
    """Products of quaternions ``(..., 4)``, the rotations ``b`` followed by ``a``."""
    aw, ax, ay, az = jnp.moveaxis(jnp.asarray(a), -1, 0)
    bw, bx, by, bz = jnp.moveaxis(jnp.asarray(b), -1, 0)
    return jnp.stack(
        [
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ],
        axis=-1,
    )


def quat_rotate(quats: Array, vectors: Array) -> Array:
    """Rotate ``vectors`` ``(..., 3)`` by unit quaternions ``(..., 4)``."""
    w, xyz = jnp.asarray(quats)[..., :1], jnp.asarray(quats)[..., 1:]
    uv = jnp.cross(xyz, vectors)
    return vectors + 2.0 * (w * uv + jnp.cross(xyz, uv))


def quat_to_matrix(quats: Array) -> Array:
    """Rotation matrices ``(..., 3, 3)`` of quaternions ``(..., 4)`` of any length."""
    w, x, y, z = jnp.moveaxis(quat_normalize(quats), -1, 0)
    elements = [
        1.0 - 2.0 * (y * y + z * z),
        2.0 * (x * y - z * w),
        2.0 * (x * z + y * w),
        2.0 * (x * y + z * w),
        1.0 - 2.0 * (x * x + z * z),
        2.0 * (y * z - x * w),
        2.0 * (x * z - y * w),
        2.0 * (y * z + x * w),
        1.0 - 2.0 * (x * x + y * y),
    ]
    return jnp.stack(elements, axis=-1).reshape(*w.shape, 3, 3)


def quat_from_matrix(matrices: Array) -> Array:
    """Unit quaternions ``(..., 4)`` of rotation matrices ``(..., 3, 3)``."""
    m = jnp.asarray(matrices)
    r00, r01, r02, r10, r11, r12, r20, r21, r22 = jnp.moveaxis(m.reshape(*m.shape[:-2], 9), -1, 0)
    # One candidate for each component that may be the largest, which it divides by.
    traces = jnp.stack(
        [r00 + r11 + r22, r00 - r11 - r22, r11 - r00 - r22, r22 - r00 - r11], axis=-1
    )
    largest = 0.5 * jnp.sqrt(jnp.maximum(traces + 1.0, 1e-12))
    wx, wy, wz = r21 - r12, r02 - r20, r10 - r01
    xy, xz, yz = r01 + r10, r02 + r20, r12 + r21
    zero = jnp.zeros_like(r00)
    rows = [[zero, wx, wy, wz], [wx, zero, xy, xz], [wy, xy, zero, yz], [wz, xz, yz, zero]]
    others = jnp.stack([jnp.stack(row, axis=-1) for row in rows], axis=-2)
    candidates = others * (0.25 / largest)[..., None] + largest[..., None] * jnp.eye(
        4, dtype=m.dtype
    )
    best = jnp.argmax(traces, axis=-1)[..., None, None]
    return quat_normalize(jnp.take_along_axis(candidates, best, axis=-2)[..., 0, :])


def quat_from_axis_angle(axes: Array, angles: ArrayLike) -> Array:
    """Rotations by ``angles`` ``(...)`` in radians around unit vectors ``(..., 3)``."""
    axes = jnp.asarray(axes)
    half = 0.5 * jnp.asarray(angles, dtype=axes.dtype)[..., None]
    xyz = axes * jnp.sin(half)
    return jnp.concatenate([jnp.broadcast_to(jnp.cos(half), (*xyz.shape[:-1], 1)), xyz], axis=-1)


def quat_angular_distance(a: Array, b: Array) -> Array:
    """Angles in radians ``(...)`` between the rotations ``a`` and ``b`` ``(..., 4)``."""
    difference = quat_multiply(quat_conjugate(quat_normalize(a)), quat_normalize(b))
    sin_sq = jnp.sum(difference[..., 1:] ** 2, axis=-1)
    equal = sin_sq == 0.0
    sin = jnp.where(equal, 0.0, jnp.sqrt(jnp.where(equal, 1.0, sin_sq)))
    # More exact for small angles than the arccos of the scalar product.
    return 2.0 * jnp.arctan2(sin, jnp.abs(difference[..., 0]))


def quat_lerp(a: Array, b: Array, t: ArrayLike) -> Array:
    """Normalized linear interpolation from ``a`` to ``b`` ``(..., 4)`` at ``t`` ``(...)``."""
    a, b = jnp.asarray(a), jnp.asarray(b)
    t = jnp.asarray(t, dtype=a.dtype)[..., None]
    b = jnp.where(jnp.sum(a * b, axis=-1, keepdims=True) < 0.0, -b, b)
    return quat_normalize((1.0 - t) * a + t * b)


def quat_slerp(a: Array, b: Array, t: ArrayLike) -> Array:
    """Spherical linear interpolation from ``a`` to ``b`` ``(..., 4)`` at ``t`` ``(...)``.

    Follows the shorter arc with constant angular velocity, which also holds for ``t`` outside
    ``[0, 1]``.
    """
    a, b = quat_normalize(a), quat_normalize(b)
    t = jnp.asarray(t, dtype=a.dtype)[..., None]
    dot = jnp.sum(a * b, axis=-1, keepdims=True)
    b = jnp.where(dot < 0.0, -b, b)
    cos = jnp.clip(jnp.abs(dot), 0.0, 1.0)
    # Close rotations are interpolated linearly, because the sine below vanishes.
    close = cos > 0.9995
    theta = jnp.arccos(jnp.where(close, 0.0, cos))
    spherical = (jnp.sin((1.0 - t) * theta) * a + jnp.sin(t * theta) * b) / jnp.sin(theta)
    return jnp.where(close, quat_normalize((1.0 - t) * a + t * b), spherical)


__all__ = [
    "quat_angular_distance",
    "quat_conjugate",
    "quat_from_axis_angle",
    "quat_from_matrix",
    "quat_lerp",
    "quat_multiply",
    "quat_normalize",
    "quat_rotate",
    "quat_slerp",
    "quat_to_matrix",
]
