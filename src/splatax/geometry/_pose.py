# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Rigid transforms and their interpolation over time."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import struct
from jax import Array
from jax.typing import ArrayLike

from ._quaternion import (
    quat_conjugate,
    quat_from_matrix,
    quat_multiply,
    quat_normalize,
    quat_rotate,
    quat_slerp,
    quat_to_matrix,
)


class Pose(struct.PyTreeNode):
    """Rigid transforms, for example from the frame of a sensor to the world.

    An immutable pytree. ``a @ b`` applies ``b`` first. Leading dimensions broadcast.

    Attributes:
        translation: Translations, ``(..., 3)``.
        rotation: Unit quaternions ``(w, x, y, z)``, ``(..., 4)``.
    """

    translation: Array
    rotation: Array

    @classmethod
    def identity(cls) -> Pose:
        """The transform that changes nothing."""
        return cls(translation=jnp.zeros(3), rotation=jnp.array([1.0, 0.0, 0.0, 0.0]))

    @classmethod
    def from_matrix(cls, matrices: Array) -> Pose:
        """Transforms of matrices ``(..., 4, 4)``."""
        matrices = jnp.asarray(matrices)
        return cls(
            translation=matrices[..., :3, 3], rotation=quat_from_matrix(matrices[..., :3, :3])
        )

    def matrix(self) -> Array:
        """Matrices ``(..., 4, 4)``."""
        rotation = quat_to_matrix(self.rotation)
        shape = jnp.broadcast_shapes(self.translation.shape[:-1], rotation.shape[:-2])
        rotation = jnp.broadcast_to(rotation, (*shape, 3, 3))
        translation = jnp.broadcast_to(self.translation, (*shape, 3))
        top = jnp.concatenate([rotation, translation[..., None]], axis=-1)
        bottom = jnp.broadcast_to(jnp.array([0.0, 0.0, 0.0, 1.0], dtype=top.dtype), (*shape, 1, 4))
        return jnp.concatenate([top, bottom], axis=-2)

    def inverse(self) -> Pose:
        """The inverse transforms."""
        rotation = quat_conjugate(quat_normalize(self.rotation))
        return Pose(translation=-quat_rotate(rotation, self.translation), rotation=rotation)

    def __matmul__(self, other: Pose) -> Pose:
        return Pose(
            translation=self.apply(other.translation),
            rotation=quat_multiply(quat_normalize(self.rotation), quat_normalize(other.rotation)),
        )

    def apply(self, points: Array) -> Array:
        """Transform points ``(..., 3)``."""
        return self.rotate(points) + self.translation

    def apply_inverse(self, points: Array) -> Array:
        """Transform points ``(..., 3)`` by the inverse.

        Subtracts the translation first, which is more exact than ``inverse().apply(points)`` far
        from the origin.
        """
        rotation = quat_conjugate(quat_normalize(self.rotation))
        return quat_rotate(rotation, points - self.translation)

    def rotate(self, directions: Array) -> Array:
        """Rotate directions ``(..., 3)``."""
        return quat_rotate(quat_normalize(self.rotation), directions)


class DynamicPose(struct.PyTreeNode):
    """Motion with constant velocity from one pose to another.

    Attributes:
        start: Pose at time 0.
        end: Pose at time 1.
    """

    start: Pose
    end: Pose

    def at(self, times: ArrayLike) -> Pose:
        """Poses at ``times`` ``(...)``.

        Translations are interpolated linearly and rotations spherically, and extrapolated outside
        ``[0, 1]``.
        """
        times = jnp.asarray(times)
        start, end = self.start.translation, self.end.translation
        return Pose(
            translation=start + (end - start) * times[..., None],
            rotation=quat_slerp(self.start.rotation, self.end.rotation, times),
        )


def _signed(times: ArrayLike) -> Array:
    times = jnp.asarray(times)
    if jnp.issubdtype(times.dtype, jnp.unsignedinteger):
        times = times.astype(jnp.int64 if jax.config.jax_enable_x64 else jnp.int32)
    return times


def interpolate_poses(times: ArrayLike, key_times: ArrayLike, keys: Pose) -> Pose:
    """Poses at ``times`` between keyframes, like :func:`jax.numpy.interp`.

    ``jax.vmap`` interpolates several tracks. Tracks of different lengths can be padded by
    repeating the last keyframe.

    Args:
        times: Times to interpolate at, ``(...)``. Before the first and after the last keyframe,
            the pose is that of the keyframe.
        key_times: Increasing times of the keyframes, ``(K,)``. Integer times keep their full
            precision, even if microseconds wrap around to ``int32``, as long as all times lie
            within 35 minutes.
        keys: Poses of the keyframes, with arrays ``(K, 3)`` and ``(K, 4)``.
    """
    key_times = _signed(key_times)
    times = _signed(times) - key_times[0]
    key_times = key_times - key_times[0]
    after = jnp.clip(jnp.searchsorted(key_times, times), 1, key_times.shape[0] - 1)
    start, end = (jax.tree.map(lambda x, i=i: x[i], keys) for i in (after - 1, after))
    dtype = keys.translation.dtype
    span = (key_times[after] - key_times[after - 1]).astype(dtype)
    elapsed = (times - key_times[after - 1]).astype(dtype)
    fraction = jnp.where(span > 0.0, elapsed / jnp.where(span > 0.0, span, 1.0), 0.0)
    return DynamicPose(start, end).at(jnp.clip(fraction, 0.0, 1.0))


__all__ = ["DynamicPose", "Pose", "interpolate_poses"]
