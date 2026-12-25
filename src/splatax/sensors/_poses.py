# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Dataclasses for sensor pose and trajectory representations (wxyz quaternions)."""

from __future__ import annotations

from dataclasses import dataclass

import jax
import jax.numpy as jnp
from jax import Array


@jax.tree_util.register_pytree_node_class
@dataclass
class Pose:
    """Static SE(3) sensor-to-world pose with translation and wxyz quaternion rotation.

    Attributes:
        translation: ``(3,)`` translation vector ``[x, y, z]``.
        rotation: ``(4,)`` unit quaternion in ``wxyz`` format ``[qw, qx, qy, qz]``.
    """

    translation: Array
    rotation: Array

    def tree_flatten(self):
        return (self.translation, self.rotation), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)


@jax.tree_util.register_pytree_node_class
@dataclass
class Trajectory:
    """Piecewise pose trajectory defined by control poses at normalized times.

    Attributes:
        control_poses: Tuple of :class:`Pose` keyframes.
        control_count: Number of control poses (equals ``len(control_poses)``).
        control_times: ``(N,)`` array of normalized times in ``[0, 1]``.
    """

    control_poses: tuple[Pose, ...]
    control_count: int
    control_times: Array

    def tree_flatten(self):
        return (self.control_poses, self.control_times), self.control_count

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        control_poses, control_times = children
        return cls(
            control_poses=control_poses,
            control_count=aux_data,
            control_times=control_times,
        )


@jax.tree_util.register_pytree_node_class
@dataclass
class DynamicPose:
    """Time-varying sensor-to-world pose over normalized frame time ``[0, 1]``.

    Represents LERP/SLERP interpolation between ``start_pose`` (t=0) and
    ``end_pose`` (t=1).
    """

    start_pose: Pose
    end_pose: Pose

    def tree_flatten(self):
        return (self.start_pose, self.end_pose), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children)

    @staticmethod
    def from_static_pose(pose: Pose) -> DynamicPose:
        """Create a DynamicPose from a static (constant) pose."""
        end = Pose(
            translation=jnp.array(pose.translation, copy=True),
            rotation=jnp.array(pose.rotation, copy=True),
        )
        return DynamicPose(start_pose=pose, end_pose=end)

    def to_trajectory(self) -> Trajectory:
        """Convert to a two-keyframe :class:`Trajectory` at ``t = [0.0, 1.0]``."""
        dtype = jnp.asarray(self.start_pose.translation).dtype
        control_times = jnp.asarray([0.0, 1.0], dtype=dtype)
        return Trajectory(
            control_poses=(self.start_pose, self.end_pose),
            control_count=2,
            control_times=control_times,
        )


__all__ = ["DynamicPose", "Pose", "Trajectory"]
