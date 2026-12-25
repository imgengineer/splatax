# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Rotations as quaternions ``(w, x, y, z)``, rigid transforms, and their interpolation."""

from ._pose import DynamicPose, Pose, interpolate_poses
from ._quaternion import (
    quat_angular_distance,
    quat_conjugate,
    quat_from_axis_angle,
    quat_from_matrix,
    quat_lerp,
    quat_multiply,
    quat_normalize,
    quat_rotate,
    quat_slerp,
    quat_to_matrix,
)

__all__ = [
    "DynamicPose",
    "Pose",
    "interpolate_poses",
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
