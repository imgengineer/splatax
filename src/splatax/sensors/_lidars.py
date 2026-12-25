# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Projection and back-projection of spinning LiDARs.

Angles are ``(azimuth, elevation)`` in radians, as in the renderer.
"""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._src.lidar import SpinningLidar, normalize_angle, relative_sensor_angles
from ..geometry import DynamicPose, Pose
from ._cameras import WorldRays, as_float, pose_at, world_rays


class LidarPoints(NamedTuple):
    """Points as a LiDAR sees them.

    Attributes:
        angles: ``(azimuth, elevation)`` in radians, ``(..., 2)``.
        valid: Whether the points are in the field of view, ``(...)``.
        times: Times between 0 and 1 of the frame at which the points are scanned, ``(...)``.
    """

    angles: Array
    valid: Array
    times: Array


def angles_to_rays(angles: Array) -> Array:
    """Unit rays ``(..., 3)`` in the frame of a LiDAR with the given angles ``(..., 2)``."""
    azimuth, elevation = jnp.moveaxis(as_float(angles), -1, 0)
    cos = jnp.cos(elevation)
    return jnp.stack([cos * jnp.cos(azimuth), cos * jnp.sin(azimuth), jnp.sin(elevation)], axis=-1)


def rays_to_angles(rays: Array) -> Array:
    """Angles ``(..., 2)`` of rays ``(..., 3)`` in the frame of a LiDAR.

    The gradient of a ray along the z axis, whose azimuth is undefined, is zero.
    """

    def angles(rays: Array) -> Array:
        x, y, z = jnp.moveaxis(rays, -1, 0)
        return jnp.stack([jnp.arctan2(y, x), jnp.arctan2(z, jnp.hypot(x, y))], axis=-1)

    rays = as_float(rays)
    eps = 1e-12 if rays.dtype == jnp.float64 else 1e-8
    distance_sq = jnp.sum(rays[..., :2] ** 2, axis=-1, keepdims=True)
    on_axis = distance_sq <= eps * jnp.sum(rays**2, axis=-1, keepdims=True)
    return jnp.where(
        on_axis, jax.lax.stop_gradient(angles(rays)), angles(jnp.where(on_axis, 1.0, rays))
    )


def in_field_of_view(angles: Array, lidar: SpinningLidar) -> Array:
    """Whether angles ``(..., 2)`` are in the field of view.

    All bounds have a tolerance of ``2 * lidar.fov_eps_rad``, because rounding would otherwise
    exclude some rays of the outermost rows and columns.
    """
    relative = relative_sensor_angles(as_float(angles), lidar)
    span = jnp.array([lidar.fov_horiz_rad.span, lidar.fov_vert_rad.span], relative.dtype)
    eps = 2.0 * lidar.fov_eps_rad
    return jnp.all((relative <= span + eps) | (relative >= 2.0 * math.pi - eps), axis=-1)


# Compiled, so that the differences to all rows and columns are never stored.
@jax.jit
def scan_times(angles: Array, lidar: SpinningLidar) -> Array:
    """Times between 0 and 1 of the frame at which rays with angles ``(..., 2)`` are scanned.

    The time is that of the column with the nearest azimuth, after subtracting the azimuth offset
    of the row with the nearest elevation.
    """
    angles = as_float(angles)
    azimuth, elevation = angles[..., 0], angles[..., 1]
    row = jnp.argmin(jnp.abs(elevation[..., None] - lidar.row_elevations_rad), axis=-1)
    azimuth = azimuth - lidar.row_azimuth_offsets_rad[row]
    difference = normalize_angle(azimuth[..., None] - lidar.column_azimuths_rad)
    column = jnp.argmin(jnp.abs(difference), axis=-1)
    return column.astype(angles.dtype) / max(lidar.n_columns - 1, 1)


def elements_to_world_rays(
    elements: Array | None, lidar: SpinningLidar, pose: Pose | DynamicPose
) -> WorldRays:
    """Rays in the world of elements of a LiDAR.

    Args:
        elements: Integers ``(row, column)``, ``(..., 2)``. An element outside the LiDAR gets a ray
            of zeros. ``None`` stands for all elements, whose rays have the shape
            ``(n_rows, n_columns, 6)``.
        lidar: The LiDAR.
        pose: Transform from the LiDAR to the world. A :class:`~splatax.geometry.DynamicPose` is
            the motion from the first to the last column.
    """
    if elements is None:
        row, column = jnp.indices((lidar.n_rows, lidar.n_columns))
    else:
        row, column = jnp.moveaxis(jnp.asarray(elements), -1, 0)
    valid = (row >= 0) & (row < lidar.n_rows) & (column >= 0) & (column < lidar.n_columns)
    row, column = jnp.where(valid, row, 0), jnp.where(valid, column, 0)
    directions = angles_to_rays(lidar.element_angles(row, column))
    times = column.astype(directions.dtype) / max(lidar.n_columns - 1, 1)
    out = world_rays(directions, times, pose)
    return out._replace(rays=jnp.where(valid[..., None], out.rays, 0.0))


def world_points_to_angles(
    points: Array,
    lidar: SpinningLidar,
    pose: Pose | DynamicPose,
    *,
    iterations: int = 10,
    initial_time: float = 0.5,
) -> LidarPoints:
    """Angles at which a LiDAR sees points ``(..., 3)`` in the world.

    When the LiDAR moves, the time at which it scans a point depends on the angles and the other
    way around. A fixed-point iteration finds it, which is not differentiated: gradients are those
    of the angles at the time found.

    Args:
        points: Points in the world.
        lidar: The LiDAR.
        pose: Transform from the LiDAR to the world. A :class:`~splatax.geometry.DynamicPose` is
            the motion from the first to the last column.
        iterations: Number of iterations.
        initial_time: Time at which they start.
    """
    points = as_float(points)
    fixed_points, fixed_pose = jax.lax.stop_gradient((points, pose))

    def step(_: int, times: Array) -> Array:
        local = pose_at(fixed_pose, times).apply_inverse(fixed_points)
        return scan_times(rays_to_angles(local), lidar)

    times = jnp.full(points.shape[:-1], initial_time, points.dtype)
    # The angles do not depend on the time if the pose does not.
    iterations = iterations if isinstance(pose, DynamicPose) else 1
    times = jax.lax.fori_loop(0, iterations, step, times)
    angles = rays_to_angles(pose_at(pose, times).apply_inverse(points))
    return LidarPoints(angles, in_field_of_view(angles, lidar), times)


__all__ = [
    "LidarPoints",
    "angles_to_rays",
    "elements_to_world_rays",
    "in_field_of_view",
    "rays_to_angles",
    "scan_times",
    "world_points_to_angles",
]
