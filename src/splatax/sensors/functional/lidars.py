# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Stateless functional spinning-LiDAR operations (Layer 1)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array

from splatax.geometry.functional import quaternion as _geom_quat

from ..models.common.pose import DynamicPose
from ..models.common.utils import (
    poses_to_matrix,
    valid_flags_to_indices,
    wxyz_to_xyzw,
)
from ..models.lidars.types import (
    RowOffsetStructuredSpinningLidarProjection,
    SpinningDirection,
)
from .cameras import (
    _interpolate_dynamic_pose,
    _timestamp_bounds,
    _timestamps_from_relative,
)
from .return_types import (
    SensorAnglesReturn,
    SensorRayReturn,
    WorldPointsToSensorAnglesReturn,
    WorldRaysReturn,
)

_TWO_PI = 2.0 * math.pi


def _normalize_angle(angle: Array) -> Array:
    """Wrap angles to ``[-pi, pi)``."""
    wrapped = jnp.fmod(angle + math.pi, _TWO_PI)
    wrapped = jnp.where(wrapped < 0.0, wrapped + _TWO_PI, wrapped)
    return wrapped - math.pi


def _normalize_ray(rays: Array) -> Array:
    floor = 1e-40 if rays.dtype == jnp.float64 else 1e-20
    norm_sq = jnp.maximum(jnp.sum(rays * rays, axis=-1, keepdims=True), floor)
    return rays * jax.lax.rsqrt(norm_sq)


def _check_lidar_projection(projection: object) -> None:
    if not isinstance(projection, RowOffsetStructuredSpinningLidarProjection):
        raise TypeError(f"Unsupported LiDAR projection: {type(projection).__name__}")


def _ray_angles(rays: Array) -> Array:
    x, y, z = rays[..., 0], rays[..., 1], rays[..., 2]
    return jnp.stack([jnp.arctan2(z, jnp.hypot(x, y)), jnp.arctan2(y, x)], axis=-1)


def sensor_rays_to_sensor_angles(
    sensor_rays: Array,
    *,
    allow_device_transfer: bool = False,
) -> SensorAnglesReturn:
    """Convert sensor-frame ray directions ``(N, 3)`` to ``[elevation, azimuth]`` ``(N, 2)``.

    The gradient of a ray along the z axis, whose azimuth is undefined, is zero.
    """
    del allow_device_transfer
    rays = jnp.asarray(sensor_rays)
    eps = 1e-12 if rays.dtype == jnp.float64 else 1e-8
    xy_sq = jnp.sum(rays[..., :2] ** 2, axis=-1, keepdims=True)
    on_axis = xy_sq <= eps * jnp.sum(rays**2, axis=-1, keepdims=True)
    angles = jnp.where(
        on_axis,
        jax.lax.stop_gradient(_ray_angles(rays)),
        _ray_angles(jnp.where(on_axis, 1.0, rays)),
    )
    return SensorAnglesReturn(sensor_angles=angles)


def sensor_angles_to_sensor_rays(
    sensor_angles: Array,
    *,
    allow_device_transfer: bool = False,
) -> SensorRayReturn:
    """Convert ``(N, 2)`` ``[elevation, azimuth]`` to unit sensor-frame rays ``(N, 3)``."""
    del allow_device_transfer
    angles = jnp.asarray(sensor_angles)
    elev = angles[..., 0]
    az = angles[..., 1]
    cos_e = jnp.cos(elev)
    rays = jnp.stack([cos_e * jnp.cos(az), cos_e * jnp.sin(az), jnp.sin(elev)], axis=-1)
    return SensorRayReturn(sensor_rays=rays)


def elements_to_sensor_angles(
    elements: Array,
    projection: RowOffsetStructuredSpinningLidarProjection,
    *,
    return_valid_flag: bool = False,
    allow_device_transfer: bool = False,
) -> SensorAnglesReturn:
    """Look up per-element ``[elevation, azimuth]`` angles from projection tables."""
    del allow_device_transfer
    _check_lidar_projection(projection)
    elems = jnp.asarray(elements, dtype=jnp.int32)
    row_elev = jnp.asarray(projection.row_elevations_rad, dtype=jnp.float32)
    col_az = jnp.asarray(projection.column_azimuths_rad, dtype=jnp.float32)
    n_rows = row_elev.shape[0]
    n_cols = col_az.shape[0]

    rows = elems[..., 0]
    cols = elems[..., 1]
    valid = (rows >= 0) & (rows < n_rows) & (cols >= 0) & (cols < n_cols)
    safe_r = jnp.clip(rows, 0, n_rows - 1)
    safe_c = jnp.clip(cols, 0, n_cols - 1)

    elev = row_elev[safe_r]
    az = col_az[safe_c]
    if projection.has_row_offsets:
        offsets = jnp.asarray(projection.row_azimuth_offsets_rad, dtype=jnp.float32)
        az = _normalize_angle(az + offsets[safe_r])

    angles = jnp.where(valid[..., None], jnp.stack([elev, az], axis=-1), 0.0)
    return SensorAnglesReturn(
        sensor_angles=angles,
        valid_flag=valid if return_valid_flag else None,
    )


def generate_spinning_lidar_rays(
    projection: RowOffsetStructuredSpinningLidarProjection,
    elements: Array | None,
    dynamic_pose: DynamicPose,
    *,
    start_timestamp_us: int | None = None,
    end_timestamp_us: int | None = None,
    return_T_sensor_world: bool = False,
    return_timestamps: bool = False,
    allow_device_transfer: bool = False,
) -> WorldRaysReturn:
    """Generate ``(N, 6)`` world-frame rays for a spinning LiDAR with rolling shutter.

    Elements outside the rows and columns of the projection get a zero ray, the identity as
    ``T_sensor_world``, and the start timestamp.
    """
    del allow_device_transfer
    _check_lidar_projection(projection)
    start_us, end_us = _timestamp_bounds(start_timestamp_us, end_timestamp_us)

    n_rows = projection.row_elevations_rad.shape[0]
    n_cols = projection.column_azimuths_rad.shape[0]
    if elements is None:
        r_idx = jnp.arange(n_rows, dtype=jnp.int32)
        c_idx = jnp.arange(n_cols, dtype=jnp.int32)
        rr, cc = jnp.meshgrid(r_idx, c_idx, indexing="ij")
        elems = jnp.stack([rr.reshape(-1), cc.reshape(-1)], axis=-1)
    else:
        elems = jnp.asarray(elements, dtype=jnp.int32)

    angles = elements_to_sensor_angles(elems, projection, return_valid_flag=True)
    sensor_rays = sensor_angles_to_sensor_rays(angles.sensor_angles).sensor_rays
    valid = jnp.asarray(angles.valid_flag)

    if n_cols <= 1:
        alpha = jnp.zeros((elems.shape[0],), dtype=jnp.float32)
    else:
        alpha = jnp.where(valid, elems[:, 1], 0).astype(jnp.float32) / float(n_cols - 1)
    alpha = jax.lax.stop_gradient(alpha)

    pose_t, pose_r_wxyz = _interpolate_dynamic_pose(dynamic_pose, alpha)
    pose_r_xyzw = wxyz_to_xyzw(pose_r_wxyz)
    directions = _geom_quat.quat_rotate_vector(pose_r_xyzw, sensor_rays)
    world_rays = jnp.concatenate([pose_t, directions], axis=-1)
    world_rays = jnp.where(valid[:, None], world_rays, 0.0)

    T_sensor_world = None
    if return_T_sensor_world:
        identity = jnp.eye(4, dtype=jnp.float32)
        T_sensor_world = poses_to_matrix(pose_t, pose_r_wxyz)
        T_sensor_world = jnp.where(valid[:, None, None], T_sensor_world, identity)
    timestamps_us = (
        _timestamps_from_relative(alpha, start_us, end_us) if return_timestamps else None
    )
    return WorldRaysReturn(
        world_rays=world_rays,
        T_sensor_world=T_sensor_world,
        timestamps_us=timestamps_us,
    )


def _lidar_relative_frame_times(
    sensor_angles: Array, projection: RowOffsetStructuredSpinningLidarProjection
) -> Array:
    elev = sensor_angles[..., 0]
    az = sensor_angles[..., 1]
    row_elev = jnp.asarray(projection.row_elevations_rad, dtype=sensor_angles.dtype)
    col_az = jnp.asarray(projection.column_azimuths_rad, dtype=sensor_angles.dtype)
    row_idx = jnp.argmin(jnp.abs(elev[..., None] - row_elev[None, :]), axis=-1)
    adj_az = az
    if projection.has_row_offsets:
        offsets = jnp.asarray(projection.row_azimuth_offsets_rad, dtype=sensor_angles.dtype)
        adj_az = az - offsets[row_idx]
    az_diff = _normalize_angle(adj_az[..., None] - col_az[None, :])
    col_idx = jnp.argmin(jnp.abs(az_diff), axis=-1)
    n_cols = col_az.shape[0]
    if n_cols <= 1:
        return jnp.zeros_like(elev)
    return col_idx.astype(sensor_angles.dtype) / float(n_cols - 1)


def _lidar_valid_angles(
    sensor_angles: Array,
    projection: RowOffsetStructuredSpinningLidarProjection,
    fov_eps_rad: float,
) -> Array:
    elev = sensor_angles[..., 0]
    az = sensor_angles[..., 1]
    rel_elev = projection.fov_vert_start_rad - elev
    if int(projection.spinning_direction) == int(SpinningDirection.COUNTERCLOCKWISE):
        rel_az = az - projection.fov_horiz_start_rad
    else:
        rel_az = projection.fov_horiz_start_rad - az
    rel_az = jnp.mod(rel_az, _TWO_PI)
    az_ok = (rel_az <= projection.fov_horiz_span_rad + 2.0 * fov_eps_rad) | (
        rel_az >= _TWO_PI - 2.0 * fov_eps_rad
    )
    return (
        (rel_elev >= -2.0 * fov_eps_rad)
        & (rel_elev <= projection.fov_vert_span_rad + 2.0 * fov_eps_rad)
        & az_ok
    )


def inverse_project_spinning_lidar(
    projection: RowOffsetStructuredSpinningLidarProjection,
    world_points: Array,
    dynamic_pose: DynamicPose,
    *,
    max_iterations: int = 10,
    stop_mean_relative_time_error: float = 1e-4,
    stop_delta_mean_relative_time_error: float = 1e-6,
    initial_relative_time: float = 0.5,
    start_timestamp_us: int | None = None,
    end_timestamp_us: int | None = None,
    return_T_sensor_world: bool = False,
    return_valid_flag: bool = False,
    return_valid_indices: bool = False,
    return_timestamps: bool = False,
    allow_device_transfer: bool = False,
) -> WorldPointsToSensorAnglesReturn:
    """Inverse-project ``(N, 3)`` world points to spinning-LiDAR ``[elevation, azimuth]``.

    ``valid_flag`` marks the solved angles inside the field of view. Each of the four bounds of
    the field of view, the start of the azimuth range included, has a fixed tolerance of
    ``8`` times the ``float32`` machine epsilon, which equals the tolerance of
    :meth:`~splatax.sensors.models.LidarModel.valid_sensor_angles` at its default
    ``fov_eps_factor`` of ``4``.
    """
    del (
        allow_device_transfer,
        stop_mean_relative_time_error,
        stop_delta_mean_relative_time_error,
    )
    _check_lidar_projection(projection)
    if max_iterations < 1 or max_iterations > 32:
        raise ValueError(f"max_iterations must be in [1, 32], got {max_iterations}")
    start_us, end_us = _timestamp_bounds(start_timestamp_us, end_timestamp_us)

    pts = jnp.asarray(world_points)
    dtype = pts.dtype
    N = pts.shape[0]
    fov_eps = 4.0 * float(jnp.finfo(jnp.float32).eps)

    # Fixed-point solver for rolling-shutter relative time (non-differentiable)
    alpha = jnp.full((N,), float(initial_relative_time), dtype=jnp.float32)
    pts_sg = jax.lax.stop_gradient(pts.astype(jnp.float32))
    pose_sg = jax.lax.stop_gradient(dynamic_pose)
    for _ in range(int(max_iterations)):
        pose_t_i, pose_r_i = _interpolate_dynamic_pose(pose_sg, alpha)
        q_xyzw_i = wxyz_to_xyzw(pose_r_i)
        q_inv_i = jnp.concatenate([-q_xyzw_i[..., :3], q_xyzw_i[..., 3:]], axis=-1)
        sensor_pts_i = _geom_quat.quat_rotate_vector(q_inv_i, pts_sg - pose_t_i)
        rays_i = _normalize_ray(sensor_pts_i)
        angles_i = sensor_rays_to_sensor_angles(rays_i).sensor_angles
        alpha = _lidar_relative_frame_times(angles_i, projection)
    alpha = jax.lax.stop_gradient(alpha)

    # Final differentiable step at frozen alpha (piecewise-constant lookup => exact VJP)
    pose_t, pose_r_wxyz = _interpolate_dynamic_pose(dynamic_pose, alpha)
    q_xyzw = wxyz_to_xyzw(pose_r_wxyz)
    q_inv = jnp.concatenate([-q_xyzw[..., :3], q_xyzw[..., 3:]], axis=-1)
    sensor_pts = _geom_quat.quat_rotate_vector(q_inv.astype(dtype), pts - pose_t.astype(dtype))
    sensor_rays = _normalize_ray(sensor_pts)
    sensor_angles = sensor_rays_to_sensor_angles(sensor_rays).sensor_angles
    valid_flag = _lidar_valid_angles(sensor_angles, projection, fov_eps)

    T_sensor_world = poses_to_matrix(pose_t, pose_r_wxyz) if return_T_sensor_world else None
    timestamps_us = (
        _timestamps_from_relative(alpha, start_us, end_us) if return_timestamps else None
    )
    return WorldPointsToSensorAnglesReturn(
        sensor_angles=sensor_angles,
        T_sensor_world=T_sensor_world,
        valid_flag=valid_flag if return_valid_flag else None,
        valid_indices=valid_flags_to_indices(valid_flag) if return_valid_indices else None,
        timestamps_us=timestamps_us,
    )


__all__ = [
    "elements_to_sensor_angles",
    "generate_spinning_lidar_rays",
    "inverse_project_spinning_lidar",
    "sensor_angles_to_sensor_rays",
    "sensor_rays_to_sensor_angles",
]
