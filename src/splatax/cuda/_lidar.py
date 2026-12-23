# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility shim mirroring `gsplat.cuda._lidar`.

The angle functions defined here take the arguments of gsplat, where the reference angle or the
LiDAR model comes first; in `splatax._lidar` it comes second. `angles_to_dense_ray_mask_cdf`,
`angles_to_tile_indices`, `compute_histogram_equalization` and `compute_tiles_to_elements_map` are
those of `splatax._lidar`, whose arguments differ from gsplat.
"""

import math
from typing import NamedTuple

import jax.numpy as jnp
from jax import Array

from splatax._lidar import (  # noqa: F401
    FOV,
    LidarModelParameters,
    LidarTiling,
    RowOffsetStructuredSpinningLidarModelParameters,
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
    SpinningLidarModelParameters,
    StructuredLidarModelParameters,
    StructuredSpinningLidarModelParameters,
    angles_to_dense_ray_mask_cdf,
    angles_to_tile_indices,
    compute_angles_to_columns_map,
    compute_histogram_equalization,
    compute_tiles_to_elements_map,
    compute_tiling,
)


def relative_clock_rotation(
    angle_ref: Array | float, angle: Array | float, direction: SpinningDirection
) -> Array | float:
    """Rotation from `angle_ref` to `angle` along `direction`, not wrapped."""
    if direction == SpinningDirection.CLOCKWISE:
        return angle_ref - angle
    return angle - angle_ref


def normalize_angle(angle: Array | float, *, start: float, scale: float = 1) -> Array:
    """Wrap `angle`, in radians times `scale`, into one revolution from `start`."""
    return jnp.mod(angle - start, 2 * math.pi * scale) + start


def relative_angle(
    angle_ref: Array | float, angle: Array | float, direction: SpinningDirection, scale: float = 1
) -> Array:
    """Rotation from `angle_ref` to `angle` along `direction` in [0, 2 * pi * scale)."""
    return normalize_angle(
        relative_clock_rotation(angle_ref, angle, direction), start=0, scale=scale
    )


def angle_range_wrap_around(
    start_angle: Array | float, end_angle: Array | float, scale: float = 1
) -> Array:
    """Whether the angles are at least one revolution apart."""
    return jnp.abs(end_angle - start_angle) >= 2 * math.pi * scale


def normalize_azimuth(angle: Array | float, scale: float = 1) -> Array:
    """Wrap an azimuth into [0, 2 * pi * scale)."""
    return normalize_angle(angle, start=0, scale=scale)


def normalize_elevation(angle: Array | float, scale: float = 1) -> Array:
    """Wrap an elevation into [-pi * scale, pi * scale) and clip it to a quarter turn."""
    wrapped = normalize_angle(angle, start=-scale * math.pi, scale=scale)
    return jnp.clip(wrapped, -scale * math.pi / 2, scale * math.pi / 2)


def relative_sensor_angles(
    lidar: SpinningLidarModelParameters, coord: Array, scale: float = 1
) -> Array:
    """Angles (azimuth, elevation) [..., 2] relative to the start of the field of view."""
    azimuth = relative_angle(
        lidar.fov_horiz_rad.start * scale, coord[..., 0], lidar.spinning_direction, scale
    )
    elevation = lidar.fov_vert_rad.start * scale - coord[..., 1]
    return jnp.stack([azimuth, elevation], axis=-1)


def valid_sensor_angles(
    lidar: SpinningLidarModelParameters, coord: Array, scale: float = 1
) -> Array:
    """Whether the angles (azimuth, elevation) [..., 2] are inside the field of view."""
    eps = lidar.fov_eps_rad
    sign = 1 if lidar.spinning_direction == SpinningDirection.CLOCKWISE else -1
    horiz_start = lidar.fov_horiz_rad.start + sign * eps
    azimuth = relative_angle(horiz_start * scale, coord[..., 0], lidar.spinning_direction, scale)
    elevation = (lidar.fov_vert_rad.start + eps) * scale - coord[..., 1]
    return (elevation <= (lidar.fov_vert_rad.span + 2 * eps) * scale) & (
        azimuth <= (lidar.fov_horiz_rad.span + 2 * eps) * scale
    )


class SensorRayReturn(NamedTuple):
    """Unit rays [..., 3] and whether they are inside the field of view [...]."""

    sensor_rays: Array
    valid_flag: Array


def sensor_angles_to_rays(
    lidar: SpinningLidarModelParameters, sensor_angles: Array
) -> SensorRayReturn:
    """Unit rays of the angles (azimuth, elevation) [..., 2]."""
    azimuth, elevation = sensor_angles[..., 0], sensor_angles[..., 1]
    cos_elevation = jnp.cos(elevation)
    x, y = jnp.cos(azimuth) * cos_elevation, jnp.sin(azimuth) * cos_elevation
    rays = jnp.stack([x, y, jnp.sin(elevation)], axis=-1)
    return SensorRayReturn(rays, valid_sensor_angles(lidar, sensor_angles))
