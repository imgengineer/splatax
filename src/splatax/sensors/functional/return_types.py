# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Structured return types for Layer 1 functional sensor operations."""

from __future__ import annotations

from dataclasses import dataclass

from jax import Array


@dataclass
class ImagePointsReturn:
    """Return type for ``camera_rays_to_image_points``.

    Attributes:
        image_points: ``(N, 2)`` float projected image coordinates in pixels.
        valid_flag: ``(N,)`` bool — True for rays projecting inside image bounds.
        jacobians: ``(N, 2, 3)`` float Jacobians w.r.t. camera rays, or None.
    """

    image_points: Array
    valid_flag: Array
    jacobians: Array | None = None


@dataclass
class PixelsReturn:
    """Return type for pixel-rounding projection functions.

    Attributes:
        pixels: ``(N, 2)`` int32 discrete pixel indices.
        valid_flag: ``(N,)`` bool validity mask.
    """

    pixels: Array
    valid_flag: Array


@dataclass
class WorldPointsToImagePointsReturn:
    """Return type for ``project_world_points_*`` functions."""

    image_points: Array
    T_sensor_world: Array | None = None
    valid_flag: Array | None = None
    valid_indices: Array | None = None
    timestamps_us: Array | None = None


@dataclass
class WorldPointsToPixelsReturn:
    """Return type for ``world_points_to_pixels_*`` functions."""

    pixels: Array
    T_sensor_world: Array | None = None
    valid_flag: Array | None = None
    valid_indices: Array | None = None
    timestamps_us: Array | None = None


@dataclass
class WorldRaysReturn:
    """Return type for back-projection functions (``image_points_to_world_rays_*``).

    Attributes:
        world_rays: ``(N, 6)`` float packed as ``[origin_xyz, direction_xyz]``.
        T_sensor_world: ``(N, 4, 4)`` float per-ray transformation matrices, or None.
        timestamps_us: ``(N,)`` int per-ray timestamps in microseconds, or None.
    """

    world_rays: Array
    T_sensor_world: Array | None = None
    timestamps_us: Array | None = None


@dataclass
class SensorAnglesReturn:
    """Return type for ray-to-angle conversion functions."""

    sensor_angles: Array
    valid_flag: Array | None = None


@dataclass
class SensorRayReturn:
    """Return type for angle-to-ray conversion functions."""

    sensor_rays: Array
    valid_flag: Array | None = None


@dataclass
class WorldPointsToSensorAnglesReturn:
    """Return type for world-points-to-sensor-angles projection (LiDAR)."""

    sensor_angles: Array
    T_sensor_world: Array | None = None
    valid_flag: Array | None = None
    valid_indices: Array | None = None
    timestamps_us: Array | None = None


__all__ = [
    "ImagePointsReturn",
    "PixelsReturn",
    "SensorAnglesReturn",
    "SensorRayReturn",
    "WorldPointsToImagePointsReturn",
    "WorldPointsToPixelsReturn",
    "WorldPointsToSensorAnglesReturn",
    "WorldRaysReturn",
]
