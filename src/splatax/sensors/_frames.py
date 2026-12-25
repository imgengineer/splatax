# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Measurements of sensors with their poses and times.

The frames are containers for the host. Pass their fields to compiled functions, not the frames:
absolute times in microseconds do not fit into 32 bits.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import jax
import jax.numpy as jnp
from jax import Array

from .._src.lidar import SpinningLidar
from ..geometry import DynamicPose, Pose
from ._cameras import Camera


def interpolate_timestamps(times: Array, start_us: int, end_us: int) -> Array:
    """Integer times in microseconds at relative ``times`` between those of a frame.

    The result is ``int64`` if x64 is enabled in JAX. Otherwise it is ``int32``, and time stamps
    that do not fit raise ``ValueError``.
    """
    x64 = jax.config.jax_enable_x64
    if not x64 and any(
        not -(1 << 31) <= t < 1 << 31 for t in (start_us, end_us, end_us - start_us)
    ):
        raise ValueError("Timestamps exceed int32. Enable JAX x64 or use relative microseconds.")
    dtype = jnp.int64 if x64 else jnp.int32
    # Absolute microseconds have more digits than float32.
    return jnp.asarray(start_us, dtype) + (times * (end_us - start_us)).astype(dtype)


@dataclass(frozen=True, kw_only=True, eq=False)
class ImageFrame:
    """An image and the camera that took it.

    Attributes:
        camera: The camera.
        pose: Transform from the camera to the world, or its motion from ``start_us`` to
            ``end_us``.
        start_us: Time in microseconds at which the exposure starts.
        end_us: Time in microseconds at which it ends.
        image: ``(height, width, channels)``.
    """

    camera: Camera
    pose: Pose | DynamicPose
    start_us: int
    end_us: int
    image: Array

    def __post_init__(self) -> None:
        width, height = self.camera.resolution
        if self.image.ndim != 3 or self.image.shape[:2] != (height, width):
            raise ValueError(f"image needs shape ({height}, {width}, C), got {self.image.shape}")


@dataclass(frozen=True, kw_only=True, eq=False)
class LidarFrame:
    """Measurements of a LiDAR, of all its elements or some of them.

    Attributes:
        lidar: The LiDAR.
        pose: Transform from the LiDAR to the world, or its motion from ``start_us`` to ``end_us``.
        start_us: Time in microseconds of the first column.
        end_us: Time in microseconds of the last column.
        distances: Distances in meters of the returns of each ray, ``(n_rows, n_columns, R)``, or
            ``(N, R)`` with ``elements``.
        intensities: Intensities of the returns, with the shape of ``distances``.
        elements: ``(row, column)`` of each ray, ``(N, 2)``.
        times_us: Time in microseconds of each ray, ``(n_rows, n_columns)`` or ``(N,)``.
        properties: Other arrays by name.
    """

    lidar: SpinningLidar
    pose: Pose | DynamicPose
    start_us: int
    end_us: int
    distances: Array
    intensities: Array
    elements: Array | None = None
    times_us: Array | None = None
    properties: dict[str, Array] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.elements is None:
            rays: tuple[int, ...] = (self.lidar.n_rows, self.lidar.n_columns)
        else:
            rays = self.elements.shape[:1]
            if self.elements.shape != (*rays, 2):
                raise ValueError(f"elements needs shape (N, 2), got {self.elements.shape}")
        if self.distances.shape[:-1] != rays:
            raise ValueError(f"distances needs shape {(*rays, 'R')}, got {self.distances.shape}")
        if self.intensities.shape != self.distances.shape:
            raise ValueError(
                f"intensities needs the shape of distances {self.distances.shape}, "
                f"got {self.intensities.shape}"
            )
        if self.times_us is not None and self.times_us.shape != rays:
            raise ValueError(f"times_us needs shape {rays}, got {self.times_us.shape}")


__all__ = ["ImageFrame", "LidarFrame", "interpolate_timestamps"]
