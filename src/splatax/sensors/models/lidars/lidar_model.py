# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Stateful spinning-LiDAR model wrapping projection parameters."""

from __future__ import annotations

import math

import jax.numpy as jnp
from flax import nnx
from jax import Array

from ... import functional as F
from ...functional.return_types import (
    SensorAnglesReturn,
    SensorRayReturn,
    WorldPointsToSensorAnglesReturn,
    WorldRaysReturn,
)
from ..common.pose import DynamicPose
from ..common.utils import filter_by_validity, valid_flags_to_indices
from .types import RowOffsetStructuredSpinningLidarProjection, SpinningDirection

_TWO_PI = 2.0 * math.pi


class LidarModel(nnx.Module):
    """Stateful row-offset structured spinning-LiDAR model."""

    _projection: RowOffsetStructuredSpinningLidarProjection = nnx.data()

    def __init__(
        self,
        projection: RowOffsetStructuredSpinningLidarProjection,
        fov_eps_factor: float = 4.0,
    ):
        if projection is None:
            raise TypeError(
                "projection=None is not supported; pass a concrete "
                "RowOffsetStructuredSpinningLidarProjection(...) explicitly"
            )
        self._projection = projection
        self._fov_eps_rad = float(fov_eps_factor) * float(jnp.finfo(jnp.float32).eps)

    @property
    def projection(self) -> RowOffsetStructuredSpinningLidarProjection:
        return self._projection

    def sensor_rays_to_sensor_angles(
        self,
        sensor_rays: Array,
        *,
        normalized: bool = True,
        return_valid_flag: bool = False,
    ) -> SensorAnglesReturn:
        rays = jnp.asarray(sensor_rays)
        if not normalized:
            norm = jnp.maximum(jnp.linalg.norm(rays, axis=-1, keepdims=True), 1e-12)
            rays = rays / norm
        result = F.sensor_rays_to_sensor_angles(rays, allow_device_transfer=True)
        valid_flag = self._valid_sensor_angles(result.sensor_angles) if return_valid_flag else None
        return SensorAnglesReturn(sensor_angles=result.sensor_angles, valid_flag=valid_flag)

    def sensor_angles_to_sensor_rays(
        self,
        sensor_angles: Array,
        *,
        return_valid_flag: bool = False,
    ) -> SensorRayReturn:
        angles = jnp.asarray(sensor_angles)
        result = F.sensor_angles_to_sensor_rays(angles, allow_device_transfer=True)
        valid_flag = self._valid_sensor_angles(angles) if return_valid_flag else None
        return SensorRayReturn(sensor_rays=result.sensor_rays, valid_flag=valid_flag)

    def elements_to_sensor_angles(
        self,
        elements: Array,
        *,
        return_valid_flag: bool = False,
    ) -> SensorAnglesReturn:
        return F.elements_to_sensor_angles(
            elements,
            self.projection,
            return_valid_flag=return_valid_flag,
            allow_device_transfer=True,
        )

    def elements_to_sensor_rays(self, elements: Array) -> Array:
        angles = self.elements_to_sensor_angles(elements).sensor_angles
        return self.sensor_angles_to_sensor_rays(angles).sensor_rays

    def elements_to_sensor_points(self, elements: Array, element_distances: Array) -> Array:
        sensor_rays = self.elements_to_sensor_rays(elements)
        return sensor_rays * jnp.asarray(element_distances)[..., None]

    def elements_to_world_rays_shutter_pose(
        self,
        elements: Array | None,
        dynamic_pose: DynamicPose,
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        return_T_sensor_world: bool = False,
        return_timestamps: bool = False,
    ) -> WorldRaysReturn:
        return F.generate_spinning_lidar_rays(
            self.projection,
            elements,
            dynamic_pose,
            start_timestamp_us=start_timestamp_us,
            end_timestamp_us=end_timestamp_us,
            return_T_sensor_world=return_T_sensor_world,
            return_timestamps=return_timestamps,
            allow_device_transfer=True,
        )

    def world_points_to_sensor_angles_shutter_pose(
        self,
        world_points: Array,
        dynamic_pose: DynamicPose,
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        max_iterations: int = 10,
        stop_mean_relative_time_error: float = 1e-4,
        stop_delta_mean_relative_time_error: float = 1e-6,
        initial_relative_time: float = 0.5,
        return_T_sensor_world: bool = False,
        return_valid_flag: bool = False,
        return_valid_indices: bool = False,
        return_timestamps: bool = False,
        return_all_projections: bool = False,
    ) -> WorldPointsToSensorAnglesReturn:
        result = F.inverse_project_spinning_lidar(
            self.projection,
            world_points,
            dynamic_pose,
            max_iterations=max_iterations,
            stop_mean_relative_time_error=stop_mean_relative_time_error,
            stop_delta_mean_relative_time_error=stop_delta_mean_relative_time_error,
            initial_relative_time=initial_relative_time,
            start_timestamp_us=start_timestamp_us,
            end_timestamp_us=end_timestamp_us,
            return_T_sensor_world=return_T_sensor_world,
            return_valid_flag=True,
            return_valid_indices=return_valid_indices,
            return_timestamps=return_timestamps,
            allow_device_transfer=True,
        )
        valid = result.valid_flag
        return WorldPointsToSensorAnglesReturn(
            sensor_angles=filter_by_validity(result.sensor_angles, valid, return_all_projections),
            T_sensor_world=filter_by_validity(result.T_sensor_world, valid, return_all_projections)
            if return_T_sensor_world
            else None,
            valid_flag=valid if return_valid_flag else None,
            valid_indices=valid_flags_to_indices(valid) if return_valid_indices else None,
            timestamps_us=filter_by_validity(result.timestamps_us, valid, return_all_projections)
            if return_timestamps
            else None,
        )

    def sensor_angles_relative_frame_times(self, sensor_angles: Array) -> Array:
        proj = self.projection
        angles = jnp.asarray(sensor_angles)
        elevations = angles[:, 0]
        azimuths = angles[:, 1]
        row_idx = jnp.argmin(
            jnp.abs(elevations[:, None] - proj.row_elevations_rad[None, :]), axis=-1
        )
        adjusted_azimuths = azimuths
        if proj.has_row_offsets:
            adjusted_azimuths = azimuths - proj.row_azimuth_offsets_rad[row_idx]
        az_diff = adjusted_azimuths[:, None] - proj.column_azimuths_rad[None, :]
        col_idx = jnp.argmin(jnp.abs(self._normalize_angle(az_diff)), axis=-1)
        n_columns = self.n_columns
        if n_columns <= 1:
            return jnp.zeros_like(elevations)
        return col_idx.astype(angles.dtype) / float(n_columns - 1)

    @staticmethod
    def _normalize_angle(angle: Array) -> Array:
        wrapped = jnp.fmod(angle + math.pi, _TWO_PI)
        wrapped = jnp.where(wrapped < 0.0, wrapped + _TWO_PI, wrapped)
        return wrapped - math.pi

    def _relative_sensor_angles(self, sensor_angles: Array) -> Array:
        proj = self.projection
        angles = jnp.asarray(sensor_angles)
        elevations = angles[:, 0]
        azimuths = angles[:, 1]
        rel_elevation = proj.fov_vert_start_rad - elevations
        if int(proj.spinning_direction) == int(SpinningDirection.COUNTERCLOCKWISE):
            rel_azimuth = azimuths - proj.fov_horiz_start_rad
        else:
            rel_azimuth = proj.fov_horiz_start_rad - azimuths
        rel_azimuth = jnp.mod(rel_azimuth, _TWO_PI)
        return jnp.stack([rel_elevation, rel_azimuth], axis=-1)

    def _valid_sensor_angles(self, sensor_angles: Array) -> Array:
        proj = self.projection
        rel = self._relative_sensor_angles(sensor_angles)
        return (
            (rel[:, 0] >= -2.0 * self._fov_eps_rad)
            & (rel[:, 0] <= proj.fov_vert_span_rad + 2.0 * self._fov_eps_rad)
            & (rel[:, 1] <= proj.fov_horiz_span_rad + 2.0 * self._fov_eps_rad)
        )

    def valid_sensor_angles(self, sensor_angles: Array) -> Array:
        return self._valid_sensor_angles(sensor_angles)

    def forward(self, *args, **kwargs):
        raise NotImplementedError(
            "LidarModel.forward() is not implemented. Use projection methods like "
            "elements_to_world_rays_shutter_pose directly."
        )

    @property
    def n_rows(self) -> int:
        return int(self.projection.row_elevations_rad.shape[0])

    @property
    def n_columns(self) -> int:
        return int(self.projection.column_azimuths_rad.shape[0])

    @property
    def n_elements(self) -> int:
        return self.n_rows * self.n_columns

    @property
    def fov_vert(self) -> tuple[float, float]:
        return (
            self.projection.fov_vert_start_rad,
            self.projection.fov_vert_span_rad,
        )

    @property
    def fov_horiz(self) -> tuple[float, float]:
        return (
            self.projection.fov_horiz_start_rad,
            self.projection.fov_horiz_span_rad,
        )

    @property
    def spinning_direction(self) -> SpinningDirection:
        return SpinningDirection(int(self.projection.spinning_direction))


__all__ = ["LidarModel"]
