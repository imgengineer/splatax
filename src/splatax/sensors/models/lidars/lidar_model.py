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
        """Spinning-LiDAR projection passed at construction."""
        return self._projection

    def sensor_rays_to_sensor_angles(
        self,
        sensor_rays: Array,
        *,
        normalized: bool = True,
        return_valid_flag: bool = False,
    ) -> SensorAnglesReturn:
        """Convert sensor-frame rays ``(N, 3)`` to ``[elevation, azimuth]`` angles ``(N, 2)``.

        Angles are in radians. The rays are normalized first if ``normalized=False``. With
        ``return_valid_flag=True``, ``valid_flag`` marks the angles inside the field of view,
        as computed by :meth:`valid_sensor_angles`. Returns a :class:`SensorAnglesReturn`.
        """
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
        """Convert ``[elevation, azimuth]`` angles ``(N, 2)`` to unit sensor-frame rays ``(N, 3)``.

        Angles are in radians. With ``return_valid_flag=True``, ``valid_flag`` marks the input
        angles inside the field of view, as computed by :meth:`valid_sensor_angles`. Returns a
        :class:`SensorRayReturn`.
        """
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
        """Look up ``[elevation, azimuth]`` angles for ``[row, column]`` elements ``(N, 2)``.

        The elevation comes from the per-row table and the azimuth from the per-column table
        of :attr:`projection`, plus the per-row azimuth offset, wrapped to ``[-pi, pi)``, when
        the projection has row offsets. Elements with out-of-range indices get zero angles;
        with ``return_valid_flag=True``, ``valid_flag`` marks the in-range elements. Returns a
        :class:`SensorAnglesReturn`.
        """
        return F.elements_to_sensor_angles(
            elements,
            self.projection,
            return_valid_flag=return_valid_flag,
            allow_device_transfer=True,
        )

    def elements_to_sensor_rays(self, elements: Array) -> Array:
        """Convert ``[row, column]`` elements ``(N, 2)`` to unit sensor-frame rays ``(N, 3)``."""
        angles = self.elements_to_sensor_angles(elements).sensor_angles
        return self.sensor_angles_to_sensor_rays(angles).sensor_rays

    def elements_to_sensor_points(self, elements: Array, element_distances: Array) -> Array:
        """Convert ``[row, column]`` elements ``(N, 2)`` to sensor-frame points ``(N, 3)``.

        Each point is the unit sensor-frame ray of the element (see
        :meth:`elements_to_sensor_rays`) scaled by its distance in ``element_distances``
        ``(N,)``.
        """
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
        """Generate world rays ``(N, 6)`` for ``[row, column]`` elements with rolling shutter.

        Each element uses ``dynamic_pose`` interpolated at its relative frame time
        ``column / (n_columns - 1)``, or ``0`` for a single-column LiDAR. Each ray is packed as
        ``[origin_xyz, direction_xyz]``. Timestamps are interpolated between
        ``start_timestamp_us`` and ``end_timestamp_us`` at the same times; the two must be
        given together, and the timestamps are ``0`` if both are ``None``. An element with
        out-of-range indices gets a zero ray, the identity as ``T_sensor_world``, and
        ``start_timestamp_us``. Returns a :class:`WorldRaysReturn`.

        Args:
            elements: ``(N, 2)`` integer ``[row, column]`` indices, or ``None`` for all
                ``n_rows * n_columns`` elements in row-major order.
            dynamic_pose: Sensor-to-world pose at the start and end of the frame.
        """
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
        """Project world points ``(N, 3)`` to ``[elevation, azimuth]`` angles with rolling shutter.

        The relative frame time of each point is solved by fixed-point iteration: starting from
        ``initial_relative_time``, the point is transformed into the sensor frame with
        ``dynamic_pose`` interpolated at the current time, and the time is updated from its
        angles as in :meth:`sensor_angles_relative_frame_times`. The iteration is excluded
        from differentiation; the final projection at the solved times is differentiable.

        Points whose angles lie outside the field of view are invalid. The test is that of
        :meth:`valid_sensor_angles` with the default ``fov_eps_factor`` of ``4``, whatever
        factor the model was built with. Unless
        ``return_all_projections=True``, ``sensor_angles``, ``T_sensor_world`` and
        ``timestamps_us`` contain only the valid points, while ``valid_flag`` ``(N,)`` and
        ``valid_indices`` always refer to all input points. Optional fields that are not
        requested with the corresponding ``return_*`` flag are ``None``. Timestamps are
        interpolated between ``start_timestamp_us`` and ``end_timestamp_us`` at the solved
        times; the two must be given together, and the timestamps are ``0`` if both are
        ``None``. Returns a :class:`WorldPointsToSensorAnglesReturn`.

        Args:
            max_iterations: Number of fixed-point iterations, from ``1`` to ``32``; there is
                no early stopping.
            stop_mean_relative_time_error: Ignored.
            stop_delta_mean_relative_time_error: Ignored.
            initial_relative_time: Relative frame time at which the iteration starts.
            return_all_projections: Return all ``N`` points instead of only the valid ones.
        """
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
        """Compute the relative frame time of ``[elevation, azimuth]`` angles ``(N, 2)``.

        The relative frame time is the normalized capture time of a point, from ``0`` at the
        start pose to ``1`` at the end pose. Each angle pair is matched to the row with the
        nearest elevation and then, after removing that row's azimuth offset if the projection
        has row offsets, to the column with the nearest azimuth. The result ``(N,)`` is
        ``column / (n_columns - 1)``, or ``0`` for a single-column LiDAR.
        """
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
        # An azimuth just before the start wraps to just below 2 * pi; accepting it within the
        # tolerance keeps round-off from rejecting the first column.
        return (
            (rel[:, 0] >= -2.0 * self._fov_eps_rad)
            & (rel[:, 0] <= proj.fov_vert_span_rad + 2.0 * self._fov_eps_rad)
            & (
                (rel[:, 1] <= proj.fov_horiz_span_rad + 2.0 * self._fov_eps_rad)
                | (rel[:, 1] >= _TWO_PI - 2.0 * self._fov_eps_rad)
            )
        )

    def valid_sensor_angles(self, sensor_angles: Array) -> Array:
        """Test which ``[elevation, azimuth]`` angles ``(N, 2)`` lie inside the field of view.

        The elevation must lie within ``fov_vert_span_rad`` below ``fov_vert_start_rad``, and
        the azimuth within ``fov_horiz_span_rad`` of ``fov_horiz_start_rad`` in the spinning
        direction. Each of the four bounds, the start of the azimuth range included, has a
        tolerance of ``2 * fov_eps_factor`` times the ``float32`` machine epsilon, so that
        round-off does not reject the first or last row or column. Returns an ``(N,)`` boolean
        mask.
        """
        return self._valid_sensor_angles(sensor_angles)

    def forward(self, *args, **kwargs):
        """Raise :exc:`NotImplementedError`.

        ``LidarModel`` has no forward computation; call the projection methods, such as
        :meth:`elements_to_world_rays_shutter_pose`, directly.
        """
        raise NotImplementedError(
            "LidarModel.forward() is not implemented. Use projection methods like "
            "elements_to_world_rays_shutter_pose directly."
        )

    @property
    def n_rows(self) -> int:
        """Number of LiDAR rows (length of ``row_elevations_rad``)."""
        return int(self.projection.row_elevations_rad.shape[0])

    @property
    def n_columns(self) -> int:
        """Number of LiDAR columns (length of ``column_azimuths_rad``)."""
        return int(self.projection.column_azimuths_rad.shape[0])

    @property
    def n_elements(self) -> int:
        """Total number of elements, ``n_rows * n_columns``."""
        return self.n_rows * self.n_columns

    @property
    def fov_vert(self) -> tuple[float, float]:
        """Vertical field of view ``(start, span)`` in radians; ``start`` is the top edge."""
        return (
            self.projection.fov_vert_start_rad,
            self.projection.fov_vert_span_rad,
        )

    @property
    def fov_horiz(self) -> tuple[float, float]:
        """Horizontal field of view ``(start, span)`` in radians.

        The span is measured from ``start`` in the spinning direction.
        """
        return (
            self.projection.fov_horiz_start_rad,
            self.projection.fov_horiz_span_rad,
        )

    @property
    def spinning_direction(self) -> SpinningDirection:
        """Azimuth sweep direction of the LiDAR."""
        return SpinningDirection(int(self.projection.spinning_direction))


__all__ = ["LidarModel"]
