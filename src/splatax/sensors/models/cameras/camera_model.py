# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Stateful camera model wrapping projection, distortion, resolution, and shutter type."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

from ... import functional as F
from ...functional import cameras as _cam_fn
from ...functional.return_types import (
    ImagePointsReturn,
    PixelsReturn,
    WorldPointsToImagePointsReturn,
    WorldPointsToPixelsReturn,
    WorldRaysReturn,
)
from ..common.pose import DynamicPose, Pose
from ..common.utils import (
    compute_scaled_resolution,
    filter_by_validity,
    valid_flags_to_indices,
)
from .types import (
    CameraProjection,
    ExternalDistortion,
    ShutterType,
)


class CameraModel(nnx.Module):
    """Stateful camera model combining projection, distortion, resolution, and shutter type."""

    _projection: CameraProjection = nnx.data()
    external_distortion: ExternalDistortion = nnx.data()

    def __init__(
        self,
        projection: CameraProjection,
        external_distortion: ExternalDistortion,
        resolution: tuple[int, int],
        shutter_type: ShutterType,
    ):
        if projection is None:
            raise TypeError(
                "projection=None is not supported; pass a concrete projection "
                "(e.g. OpenCVPinholeProjection(...)) explicitly"
            )
        if external_distortion is None:
            raise TypeError(
                "external_distortion=None is not supported; pass NoExternalDistortion() explicitly"
            )
        self._projection = projection
        self.external_distortion = external_distortion
        self.resolution = (int(resolution[0]), int(resolution[1]))
        self.shutter_type = ShutterType(int(shutter_type))

    @property
    def projection(self) -> CameraProjection:
        """Camera projection passed at construction."""
        return self._projection

    def _build_image_points_return(
        self,
        result: WorldPointsToImagePointsReturn,
        return_T_sensor_world: bool,
        return_valid_flag: bool,
        return_valid_indices: bool,
        return_timestamps: bool,
        return_all_projections: bool,
    ) -> WorldPointsToImagePointsReturn:
        valid = result.valid_flag
        image_points = filter_by_validity(result.image_points, valid, return_all_projections)
        t_sensor_world = filter_by_validity(result.T_sensor_world, valid, return_all_projections)
        timestamps = filter_by_validity(result.timestamps_us, valid, return_all_projections)
        return WorldPointsToImagePointsReturn(
            image_points=image_points,
            T_sensor_world=t_sensor_world if return_T_sensor_world else None,
            valid_flag=valid if return_valid_flag else None,
            valid_indices=valid_flags_to_indices(valid) if return_valid_indices else None,
            timestamps_us=timestamps if return_timestamps else None,
        )

    def world_points_to_image_points_static_pose(
        self,
        world_points: Array,
        pose: Pose,
        *,
        timestamp_us: int | None = None,
        return_T_sensor_world: bool = False,
        return_valid_flag: bool = False,
        return_valid_indices: bool = False,
        return_timestamps: bool = False,
        return_all_projections: bool = False,
    ) -> WorldPointsToImagePointsReturn:
        """Project world points ``(N, 3)`` to image points using a static pose.

        Points behind the camera or projecting outside the image are invalid. Unless
        ``return_all_projections=True``, ``image_points``, ``T_sensor_world`` and
        ``timestamps_us`` contain only the valid points, while ``valid_flag`` ``(N,)`` and
        ``valid_indices`` always refer to all input points. Optional fields that are not
        requested with the corresponding ``return_*`` flag are ``None``. Returns a
        :class:`WorldPointsToImagePointsReturn`.

        Args:
            pose: Sensor-to-world pose of the camera.
            timestamp_us: Timestamp in microseconds assigned to every point; ``0`` if ``None``.
            return_all_projections: Return all ``N`` points instead of only the valid ones.
        """
        dynamic_pose = DynamicPose.from_static_pose(pose)
        result = F.project_world_points_mean_pose(
            world_points,
            self.projection,
            self.external_distortion,
            self.resolution,
            dynamic_pose,
            start_timestamp_us=timestamp_us,
            end_timestamp_us=timestamp_us,
            return_T_sensor_world=return_T_sensor_world,
            return_valid_flag=True,
            return_timestamps=return_timestamps,
            allow_device_transfer=True,
        )
        return self._build_image_points_return(
            result,
            return_T_sensor_world,
            return_valid_flag,
            return_valid_indices,
            return_timestamps,
            return_all_projections,
        )

    def world_points_to_image_points_mean_pose(
        self,
        world_points: Array,
        dynamic_pose: DynamicPose,
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        return_T_sensor_world: bool = False,
        return_valid_flag: bool = False,
        return_valid_indices: bool = False,
        return_timestamps: bool = False,
        return_all_projections: bool = False,
    ) -> WorldPointsToImagePointsReturn:
        """Project world points ``(N, 3)`` to image points using the mean pose.

        The mean pose is ``dynamic_pose`` interpolated at mid-frame (``t = 0.5``). Validity,
        filtering and optional fields are as in
        :meth:`world_points_to_image_points_static_pose`. Every point is assigned the midpoint
        of ``start_timestamp_us`` and ``end_timestamp_us`` as its timestamp; the two must be
        given together, and the timestamps are ``0`` if both are ``None``. Returns a
        :class:`WorldPointsToImagePointsReturn`.
        """
        result = F.project_world_points_mean_pose(
            world_points,
            self.projection,
            self.external_distortion,
            self.resolution,
            dynamic_pose,
            start_timestamp_us=start_timestamp_us,
            end_timestamp_us=end_timestamp_us,
            return_T_sensor_world=return_T_sensor_world,
            return_valid_flag=True,
            return_timestamps=return_timestamps,
            allow_device_transfer=True,
        )
        return self._build_image_points_return(
            result,
            return_T_sensor_world,
            return_valid_flag,
            return_valid_indices,
            return_timestamps,
            return_all_projections,
        )

    def world_points_to_image_points_shutter_pose(
        self,
        world_points: Array,
        dynamic_pose: DynamicPose,
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        max_iterations: int = 10,
        stop_mean_error_px: float = 0.001,
        stop_delta_mean_error_px: float = 0.00001,
        initial_relative_time: float = 0.5,
        return_T_sensor_world: bool = False,
        return_valid_flag: bool = False,
        return_valid_indices: bool = False,
        return_timestamps: bool = False,
        return_all_projections: bool = False,
    ) -> WorldPointsToImagePointsReturn:
        """Project world points ``(N, 3)`` to image points with rolling-shutter compensation.

        The relative frame time of each point is solved by fixed-point iteration: starting from
        ``initial_relative_time``, the point is projected with ``dynamic_pose`` interpolated at
        the current time, and the time is updated from the resulting image point as in
        :meth:`image_points_relative_frame_times`. The iteration is excluded from
        differentiation; the final projection at the solved times is differentiable. For
        ``ShutterType.GLOBAL``, no iteration is performed and every point uses the start pose.

        Validity, filtering and optional fields are as in
        :meth:`world_points_to_image_points_static_pose`. Timestamps are interpolated between
        ``start_timestamp_us`` and ``end_timestamp_us`` at the solved times; the two must be
        given together, and the timestamps are ``0`` if both are ``None``. Returns a
        :class:`WorldPointsToImagePointsReturn`.

        Args:
            max_iterations: Number of fixed-point iterations, from ``1`` to ``12``; there is
                no early stopping.
            stop_mean_error_px: Ignored.
            stop_delta_mean_error_px: Ignored.
            initial_relative_time: Relative frame time at which the iteration starts.
        """
        result = F.project_world_points_shutter_pose(
            world_points,
            self.projection,
            self.external_distortion,
            self.resolution,
            self.shutter_type,
            dynamic_pose,
            start_timestamp_us=start_timestamp_us,
            end_timestamp_us=end_timestamp_us,
            max_iterations=max_iterations,
            stop_mean_error_px=stop_mean_error_px,
            stop_delta_mean_error_px=stop_delta_mean_error_px,
            initial_relative_time=initial_relative_time,
            return_T_sensor_world=return_T_sensor_world,
            return_valid_flag=True,
            return_timestamps=return_timestamps,
            allow_device_transfer=True,
        )
        return self._build_image_points_return(
            result,
            return_T_sensor_world,
            return_valid_flag,
            return_valid_indices,
            return_timestamps,
            return_all_projections,
        )

    def _points_to_pixels_return(
        self, result: WorldPointsToImagePointsReturn
    ) -> WorldPointsToPixelsReturn:
        return WorldPointsToPixelsReturn(
            pixels=self.image_points_to_pixels(result.image_points),
            T_sensor_world=result.T_sensor_world,
            valid_flag=result.valid_flag,
            valid_indices=result.valid_indices,
            timestamps_us=result.timestamps_us,
        )

    def world_points_to_pixels_static_pose(
        self,
        world_points: Array,
        pose: Pose,
        *,
        timestamp_us: int | None = None,
        return_T_sensor_world: bool = False,
        return_valid_flag: bool = False,
        return_valid_indices: bool = False,
        return_timestamps: bool = False,
        return_all_projections: bool = False,
    ) -> WorldPointsToPixelsReturn:
        """Project world points ``(N, 3)`` to pixel indices using a static pose.

        Same as :meth:`world_points_to_image_points_static_pose`, with the image points floored
        to ``int32`` pixel indices. Returns a :class:`WorldPointsToPixelsReturn`.
        """
        return self._points_to_pixels_return(
            self.world_points_to_image_points_static_pose(
                world_points,
                pose,
                timestamp_us=timestamp_us,
                return_T_sensor_world=return_T_sensor_world,
                return_valid_flag=return_valid_flag,
                return_valid_indices=return_valid_indices,
                return_timestamps=return_timestamps,
                return_all_projections=return_all_projections,
            )
        )

    def world_points_to_pixels_mean_pose(
        self,
        world_points: Array,
        dynamic_pose: DynamicPose,
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        return_T_sensor_world: bool = False,
        return_valid_flag: bool = False,
        return_valid_indices: bool = False,
        return_timestamps: bool = False,
        return_all_projections: bool = False,
    ) -> WorldPointsToPixelsReturn:
        """Project world points ``(N, 3)`` to pixel indices using the mean pose.

        Same as :meth:`world_points_to_image_points_mean_pose`, with the image points floored
        to ``int32`` pixel indices. Returns a :class:`WorldPointsToPixelsReturn`.
        """
        return self._points_to_pixels_return(
            self.world_points_to_image_points_mean_pose(
                world_points,
                dynamic_pose,
                start_timestamp_us=start_timestamp_us,
                end_timestamp_us=end_timestamp_us,
                return_T_sensor_world=return_T_sensor_world,
                return_valid_flag=return_valid_flag,
                return_valid_indices=return_valid_indices,
                return_timestamps=return_timestamps,
                return_all_projections=return_all_projections,
            )
        )

    def world_points_to_pixels_shutter_pose(
        self,
        world_points: Array,
        dynamic_pose: DynamicPose,
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        max_iterations: int = 10,
        stop_mean_error_px: float = 0.001,
        stop_delta_mean_error_px: float = 0.00001,
        initial_relative_time: float = 0.5,
        return_T_sensor_world: bool = False,
        return_valid_flag: bool = False,
        return_valid_indices: bool = False,
        return_timestamps: bool = False,
        return_all_projections: bool = False,
    ) -> WorldPointsToPixelsReturn:
        """Project world points ``(N, 3)`` to pixel indices with rolling-shutter compensation.

        Same as :meth:`world_points_to_image_points_shutter_pose`, with the image points floored
        to ``int32`` pixel indices. Returns a :class:`WorldPointsToPixelsReturn`.
        """
        return self._points_to_pixels_return(
            self.world_points_to_image_points_shutter_pose(
                world_points,
                dynamic_pose,
                start_timestamp_us=start_timestamp_us,
                end_timestamp_us=end_timestamp_us,
                max_iterations=max_iterations,
                stop_mean_error_px=stop_mean_error_px,
                stop_delta_mean_error_px=stop_delta_mean_error_px,
                initial_relative_time=initial_relative_time,
                return_T_sensor_world=return_T_sensor_world,
                return_valid_flag=return_valid_flag,
                return_valid_indices=return_valid_indices,
                return_timestamps=return_timestamps,
                return_all_projections=return_all_projections,
            )
        )

    def image_points_to_world_rays_static_pose(
        self,
        image_points: Array,
        pose: Pose,
        *,
        timestamp_us: int | None = None,
        return_T_sensor_world: bool = False,
        return_timestamps: bool = False,
    ) -> WorldRaysReturn:
        """Back-project image points ``(N, 2)`` to world rays ``(N, 6)`` using a static pose.

        Each ray is packed as ``[origin_xyz, direction_xyz]``: the origin is the camera
        position, and the direction is the unit camera ray rotated into the world frame. Every
        ray is assigned ``timestamp_us`` as its timestamp, or ``0`` if it is ``None``. Returns a
        :class:`WorldRaysReturn`.
        """
        return F.image_points_to_world_rays_static_pose(
            image_points,
            self.projection,
            self.external_distortion,
            pose,
            timestamp_us=timestamp_us,
            return_T_sensor_world=return_T_sensor_world,
            return_timestamps=return_timestamps,
            allow_device_transfer=True,
        )

    def image_points_to_world_rays_mean_pose(
        self,
        image_points: Array,
        dynamic_pose: DynamicPose,
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        return_T_sensor_world: bool = False,
        return_timestamps: bool = False,
    ) -> WorldRaysReturn:
        """Back-project image points ``(N, 2)`` to world rays ``(N, 6)`` using the mean pose.

        The mean pose is ``dynamic_pose`` interpolated at mid-frame (``t = 0.5``); the rays are
        then computed as in :meth:`image_points_to_world_rays_static_pose`. Every ray is
        assigned the midpoint of ``start_timestamp_us`` and ``end_timestamp_us`` as its
        timestamp, or ``0`` unless both are given. Returns a :class:`WorldRaysReturn`.
        """
        pose = _cam_fn.mean_pose_to_static_pose(dynamic_pose)
        timestamp = None
        if start_timestamp_us is not None and end_timestamp_us is not None:
            timestamp = (start_timestamp_us + end_timestamp_us) // 2
        return self.image_points_to_world_rays_static_pose(
            image_points,
            pose,
            timestamp_us=timestamp,
            return_T_sensor_world=return_T_sensor_world,
            return_timestamps=return_timestamps,
        )

    def image_points_to_world_rays_shutter_pose(
        self,
        image_points: Array,
        dynamic_pose: DynamicPose,
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        return_T_sensor_world: bool = False,
        return_timestamps: bool = False,
    ) -> WorldRaysReturn:
        """Back-project image points ``(N, 2)`` to world rays ``(N, 6)`` with rolling shutter.

        Each ray uses ``dynamic_pose`` interpolated at the relative frame time of its image
        point, as computed by :meth:`image_points_relative_frame_times`. Timestamps are
        interpolated between ``start_timestamp_us`` and ``end_timestamp_us`` at the same
        times; the two must be given together, and the timestamps are ``0`` if both are
        ``None``. Returns a :class:`WorldRaysReturn`.
        """
        return F.image_points_to_world_rays_shutter_pose(
            image_points,
            self.projection,
            self.external_distortion,
            self.resolution,
            self.shutter_type,
            dynamic_pose,
            start_timestamp_us=start_timestamp_us,
            end_timestamp_us=end_timestamp_us,
            return_T_sensor_world=return_T_sensor_world,
            return_timestamps=return_timestamps,
            allow_device_transfer=True,
        )

    def pixels_to_world_rays_static_pose(
        self,
        pixels: Array,
        pose: Pose,
        *,
        timestamp_us: int | None = None,
        return_T_sensor_world: bool = False,
        return_timestamps: bool = False,
    ) -> WorldRaysReturn:
        """Back-project pixel indices ``(N, 2)`` to world rays ``(N, 6)`` using a static pose.

        The pixel centers (see :meth:`pixels_to_image_points`) are back-projected with
        :meth:`image_points_to_world_rays_static_pose`. Returns a :class:`WorldRaysReturn`.
        """
        return self.image_points_to_world_rays_static_pose(
            self.pixels_to_image_points(pixels),
            pose,
            timestamp_us=timestamp_us,
            return_T_sensor_world=return_T_sensor_world,
            return_timestamps=return_timestamps,
        )

    def pixels_to_world_rays_mean_pose(
        self,
        pixels: Array,
        dynamic_pose: DynamicPose,
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        return_T_sensor_world: bool = False,
        return_timestamps: bool = False,
    ) -> WorldRaysReturn:
        """Back-project pixel indices ``(N, 2)`` to world rays ``(N, 6)`` using the mean pose.

        The pixel centers (see :meth:`pixels_to_image_points`) are back-projected with
        :meth:`image_points_to_world_rays_mean_pose`. Returns a :class:`WorldRaysReturn`.
        """
        return self.image_points_to_world_rays_mean_pose(
            self.pixels_to_image_points(pixels),
            dynamic_pose,
            start_timestamp_us=start_timestamp_us,
            end_timestamp_us=end_timestamp_us,
            return_T_sensor_world=return_T_sensor_world,
            return_timestamps=return_timestamps,
        )

    def pixels_to_world_rays_shutter_pose(
        self,
        pixels: Array,
        dynamic_pose: DynamicPose,
        *,
        start_timestamp_us: int | None = None,
        end_timestamp_us: int | None = None,
        return_T_sensor_world: bool = False,
        return_timestamps: bool = False,
    ) -> WorldRaysReturn:
        """Back-project pixel indices ``(N, 2)`` to world rays ``(N, 6)`` with rolling shutter.

        The pixel centers (see :meth:`pixels_to_image_points`) are back-projected with
        :meth:`image_points_to_world_rays_shutter_pose`. Returns a :class:`WorldRaysReturn`.
        """
        return self.image_points_to_world_rays_shutter_pose(
            self.pixels_to_image_points(pixels),
            dynamic_pose,
            start_timestamp_us=start_timestamp_us,
            end_timestamp_us=end_timestamp_us,
            return_T_sensor_world=return_T_sensor_world,
            return_timestamps=return_timestamps,
        )

    def camera_rays_to_image_points(
        self, camera_rays: Array, *, return_jacobians: bool = False
    ) -> ImagePointsReturn:
        """Project camera-space rays ``(N, 3)`` to image points ``(N, 2)``.

        Rays behind the camera or projecting outside the image are marked invalid. With
        ``return_jacobians=True``, the ``(N, 2, 3)`` Jacobians of the image points with respect
        to the rays are also returned, and ``image_points`` is excluded from differentiation
        (``jax.lax.stop_gradient``). Returns an :class:`ImagePointsReturn`.
        """
        rays = jnp.asarray(camera_rays, dtype=jnp.float32)
        if not return_jacobians:
            return F.camera_rays_to_image_points(
                rays,
                self.projection,
                self.external_distortion,
                allow_device_transfer=True,
            )

        result = F.camera_rays_to_image_points(
            rays,
            self.projection,
            self.external_distortion,
            allow_device_transfer=True,
        )

        def _single_proj(ray: Array) -> Array:
            pts, _ = _cam_fn._project_rays_dispatch(
                ray[None, :], self.projection, self.external_distortion
            )
            return pts[0]

        jacobians = jax.vmap(jax.jacrev(_single_proj))(jax.lax.stop_gradient(rays))
        return ImagePointsReturn(
            image_points=jax.lax.stop_gradient(result.image_points),
            valid_flag=result.valid_flag,
            jacobians=jacobians,
        )

    def camera_rays_to_pixels(self, camera_rays: Array) -> PixelsReturn:
        """Project camera-space rays ``(N, 3)`` to pixel indices ``(N, 2)``.

        The image points of :meth:`camera_rays_to_image_points` are floored to ``int32`` pixel
        indices. Returns a :class:`PixelsReturn`.
        """
        result = self.camera_rays_to_image_points(camera_rays)
        return PixelsReturn(
            pixels=self.image_points_to_pixels(result.image_points),
            valid_flag=result.valid_flag,
        )

    def image_points_to_camera_rays(self, image_points: Array) -> Array:
        """Back-project image points ``(N, 2)`` to unit camera-space rays ``(N, 3)``."""
        return F.image_points_to_camera_rays(
            image_points,
            self.projection,
            self.external_distortion,
            allow_device_transfer=True,
        )

    def pixels_to_camera_rays(self, pixels: Array) -> Array:
        """Back-project pixel indices ``(N, 2)`` to unit camera-space rays ``(N, 3)``.

        The pixel centers (see :meth:`pixels_to_image_points`) are back-projected with
        :meth:`image_points_to_camera_rays`.
        """
        return self.image_points_to_camera_rays(self.pixels_to_image_points(pixels))

    def pixels_to_image_points(self, pixels: Array) -> Array:
        """Convert pixel indices to image points at the pixel centers (``float32``).

        The image point of pixel ``(x, y)`` is ``(x + 0.5, y + 0.5)``.
        """
        return jnp.asarray(pixels, dtype=jnp.float32) + 0.5

    def image_points_to_pixels(self, image_points: Array) -> Array:
        """Convert image points to ``int32`` pixel indices by flooring."""
        return jnp.floor(jnp.asarray(image_points)).astype(jnp.int32)

    def image_points_relative_frame_times(self, image_points: Array) -> Array:
        """Compute the relative frame time of image points ``(N, 2)``.

        The relative frame time is the normalized capture time of a point, from ``0`` at the
        start pose to ``1`` at the end pose. Rolling shutters map the image row or column of a
        point to ``[0, 1]`` in readout order, based on ``resolution`` and ``shutter_type``;
        ``ShutterType.GLOBAL`` gives ``0`` for every point. Returns an ``(N,)`` array.
        """
        return _cam_fn.relative_frame_times(image_points, self.resolution, self.shutter_type)

    def transform(
        self,
        image_domain_scale: float | tuple[float, float],
        image_domain_offset: tuple[float, float] = (0.0, 0.0),
        new_resolution: tuple[int, int] | None = None,
    ) -> CameraModel:
        """Create a camera model for a scaled and shifted image domain.

        The projection is transformed with its ``transform`` method, for example for a resized
        or cropped image, while the external distortion and shutter type are kept. Returns a
        new :class:`CameraModel`.

        Args:
            image_domain_scale: Scale factor of the image coordinates, either one factor for
                both axes or ``(sx, sy)``.
            image_domain_offset: Offset ``(ox, oy)`` in pixels that is subtracted from the
                scaled image coordinates.
            new_resolution: ``(width, height)`` of the new camera model. Defaults to the
                current resolution scaled by ``image_domain_scale`` and rounded.
        """
        if isinstance(image_domain_scale, tuple):
            sx, sy = image_domain_scale
        else:
            sx = sy = image_domain_scale
        new_model_resolution = compute_scaled_resolution(
            self.resolution, image_domain_scale, new_resolution
        )
        new_projection = self._projection.transform(
            (sx, sy), image_domain_offset, new_model_resolution
        )
        return CameraModel(
            projection=new_projection,
            external_distortion=self.external_distortion,
            resolution=new_model_resolution,
            shutter_type=self.shutter_type,
        )


__all__ = ["CameraModel"]
