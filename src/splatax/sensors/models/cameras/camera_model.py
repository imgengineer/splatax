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
        result = self.camera_rays_to_image_points(camera_rays)
        return PixelsReturn(
            pixels=self.image_points_to_pixels(result.image_points),
            valid_flag=result.valid_flag,
        )

    def image_points_to_camera_rays(self, image_points: Array) -> Array:
        return F.image_points_to_camera_rays(
            image_points,
            self.projection,
            self.external_distortion,
            allow_device_transfer=True,
        )

    def pixels_to_camera_rays(self, pixels: Array) -> Array:
        return self.image_points_to_camera_rays(self.pixels_to_image_points(pixels))

    def pixels_to_image_points(self, pixels: Array) -> Array:
        return jnp.asarray(pixels, dtype=jnp.float32) + 0.5

    def image_points_to_pixels(self, image_points: Array) -> Array:
        return jnp.floor(jnp.asarray(image_points)).astype(jnp.int32)

    def image_points_relative_frame_times(self, image_points: Array) -> Array:
        return _cam_fn.relative_frame_times(image_points, self.resolution, self.shutter_type)

    def transform(
        self,
        image_domain_scale: float | tuple[float, float],
        image_domain_offset: tuple[float, float] = (0.0, 0.0),
        new_resolution: tuple[int, int] | None = None,
    ) -> CameraModel:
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
