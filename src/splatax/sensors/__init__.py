# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Projection and back-projection of cameras and spinning LiDARs, as differentiable functions."""

from .._src.cameras import FThetaPolynomialType, ShutterType, WindshieldDistortion
from .._src.lidar import FOV, SpinningDirection, SpinningLidar
from ._cameras import (
    Camera,
    ImagePoints,
    WorldRays,
    camera_rays_to_image_points,
    image_points_to_camera_rays,
    image_points_to_world_rays,
    pixel_centers,
    shutter_times,
    world_points_to_image_points,
)
from ._frames import ImageFrame, LidarFrame, interpolate_timestamps
from ._lidars import (
    LidarPoints,
    angles_to_rays,
    elements_to_world_rays,
    in_field_of_view,
    rays_to_angles,
    scan_times,
    world_points_to_angles,
)
from ._projections import (
    CameraProjection,
    FThetaProjection,
    OpenCVFisheyeProjection,
    OpenCVPinholeProjection,
)

__all__ = [
    "FOV",
    "Camera",
    "CameraProjection",
    "FThetaPolynomialType",
    "FThetaProjection",
    "ImageFrame",
    "ImagePoints",
    "LidarFrame",
    "LidarPoints",
    "OpenCVFisheyeProjection",
    "OpenCVPinholeProjection",
    "ShutterType",
    "SpinningDirection",
    "SpinningLidar",
    "WindshieldDistortion",
    "WorldRays",
    "angles_to_rays",
    "camera_rays_to_image_points",
    "elements_to_world_rays",
    "image_points_to_camera_rays",
    "image_points_to_world_rays",
    "in_field_of_view",
    "interpolate_timestamps",
    "pixel_centers",
    "rays_to_angles",
    "scan_times",
    "shutter_times",
    "world_points_to_angles",
    "world_points_to_image_points",
]
