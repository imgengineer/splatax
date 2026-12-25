# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Projection and back-projection of camera and LiDAR sensors, as functions of parameter pytrees."""

from ._camera_types import (
    BivariateWindshieldDistortion,
    CameraProjection,
    ExternalDistortion,
    FThetaProjection,
    NoExternalDistortion,
    OpenCVFisheyeProjection,
    OpenCVPinholeProjection,
    ReferencePolynomial,
    ShutterType,
)
from ._cameras import (
    camera_rays_to_image_points,
    generate_image_points,
    image_points_to_camera_rays,
    image_points_to_world_rays_shutter_pose,
    image_points_to_world_rays_static_pose,
    mean_pose_to_static_pose,
    pixel_grid_to_world_rays_shutter_pose,
    project_world_points_mean_pose,
    project_world_points_shutter_pose,
    relative_frame_times,
)
from ._lidar_types import RowOffsetStructuredSpinningLidarProjection, SpinningDirection
from ._lidars import (
    elements_to_sensor_angles,
    generate_spinning_lidar_rays,
    inverse_project_spinning_lidar,
    sensor_angles_to_sensor_rays,
    sensor_rays_to_sensor_angles,
)
from ._poses import DynamicPose, Pose, Trajectory
from ._returns import (
    ImagePointsReturn,
    PixelsReturn,
    SensorAnglesReturn,
    SensorRayReturn,
    WorldPointsToImagePointsReturn,
    WorldPointsToPixelsReturn,
    WorldPointsToSensorAnglesReturn,
    WorldRaysReturn,
)
from ._windshield import from_components

__all__ = [
    "BivariateWindshieldDistortion",
    "CameraProjection",
    "DynamicPose",
    "ExternalDistortion",
    "FThetaProjection",
    "ImagePointsReturn",
    "NoExternalDistortion",
    "OpenCVFisheyeProjection",
    "OpenCVPinholeProjection",
    "PixelsReturn",
    "Pose",
    "ReferencePolynomial",
    "RowOffsetStructuredSpinningLidarProjection",
    "SensorAnglesReturn",
    "SensorRayReturn",
    "ShutterType",
    "SpinningDirection",
    "Trajectory",
    "WorldPointsToImagePointsReturn",
    "WorldPointsToPixelsReturn",
    "WorldPointsToSensorAnglesReturn",
    "WorldRaysReturn",
    "camera_rays_to_image_points",
    "elements_to_sensor_angles",
    "from_components",
    "generate_image_points",
    "generate_spinning_lidar_rays",
    "image_points_to_camera_rays",
    "image_points_to_world_rays_shutter_pose",
    "image_points_to_world_rays_static_pose",
    "inverse_project_spinning_lidar",
    "mean_pose_to_static_pose",
    "pixel_grid_to_world_rays_shutter_pose",
    "project_world_points_mean_pose",
    "project_world_points_shutter_pose",
    "relative_frame_times",
    "sensor_angles_to_sensor_rays",
    "sensor_rays_to_sensor_angles",
]
