# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Projection and back-projection of cameras."""

from __future__ import annotations

from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._src.cameras import ShutterType, WindshieldDistortion
from .._src.pytree import PyTreeNode, field
from ..geometry import DynamicPose, Pose
from ._projections import CameraProjection, through_windshield


class Camera(PyTreeNode):
    """A camera as an immutable pytree of its parameters.

    Attributes:
        projection: Lens and image.
        windshield: Distortion of the rays in front of the lens.
        shutter: Order in which the rows or columns of the image are exposed.
    """

    projection: CameraProjection
    windshield: WindshieldDistortion | None = None
    shutter: ShutterType = field(pytree_node=False, default=ShutterType.GLOBAL)

    @property
    def resolution(self) -> tuple[int, int]:
        """``(width, height)`` of the image in pixels."""
        return self.projection.resolution

    def transform(
        self,
        scale: float | tuple[float, float],
        offset: tuple[float, float] = (0.0, 0.0),
        resolution: tuple[int, int] | None = None,
    ) -> Camera:
        """Camera of an image that is scaled and then cropped.

        Args:
            scale: Factor of the image size, or one for each of width and height.
            offset: Pixels of the scaled image that are cut off on the left and at the top.
            resolution: Size of the result. The scaled size by default.
        """
        sx, sy = scale if isinstance(scale, tuple) else (scale, scale)
        if resolution is None:
            width, height = self.resolution
            resolution = (round(width * sx), round(height * sy))
        dtype = (
            self.projection.focal_length.dtype if hasattr(self.projection, "focal_length") else None
        )
        projection = self.projection.transform(
            jnp.array([sx, sy], dtype=dtype), jnp.array(offset, dtype=dtype), resolution
        )
        return self.replace(projection=projection)


class ImagePoints(NamedTuple):
    """Projected points.

    Attributes:
        points: Coordinates in pixels, ``(..., 2)``. The first pixel has its center at
            ``(0.5, 0.5)``.
        valid: Whether the points are in front of the camera and inside the image, ``(...)``.
        times: Times between 0 and 1 of the frame at which the points are exposed, ``(...)``.
    """

    points: Array
    valid: Array
    times: Array


class WorldRays(NamedTuple):
    """Rays in the world.

    Attributes:
        rays: Origin and unit direction of each ray, ``(..., 6)``, as in ``splatax.Cameras.rays``.
        times: Times between 0 and 1 of the frame at which the rays are captured, ``(...)``.
    """

    rays: Array
    times: Array


def as_float(x: Array) -> Array:
    x = jnp.asarray(x)
    return x if jnp.issubdtype(x.dtype, jnp.floating) else x.astype(jnp.float32)


def pose_at(pose: Pose | DynamicPose, times: Array) -> Pose:
    return pose.at(times) if isinstance(pose, DynamicPose) else pose


def shutter_times(points: Array, camera: Camera) -> Array:
    """Times between 0 and 1 of the frame at which image points ``(..., 2)`` are exposed.

    All points of a row or column of pixels have the same time. It is 0 for a global shutter.
    """
    points = as_float(points)
    width, height = camera.resolution
    x, y = points[..., 0], points[..., 1]
    if camera.shutter == ShutterType.ROLLING_TOP_TO_BOTTOM:
        return jnp.floor(y) / max(height - 1, 1)
    if camera.shutter == ShutterType.ROLLING_BOTTOM_TO_TOP:
        return (height - jnp.ceil(y)) / max(height - 1, 1)
    if camera.shutter == ShutterType.ROLLING_LEFT_TO_RIGHT:
        return jnp.floor(x) / max(width - 1, 1)
    if camera.shutter == ShutterType.ROLLING_RIGHT_TO_LEFT:
        return (width - jnp.ceil(x)) / max(width - 1, 1)
    return jnp.zeros_like(x)


def camera_rays_to_image_points(rays: Array, camera: Camera) -> ImagePoints:
    """Project rays ``(..., 3)`` in the frame of the camera, whose length does not matter.

    ``jax.jacfwd`` of this function gives the Jacobian of the projection.
    """
    camera.projection.validate()
    rays = through_windshield(as_float(rays), camera.windshield)
    points, valid = camera.projection.project(rays)
    return ImagePoints(points, valid, jax.lax.stop_gradient(shutter_times(points, camera)))


def image_points_to_camera_rays(points: Array, camera: Camera) -> Array:
    """Unit rays ``(..., 3)`` in the frame of the camera through image points ``(..., 2)``."""
    camera.projection.validate()
    rays = camera.projection.unproject(as_float(points))
    return through_windshield(rays, camera.windshield, inverse=True)


def world_points_to_image_points(
    points: Array,
    camera: Camera,
    pose: Pose | DynamicPose,
    *,
    iterations: int = 10,
    initial_time: float = 0.5,
) -> ImagePoints:
    """Project points ``(..., 3)`` in the world.

    With a rolling shutter and a moving camera, the time of a point depends on where it is
    projected and the other way around. A fixed-point iteration finds it, which is not
    differentiated: gradients are those of the projection at the time found.

    Args:
        points: Points in the world.
        camera: The camera.
        pose: Transform from the camera to the world. A :class:`~splatax.geometry.DynamicPose` is
            the motion during the frame, of which a global shutter sees the start.
        iterations: Number of iterations.
        initial_time: Time at which they start.
    """
    points = as_float(points)

    def project(points: Array, camera: Camera, pose: Pose) -> tuple[ImagePoints, Array]:
        local = pose.apply_inverse(points)
        in_front = local[..., 2] > 0.0
        axis = jnp.array([0.0, 0.0, 1.0], dtype=local.dtype)
        out = camera_rays_to_image_points(jnp.where(in_front[..., None], local, axis), camera)
        image_points = jnp.where(in_front[..., None], out.points, 0.0)
        return ImagePoints(image_points, out.valid & in_front, out.times), in_front

    times = jnp.zeros(points.shape[:-1], points.dtype)
    if camera.shutter != ShutterType.GLOBAL:
        fixed = jax.lax.stop_gradient((points, camera, pose))

        def step(_: int, times: Array) -> Array:
            points, camera, pose = fixed
            out, in_front = project(points, camera, pose_at(pose, times))
            return jnp.where(in_front, jnp.clip(out.times, 0.0, 1.0), times)

        times = jax.lax.fori_loop(0, iterations, step, jnp.full_like(times, initial_time))
    out, _ = project(points, camera, pose_at(pose, times))
    return out._replace(times=times)


def image_points_to_world_rays(
    points: Array, camera: Camera, pose: Pose | DynamicPose
) -> WorldRays:
    """Rays in the world through image points ``(..., 2)``.

    Args:
        points: Coordinates in pixels, for example those of :func:`pixel_centers`.
        camera: The camera.
        pose: Transform from the camera to the world. A :class:`~splatax.geometry.DynamicPose` is
            the motion during the frame.
    """
    directions = image_points_to_camera_rays(points, camera)
    times = jax.lax.stop_gradient(shutter_times(points, camera))
    return world_rays(directions, times, pose)


def world_rays(directions: Array, times: Array, pose: Pose | DynamicPose) -> WorldRays:
    pose = pose_at(pose, times)
    directions = pose.rotate(directions)
    origins = jnp.broadcast_to(pose.translation, directions.shape)
    return WorldRays(jnp.concatenate([origins, directions], axis=-1), times)


def pixel_centers(resolution: tuple[int, int]) -> Array:
    """Image points ``(height, width, 2)`` at the centers of all pixels."""
    width, height = resolution
    x, y = jnp.meshgrid(jnp.arange(width) + 0.5, jnp.arange(height) + 0.5)
    return jnp.stack([x, y], axis=-1)


__all__ = [
    "Camera",
    "ImagePoints",
    "WorldRays",
    "camera_rays_to_image_points",
    "image_points_to_camera_rays",
    "image_points_to_world_rays",
    "pixel_centers",
    "shutter_times",
    "world_points_to_image_points",
]
