# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for splatax.sensors (cameras, distortions, rolling shutter, LiDAR, frames)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

import splatax.sensors as S
from splatax.geometry import DynamicPose, Pose
from splatax.sensors import (
    Camera,
    FThetaPolynomialType,
    FThetaProjection,
    ImageFrame,
    LidarFrame,
    OpenCVFisheyeProjection,
    OpenCVPinholeProjection,
    ShutterType,
    SpinningDirection,
    SpinningLidar,
    WindshieldDistortion,
)


def _pinhole(**kwargs) -> OpenCVPinholeProjection:
    params = {
        "focal_length": jnp.array([500.0, 500.0]),
        "principal_point": jnp.array([320.0, 240.0]),
        "radial_coeffs": jnp.array([-0.05, 0.01, 0.0, 0.0, 0.0, 0.0]),
        "tangential_coeffs": jnp.array([0.001, -0.001]),
        "thin_prism_coeffs": jnp.zeros(4),
        "resolution": (640, 480),
    }
    return OpenCVPinholeProjection(**(params | kwargs))


def _ftheta(reference: FThetaPolynomialType, cubic: float = 0.0) -> FThetaProjection:
    return FThetaProjection(
        principal_point=jnp.array([160.0, 120.0]),
        angle_to_pixeldist_poly=jnp.array([0.0, 200.0, 0.0, cubic]),
        pixeldist_to_angle_poly=jnp.array([0.0, 1.0 / 200.0]),
        A=jnp.array([1.0, 0.0, 0.0, 1.0]),
        resolution=(320, 240),
        reference_poly=reference,
        newton_iterations=5,
    )


def _unit(rays) -> jax.Array:
    rays = jnp.asarray(rays, dtype=jnp.float32)
    return rays / jnp.linalg.norm(rays, axis=-1, keepdims=True)


def test_opencv_pinhole_roundtrip_jacobians_shutter_and_transform():
    camera = Camera(_pinhole(), shutter=ShutterType.ROLLING_TOP_TO_BOTTOM)
    rays = _unit([[0.0, 0.0, 1.0], [0.2, -0.1, 1.0], [-0.15, 0.12, 1.0]])
    res = S.camera_rays_to_image_points(rays, camera)
    assert res.points.shape == (3, 2) and bool(jnp.all(res.valid))
    assert jnp.allclose(S.image_points_to_camera_rays(res.points, camera), rays, atol=1e-4)

    # The Jacobian of the projection against finite differences
    def project(ray):
        return S.camera_rays_to_image_points(ray, camera).points

    jacobians = jax.vmap(jax.jacfwd(project))(rays)
    assert jacobians.shape == (3, 2, 3)
    step = jnp.array([1e-2, -5e-3, 8e-3])
    difference = (project(rays + step) - project(rays - step)) / 2
    assert jnp.allclose(jacobians @ step, difference, rtol=1e-2, atol=1e-2)

    # Points in the world and back, with a rolling shutter
    motion = DynamicPose(
        Pose.identity(), Pose.identity().replace(translation=jnp.array([0.1, 0.0, 0.0]))
    )
    points = jnp.array([[0.0, 0.0, 5.0], [0.5, -0.3, 4.0], [0.0, 0.0, -2.0]])
    seen = S.world_points_to_image_points(points, camera, motion)
    assert seen.valid.tolist() == [True, True, False]
    assert jnp.allclose(seen.times, S.shutter_times(seen.points, camera).at[2].set(0.5))
    back = S.image_points_to_world_rays(seen.points[:2], camera, motion)
    assert jnp.allclose(back.rays[:, :3], motion.at(seen.times[:2]).translation, atol=1e-6)
    distances = jnp.linalg.norm(points[:2] - back.rays[:, :3], axis=-1, keepdims=True)
    assert jnp.allclose(back.rays[:, :3] + distances * back.rays[:, 3:], points[:2], atol=1e-3)
    # The gradient is that of the projection at the time of each point.
    grads = jax.grad(lambda p: jnp.sum(S.world_points_to_image_points(p, camera, motion).points))(
        points
    )
    assert jnp.all(jnp.isfinite(grads)) and jnp.all(grads[2] == 0.0) and jnp.all(grads[0, :2] > 0)

    # The first and the last row are the start and the end of the frame.
    rows = S.shutter_times(jnp.array([[320.5, 0.5], [320.5, 479.5]]), camera)
    start = 1_700_000_000_000_000
    with jax.enable_x64(True):
        stamps = S.interpolate_timestamps(rows, start, start + 10000)
        assert stamps.tolist() == [start, start + 10000]
    with jax.enable_x64(False), pytest.raises(ValueError, match="x64"):
        S.interpolate_timestamps(rows, start, start + 10000)

    # Transform (half scale, then a crop)
    half = camera.transform(0.5)
    assert half.resolution == (320, 240) and half.shutter == camera.shutter
    assert jnp.allclose(S.camera_rays_to_image_points(rays, half).points, 0.5 * res.points)
    crop = camera.transform(0.5, (10.0, 20.0), (300, 200))
    assert crop.resolution == (300, 200)
    expected = 0.5 * res.points - jnp.array([10.0, 20.0])
    assert jnp.allclose(S.camera_rays_to_image_points(rays, crop).points, expected, atol=1e-4)

    with pytest.raises(ValueError, match="radial_coeffs"):
        S.camera_rays_to_image_points(rays, Camera(_pinhole(radial_coeffs=jnp.zeros(4))))


def test_shutter_times():
    points = jnp.array([[0.5, 0.5], [15.5, 7.5], [3.2, 5.9]])
    times = {
        shutter: S.shutter_times(points, Camera(_pinhole(resolution=(16, 8)), shutter=shutter))
        for shutter in ShutterType
    }
    assert jnp.allclose(times[ShutterType.GLOBAL], 0.0)
    assert jnp.allclose(times[ShutterType.ROLLING_TOP_TO_BOTTOM], jnp.array([0.0, 1.0, 5 / 7]))
    assert jnp.allclose(times[ShutterType.ROLLING_BOTTOM_TO_TOP], jnp.array([1.0, 0.0, 2 / 7]))
    assert jnp.allclose(times[ShutterType.ROLLING_LEFT_TO_RIGHT], jnp.array([0.0, 1.0, 3 / 15]))
    assert jnp.allclose(times[ShutterType.ROLLING_RIGHT_TO_LEFT], jnp.array([1.0, 0.0, 12 / 15]))


def test_ftheta_fisheye_and_windshield_roundtrip_and_grads():
    rays = _unit([[0.1, -0.1, 1.0], [-0.2, 0.15, 1.0]])
    windshield = WindshieldDistortion(
        horizontal_poly=jnp.array([0.01, 1.0, 0.0]),
        vertical_poly=jnp.array([0.0, 0.0, 1.0]),
        horizontal_poly_inverse=jnp.array([-0.01, 1.0, 0.0]),
        vertical_poly_inverse=jnp.array([0.0, 0.0, 1.0]),
    )
    fisheye = OpenCVFisheyeProjection(
        principal_point=jnp.array([160.0, 120.0]),
        focal_length=jnp.array([180.0, 180.0]),
        forward_poly=jnp.array([0.02, -0.005, 0.0, 0.0]),
        approx_backward_factor=jnp.array(1.0),
        resolution=(320, 240),
        newton_iterations=8,
    )
    ftheta = _ftheta(FThetaPolynomialType.ANGLE_TO_PIXELDIST, cubic=5.0)
    for camera in (
        Camera(ftheta, windshield),
        Camera(ftheta),
        Camera(fisheye),
        Camera(fisheye, windshield),
    ):
        res = S.camera_rays_to_image_points(rays, camera)
        assert bool(jnp.all(res.valid))
        assert jnp.allclose(S.image_points_to_camera_rays(res.points, camera), rays, atol=1e-4)
        half = camera.transform(0.5)
        assert half.resolution == (160, 120)
        # The principal points are relative to the center of the first pixel.
        points = S.camera_rays_to_image_points(rays, half).points
        assert jnp.allclose(points, (res.points + 0.5) * 0.5 - 0.5, atol=1e-4)
        assert jnp.allclose(S.image_points_to_camera_rays(points, half), rays, atol=1e-4)
        grads = jax.grad(
            lambda c, r: jnp.sum(S.camera_rays_to_image_points(r, c).points ** 2), (0, 1)
        )(camera, rays)
        assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads))


@pytest.mark.parametrize("reference", list(FThetaPolynomialType))
def test_ftheta_projection_close_to_the_principal_point(reference):
    projection = _ftheta(reference)

    def project(rays):
        return S.camera_rays_to_image_points(rays, Camera(projection)).points

    # 0, 0.04, 0.14 and 1 pixels from the principal point, where the angle is close to |xy| / z.
    rays = jnp.array([[0, 0, 2], [4e-4, 0, 2], [1e-3, -1e-3, 2], [0, 1e-2, 2]], dtype=jnp.float32)
    offsets = project(rays) - projection.principal_point
    assert jnp.allclose(offsets, 100.0 * rays[:, :2], atol=1e-3)
    grads = jax.grad(lambda r: jnp.sum(project(r)))(rays)
    assert jnp.all(grads[0] == 0.0)  # the image point is constant on the axis
    assert jnp.allclose(grads[1:, :2], 100.0, rtol=1e-3)


def test_lidar_angles_have_no_gradient_on_the_axis():
    # The azimuth is undefined on the z axis, and next to it only round-off decides about it.
    rays = jnp.array([[0, 0, 5], [0, 0, -1], [0, 0, 0], [1e-6, 0, 5], [3, 4, 0]], dtype=jnp.float32)
    expected = [[0, math.pi / 2], [0, -math.pi / 2], [0, 0], [0, math.pi / 2], [0.9272952, 0]]
    assert jnp.allclose(S.rays_to_angles(rays), jnp.array(expected), atol=1e-6)
    grads = jax.grad(lambda r: jnp.sum(S.rays_to_angles(r)))(rays)
    assert jnp.all(grads[:4] == 0.0)
    assert jnp.allclose(grads[4], jnp.array([-4 / 25, 3 / 25, 1 / 5]), atol=1e-6)


def _lidar(direction: SpinningDirection, offsets=0.0) -> SpinningLidar:
    sign = 1.0 if direction == SpinningDirection.COUNTER_CLOCKWISE else -1.0
    return SpinningLidar.create(
        jnp.linspace(0.25, -0.25, 8),
        sign * jnp.linspace(-0.5, 0.5, 16),
        offsets * jnp.sin(jnp.arange(8.0)),
        direction,
    )


@pytest.mark.parametrize("direction", list(SpinningDirection))
def test_lidar_roundtrip_with_motion(direction):
    lidar = _lidar(direction, offsets=0.01)
    motion = DynamicPose(
        Pose(jnp.array([2.0, 0.0, 0.0]), jnp.array([1.0, 0.0, 0.0, 0.0])),
        Pose(jnp.array([2.2, 0.1, 0.0]), jnp.array([0.9998, 0.0, 0.0, 0.02])),
    )
    table = S.elements_to_world_rays(None, lidar, motion)
    assert table.rays.shape == (8, 16, 6) and table.times.shape == (8, 16)
    assert jnp.allclose(table.times, jnp.linspace(0.0, 1.0, 16))
    assert jnp.allclose(table.rays[..., :3], motion.at(table.times).translation, atol=1e-6)

    # Elements outside the 8 x 16 table get a zero ray and the start time.
    elements = jnp.array([[1, 2], [-1, 2], [8, 3], [0, 16]])
    some = S.elements_to_world_rays(elements, lidar, motion)
    assert jnp.allclose(some.rays[0], table.rays[1, 2], atol=1e-6)
    assert jnp.all(some.rays[1:] == 0.0) and jnp.all(some.times[1:] == 0.0)

    # Points on the rays are seen at the angles and the times of the elements.
    points = table.rays[..., :3] + 10.0 * table.rays[..., 3:]
    seen = S.world_points_to_angles(points, lidar, motion)
    rows, columns = jnp.indices((8, 16))
    assert bool(jnp.all(seen.valid))
    assert jnp.allclose(seen.angles, lidar.element_angles(rows, columns), atol=1e-5)
    assert jnp.allclose(seen.times, table.times, atol=1e-6)
    grads = jax.grad(lambda m: jnp.sum(S.world_points_to_angles(points, lidar, m).angles))(motion)
    assert all(jnp.all(jnp.isfinite(g)) for g in jax.tree.leaves(grads))


@pytest.mark.parametrize("direction", list(SpinningDirection))
def test_lidar_fov_tolerance_at_azimuth_start(direction):
    lidar = _lidar(direction)
    rows, columns = jnp.indices((8, 16))
    # Round-off in the angle -> ray -> angle round trip used to place the first column just
    # before the azimuth start, where the model rejected it.
    angles = S.rays_to_angles(S.angles_to_rays(lidar.element_angles(rows, columns)))
    assert bool(jnp.all(S.in_field_of_view(angles, lidar)))
    # Within the tolerance before the start an azimuth is inside the field of view, and
    # well before it outside.
    sign = 1.0 if direction == SpinningDirection.COUNTER_CLOCKWISE else -1.0
    start = lidar.fov_horiz_rad.start
    before = jnp.array([[start - sign * lidar.fov_eps_rad, 0.0], [start - sign * 1e-3, 0.0]])
    assert S.in_field_of_view(before, lidar).tolist() == [True, False]


def test_frames():
    camera = Camera(_pinhole())
    times = {
        "pose": Pose.identity(),
        "start_us": 1_700_000_000_000_000,
        "end_us": 1_700_000_000_100_000,
    }
    frame = ImageFrame(camera=camera, image=jnp.zeros((480, 640, 3)), **times)
    assert frame.end_us - frame.start_us == 100_000
    with pytest.raises(ValueError, match="image needs shape"):
        ImageFrame(camera=camera, image=jnp.zeros((640, 480, 3)), **times)

    lidar = _lidar(SpinningDirection.CLOCKWISE)
    returns = jnp.ones((8, 16, 2))
    LidarFrame(
        lidar=lidar, distances=returns, intensities=returns, times_us=returns[..., 0], **times
    )
    sparse = {
        "lidar": lidar,
        "distances": jnp.ones((10, 1)),
        "intensities": jnp.ones((10, 1)),
        "elements": jnp.zeros((10, 2), dtype=jnp.int32),
        "properties": {"elongation": jnp.zeros((10, 1))},
        **times,
    }
    assert "elongation" in LidarFrame(**sparse).properties
    for name, value in (
        ("distances", jnp.ones((9, 1))),
        ("intensities", jnp.ones((10, 2))),
        ("elements", jnp.zeros((10, 3), dtype=jnp.int32)),
        ("times_us", jnp.zeros(9)),
    ):
        with pytest.raises(ValueError, match="needs"):
            LidarFrame(**(sparse | {name: value}))
