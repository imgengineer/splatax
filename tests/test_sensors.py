# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for splatax.sensors (cameras, distortions, rolling shutter, Jacobians, LiDAR, frames)."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import pytest

import splatax.sensors as SF
from splatax.sensors import (
    BivariateWindshieldDistortion,
    DynamicPose,
    FThetaProjection,
    NoExternalDistortion,
    OpenCVFisheyeProjection,
    OpenCVPinholeProjection,
    Pose,
    ReferencePolynomial,
    RowOffsetStructuredSpinningLidarProjection,
    ShutterType,
    SpinningDirection,
    from_components,
)
from splatax.sensors._camera_model import CameraModel
from splatax.sensors._image_frame import ImageFrame
from splatax.sensors._lidar_frame import LidarFrame
from splatax.sensors._lidar_model import LidarModel


def _identity_pose() -> Pose:
    return Pose(
        translation=jnp.zeros((3,), dtype=jnp.float32),
        rotation=jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
    )


def test_opencv_pinhole_roundtrip_jacobians_shutter_and_transform():
    proj = OpenCVPinholeProjection(
        focal_length=jnp.array([500.0, 500.0], dtype=jnp.float32),
        principal_point=jnp.array([320.0, 240.0], dtype=jnp.float32),
        radial_coeffs=jnp.array([-0.05, 0.01, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        tangential_coeffs=jnp.array([0.001, -0.001], dtype=jnp.float32),
        thin_prism_coeffs=jnp.zeros((4,), dtype=jnp.float32),
        resolution=(640, 480),
    )
    cam = CameraModel(
        projection=proj,
        external_distortion=NoExternalDistortion(),
        resolution=(640, 480),
        shutter_type=ShutterType.ROLLING_TOP_TO_BOTTOM,
    )

    rays = jnp.array([[0.0, 0.0, 1.0], [0.2, -0.1, 1.0], [-0.15, 0.12, 1.0]], dtype=jnp.float32)
    rays = rays / jnp.linalg.norm(rays, axis=-1, keepdims=True)
    res = cam.camera_rays_to_image_points(rays, return_jacobians=True)
    assert res.image_points.shape == (3, 2)
    assert bool(jnp.all(res.valid_flag))
    assert res.jacobians is not None and res.jacobians.shape == (3, 2, 3)

    # Backproject roundtrip
    rays_rt = cam.image_points_to_camera_rays(res.image_points)
    assert jnp.allclose(rays_rt, rays, atol=1e-4)

    # World points projection with rolling shutter
    p0 = _identity_pose()
    p1 = Pose(
        translation=jnp.array([0.1, 0.0, 0.0], dtype=jnp.float32),
        rotation=jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
    )
    dyn = DynamicPose(start_pose=p0, end_pose=p1)
    world_pts = jnp.array([[0.0, 0.0, 5.0], [0.5, -0.3, 4.0], [0.0, 0.0, -2.0]], dtype=jnp.float32)

    proj_sh = cam.world_points_to_image_points_shutter_pose(
        world_pts,
        dyn,
        start_timestamp_us=1000,
        end_timestamp_us=2000,
        return_T_sensor_world=True,
        return_valid_flag=True,
        return_valid_indices=True,
        return_timestamps=True,
    )
    assert proj_sh.image_points.shape == (2, 2)  # 3rd point is behind camera
    assert proj_sh.T_sensor_world.shape == (2, 4, 4)
    assert proj_sh.valid_indices.shape == (2,)
    assert proj_sh.timestamps_us.shape == (2,)

    # World rays roundtrip
    wr = cam.image_points_to_world_rays_shutter_pose(
        proj_sh.image_points,
        dyn,
        start_timestamp_us=1000,
        end_timestamp_us=2000,
        return_T_sensor_world=True,
        return_timestamps=True,
    )
    assert wr.world_rays.shape == (2, 6)

    start = 1_700_000_000_000_000
    rows = jnp.array([[320.5, 0.5], [320.5, 479.5]])
    with jax.enable_x64(True):
        stamps = cam.image_points_to_world_rays_shutter_pose(
            rows,
            dyn,
            start_timestamp_us=start,
            end_timestamp_us=start + 10000,
            return_timestamps=True,
        ).timestamps_us
        assert stamps.tolist() == [start, start + 10000]
    with jax.enable_x64(False), pytest.raises(ValueError, match="x64"):
        cam.image_points_to_world_rays_shutter_pose(
            rows,
            dyn,
            start_timestamp_us=start,
            end_timestamp_us=start + 10000,
            return_timestamps=True,
        )

    # Transform (half scale)
    cam_half = cam.transform(0.5)
    assert cam_half.resolution == (320, 240)
    assert jnp.allclose(cam_half.projection.focal_length, proj.focal_length * 0.5)

    # ImageFrame
    frame = ImageFrame(
        frame_id="cam0",
        camera_model=cam,
        pose=dyn,
        timestamp_start_us=1000,
        timestamp_end_us=2000,
        image=jnp.zeros((480, 640, 3), dtype=jnp.float32),
    )
    assert frame.is_rolling_shutter and frame.frame_duration_us == 1000
    assert (frame.height, frame.width, frame.channels) == (480, 640, 3)


def test_ftheta_fisheye_and_windshield_distortion_roundtrip_and_grads():
    # FTheta projection (FORWARD ref) + identity windshield
    ft = FThetaProjection(
        principal_point=jnp.array([160.0, 120.0], dtype=jnp.float32),
        fw_poly=jnp.array([0.0, 200.0, 0.0, 5.0, 0.0, 0.0], dtype=jnp.float32),
        bw_poly=jnp.array([0.0, 1.0 / 200.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        A=jnp.array([1.0, 0.0, 0.0, 1.0], dtype=jnp.float32),
        resolution=(320, 240),
        reference_polynomial=ReferencePolynomial.FORWARD,
        fw_poly_degree=3,
        bw_poly_degree=1,
        newton_iterations=5,
        max_angle=math.pi / 2.0,
    )
    assert jnp.allclose(ft.Ainv, jnp.array([1.0, 0.0, 0.0, 1.0]), atol=1e-6)
    ft_scaled = ft.transform((0.5, 0.5), (0.0, 0.0), (160, 120))
    assert ft_scaled.resolution == (160, 120)

    ws = from_components(
        h_poly=jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32),
        v_poly=jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32),
        h_poly_inv=jnp.array([0.0, 1.0, 0.0], dtype=jnp.float32),
        v_poly_inv=jnp.array([0.0, 0.0, 1.0], dtype=jnp.float32),
        reference_polynomial=ReferencePolynomial.FORWARD,
    )
    assert isinstance(ws, BivariateWindshieldDistortion)
    assert ws.distortion_coeffs.shape == (42,)

    rays = jnp.array([[0.1, -0.1, 1.0], [-0.2, 0.15, 1.0]], dtype=jnp.float32)
    rays = rays / jnp.linalg.norm(rays, axis=-1, keepdims=True)
    ft_res = SF.camera_rays_to_image_points(rays, ft, ws)
    assert bool(jnp.all(ft_res.valid_flag))
    rays_rt = SF.image_points_to_camera_rays(ft_res.image_points, ft, ws)
    assert jnp.allclose(rays_rt, rays, atol=1e-4)

    # OpenCV Fisheye
    fe = OpenCVFisheyeProjection(
        principal_point=jnp.array([160.0, 120.0], dtype=jnp.float32),
        focal_length=jnp.array([180.0, 180.0], dtype=jnp.float32),
        forward_poly=jnp.array([0.02, -0.005, 0.0, 0.0], dtype=jnp.float32),
        approx_backward_factor=jnp.array([1.0], dtype=jnp.float32),
        resolution=(320, 240),
        newton_iterations=8,
    )
    fe_res = SF.camera_rays_to_image_points(rays, fe, NoExternalDistortion())
    fe_rt = SF.image_points_to_camera_rays(fe_res.image_points, fe, NoExternalDistortion())
    assert jnp.allclose(fe_rt, rays, atol=1e-4)
    fe_t = fe.transform((0.5, 0.5), (0.0, 0.0), (160, 120))
    assert fe_t.resolution == (160, 120)

    # Autodiff through FTheta + windshield
    g_rays = jax.grad(
        lambda r: jnp.sum(SF.camera_rays_to_image_points(r, ft, ws).image_points ** 2)
    )(rays)
    assert jnp.all(jnp.isfinite(g_rays))


@pytest.mark.parametrize("reference", list(ReferencePolynomial))
def test_ftheta_projection_close_to_the_principal_point(reference):
    ft = FThetaProjection(
        principal_point=jnp.array([160.0, 120.0], dtype=jnp.float32),
        fw_poly=jnp.array([0.0, 200.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        bw_poly=jnp.array([0.0, 1.0 / 200.0, 0.0, 0.0, 0.0, 0.0], dtype=jnp.float32),
        A=jnp.array([1.0, 0.0, 0.0, 1.0], dtype=jnp.float32),
        resolution=(320, 240),
        reference_polynomial=reference,
    )

    def project(rays):
        return SF.camera_rays_to_image_points(rays, ft, NoExternalDistortion()).image_points

    # 0, 0.04, 0.14 and 1 pixels from the principal point, where the angle is close to |xy| / z.
    rays = jnp.array([[0, 0, 2], [4e-4, 0, 2], [1e-3, -1e-3, 2], [0, 1e-2, 2]], dtype=jnp.float32)
    offsets = project(rays) - ft.principal_point
    assert jnp.allclose(offsets, 100.0 * rays[:, :2], atol=1e-3)
    grads = jax.grad(lambda r: jnp.sum(project(r)))(rays)
    assert jnp.all(grads[0] == 0.0)  # the image point is constant on the axis
    assert jnp.allclose(grads[1:, :2], 100.0, rtol=1e-3)


def test_lidar_angles_have_no_gradient_on_the_axis():
    # The azimuth is undefined on the z axis, and next to it only round-off decides about it.
    rays = jnp.array([[0, 0, 5], [0, 0, -1], [0, 0, 0], [1e-6, 0, 5], [3, 4, 0]], dtype=jnp.float32)

    def angles(r):
        return SF.sensor_rays_to_sensor_angles(r).sensor_angles

    expected = [[math.pi / 2, 0], [-math.pi / 2, 0], [0, 0], [math.pi / 2, 0], [0, 0.9272952]]
    assert jnp.allclose(angles(rays), jnp.array(expected), atol=1e-6)
    grads = jax.grad(lambda r: jnp.sum(angles(r)))(rays)
    assert jnp.all(grads[:4] == 0.0)
    assert jnp.allclose(grads[4], jnp.array([-4 / 25, 3 / 25, 1 / 5]), atol=1e-6)


def test_lidar_model_and_frames():
    row_elev = jnp.linspace(0.25, -0.25, 8, dtype=jnp.float32)
    col_az = jnp.linspace(0.5, -0.5, 16, dtype=jnp.float32)
    proj = RowOffsetStructuredSpinningLidarProjection(
        row_elevations_rad=row_elev,
        column_azimuths_rad=col_az,
        row_azimuth_offsets_rad=jnp.zeros((0,), dtype=jnp.float32),
        fov_vert_start_rad=0.25,
        fov_vert_span_rad=0.5,
        fov_horiz_start_rad=0.5,
        fov_horiz_span_rad=1.0,
        spinning_direction=SpinningDirection.CLOCKWISE,
        has_row_offsets=False,
    )
    lidar = LidarModel(proj)
    assert (lidar.n_rows, lidar.n_columns, lidar.n_elements) == (8, 16, 128)

    dyn = DynamicPose.from_static_pose(_identity_pose())
    rays_ret = lidar.elements_to_world_rays_shutter_pose(
        None, dyn, start_timestamp_us=0, end_timestamp_us=100_000, return_timestamps=True
    )
    assert rays_ret.world_rays.shape == (128, 6)
    assert rays_ret.timestamps_us.shape == (128,)

    # As in gsplat, elements outside the 8 x 16 table get a zero ray, the identity, and the start time
    end = Pose(translation=jnp.array([4.0, 0.0, 0.0]), rotation=_identity_pose().rotation)
    moving = DynamicPose(start_pose=Pose(end.translation / 2, end.rotation), end_pose=end)
    options = {"start_timestamp_us": 1_000, "end_timestamp_us": 101_000}
    options |= {"return_T_sensor_world": True, "return_timestamps": True}
    table = lidar.elements_to_world_rays_shutter_pose(None, moving, **options)
    elements = jnp.array([[1, 2], [-1, 2], [8, 3], [0, 16]], dtype=jnp.int32)
    some = lidar.elements_to_world_rays_shutter_pose(elements, moving, **options)
    for name, outside in (
        ("world_rays", jnp.zeros(6)),
        ("T_sensor_world", jnp.eye(4)),
        ("timestamps_us", 1_000),
    ):
        got = getattr(some, name)
        assert jnp.array_equal(got[0], getattr(table, name)[1 * 16 + 2])
        assert jnp.all(got[1:] == outside)

    # Inverse-project points along generated rays back to sensor angles
    world_pts = rays_ret.world_rays[:16, :3] + rays_ret.world_rays[:16, 3:] * 10.0
    inv_ret = lidar.world_points_to_sensor_angles_shutter_pose(
        world_pts, dyn, return_valid_flag=True, return_T_sensor_world=True
    )
    assert bool(jnp.all(inv_ret.valid_flag))
    assert inv_ret.sensor_angles.shape == (16, 2)
    assert inv_ret.T_sensor_world.shape == (16, 4, 4)

    # Dense and sparse LidarFrame
    dense_frame = LidarFrame(
        frame_id="l_dense",
        lidar_model=lidar,
        pose=dyn,
        timestamp_start_us=0,
        timestamp_end_us=100_000,
        distance_m=jnp.ones((8, 16, 2), dtype=jnp.float32),
        intensity=jnp.ones((8, 16, 2), dtype=jnp.float32),
    )
    assert dense_frame.is_dense and dense_frame.n_points == 128 and dense_frame.max_returns == 2

    sparse_frame = LidarFrame(
        frame_id="l_sparse",
        lidar_model=lidar,
        pose=dyn,
        timestamp_start_us=0,
        timestamp_end_us=100_000,
        distance_m=jnp.ones((10, 1), dtype=jnp.float32),
        intensity=jnp.ones((10, 1), dtype=jnp.float32),
        model_element=jnp.zeros((10, 2), dtype=jnp.int32),
        optional_properties={"elongation": jnp.zeros((10, 1), dtype=jnp.float32)},
    )
    assert sparse_frame.is_sparse and sparse_frame.n_points == 10
    assert "elongation" in sparse_frame.optional_properties


def test_lidar_fov_tolerance_at_azimuth_start():
    tol = 2.0 * 4.0 * float(jnp.finfo(jnp.float32).eps)  # default fov_eps_factor of 4
    dyn = DynamicPose.from_static_pose(_identity_pose())
    rows, cols = jnp.meshgrid(jnp.arange(8), jnp.arange(16), indexing="ij")
    elements = jnp.stack([rows.ravel(), cols.ravel()], axis=-1).astype(jnp.int32)
    for direction, h_start in (
        (SpinningDirection.CLOCKWISE, 0.5),
        (SpinningDirection.COUNTERCLOCKWISE, -0.5),
    ):
        sgn = 1.0 if direction == SpinningDirection.COUNTERCLOCKWISE else -1.0
        proj = RowOffsetStructuredSpinningLidarProjection(
            row_elevations_rad=jnp.linspace(0.25, -0.25, 8, dtype=jnp.float32),
            column_azimuths_rad=jnp.linspace(h_start, h_start + sgn, 16, dtype=jnp.float32),
            row_azimuth_offsets_rad=jnp.zeros((0,), dtype=jnp.float32),
            fov_vert_start_rad=0.25,
            fov_vert_span_rad=0.5,
            fov_horiz_start_rad=h_start,
            fov_horiz_span_rad=1.0,
            spinning_direction=direction,
            has_row_offsets=False,
        )
        lidar = LidarModel(proj)
        # Round-off in the angle -> ray -> angle round trip used to place the first column just
        # before the azimuth start, where the model rejected it.
        rays = lidar.elements_to_sensor_rays(elements)
        fwd = lidar.sensor_rays_to_sensor_angles(rays, return_valid_flag=True)
        assert bool(jnp.all(fwd.valid_flag))
        # The model and the inverse projection accept the same angles.
        world = lidar.elements_to_world_rays_shutter_pose(elements, dyn).world_rays
        points = world[:, :3] + world[:, 3:] * 10.0
        inv = lidar.world_points_to_sensor_angles_shutter_pose(
            points, dyn, return_valid_flag=True, return_all_projections=True
        )
        assert bool(jnp.all(inv.valid_flag))
        assert bool(jnp.all(lidar.valid_sensor_angles(inv.sensor_angles)))
        # Within the tolerance before the start an azimuth is inside the field of view, and
        # well before it outside.
        before = jnp.array(
            [[0.0, h_start - sgn * 0.5 * tol], [0.0, h_start - sgn * 1e-3]], dtype=jnp.float32
        )
        assert lidar.valid_sensor_angles(before).tolist() == [True, False]
