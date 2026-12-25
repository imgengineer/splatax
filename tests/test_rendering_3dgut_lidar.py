# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for 3DGUT (Unscented Transform + Eval3D), camera distortions, rolling shutter, and LiDAR."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import _backend_env
from splatax._src.cameras import (
    BivariateWindshieldModelParameters,
    ExternalDistortionReferencePolynomial,
    FThetaCameraDistortionParameters,
    FThetaPolynomialType,
    RollingShutterType,
    UnscentedTransformParameters,
)
from splatax._src.lidar import (
    RowOffsetStructuredSpinningLidarModelParameters,
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
    compute_angles_to_columns_map as compute_lidar_angles_to_columns_map,
    compute_tiling as compute_lidar_tiling,
    sensor_angles_to_rays,
)
from splatax._src.ops.projection import project_3dgut
from splatax._src.rendering.gaussians_3d import rasterization


def _make_ut_scene(N: int = 16):
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(30), 5)
    means = jax.random.uniform(k1, (N, 3), minval=-0.7, maxval=0.7, dtype=jnp.float32)
    means = means.at[:, 2].add(3.5)
    quats = jax.random.normal(k2, (N, 4), dtype=jnp.float32)
    quats = quats / jnp.linalg.norm(quats, axis=-1, keepdims=True)
    scales = jax.random.uniform(k3, (N, 3), minval=0.08, maxval=0.25, dtype=jnp.float32)
    opacities = jax.random.uniform(k4, (N,), minval=0.3, maxval=0.85, dtype=jnp.float32)
    colors = jax.random.uniform(k5, (N, 3), minval=0.1, maxval=0.9, dtype=jnp.float32)
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.array([[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]], dtype=jnp.float32)
    return means, quats, scales, opacities, colors, viewmats, Ks


@pytest.mark.parametrize("camera_model", ["pinhole", "ortho", "fisheye"])
def test_3dgut_camera_models_and_grads(camera_model):
    means, quats, scales, opacities, colors, viewmats, Ks = _make_ut_scene()
    width, height = 32, 32
    radial = jnp.zeros((1, 4 if camera_model == "fisheye" else 6), dtype=jnp.float32)
    radial = radial.at[0, 0].set(-0.05)

    def loss_fn(m, q, s, o, c):
        renders, alphas, meta = rasterization(
            means=m,
            quats=q,
            scales=s,
            opacities=o,
            colors=c,
            viewmats=viewmats,
            Ks=Ks,
            width=width,
            height=height,
            packed=False,
            with_ut=True,
            with_eval3d=True,
            camera_model=camera_model,
            radial_coeffs=radial if camera_model != "ortho" else None,
            render_mode="RGB-Ed",
            return_normals=True,
            ut_params=UnscentedTransformParameters(),
        )
        return jnp.sum(renders**2) + jnp.sum(alphas**2), (renders, alphas, meta)

    (loss, (renders, alphas, meta)), grads = jax.value_and_grad(
        loss_fn, argnums=(0, 1, 2, 3, 4), has_aux=True
    )(means, quats, scales, opacities, colors)
    assert renders.shape == (1, height, width, 4)
    assert alphas.shape == (1, height, width, 1)
    assert "normals" in meta and meta["normals"].shape == (1, height, width, 3)
    assert jnp.isfinite(loss)
    assert all(jnp.all(jnp.isfinite(g)) for g in grads)


def test_3dgut_ftheta_windshield_and_rolling_shutter():
    means, quats, scales, opacities, colors, viewmats, Ks = _make_ut_scene(N=12)
    width, height = 24, 24

    ftheta = FThetaCameraDistortionParameters(
        reference_poly=FThetaPolynomialType.ANGLE_TO_PIXELDIST,
        pixeldist_to_angle_poly=(0.0, 1.0 / 32.0, 0.0, 0.0, 0.0, 0.0),
        angle_to_pixeldist_poly=(0.0, 32.0, 0.0, 0.0, 0.0, 0.0),
        max_angle=math.pi / 2.0,
        linear_cde=(1.0, 0.0, 0.0),
    )
    windshield = BivariateWindshieldModelParameters(
        horizontal_poly=(0.0, 1.0, 0.0),
        vertical_poly=(0.0, 0.0, 1.0),
        horizontal_poly_inverse=(0.0, 1.0, 0.0),
        vertical_poly_inverse=(0.0, 0.0, 1.0),
    )
    viewmats_rs = viewmats.at[0, 0, 3].set(0.1)

    renders, alphas, _ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        viewmats_rs=viewmats_rs,
        Ks=Ks,
        width=width,
        height=height,
        packed=False,
        with_ut=True,
        with_eval3d=True,
        camera_model="ftheta",
        ftheta_coeffs=ftheta,
        external_distortion_coeffs=windshield,
        rolling_shutter=RollingShutterType.ROLLING_TOP_TO_BOTTOM,
    )
    assert renders.shape == (1, height, width, 3)
    assert alphas.shape == (1, height, width, 1)
    assert jnp.all(jnp.isfinite(renders))


@pytest.mark.parametrize(
    "backend",
    [
        "jax",
        pytest.param("cute", marks=[pytest.mark.gpu, pytest.mark.cute]),
        pytest.param("pallas", marks=[pytest.mark.gpu, pytest.mark.pallas]),
    ],
)
def test_windshield_reference_does_not_change_the_image(backend):
    """As in gsplat, the forward polynomials distort the rays, whichever pair is the reference."""
    means, quats, scales, opacities, colors, viewmats, Ks = _make_ut_scene(N=12)

    def render(reference):
        windshield = BivariateWindshieldModelParameters(
            horizontal_poly=(0.05, 1.1, 0.0),
            vertical_poly=(0.0, 0.0, 0.9),
            horizontal_poly_inverse=(-0.05 / 1.1, 1 / 1.1, 0.0),
            vertical_poly_inverse=(0.0, 0.0, 1 / 0.9),
            reference_poly=reference,
        )
        return rasterization(
            means,
            quats,
            scales,
            opacities,
            colors,
            viewmats,
            Ks,
            24,
            24,
            packed=False,
            with_ut=True,
            with_eval3d=True,
            external_distortion_coeffs=windshield,
        )[0]

    with _backend_env(backend):
        forward, backward = map(render, ExternalDistortionReferencePolynomial)
    assert jnp.max(forward) > 0.1
    np.testing.assert_array_equal(forward, backward)


def test_ut_gradient_stays_finite_near_the_camera_plane():
    """Far off the axis, the distortion polynomial gives coordinates whose squares overflow."""
    means = jnp.array([[0.0, 0.0, 2.0], [3.0, 0.0, 1e-3]])
    Ks = jnp.array([[[32.0, 0.0, 16.0], [0.0, 32.0, 16.0], [0.0, 0.0, 1.0]]])
    radial = jnp.array([[0.1, -0.05, 0.02, 0.0, 0.0, 0.0]])

    def loss(viewmats):
        _, means2d, _, conics, _ = project_3dgut(
            means,
            jnp.array([[1.0, 0.0, 0.0, 0.0]] * 2),
            jnp.full((2, 3), 0.05),
            None,
            viewmats,
            Ks,
            32,
            32,
            radial_coeffs=radial,
        )
        return jnp.sum(means2d) + jnp.sum(conics)

    with _backend_env("jax"):  # the only backend with gradients of this projection
        assert jnp.all(jnp.isfinite(jax.grad(loss)(jnp.eye(4)[None])))


def test_lidar_tiling_isect_and_eval3d_render():
    n_rows, n_cols = 8, 16
    row_elev = jnp.linspace(0.3, -0.3, n_rows, dtype=jnp.float32)
    col_az = jnp.linspace(0.4, -0.4, n_cols, dtype=jnp.float32)
    lidar_params = RowOffsetStructuredSpinningLidarModelParameters(
        row_elevations_rad=row_elev,
        column_azimuths_rad=col_az,
        row_azimuth_offsets_rad=jnp.zeros((n_rows,), dtype=jnp.float32),
        spinning_direction=SpinningDirection.CLOCKWISE,
        spinning_frequency_hz=10.0,
    )
    a2c = compute_lidar_angles_to_columns_map(lidar_params)
    tiling = compute_lidar_tiling(lidar_params)
    ext = RowOffsetStructuredSpinningLidarModelParametersExt(
        params=lidar_params,
        angles_to_columns_map=a2c,
        tiling=tiling,
    )
    assert tiling.n_bins_elevation >= 1 and tiling.n_bins_azimuth >= 1

    # Put Gaussians in front of +X LiDAR sensor frame
    means = jnp.array(
        [[5.0, 0.0, 0.0], [6.0, 0.5, 0.2], [4.5, -0.4, -0.1], [7.0, 0.1, 0.3]],
        dtype=jnp.float32,
    )
    quats = jnp.broadcast_to(jnp.array([1.0, 0.0, 0.0, 0.0], dtype=jnp.float32), (4, 4))
    scales = jnp.full((4, 3), 0.35, dtype=jnp.float32)
    opacities = jnp.full((4,), 0.8, dtype=jnp.float32)
    colors = jnp.ones((4, 3), dtype=jnp.float32) * 0.7
    viewmats = jnp.eye(4, dtype=jnp.float32)[None]
    Ks = jnp.eye(3, dtype=jnp.float32)[None]

    renders, alphas, _ = rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=n_cols,
        height=n_rows,
        packed=False,
        with_ut=True,
        with_eval3d=True,
        camera_model="lidar",
        lidar_coeffs=ext,
        render_mode="RGB-Ed",
    )
    assert renders.shape == (1, n_rows, n_cols, 4)
    assert alphas.shape == (1, n_rows, n_cols, 1)
    assert jnp.all(jnp.isfinite(renders))
    assert float(jnp.max(alphas)) > 0.0


@pytest.mark.parametrize("clockwise", [False, True])
def test_lidar_partial_view_keeps_every_ray_in_its_azimuth_tile(clockwise):
    """Also when the row offsets put the first column on both sides of +-180 degrees."""
    rng = np.random.default_rng(0)
    sign = -1.0 if clockwise else 1.0
    direction = SpinningDirection.CLOCKWISE if clockwise else SpinningDirection.COUNTER_CLOCKWISE
    for start in (179.5, -179.5, 180.0, *rng.uniform(-180.0, 180.0, 20)):
        for max_offset in (0.0, 2.0):
            azimuths = np.deg2rad(start + sign * np.linspace(0.0, 120.0, 32))
            offsets = np.deg2rad(rng.uniform(-max_offset, max_offset, 8))
            params = RowOffsetStructuredSpinningLidarModelParameters(
                row_elevations_rad=np.deg2rad(np.linspace(10.0, -20.0, 8)),
                column_azimuths_rad=azimuths,
                row_azimuth_offsets_rad=offsets,
                spinning_frequency_hz=10.0,
                spinning_direction=direction,
            )
            # Distance of every ray from the start of the view, without any wrapping.
            rel = sign * (azimuths[None, :] + offsets[:, None])
            rel -= rel.min()
            assert params.fov_horiz_rad.span == pytest.approx(rel.max(), abs=1e-5)
            angles = params.elements_to_sensor_angles(params.create_elements())
            assert np.all(sensor_angles_to_rays(angles, params).valid)

            tiling = compute_lidar_tiling(params, n_bins_elevation=4, max_pts_per_tile=16)
            n_tiles = tiling.n_bins_azimuth
            tile = np.repeat(np.arange(4 * n_tiles) % n_tiles, tiling.tiles_pack_info[:, 1])
            column, row = np.asarray(tiling.tiles_to_elements_map).T
            position = rel[row, column] / rel.max() * n_tiles
            assert np.all((tile - 1e-4 <= position) & (position <= tile + 1 + 1e-4)), start
