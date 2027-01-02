# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Tests for 3DGUT (unscented transform and rays), camera distortions, rolling shutter, and LiDAR."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from _pallas_helpers import ALL_BACKENDS as _BACKENDS, _backend_env
from splatax import ActivatedGaussians, RenderConfig, ops, render
from splatax.cameras import (
    Cameras,
    FThetaLens,
    FThetaPolynomialType,
    ShutterType,
    SpinningDirection,
    SpinningLidar,
    WindshieldDistortion,
)
from splatax.sensors import in_field_of_view


def _make_scene(N: int = 16) -> tuple[ActivatedGaussians, jax.Array]:
    k1, k2, k3, k4, k5 = jax.random.split(jax.random.key(30), 5)
    means = jax.random.uniform(k1, (N, 3), minval=-0.7, maxval=0.7, dtype=jnp.float32)
    gaussians = ActivatedGaussians(
        means=means.at[:, 2].add(3.5),
        quats=jax.random.normal(k2, (N, 4), dtype=jnp.float32),
        scales=jax.random.uniform(k3, (N, 3), minval=0.08, maxval=0.25, dtype=jnp.float32),
        opacities=jax.random.uniform(k4, (N,), minval=0.3, maxval=0.85, dtype=jnp.float32),
    )
    return gaussians, jax.random.uniform(k5, (N, 3), minval=0.1, maxval=0.9, dtype=jnp.float32)


def _camera(size: int, **lens) -> Cameras:
    K = jnp.array([[32.0, 0.0, size / 2], [0.0, 32.0, size / 2], [0.0, 0.0, 1.0]])
    return Cameras(jnp.eye(4)[None], K[None], size, size, **lens)


@pytest.mark.parametrize("model", ["pinhole", "ortho", "fisheye"])
def test_3dgut_camera_models_and_grads(model):
    gaussians, colors = _make_scene()
    radial = jnp.zeros((1, 4 if model == "fisheye" else 6), dtype=jnp.float32).at[0, 0].set(-0.05)
    cameras = _camera(32, model=model, radial_coeffs=None if model == "ortho" else radial)
    config = RenderConfig(method="3dgut", depth="expected", ray_depth=True, normals=True)

    def loss_fn(gaussians, colors):
        out = render(gaussians, cameras, config, colors=colors)
        return jnp.sum(out.rgb**2) + jnp.sum(out.depth**2) + jnp.sum(out.alpha**2), out

    (loss, out), grads = jax.value_and_grad(loss_fn, argnums=(0, 1), has_aux=True)(
        gaussians, colors
    )
    assert out.rgb.shape == out.normals.shape == (1, 32, 32, 3)
    assert out.depth.shape == out.alpha.shape == (1, 32, 32, 1)
    assert jnp.isfinite(loss) and jnp.any(out.normals)
    assert all(jnp.all(jnp.isfinite(g)) and jnp.any(g) for g in jax.tree.leaves(grads))


def test_3dgut_ftheta_windshield_and_rolling_shutter():
    gaussians, colors = _make_scene(N=12)
    ftheta = FThetaLens(
        reference_poly=FThetaPolynomialType.ANGLE_TO_PIXELDIST,
        pixeldist_to_angle_poly=(0.0, 1.0 / 32.0, 0.0, 0.0, 0.0, 0.0),
        angle_to_pixeldist_poly=(0.0, 32.0, 0.0, 0.0, 0.0, 0.0),
        max_angle=math.pi / 2.0,
        linear_cde=(1.0, 0.0, 0.0),
    )
    windshield = WindshieldDistortion(
        horizontal_poly=jnp.array([0.0, 1.0, 0.0]),
        vertical_poly=jnp.array([0.0, 0.0, 1.0]),
        horizontal_poly_inverse=jnp.array([0.0, 1.0, 0.0]),
        vertical_poly_inverse=jnp.array([0.0, 0.0, 1.0]),
    )
    still = _camera(24, model="ftheta", ftheta=ftheta, windshield=windshield)
    moving = still.replace(
        shutter=ShutterType.ROLLING_TOP_TO_BOTTOM,
        viewmats_end=still.viewmats.at[0, 0, 3].set(0.1),
    )
    config = RenderConfig(method="3dgut")
    images = [render(gaussians, cameras, config, colors=colors).rgb for cameras in (still, moving)]
    assert all(jnp.all(jnp.isfinite(image)) for image in images)
    # The first row is exposed at the start, and the last one when the camera has moved.
    change = jnp.max(jnp.abs(images[1] - images[0]), axis=(0, 2, 3))
    assert jnp.max(images[0]) > 0.1 and change[20] > 4 * change[4]


def test_ut_gradient_stays_finite_near_the_camera_plane():
    """Far off the axis, the distortion polynomial gives coordinates whose squares overflow."""
    means = jnp.array([[0.0, 0.0, 2.0], [3.0, 0.0, 1e-3]])
    quats, scales = jnp.array([[1.0, 0.0, 0.0, 0.0]] * 2), jnp.full((2, 3), 0.05)
    cameras = _camera(32, radial_coeffs=jnp.array([[0.1, -0.05, 0.02, 0.0, 0.0, 0.0]]))

    def loss(viewmats):
        p = ops.project_3dgut(means, quats, scales, cameras.replace(viewmats=viewmats))
        return jnp.sum(p.means2d) + jnp.sum(p.conics)

    with _backend_env("jax"):  # the only backend with gradients of this projection
        assert jnp.all(jnp.isfinite(jax.grad(loss)(cameras.viewmats)))


def _lidar(n_rows: int = 8, n_columns: int = 16) -> SpinningLidar:
    return SpinningLidar.create(
        row_elevations_rad=jnp.linspace(0.3, -0.3, n_rows),
        column_azimuths_rad=jnp.linspace(0.4, -0.4, n_columns),
        row_azimuth_offsets_rad=jnp.zeros(n_rows),
        spinning_direction=SpinningDirection.CLOCKWISE,
    )


@pytest.mark.parametrize("backend", _BACKENDS)
def test_lidar_render_and_grads(backend):
    lidar = _lidar()
    assert lidar.tiling.n_bins_elevation >= 1 and lidar.tiling.n_bins_azimuth >= 1
    viewmats = jnp.eye(4)[None]
    # Gaussians in front of the sensor, which looks along +x, above and below its horizon.
    gaussians = ActivatedGaussians(
        means=jnp.array([[5.0, 0.0, 0.0], [6.0, 0.5, 0.2], [4.5, -0.4, -0.1], [7.0, 0.1, 0.3]]),
        quats=jnp.broadcast_to(jnp.array([0.9, 0.1, -0.2, 0.3]), (4, 4)),
        scales=jnp.broadcast_to(jnp.array([0.45, 0.35, 0.25]), (4, 3)),
        opacities=jnp.full((4,), 0.8),
    )
    colors = jnp.full((4, 3), 0.7)
    config = RenderConfig(method="3dgut", depth="expected", ray_depth=True)

    def loss(gaussians, viewmats, lidar):
        out = render(gaussians, Cameras.from_lidar(viewmats, lidar), config, colors=colors)
        return jnp.sum(out.rgb) + 0.1 * jnp.sum(out.depth * out.alpha), out

    grad = jax.value_and_grad(loss, argnums=(0, 1), has_aux=True)
    with _backend_env(backend):
        (_, out), grads = grad(gaussians, viewmats, lidar)
        # The LiDAR is a pytree, so a compiled function can take it as an argument.
        (_, compiled), compiled_grads = jax.jit(grad)(gaussians, viewmats, lidar)
    assert out.rgb.shape == (1, 8, 16, 3) and out.alpha.shape == (1, 8, 16, 1)
    assert jnp.max(out.alpha) > 0.5
    assert all(jnp.any(g[2]) for g in (grads[0].means, grads[0].opacities[:, None]))
    # The nearest Gaussian is hit in the middle of the scan, about one standard deviation closer.
    assert 4.0 < out.depth[0, 4, 8, 0] < 7.0
    np.testing.assert_allclose(compiled.rgb, out.rgb, atol=1e-5)
    np.testing.assert_allclose(compiled.depth, out.depth, atol=1e-4)
    for a, b in zip(jax.tree.leaves(grads), jax.tree.leaves(compiled_grads), strict=True):
        assert jnp.all(jnp.isfinite(a)) and jnp.any(a)
        np.testing.assert_allclose(b, a, rtol=1e-3, atol=1e-3 * jnp.abs(a).max())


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
            lidar = SpinningLidar.create(
                row_elevations_rad=np.deg2rad(np.linspace(10.0, -20.0, 8)),
                column_azimuths_rad=azimuths,
                row_azimuth_offsets_rad=offsets,
                spinning_direction=direction,
                n_bins_elevation=4,
                max_rays_per_tile=16,
            )
            # Distance of every ray from the start of the view, without any wrapping.
            rel = sign * (azimuths[None, :] + offsets[:, None])
            rel -= rel.min()
            assert lidar.fov_horiz_rad.span == pytest.approx(rel.max(), abs=1e-5)
            rows, columns = np.divmod(np.arange(8 * 32), 32)
            assert np.all(in_field_of_view(lidar.element_angles(rows, columns), lidar))

            tiling = lidar.tiling
            n_tiles = tiling.n_bins_azimuth
            tile = np.repeat(np.arange(4 * n_tiles) % n_tiles, tiling.tiles_pack_info[:, 1])
            column, row = np.asarray(tiling.tiles_to_elements_map).T
            position = rel[row, column] / rel.max() * n_tiles
            assert np.all((tile - 1e-4 <= position) & (position <= tile + 1 + 1e-4)), start


@pytest.mark.gpu
@pytest.mark.pallas
@pytest.mark.parametrize(
    "shutter",
    [
        ShutterType.ROLLING_TOP_TO_BOTTOM,
        ShutterType.ROLLING_LEFT_TO_RIGHT,
        ShutterType.ROLLING_BOTTOM_TO_TOP,
        ShutterType.ROLLING_RIGHT_TO_LEFT,
    ],
)
def test_3dgut_pallas_ftheta_pixeldist_ortho_windshield_and_shutters(shutter):
    """Pallas UT projection matches Pure JAX on FTheta pixeldist-Newton, ortho/fisheye windshield, and all rolling shutters."""
    gaussians, _ = _make_scene(N=20)
    windshield = WindshieldDistortion(
        horizontal_poly=jnp.array([0.0, 1.0, 0.02]),
        vertical_poly=jnp.array([0.0, 0.0, 1.0]),
        horizontal_poly_inverse=jnp.array([0.0, 1.0, -0.02]),
        vertical_poly_inverse=jnp.array([0.0, 0.0, 1.0]),
    )
    ftheta_pix = FThetaLens(
        reference_poly=FThetaPolynomialType.PIXELDIST_TO_ANGLE,
        pixeldist_to_angle_poly=(0.0, 1.0 / 32.0, 0.0, 1e-6, 0.0, 0.0),
        angle_to_pixeldist_poly=(0.0, 32.0, 0.0, -32.0e-6, 0.0, 0.0),
        max_angle=math.pi / 2.0,
        linear_cde=(1.0, 0.01, -0.01),
    )
    base = _camera(32)
    vm_end = base.viewmats.at[0, 0, 3].set(0.08)
    cam_variants = [
        _camera(
            32,
            model="ftheta",
            ftheta=ftheta_pix,
            windshield=windshield,
            shutter=shutter,
            viewmats_end=vm_end,
        ),
    ]
    if shutter == ShutterType.ROLLING_TOP_TO_BOTTOM:
        cam_variants.extend(
            [
                _camera(32, model="pinhole", windshield=windshield),
                _camera(
                    32,
                    model="pinhole",
                    radial_coeffs=jnp.array([[-0.04, 0.01, 0.0, 0.0, 0.0, 0.0]], dtype=jnp.float32),
                    windshield=windshield,
                ),
                _camera(32, model="ortho", windshield=windshield),
                _camera(
                    32,
                    model="fisheye",
                    radial_coeffs=jnp.array([[-0.04, 0.01, 0.0, 0.0]], dtype=jnp.float32),
                    windshield=windshield,
                ),
            ]
        )

    for cams in cam_variants:
        with _backend_env("jax"):
            ref = ops.project_3dgut(
                gaussians.means,
                gaussians.quats,
                gaussians.scales,
                cams,
                opacities=gaussians.opacities,
            )
        with _backend_env("pallas"):
            got = ops.project_3dgut(
                gaussians.means,
                gaussians.quats,
                gaussians.scales,
                cams,
                opacities=gaussians.opacities,
            )
        vis = np.asarray(jnp.all(ref.radii > 0, axis=-1))
        assert vis.any()
        np.testing.assert_array_equal(np.asarray(got.radii), np.asarray(ref.radii))
        np.testing.assert_allclose(
            np.asarray(got.means2d)[vis], np.asarray(ref.means2d)[vis], rtol=1e-4, atol=2e-3
        )
        np.testing.assert_allclose(
            np.asarray(got.conics)[vis], np.asarray(ref.conics)[vis], rtol=2e-3, atol=1e-4
        )
