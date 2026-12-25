# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Covariances, projection and colors of Gaussians."""

from __future__ import annotations

from typing import Literal, NamedTuple

import jax.numpy as jnp
from jax import Array

from .._src import ops
from .._src.cameras import Cameras, UnscentedTransform
from .._src.numerics import _quat_scale_to_covar_preci
from .._src.pure_jax.projection import _proj, _world_to_cam


class Projection3D(NamedTuple):
    """3D Gaussians projected to images. All arrays are zero for Gaussians that are not visible.

    Attributes:
        means2d: Projected means in pixels, ``(..., C, N, 2)``. For a LiDAR, azimuth and
            elevation in radians times ``1024``.
        radii: ``int32`` half extents in pixels, ``(..., C, N, 2)``. A Gaussian is visible if both
            are positive.
        depths: Depths, ``(..., C, N)``.
        conics: Upper triangles ``(xx, xy, yy)`` of the inverse 2D covariances,
            ``(..., C, N, 3)``.
        compensations: Factors of the opacities for antialiasing, ``(..., C, N)``, or ``None``.
    """

    means2d: Array
    radii: Array
    depths: Array
    conics: Array
    compensations: Array | None


class Projection2D(NamedTuple):
    """Flat Gaussians projected to images. All arrays are zero for those that are not visible.

    Attributes:
        means2d: Projected means in pixels, ``(..., C, N, 2)``.
        radii: ``int32`` half extents in pixels, ``(..., C, N, 2)``. A Gaussian is visible if both
            are positive.
        depths: Depths, ``(..., C, N)``.
        ray_transforms: Transforms from pixels to the planes of the Gaussians: ``K`` times the
            matrix of the two scaled tangents and the mean in camera space, ``(..., C, N, 3, 3)``.
        normals: Normals in camera space that point to the camera, ``(..., C, N, 3)``.
    """

    means2d: Array
    radii: Array
    depths: Array
    ray_transforms: Array
    normals: Array


def covariances(
    quats: Array, scales: Array, *, inverse: bool = False, upper_triangle: bool = False
) -> Array:
    """Covariances ``R S^2 R^T`` of Gaussians.

    Args:
        quats: Rotations as ``(w, x, y, z)`` quaternions of any length, ``(..., 4)``.
        scales: Standard deviations along the principal axes, ``(..., 3)``.
        inverse: Whether to return the precisions ``R S^-2 R^T`` instead.
        upper_triangle: Whether to return ``(xx, xy, xz, yy, yz, zz)`` of each matrix.

    Returns:
        Matrices ``(..., 3, 3)``, or their upper triangles ``(..., 6)``.
    """
    covariance, precision = _quat_scale_to_covar_preci(
        jnp.asarray(quats), jnp.asarray(scales), not inverse, inverse, upper_triangle
    )
    result = precision if inverse else covariance
    assert result is not None
    return result


def world_to_camera(means: Array, covariances: Array, cameras: Cameras) -> tuple[Array, Array]:
    """Means and covariances in the coordinates of each camera.

    Args:
        means: Means in world space, ``(..., N, 3)``.
        covariances: Covariances in world space, ``(..., N, 3, 3)``.
        cameras: Cameras, of which only ``viewmats`` are used.

    Returns:
        Means ``(..., C, N, 3)`` and covariances ``(..., C, N, 3, 3)``.
    """
    return _world_to_cam(
        jnp.asarray(means), jnp.asarray(covariances), jnp.asarray(cameras.viewmats)
    )


def project_covariances(means: Array, covariances: Array, cameras: Cameras) -> tuple[Array, Array]:
    """Means and covariances in the image, with the camera linearized at each mean.

    For pinhole cameras, the linearization uses the closest point within 1.15 times the image if
    the mean is outside.

    Args:
        means: Means in camera space, ``(..., C, N, 3)``.
        covariances: Covariances in camera space, ``(..., C, N, 3, 3)``.
        cameras: ``"pinhole"``, ``"ortho"`` or ``"fisheye"`` cameras. Distortion is not applied.

    Returns:
        Means ``(..., C, N, 2)`` in pixels and covariances ``(..., C, N, 2, 2)``.
    """
    return _proj(
        jnp.asarray(means),
        jnp.asarray(covariances),
        jnp.asarray(cameras.Ks),
        cameras.width,
        cameras.height,
        camera_model=cameras.model,
    )


def spherical_harmonics(
    coeffs: Array | tuple[Array, Array],
    means: Array,
    cameras: Cameras,
    *,
    sh_degree: int | None = None,
    mask: Array | None = None,
    rgb: bool = False,
) -> Array:
    """Evaluate spherical harmonics in the directions from the cameras to the Gaussians.

    Args:
        coeffs: Coefficients with ``D`` channels, ``(..., N, K, D)``, or the tuple ``(sh0, shN)``
            of those of degree 0, ``(..., N, 1, D)``, and of the higher ones,
            ``(..., N, K - 1, D)``.
        means: Means in world space, ``(..., N, 3)``.
        cameras: Cameras. With a rolling shutter, the direction is that from the middle of the
            two camera centers.
        sh_degree: Degree up to 4 to evaluate. ``None`` evaluates all coefficients.
        mask: ``bool`` ``(..., C, N)``. The sum is zero where it is ``False``.
        rgb: Whether to add ``0.5`` to the sum and to replace negative values by zero.

    Returns:
        Values ``(..., C, N, D)``.
    """
    coeffs = jnp.asarray(coeffs) if not isinstance(coeffs, tuple) else coeffs
    if sh_degree is None:
        shapes = [c.shape for c in (coeffs if isinstance(coeffs, tuple) else (coeffs,))]
        sh_degree = round(sum(s[-2] for s in shapes) ** 0.5) - 1
    return ops.spherical_harmonics(
        sh_degree,
        means,
        cameras.viewmats,
        coeffs,
        masks=mask,
        viewmats_rs=cameras.viewmats_end,
        clamp_rgb=rgb,
    )


def project_3dgs(
    means: Array,
    quats: Array | None,
    scales: Array | None,
    cameras: Cameras,
    *,
    covariances: Array | None = None,
    opacities: Array | None = None,
    near: float = 0.01,
    far: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    antialiased: bool = False,
) -> Projection3D:
    """Project 3D Gaussians with each camera linearized at their means.

    Args:
        means: Means in world space, ``(..., N, 3)``.
        quats: Rotations as ``(w, x, y, z)`` quaternions of any length, ``(..., N, 4)``.
        scales: Standard deviations along the principal axes, ``(..., N, 3)``.
        cameras: ``"pinhole"``, ``"ortho"`` or ``"fisheye"`` cameras without distortion.
        covariances: Covariances ``(..., N, 3, 3)``, or their upper triangles ``(..., N, 6)``,
            used instead of ``quats`` and ``scales``.
        opacities: Opacities, ``(..., N)``. If given, the radii end where the alpha falls below
            ``1/255``, and Gaussians that never reach it are not visible.
        near: Gaussians closer than this are not visible.
        far: Gaussians farther away than this are not visible.
        radius_clip: Gaussians whose radii are at most this many pixels are not visible.
        eps2d: Variance in square pixels added to each projected Gaussian.
        antialiased: Whether to return ``compensations``.
    """
    if cameras.model not in ("pinhole", "ortho", "fisheye") or not (
        cameras.replace(model="pinhole").is_plain_pinhole
    ):
        raise ValueError("project_3dgs needs cameras without distortion; use project_3dgut")
    if covariances is not None:
        quats = scales = None
        if covariances.shape[-2:] == (3, 3):
            rows, cols = (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)
            covariances = covariances[..., jnp.array(rows), jnp.array(cols)]
    radii, means2d, depths, conics, compensations = ops.project_3dgs(
        means,
        covariances,
        quats,
        scales,
        cameras.viewmats,
        cameras.Ks,
        cameras.width,
        cameras.height,
        eps2d=eps2d,
        near_plane=near,
        far_plane=far,
        radius_clip=radius_clip,
        calc_compensations=antialiased,
        camera_model=cameras.model,
        opacities=opacities,
    )
    return Projection3D(means2d, radii, depths, conics, compensations)


def project_3dgut(
    means: Array,
    quats: Array,
    scales: Array,
    cameras: Cameras,
    *,
    opacities: Array | None = None,
    near: float = 0.01,
    far: float = 1e10,
    radius_clip: float = 0.0,
    eps2d: float = 0.3,
    antialiased: bool = False,
    depth_order: Literal["z", "distance"] = "z",
    unscented: UnscentedTransform = UnscentedTransform(),
) -> Projection3D:
    """Project 3D Gaussians with the unscented transform, for cameras of any model.

    The projections of seven sigma points give the mean and covariance in the image. On the GPU,
    the result has no gradient.

    Args:
        means: Means in world space, ``(..., N, 3)``.
        quats: Rotations as ``(w, x, y, z)`` quaternions of any length, ``(..., N, 4)``.
        scales: Standard deviations along the principal axes, ``(..., N, 3)``.
        cameras: Cameras. ``rays`` are not used.
        opacities: As in :func:`project_3dgs`.
        near: Gaussians closer than this are not visible.
        far: Gaussians farther away than this are not visible.
        radius_clip: Gaussians whose radii are at most this many pixels are not visible.
        eps2d: Variance in square pixels added to each projected Gaussian.
        antialiased: Whether to return ``compensations``.
        depth_order: Whether ``depths`` are ``"z"`` coordinates or ``"distance"`` from the
            camera, which lets ``"ftheta"`` cameras see more than 180 degrees. LiDARs always use
            the distance.
        unscented: Parameters of the unscented transform.
    """
    radii, means2d, depths, conics, compensations = ops.project_3dgut(
        means,
        quats,
        scales,
        opacities,
        cameras,
        eps2d=eps2d,
        near_plane=near,
        far_plane=far,
        radius_clip=radius_clip,
        calc_compensations=antialiased,
        ut=unscented,
        global_z_order=depth_order == "z",
    )
    return Projection3D(means2d, radii, depths, conics, compensations)


def project_2dgs(
    means: Array,
    quats: Array,
    scales: Array,
    cameras: Cameras,
    *,
    near: float = 0.01,
    far: float = 1e10,
    radius_clip: float = 0.0,
) -> Projection2D:
    """Project flat Gaussians.

    Args:
        means: Means in world space, ``(..., N, 3)``.
        quats: Rotations as ``(w, x, y, z)`` quaternions of any length, ``(..., N, 4)``.
        scales: Standard deviations, ``(..., N, 3)``. The third is not used.
        cameras: Pinhole cameras without distortion.
        near: Gaussians closer than this are not visible.
        far: Gaussians farther away than this are not visible.
        radius_clip: Gaussians whose radii are at most this many pixels are not visible.
    """
    if not cameras.is_plain_pinhole:
        raise ValueError("project_2dgs needs pinhole cameras without distortion")
    radii, means2d, depths, ray_transforms, normals = ops.project_2dgs(
        means,
        quats,
        scales,
        cameras.viewmats,
        cameras.Ks,
        cameras.width,
        cameras.height,
        near_plane=near,
        far_plane=far,
        radius_clip=radius_clip,
    )
    return Projection2D(means2d, radii, depths, ray_transforms, normals)
