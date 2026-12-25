# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Covariances of 3D Gaussians and their projection, in pure JAX on every back end."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..cameras import CameraModel
from ..numerics import _quat_scale_to_covar_preci
from ..pure_jax import _proj, _world_to_cam


def quat_scale_to_covar_preci(
    quats: Array,
    scales: Array,
    compute_covar: bool = True,
    compute_preci: bool = True,
    triu: bool = False,
) -> tuple[Array | None, Array | None]:
    """Convert quaternions and scales to 3D covariance and precision matrices.

    With ``R`` the rotation of the normalized quaternion and ``S = diag(scales)``, the covariance
    is ``R S^2 R^T`` and the precision, its inverse, is ``R S^-2 R^T``. The computation runs in
    pure JAX on every backend, and the boolean arguments are static.

    Args:
        quats: Rotations as ``(w, x, y, z)`` quaternions, ``(..., 4)``; they need not be
            normalized.
        scales: Per-axis scales, ``(..., 3)``.
        compute_covar: Whether to compute the covariances; when ``False``, ``None`` is returned
            in their place.
        compute_preci: Whether to compute the precisions; when ``False``, ``None`` is returned
            in their place.
        triu: When ``True``, return each symmetric matrix as its upper triangle
            ``(xx, xy, xz, yy, yz, zz)`` of shape ``(..., 6)`` instead of ``(..., 3, 3)``.

    Returns:
        ``(covars, precis)``, each of shape ``(..., 3, 3)``, or ``(..., 6)`` when ``triu=True``.
    """
    return _quat_scale_to_covar_preci(
        jnp.asarray(quats),
        jnp.asarray(scales),
        compute_covar=compute_covar,
        compute_preci=compute_preci,
        triu=triu,
    )


def world_to_cam(means: Array, covars: Array, viewmats: Array) -> tuple[Array, Array]:
    """Transform Gaussian means and covariances from world to camera coordinates.

    For each view matrix with rotation ``R`` and translation ``t``, the means become
    ``R mu + t`` and the covariances ``R Sigma R^T``. The computation runs in pure JAX on every
    backend.

    Args:
        means: World-space means, ``(..., N, 3)``.
        covars: World-space covariances, ``(..., N, 3, 3)``.
        viewmats: World-to-camera matrices, ``(..., C, 4, 4)``.

    Returns:
        ``(means_c, covars_c)`` of shapes ``(..., C, N, 3)`` and ``(..., C, N, 3, 3)``.
    """
    return _world_to_cam(jnp.asarray(means), jnp.asarray(covars), jnp.asarray(viewmats))


def proj(
    means: Array,
    covars: Array,
    Ks: Array,
    width: int,
    height: int,
    camera_model: CameraModel = "pinhole",
) -> tuple[Array, Array]:
    """Project camera-space Gaussians to 2D means and covariances in pixel coordinates.

    The 2D covariance is ``J Sigma J^T``, where ``J`` is the Jacobian of the camera projection
    at the mean (EWA splatting). For ``"pinhole"``, ``J`` is evaluated with ``x / z`` and
    ``y / z`` clamped to the normalized image extent widened on each side by
    ``0.15 * width / fx`` and ``0.15 * height / fy``. The computation runs in pure JAX on every
    backend.

    Args:
        means: Camera-space means, ``(..., C, N, 3)``.
        covars: Camera-space covariances, ``(..., C, N, 3, 3)``.
        Ks: Camera intrinsics, ``(..., C, 3, 3)``.
        width: Image width in pixels.
        height: Image height in pixels.
        camera_model: ``"pinhole"``, ``"ortho"`` or ``"fisheye"`` (equidistant); other models
            raise ``ValueError``.

    Returns:
        ``(means2d, covars2d)`` of shapes ``(..., C, N, 2)`` and ``(..., C, N, 2, 2)``.
    """
    return _proj(
        jnp.asarray(means),
        jnp.asarray(covars),
        jnp.asarray(Ks),
        width,
        height,
        camera_model=camera_model,
    )
