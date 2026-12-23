# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Camera, rolling-shutter, external distortion, and UT parameter models matching gsplat."""

from __future__ import annotations

import math
from abc import ABC
from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import IntEnum
from typing import ClassVar, Literal

import jax.numpy as jnp
import numpy as np
from jax import Array

from ._constants import ANGLE_TO_PIXEL_SCALING_FACTOR
from ._lidar import (
    RowOffsetStructuredSpinningLidarModelParametersExt,
    normalize_angle,
    relative_clock_rotation,
)
from ._math import (
    EvenPolynomialProxy,
    FullPolynomialProxy,
    OddPolynomialProxy,
    _eval_poly_inverse_horner_newton,
    _numerically_stable_norm2,
    _quat_inverse,
    _quat_normalize_rotation,
    _quat_rotate,
    _quat_slerp,
    _rotmat_to_quat,
    _safe_normalize,
)

CameraModel = Literal["pinhole", "ortho", "fisheye", "ftheta", "lidar"]
ExternalDistortionModelMeta = Literal["bivariate-windshield"]


class RollingShutterType(IntEnum):
    """Shutter model of a camera.

    The ``ROLLING_*`` members expose the image line by line in the named direction: the relative
    exposure time of a pixel grows linearly from 0 on the first line to 1 on the last, and its
    pose is interpolated between ``viewmats`` (time 0) and ``viewmats_rs`` (time 1) of
    :func:`~splatax.rasterization`. For ``camera_model="lidar"``, every ``ROLLING_*`` member
    takes the time of a ray from its column instead. ``GLOBAL`` exposes every pixel with the
    pose ``viewmats``.
    """

    ROLLING_TOP_TO_BOTTOM = 0
    ROLLING_LEFT_TO_RIGHT = 1
    ROLLING_BOTTOM_TO_TOP = 2
    ROLLING_RIGHT_TO_LEFT = 3
    GLOBAL = 4


class FThetaPolynomialType(IntEnum):
    """Reference polynomial of an FTheta camera model.

    ``PIXELDIST_TO_ANGLE`` maps the radial pixel distance from the principal point to the angle
    between the ray and the optical axis, and ``ANGLE_TO_PIXELDIST`` maps the angle to the
    distance. The reference polynomial is evaluated directly; the opposite mapping inverts it
    with Newton iterations that start from the other polynomial.
    """

    PIXELDIST_TO_ANGLE = 0
    ANGLE_TO_PIXELDIST = 1


class ExternalDistortionReferencePolynomial(IntEnum):
    FORWARD = 1
    BACKWARD = 2


@dataclass
class UnscentedTransformParameters:
    """Parameters of the Unscented Transform projection of 3DGUT (``with_ut=True``).

    Each Gaussian is represented by seven sigma points: its mean, and the mean plus and minus
    ``alpha * sqrt(3 + kappa)`` times its scale along each principal axis. The weighted mean and
    covariance of their projections give the 2D Gaussian. Construction raises ``ValueError``
    unless ``alpha**2 * (3 + kappa)`` is positive.

    Attributes:
        alpha: Spread of the sigma points around the mean.
        beta: Term added to the covariance weight of the central sigma point.
        kappa: Secondary scaling parameter of the sigma-point spread.
        in_image_margin_factor: Margin outside the image, as a fraction of the image width and
            height (of the field-of-view spans for a LiDAR), within which a projected sigma
            point still counts as valid.
        require_all_sigma_points_valid: If ``True``, all sigma points of a Gaussian must project
            validly for the Gaussian to be kept; if ``False``, at least one must.
    """

    alpha: float = 0.1
    beta: float = 2.0
    kappa: float = 0.0
    in_image_margin_factor: float = 0.1
    require_all_sigma_points_valid: bool = False

    def __post_init__(self) -> None:
        if self.alpha * self.alpha * (3.0 + self.kappa) <= 0.0:
            raise ValueError("alpha^2 * (3 + kappa) must be strictly positive")


@dataclass
class FThetaCameraDistortionParameters:
    """Lens parameters of an FTheta camera (``camera_model="ftheta"``).

    The polynomials relate the angle ``theta`` between a ray and the optical axis, in radians, to
    the radial pixel distance from the principal point, which is taken from ``Ks`` and shifted by
    half a pixel. Their coefficients are in ascending order of power. A ray projects to the
    principal point plus ``[[c, d], [e, 1]] @ (ox, oy)``, where ``(ox, oy)`` points along the
    ``(x, y)`` components of the ray and has that distance as its length. Each polynomial must
    have six coefficients and ``linear_cde`` three; other lengths raise ``ValueError``.

    Attributes:
        reference_poly: Polynomial that is evaluated directly; see :class:`FThetaPolynomialType`.
        pixeldist_to_angle_poly: Six coefficients that map pixel distance to ``theta``.
        angle_to_pixeldist_poly: Six coefficients that map ``theta`` to pixel distance.
        max_angle: Largest ``theta`` in radians; projection marks points at or beyond it as
            invalid.
        linear_cde: Coefficients ``[c, d, e]`` of the linear term; ``[1, 0, 0]`` is the identity.
    """

    reference_poly: FThetaPolynomialType = FThetaPolynomialType.PIXELDIST_TO_ANGLE
    pixeldist_to_angle_poly: Sequence[float] = field(default_factory=lambda: [0.0] * 6)
    angle_to_pixeldist_poly: Sequence[float] = field(default_factory=lambda: [0.0] * 6)
    max_angle: float = 0.0
    linear_cde: Sequence[float] = field(default_factory=lambda: [1.0, 0.0, 0.0])

    def __post_init__(self) -> None:
        self.reference_poly = FThetaPolynomialType(self.reference_poly)
        self.pixeldist_to_angle_poly = list(self.pixeldist_to_angle_poly)
        self.angle_to_pixeldist_poly = list(self.angle_to_pixeldist_poly)
        self.linear_cde = list(self.linear_cde)
        if len(self.pixeldist_to_angle_poly) != 6 or len(self.angle_to_pixeldist_poly) != 6:
            raise ValueError("FTheta polynomials must each have length 6")
        if len(self.linear_cde) != 3:
            raise ValueError("linear_cde must have length 3")


class ExternalDistortionModelParameters(ABC):
    """Base class for external optical distortion models (e.g. windshield)."""


@dataclass
class BivariateWindshieldModelParameters(ExternalDistortionModelParameters):
    """Windshield distortion of camera rays given by bivariate polynomials.

    A unit ray ``r`` has the angles ``phi = asin(r_x)`` and ``theta = asin(r_y)``. A horizontal
    and a vertical polynomial in ``(phi, theta)`` give the distorted angles ``phi_d`` and
    ``theta_d``, and the distorted ray is ``(sin(phi_d), sin(theta_d), z)``, where ``z`` restores
    unit length and keeps the sign of ``r_z``. The forward polynomials distort camera rays before
    projection to the image; the inverse polynomials undistort rays cast from image points.

    A polynomial of order ``n <= 5`` stores ``(n + 1) * (n + 2) / 2`` coefficients (1, 3, 6, 10, 15
    or 21), grouped by ascending power of ``theta`` and ordered by ascending power of ``phi``
    within each group: ``[1, phi, ..., phi**n, theta, phi * theta, ..., theta**n]``. The arrays
    are converted to ``float32``; an array that is not 1-D or has another length raises
    ``ValueError``.

    Attributes:
        horizontal_poly: Forward polynomial of ``phi_d``.
        vertical_poly: Forward polynomial of ``theta_d``.
        horizontal_poly_inverse: Inverse polynomial of ``phi_d``.
        vertical_poly_inverse: Inverse polynomial of ``theta_d``.
        reference_poly: ``FORWARD`` uses the polynomials as described; ``BACKWARD`` swaps the
            forward and the inverse polynomials.
    """

    MAX_ORDER: ClassVar[int] = 5
    MAX_COEFFS: ClassVar[int] = 21

    horizontal_poly: Array
    vertical_poly: Array
    horizontal_poly_inverse: Array
    vertical_poly_inverse: Array
    reference_poly: ExternalDistortionReferencePolynomial = (
        ExternalDistortionReferencePolynomial.FORWARD
    )

    def __post_init__(self) -> None:
        self.horizontal_poly = jnp.asarray(self.horizontal_poly, dtype=jnp.float32)
        self.vertical_poly = jnp.asarray(self.vertical_poly, dtype=jnp.float32)
        self.horizontal_poly_inverse = jnp.asarray(self.horizontal_poly_inverse, dtype=jnp.float32)
        self.vertical_poly_inverse = jnp.asarray(self.vertical_poly_inverse, dtype=jnp.float32)
        self.reference_poly = ExternalDistortionReferencePolynomial(self.reference_poly)
        for name, arr in (
            ("horizontal_poly", self.horizontal_poly),
            ("vertical_poly", self.vertical_poly),
            ("horizontal_poly_inverse", self.horizontal_poly_inverse),
            ("vertical_poly_inverse", self.vertical_poly_inverse),
        ):
            if arr.ndim != 1 or arr.shape[0] not in (1, 3, 6, 10, 15, 21):
                raise ValueError(
                    f"{name} must be 1D with triangular length in {{1,3,6,10,15,21}}, got {arr.shape}"
                )


def num_coeffs_for_order(order: int) -> int:
    return (order + 1) * (order + 2) // 2


def ref_compute_order(num_coeffs: int) -> int:
    for order in range(6):
        if num_coeffs_for_order(order) == num_coeffs:
            return order
    raise ValueError(f"Invalid triangular coefficient count: {num_coeffs}")


def ref_eval_bivariate_poly(coeffs: Array, x: Array, y: Array) -> Array:
    """Evaluate triangular bivariate polynomial packed by y^k, inner ascending in x."""
    order = ref_compute_order(int(coeffs.shape[-1]))
    # Group k (for y^k) has (order - k + 1) coefficients for x^0 .. x^{order-k}.
    # Nested Horner in y: start from k = order down to 0.
    offsets = []
    pos = 0
    for k in range(order + 1):
        length = order - k + 1
        offsets.append((pos, length))
        pos += length

    acc = jnp.zeros_like(x)
    for k in range(order, -1, -1):
        start, length = offsets[k]
        inner = jnp.broadcast_to(coeffs[..., start + length - 1], x.shape).astype(x.dtype)
        for j in range(length - 2, -1, -1):
            inner = inner * x + coeffs[..., start + j]
        acc = acc * y + inner
    return acc


def make_identity_horizontal_poly(order: int = 1) -> Array:
    arr = np.zeros(num_coeffs_for_order(order), dtype=np.float32)
    if order >= 1:
        arr[1] = 1.0  # x^1 y^0
    return jnp.asarray(arr)


def make_identity_vertical_poly(order: int = 1) -> Array:
    arr = np.zeros(num_coeffs_for_order(order), dtype=np.float32)
    if order >= 1:
        arr[order + 1] = 1.0  # x^0 y^1
    return jnp.asarray(arr)


def make_zero_poly(order: int = 0) -> Array:
    return jnp.zeros((num_coeffs_for_order(order),), dtype=jnp.float32)


def distort_camera_ray(
    ray: Array,
    params: ExternalDistortionModelParameters | None,
    *,
    inverse: bool = False,
) -> Array:
    """Apply bivariate windshield external distortion (or its inverse) to camera rays [..., 3]."""
    if params is None:
        return ray
    if not isinstance(params, BivariateWindshieldModelParameters):
        raise TypeError(f"Unsupported external distortion type: {type(params).__name__}")
    h_poly = params.horizontal_poly_inverse if inverse else params.horizontal_poly
    v_poly = params.vertical_poly_inverse if inverse else params.vertical_poly
    if params.reference_poly == ExternalDistortionReferencePolynomial.BACKWARD:
        h_poly = params.horizontal_poly if inverse else params.horizontal_poly_inverse
        v_poly = params.vertical_poly if inverse else params.vertical_poly_inverse

    norm = jnp.linalg.norm(ray, axis=-1, keepdims=True)
    small = norm < 1e-6
    r_unit = ray / jnp.where(small, 1.0, norm)
    phi = jnp.arcsin(jnp.clip(r_unit[..., 0], -1.0, 1.0))
    theta = jnp.arcsin(jnp.clip(r_unit[..., 1], -1.0, 1.0))
    adj_phi = ref_eval_bivariate_poly(h_poly, phi, theta)
    adj_theta = ref_eval_bivariate_poly(v_poly, phi, theta)
    xp = jnp.sin(adj_phi)
    yp = jnp.sin(adj_theta)
    zp_mag = jnp.sqrt(jnp.maximum(1.0 - jnp.minimum(xp * xp + yp * yp, 1.0), 0.0))
    sign_z = jnp.where(r_unit[..., 2] < 0.0, -1.0, 1.0)
    zp = sign_z * zp_mag
    out = jnp.stack([xp, yp, zp], axis=-1)
    return jnp.where(small, ray, out)


# ---------------------------------------------------------------------------
# 7D pose helpers (wxyz, W2C): [tx, ty, tz, qw, qx, qy, qz]
# ---------------------------------------------------------------------------


def viewmat_to_pose7(viewmat: Array) -> Array:
    """Convert W2C viewmat [..., 4, 4] to 7D pose [tx, ty, tz, qw, qx, qy, qz]."""
    t = viewmat[..., :3, 3]
    q = _quat_normalize_rotation(_rotmat_to_quat(viewmat[..., :3, :3]))
    return jnp.concatenate([t, q], axis=-1)


def interpolate_pose7(pose0: Array, pose1: Array, tau: Array) -> Array:
    """Interpolate two 7D W2C poses at relative time tau, extrapolating outside [0, 1]."""
    tau_col = tau[..., None]
    t = (1.0 - tau_col) * pose0[..., :3] + tau_col * pose1[..., :3]
    q = _quat_slerp(pose0[..., 3:7], pose1[..., 3:7], tau)
    return jnp.concatenate([t, q], axis=-1)


def world_point_to_cam_pose7(pose: Array, point_w: Array) -> Array:
    """Transform world point to camera frame via W2C 7D pose."""
    return _quat_rotate(pose[..., 3:7], point_w) + pose[..., :3]


def cam_ray_to_world_pose7(
    pose: Array, dir_c: Array, origin_c: Array | None = None
) -> tuple[Array, Array]:
    """Transform camera ray (origin_c, dir_c) to world ray via W2C 7D pose."""
    q_inv = _quat_inverse(pose[..., 3:7])
    t = pose[..., :3]
    o_c = -t if origin_c is None else (origin_c - t)
    o_w = _quat_rotate(q_inv, o_c)
    d_w = _quat_rotate(q_inv, dir_c)
    return o_w, d_w


def shutter_relative_frame_time(
    px: Array,
    py: Array,
    width: int,
    height: int,
    rolling_shutter: RollingShutterType,
) -> Array:
    """Compute per-pixel relative frame time in [0, 1] matching gsplat's Cameras.cuh."""
    if rolling_shutter == RollingShutterType.GLOBAL:
        return jnp.zeros_like(px)
    if rolling_shutter == RollingShutterType.ROLLING_TOP_TO_BOTTOM:
        return jnp.floor(py) / float(height - 1) if height > 1 else jnp.full_like(py, 0.5)
    if rolling_shutter == RollingShutterType.ROLLING_LEFT_TO_RIGHT:
        return jnp.floor(px) / float(width - 1) if width > 1 else jnp.full_like(px, 0.5)
    if rolling_shutter == RollingShutterType.ROLLING_BOTTOM_TO_TOP:
        return (
            (float(height) - jnp.ceil(py)) / float(height - 1)
            if height > 1
            else jnp.full_like(py, 0.5)
        )
    if rolling_shutter == RollingShutterType.ROLLING_RIGHT_TO_LEFT:
        return (
            (float(width) - jnp.ceil(px)) / float(width - 1)
            if width > 1
            else jnp.full_like(px, 0.5)
        )
    raise ValueError(f"Unknown rolling_shutter: {rolling_shutter}")


# ---------------------------------------------------------------------------
# Camera models for UT projection and Eval3D ray generation
# ---------------------------------------------------------------------------


def _in_bounds(u: Array, v: Array, width: int, height: int, margin_factor: float) -> Array:
    w_f, h_f = float(width), float(height)
    return (
        (u >= -w_f * margin_factor)
        & (u < w_f * (1.0 + margin_factor))
        & (v >= -h_f * margin_factor)
        & (v < h_f * (1.0 + margin_factor))
    )


def _pad_coeffs(
    coeffs: Array | None, target_len: int, batch_shape: tuple[int, ...], dtype
) -> Array:
    if coeffs is None:
        return jnp.zeros((*batch_shape, target_len), dtype=dtype)
    c = jnp.asarray(coeffs, dtype=dtype)
    if c.shape[-1] < target_len:
        pad_width = [(0, 0)] * (c.ndim - 1) + [(0, target_len - c.shape[-1])]
        c = jnp.pad(c, pad_width)
    return c[..., :target_len]


class _BaseCamera:
    """Unified vectorized camera interface used by UT projection and Eval3D."""

    def __init__(
        self,
        width: int,
        height: int,
        rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
        external_distortion: ExternalDistortionModelParameters | None = None,
    ):
        self.width = int(width)
        self.height = int(height)
        self.rolling_shutter = RollingShutterType(rolling_shutter)
        self.external_distortion = external_distortion

    def camera_ray_to_image_point(
        self, cam_pts: Array, margin_factor: float = 0.0
    ) -> tuple[Array, Array]:
        """Return (uv [..., 2], valid [...]).

        A point outside the margin or the lens model's range is invalid but keeps its coordinates:
        the unscented transform averages all sigma points when only some of them are valid. Points
        without a projection, such as those behind the camera, are at (0, 0).
        """
        raise NotImplementedError

    def image_point_to_camera_ray(self, px: Array, py: Array) -> tuple[Array, Array, Array | None]:
        """Return (dir_c [..., 3], valid [...], optional origin_c [..., 3])."""
        raise NotImplementedError

    def element_to_image_point(self, col: Array, row: Array) -> tuple[Array, Array]:
        return col + 0.5, row + 0.5

    def relative_time(self, px: Array, py: Array) -> Array:
        return shutter_relative_frame_time(px, py, self.width, self.height, self.rolling_shutter)

    def world_point_to_image_point(
        self, world_pts: Array, pose: Array, margin_factor: float = 0.0
    ) -> tuple[Array, Array]:
        cam_pts = world_point_to_cam_pose7(pose, world_pts)
        uv, valid = self.camera_ray_to_image_point(cam_pts, margin_factor)
        # Close to the camera plane, distortion polynomials overflow. The bound keeps the squares of
        # the coordinates finite, and with them the gradients.
        return jnp.clip(uv, -1e7, 1e7), valid

    def world_point_to_image_point_shutter_pose(
        self,
        world_pts: Array,
        pose_start: Array,
        pose_end: Array | None,
        margin_factor: float = 0.0,
        n_iters: int = 10,
    ) -> tuple[Array, Array]:
        uv_s, valid_s = self.world_point_to_image_point(world_pts, pose_start, margin_factor)
        if self.rolling_shutter == RollingShutterType.GLOBAL or pose_end is None:
            return uv_s, valid_s

        uv_e, valid_e = self.world_point_to_image_point(world_pts, pose_end, margin_factor)
        any_valid = valid_s | valid_e
        uv, valid = jnp.where(valid_s[..., None], uv_s, uv_e), any_valid
        for _ in range(n_iters):
            tau = self.relative_time(uv[..., 0], uv[..., 1])
            pose_t = interpolate_pose7(pose_start, pose_end, tau)
            uv, valid = self.world_point_to_image_point(world_pts, pose_t, margin_factor)
        return jnp.where(any_valid[..., None], uv, uv_e), any_valid & valid

    def element_to_world_ray_shutter_pose(
        self,
        col: Array,
        row: Array,
        pose_start: Array,
        pose_end: Array | None,
    ) -> tuple[Array, Array, Array]:
        """Return (origin_w [..., 3], dir_w [..., 3], valid [...])."""
        px, py = self.element_to_image_point(col, row)
        dir_c, valid, origin_c = self.image_point_to_camera_ray(px, py)
        if self.rolling_shutter == RollingShutterType.GLOBAL or pose_end is None:
            pose = pose_start
        else:
            tau = jnp.clip(self.relative_time(px, py), 0.0, 1.0)
            pose = interpolate_pose7(pose_start, pose_end, tau)
        o_w, d_w = cam_ray_to_world_pose7(pose, dir_c, origin_c)
        return o_w, _safe_normalize(d_w), valid


class PerfectPinholeCameraModel(_BaseCamera):
    def __init__(
        self,
        Ks: Array,
        width: int,
        height: int,
        rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
        external_distortion: ExternalDistortionModelParameters | None = None,
    ):
        super().__init__(width, height, rolling_shutter, external_distortion)
        self.fx = Ks[..., 0, 0]
        self.fy = Ks[..., 1, 1]
        self.cx = Ks[..., 0, 2]
        self.cy = Ks[..., 1, 2]

    def camera_ray_to_image_point(self, cam_pts: Array, margin_factor: float = 0.0):
        pts = distort_camera_ray(cam_pts, self.external_distortion, inverse=False)
        x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
        pos_z = z > 0.0
        safe_z = jnp.where(pos_z, z, 1.0)
        u = (x / safe_z) * self.fx + self.cx
        v = (y / safe_z) * self.fy + self.cy
        valid = pos_z & _in_bounds(u, v, self.width, self.height, margin_factor)
        return jnp.where(pos_z[..., None], jnp.stack([u, v], axis=-1), 0.0), valid

    def image_point_to_camera_ray(self, px: Array, py: Array):
        d = _safe_normalize(
            jnp.stack(
                [(px - self.cx) / self.fx, (py - self.cy) / self.fy, jnp.ones_like(px)], axis=-1
            )
        )
        d = distort_camera_ray(d, self.external_distortion, inverse=True)
        return _safe_normalize(d), jnp.ones(px.shape, dtype=jnp.bool_), None


class OrthographicCameraModel(_BaseCamera):
    def __init__(
        self,
        Ks: Array,
        width: int,
        height: int,
        rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
        external_distortion: ExternalDistortionModelParameters | None = None,
    ):
        super().__init__(width, height, rolling_shutter, external_distortion)
        self.fx = Ks[..., 0, 0]
        self.fy = Ks[..., 1, 1]
        self.cx = Ks[..., 0, 2]
        self.cy = Ks[..., 1, 2]

    def camera_ray_to_image_point(self, cam_pts: Array, margin_factor: float = 0.0):
        x, y, z = cam_pts[..., 0], cam_pts[..., 1], cam_pts[..., 2]
        pos_z = z > 0.0
        if self.external_distortion is not None:
            proxy = jnp.stack([x, y, jnp.ones_like(z)], axis=-1)
            dist = distort_camera_ray(proxy, self.external_distortion, inverse=False)
            dz_ok = dist[..., 2] > 0.0
            safe_dz = jnp.where(dz_ok, dist[..., 2], 1.0)
            x = dist[..., 0] / safe_dz
            y = dist[..., 1] / safe_dz
            pos_z = pos_z & dz_ok & jnp.isfinite(x) & jnp.isfinite(y)
        u = x * self.fx + self.cx
        v = y * self.fy + self.cy
        valid = pos_z & _in_bounds(u, v, self.width, self.height, margin_factor)
        return jnp.where(pos_z[..., None], jnp.stack([u, v], axis=-1), 0.0), valid

    def image_point_to_camera_ray(self, px: Array, py: Array):
        ox = (px - self.cx) / self.fx
        oy = (py - self.cy) / self.fy
        origin_c = jnp.stack([ox, oy, jnp.zeros_like(px)], axis=-1)
        dir_c = jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=px.dtype), origin_c.shape)
        if self.external_distortion is not None:
            proxy = jnp.stack([ox, oy, jnp.ones_like(px)], axis=-1)
            undist = distort_camera_ray(proxy, self.external_distortion, inverse=True)
            safe_z = jnp.where(undist[..., 2] > 1e-8, undist[..., 2], 1.0)
            origin_c = jnp.stack(
                [undist[..., 0] / safe_z, undist[..., 1] / safe_z, jnp.zeros_like(px)], axis=-1
            )
        return dir_c, jnp.ones(px.shape, dtype=jnp.bool_), origin_c


class OpenCVPinholeCameraModel(_BaseCamera):
    def __init__(
        self,
        Ks: Array,
        width: int,
        height: int,
        radial_coeffs: Array | None = None,
        tangential_coeffs: Array | None = None,
        thin_prism_coeffs: Array | None = None,
        rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
        external_distortion: ExternalDistortionModelParameters | None = None,
    ):
        super().__init__(width, height, rolling_shutter, external_distortion)
        self.fx = Ks[..., 0, 0]
        self.fy = Ks[..., 1, 1]
        self.cx = Ks[..., 0, 2]
        self.cy = Ks[..., 1, 2]
        batch = Ks.shape[:-2]
        self.radial = _pad_coeffs(radial_coeffs, 6, batch, Ks.dtype)
        self.tangential = _pad_coeffs(tangential_coeffs, 2, batch, Ks.dtype)
        self.thin_prism = _pad_coeffs(thin_prism_coeffs, 4, batch, Ks.dtype)

    def _distort_uv(self, u: Array, v: Array) -> tuple[Array, Array, Array]:
        r2 = u * u + v * v
        k1, k2, k3, k4, k5, k6 = (self.radial[..., i] for i in range(6))
        p1, p2 = self.tangential[..., 0], self.tangential[..., 1]
        s1, s2, s3, s4 = (self.thin_prism[..., i] for i in range(4))
        num = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
        den = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6))
        safe_den = jnp.where(jnp.abs(den) > 1e-12, den, 1.0)
        icd = num / safe_den
        dx = 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u) + r2 * (s1 + r2 * s2)
        dy = p1 * (r2 + 2.0 * v * v) + 2.0 * p2 * u * v + r2 * (s3 + r2 * s4)
        return icd * u + dx, icd * v + dy, icd

    def camera_ray_to_image_point(self, cam_pts: Array, margin_factor: float = 0.0):
        pts = distort_camera_ray(cam_pts, self.external_distortion, inverse=False)
        x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
        pos_z = z > 0.0
        safe_z = jnp.where(pos_z, z, 1.0)
        u, v = x / safe_z, y / safe_z
        ud, vd, icd = self._distort_uv(u, v)
        px = ud * self.fx + self.cx
        py = vd * self.fy + self.cy
        valid = pos_z & (icd > 0.8) & _in_bounds(px, py, self.width, self.height, margin_factor)
        return jnp.where(pos_z[..., None], jnp.stack([px, py], axis=-1), 0.0), valid

    def image_point_to_camera_ray(self, px: Array, py: Array):
        xd = (px - self.cx) / self.fx
        yd = (py - self.cy) / self.fy
        u, v = xd, yd
        k1, k2, k3, k4, k5, k6 = (self.radial[..., i] for i in range(6))
        p1, p2 = self.tangential[..., 0], self.tangential[..., 1]
        s1, s2, s3, s4 = (self.thin_prism[..., i] for i in range(4))
        valid = jnp.ones(px.shape, dtype=jnp.bool_)
        converged = jnp.zeros(px.shape, dtype=jnp.bool_)
        for _ in range(5):
            r2 = u * u + v * v
            num = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3))
            den = 1.0 + r2 * (k4 + r2 * (k5 + r2 * k6))
            safe_den = jnp.where(jnp.abs(den) > 1e-12, den, 1.0)
            icd = num / safe_den
            dnum_dr2 = k1 + r2 * (2.0 * k2 + 3.0 * r2 * k3)
            dden_dr2 = k4 + r2 * (2.0 * k5 + 3.0 * r2 * k6)
            dicd_dr2 = (dnum_dr2 * den - num * dden_dr2) / (safe_den * safe_den)

            fx_val = icd * u + 2.0 * p1 * u * v + p2 * (r2 + 2.0 * u * u) + r2 * (s1 + r2 * s2) - xd
            fy_val = icd * v + p1 * (r2 + 2.0 * v * v) + 2.0 * p2 * u * v + r2 * (s3 + r2 * s4) - yd

            dfx_du = (
                icd
                + 2.0 * u * u * dicd_dr2
                + 2.0 * p1 * v
                + 6.0 * p2 * u
                + 2.0 * u * (s1 + 2.0 * r2 * s2)
            )
            dfx_dv = (
                2.0 * u * v * dicd_dr2
                + 2.0 * p1 * u
                + 2.0 * p2 * v
                + 2.0 * v * (s1 + 2.0 * r2 * s2)
            )
            dfy_du = (
                2.0 * u * v * dicd_dr2
                + 2.0 * p1 * u
                + 2.0 * p2 * v
                + 2.0 * u * (s3 + 2.0 * r2 * s4)
            )
            dfy_dv = (
                icd
                + 2.0 * v * v * dicd_dr2
                + 6.0 * p1 * v
                + 2.0 * p2 * u
                + 2.0 * v * (s3 + 2.0 * r2 * s4)
            )

            det = dfx_du * dfy_dv - dfx_dv * dfy_du
            step_ok = (icd > 0.0) & (jnp.abs(det) >= 1e-6)
            safe_det = jnp.where(step_ok, det, 1.0)
            du = (dfy_dv * fx_val - dfx_dv * fy_val) / safe_det
            dv = (-dfy_du * fx_val + dfx_du * fy_val) / safe_det
            valid = jnp.where(converged, valid, valid & step_ok)
            u = jnp.where(converged | ~step_ok, u, u - du)
            v = jnp.where(converged | ~step_ok, v, v - dv)
            converged = converged | ((jnp.abs(du) < 1e-6) & (jnp.abs(dv) < 1e-6))

        ray = _safe_normalize(jnp.stack([u, v, jnp.ones_like(u)], axis=-1))
        ray = distort_camera_ray(ray, self.external_distortion, inverse=True)
        return _safe_normalize(ray), valid, None


class OpenCVFisheyeCameraModel(_BaseCamera):
    def __init__(
        self,
        Ks: Array,
        width: int,
        height: int,
        radial_coeffs: Array | None = None,
        rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
        external_distortion: ExternalDistortionModelParameters | None = None,
    ):
        super().__init__(width, height, rolling_shutter, external_distortion)
        self.fx = Ks[..., 0, 0]
        self.fy = Ks[..., 1, 1]
        self.cx = Ks[..., 0, 2]
        self.cy = Ks[..., 1, 2]
        batch = Ks.shape[:-2]
        self.radial = _pad_coeffs(radial_coeffs, 4, batch, Ks.dtype)
        # Forward odd polynomial: theta * (1 + k1*t^2 + k2*t^4 + k3*t^6 + k4*t^8)
        ones = jnp.ones((*batch, 1), dtype=Ks.dtype)
        self.fwd_poly = OddPolynomialProxy(jnp.concatenate([ones, self.radial], axis=-1))
        self.deriv_poly = EvenPolynomialProxy(
            jnp.concatenate(
                [
                    ones,
                    3.0 * self.radial[..., 0:1],
                    5.0 * self.radial[..., 1:2],
                    7.0 * self.radial[..., 2:3],
                    9.0 * self.radial[..., 3:4],
                ],
                axis=-1,
            )
        )
        # Compute max_angle per camera (smallest positive root of f'(theta)=0, clamped to diag FOV)
        self.max_angle = self._compute_max_angle(Ks, self.radial, width, height)

    @staticmethod
    def _compute_max_angle(Ks: Array, radial: Array, width: int, height: int) -> Array:
        """Pure-JAX exact smallest positive root of f'(theta) = 0, clamped to diag FOV."""
        dtype = Ks.dtype
        fx = Ks[..., 0, 0].astype(jnp.float32)
        fy = Ks[..., 1, 1].astype(jnp.float32)
        cx = Ks[..., 0, 2].astype(jnp.float32)
        cy = Ks[..., 1, 2].astype(jnp.float32)
        max_x = jnp.maximum(cx, float(width) - cx)
        max_y = jnp.maximum(cy, float(height) - cy)
        diag = jnp.hypot(max_x, max_y)
        bound = jnp.maximum(
            jnp.maximum(
                diag / jnp.maximum(jnp.abs(fx), 1e-8),
                diag / jnp.maximum(jnp.abs(fy), 1e-8),
            ),
            math.pi * 0.5,
        )

        k1 = radial[..., 0].astype(jnp.float32)
        k2 = radial[..., 1].astype(jnp.float32)
        k3 = radial[..., 2].astype(jnp.float32)
        k4 = radial[..., 3].astype(jnp.float32)

        def _fprime(t: Array) -> Array:
            t2 = t * t
            return 1.0 + t2 * (
                3.0 * k1[..., None]
                + t2 * (5.0 * k2[..., None] + t2 * (7.0 * k3[..., None] + t2 * 9.0 * k4[..., None]))
            )

        # Coarse bracket on [0, pi] to isolate the smallest positive root of f'(theta) = 0.
        n_grid = 65
        grid = jnp.linspace(0.0, math.pi, n_grid, dtype=jnp.float32)
        vals = _fprime(grid)  # [..., 65]
        neg = vals <= 0.0
        has_root = jnp.any(neg, axis=-1)
        first_idx = jnp.argmax(neg, axis=-1)  # 0 when no root; >= 1 when root exists since f'(0)=1
        hi_idx = jnp.maximum(first_idx, 1)
        lo = grid[hi_idx - 1]
        hi = grid[hi_idx]

        def _fprime_scalar(t: Array) -> Array:
            t2 = t * t
            return 1.0 + t2 * (3.0 * k1 + t2 * (5.0 * k2 + t2 * (7.0 * k3 + t2 * 9.0 * k4)))

        for _ in range(24):
            mid = 0.5 * (lo + hi)
            is_pos = _fprime_scalar(mid) > 0.0
            lo = jnp.where(is_pos, mid, lo)
            hi = jnp.where(is_pos, hi, mid)

        root = jnp.where(has_root, 0.5 * (lo + hi), math.pi)
        return jnp.minimum(root, bound).astype(dtype)

    def camera_ray_to_image_point(self, cam_pts: Array, margin_factor: float = 0.0):
        pts = distort_camera_ray(cam_pts, self.external_distortion, inverse=False)
        x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
        pos_z = z > 0.0
        eps = float(jnp.finfo(pts.dtype).eps)
        r_xy = jnp.maximum(_numerically_stable_norm2(x, y), eps)
        theta_full = jnp.arctan2(r_xy, z)
        theta = jnp.minimum(theta_full, self.max_angle)
        delta = self.fwd_poly.eval_horner(theta) / r_xy
        px = delta * x * self.fx + self.cx
        py = delta * y * self.fy + self.cy
        projects = pos_z & (delta > 0.0)
        valid = (
            projects
            & (theta_full < self.max_angle)
            & _in_bounds(px, py, self.width, self.height, margin_factor)
        )
        return jnp.where(projects[..., None], jnp.stack([px, py], axis=-1), 0.0), valid

    def image_point_to_camera_ray(self, px: Array, py: Array):
        ux = (px - self.cx) / self.fx
        uy = (py - self.cy) / self.fy
        delta = _numerically_stable_norm2(ux, uy)
        max_r = jnp.maximum(self.width / (2.0 * self.fx), self.height / (2.0 * self.fy))
        scale = self.max_angle / jnp.maximum(max_r, 1e-8)
        inv_approx = FullPolynomialProxy(jnp.stack([jnp.zeros_like(scale), scale], axis=-1))
        theta, converged = _eval_poly_inverse_horner_newton(
            self.fwd_poly, self.deriv_poly, inv_approx, delta, n_iters=20
        )
        small = delta < 1e-6
        safe_delta = jnp.where(small, 1.0, delta)
        sin_t = jnp.sin(theta)
        cos_t = jnp.cos(theta)
        ray_nonzero = jnp.stack([sin_t * ux / safe_delta, sin_t * uy / safe_delta, cos_t], axis=-1)
        ray_zero = jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=px.dtype), ray_nonzero.shape)
        ray = jnp.where(small[..., None], ray_zero, ray_nonzero)
        ray = distort_camera_ray(ray, self.external_distortion, inverse=True)
        valid = small | ((theta >= 0.0) & (theta < self.max_angle) & converged)
        return _safe_normalize(ray), valid, None


class FThetaCameraModel(_BaseCamera):
    def __init__(
        self,
        Ks: Array,
        width: int,
        height: int,
        ftheta_coeffs: FThetaCameraDistortionParameters,
        rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
        external_distortion: ExternalDistortionModelParameters | None = None,
    ):
        super().__init__(width, height, rolling_shutter, external_distortion)
        # FTheta convention adds +0.5 to principal point to match pixel-center coords
        self.cx = Ks[..., 0, 2] + 0.5
        self.cy = Ks[..., 1, 2] + 0.5
        self.reference_poly = ftheta_coeffs.reference_poly
        self.max_angle = float(ftheta_coeffs.max_angle)
        c, d, e = ftheta_coeffs.linear_cde
        self.lin_c = float(c)
        self.lin_d = float(d)
        self.lin_e = float(e)
        dtype = Ks.dtype
        p2a = jnp.asarray(ftheta_coeffs.pixeldist_to_angle_poly, dtype=dtype)
        a2p = jnp.asarray(ftheta_coeffs.angle_to_pixeldist_poly, dtype=dtype)
        self.p2a_poly = FullPolynomialProxy(p2a)
        self.a2p_poly = FullPolynomialProxy(a2p)
        self.dp2a_poly = FullPolynomialProxy(p2a[1:] * jnp.arange(1, 6, dtype=dtype))
        self.da2p_poly = FullPolynomialProxy(a2p[1:] * jnp.arange(1, 6, dtype=dtype))

    def camera_ray_to_image_point(self, cam_pts: Array, margin_factor: float = 0.0):
        pts = distort_camera_ray(cam_pts, self.external_distortion, inverse=False)
        x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
        eps = float(jnp.finfo(pts.dtype).eps)
        r_xy = jnp.maximum(_numerically_stable_norm2(x, y), eps)
        theta_full = jnp.arctan2(r_xy, z)
        theta = jnp.minimum(theta_full, self.max_angle)
        if self.reference_poly == FThetaPolynomialType.ANGLE_TO_PIXELDIST:
            delta = self.a2p_poly.eval_horner(theta)
        else:
            delta, _ = _eval_poly_inverse_horner_newton(
                self.p2a_poly, self.dp2a_poly, self.a2p_poly, theta, n_iters=3
            )
        ox = delta * x / r_xy
        oy = delta * y / r_xy
        px = self.lin_c * ox + self.lin_d * oy + self.cx
        py = self.lin_e * ox + oy + self.cy
        valid = (theta_full < self.max_angle) & _in_bounds(
            px, py, self.width, self.height, margin_factor
        )
        return jnp.stack([px, py], axis=-1), valid

    def image_point_to_camera_ray(self, px: Array, py: Array):
        dx = px - self.cx
        dy = py - self.cy
        det_inv = 1.0 / (self.lin_c - self.lin_e * self.lin_d)
        ux = (dx - self.lin_d * dy) * det_inv
        uy = (-self.lin_e * dx + self.lin_c * dy) * det_inv
        delta = _numerically_stable_norm2(ux, uy)
        if self.reference_poly == FThetaPolynomialType.PIXELDIST_TO_ANGLE:
            theta = self.p2a_poly.eval_horner(delta)
            converged = jnp.ones(px.shape, dtype=jnp.bool_)
        else:
            theta, converged = _eval_poly_inverse_horner_newton(
                self.a2p_poly, self.da2p_poly, self.p2a_poly, delta, n_iters=3
            )
        small = (delta < 1e-6) | (~converged)
        safe_delta = jnp.where(small, 1.0, delta)
        sin_t = jnp.sin(theta)
        cos_t = jnp.cos(theta)
        ray_nz = _safe_normalize(
            jnp.stack([sin_t * ux / safe_delta, sin_t * uy / safe_delta, cos_t], axis=-1)
        )
        ray_z = jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=px.dtype), ray_nz.shape)
        ray = jnp.where(small[..., None], ray_z, ray_nz)
        ray = distort_camera_ray(ray, self.external_distortion, inverse=True)
        return _safe_normalize(ray), converged, None


class SpinningLidarCameraModel(_BaseCamera):
    """Spinning LiDAR camera wrapper for UT projection and Eval3D ray generation."""

    def __init__(
        self,
        lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt,
        rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    ):
        super().__init__(
            lidar_coeffs.n_columns, lidar_coeffs.n_rows, rolling_shutter=rolling_shutter
        )
        self.lidar = lidar_coeffs

    def camera_ray_to_image_point(self, cam_pts: Array, margin_factor: float = 0.0):
        ray = _safe_normalize(cam_pts)
        az = jnp.arctan2(ray[..., 1], ray[..., 0])
        el = jnp.arcsin(jnp.clip(ray[..., 2], -1.0, 1.0))
        rel_az = relative_clock_rotation(
            az, self.lidar.fov_horiz_rad.start, self.lidar.fov_horiz_rad.direction
        )
        rel_el = relative_clock_rotation(
            el, self.lidar.fov_vert_rad.start, self.lidar.fov_vert_rad.direction
        )
        margin_az = self.lidar.fov_horiz_rad.span * margin_factor
        margin_el = self.lidar.fov_vert_rad.span * margin_factor
        az_ok = (rel_az <= self.lidar.fov_horiz_rad.span + margin_az) | (
            rel_az >= 2.0 * math.pi - margin_az
        )
        el_ok = (rel_el <= self.lidar.fov_vert_rad.span + margin_el) | (
            rel_el >= 2.0 * math.pi - margin_el
        )
        nonzero = jnp.linalg.norm(cam_pts, axis=-1) > 1e-8
        s = ANGLE_TO_PIXEL_SCALING_FACTOR
        uv = jnp.stack([az * s, el * s], axis=-1)
        return jnp.where(nonzero[..., None], uv, 0.0), az_ok & el_ok & nonzero

    def element_to_image_point(self, col: Array, row: Array) -> tuple[Array, Array]:
        r = jnp.clip(row.astype(jnp.int32), 0, self.lidar.n_rows - 1)
        c = jnp.clip(col.astype(jnp.int32), 0, self.lidar.n_columns - 1)
        el = self.lidar.row_elevations_rad[r]
        az = normalize_angle(
            self.lidar.column_azimuths_rad[c] + self.lidar.row_azimuth_offsets_rad[r]
        )
        s = ANGLE_TO_PIXEL_SCALING_FACTOR
        return az * s, el * s

    def image_point_to_camera_ray(self, px: Array, py: Array):
        s = ANGLE_TO_PIXEL_SCALING_FACTOR
        az = px / s
        el = py / s
        cos_el = jnp.cos(el)
        ray = _safe_normalize(
            jnp.stack([cos_el * jnp.cos(az), cos_el * jnp.sin(az), jnp.sin(el)], axis=-1)
        )
        eps = self.lidar.fov_eps_rad
        rel_az = relative_clock_rotation(
            az, self.lidar.fov_horiz_rad.start, self.lidar.fov_horiz_rad.direction
        )
        rel_el = relative_clock_rotation(
            el, self.lidar.fov_vert_rad.start, self.lidar.fov_vert_rad.direction
        )
        valid = (
            (rel_az <= self.lidar.fov_horiz_rad.span + 2.0 * eps) | (rel_az >= 2.0 * math.pi - eps)
        ) & ((rel_el <= self.lidar.fov_vert_rad.span + 2.0 * eps) | (rel_el >= 2.0 * math.pi - eps))
        return ray, valid, None

    def relative_time(self, px: Array, py: Array) -> Array:
        if self.rolling_shutter == RollingShutterType.GLOBAL or self.lidar.n_columns <= 1:
            return jnp.zeros_like(px)
        s = ANGLE_TO_PIXEL_SCALING_FACTOR
        az = px / s
        el = py / s
        rel_az = relative_clock_rotation(
            az, self.lidar.fov_horiz_rad.start, self.lidar.fov_horiz_rad.direction
        )
        rel_el = relative_clock_rotation(
            el, self.lidar.fov_vert_rad.start, self.lidar.fov_vert_rad.direction
        )
        table = self.lidar.angles_to_columns_map
        h_map, w_map = table.shape
        d_el = max(self.lidar.fov_vert_rad.span / h_map, 1e-8)
        d_az = max(self.lidar.fov_horiz_rad.span / w_map, 1e-8)
        i_el = jnp.clip(jnp.floor(rel_el / d_el + 0.5).astype(jnp.int32), 0, h_map - 1)
        i_az = jnp.clip(jnp.floor(rel_az / d_az + 0.5).astype(jnp.int32), 0, w_map - 1)
        col = table[i_el, i_az].astype(px.dtype)
        return col / float(self.lidar.n_columns - 1)


def create_camera_model(
    Ks: Array,
    width: int,
    height: int,
    camera_model: CameraModel = "pinhole",
    *,
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
) -> _BaseCamera:
    """Factory creating the matching vectorized camera model."""
    if camera_model == "lidar":
        if lidar_coeffs is None:
            raise ValueError("camera_model='lidar' requires lidar_coeffs")
        return SpinningLidarCameraModel(lidar_coeffs, rolling_shutter=rolling_shutter)
    if camera_model == "ortho":
        return OrthographicCameraModel(
            Ks, width, height, rolling_shutter, external_distortion_coeffs
        )
    if camera_model == "fisheye":
        return OpenCVFisheyeCameraModel(
            Ks, width, height, radial_coeffs, rolling_shutter, external_distortion_coeffs
        )
    if camera_model == "ftheta":
        if ftheta_coeffs is None:
            raise ValueError("camera_model='ftheta' requires ftheta_coeffs")
        return FThetaCameraModel(
            Ks, width, height, ftheta_coeffs, rolling_shutter, external_distortion_coeffs
        )
    if camera_model == "pinhole":
        if radial_coeffs is None and tangential_coeffs is None and thin_prism_coeffs is None:
            return PerfectPinholeCameraModel(
                Ks, width, height, rolling_shutter, external_distortion_coeffs
            )
        return OpenCVPinholeCameraModel(
            Ks,
            width,
            height,
            radial_coeffs,
            tangential_coeffs,
            thin_prism_coeffs,
            rolling_shutter,
            external_distortion_coeffs,
        )
    raise ValueError(f"Unsupported camera_model: {camera_model!r}")


__all__ = [
    "BivariateWindshieldModelParameters",
    "CameraModel",
    "ExternalDistortionModelMeta",
    "ExternalDistortionModelParameters",
    "ExternalDistortionReferencePolynomial",
    "FThetaCameraDistortionParameters",
    "FThetaCameraModel",
    "FThetaPolynomialType",
    "OpenCVFisheyeCameraModel",
    "OpenCVPinholeCameraModel",
    "OrthographicCameraModel",
    "PerfectPinholeCameraModel",
    "RollingShutterType",
    "SpinningLidarCameraModel",
    "UnscentedTransformParameters",
    "cam_ray_to_world_pose7",
    "create_camera_model",
    "distort_camera_ray",
    "interpolate_pose7",
    "make_identity_horizontal_poly",
    "make_identity_vertical_poly",
    "make_zero_poly",
    "num_coeffs_for_order",
    "ref_compute_order",
    "ref_eval_bivariate_poly",
    "shutter_relative_frame_time",
    "viewmat_to_pose7",
    "world_point_to_cam_pose7",
]
