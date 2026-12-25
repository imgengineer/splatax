# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Cameras, their lens and shutter models, and the unscented transform parameters."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass
from enum import IntEnum
from typing import Literal, NamedTuple, get_args

import jax.numpy as jnp
from flax import struct
from jax import Array

from .constants import ANGLE_TO_PIXEL_SCALING_FACTOR
from .lidar import (
    SpinningDirection,
    SpinningLidar,
    normalize_angle,
    relative_clock_rotation,
)
from .numerics import (
    _horner,
    _numerically_stable_norm2,
    _quat_inverse,
    _quat_normalize_rotation,
    _quat_rotate,
    _quat_slerp,
    _rotmat_to_quat,
    _solve_monotonic,
    safe_normalize,
)

CameraModel = Literal["pinhole", "ortho", "fisheye", "ftheta", "lidar"]


class ShutterType(IntEnum):
    """Shutter model of a camera.

    The ``ROLLING_*`` members expose the image line by line in the named direction: the relative
    exposure time of a pixel grows linearly from 0 on the first line to 1 on the last, and its
    pose is interpolated between ``viewmats`` (time 0) and ``viewmats_end`` (time 1) of
    :class:`Cameras`. For a LiDAR, every ``ROLLING_*`` member takes the time of a ray from its
    column instead. ``GLOBAL`` exposes every pixel with the pose ``viewmats``.
    """

    ROLLING_TOP_TO_BOTTOM = 0
    ROLLING_LEFT_TO_RIGHT = 1
    ROLLING_BOTTOM_TO_TOP = 2
    ROLLING_RIGHT_TO_LEFT = 3
    GLOBAL = 4


class FThetaPolynomialType(IntEnum):
    """Reference polynomial of an :class:`FThetaLens`.

    ``PIXELDIST_TO_ANGLE`` maps the radial pixel distance from the principal point to the angle
    between the ray and the optical axis, and ``ANGLE_TO_PIXELDIST`` maps the angle to the
    distance. The reference polynomial is evaluated directly; the opposite mapping inverts it
    with Newton iterations that start from the other polynomial.
    """

    PIXELDIST_TO_ANGLE = 0
    ANGLE_TO_PIXELDIST = 1


@dataclass(frozen=True, kw_only=True)
class UnscentedTransform:
    """Parameters of the unscented transform that projects Gaussians through any camera model.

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

    def weights(self) -> tuple[float, float, float, float]:
        """Weights and spread ``(w0_mean, w0_cov, w_outer, spread)`` of the sigma points.

        The central point has the weight ``w0_mean`` in the mean and ``w0_cov`` in the covariance.
        The six outer points have ``w_outer`` in both and lie ``spread`` scales from the center.
        """
        lam = self.alpha * self.alpha * (3.0 + self.kappa) - 3.0
        denom = 3.0 + lam
        w0_mean = lam / denom
        w0_cov = lam / denom + (1.0 - self.alpha * self.alpha + self.beta)
        return w0_mean, w0_cov, 1.0 / (2.0 * denom), math.sqrt(denom)


@dataclass(frozen=True, kw_only=True)
class FThetaLens:
    """Lens parameters of an FTheta camera (``model="ftheta"``).

    The polynomials relate the angle ``theta`` between a ray and the optical axis, in radians, to
    the radial pixel distance from the principal point, which is taken from ``Ks`` and shifted by
    half a pixel. Their coefficients are in ascending order of power. A ray projects to the
    principal point plus ``[[c, d], [e, 1]] @ (ox, oy)``, where ``(ox, oy)`` points along the
    ``(x, y)`` components of the ray and has that distance as its length. Each polynomial must
    have six coefficients and ``linear_cde`` three; other lengths raise ``ValueError``.

    Attributes:
        pixeldist_to_angle_poly: Six coefficients that map pixel distance to ``theta``.
        angle_to_pixeldist_poly: Six coefficients that map ``theta`` to pixel distance.
        max_angle: Largest ``theta`` in radians; projection marks points at or beyond it as
            invalid.
        reference_poly: Polynomial that is evaluated directly; see :class:`FThetaPolynomialType`.
        linear_cde: Coefficients ``(c, d, e)`` of the linear term; ``(1, 0, 0)`` is the identity.
    """

    pixeldist_to_angle_poly: tuple[float, ...]
    angle_to_pixeldist_poly: tuple[float, ...]
    max_angle: float
    reference_poly: FThetaPolynomialType = FThetaPolynomialType.PIXELDIST_TO_ANGLE
    linear_cde: tuple[float, ...] = (1.0, 0.0, 0.0)

    def __post_init__(self) -> None:
        # Python floats keep the lens hashable: it is part of the static camera description.
        for name in ("pixeldist_to_angle_poly", "angle_to_pixeldist_poly", "linear_cde"):
            object.__setattr__(self, name, tuple(float(v) for v in getattr(self, name)))
        object.__setattr__(self, "reference_poly", FThetaPolynomialType(self.reference_poly))
        if len(self.pixeldist_to_angle_poly) != 6 or len(self.angle_to_pixeldist_poly) != 6:
            raise ValueError("FTheta polynomials must each have length 6")
        if len(self.linear_cde) != 3:
            raise ValueError("linear_cde must have length 3")


class WindshieldDistortion(struct.PyTreeNode):
    """Windshield distortion of camera rays given by bivariate polynomials.

    A unit ray ``r`` has the angles ``phi = asin(r_x)`` and ``theta = asin(r_y)``. A horizontal
    and a vertical polynomial in ``(phi, theta)`` give the distorted angles ``phi_d`` and
    ``theta_d``, and the distorted ray is ``(sin(phi_d), sin(theta_d), z)``, where ``z`` restores
    unit length and keeps the sign of ``r_z``. The forward polynomials distort camera rays before
    projection to the image; the inverse polynomials undistort rays cast from image points.

    A polynomial of order ``n <= 5`` stores ``(n + 1) * (n + 2) / 2`` coefficients (1, 3, 6, 10, 15
    or 21), grouped by ascending power of ``theta`` and ordered by ascending power of ``phi``
    within each group: ``[1, phi, ..., phi**n, theta, phi * theta, ..., theta**n]``.

    Attributes:
        horizontal_poly: Forward polynomial of ``phi_d``.
        vertical_poly: Forward polynomial of ``theta_d``.
        horizontal_poly_inverse: Inverse polynomial of ``phi_d``.
        vertical_poly_inverse: Inverse polynomial of ``theta_d``.
    """

    horizontal_poly: Array
    vertical_poly: Array
    horizontal_poly_inverse: Array
    vertical_poly_inverse: Array


class Cameras(struct.PyTreeNode):
    """``C`` cameras that share an image size and a camera model.

    A pytree: the arrays are leaves, so ``jax.grad`` can optimize the poses, and the image size and
    the camera model are static. Leading dimensions ``...`` render a batch of scenes with their own
    cameras.

    Attributes:
        viewmats: World-to-camera matrices, ``[..., C, 4, 4]``.
        Ks: Intrinsics in pixels, ``[..., C, 3, 3]``. Not used by a LiDAR. On a GPU, they only have
            a gradient with ``method="3dgut"``.
        width: Image width in pixels. The number of columns for a LiDAR.
        height: Image height in pixels. The number of rows for a LiDAR.
        model: ``"pinhole"``, ``"ortho"``, ``"fisheye"``, ``"ftheta"`` or ``"lidar"``.
        radial_coeffs: Radial distortion, ``[..., C, 6]`` for ``"pinhole"`` (``k1`` to ``k6``) or
            ``[..., C, 4]`` for ``"fisheye"``. Missing trailing coefficients count as zero.
        tangential_coeffs: Tangential distortion of ``"pinhole"``, ``[..., C, 2]``.
        thin_prism_coeffs: Thin-prism distortion of ``"pinhole"``, ``[..., C, 4]``.
        ftheta: Lens of ``"ftheta"``.
        windshield: Distortion by a windshield in front of the camera.
        lidar: Sensor of ``"lidar"``.
        shutter: Shutter model. Other values than ``ShutterType.GLOBAL`` need ``viewmats_end``.
        viewmats_end: World-to-camera matrices at the end of a rolling-shutter exposure,
            ``[..., C, 4, 4]``.
        rays: World-space rays that replace those of the camera model, ``[..., C, H, W, 6]``: the
            origin followed by the direction of each pixel. Only ``method="3dgut"`` reads them.
    """

    viewmats: Array
    Ks: Array
    width: int = struct.field(pytree_node=False)
    height: int = struct.field(pytree_node=False)
    model: CameraModel = struct.field(pytree_node=False, default="pinhole")
    radial_coeffs: Array | None = None
    tangential_coeffs: Array | None = None
    thin_prism_coeffs: Array | None = None
    ftheta: FThetaLens | None = struct.field(pytree_node=False, default=None)
    windshield: WindshieldDistortion | None = None
    lidar: SpinningLidar | None = None
    shutter: ShutterType = struct.field(pytree_node=False, default=ShutterType.GLOBAL)
    viewmats_end: Array | None = None
    rays: Array | None = None

    @classmethod
    def from_lidar(
        cls,
        viewmats: Array,
        lidar: SpinningLidar,
        *,
        shutter: ShutterType = ShutterType.GLOBAL,
        viewmats_end: Array | None = None,
    ) -> Cameras:
        """Cameras of a spinning LiDAR: one image row per laser and one column per firing."""
        viewmats = jnp.asarray(viewmats)
        return cls(
            viewmats=viewmats,
            Ks=jnp.broadcast_to(jnp.eye(3, dtype=viewmats.dtype), (*viewmats.shape[:-2], 3, 3)),
            width=lidar.n_columns,
            height=lidar.n_rows,
            model="lidar",
            lidar=lidar,
            shutter=shutter,
            viewmats_end=viewmats_end,
        )

    @property
    def num_cameras(self) -> int:
        """Number of cameras ``C`` of each scene."""
        return int(self.viewmats.shape[-3])

    @property
    def is_plain_pinhole(self) -> bool:
        """Whether the camera model is a pinhole without distortion and rolling shutter."""
        return (
            self.model == "pinhole"
            and self.radial_coeffs is None
            and self.tangential_coeffs is None
            and self.thin_prism_coeffs is None
            and self.windshield is None
            and self.shutter == ShutterType.GLOBAL
            and self.viewmats_end is None
        )

    def validate(self) -> None:
        """Raise ``ValueError`` for shapes or settings that do not fit together."""
        if self.viewmats.shape[-2:] != (4, 4) or self.viewmats.ndim < 3:
            raise ValueError(f"viewmats must have shape [..., C, 4, 4], got {self.viewmats.shape}")
        if self.Ks.shape[-2:] != (3, 3) or self.Ks.ndim < 3:
            raise ValueError(f"Ks must have shape [..., C, 3, 3], got {self.Ks.shape}")
        if self.model not in get_args(CameraModel):
            raise ValueError(f"Unknown camera model {self.model!r}; use {get_args(CameraModel)}")
        for model, field in (("lidar", self.lidar), ("ftheta", self.ftheta)):
            if (self.model == model) != (field is not None):
                raise ValueError(f"model={model!r} and the field {model!r} belong together")
        if self.lidar is not None and (self.width, self.height) != (
            self.lidar.n_columns,
            self.lidar.n_rows,
        ):
            raise ValueError("width and height of a LiDAR are its columns and rows")
        distortion = (self.radial_coeffs, self.tangential_coeffs, self.thin_prism_coeffs)
        if self.model == "ortho" and any(c is not None for c in distortion):
            raise ValueError("model='ortho' has no radial, tangential or thin-prism distortion")
        if (self.shutter == ShutterType.GLOBAL) != (self.viewmats_end is None):
            raise ValueError("A rolling shutter and viewmats_end must be given together")
        if self.windshield is not None:
            for name, poly in vars(self.windshield).items():
                if poly.ndim != 1 or poly.shape[0] not in (1, 3, 6, 10, 15, 21):
                    raise ValueError(
                        f"windshield.{name} must be 1D with 1, 3, 6, 10, 15 or 21 coefficients, "
                        f"got {poly.shape}"
                    )


def _bivariate_order(num_coeffs: int) -> int:
    """Order of a bivariate polynomial with ``(order + 1) * (order + 2) / 2`` coefficients."""
    return (1, 3, 6, 10, 15, 21).index(num_coeffs)


def _eval_bivariate_poly(coeffs: Array, x: Array, y: Array) -> Array:
    """Evaluate a bivariate polynomial, grouped by power of ``y`` and ascending in ``x``."""
    order = _bivariate_order(int(coeffs.shape[-1]))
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


def distort_camera_ray(
    ray: Array,
    params: WindshieldDistortion | None,
    *,
    inverse: bool = False,
) -> Array:
    """Apply the windshield distortion (or its inverse) to camera rays [..., 3]."""
    if params is None:
        return ray
    h_poly = params.horizontal_poly_inverse if inverse else params.horizontal_poly
    v_poly = params.vertical_poly_inverse if inverse else params.vertical_poly

    norm = jnp.linalg.norm(ray, axis=-1, keepdims=True)
    small = norm < 1e-6
    r_unit = ray / jnp.where(small, 1.0, norm)
    phi = jnp.arcsin(jnp.clip(r_unit[..., 0], -1.0, 1.0))
    theta = jnp.arcsin(jnp.clip(r_unit[..., 1], -1.0, 1.0))
    adj_phi = _eval_bivariate_poly(h_poly, phi, theta)
    adj_theta = _eval_bivariate_poly(v_poly, phi, theta)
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


def mid_exposure_points(cameras: Cameras, points: Array) -> Array:
    """World points [..., C or 1, N, 3] in camera space at half of the exposure, [..., C, N, 3]."""
    pose = viewmat_to_pose7(cameras.viewmats.astype(points.dtype))
    if cameras.shutter != ShutterType.GLOBAL and cameras.viewmats_end is not None:
        end = viewmat_to_pose7(cameras.viewmats_end.astype(points.dtype))
        pose = interpolate_pose7(pose, end, jnp.full(pose.shape[:-1], 0.5, points.dtype))
    return world_point_to_cam_pose7(pose[..., None, :], points)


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
    shutter: ShutterType,
) -> Array:
    """Compute per-pixel relative frame time in [0, 1] matching gsplat's Cameras.cuh."""
    if shutter == ShutterType.GLOBAL:
        return jnp.zeros_like(px)
    if shutter == ShutterType.ROLLING_TOP_TO_BOTTOM:
        return jnp.floor(py) / float(height - 1) if height > 1 else jnp.full_like(py, 0.5)
    if shutter == ShutterType.ROLLING_LEFT_TO_RIGHT:
        return jnp.floor(px) / float(width - 1) if width > 1 else jnp.full_like(px, 0.5)
    if shutter == ShutterType.ROLLING_BOTTOM_TO_TOP:
        return (
            (float(height) - jnp.ceil(py)) / float(height - 1)
            if height > 1
            else jnp.full_like(py, 0.5)
        )
    if shutter == ShutterType.ROLLING_RIGHT_TO_LEFT:
        return (
            (float(width) - jnp.ceil(px)) / float(width - 1)
            if width > 1
            else jnp.full_like(px, 0.5)
        )
    raise ValueError(f"Unknown shutter: {shutter}")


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


def _pad_last(arr: Array | None, target_len: int, bc_shape: tuple[int, ...]) -> Array:
    """Broadcast ``arr`` to ``(*bc_shape, -1)`` and zero-pad or slice its last axis."""
    if arr is None:
        return jnp.zeros((*bc_shape, target_len), dtype=jnp.float32)
    a = jnp.asarray(arr, dtype=jnp.float32)
    c = jnp.broadcast_to(a, (*bc_shape, a.shape[-1]))
    if c.shape[-1] < target_len:
        pad_w = [(0, 0)] * (c.ndim - 1) + [(0, target_len - c.shape[-1])]
        c = jnp.pad(c, pad_w)
    return c[..., :target_len]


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

    def __init__(self, cameras: Cameras):
        self.width = int(cameras.width)
        self.height = int(cameras.height)
        self.shutter = ShutterType(cameras.shutter)
        self.windshield = cameras.windshield
        self.fx = cameras.Ks[..., 0, 0]
        self.fy = cameras.Ks[..., 1, 1]
        self.cx = cameras.Ks[..., 0, 2]
        self.cy = cameras.Ks[..., 1, 2]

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
        return shutter_relative_frame_time(px, py, self.width, self.height, self.shutter)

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
        if self.shutter == ShutterType.GLOBAL or pose_end is None:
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
        if self.shutter == ShutterType.GLOBAL or pose_end is None:
            pose = pose_start
        else:
            tau = jnp.clip(self.relative_time(px, py), 0.0, 1.0)
            pose = interpolate_pose7(pose_start, pose_end, tau)
        o_w, d_w = cam_ray_to_world_pose7(pose, dir_c, origin_c)
        return o_w, safe_normalize(d_w), valid


class PerfectPinholeCameraModel(_BaseCamera):
    def camera_ray_to_image_point(self, cam_pts: Array, margin_factor: float = 0.0):
        pts = distort_camera_ray(cam_pts, self.windshield, inverse=False)
        x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
        pos_z = z > 0.0
        safe_z = jnp.where(pos_z, z, 1.0)
        u = (x / safe_z) * self.fx + self.cx
        v = (y / safe_z) * self.fy + self.cy
        valid = pos_z & _in_bounds(u, v, self.width, self.height, margin_factor)
        return jnp.where(pos_z[..., None], jnp.stack([u, v], axis=-1), 0.0), valid

    def image_point_to_camera_ray(self, px: Array, py: Array):
        d = safe_normalize(
            jnp.stack(
                [(px - self.cx) / self.fx, (py - self.cy) / self.fy, jnp.ones_like(px)], axis=-1
            )
        )
        d = distort_camera_ray(d, self.windshield, inverse=True)
        return safe_normalize(d), jnp.ones(px.shape, dtype=jnp.bool_), None


class OrthographicCameraModel(_BaseCamera):
    def camera_ray_to_image_point(self, cam_pts: Array, margin_factor: float = 0.0):
        x, y, z = cam_pts[..., 0], cam_pts[..., 1], cam_pts[..., 2]
        pos_z = z > 0.0
        if self.windshield is not None:
            proxy = jnp.stack([x, y, jnp.ones_like(z)], axis=-1)
            dist = distort_camera_ray(proxy, self.windshield, inverse=False)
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
        if self.windshield is not None:
            proxy = jnp.stack([ox, oy, jnp.ones_like(px)], axis=-1)
            undist = distort_camera_ray(proxy, self.windshield, inverse=True)
            safe_z = jnp.where(undist[..., 2] > 1e-8, undist[..., 2], 1.0)
            origin_c = jnp.stack(
                [undist[..., 0] / safe_z, undist[..., 1] / safe_z, jnp.zeros_like(px)], axis=-1
            )
        return dir_c, jnp.ones(px.shape, dtype=jnp.bool_), origin_c


class OpenCVPinholeCameraModel(_BaseCamera):
    def __init__(self, cameras: Cameras):
        super().__init__(cameras)
        batch, dtype = cameras.Ks.shape[:-2], cameras.Ks.dtype
        self.radial = _pad_coeffs(cameras.radial_coeffs, 6, batch, dtype)
        self.tangential = _pad_coeffs(cameras.tangential_coeffs, 2, batch, dtype)
        self.thin_prism = _pad_coeffs(cameras.thin_prism_coeffs, 4, batch, dtype)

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
        pts = distort_camera_ray(cam_pts, self.windshield, inverse=False)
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

        ray = safe_normalize(jnp.stack([u, v, jnp.ones_like(u)], axis=-1))
        ray = distort_camera_ray(ray, self.windshield, inverse=True)
        return safe_normalize(ray), valid, None


class OpenCVFisheyeCameraModel(_BaseCamera):
    def __init__(self, cameras: Cameras):
        super().__init__(cameras)
        Ks = cameras.Ks
        batch = Ks.shape[:-2]
        self.radial = _pad_coeffs(cameras.radial_coeffs, 4, batch, Ks.dtype)
        # Coefficients in theta**2 of radius(theta) / theta and of the derivative of the radius.
        ones = jnp.ones((*batch, 1), dtype=Ks.dtype)
        self.coeffs = jnp.concatenate([ones, self.radial], axis=-1)
        self.derivative_coeffs = jnp.concatenate(
            [
                ones,
                3.0 * self.radial[..., 0:1],
                5.0 * self.radial[..., 1:2],
                7.0 * self.radial[..., 2:3],
                9.0 * self.radial[..., 3:4],
            ],
            axis=-1,
        )
        # Compute max_angle per camera (smallest positive root of f'(theta)=0, clamped to diag FOV)
        self.max_angle = self._compute_max_angle(Ks, self.radial, self.width, self.height)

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

    def _radius(self, theta: Array) -> Array:
        return theta * _horner(self.coeffs, theta * theta)

    def camera_ray_to_image_point(self, cam_pts: Array, margin_factor: float = 0.0):
        pts = distort_camera_ray(cam_pts, self.windshield, inverse=False)
        x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
        pos_z = z > 0.0
        eps = float(jnp.finfo(pts.dtype).eps)
        r_xy = jnp.maximum(_numerically_stable_norm2(x, y), eps)
        theta_full = jnp.arctan2(r_xy, z)
        theta = jnp.minimum(theta_full, self.max_angle)
        delta = self._radius(theta) / r_xy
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
        theta, converged = _solve_monotonic(
            self._radius,
            lambda t: _horner(self.derivative_coeffs, t * t),
            y=delta,
            x=scale * delta,
            n_iters=20,
        )
        small = delta < 1e-6
        safe_delta = jnp.where(small, 1.0, delta)
        sin_t = jnp.sin(theta)
        cos_t = jnp.cos(theta)
        ray_nonzero = jnp.stack([sin_t * ux / safe_delta, sin_t * uy / safe_delta, cos_t], axis=-1)
        ray_zero = jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=px.dtype), ray_nonzero.shape)
        ray = jnp.where(small[..., None], ray_zero, ray_nonzero)
        ray = distort_camera_ray(ray, self.windshield, inverse=True)
        valid = small | ((theta >= 0.0) & (theta < self.max_angle) & converged)
        return safe_normalize(ray), valid, None


class FThetaCameraModel(_BaseCamera):
    def __init__(self, cameras: Cameras):
        super().__init__(cameras)
        assert cameras.ftheta is not None
        lens, Ks = cameras.ftheta, cameras.Ks
        # FTheta convention adds +0.5 to principal point to match pixel-center coords
        self.cx = Ks[..., 0, 2] + 0.5
        self.cy = Ks[..., 1, 2] + 0.5
        self.reference_poly = lens.reference_poly
        self.max_angle = float(lens.max_angle)
        c, d, e = lens.linear_cde
        self.lin_c = float(c)
        self.lin_d = float(d)
        self.lin_e = float(e)
        dtype = Ks.dtype
        p2a = jnp.asarray(lens.pixeldist_to_angle_poly, dtype=dtype)
        a2p = jnp.asarray(lens.angle_to_pixeldist_poly, dtype=dtype)
        self.angle = functools.partial(_horner, p2a)
        self.distance = functools.partial(_horner, a2p)
        self.d_angle = functools.partial(_horner, p2a[1:] * jnp.arange(1, 6, dtype=dtype))
        self.d_distance = functools.partial(_horner, a2p[1:] * jnp.arange(1, 6, dtype=dtype))

    def camera_ray_to_image_point(self, cam_pts: Array, margin_factor: float = 0.0):
        pts = distort_camera_ray(cam_pts, self.windshield, inverse=False)
        x, y, z = pts[..., 0], pts[..., 1], pts[..., 2]
        eps = float(jnp.finfo(pts.dtype).eps)
        r_xy = jnp.maximum(_numerically_stable_norm2(x, y), eps)
        theta_full = jnp.arctan2(r_xy, z)
        theta = jnp.minimum(theta_full, self.max_angle)
        if self.reference_poly == FThetaPolynomialType.ANGLE_TO_PIXELDIST:
            delta = self.distance(theta)
        else:
            delta, _ = _solve_monotonic(
                self.angle, self.d_angle, y=theta, x=self.distance(theta), n_iters=3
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
            theta = self.angle(delta)
            converged = jnp.ones(px.shape, dtype=jnp.bool_)
        else:
            theta, converged = _solve_monotonic(
                self.distance, self.d_distance, y=delta, x=self.angle(delta), n_iters=3
            )
        small = (delta < 1e-6) | (~converged)
        safe_delta = jnp.where(small, 1.0, delta)
        sin_t = jnp.sin(theta)
        cos_t = jnp.cos(theta)
        ray_nz = safe_normalize(
            jnp.stack([sin_t * ux / safe_delta, sin_t * uy / safe_delta, cos_t], axis=-1)
        )
        ray_z = jnp.broadcast_to(jnp.array([0.0, 0.0, 1.0], dtype=px.dtype), ray_nz.shape)
        ray = jnp.where(small[..., None], ray_z, ray_nz)
        ray = distort_camera_ray(ray, self.windshield, inverse=True)
        return safe_normalize(ray), converged, None


class SpinningLidarCameraModel(_BaseCamera):
    """Spinning LiDAR camera wrapper for UT projection and Eval3D ray generation."""

    def __init__(self, cameras: Cameras):
        super().__init__(cameras)
        assert cameras.lidar is not None
        self.lidar = cameras.lidar

    def camera_ray_to_image_point(self, cam_pts: Array, margin_factor: float = 0.0):
        ray = safe_normalize(cam_pts)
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
        ray = safe_normalize(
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
        if self.shutter == ShutterType.GLOBAL or self.lidar.n_columns <= 1:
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


def create_camera_model(cameras: Cameras) -> _BaseCamera:
    """Ray and projection functions of ``cameras``; its arrays broadcast against the points."""
    if cameras.model == "lidar":
        return SpinningLidarCameraModel(cameras)
    if cameras.model == "ortho":
        return OrthographicCameraModel(cameras)
    if cameras.model == "fisheye":
        return OpenCVFisheyeCameraModel(cameras)
    if cameras.model == "ftheta":
        return FThetaCameraModel(cameras)
    if cameras.model != "pinhole":
        raise ValueError(f"Unsupported camera model: {cameras.model!r}")
    if (
        cameras.radial_coeffs is None
        and cameras.tangential_coeffs is None
        and cameras.thin_prism_coeffs is None
    ):
        return PerfectPinholeCameraModel(cameras)
    return OpenCVPinholeCameraModel(cameras)


class KernelCameras(NamedTuple):
    """Camera description that the unscented transform kernels of both GPU back ends read."""

    pose_start: Array  # [..., C, 7]
    pose_end: Array  # [..., C, 7], or [1] with a global shutter
    pose_mid: Array  # [..., C, 7]
    params: Array  # [..., C, 16]
    extra: Array  # [16]
    windshield: Array  # [42], or [1] without a windshield
    lidar_columns: Array  # flattened angles_to_columns_map, or [1]
    mode: int
    shutter: int
    has_shutter: bool
    has_windshield: bool
    windshield_h_order: int
    windshield_v_order: int
    ftheta_reference: int
    lidar_h_ccw: bool
    lidar_v_ccw: bool
    lidar_h_map: int
    lidar_w_map: int


# Values of ``KernelCameras.mode``.
CAM_PINHOLE = 0
CAM_OPENCV_PINHOLE = 1
CAM_ORTHO = 2
CAM_FISHEYE = 3
CAM_FTHETA = 4
CAM_LIDAR = 5


def kernel_cameras(cameras: Cameras, batch_shape: tuple[int, ...]) -> KernelCameras:
    """Prepare ``cameras`` for the unscented transform kernels of the Pallas and CuTe back ends."""
    bc_shape = (*batch_shape, cameras.num_cameras)
    shutter = ShutterType(cameras.shutter)
    has_shutter = shutter != ShutterType.GLOBAL and cameras.viewmats_end is not None

    vm0 = jnp.broadcast_to(jnp.asarray(cameras.viewmats, dtype=jnp.float32), (*bc_shape, 4, 4))
    p0 = viewmat_to_pose7(vm0)
    if has_shutter:
        vm1 = jnp.broadcast_to(
            jnp.asarray(cameras.viewmats_end, dtype=jnp.float32), (*bc_shape, 4, 4)
        )
        p1 = viewmat_to_pose7(vm1)
        p_mid = interpolate_pose7(p0, p1, jnp.full(bc_shape, 0.5, dtype=jnp.float32))
    else:
        p1 = jnp.zeros((1,), dtype=jnp.float32)
        p_mid = p0

    Ks_b = jnp.broadcast_to(jnp.asarray(cameras.Ks, dtype=jnp.float32), (*bc_shape, 3, 3))
    fx = Ks_b[..., 0, 0]
    fy = Ks_b[..., 1, 1]
    cx = Ks_b[..., 0, 2]
    cy = Ks_b[..., 1, 2]

    extra = jnp.zeros((16,), dtype=jnp.float32)
    lidar_columns = jnp.zeros((1,), dtype=jnp.int32)
    ftheta_reference = 0
    lidar_h_ccw = lidar_v_ccw = True
    lidar_h_map = lidar_w_map = 1

    def intrinsics() -> Array:
        return (
            jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
            .at[..., 0]
            .set(fx)
            .at[..., 1]
            .set(fy)
            .at[..., 2]
            .set(cx)
            .at[..., 3]
            .set(cy)
        )

    if cameras.model == "pinhole":
        if (
            cameras.radial_coeffs is None
            and cameras.tangential_coeffs is None
            and cameras.thin_prism_coeffs is None
        ):
            mode = CAM_PINHOLE
            params = intrinsics()
        else:
            mode = CAM_OPENCV_PINHOLE
            rad6 = _pad_last(cameras.radial_coeffs, 6, bc_shape)
            tan2 = _pad_last(cameras.tangential_coeffs, 2, bc_shape)
            tp4 = _pad_last(cameras.thin_prism_coeffs, 4, bc_shape)
            params = jnp.concatenate(
                [fx[..., None], fy[..., None], cx[..., None], cy[..., None], rad6, tan2, tp4],
                axis=-1,
            )
    elif cameras.model == "ortho":
        mode = CAM_ORTHO
        params = intrinsics()
    elif cameras.model == "fisheye":
        mode = CAM_FISHEYE
        rad4 = _pad_last(cameras.radial_coeffs, 4, bc_shape)
        max_angle = OpenCVFisheyeCameraModel._compute_max_angle(
            Ks_b, rad4, cameras.width, cameras.height
        )
        params = intrinsics().at[..., 4:8].set(rad4).at[..., 8].set(max_angle)
    elif cameras.model == "ftheta":
        lens = cameras.ftheta
        assert lens is not None
        mode = CAM_FTHETA
        ftheta_reference = int(lens.reference_poly == FThetaPolynomialType.ANGLE_TO_PIXELDIST)
        params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        params = params.at[..., 2].set(cx + 0.5).at[..., 3].set(cy + 0.5)
        extra = jnp.asarray(
            [
                *lens.pixeldist_to_angle_poly,
                *lens.angle_to_pixeldist_poly,
                float(lens.max_angle),
                *lens.linear_cde,
            ],
            dtype=jnp.float32,
        )
    elif cameras.model == "lidar":
        lidar = cameras.lidar
        assert lidar is not None
        mode = CAM_LIDAR
        params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        lidar_h_ccw = lidar.fov_horiz_rad.direction == SpinningDirection.COUNTER_CLOCKWISE
        lidar_v_ccw = lidar.fov_vert_rad.direction == SpinningDirection.COUNTER_CLOCKWISE
        extra = extra.at[:5].set(
            jnp.array(
                [
                    float(lidar.fov_horiz_rad.start),
                    float(lidar.fov_horiz_rad.span),
                    float(lidar.fov_vert_rad.start),
                    float(lidar.fov_vert_rad.span),
                    float(lidar.n_columns),
                ],
                dtype=jnp.float32,
            )
        )
        if has_shutter:
            a2c = jnp.asarray(lidar.angles_to_columns_map, dtype=jnp.int32)
            lidar_h_map, lidar_w_map = int(a2c.shape[0]), int(a2c.shape[1])
            lidar_columns = a2c.reshape(-1)
    else:
        raise ValueError(f"Unsupported camera model: {cameras.model!r}")

    windshield = cameras.windshield if cameras.model != "lidar" else None
    h_order = v_order = 0
    windshield_coeffs = jnp.zeros((1,), dtype=jnp.float32)
    if windshield is not None:
        hp, vp = windshield.horizontal_poly, windshield.vertical_poly
        h_order = _bivariate_order(int(hp.shape[-1]))
        v_order = _bivariate_order(int(vp.shape[-1]))
        hp_pad = jnp.pad(hp.astype(jnp.float32), (0, 21 - int(hp.shape[-1])))
        vp_pad = jnp.pad(vp.astype(jnp.float32), (0, 21 - int(vp.shape[-1])))
        windshield_coeffs = jnp.concatenate([hp_pad, vp_pad], axis=0)

    return KernelCameras(
        pose_start=p0,
        pose_end=p1,
        pose_mid=p_mid,
        params=params,
        extra=extra,
        windshield=windshield_coeffs,
        lidar_columns=lidar_columns,
        mode=mode,
        shutter=int(shutter),
        has_shutter=has_shutter,
        has_windshield=windshield is not None,
        windshield_h_order=h_order,
        windshield_v_order=v_order,
        ftheta_reference=ftheta_reference,
        lidar_h_ccw=lidar_h_ccw,
        lidar_v_ccw=lidar_v_ccw,
        lidar_h_map=lidar_h_map,
        lidar_w_map=lidar_w_map,
    )
