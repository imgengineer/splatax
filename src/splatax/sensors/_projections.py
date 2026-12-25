# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Projections of cameras as pytrees of their parameters.

Inverse functions without a closed form are found by iterations that are not differentiated,
followed by one Newton step whose derivative is that of the exact inverse.
"""

from __future__ import annotations

import math
from typing import Any

import jax
import jax.numpy as jnp
from flax import struct
from jax import Array

from .._src.cameras import FThetaPolynomialType, WindshieldDistortion, _eval_bivariate_poly

_EPS = 1e-12


def _normalize(v: Array) -> Array:
    sq = jnp.sum(v * v, axis=-1, keepdims=True)
    return jnp.where(sq > 0.0, v * jax.lax.rsqrt(jnp.maximum(sq, 1e-20)), jnp.zeros_like(v))


def _nonzero(x: Array) -> Array:
    return jnp.where(jnp.abs(x) >= _EPS, x, jnp.where(x < 0.0, -_EPS, _EPS))


def _length(x: Array, y: Array) -> Array:
    return jnp.sqrt(jnp.maximum(x * x + y * y, 1e-24))


def _polynomial(x: Array, coeffs: Array) -> Array:
    """``coeffs[0] + coeffs[1] * x + ...``"""
    result = jnp.zeros_like(x)
    for i in reversed(range(coeffs.shape[0])):
        result = coeffs[i] + x * result
    return result


def _derivative(x: Array, coeffs: Array) -> Array:
    degrees = jnp.arange(1, coeffs.shape[0], dtype=coeffs.dtype)
    return _polynomial(x, coeffs[1:] * degrees)


def _inside(points: Array, resolution: tuple[int, int]) -> Array:
    size = jnp.asarray(resolution, dtype=points.dtype)
    return jnp.all(jnp.isfinite(points) & (points >= 0.0) & (points < size), axis=-1)


def _check_shapes(params: Any, **shapes: tuple[int, ...]) -> None:
    for name, shape in shapes.items():
        if jnp.shape(getattr(params, name)) != shape:
            got = jnp.shape(getattr(params, name))
            raise ValueError(f"{type(params).__name__}.{name} needs shape {shape}, got {got}")


def _scaled_center(center: Array, scale: Array, offset: Array) -> Array:
    """Transform a point given relative to the center of the first pixel."""
    return (center + 0.5) * scale - 0.5 - offset


class OpenCVPinholeProjection(struct.PyTreeNode):
    """Pinhole projection with the radial, tangential and thin prism distortion of OpenCV.

    Attributes:
        focal_length: ``(fx, fy)`` in pixels.
        principal_point: ``(cx, cy)`` in pixels, measured from the corner of the image.
        radial_coeffs: ``(k1, k2, k3, k4, k5, k6)``.
        tangential_coeffs: ``(p1, p2)``.
        thin_prism_coeffs: ``(s1, s2, s3, s4)``.
        resolution: ``(width, height)`` of the image in pixels.
    """

    focal_length: Array
    principal_point: Array
    radial_coeffs: Array
    tangential_coeffs: Array
    thin_prism_coeffs: Array
    resolution: tuple[int, int] = struct.field(pytree_node=False)

    def validate(self) -> None:
        """Raise ``ValueError`` for parameters with wrong shapes."""
        _check_shapes(
            self,
            focal_length=(2,),
            principal_point=(2,),
            radial_coeffs=(6,),
            tangential_coeffs=(2,),
            thin_prism_coeffs=(4,),
        )

    def _distortion(self, x: Array, y: Array) -> tuple[Array, Array, Array]:
        """Radial factor and offsets of points in the plane at depth 1."""
        k, p, s = self.radial_coeffs, self.tangential_coeffs, self.thin_prism_coeffs
        r2 = x * x + y * y
        radial = (1.0 + r2 * (k[0] + r2 * (k[1] + r2 * k[2]))) / _nonzero(
            1.0 + r2 * (k[3] + r2 * (k[4] + r2 * k[5]))
        )
        dx = p[0] * 2.0 * x * y + p[1] * (r2 + 2.0 * x * x) + r2 * (s[0] + r2 * s[1])
        dy = p[0] * (r2 + 2.0 * y * y) + p[1] * 2.0 * x * y + r2 * (s[2] + r2 * s[3])
        return radial, dx, dy

    def project(self, rays: Array) -> tuple[Array, Array]:
        """Image points ``(..., 2)`` of camera rays ``(..., 3)``, and whether they are valid.

        Points whose radial distortion is not between 0.8 and 1.2, where the polynomials are not
        reliable, are moved outside the image.
        """
        in_front = rays[..., 2] > 0.0
        z = jnp.where(in_front, rays[..., 2], 1.0)
        xy = rays[..., :2] / z[..., None]
        x, y = xy[..., 0], xy[..., 1]
        radial, dx, dy = self._distortion(x, y)
        distorted = xy * radial[..., None] + jnp.stack([dx, dy], axis=-1)
        points = distorted * _nonzero(self.focal_length) + self.principal_point

        r2 = x * x + y * y
        diagonal = jnp.asarray(math.hypot(*self.resolution), dtype=rays.dtype)
        inverse_length = jnp.where(r2 > 0.0, jax.lax.rsqrt(jnp.maximum(r2, 1e-20)), 0.0)
        outside = xy * diagonal * inverse_length[..., None] + self.principal_point
        unreliable = (radial < 0.8) | (radial > 1.2)
        points = jnp.where(unreliable[..., None], outside, points)
        points = jnp.where(in_front[..., None], points, 0.0)
        return points, in_front & _inside(points, self.resolution)

    def unproject(self, points: Array) -> Array:
        """Unit camera rays ``(..., 3)`` of image points ``(..., 2)``."""
        target = (points - self.principal_point) / _nonzero(self.focal_length)
        x0, y0 = target[..., 0], target[..., 1]
        fixed = jax.lax.stop_gradient(self)
        x_fixed, y_fixed = jax.lax.stop_gradient((x0, y0))

        def step(_: int, xy: tuple[Array, Array]) -> tuple[Array, Array]:
            radial, dx, dy = fixed._distortion(*xy)
            return (x_fixed - dx) / _nonzero(radial), (y_fixed - dy) / _nonzero(radial)

        x, y = jax.lax.fori_loop(0, 10, step, (x_fixed, y_fixed))

        def distort(params: OpenCVPinholeProjection, x: Array, y: Array) -> tuple[Array, Array]:
            radial, dx, dy = params._distortion(x, y)
            return x * radial + dx, y * radial + dy

        one, zero = jnp.ones_like(x), jnp.zeros_like(x)
        _, (xx, yx) = jax.jvp(lambda x, y: distort(fixed, x, y), (x, y), (one, zero))
        _, (xy, yy) = jax.jvp(lambda x, y: distort(fixed, x, y), (x, y), (zero, one))
        det = xx * yy - xy * yx
        regular = jnp.abs(det) >= 1e-8
        inverse = jnp.where(regular, 1.0 / jnp.where(regular, det, 1.0), 0.0)
        x_error, y_error = distort(self, x, y)
        x_error, y_error = x_error - x0, y_error - y0
        x = x - inverse * (yy * x_error - xy * y_error)
        y = y - inverse * (xx * y_error - yx * x_error)
        return _normalize(jnp.stack([x, y, one], axis=-1))

    def transform(
        self, scale: Array, offset: Array, resolution: tuple[int, int]
    ) -> OpenCVPinholeProjection:
        """Projection to an image that is scaled and then cropped by ``offset`` pixels."""
        return self.replace(
            focal_length=self.focal_length * scale,
            principal_point=self.principal_point * scale - offset,
            resolution=resolution,
        )


class OpenCVFisheyeProjection(struct.PyTreeNode):
    """Equidistant fisheye projection of OpenCV.

    Attributes:
        principal_point: ``(cx, cy)`` in pixels, measured from the corner of the image.
        focal_length: ``(fx, fy)`` in pixels.
        forward_poly: ``(k1, k2, k3, k4)`` of the distance from the principal point
            ``theta * (1 + k1 * theta^2 + ... + k4 * theta^8)``.
        approx_backward_factor: Angle divided by the distance, where the iteration for the
            inverse starts, scalar.
        resolution: ``(width, height)`` of the image in pixels.
        newton_iterations: Number of iterations for the inverse.
        max_angle: Largest angle to the optical axis in radians.
        min_2d_norm: Distance from the principal point below which the ray is the optical axis.
    """

    principal_point: Array
    focal_length: Array
    forward_poly: Array
    approx_backward_factor: Array
    resolution: tuple[int, int] = struct.field(pytree_node=False)
    newton_iterations: int = struct.field(pytree_node=False, default=10)
    max_angle: float = struct.field(pytree_node=False, default=math.pi / 2)
    min_2d_norm: float = struct.field(pytree_node=False, default=1e-6)

    def validate(self) -> None:
        """Raise ``ValueError`` for parameters with wrong shapes."""
        _check_shapes(
            self,
            principal_point=(2,),
            focal_length=(2,),
            forward_poly=(4,),
            approx_backward_factor=(),
        )

    def _distance(self, theta: Array) -> Array:
        t2 = theta * theta
        return theta * (1.0 + t2 * _polynomial(t2, self.forward_poly))

    def _distance_derivative(self, theta: Array) -> Array:
        t2 = theta * theta
        factors = jnp.array([3.0, 5.0, 7.0, 9.0], dtype=self.forward_poly.dtype)
        return 1.0 + t2 * _polynomial(t2, self.forward_poly * factors)

    def project(self, rays: Array) -> tuple[Array, Array]:
        """Image points ``(..., 2)`` of camera rays ``(..., 3)``, and whether they are valid."""
        in_front = rays[..., 2] > 0.0
        length = jnp.maximum(_length(rays[..., 0], rays[..., 1]), 1e-6)
        theta = jnp.arctan2(length, jnp.where(in_front, rays[..., 2], 1.0))
        scale = self._distance(jnp.minimum(theta, self.max_angle)) / length
        points = self.focal_length * scale[..., None] * rays[..., :2] + self.principal_point
        valid = in_front & _inside(points, self.resolution)
        return jnp.where(valid[..., None], points, 0.0), valid

    def unproject(self, points: Array) -> Array:
        """Unit camera rays ``(..., 3)`` of image points ``(..., 2)``."""
        xy = (points - self.principal_point) / self.focal_length
        length = _length(xy[..., 0], xy[..., 1])
        central = length <= self.min_2d_norm
        length = jnp.where(central, 1.0, length)
        fixed, target = jax.lax.stop_gradient((self, length))

        def step(_: int, theta: Array) -> Array:
            slope = fixed._distance_derivative(theta)
            slope = jnp.where(jnp.abs(slope) > _EPS, slope, 1.0)
            return theta - (fixed._distance(theta) - target) / slope

        start = fixed.approx_backward_factor * target
        theta = jax.lax.fori_loop(0, self.newton_iterations, step, start)
        slope = fixed._distance_derivative(theta)
        regular = jnp.abs(slope) > 1e-10
        inverse = jnp.where(regular, 1.0 / jnp.where(regular, slope, 1.0), 0.0)
        theta = theta - (self._distance(theta) - length) * inverse
        return _ray_at_angle(theta, xy / length[..., None], central)

    def transform(
        self, scale: Array, offset: Array, resolution: tuple[int, int]
    ) -> OpenCVFisheyeProjection:
        """Projection to an image that is scaled and then cropped by ``offset`` pixels."""
        focal_length = self.focal_length * scale
        reach = jnp.max(jnp.asarray(resolution, dtype=focal_length.dtype) / 2.0 / focal_length)
        return self.replace(
            principal_point=_scaled_center(self.principal_point, scale, offset),
            focal_length=focal_length,
            approx_backward_factor=self.max_angle / reach,
            resolution=resolution,
        )


def _ray_at_angle(theta: Array, direction: Array, central: Array) -> Array:
    """Unit ray at an angle ``theta`` to the optical axis towards a 2D ``direction``."""
    ray = jnp.concatenate(
        [direction * jnp.sin(theta)[..., None], jnp.cos(theta)[..., None]], axis=-1
    )
    axis = jnp.array([0.0, 0.0, 1.0], dtype=ray.dtype)
    return jnp.where(central[..., None], axis, _normalize(ray))


class FThetaProjection(struct.PyTreeNode):
    """Fisheye projection with polynomials between angle and distance.

    Attributes:
        principal_point: ``(cx, cy)`` in pixels, measured from the center of the first pixel.
        pixeldist_to_angle_poly: Coefficients of the angle to the optical axis in radians as a
            polynomial of the distance from the principal point in pixels, lowest degree first,
            ``(D,)``.
        angle_to_pixeldist_poly: Coefficients of the inverse function, ``(E,)``.
        A: ``(a, b, c, d)`` of the matrix ``[[a, b], [c, d]]`` that transforms offsets from the
            principal point.
        resolution: ``(width, height)`` of the image in pixels.
        reference_poly: The exact polynomial. The other one is where the iteration that inverts
            it starts.
        newton_iterations: Number of iterations.
        max_angle: Largest angle to the optical axis in radians.
        min_2d_norm: Distance from the principal point below which the ray is the optical axis.
    """

    principal_point: Array
    pixeldist_to_angle_poly: Array
    angle_to_pixeldist_poly: Array
    A: Array
    resolution: tuple[int, int] = struct.field(pytree_node=False)
    reference_poly: FThetaPolynomialType = struct.field(
        pytree_node=False, default=FThetaPolynomialType.PIXELDIST_TO_ANGLE
    )
    newton_iterations: int = struct.field(pytree_node=False, default=3)
    max_angle: float = struct.field(pytree_node=False, default=math.pi / 2)
    min_2d_norm: float = struct.field(pytree_node=False, default=1e-6)

    def validate(self) -> None:
        """Raise ``ValueError`` for parameters with wrong shapes."""
        _check_shapes(self, principal_point=(2,), A=(4,))
        for name in ("pixeldist_to_angle_poly", "angle_to_pixeldist_poly"):
            if jnp.ndim(getattr(self, name)) != 1:
                raise ValueError(f"FThetaProjection.{name} needs one dimension")

    def _invert(self, exact: Array, approximate: Array, value: Array) -> Array:
        """``x`` for which the polynomial ``exact`` has the given ``value``."""
        coeffs, target = jax.lax.stop_gradient((exact, value))

        def slope_at(x: Array) -> tuple[Array, Array]:
            slope = _derivative(x, coeffs)
            regular = jnp.abs(slope) >= 1e-10
            return jnp.where(regular, slope, 1.0), regular

        def step(_: int, x: Array) -> Array:
            slope, regular = slope_at(x)
            return x - jnp.where(regular, (_polynomial(x, coeffs) - target) / slope, 0.0)

        start = _polynomial(target, jax.lax.stop_gradient(approximate))
        x = jnp.maximum(jax.lax.fori_loop(0, self.newton_iterations, step, start), 0.0)
        return x - (_polynomial(x, exact) - value) / slope_at(x)[0]

    def project(self, rays: Array) -> tuple[Array, Array]:
        """Image points ``(..., 2)`` of camera rays ``(..., 3)``, and whether they are valid."""
        in_front = rays[..., 2] > 0.0
        axis = jnp.array([0.0, 0.0, 1.0], dtype=rays.dtype)
        rays = _normalize(jnp.where(in_front[..., None], rays, axis))
        length = _length(rays[..., 0], rays[..., 1])
        # arccos(z) would round to 0 close to the axis, where its gradient is not finite either.
        theta = jnp.arctan2(length, rays[..., 2])
        if self.reference_poly == FThetaPolynomialType.ANGLE_TO_PIXELDIST:
            distance = _polynomial(theta, self.angle_to_pixeldist_poly)
        else:
            distance = self._invert(
                self.pixeldist_to_angle_poly, self.angle_to_pixeldist_poly, theta
            )

        central = length <= self.min_2d_norm
        offset = rays[..., :2] * (distance / jnp.where(central, 1.0, length))[..., None]
        x, y = offset[..., 0], offset[..., 1]
        a, b, c, d = self.A
        offset = jnp.stack([a * x + b * y, c * x + d * y], axis=-1)
        points = self.principal_point + jnp.where(central[..., None], 0.0, offset)
        valid = in_front & (theta <= self.max_angle)
        points = jnp.where(valid[..., None], points, 0.0)
        return points, valid & _inside(points, self.resolution)

    def unproject(self, points: Array) -> Array:
        """Unit camera rays ``(..., 3)`` of image points ``(..., 2)``."""
        offset = points - self.principal_point
        x, y = offset[..., 0], offset[..., 1]
        a, b, c, d = self.A
        det = a * d - b * c
        inverse = 1.0 / jnp.where(jnp.abs(det) > _EPS, det, 1.0)
        xy = jnp.stack([d * x - b * y, a * y - c * x], axis=-1) * inverse
        length = _length(xy[..., 0], xy[..., 1])
        central = length <= self.min_2d_norm
        length = jnp.where(central, 1.0, length)
        if self.reference_poly == FThetaPolynomialType.PIXELDIST_TO_ANGLE:
            theta = _polynomial(length, self.pixeldist_to_angle_poly)
        else:
            theta = self._invert(self.angle_to_pixeldist_poly, self.pixeldist_to_angle_poly, length)
        return _ray_at_angle(theta, xy / length[..., None], central)

    def transform(
        self, scale: Array, offset: Array, resolution: tuple[int, int]
    ) -> FThetaProjection:
        """Projection to an image that is scaled and then cropped by ``offset`` pixels."""
        ratio = scale[0] / scale[1]
        powers = jnp.arange(
            self.pixeldist_to_angle_poly.shape[0], dtype=self.pixeldist_to_angle_poly.dtype
        )
        return self.replace(
            principal_point=_scaled_center(self.principal_point, scale, offset),
            angle_to_pixeldist_poly=self.angle_to_pixeldist_poly * scale[1],
            pixeldist_to_angle_poly=self.pixeldist_to_angle_poly * (1.0 / scale[1]) ** powers,
            A=self.A * jnp.stack([ratio, ratio, jnp.ones_like(ratio), jnp.ones_like(ratio)]),
            resolution=resolution,
        )


def through_windshield(
    rays: Array, windshield: WindshieldDistortion | None, *, inverse: bool = False
) -> Array:
    """Rays ``(..., 3)`` behind the windshield, or with ``inverse`` those in front of it."""
    if windshield is None:
        return rays
    if inverse:
        h_poly, v_poly = windshield.horizontal_poly_inverse, windshield.vertical_poly_inverse
    else:
        h_poly, v_poly = windshield.horizontal_poly, windshield.vertical_poly
    rays = _normalize(rays)
    # The derivative of arcsin is infinite at 1.
    phi, theta = jnp.moveaxis(jnp.arcsin(jnp.clip(rays[..., :2], -1.0 + 1e-7, 1.0 - 1e-7)), -1, 0)
    x = jnp.sin(_eval_bivariate_poly(h_poly, phi, theta))
    y = jnp.sin(_eval_bivariate_poly(v_poly, phi, theta))
    z_sq = jnp.clip(1.0 - (x * x + y * y), 0.0, 1.0)
    z = jnp.where(z_sq > 0.0, jnp.sqrt(jnp.maximum(z_sq, 1e-20)), 0.0)
    return jnp.stack([x, y, jnp.where(rays[..., 2] >= 0.0, z, -z)], axis=-1)


#: Projections of :class:`~splatax.sensors.Camera`. Any other pytree with the attribute
#: ``resolution`` and the methods ``validate``, ``project``, ``unproject`` and ``transform`` works
#: as well.
CameraProjection = OpenCVPinholeProjection | OpenCVFisheyeProjection | FThetaProjection

__all__ = [
    "CameraProjection",
    "FThetaProjection",
    "OpenCVFisheyeProjection",
    "OpenCVPinholeProjection",
    "through_windshield",
]
