# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Camera projection and external-distortion parameter types for ``splatax.sensors``."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Union

import jax
import jax.numpy as jnp
from jax import Array

#: Maximum number of FTheta polynomial coefficients (length of ``fw_poly`` and ``bw_poly``).
FTHETA_MAX_POLYNOMIAL_TERMS = 6
#: Number of OpenCV fisheye forward-polynomial coefficients (length of ``forward_poly``).
FISHEYE_MAX_FORWARD_POLY_TERMS = 4
FTHETA_MAX_NEWTON_ITERATIONS = 32
FISHEYE_MAX_NEWTON_ITERATIONS = 32


class ShutterType(IntEnum):
    """Camera shutter modes (1-based values matching ``gsplat.sensors``)."""

    ROLLING_TOP_TO_BOTTOM = 1
    ROLLING_LEFT_TO_RIGHT = 2
    ROLLING_BOTTOM_TO_TOP = 3
    ROLLING_RIGHT_TO_LEFT = 4
    GLOBAL = 5


class ReferencePolynomial(IntEnum):
    """Reference polynomial direction for FTheta and bivariate windshield models."""

    FORWARD = 0
    BACKWARD = 1


@jax.tree_util.register_pytree_node_class
@dataclass
class OpenCVPinholeProjection:
    """OpenCV pinhole camera projection parameters with radial/tangential/thin-prism distortion.

    Attributes:
        focal_length: ``(2,)`` ``[fx, fy]`` focal lengths in pixels.
        principal_point: ``(2,)`` ``[cx, cy]`` principal point in pixels.
        radial_coeffs: ``(6,)`` ``[k1, k2, k3, k4, k5, k6]`` radial distortion coefficients.
        tangential_coeffs: ``(2,)`` ``[p1, p2]`` tangential distortion coefficients.
        thin_prism_coeffs: ``(4,)`` ``[s1, s2, s3, s4]`` thin prism distortion coefficients.
        resolution: ``(width, height)`` image resolution in pixels.
    """

    focal_length: Array
    principal_point: Array
    radial_coeffs: Array
    tangential_coeffs: Array
    thin_prism_coeffs: Array
    resolution: tuple[int, int]

    def __post_init__(self) -> None:
        self.focal_length = jnp.asarray(self.focal_length)
        self.principal_point = jnp.asarray(self.principal_point)
        self.radial_coeffs = jnp.asarray(self.radial_coeffs)
        self.tangential_coeffs = jnp.asarray(self.tangential_coeffs)
        self.thin_prism_coeffs = jnp.asarray(self.thin_prism_coeffs)
        self.resolution = (int(self.resolution[0]), int(self.resolution[1]))
        if self.focal_length.shape != (2,):
            raise ValueError(f"focal_length must be (2,), got {self.focal_length.shape}")
        if self.principal_point.shape != (2,):
            raise ValueError(f"principal_point must be (2,), got {self.principal_point.shape}")
        if self.radial_coeffs.shape != (6,):
            raise ValueError(f"radial_coeffs must be (6,), got {self.radial_coeffs.shape}")
        if self.tangential_coeffs.shape != (2,):
            raise ValueError(f"tangential_coeffs must be (2,), got {self.tangential_coeffs.shape}")
        if self.thin_prism_coeffs.shape != (4,):
            raise ValueError(f"thin_prism_coeffs must be (4,), got {self.thin_prism_coeffs.shape}")
        if self.resolution[0] <= 0 or self.resolution[1] <= 0:
            raise ValueError(f"resolution must be positive, got {self.resolution}")

    def tree_flatten(self):
        return (
            self.focal_length,
            self.principal_point,
            self.radial_coeffs,
            self.tangential_coeffs,
            self.thin_prism_coeffs,
        ), self.resolution

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls(*children, resolution=aux_data)

    def transform(
        self,
        scale: tuple[float, float],
        offset: tuple[float, float],
        new_resolution: tuple[int, int],
    ) -> OpenCVPinholeProjection:
        """Transform image-domain intrinsics for resize/crop."""
        dtype = self.focal_length.dtype
        scale_t = jnp.asarray([scale[0], scale[1]], dtype=dtype)
        offset_t = jnp.asarray([offset[0], offset[1]], dtype=dtype)
        return OpenCVPinholeProjection(
            focal_length=self.focal_length * scale_t,
            principal_point=self.principal_point * scale_t - offset_t,
            radial_coeffs=jnp.array(self.radial_coeffs, copy=True),
            tangential_coeffs=jnp.array(self.tangential_coeffs, copy=True),
            thin_prism_coeffs=jnp.array(self.thin_prism_coeffs, copy=True),
            resolution=(int(new_resolution[0]), int(new_resolution[1])),
        )


@jax.tree_util.register_pytree_node_class
@dataclass
class FThetaProjection:
    """FTheta polynomial fisheye camera projection parameters."""

    principal_point: Array
    fw_poly: Array
    bw_poly: Array
    A: Array
    resolution: tuple[int, int]
    reference_polynomial: int = ReferencePolynomial.BACKWARD
    fw_poly_degree: int = 5
    bw_poly_degree: int = 5
    newton_iterations: int = 3
    max_angle: float = 3.141592653589793 / 2.0
    min_2d_norm: float = 1e-6

    def __post_init__(self) -> None:
        self.principal_point = jnp.asarray(self.principal_point)
        self.fw_poly = jnp.asarray(self.fw_poly)
        self.bw_poly = jnp.asarray(self.bw_poly)
        self.A = jnp.asarray(self.A)
        self.resolution = (int(self.resolution[0]), int(self.resolution[1]))
        self.reference_polynomial = int(self.reference_polynomial)
        self.fw_poly_degree = int(self.fw_poly_degree)
        self.bw_poly_degree = int(self.bw_poly_degree)
        self.newton_iterations = int(self.newton_iterations)
        self.max_angle = float(self.max_angle)
        self.min_2d_norm = float(self.min_2d_norm)
        if self.principal_point.shape != (2,):
            raise ValueError(f"principal_point must be (2,), got {self.principal_point.shape}")
        if self.fw_poly.shape != (FTHETA_MAX_POLYNOMIAL_TERMS,):
            raise ValueError(
                f"fw_poly must be ({FTHETA_MAX_POLYNOMIAL_TERMS},), got {self.fw_poly.shape}"
            )
        if self.bw_poly.shape != (FTHETA_MAX_POLYNOMIAL_TERMS,):
            raise ValueError(
                f"bw_poly must be ({FTHETA_MAX_POLYNOMIAL_TERMS},), got {self.bw_poly.shape}"
            )
        if self.A.shape != (4,):
            raise ValueError(f"A must be (4,), got {self.A.shape}")
        if self.resolution[0] <= 0 or self.resolution[1] <= 0:
            raise ValueError(f"resolution must be positive, got {self.resolution}")
        if not (0 <= self.fw_poly_degree < FTHETA_MAX_POLYNOMIAL_TERMS):
            raise ValueError(
                f"fw_poly_degree must be in [0, {FTHETA_MAX_POLYNOMIAL_TERMS - 1}], got {self.fw_poly_degree}"
            )
        if not (0 <= self.bw_poly_degree < FTHETA_MAX_POLYNOMIAL_TERMS):
            raise ValueError(
                f"bw_poly_degree must be in [0, {FTHETA_MAX_POLYNOMIAL_TERMS - 1}], got {self.bw_poly_degree}"
            )
        if not (0 <= self.newton_iterations <= FTHETA_MAX_NEWTON_ITERATIONS):
            raise ValueError(
                f"newton_iterations must be in [0, {FTHETA_MAX_NEWTON_ITERATIONS}], got {self.newton_iterations}"
            )

    def tree_flatten(self):
        return (
            self.principal_point,
            self.fw_poly,
            self.bw_poly,
            self.A,
        ), (
            self.resolution,
            self.reference_polynomial,
            self.fw_poly_degree,
            self.bw_poly_degree,
            self.newton_iterations,
            self.max_angle,
            self.min_2d_norm,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        (
            resolution,
            reference_polynomial,
            fw_poly_degree,
            bw_poly_degree,
            newton_iterations,
            max_angle,
            min_2d_norm,
        ) = aux_data
        return cls(
            *children,
            resolution=resolution,
            reference_polynomial=reference_polynomial,
            fw_poly_degree=fw_poly_degree,
            bw_poly_degree=bw_poly_degree,
            newton_iterations=newton_iterations,
            max_angle=max_angle,
            min_2d_norm=min_2d_norm,
        )

    @staticmethod
    def get_max_polynomial_terms() -> int:
        """Return ``FTHETA_MAX_POLYNOMIAL_TERMS``, the length of ``fw_poly`` and ``bw_poly``."""
        return FTHETA_MAX_POLYNOMIAL_TERMS

    @property
    def Ainv(self) -> Array:
        """Closed-form 2x2 inverse of row-major ``A`` as shape ``(4,)``."""
        a00, a01, a10, a11 = self.A[0], self.A[1], self.A[2], self.A[3]
        det = a00 * a11 - a01 * a10
        inv_det = 1.0 / jnp.where(jnp.abs(det) > 1e-12, det, 1.0)
        return jnp.stack([a11, -a01, -a10, a00]) * inv_det

    def transform(
        self,
        scale: tuple[float, float],
        offset: tuple[float, float],
        new_resolution: tuple[int, int],
    ) -> FThetaProjection:
        """Transform image-domain intrinsics for resize/crop."""
        dtype = self.principal_point.dtype
        scale_u, scale_v = float(scale[0]), float(scale[1])
        scale_t = jnp.asarray([scale_u, scale_v], dtype=dtype)
        offset_t = jnp.asarray([offset[0], offset[1]], dtype=dtype)
        half_t = jnp.asarray([0.5, 0.5], dtype=dtype)
        new_pp = (self.principal_point + half_t) * scale_t - half_t - offset_t
        new_fw_poly = self.fw_poly * scale_v
        powers = jnp.arange(self.bw_poly.shape[0], dtype=dtype)
        bw_factors = jnp.power(jnp.asarray(1.0 / scale_v, dtype=dtype), powers)
        new_bw_poly = self.bw_poly * bw_factors
        ratio = scale_u / scale_v
        ratio_vec = jnp.asarray([ratio, ratio, 1.0, 1.0], dtype=dtype)
        new_A = self.A * ratio_vec
        return FThetaProjection(
            principal_point=new_pp,
            fw_poly=new_fw_poly,
            bw_poly=new_bw_poly,
            A=new_A,
            resolution=(int(new_resolution[0]), int(new_resolution[1])),
            reference_polynomial=self.reference_polynomial,
            fw_poly_degree=self.fw_poly_degree,
            bw_poly_degree=self.bw_poly_degree,
            newton_iterations=self.newton_iterations,
            max_angle=self.max_angle,
            min_2d_norm=self.min_2d_norm,
        )


@jax.tree_util.register_pytree_node_class
@dataclass
class OpenCVFisheyeProjection:
    """OpenCV equidistant-fisheye camera projection parameters."""

    principal_point: Array
    focal_length: Array
    forward_poly: Array
    approx_backward_factor: Array
    resolution: tuple[int, int]
    newton_iterations: int = 10
    max_angle: float = 3.141592653589793 / 2.0
    min_2d_norm: float = 1e-6

    def __post_init__(self) -> None:
        self.principal_point = jnp.asarray(self.principal_point)
        self.focal_length = jnp.asarray(self.focal_length)
        self.forward_poly = jnp.asarray(self.forward_poly)
        self.approx_backward_factor = jnp.asarray(self.approx_backward_factor).reshape((1,))
        self.resolution = (int(self.resolution[0]), int(self.resolution[1]))
        self.newton_iterations = int(self.newton_iterations)
        self.max_angle = float(self.max_angle)
        self.min_2d_norm = float(self.min_2d_norm)
        if self.principal_point.shape != (2,):
            raise ValueError(f"principal_point must be (2,), got {self.principal_point.shape}")
        if self.focal_length.shape != (2,):
            raise ValueError(f"focal_length must be (2,), got {self.focal_length.shape}")
        if self.forward_poly.shape != (FISHEYE_MAX_FORWARD_POLY_TERMS,):
            raise ValueError(
                f"forward_poly must be ({FISHEYE_MAX_FORWARD_POLY_TERMS},), got {self.forward_poly.shape}"
            )
        if self.resolution[0] <= 0 or self.resolution[1] <= 0:
            raise ValueError(f"resolution must be positive, got {self.resolution}")
        if not (0 <= self.newton_iterations <= FISHEYE_MAX_NEWTON_ITERATIONS):
            raise ValueError(
                f"newton_iterations must be in [0, {FISHEYE_MAX_NEWTON_ITERATIONS}], got {self.newton_iterations}"
            )

    def tree_flatten(self):
        return (
            self.principal_point,
            self.focal_length,
            self.forward_poly,
            self.approx_backward_factor,
        ), (
            self.resolution,
            self.newton_iterations,
            self.max_angle,
            self.min_2d_norm,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        resolution, newton_iterations, max_angle, min_2d_norm = aux_data
        return cls(
            *children,
            resolution=resolution,
            newton_iterations=newton_iterations,
            max_angle=max_angle,
            min_2d_norm=min_2d_norm,
        )

    @staticmethod
    def get_max_forward_poly_terms() -> int:
        """Return ``FISHEYE_MAX_FORWARD_POLY_TERMS``, the length of ``forward_poly``."""
        return FISHEYE_MAX_FORWARD_POLY_TERMS

    def transform(
        self,
        scale: tuple[float, float],
        offset: tuple[float, float],
        new_resolution: tuple[int, int],
    ) -> OpenCVFisheyeProjection:
        """Transform image-domain intrinsics for resize/crop."""
        dtype = self.principal_point.dtype
        scale_t = jnp.asarray([scale[0], scale[1]], dtype=dtype)
        offset_t = jnp.asarray([offset[0], offset[1]], dtype=dtype)
        half_t = jnp.asarray([0.5, 0.5], dtype=dtype)
        new_pp = (self.principal_point + half_t) * scale_t - half_t - offset_t
        new_focal = self.focal_length * scale_t
        new_w, new_h = int(new_resolution[0]), int(new_resolution[1])
        res_t = jnp.asarray([float(new_w), float(new_h)], dtype=dtype)
        dist = res_t / 2.0 / new_focal
        new_ab = (jnp.asarray(self.max_angle, dtype=dtype) / jnp.max(dist)).reshape((1,))
        return OpenCVFisheyeProjection(
            principal_point=new_pp,
            focal_length=new_focal,
            forward_poly=jnp.array(self.forward_poly, copy=True),
            approx_backward_factor=new_ab,
            resolution=(new_w, new_h),
            newton_iterations=self.newton_iterations,
            max_angle=self.max_angle,
            min_2d_norm=self.min_2d_norm,
        )


@jax.tree_util.register_pytree_node_class
@dataclass
class NoExternalDistortion:
    """Identity (no-op) external distortion model."""

    def tree_flatten(self):
        return (), None

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        return cls()


@jax.tree_util.register_pytree_node_class
@dataclass
class BivariateWindshieldDistortion:
    """Bivariate windshield distortion with packed ``(42,)`` coefficient buffer.

    Layout of ``distortion_coeffs``:
        ``[h_poly (6) | v_poly (15) | h_poly_inv (6) | v_poly_inv (15)]``
    """

    distortion_coeffs: Array
    reference_polynomial: int = ReferencePolynomial.FORWARD
    h_poly_degree: int = 2
    v_poly_degree: int = 4

    def __post_init__(self) -> None:
        self.distortion_coeffs = jnp.asarray(self.distortion_coeffs)
        self.reference_polynomial = int(self.reference_polynomial)
        self.h_poly_degree = int(self.h_poly_degree)
        self.v_poly_degree = int(self.v_poly_degree)
        if self.distortion_coeffs.shape != (42,):
            raise ValueError(
                f"distortion_coeffs must have shape (42,), got {self.distortion_coeffs.shape}"
            )
        if not (0 <= self.h_poly_degree <= 2):
            raise ValueError(f"h_poly_degree must be in [0, 2], got {self.h_poly_degree}")
        if not (0 <= self.v_poly_degree <= 4):
            raise ValueError(f"v_poly_degree must be in [0, 4], got {self.v_poly_degree}")

    def tree_flatten(self):
        return (self.distortion_coeffs,), (
            self.reference_polynomial,
            self.h_poly_degree,
            self.v_poly_degree,
        )

    @classmethod
    def tree_unflatten(cls, aux_data, children):
        ref_poly, h_deg, v_deg = aux_data
        return cls(children[0], ref_poly, h_deg, v_deg)


#: Type alias for the supported camera projections.
CameraProjection = Union[OpenCVPinholeProjection, FThetaProjection, OpenCVFisheyeProjection]
#: Type alias for the supported external distortions.
ExternalDistortion = Union[NoExternalDistortion, BivariateWindshieldDistortion]

#: Supported camera projection classes.
REGISTERED_CAMERA_PROJECTIONS = (
    OpenCVPinholeProjection,
    FThetaProjection,
    OpenCVFisheyeProjection,
)
#: Supported external distortion classes.
REGISTERED_DISTORTIONS = (NoExternalDistortion, BivariateWindshieldDistortion)
#: Names of the classes in ``REGISTERED_CAMERA_PROJECTIONS``, in the same order.
REGISTERED_CAMERA_PROJECTION_NAMES = (
    "OpenCVPinholeProjection",
    "FThetaProjection",
    "OpenCVFisheyeProjection",
)
#: Names of the classes in ``REGISTERED_DISTORTIONS``, in the same order.
REGISTERED_DISTORTION_NAMES = (
    "NoExternalDistortion",
    "BivariateWindshieldDistortion",
)


def script_class_name(obj: object) -> str:
    """Return the projection/distortion class name for dispatch."""
    return type(obj).__name__


__all__ = [
    "BivariateWindshieldDistortion",
    "CameraProjection",
    "ExternalDistortion",
    "FISHEYE_MAX_FORWARD_POLY_TERMS",
    "FTHETA_MAX_POLYNOMIAL_TERMS",
    "FThetaProjection",
    "NoExternalDistortion",
    "OpenCVFisheyeProjection",
    "OpenCVPinholeProjection",
    "ReferencePolynomial",
    "REGISTERED_CAMERA_PROJECTIONS",
    "REGISTERED_CAMERA_PROJECTION_NAMES",
    "REGISTERED_DISTORTIONS",
    "REGISTERED_DISTORTION_NAMES",
    "ShutterType",
    "script_class_name",
]
