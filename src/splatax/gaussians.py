# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Gaussians as pytrees."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
import numpy as np
from flax import struct
from jax import Array

from .data._points import knn_scale_init

_SH_C0 = 0.28209479177387814


class ActivatedGaussians(struct.PyTreeNode):
    """Gaussians given by the values that rendering uses.

    :func:`~splatax.render` takes them in place of :class:`Gaussians`, for example when a network
    predicts the values. Without ``sh0``, colors have to be passed separately.

    Attributes:
        means: Means in world space, ``(..., N, 3)``.
        quats: Rotations as ``(w, x, y, z)`` quaternions of any length, ``(..., N, 4)``.
        scales: Standard deviations along the principal axes, ``(..., N, 3)``.
        opacities: Opacities between 0 and 1, ``(..., N)``.
        sh0: Spherical harmonics coefficients of degree 0, ``(..., N, 1, 3)``.
        shN: Coefficients of the higher degrees, ``(..., N, K, 3)``.
    """

    means: Array
    quats: Array
    scales: Array
    opacities: Array
    sh0: Array | None = None
    shN: Array | None = None


class Gaussians(struct.PyTreeNode):
    """``N`` Gaussians with unconstrained parameters.

    An immutable pytree that ``jax.grad`` and Optax work on directly. Scales are stored as
    logarithms and opacities as logits, as in PLY files, so that a gradient step keeps them
    valid. Leading dimensions ``...`` are a batch of scenes. Without ``sh0``, colors have to be
    passed to :func:`~splatax.render` separately.

    Attributes:
        means: Means in world space, ``(..., N, 3)``.
        quats: Rotations as ``(w, x, y, z)`` quaternions of any length, ``(..., N, 4)``.
        log_scales: Logarithms of the standard deviations along the principal axes,
            ``(..., N, 3)``.
        logit_opacities: Logits of the opacities, ``(..., N)``.
        sh0: Spherical harmonics coefficients of degree 0, ``(..., N, 1, 3)``.
        shN: Coefficients of the higher degrees, ``(..., N, K, 3)``, with ``K = 0``, ``3``,
            ``8``, ``15`` or ``24`` for degrees 0 to 4.
    """

    means: Array
    quats: Array
    log_scales: Array
    logit_opacities: Array
    sh0: Array | None = None
    shN: Array | None = None

    @classmethod
    def create(
        cls,
        means: Array,
        quats: Array,
        scales: Array,
        opacities: Array,
        rgb: Array,
        *,
        sh_degree: int = 3,
    ) -> Gaussians:
        """Gaussians with the given scales, opacities and view-independent colors.

        Args:
            means: Means, ``(..., N, 3)``.
            quats: Rotations as ``(w, x, y, z)`` quaternions, ``(..., N, 4)``.
            scales: Positive standard deviations, ``(..., N, 3)``.
            opacities: Opacities, ``(..., N)``. They are kept ``1e-6`` away from 0 and 1, whose
                logits are infinite.
            rgb: Colors, ``(..., N, 3)``.
            sh_degree: Degree of the spherical harmonics. Coefficients above degree 0 are zero.
        """
        opacities = jnp.clip(jnp.asarray(opacities), 1e-6, 1.0 - 1e-6)
        sh0 = (jnp.asarray(rgb)[..., None, :] - 0.5) / _SH_C0
        return cls(
            means=jnp.asarray(means),
            quats=jnp.asarray(quats),
            log_scales=jnp.log(jnp.asarray(scales)),
            logit_opacities=jnp.log(opacities) - jnp.log1p(-opacities),
            sh0=sh0,
            shN=jnp.zeros((*sh0.shape[:-2], (sh_degree + 1) ** 2 - 1, 3), sh0.dtype),
        )

    @classmethod
    def from_points(
        cls,
        points: Array,
        rgb: Array,
        *,
        sh_degree: int = 3,
        opacity: float = 0.1,
        scale: float = 1.0,
    ) -> Gaussians:
        """One isotropic Gaussian for each point of a point cloud.

        Its standard deviation is ``scale`` times the root mean square distance of the point to
        its three nearest neighbors. Runs on concrete arrays, not under ``jax.jit``.

        Args:
            points: Points, ``(N, 3)``.
            rgb: Colors between 0 and 1, ``(N, 3)``.
            sh_degree: Degree of the spherical harmonics. Coefficients above degree 0 are zero.
            opacity: Opacity of all Gaussians.
            scale: Factor of the standard deviations.
        """
        # With NumPy, which has nothing to compile for each number of points.
        means = np.asarray(points, dtype=np.float32)
        rgb = np.clip(np.asarray(rgb, dtype=np.float32), 0.0, 1.0)
        n = means.shape[0]
        log_scales = np.full(n, math.log(max(scale * 0.1, 1e-4)), dtype=np.float32)
        if n >= 4:
            log_scales = np.asarray(knn_scale_init(means, k=3)) + math.log(max(scale, 1e-6))
        opacity = max(1e-6, min(1.0 - 1e-6, float(opacity)))
        arrays = {
            "means": means,
            "quats": np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0]), (n, 4)),
            "log_scales": np.broadcast_to(log_scales[:, None], (n, 3)),
            "logit_opacities": np.full(n, math.log(opacity / (1.0 - opacity))),
            "sh0": ((rgb - 0.5) / _SH_C0)[:, None, :],
            "shN": np.zeros((n, (sh_degree + 1) ** 2 - 1, 3), dtype=np.float32),
        }
        return cls(**{name: jnp.asarray(x, dtype=jnp.float32) for name, x in arrays.items()})

    @property
    def scales(self) -> Array:
        """Standard deviations along the principal axes, ``(..., N, 3)``."""
        return jnp.exp(self.log_scales)

    @property
    def opacities(self) -> Array:
        """Opacities between 0 and 1, ``(..., N)``."""
        return jax.nn.sigmoid(self.logit_opacities)

    @property
    def rgb(self) -> Array:
        """Colors of degree 0, ``(..., N, 3)``."""
        if self.sh0 is None:
            raise ValueError("These Gaussians have no colors")
        return self.sh0[..., 0, :] * _SH_C0 + 0.5

    @property
    def num_gaussians(self) -> int:
        """Number of Gaussians ``N`` of each scene."""
        return int(self.means.shape[-2])

    @property
    def sh_degree(self) -> int:
        """Degree of the stored spherical harmonics."""
        return 0 if self.shN is None else math.isqrt(1 + int(self.shN.shape[-2])) - 1


__all__ = ["ActivatedGaussians", "Gaussians"]
