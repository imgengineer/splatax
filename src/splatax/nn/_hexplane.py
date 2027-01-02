# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Features of points in space and time, stored in planes (HexPlane)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

from .._src.pytree import register_flax_serialization

register_flax_serialization()

_AXES = tuple(itertools.combinations(range(4), 2))  # xy, xz, xt, yz, yt, zt


def _sample(plane: Array, x: Array, y: Array) -> Array:
    """Interpolate ``plane`` ``(H, W, C)`` at coordinates from -1 to 1, or at its border outside."""
    height, width = plane.shape[:2]
    x = jnp.clip((x + 1.0) * 0.5 * (width - 1), 0.0, width - 1)
    y = jnp.clip((y + 1.0) * 0.5 * (height - 1), 0.0, height - 1)
    x0, y0 = jnp.floor(x).astype(jnp.int32), jnp.floor(y).astype(jnp.int32)
    x1, y1 = jnp.minimum(x0 + 1, width - 1), jnp.minimum(y0 + 1, height - 1)
    wx, wy = (x - x0)[..., None], (y - y0)[..., None]
    top = plane[y0, x0] * (1.0 - wx) + plane[y0, x1] * wx
    bottom = plane[y1, x0] * (1.0 - wx) + plane[y1, x1] * wx
    return top * (1.0 - wy) + bottom * wy


def _roughness(plane: Array) -> Array:
    """Mean square of the second differences along the first axis."""
    if plane.shape[0] < 3:
        return jnp.zeros((), plane.dtype)
    return jnp.mean(jnp.diff(plane, n=2, axis=0) ** 2)


class HexPlaneField(nnx.Module):
    """Features of points in space and time.

    A level has a plane for each pair of the axes x, y, z and t. Its features at a point are the
    product of the six planes at the projections of the point. Those of all levels are
    concatenated.

    Args:
        features: Number of features of each level.
        resolution: Number of grid points along x, y, z and t.
        multires: For each level, the factor of the number of grid points along x, y and z.
        bounds: The planes cover the coordinates from ``-bounds`` to ``bounds``. Points outside get
            the features of the border.
        rngs: Random keys for the initial planes without the time. Those with the time are one.

    Attributes:
        planes: The planes xy, xz, xt, yz, yt and zt of each level, where the plane of the axes
            ``ab`` has the shape ``(B, A, features)``.
        out_features: Number of features of a point.
    """

    def __init__(
        self,
        features: int = 32,
        resolution: Sequence[int] = (64, 64, 64, 25),
        multires: Sequence[int] = (1, 2),
        *,
        bounds: float = 1.6,
        rngs: nnx.Rngs,
    ) -> None:
        self.bounds = bounds
        self.out_features = features * len(multires)

        def plane(a: int, b: int, factor: int) -> nnx.Param:
            sizes = [n * factor for n in resolution[:3]] + [resolution[3]]
            shape = (sizes[b], sizes[a], features)
            if b == 3:
                return nnx.Param(jnp.ones(shape, dtype=jnp.float32))
            return nnx.Param(jax.random.uniform(rngs.params(), shape, minval=0.1, maxval=0.5))

        self.planes = nnx.List(
            nnx.List(plane(a, b, factor) for a, b in _AXES) for factor in multires
        )

    def __call__(self, points: Array, t: Array | float) -> Array:
        """Features ``(..., out_features)`` of ``points``, ``(..., 3)``, at the times ``t``.

        ``t`` is a number from -1 to 1, or an array of them that broadcasts to ``(...)``.
        """
        times = jnp.broadcast_to(jnp.asarray(t, points.dtype), points.shape[:-1])
        coords = jnp.concatenate([points / self.bounds, times[..., None]], axis=-1)
        levels = []
        for planes in self.planes:
            level = jnp.ones((), points.dtype)
            for plane, (a, b) in zip(planes, _AXES, strict=True):
                level = level * _sample(plane.get_value(), coords[..., a], coords[..., b])
            levels.append(level)
        return jnp.concatenate(levels, axis=-1)

    def regularization_loss(
        self,
        spatial_smoothness: float = 1.0,
        temporal_smoothness: float = 1.0,
        temporal_l1: float = 1.0,
    ) -> Array:
        """Weighted sum of three terms, which keep the field smooth.

        Args:
            spatial_smoothness: Weight of the squared second differences of the planes without the
                time.
            temporal_smoothness: Weight of the squared second differences along the time.
            temporal_l1: Weight of the distance of the planes with the time from one, the value for
                features that do not change.
        """
        loss = jnp.zeros((), dtype=jnp.float32)
        for planes in self.planes:
            for param, (_, b) in zip(planes, _AXES, strict=True):
                plane = param.get_value()
                if b < 3:
                    loss += spatial_smoothness * _roughness(plane)
                else:
                    loss += temporal_smoothness * _roughness(plane)
                    loss += temporal_l1 * jnp.mean(jnp.abs(1.0 - plane))
        return loss


__all__ = ["HexPlaneField"]
