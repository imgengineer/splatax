# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compact form of fixed Gaussians."""

from __future__ import annotations

import functools
import warnings
from typing import get_args

import jax
import jax.numpy as jnp
from flax import struct
from jax import Array

from .._src.constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND
from ..gaussians import ActivatedGaussians, Gaussians
from ..rendering._common import sh_coefficients, sh_degree_of
from ..rendering._config import RenderConfig
from ._sh_codec import SHCompression, compress_sh3

_FLOAT16_MAX = float(jnp.finfo(jnp.float16).max)
_BLOCK = 128


class PackedGaussians(struct.PyTreeNode):
    """``N`` Gaussians in the form that :func:`~splatax.inference.render` reads.

    An immutable pytree made by :func:`~splatax.inference.pack`.

    Attributes:
        means: Means in world space, ``float32`` ``(3, N)``.
        quats_scales_opacities: Unit quaternions ``(w, x, y, z)``, standard deviations and
            opacities, ``float16`` ``(N, 8)``.
        colors: Colors, ``float16`` ``(N, 4)`` with one unused channel, or spherical harmonics
            coefficients: ``float32`` ``(N, K, 3)`` up to degree 2, ``float16`` ``(N, 16, 3)`` for
            degree 3, and ``uint32`` ``(2 * N, 4)`` or ``(N, 4)`` if they are compressed.
        sh_scales: ``float16`` ``(3, 16)`` scales of the compressed coefficients.
        block_bounds: Bounding boxes of the means and the largest radius of each 128 consecutive
            Gaussians, ``float32`` ``(ceil(N / 128), 8)``.
        sh_degree: Degree of the spherical harmonics, ``None`` for colors.
        sh_compression: ``"none"``, ``"32b"`` or ``"16b"``.
    """

    means: Array
    quats_scales_opacities: Array
    colors: Array
    sh_scales: Array | None
    block_bounds: Array
    sh_degree: int | None = struct.field(pytree_node=False)
    sh_compression: SHCompression = struct.field(pytree_node=False)

    @property
    def num_gaussians(self) -> int:
        """Number of Gaussians ``N``."""
        return int(self.means.shape[-1])


def _block_bounds(means: Array, scales: Array, opacities: Array) -> Array:
    """``[min_x, min_y, min_z, max_radius, max_x, max_y, max_z, 0]`` of each block.

    ``max_radius`` is negative for a block without visible Gaussians and infinite for one that
    must not be culled, because it contains values that are not finite.
    """
    n = int(means.shape[0])
    n_blocks = -(-n // _BLOCK)
    pad = n_blocks * _BLOCK - n
    s_max = jnp.max(jnp.abs(scales), axis=1)
    log_arg = jnp.maximum(opacities * jnp.float32(1.0 / ALPHA_THRESHOLD), jnp.float32(1.0))
    ext = jnp.minimum(
        jnp.float32(GAUSSIAN_EXTEND),
        jnp.sqrt(jnp.maximum(jnp.float32(2.0) * jnp.log(log_arg), jnp.float32(0.0))),
    )
    radii = ext * s_max
    active = opacities >= jnp.float32(ALPHA_THRESHOLD)
    finite = jnp.all(jnp.isfinite(means), axis=1) & jnp.isfinite(radii)

    def blocks(x: Array) -> Array:
        x = jnp.pad(x, ((0, pad), *((0, 0),) * (x.ndim - 1)))
        return x.reshape(n_blocks, _BLOCK, *x.shape[1:])

    good, bad = blocks(active & finite), blocks(active & ~finite)
    means, radii = blocks(means), blocks(radii)
    has_any, has_bad = jnp.any(good, axis=1), jnp.any(bad, axis=1)
    lower = jnp.min(jnp.where(good[..., None], means, jnp.float32(jnp.inf)), axis=1)
    upper = jnp.max(jnp.where(good[..., None], means, jnp.float32(-jnp.inf)), axis=1)
    radius = jnp.max(jnp.where(good, radii, jnp.float32(0.0)), axis=1)

    # The margins cover rounding in the culling test.
    lower = jnp.where(has_any[:, None], lower - jnp.float32(1e-5), jnp.float32(0.0))
    upper = jnp.where(has_any[:, None], upper + jnp.float32(1e-5), jnp.float32(0.0))
    radius = radius * jnp.float32(1.0005) + jnp.float32(1e-5)
    radius = jnp.where(has_bad, jnp.float32(jnp.inf), jnp.where(has_any, radius, jnp.float32(-1.0)))
    unused = jnp.zeros((n_blocks, 1), dtype=jnp.float32)
    return jnp.concatenate([lower, radius[:, None], upper, unused], axis=1)


@functools.partial(jax.jit, static_argnames=("sh_degree",))
def _pack(
    splats: ActivatedGaussians, colors: Array, sh_degree: int | None
) -> tuple[PackedGaussians, dict[str, tuple[Array, Array]]]:
    """Packed Gaussians, and for each input the numbers of invalid and of clamped values."""
    splats, colors = jax.tree.map(lambda x: x.astype(jnp.float32), (splats, colors))
    means, quats = splats.means, splats.quats
    scales, opacities = splats.scales, splats.opacities
    quats = quats / jnp.maximum(jnp.linalg.norm(quats, axis=-1, keepdims=True), 1e-12)
    problems = {
        name: (jnp.sum(~valid), jnp.sum(jnp.abs(values) > _FLOAT16_MAX) if clamped else 0)
        for name, values, valid, clamped in (
            ("means", means, jnp.isfinite(means), False),
            ("quats", quats, jnp.isfinite(quats), False),
            ("scales", scales, jnp.isfinite(scales) & (scales >= 0), True),
            ("opacities", opacities, (opacities >= 0) & (opacities <= 1), False),
            ("colors", colors, jnp.isfinite(colors), sh_degree in (None, 3)),
        )
    }

    def to_float16(x: Array) -> Array:
        return jnp.clip(x, -_FLOAT16_MAX, _FLOAT16_MAX).astype(jnp.float16)

    qso = to_float16(jnp.concatenate([quats, scales, opacities[:, None]], axis=-1))
    stored = qso.astype(jnp.float32)
    if sh_degree is None:
        colors = to_float16(jnp.pad(colors, ((0, 0), (0, 1))))
    elif sh_degree == 3:
        colors = to_float16(colors)
    packed = PackedGaussians(
        means=means.T,
        quats_scales_opacities=qso,
        colors=colors,
        sh_scales=None,
        block_bounds=_block_bounds(means, stored[:, 4:7], stored[:, 7]),
        sh_degree=sh_degree,
        sh_compression="none",
    )
    return packed, problems


def pack(
    gaussians: Gaussians | ActivatedGaussians,
    *,
    colors: Array | None = None,
    sh_degree: int | None = None,
    sh_compression: SHCompression = "none",
) -> PackedGaussians:
    """Prepare Gaussians for :func:`~splatax.inference.render`.

    Rotations, scales, opacities, colors and the spherical harmonics of degree 3 are rounded to
    ``float16``. Runs on concrete arrays, not under ``jax.jit``.

    Args:
        gaussians: One scene, without batch dimensions.
        colors: View-independent colors ``(N, 3)`` used instead of the spherical harmonics.
        sh_degree: Degree up to which spherical harmonics are kept, at most 3. ``None`` keeps
            all.
        sh_compression: ``"32b"`` and ``"16b"`` quantize the spherical harmonics, which must have
            degree 3, to 32 and 16 bytes for each Gaussian instead of 96. ``"16b"`` keeps only the
            luminance above degree 0.

    Returns:
        The packed Gaussians.

    Raises:
        ValueError: If a value is not finite, a scale is negative, or an opacity is not between 0
            and 1.
    """
    if sh_compression not in get_args(SHCompression):
        raise ValueError(f"{sh_compression=} is not one of {get_args(SHCompression)}")
    g = gaussians
    splats = ActivatedGaussians(g.means, g.quats, g.scales, g.opacities)
    n = splats.means.shape[0]
    if splats.means.shape != (n, 3):
        raise ValueError(f"pack takes one scene with means (N, 3), got {splats.means.shape}")
    if colors is None:
        coefficients = splats.replace(sh0=g.sh0, shN=g.shN)
        sh_degree = sh_degree_of(coefficients, RenderConfig(sh_degree=sh_degree))
        if sh_degree > 3:
            raise ValueError("Packed spherical harmonics have at most degree 3: pass sh_degree=3")
        colors = jnp.concatenate(sh_coefficients(coefficients), axis=1)[:, : (sh_degree + 1) ** 2]
    elif sh_degree is not None or colors.shape != (n, 3):
        raise ValueError(f"colors need the shape ({n}, 3) and no sh_degree, got {colors.shape}")
    if sh_compression != "none" and sh_degree != 3:
        raise ValueError(f"{sh_compression=} needs spherical harmonics of degree 3")

    packed, problems = _pack(splats, colors, sh_degree)
    invalid = {name: int(bad) for name, (bad, _) in problems.items() if bad}
    if invalid:
        raise ValueError(
            f"Values that are not finite, or negative scales or opacities outside [0, 1]: {invalid}"
        )
    clamped = {name: int(large) for name, (_, large) in problems.items() if large}
    if clamped:
        warnings.warn(f"Values clamped to the range of float16: {clamped}", stacklevel=2)
    if sh_compression != "none":
        # Not compiled, because fused operations would round some coefficients differently than
        # the reference encoder.
        opacities = packed.quats_scales_opacities[:, 7]
        bits, sh_scales = compress_sh3(packed.colors, opacities, sh_compression)
        packed = packed.replace(colors=bits, sh_scales=sh_scales, sh_compression=sh_compression)
    return packed


__all__ = ["PackedGaussians", "pack"]
