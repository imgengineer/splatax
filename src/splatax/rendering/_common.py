# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Steps shared by the renderers of 3D and of flat Gaussians."""

from __future__ import annotations

import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array

from .._src.constants import TRANSMITTANCE_THRESHOLD
from .._src.ops.projection import spherical_harmonics
from .._src.ops.sh_colors import sh_colors
from .._src.pure_jax.sh import _camera_offsets
from ..gaussians import ActivatedGaussians
from ._config import RenderConfig, RenderInfo


class StepOptions(NamedTuple):
    """What the compiled training step may skip or take over from the renderer.

    Attributes:
        camera_grad: Compute the gradients of the cameras.
        direction_grad: Compute the gradients of the means and the cameras through the viewing
            direction of the spherical harmonics.
        alpha_grad: Compute the gradient of the alpha.
        raw_activations: ``scales`` and ``opacities`` are log scales and logits, which the
            projection kernel activates.
        visible_only: Write projected values for visible Gaussians only, where possible.
        projection_carriers: Zeros added to the projected values. Their gradients are those of
            the projection, which the optimizer kernel then pulls back itself. On Pallas, rows
            that are not added to anything take the gradients of several values together. For
            3DGS, ``(C, N, 9)``, or ``(C, N, 11)`` with ``absgrad``, are for all values and the
            colors. For 2DGS, ``(C, N, 12)`` or ``(C, N, 16)`` are for all values but the
            opacities, which have their own zeros.
        color_carrier: Zeros ``(C, N, 3)`` added to the colors from the spherical harmonics. Their
            gradient is that of the colors, which the optimizer kernels pull back to the
            coefficients. The renderer then only computes the colors of visible Gaussians.
        active_sh_degree: Current degree as an array, to change it without recompiling. Only with
            ``color_carrier``.
        shN_gate: Second moments of ``shN`` and the threshold up to which it is left out. Only with
            ``color_carrier``.
        num_gaussians: Number of rows in use, given if ``Rendered.radii`` is not needed. Where
            possible, only ``Rendered.vis_words`` then tells which Gaussians are visible.
        camera_space_normals: Leave normals in camera space.
        depth_normals: Return the normals of the rendered depth.
        raw_depth: Return the accumulated depth even for ``depth="expected"``.
        min_transmittance: Transmittance at which a pixel stops, where possible: in the Pallas kernels
            of 3DGS with tiles of 16 pixels.
    """

    camera_grad: bool = True
    direction_grad: bool = True
    alpha_grad: bool = True
    raw_activations: bool = False
    visible_only: bool = False
    projection_carriers: tuple[Array, ...] | None = None
    color_carrier: Array | None = None
    active_sh_degree: Array | None = None
    shN_gate: tuple[Array, Array] | None = None
    num_gaussians: Array | None = None
    camera_space_normals: bool = False
    depth_normals: bool = False
    raw_depth: bool = False
    min_transmittance: float = TRANSMITTANCE_THRESHOLD


def projection_carriers(
    config: RenderConfig, backend: str, n: int, num_cameras: int = 1
) -> tuple[Array, ...]:
    """Zeros for ``StepOptions.projection_carriers`` of ``n`` Gaussians."""
    trailing: tuple[tuple[int, ...], ...] = ((3,), (), *(((2,),) if config.absgrad else ()))
    if config.method == "2dgs":
        from .._src.pallas._rasterize_2dgs_fused_bwd import gradient_row

        trailing = ((gradient_row(config.depth is not None),), ())
    elif backend == "pallas":
        from .._src.pallas._rasterize_3dgs_fused_bwd import gradient_row as gaussian_row

        trailing = ((gaussian_row(3, config.absgrad, config.deterministic),),)
    return tuple(jnp.zeros((num_cameras, n, *shape), dtype=jnp.float32) for shape in trailing)


class Rendered(NamedTuple):
    """Result of a renderer.

    Attributes:
        image: Color channels, followed by the depth if it is rendered, ``(..., C, H, W, D)``.
        alpha: Alpha, ``(..., C, H, W, 1)``.
        radii: ``int32`` radii of the projected Gaussians, ``(..., C, N, 2)``. Can be ``None`` or
            undefined for invisible Gaussians with ``StepOptions.num_gaussians``.
        required: Number of (tile, Gaussian) pairs, ``()``.
        overflow: Whether pairs were dropped, ``()``.
        extras: Rendered extra channels.
        normals: Rendered normals.
        depth_normals: Normals of the rendered depth.
        distortion: Depth distortion.
        median_depth: Median depth.
        sh_colors: Evaluated colors for ``StepOptions.color_carrier``. ``None`` if their gradient
            includes the derivative of the clamping.
        projected: Projected values that ``StepOptions.projection_carriers`` were added to.
        vis_words: Visibility of the Gaussians, one bit each.
        info: Projected Gaussians and tile lists.
    """

    image: Array
    alpha: Array
    radii: Array | None
    required: Array
    overflow: Array
    extras: Array | None = None
    normals: Array | None = None
    depth_normals: Array | None = None
    distortion: Array | None = None
    median_depth: Array | None = None
    sh_colors: Array | None = None
    projected: tuple[Array, ...] | None = None
    vis_words: Array | None = None
    info: RenderInfo | None = None


def sh_degree_of(splats: ActivatedGaussians, config: RenderConfig) -> int:
    """Degree up to which the coefficients of ``splats`` are evaluated."""
    if splats.sh0 is None:
        raise ValueError("Pass colors, or Gaussians with spherical harmonics coefficients")
    stored = 1 + (0 if splats.shN is None else int(splats.shN.shape[-2]))
    degree = math.isqrt(stored) - 1 if config.sh_degree is None else config.sh_degree
    if (degree + 1) ** 2 > stored:
        raise ValueError(f"sh_degree={degree} needs {(degree + 1) ** 2} coefficients, got {stored}")
    return degree


def sh_coefficients(splats: ActivatedGaussians) -> tuple[Array, Array]:
    """``(sh0, shN)``, with an empty ``shN`` if there is none."""
    assert splats.sh0 is not None
    sh0, shN = splats.sh0, splats.shN
    if shN is None:
        shN = jnp.zeros((*sh0.shape[:-2], 0, sh0.shape[-1]), sh0.dtype)
    return sh0, shN


def per_camera(values: Array, batch_shape: tuple[int, ...], cameras: int, n: int) -> Array:
    """``values`` of shape ``[..., N, D]`` or ``[..., C, N, D]`` as ``[..., C, N, D]``."""
    has_c_dim = values.ndim == len(batch_shape) + 3
    if values.shape[-3 if has_c_dim else -2 : -1] != ((cameras, n) if has_c_dim else (n,)):
        raise ValueError(
            f"Expected values of shape [..., N, D] or [..., C, N, D] with C={cameras} and N={n}, "
            f"got {values.shape}. Spherical harmonics coefficients [N, K, D] need extras_sh_degree."
        )
    if has_c_dim:
        return values
    return jnp.broadcast_to(values[..., None, :, :], (*batch_shape, cameras, n, values.shape[-1]))


def evaluate_colors(
    coeffs: tuple[Array, Array],
    sh_degree: int,
    means: Array,
    viewmats: Array,
    viewmats_end: Array | None,
    radii: Array,
    visible: Array,
    options: StepOptions,
    color_carrier: Array | None,
) -> Array:
    """Evaluate spherical harmonics colors ``[..., C, N, 3]``."""
    if color_carrier is not None:
        centers = -_camera_offsets(viewmats, viewmats_end)
        means, centers, sh0, shN = jax.lax.stop_gradient((means, centers, *coeffs))
        degree = options.active_sh_degree
        degree = jnp.int32(sh_degree) if degree is None else degree
        colors = sh_colors(means, centers, sh0, shN, radii, degree, options.shN_gate)
        return colors + color_carrier
    if not options.direction_grad:
        means, viewmats, viewmats_end = jax.lax.stop_gradient((means, viewmats, viewmats_end))
    return spherical_harmonics(
        sh_degree,
        means,
        viewmats,
        coeffs,
        masks=visible,
        viewmats_rs=viewmats_end,
        clamp_rgb=True,
        _compute_cam_grad=options.camera_grad and options.direction_grad,
        _radii_mask=radii,
    )


def pack_sh3_inputs(
    means: Array,
    viewmats: Array,
    coeffs: tuple[Array, Array] | None,
    sh_degree: int | None,
    active_degree: Array | None,
    *,
    pallas: bool,
) -> tuple[Array, Array, Array, Array] | None:
    """Defer eligible SH3 evaluation to the compact rasterizer's packing kernel."""
    n = means.shape[-2]
    if not (
        sh_degree == 3
        and coeffs is not None
        and coeffs[0].shape == (n, 1, 3)
        and coeffs[1].shape == (n, 15, 3)
        and means.dtype == coeffs[0].dtype == jnp.float32
    ):
        return None
    if pallas:
        from .._src.pallas._mgpu import _is_blackwell

        if not _is_blackwell():
            return None

    return (
        means.reshape(-1),
        viewmats.astype(jnp.float32).reshape(-1),
        coeffs[1].reshape(-1),
        jnp.asarray(3 if active_degree is None else active_degree, dtype=jnp.int32).reshape(1),
    )


def pad_background(
    background: Array | None, color_dim: int, extra_dim: int, has_depth: bool, dtype
) -> Array | None:
    """Extend ``background`` with zeros for the depth channel and, if left out, the extras."""
    if background is None:
        return None
    if color_dim + extra_dim == 0:
        raise ValueError("background needs color or extras, a depth has none")
    bg_arr = jnp.asarray(background, dtype=dtype)
    if bg_arr.shape[-1] not in (color_dim or extra_dim, color_dim + extra_dim):
        raise ValueError(
            f"background needs one value for each of the {color_dim} color channels"
            + (f", optionally followed by the {extra_dim} extras" if extra_dim else "")
            + f", got shape {bg_arr.shape}"
        )
    pad_ch = color_dim + extra_dim + int(has_depth) - bg_arr.shape[-1]
    if pad_ch:
        return jnp.concatenate(
            [bg_arr, jnp.zeros((*bg_arr.shape[:-1], pad_ch), dtype=bg_arr.dtype)], axis=-1
        )
    return bg_arr
