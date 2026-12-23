# SPDX-FileCopyrightText: Copyright 2024-2026 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pure-JAX 3DGS camera & perspective/orthographic projection primitives."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array

from .._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, MIN_COMPENSATION
from .._math import _mask_nonfinite_rows, _quat_scale_to_covar_preci


def _world_to_cam(
    means: Array,  # [..., N, 3]
    covars: Array,  # [..., N, 3, 3]
    viewmats: Array,  # [..., C, 4, 4]
) -> tuple[Array, Array]:
    """Transform Gaussian means and 3x3 covariances from world to camera space."""
    R = viewmats[..., :3, :3]  # [..., C, 3, 3]
    t = viewmats[..., :3, 3]  # [..., C, 3]
    p = jax.lax.Precision.HIGHEST
    means_c = jnp.einsum("...cij,...nj->...cni", R, means, precision=p) + t[..., None, :]
    covars_c = jnp.einsum("...cij,...njk,...clk->...cnil", R, covars, R, precision=p)
    return means_c, covars_c


def _triu_to_full_3x3(triu: Array) -> Array:
    """Convert symmetric 6-element [c00, c01, c02, c11, c12, c22] to [..., 3, 3]."""
    c00, c01, c02, c11, c12, c22 = (triu[..., i] for i in range(6))
    return jnp.stack(
        [
            jnp.stack([c00, c01, c02], axis=-1),
            jnp.stack([c01, c11, c12], axis=-1),
            jnp.stack([c02, c12, c22], axis=-1),
        ],
        axis=-2,
    )


def _proj(
    means: Array,  # [..., C, N, 3] in camera space
    covars: Array,  # [..., C, N, 3, 3] in camera space
    Ks: Array,  # [..., C, 3, 3]
    width: int,
    height: int,
    camera_model: str = "pinhole",
) -> tuple[Array, Array]:
    """EWA 3D-to-2D projection for pinhole, ortho, and fisheye cameras."""
    tx, ty, tz = means[..., 0], means[..., 1], means[..., 2]
    fx = Ks[..., 0, 0][..., None]
    fy = Ks[..., 1, 1][..., None]
    cx = Ks[..., 0, 2][..., None]
    cy = Ks[..., 1, 2][..., None]
    zeros = jnp.zeros_like(tz)

    if camera_model == "pinhole":
        tan_fovx = 0.5 * width / fx
        tan_fovy = 0.5 * height / fy
        lim_x_pos = (width - cx) / fx + 0.3 * tan_fovx
        lim_x_neg = cx / fx + 0.3 * tan_fovx
        lim_y_pos = (height - cy) / fy + 0.3 * tan_fovy
        lim_y_neg = cy / fy + 0.3 * tan_fovy
        safe_tz = jnp.where(jnp.abs(tz) > 1e-8, tz, 1.0)
        tx_clamped = tz * jnp.clip(tx / safe_tz, -lim_x_neg, lim_x_pos)
        ty_clamped = tz * jnp.clip(ty / safe_tz, -lim_y_neg, lim_y_pos)
        rz = 1.0 / safe_tz
        rz2 = rz * rz
        J = jnp.stack(
            [
                jnp.stack([fx * rz, zeros, -fx * tx_clamped * rz2], axis=-1),
                jnp.stack([zeros, fy * rz, -fy * ty_clamped * rz2], axis=-1),
            ],
            axis=-2,
        )
        means2d = jnp.stack([fx * tx * rz + cx, fy * ty * rz + cy], axis=-1)
    elif camera_model == "ortho":
        J = jnp.stack(
            [
                jnp.stack([fx + zeros, zeros, zeros], axis=-1),
                jnp.stack([zeros, fy + zeros, zeros], axis=-1),
            ],
            axis=-2,
        )
        means2d = jnp.stack([fx * tx + cx, fy * ty + cy], axis=-1)
    elif camera_model == "fisheye":
        eps = 1e-7
        x2 = tx * tx + eps
        y2 = ty * ty
        xy = tx * ty
        rho2 = x2 + y2
        r_xy = jnp.sqrt(rho2)
        theta = jnp.arctan2(r_xy, tz + eps)
        means2d = jnp.stack([tx * fx * theta / r_xy + cx, ty * fy * theta / r_xy + cy], axis=-1)
        tau = 1.0 / (rho2 + tz * tz)
        a = tz * tau / rho2
        b = jnp.arctan2(r_xy, tz) / (r_xy * rho2)
        J = jnp.stack(
            [
                jnp.stack([fx * (x2 * a + y2 * b), fx * xy * (a - b), -fx * tx * tau], axis=-1),
                jnp.stack([fy * xy * (a - b), fy * (y2 * a + x2 * b), -fy * ty * tau], axis=-1),
            ],
            axis=-2,
        )
    else:
        raise ValueError(f"Unsupported camera_model for _proj: {camera_model!r}")

    covars2d = jnp.einsum(
        "...ij,...jk,...lk->...il", J, covars, J, precision=jax.lax.Precision.HIGHEST
    )
    return means2d, covars2d


def _fully_fused_projection(
    means: Array,
    covars: Array | None,
    quats: Array | None,
    scales: Array | None,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    packed: bool = False,
    sparse_grad: bool = False,
    calc_compensations: bool = False,
    camera_model: str = "pinhole",
    opacities: Array | None = None,
):
    """Differentiable 3DGS EWA projection (dense or packed)."""
    del sparse_grad
    if covars is None:
        if quats is None or scales is None:
            raise ValueError("Provide either covars or (quats, scales)")
        # The covariances hold the squares of the scales, which may overflow.
        finite, means, quats, scales, _ = _mask_nonfinite_rows(
            means, quats, scales, scales * scales
        )
        covars_3x3, _ = _quat_scale_to_covar_preci(
            quats, scales, compute_covar=True, compute_preci=False, triu=False
        )
    else:
        covars_3x3 = _triu_to_full_3x3(covars) if covars.shape[-1] == 6 else covars
        rows = covars_3x3.reshape(*covars_3x3.shape[:-2], 9)
        finite, means, rows = _mask_nonfinite_rows(means, rows)
        covars_3x3 = rows.reshape(covars_3x3.shape)

    means_c, covars_c = _world_to_cam(means, covars_3x3, viewmats)
    means2d, covars2d = _proj(means_c, covars_c, Ks, width, height, camera_model=camera_model)

    det_orig = covars2d[..., 0, 0] * covars2d[..., 1, 1] - covars2d[..., 0, 1] * covars2d[..., 1, 0]
    c00 = covars2d[..., 0, 0] + eps2d
    c01 = 0.5 * (covars2d[..., 0, 1] + covars2d[..., 1, 0])
    c11 = covars2d[..., 1, 1] + eps2d
    det_blur = c00 * c11 - c01 * c01

    valid_det = (det_blur > 0.0) & jnp.isfinite(det_blur)
    safe_det = jnp.where(valid_det, det_blur, 1.0)
    inv_det = jnp.where(valid_det, 1.0 / safe_det, 0.0)
    conics = jnp.stack([c11 * inv_det, -c01 * inv_det, c00 * inv_det], axis=-1)

    compensations = None
    if calc_compensations:
        ratio = jnp.where(valid_det, det_orig, 0.0) / safe_det
        compensations = jnp.sqrt(jnp.maximum(MIN_COMPENSATION * MIN_COMPENSATION, ratio))

    depths = means_c[..., 2]
    valid = finite[..., None, :] & valid_det & (depths >= near_plane) & (depths <= far_plane)

    extend = jnp.full_like(depths, GAUSSIAN_EXTEND)
    if opacities is not None:
        opac = jnp.broadcast_to(opacities[..., None, :], depths.shape)
        if compensations is not None:
            opac = opac * compensations
        valid = valid & (opac >= ALPHA_THRESHOLD)
        safe_opac = jnp.maximum(opac, ALPHA_THRESHOLD)
        extend = jnp.minimum(GAUSSIAN_EXTEND, jnp.sqrt(2.0 * jnp.log(safe_opac / ALPHA_THRESHOLD)))

    rx = jnp.ceil(extend * jnp.sqrt(jnp.maximum(c00, 0.0)))
    ry = jnp.ceil(extend * jnp.sqrt(jnp.maximum(c11, 0.0)))
    valid = (
        valid
        & ~((rx <= radius_clip) & (ry <= radius_clip))
        & (means2d[..., 0] + rx > 0.0)
        & (means2d[..., 0] - rx < float(width))
        & (means2d[..., 1] + ry > 0.0)
        & (means2d[..., 1] - ry < float(height))
    )

    radii = jnp.where(valid[..., None], jnp.stack([rx, ry], axis=-1), 0.0).astype(jnp.int32)
    means2d = jnp.where(valid[..., None], means2d, 0.0)
    depths = jnp.where(valid, depths, 0.0)
    conics = jnp.where(valid[..., None], conics, 0.0)
    if compensations is not None:
        compensations = jnp.where(valid, compensations, 0.0)

    if not packed:
        return radii, means2d, depths, conics, compensations

    # Pack visible entries along flattened (B, C, N)
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    C = viewmats.shape[-3]
    N = means.shape[-2]
    valid_3d = valid.reshape(B, C, N)
    if isinstance(valid_3d, jax.core.Tracer):
        raise ValueError(
            "fully_fused_projection(..., packed=True) has data-dependent output length "
            "and cannot be traced under jax.jit/vmap; pass packed=False inside @jax.jit."
        )
    b_idx, c_idx, g_idx = jnp.where(valid_3d)
    b_idx = b_idx.astype(jnp.int32)
    c_idx = c_idx.astype(jnp.int32)
    g_idx = g_idx.astype(jnp.int32)
    counts_per_img = jnp.sum(valid_3d.reshape(B * C, N), axis=-1, dtype=jnp.int32)
    indptr = jnp.concatenate([jnp.zeros((1,), dtype=jnp.int32), jnp.cumsum(counts_per_img)])
    radii_p = radii.reshape(B, C, N, 2)[b_idx, c_idx, g_idx]
    means2d_p = means2d.reshape(B, C, N, 2)[b_idx, c_idx, g_idx]
    depths_p = depths.reshape(B, C, N)[b_idx, c_idx, g_idx]
    conics_p = conics.reshape(B, C, N, 3)[b_idx, c_idx, g_idx]
    comps_p = (
        compensations.reshape(B, C, N)[b_idx, c_idx, g_idx] if compensations is not None else None
    )
    return b_idx, c_idx, g_idx, indptr, radii_p, means2d_p, depths_p, conics_p, comps_p
