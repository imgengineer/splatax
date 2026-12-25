# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pure-JAX Spherical Harmonics (degrees 0..4) evaluation primitives."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array

from ..constants import SH_C0
from ..numerics import _safe_normalize


def _eval_sh_bases(degree: int, dirs: Array) -> Array:
    """Evaluate real SH basis functions up to `degree` (0..4) for unit dirs [..., 3]."""
    x, y, z = dirs[..., 0], dirs[..., 1], dirs[..., 2]
    bases = [jnp.full_like(x, SH_C0)]
    if degree >= 1:
        a = -0.48860251190292
        bases.extend([a * y, -a * z, a * x])
    if degree >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        bases.extend(
            [
                1.092548430592079 * xy,
                -1.092548430592079 * yz,
                0.9461746957575601 * zz - 0.3153915652525201,
                -1.092548430592079 * xz,
                0.5462742152960395 * (xx - yy),
            ]
        )
    if degree >= 3:
        c1 = xx - yy
        s1 = 2.0 * xy
        c2 = x * c1 - y * s1
        s2 = x * s1 + y * c1
        bases.extend(
            [
                -0.5900435899266435 * s2,
                1.445305721320277 * z * s1,
                (-2.285228997322329 * zz + 0.4570457994644658) * y,
                z * (1.865881662950577 * zz - 1.119528997770346),
                (-2.285228997322329 * zz + 0.4570457994644658) * x,
                1.445305721320277 * z * c1,
                -0.5900435899266435 * c2,
            ]
        )
    if degree >= 4:
        c3 = x * c2 - y * s2
        s3 = x * s2 + y * c2
        bases.extend(
            [
                0.6258357354491763 * s3,
                -1.770130769779931 * z * s2,
                (3.31161143515146 * zz - 0.47308734787878) * s1,
                z * (-4.683325804901025 * zz + 2.007139630671868) * y,
                1.984313483298443 * zz * (1.865881662950577 * zz - 1.119528997770346)
                - 1.006230589874905 * (0.9461746957575601 * zz - 0.3153915652525201),
                z * (-4.683325804901025 * zz + 2.007139630671868) * x,
                (3.31161143515146 * zz - 0.47308734787878) * c1,
                -1.770130769779931 * z * c2,
                0.6258357354491763 * c3,
            ]
        )
    return jnp.stack(bases, axis=-1)


def _sh_view_dirs(
    means: Array,
    viewmats: Array,
    viewmats_rs: Array | None = None,
    batch_ids: Array | None = None,
    camera_ids: Array | None = None,
    gaussian_ids: Array | None = None,
) -> Array:
    """Compute normalized view directions mu_w + R^T t (matching gsplat)."""
    # Camera offset o_cam = R^T t, so viewdir = mu_w - (-R^T t) = mu_w + R^T t
    p = jax.lax.Precision.HIGHEST
    R0 = viewmats[..., :3, :3]
    t0 = viewmats[..., :3, 3]
    o_cam = jnp.einsum("...ji,...j->...i", R0, t0, precision=p)  # [..., C, 3]
    if viewmats_rs is not None:
        R1 = viewmats_rs[..., :3, :3]
        t1 = viewmats_rs[..., :3, 3]
        o_cam1 = jnp.einsum("...ji,...j->...i", R1, t1, precision=p)
        o_cam = 0.5 * (o_cam + o_cam1)

    if gaussian_ids is not None:
        # Packed mode: means [..., N, 3] flattened over batch dims
        B = int(math.prod(means.shape[:-2])) if means.ndim > 2 else 1
        N = means.shape[-2]
        C = viewmats.shape[-3]
        means_flat = means.reshape(B, N, 3)
        o_cam_flat = o_cam.reshape(B, C, 3)
        b_idx = jnp.zeros_like(gaussian_ids) if batch_ids is None else batch_ids
        c_idx = jnp.zeros_like(gaussian_ids) if camera_ids is None else camera_ids
        dirs = means_flat[b_idx, gaussian_ids] + o_cam_flat[b_idx, c_idx]
    else:
        # Dense mode: [..., C, N, 3]
        dirs = means[..., None, :, :] + o_cam[..., :, None, :]
        # A mean that is not finite must not make the gradients of the cameras NaN.
        dirs = jnp.where(jnp.isfinite(dirs), dirs, 0.0)
    return _safe_normalize(dirs)


def _spherical_harmonics(
    degrees_to_use: int,
    means: Array,
    viewmats: Array,
    coeffs: Array,
    masks: Array | None = None,
    batch_ids: Array | None = None,
    camera_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    viewmats_rs: Array | None = None,
) -> Array:
    """Evaluate spherical harmonics from camera poses and Gaussian means."""
    if not 0 <= degrees_to_use <= 4:
        raise ValueError(f"degrees_to_use must be in [0, 4], got {degrees_to_use}")
    num_bases = (degrees_to_use + 1) ** 2
    if coeffs.shape[-2] < num_bases:
        raise ValueError(
            f"coeffs needs at least {num_bases} bases for degree {degrees_to_use}, "
            f"got {coeffs.shape[-2]}"
        )
    dirs = _sh_view_dirs(means, viewmats, viewmats_rs, batch_ids, camera_ids, gaussian_ids)
    bases = _eval_sh_bases(degrees_to_use, dirs)  # [..., C, N, K] or [nnz, K]
    c_used = coeffs[..., :num_bases, :].astype(means.dtype)
    p = jax.lax.Precision.HIGHEST
    if gaussian_ids is not None:
        # Packed: bases [nnz, K], c_used [nnz, K, D]
        out = jnp.einsum("nk,nkd->nd", bases, c_used, precision=p)
    else:
        # Dense: bases [..., C, N, K], c_used [..., N, K, D] or [N, K, D]
        if c_used.ndim == 3 and bases.ndim >= 4:
            # Broadcast [N, K, D] over [..., C]
            out = jnp.einsum("...cnk,nkd->...cnd", bases, c_used, precision=p)
        elif c_used.ndim == bases.ndim:
            # c_used [..., N, K, D] -> broadcast over C
            out = jnp.einsum("...cnk,...nkd->...cnd", bases, c_used, precision=p)
        else:
            out = jnp.einsum("...cnk,...cnkd->...cnd", bases, c_used, precision=p)
    if masks is not None:
        out = jnp.where(masks[..., None], out, 0.0)
    return out.astype(means.dtype)


def _spherical_harmonics_l0(sh0: Array) -> Array:
    """Evaluate degree-0 SH: sh0 [N, 1, D] -> [N, D] float32."""
    return sh0[..., 0, :].astype(jnp.float32) * SH_C0


def _spherical_harmonics_l1_plus(
    degrees_to_use: int,
    means: Array,
    viewmats: Array,
    shN: Array,
    masks: Array | None = None,
    batch_ids: Array | None = None,
    camera_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    viewmats_rs: Array | None = None,
) -> Array:
    """Evaluate SH degrees 1..degrees_to_use using shN [..., K-1, D]."""
    if degrees_to_use <= 0:
        if gaussian_ids is not None:
            return jnp.zeros((gaussian_ids.shape[0], shN.shape[-1]), dtype=means.dtype)
        batch = means.shape[:-2]
        C = viewmats.shape[-3]
        N = means.shape[-2]
        return jnp.zeros((*batch, C, N, shN.shape[-1]), dtype=means.dtype)
    num_bases_l1 = (degrees_to_use + 1) ** 2 - 1
    dirs = _sh_view_dirs(means, viewmats, viewmats_rs, batch_ids, camera_ids, gaussian_ids)
    bases = _eval_sh_bases(degrees_to_use, dirs)[..., 1 : 1 + num_bases_l1]
    c_used = shN[..., :num_bases_l1, :].astype(means.dtype)
    p = jax.lax.Precision.HIGHEST
    if gaussian_ids is not None:
        out = jnp.einsum("nk,nkd->nd", bases, c_used, precision=p)
    else:
        if c_used.ndim == 3 and bases.ndim >= 4:
            out = jnp.einsum("...cnk,nkd->...cnd", bases, c_used, precision=p)
        elif c_used.ndim == bases.ndim:
            out = jnp.einsum("...cnk,...nkd->...cnd", bases, c_used, precision=p)
        else:
            out = jnp.einsum("...cnk,...cnkd->...cnd", bases, c_used, precision=p)
    if masks is not None:
        out = jnp.where(masks[..., None], out, 0.0)
    return out.astype(means.dtype)
