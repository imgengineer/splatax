# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""TPU-optimized Spherical Harmonics (degrees 0..4) with split-coeff zero-concatenation fusion.

Avoids both HBM layout transposes and the 54 MB ``jnp.concatenate([sh0, shN])`` copy in split
coefficient mode by contracting ``SH_C0 * sh0`` and degree ``1..deg`` bases directly in the native
TPU HBM layout, letting XLA jointly fuse the full forward+backward VPU graph without a custom-VJP
barrier while preserving exact ``clamp_rgb``, ``skip_shN_grad``, and ``compute_cam_grad`` semantics.
"""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import Array

from ..._constants import (
    SH_C0,
    SH_C1,
    SH_C2_0,
    SH_C2_2,
    SH_C2_2B,
    SH_C2_4,
    SH_C3_0,
    SH_C3_1,
    SH_C3_2A,
    SH_C3_2B,
    SH_C3_3A,
    SH_C3_3B,
    SH_C4_0,
    SH_C4_1,
    SH_C4_2A,
    SH_C4_2B,
    SH_C4_3A,
    SH_C4_3B,
    SH_C4_4A,
    SH_C4_4B,
)
from ..._impl.sh import _spherical_harmonics as _spherical_harmonics_jax


def _eval_sh_l1_bases(x: Array, y: Array, z: Array, deg: int) -> Array:
    """Evaluate real SH basis functions for degrees ``1..deg`` -> ``[..., K-1]``."""
    bases: list[Array] = []
    if deg >= 1:
        bases.extend([-SH_C1 * y, SH_C1 * z, -SH_C1 * x])
    if deg >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        bases.extend(
            [
                SH_C2_0 * xy,
                -SH_C2_0 * yz,
                SH_C2_2 * zz - SH_C2_2B,
                -SH_C2_0 * xz,
                SH_C2_4 * (xx - yy),
            ]
        )
    if deg >= 3:
        c1 = xx - yy
        s1 = 2.0 * xy
        c2 = x * c1 - y * s1
        s2 = x * s1 + y * c1
        bases.extend(
            [
                SH_C3_0 * s2,
                SH_C3_1 * z * s1,
                (SH_C3_2A * zz + SH_C3_2B) * y,
                z * (SH_C3_3A * zz - SH_C3_3B),
                (SH_C3_2A * zz + SH_C3_2B) * x,
                SH_C3_1 * z * c1,
                SH_C3_0 * c2,
            ]
        )
    if deg >= 4:
        c3 = x * c2 - y * s2
        s3 = x * s2 + y * c2
        bases.extend(
            [
                SH_C4_0 * s3,
                SH_C4_1 * z * s2,
                (SH_C4_2A * zz - SH_C4_2B) * s1,
                z * (SH_C4_3A * zz + SH_C4_3B) * y,
                SH_C4_4A * zz * (SH_C3_3A * zz - SH_C3_3B)
                - SH_C4_4B * (SH_C2_2 * zz - SH_C2_2B),
                z * (SH_C4_3A * zz + SH_C4_3B) * x,
                (SH_C4_2A * zz - SH_C4_2B) * c1,
                SH_C4_1 * z * c2,
                SH_C4_0 * c3,
            ]
        )
    return jnp.stack(bases, axis=-1)


def _compute_o_cam(viewmats: Array, viewmats_rs: Array | None) -> Array:
    """Camera center negation ``o_cam = R^T t`` of shape ``[B, C, 3]``."""
    p = jax.lax.Precision.HIGHEST
    r0 = viewmats[..., :3, :3]
    t0 = viewmats[..., :3, 3]
    o_cam = jnp.einsum("...ji,...j->...i", r0, t0, precision=p)
    if viewmats_rs is not None:
        r1 = viewmats_rs[..., :3, :3]
        t1 = viewmats_rs[..., :3, 3]
        o_cam = 0.5 * (o_cam + jnp.einsum("...ji,...j->...i", r1, t1, precision=p))
    return o_cam


def spherical_harmonics_tpu(
    degrees_to_use: int,
    means: Array,
    viewmats: Array,
    coeffs: Array | tuple[Array, Array],
    masks: Array | None = None,
    batch_ids: Array | None = None,
    camera_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    viewmats_rs: Array | None = None,
    *,
    clamp_rgb: bool = False,
    skip_shN_grad: bool = False,
    compute_cam_grad: bool = True,
) -> Array:
    """TPU-fused Spherical Harmonics evaluation (degrees 0..4, dense + split/unified coeffs)."""
    if not 0 <= degrees_to_use <= 4:
        raise ValueError(f"degrees_to_use must be in [0, 4], got {degrees_to_use}")

    vm_eff = viewmats if compute_cam_grad else jax.lax.stop_gradient(viewmats)
    vm_rs_eff = (
        viewmats_rs
        if (viewmats_rs is None or compute_cam_grad)
        else jax.lax.stop_gradient(viewmats_rs)
    )

    # Packed mode delegates cleanly to pure JAX.
    if gaussian_ids is not None:
        coeffs_flat = (
            jnp.concatenate([coeffs[0], coeffs[1]], axis=-2)
            if isinstance(coeffs, tuple)
            else coeffs
        )
        out = _spherical_harmonics_jax(
            degrees_to_use,
            means,
            vm_eff,
            coeffs_flat,
            masks=masks,
            batch_ids=batch_ids,
            camera_ids=camera_ids,
            gaussian_ids=gaussian_ids,
            viewmats_rs=vm_rs_eff,
        )
        return jnp.maximum(out + 0.5, 0.0) if clamp_rgb else out

    is_split = isinstance(coeffs, tuple)
    means_f = jnp.asarray(means, dtype=jnp.float32)
    vm_f = jnp.asarray(vm_eff, dtype=jnp.float32)
    vm_rs_f = None if vm_rs_eff is None else jnp.asarray(vm_rs_eff, dtype=jnp.float32)

    batch_shape = means_f.shape[:-2]
    b_size = int(math.prod(batch_shape)) if batch_shape else 1
    n_gauss = int(means_f.shape[-2])
    c_size = int(vm_f.shape[-3])
    num_bases = (degrees_to_use + 1) ** 2
    num_l1 = num_bases - 1

    if is_split:
        sh0_in = jnp.asarray(coeffs[0], dtype=jnp.float32)
        shn_in = jnp.asarray(coeffs[1], dtype=jnp.float32)
        if skip_shN_grad:
            shn_in = jax.lax.stop_gradient(shn_in)
        k_total = int(sh0_in.shape[-2]) + int(shn_in.shape[-2])
        d_dim = int(sh0_in.shape[-1])
        coeffs_ndim = sh0_in.ndim
        coeffs_per_cam = coeffs_ndim == len(batch_shape) + 4
        shared_batch = coeffs_ndim == 3 and len(batch_shape) > 0
        sh0_used = sh0_in[..., :1, :]
        shn_used = shn_in[..., :num_l1, :] if num_l1 > 0 else None
    else:
        c_in = jnp.asarray(coeffs, dtype=jnp.float32)
        k_total = int(c_in.shape[-2])
        d_dim = int(c_in.shape[-1])
        coeffs_ndim = c_in.ndim
        coeffs_per_cam = coeffs_ndim == len(batch_shape) + 4
        shared_batch = coeffs_ndim == 3 and len(batch_shape) > 0
        sh0_used = c_in[..., :1, :]
        shn_used = c_in[..., 1:num_bases, :] if num_l1 > 0 else None

    if k_total < num_bases:
        raise ValueError(
            f"coeffs needs at least {num_bases} bases for degree {degrees_to_use}, got {k_total}"
        )

    if n_gauss == 0 or c_size == 0 or b_size == 0:
        return jnp.zeros((*batch_shape, c_size, n_gauss, d_dim), dtype=jnp.float32)

    def _view_coeff(arr: Array, k_len: int) -> Array:
        if coeffs_per_cam:
            return arr.reshape(b_size, c_size, n_gauss, k_len, d_dim)
        if shared_batch:
            return arr.reshape(1, 1, n_gauss, k_len, d_dim)
        return arr.reshape(b_size, 1, n_gauss, k_len, d_dim)

    s0_v = _view_coeff(sh0_used, 1)[..., 0, :]  # [B_or_1, C_or_1, N, D]
    raw = jnp.broadcast_to(jnp.float32(SH_C0) * s0_v, (b_size, c_size, n_gauss, d_dim))

    if num_l1 > 0 and shn_used is not None:
        means_3d = means_f.reshape(b_size, n_gauss, 3)
        vm_4d = vm_f.reshape(b_size, c_size, 4, 4)
        vm_rs_4d = None if vm_rs_f is None else vm_rs_f.reshape(b_size, c_size, 4, 4)
        o_cam = _compute_o_cam(vm_4d, vm_rs_4d)  # [B, C, 3]
        dirs = means_3d[:, None, :, :] + o_cam[:, :, None, :]  # [B, C, N, 3]
        dx, dy, dz = dirs[..., 0], dirs[..., 1], dirs[..., 2]
        norm2 = dx * dx + dy * dy + dz * dz
        # Safe gradient at norm2 == 0: guard input to rsqrt so d(rsqrt)/dx stays finite.
        safe_n2 = jnp.where(norm2 > 0.0, norm2, 1.0)
        inv_norm = jnp.where(norm2 > 0.0, jax.lax.rsqrt(safe_n2), 0.0)
        bases_l1 = _eval_sh_l1_bases(dx * inv_norm, dy * inv_norm, dz * inv_norm, degrees_to_use)
        sn_v = _view_coeff(shn_used, num_l1)  # [B_or_1, C_or_1, N, K-1, D]
        raw = raw + jnp.einsum(
            "...nk,...nkd->...nd", bases_l1, sn_v, precision=jax.lax.Precision.HIGHEST
        )

    if masks is not None:
        msk = jnp.asarray(masks, dtype=jnp.bool_).reshape(b_size, c_size, n_gauss, 1)
        raw = jnp.where(msk, raw, 0.0)

    out_4d = jnp.maximum(raw + 0.5, 0.0) if clamp_rgb else raw
    return out_4d.reshape(*batch_shape, c_size, n_gauss, d_dim)


__all__ = ["spherical_harmonics_tpu"]
