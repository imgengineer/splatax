# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Quaternion operators in xyzw [qx, qy, qz, qw] convention matching gsplat.geometry."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array

#: Absolute dot product of the normalized quaternions above which
#: :func:`~splatax.geometry.functional.quat_slerp` uses normalized linear interpolation instead
#: of spherical linear interpolation.
SLERP_SMALL_ANGLE_DOT_THRESHOLD: float = 0.9995


def _norm_eps(dtype) -> float:
    return 1e-12 if dtype == jnp.float64 else 1e-7


def _validate_quat(q: Array, name: str = "quat") -> Array:
    q = jnp.asarray(q)
    if q.ndim < 1 or q.shape[-1] != 4:
        raise ValueError(f"{name} must have shape (..., 4), got {q.shape}")
    return q


def _validate_same_batch(a: Array, b: Array, name_a: str, name_b: str) -> None:
    if a.shape[:-1] != b.shape[:-1]:
        raise ValueError(
            f"{name_a} and {name_b} must have identical batch shapes, "
            f"got {a.shape[:-1]} vs {b.shape[:-1]}"
        )


def quat_normalize_safe(quat: Array) -> Array:
    """Safely normalize xyzw quaternion; degenerate norms return [0, 0, 0, 1] with zero grad."""
    q = _validate_quat(quat)
    eps = _norm_eps(q.dtype)
    sq_norm = jnp.sum(q * q, axis=-1, keepdims=True)
    valid = sq_norm >= eps
    safe_sq = jnp.where(valid, sq_norm, 1.0)
    normalized = q / jnp.sqrt(safe_sq)
    ident = jnp.zeros_like(q).at[..., 3].set(1.0)
    return jnp.where(valid, normalized, ident)


def quat_conjugate(q: Array) -> Array:
    """Conjugate of xyzw quaternion: (-x, -y, -z, w)."""
    q = _validate_quat(q, "q")
    return q * jnp.array([-1.0, -1.0, -1.0, 1.0], dtype=q.dtype)


def quat_inverse(q: Array) -> Array:
    """Inverse of unit xyzw quaternion (delegates to quat_conjugate)."""
    return quat_conjugate(q)


def quat_multiply(q1: Array, q2: Array) -> Array:
    """Hamilton product q1 * q2 in xyzw convention."""
    q1 = _validate_quat(q1, "q1")
    q2 = _validate_quat(q2, "q2")
    _validate_same_batch(q1, q2, "q1", "q2")
    x1, y1, z1, w1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    x2, y2, z2, w2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return jnp.stack(
        [
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        ],
        axis=-1,
    )


def quat_rotate_vector(q: Array, v: Array) -> Array:
    """Rotate 3D vector v (..., 3) by xyzw quaternion q (..., 4)."""
    q = _validate_quat(q, "q")
    v = jnp.asarray(v)
    if v.ndim < 1 or v.shape[-1] != 3:
        raise ValueError(f"v must have shape (..., 3), got {v.shape}")
    _validate_same_batch(q, v, "q", "v")
    q_xyz = q[..., :3]
    qw = q[..., 3:4]
    uv = jnp.cross(q_xyz, v)
    uuv = jnp.cross(q_xyz, uv)
    return v + 2.0 * (qw * uv + uuv)


def quat_to_matrix(quat: Array) -> Array:
    """Convert xyzw quaternion (..., 4) to 3x3 rotation matrix (..., 3, 3)."""
    q = quat_normalize_safe(quat)
    x, y, z, w = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - z * w)
    r02 = 2.0 * (x * z + y * w)
    r10 = 2.0 * (x * y + z * w)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - x * w)
    r20 = 2.0 * (x * z - y * w)
    r21 = 2.0 * (y * z + x * w)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return jnp.stack(
        [
            jnp.stack([r00, r01, r02], axis=-1),
            jnp.stack([r10, r11, r12], axis=-1),
            jnp.stack([r20, r21, r22], axis=-1),
        ],
        axis=-2,
    )


def _reshape_t_for_batch(t: float | Array, batch_shape: tuple[int, ...], dtype) -> Array:
    t_arr = jnp.asarray(t, dtype=dtype)
    if t_arr.size == 1:
        return jnp.broadcast_to(t_arr.reshape(()), batch_shape)[..., None]
    n = 1
    for d in batch_shape:
        n *= d
    if t_arr.size != n:
        raise ValueError(f"t must have size 1 or {n}, got {t_arr.size}")
    return t_arr.reshape(batch_shape)[..., None]


def quat_slerp(q1: Array, q2: Array, t: float | Array) -> Array:
    """Spherical linear interpolation of xyzw quaternions with hemisphere alignment."""
    q1 = _validate_quat(q1, "q1")
    q2 = _validate_quat(q2, "q2")
    _validate_same_batch(q1, q2, "q1", "q2")
    t_arr = _reshape_t_for_batch(t, q1.shape[:-1], q1.dtype)
    q1n = quat_normalize_safe(q1)
    q2n = quat_normalize_safe(q2)
    dot = jnp.sum(q1n * q2n, axis=-1, keepdims=True)
    q2e = jnp.where(dot < 0.0, -q2n, q2n)
    c = jnp.clip(jnp.abs(dot), -1.0, 1.0)
    small = c > SLERP_SMALL_ANGLE_DOT_THRESHOLD
    safe_c = jnp.where(small, 0.0, c)
    theta = jnp.arccos(safe_c)
    sin_theta = jnp.sin(theta)
    safe_sin = jnp.where(small, 1.0, jnp.where(sin_theta > 1e-7, sin_theta, 1.0))
    slerp_res = (jnp.sin((1.0 - t_arr) * theta) * q1n + jnp.sin(t_arr * theta) * q2e) / safe_sin
    nlerp_res = quat_normalize_safe((1.0 - t_arr) * q1n + t_arr * q2e)
    return jnp.where(small, nlerp_res, slerp_res)


def quat_lerp(q1: Array, q2: Array, t: float) -> Array:
    """Normalized linear interpolation (NLERP) of xyzw quaternions; t must be float/int."""
    if not isinstance(t, (int, float)):
        raise TypeError(f"quat_lerp requires Python int or float for t, got {type(t).__name__}")
    q1 = _validate_quat(q1, "q1")
    q2 = _validate_quat(q2, "q2")
    _validate_same_batch(q1, q2, "q1", "q2")
    dot = jnp.sum(q1 * q2, axis=-1, keepdims=True)
    q2e = jnp.where(dot < 0.0, -q2, q2)
    return quat_normalize_safe((1.0 - float(t)) * q1 + float(t) * q2e)


def quat_from_axis_angle(axis: Array, angle: Array | float) -> Array:
    """Build xyzw quaternion (axis * sin(angle/2), cos(angle/2)). Does NOT normalize axis."""
    axis = jnp.asarray(axis)
    if axis.ndim < 1 or axis.shape[-1] != 3:
        raise ValueError(f"axis must have shape (..., 3), got {axis.shape}")
    ang = _reshape_t_for_batch(angle, axis.shape[:-1], axis.dtype)
    half = 0.5 * ang
    return jnp.concatenate([axis * jnp.sin(half), jnp.cos(half)], axis=-1)


def quat_angular_distance(q1: Array, q2: Array) -> Array:
    """Geodesic angular distance ``2 * acos(clamp(|dot(q1n, q2n)|, 0, 1))`` in radians."""
    q1 = _validate_quat(q1, "q1")
    q2 = _validate_quat(q2, "q2")
    _validate_same_batch(q1, q2, "q1", "q2")
    q1n = quat_normalize_safe(q1)
    q2n = quat_normalize_safe(q2)
    c = jnp.clip(jnp.abs(jnp.sum(q1n * q2n, axis=-1)), 0.0, 1.0)
    # Guard acos derivative near 1.0
    safe_c = jnp.minimum(c, 1.0 - (1e-12 if q1.dtype == jnp.float64 else 1e-7))
    return jnp.where(c >= 1.0, 0.0, 2.0 * jnp.arccos(safe_c))


def quat_identity(
    shape: tuple[int, ...] = (),
    dtype=jnp.float32,
    *,
    device=None,
) -> Array:
    """Return xyzw identity quaternion [0, 0, 0, 1] with batch shape `shape`."""
    out = jnp.zeros((*shape, 4), dtype=dtype).at[..., 3].set(1.0)
    if device is not None:
        if isinstance(device, jax.Device):
            out = jax.device_put(out, device)
    return out


def quat_manifold_interp(q1: Array, q2: Array, t: float | Array) -> Array:
    """Lie-group manifold interpolation q1 * exp(t * log(q1^{-1} * q2)) in xyzw."""
    q1 = _validate_quat(q1, "q1")
    q2 = _validate_quat(q2, "q2")
    _validate_same_batch(q1, q2, "q1", "q2")
    orig_dtype = q1.dtype
    work_dtype = jnp.float64 if jax.config.jax_enable_x64 else jnp.float32

    q1w = quat_normalize_safe(q1.astype(work_dtype))
    q2w = quat_normalize_safe(q2.astype(work_dtype))
    tw = _reshape_t_for_batch(t, q1.shape[:-1], work_dtype)

    dq = quat_multiply(quat_conjugate(q1w), q2w)
    # Hemisphere alignment: ensure w >= 0
    dq = jnp.where(dq[..., 3:4] < 0.0, -dq, dq)
    v = dq[..., :3]
    w = dq[..., 3:4]
    v_sq = jnp.sum(v * v, axis=-1, keepdims=True)

    # so3_log: omega = 2 * atan2(||v||, w) / ||v|| * v  (Taylor: 2/w * v for small ||v||)
    small_log = v_sq < 1e-12
    v_norm = jnp.sqrt(jnp.where(small_log, 1.0, v_sq))
    safe_w = jnp.where(jnp.abs(w) > 1e-12, w, 1.0)
    scale_log = jnp.where(
        small_log,
        2.0 / safe_w,
        2.0 * jnp.arctan2(v_norm, w) / v_norm,
    )
    omega = v * scale_log

    # Scale by t and so3_exp
    theta_vec = omega * tw
    theta_sq = jnp.sum(theta_vec * theta_vec, axis=-1, keepdims=True)
    small_exp = theta_sq < 1e-6
    theta = jnp.sqrt(jnp.where(small_exp, 1.0, theta_sq))
    half_theta = 0.5 * theta
    sinc_half = jnp.where(
        small_exp,
        0.5 - theta_sq / 48.0,
        jnp.sin(half_theta) / theta,
    )
    cos_half = jnp.where(small_exp, 1.0 - theta_sq / 8.0, jnp.cos(half_theta))
    exp_dq = jnp.concatenate([theta_vec * sinc_half, cos_half], axis=-1)
    res = quat_normalize_safe(quat_multiply(q1w, exp_dq))
    return res.astype(orig_dtype)


__all__ = [
    "SLERP_SMALL_ANGLE_DOT_THRESHOLD",
    "quat_angular_distance",
    "quat_conjugate",
    "quat_from_axis_angle",
    "quat_identity",
    "quat_inverse",
    "quat_lerp",
    "quat_manifold_interp",
    "quat_multiply",
    "quat_normalize_safe",
    "quat_rotate_vector",
    "quat_slerp",
    "quat_to_matrix",
]
