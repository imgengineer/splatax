# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compatibility shim mirroring `gsplat.cuda._math`."""

import jax.numpy as jnp
from jax import Array

from splatax._math import *  # noqa: F403
from splatax._math import (  # noqa: F401
    _eval_poly_inverse_horner_newton,
    _numerically_stable_norm2,
    _quat_inverse,
    _quat_normalize_rotation,
    _quat_rotate,
    _quat_scale_to_covar_preci,
    _quat_slerp,
    _quat_to_rotmat,
    _rotmat_to_quat,
    _safe_normalize,
)


def _quat_multiply(q1: Array, q2: Array) -> Array:
    """Product ``q1 * q2`` of wxyz quaternions [..., 4]."""
    w1, v1, w2, v2 = q1[..., :1], q1[..., 1:], q2[..., :1], q2[..., 1:]
    w = w1 * w2 - jnp.sum(v1 * v2, axis=-1, keepdims=True)
    return jnp.concatenate([w, w1 * v2 + w2 * v1 + jnp.cross(v1, v2)], axis=-1)


def _quat_scale_to_matrix(quats: Array, scales: Array) -> Array:
    """Matrices ``R * S`` [..., 3, 3] of wxyz quaternions and scales."""
    return _quat_to_rotmat(quats) * scales[..., None, :]


def _quat_scale_to_preci_half(quats: Array, scales: Array) -> Array:
    """Matrices ``R * S^-1`` [..., 3, 3] of wxyz quaternions and scales."""
    return _quat_to_rotmat(quats) / scales[..., None, :]
