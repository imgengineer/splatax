# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Core mathematical primitives for gsplat camera, quaternion, and polynomial ops."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax._src import core as _jax_core

# Insert an XLA optimization barrier every few pairwise reduction stages. Without it, XLA GPU's
# fusion heuristic inlines and duplicates the entire slice/add tree for medium reduction lengths
# (~500–1600 elements), inflating compile time by hundreds of milliseconds per call.
_FIXED_SUM_BARRIER_STRIDE = 3


def _fixed_order_sum_impl(x: Array, axis: int) -> Array:
    depth = 0
    while x.shape[axis] > 1:
        if x.shape[axis] % 2:
            pad = jnp.zeros_like(jax.lax.slice_in_dim(x, 0, 1, axis=axis))
            x = jnp.concatenate([x, pad], axis)
        x = jax.lax.slice_in_dim(x, 0, None, 2, axis) + jax.lax.slice_in_dim(x, 1, None, 2, axis)
        depth += 1
        if x.shape[axis] > 1 and depth % _FIXED_SUM_BARRIER_STRIDE == 0:
            x = jax.lax.optimization_barrier(x)
    return jax.lax.index_in_dim(x, 0, axis, keepdims=False)


_fixed_order_sum_jit = jax.jit(_fixed_order_sum_impl, static_argnames=("axis",))


def _fixed_order_sum(x: Array, axis: int) -> Array:
    """Sum over ``axis`` with a fixed pairwise tree of elementwise adds (bitwise reproducible).

    XLA may reduce a long axis with atomics, so its reductions can differ between runs. The
    kernels that accumulate per-block partial sums instead of adding them atomically reduce the
    partials with this.
    """
    norm_axis = axis % x.ndim
    if x.shape[norm_axis] > 8 and _jax_core.trace_ctx.is_top_level():
        # Avoid launching and compiling each pairwise level separately during eager execution
        # (for example packed camera-gradient reductions with tens of thousands of entries).
        return _fixed_order_sum_jit(x, axis=norm_axis)
    return _fixed_order_sum_impl(x, norm_axis)


def _take_fixed_order(table: Array, idx: Array) -> Array:
    """``table[idx]`` along the first axis, with a bitwise-reproducible gradient.

    The gradient of a gather is a scatter-add, which on GPU adds the gradients of a row picked
    more than once in no fixed order. Here each row adds its picks with ``_fixed_order_sum``.
    The backward pass costs ``idx.size * table.size`` operations, so this is meant for small
    batches of picks from small tables, such as per-image or per-camera parameters. Indices
    follow NumPy-style indexing: negative ones count from the end, and out-of-range ones are
    clamped, as ``table[idx]`` does in JAX.
    """
    n = table.shape[0]
    idx = jnp.asarray(idx, dtype=jnp.int32)
    return _take_rows_fixed_order(table, jnp.clip(jnp.where(idx < 0, idx + n, idx), 0, n - 1))


@jax.custom_vjp
def _take_rows_fixed_order(table: Array, idx: Array) -> Array:
    return table[idx]


def _take_rows_fixed_order_fwd(table: Array, idx: Array):
    return table[idx], (table, idx)


def _take_rows_fixed_order_bwd(res, g: Array):
    table, idx = res
    flat = idx.reshape(-1)
    g_flat = g.reshape(flat.shape[0], 1, *table.shape[1:])
    if table.shape[0] == 1:
        return _fixed_order_sum(g_flat, axis=0), None
    hit = flat[:, None] == jnp.arange(table.shape[0], dtype=flat.dtype)
    hit = hit.reshape(*hit.shape, *([1] * (table.ndim - 1)))
    return _fixed_order_sum(jnp.where(hit, g_flat, jnp.zeros_like(g_flat)), axis=0), None


_take_rows_fixed_order.defvjp(_take_rows_fixed_order_fwd, _take_rows_fixed_order_bwd)


def _numerically_stable_norm2(x: Array, y: Array) -> Array:
    """Compute sqrt(x^2 + y^2) without intermediate overflow/underflow."""
    abs_x = jnp.abs(x)
    abs_y = jnp.abs(y)
    m = jnp.maximum(abs_x, abs_y)
    n = jnp.minimum(abs_x, abs_y)
    safe_m = jnp.where(m > 0, m, 1.0)
    ratio = n / safe_m
    return jnp.where(m > 0, m * jnp.sqrt(1.0 + ratio * ratio), 0.0)


@jax.custom_vjp
def safe_normalize(v: Array) -> Array:
    """Normalize along last axis; returns 0 when norm is 0 and identity grad at 0."""
    sq_norm = jnp.sum(v * v, axis=-1, keepdims=True)
    safe_sq = jnp.where(sq_norm > 0.0, sq_norm, 1.0)
    inv_norm = jnp.where(sq_norm > 0.0, jax.lax.rsqrt(safe_sq), 0.0)
    return v * inv_norm


def _safe_normalize_fwd(v: Array):
    sq_norm = jnp.sum(v * v, axis=-1, keepdims=True)
    safe_sq = jnp.where(sq_norm > 0.0, sq_norm, 1.0)
    inv_norm = jnp.where(sq_norm > 0.0, jax.lax.rsqrt(safe_sq), 0.0)
    return v * inv_norm, (v, sq_norm, inv_norm)


def _safe_normalize_bwd(res, g: Array):
    v, sq_norm, inv_norm = res
    inv_norm3 = inv_norm * inv_norm * inv_norm
    dot = jnp.sum(g * v, axis=-1, keepdims=True)
    grad_nonzero = g * inv_norm - v * (dot * inv_norm3)
    return (jnp.where(sq_norm > 0.0, grad_nonzero, g),)


safe_normalize.defvjp(_safe_normalize_fwd, _safe_normalize_bwd)


class SafeNormalize:
    """API-compatible wrapper matching gsplat's SafeNormalize.apply(v)."""

    @staticmethod
    def apply(v: Array) -> Array:
        return safe_normalize(v)

    @staticmethod
    def forward(v: Array) -> Array:
        return safe_normalize(v)


def _safe_normalize(v: Array) -> Array:
    return safe_normalize(v)


class PolynomialProxy(ABC):
    """Abstract base for Horner-evaluated univariate polynomials."""

    def __init__(self, coeffs: Array):
        self.coeffs = jnp.asarray(coeffs)

    @abstractmethod
    def eval_horner(self, x: Array) -> Array:
        raise NotImplementedError


class FullPolynomialProxy(PolynomialProxy):
    """Evaluate sum_{i=0}^{N-1} c_i x^i via Horner's method."""

    def eval_horner(self, x: Array) -> Array:
        n = self.coeffs.shape[-1]
        if n == 0:
            return jnp.zeros_like(x)
        y = jnp.broadcast_to(self.coeffs[..., n - 1], x.shape).astype(x.dtype)
        for i in range(n - 2, -1, -1):
            y = y * x + self.coeffs[..., i]
        return y


class EvenPolynomialProxy(PolynomialProxy):
    """Evaluate sum_{i=0}^{N-1} c_i x^{2i} via Horner's method."""

    def eval_horner(self, x: Array) -> Array:
        n = self.coeffs.shape[-1]
        if n == 0:
            return jnp.zeros_like(x)
        x2 = x * x
        y = jnp.broadcast_to(self.coeffs[..., n - 1], x.shape).astype(x.dtype)
        for i in range(n - 2, -1, -1):
            y = y * x2 + self.coeffs[..., i]
        return y


class OddPolynomialProxy(PolynomialProxy):
    """Evaluate x * sum_{i=0}^{N-1} c_i x^{2i} via Horner's method."""

    def eval_horner(self, x: Array) -> Array:
        n = self.coeffs.shape[-1]
        if n == 0:
            return jnp.zeros_like(x)
        x2 = x * x
        y = jnp.broadcast_to(self.coeffs[..., n - 1], x.shape).astype(x.dtype)
        for i in range(n - 2, -1, -1):
            y = y * x2 + self.coeffs[..., i]
        return x * y


def _eval_poly_inverse_horner_newton(
    poly: PolynomialProxy,
    dpoly: PolynomialProxy,
    inv_approx: PolynomialProxy,
    y: Array,
    n_iters: int,
    tol: float = 1e-6,
) -> tuple[Array, Array]:
    """Invert a monotonic polynomial using Newton-Raphson initialized by inv_approx."""
    x = inv_approx.eval_horner(y)
    converged = jnp.zeros(y.shape, dtype=jnp.bool_)
    for _ in range(n_iters):
        f_val = poly.eval_horner(x) - y
        df_val = dpoly.eval_horner(x)
        safe_df = jnp.where(jnp.abs(df_val) > 1e-12, df_val, 1.0)
        dx = jnp.where(jnp.abs(df_val) > 1e-12, f_val / safe_df, 0.0)
        newly = jnp.abs(dx) < tol
        x = jnp.where(converged, x, x - dx)
        converged = converged | newly
    return x, converged


def compute_inverse_polynomial(
    forward_coeffs: Array | np.ndarray | list[float],
    input_range: tuple[float, float],
    num_samples: int = 1000,
) -> np.ndarray:
    """Compute a degree-5 inverse polynomial via Tikhonov-regularized least squares (k0=0)."""
    coeffs = np.asarray(forward_coeffs, dtype=np.float64)
    if coeffs.shape != (6,):
        raise ValueError(f"forward_coeffs must have shape (6,), got {coeffs.shape}")
    lo, hi = float(input_range[0]), float(input_range[1])
    xs = np.linspace(lo, hi, num_samples, dtype=np.float64)
    ys = np.zeros_like(xs)
    for i in range(5, -1, -1):
        ys = ys * xs + coeffs[i]
    # Design matrix [y^1, y^2, y^3, y^4, y^5] (k0 fixed to 0)
    design = np.stack([ys**k for k in range(1, 6)], axis=-1)
    reg = 1e-10 * np.eye(5, dtype=np.float64)
    inv_1_5 = np.linalg.solve(design.T @ design + reg, design.T @ xs)
    inv_coeffs = np.concatenate([[0.0], inv_1_5]).astype(np.float64)
    # Check accuracy
    x_rec = np.zeros_like(ys)
    for i in range(5, -1, -1):
        x_rec = x_rec * ys + inv_coeffs[i]
    span = max(abs(hi - lo), 1e-12)
    max_err = float(np.max(np.abs(x_rec - xs)))
    if max_err > 1e-3 * span:
        raise ValueError(
            f"Inverse polynomial fit max error {max_err:.3e} exceeds 1e-3 * span ({span:.3e})"
        )
    return inv_coeffs.astype(np.float32)


def _quat_to_rotmat(quats: Array) -> Array:
    """Convert wxyz quaternions [..., 4] to rotation matrices [..., 3, 3]."""
    q = _safe_normalize(quats)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r00 = 1.0 - 2.0 * (y * y + z * z)
    r01 = 2.0 * (x * y - w * z)
    r02 = 2.0 * (x * z + w * y)
    r10 = 2.0 * (x * y + w * z)
    r11 = 1.0 - 2.0 * (x * x + z * z)
    r12 = 2.0 * (y * z - w * x)
    r20 = 2.0 * (x * z - w * y)
    r21 = 2.0 * (y * z + w * x)
    r22 = 1.0 - 2.0 * (x * x + y * y)
    return jnp.stack(
        [
            jnp.stack([r00, r01, r02], axis=-1),
            jnp.stack([r10, r11, r12], axis=-1),
            jnp.stack([r20, r21, r22], axis=-1),
        ],
        axis=-2,
    )


def _rotmat_to_quat(rotmat: Array) -> Array:
    """Convert rotation matrices [..., 3, 3] to wxyz quaternions [..., 4] (Shepperd's method)."""
    r00, r01, r02 = rotmat[..., 0, 0], rotmat[..., 0, 1], rotmat[..., 0, 2]
    r10, r11, r12 = rotmat[..., 1, 0], rotmat[..., 1, 1], rotmat[..., 1, 2]
    r20, r21, r22 = rotmat[..., 2, 0], rotmat[..., 2, 1], rotmat[..., 2, 2]

    t0 = r00 + r11 + r22
    t1 = r00 - r11 - r22
    t2 = r11 - r00 - r22
    t3 = r22 - r00 - r11

    # Compute all 4 branches safely
    s0 = jnp.sqrt(jnp.maximum(t0 + 1.0, 1e-12)) * 0.5
    m0 = 0.25 / jnp.maximum(s0, 1e-12)
    q0 = jnp.stack([s0, (r21 - r12) * m0, (r02 - r20) * m0, (r10 - r01) * m0], axis=-1)

    s1 = jnp.sqrt(jnp.maximum(t1 + 1.0, 1e-12)) * 0.5
    m1 = 0.25 / jnp.maximum(s1, 1e-12)
    q1 = jnp.stack([(r21 - r12) * m1, s1, (r01 + r10) * m1, (r02 + r20) * m1], axis=-1)

    s2 = jnp.sqrt(jnp.maximum(t2 + 1.0, 1e-12)) * 0.5
    m2 = 0.25 / jnp.maximum(s2, 1e-12)
    q2 = jnp.stack([(r02 - r20) * m2, (r01 + r10) * m2, s2, (r12 + r21) * m2], axis=-1)

    s3 = jnp.sqrt(jnp.maximum(t3 + 1.0, 1e-12)) * 0.5
    m3 = 0.25 / jnp.maximum(s3, 1e-12)
    q3 = jnp.stack([(r10 - r01) * m3, (r02 + r20) * m3, (r12 + r21) * m3, s3], axis=-1)

    ts = jnp.stack([t0, t1, t2, t3], axis=-1)
    idx = jnp.argmax(ts, axis=-1)
    qs = jnp.stack([q0, q1, q2, q3], axis=-2)  # [..., 4, 4]
    out = jnp.take_along_axis(qs, idx[..., None, None], axis=-2)[..., 0, :]
    return _safe_normalize(out)


def _quat_normalize_rotation(q: Array) -> Array:
    """Normalize wxyz quaternion; map zero vector to (1,0,0,0) and canonicalize w >= 0."""
    sq_norm = jnp.sum(q * q, axis=-1, keepdims=True)
    ident = jnp.zeros_like(q).at[..., 0].set(1.0)
    qn = jnp.where(sq_norm > 0.0, _safe_normalize(q), ident)
    return jnp.where(qn[..., :1] < 0.0, -qn, qn)


def _quat_inverse(q: Array) -> Array:
    """Conjugate/inverse of unit wxyz quaternion."""
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def _quat_rotate(q: Array, v: Array) -> Array:
    """Rotate 3D vector v [..., 3] by wxyz quaternion q [..., 4]."""
    qn = _safe_normalize(q)
    w = qn[..., :1]
    q_xyz = qn[..., 1:]
    uv = jnp.cross(q_xyz, v)
    uuv = jnp.cross(q_xyz, uv)
    return v + 2.0 * (w * uv + uuv)


def _quat_slerp(q0: Array, q1: Array, t: Array | float) -> Array:
    """Spherical linear interpolation of unit wxyz quaternions."""
    t_arr = jnp.asarray(t, dtype=q0.dtype)
    if t_arr.ndim < q0.ndim:
        t_arr = t_arr[..., None]
    dot = jnp.sum(q0 * q1, axis=-1, keepdims=True)
    q1_eff = jnp.where(dot < 0.0, -q1, q1)
    cos_theta = jnp.clip(jnp.abs(dot), 0.0, 1.0)
    theta = jnp.arccos(jnp.minimum(cos_theta, 1.0 - 1e-7))
    sin_theta = jnp.sin(theta)
    safe_sin = jnp.where(sin_theta > 1e-7, sin_theta, 1.0)
    slerp_val = (jnp.sin((1.0 - t_arr) * theta) * q0 + jnp.sin(t_arr * theta) * q1_eff) / safe_sin
    lerp_val = (1.0 - t_arr) * q0 + t_arr * q1_eff
    out = jnp.where(cos_theta > 1.0 - 1e-6, lerp_val, slerp_val)
    return _safe_normalize(out)


def _quat_scale_to_covar_preci(
    quats: Array,
    scales: Array,
    compute_covar: bool = True,
    compute_preci: bool = True,
    triu: bool = False,
) -> tuple[Array | None, Array | None]:
    """Compute 3x3 covariance and/or precision from wxyz quats and scales."""
    rot = _quat_to_rotmat(quats)
    covars = None
    precis = None
    if compute_covar:
        m = rot * scales[..., None, :]
        covars = jnp.einsum("...ij,...kj->...ik", m, m, precision=jax.lax.Precision.HIGHEST)
        if triu:
            covars = jnp.stack(
                [
                    covars[..., 0, 0],
                    covars[..., 0, 1],
                    covars[..., 0, 2],
                    covars[..., 1, 1],
                    covars[..., 1, 2],
                    covars[..., 2, 2],
                ],
                axis=-1,
            )
    if compute_preci:
        inv_scales = 1.0 / scales
        p = rot * inv_scales[..., None, :]
        precis = jnp.einsum("...ij,...kj->...ik", p, p, precision=jax.lax.Precision.HIGHEST)
        if triu:
            precis = jnp.stack(
                [
                    precis[..., 0, 0],
                    precis[..., 0, 1],
                    precis[..., 0, 2],
                    precis[..., 1, 1],
                    precis[..., 1, 2],
                    precis[..., 2, 2],
                ],
                axis=-1,
            )
    return covars, precis


def _quat_scale_to_preci_half(quats: Array, scales: Array) -> Array:
    """Compute half-precision matrix P = R @ diag(1 / s) so P^T @ (x - mu) maps to canonical space."""
    rot = _quat_to_rotmat(quats)
    return rot * (1.0 / scales)[..., None, :]


def _solve_cubic_smallest_positive_root(a: float, b: float, c: float, d: float) -> float:
    """Smallest positive real root of a*x^3 + b*x^2 + c*x + d = 0 (Cardano / numpy roots)."""
    coeffs = np.array([a, b, c, d], dtype=np.float64)
    # Strip leading zeros
    nz = np.flatnonzero(np.abs(coeffs) > 1e-14)
    if len(nz) == 0:
        return math.inf
    roots = np.roots(coeffs[nz[0] :])
    real_pos = [float(r.real) for r in roots if abs(r.imag) < 1e-7 and r.real > 0.0]
    return min(real_pos) if real_pos else math.inf


def _normalize_backgrounds(
    backgrounds: Array,
    batch_img_shape: tuple[int, ...],
    n_imgs: int,
    channels: int,
    dtype,
) -> Array:
    """Validate and broadcast ``backgrounds`` to ``(*batch_img_shape, channels)``."""
    bg = jnp.asarray(backgrounds, dtype=dtype)
    target_shape = (*batch_img_shape, channels)
    if bg.shape == target_shape:
        return bg
    if bg.ndim == 2 and bg.shape == (n_imgs, channels):
        return bg.reshape(target_shape)
    return jnp.broadcast_to(bg, target_shape)


def _normalize_tile_masks(
    masks: Array,
    batch_img_shape: tuple[int, ...],
    n_imgs: int,
    tile_height: int,
    tile_width: int,
    dtype,
) -> Array:
    """Validate and broadcast tile ``masks`` to ``(*batch_img_shape, tile_height, tile_width)``."""
    msk = jnp.asarray(masks, dtype=dtype)
    target_shape = (*batch_img_shape, tile_height, tile_width)
    if msk.shape == target_shape:
        return msk
    if msk.ndim == 3 and msk.shape == (n_imgs, tile_height, tile_width):
        return msk.reshape(target_shape)
    return jnp.broadcast_to(msk, target_shape)
