# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Reproducible sums, norms, polynomials and quaternions."""

from __future__ import annotations

from collections.abc import Callable
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax._src import core as _jax_core

# Insert an XLA optimization barrier every few pairwise reduction stages. Without it, XLA GPU's
# fusion heuristic inlines and duplicates the entire slice/add tree for medium reduction lengths
# (~500-1600 elements), inflating compile time by hundreds of milliseconds per call.
_FIXED_SUM_BARRIER_STRIDE = 3

# Compiler options for results that do not depend on the load of the GPU. While XLA compiles, it
# times its implementations of small sums and matrix products and keeps the fastest, but they round
# differently, and the measurements take up to 288 MiB of GPU memory. The second option also gives
# scatters a fixed order.
NO_AUTOTUNING = {"xla_gpu_autotune_level": 0}
REPRODUCIBLE = {"xla_gpu_deterministic_ops": True}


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


def _random_bits(n: int, seed: Array) -> Array:
    """A uint32 for each of ``n`` elements, from the hash (fmix32) that the kernels use as well."""
    h = jnp.arange(n, dtype=jnp.uint32) ^ (seed.astype(jnp.uint32) * jnp.uint32(0x9E3779B9))
    h = h ^ (h >> jnp.uint32(16))
    h = h * jnp.uint32(0x85EBCA6B)
    h = h ^ (h >> jnp.uint32(13))
    h = h * jnp.uint32(0xC2B2AE35)
    return h ^ (h >> jnp.uint32(16))


def _f32_to_bf16_sr(val: Array, seed: Array) -> Array:
    """Round float32 to one of the two nearest bfloat16 values at random, without a bias."""
    flat = val.astype(jnp.float32).reshape(-1)
    bits = jax.lax.bitcast_convert_type(flat, jnp.uint32)
    safe = (bits & jnp.uint32(0x7FFFFFFF)) < jnp.uint32(0x7F7F0000)
    random = _random_bits(flat.size, jnp.asarray(seed)) & jnp.uint32(0xFFFF)
    rounded = jnp.where(safe, bits + random, bits)
    hi16 = (rounded >> jnp.uint32(16)).astype(jnp.uint16)
    return jax.lax.bitcast_convert_type(hi16, jnp.bfloat16).reshape(val.shape)


def _f32_to_f16_sr(val: Array, seed: Array) -> Array:
    """Round float32 to one of the two nearest float16 values at random, without a bias."""
    flat = val.astype(jnp.float32).reshape(-1)
    bits = jax.lax.bitcast_convert_type(flat, jnp.uint32)
    safe = (bits & jnp.uint32(0x7FFFFFFF)) < jnp.uint32(0x477FE000)  # the largest float16
    # Other bits than those for a bfloat16 with the same seed.
    random = _random_bits(flat.size, jnp.asarray(seed)) >> jnp.uint32(19)
    rounded = jnp.where(safe, (bits + random) & jnp.uint32(0xFFFFE000), bits)
    return jax.lax.bitcast_convert_type(rounded, jnp.float32).astype(jnp.float16).reshape(val.shape)


class CodeFormat(NamedTuple):
    """Integers that stand for numbers ``x >= 0``: the upper bits of ``x + low`` as float32.

    Their steps are logarithmic for numbers above ``low`` and linear near zero. The code of zero is
    0, because those bits of ``low`` are subtracted.

    Attributes:
        low: Where the scale changes, a power of two.
        shift: Number of the lower bits of the float32 that are left out.
        largest: Largest code. It also stands for all larger numbers.
    """

    low: float
    shift: int
    largest: int

    @property
    def first(self) -> int:
        """The upper bits of ``low``."""
        return int(np.float32(self.low).view(np.uint32)) >> self.shift


# Both Adam moments m and v of a coefficient fit into 16 bits: 10 bits for v, and a sign and 5 bits
# for the ratio m / sqrt(v), which stays below 7.3 for the usual decay rates. If the rounding has no
# bias, 16 steps for each octave of v and 4 for each octave of the ratio are enough. The range of v
# matters more: training was measurably worse with `low` at 2**-62. In trained scenes, sqrt(v) of the
# higher spherical harmonics is between 2**-33 and 2**-15 for images of 1.6 million pixels, and
# inversely proportional to the number of pixels.
V_CODE = CodeFormat(low=2.0**-78, shift=19, largest=1023)  # up to 2**-14
RATIO_CODE = CodeFormat(low=2.0**-5, shift=21, largest=31)  # up to 7


def _encoded(x: Array, random: Array, code: CodeFormat) -> Array:
    """The code (uint32) of float32 ``x >= 0``, rounded up or down at random, without a bias."""
    bits = jax.lax.bitcast_convert_type(x + jnp.float32(code.low), jnp.uint32)
    bits = bits + (random & jnp.uint32((1 << code.shift) - 1))
    return jnp.minimum((bits >> code.shift) - jnp.uint32(code.first), jnp.uint32(code.largest))


def _decoded(steps: Array, code: CodeFormat) -> Array:
    bits = (steps + jnp.uint32(code.first)) << code.shift
    return jax.lax.bitcast_convert_type(bits, jnp.float32) - jnp.float32(code.low)


def pack_moments(m: Array, v: Array, seed: Array) -> Array:
    """Both Adam moments as one uint16 for each element. Zeros become 0."""
    random = _random_bits(v.size, jnp.asarray(seed)).reshape(v.shape)
    v_steps = _encoded(v, random, V_CODE)
    # With the root of the rounded second moment, the first one is right on average.
    root = jnp.sqrt(_decoded(v_steps, V_CODE))
    ratio = jnp.where(root > 0.0, jnp.abs(m) / jnp.where(root > 0.0, root, 1.0), 0.0)
    ratio_steps = _encoded(ratio, random >> jnp.uint32(6), RATIO_CODE)
    sign = jnp.signbit(m).astype(jnp.uint32)
    return ((v_steps << 6) | (sign << 5) | ratio_steps).astype(jnp.uint16)


def unpack_moments(packed: Array) -> tuple[Array, Array]:
    """The two moments (float32) of :func:`pack_moments`."""
    bits = packed.astype(jnp.uint32)
    v = _decoded(bits >> 6, V_CODE)
    m = _decoded(bits & jnp.uint32(31), RATIO_CODE) * jnp.sqrt(v)
    return jnp.where((bits & jnp.uint32(32)) != 0, -m, m), v


def _horner(coeffs: Array, x: Array) -> Array:
    """Polynomial ``sum_i coeffs[..., i] * x**i``."""
    y = jnp.broadcast_to(coeffs[..., -1], x.shape).astype(x.dtype)
    for i in range(coeffs.shape[-1] - 2, -1, -1):
        y = y * x + coeffs[..., i]
    return y


def _solve_monotonic(
    fn: Callable[[Array], Array],
    derivative: Callable[[Array], Array],
    y: Array,
    x: Array,
    n_iters: int,
    tol: float = 1e-6,
) -> tuple[Array, Array]:
    """Solve ``fn(x) = y`` with Newton's method from the guess ``x``: solution, and if it converged."""
    converged = jnp.zeros(y.shape, dtype=jnp.bool_)
    for _ in range(n_iters):
        f_val = fn(x) - y
        df_val = derivative(x)
        safe_df = jnp.where(jnp.abs(df_val) > 1e-12, df_val, 1.0)
        dx = jnp.where(jnp.abs(df_val) > 1e-12, f_val / safe_df, 0.0)
        newly = jnp.abs(dx) < tol
        x = jnp.where(converged, x, x - dx)
        converged = converged | newly
    return x, converged


def _quat_to_rotmat(quats: Array) -> Array:
    """Convert wxyz quaternions [..., 4] to rotation matrices [..., 3, 3]."""
    q = safe_normalize(quats)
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
    return safe_normalize(out)


def _quat_normalize_rotation(q: Array) -> Array:
    """Normalize wxyz quaternion; map zero vector to (1,0,0,0) and canonicalize w >= 0."""
    sq_norm = jnp.sum(q * q, axis=-1, keepdims=True)
    ident = jnp.zeros_like(q).at[..., 0].set(1.0)
    qn = jnp.where(sq_norm > 0.0, safe_normalize(q), ident)
    return jnp.where(qn[..., :1] < 0.0, -qn, qn)


def _quat_inverse(q: Array) -> Array:
    """Conjugate/inverse of unit wxyz quaternion."""
    return q * jnp.array([1.0, -1.0, -1.0, -1.0], dtype=q.dtype)


def _quat_rotate(q: Array, v: Array) -> Array:
    """Rotate 3D vector v [..., 3] by wxyz quaternion q [..., 4]."""
    qn = safe_normalize(q)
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
    return safe_normalize(out)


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


def _mask_nonfinite_rows(*params: Array) -> tuple[Array, ...]:
    """Mask of the Gaussians that are finite in all parameters, followed by the parameters.

    The parameters of the other Gaussians become ones. These Gaussians are not rendered, but if
    their values took part in the computation, the gradients of everything that the Gaussians
    share, such as the cameras, would be NaN.
    """
    finite = jnp.ones(params[0].shape[:-1], dtype=bool)
    for p in params:
        finite &= jnp.all(jnp.isfinite(p), axis=-1)
    return finite, *(jnp.where(finite[..., None], p, 1.0) for p in params)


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
