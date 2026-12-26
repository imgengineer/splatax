# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Changes of the set of Gaussians, and helpers of the strategies."""

from __future__ import annotations

import functools
from typing import Any, NamedTuple, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.compilation import jit
from ..gaussians import Gaussians

_Params = TypeVar("_Params")


@jit
def _split_rng_key_jit(cur: Array) -> tuple[Array, Array]:
    k1, k2 = jax.random.split(cur)
    return k1, k2


@jax.jit
def _rng_key_to_u32x2_jit(key: Array) -> Array:
    return jax.random.bits(key, (2,), dtype=jnp.uint32)


class KeySequence:
    """Hands out one random key after the other. ``key`` is the state of the sequence."""

    def __init__(self, key: Array) -> None:
        self.key = key

    def next(self) -> Array:
        self.key, key = _split_rng_key_jit(self.key)
        return key


_TF2X32_ROT = (13, 15, 26, 6, 17, 29, 16, 24)


def _threefry2x32_16(k0: Any, k1: Any, x0: Any, x1: Any, xp: Any) -> tuple[Any, Any]:
    """16-round pure-uint32 Threefry-2x32 counter PRNG (bit-identical in NumPy and JAX)."""
    u32 = xp.uint32
    k2 = k0 ^ k1 ^ u32(0x1BD11BDA)
    ks = (k0, k1, k2)
    x0 = x0 + k0
    x1 = x1 + k1
    for r in range(16):
        rot = _TF2X32_ROT[r & 7]
        x0 = x0 + x1
        x1 = ((x1 << u32(rot)) | (x1 >> u32(32 - rot))) ^ x0
        if (r & 3) == 3:
            s = (r + 1) >> 2
            x0 = x0 + ks[s % 3]
            x1 = x1 + ks[(s + 1) % 3] + u32(s)
    return x0, x1


def _split_noise_3(k0: Any, k1: Any, parent_idx: Any, child_id: Any, xp: Any) -> Any:
    """Zero-alloc counter-based N(0, 1) noise ``[..., 3]`` indexed by ``(parent_idx, child_id)``."""
    u32, f32 = xp.uint32, xp.float32
    c = (parent_idx.astype(u32) << u32(1)) | child_id.astype(u32)
    r0, r1 = _threefry2x32_16(k0, k1, c, u32(0), xp)
    r2, r3 = _threefry2x32_16(k0, k1, c, u32(1), xp)
    inv = f32(2.0**-24)
    u0 = ((r0 >> u32(8)).astype(f32) + f32(0.5)) * inv
    u1 = ((r1 >> u32(8)).astype(f32) + f32(0.5)) * inv
    u2 = ((r2 >> u32(8)).astype(f32) + f32(0.5)) * inv
    u3 = ((r3 >> u32(8)).astype(f32) + f32(0.5)) * inv
    two_pi = f32(2.0 * np.pi)
    m0 = xp.sqrt(f32(-2.0) * xp.log(u0))
    m1 = xp.sqrt(f32(-2.0) * xp.log(u2))
    a0, a1 = two_pi * u1, two_pi * u3
    return xp.stack([m0 * xp.cos(a0), m0 * xp.sin(a0), m1 * xp.cos(a1)], axis=-1)


def _array_device(ref: Any) -> Any | None:
    try:
        devs = ref.devices()
        if len(devs) == 1:
            return next(iter(devs))
    except Exception:
        pass
    return None


def _put_on_device(arr_np: np.ndarray, dev: Any | None) -> Array:
    arr_c = np.ascontiguousarray(arr_np)
    if dev is not None:
        return jax.device_put(arr_c, dev)
    return jnp.asarray(arr_c)


def _np_sigmoid(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), -80.0, 80.0)
    return (1.0 / (1.0 + np.exp(-xc))).astype(np.float32)


def _np_logit(x: np.ndarray) -> np.ndarray:
    xc = np.clip(np.asarray(x, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    return np.log(xc / (1.0 - xc)).astype(np.float32)


def _np_max_scale(log_scales: np.ndarray) -> np.ndarray:
    """Largest activated scale per Gaussian: ``np.max(np.exp(log_scales), axis=-1)``.

    Folds the trailing axis column by column: NumPy's reduction over a short trailing axis
    is ~20x slower (110 ms vs 6 ms at 4.6M Gaussians) and the result is bit-identical.
    """
    s = np.exp(np.asarray(log_scales, dtype=np.float32))
    out = s[..., 0]
    for i in range(1, s.shape[-1]):
        out = np.maximum(out, s[..., i])
    return out


def _np_quat_to_rotmat(quats: np.ndarray) -> np.ndarray:
    """Convert wxyz quaternions ``[M, 4]`` to rotation matrices ``[M, 3, 3]`` in NumPy."""
    q = np.asarray(quats, dtype=np.float32)
    norm = np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), np.float32(1e-8))
    q = q / norm
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    out = np.empty((q.shape[0], 3, 3), dtype=np.float32)
    out[:, 0, 0] = 1.0 - 2.0 * (y * y + z * z)
    out[:, 0, 1] = 2.0 * (x * y - w * z)
    out[:, 0, 2] = 2.0 * (x * z + w * y)
    out[:, 1, 0] = 2.0 * (x * y + w * z)
    out[:, 1, 1] = 1.0 - 2.0 * (x * x + z * z)
    out[:, 1, 2] = 2.0 * (y * z - w * x)
    out[:, 2, 0] = 2.0 * (x * z - w * y)
    out[:, 2, 1] = 2.0 * (y * z + w * x)
    out[:, 2, 2] = 1.0 - 2.0 * (x * x + y * y)
    return out


def max_logit(opacity: float) -> np.float32:
    """Logit of an opacity that is kept ``1e-6`` away from 0 and 1."""
    opacity = max(1e-6, min(1.0 - 1e-6, float(opacity)))
    return np.float32(np.log(opacity / (1.0 - opacity)))


class RowChange(NamedTuple):
    """New rows of all arrays with one row per Gaussian.

    Attributes:
        parents: Gaussian that each new row is a copy of.
        values: New arrays of the fields of :class:`~splatax.Gaussians` that are more than copies.
        moment_rows: Gaussian whose optimizer moments each new row takes over.
        new_moments: Rows whose moments start from zero instead.
    """

    parents: np.ndarray
    values: dict[str, np.ndarray]
    moment_rows: np.ndarray
    new_moments: np.ndarray


class PaddedChange(NamedTuple):
    """:class:`RowChange` of arrays that are padded to a capacity, on the device.

    Attributes:
        values: New arrays of the parameters that are more than copies.
        param_rows: Row that each new row is a copy of.
        moment_rows: Row whose optimizer moments each new row takes over.
        valid: Rows that hold a Gaussian.
        keep_moments: Rows whose moments do not start from zero.
    """

    values: dict[str, Array]
    param_rows: Array
    moment_rows: Array
    valid: Array
    keep_moments: Array


def _is_gaussians(x: Any) -> bool:
    return isinstance(x, Gaussians)


def find_gaussians(params: Any) -> Gaussians:
    """The :class:`~splatax.Gaussians` in a pytree of arrays with one row per Gaussian."""
    found = [x for x in jax.tree.leaves(params, is_leaf=_is_gaussians) if _is_gaussians(x)]
    if len(found) != 1:
        raise ValueError(f"The parameters must contain one Gaussians object, got {len(found)}")
    n = found[0].means.shape[0]
    for x in jax.tree.leaves(params):
        if x.shape[:1] != (n,):
            raise ValueError(f"All parameters need {n} rows, one per Gaussian, got {x.shape}")
    return found[0]


def replace_gaussians(params: _Params, **values: Any) -> _Params:
    """``params`` with new fields of its :class:`~splatax.Gaussians`."""
    return jax.tree.map(
        lambda x: x.replace(**values) if _is_gaussians(x) else x, params, is_leaf=_is_gaussians
    )


def apply_change(params: _Params, opt_state: Any, change: RowChange) -> tuple[_Params, Any]:
    """Carry out ``change`` with NumPy, which has nothing to compile for each new shape.

    The arrays of ``params`` and those of ``opt_state``, except for scalars, have one row per
    Gaussian.
    """
    n = find_gaussians(params).means.shape[0]

    def copied(x: Array) -> Array:
        return _put_on_device(np.asarray(x)[change.parents], _array_device(x))

    def changed(x: Any) -> Any:
        if not _is_gaussians(x):
            return copied(x)
        device = _array_device(x.means)
        copies = jax.tree.map(copied, x.replace(**dict.fromkeys(change.values)))
        return copies.replace(**{k: _put_on_device(v, device) for k, v in change.values.items()})

    def moments(x: Any) -> Any:
        if jnp.ndim(x) == 0:
            return x
        if x.shape[0] != n:
            raise ValueError(
                f"The arrays of opt_state need {n} rows, one per Gaussian, got {x.shape}. Give "
                "parameters of another kind an optimizer of their own"
            )
        rows = np.asarray(x)[change.moment_rows]
        rows[change.new_moments] = 0
        return _put_on_device(rows, _array_device(x))

    params = jax.tree.map(changed, params, is_leaf=_is_gaussians)
    return params, jax.tree.map(moments, opt_state)


def remove(params: _Params, opt_state: Any, mask: Array) -> tuple[_Params, Any, Array]:
    """Remove the Gaussians where ``mask`` is true.

    Args:
        params: :class:`~splatax.Gaussians`, or a pytree that contains them and other arrays with
            one row per Gaussian.
        opt_state: State of an Optax optimizer of ``params``.
        mask: Boolean array, ``(N,)``.

    Returns:
        New parameters, new optimizer state, and the former index of each Gaussian, ``(M,)``.
    """
    rows = np.flatnonzero(~np.asarray(mask, dtype=np.bool_))
    change = RowChange(rows, {}, rows, np.zeros(rows.size, dtype=np.bool_))
    return (*apply_change(params, opt_state, change), jnp.asarray(rows, dtype=jnp.int32))


def reset_opacities(params: _Params, opt_state: Any, value: float) -> tuple[_Params, Any]:
    """Limit the opacities to ``value`` and set their optimizer moments to zero.

    Args:
        params: :class:`~splatax.Gaussians`, or a pytree that contains them.
        opt_state: State of an Optax optimizer of ``params``.
        value: Largest opacity.

    Returns:
        New parameters and new optimizer state.
    """
    logits = jnp.minimum(find_gaussians(params).logit_opacities, max_logit(value))
    opt_state = jax.tree.map(
        lambda x: (
            x.replace(logit_opacities=jax.tree.map(jnp.zeros_like, x.logit_opacities))
            if _is_gaussians(x)
            else x
        ),
        opt_state,
        is_leaf=_is_gaussians,
    )
    return replace_gaussians(params, logit_opacities=logits), opt_state


def _quat_rotate_vec(quats: Array, vecs: Array) -> Array:
    """Rotate 3D vectors ``[N, 3]`` by wxyz quaternions ``[N, 4]`` without materializing 3x3 matrices."""
    q = quats * jax.lax.rsqrt(jnp.maximum(jnp.sum(quats * quats, axis=-1, keepdims=True), 1e-16))
    q_w = q[:, :1]
    q_xyz = q[:, 1:]
    t = 2.0 * jnp.cross(q_xyz, vecs)
    return vecs + q_w * t + jnp.cross(q_xyz, t)


@functools.partial(jit, donate_argnums=(0,))
def _gpu_reset_bucket_opacity(opas: Array, n: Array, max_logit: Array) -> Array:
    """Clamp active opacity logits to ``<= max_logit`` and keep inactive tail at ``-100`` on GPU."""
    active = jnp.arange(opas.shape[0], dtype=jnp.int32) < n
    return jnp.where(active, jnp.minimum(opas, max_logit), jnp.asarray(-100.0, dtype=opas.dtype))


@functools.partial(jit, static_argnames=("pad_kind",))
def _gpu_gather_bucket_param_special(
    arr: Array, src_idx: Array, valid: Array, *, pad_kind: str
) -> Array:
    gathered = arr[src_idx]
    v_mask = valid.reshape((-1,) + (1,) * (arr.ndim - 1))
    if pad_kind == "quats":
        pad_val = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=arr.dtype)
    elif pad_kind == "means":
        pad_val = jnp.asarray(1e12, dtype=arr.dtype)
    elif pad_kind == "opacities":
        pad_val = jnp.asarray(-100.0, dtype=arr.dtype)
    else:
        pad_val = jnp.asarray(-10.0, dtype=arr.dtype)
    return jnp.where(v_mask, gathered, pad_val)


def _gpu_gather_bucket_param(arr: Array, src_idx: Array, valid: Array, *, pad_kind: str) -> Array:
    """Gather a parameter tensor along axis 0 on GPU and fill inactive tail slots."""
    if pad_kind in ("quats", "means", "opacities", "scales"):
        return _gpu_gather_bucket_param_special(arr, src_idx, valid, pad_kind=pad_kind)
    # Zero-padded params (sh0, shN, etc.) share the exact same JIT as Adam moments with zero copy.
    return _gpu_gather_bucket_moment(arr, src_idx, valid)


@jit
def _gpu_gather_bucket_moment_jit(arr: Array, src_idx: Array, keep_mom: Array) -> Array:
    """Gather a non-empty Adam moment tensor along axis 0 on GPU and zero new/inactive slots."""
    gathered = arr[src_idx]
    k_mask = keep_mom.reshape((-1,) + (1,) * (arr.ndim - 1))
    return jnp.where(k_mask, gathered, jnp.asarray(0.0, dtype=arr.dtype))


def _gpu_gather_bucket_moment(arr: Array, src_idx: Array, keep_mom: Array) -> Array:
    """Gather an Adam moment tensor along axis 0 on GPU and zero new/inactive slots."""
    if arr.size == 0:
        return jnp.zeros(
            (int(src_idx.shape[0]), *arr.shape[1:]),
            dtype=arr.dtype,
            device=_array_device(arr),
        )
    return _gpu_gather_bucket_moment_jit(arr, src_idx, keep_mom)


def _morton_part1by2_u32(v: Array) -> Array:
    """Spread the low 10 bits of a ``uint32`` array with two zero bits between each."""
    v = (v ^ (v << jnp.uint32(16))) & jnp.uint32(0x030000FF)
    v = (v ^ (v << jnp.uint32(8))) & jnp.uint32(0x0300F00F)
    v = (v ^ (v << jnp.uint32(4))) & jnp.uint32(0x030C30C3)
    v = (v ^ (v << jnp.uint32(2))) & jnp.uint32(0x09249249)
    return v


@jit
def _gpu_morton_order_bucket(means: Array, n: Array) -> Array:
    """Compute a stable 30-bit 3D Morton permutation keeping padded tail slots fixed.

    Uses smooth monotonic contraction ``y / (1 + |y|)`` scaled by mean absolute deviation so
    distant unbounded sky/floater points cannot collapse foreground spatial resolution.
    """
    cap = means.shape[0]
    idx = jnp.arange(cap, dtype=jnp.int32)
    active = idx < n
    m_f32 = means.astype(jnp.float32)
    finite = jnp.all(jnp.isfinite(m_f32), axis=-1)
    valid = active & finite
    valid_col = valid[:, None]
    m_safe = jnp.where(valid_col, m_f32, jnp.float32(0.0))
    denom = jnp.maximum(jnp.sum(valid.astype(jnp.float32)), jnp.float32(1.0))
    center = jnp.sum(m_safe, axis=0) / denom
    centered = jnp.where(valid_col, m_safe - center, jnp.float32(0.0))
    scale = jnp.maximum(jnp.sum(jnp.abs(centered), axis=0) / denom, jnp.float32(1e-3))
    y = centered / scale
    contracted = jnp.float32(0.5) * (y / (jnp.float32(1.0) + jnp.abs(y)) + jnp.float32(1.0))
    q = jnp.clip(contracted * jnp.float32(1023.0), jnp.float32(0.0), jnp.float32(1023.0)).astype(
        jnp.uint32
    )
    code = (
        _morton_part1by2_u32(q[:, 0])
        | (_morton_part1by2_u32(q[:, 1]) << jnp.uint32(1))
        | (_morton_part1by2_u32(q[:, 2]) << jnp.uint32(2))
    )
    code = jnp.where(valid, code, jnp.uint32(0x3FFFFFFE))
    code = jnp.where(active, code, jnp.uint32(0xFFFFFFFF))
    return jnp.argsort(code, stable=True).astype(jnp.int32)


@jit
def _gpu_permute_axis0(arr: Array, order: Array) -> Array:
    """Gather ``arr`` along axis 0 using static-shape permutation indices."""
    return arr[order]


@functools.partial(jit, static_argnames=("chunk",), donate_argnums=(0,))
def _gpu_permute_axis1_chunk(arr: Array, order: Array, start: Array, *, chunk: int) -> Array:
    """Permute a slice along axis 1 of a 3D bucket tensor in place to bound peak VRAM."""
    sl = jax.lax.dynamic_slice_in_dim(arr, start, chunk, axis=1)
    return jax.lax.dynamic_update_slice_in_dim(arr, sl[order], start, axis=1)


def _gpu_permute_bucket_array(arr: Array, order: Array) -> Array:
    """Permute a bucketed tensor along axis 0, chunking wide 3D tensors (e.g. ``shN``)."""
    if arr.size == 0:
        return arr
    if arr.ndim == 3:
        width = int(arr.shape[1])
        for divs in (3, 2):
            if width >= 6 and width % divs == 0:
                chunk = width // divs
                out = arr
                del arr
                for start in range(0, width, chunk):
                    out = _gpu_permute_axis1_chunk(
                        out, order, jnp.asarray(start, dtype=jnp.int32), chunk=chunk
                    )
                return out
    return _gpu_permute_axis0(arr, order)
