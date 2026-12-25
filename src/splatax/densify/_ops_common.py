# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared host/device array, PRNG, bucket gather, Morton, and prune helpers for strategies."""

from __future__ import annotations

import functools
from collections.abc import Callable, MutableMapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from .._src.params import _unwrap_array as _unwrap


@jax.jit
def _split_rng_key_jit(cur: Array) -> tuple[Array, Array]:
    k1, k2 = jax.random.split(cur)
    return k1, k2


@jax.jit
def _rng_key_to_u32x2_jit(key: Array) -> Array:
    return jax.random.bits(key, (2,), dtype=jnp.uint32)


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


def _next_rng_key(state: MutableMapping[str, Any], key: Array | None = None) -> Array:
    if key is not None:
        return key
    cur = state.get("_rng_key")
    if cur is None:
        cur = jax.random.key(0)
    cur, sub = _split_rng_key_jit(cur)
    state["_rng_key"] = cur
    return sub


def _key_seed(key: Array) -> int:
    return int(_rng_key_to_u32x2_jit(key)[0])


def _array_device(ref: Any) -> Any | None:
    try:
        devs = ref.devices()
        if len(devs) == 1:
            return next(iter(devs))
    except Exception:
        pass
    return None


def _put_like(arr_np: np.ndarray, ref: Any) -> Array:
    arr_c = np.ascontiguousarray(arr_np)
    dev = _array_device(ref)
    if dev is not None:
        return jax.device_put(arr_c, dev)
    return jnp.asarray(arr_c)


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


def _update_param_with_optimizer(
    param_fn: Callable[[str, np.ndarray], np.ndarray],
    optimizer_fn: Callable[[str, np.ndarray], np.ndarray],
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    names: list[str] | None = None,
) -> None:
    """Apply host `param_fn` to params and `optimizer_fn` to optimizer moments (zero XLA compiles)."""
    target_names = list(params.keys()) if names is None else list(names)
    for name in target_names:
        old_p = params[name]
        old_val = _unwrap(old_p)
        dev = _array_device(old_val)
        new_np = param_fn(name, np.asarray(old_val))
        new_val = _put_on_device(new_np, dev)

        if isinstance(old_p, nnx.Variable):
            old_p.set_value(new_val)
            new_p = old_p
        else:
            params[name] = new_val
            new_p = new_val

        opt = optimizers.get(name)
        if opt is None:
            continue
        old_key = id(old_p)
        new_key = id(new_p)
        if hasattr(opt, "state"):
            st = opt.state.pop(old_key, None)
            if st is not None:
                for k, v in list(st.items()):
                    if k != "step" and isinstance(v, (jax.Array, np.ndarray)):
                        v_dev = _array_device(v) if isinstance(v, jax.Array) else dev
                        st[k] = _put_on_device(optimizer_fn(k, np.asarray(v)), v_dev)
                opt.state[new_key] = st
        if hasattr(opt, "param_groups"):
            for group in opt.param_groups:
                group["params"] = [new_p]


def _is_per_gaussian_state_tensor(k: str, v: Any, expected_n: int | None = None) -> bool:
    if k.startswith("_") or k in ("binoms", "rng_key"):
        return False
    if not isinstance(v, (jax.Array, np.ndarray)) or v.ndim < 1:
        return False
    if isinstance(v, jax.Array) and jnp.issubdtype(v.dtype, jax.dtypes.prng_key):
        return False
    return not (expected_n is not None and int(v.shape[0]) != expected_n)


def _update_state_tensors(
    state: MutableMapping[str, Any],
    fn: Callable[[str, np.ndarray], np.ndarray],
    *,
    expected_n: int | None = None,
) -> None:
    for k, v in list(state.items()):
        if _is_per_gaussian_state_tensor(k, v, expected_n=expected_n):
            dev = _array_device(v) if isinstance(v, jax.Array) else None
            state[k] = _put_on_device(fn(k, np.asarray(v)), dev)


def _np_duplicate_arr(arr: np.ndarray, sel: np.ndarray) -> np.ndarray:
    n = arr.shape[0]
    m = sel.shape[0]
    out = np.empty((n + m, *arr.shape[1:]), dtype=arr.dtype)
    out[:n] = arr
    out[n:] = arr[sel]
    return out


def _np_append_zeros(arr: np.ndarray, m: int) -> np.ndarray:
    n = arr.shape[0]
    out = np.empty((n + m, *arr.shape[1:]), dtype=arr.dtype)
    out[:n] = arr
    out[n:] = 0
    return out


def _np_split_arr(arr: np.ndarray, sel: np.ndarray, rest: np.ndarray) -> np.ndarray:
    nr = rest.shape[0]
    ns = sel.shape[0]
    out = np.empty((nr + 2 * ns, *arr.shape[1:]), dtype=arr.dtype)
    out[:nr] = arr[rest]
    picked = arr[sel]
    out[nr : nr + ns] = picked
    out[nr + ns :] = picked
    return out


def _np_split_zeros(arr: np.ndarray, rest: np.ndarray, n_sel: int) -> np.ndarray:
    nr = rest.shape[0]
    out = np.empty((nr + 2 * n_sel, *arr.shape[1:]), dtype=arr.dtype)
    out[:nr] = arr[rest]
    out[nr:] = 0
    return out


def _np_zero_at(v: np.ndarray, idxs: np.ndarray) -> np.ndarray:
    out = v.copy()
    out[idxs] = 0
    return out


_PLAN_MIN_ROWS = 65536


def _pad_plan_rows(arr: np.ndarray, fill: float = 0) -> np.ndarray:
    """Pad a host array along its first axis to a power of two of at least ``_PLAN_MIN_ROWS``."""
    rows = max(_PLAN_MIN_ROWS, 1 << (arr.shape[0] - 1).bit_length())
    out = np.full((rows, *arr.shape[1:]), fill, dtype=arr.dtype)
    out[: arr.shape[0]] = arr
    return out


def _quat_rotate_vec(quats: Array, vecs: Array) -> Array:
    """Rotate 3D vectors ``[N, 3]`` by wxyz quaternions ``[N, 4]`` without materializing 3x3 matrices."""
    q = quats * jax.lax.rsqrt(jnp.maximum(jnp.sum(quats * quats, axis=-1, keepdims=True), 1e-16))
    q_w = q[:, :1]
    q_xyz = q[:, 1:]
    t = 2.0 * jnp.cross(q_xyz, vecs)
    return vecs + q_w * t + jnp.cross(q_xyz, t)


@functools.partial(jax.jit, donate_argnums=(0,))
def _gpu_reset_bucket_opacity(opas: Array, n: Array, max_logit: Array) -> Array:
    """Clamp active opacity logits to ``<= max_logit`` and keep inactive tail at ``-100`` on GPU."""
    active = jnp.arange(opas.shape[0], dtype=jnp.int32) < n
    return jnp.where(active, jnp.minimum(opas, max_logit), jnp.asarray(-100.0, dtype=opas.dtype))


@functools.partial(jax.jit, static_argnames=("pad_kind",))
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


@jax.jit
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


@jax.jit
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


@jax.jit
def _gpu_permute_axis0(arr: Array, order: Array) -> Array:
    """Gather ``arr`` along axis 0 using static-shape permutation indices."""
    return arr[order]


@functools.partial(jax.jit, static_argnames=("chunk",), donate_argnums=(0,))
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


def remove(
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    state: MutableMapping[str, Any],
    mask: Array,
    scene: Any | None = None,
) -> None:
    """Remove Gaussians where boolean `mask` is True."""
    m_np = np.asarray(mask, dtype=np.bool_)
    sel_np = np.flatnonzero(~m_np)

    _update_param_with_optimizer(
        lambda name, p: p[sel_np],
        lambda k, v: v[sel_np],
        params,
        optimizers,
    )
    _update_state_tensors(state, lambda k, v: v[sel_np], expected_n=int(m_np.shape[0]))
    if scene is not None and hasattr(scene, "on_remove"):
        scene.on_remove(jnp.asarray(m_np, dtype=jnp.bool_))


def reset_opa(
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    state: MutableMapping[str, Any],
    value: float,
) -> None:
    """Clamp opacity logits to <= logit(value) and zero opacity optimizer moments."""
    del state
    v_clamped = max(1e-6, min(1.0 - 1e-6, float(value)))
    max_logit = np.float32(np.log(v_clamped / (1.0 - v_clamped)))

    _update_param_with_optimizer(
        lambda name, p: np.minimum(p, max_logit),
        lambda k, v: np.zeros_like(v),
        params,
        optimizers,
        names=["opacities"],
    )
