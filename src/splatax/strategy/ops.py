# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Parameter/optimizer/state topology mutation ops matching gsplat.strategy.ops."""

from __future__ import annotations

import functools
from collections.abc import Callable, MutableMapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from ..utils import _unwrap_array as _unwrap, normalized_quat_to_rotmat

#: Default opacity threshold ``t`` of the gate ``sigmoid(-k * (opacity - t))`` that scales the
#: MCMC position noise of each Gaussian; ``MCMCStrategy.noise_opacity_t`` defaults to it.
DEFAULT_MCMC_OPACITY_T: float = 0.005
#: Default steepness ``k`` of the gate ``sigmoid(-k * (opacity - t))`` that scales the MCMC
#: position noise of each Gaussian; ``MCMCStrategy.noise_opacity_k`` defaults to it.
DEFAULT_MCMC_OPACITY_K: float = 100.0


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


def _np_compute_relocation(
    opacities: np.ndarray,
    scales: np.ndarray,
    ratios: np.ndarray,
    binoms: np.ndarray,
    min_opacity: float = 0.005,
) -> tuple[np.ndarray, np.ndarray]:
    """Host NumPy equivalent of ``splatax.relocation.compute_relocation`` (zero XLA compiles)."""
    orig_opa_shape = opacities.shape
    opa = np.asarray(opacities, dtype=np.float32).reshape(-1)
    scl = np.asarray(scales, dtype=np.float32)
    b = np.asarray(binoms, dtype=np.float32)
    n_max = int(b.shape[0])
    n_clamped = np.clip(np.asarray(ratios, dtype=np.int32).reshape(-1), 1, n_max)

    eps = float(np.finfo(np.float32).eps)
    new_opa = np.clip(
        1.0 - np.power(np.maximum(1.0 - opa, 1e-12), 1.0 / n_clamped.astype(np.float32)),
        min_opacity,
        1.0 - eps,
    ).astype(np.float32)

    # D(n, o_new) = sum_{k=0..n-1} (sum_{i=k..n-1} binoms[i, k]) * (-1)^k / sqrt(k+1) * o_new^(k+1)
    max_n = int(n_clamped.max()) if n_clamped.size > 0 else 0
    if max_n > 0:
        # Cumulative sum over i along axis 0 gives sum_{i=0..n-1} binoms[i, k] (since binoms[i<k, k]==0)
        cum_b = np.cumsum(b[:max_n, :max_n], axis=0, dtype=np.float64)
        denom = np.zeros(opa.shape[0], dtype=np.float64)
        o_f64 = new_opa.astype(np.float64)
        o_pow = o_f64.copy()
        n_idx = n_clamped - 1
        for k in range(max_n):
            sign = 1.0 if (k & 1) == 0 else -1.0
            coeff_k = cum_b[n_idx, k] * (sign / np.sqrt(float(k + 1)))
            denom += coeff_k * o_pow
            if k + 1 < max_n:
                o_pow *= o_f64
        denom_f32 = denom.astype(np.float32)
    else:
        denom_f32 = np.zeros(opa.shape[0], dtype=np.float32)

    coeff = opa / np.maximum(denom_f32, np.float32(1e-12))
    new_scales = scl * coeff[:, None]
    return new_opa.reshape(orig_opa_shape).astype(opacities.dtype), new_scales.astype(scales.dtype)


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


def duplicate(
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    state: MutableMapping[str, Any],
    mask: Array,
    scene: Any | None = None,
) -> None:
    """Duplicate Gaussians selected by boolean `mask`."""
    m_np = np.asarray(mask, dtype=np.bool_)
    expected_n = int(m_np.shape[0])
    sel_np = np.flatnonzero(m_np)
    n_sel = int(sel_np.shape[0])
    if n_sel == 0:
        return

    _update_param_with_optimizer(
        lambda name, p: _np_duplicate_arr(p, sel_np),
        lambda k, v: _np_append_zeros(v, n_sel),
        params,
        optimizers,
    )
    _update_state_tensors(state, lambda k, v: _np_duplicate_arr(v, sel_np), expected_n=expected_n)
    if scene is not None and hasattr(scene, "on_duplicate"):
        scene.on_duplicate(jnp.asarray(sel_np, dtype=jnp.int32))


def split(
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    state: MutableMapping[str, Any],
    mask: Array,
    revised_opacity: bool = False,
    scene: Any | None = None,
    *,
    key: Array | None = None,
) -> None:
    """Split Gaussians selected by boolean `mask` into 2 children each."""
    m_np = np.asarray(mask, dtype=np.bool_)
    sel_np = np.flatnonzero(m_np)
    n_sel = int(sel_np.shape[0])
    if n_sel == 0:
        return
    rest_np = np.flatnonzero(~m_np)
    nr = int(rest_np.shape[0])

    scales_sel = np.exp(np.asarray(_unwrap(params["scales"]))[sel_np].astype(np.float32))  # [M, 3]
    quats_sel = np.asarray(_unwrap(params["quats"]))[sel_np].astype(np.float32)
    rotmats = _np_quat_to_rotmat(quats_sel)  # [M, 3, 3]
    rng_key = _next_rng_key(state, key)
    rng = np.random.default_rng(_key_seed(rng_key))
    z = rng.standard_normal((2, n_sel, 3)).astype(np.float32)
    # samples[b, n, i] = sum_j rotmats[n, i, j] * (scales_sel[n, j] * z[b, n, j])
    samples = np.einsum("nij,bnj->bni", rotmats, scales_sel[None, :, :] * z, optimize=True)
    log_scales_child = np.log(scales_sel / np.float32(1.6)).astype(np.float32)

    def param_fn(name: str, p: np.ndarray) -> np.ndarray:
        if name == "means":
            out = np.empty((nr + 2 * n_sel, 3), dtype=p.dtype)
            out[:nr] = p[rest_np]
            base = p[sel_np]
            out[nr : nr + n_sel] = base + samples[0]
            out[nr + n_sel :] = base + samples[1]
            return out
        if name == "scales":
            out = np.empty((nr + 2 * n_sel, 3), dtype=p.dtype)
            out[:nr] = p[rest_np]
            out[nr : nr + n_sel] = log_scales_child
            out[nr + n_sel :] = log_scales_child
            return out
        if name == "opacities" and revised_opacity:
            alpha_sel = _np_sigmoid(p[sel_np])
            alpha_new = 1.0 - np.sqrt(np.maximum(1.0 - alpha_sel, np.float32(1e-7)))
            logit_new = _np_logit(alpha_new).astype(p.dtype)
            out = np.empty((nr + 2 * n_sel, *p.shape[1:]), dtype=p.dtype)
            out[:nr] = p[rest_np]
            out[nr : nr + n_sel] = logit_new
            out[nr + n_sel :] = logit_new
            return out
        return _np_split_arr(p, sel_np, rest_np)

    _update_param_with_optimizer(
        param_fn,
        lambda k, v: _np_split_zeros(v, rest_np, n_sel),
        params,
        optimizers,
    )
    _update_state_tensors(
        state,
        lambda k, v: _np_split_arr(v, sel_np, rest_np),
        expected_n=int(m_np.shape[0]),
    )
    if scene is not None and hasattr(scene, "on_split"):
        scene.on_split(jnp.asarray(sel_np, dtype=jnp.int32), jnp.asarray(rest_np, dtype=jnp.int32))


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


def refine_default_host_arrays(
    params_np: dict[str, np.ndarray],
    exp_avgs_np: dict[str, np.ndarray],
    exp_avg_sqs_np: dict[str, np.ndarray],
    state_np: dict[str, np.ndarray],
    *,
    scene_scale: float,
    step: int,
    should_refine: bool,
    should_reset: bool,
    grow_grad2d: float,
    grow_scale3d: float,
    grow_scale2d: float,
    prune_opa: float,
    prune_scale3d: float,
    prune_scale2d: float,
    refine_scale2d_stop_iter: int,
    reset_every: int,
    revised_opacity: bool,
    rng_seed: int = 0,
    rng_key: Array | None = None,
) -> tuple[
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    dict[str, np.ndarray],
    int,
    int,
    int,
    dict[str, Any],
]:
    """Single-pass host NumPy duplicate + split + prune + opacity reset (zero XLA compiles)."""
    p_cur = dict(params_np)
    m_cur = dict(exp_avgs_np)
    v_cur = dict(exp_avg_sqs_np)
    s_cur = dict(state_np)
    events: dict[str, Any] = {}
    n_dupli = 0
    n_split = 0
    n_prune = 0

    if should_refine:
        count = np.maximum(s_cur["count"], np.float32(1.0))
        grads = s_cur["grad2d"] / count
        is_grad_high = grads > grow_grad2d
        max_scale = _np_max_scale(p_cur["scales"])
        is_small = max_scale <= grow_scale3d * scene_scale
        is_dupli = is_grad_high & is_small
        dupli_sel = np.flatnonzero(is_dupli)
        n_dupli = int(dupli_sel.shape[0])

        is_split = is_grad_high & (~is_small)
        if step < refine_scale2d_stop_iter and "radii" in s_cur:
            is_split = is_split | (s_cur["radii"] > grow_scale2d)
        n_split = int(np.count_nonzero(is_split))

        # 1. Duplicate
        if n_dupli > 0:
            for k in list(p_cur.keys()):
                p_cur[k] = _np_duplicate_arr(p_cur[k], dupli_sel)
                if k in m_cur:
                    m_cur[k] = _np_append_zeros(m_cur[k], n_dupli)
                    v_cur[k] = _np_append_zeros(v_cur[k], n_dupli)
            for k in list(s_cur.keys()):
                s_cur[k] = _np_duplicate_arr(s_cur[k], dupli_sel)
            events["duplicate"] = dupli_sel

        # 2. Split
        if n_split > 0:
            if n_dupli > 0:
                is_split_full = np.concatenate(
                    [is_split, np.zeros((n_dupli,), dtype=np.bool_)], axis=0
                )
            else:
                is_split_full = is_split
            split_sel = np.flatnonzero(is_split_full)
            split_rest = np.flatnonzero(~is_split_full)
            nr = int(split_rest.shape[0])
            ns = int(split_sel.shape[0])

            scales_sel = np.exp(p_cur["scales"][split_sel].astype(np.float32))
            rotmats = _np_quat_to_rotmat(p_cur["quats"][split_sel])
            key_dev = jax.random.key(rng_seed) if rng_key is None else rng_key
            kb = np.asarray(_rng_key_to_u32x2_jit(key_dev), dtype=np.uint32)
            z0 = _split_noise_3(kb[0], kb[1], split_sel, np.zeros_like(split_sel), np)
            z1 = _split_noise_3(kb[0], kb[1], split_sel, np.ones_like(split_sel), np)
            z = np.stack([z0, z1], axis=0)
            samples = np.einsum("nij,bnj->bni", rotmats, scales_sel[None, :, :] * z, optimize=True)
            log_scales_child = np.log(scales_sel / np.float32(1.6)).astype(np.float32)

            for k in list(p_cur.keys()):
                p = p_cur[k]
                if k == "means":
                    out = np.empty((nr + 2 * ns, 3), dtype=p.dtype)
                    out[:nr] = p[split_rest]
                    base = p[split_sel]
                    out[nr : nr + ns] = base + samples[0]
                    out[nr + ns :] = base + samples[1]
                    p_cur[k] = out
                elif k == "scales":
                    out = np.empty((nr + 2 * ns, 3), dtype=p.dtype)
                    out[:nr] = p[split_rest]
                    out[nr : nr + ns] = log_scales_child
                    out[nr + ns :] = log_scales_child
                    p_cur[k] = out
                elif k == "opacities" and revised_opacity:
                    alpha_sel = _np_sigmoid(p[split_sel])
                    alpha_new = 1.0 - np.sqrt(np.maximum(1.0 - alpha_sel, np.float32(1e-7)))
                    logit_new = _np_logit(alpha_new).astype(p.dtype)
                    out = np.empty((nr + 2 * ns, *p.shape[1:]), dtype=p.dtype)
                    out[:nr] = p[split_rest]
                    out[nr : nr + ns] = logit_new
                    out[nr + ns :] = logit_new
                    p_cur[k] = out
                else:
                    p_cur[k] = _np_split_arr(p, split_sel, split_rest)
                if k in m_cur:
                    m_cur[k] = _np_split_zeros(m_cur[k], split_rest, ns)
                    v_cur[k] = _np_split_zeros(v_cur[k], split_rest, ns)
            for k in list(s_cur.keys()):
                s_cur[k] = _np_split_arr(s_cur[k], split_sel, split_rest)
            events["split"] = (split_sel, split_rest)

        # 3. Prune
        is_prune = _np_sigmoid(p_cur["opacities"].reshape(-1)) < prune_opa
        if step > reset_every:
            is_too_big = _np_max_scale(p_cur["scales"]) > prune_scale3d * scene_scale
            if step < refine_scale2d_stop_iter and "radii" in s_cur:
                is_too_big = is_too_big | (s_cur["radii"] > prune_scale2d)
            is_prune = is_prune | is_too_big
        n_prune = int(np.count_nonzero(is_prune))
        if n_prune > 0:
            keep = np.flatnonzero(~is_prune)
            for k in list(p_cur.keys()):
                p_cur[k] = p_cur[k][keep]
                if k in m_cur:
                    m_cur[k] = m_cur[k][keep]
                    v_cur[k] = v_cur[k][keep]
            for k in list(s_cur.keys()):
                s_cur[k] = s_cur[k][keep]
            events["remove"] = is_prune

        # Reset accumulated DefaultStrategy statistics
        n_after = int(p_cur["means"].shape[0])
        s_cur["grad2d"] = np.zeros((n_after,), dtype=np.float32)
        s_cur["count"] = np.zeros((n_after,), dtype=np.float32)
        if refine_scale2d_stop_iter > 0 and "radii" in s_cur:
            s_cur["radii"] = np.zeros((n_after,), dtype=np.float32)

    if should_reset:
        v_clamped = max(1e-6, min(1.0 - 1e-6, float(prune_opa * 2.0)))
        max_logit = np.float32(np.log(v_clamped / (1.0 - v_clamped)))
        p_cur["opacities"] = np.minimum(p_cur["opacities"], max_logit)
        if "opacities" in m_cur:
            m_cur["opacities"] = np.zeros_like(m_cur["opacities"])
            v_cur["opacities"] = np.zeros_like(v_cur["opacities"])

    return p_cur, m_cur, v_cur, s_cur, n_dupli, n_split, n_prune, events


# Per-row decisions of a DefaultStrategy refine: the bits of the code computed on device.
_REFINE_DUPLICATE = 1
_REFINE_SPLIT = 2
_REFINE_PRUNE = 4  # the row itself and its duplicate
_REFINE_PRUNE_CHILD = 8  # both children of a split row
# What the host draws for a refine has one row per refined Gaussian. It is padded to a power of
# two of at least this many rows before the upload, so that a layout is normally compiled once
# per pair of bucket capacities.
_PLAN_MIN_ROWS = 65536


def _pad_plan_rows(arr: np.ndarray, fill: float = 0) -> np.ndarray:
    """Pad a host array along its first axis to a power of two of at least ``_PLAN_MIN_ROWS``."""
    rows = max(_PLAN_MIN_ROWS, 1 << (arr.shape[0] - 1).bit_length())
    out = np.full((rows, *arr.shape[1:]), fill, dtype=arr.dtype)
    out[: arr.shape[0]] = arr
    return out


def _revised_split_opacity(opacities: Array) -> Array:
    """Opacity logit of the two children of a split row under ``revised_opacity``."""
    alpha = jax.nn.sigmoid(opacities)
    alpha_new = 1.0 - jnp.sqrt(jnp.maximum(1.0 - alpha, 1e-7))
    alpha_new = jnp.clip(alpha_new, 1e-6, 1.0 - 1e-6)
    return jnp.log(alpha_new / (1.0 - alpha_new))


@functools.partial(jax.jit, static_argnames=("revised_opacity",))
def _gpu_default_refine_code(
    scales: Array,
    opacities: Array,
    grad2d: Array,
    count: Array,
    radii: Array | None,
    n: Array,
    grow_grad2d: Array,
    grow_scale3d: Array,
    grow_scale2d: Array,
    prune_opa: Array,
    prune_scale3d: Array,
    prune_scale2d: Array,
    prune_too_big: Array,
    target_budget: Array | None = None,
    *,
    revised_opacity: bool,
) -> tuple[Array, Array]:
    """Decide a DefaultStrategy refine per bucket row and return ``(code, [n_dupli, n_split, n_prune])``.

    Rows from ``n`` on are inactive and come out as pruned. The 3D scale thresholds are already
    multiplied by the scene scale, and ``radii`` is ``None`` outside the screen-size window.
    """
    active = jnp.arange(scales.shape[0], dtype=jnp.int32) < n
    grad_avg = grad2d / jnp.maximum(count, 1.0)
    is_grad_high = grad_avg > grow_grad2d
    scale = jnp.exp(scales)
    max_scale = jnp.max(scale, axis=-1)
    is_small = max_scale <= grow_scale3d
    is_dupli = is_grad_high & is_small
    is_split = is_grad_high & ~is_small
    if radii is not None:
        is_split = is_split | (radii > grow_scale2d)

    def is_prune(opa: Array, max_scale: Array) -> Array:
        is_too_big = max_scale > prune_scale3d
        if radii is not None:
            is_too_big = is_too_big | (radii > prune_scale2d)
        return (jax.nn.sigmoid(opa) < prune_opa) | (prune_too_big & is_too_big)

    # A duplicate is pruned with its original, and the two children of a split row together.
    child_opa = _revised_split_opacity(opacities) if revised_opacity else opacities
    child_max_scale = jnp.max(jnp.exp(jnp.log(scale / 1.6)), axis=-1)
    act_dupli = active & is_dupli
    act_split = active & is_split
    prune_self = is_prune(opacities, max_scale)
    prune_child = is_prune(child_opa, child_max_scale)
    if target_budget is not None:
        cap_len = int(scales.shape[0])
        base_alive = jnp.sum(active & ~prune_self, dtype=jnp.int32)
        k_keep = jnp.clip(target_budget - base_alive, jnp.int32(0), jnp.int32(cap_len))
        surv_cand = (act_dupli & ~prune_self) | (act_split & ~prune_child)
        n_cand = jnp.sum(surv_cand, dtype=jnp.int32)
        scores = jnp.where(surv_cand, grad_avg, jnp.float32(-1.0))
        idx_cut = jnp.clip(jnp.int32(cap_len) - k_keep - jnp.int32(1), 0, max(cap_len - 1, 0))
        thr_k = jnp.sort(scores)[idx_cut]
        cutoff = jnp.where(
            k_keep <= 0,
            jnp.float32(jnp.inf),
            jnp.where(n_cand <= k_keep, jnp.float32(-1.0), thr_k),
        )
        keep_cand = scores > cutoff
        act_dupli = act_dupli & keep_cand
        act_split = act_split & keep_cand
    code = (
        act_dupli * _REFINE_DUPLICATE
        + act_split * _REFINE_SPLIT
        + (prune_self | ~active) * _REFINE_PRUNE
        + prune_child * _REFINE_PRUNE_CHILD
    )
    n_dupli = jnp.sum(act_dupli, dtype=jnp.int32)
    n_split = jnp.sum(act_split, dtype=jnp.int32)
    n_prune = (
        jnp.sum(prune_self & ~act_split & active, dtype=jnp.int32)
        + jnp.sum(prune_self & act_dupli, dtype=jnp.int32)
        + 2 * jnp.sum(act_split & prune_child, dtype=jnp.int32)
    )
    return code.astype(jnp.uint8), jnp.stack([n_dupli, n_split, n_prune])


def _default_refine_events_host(
    code: np.ndarray,
) -> tuple[dict[str, Any], int, int, int, np.ndarray]:
    """Scene events and counts of a DefaultStrategy refine from the codes of the active rows.

    The order is that of ``refine_default_host_arrays``: the rows that are not split, the
    duplicates, then the first and the second child of every split row; ``events["remove"]``
    is a mask over that order. Returns ``(events, n_dupli, n_split, n_prune, child_pruned)``.
    """
    dupli_sel = np.flatnonzero((code & _REFINE_DUPLICATE) != 0).astype(np.int32)
    split_sel = np.flatnonzero((code & _REFINE_SPLIT) != 0).astype(np.int32)
    child_pruned = (code[split_sel] & _REFINE_PRUNE_CHILD) != 0
    # The rows followed by their duplicates, as they stand when the split rows are taken out.
    is_prune = (code & _REFINE_PRUNE) != 0
    is_prune = np.concatenate([is_prune, is_prune[dupli_sel]])
    events: dict[str, Any] = {}
    if dupli_sel.size > 0:
        events["duplicate"] = dupli_sel
    if split_sel.size > 0:
        rest = np.delete(np.arange(is_prune.size, dtype=np.int32), split_sel)
        events["split"] = (split_sel, rest)
    remove = np.concatenate([np.delete(is_prune, split_sel), child_pruned, child_pruned])
    n_prune = int(np.count_nonzero(remove))
    if n_prune > 0:
        events["remove"] = remove
    return events, int(dupli_sel.size), int(split_sel.size), n_prune, child_pruned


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


@functools.partial(jax.jit, static_argnames=("next_cap", "revised_opacity"))
def _gpu_default_refine_layout(
    code: Array,
    means: Array,
    scales: Array,
    quats: Array,
    opacities: Array,
    rng_key: Array,
    max_logit: Array,
    *,
    next_cap: int,
    revised_opacity: bool,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Lay a DefaultStrategy refine out in a bucket of ``next_cap`` rows with fused counter noise."""
    cap = code.shape[0]
    is_split = (code & _REFINE_SPLIT) != 0
    keep = (code & _REFINE_PRUNE) == 0
    keep_child = is_split & ((code & _REFINE_PRUNE_CHILD) == 0)
    is_kept = jnp.concatenate(
        [keep & ~is_split, keep & ((code & _REFINE_DUPLICATE) != 0), keep_child, keep_child]
    )
    slot_of = jnp.cumsum(is_kept, dtype=jnp.int32) - 1
    # Number of slots filled after each of the four groups.
    ends = slot_of[cap - 1 :: cap] + 1
    src_idx = jnp.zeros((next_cap,), dtype=jnp.int32)
    src_idx = src_idx.at[jnp.where(is_kept, slot_of, next_cap)].set(
        jnp.tile(jnp.arange(cap, dtype=jnp.int32), 4), mode="drop"
    )
    slot = jnp.arange(next_cap, dtype=jnp.int32)
    valid = slot < ends[3]
    is_child = valid & (slot >= ends[1])

    mean, log_scale, opa = means[src_idx], scales[src_idx], opacities[src_idx]
    # Zero-alloc counter-based noise fused elementwise; matches refine_default_host_arrays bit-for-bit.
    kb = jax.random.bits(rng_key, (2,), dtype=jnp.uint32)
    child_id = (slot >= ends[2]).astype(jnp.uint32)
    noise = _split_noise_3(kb[0], kb[1], src_idx, child_id, jnp)
    scale = jnp.exp(log_scale)
    offset = _quat_rotate_vec(quats[src_idx], scale * noise)
    if revised_opacity:
        opa = jnp.where(is_child, _revised_split_opacity(opa), opa)
    log_1_6 = jnp.asarray(np.log(1.6), dtype=log_scale.dtype)
    # Inactive rows get the pad values of `_gpu_gather_bucket_param`.
    return (
        jnp.where(valid[:, None], jnp.where(is_child[:, None], mean + offset, mean), 1e12),
        jnp.where(
            valid[:, None], jnp.where(is_child[:, None], log_scale - log_1_6, log_scale), -10.0
        ),
        jnp.where(valid, jnp.minimum(opa, max_logit), -100.0),
        src_idx,
        valid,
        slot < ends[0],
    )


def plan_default_refine_device(
    means: Array,
    scales: Array,
    quats: Array,
    opacities: Array,
    grad2d: Array,
    count: Array,
    radii: Array | None,
    n: int,
    capacity: Callable[[int], int],
    *,
    scene_scale: float,
    step: int,
    should_reset: bool,
    grow_grad2d: float,
    grow_scale3d: float,
    grow_scale2d: float,
    prune_opa: float,
    prune_scale3d: float,
    prune_scale2d: float,
    refine_scale2d_stop_iter: int,
    reset_every: int,
    revised_opacity: bool,
    target_budget: int | None = None,
    rng_seed: int = 0,
    need_events: bool = True,
    rng_key: Array | None = None,
) -> tuple[
    Array,
    Array,
    Array,
    Array | None,
    Array | None,
    Array | None,
    int,
    int,
    int,
    int,
    dict[str, Any],
]:
    """Refine a capacity bucket on device as ``refine_default_host_arrays`` refines host arrays.

    Split noise is generated on device with zero extra global buffer (matching
    ``refine_default_host_arrays`` across any bucket capacity). When ``need_events=False``, avoids
    transferring the per-Gaussian ``code`` array to host, skips host ``events`` construction, and
    short-circuits idle refines (returning ``src_idx=None``).
    """
    use_radii = radii is not None and step < refine_scale2d_stop_iter
    code, counts_dev = _gpu_default_refine_code(
        scales,
        opacities,
        grad2d,
        count,
        radii if use_radii else None,
        n,
        grow_grad2d,
        grow_scale3d * scene_scale,
        grow_scale2d,
        prune_opa,
        prune_scale3d * scene_scale,
        prune_scale2d,
        step > reset_every,
        jnp.asarray(target_budget, dtype=jnp.int32) if target_budget is not None else None,
        revised_opacity=revised_opacity,
    )
    cap = int(means.shape[0])
    max_logit = np.inf
    if should_reset:
        v_clamped = max(1e-6, min(1.0 - 1e-6, float(prune_opa * 2.0)))
        max_logit = float(np.log(v_clamped / (1.0 - v_clamped)))

    key_dev = jax.random.key(rng_seed) if rng_key is None else rng_key

    if not need_events:
        counts_np = np.asarray(counts_dev)
        n_dupli, n_split, n_prune = int(counts_np[0]), int(counts_np[1]), int(counts_np[2])
        n_new = n + n_dupli + n_split - n_prune
        next_cap = capacity(n_new)
        if (
            n_dupli == 0
            and n_split == 0
            and n_prune == 0
            and (not should_reset)
            and next_cap == cap
        ):
            return means, scales, opacities, None, None, None, n_new, 0, 0, 0, {}
        new_means, new_scales, new_opas, src_idx, valid, keep_mom = _gpu_default_refine_layout(
            code,
            means,
            scales,
            quats,
            opacities,
            key_dev,
            max_logit,
            next_cap=next_cap,
            revised_opacity=revised_opacity,
        )
        return (
            new_means,
            new_scales,
            new_opas,
            src_idx,
            valid,
            keep_mom,
            n_new,
            n_dupli,
            n_split,
            n_prune,
            {},
        )

    events, n_dupli, n_split, n_prune, _ = _default_refine_events_host(np.asarray(code)[:n])
    n_new = n + n_dupli + n_split - n_prune

    new_means, new_scales, new_opas, src_idx, valid, keep_mom = _gpu_default_refine_layout(
        code,
        means,
        scales,
        quats,
        opacities,
        key_dev,
        max_logit,
        next_cap=capacity(n_new),
        revised_opacity=revised_opacity,
    )
    return (
        new_means,
        new_scales,
        new_opas,
        src_idx,
        valid,
        keep_mom,
        n_new,
        n_dupli,
        n_split,
        n_prune,
        events,
    )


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


@functools.partial(jax.jit, static_argnames=("next_cap",))
def _gpu_mcmc_refine_layout(
    scales: Array,
    opacities: Array,
    reloc_idx: Array,
    reloc_val: Array,
    add_idx: Array,
    add_val: Array,
    n: Array,
    n_add: Array,
    *,
    next_cap: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Relocate and add Gaussians in a bucket and lay the result out in ``next_cap`` rows.

    A row of ``reloc_idx`` is a dead row and the row sampled for it, and ``add_idx`` holds the
    row sampled for every new Gaussian; both are padded with an out-of-range row. ``reloc_val``
    and ``add_val`` give the new opacity logit and the scale factor of the sampled row. The
    first ``n`` rows keep their place and the ``n_add`` new Gaussians follow. Returns ``(scales,
    opacities, src_idx_param, src_idx_mom, valid, keep_mom)``.
    """
    cap = scales.shape[0]

    def rescaled(log_scales: Array, rows: Array, factor: Array) -> Array:
        scale = jnp.exp(log_scales.at[rows].get(mode="clip")) * factor[:, None]
        return jnp.log(jnp.maximum(scale, 1e-8))

    # A dead row becomes a copy of the row sampled for it, once that row has its new opacity
    # and scale. A row that is sampled several times is given the same values each time.
    dead, sampled = reloc_idx[:, 0], reloc_idx[:, 1]
    log_scale = rescaled(scales, sampled, reloc_val[:, 1])
    scales = scales.at[sampled].set(log_scale, mode="drop").at[dead].set(log_scale, mode="drop")
    opa = reloc_val[:, 0]
    opacities = opacities.at[sampled].set(opa, mode="drop").at[dead].set(opa, mode="drop")
    src_idx = jnp.arange(cap, dtype=jnp.int32).at[dead].set(sampled, mode="drop")
    keep_mom = jnp.ones((cap,), dtype=jnp.bool_).at[sampled].set(False, mode="drop")

    # A new Gaussian is a copy of the row sampled for it, likewise.
    scales = scales.at[add_idx].set(rescaled(scales, add_idx, add_val[:, 1]), mode="drop")
    opacities = opacities.at[add_idx].set(add_val[:, 0], mode="drop")

    slot = jnp.arange(next_cap, dtype=jnp.int32)
    valid = slot < n + n_add
    row = add_idx[jnp.clip(slot - n, 0, add_idx.shape[0] - 1)]
    row = jnp.minimum(jnp.where(slot < n, slot, row), cap - 1)
    # Inactive rows get the pad values of `_gpu_gather_bucket_param`.
    return (
        jnp.where(valid[:, None], scales[row], -10.0),
        jnp.where(valid, opacities[row], -100.0),
        src_idx[row],
        jnp.minimum(slot, cap - 1),
        valid,
        keep_mom[row] & (slot < n),
    )


def plan_mcmc_refine_device(
    scales: Array,
    opacities: Array,
    binoms_np: np.ndarray,
    n: int,
    capacity: Callable[[int], int],
    *,
    cap_max: int,
    min_opacity: float,
    state: MutableMapping[str, Any],
) -> tuple[Array, Array, Array, Array, Array, Array, int, int, int, dict[str, Any]]:
    """Refine a capacity bucket on device as ``relocate`` + ``sample_add`` refine a scene.

    Takes the bucket's scales and opacities, of which ``n`` rows are active, and returns
    ``(new_scales, new_opacities, src_idx_param, src_idx_mom, valid, keep_mom, n_new, n_reloc,
    n_add, events)`` for a bucket of ``capacity(n_new)`` rows. The other tensors follow with
    ``_gpu_gather_bucket_param`` and ``_gpu_gather_bucket_moment``.

    The host reads back the opacities and samples from them as ``relocate`` and ``sample_add``
    do, RNG consumption included: the same Gaussians are picked and the opacities are the
    host's. The scales are rescaled on device and are the host's up to float32 rounding.
    """
    opas = np.asarray(opacities)[:n].copy()
    events: dict[str, Any] = {}

    def relocation(act: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """New opacity logit and scale factor of every sampled row."""
        ratios = np.bincount(rows, minlength=n)[rows] + 1
        new_opa, factor = _np_compute_relocation(
            act[rows],
            np.ones((rows.size, 1), dtype=np.float32),
            ratios,
            binoms_np,
            min_opacity=min_opacity,
        )
        return np.stack([_np_logit(new_opa), factor[:, 0]], axis=1)

    # 1. Relocate dead Gaussians (uses the same 2-level device sampler as plan_mcmc_refine_gpu)
    act = _np_sigmoid(opas)
    is_dead = act <= min_opacity
    dead = np.flatnonzero(is_dead).astype(np.int32)
    alive_count = int(n - dead.size)
    n_reloc = 0
    reloc_idx = np.zeros((0, 2), dtype=np.int32)
    reloc_val = np.zeros((0, 2), dtype=np.float32)
    if dead.size > 0 and alive_count > 0:
        n_reloc = int(dead.size)
        rng_key = _next_rng_key(state)
        weights_alive = np.where(is_dead, np.float32(0.0), act)
        sampled = _multinomial_sample_2level_host(weights_alive, n_reloc, key=rng_key)
        reloc_idx = np.stack([dead, sampled], axis=1)
        reloc_val = relocation(act, sampled)
        opas[sampled] = reloc_val[:, 0]
        opas[dead] = reloc_val[:, 0]
        events["relocate"] = (dead, sampled)

    # 2. Sample-add new Gaussians up to cap_max
    n_add = max(0, min(int(cap_max), int(1.05 * n)) - n)
    add_idx = np.zeros((0,), dtype=np.int32)
    add_val = np.zeros((0, 2), dtype=np.float32)
    if n_add > 0:
        act = _np_sigmoid(opas)
        rng_key = _next_rng_key(state)
        add_idx = _multinomial_sample_2level_host(act, n_add, key=rng_key)
        add_val = relocation(act, add_idx)
        events["sample_add"] = add_idx

    cap = int(scales.shape[0])
    new_scales, new_opas, src_idx_param, src_idx_mom, valid, keep_mom = _gpu_mcmc_refine_layout(
        scales,
        opacities,
        _put_like(_pad_plan_rows(reloc_idx, cap), scales),
        _put_like(_pad_plan_rows(reloc_val), scales),
        _put_like(_pad_plan_rows(add_idx, cap), scales),
        _put_like(_pad_plan_rows(add_val), scales),
        n,
        n_add,
        next_cap=capacity(n + n_add),
    )
    return (
        new_scales,
        new_opas,
        src_idx_param,
        src_idx_mom,
        valid,
        keep_mom,
        n + n_add,
        n_reloc,
        n_add,
        events,
    )


_MCMC_SAMPLE_BLOCK = 1024
_MCMC_MIN_K = 65536


def _pad_mcmc_k(n_items: int) -> int:
    if n_items <= 0:
        return 0
    return max(_MCMC_MIN_K, 1 << (n_items - 1).bit_length())


def _gpu_multinomial_sample_2level(
    weights: Array, k_samples: int, rng_key: Array, n_active: Array
) -> Array:
    """Exact 2-level hierarchical float32 multinomial sampler (full 24-bit precision at 3M+)."""
    cap = weights.shape[0]
    n_blocks = (cap + _MCMC_SAMPLE_BLOCK - 1) // _MCMC_SAMPLE_BLOCK
    pad = n_blocks * _MCMC_SAMPLE_BLOCK - cap
    w_pad = jnp.pad(weights, (0, pad)) if pad > 0 else weights
    w_2d = w_pad.reshape((n_blocks, _MCMC_SAMPLE_BLOCK))
    in_cdf = jnp.cumsum(w_2d, axis=1)
    blk_sums = in_cdf[:, -1]
    blk_cdf = jnp.cumsum(blk_sums)
    total = blk_cdf[-1]

    k1, k2 = jax.random.split(rng_key)
    u1 = jax.random.uniform(k1, (k_samples,), dtype=jnp.float32)
    u2 = jax.random.uniform(k2, (k_samples,), dtype=jnp.float32)
    t1 = jnp.minimum(u1 * total, jnp.nextafter(total, jnp.float32(0.0)))
    b = jnp.clip(jnp.searchsorted(blk_cdf, t1, side="right"), 0, n_blocks - 1)
    b_sum = blk_sums[b]
    t2 = jnp.minimum(u2 * b_sum, jnp.nextafter(b_sum, jnp.float32(0.0)))

    def _search_in_block(bi, t):
        return jnp.searchsorted(in_cdf[bi], t, side="right")

    off = jax.vmap(_search_in_block)(b, t2)
    idx = jnp.clip(b * _MCMC_SAMPLE_BLOCK + off, 0, cap - 1).astype(jnp.int32)
    uni = jax.random.randint(k1, (k_samples,), 0, jnp.maximum(n_active, 1), dtype=jnp.int32)
    return jnp.where(total > 0.0, idx, uni)


@functools.partial(jax.jit, static_argnames=("k_samples",))
def _gpu_multinomial_sample_2level_jit(
    weights: Array, rng_key: Array, n_active: Array, *, k_samples: int
) -> Array:
    return _gpu_multinomial_sample_2level(weights, k_samples, rng_key, n_active)


def _multinomial_sample_2level_host(
    weights_np: np.ndarray, n_items: int, *, key: Array
) -> np.ndarray:
    """Power-of-2 padded GPU 2-level multinomial sampler matching ``_gpu_mcmc_plan_*`` bit-for-bit."""
    if n_items <= 0:
        return np.zeros((0,), dtype=np.int32)
    w = np.asarray(weights_np, dtype=np.float32).reshape(-1)
    n_active = int(w.shape[0])
    cap_pad = max(_MCMC_SAMPLE_BLOCK, 1 << (max(n_active, 1) - 1).bit_length())
    w_pad = np.zeros((cap_pad,), dtype=np.float32)
    w_pad[:n_active] = w
    k_pad = _pad_mcmc_k(n_items)
    idx = _gpu_multinomial_sample_2level_jit(
        jnp.asarray(w_pad), key, jnp.int32(n_active), k_samples=k_pad
    )
    return np.asarray(idx)[:n_items].astype(np.int32, copy=False)


def _gpu_relocation_params(
    act_sampled: Array, ratios: Array, cum_binoms: Array, min_opacity: float | Array
) -> tuple[Array, Array]:
    """O(n) GPU relocation returning ``(new_opa_logit, scale_factor)`` for sampled Gaussians."""
    n_max = int(cum_binoms.shape[0])
    n_clamped = jnp.clip(ratios, 1, n_max)
    eps = float(np.finfo(np.float32).eps)
    new_opa = jnp.clip(
        1.0
        - jnp.power(
            jnp.maximum(1.0 - act_sampled, jnp.float32(1e-12)),
            1.0 / n_clamped.astype(jnp.float32),
        ),
        jnp.asarray(min_opacity, dtype=jnp.float32),
        jnp.float32(1.0 - eps),
    )

    def _one_denom(n_val, o_val):
        n_idx = n_val - 1

        def body(k, carry):
            acc, o_pow = carry
            sign = jnp.where((k & 1) == 0, jnp.float32(1.0), jnp.float32(-1.0))
            term = (
                cum_binoms[n_idx, k] * (sign * jax.lax.rsqrt((k + 1).astype(jnp.float32))) * o_pow
            )
            return acc + term, o_pow * o_val

        denom, _ = jax.lax.fori_loop(0, n_val, body, (jnp.float32(0.0), o_val))
        return denom

    denom = jax.vmap(_one_denom)(n_clamped, new_opa)
    scale_factor = act_sampled / jnp.maximum(denom, jnp.float32(1e-12))
    opa_c = jnp.clip(new_opa, jnp.float32(1e-6), jnp.float32(1.0 - 1e-6))
    new_opa_logit = jnp.log(opa_c / (1.0 - opa_c))
    return new_opa_logit, scale_factor


@jax.jit
def _gpu_mcmc_dead_counts(opacities: Array, n: Array, min_opacity: Array) -> Array:
    """Return ``[n_dead, n_alive]`` on device (8B D2H)."""
    active = jnp.arange(opacities.shape[0], dtype=jnp.int32) < n
    is_dead = active & (jax.nn.sigmoid(opacities) <= min_opacity)
    n_dead = jnp.sum(is_dead, dtype=jnp.int32)
    return jnp.stack([n_dead, n - n_dead])


@functools.partial(jax.jit, static_argnames=("k_reloc",), donate_argnums=(0, 1))
def _gpu_mcmc_reloc_inplace(
    scales: Array,
    opacities: Array,
    cum_binoms: Array,
    n: Array,
    min_opacity: Array,
    reloc_rng_key: Array,
    *,
    k_reloc: int,
) -> tuple[Array, Array, Array, Array]:
    """On-device MCMC dead-Gaussian relocation updating ``scales`` and ``opacities`` in place."""
    cap = scales.shape[0]
    active = jnp.arange(cap, dtype=jnp.int32) < n
    act = jax.nn.sigmoid(opacities)
    is_dead = active & (act <= min_opacity)
    pos = jnp.cumsum(is_dead, dtype=jnp.int32) - 1
    dead_idx = (
        jnp.full((k_reloc,), cap, dtype=jnp.int32)
        .at[jnp.where(is_dead, pos, k_reloc)]
        .set(jnp.arange(cap, dtype=jnp.int32), mode="drop")
    )
    valid_d = dead_idx < cap
    sampled_raw = _gpu_multinomial_sample_2level(
        jnp.where(active & ~is_dead, act, jnp.float32(0.0)), k_reloc, reloc_rng_key, n
    )
    sampled_idx = jnp.where(valid_d, sampled_raw, cap)
    counts = jnp.zeros((cap,), dtype=jnp.int32).at[sampled_idx].add(1, mode="drop")
    ratios = counts.at[sampled_idx].get(mode="clip") + 1
    new_opa_logit, factor = _gpu_relocation_params(
        act.at[sampled_idx].get(mode="clip"), ratios, cum_binoms, min_opacity
    )
    new_log_s = jnp.log(
        jnp.maximum(jnp.exp(scales.at[sampled_idx].get(mode="clip")) * factor[:, None], 1e-8)
    )
    scales = (
        scales.at[sampled_idx].set(new_log_s, mode="drop").at[dead_idx].set(new_log_s, mode="drop")
    )
    opacities = (
        opacities.at[sampled_idx]
        .set(new_opa_logit, mode="drop")
        .at[dead_idx]
        .set(new_opa_logit, mode="drop")
    )
    return scales, opacities, dead_idx, sampled_idx


@functools.partial(jax.jit, static_argnames=("k_add",), donate_argnums=(0, 1))
def _gpu_mcmc_add_inplace(
    scales: Array,
    opacities: Array,
    cum_binoms: Array,
    n: Array,
    n_add: Array,
    min_opacity: Array,
    add_rng_key: Array,
    *,
    k_add: int,
) -> tuple[Array, Array, Array, Array]:
    """On-device MCMC growth updating ``scales`` and ``opacities`` in place within the bucket."""
    cap = scales.shape[0]
    active = jnp.arange(cap, dtype=jnp.int32) < n
    act2 = jax.nn.sigmoid(opacities)
    add_valid = jnp.arange(k_add, dtype=jnp.int32) < n_add
    add_raw = _gpu_multinomial_sample_2level(
        jnp.where(active, act2, jnp.float32(0.0)), k_add, add_rng_key, n
    )
    add_src_idx = jnp.where(add_valid, add_raw, cap)
    add_dst_idx = jnp.where(add_valid, n + jnp.arange(k_add, dtype=jnp.int32), cap)
    counts2 = jnp.zeros((cap,), dtype=jnp.int32).at[add_src_idx].add(1, mode="drop")
    ratios2 = counts2.at[add_src_idx].get(mode="clip") + 1
    new_opa_logit2, factor2 = _gpu_relocation_params(
        act2.at[add_src_idx].get(mode="clip"), ratios2, cum_binoms, min_opacity
    )
    new_log_s2 = jnp.log(
        jnp.maximum(jnp.exp(scales.at[add_src_idx].get(mode="clip")) * factor2[:, None], 1e-8)
    )
    scales = (
        scales.at[add_src_idx]
        .set(new_log_s2, mode="drop")
        .at[add_dst_idx]
        .set(new_log_s2, mode="drop")
    )
    opacities = (
        opacities.at[add_src_idx]
        .set(new_opa_logit2, mode="drop")
        .at[add_dst_idx]
        .set(new_opa_logit2, mode="drop")
    )
    return scales, opacities, add_dst_idx, add_src_idx


@functools.partial(jax.jit, donate_argnums=(0,))
def _gpu_scatter_copy_inplace(arr: Array, dst_idx: Array, src_idx: Array) -> Array:
    """In-place sparse row copy ``arr[dst_idx] = arr[src_idx]`` (out-of-bounds dropped)."""
    return arr.at[dst_idx].set(arr.at[src_idx].get(mode="clip"), mode="drop")


@functools.partial(jax.jit, donate_argnums=(0,))
def _gpu_scatter_zero_inplace(arr: Array, dst_idx: Array) -> Array:
    """In-place sparse row zeroing ``arr[dst_idx] = 0`` (out-of-bounds dropped)."""
    return arr.at[dst_idx].set(jnp.zeros((), dtype=arr.dtype), mode="drop")


def _gpu_mcmc_inplace_param(
    arr: Array,
    dead_idx: Array | None,
    sampled_idx: Array | None,
    add_dst_idx: Array | None,
    add_src_idx: Array | None,
) -> Array:
    """In-place sparse scatter for MCMC relocate + sample_add when ``cap == next_cap``."""
    if dead_idx is not None and sampled_idx is not None:
        arr = _gpu_scatter_copy_inplace(arr, dead_idx, sampled_idx)
    if add_dst_idx is not None and add_src_idx is not None:
        arr = _gpu_scatter_copy_inplace(arr, add_dst_idx, add_src_idx)
    return arr


def _gpu_mcmc_inplace_moment(
    arr: Array,
    sampled_idx: Array | None,
    add_dst_idx: Array | None,
) -> Array:
    """In-place sparse zeroing of Adam moments for MCMC relocate + sample_add."""
    if arr.size == 0:
        return arr
    if sampled_idx is not None:
        arr = _gpu_scatter_zero_inplace(arr, sampled_idx)
    if add_dst_idx is not None:
        arr = _gpu_scatter_zero_inplace(arr, add_dst_idx)
    return arr


@functools.partial(jax.jit, static_argnames=("k_reloc", "k_add", "next_cap"))
def _gpu_mcmc_plan_grow(
    scales: Array,
    opacities: Array,
    cum_binoms: Array,
    n: Array,
    n_add: Array,
    min_opacity: Array,
    reloc_rng_key: Array,
    add_rng_key: Array,
    *,
    k_reloc: int,
    k_add: int,
    next_cap: int,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """100% on-device MCMC relocate + sample_add when growing to ``next_cap != cap``."""
    cap = scales.shape[0]
    active = jnp.arange(cap, dtype=jnp.int32) < n

    src_idx = jnp.arange(cap, dtype=jnp.int32)
    keep_mom = jnp.ones((cap,), dtype=jnp.bool_)

    if k_reloc > 0:
        act = jax.nn.sigmoid(opacities)
        is_dead = active & (act <= min_opacity)
        pos = jnp.cumsum(is_dead, dtype=jnp.int32) - 1
        dead_idx = (
            jnp.full((k_reloc,), cap, dtype=jnp.int32)
            .at[jnp.where(is_dead, pos, k_reloc)]
            .set(jnp.arange(cap, dtype=jnp.int32), mode="drop")
        )
        valid_d = dead_idx < cap
        sampled_raw = _gpu_multinomial_sample_2level(
            jnp.where(active & ~is_dead, act, jnp.float32(0.0)), k_reloc, reloc_rng_key, n
        )
        sampled_idx = jnp.where(valid_d, sampled_raw, cap)
        counts = jnp.zeros((cap,), dtype=jnp.int32).at[sampled_idx].add(1, mode="drop")
        ratios = counts.at[sampled_idx].get(mode="clip") + 1
        new_opa_logit, factor = _gpu_relocation_params(
            act.at[sampled_idx].get(mode="clip"), ratios, cum_binoms, min_opacity
        )
        new_log_s = jnp.log(
            jnp.maximum(jnp.exp(scales.at[sampled_idx].get(mode="clip")) * factor[:, None], 1e-8)
        )
        scales = (
            scales.at[sampled_idx]
            .set(new_log_s, mode="drop")
            .at[dead_idx]
            .set(new_log_s, mode="drop")
        )
        opacities = (
            opacities.at[sampled_idx]
            .set(new_opa_logit, mode="drop")
            .at[dead_idx]
            .set(new_opa_logit, mode="drop")
        )
        src_idx = src_idx.at[dead_idx].set(sampled_idx, mode="drop")
        keep_mom = keep_mom.at[sampled_idx].set(False, mode="drop")

    if k_add > 0:
        act2 = jax.nn.sigmoid(opacities)
        add_valid = jnp.arange(k_add, dtype=jnp.int32) < n_add
        add_raw = _gpu_multinomial_sample_2level(
            jnp.where(active, act2, jnp.float32(0.0)), k_add, add_rng_key, n
        )
        add_src_idx = jnp.where(add_valid, add_raw, cap)
        counts2 = jnp.zeros((cap,), dtype=jnp.int32).at[add_src_idx].add(1, mode="drop")
        ratios2 = counts2.at[add_src_idx].get(mode="clip") + 1
        new_opa_logit2, factor2 = _gpu_relocation_params(
            act2.at[add_src_idx].get(mode="clip"), ratios2, cum_binoms, min_opacity
        )
        new_log_s2 = jnp.log(
            jnp.maximum(jnp.exp(scales.at[add_src_idx].get(mode="clip")) * factor2[:, None], 1e-8)
        )
        scales = scales.at[add_src_idx].set(new_log_s2, mode="drop")
        opacities = opacities.at[add_src_idx].set(new_opa_logit2, mode="drop")
    else:
        add_src_idx = jnp.array([cap], dtype=jnp.int32)

    slot = jnp.arange(next_cap, dtype=jnp.int32)
    valid = slot < n + n_add
    row = add_src_idx[jnp.clip(slot - n, 0, add_src_idx.shape[0] - 1)]
    row = jnp.minimum(jnp.where(slot < n, slot, row), cap - 1)
    return (
        jnp.where(valid[:, None], scales[row], -10.0),
        jnp.where(valid, opacities[row], -100.0),
        src_idx[row],
        jnp.minimum(slot, cap - 1),
        valid,
        keep_mom[row] & (slot < n),
    )


def plan_mcmc_refine_gpu(
    scales: Array,
    opacities: Array,
    cum_binoms: Array,
    n: int,
    capacity: Callable[[int], int],
    *,
    cap_max: int,
    min_opacity: float,
    state: MutableMapping[str, Any],
) -> tuple[str, tuple[Any, ...], int, int, int]:
    """100% on-device MCMC refine for scenes without host topology hooks.

    Returns ``(mode, arrays, n_new, n_reloc, n_add)`` where ``mode`` is one of:
    - ``"idle"``: ``arrays = (scales, opacities)`` (no changes needed)
    - ``"inplace"``: ``arrays = (scales, opacities, dead_idx, sampled_idx, add_dst_idx, add_src_idx)``
      when ``next_cap == cap`` (remaining params/moments update in place via donated sparse scatter;
      inactive index pairs are ``None`` so zero-work scatters are skipped and shapes never cross-multiply)
    - ``"grow"``: ``arrays = (scales, opacities, src_idx_p, src_idx_m, valid, keep_mom)``
      when ``next_cap != cap``
    """
    cap = int(scales.shape[0])
    counts_np = np.asarray(_gpu_mcmc_dead_counts(opacities, n, min_opacity))
    n_dead, n_alive = int(counts_np[0]), int(counts_np[1])
    n_reloc = n_dead if (n_dead > 0 and n_alive > 0) else 0
    n_add = max(0, min(int(cap_max), int(1.05 * n)) - n)
    n_new = n + n_add
    next_cap = capacity(n_new)

    if n_reloc == 0 and n_add == 0 and next_cap == cap:
        return "idle", (scales, opacities), n_new, 0, 0

    k_reloc = _pad_mcmc_k(n_reloc)
    k_add = _pad_mcmc_k(n_add)
    if next_cap == cap:
        dead_idx: Array | None = None
        sampled_idx: Array | None = None
        add_dst_idx: Array | None = None
        add_src_idx: Array | None = None
        if n_reloc > 0:
            reloc_rng_key = _next_rng_key(state)
            scales, opacities, dead_idx, sampled_idx = _gpu_mcmc_reloc_inplace(
                scales, opacities, cum_binoms, n, min_opacity, reloc_rng_key, k_reloc=k_reloc
            )
        if n_add > 0:
            add_rng_key = _next_rng_key(state)
            scales, opacities, add_dst_idx, add_src_idx = _gpu_mcmc_add_inplace(
                scales, opacities, cum_binoms, n, n_add, min_opacity, add_rng_key, k_add=k_add
            )
        return (
            "inplace",
            (scales, opacities, dead_idx, sampled_idx, add_dst_idx, add_src_idx),
            n_new,
            n_reloc,
            n_add,
        )

    dummy_key = jax.random.key(0)
    reloc_rng_key = _next_rng_key(state) if n_reloc > 0 else dummy_key
    add_rng_key = _next_rng_key(state) if n_add > 0 else dummy_key
    arrs = _gpu_mcmc_plan_grow(
        scales,
        opacities,
        cum_binoms,
        n,
        n_add,
        min_opacity,
        reloc_rng_key,
        add_rng_key,
        k_reloc=k_reloc,
        k_add=k_add,
        next_cap=next_cap,
    )
    return "grow", arrs, n_new, n_reloc, n_add


@functools.partial(jax.jit, static_argnames=("t", "k"))
def _inject_noise_means_bucket_jit(
    means: Array,
    log_scales: Array,
    quats: Array,
    opacities_logit: Array,
    rng_key: Array,
    noise_scale: Array,
    n_active: Array,
    *,
    t: float = DEFAULT_MCMC_OPACITY_T,
    k: float = DEFAULT_MCMC_OPACITY_K,
) -> Array:
    """Apply MCMC SGLD noise on a bucketed means tensor while keeping padded tail untouched."""
    active_mask = jnp.arange(means.shape[0], dtype=jnp.int32) < n_active
    return _inject_noise_means(
        means,
        log_scales,
        quats,
        opacities_logit,
        rng_key,
        noise_scale,
        t=t,
        k=k,
        active_mask=active_mask,
    )


def relocate(
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    state: MutableMapping[str, Any],
    mask: Array,
    binoms: Array,
    min_opacity: float = 0.005,
    scene: Any | None = None,
    *,
    key: Array | None = None,
) -> None:
    """MCMC relocation: replace dead Gaussians by splitting opacity-weighted live ones."""
    m_np = np.asarray(mask, dtype=np.bool_)
    dead_np = np.flatnonzero(m_np)
    alive_np = np.flatnonzero(~m_np)
    n_dead = int(dead_np.shape[0])
    if n_dead == 0 or int(alive_np.shape[0]) == 0:
        return

    opacities_np = _np_sigmoid(np.asarray(_unwrap(params["opacities"])))
    scales_np = np.exp(np.asarray(_unwrap(params["scales"])).astype(np.float32))
    rng_key = _next_rng_key(state, key)
    weights_alive = np.where(m_np, np.float32(0.0), opacities_np.reshape(-1))
    sampled_np = _multinomial_sample_2level_host(weights_alive, n_dead, key=rng_key)
    n_total = int(opacities_np.shape[0])
    counts = np.bincount(sampled_np, minlength=n_total)
    ratios = counts[sampled_np] + 1

    new_opa, new_scales = _np_compute_relocation(
        opacities_np[sampled_np],
        scales_np[sampled_np],
        ratios,
        np.asarray(binoms),
        min_opacity=min_opacity,
    )
    new_opa_logit = _np_logit(new_opa)
    new_log_scales = np.log(np.maximum(new_scales, np.float32(1e-8))).astype(np.float32)

    def param_fn(name: str, p: np.ndarray) -> np.ndarray:
        out = p.copy()
        if name == "opacities":
            out[sampled_np] = new_opa_logit.astype(p.dtype)
        elif name == "scales":
            out[sampled_np] = new_log_scales.astype(p.dtype)
        out[dead_np] = out[sampled_np]
        return out

    def opt_fn(k: str, v: np.ndarray) -> np.ndarray:
        del k
        out = v.copy()
        out[sampled_np] = 0
        return out

    _update_param_with_optimizer(param_fn, opt_fn, params, optimizers)
    _update_state_tensors(state, lambda k, v: _np_zero_at(v, sampled_np), expected_n=n_total)
    if scene is not None and hasattr(scene, "on_relocate"):
        scene.on_relocate(
            jnp.asarray(dead_np, dtype=jnp.int32), jnp.asarray(sampled_np, dtype=jnp.int32)
        )


def _np_zero_at(v: np.ndarray, idxs: np.ndarray) -> np.ndarray:
    out = v.copy()
    out[idxs] = 0
    return out


def sample_add(
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    state: MutableMapping[str, Any],
    n: int,
    binoms: Array,
    min_opacity: float = 0.005,
    scene: Any | None = None,
    *,
    key: Array | None = None,
) -> None:
    """MCMC growth: sample `n` Gaussians proportional to opacity, adjust & append."""
    if n <= 0:
        return
    opacities_np = _np_sigmoid(np.asarray(_unwrap(params["opacities"])))
    scales_np = np.exp(np.asarray(_unwrap(params["scales"])).astype(np.float32))
    rng_key = _next_rng_key(state, key)
    sampled_np = _multinomial_sample_2level_host(opacities_np.reshape(-1), n, key=rng_key)
    n_total = int(opacities_np.shape[0])
    counts = np.bincount(sampled_np, minlength=n_total)
    ratios = counts[sampled_np] + 1

    new_opa, new_scales = _np_compute_relocation(
        opacities_np[sampled_np],
        scales_np[sampled_np],
        ratios,
        np.asarray(binoms),
        min_opacity=min_opacity,
    )
    new_opa_logit = _np_logit(new_opa)
    new_log_scales = np.log(np.maximum(new_scales, np.float32(1e-8))).astype(np.float32)

    def param_fn(name: str, p: np.ndarray) -> np.ndarray:
        base = p.copy() if name in ("opacities", "scales") else p
        if name == "opacities":
            base[sampled_np] = new_opa_logit.astype(p.dtype)
        elif name == "scales":
            base[sampled_np] = new_log_scales.astype(p.dtype)
        return _np_duplicate_arr(base, sampled_np)

    _update_param_with_optimizer(
        param_fn,
        lambda k, v: _np_append_zeros(v, n),
        params,
        optimizers,
    )
    _update_state_tensors(state, lambda k, v: _np_append_zeros(v, n), expected_n=n_total)
    if scene is not None and hasattr(scene, "on_sample_add"):
        scene.on_sample_add(jnp.asarray(sampled_np, dtype=jnp.int32))


def _inject_noise_means(
    means: Array,
    log_scales: Array,
    quats: Array,
    opacities_logit: Array,
    rng_key: Array,
    noise_scale: float | Array,
    *,
    t: float = DEFAULT_MCMC_OPACITY_T,
    k: float = DEFAULT_MCMC_OPACITY_K,
    active_mask: Array | None = None,
) -> Array:
    """Compute MCMC SGLD covariance-scaled noisy means without materializing `[N, 3, 3]` covar."""
    opas = jax.nn.sigmoid(opacities_logit.reshape(-1))
    scales = jnp.exp(log_scales)
    rot = normalized_quat_to_rotmat(quats)  # [N, 3, 3]
    w = jax.nn.sigmoid(-float(k) * (opas - float(t))) * jnp.asarray(noise_scale, dtype=means.dtype)
    eps = jax.random.normal(rng_key, means.shape, dtype=means.dtype)
    # Sigma @ (w * eps) = R @ diag(s^2) @ R^T @ (w * eps)
    v_local = jnp.einsum("nji,nj->ni", rot, w[:, None] * eps)
    delta = jnp.einsum("nij,nj->ni", rot, (scales * scales) * v_local)
    if active_mask is not None:
        delta = jnp.where(active_mask[:, None], delta, jnp.zeros((), dtype=means.dtype))
    return means + delta


@functools.partial(jax.jit, static_argnames=("t", "k"))
def _inject_noise_means_jit(
    means: Array,
    log_scales: Array,
    quats: Array,
    opacities_logit: Array,
    rng_key: Array,
    noise_scale: Array,
    *,
    t: float = DEFAULT_MCMC_OPACITY_T,
    k: float = DEFAULT_MCMC_OPACITY_K,
) -> Array:
    return _inject_noise_means(
        means,
        log_scales,
        quats,
        opacities_logit,
        rng_key,
        noise_scale,
        t=t,
        k=k,
    )


def inject_noise_to_position(
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    state: MutableMapping[str, Any],
    noise_scale: float | None = None,
    *,
    scaler: float | None = None,
    t: float = DEFAULT_MCMC_OPACITY_T,
    k: float = DEFAULT_MCMC_OPACITY_K,
    key: Array | None = None,
) -> None:
    """MCMC SGLD covariance-scaled noise injection to Gaussian positions."""
    del optimizers
    if noise_scale is not None and scaler is not None and noise_scale != scaler:
        raise ValueError(f"Conflicting noise_scale={noise_scale} and scaler={scaler}")
    scale_val = noise_scale if noise_scale is not None else scaler
    if scale_val is None:
        raise ValueError("Provide noise_scale (or scaler)")

    means_p = params["means"]
    means = _unwrap(means_p)
    rng_key = _next_rng_key(state, key)
    new_means = _inject_noise_means_jit(
        means,
        _unwrap(params["scales"]),
        _unwrap(params["quats"]),
        _unwrap(params["opacities"]),
        rng_key,
        jnp.asarray(scale_val, dtype=means.dtype),
        t=float(t),
        k=float(k),
    )
    if isinstance(means_p, nnx.Variable):
        means_p.set_value(new_means)
    else:
        params["means"] = new_means


__all__ = [
    "DEFAULT_MCMC_OPACITY_K",
    "DEFAULT_MCMC_OPACITY_T",
    "duplicate",
    "inject_noise_to_position",
    "refine_default_host_arrays",
    "relocate",
    "remove",
    "reset_opa",
    "sample_add",
    "split",
]
