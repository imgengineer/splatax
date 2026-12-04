"""Parameter/optimizer/state topology mutation ops matching gsplat.strategy.ops."""

from __future__ import annotations

import functools
from typing import Any, Callable, MutableMapping

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from ..utils import normalized_quat_to_rotmat

DEFAULT_MCMC_OPACITY_T: float = 0.005
DEFAULT_MCMC_OPACITY_K: float = 100.0


def _unwrap(p: Any) -> Array:
    return p.get_value() if isinstance(p, nnx.Variable) else jnp.asarray(p)


@jax.jit
def _split_rng_key_jit(cur: Array) -> tuple[Array, Array]:
    k1, k2 = jax.random.split(cur)
    return k1, k2


@jax.jit
def _rng_key_to_u32_jit(key: Array) -> Array:
    return jax.random.bits(key, (), dtype=jnp.uint32)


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
    return int(_rng_key_to_u32_jit(key))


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


def _multinomial_sample_np(
    weights: np.ndarray, n: int, replacement: bool = True, *, key: Array
) -> np.ndarray:
    """Sample `n` indices proportional to nonnegative `weights` on host."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    total = float(np.sum(w))
    if total <= 0.0:
        probs = np.full(len(w), 1.0 / max(len(w), 1), dtype=np.float64)
    else:
        probs = w / total
    rng = np.random.default_rng(_key_seed(key))
    return rng.choice(len(w), size=n, replace=replacement, p=probs).astype(np.int32)


def _multinomial_sample(weights: Array, n: int, replacement: bool = True, *, key: Array) -> Array:
    """Sample `n` indices proportional to nonnegative `weights`."""
    return _put_like(
        _multinomial_sample_np(np.asarray(weights), n, replacement=replacement, key=key),
        weights,
    )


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
    if expected_n is not None and int(v.shape[0]) != expected_n:
        return False
    return True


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
    rng_seed: int,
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
            rng = np.random.default_rng(rng_seed)
            z = rng.standard_normal((2, ns, 3)).astype(np.float32)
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


def plan_default_refine_host(
    means_np: np.ndarray,
    scales_np: np.ndarray,
    quats_np: np.ndarray,
    opacities_np: np.ndarray,
    grad2d_np: np.ndarray,
    count_np: np.ndarray,
    radii_np: np.ndarray | None,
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
    rng_seed: int,
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
    int,
    dict[str, Any],
]:
    """Compute host refine plan: ``(new_means, new_scales, new_opacities, src_idx, keep_mom, ...)``.

    Only requires the small geometry/stat arrays (``means, scales, quats, opacities, grad2d, count``),
    so ``sh0``, ``shN``, ``quats``, and all Adam moments can be gathered directly on GPU in one pass.
    """
    n_init = int(means_np.shape[0])
    means_cur = means_np
    scales_cur = scales_np
    quats_cur = quats_np
    opas_cur = opacities_np
    radii_cur = radii_np

    src_idx = np.arange(n_init, dtype=np.int32)
    keep_mom = np.ones((n_init,), dtype=np.bool_)
    events: dict[str, Any] = {}

    count = np.maximum(count_np, np.float32(1.0))
    grads = grad2d_np / count
    is_grad_high = grads > grow_grad2d
    max_scale = _np_max_scale(scales_cur)
    is_small = max_scale <= grow_scale3d * scene_scale
    is_dupli = is_grad_high & is_small
    dupli_sel = np.flatnonzero(is_dupli)
    n_dupli = int(dupli_sel.shape[0])

    is_split = is_grad_high & (~is_small)
    if step < refine_scale2d_stop_iter and radii_cur is not None:
        is_split = is_split | (radii_cur > grow_scale2d)
    n_split = int(np.count_nonzero(is_split))

    # 1. Duplicate
    if n_dupli > 0:
        means_cur = _np_duplicate_arr(means_cur, dupli_sel)
        scales_cur = _np_duplicate_arr(scales_cur, dupli_sel)
        quats_cur = _np_duplicate_arr(quats_cur, dupli_sel)
        opas_cur = _np_duplicate_arr(opas_cur, dupli_sel)
        if radii_cur is not None:
            radii_cur = _np_duplicate_arr(radii_cur, dupli_sel)
        src_idx = _np_duplicate_arr(src_idx, dupli_sel)
        keep_mom = _np_append_zeros(keep_mom, n_dupli)
        events["duplicate"] = dupli_sel

    # 2. Split
    if n_split > 0:
        if n_dupli > 0:
            is_split_full = np.concatenate([is_split, np.zeros((n_dupli,), dtype=np.bool_)], axis=0)
        else:
            is_split_full = is_split
        split_sel = np.flatnonzero(is_split_full)
        split_rest = np.flatnonzero(~is_split_full)
        nr = int(split_rest.shape[0])
        ns = int(split_sel.shape[0])

        scales_sel = np.exp(scales_cur[split_sel].astype(np.float32))
        rotmats = _np_quat_to_rotmat(quats_cur[split_sel])
        rng = np.random.default_rng(rng_seed)
        z = rng.standard_normal((2, ns, 3)).astype(np.float32)
        samples = np.einsum("nij,bnj->bni", rotmats, scales_sel[None, :, :] * z, optimize=True)
        log_scales_child = np.log(scales_sel / np.float32(1.6)).astype(np.float32)

        m_out = np.empty((nr + 2 * ns, 3), dtype=means_cur.dtype)
        m_out[:nr] = means_cur[split_rest]
        m_base = means_cur[split_sel]
        m_out[nr : nr + ns] = m_base + samples[0]
        m_out[nr + ns :] = m_base + samples[1]
        means_cur = m_out

        s_out = np.empty((nr + 2 * ns, 3), dtype=scales_cur.dtype)
        s_out[:nr] = scales_cur[split_rest]
        s_out[nr : nr + ns] = log_scales_child
        s_out[nr + ns :] = log_scales_child
        scales_cur = s_out

        if revised_opacity:
            alpha_sel = _np_sigmoid(opas_cur[split_sel])
            alpha_new = 1.0 - np.sqrt(np.maximum(1.0 - alpha_sel, np.float32(1e-7)))
            logit_new = _np_logit(alpha_new).astype(opas_cur.dtype)
            o_out = np.empty((nr + 2 * ns, *opas_cur.shape[1:]), dtype=opas_cur.dtype)
            o_out[:nr] = opas_cur[split_rest]
            o_out[nr : nr + ns] = logit_new
            o_out[nr + ns :] = logit_new
            opas_cur = o_out
        else:
            opas_cur = _np_split_arr(opas_cur, split_sel, split_rest)

        if radii_cur is not None:
            radii_cur = _np_split_arr(radii_cur, split_sel, split_rest)
        src_idx = _np_split_arr(src_idx, split_sel, split_rest)
        keep_mom = _np_split_zeros(keep_mom, split_rest, ns)
        events["split"] = (split_sel, split_rest)

    # 3. Prune
    is_prune = _np_sigmoid(opas_cur.reshape(-1)) < prune_opa
    if step > reset_every:
        is_too_big = _np_max_scale(scales_cur) > prune_scale3d * scene_scale
        if step < refine_scale2d_stop_iter and radii_cur is not None:
            is_too_big = is_too_big | (radii_cur > prune_scale2d)
        is_prune = is_prune | is_too_big
    n_prune = int(np.count_nonzero(is_prune))
    if n_prune > 0:
        keep = np.flatnonzero(~is_prune)
        means_cur = means_cur[keep]
        scales_cur = scales_cur[keep]
        opas_cur = opas_cur[keep]
        src_idx = src_idx[keep]
        keep_mom = keep_mom[keep]
        events["remove"] = is_prune

    if should_reset:
        v_clamped = max(1e-6, min(1.0 - 1e-6, float(prune_opa * 2.0)))
        max_logit = np.float32(np.log(v_clamped / (1.0 - v_clamped)))
        opas_cur = np.minimum(opas_cur, max_logit)

    return means_cur, scales_cur, opas_cur, src_idx, keep_mom, n_dupli, n_split, n_prune, events


@functools.partial(jax.jit, static_argnames=("pad_kind",))
def _gpu_gather_bucket_param(arr: Array, src_idx: Array, valid: Array, *, pad_kind: str) -> Array:
    """Gather a parameter tensor along axis 0 on GPU and fill inactive tail slots."""
    gathered = arr[src_idx]
    v_mask = valid.reshape((-1,) + (1,) * (arr.ndim - 1))
    if pad_kind == "quats":
        pad_val = jnp.array([1.0, 0.0, 0.0, 0.0], dtype=arr.dtype)
    elif pad_kind == "means":
        pad_val = jnp.asarray(1e12, dtype=arr.dtype)
    elif pad_kind == "opacities":
        pad_val = jnp.asarray(-100.0, dtype=arr.dtype)
    elif pad_kind == "scales":
        pad_val = jnp.asarray(-10.0, dtype=arr.dtype)
    else:
        pad_val = jnp.asarray(0.0, dtype=arr.dtype)
    return jnp.where(v_mask, gathered, pad_val)


@jax.jit
def _gpu_gather_bucket_moment(arr: Array, src_idx: Array, keep_mom: Array) -> Array:
    """Gather an Adam moment tensor along axis 0 on GPU and zero new/inactive slots."""
    gathered = arr[src_idx]
    k_mask = keep_mom.reshape((-1,) + (1,) * (arr.ndim - 1))
    return jnp.where(k_mask, gathered, jnp.asarray(0.0, dtype=arr.dtype))


def plan_mcmc_refine_host(
    scales_np: np.ndarray,
    opacities_np: np.ndarray,
    binoms_np: np.ndarray,
    *,
    cap_max: int,
    min_opacity: float,
    state: MutableMapping[str, Any],
) -> tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    int,
    int,
    dict[str, Any],
]:
    """Compute host MCMC relocate + sample_add plan using only scales & opacities (~2.2% of bytes).

    Returns ``(new_scales, new_opacities, src_idx_param, src_idx_mom, keep_mom, n_reloc, n_add, events)``
    matching ``relocate`` + ``sample_add`` bit-for-bit including RNG consumption order.
    """
    n_init = int(scales_np.shape[0])
    scales_cur = scales_np.copy()
    opas_cur = opacities_np.copy()
    src_idx_p = np.arange(n_init, dtype=np.int32)
    src_idx_m = np.arange(n_init, dtype=np.int32)
    keep_mom = np.ones((n_init,), dtype=np.bool_)
    events: dict[str, Any] = {}
    n_reloc = 0
    n_add = 0

    # 1. Relocate dead Gaussians
    opas_act = _np_sigmoid(opas_cur)
    dead_mask = opas_act.reshape(-1) <= min_opacity
    dead_np = np.flatnonzero(dead_mask)
    alive_np = np.flatnonzero(~dead_mask)
    n_dead = int(dead_np.shape[0])
    if n_dead > 0 and int(alive_np.shape[0]) > 0:
        n_reloc = n_dead
        scales_act = np.exp(scales_cur.astype(np.float32))
        rng_key = _next_rng_key(state)
        sampled_rel = _multinomial_sample_np(
            opas_act[alive_np].reshape(-1), n_dead, replacement=True, key=rng_key
        )
        sampled_np = alive_np[sampled_rel]
        counts = np.bincount(sampled_np, minlength=n_init)
        ratios = counts[sampled_np] + 1
        new_opa, new_scales = _np_compute_relocation(
            opas_act[sampled_np],
            scales_act[sampled_np],
            ratios,
            binoms_np,
            min_opacity=min_opacity,
        )
        new_opa_logit = _np_logit(new_opa).astype(opas_cur.dtype)
        new_log_scales = np.log(np.maximum(new_scales, np.float32(1e-8))).astype(scales_cur.dtype)
        opas_cur[sampled_np] = new_opa_logit
        opas_cur[dead_np] = new_opa_logit
        scales_cur[sampled_np] = new_log_scales
        scales_cur[dead_np] = new_log_scales
        src_idx_p[dead_np] = src_idx_p[sampled_np]
        keep_mom[sampled_np] = False
        events["relocate"] = (dead_np, sampled_np)

    # 2. Sample-add new Gaussians up to cap_max
    n_target = min(int(cap_max), int(1.05 * n_init))
    n_gs = max(0, n_target - n_init)
    if n_gs > 0:
        n_add = n_gs
        opas_act2 = _np_sigmoid(opas_cur)
        scales_act2 = np.exp(scales_cur.astype(np.float32))
        rng_key2 = _next_rng_key(state)
        sampled2_np = _multinomial_sample_np(
            opas_act2.reshape(-1), n_gs, replacement=True, key=rng_key2
        )
        counts2 = np.bincount(sampled2_np, minlength=n_init)
        ratios2 = counts2[sampled2_np] + 1
        new_opa2, new_scales2 = _np_compute_relocation(
            opas_act2[sampled2_np],
            scales_act2[sampled2_np],
            ratios2,
            binoms_np,
            min_opacity=min_opacity,
        )
        new_opa_logit2 = _np_logit(new_opa2).astype(opas_cur.dtype)
        new_log_scales2 = np.log(np.maximum(new_scales2, np.float32(1e-8))).astype(scales_cur.dtype)
        opas_cur[sampled2_np] = new_opa_logit2
        scales_cur[sampled2_np] = new_log_scales2
        opas_cur = _np_duplicate_arr(opas_cur, sampled2_np)
        scales_cur = _np_duplicate_arr(scales_cur, sampled2_np)
        src_idx_p = _np_duplicate_arr(src_idx_p, sampled2_np)
        src_idx_m = _np_append_zeros(src_idx_m, n_gs)
        keep_mom = _np_append_zeros(keep_mom, n_gs)
        events["sample_add"] = sampled2_np

    return scales_cur, opas_cur, src_idx_p, src_idx_m, keep_mom, n_reloc, n_add, events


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
    sampled_rel = _multinomial_sample_np(
        opacities_np[alive_np].reshape(-1), n_dead, replacement=True, key=rng_key
    )
    sampled_np = alive_np[sampled_rel]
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
    sampled_np = _multinomial_sample_np(opacities_np.reshape(-1), n, replacement=True, key=rng_key)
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
    "DEFAULT_MCMC_OPACITY_T",
    "DEFAULT_MCMC_OPACITY_K",
    "duplicate",
    "split",
    "remove",
    "reset_opa",
    "refine_default_host_arrays",
    "relocate",
    "sample_add",
    "inject_noise_to_position",
]
