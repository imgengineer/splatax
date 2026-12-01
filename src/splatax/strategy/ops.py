"""Parameter/optimizer/state topology mutation ops matching gsplat.strategy.ops."""

from __future__ import annotations

import functools
from typing import Any, Callable, MutableMapping

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from ..relocation import compute_relocation
from ..utils import normalized_quat_to_rotmat

DEFAULT_MCMC_OPACITY_T: float = 0.005
DEFAULT_MCMC_OPACITY_K: float = 100.0


def _unwrap(p: Any) -> Array:
    return p.get_value() if isinstance(p, nnx.Variable) else jnp.asarray(p)


def _next_rng_key(state: MutableMapping[str, Any], key: Array | None = None) -> Array:
    if key is not None:
        return key
    cur = state.get("_rng_key")
    if cur is None:
        cur = jax.random.key(0)
    cur, sub = jax.random.split(cur)
    state["_rng_key"] = cur
    return sub


def _multinomial_sample(weights: Array, n: int, replacement: bool = True, *, key: Array) -> Array:
    """Sample `n` indices proportional to nonnegative `weights`."""
    w = np.asarray(weights, dtype=np.float64).reshape(-1)
    total = float(np.sum(w))
    if total <= 0.0:
        probs = np.full(len(w), 1.0 / max(len(w), 1), dtype=np.float64)
    else:
        probs = w / total
    seed = int(jax.random.bits(key, (), dtype=jnp.uint32))
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(w), size=n, replace=replacement, p=probs)
    return jnp.asarray(idx, dtype=jnp.int32)


def _update_param_with_optimizer(
    param_fn: Callable[[str, Array], Array],
    optimizer_fn: Callable[[str, Array], Array],
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    names: list[str] | None = None,
) -> None:
    """Apply `param_fn` to params and `optimizer_fn` to non-step optimizer state leaves."""
    target_names = list(params.keys()) if names is None else list(names)
    for name in target_names:
        old_p = params[name]
        old_val = _unwrap(old_p)
        new_val = param_fn(name, old_val)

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
                        st[k] = optimizer_fn(k, jnp.asarray(v))
                opt.state[new_key] = st
        if hasattr(opt, "param_groups"):
            for group in opt.param_groups:
                group["params"] = [new_p]


def _update_state_tensors(
    state: MutableMapping[str, Any],
    fn: Callable[[str, Array], Array],
) -> None:
    for k, v in list(state.items()):
        if k.startswith("_") or k == "binoms":
            continue
        if isinstance(v, (jax.Array, np.ndarray)) and v.ndim >= 1:
            state[k] = fn(k, jnp.asarray(v))


def duplicate(
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    state: MutableMapping[str, Any],
    mask: Array,
    scene: Any | None = None,
) -> None:
    """Duplicate Gaussians selected by boolean `mask`."""
    sel = jnp.where(jnp.asarray(mask, dtype=jnp.bool_))[0]
    n_sel = int(sel.shape[0])
    if n_sel == 0:
        return

    def param_fn(name: str, p: Array) -> Array:
        del name
        return jnp.concatenate([p, p[sel]], axis=0)

    def opt_fn(key: str, v: Array) -> Array:
        del key
        return jnp.concatenate([v, jnp.zeros((n_sel, *v.shape[1:]), dtype=v.dtype)], axis=0)

    _update_param_with_optimizer(param_fn, opt_fn, params, optimizers)
    _update_state_tensors(state, lambda k, v: jnp.concatenate([v, v[sel]], axis=0))
    if scene is not None and hasattr(scene, "on_duplicate"):
        scene.on_duplicate(sel)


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
    m = jnp.asarray(mask, dtype=jnp.bool_)
    sel = jnp.where(m)[0]
    rest = jnp.where(~m)[0]
    n_sel = int(sel.shape[0])
    if n_sel == 0:
        return

    scales = jnp.exp(_unwrap(params["scales"])[sel])  # [M, 3]
    quats = _unwrap(params["quats"])[sel]
    quats = quats / jnp.maximum(jnp.linalg.norm(quats, axis=-1, keepdims=True), 1e-8)
    rotmats = normalized_quat_to_rotmat(quats)  # [M, 3, 3]
    rng_key = _next_rng_key(state, key)
    z = jax.random.normal(rng_key, (2, n_sel, 3), dtype=scales.dtype)
    samples = jnp.einsum("nij,nj,bnj->bni", rotmats, scales, z)  # [2, M, 3]

    def param_fn(name: str, p: Array) -> Array:
        if name == "means":
            p_split = (p[sel][None] + samples).reshape(2 * n_sel, 3)
        elif name == "scales":
            p_split = jnp.tile(jnp.log(scales / 1.6), (2, 1))
        elif name == "opacities" and revised_opacity:
            alpha_new = 1.0 - jnp.sqrt(jnp.maximum(1.0 - jax.nn.sigmoid(p[sel]), 1e-7))
            alpha_new = jnp.clip(alpha_new, 1e-6, 1.0 - 1e-6)
            logit_new = jnp.log(alpha_new / (1.0 - alpha_new))
            reps = (2,) + (1,) * (p.ndim - 1)
            p_split = jnp.tile(logit_new, reps)
        else:
            reps = (2,) + (1,) * (p.ndim - 1)
            p_split = jnp.tile(p[sel], reps)
        return jnp.concatenate([p[rest], p_split], axis=0)

    def opt_fn(k: str, v: Array) -> Array:
        del k
        return jnp.concatenate(
            [v[rest], jnp.zeros((2 * n_sel, *v.shape[1:]), dtype=v.dtype)], axis=0
        )

    _update_param_with_optimizer(param_fn, opt_fn, params, optimizers)
    _update_state_tensors(
        state,
        lambda k, v: jnp.concatenate(
            [v[rest], jnp.tile(v[sel], (2,) + (1,) * (v.ndim - 1))], axis=0
        ),
    )
    if scene is not None and hasattr(scene, "on_split"):
        scene.on_split(sel, rest)


def remove(
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    state: MutableMapping[str, Any],
    mask: Array,
    scene: Any | None = None,
) -> None:
    """Remove Gaussians where boolean `mask` is True."""
    m = jnp.asarray(mask, dtype=jnp.bool_)
    sel = jnp.where(~m)[0]

    _update_param_with_optimizer(
        lambda name, p: p[sel],
        lambda k, v: v[sel],
        params,
        optimizers,
    )
    _update_state_tensors(state, lambda k, v: v[sel])
    if scene is not None and hasattr(scene, "on_remove"):
        scene.on_remove(m)


def reset_opa(
    params: MutableMapping[str, Any],
    optimizers: MutableMapping[str, Any],
    state: MutableMapping[str, Any],
    value: float,
) -> None:
    """Clamp opacity logits to <= logit(value) and zero opacity optimizer moments."""
    del state
    v_clamped = max(1e-6, min(1.0 - 1e-6, float(value)))
    max_logit = float(np.log(v_clamped / (1.0 - v_clamped)))

    _update_param_with_optimizer(
        lambda name, p: jnp.minimum(p, max_logit),
        lambda k, v: jnp.zeros_like(v),
        params,
        optimizers,
        names=["opacities"],
    )


def _logit(x: Array) -> Array:
    xc = jnp.clip(x, 1e-6, 1.0 - 1e-6)
    return jnp.log(xc / (1.0 - xc))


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
    m = jnp.asarray(mask, dtype=jnp.bool_)
    dead_indices = jnp.where(m)[0]
    alive_indices = jnp.where(~m)[0]
    n_dead = int(dead_indices.shape[0])
    if n_dead == 0 or int(alive_indices.shape[0]) == 0:
        return

    opacities = jax.nn.sigmoid(_unwrap(params["opacities"]))
    scales = jnp.exp(_unwrap(params["scales"]))
    rng_key = _next_rng_key(state, key)
    sampled_rel = _multinomial_sample(
        opacities[alive_indices].reshape(-1), n_dead, replacement=True, key=rng_key
    )
    sampled_idxs = alive_indices[sampled_rel]
    n_total = int(opacities.shape[0])
    counts = jnp.bincount(sampled_idxs, length=n_total)
    ratios = counts[sampled_idxs] + 1

    new_opa, new_scales = compute_relocation(
        opacities[sampled_idxs], scales[sampled_idxs], ratios, binoms, min_opacity=min_opacity
    )
    new_opa_logit = _logit(new_opa)
    new_log_scales = jnp.log(jnp.maximum(new_scales, 1e-8))

    def param_fn(name: str, p: Array) -> Array:
        if name == "opacities":
            p = p.at[sampled_idxs].set(new_opa_logit)
        elif name == "scales":
            p = p.at[sampled_idxs].set(new_log_scales)
        return p.at[dead_indices].set(p[sampled_idxs])

    def opt_fn(k: str, v: Array) -> Array:
        del k
        return v.at[sampled_idxs].set(0)

    _update_param_with_optimizer(param_fn, opt_fn, params, optimizers)
    _update_state_tensors(state, lambda k, v: v.at[sampled_idxs].set(0))
    if scene is not None and hasattr(scene, "on_relocate"):
        scene.on_relocate(dead_indices, sampled_idxs)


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
    opacities = jax.nn.sigmoid(_unwrap(params["opacities"]))
    scales = jnp.exp(_unwrap(params["scales"]))
    rng_key = _next_rng_key(state, key)
    sampled_idxs = _multinomial_sample(opacities.reshape(-1), n, replacement=True, key=rng_key)
    n_total = int(opacities.shape[0])
    counts = jnp.bincount(sampled_idxs, length=n_total)
    ratios = counts[sampled_idxs] + 1

    new_opa, new_scales = compute_relocation(
        opacities[sampled_idxs], scales[sampled_idxs], ratios, binoms, min_opacity=min_opacity
    )
    new_opa_logit = _logit(new_opa)
    new_log_scales = jnp.log(jnp.maximum(new_scales, 1e-8))

    def param_fn(name: str, p: Array) -> Array:
        if name == "opacities":
            p = p.at[sampled_idxs].set(new_opa_logit)
        elif name == "scales":
            p = p.at[sampled_idxs].set(new_log_scales)
        return jnp.concatenate([p, p[sampled_idxs]], axis=0)

    def opt_fn(k: str, v: Array) -> Array:
        del k
        return jnp.concatenate([v, jnp.zeros((n, *v.shape[1:]), dtype=v.dtype)], axis=0)

    _update_param_with_optimizer(param_fn, opt_fn, params, optimizers)
    _update_state_tensors(
        state,
        lambda k, v: jnp.concatenate([v, jnp.zeros((n, *v.shape[1:]), dtype=v.dtype)], axis=0),
    )
    if scene is not None and hasattr(scene, "on_sample_add"):
        scene.on_sample_add(sampled_idxs)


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
    "relocate",
    "sample_add",
    "inject_noise_to_position",
]
