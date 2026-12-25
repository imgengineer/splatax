# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""DefaultStrategy duplicate, split, prune, and device-side refine planning ops."""

from __future__ import annotations

import functools
from collections.abc import Callable, MutableMapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.params import _unwrap_array as _unwrap
from ._ops_common import (
    _key_seed,
    _next_rng_key,
    _np_append_zeros,
    _np_duplicate_arr,
    _np_logit,
    _np_max_scale,
    _np_quat_to_rotmat,
    _np_sigmoid,
    _np_split_arr,
    _np_split_zeros,
    _quat_rotate_vec,
    _rng_key_to_u32x2_jit,
    _split_noise_3,
    _update_param_with_optimizer,
    _update_state_tensors,
)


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


_REFINE_DUPLICATE = 1


_REFINE_SPLIT = 2


_REFINE_PRUNE = 4  # the row itself and its duplicate


_REFINE_PRUNE_CHILD = 8  # both children of a split row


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
