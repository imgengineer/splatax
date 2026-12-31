# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Duplicate, split and prune Gaussians."""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping
from typing import Any, NamedTuple, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.compilation import jit
from ..gaussians import Gaussians
from ._ops_common import (
    PaddedChange,
    RowChange,
    _np_logit,
    _np_max_scale,
    _np_quat_to_rotmat,
    _np_sigmoid,
    _quat_rotate_vec,
    _rng_key_to_u32x2_jit,
    _split_noise_3,
    apply_change,
    find_gaussians,
)

_Params = TypeVar("_Params")


class RefinementLimits(NamedTuple):
    """Thresholds of one refinement, with the scale of the scene in the 3D sizes."""

    grow_grad2d: float
    grow_scale3d: float
    grow_scale2d: float
    prune_opa: float
    prune_scale3d: float
    prune_scale2d: float
    prune_too_big: bool
    max_gaussians: int | Array | None


def duplicate(params: _Params, opt_state: Any, mask: Array) -> tuple[_Params, Any, Array]:
    """Append a copy of each Gaussian where ``mask`` is true.

    The optimizer moments of the copies start from zero.

    Args:
        params: :class:`~splatax.Gaussians`, or a pytree that contains them and other arrays with
            one row per Gaussian.
        opt_state: State of an Optax optimizer of ``params``.
        mask: Boolean array, ``(N,)``.

    Returns:
        New parameters, new optimizer state, and the former index of each Gaussian, ``(M,)``. An
        original has its own index, and a copy that of its original.
    """
    mask = np.asarray(mask, dtype=np.bool_)
    none = np.zeros(0, dtype=np.int64)
    change = _change(
        find_gaussians(params), np.arange(mask.size), np.flatnonzero(mask), none, none, {}
    )
    return (*apply_change(params, opt_state, change), jnp.asarray(change.parents, jnp.int32))


def split(
    params: _Params, opt_state: Any, mask: Array, key: Array, *, revised_opacity: bool = False
) -> tuple[_Params, Any, Array]:
    """Replace each Gaussian where ``mask`` is true by two smaller ones.

    The centers of the two are drawn from the original, and their scales are those of the original
    divided by 1.6. Their optimizer moments start from zero.

    Args:
        params: :class:`~splatax.Gaussians`, or a pytree that contains them and other arrays with
            one row per Gaussian.
        opt_state: State of an Optax optimizer of ``params``.
        mask: Boolean array, ``(N,)``.
        key: Random key.
        revised_opacity: Lower the opacity of the two so that they cover as much as the original.

    Returns:
        New parameters, new optimizer state, and the former index of each Gaussian, ``(M,)``: first
        the Gaussians that are not split, then the first and then the second halves.
    """
    gaussians = find_gaussians(params)
    mask = np.asarray(mask, dtype=np.bool_)
    rows = np.flatnonzero(mask)
    children = _children(gaussians, rows, key, revised_opacity)
    none = np.zeros(0, dtype=np.int64)
    change = _change(gaussians, np.flatnonzero(~mask), none, rows, np.arange(rows.size), children)
    return (*apply_change(params, opt_state, change), jnp.asarray(change.parents, jnp.int32))


def _children(
    gaussians: Gaussians, rows: np.ndarray, key: Array, revised_opacity: bool
) -> dict[str, np.ndarray]:
    """Fields in which the two halves of the Gaussians ``rows`` differ from them, ``(2, M, …)``."""
    scales = np.exp(np.asarray(gaussians.log_scales)[rows].astype(np.float32))
    rotations = _np_quat_to_rotmat(np.asarray(gaussians.quats)[rows])
    k0, k1 = np.asarray(_rng_key_to_u32x2_jit(key), dtype=np.uint32)
    noise = np.stack([_split_noise_3(k0, k1, rows, np.full_like(rows, i), np) for i in range(2)])
    offsets = np.einsum("nij,bnj->bni", rotations, scales[None] * noise, optimize=True)
    log_scales = np.log(scales / np.float32(1.6)).astype(np.float32)
    children = {
        "means": np.asarray(gaussians.means)[rows] + offsets,
        "log_scales": np.stack([log_scales, log_scales]),
    }
    if revised_opacity:
        opacities = _np_sigmoid(np.asarray(gaussians.logit_opacities)[rows])
        logits = _np_logit(1.0 - np.sqrt(np.maximum(1.0 - opacities, np.float32(1e-7))))
        children["logit_opacities"] = np.stack([logits, logits])
    return children


def _change(
    gaussians: Gaussians,
    kept: np.ndarray,
    copied: np.ndarray,
    parents: np.ndarray,
    child_ids: np.ndarray,
    children: Mapping[str, np.ndarray],
) -> RowChange:
    """Rows ``kept``, copies of ``copied``, and ``children[:, child_ids]`` of ``parents``."""
    old = np.concatenate([kept, copied])
    rows = np.concatenate([old, parents, parents])
    values = {}
    for name, new in children.items():
        x = np.asarray(getattr(gaussians, name))
        values[name] = np.concatenate([x[old], *new[:, child_ids]]).astype(x.dtype, copy=False)
    return RowChange(rows, values, rows, np.arange(rows.size) >= kept.size)


def plan_refinement(
    gaussians: Gaussians,
    grad2d: Array,
    count: Array,
    radii: Array | None,
    limits: RefinementLimits,
    key: Array,
    *,
    revised_opacity: bool,
) -> RowChange | None:
    """Choose with NumPy which Gaussians to duplicate, split and prune. ``None`` if nothing changes.

    ``radii`` is ``None`` unless this refinement uses the sizes in the images.
    """
    logits = np.asarray(gaussians.logit_opacities)
    n = logits.shape[0]
    grads = np.asarray(grad2d) / np.maximum(np.asarray(count), np.float32(1.0))
    max_scales = _np_max_scale(gaussians.log_scales)
    sizes = None if radii is None else np.asarray(radii)

    is_high = grads > limits.grow_grad2d
    is_small = max_scales <= limits.grow_scale3d
    is_copied = is_high & is_small
    is_split = is_high & ~is_small
    if sizes is not None:
        is_split |= sizes > limits.grow_scale2d

    def pruned(logits: np.ndarray, max_scales: np.ndarray, sizes: np.ndarray | None) -> np.ndarray:
        mask = _np_sigmoid(logits) < limits.prune_opa
        if limits.prune_too_big:
            mask |= max_scales > limits.prune_scale3d
            if sizes is not None:
                mask |= sizes > limits.prune_scale2d
        return mask

    # A copy is pruned with its original, and the two halves of a Gaussian together.
    split_rows = np.flatnonzero(is_split)
    children = _children(gaussians, split_rows, key, revised_opacity)
    prune_self = pruned(logits, max_scales, sizes)
    prune_children = np.zeros(n, dtype=np.bool_)
    prune_children[split_rows] = pruned(
        children["logit_opacities"][0] if revised_opacity else logits[split_rows],
        _np_max_scale(children["log_scales"][0]),
        None if sizes is None else sizes[split_rows],
    )
    if limits.max_gaussians is not None:
        # The Gaussians with the largest gradients use up what is left of the budget.
        is_new = (is_copied & ~prune_self) | (is_split & ~prune_children)
        room = max(int(limits.max_gaussians) - int(np.count_nonzero(~prune_self)), 0)
        if np.count_nonzero(is_new) > room:
            scores = np.where(is_new, grads, np.float32(-1.0))
            is_new = scores > (np.sort(scores)[n - room - 1] if room > 0 else np.inf)
        is_copied &= is_new
        is_split &= is_new

    kept = np.flatnonzero(~is_split & ~prune_self)
    copied = np.flatnonzero(is_copied & ~prune_self)
    parents = np.flatnonzero(is_split & ~prune_children)
    if kept.size == n and copied.size == 0:
        return None
    child_ids = np.searchsorted(split_rows, parents)
    return _change(gaussians, kept, copied, parents, child_ids, children)


class FastLimits(NamedTuple):
    """Thresholds of one refinement with ``FastStrategy``."""

    grow_grad2d: float
    prune_opa: float
    num_pruned: int
    max_gaussians: int | Array


#: Factors of the longest and the other scales, and of the opacity, for the two halves of a Gaussian
#: that is split along its longest axis. Their centers are one standard deviation from the old one.
_LONGEST_SCALE, _OTHER_SCALES, _HALF_OPACITY = 0.55, math.sqrt(1.0 - 0.45**2), 0.8


def _halves_along_axis(gaussians: Gaussians, rows: np.ndarray) -> dict[str, np.ndarray]:
    """:func:`_children` for a split along the longest axis."""
    log_scales = np.asarray(gaussians.log_scales)[rows].astype(np.float32)
    is_longest = np.eye(3, dtype=np.bool_)[log_scales.argmax(axis=1)]
    axes = np.where(is_longest, np.exp(log_scales), np.float32(0.0))
    rotations = _np_quat_to_rotmat(np.asarray(gaussians.quats)[rows])
    offsets = np.einsum("nij,nj->ni", rotations, axes, optimize=True)
    means = np.asarray(gaussians.means)[rows]
    factors = np.where(is_longest, math.log(_LONGEST_SCALE), math.log(_OTHER_SCALES))
    log_scales = log_scales + factors.astype(np.float32)
    logits = _np_logit(_HALF_OPACITY * _np_sigmoid(np.asarray(gaussians.logit_opacities)[rows]))
    return {
        "means": np.stack([means + offsets, means - offsets]),
        "log_scales": np.stack([log_scales, log_scales]),
        "logit_opacities": np.stack([logits, logits]),
    }


def plan_fast_refinement(
    gaussians: Gaussians, moments: Array, grad2d: Array, count: Array, limits: FastLimits
) -> RowChange | None:
    """Choose with NumPy what ``FastStrategy`` splits and prunes. ``None`` if nothing changes.

    ``moments`` holds the second moments of the opacity logits, ``(N,)``.
    """
    opacities = _np_sigmoid(np.asarray(gaussians.logit_opacities))
    n = opacities.shape[0]
    grads = np.asarray(grad2d) / np.maximum(np.asarray(count), np.float32(1.0))
    is_pruned = opacities < limits.prune_opa
    is_split = (grads > limits.grow_grad2d) & (_HALF_OPACITY * opacities >= limits.prune_opa)
    if limits.num_pruned > 0:
        effects = np.asarray(moments, dtype=np.float32) / (1.0 - opacities) ** 2
        effects[is_split | is_pruned] = np.inf
        limit = np.sort(effects)[limits.num_pruned - 1]
        is_pruned |= (effects <= limit) & np.isfinite(effects)
    room = max(int(limits.max_gaussians) - int(np.count_nonzero(~is_pruned)), 0)
    if np.count_nonzero(is_split) > room:
        scores = np.where(is_split, grads, np.float32(-1.0))
        is_split &= scores > (np.sort(scores)[n - room - 1] if room > 0 else np.inf)

    kept, parents = np.flatnonzero(~is_split & ~is_pruned), np.flatnonzero(is_split)
    if kept.size == n:
        return None
    none = np.zeros(0, dtype=np.int64)
    children = _halves_along_axis(gaussians, parents)
    change = _change(gaussians, kept, none, parents, np.arange(parents.size), children)
    if limits.num_pruned > 0:
        change = change._replace(new_moments=np.ones_like(change.new_moments))
    return change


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


@functools.partial(jit, static_argnames=("revised_opacity",))
def _gpu_default_refine_code(
    scales: Array,
    opacities: Array,
    grad2d: Array,
    count: Array,
    radii: Array | None,
    n: Array,
    limits: RefinementLimits,
    *,
    revised_opacity: bool,
) -> tuple[Array, Array]:
    """What happens to each row of a bucket, and how many rows are duplicated, split and pruned.

    Rows from ``n`` on are inactive and come out as pruned. ``radii`` is ``None`` unless this
    refinement uses the sizes in the images.
    """
    active = jnp.arange(scales.shape[0], dtype=jnp.int32) < n
    grad_avg = grad2d / jnp.maximum(count, 1.0)
    is_grad_high = grad_avg > limits.grow_grad2d
    scale = jnp.exp(scales)
    max_scale = jnp.max(scale, axis=-1)
    is_small = max_scale <= limits.grow_scale3d
    is_dupli = is_grad_high & is_small
    is_split = is_grad_high & ~is_small
    if radii is not None:
        is_split = is_split | (radii > limits.grow_scale2d)

    def is_prune(opa: Array, max_scale: Array) -> Array:
        is_too_big = max_scale > limits.prune_scale3d
        if radii is not None:
            is_too_big = is_too_big | (radii > limits.prune_scale2d)
        return (jax.nn.sigmoid(opa) < limits.prune_opa) | (limits.prune_too_big & is_too_big)

    # A duplicate is pruned with its original, and the two children of a split row together.
    child_opa = _revised_split_opacity(opacities) if revised_opacity else opacities
    child_max_scale = jnp.max(jnp.exp(jnp.log(scale / 1.6)), axis=-1)
    act_dupli = active & is_dupli
    act_split = active & is_split
    prune_self = is_prune(opacities, max_scale)
    prune_child = is_prune(child_opa, child_max_scale)
    if limits.max_gaussians is not None:
        cap_len = int(scales.shape[0])
        base_alive = jnp.sum(active & ~prune_self, dtype=jnp.int32)
        k_keep = jnp.clip(limits.max_gaussians - base_alive, jnp.int32(0), jnp.int32(cap_len))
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


@jit
def _gpu_fast_refine_code(
    opacities: Array, moments: Array, grad2d: Array, count: Array, n: Array, limits: FastLimits
) -> tuple[Array, Array]:
    """:func:`plan_fast_refinement` for a bucket, in the form of :func:`_gpu_default_refine_code`."""
    cap = opacities.shape[0]
    active = jnp.arange(cap, dtype=jnp.int32) < n
    alpha = jax.nn.sigmoid(opacities.astype(jnp.float32))
    grad_avg = grad2d / jnp.maximum(count, 1.0)
    is_pruned = active & (alpha < limits.prune_opa)
    is_split = active & (grad_avg > limits.grow_grad2d)
    is_split = is_split & (_HALF_OPACITY * alpha >= limits.prune_opa)

    def with_least_effect(is_pruned: Array) -> Array:
        effects = moments.astype(jnp.float32) / (1.0 - alpha) ** 2
        effects = jnp.where(active & ~is_split & ~is_pruned, effects, jnp.inf)
        limit = jnp.sort(effects)[jnp.maximum(limits.num_pruned - 1, 0)]
        return is_pruned | ((effects <= limit) & jnp.isfinite(effects))

    is_pruned = jax.lax.cond(limits.num_pruned > 0, with_least_effect, lambda x: x, is_pruned)

    def within_limit(is_split: Array) -> Array:
        scores = jnp.where(is_split, grad_avg, -1.0)
        limit = jnp.sort(scores)[jnp.maximum(cap - room - 1, 0)]
        return is_split & (scores > jnp.where(room > 0, limit, jnp.inf))

    room = limits.max_gaussians - jnp.sum(active & ~is_pruned, dtype=jnp.int32)
    room = jnp.maximum(room, 0)
    is_too_many = jnp.sum(is_split, dtype=jnp.int32) > room
    is_split = jax.lax.cond(is_too_many, within_limit, lambda x: x, is_split)
    code = is_split * _REFINE_SPLIT + (is_pruned | ~active) * _REFINE_PRUNE
    counts = [jnp.sum(x, dtype=jnp.int32) for x in (is_split, is_pruned)]
    return code.astype(jnp.uint8), jnp.stack([jnp.zeros_like(counts[0]), *counts])


@functools.partial(jit, static_argnames=("next_cap", "revised_opacity", "along_axis"))
def _gpu_default_refine_layout(
    code: Array,
    means: Array,
    scales: Array,
    quats: Array,
    opacities: Array,
    rng_key: Array,
    keeps_moments: Array,
    *,
    next_cap: int,
    revised_opacity: bool,
    along_axis: bool,
) -> PaddedChange:
    """Lay a refinement out in a bucket of ``next_cap`` rows.

    The two halves of a split row are those of :func:`_halves_along_axis` with ``along_axis``, and
    those of :func:`_children` otherwise. Unless ``keeps_moments``, all moments start from zero.
    """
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
    scale = jnp.exp(log_scale)
    if along_axis:
        is_longest = jnp.arange(3) == jnp.argmax(log_scale, axis=1)[:, None]
        side = jnp.where(slot < ends[2], 1.0, -1.0)[:, None]
        offset = _quat_rotate_vec(quats[src_idx], jnp.where(is_longest, side * scale, 0.0))
        factor = jnp.where(is_longest, math.log(_LONGEST_SCALE), math.log(_OTHER_SCALES))
        half = jnp.clip(_HALF_OPACITY * jax.nn.sigmoid(opa), 1e-6, 1.0 - 1e-6)
        opa = jnp.where(is_child, jnp.log(half / (1.0 - half)), opa)
    else:
        # The noise is a function of the row and the child: the same as that of `plan_refinement`.
        kb = jax.random.bits(rng_key, (2,), dtype=jnp.uint32)
        child_id = (slot >= ends[2]).astype(jnp.uint32)
        noise = _split_noise_3(kb[0], kb[1], src_idx, child_id, jnp)
        offset = _quat_rotate_vec(quats[src_idx], scale * noise)
        factor = jnp.asarray(-np.log(1.6), dtype=log_scale.dtype)
        if revised_opacity:
            opa = jnp.where(is_child, _revised_split_opacity(opa), opa)
    # The rows after them get the values of `_INVISIBLE`.
    values = {
        "means": jnp.where(valid[:, None], jnp.where(is_child[:, None], mean + offset, mean), 1e12),
        "scales": jnp.where(
            valid[:, None], jnp.where(is_child[:, None], log_scale + factor, log_scale), -10.0
        ),
        "opacities": jnp.where(valid, opa, -100.0),
    }
    return PaddedChange(values, src_idx, src_idx, valid, (slot < ends[0]) & keeps_moments)


def decide_refinement(
    params: Mapping[str, Array],
    grad2d: Array,
    count: Array,
    radii: Array | None,
    n: int,
    limits: RefinementLimits,
    *,
    revised_opacity: bool,
) -> tuple[Array, Array]:
    """What happens to each row of padded arrays, and how many are duplicated, split and pruned."""
    if limits.max_gaussians is not None:
        limits = limits._replace(max_gaussians=jnp.asarray(limits.max_gaussians, dtype=jnp.int32))
    return _gpu_default_refine_code(
        params["scales"],
        params["opacities"],
        grad2d,
        count,
        radii,
        n,
        limits,
        revised_opacity=revised_opacity,
    )


def decide_fast_refinement(
    params: Mapping[str, Array],
    moments: Array,
    grad2d: Array,
    count: Array,
    n: int,
    limits: FastLimits,
) -> tuple[Array, Array]:
    """:func:`decide_refinement` for ``FastStrategy``, see :func:`plan_fast_refinement`."""
    limits = limits._replace(max_gaussians=jnp.asarray(limits.max_gaussians, dtype=jnp.int32))
    return _gpu_fast_refine_code(params["opacities"], moments, grad2d, count, n, limits)


def lay_out_refinement(
    params: Mapping[str, Array],
    code: Array,
    key: Array,
    capacity: int,
    *,
    keeps_moments: bool = True,
    revised_opacity: bool = False,
    along_axis: bool = False,
) -> PaddedChange:
    """The change after one of the two functions above, for arrays with ``capacity`` rows."""
    return _gpu_default_refine_layout(
        code,
        params["means"],
        params["scales"],
        params["quats"],
        params["opacities"],
        key,
        keeps_moments,
        next_cap=capacity,
        revised_opacity=revised_opacity,
        along_axis=along_axis,
    )
