# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Row selection for FastStrategy on the host and on padded device arrays."""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.compilation import jit
from ..gaussians import Gaussians
from ._ops_common import RowChange, _np_sigmoid
from ._ops_split import (
    _HALF_OPACITY,
    _REFINE_PRUNE,
    _REFINE_SPLIT,
    _change,
    _halves_along_axis,
)

PruneMetric = Literal["opacity", "importance"]


class FastLimits(NamedTuple):
    """Thresholds of one refinement with ``FastStrategy``."""

    grow_grad2d: float
    prune_opa: float
    num_pruned: int
    max_gaussians: int | Array
    final_metric: PruneMetric | None = None


def _lowest_scores(scores: Any, k: Any, xp: Any) -> Any:
    """Select the k lowest finite scores, breaking ties in row order on either backend."""
    index = xp.maximum(k - 1, 0)
    cutoff = np.partition(scores, index)[index] if xp is np else xp.sort(scores)[index]
    below = scores < cutoff
    tied = scores == cutoff
    remaining = k - xp.sum(below, dtype=xp.int32)
    return xp.isfinite(scores) & (below | (tied & (xp.cumsum(tied, dtype=xp.int32) <= remaining)))


def _logit_threshold(opacity: float) -> float:
    """Compare in the stored space so a row exactly at the threshold survives on either backend."""
    if opacity == 0.0:
        return -math.inf
    if opacity == 1.0:
        return math.inf
    return math.log(opacity / (1.0 - opacity))


def _rank_final_prune(alpha: Any, moments: Any, active: Any, pruned: Any, xp: Any) -> Any:
    """Keep the opacity-based budget but protect faint Gaussians that affect the loss.

    v/(1-alpha)^2 estimates the squared gradient in log opacity, as for periodic pruning.
    Weighting it by alpha^2 favors retaining opaque Gaussians. Without usable moments,
    fall back to the opacity mask. The caller handles the case of no survivors.
    """
    weight = alpha / xp.maximum(1.0 - alpha, 1e-5)
    scores = moments.astype(xp.float32) * weight**2
    k = xp.sum(pruned, dtype=xp.int32)
    ranked = _lowest_scores(xp.where(active, scores, xp.inf), k, xp)
    usable = xp.any(active & (scores > 0)) & xp.all(~active | xp.isfinite(scores))
    return xp.where(usable, ranked, pruned)


def plan_fast_refinement(
    gaussians: Gaussians, moments: Array | None, grad2d: Array, count: Array, limits: FastLimits
) -> RowChange | None:
    """Choose with NumPy what ``FastStrategy`` splits and prunes. ``None`` if nothing changes.

    ``moments`` holds the second moments of the opacity logits, ``(N,)``. They can be
    omitted for a final prune based on opacity alone.
    """
    logits = np.asarray(gaussians.logit_opacities)
    n = logits.shape[0]
    if n == 0:
        return None
    if limits.final_metric is not None:
        is_pruned = logits < _logit_threshold(limits.prune_opa)
        if limits.final_metric == "importance":
            assert moments is not None
            is_pruned = _rank_final_prune(
                _np_sigmoid(logits), np.asarray(moments), np.ones(n, dtype=bool), is_pruned, np
            )
        if is_pruned.all():
            is_pruned[logits.argmax()] = False
        kept = np.flatnonzero(~is_pruned)
        if kept.size == n:
            return None
        return RowChange(kept, {}, kept, np.zeros(kept.size, dtype=bool))
    opacities = _np_sigmoid(logits)
    is_pruned = opacities < limits.prune_opa
    if is_pruned.all():
        is_pruned[logits.argmax()] = False
    grads = np.asarray(grad2d) / np.maximum(np.asarray(count), np.float32(1.0))
    is_split = (grads > limits.grow_grad2d) & (_HALF_OPACITY * opacities >= limits.prune_opa)
    if limits.num_pruned > 0:
        assert moments is not None
        effects = np.full(n, np.inf, dtype=np.float32)
        np.divide(
            np.asarray(moments, dtype=np.float32),
            (1.0 - opacities) ** 2,
            where=~is_pruned & ~is_split & (opacities < 1.0),
            out=effects,
        )
        k = min(limits.num_pruned, n - np.count_nonzero(is_pruned) - 1)
        is_pruned |= _lowest_scores(effects, k, np)
    room = max(int(limits.max_gaussians) - int(np.count_nonzero(~is_pruned)), 0)
    if np.count_nonzero(is_split) > room:
        is_split = _lowest_scores(np.where(is_split, -grads, np.inf), room, np)

    kept, parents = np.flatnonzero(~is_split & ~is_pruned), np.flatnonzero(is_split)
    if kept.size == n:
        return None
    none = np.zeros(0, dtype=np.int64)
    children = _halves_along_axis(gaussians, parents)
    change = _change(gaussians, kept, none, parents, np.arange(parents.size), children)
    if limits.num_pruned > 0:
        change = change._replace(new_moments=np.ones_like(change.new_moments))
    return change


def _keep_one(mask: Array, active: Array, logits: Array) -> Array:
    """Keep the most opaque active row if the mask would remove all of them."""
    return jax.lax.cond(
        jnp.any(active & ~mask),
        lambda: mask,
        lambda: mask.at[jnp.argmax(jnp.where(active, logits, -jnp.inf))].set(False),
    )


@jit
def _gpu_fast_refine_code(
    opacities: Array, moments: Array, grad2d: Array, count: Array, n: Array, limits: FastLimits
) -> tuple[Array, Array]:
    """Choose which active rows to split or remove in a padded array."""
    cap = opacities.shape[0]
    active = jnp.arange(cap, dtype=jnp.int32) < n
    alpha = jax.nn.sigmoid(opacities.astype(jnp.float32))
    grad_avg = grad2d / jnp.maximum(count, 1.0)
    is_pruned = _keep_one(active & (alpha < limits.prune_opa), active, opacities)
    is_split = active & (grad_avg > limits.grow_grad2d)
    is_split = is_split & (_HALF_OPACITY * alpha >= limits.prune_opa)

    def with_least_effect(is_pruned: Array) -> Array:
        eligible = active & ~is_split & ~is_pruned & (alpha < 1.0)
        effects = moments.astype(jnp.float32) / jnp.where(eligible, (1.0 - alpha) ** 2, 1.0)
        k = jnp.minimum(limits.num_pruned, n - jnp.sum(is_pruned, dtype=jnp.int32) - 1)
        return is_pruned | _lowest_scores(jnp.where(eligible, effects, jnp.inf), k, jnp)

    is_pruned = jax.lax.cond(limits.num_pruned > 0, with_least_effect, lambda x: x, is_pruned)

    def within_limit(is_split: Array) -> Array:
        return _lowest_scores(jnp.where(is_split, -grad_avg, jnp.inf), room, jnp)

    room = limits.max_gaussians - jnp.sum(active & ~is_pruned, dtype=jnp.int32)
    room = jnp.maximum(room, 0)
    is_too_many = jnp.sum(is_split, dtype=jnp.int32) > room
    is_split = jax.lax.cond(is_too_many, within_limit, lambda x: x, is_split)
    code = is_split * _REFINE_SPLIT + (is_pruned | ~active) * _REFINE_PRUNE
    counts = [jnp.sum(x, dtype=jnp.int32) for x in (is_split, is_pruned)]
    return code.astype(jnp.uint8), jnp.stack([jnp.zeros_like(counts[0]), *counts])


@jit
def _final_prune_code(
    logits: Array, moments: Array | None, n: Array, logit_threshold: float
) -> tuple[Array, Array]:
    """Keep the surviving rows in order, ignoring padding and any old gradient statistics."""
    active = jnp.arange(logits.size) < n
    pruned = active & (logits < logit_threshold)
    if moments is not None:
        pruned = _rank_final_prune(jax.nn.sigmoid(logits), moments, active, pruned, jnp)
    pruned = _keep_one(pruned, active, logits)
    removed = jnp.sum(pruned, dtype=jnp.int32)
    code = (pruned | ~active) * _REFINE_PRUNE
    return code.astype(jnp.uint8), jnp.array([0, 0, removed])


def decide_fast_refinement(
    params: Mapping[str, Array],
    moments: Array,
    grad2d: Array,
    count: Array,
    n: int,
    limits: FastLimits,
) -> tuple[Array, Array]:
    """Device counterpart of :func:`plan_fast_refinement`, with fixed output shapes."""
    if limits.final_metric is not None:
        score_moments = moments if limits.final_metric == "importance" else None
        cutoff = _logit_threshold(limits.prune_opa)
        return _final_prune_code(params["opacities"], score_moments, n, cutoff)
    limits = limits._replace(max_gaussians=jnp.asarray(limits.max_gaussians, dtype=jnp.int32))
    return _gpu_fast_refine_code(params["opacities"], moments, grad2d, count, n, limits)
