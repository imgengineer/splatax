# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Row selection for DefaultStrategy, and the standalone duplicate and split operations."""

from __future__ import annotations

import functools
from collections.abc import Mapping
from typing import Any, NamedTuple, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.compilation import jit
from ..gaussians import Gaussians
from ._ops_common import (
    RowChange,
    _np_max_scale,
    _np_sigmoid,
    apply_change,
    find_gaussians,
)
from ._ops_split import (
    _REFINE_DUPLICATE,
    _REFINE_PRUNE,
    _REFINE_PRUNE_CHILD,
    _REFINE_SPLIT,
    _change,
    _children,
    _revised_split_opacity,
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
