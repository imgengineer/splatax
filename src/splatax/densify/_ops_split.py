# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Build the rows that DefaultStrategy and FastStrategy select, including split children."""

from __future__ import annotations

import functools
import math
from collections.abc import Mapping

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
    _np_quat_to_rotmat,
    _np_sigmoid,
    _quat_rotate_vec,
    _rng_key_to_u32x2_jit,
    _split_noise_3,
)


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


@functools.partial(jit, static_argnames=("next_cap", "revised_opacity", "along_axis"))
def _gpu_refine_layout(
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
        # The noise is a function of the row and the child: as in `_children`.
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
    """Map the per-row decisions of either strategy to arrays with ``capacity`` rows."""
    return _gpu_refine_layout(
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
