# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Relocate, add and move Gaussians as in 3DGS-MCMC."""

from __future__ import annotations

import functools
from collections.abc import Callable
from typing import Any, NamedTuple, TypeVar

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.compilation import jit
from .._src.numerics import _quat_to_rotmat
from ..gaussians import Gaussians
from ._ops_common import (
    KeySequence,
    PaddedChange,
    RowChange,
    _np_logit,
    _np_sigmoid,
    apply_change,
    find_gaussians,
    replace_gaussians,
)
from ._relocation import np_relocation_factors, relocation_factors

_Params = TypeVar("_Params")


def relocate(
    params: _Params, opt_state: Any, mask: Array, key: Array, *, min_opacity: float = 0.005
) -> tuple[_Params, Any, Array]:
    """Move each Gaussian where ``mask`` is true to one of the others.

    The others are sampled in proportion to their opacity. The copies of a Gaussian and the
    Gaussian itself get the opacity and scale of :func:`compute_relocation`. The optimizer moments
    of the original start from zero, and a moved Gaussian keeps its own.

    Args:
        params: :class:`~splatax.Gaussians`, or a pytree that contains them and other arrays with
            one row per Gaussian.
        opt_state: State of an Optax optimizer of ``params``.
        mask: Boolean array, ``(N,)``.
        key: Random key.
        min_opacity: Smallest opacity of a copy.

    Returns:
        New parameters, new optimizer state, and the former index of each Gaussian, ``(N,)``.
    """
    dead = np.flatnonzero(np.asarray(mask, dtype=np.bool_))
    if not 0 < dead.size < np.size(mask):
        return params, opt_state, jnp.arange(np.size(mask), dtype=jnp.int32)
    change = _relocation(find_gaussians(params), dead, key, min_opacity)
    return (*apply_change(params, opt_state, change), jnp.asarray(change.parents, jnp.int32))


def sample_add(
    params: _Params, opt_state: Any, n: int, key: Array, *, min_opacity: float = 0.005
) -> tuple[_Params, Any, Array]:
    """Append copies of ``n`` Gaussians, which are sampled in proportion to their opacity.

    The copies of a Gaussian and the Gaussian itself get the opacity and scale of
    :func:`compute_relocation`, and the optimizer moments of the copies start from zero.

    Args:
        params: :class:`~splatax.Gaussians`, or a pytree that contains them and other arrays with
            one row per Gaussian.
        opt_state: State of an Optax optimizer of ``params``.
        n: Number of new Gaussians.
        key: Random key.
        min_opacity: Smallest opacity of a copy.

    Returns:
        New parameters, new optimizer state, and the former index of each Gaussian, ``(N + n,)``.
    """
    change = _addition(find_gaussians(params), n, key, min_opacity)
    return (*apply_change(params, opt_state, change), jnp.asarray(change.parents, jnp.int32))


def _resample(
    logits: np.ndarray,
    log_scales: np.ndarray,
    weights: np.ndarray,
    n: int,
    key: Array,
    min_opacity: float,
) -> np.ndarray:
    """Sample ``n`` rows, and give them, in place, the opacity and scale that their copies need."""
    rows = _multinomial_sample_2level_host(weights, n, key=key)
    ratios = np.bincount(rows, minlength=weights.size)[rows] + 1
    opacities, factors = np_relocation_factors(_np_sigmoid(logits[rows]), ratios, min_opacity)
    scales = np.exp(log_scales[rows].astype(np.float32)) * factors[:, None]
    logits[rows] = _np_logit(opacities)
    log_scales[rows] = np.log(np.maximum(scales, np.float32(1e-8)))
    return rows


def _relocation(
    gaussians: Gaussians, dead: np.ndarray, key: Array, min_opacity: float
) -> RowChange:
    logits, log_scales = np.array(gaussians.logit_opacities), np.array(gaussians.log_scales)
    rows = np.arange(logits.shape[0])
    weights = _np_sigmoid(logits)
    weights[dead] = 0.0
    sampled = _resample(logits, log_scales, weights, dead.size, key, min_opacity)
    logits[dead], log_scales[dead] = logits[sampled], log_scales[sampled]
    parents = rows.copy()
    parents[dead] = sampled
    new_moments = np.zeros(rows.size, dtype=np.bool_)
    new_moments[sampled] = True
    values = {"logit_opacities": logits, "log_scales": log_scales}
    return RowChange(parents, values, rows, new_moments)


def _addition(gaussians: Gaussians, n: int, key: Array, min_opacity: float) -> RowChange:
    logits, log_scales = np.array(gaussians.logit_opacities), np.array(gaussians.log_scales)
    num = logits.shape[0]
    sampled = _resample(logits, log_scales, _np_sigmoid(logits), n, key, min_opacity)
    parents = np.concatenate([np.arange(num), sampled])
    values = {"logit_opacities": logits[parents], "log_scales": log_scales[parents]}
    return RowChange(parents, values, parents, np.arange(parents.size) >= num)


def plan_mcmc_refinement(
    gaussians: Gaussians, keys: KeySequence, *, cap_max: int, min_opacity: float
) -> RowChange | None:
    """Relocate the transparent Gaussians, and add 5 % of new ones up to ``cap_max``, with NumPy.

    ``None`` if nothing changes.
    """
    change = None
    opacities = _np_sigmoid(np.asarray(gaussians.logit_opacities))
    n = opacities.shape[0]
    dead = np.flatnonzero(opacities <= min_opacity)
    if 0 < dead.size < n:
        change = _relocation(gaussians, dead, keys.next(), min_opacity)
        gaussians = gaussians.replace(**change.values)
    n_add = num_new_gaussians(n, cap_max)
    if n_add > 0:
        added = _addition(gaussians, n_add, keys.next(), min_opacity)
        if change is not None:
            added = RowChange(
                change.parents[added.parents],
                added.values,
                change.moment_rows[added.moment_rows],
                change.new_moments[added.moment_rows] | added.new_moments,
            )
        change = added
    return change


def num_new_gaussians(n: int, cap_max: int) -> int:
    """How many Gaussians a refinement adds to ``n``: 5 %, up to ``cap_max`` in total."""
    return max(0, min(int(cap_max), int(1.05 * n)) - n)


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
    """The samples that the device functions below draw, with sizes padded to powers of two."""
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


@jit
def _gpu_mcmc_dead_counts(opacities: Array, n: Array, min_opacity: Array) -> Array:
    """Return ``[n_dead, n_alive]`` on device (8B D2H)."""
    active = jnp.arange(opacities.shape[0], dtype=jnp.int32) < n
    is_dead = active & (jax.nn.sigmoid(opacities) <= min_opacity)
    n_dead = jnp.sum(is_dead, dtype=jnp.int32)
    return jnp.stack([n_dead, n - n_dead])


def _resampled(
    scales: Array, activated: Array, sampled: Array, min_opacity: Array
) -> tuple[Array, Array]:
    """Log-scales and opacity logits that the rows ``sampled``, with repetitions, share."""
    cap = scales.shape[0]
    counts = jnp.zeros((cap,), dtype=jnp.int32).at[sampled].add(1, mode="drop")
    ratios = counts.at[sampled].get(mode="clip") + 1
    new_opacities, factors = relocation_factors(
        activated.at[sampled].get(mode="clip"), ratios, min_opacity
    )
    new_opacities = jnp.clip(new_opacities, jnp.float32(1e-6), jnp.float32(1.0 - 1e-6))
    logits = jnp.log(new_opacities / (1.0 - new_opacities))
    new_scales = jnp.exp(scales.at[sampled].get(mode="clip")) * factors[:, None]
    return jnp.log(jnp.maximum(new_scales, 1e-8)), logits


def _relocated(
    scales: Array,
    opacities: Array,
    n: Array,
    min_opacity: Array,
    rng_key: Array,
    *,
    k_reloc: int,
) -> tuple[Array, Array, Array, Array]:
    """Relocate the dead rows. Returns the new scales and opacities, the dead and the sampled rows."""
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
    sampled_raw = _gpu_multinomial_sample_2level(
        jnp.where(active & ~is_dead, act, jnp.float32(0.0)), k_reloc, rng_key, n
    )
    sampled_idx = jnp.where(dead_idx < cap, sampled_raw, cap)
    new_scales, new_opas = _resampled(scales, act, sampled_idx, min_opacity)
    for rows in (sampled_idx, dead_idx):
        scales = scales.at[rows].set(new_scales, mode="drop")
        opacities = opacities.at[rows].set(new_opas, mode="drop")
    return scales, opacities, dead_idx, sampled_idx


def _added(
    scales: Array,
    opacities: Array,
    n: Array,
    n_add: Array,
    min_opacity: Array,
    rng_key: Array,
    *,
    k_add: int,
) -> tuple[Array, Array, Array, Array, Array]:
    """Sample the originals of new rows. Returns the new scales and opacities of the old rows, the
    sampled rows, and the scales and opacities of the new rows."""
    cap = scales.shape[0]
    active = jnp.arange(cap, dtype=jnp.int32) < n
    act = jax.nn.sigmoid(opacities)
    sampled_raw = _gpu_multinomial_sample_2level(
        jnp.where(active, act, jnp.float32(0.0)), k_add, rng_key, n
    )
    sampled_idx = jnp.where(jnp.arange(k_add, dtype=jnp.int32) < n_add, sampled_raw, cap)
    new_scales, new_opas = _resampled(scales, act, sampled_idx, min_opacity)
    scales = scales.at[sampled_idx].set(new_scales, mode="drop")
    opacities = opacities.at[sampled_idx].set(new_opas, mode="drop")
    return scales, opacities, sampled_idx, new_scales, new_opas


_gpu_mcmc_reloc_inplace = jit(_relocated, static_argnames=("k_reloc",), donate_argnums=(0, 1))


@functools.partial(jit, static_argnames=("k_add",), donate_argnums=(0, 1))
def _gpu_mcmc_add_inplace(
    scales: Array,
    opacities: Array,
    n: Array,
    n_add: Array,
    min_opacity: Array,
    rng_key: Array,
    *,
    k_add: int,
) -> tuple[Array, Array, Array, Array]:
    """Add rows. Returns the new scales and opacities, the new rows and the sampled ones."""
    cap = scales.shape[0]
    scales, opacities, sampled_idx, new_scales, new_opas = _added(
        scales, opacities, n, n_add, min_opacity, rng_key, k_add=k_add
    )
    slot = jnp.arange(k_add, dtype=jnp.int32)
    new_idx = jnp.where(slot < n_add, n + slot, cap)
    scales = scales.at[new_idx].set(new_scales, mode="drop")
    opacities = opacities.at[new_idx].set(new_opas, mode="drop")
    return scales, opacities, new_idx, sampled_idx


@functools.partial(jit, static_argnames=("k_reloc", "k_add", "next_cap"))
def _gpu_mcmc_plan_grow(
    scales: Array,
    opacities: Array,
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
    """Relocate and add rows, and lay the result out in ``next_cap`` rows."""
    cap = scales.shape[0]
    src_idx = jnp.arange(cap, dtype=jnp.int32)
    keep_mom = jnp.ones((cap,), dtype=jnp.bool_)
    if k_reloc > 0:
        scales, opacities, dead_idx, sampled_idx = _relocated(
            scales, opacities, n, min_opacity, reloc_rng_key, k_reloc=k_reloc
        )
        src_idx = src_idx.at[dead_idx].set(sampled_idx, mode="drop")
        keep_mom = keep_mom.at[sampled_idx].set(False, mode="drop")
    added = jnp.array([cap], dtype=jnp.int32)
    if k_add > 0:
        scales, opacities, added, _, _ = _added(
            scales, opacities, n, n_add, min_opacity, add_rng_key, k_add=k_add
        )

    slot = jnp.arange(next_cap, dtype=jnp.int32)
    valid = slot < n + n_add
    row = added[jnp.clip(slot - n, 0, added.shape[0] - 1)]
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


class InPlaceChange(NamedTuple):
    """Rows to overwrite in arrays that keep their capacity; rows beyond the capacity are ignored.

    Attributes:
        values: New arrays of the parameters that are more than copies.
        relocated: Rows that become copies of others, or ``None``, and
        relocated_from: the rows that they become copies of. The moments of the latter restart.
        added: New rows, or ``None``, whose moments start from zero, and
        added_from: the rows that they are copies of.
    """

    values: dict[str, Array]
    relocated: Array | None = None
    relocated_from: Array | None = None
    added: Array | None = None
    added_from: Array | None = None


def plan_mcmc_refinement_on_device(
    scales: Array,
    opacities: Array,
    n: int,
    capacity: Callable[[int], int],
    keys: KeySequence,
    *,
    cap_max: int,
    min_opacity: float,
) -> tuple[PaddedChange | InPlaceChange | None, int]:
    """:func:`plan_mcmc_refinement` for arrays that are padded to a capacity.

    Donates ``scales`` and ``opacities`` if the capacity stays the same. Returns ``None`` if nothing
    changes, and the new number of Gaussians.
    """
    n_dead, n_alive = np.asarray(_gpu_mcmc_dead_counts(opacities, n, min_opacity)).tolist()
    n_reloc = n_dead if n_alive > 0 else 0
    n_new = n + num_new_gaussians(n, cap_max)
    change = _planned(scales, opacities, n, n_reloc, n_new, capacity(n_new), keys, min_opacity)
    return change, n_new


def compile_mcmc_plan(
    scales: Array,
    opacities: Array,
    n: int,
    capacity: int,
    keys: KeySequence,
    *,
    cap_max: int,
    min_opacity: float,
) -> PaddedChange | InPlaceChange | None:
    """Compile :func:`plan_mcmc_refinement_on_device` for a new capacity, in ``compile_soon``."""
    _gpu_mcmc_dead_counts(opacities, n, min_opacity)
    n_new = n + num_new_gaussians(n, cap_max)
    return _planned(scales, opacities, n, 1, n_new, capacity, keys, min_opacity)


def _planned(
    scales: Array,
    opacities: Array,
    n: int,
    n_reloc: int,
    n_new: int,
    next_cap: int,
    keys: KeySequence,
    min_opacity: float,
) -> PaddedChange | InPlaceChange | None:
    n_add = n_new - n
    k_reloc, k_add = _pad_mcmc_k(n_reloc), _pad_mcmc_k(n_add)
    if next_cap != scales.shape[0]:
        unused = jax.random.key(0)
        scales, opacities, *rows = _gpu_mcmc_plan_grow(
            scales,
            opacities,
            n,
            n_add,
            min_opacity,
            keys.next() if n_reloc > 0 else unused,
            keys.next() if n_add > 0 else unused,
            k_reloc=k_reloc,
            k_add=k_add,
            next_cap=next_cap,
        )
        return PaddedChange({"scales": scales, "opacities": opacities}, *rows)

    change = None
    if n_reloc > 0:
        scales, opacities, dead, sampled = _gpu_mcmc_reloc_inplace(
            scales, opacities, n, min_opacity, keys.next(), k_reloc=k_reloc
        )
        change = InPlaceChange({"scales": scales, "opacities": opacities}, dead, sampled)
    if n_add > 0:
        scales, opacities, new, sampled = _gpu_mcmc_add_inplace(
            scales, opacities, n, n_add, min_opacity, keys.next(), k_add=k_add
        )
        values = {"scales": scales, "opacities": opacities}
        change = (change or InPlaceChange(values))._replace(
            values=values, added=new, added_from=sampled
        )
    return change


@functools.partial(jit, donate_argnums=(0,))
def _gpu_scatter_copy_inplace(arr: Array, dst_idx: Array, src_idx: Array) -> Array:
    """In-place sparse row copy ``arr[dst_idx] = arr[src_idx]`` (out-of-bounds dropped)."""
    return arr.at[dst_idx].set(arr.at[src_idx].get(mode="clip"), mode="drop")


@functools.partial(jit, donate_argnums=(0,))
def _gpu_scatter_zero_inplace(arr: Array, dst_idx: Array) -> Array:
    """In-place sparse row zeroing ``arr[dst_idx] = 0`` (out-of-bounds dropped)."""
    return arr.at[dst_idx].set(jnp.zeros((), dtype=arr.dtype), mode="drop")


def _gpu_mcmc_inplace_param(arr: Array, change: InPlaceChange) -> Array:
    """Overwrite the rows of a parameter. Donates ``arr``."""
    if change.relocated is not None:
        arr = _gpu_scatter_copy_inplace(arr, change.relocated, change.relocated_from)
    if change.added is not None:
        arr = _gpu_scatter_copy_inplace(arr, change.added, change.added_from)
    return arr


def _gpu_mcmc_inplace_moment(arr: Array, change: InPlaceChange) -> Array:
    """Restart the moments of the resampled and the new rows. Donates ``arr``."""
    if arr.size == 0:
        return arr
    if change.relocated_from is not None:
        arr = _gpu_scatter_zero_inplace(arr, change.relocated_from)
    if change.added is not None:
        arr = _gpu_scatter_zero_inplace(arr, change.added)
    return arr


def add_noise(
    params: _Params, key: Array, scale: float | Array, *, t: float = 0.005, k: float = 100.0
) -> _Params:
    """Move the centers of transparent Gaussians at random, the exploration noise of 3DGS-MCMC.

    Each center moves by a normally distributed vector times the covariance matrix of its Gaussian
    and ``scale``. The opacity reduces this step, by half at ``t``. Works inside ``jax.jit``.

    Args:
        params: :class:`~splatax.Gaussians`, or a pytree that contains them.
        key: Random key.
        scale: Factor of the noise.
        t: Opacity at which the noise has half its strength.
        k: How fast the noise fades out around ``t``.

    Returns:
        New parameters.
    """
    gaussians = find_gaussians(params)
    means = _inject_noise_means(
        gaussians.means,
        gaussians.log_scales,
        gaussians.quats,
        gaussians.logit_opacities,
        key,
        scale,
        t=t,
        k=k,
    )
    return replace_gaussians(params, means=means)


def _inject_noise_means(
    means: Array,
    log_scales: Array,
    quats: Array,
    opacities_logit: Array,
    rng_key: Array,
    noise_scale: float | Array,
    *,
    t: float,
    k: float,
    active_mask: Array | None = None,
) -> Array:
    """Compute MCMC SGLD covariance-scaled noisy means without materializing `[N, 3, 3]` covar."""
    opas = jax.nn.sigmoid(opacities_logit)
    scales = jnp.exp(log_scales)
    rot = _quat_to_rotmat(quats)  # [N, 3, 3]
    w = jax.nn.sigmoid(-float(k) * (opas - float(t))) * jnp.asarray(noise_scale, dtype=means.dtype)
    eps = jax.random.normal(rng_key, means.shape, dtype=means.dtype)
    # Sigma @ (w * eps) = R @ diag(s^2) @ R^T @ (w * eps)
    v_local = jnp.einsum("nji,nj->ni", rot, w[:, None] * eps)
    delta = jnp.einsum("nij,nj->ni", rot, (scales * scales) * v_local)
    if active_mask is not None:
        delta = jnp.where(active_mask[:, None], delta, jnp.zeros((), dtype=means.dtype))
    return means + delta


@functools.partial(jit, static_argnames=("t", "k"))
def _inject_noise_means_bucket_jit(
    means: Array,
    log_scales: Array,
    quats: Array,
    opacities_logit: Array,
    rng_key: Array,
    noise_scale: Array,
    n_active: Array,
    *,
    t: float,
    k: float,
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
