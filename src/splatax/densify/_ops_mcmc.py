# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""MCMCStrategy relocation, multinomial sampling, growth planning, and SGLD noise ops."""

from __future__ import annotations

import functools
from collections.abc import Callable, MutableMapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from .._src.numerics import _quat_to_rotmat
from .._src.params import _unwrap_array as _unwrap
from ._ops_common import (
    _next_rng_key,
    _np_append_zeros,
    _np_duplicate_arr,
    _np_logit,
    _np_sigmoid,
    _np_zero_at,
    _pad_plan_rows,
    _put_like,
    _update_param_with_optimizer,
    _update_state_tensors,
)

DEFAULT_MCMC_OPACITY_T: float = 0.005


DEFAULT_MCMC_OPACITY_K: float = 100.0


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
    rot = _quat_to_rotmat(quats)  # [N, 3, 3]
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
