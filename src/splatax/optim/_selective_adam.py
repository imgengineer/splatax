# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Adam that updates only the visible Gaussians."""

from __future__ import annotations

import math
from typing import Any, Literal, NamedTuple

import jax
import jax.numpy as jnp
import optax
from jax import Array

#: Storage of the moments, see :func:`selective_adam`.
MomentStorage = Literal["float32", "bfloat16", "bfloat16_row", "rmsprop_row"]


class SelectiveAdamState(NamedTuple):
    """Optimizer state of :func:`selective_adam`.

    Attributes:
        exp_avg: First moments, a pytree with the structure of the parameters.
        exp_avg_sq: Second moments, with the same structure.
        step: ``int32`` number of updates so far, at which learning-rate schedules are evaluated.
    """

    exp_avg: Any
    exp_avg_sq: Any
    step: Array


def moment_specs(
    param: Array | jax.ShapeDtypeStruct, storage: MomentStorage
) -> tuple[jax.ShapeDtypeStruct, jax.ShapeDtypeStruct]:
    """Shapes and types of the first and second moments of ``param``."""
    shape, dtype = param.shape, param.dtype
    m_dtype = jnp.bfloat16 if storage in ("bfloat16", "bfloat16_row") else dtype
    if storage in ("bfloat16_row", "rmsprop_row") and math.prod(shape[1:]) > 1:
        m_shape = (shape[0], 0) + (1,) * (len(shape) - 2) if storage == "rmsprop_row" else shape
        v_shape = (shape[0],) + (1,) * (len(shape) - 1)
        return jax.ShapeDtypeStruct(m_shape, m_dtype), jax.ShapeDtypeStruct(v_shape, dtype)
    return jax.ShapeDtypeStruct(shape, m_dtype), jax.ShapeDtypeStruct(shape, m_dtype)


def selective_adam(
    learning_rate: Any,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-15,
    *,
    moments: MomentStorage = "float32",
) -> optax.GradientTransformationExtraArgs:
    """Adam that leaves the Gaussians that no camera sees as they are.

    ``update(grads, state, params, visibility=visibility)`` takes a boolean array ``(N,)``. Rows
    where it is false get no update and keep their moments, which the zero gradients would
    otherwise shrink. There is no bias correction.

    Args:
        learning_rate: Number, Optax schedule, or a pytree of them with the structure of the
            parameters, for example ``Gaussians(means=schedule, quats=1e-3, ...)``.
        b1: Decay of the first moments.
        b2: Decay of the second moments.
        eps: Added to the square root of the second moments.
        moments: Storage of the moments. ``"bfloat16"`` halves the memory, with stochastically
            rounded second moments. ``"bfloat16_row"`` stores ``bfloat16`` first moments and one
            ``float32`` second moment per Gaussian, ``"rmsprop_row"`` only the latter. They are
            meant for the higher spherical harmonics coefficients, which :func:`optax.partition`
            can give an optimizer of their own.
    """

    def init_fn(params):
        specs = jax.tree.map(lambda p: moment_specs(p, moments), params)
        zeros = [
            jax.tree.map(lambda p, s, i=i: jnp.zeros(s[i].shape, s[i].dtype), params, specs)
            for i in range(2)
        ]
        return SelectiveAdamState(*zeros, step=jnp.zeros((), dtype=jnp.int32))

    def update_leaf(g, m, v, rate, step, mask):
        lr = rate(step) if callable(rate) else rate
        if v.shape != g.shape:
            return _selective_adam_row_v_jax(jnp.zeros_like(g), g, m, v, mask, lr, b1, b2, eps)
        m_new = b1 * m.astype(g.dtype) + (1.0 - b1) * g
        v_new = b2 * v.astype(g.dtype) + (1.0 - b2) * (g * g)
        update = -lr * m_new / (jnp.sqrt(v_new) + eps)
        if v.dtype == jnp.bfloat16 and g.dtype != jnp.bfloat16:
            m_new, v_new = m_new.astype(m.dtype), _f32_to_bf16_sr(v_new, step)
        if mask is None:
            return update, m_new, v_new
        rows = mask.reshape((-1,) + (1,) * (g.ndim - 1))
        return (
            jnp.where(rows, update, jnp.zeros_like(update)),
            jnp.where(rows, m_new, m),
            jnp.where(rows, v_new, v),
        )

    def update_fn(updates, state, params=None, *, visibility: Array | None = None, **extra_args):
        del params, extra_args
        mask = None if visibility is None else jnp.asarray(visibility, dtype=jnp.bool_)
        grads, treedef = jax.tree.flatten(updates)
        one_rate = jax.tree_util.treedef_is_leaf(jax.tree.structure(learning_rate))
        rates = [learning_rate] * len(grads) if one_rate else treedef.flatten_up_to(learning_rate)
        exp_avg = treedef.flatten_up_to(state.exp_avg)
        exp_avg_sq = treedef.flatten_up_to(state.exp_avg_sq)
        new = [
            update_leaf(g, m, v, rate, state.step, mask)
            for g, m, v, rate in zip(grads, exp_avg, exp_avg_sq, rates, strict=True)
        ]
        out, m_out, v_out = (treedef.unflatten([leaf[i] for leaf in new]) for i in range(3))
        return out, SelectiveAdamState(m_out, v_out, state.step + jnp.int32(1))

    return optax.GradientTransformationExtraArgs(init_fn, update_fn)


def _f32_to_bf16_sr(val: Array, seed: Array) -> Array:
    """Unbiased stochastic rounding from ``float32`` to ``bfloat16`` matching the Pallas fmix32 hash."""
    flat = val.astype(jnp.float32).reshape(-1)
    idx = jnp.arange(flat.size, dtype=jnp.uint32)
    h = idx ^ (jnp.asarray(seed, dtype=jnp.uint32) * jnp.uint32(0x9E3779B9))
    h = h ^ (h >> jnp.uint32(16))
    h = h * jnp.uint32(0x85EBCA6B)
    h = h ^ (h >> jnp.uint32(13))
    h = h * jnp.uint32(0xC2B2AE35)
    h = h ^ (h >> jnp.uint32(16))
    rand16 = h & jnp.uint32(0xFFFF)
    bits = jax.lax.bitcast_convert_type(flat, jnp.uint32)
    safe = (bits & jnp.uint32(0x7FFFFFFF)) < jnp.uint32(0x7F7F0000)
    rounded = jnp.where(safe, bits + rand16, bits)
    hi16 = (rounded >> jnp.uint32(16)).astype(jnp.uint16)
    return jax.lax.bitcast_convert_type(hi16, jnp.bfloat16).reshape(val.shape)


def _selective_adam_row_v_jax(
    param: Array,
    grad: Array,
    exp_avg: Array,
    exp_avg_sq_row: Array,
    visibility: Array | None,
    lr: float | Array,
    b1: float,
    b2: float,
    eps: float,
    active_elems: int | Array | None = None,
) -> tuple[Array, Array, Array]:
    """Pure-JAX SelectiveAdam with BF16 RNE (or dropped) ``m`` and per-row FP32 scalar ``v``."""
    p_f32 = param.astype(jnp.float32)
    g_f32 = grad.astype(jnp.float32)
    v_f32 = exp_avg_sq_row.astype(jnp.float32)
    drop_m = exp_avg.size == 0 and param.size > 0
    reduce_axes = tuple(range(1, g_f32.ndim))
    denom = (
        jnp.maximum(jnp.asarray(active_elems, dtype=jnp.float32), jnp.float32(1.0))
        if active_elems is not None
        else jnp.float32(max(math.prod(g_f32.shape[1:]), 1))
    )
    mean_g2 = jnp.sum(g_f32 * g_f32, axis=reduce_axes, keepdims=True) / denom
    nz_v = (mean_g2 != 0.0) | (v_f32 != 0.0)
    v_upd = jnp.where(nz_v, b2 * v_f32 + (1.0 - b2) * mean_g2, v_f32)
    inv_den = jnp.float32(1.0) / (jnp.sqrt(v_upd) + jnp.float32(eps))
    if drop_m:
        nz_m = g_f32 != 0.0
        p_upd = p_f32 - jnp.asarray(lr, dtype=jnp.float32) * g_f32 * inv_den
        if visibility is not None:
            vis_mask = jnp.asarray(visibility, dtype=jnp.bool_).reshape(
                (-1,) + (1,) * (g_f32.ndim - 1)
            )
            upd_m_mask = vis_mask & nz_m
            v_out = jnp.where(vis_mask, v_upd, v_f32)
        else:
            upd_m_mask = nz_m
            v_out = v_upd
        p_out = jnp.where(upd_m_mask, p_upd, p_f32).astype(param.dtype)
        return p_out, exp_avg, v_out.astype(exp_avg_sq_row.dtype)
    m_f32 = exp_avg.astype(jnp.float32)
    nz_m = (g_f32 != 0.0) | (m_f32 != 0.0)
    m_upd = b1 * m_f32 + (1.0 - b1) * g_f32
    p_upd = p_f32 - jnp.asarray(lr, dtype=jnp.float32) * m_upd * inv_den
    if visibility is not None:
        vis_mask = jnp.asarray(visibility, dtype=jnp.bool_).reshape((-1,) + (1,) * (g_f32.ndim - 1))
        upd_m_mask = vis_mask & nz_m
        v_out = jnp.where(vis_mask, v_upd, v_f32)
    else:
        upd_m_mask = nz_m
        v_out = v_upd
    p_out = jnp.where(upd_m_mask, p_upd, p_f32).astype(param.dtype)
    m_out = jnp.where(upd_m_mask, m_upd, m_f32).astype(exp_avg.dtype)
    return p_out, m_out, v_out.astype(exp_avg_sq_row.dtype)


__all__ = ["SelectiveAdamState", "selective_adam"]
