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

from .._src.numerics import _f32_to_bf16_sr, pack_moments, unpack_moments

#: Storage of the moments, see :func:`selective_adam`.
MomentStorage = Literal["float32", "bfloat16", "packed", "rmsprop_row"]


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
    empty = jax.ShapeDtypeStruct((shape[0], 0) + (1,) * (len(shape) - 2), dtype)
    if storage == "packed":  # The second array holds both moments.
        return empty, jax.ShapeDtypeStruct(shape, jnp.uint16)
    if storage == "rmsprop_row" and math.prod(shape[1:]) > 1:
        return empty, jax.ShapeDtypeStruct((shape[0],) + (1,) * (len(shape) - 1), dtype)
    moments = jax.ShapeDtypeStruct(shape, jnp.bfloat16 if storage == "bfloat16" else dtype)
    return moments, moments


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
            rounded second moments. ``"packed"`` halves it again: ``exp_avg_sq`` holds both moments
            as one ``uint16``, also stochastically rounded. It is meant for small learning rates and
            for gradients of about ``1e-12`` to ``1e-3``. ``"rmsprop_row"`` stores only one second
            moment per Gaussian. The last two are meant for the higher spherical harmonics
            coefficients, which :func:`optax.partition` can give an optimizer of their own.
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
            update, v_new = _rmsprop_row(jnp.zeros_like(g), g, v, mask, lr, b2, eps)
            return update, m, v_new
        is_packed = v.dtype == jnp.uint16
        m_old, v_old = unpack_moments(v) if is_packed else (m, v)
        m_new = b1 * m_old.astype(g.dtype) + (1.0 - b1) * g
        v_new = b2 * v_old.astype(g.dtype) + (1.0 - b2) * (g * g)
        update = -lr * m_new / (jnp.sqrt(v_new) + eps)
        if is_packed:
            m_new, v_new = m, pack_moments(*(x.astype(jnp.float32) for x in (m_new, v_new)), step)
        elif v.dtype == jnp.bfloat16 and g.dtype != jnp.bfloat16:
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


def _rmsprop_row(
    param: Array,
    grad: Array,
    exp_avg_sq: Array,
    visibility: Array | None,
    lr: float | Array,
    b2: float,
    eps: float,
    num_active: int | None = None,
) -> tuple[Array, Array]:
    """Parameters and second moments ``(N, 1, ...)`` after an update without first moments.

    The second moment of a row follows the mean square of the gradients of its ``num_active``
    trained elements, by default all of them.
    """
    if num_active is None:
        num_active = max(math.prod(grad.shape[1:]), 1)
    squares = jnp.sum(grad * grad, axis=tuple(range(1, grad.ndim)), keepdims=True) / num_active
    v_new = b2 * exp_avg_sq + (1.0 - b2) * squares
    p_new = param - lr * grad / (jnp.sqrt(v_new) + eps)
    if visibility is None:
        return p_new, v_new
    rows = visibility.reshape((-1,) + (1,) * (grad.ndim - 1))
    return jnp.where(rows, p_new, param), jnp.where(rows, v_new, exp_avg_sq)


__all__ = ["SelectiveAdamState", "selective_adam"]
