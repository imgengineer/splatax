# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Selective Adam update of one parameter."""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from ..backend import use_cute, use_pallas


def adam(
    param: Array,
    param_grad: Array,
    exp_avg: Array,
    exp_avg_sq: Array,
    valid: Array | None,
    lr: float,
    b1: float,
    b2: float,
    eps: float,
) -> tuple[Array, Array, Array]:
    """Functional selective Adam step (returns updated (param, exp_avg, exp_avg_sq)).

    Uses Pallas Mosaic GPU on Hopper/Blackwell (sm_90+), CuTe DSL on pre-Hopper GPUs, or pure JAX.
    """
    param = jnp.asarray(param)
    param_grad = jnp.asarray(param_grad, dtype=param.dtype)
    exp_avg = jnp.asarray(exp_avg, dtype=param.dtype)
    exp_avg_sq = jnp.asarray(exp_avg_sq, dtype=param.dtype)
    if use_pallas(param.dtype):
        from ..pallas.selective_adam import selective_adam_pallas

        return selective_adam_pallas(param, param_grad, exp_avg, exp_avg_sq, valid, lr, b1, b2, eps)
    if use_cute(param.dtype):
        from ..cute.selective_adam import selective_adam_cute

        return selective_adam_cute(param, param_grad, exp_avg, exp_avg_sq, valid, lr, b1, b2, eps)
    m_new = b1 * exp_avg + (1.0 - b1) * param_grad
    v_new = b2 * exp_avg_sq + (1.0 - b2) * (param_grad * param_grad)
    p_new = param - lr * m_new / (jnp.sqrt(v_new) + eps)
    if valid is not None:
        mask = jnp.asarray(valid, dtype=jnp.bool_).reshape((-1,) + (1,) * (param.ndim - 1))
        return (
            jnp.where(mask, p_new, param),
            jnp.where(mask, m_new, exp_avg),
            jnp.where(mask, v_new, exp_avg_sq),
        )
    return p_new, m_new, v_new
