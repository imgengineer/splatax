# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""SelectiveAdam matching gsplat.optimizers.SelectiveAdam (Optax + Flax NNX + CuTe)."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax import Array

from .._ops import _use_pallas, adam as _selective_adam_op

# Called eagerly, the Pallas kernel is traced, lowered and compiled again on every call; jitted,
# it compiles once per shape. The CuTe and pure JAX paths do not recompile and stay eager, also
# because the jitted pure JAX update rounds differently on XLA:CPU.
_selective_adam_op_jit = jax.jit(_selective_adam_op, static_argnames=("b1", "b2", "eps"))


class SelectiveAdamState(NamedTuple):
    """Optimizer state of the Optax transformation returned by :func:`~splatax.selective_adam`.

    Attributes:
        exp_avg: First-moment estimates, a pytree with the structure of the parameters.
        exp_avg_sq: Second-moment estimates, with the same structure as ``exp_avg``.
        step: Scalar ``int32`` count of the updates applied so far; a learning-rate schedule
            is evaluated at this value.
    """

    exp_avg: Any
    exp_avg_sq: Any
    step: Array


def selective_adam(
    learning_rate: float | optax.Schedule,
    b1: float = 0.9,
    b2: float = 0.999,
    eps: float = 1e-15,
) -> optax.GradientTransformationExtraArgs:
    """Optax GradientTransformationExtraArgs implementing gsplat's SelectiveAdam.

    No bias correction, no weight decay; rows where ``visibility[i]`` is False
    keep their parameters and moments unchanged.
    """

    def init_fn(params):
        return SelectiveAdamState(
            exp_avg=jax.tree.map(jnp.zeros_like, params),
            exp_avg_sq=jax.tree.map(jnp.zeros_like, params),
            step=jnp.zeros((), dtype=jnp.int32),
        )

    def update_fn(updates, state, params=None, *, visibility: Array | None = None):
        del params
        lr = learning_rate(state.step) if callable(learning_rate) else learning_rate
        vis_mask = None if visibility is None else jnp.asarray(visibility, dtype=jnp.bool_)

        def _step_leaf(g, m, v):
            m_new = b1 * m + (1.0 - b1) * g
            v_new = b2 * v + (1.0 - b2) * (g * g)
            upd = -lr * m_new / (jnp.sqrt(v_new) + eps)
            if vis_mask is not None:
                mask = vis_mask.reshape((-1,) + (1,) * (g.ndim - 1))
                return (
                    jnp.where(mask, upd, jnp.zeros_like(upd)),
                    jnp.where(mask, m_new, m),
                    jnp.where(mask, v_new, v),
                )
            return upd, m_new, v_new

        leaves_g, treedef = jax.tree.flatten(updates)
        leaves_m = treedef.flatten_up_to(state.exp_avg)
        leaves_v = treedef.flatten_up_to(state.exp_avg_sq)
        out_u, out_m, out_v = [], [], []
        for g, m, v in zip(leaves_g, leaves_m, leaves_v, strict=True):
            u_i, m_i, v_i = _step_leaf(g, m, v)
            out_u.append(u_i)
            out_m.append(m_i)
            out_v.append(v_i)
        return (
            treedef.unflatten(out_u),
            SelectiveAdamState(
                exp_avg=treedef.unflatten(out_m),
                exp_avg_sq=treedef.unflatten(out_v),
                step=state.step + jnp.int32(1),
            ),
        )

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
    sr_seed: Array | None = None,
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

    def _finish_p(upd_mask: Array, p_upd: Array) -> Array:
        if param.dtype == jnp.bfloat16 and sr_seed is not None:
            return jnp.where(upd_mask, _f32_to_bf16_sr(p_upd, sr_seed), param)
        return jnp.where(upd_mask, p_upd, p_f32).astype(param.dtype)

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
        p_out = _finish_p(upd_m_mask, p_upd)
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
    p_out = _finish_p(upd_m_mask, p_upd)
    m_out = jnp.where(upd_m_mask, m_upd, m_f32).astype(exp_avg.dtype)
    return p_out, m_out, v_out.astype(exp_avg_sq_row.dtype)


class SelectiveAdam:
    """Stateful SelectiveAdam matching gsplat's SelectiveAdam(params, eps, betas) API.

    Works seamlessly with Flax ``nnx.Param`` objects or raw ``jax.Array`` dicts
    and pairs directly with ``DefaultStrategy`` and ``MCMCStrategy`` state mutations.
    """

    def __init__(
        self,
        params: Iterable[Any],
        eps: float = 1e-15,
        betas: tuple[float, float] = (0.9, 0.999),
        lr: float = 1e-3,
        moment_dtype: Any | None = None,
        row_second_moment: bool = False,
        drop_first_moment: bool = False,
    ) -> None:
        """Initialize SelectiveAdam optimizer with optional compressed ``moment_dtype``."""
        self.eps = float(eps)
        self.betas = (float(betas[0]), float(betas[1]))
        self.moment_dtype = None if moment_dtype is None else jnp.dtype(moment_dtype)
        self.row_second_moment = bool(row_second_moment)
        self.drop_first_moment = bool(drop_first_moment)
        self.param_groups: list[dict[str, Any]] = []
        self.state: dict[int, dict[str, Array]] = {}

        entries = list(params)
        if entries and isinstance(entries[0], dict):
            for group in entries:
                p_list = list(group["params"])
                if len(p_list) != 1:
                    raise ValueError("SelectiveAdam requires exactly one parameter per param_group")
                self.param_groups.append(
                    {
                        "params": p_list,
                        "lr": float(group.get("lr", lr)),
                        "eps": float(group.get("eps", self.eps)),
                        "betas": tuple(group.get("betas", self.betas)),
                        "name": group.get("name"),
                    }
                )
        else:
            if len(entries) != 1:
                raise ValueError("SelectiveAdam requires exactly one parameter per param_group")
            self.param_groups.append(
                {
                    "params": entries,
                    "lr": float(lr),
                    "eps": self.eps,
                    "betas": self.betas,
                    "name": None,
                }
            )

    @staticmethod
    def _param_key(p: Any) -> int:
        return id(p)

    @staticmethod
    def _get_value(p: Any) -> Array:
        return p.get_value() if isinstance(p, nnx.Variable) else jnp.asarray(p)

    @staticmethod
    def _set_value(p: Any, val: Array) -> Any:
        if isinstance(p, nnx.Variable):
            p.set_value(val)
            return p
        return val

    def _ensure_state(self, p: Any, val: Array) -> dict[str, Array]:
        key = self._param_key(p)
        st = self.state.get(key)
        if st is None:
            m_dtype = self.moment_dtype if self.moment_dtype is not None else val.dtype
            use_row_v = self.row_second_moment and val.ndim > 1 and math.prod(val.shape[1:]) > 1
            use_drop_m = use_row_v and self.drop_first_moment
            m_shape = (val.shape[0], 0) + (1,) * (val.ndim - 2) if use_drop_m else val.shape
            v_shape = (val.shape[0],) + (1,) * (val.ndim - 1) if use_row_v else val.shape
            v_dtype = jnp.float32 if use_row_v else m_dtype
            st = {
                "step": jnp.zeros((), dtype=jnp.float32),
                "exp_avg": jnp.zeros(m_shape, dtype=val.dtype if use_drop_m else m_dtype),
                "exp_avg_sq": jnp.zeros(v_shape, dtype=v_dtype),
            }
            self.state[key] = st
        return st

    def step(
        self,
        visibility: Array | None = None,
        grads: Array | None = None,
    ) -> Array | None:
        """Apply one SelectiveAdam step using CuTe kernel on GPU or pure JAX on CPU.

        When ``grads`` is omitted, reads ``param.grad`` if attached (PyTorch-style).
        Mutates ``nnx.Param`` in-place and returns the updated array.
        """
        updated_val = None
        for group in self.param_groups:
            assert len(group["params"]) == 1
            p = group["params"][0]
            g = grads if grads is not None else getattr(p, "grad", None)
            if g is None:
                continue
            val = self._get_value(p)
            st = self._ensure_state(p, val)
            b1, b2 = group["betas"]
            compute_dtype = jnp.float32 if val.dtype == jnp.bfloat16 else val.dtype
            adam_op = _selective_adam_op_jit if _use_pallas(compute_dtype) else _selective_adam_op
            m_cur = st["exp_avg"]
            v_cur = st["exp_avg_sq"]
            is_row_v = (
                v_cur.ndim == val.ndim
                and val.ndim > 1
                and math.prod(v_cur.shape[1:]) == 1
                and math.prod(val.shape[1:]) > 1
            )
            step_i32 = st["step"].astype(jnp.int32)
            p_sr_seed = (
                jax.lax.bitcast_convert_type(
                    step_i32.astype(jnp.uint32) ^ jnp.uint32(0x517CC1B7), jnp.int32
                )
                if val.dtype == jnp.bfloat16
                else None
            )
            if is_row_v:
                p_new, m_new, v_new = _selective_adam_row_v_jax(
                    val,
                    g,
                    m_cur,
                    v_cur,
                    visibility,
                    float(group["lr"]),
                    float(b1),
                    float(b2),
                    float(group["eps"]),
                    sr_seed=p_sr_seed,
                )
            else:
                p_arg = val.astype(compute_dtype) if val.dtype != compute_dtype else val
                m_arg = m_cur.astype(compute_dtype) if m_cur.dtype != compute_dtype else m_cur
                v_arg = v_cur.astype(compute_dtype) if v_cur.dtype != compute_dtype else v_cur
                p_new, m_new, v_new = adam_op(
                    p_arg,
                    jnp.asarray(g, dtype=compute_dtype),
                    m_arg,
                    v_arg,
                    visibility,
                    float(group["lr"]),
                    b1=float(b1),
                    b2=float(b2),
                    eps=float(group["eps"]),
                )
                if val.dtype == jnp.bfloat16:
                    assert p_sr_seed is not None
                    p_new = _f32_to_bf16_sr(p_new, p_sr_seed)
                elif val.dtype != p_new.dtype:
                    p_new = p_new.astype(val.dtype)
                if m_cur.dtype == jnp.bfloat16 and compute_dtype == jnp.float32:
                    m_new = m_new.astype(jnp.bfloat16)
                elif m_cur.dtype != m_new.dtype:
                    m_new = m_new.astype(m_cur.dtype)
                if v_cur.dtype == jnp.bfloat16 and compute_dtype == jnp.float32:
                    v_new = _f32_to_bf16_sr(v_new, step_i32)
                elif v_cur.dtype != v_new.dtype:
                    v_new = v_new.astype(v_cur.dtype)
            st["step"] = st["step"] + jnp.float32(1.0)
            st["exp_avg"] = m_new
            st["exp_avg_sq"] = v_new
            new_p = self._set_value(p, p_new)
            if new_p is not p:
                # Re-key state when parameter is an immutable jax.Array
                old_key = self._param_key(p)
                group["params"][0] = new_p
                self.state[self._param_key(new_p)] = self.state.pop(old_key)
            updated_val = p_new
        return updated_val


__all__ = ["SelectiveAdam", "SelectiveAdamState", "selective_adam"]
