# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""SelectiveAdam matching gsplat.optimizers.SelectiveAdam (Optax + Flax NNX + CuTe)."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
import optax
from flax import nnx
from jax import Array

from .._ops import _use_pallas
from .._ops import adam as _selective_adam_op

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
    ) -> None:
        """Initialize SelectiveAdam optimizer with optional compressed ``moment_dtype``."""
        self.eps = float(eps)
        self.betas = (float(betas[0]), float(betas[1]))
        self.moment_dtype = None if moment_dtype is None else jnp.dtype(moment_dtype)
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
            st = {
                "step": jnp.zeros((), dtype=jnp.float32),
                "exp_avg": jnp.zeros(val.shape, dtype=m_dtype),
                "exp_avg_sq": jnp.zeros(val.shape, dtype=m_dtype),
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
            adam_op = _selective_adam_op_jit if _use_pallas(val.dtype) else _selective_adam_op
            m_cur = st["exp_avg"]
            v_cur = st["exp_avg_sq"]
            cast_m = m_cur.dtype != val.dtype or v_cur.dtype != val.dtype
            p_new, m_new, v_new = adam_op(
                val,
                jnp.asarray(g, dtype=val.dtype),
                m_cur.astype(val.dtype) if cast_m else m_cur,
                v_cur.astype(val.dtype) if cast_m else v_cur,
                visibility,
                float(group["lr"]),
                b1=float(b1),
                b2=float(b2),
                eps=float(group["eps"]),
            )
            if m_cur.dtype == jnp.bfloat16 and val.dtype == jnp.float32:
                m_new = m_new.astype(jnp.bfloat16)
            elif m_cur.dtype != m_new.dtype:
                m_new = m_new.astype(m_cur.dtype)
            if v_cur.dtype == jnp.bfloat16 and val.dtype == jnp.float32:
                v_new = _f32_to_bf16_sr(v_new, st["step"].astype(jnp.int32))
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
