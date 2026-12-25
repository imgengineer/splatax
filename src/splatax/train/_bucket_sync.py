# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Synchronize trainer state when an optimizer or strategy mapping is accessed."""

from __future__ import annotations

import weakref
from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from ..densify._ops_common import _array_device, _put_on_device
from ._bucket import bucket_capacity
from ._step_types import StepOutput, StepSpec, StepState


class _BucketSyncDict(dict):
    """Dict wrapper that flushes or invalidates Trainer's persistent bucket on access."""

    def __init__(
        self,
        *args: Any,
        on_read: Callable[[], None],
        on_write: Callable[[], None],
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        self._on_read = on_read
        self._on_write = on_write

    def __getitem__(self, key: Any) -> Any:
        self._on_read()
        return super().__getitem__(key)

    def get(self, key: Any, default: Any = None) -> Any:
        self._on_read()
        return super().get(key, default)

    def items(self):  # type: ignore[override]
        self._on_read()
        return super().items()

    def values(self):  # type: ignore[override]
        self._on_read()
        return super().values()

    def copy(self) -> dict[Any, Any]:
        self._on_read()
        return dict(super().items())

    def __setitem__(self, key: Any, value: Any) -> None:
        self._on_write()
        super().__setitem__(key, value)

    def update(self, *args: Any, **kwargs: Any) -> None:
        self._on_write()
        super().update(*args, **kwargs)

    def setdefault(self, key: Any, default: Any = None) -> Any:
        self._on_write()
        return super().setdefault(key, default)

    def pop(self, *args: Any) -> Any:
        self._on_write()
        return super().pop(*args)

    def popitem(self) -> tuple[Any, Any]:
        self._on_write()
        return super().popitem()

    def clear(self) -> None:
        self._on_write()
        super().clear()


def training_capacity(cfg: Any, n: int, previous: int = 0) -> int:
    """Avoid shrink/regrow churn during densification while over half full."""
    requested = bucket_capacity(n, min_bucket=cfg.bucket_min_size, step=cfg.bucket_step)
    return previous if requested < previous and n > previous // 2 else requested


def prepare_step_state(
    trainer: Any,
    n: int,
    *,
    update_default_stats: bool,
    need_radii_stat: bool,
    is_mcmc: bool,
) -> tuple[StepState, Array | None, dict[str, int]]:
    """Borrow the current arrays until the donated step has successfully returned."""
    b = trainer._bucket
    previous = b["cap"] if b is not None and b["n"] == n and update_default_stats else 0
    cap = training_capacity(trainer.cfg, n, previous) if trainer.cfg.use_bucketing else n
    param_ids = (
        {k: id(v) for k, v in trainer.scene.splats.items()} if trainer.cfg.use_bucketing else {}
    )
    if (
        trainer.cfg.use_bucketing
        and b is not None
        and b["n"] == n
        and b["cap"] == cap
        and b["has_mcmc_rng"] == is_mcmc
        and b["param_ids"] == param_ids
    ):
        if (
            b["update_default_stats"] == update_default_stats
            and b["need_radii_stat"] == need_radii_stat
        ):
            state = StepState(
                b["params"], b["exp_avgs"], b["exp_avg_sqs"], b["grad2d"], b["count"], b["radii"]
            )
            return state, b["mcmc_rng_key"], param_ids
        if b["update_default_stats"] and not update_default_stats:
            # At refine_stop_iter synchronize just the statistics, leaving large arrays resident.
            device = _array_device(b["params"]["means"])
            trainer._syncing_bucket = True
            try:
                for key in ("grad2d", "count", "radii"):
                    if key != "radii" or b["need_radii_stat"]:
                        trainer.strategy_state[key] = _put_on_device(np.asarray(b[key])[:n], device)
            finally:
                trainer._syncing_bucket = False
            state = StepState(
                b["params"],
                b["exp_avgs"],
                b["exp_avg_sqs"],
                trainer._take_dummy_stat("_dummy_grad2d_1", device=device),
                trainer._take_dummy_stat("_dummy_count_1", device=device),
                trainer._take_dummy_stat("_dummy_radii_1", device=device),
            )
            return state, None, param_ids

    state, rng = _state_from_scene(
        trainer, cap, n, param_ids, update_default_stats, need_radii_stat, is_mcmc
    )
    return state, rng, param_ids


def _state_from_scene(
    trainer: Any,
    cap: int,
    n: int,
    param_ids: dict[str, int],
    update_default_stats: bool,
    need_radii_stat: bool,
    is_mcmc: bool,
) -> tuple[StepState, Array | None]:
    is_bucketed = trainer.cfg.use_bucketing
    mcmc_rng_in = None
    if trainer._bucket is not None:
        trainer._flush_and_drop_bucket()
    if is_bucketed:
        trainer._attach_bucket_hooks()

    raw_params = {
        k: (v.get_value() if isinstance(v, nnx.Variable) else jnp.asarray(v))
        for k, v in trainer.scene.splats.items()
    }
    exp_avgs: dict[str, Array] = {}
    exp_avg_sqs: dict[str, Array] = {}
    for name, opt in trainer.optimizers.items():
        if name not in raw_params:
            continue
        p = opt.param_groups[0]["params"][0]
        st = opt._ensure_state(p, raw_params[name])
        exp_avgs[name] = st["exp_avg"]
        exp_avg_sqs[name] = st["exp_avg_sq"]

    if update_default_stats:
        if trainer.strategy_state["grad2d"] is None:
            trainer.strategy_state["grad2d"] = jnp.zeros((n,), dtype=jnp.float32)
        if trainer.strategy_state["count"] is None:
            trainer.strategy_state["count"] = jnp.zeros((n,), dtype=jnp.float32)
        if need_radii_stat and trainer.strategy_state.get("radii") is None:
            trainer.strategy_state["radii"] = jnp.zeros((n,), dtype=jnp.float32)
        grad2d_in = trainer.strategy_state["grad2d"]
        count_in = trainer.strategy_state["count"]
        radii_in = (
            trainer.strategy_state["radii"]
            if need_radii_stat
            else trainer._take_dummy_stat("_dummy_radii_1")
        )
    else:
        grad2d_in = trainer._take_dummy_stat("_dummy_grad2d_1")
        count_in = trainer._take_dummy_stat("_dummy_count_1")
        radii_in = trainer._take_dummy_stat("_dummy_radii_1")

    if is_mcmc:
        cur_rng = trainer.strategy_state.get("_rng_key")
        mcmc_rng_in = jax.random.key(0) if cur_rng is None else cur_rng

    if is_bucketed:
        dev_p = _array_device(raw_params["means"]) if "means" in raw_params else None
        # The device never holds the model twice: the arrays of the scene are freed before the
        # padded ones are allocated. The bucket keeps the values if that fails.
        params_in, m_in, v_in = jax.tree.map(np.asarray, (raw_params, exp_avgs, exp_avg_sqs))
        del raw_params, exp_avgs, exp_avg_sqs
        state = StepState(params_in, m_in, v_in, grad2d_in, count_in, radii_in)
        _set_bucket(
            trainer,
            state,
            mcmc_rng_in,
            n,
            param_ids,
            update_default_stats,
            need_radii_stat,
            is_mcmc,
        )
        trainer._release_synced_arrays(update_default_stats, need_radii_stat)
        trainer._pad_splats_and_moments(params_in, m_in, v_in, cap - n, dev_p)
        if update_default_stats:
            grad2d_in = _put_on_device(trainer._pad_zeros_host(np.asarray(grad2d_in), cap), dev_p)
            count_in = _put_on_device(trainer._pad_zeros_host(np.asarray(count_in), cap), dev_p)
            if need_radii_stat:
                radii_in = _put_on_device(trainer._pad_zeros_host(np.asarray(radii_in), cap), dev_p)
            elif dev_p is not None:
                radii_in = jax.device_put(radii_in, dev_p)
        elif dev_p is not None:
            grad2d_in = jax.device_put(grad2d_in, dev_p)
            count_in = jax.device_put(count_in, dev_p)
            radii_in = jax.device_put(radii_in, dev_p)
        if is_mcmc and mcmc_rng_in is not None and dev_p is not None:
            mcmc_rng_in = jax.device_put(mcmc_rng_in, dev_p)
        trainer._bucket.update(
            cap=cap, grad2d=grad2d_in, count=count_in, radii=radii_in, mcmc_rng_key=mcmc_rng_in
        )
    else:
        # Copy any un-owned external param array once so donate_argnums never
        # frees a caller-retained input buffer (e.g. pts passed to init).
        owned = trainer._owned_params
        params_in = {
            k: arr if k in owned and owned[k]() is arr else arr.copy()
            for k, arr in raw_params.items()
        }
        m_in, v_in = exp_avgs, exp_avg_sqs

    return StepState(params_in, m_in, v_in, grad2d_in, count_in, radii_in), mcmc_rng_in


def _set_bucket(
    trainer: Any,
    state: StepState,
    mcmc_rng_key: Array | None,
    n: int,
    param_ids: dict[str, int],
    update_default_stats: bool,
    need_radii_stat: bool,
    is_mcmc: bool,
) -> None:
    trainer._bucket = {
        "n": n,
        "cap": int(state.params["means"].shape[0]),
        "update_default_stats": update_default_stats,
        "need_radii_stat": need_radii_stat,
        "has_mcmc_rng": is_mcmc,
        "mcmc_rng_key": mcmc_rng_key,
        "param_ids": param_ids,
        "params": state.params,
        "exp_avgs": state.exp_avgs,
        "exp_avg_sqs": state.exp_avg_sqs,
        "grad2d": state.grad2d,
        "count": state.count,
        "radii": state.radii,
    }
    trainer._bucket_dirty = True


def publish_step_state(
    trainer: Any, spec: StepSpec, result: StepOutput, n: int, param_ids: dict[str, int]
) -> None:
    """Install the live arrays before any fallible checks can access the donated inputs."""
    state = result.state
    if spec.is_bucketed:
        was_synced = not trainer._bucket_dirty
        _set_bucket(
            trainer,
            state,
            result.mcmc_rng_key,
            n,
            param_ids,
            spec.update_default_stats,
            spec.need_radii_stat,
            spec.mcmc_noise is not None,
        )
        trainer._owned_params = {}
        if was_synced:
            trainer._release_synced_arrays(spec.update_default_stats, spec.need_radii_stat)
        return

    for name, opt in trainer.optimizers.items():
        if name not in state.params:
            continue
        group = opt.param_groups[0]
        p = group["params"][0]
        st = opt.state[opt._param_key(p)]
        st["exp_avg"] = state.exp_avgs[name]
        st["exp_avg_sq"] = state.exp_avg_sqs[name]
        updated_p = opt._set_value(p, state.params[name])
        if updated_p is not p:
            old_key = opt._param_key(p)
            group["params"][0] = updated_p
            opt.state[opt._param_key(updated_p)] = opt.state.pop(old_key)
            trainer.scene.splats[name] = updated_p
    # Frozen values also passed through the donated pytree. Keep their returned buffers.
    for name in trainer._frozen_splats:
        trainer.scene.splats[name].set_value(state.params[name])
    trainer._owned_params = {k: weakref.ref(v) for k, v in state.params.items()}

    if spec.update_default_stats:
        trainer.strategy_state["grad2d"] = state.grad2d
        trainer.strategy_state["count"] = state.count
    else:
        trainer._dummy_grad2d_1 = state.grad2d
        trainer._dummy_count_1 = state.count
    if spec.need_radii_stat:
        trainer.strategy_state["radii"] = state.radii
    else:
        trainer._dummy_radii_1 = state.radii
    if result.mcmc_rng_key is not None:
        trainer.strategy_state["_rng_key"] = result.mcmc_rng_key
