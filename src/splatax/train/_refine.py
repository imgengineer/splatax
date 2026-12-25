# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Apply default and MCMC refinement to a completed training step."""

from __future__ import annotations

from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.scene.gaussian_scene import GaussianScene
from ..densify._default import DefaultStrategy
from ..densify._ops_common import (
    _array_device,
    _gpu_gather_bucket_moment,
    _gpu_gather_bucket_param,
    _gpu_reset_bucket_opacity,
    _next_rng_key,
)
from ..densify._ops_default import plan_default_refine_device
from ..densify._ops_mcmc import (
    _gpu_mcmc_inplace_moment,
    _gpu_mcmc_inplace_param,
    _inject_noise_means_bucket_jit,
    plan_mcmc_refine_device,
    plan_mcmc_refine_gpu,
)
from ._bucket_sync import training_capacity
from ._step_types import StepSpec


def _gather_bucket(
    bucket: dict[str, Any],
    replacements: dict[str, Array],
    param_ids: Array,
    moment_ids: Array,
    valid: Array,
    keep_moments: Array,
    *,
    reset_opacity: bool = False,
) -> None:
    """Gather one tensor at a time so growth does not retain a second full bucket."""
    params = bucket["params"]
    params.update(replacements)
    cap = int(param_ids.shape[0])
    for name in params:
        if name not in replacements:
            params[name] = _gpu_gather_bucket_param(params[name], param_ids, valid, pad_kind=name)
    for name in bucket["exp_avgs"]:
        for moments in (bucket["exp_avgs"], bucket["exp_avg_sqs"]):
            if reset_opacity and name == "opacities":
                old = moments[name]
                moments[name] = jnp.zeros(
                    (cap, *old.shape[1:]), dtype=old.dtype, device=_array_device(old)
                )
                del old
            else:
                moments[name] = _gpu_gather_bucket_moment(moments[name], moment_ids, keep_moments)
    bucket["cap"] = cap


def _reset_opacity(bucket: dict[str, Any], strategy: DefaultStrategy) -> None:
    limit = max(1e-6, min(1.0 - 1e-6, float(strategy.prune_opa * 2.0)))
    max_logit = jnp.asarray(np.log(limit / (1.0 - limit)), dtype=jnp.float32)
    params = bucket["params"]
    params["opacities"] = _gpu_reset_bucket_opacity(
        params["opacities"], jnp.asarray(bucket["n"], dtype=jnp.int32), max_logit
    )
    for moments in (bucket["exp_avgs"], bucket["exp_avg_sqs"]):
        if "opacities" in moments:
            old = moments["opacities"]
            moments["opacities"] = jnp.zeros(old.shape, dtype=old.dtype, device=_array_device(old))


def _target_budget(trainer: Any, n: int, step: int) -> int | None:
    strategy = trainer.strategy
    if strategy.grow_budget_max is None:
        return None
    initial = trainer.strategy_state.setdefault("_budget_init_n", n)
    start = int(strategy.refine_start_iter)
    duration = max(int(strategy.refine_stop_iter) - start, 1)
    fraction = max(0.0, min(1.0, (step - start) / duration))
    growth = max(int(strategy.grow_budget_max) - initial, 0)
    return round(initial + growth * (1.0 - (1.0 - fraction) ** 2))


def _refine_default(trainer: Any, step: int, *, reset: bool, post_prune: bool) -> None:
    strategy = trainer.strategy
    bucket = trainer._bucket
    params = bucket["params"]
    n, cap = bucket["n"], bucket["cap"]
    scene = trainer.scene
    trivial = type(scene) is GaussianScene and scene._is_trivial_topology()
    device = _array_device(params["means"])
    grad2d = jnp.zeros(cap, device=device, dtype=jnp.float32) if post_prune else bucket["grad2d"]
    count = jnp.zeros(cap, device=device, dtype=jnp.float32) if post_prune else bucket["count"]
    (
        means,
        scales,
        opacities,
        indices,
        valid,
        keep_moments,
        n_new,
        n_dupli,
        n_split,
        n_prune,
        events,
    ) = plan_default_refine_device(
        params["means"],
        params["scales"],
        params["quats"],
        params["opacities"],
        grad2d,
        count,
        bucket["radii"] if bucket["need_radii_stat"] else None,
        n,
        lambda size: training_capacity(trainer.cfg, size, 0 if post_prune else cap),
        scene_scale=float(trainer.strategy_state["scene_scale"]),
        step=step,
        should_reset=reset,
        grow_grad2d=float("inf") if post_prune else strategy.grow_grad2d,
        grow_scale3d=strategy.grow_scale3d,
        grow_scale2d=strategy.grow_scale2d,
        prune_opa=strategy.post_prune_opa if post_prune else strategy.prune_opa,
        prune_scale3d=float("inf") if post_prune else strategy.prune_scale3d,
        prune_scale2d=strategy.prune_scale2d,
        refine_scale2d_stop_iter=strategy.refine_scale2d_stop_iter,
        reset_every=strategy.reset_every,
        revised_opacity=strategy.revised_opacity,
        target_budget=None if post_prune else _target_budget(trainer, n, step),
        need_events=not trivial,
        rng_key=_next_rng_key(trainer.strategy_state),
    )
    replacements = {"means": means, "scales": scales, "opacities": opacities}
    if indices is None:
        params.update(replacements)
    else:
        _gather_bucket(
            bucket, replacements, indices, indices, valid, keep_moments, reset_opacity=reset
        )
    bucket["n"] = n_new
    if bucket["update_default_stats"]:
        bucket["grad2d"] = jnp.zeros(bucket["cap"], dtype=jnp.float32, device=device)
        bucket["count"] = jnp.zeros(bucket["cap"], dtype=jnp.float32, device=device)
    if bucket["need_radii_stat"]:
        bucket["radii"] = jnp.zeros(bucket["cap"], dtype=jnp.float32, device=device)
    if trivial:
        trainer._trivial_ci_dirty = True
    else:
        if "duplicate" in events:
            scene.on_duplicate(jnp.asarray(events["duplicate"], dtype=jnp.int32))
        if "split" in events:
            selected, rest = events["split"]
            scene.on_split(
                jnp.asarray(selected, dtype=jnp.int32), jnp.asarray(rest, dtype=jnp.int32)
            )
        if "remove" in events:
            scene.on_remove(jnp.asarray(events["remove"], dtype=jnp.bool_))
    if strategy.verbose:
        print(
            f"Step {step}: {n_dupli} duplicated, {n_split} split, {n_prune} pruned. Now having {n_new} GSs.",
            flush=True,
        )


def _mcmc_inplace(bucket: dict[str, Any], dead, samples, destinations, sources) -> None:
    params = bucket["params"]
    for name in params:
        if name not in ("scales", "opacities"):
            params[name] = _gpu_mcmc_inplace_param(
                params[name], dead, samples, destinations, sources
            )
    for name in bucket["exp_avgs"]:
        for moments in (bucket["exp_avgs"], bucket["exp_avg_sqs"]):
            moments[name] = _gpu_mcmc_inplace_moment(moments[name], samples, destinations)


def _refine_mcmc(trainer: Any, step: int, *, inject_noise: bool) -> None:
    strategy = trainer.strategy
    scene = trainer.scene
    bucket = trainer._bucket
    params = bucket["params"]
    state = trainer.strategy_state
    if bucket["mcmc_rng_key"] is not None:
        state["_rng_key"] = bucket["mcmc_rng_key"]
    trivial = type(scene) is GaussianScene and scene._is_trivial_topology()

    def capacity(size: int) -> int:
        return training_capacity(trainer.cfg, size)

    param_ids = None
    if trivial:
        # The device plan can relocate and add rows in place without a full gather.
        cum_binoms = getattr(trainer, "_cum_binoms_dev", None)
        if cum_binoms is None:
            cum_binoms = jnp.cumsum(jnp.asarray(state["binoms"], dtype=jnp.float32), axis=0)
            trainer._cum_binoms_dev = cum_binoms
        mode, arrays, n_new, n_reloc, n_add = plan_mcmc_refine_gpu(
            params["scales"],
            params["opacities"],
            cum_binoms,
            bucket["n"],
            capacity,
            cap_max=strategy.cap_max,
            min_opacity=strategy.min_opacity,
            state=state,
        )
        scales, opacities = arrays[:2]
        if mode == "grow":
            param_ids, moment_ids, valid, keep_moments = arrays[2:]
        else:
            params["scales"], params["opacities"] = scales, opacities
            if mode == "inplace":
                _mcmc_inplace(bucket, *arrays[2:])
        trainer._trivial_ci_dirty = True
    else:
        binoms = getattr(trainer, "_binoms_host_np", None)
        if binoms is None:
            binoms = np.asarray(state["binoms"], dtype=np.float32)
            trainer._binoms_host_np = binoms
        (
            scales,
            opacities,
            param_ids,
            moment_ids,
            valid,
            keep_moments,
            n_new,
            n_reloc,
            n_add,
            events,
        ) = plan_mcmc_refine_device(
            params["scales"],
            params["opacities"],
            binoms,
            bucket["n"],
            capacity,
            cap_max=strategy.cap_max,
            min_opacity=strategy.min_opacity,
            state=state,
        )
        if "relocate" in events:
            dead, sampled = events["relocate"]
            scene.on_relocate(
                jnp.asarray(dead, dtype=jnp.int32), jnp.asarray(sampled, dtype=jnp.int32)
            )
        if "sample_add" in events:
            scene.on_sample_add(jnp.asarray(events["sample_add"], dtype=jnp.int32))

    if param_ids is not None:
        _gather_bucket(
            bucket,
            {"scales": scales, "opacities": opacities},
            param_ids,
            moment_ids,
            valid,
            keep_moments,
        )
    bucket["n"] = n_new
    if inject_noise:
        scale = float(trainer.optimizers["means"].param_groups[0]["lr"]) * float(strategy.noise_lr)
        params["means"] = _inject_noise_means_bucket_jit(
            params["means"],
            params["scales"],
            params["quats"],
            params["opacities"],
            _next_rng_key(state),
            jnp.asarray(scale, dtype=params["means"].dtype),
            jnp.asarray(n_new, dtype=jnp.int32),
            t=float(strategy.noise_opacity_t),
            k=float(strategy.noise_opacity_k),
        )
    key = state.get("_rng_key")
    device = _array_device(params["means"])
    bucket["mcmc_rng_key"] = (
        jax.device_put(key, device) if key is not None and device is not None else key
    )
    if strategy.verbose:
        print(
            f"Step {step}: relocated {n_reloc}, added {n_add}. Now having {n_new} GSs.", flush=True
        )


def refine_after_step(
    trainer: Any,
    step: int,
    spec: StepSpec,
    *,
    refine_mcmc: bool,
    inject_noise: bool,
) -> None:
    """Schedule densification, pruning and opacity resets for both storage layouts."""
    strategy = trainer.strategy
    refine = reset = post_prune = False
    if isinstance(strategy, DefaultStrategy):
        if spec.update_default_stats:
            refine = (
                step > strategy.refine_start_iter
                and step % strategy.refine_every == 0
                and step % strategy.reset_every >= strategy.pause_refine_after_reset
            )
            reset = (
                step > 0 and step % strategy.reset_every == 0 and "opacities" in trainer.optimizers
            )
        elif spec.is_bucketed:
            post_prune = (
                strategy.post_prune_every > 0
                and step <= strategy.post_prune_stop_iter
                and step % strategy.post_prune_every == 0
            )

    if spec.is_bucketed:
        if refine or post_prune or reset or refine_mcmc:
            # Strategy-state hooks must not flush or invalidate the bucket being refined.
            trainer._syncing_bucket = True
            try:
                if refine or post_prune:
                    _refine_default(trainer, step, reset=reset, post_prune=post_prune)
                elif reset:
                    _reset_opacity(trainer._bucket, strategy)
                elif refine_mcmc:
                    _refine_mcmc(trainer, step, inject_noise=inject_noise)
            finally:
                trainer._syncing_bucket = False
        trainer._maybe_morton_reorder_bucket(step, just_refined=refine or post_prune or refine_mcmc)
    elif refine or reset:
        n_dupli, n_split, n_prune = strategy._refine_and_reset_fused(
            trainer.scene.splats,
            trainer.optimizers,
            trainer.strategy_state,
            step,
            should_refine=refine,
            should_reset=reset,
            scene=trainer.scene,
        )
        if refine and strategy.verbose:
            print(
                f"Step {step}: {n_dupli} duplicated, {n_split} split, {n_prune} pruned. "
                f"Now having {trainer._raw_num_gaussians()} GSs.",
                flush=True,
            )
    elif refine_mcmc:
        strategy.step_post_backward(
            trainer.scene.splats,
            trainer.optimizers,
            trainer.strategy_state,
            step,
            {},
            lr=trainer.optimizers["means"].param_groups[0]["lr"]
            if "means" in trainer.optimizers
            else 0.0,
            scene=trainer.scene,
        )
