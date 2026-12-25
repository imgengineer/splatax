# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compiled non-packed fast-path runner for Trainer.train_step."""

from __future__ import annotations

import math
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.backend import use_pallas
from ..densify._default import DefaultStrategy
from ..densify._mcmc import MCMCStrategy
from ._bucket_sync import prepare_step_state, publish_step_state
from ._refine import refine_after_step
from ._step_types import AuxState, StepInputs, StepOutput, StepSpec, StepState, TrainBatch


def _optimizer_inputs(self: Any, step: int):
    lr_values: list[float] = []
    opt_hparams_list: list[tuple[str, float, float, float]] = []
    t_adam = max(int(step) + 1, 1)
    for name, opt in self.optimizers.items():
        if name not in self.scene.splats:
            continue
        group = opt.param_groups[0]
        b1, b2 = group["betas"]
        b1_f, b2_f = float(b1), float(b2)
        lr_val = float(group["lr"])
        if self.cfg.adam_bias_correction:
            bc1 = 1.0 if opt.drop_first_moment else (1.0 - (b1_f**t_adam))
            bc2 = 1.0 - (b2_f**t_adam)
            lr_val = lr_val * (math.sqrt(bc2) / bc1)
        lr_values.append(lr_val)
        opt_hparams_list.append((name, b1_f, b2_f, float(group["eps"])))

    # Bias correction changes all rates each step. Let JIT transfer one FP32
    # vector in opt_hparams order, keeping constant rates on device as before.
    lrs: Array | np.ndarray
    if self.cfg.adam_bias_correction or self._final_means_lr is not None:
        lrs = np.asarray(lr_values, dtype=np.float32)
    else:
        lr_key = tuple(lr_values)
        if self._lr_cache is None or self._lr_cache[0] != lr_key:
            self._lr_cache = (lr_key, jax.device_put(np.asarray(lr_key, dtype=np.float32)))
        lrs = self._lr_cache[1]

    return lrs, tuple(opt_hparams_list)


def _mcmc_schedule(self: Any, step: int):
    should_refine_mcmc = False
    mcmc_noise_scale_arr: Array | None = None
    mcmc_noise_stop = float("inf")
    if isinstance(self.strategy, MCMCStrategy):
        should_refine_mcmc = (
            step < self.strategy.refine_stop_iter
            and step > self.strategy.refine_start_iter
            and step % self.strategy.refine_every == 0
        )
        mcmc_noise_stop = (
            float(self.strategy.noise_injection_stop_iter)
            if self.strategy.noise_injection_stop_iter >= 0
            else float("inf")
        )
        if "means" not in self.optimizers:
            mcmc_noise_stop = 0.0
        if step < mcmc_noise_stop and not should_refine_mcmc:
            lr_means_val = float(self.optimizers["means"].param_groups[0]["lr"])
            ns_val = lr_means_val * float(self.strategy.noise_lr)
            if self._final_means_lr is not None:
                mcmc_noise_scale_arr = np.asarray(ns_val, dtype=np.float32)
            else:
                if self._mcmc_scale_cache is None or self._mcmc_scale_cache[0] != ns_val:
                    self._mcmc_scale_cache = (
                        ns_val,
                        jnp.asarray(ns_val, dtype=jnp.float32),
                    )
                mcmc_noise_scale_arr = self._mcmc_scale_cache[1]
        else:
            mcmc_noise_scale_arr = self._zero_f32_scalar

    return should_refine_mcmc, step < mcmc_noise_stop, mcmc_noise_scale_arr


def _auxiliary_inputs(self: Any, batch: TrainBatch, camera_model: str, has_aux: bool):
    aux_key: tuple[Any, ...] | None = None
    aux_in = None
    depth_m = 0
    post_mode = self.cfg.post_processing
    if has_aux:
        use_pose_opt = self.pose_module is not None
        has_radial = batch.radial_coeffs is not None
        has_tangential = batch.tangential_coeffs is not None
        depth_m = int(batch.depth_values.shape[-1]) if batch.depth_values is not None else 0
        ppisp_cfg = self.ppisp.config if self.ppisp is not None else None
        ppisp_cfg_key = (
            (
                float(ppisp_cfg.exposure_reg),
                float(ppisp_cfg.vignetting_reg),
                float(ppisp_cfg.color_matrix_reg),
                float(ppisp_cfg.color_bias_reg),
                float(ppisp_cfg.crf_reg),
            )
            if (post_mode == "ppisp" and ppisp_cfg is not None)
            else None
        )
        bg_tv_w = float(self.cfg.bilateral_grid_tv_weight) if post_mode == "bilateral_grid" else 0.0
        ppisp_reg_w = float(self.cfg.ppisp_reg_weight) if post_mode == "ppisp" else 0.0
        depth_w = float(self.cfg.depth_lambda) if depth_m > 0 else 0.0
        pose_tx = self._pose_tx if use_pose_opt else None
        post_tx = self._post_tx if post_mode != "none" else None
        aux_key = (
            camera_model,
            has_radial,
            has_tangential,
            use_pose_opt,
            post_mode,
            depth_m,
            depth_w,
            bg_tv_w,
            ppisp_reg_w,
            ppisp_cfg_key,
            id(pose_tx) if pose_tx is not None else None,
            id(post_tx) if post_tx is not None else None,
        )
        aux_in = self._read_aux_state()

    return aux_key, aux_in, depth_m


def _sh_options(
    self: Any, trainer_cls: type[Any], step: int, state: StepState, n: int, C: int, opt_hparams_list
):
    params_in, m_in, v_in = state.params, state.exp_avgs, state.exp_avg_sqs
    cap = int(params_in["means"].shape[0])
    can_dyn_sh = (
        use_pallas(jnp.float32)
        and not bool(jax.config.jax_enable_x64)
        and not self.cfg.packed
        and 1 <= self.cfg.sh_degree <= 4
        and C == 1
        and cap > 0
        and type(self)._render_splats is trainer_cls._render_splats
        and "_render_splats" not in self.__dict__
        and self.pose_module is None
        and len(opt_hparams_list) == 6
        and {name for name, _, _, _ in opt_hparams_list}
        == {"means", "scales", "quats", "opacities", "sh0", "shN"}
        and len({(b1, b2, eps) for _, b1, b2, eps in opt_hparams_list}) == 1
        and "sh0" in params_in
        and "shN" in params_in
        and all(params_in[k].dtype == jnp.float32 for k in ("means", "sh0", "shN"))
        and int(params_in["sh0"].size) // cap == 3
        and 0 < int(params_in["shN"].size) // cap <= 72
        and (int(params_in["shN"].size) // cap) % 3 == 0
        and ((self.cfg.sh_degree + 1) ** 2 - 1) * 3 <= int(params_in["shN"].size) // cap
    )
    if "shN" in m_in and "shN" in v_in:
        shn_p_in = params_in["shN"]
        shn_m_in = m_in["shN"]
        shn_v_in = v_in["shN"]
        is_shn_row_v = (
            shn_v_in.dtype == jnp.float32
            and shn_p_in.ndim > 1
            and math.prod(shn_p_in.shape[1:]) > 1
            and math.prod(shn_v_in.shape[1:]) == 1
        )
        if is_shn_row_v and math.prod(shn_m_in.shape[1:]) == 0:
            shn_mode: Literal["float32", "bfloat16", "bfloat16_row", "rmsprop_row"] = "rmsprop_row"
        elif shn_m_in.dtype == jnp.bfloat16:
            shn_mode = "bfloat16_row" if is_shn_row_v else "bfloat16"
        else:
            shn_mode = "float32"
    else:
        shn_mode = "float32"
    use_shn_v_gate = (
        float(self.cfg.shn_active_ratio) < 1.0
        and shn_mode in ("bfloat16_row", "rmsprop_row")
        and n > 0
        and C == 1
        and use_pallas(jnp.float32)
    )
    if use_shn_v_gate and step >= int(self.cfg.shn_active_start_iter):
        upd_every = max(int(self.cfg.shn_active_update_every), 1)
        if self._shn_v_thr < 0.0 or ((step - int(self.cfg.shn_active_start_iter)) % upd_every == 0):
            q_val = 1.0 - float(self.cfg.shn_active_ratio)
            self._set_shn_threshold(float(jnp.quantile(v_in["shN"][:n].reshape(-1), q_val)))
    elif not use_shn_v_gate and self._shn_v_thr >= 0.0:
        # This step trains all rows, so evaluation must not drop the rows of an earlier threshold.
        self._set_shn_threshold(-1.0)
    return can_dyn_sh, shn_mode, use_shn_v_gate


def _step_inputs(
    self: Any,
    spec: StepSpec,
    step: int,
    n: int,
    sh_degree: int,
    lrs: Array | np.ndarray,
    mcmc_noise_scale_arr: Array | None,
    mcmc_rng_in: Array | None,
    aux_in: AuxState | None,
    geometry_weights: tuple[float, float],
    pending_isects: Array,
) -> StepInputs:
    eff_normal_w, eff_dist_w = geometry_weights
    if self._n_scalar_cache is None or self._n_scalar_cache[0] != n:
        self._n_scalar_cache = (n, jnp.asarray(n, dtype=jnp.int32))
    n_arr = self._n_scalar_cache[1]

    weights = None
    sh_arr = sr_seed = tile_keep = tile_seed = None
    if spec.use_2d_geometry:
        nw_arr = self._reg_w_scalar_cache.get(eff_normal_w)
        if nw_arr is None:
            nw_arr = jnp.asarray(eff_normal_w, dtype=jnp.float32)
            self._reg_w_scalar_cache[eff_normal_w] = nw_arr
        dw_arr = self._reg_w_scalar_cache.get(eff_dist_w)
        if dw_arr is None:
            dw_arr = jnp.asarray(eff_dist_w, dtype=jnp.float32)
            self._reg_w_scalar_cache[eff_dist_w] = dw_arr
        weights = (nw_arr, dw_arr)
    if spec.dynamic_sh_degree:
        sh_arr = self._sh_deg_scalar_cache.get(sh_degree)
        if sh_arr is None:
            sh_arr = jnp.asarray(sh_degree, dtype=jnp.int32)
            self._sh_deg_scalar_cache[sh_degree] = sh_arr
    if spec.shn_moment_mode == "bfloat16":
        sr_val = (int(step) ^ ((int(self.cfg.seed) * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
        if sr_val >= 0x80000000:
            sr_val -= 0x100000000
        sr_seed = jnp.asarray(sr_val, dtype=jnp.int32)
    if spec.tile_sampling:
        stop_tb = self.cfg.tile_bwd_stop_iter
        in_tb_win = step >= int(self.cfg.tile_bwd_start_iter) and (
            stop_tb is None or step < int(stop_tb)
        )
        eff_keep = float(self.cfg.tile_bwd_keep_ratio) if in_tb_win else 1.0
        tb_seed = (int(step) ^ ((int(self.cfg.seed) * 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF
        if tb_seed >= 0x80000000:
            tb_seed -= 0x100000000
        tile_keep = jnp.asarray(eff_keep, dtype=jnp.float32)
        tile_seed = jnp.asarray(tb_seed, dtype=jnp.int32)
    return StepInputs(
        lrs=lrs,
        n_active=n_arr,
        mcmc_noise_scale=mcmc_noise_scale_arr,
        mcmc_rng_key=mcmc_rng_in,
        aux=aux_in,
        geometry_weights=weights,
        sh_degree=sh_arr,
        shn_sr_seed=sr_seed,
        tile_bwd_keep=tile_keep,
        tile_bwd_seed=tile_seed,
        shn_v_thr=self._shn_v_thr_arr if spec.shn_gate else None,
        pending_isects=pending_isects,
    )


def _check_intersections(
    self: Any,
    step: int,
    sync_loss: bool,
    result: StepOutput,
    spec: StepSpec,
    max_isects_upper: int,
    max_isects_bound: int,
    should_refine_mcmc: bool,
) -> float | None:
    max_isects_for_step = spec.max_isects
    loss, isect_stat = result.loss, result.isect_stat
    should_check_pc = (
        sync_loss
        or step < 20
        or (step < 500 and step % 50 == 0)
        or step % 500 == 0
        or should_refine_mcmc
        or (
            spec.update_default_stats
            and step > self.strategy.refine_start_iter
            and step % self.strategy.refine_every == 0
        )
    )
    synced_loss_val: float | None = None
    if not should_check_pc:
        self._pending_isects = isect_stat
    else:
        isect_host = np.asarray(isect_stat, dtype=np.int32)
        if sync_loss and loss.dtype == jnp.float32 and isect_host.size >= 3:
            synced_loss_val = float(isect_host[2:3].view(np.float32)[0])
        pc_val = self._note_isect_stat(isect_host, max_isects_for_step, max_isects_bound)
        if (
            max_isects_for_step is not None
            and max_isects_for_step < max_isects_upper
            and pc_val >= int(0.75 * max_isects_for_step)
        ):
            self._max_isects_cap = min(
                self._bucket_pair_cap(max(pc_val * 2, int(max_isects_for_step * 1.5))),
                max_isects_upper,
            )

    return synced_loss_val


def run_compiled_train_step(
    self: Any,
    trainer_cls: type[Any],
    step: int,
    batch: TrainBatch,
    *,
    sh_degree: int,
    n: int,
    has_aux: bool,
    sync_loss: bool,
    camera_model: str,
) -> dict[str, Any]:
    is_mcmc = isinstance(self.strategy, MCMCStrategy)
    height, width = int(batch.target_rgb.shape[-3]), int(batch.target_rgb.shape[-2])
    C = int(batch.viewmats.shape[0])
    update_default_stats = (
        isinstance(self.strategy, DefaultStrategy) and step < self.strategy.refine_stop_iter
    )
    need_radii_stat = (
        isinstance(self.strategy, DefaultStrategy)
        and update_default_stats
        and self.strategy.refine_scale2d_stop_iter > 0
    )

    state, mcmc_rng, param_ids = prepare_step_state(
        self,
        n,
        update_default_stats=update_default_stats,
        need_radii_stat=need_radii_stat,
        is_mcmc=is_mcmc,
    )
    cap = int(state.params["means"].shape[0])
    lrs, opt_hparams = _optimizer_inputs(self, step)
    refine_mcmc, inject_noise, noise_scale = _mcmc_schedule(self, step)
    aux_key, aux_in, depth_m = _auxiliary_inputs(self, batch, camera_model, has_aux)
    device = self._step_device(state.params["means"], batch.target_rgb)
    if device is not None:
        state, mcmc_rng, aux_in = jax.tree.map(
            lambda x: x if getattr(x, "committed", True) else jax.device_put(x, device),
            (state, mcmc_rng, aux_in),
        )
    can_dyn_sh, shn_mode, use_shn_v_gate = _sh_options(
        self, trainer_cls, step, state, n, C, opt_hparams
    )
    eff_normal_w, eff_dist_w = self.cfg._geometry_weights(step)
    max_isects_for_step: int | None = None
    max_isects_upper, max_isects_bound = self._pair_arena_bounds(cap * C, width, height)
    if self.cfg.adaptive_max_isects and cap > 8192:
        init_per_g = 8 if self.cfg.mode == "2dgs" else 4
        base_isects = max(cap * C * init_per_g, 1_048_576)
        cand_isects = self._bucket_pair_cap(max(base_isects, self._max_isects_cap))
        max_isects_for_step = min(cand_isects, max_isects_upper)
    max_isects_for_step = self._with_isect_demand(
        max_isects_for_step, max_isects_upper, max_isects_bound
    )

    use_geometry = self.cfg.mode == "2dgs" and (eff_normal_w > 0 or eff_dist_w > 0)
    spec = StepSpec(
        cap=cap,
        cameras=C,
        height=height,
        width=width,
        sh_degree=self.cfg.sh_degree if can_dyn_sh else sh_degree,
        opt_hparams=opt_hparams,
        update_default_stats=update_default_stats,
        need_radii_stat=need_radii_stat,
        is_bucketed=self.cfg.use_bucketing,
        max_isects=max_isects_for_step,
        mcmc_noise=(float(self.strategy.noise_opacity_t), float(self.strategy.noise_opacity_k))
        if is_mcmc
        else None,
        use_2d_geometry=use_geometry,
        dynamic_sh_degree=can_dyn_sh,
        shn_moment_mode=shn_mode,
        camera_model=camera_model,
        has_aux=has_aux,
        depth_samples=depth_m,
        tile_sampling=float(self.cfg.tile_bwd_keep_ratio) < 1.0,
        shn_gate=use_shn_v_gate,
    )
    compiled_step = self._get_jit_step(spec, aux_key)
    inputs = _step_inputs(
        self,
        spec,
        step,
        n,
        sh_degree,
        lrs,
        noise_scale,
        mcmc_rng,
        aux_in,
        (eff_normal_w, eff_dist_w),
        self._isect_record(state.params["means"], batch.target_rgb),
    )
    result = compiled_step(state, batch, inputs)
    publish_step_state(self, spec, result, n, param_ids)
    if result.aux is not None:
        self._write_aux_state(result.aux)
    synced_loss = _check_intersections(
        self, step, sync_loss, result, spec, max_isects_upper, max_isects_bound, refine_mcmc
    )
    refine_after_step(self, step, spec, refine_mcmc=refine_mcmc, inject_noise=inject_noise)
    return {
        "loss": (synced_loss if synced_loss is not None else float(result.loss))
        if sync_loss
        else result.loss,
        "num_gaussians": self._raw_num_gaussians(),
    }
