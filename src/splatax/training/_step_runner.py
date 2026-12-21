# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compiled non-packed fast-path runner for Trainer.train_step."""

from __future__ import annotations

import math
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from .._ops import _use_pallas
from ..losses import depth_l1_loss
from ..scene import GaussianScene
from ..strategy import DefaultStrategy, MCMCStrategy
from ..strategy.ops import (
    _array_device,
    _gpu_gather_bucket_moment,
    _gpu_gather_bucket_param,
    _gpu_mcmc_inplace_moment,
    _gpu_mcmc_inplace_param,
    _gpu_reset_bucket_opacity,
    _inject_noise_means_bucket_jit,
    _next_rng_key,
    _put_on_device,
    plan_default_refine_device,
    plan_mcmc_refine_device,
    plan_mcmc_refine_gpu,
)
from ._config import _sample_depth_at_points
from .bucket import bucket_capacity


def run_compiled_train_step(
    self: Any,
    trainer_cls: type[Any],
    step: int,
    viewmats: Array,
    Ks: Array,
    target_rgb: Array,
    *,
    height: int,
    width: int,
    sh_degree: int,
    n: int,
    C: int,
    is_default: bool,
    is_mcmc: bool,
    has_depth: bool,
    has_aux: bool,
    sync_loss: bool,
    image_ids: Array | None,
    camera_ids: Array | None,
    depth_points: Array | None,
    depth_values: Array | None,
    camera_model: str,
    radial_coeffs: Array | None,
    tangential_coeffs: Array | None,
) -> dict[str, Any]:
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

    update_default_stats = (
        isinstance(self.strategy, DefaultStrategy) and step < self.strategy.refine_stop_iter
    )
    need_radii_stat = (
        isinstance(self.strategy, DefaultStrategy)
        and update_default_stats
        and self.strategy.refine_scale2d_stop_iter > 0
    )
    use_g2d_grad = is_default and self.cfg.mode == "2dgs"

    b = self._bucket
    if self.cfg.use_bucketing:
        cap = bucket_capacity(n, min_bucket=self.cfg.bucket_min_size, step=self.cfg.bucket_step)
        if (
            b is not None
            and b["n"] == n
            and b["cap"] > cap
            and is_default
            and step < self.strategy.refine_stop_iter
            and n > b["cap"] // 2
        ):
            cap = int(b["cap"])
    else:
        cap = n
    pad = cap - n
    is_bucketed = self.cfg.use_bucketing
    # The bucket is used whenever bucketing is on, also when the count exactly fills it
    # (pad == 0): only the bucket path refines on device.
    cur_param_ids = {k: id(v) for k, v in self.scene.splats.items()} if is_bucketed else {}

    bucket_base_hit = (
        is_bucketed
        and b is not None
        and b["n"] == n
        and b["cap"] == cap
        and b.get("has_mcmc_rng", False) == is_mcmc
        and b["param_ids"] == cur_param_ids
    )
    bucket_hit = (
        bucket_base_hit
        and b is not None
        and b["update_default_stats"] == update_default_stats
        and b["need_radii_stat"] == need_radii_stat
    )
    bucket_stop_stats_hit = (
        bucket_base_hit and b is not None and b["update_default_stats"] and not update_default_stats
    )

    mcmc_rng_in: Array | None = None
    if bucket_hit:
        assert b is not None
        self._bucket = None
        params_in = b["params"]
        m_in = b["exp_avgs"]
        v_in = b["exp_avg_sqs"]
        grad2d_in = b["grad2d"]
        count_in = b["count"]
        radii_in = b["radii"]
        if is_mcmc:
            mcmc_rng_in = b["mcmc_rng_key"]
        del b
    elif bucket_stop_stats_hit:
        # Transition at refine_stop_iter: flush only the small stat arrays
        # and keep params/moments resident on GPU to avoid VRAM doubling.
        assert b is not None
        self._bucket = None
        params_in = b["params"]
        m_in = b["exp_avgs"]
        v_in = b["exp_avg_sqs"]
        dev_b = _array_device(params_in["means"]) if "means" in params_in else None
        self._syncing_bucket = True
        try:
            self.strategy_state["grad2d"] = _put_on_device(np.asarray(b["grad2d"])[:n], dev_b)
            self.strategy_state["count"] = _put_on_device(np.asarray(b["count"])[:n], dev_b)
            if b["need_radii_stat"]:
                self.strategy_state["radii"] = _put_on_device(np.asarray(b["radii"])[:n], dev_b)
        finally:
            self._syncing_bucket = False
        grad2d_in = self._take_dummy_stat("_dummy_grad2d_1", device=dev_b)
        count_in = self._take_dummy_stat("_dummy_count_1", device=dev_b)
        radii_in = self._take_dummy_stat("_dummy_radii_1", device=dev_b)
        del b
    else:
        if self._bucket is not None:
            self._flush_and_drop_bucket()
        if is_bucketed:
            self._attach_bucket_hooks()

        raw_params = {
            k: (v.get_value() if isinstance(v, nnx.Variable) else jnp.asarray(v))
            for k, v in self.scene.splats.items()
        }
        exp_avgs: dict[str, Array] = {}
        exp_avg_sqs: dict[str, Array] = {}
        for name, opt in self.optimizers.items():
            if name not in raw_params:
                continue
            p = opt.param_groups[0]["params"][0]
            st = opt._ensure_state(p, raw_params[name])
            exp_avgs[name] = st["exp_avg"]
            exp_avg_sqs[name] = st["exp_avg_sq"]

        if update_default_stats:
            if self.strategy_state["grad2d"] is None:
                self.strategy_state["grad2d"] = jnp.zeros((n,), dtype=jnp.float32)
            if self.strategy_state["count"] is None:
                self.strategy_state["count"] = jnp.zeros((n,), dtype=jnp.float32)
            if need_radii_stat and self.strategy_state.get("radii") is None:
                self.strategy_state["radii"] = jnp.zeros((n,), dtype=jnp.float32)
            grad2d_in = self.strategy_state["grad2d"]
            count_in = self.strategy_state["count"]
            radii_in = (
                self.strategy_state["radii"]
                if need_radii_stat
                else self._take_dummy_stat("_dummy_radii_1")
            )
        else:
            grad2d_in = self._take_dummy_stat("_dummy_grad2d_1")
            count_in = self._take_dummy_stat("_dummy_count_1")
            radii_in = self._take_dummy_stat("_dummy_radii_1")

        if is_mcmc:
            cur_rng = self.strategy_state.get("_rng_key")
            mcmc_rng_in = jax.random.key(0) if cur_rng is None else cur_rng

        if is_bucketed:
            params_in, m_in, v_in = self._pad_splats_and_moments(
                raw_params, exp_avgs, exp_avg_sqs, pad
            )
            dev_p = _array_device(params_in["means"]) if "means" in params_in else None
            if update_default_stats:
                grad2d_in = _put_on_device(self._pad_zeros_host(np.asarray(grad2d_in), cap), dev_p)
                count_in = _put_on_device(self._pad_zeros_host(np.asarray(count_in), cap), dev_p)
                if need_radii_stat:
                    radii_in = _put_on_device(
                        self._pad_zeros_host(np.asarray(radii_in), cap), dev_p
                    )
                elif dev_p is not None:
                    radii_in = jax.device_put(radii_in, dev_p)
            elif dev_p is not None:
                grad2d_in = jax.device_put(grad2d_in, dev_p)
                count_in = jax.device_put(count_in, dev_p)
                radii_in = jax.device_put(radii_in, dev_p)
            if is_mcmc and mcmc_rng_in is not None and dev_p is not None:
                mcmc_rng_in = jax.device_put(mcmc_rng_in, dev_p)
        else:
            # Copy any un-owned external param array once so donate_argnums never
            # frees a caller-retained input buffer (e.g. pts passed to init).
            owned = self._owned_param_ids
            params_in = {
                k: (arr if id(arr) in owned else arr.copy()) for k, arr in raw_params.items()
            }
            m_in, v_in = exp_avgs, exp_avg_sqs

    should_refine_mcmc = False
    mcmc_noise_scale_arr: Array | None = None
    mcmc_noise_stop = float("inf")
    if is_mcmc:
        assert isinstance(self.strategy, MCMCStrategy)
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

    eff_normal_w = (
        float(self.cfg.normal_loss_weight)
        if (
            self.cfg.normal_loss_weight > 0.0
            and (self.cfg.normal_start_iter <= 0 or step > self.cfg.normal_start_iter)
        )
        else 0.0
    )
    eff_dist_w = (
        float(self.cfg.dist_loss_weight)
        if (
            self.cfg.dist_loss_weight > 0.0
            and (self.cfg.dist_start_iter <= 0 or step > self.cfg.dist_start_iter)
        )
        else 0.0
    )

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

    aux_key: tuple[Any, ...] | None = None
    aux_config: dict[str, Any] | None = None
    aux_in: tuple[Any, ...] | None = None
    post_mode = self.cfg.post_processing
    if has_aux:
        use_pose_opt = self.pose_module is not None
        has_radial = radial_coeffs is not None
        has_tangential = tangential_coeffs is not None
        depth_m = int(depth_points.shape[0]) if has_depth and depth_points is not None else 0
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
        scene_scale = self.scene_scale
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
        aux_config = {
            "camera_model": camera_model,
            "has_radial": has_radial,
            "has_tangential": has_tangential,
            "use_pose_opt": use_pose_opt,
            "post_mode": post_mode,
            "depth_m": depth_m,
            "depth_lambda": depth_w,
            "depth_loss_fn": (
                lambda pd, dp, dv, sc=scene_scale: depth_l1_loss(
                    _sample_depth_at_points(pd, dp), dv, scene_scale=sc
                )
            )
            if depth_m > 0
            else None,
            "bilateral_grid_tv_weight": bg_tv_w,
            "ppisp_reg_weight": ppisp_reg_w,
            "ppisp_cfg": ppisp_cfg,
            "pose_tx": pose_tx,
            "post_tx": post_tx,
        }
        img_ids_arr = (
            jnp.asarray(image_ids, dtype=jnp.int32).reshape(C)
            if image_ids is not None
            else jnp.zeros((C,), dtype=jnp.int32)
        )
        cam_ids_arr = (
            jnp.asarray(camera_ids, dtype=jnp.int32).reshape(C)
            if camera_ids is not None
            else jnp.zeros((C,), dtype=jnp.int32)
        )
        pose_embeds_val = (
            self.pose_module.embeds.get_value()
            if self.pose_module is not None
            else self._zero_f32_scalar
        )
        pose_state_val = self._pose_opt_state if pose_tx is not None else self._zero_f32_scalar
        if post_mode == "bilateral_grid" and self.bilateral_grid is not None:
            post_params_val: Any = self.bilateral_grid.grids.get_value()
        elif post_mode == "ppisp" and self.ppisp is not None:
            post_params_val = self.ppisp.param_dict()
        else:
            post_params_val = self._zero_f32_scalar
        post_state_val = self._post_opt_state if post_tx is not None else self._zero_f32_scalar
        aux_in = (
            pose_embeds_val,
            pose_state_val,
            post_params_val,
            post_state_val,
            img_ids_arr,
            cam_ids_arr,
            jnp.asarray(radial_coeffs, dtype=jnp.float32) if has_radial else self._zero_f32_scalar,
            jnp.asarray(tangential_coeffs, dtype=jnp.float32)
            if has_tangential
            else self._zero_f32_scalar,
            jnp.asarray(depth_points, dtype=jnp.float32)
            if has_depth and depth_points is not None
            else self._zero_f32_scalar,
            jnp.asarray(depth_values, dtype=jnp.float32)
            if has_depth and depth_values is not None
            else self._zero_f32_scalar,
        )

    can_dyn_sh = (
        _use_pallas(jnp.float32)
        and not bool(jax.config.jax_enable_x64)
        and not self.cfg.packed
        and 1 <= self.cfg.sh_degree <= 4
        and C == 1
        and cap > 0
        and type(self)._render_splats is trainer_cls._render_splats
        and "_render_splats" not in self.__dict__
        and not (has_aux and aux_config is not None and aux_config.get("use_pose_opt"))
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
    use_tile_bwd = float(self.cfg.tile_bwd_keep_ratio) < 1.0
    use_shn_v_gate = (
        float(self.cfg.shn_active_ratio) < 1.0
        and shn_mode in ("bfloat16_row", "rmsprop_row")
        and n > 0
        and C == 1
        and _use_pallas(jnp.float32)
    )
    if use_shn_v_gate and step >= int(self.cfg.shn_active_start_iter):
        upd_every = max(int(self.cfg.shn_active_update_every), 1)
        if self._shn_v_thr < 0.0 or ((step - int(self.cfg.shn_active_start_iter)) % upd_every == 0):
            q_val = 1.0 - float(self.cfg.shn_active_ratio)
            self._shn_v_thr = float(jnp.quantile(v_in["shN"][:n].reshape(-1), q_val))
            self._shn_v_thr_arr = jnp.asarray(self._shn_v_thr, dtype=jnp.float32)
    compiled_step = self._get_jit_step(
        cap=cap,
        c=C,
        height=height,
        width=width,
        sh_degree=self.cfg.sh_degree if can_dyn_sh else sh_degree,
        update_default_stats=update_default_stats,
        need_radii_stat=need_radii_stat,
        use_g2d_grad=use_g2d_grad,
        is_bucketed=is_bucketed,
        opt_hparams=tuple(opt_hparams_list),
        normal_loss_weight=eff_normal_w,
        dist_loss_weight=eff_dist_w,
        max_isects=max_isects_for_step,
        enable_mcmc_noise=is_mcmc,
        mcmc_noise_t=(
            float(self.strategy.noise_opacity_t)
            if is_mcmc and isinstance(self.strategy, MCMCStrategy)
            else 0.005
        ),
        mcmc_noise_k=(
            float(self.strategy.noise_opacity_k)
            if is_mcmc and isinstance(self.strategy, MCMCStrategy)
            else 100.0
        ),
        aux_key=aux_key,
        aux_config=aux_config,
        dynamic_sh_degree=can_dyn_sh,
        shn_moment_mode=shn_mode,
        enable_tile_bwd_sampling=use_tile_bwd,
        enable_shn_v_gate=use_shn_v_gate,
    )
    if self._n_scalar_cache is None or self._n_scalar_cache[0] != n:
        self._n_scalar_cache = (n, jnp.asarray(n, dtype=jnp.int32))
    n_arr = self._n_scalar_cache[1]

    extra_args: list[Any] = []
    if is_mcmc:
        assert mcmc_noise_scale_arr is not None and mcmc_rng_in is not None
        extra_args.extend((mcmc_noise_scale_arr, mcmc_rng_in))
    if has_aux:
        extra_args.append(aux_in)
    if self.cfg.mode == "2dgs" and (eff_normal_w > 0.0 or eff_dist_w > 0.0):
        nw_arr = self._reg_w_scalar_cache.get(eff_normal_w)
        if nw_arr is None:
            nw_arr = jnp.asarray(eff_normal_w, dtype=jnp.float32)
            self._reg_w_scalar_cache[eff_normal_w] = nw_arr
        dw_arr = self._reg_w_scalar_cache.get(eff_dist_w)
        if dw_arr is None:
            dw_arr = jnp.asarray(eff_dist_w, dtype=jnp.float32)
            self._reg_w_scalar_cache[eff_dist_w] = dw_arr
        extra_args.extend((nw_arr, dw_arr))
    if can_dyn_sh:
        sh_arr = self._sh_deg_scalar_cache.get(sh_degree)
        if sh_arr is None:
            sh_arr = jnp.asarray(sh_degree, dtype=jnp.int32)
            self._sh_deg_scalar_cache[sh_degree] = sh_arr
        extra_args.append(sh_arr)
    if shn_mode == "bfloat16":
        sr_val = (int(step) ^ ((int(self.cfg.seed) * 0x9E3779B9) & 0xFFFFFFFF)) & 0xFFFFFFFF
        if sr_val >= 0x80000000:
            sr_val -= 0x100000000
        extra_args.append(jnp.asarray(sr_val, dtype=jnp.int32))
    if use_tile_bwd:
        stop_tb = self.cfg.tile_bwd_stop_iter
        in_tb_win = step >= int(self.cfg.tile_bwd_start_iter) and (
            stop_tb is None or step < int(stop_tb)
        )
        eff_keep = float(self.cfg.tile_bwd_keep_ratio) if in_tb_win else 1.0
        tb_seed = (int(step) ^ ((int(self.cfg.seed) * 0x85EBCA6B) & 0xFFFFFFFF)) & 0xFFFFFFFF
        if tb_seed >= 0x80000000:
            tb_seed -= 0x100000000
        extra_args.extend(
            (
                jnp.asarray(eff_keep, dtype=jnp.float32),
                jnp.asarray(tb_seed, dtype=jnp.int32),
            )
        )
    if use_shn_v_gate:
        extra_args.append(self._shn_v_thr_arr)
    step_out = compiled_step(
        params_in,
        m_in,
        v_in,
        lrs,
        viewmats,
        Ks,
        target_rgb,
        grad2d_in,
        count_in,
        radii_in,
        n_arr,
        *extra_args,
    )
    (
        loss,
        new_params,
        new_exp_avgs,
        new_exp_avg_sqs,
        new_grad2d,
        new_count,
        new_radii_stat,
    ) = step_out[:7]
    out_idx = 7
    new_mcmc_rng: Array | None = None
    if is_mcmc:
        new_mcmc_rng = step_out[out_idx]
        out_idx += 1
    isect_stat = step_out[out_idx]
    if has_aux:
        new_pe, new_pe_st, new_pp, new_pp_st = step_out[out_idx + 1]
        if self.pose_module is not None and self._pose_tx is not None:
            self.pose_module.embeds.set_value(new_pe)
            self._pose_opt_state = new_pe_st
        if (
            post_mode == "bilateral_grid"
            and self.bilateral_grid is not None
            and self._post_tx is not None
        ):
            self.bilateral_grid.grids.set_value(new_pp)
            self._post_opt_state = new_pp_st
        elif post_mode == "ppisp" and self.ppisp is not None and self._post_tx is not None:
            self.ppisp.set_param_dict(new_pp)
            self._post_opt_state = new_pp_st

    should_check_pc = (
        sync_loss
        or step < 20
        or (step < 500 and step % 50 == 0)
        or step % 500 == 0
        or should_refine_mcmc
        or (
            is_default
            and update_default_stats
            and step > self.strategy.refine_start_iter
            and step % self.strategy.refine_every == 0
        )
    )
    synced_loss_val: float | None = None
    if should_check_pc:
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

    if is_bucketed:
        if not self._bucket_dirty:
            # The scene still holds its initial arrays or those of the last sync.
            self._release_synced_arrays(update_default_stats, need_radii_stat)
        should_refine_default = False
        should_post_prune_default = False
        should_reset_default = False
        if isinstance(self.strategy, DefaultStrategy):
            if update_default_stats:
                should_refine_default = (
                    step > self.strategy.refine_start_iter
                    and step % self.strategy.refine_every == 0
                    and step % self.strategy.reset_every >= self.strategy.pause_refine_after_reset
                )
                should_reset_default = step % self.strategy.reset_every == 0 and step > 0
            elif (
                self.strategy.post_prune_every > 0
                and step >= self.strategy.refine_stop_iter
                and step <= self.strategy.post_prune_stop_iter
                and step % self.strategy.post_prune_every == 0
            ):
                should_post_prune_default = True
                should_refine_default = True

        if (
            isinstance(self.strategy, DefaultStrategy)
            and should_reset_default
            and not should_refine_default
        ):
            v_clamped = max(1e-6, min(1.0 - 1e-6, float(self.strategy.prune_opa * 2.0)))
            max_logit = jnp.asarray(np.log(v_clamped / (1.0 - v_clamped)), dtype=jnp.float32)
            new_params["opacities"] = _gpu_reset_bucket_opacity(
                new_params.pop("opacities"), jnp.asarray(n, dtype=jnp.int32), max_logit
            )
            if "opacities" in new_exp_avgs:
                m_old = new_exp_avgs.pop("opacities")
                v_old = new_exp_avg_sqs.pop("opacities")
                m_shape, m_dtype = m_old.shape, m_old.dtype
                v_shape, v_dtype = v_old.shape, v_old.dtype
                dev_op = _array_device(m_old)
                del m_old, v_old
                new_exp_avgs["opacities"] = jnp.zeros(m_shape, dtype=m_dtype, device=dev_op)
                new_exp_avg_sqs["opacities"] = jnp.zeros(v_shape, dtype=v_dtype, device=dev_op)

        if should_refine_default:
            # Device refine: for single-component scenes without signal arrays, keep
            # counts, split noise, and component_index updates entirely on device (12B D2H).
            radii_dummy: Array | None = None if need_radii_stat else new_radii_stat
            trivial_scene = type(self.scene) is GaussianScene and self.scene._is_trivial_topology()

            self._syncing_bucket = True
            try:
                scene_scale_val = float(self.strategy_state["scene_scale"])
                refine_rng_key = _next_rng_key(self.strategy_state)
            finally:
                self._syncing_bucket = False

            def _next_default_cap(m: int) -> int:
                req = bucket_capacity(
                    m, min_bucket=self.cfg.bucket_min_size, step=self.cfg.bucket_step
                )
                # Hysteresis during active densification: avoid temporary post-reset
                # bucket shrink->re-grow bounces that recompile refine+train kernels.
                if step < self.strategy.refine_stop_iter and req < cap and m > cap // 2:
                    return cap
                return req

            assert isinstance(self.strategy, DefaultStrategy)
            target_budget_val: int | None = None
            if not should_post_prune_default and self.strategy.grow_budget_max is not None:
                n0_b = self.strategy_state.get("_budget_init_n")
                if n0_b is None:
                    n0_b = int(n)
                    self.strategy_state["_budget_init_n"] = n0_b
                t0_b = int(self.strategy.refine_start_iter)
                t1_b = max(int(self.strategy.refine_stop_iter), t0_b + 1)
                u_b = max(0.0, min(1.0, (step - t0_b) / (t1_b - t0_b)))
                n_max_b = max(int(self.strategy.grow_budget_max), int(n0_b))
                target_budget_val = round(n0_b + (n_max_b - n0_b) * (1.0 - (1.0 - u_b) ** 2))
            dev_ref = _array_device(new_params["means"]) if "means" in new_params else None
            g2d_ref = (
                jnp.zeros((cap,), dtype=jnp.float32, device=dev_ref)
                if should_post_prune_default
                else new_grad2d
            )
            cnt_ref = (
                jnp.zeros((cap,), dtype=jnp.float32, device=dev_ref)
                if should_post_prune_default
                else new_count
            )
            (
                means_new,
                scales_new,
                opas_new,
                src_idx_dev,
                valid_dev,
                keep_mom_dev,
                n_new,
                n_dupli,
                n_split,
                n_prune,
                events,
            ) = plan_default_refine_device(
                new_params.pop("means"),
                new_params.pop("scales"),
                new_params["quats"],
                new_params.pop("opacities"),
                g2d_ref,
                cnt_ref,
                new_radii_stat if (need_radii_stat and not should_post_prune_default) else None,
                n,
                _next_default_cap,
                scene_scale=scene_scale_val,
                step=step,
                should_reset=should_reset_default,
                grow_grad2d=(
                    float("inf") if should_post_prune_default else self.strategy.grow_grad2d
                ),
                grow_scale3d=self.strategy.grow_scale3d,
                grow_scale2d=self.strategy.grow_scale2d,
                prune_opa=(
                    self.strategy.post_prune_opa
                    if should_post_prune_default
                    else self.strategy.prune_opa
                ),
                prune_scale3d=self.strategy.prune_scale3d,
                prune_scale2d=self.strategy.prune_scale2d,
                refine_scale2d_stop_iter=self.strategy.refine_scale2d_stop_iter,
                reset_every=self.strategy.reset_every,
                revised_opacity=self.strategy.revised_opacity,
                target_budget=target_budget_val,
                need_events=not trivial_scene,
                rng_key=refine_rng_key,
            )
            del new_grad2d, new_count, new_radii_stat, g2d_ref, cnt_ref

            if trivial_scene:
                self._trivial_ci_dirty = True
            else:
                if "duplicate" in events and hasattr(self.scene, "on_duplicate"):
                    self.scene.on_duplicate(jnp.asarray(events["duplicate"], dtype=jnp.int32))
                if "split" in events and hasattr(self.scene, "on_split"):
                    sel_s, rest_s = events["split"]
                    self.scene.on_split(
                        jnp.asarray(sel_s, dtype=jnp.int32),
                        jnp.asarray(rest_s, dtype=jnp.int32),
                    )
                if "remove" in events and hasattr(self.scene, "on_remove"):
                    self.scene.on_remove(jnp.asarray(events["remove"], dtype=jnp.bool_))

            if self.strategy.verbose:
                print(
                    f"Step {step}: {n_dupli} duplicated, {n_split} split, "
                    f"{n_prune} pruned. Now having {n_new} GSs.",
                    flush=True,
                )

            if src_idx_dev is None:
                # Idle refine fast path: bucket capacity and all rows unchanged.
                next_cap = cap
                b_params = {
                    **new_params,
                    "means": means_new,
                    "scales": scales_new,
                    "opacities": opas_new,
                }
                b_m = new_exp_avgs
                b_v = new_exp_avg_sqs
                del means_new, scales_new, opas_new
            else:
                next_cap = int(src_idx_dev.shape[0])
                b_params = {
                    "means": means_new,
                    "scales": scales_new,
                    "opacities": opas_new,
                }
                del means_new, scales_new, opas_new
                for k_name in list(new_params.keys()):
                    old_arr = new_params.pop(k_name)
                    b_params[k_name] = _gpu_gather_bucket_param(
                        old_arr, src_idx_dev, valid_dev, pad_kind=k_name
                    )
                    del old_arr

                b_m = {}
                b_v = {}
                for k_name in list(new_exp_avgs.keys()):
                    old_m = new_exp_avgs.pop(k_name)
                    old_v = new_exp_avg_sqs.pop(k_name)
                    if should_reset_default and k_name == "opacities":
                        m_shape = (next_cap, *old_m.shape[1:])
                        v_shape = (next_cap, *old_v.shape[1:])
                        m_dtype, v_dtype = old_m.dtype, old_v.dtype
                        dev_op = _array_device(old_m)
                        del old_m, old_v
                        b_m[k_name] = jnp.zeros(m_shape, dtype=m_dtype, device=dev_op)
                        b_v[k_name] = jnp.zeros(v_shape, dtype=v_dtype, device=dev_op)
                    else:
                        b_m[k_name] = _gpu_gather_bucket_moment(old_m, src_idx_dev, keep_mom_dev)
                        del old_m
                        b_v[k_name] = _gpu_gather_bucket_moment(old_v, src_idx_dev, keep_mom_dev)
                        del old_v
                del src_idx_dev, valid_dev, keep_mom_dev

            dev_b_out = _array_device(b_params["means"]) if "means" in b_params else None
            if update_default_stats:
                b_grad2d = jnp.zeros((next_cap,), dtype=jnp.float32, device=dev_b_out)
                b_count = jnp.zeros((next_cap,), dtype=jnp.float32, device=dev_b_out)
            else:
                b_grad2d = self._take_dummy_stat("_dummy_grad2d_1", device=dev_b_out)
                b_count = self._take_dummy_stat("_dummy_count_1", device=dev_b_out)
            if need_radii_stat:
                b_radii = jnp.zeros((next_cap,), dtype=jnp.float32, device=dev_b_out)
            else:
                b_radii = (
                    radii_dummy
                    if radii_dummy is not None
                    else self._take_dummy_stat("_dummy_radii_1", device=dev_b_out)
                )

            self._bucket = {
                "n": n_new,
                "cap": next_cap,
                "update_default_stats": update_default_stats,
                "need_radii_stat": need_radii_stat,
                "has_mcmc_rng": False,
                "mcmc_rng_key": None,
                "param_ids": cur_param_ids,
                "params": b_params,
                "exp_avgs": b_m,
                "exp_avg_sqs": b_v,
                "grad2d": b_grad2d,
                "count": b_count,
                "radii": b_radii,
            }
            self._bucket_dirty = True
            self._owned_param_ids = set()
            n = n_new
        elif should_refine_mcmc:
            # Device MCMC refine: for single-component scenes without signal arrays, run
            # 2-level GPU multinomial + relocation + donated in-place sparse scatter when
            # cap == next_cap (~100x less traffic and zero CPU rng.choice stall).
            assert isinstance(self.strategy, MCMCStrategy)
            trivial_scene = type(self.scene) is GaussianScene and self.scene._is_trivial_topology()

            if trivial_scene:
                self._syncing_bucket = True
                try:
                    if new_mcmc_rng is not None:
                        self.strategy_state["_rng_key"] = new_mcmc_rng
                    cum_binoms = getattr(self, "_cum_binoms_dev", None)
                    if cum_binoms is None:
                        cum_binoms = jnp.cumsum(
                            jnp.asarray(self.strategy_state["binoms"], dtype=jnp.float32),
                            axis=0,
                        )
                        self._cum_binoms_dev = cum_binoms
                    mode_m, arrs_m, n_new, n_reloc, n_add = plan_mcmc_refine_gpu(
                        new_params.pop("scales"),
                        new_params.pop("opacities"),
                        cum_binoms,
                        n,
                        lambda m: bucket_capacity(
                            m,
                            min_bucket=self.cfg.bucket_min_size,
                            step=self.cfg.bucket_step,
                        ),
                        cap_max=self.strategy.cap_max,
                        min_opacity=self.strategy.min_opacity,
                        state=self.strategy_state,
                    )
                    post_rng_key = self.strategy_state.get("_rng_key")
                finally:
                    self._syncing_bucket = False

                self._trivial_ci_dirty = True
                if self.strategy.verbose:
                    print(
                        f"Step {step}: relocated {n_reloc}, added {n_add}. Now having {n_new} GSs.",
                        flush=True,
                    )

                if mode_m == "idle":
                    scales_new, opas_new = arrs_m
                    next_cap = cap
                    b_params = {**new_params, "scales": scales_new, "opacities": opas_new}
                    b_m = new_exp_avgs
                    b_v = new_exp_avg_sqs
                elif mode_m == "inplace":
                    (
                        scales_new,
                        opas_new,
                        dead_idx,
                        sampled_idx,
                        add_dst_idx,
                        add_src_idx,
                    ) = arrs_m
                    next_cap = cap
                    b_params = {"scales": scales_new, "opacities": opas_new}
                    del scales_new, opas_new
                    for k_name in list(new_params.keys()):
                        old_arr = new_params.pop(k_name)
                        b_params[k_name] = _gpu_mcmc_inplace_param(
                            old_arr, dead_idx, sampled_idx, add_dst_idx, add_src_idx
                        )
                        del old_arr
                    del dead_idx, add_src_idx

                    b_m = {}
                    b_v = {}
                    for k_name in list(new_exp_avgs.keys()):
                        old_m = new_exp_avgs.pop(k_name)
                        old_v = new_exp_avg_sqs.pop(k_name)
                        b_m[k_name] = _gpu_mcmc_inplace_moment(old_m, sampled_idx, add_dst_idx)
                        del old_m
                        b_v[k_name] = _gpu_mcmc_inplace_moment(old_v, sampled_idx, add_dst_idx)
                        del old_v
                    del sampled_idx, add_dst_idx
                else:
                    (
                        scales_new,
                        opas_new,
                        src_idx_p_dev,
                        src_idx_m_dev,
                        valid_dev,
                        keep_mom_dev,
                    ) = arrs_m
                    next_cap = int(src_idx_p_dev.shape[0])
                    b_params = {"scales": scales_new, "opacities": opas_new}
                    del scales_new, opas_new
                    for k_name in list(new_params.keys()):
                        old_arr = new_params.pop(k_name)
                        b_params[k_name] = _gpu_gather_bucket_param(
                            old_arr, src_idx_p_dev, valid_dev, pad_kind=k_name
                        )
                        del old_arr
                    del src_idx_p_dev, valid_dev

                    b_m = {}
                    b_v = {}
                    for k_name in list(new_exp_avgs.keys()):
                        old_m = new_exp_avgs.pop(k_name)
                        old_v = new_exp_avg_sqs.pop(k_name)
                        b_m[k_name] = _gpu_gather_bucket_moment(old_m, src_idx_m_dev, keep_mom_dev)
                        del old_m
                        b_v[k_name] = _gpu_gather_bucket_moment(old_v, src_idx_m_dev, keep_mom_dev)
                        del old_v
                    del src_idx_m_dev, keep_mom_dev
            else:
                self._syncing_bucket = True
                try:
                    if new_mcmc_rng is not None:
                        self.strategy_state["_rng_key"] = new_mcmc_rng
                    binoms_np = getattr(self, "_binoms_host_np", None)
                    if binoms_np is None:
                        binoms_np = np.asarray(self.strategy_state["binoms"], dtype=np.float32)
                        self._binoms_host_np = binoms_np
                    (
                        scales_new,
                        opas_new,
                        src_idx_p_dev,
                        src_idx_m_dev,
                        valid_dev,
                        keep_mom_dev,
                        n_new,
                        n_reloc,
                        n_add,
                        events,
                    ) = plan_mcmc_refine_device(
                        new_params.pop("scales"),
                        new_params.pop("opacities"),
                        binoms_np,
                        n,
                        lambda m: bucket_capacity(
                            m,
                            min_bucket=self.cfg.bucket_min_size,
                            step=self.cfg.bucket_step,
                        ),
                        cap_max=self.strategy.cap_max,
                        min_opacity=self.strategy.min_opacity,
                        state=self.strategy_state,
                    )
                    post_rng_key = self.strategy_state.get("_rng_key")
                finally:
                    self._syncing_bucket = False
                next_cap = int(src_idx_p_dev.shape[0])

                if "relocate" in events and hasattr(self.scene, "on_relocate"):
                    dead_ev, samp_ev = events["relocate"]
                    self.scene.on_relocate(
                        jnp.asarray(dead_ev, dtype=jnp.int32),
                        jnp.asarray(samp_ev, dtype=jnp.int32),
                    )
                if "sample_add" in events and hasattr(self.scene, "on_sample_add"):
                    self.scene.on_sample_add(jnp.asarray(events["sample_add"], dtype=jnp.int32))

                if self.strategy.verbose:
                    print(
                        f"Step {step}: relocated {n_reloc}, added {n_add}. Now having {n_new} GSs.",
                        flush=True,
                    )

                b_params = {"scales": scales_new, "opacities": opas_new}
                del scales_new, opas_new
                for k_name in list(new_params.keys()):
                    old_arr = new_params.pop(k_name)
                    b_params[k_name] = _gpu_gather_bucket_param(
                        old_arr, src_idx_p_dev, valid_dev, pad_kind=k_name
                    )
                    del old_arr
                del src_idx_p_dev, valid_dev

                b_m = {}
                b_v = {}
                for k_name in list(new_exp_avgs.keys()):
                    old_m = new_exp_avgs.pop(k_name)
                    old_v = new_exp_avg_sqs.pop(k_name)
                    b_m[k_name] = _gpu_gather_bucket_moment(old_m, src_idx_m_dev, keep_mom_dev)
                    del old_m
                    b_v[k_name] = _gpu_gather_bucket_moment(old_v, src_idx_m_dev, keep_mom_dev)
                    del old_v
                del src_idx_m_dev, keep_mom_dev

            if step < mcmc_noise_stop:
                lr_means_val = float(self.optimizers["means"].param_groups[0]["lr"])
                ns_val = lr_means_val * float(self.strategy.noise_lr)
                self._syncing_bucket = True
                try:
                    noise_subkey = _next_rng_key(self.strategy_state)
                    post_rng_key = self.strategy_state.get("_rng_key")
                finally:
                    self._syncing_bucket = False
                b_params["means"] = _inject_noise_means_bucket_jit(
                    b_params["means"],
                    b_params["scales"],
                    b_params["quats"],
                    b_params["opacities"],
                    noise_subkey,
                    jnp.asarray(ns_val, dtype=b_params["means"].dtype),
                    jnp.asarray(n_new, dtype=jnp.int32),
                    t=float(self.strategy.noise_opacity_t),
                    k=float(self.strategy.noise_opacity_k),
                )

            dev_m_out = _array_device(b_params["means"]) if "means" in b_params else None
            if post_rng_key is not None and dev_m_out is not None:
                post_rng_key = jax.device_put(post_rng_key, dev_m_out)
            self._bucket = {
                "n": n_new,
                "cap": next_cap,
                "update_default_stats": update_default_stats,
                "need_radii_stat": need_radii_stat,
                "has_mcmc_rng": True,
                "mcmc_rng_key": post_rng_key,
                "param_ids": cur_param_ids,
                "params": b_params,
                "exp_avgs": b_m,
                "exp_avg_sqs": b_v,
                "grad2d": new_grad2d,
                "count": new_count,
                "radii": new_radii_stat,
            }
            self._bucket_dirty = True
            self._owned_param_ids = set()
            n = n_new
        else:
            self._bucket = {
                "n": n,
                "cap": cap,
                "update_default_stats": update_default_stats,
                "need_radii_stat": need_radii_stat,
                "has_mcmc_rng": is_mcmc,
                "mcmc_rng_key": new_mcmc_rng,
                "param_ids": cur_param_ids,
                "params": new_params,
                "exp_avgs": new_exp_avgs,
                "exp_avg_sqs": new_exp_avg_sqs,
                "grad2d": new_grad2d,
                "count": new_count,
                "radii": new_radii_stat,
            }
            self._bucket_dirty = True
            self._owned_param_ids = set()
        self._maybe_morton_reorder_bucket(
            step, just_refined=(should_refine_default or should_refine_mcmc)
        )
    else:
        for name, opt in self.optimizers.items():
            if name not in new_params:
                continue
            group = opt.param_groups[0]
            p = group["params"][0]
            st = opt.state[opt._param_key(p)]
            st["exp_avg"] = new_exp_avgs[name]
            st["exp_avg_sq"] = new_exp_avg_sqs[name]
            updated_p = opt._set_value(p, new_params[name])
            if updated_p is not p:
                old_key = opt._param_key(p)
                group["params"][0] = updated_p
                opt.state[opt._param_key(updated_p)] = opt.state.pop(old_key)
                self.scene.splats[name] = updated_p
        self._owned_param_ids = {id(v) for v in new_params.values()}

        if is_default:
            if update_default_stats:
                self.strategy_state["grad2d"] = new_grad2d
                self.strategy_state["count"] = new_count
                if need_radii_stat:
                    self.strategy_state["radii"] = new_radii_stat
                else:
                    self._dummy_radii_1 = new_radii_stat
                assert isinstance(self.strategy, DefaultStrategy)
                should_refine = (
                    step > self.strategy.refine_start_iter
                    and step % self.strategy.refine_every == 0
                    and step % self.strategy.reset_every >= self.strategy.pause_refine_after_reset
                )
                should_reset = step % self.strategy.reset_every == 0 and step > 0
                if should_refine or should_reset:
                    n_dupli, n_split, n_prune = self.strategy._refine_and_reset_fused(
                        self.scene.splats,
                        self.optimizers,
                        self.strategy_state,
                        step,
                        should_refine=should_refine,
                        should_reset=should_reset,
                        scene=self.scene,
                    )
                    n = self._raw_num_gaussians()
                    if should_refine and self.strategy.verbose:
                        print(
                            f"Step {step}: {n_dupli} duplicated, {n_split} split, "
                            f"{n_prune} pruned. Now having {n} GSs.",
                            flush=True,
                        )
            else:
                self._dummy_grad2d_1 = new_grad2d
                self._dummy_count_1 = new_count
                self._dummy_radii_1 = new_radii_stat
        else:
            self._dummy_grad2d_1 = new_grad2d
            self._dummy_count_1 = new_count
            self._dummy_radii_1 = new_radii_stat
            if should_refine_mcmc:
                assert isinstance(self.strategy, MCMCStrategy)
                lr_means = self.optimizers["means"].param_groups[0]["lr"]
                self.strategy.step_post_backward(
                    self.scene.splats,
                    self.optimizers,
                    self.strategy_state,
                    step,
                    {},
                    lr=lr_means,
                    scene=self.scene,
                )
                n = self._raw_num_gaussians()
            elif new_mcmc_rng is not None:
                self.strategy_state["_rng_key"] = new_mcmc_rng

    return {
        "loss": (synced_loss_val if synced_loss_val is not None else float(loss))
        if sync_loss
        else loss,
        "num_gaussians": n,
    }
