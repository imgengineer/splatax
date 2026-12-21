# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compiled step, render dispatch, packed-count, and aux-grad builders for Trainer."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

from .._ops import _use_cute, _use_pallas
from ..losses import (
    depth_l1_loss,
    fused_l1_ssim_loss,
    opacity_reg_loss,
    scale_reg_loss,
    total_variation_loss,
)
from ..rendering import rasterization, rasterization_2dgs
from ._bucket_sync import _make_pure_render_splats_fn
from ._config import _sample_depth_at_points
from ._step import build_compiled_train_step
from .modules import (
    PPISPConfig,
    apply_bilateral_grid,
    apply_pose_deltas_to_viewmats,
    apply_ppisp,
    ppisp_regularization_loss,
)


def get_trainer_jit_step(
    trainer: Any,
    *,
    trainer_cls: type[Any],
    shared_cache: OrderedDict[Any, Callable[..., Any]],
    shared_maxsize: int,
    cap: int,
    c: int,
    height: int,
    width: int,
    sh_degree: int,
    update_default_stats: bool,
    need_radii_stat: bool,
    use_g2d_grad: bool,
    is_bucketed: bool,
    opt_hparams: tuple[tuple[str, float, float, float], ...],
    normal_loss_weight: float = 0.0,
    dist_loss_weight: float = 0.0,
    max_isects: int | None = None,
    enable_mcmc_noise: bool = False,
    mcmc_noise_t: float = 0.005,
    mcmc_noise_k: float = 100.0,
    aux_key: tuple[Any, ...] | None = None,
    aux_config: dict[str, Any] | None = None,
    dynamic_sh_degree: bool = False,
    shn_moment_mode: Literal["float32", "bfloat16", "bfloat16_row", "rmsprop_row"] = "float32",
    enable_tile_bwd_sampling: bool = False,
    enable_shn_v_gate: bool = False,
):
    use_pallas_f32 = _use_pallas(jnp.float32)
    use_cute_f32 = _use_cute(jnp.float32)
    can_fuse6 = (
        len(opt_hparams) == 6 and len({(b1, b2, eps) for _, b1, b2, eps in opt_hparams}) == 1
    )
    fused6_backend: Literal["none", "pallas", "cute"] = (
        "pallas"
        if (can_fuse6 and use_pallas_f32)
        else ("cute" if (can_fuse6 and use_cute_f32) else "none")
    )
    is_2dgs = trainer.cfg.mode == "2dgs"
    need_2d_geom = is_2dgs and (float(normal_loss_weight) > 0.0 or float(dist_loss_weight) > 0.0)
    key = (
        cap,
        c,
        height,
        width,
        sh_degree,
        update_default_stats,
        need_radii_stat,
        use_g2d_grad,
        is_bucketed,
        use_cute_f32,
        use_pallas_f32,
        fused6_backend,
        opt_hparams,
        need_2d_geom,
        max_isects,
        bool(enable_mcmc_noise),
        float(mcmc_noise_t) if enable_mcmc_noise else 0.0,
        float(mcmc_noise_k) if enable_mcmc_noise else 0.0,
        aux_key,
        bool(dynamic_sh_degree),
        shn_moment_mode,
        bool(enable_tile_bwd_sampling),
        bool(enable_shn_v_gate),
    )
    fn = trainer._jit_step_cache.get(key)
    if fn is not None:
        trainer._jit_step_cache.move_to_end(key)
        return fn
    can_share = (
        aux_config is None
        and type(trainer)._render_splats is trainer_cls._render_splats
        and "_render_splats" not in trainer.__dict__
    )
    # Only the fused trainer tail (and fused projection Adam) can consume partially written
    # projection gradients. When scale_reg > 0, scales updates all active rows in fused Adam.
    fuse_projection_activations = (
        can_share
        and (
            (fused6_backend == "pallas" and trainer.cfg.mode in ("3dgs", "2dgs"))
            or (fused6_backend == "cute" and trainer.cfg.mode == "3dgs")
        )
        and trainer.cfg.strategy in ("default", "mcmc")
        and not trainer.cfg.packed
    )
    visible_only_projection = (
        fused6_backend == "pallas"
        and trainer.cfg.mode in ("3dgs", "2dgs")
        and trainer.cfg.strategy in ("default", "mcmc")
        and (trainer.cfg.scale_reg == 0.0 or (fuse_projection_activations and sh_degree > 0))
    ) or (
        fused6_backend == "cute"
        and trainer.cfg.mode in ("3dgs", "2dgs")
        and trainer.cfg.strategy in ("default", "mcmc")
        and (trainer.cfg.scale_reg == 0.0 or (fuse_projection_activations and sh_degree > 0))
    )
    shared_key: Any = None
    if can_share:
        shared_key = (
            trainer.cfg.mode,
            bool(trainer.cfg.packed),
            bool(trainer.cfg.absgrad),
            int(trainer.cfg.tile_size),
            bool(trainer.cfg.antialiased),
            bool(trainer.cfg.deterministic),
            None if trainer.cfg.near_plane is None else float(trainer.cfg.near_plane),
            None if trainer.cfg.far_plane is None else float(trainer.cfg.far_plane),
            float(trainer.cfg.ssim_lambda),
            float(trainer.cfg.opacity_reg),
            float(trainer.cfg.scale_reg),
            bool(jax.config.jax_enable_x64),
            visible_only_projection,
            fuse_projection_activations,
            key,
        )
        fn = shared_cache.get(shared_key)
        if fn is not None:
            shared_cache.move_to_end(shared_key)
    if fn is None:
        render_fn = (
            _make_pure_render_splats_fn(
                mode=trainer.cfg.mode,
                packed=bool(trainer.cfg.packed),
                absgrad=bool(trainer.cfg.absgrad),
                tile_size=int(trainer.cfg.tile_size),
                antialiased=bool(trainer.cfg.antialiased),
                deterministic=bool(trainer.cfg.deterministic),
                near_plane=trainer.cfg.near_plane,
                far_plane=trainer.cfg.far_plane,
                visible_only_projection=visible_only_projection,
            )
            if can_share
            else trainer._render_splats
        )
        fn = build_compiled_train_step(
            render_splats_fn=render_fn,
            is_2dgs=is_2dgs,
            cap=cap,
            c=c,
            height=height,
            width=width,
            sh_degree=sh_degree,
            ssim_lambda=float(trainer.cfg.ssim_lambda),
            opacity_reg=float(trainer.cfg.opacity_reg),
            scale_reg=float(trainer.cfg.scale_reg),
            normal_loss_weight=float(normal_loss_weight),
            dist_loss_weight=float(dist_loss_weight),
            dynamic_2d_weights=need_2d_geom,
            dynamic_sh_degree=bool(dynamic_sh_degree),
            update_default_stats=update_default_stats,
            need_radii_stat=need_radii_stat,
            use_g2d_grad=use_g2d_grad,
            is_bucketed=is_bucketed,
            fused6_backend=fused6_backend,
            fuse_projection_activations=fuse_projection_activations,
            antialiased=bool(trainer.cfg.antialiased),
            absgrad=bool(trainer.cfg.absgrad),
            opt_hparams=opt_hparams,
            max_isects=max_isects,
            enable_mcmc_noise=enable_mcmc_noise,
            mcmc_noise_t=mcmc_noise_t,
            mcmc_noise_k=mcmc_noise_k,
            aux_config=aux_config,
            shn_moment_mode=shn_moment_mode,
            enable_tile_bwd_sampling=bool(enable_tile_bwd_sampling),
            tile_size=int(trainer.cfg.tile_size),
            enable_shn_v_gate=bool(enable_shn_v_gate),
        )
        if can_share:
            shared_cache[shared_key] = fn
            while len(shared_cache) > shared_maxsize:
                _, s_evicted = shared_cache.popitem(last=False)
                if hasattr(s_evicted, "clear_cache"):
                    s_evicted.clear_cache()
    trainer._jit_step_cache[key] = fn
    max_sz = int(trainer.cfg.jit_cache_maxsize)
    if max_sz > 0:
        while len(trainer._jit_step_cache) > max_sz:
            _, evicted = trainer._jit_step_cache.popitem(last=False)
            if not can_share and hasattr(evicted, "clear_cache"):
                evicted.clear_cache()
    return fn


def render_trainer_splats(
    trainer: Any,
    *,
    splats: dict[str, Any],
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    sh_degree: int,
    means2d_grad_carrier: Array | None = None,
    gradient_2dgs_carrier: Array | None = None,
    scales_activated: Array | None = None,
    opacities_activated: Array | None = None,
    render_mode_override: str | None = None,
    distloss_override: bool | None = None,
    max_isects: int | None = None,
    camera_model: str = "pinhole",
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    _skip_shN_grad: bool = False,
    _compute_cam_grad: bool = True,
    _has_alpha_grad: bool = True,
    _means_sh: Array | None = None,
    _skip_isect_tail: bool = False,
    _defer_sh_bwd: bool = False,
    _packed_slots: tuple[Array, int] | None = None,
    _active_sh_degree: Array | None = None,
    _shn_v_gate: tuple[Array, Array] | None = None,
    _skip_aux_outputs: bool = False,
    _skip_median: bool = False,
    _camera_space_normals: bool = False,
    _skip_depth_normal: bool = False,
):
    if splats is trainer.scene.splats and trainer._bucket_dirty and not trainer._syncing_bucket:
        trainer._flush_bucket()
    means = (
        splats["means"].get_value()
        if isinstance(splats["means"], nnx.Variable)
        else splats["means"]
    )
    quats = (
        splats["quats"].get_value()
        if isinstance(splats["quats"], nnx.Variable)
        else splats["quats"]
    )
    if scales_activated is not None:
        scales = scales_activated
    else:
        scales = jnp.exp(
            splats["scales"].get_value()
            if isinstance(splats["scales"], nnx.Variable)
            else splats["scales"]
        )
    if opacities_activated is not None:
        opacities = opacities_activated
    else:
        opacities = jax.nn.sigmoid(
            splats["opacities"].get_value()
            if isinstance(splats["opacities"], nnx.Variable)
            else splats["opacities"]
        )
    sh0 = splats["sh0"].get_value() if isinstance(splats["sh0"], nnx.Variable) else splats["sh0"]
    shN = splats["shN"].get_value() if isinstance(splats["shN"], nnx.Variable) else splats["shN"]
    colors: Any = (sh0, shN) if not trainer.cfg.packed else jnp.concatenate([sh0, shN], axis=1)

    if trainer.cfg.mode == "2dgs":
        need_2dgs_geom = trainer.cfg.normal_loss_weight > 0.0 or trainer.cfg.dist_loss_weight > 0.0
        rmode_2d = render_mode_override or ("RGB+ED" if need_2dgs_geom else "RGB")
        use_dist_2d = (
            bool(distloss_override)
            if distloss_override is not None
            else (trainer.cfg.dist_loss_weight > 0.0)
        )
        near_2d = 0.2 if trainer.cfg.near_plane is None else float(trainer.cfg.near_plane)
        far_2d = 200.0 if trainer.cfg.far_plane is None else float(trainer.cfg.far_plane)
        return rasterization_2dgs(
            means=means,
            quats=quats,
            scales=scales,
            opacities=opacities,
            colors=colors,
            viewmats=viewmats,
            Ks=Ks,
            width=width,
            height=height,
            near_plane=near_2d,
            far_plane=far_2d,
            sh_degree=sh_degree,
            render_mode=rmode_2d,  # type: ignore[arg-type]
            packed=trainer.cfg.packed,
            absgrad=trainer.cfg.absgrad,
            distloss=use_dist_2d,
            tile_size=trainer.cfg.tile_size,
            max_isects=max_isects,
            gradient_2dgs_carrier=gradient_2dgs_carrier,
            _skip_shN_grad=_skip_shN_grad,
            _compute_cam_grad=_compute_cam_grad,
            _means_sh=_means_sh,
            _skip_isect_tail=_skip_isect_tail,
            _defer_sh_bwd=_defer_sh_bwd,
            _packed_slots=_packed_slots,
            _active_sh_degree=_active_sh_degree,
            _shn_v_gate=_shn_v_gate,
            _skip_aux_outputs=_skip_aux_outputs,
            _skip_median=_skip_median,
            _camera_space_normals=_camera_space_normals,
            _skip_depth_normal=_skip_depth_normal,
        )

    has_non_pinhole = (
        camera_model != "pinhole" or radial_coeffs is not None or tangential_coeffs is not None
    )
    use_ut = (trainer.cfg.mode == "3dgut") or has_non_pinhole
    near_3d = 0.01 if trainer.cfg.near_plane is None else float(trainer.cfg.near_plane)
    far_3d = 1e10 if trainer.cfg.far_plane is None else float(trainer.cfg.far_plane)
    return rasterization(
        means=means,
        quats=quats,
        scales=scales,
        opacities=opacities,
        colors=colors,
        viewmats=viewmats,
        Ks=Ks,
        width=width,
        height=height,
        near_plane=near_3d,
        far_plane=far_3d,
        sh_degree=sh_degree,
        render_mode=render_mode_override or "RGB",  # type: ignore[arg-type]
        packed=trainer.cfg.packed,
        absgrad=trainer.cfg.absgrad,
        tile_size=trainer.cfg.tile_size,
        max_isects=max_isects,
        rasterize_mode="antialiased" if trainer.cfg.antialiased else "classic",
        with_ut=use_ut,
        with_eval3d=use_ut,
        camera_model=camera_model,  # type: ignore[arg-type]
        radial_coeffs=radial_coeffs,
        tangential_coeffs=tangential_coeffs,
        means2d_grad_carrier=means2d_grad_carrier,
        deterministic=trainer.cfg.deterministic,
        _skip_shN_grad=_skip_shN_grad,
        _compute_cam_grad=_compute_cam_grad,
        _has_alpha_grad=_has_alpha_grad,
        _means_sh=_means_sh,
        _skip_isect_tail=_skip_isect_tail,
        _defer_sh_bwd=_defer_sh_bwd,
        _packed_slots=_packed_slots,
        _active_sh_degree=_active_sh_degree,
        _shn_v_gate=_shn_v_gate,
    )


def get_trainer_packed_count_fn(
    trainer: Any,
    *,
    n: int,
    c: int,
    height: int,
    width: int,
    camera_model: str,
    use_pose_opt: bool,
):
    key = (
        "packed_count",
        n,
        c,
        height,
        width,
        camera_model,
        use_pose_opt,
        trainer.cfg.mode,
        bool(trainer.cfg.antialiased),
        trainer.cfg.near_plane,
        trainer.cfg.far_plane,
    )
    fn = trainer._jit_step_cache.get(key)
    if fn is not None:
        trainer._jit_step_cache.move_to_end(key)
        return fn

    is_2dgs = trainer.cfg.mode == "2dgs"
    calc_comp = bool(trainer.cfg.antialiased)
    near_2d = 0.2 if trainer.cfg.near_plane is None else float(trainer.cfg.near_plane)
    far_2d = 200.0 if trainer.cfg.far_plane is None else float(trainer.cfg.far_plane)
    near_3d = 0.01 if trainer.cfg.near_plane is None else float(trainer.cfg.near_plane)
    far_3d = 1e10 if trainer.cfg.far_plane is None else float(trainer.cfg.far_plane)

    from ..pallas.projection import fully_fused_projection_pallas
    from ..pallas.projection_2dgs import fully_fused_projection_2dgs_pallas

    @jax.jit
    def _count(means, quats, raw_scales, raw_opacities, pose_embeds, viewmats, Ks, image_ids):
        vm_eff = (
            apply_pose_deltas_to_viewmats(pose_embeds, viewmats, image_ids)
            if use_pose_opt
            else viewmats
        )
        scales = jnp.exp(raw_scales)
        if is_2dgs:
            return fully_fused_projection_2dgs_pallas(
                means,
                quats,
                scales,
                vm_eff,
                Ks,
                width,
                height,
                near_plane=near_2d,
                far_plane=far_2d,
                compute_cam_grad=False,
                packed=True,
                count_only=True,
            )
        opacities = jax.nn.sigmoid(raw_opacities)
        return fully_fused_projection_pallas(
            means,
            None,
            quats,
            scales,
            vm_eff,
            Ks,
            width,
            height,
            near_plane=near_3d,
            far_plane=far_3d,
            calc_compensations=calc_comp,
            camera_model=camera_model,
            opacities=opacities,
            compute_cam_grad=False,
            packed=True,
            count_only=True,
        )

    return trainer._cache_put_jit(key, _count)


def get_trainer_aux_jit_fn(
    trainer: Any,
    *,
    n: int,
    c: int,
    height: int,
    width: int,
    sh_degree: int,
    camera_model: str,
    has_radial: bool,
    has_tangential: bool,
    use_pose_opt: bool,
    post_mode: Literal["none", "bilateral_grid", "ppisp"],
    depth_m: int,
    max_isects: int | None = None,
    packed_cap: int | None = None,
):
    key = (
        "aux",
        n,
        c,
        height,
        width,
        sh_degree,
        camera_model,
        has_radial,
        has_tangential,
        use_pose_opt,
        post_mode,
        depth_m,
        _use_cute(jnp.float32),
        _use_pallas(jnp.float32),
        float(trainer.cfg.normal_loss_weight),
        float(trainer.cfg.dist_loss_weight),
        float(trainer.cfg.depth_lambda) if depth_m > 0 else 0.0,
        max_isects,
        packed_cap,
    )
    fn = trainer._jit_step_cache.get(key)
    if fn is not None:
        trainer._jit_step_cache.move_to_end(key)
        return fn

    is_2dgs = trainer.cfg.mode == "2dgs"
    ssim_lambda = float(trainer.cfg.ssim_lambda)
    opacity_reg = float(trainer.cfg.opacity_reg)
    scale_reg = float(trainer.cfg.scale_reg)
    normal_w = float(trainer.cfg.normal_loss_weight)
    dist_w = float(trainer.cfg.dist_loss_weight)
    depth_w = float(trainer.cfg.depth_lambda)
    bg_tv_w = float(trainer.cfg.bilateral_grid_tv_weight)
    ppisp_reg_w = float(trainer.cfg.ppisp_reg_weight)
    ppisp_cfg = trainer.ppisp.config if trainer.ppisp is not None else PPISPConfig()
    scene_scale = trainer.scene_scale

    @jax.jit
    def _aux_val_and_grad(
        p_dict,
        c_m2d,
        c_g2d,
        pose_embeds,
        post_params,
        viewmats,
        Ks,
        target_rgb,
        image_ids,
        camera_ids,
        radial_coeffs,
        tangential_coeffs,
        depth_points,
        depth_values,
        packed_slots_arr,
    ):
        packed_slots = None if packed_cap is None else (packed_slots_arr, packed_cap)

        def _loss_fn(p_d, cm, cg, pe, pp):
            vm_eff = (
                apply_pose_deltas_to_viewmats(pe, viewmats, image_ids) if use_pose_opt else viewmats
            )
            out = trainer._render_splats(
                splats=p_d,
                viewmats=vm_eff,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree,
                means2d_grad_carrier=cm,
                gradient_2dgs_carrier=cg,
                render_mode_override="RGB+ED" if depth_m > 0 else None,
                max_isects=max_isects,
                camera_model=camera_model,
                radial_coeffs=radial_coeffs if has_radial else None,
                tangential_coeffs=tangential_coeffs if has_tangential else None,
                _compute_cam_grad=use_pose_opt,
                _has_alpha_grad=False,
                _skip_isect_tail=True,
                _packed_slots=packed_slots,
            )
            renders = out[0][..., :3]
            info = out[-1]
            if post_mode == "bilateral_grid":
                renders = apply_bilateral_grid(pp, renders, image_ids)
            elif post_mode == "ppisp":
                renders = apply_ppisp(pp, renders, image_ids, camera_ids)

            loss = fused_l1_ssim_loss(renders, target_rgb, ssim_lambda=ssim_lambda)
            if is_2dgs:
                if normal_w > 0.0 and out[3] is not None:
                    n_dot = jnp.sum(out[2] * jax.lax.stop_gradient(out[3]), axis=-1)
                    loss = loss + normal_w * jnp.mean(1.0 - n_dot)
                if dist_w > 0.0 and out[4] is not None:
                    loss = loss + dist_w * jnp.mean(out[4])
            if depth_m > 0:
                pred_depth = out[0][0, ..., 3]
                sampled = _sample_depth_at_points(pred_depth, depth_points)
                loss = loss + depth_w * depth_l1_loss(
                    sampled, depth_values, scene_scale=scene_scale
                )
            if post_mode == "bilateral_grid" and bg_tv_w > 0.0:
                loss = loss + bg_tv_w * total_variation_loss(pp)
            elif post_mode == "ppisp" and ppisp_reg_w > 0.0:
                loss = loss + ppisp_reg_w * ppisp_regularization_loss(pp, ppisp_cfg)
            if opacity_reg > 0.0:
                loss = loss + opacity_reg * opacity_reg_loss(p_d["opacities"])
            if scale_reg > 0.0:
                loss = loss + scale_reg * scale_reg_loss(p_d["scales"])
            isect_stat = jnp.stack([info["max_isects_required"], info["isect_overflow"]]).astype(
                jnp.int32
            )
            if packed_cap is not None:
                return loss, (
                    info["radii"],
                    isect_stat,
                    info.get("batch_ids"),
                    info["camera_ids"],
                    info["gaussian_ids"],
                )
            return loss, (info["radii"], isect_stat, None, None, None)

        return jax.value_and_grad(_loss_fn, argnums=(0, 1, 2, 3, 4), has_aux=True)(
            p_dict, c_m2d, c_g2d, pose_embeds, post_params
        )

    return trainer._cache_put_jit(key, _aux_val_and_grad)
