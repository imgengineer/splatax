# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Compiled step, render dispatch, packed-count, and aux-grad builders for Trainer."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Literal

import jax
import jax.numpy as jnp

from .._src.backend import use_cute, use_pallas
from ..nn._image_modules import apply_pose_deltas_to_viewmats
from ._loss import LossConfig, image_loss, regularize_splats
from ._render import make_trainer_render
from ._step import _intersection_stats, build_compiled_train_step
from ._step_types import LossInputs, StepSpec, TrainBatch


def get_trainer_jit_step(
    trainer: Any,
    *,
    trainer_cls: type[Any],
    shared_cache: OrderedDict[Any, Callable[..., Any]],
    shared_maxsize: int,
    spec: StepSpec,
    aux_key: tuple[Any, ...] | None,
):
    opt_hparams = spec.opt_hparams
    use_pallas_f32 = use_pallas(jnp.float32)
    use_cute_f32 = use_cute(jnp.float32)
    can_fuse6 = (
        len(opt_hparams) == 6 and len({(b1, b2, eps) for _, b1, b2, eps in opt_hparams}) == 1
    )
    fused6_backend: Literal["none", "pallas", "cute"] = (
        "pallas"
        if (can_fuse6 and use_pallas_f32)
        else ("cute" if (can_fuse6 and use_cute_f32) else "none")
    )
    is_2dgs = trainer.cfg.mode == "2dgs"
    key = (spec, use_cute_f32, use_pallas_f32, fused6_backend, aux_key)
    fn = trainer._jit_step_cache.get(key)
    if fn is not None:
        trainer._jit_step_cache.move_to_end(key)
        return fn
    can_share = (
        not spec.has_aux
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
        fused6_backend in ("pallas", "cute")
        and trainer.cfg.mode in ("3dgs", "2dgs")
        and trainer.cfg.strategy in ("default", "mcmc")
        and (trainer.cfg.scale_reg == 0.0 or (fuse_projection_activations and spec.sh_degree > 0))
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
            trainer.cfg.normal_loss_depth,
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
            make_trainer_render(trainer.cfg, visible_only_projection=visible_only_projection)
            if can_share
            else trainer._render_splats
        )
        fn = build_compiled_train_step(
            spec=spec,
            render_splats_fn=render_fn,
            is_2dgs=is_2dgs,
            loss_cfg=LossConfig.from_trainer(trainer),
            fused6_backend=fused6_backend,
            fuse_projection_activations=fuse_projection_activations,
            antialiased=trainer.cfg.antialiased,
            absgrad=trainer.cfg.absgrad,
            pose_tx=trainer._pose_tx,
            post_tx=trainer._post_tx,
            tile_size=trainer.cfg.tile_size,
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

    from .._src.pallas.projection import fully_fused_projection_pallas
    from .._src.pallas.projection_2dgs import fully_fused_projection_2dgs_pallas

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


def get_trainer_loss_and_grad(
    trainer: Any,
    *,
    n: int,
    batch: TrainBatch,
    sh_degree: int,
    camera_model: str,
    geometry_weights: tuple[float, float],
    compiled: bool,
    max_isects: int | None = None,
    packed_cap: int | None = None,
):
    height, width = batch.target_rgb.shape[-3:-1]
    depth_m = batch.depth_values.shape[-1] if batch.depth_values is not None else 0
    use_pose_opt = trainer.pose_module is not None
    key = (
        "aux",
        n,
        batch.viewmats.shape[0],
        height,
        width,
        sh_degree,
        camera_model,
        batch.radial_coeffs is not None,
        batch.tangential_coeffs is not None,
        use_pose_opt,
        trainer.cfg.post_processing,
        depth_m,
        use_cute(jnp.float32),
        use_pallas(jnp.float32),
        geometry_weights,
        float(trainer.cfg.depth_lambda) if depth_m > 0 else 0.0,
        max_isects,
        packed_cap,
    )
    fn = trainer._jit_step_cache.get(key) if compiled else None
    if fn is not None:
        trainer._jit_step_cache.move_to_end(key)
        return fn

    loss_cfg = LossConfig.from_trainer(trainer)
    normal_w, dist_w = geometry_weights
    use_geom = trainer.cfg.mode == "2dgs" and (normal_w > 0 or dist_w > 0)

    def _loss_and_grad(values: LossInputs, batch: TrainBatch, packed_slots_arr, pending_isects):
        packed_slots = None if packed_cap is None else (packed_slots_arr, packed_cap)

        def _loss_fn(args: LossInputs):
            vm_eff = (
                apply_pose_deltas_to_viewmats(args.pose_embeds, batch.viewmats, batch.image_ids)
                if use_pose_opt
                else batch.viewmats
            )
            out = trainer._render_splats(
                splats=args.params,
                viewmats=vm_eff,
                Ks=batch.Ks,
                width=width,
                height=height,
                sh_degree=sh_degree,
                means2d_grad_carrier=args.means2d,
                gradient_2dgs_carrier=args.gradient_2dgs,
                render_mode_override=(
                    loss_cfg.geometry_render_mode if depth_m or normal_w or dist_w else "RGB"
                ),
                distloss_override=dist_w > 0,
                max_isects=max_isects,
                camera_model=camera_model,
                radial_coeffs=batch.radial_coeffs,
                tangential_coeffs=batch.tangential_coeffs,
                _compute_cam_grad=use_pose_opt,
                _has_alpha_grad=not compiled,
                _skip_isect_tail=compiled,
                _packed_slots=packed_slots,
            )
            loss = image_loss(
                out,
                batch,
                loss_cfg,
                post_params=args.post_params,
                geometry_weights=geometry_weights if use_geom else None,
            )
            loss = regularize_splats(
                loss, loss_cfg, args.params["scales"], args.params["opacities"]
            )
            info = out[-1]
            if not compiled:
                return loss, (info, None)
            # Keep the large intersection buffers inside the compiled computation.
            isect_stat = _intersection_stats(info, loss, pending_isects)
            compact = {"radii": info["radii"]}
            if packed_cap is not None:
                for name in ("batch_ids", "camera_ids", "gaussian_ids"):
                    if info.get(name) is not None:
                        compact[name] = info[name]
            return loss, (compact, isect_stat)

        return jax.value_and_grad(_loss_fn, has_aux=True)(values)

    if not compiled:
        return _loss_and_grad
    return trainer._cache_put_jit(key, jax.jit(_loss_and_grad))
