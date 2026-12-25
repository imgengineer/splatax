# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Builders and caches of the compiled functions of :class:`~splatax.train.Trainer`."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable
from typing import Any, Literal

import jax
import jax.numpy as jnp

from .._src.backend import use_cute, use_pallas
from ..nn._image_modules import apply_pose_deltas_to_viewmats
from ..rendering._common import StepOptions
from ..rendering._gaussians_2d import render_2d
from ..rendering._gaussians_3d import render_3d
from ._loss import LossConfig, image_loss, regularize_splats
from ._render import render_config
from ._step import _intersection_stats, activated, build_compiled_train_step
from ._step_types import LossInputs, StepSpec, TrainBatch


def get_trainer_jit_step(
    trainer: Any,
    *,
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
    key = (spec, use_cute_f32, use_pallas_f32, fused6_backend, aux_key)
    fn = trainer._jit_step_cache.get(key)
    if fn is not None:
        trainer._jit_step_cache.move_to_end(key)
        return fn
    can_share = not spec.has_aux
    # Only the fused trainer tail (and fused projection Adam) can consume partially written
    # projection gradients. When scale_reg > 0, scales updates all active rows in fused Adam.
    fuse_projection_activations = (
        can_share
        and (
            (fused6_backend == "pallas" and trainer.cfg.mode in ("3dgs", "2dgs"))
            or (fused6_backend == "cute" and trainer.cfg.mode == "3dgs")
        )
        and trainer.cfg.strategy in ("default", "mcmc")
    )
    visible_only = (
        fused6_backend in ("pallas", "cute")
        and trainer.cfg.mode in ("3dgs", "2dgs")
        and trainer.cfg.strategy in ("default", "mcmc")
        and (trainer.cfg.scale_reg == 0.0 or (fuse_projection_activations and spec.sh_degree > 0))
    )
    shared_key: Any = None
    if can_share:
        shared_key = (
            trainer.cfg.mode,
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
            visible_only,
            fuse_projection_activations,
            key,
        )
        fn = shared_cache.get(shared_key)
        if fn is not None:
            shared_cache.move_to_end(shared_key)
    if fn is None:
        fn = build_compiled_train_step(
            spec=spec,
            cfg=trainer.cfg,
            loss_cfg=LossConfig.from_trainer(trainer),
            fused6_backend=fused6_backend,
            pose_tx=trainer._pose_tx,
            post_tx=trainer._post_tx,
            visible_only=visible_only,
            fuse_projection_activations=fuse_projection_activations,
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


def get_trainer_loss_and_grad(
    trainer: Any,
    *,
    n: int,
    batch: TrainBatch,
    sh_degree: int,
    geometry_weights: tuple[float, float],
    compiled: bool,
    max_isects: int | None = None,
):
    cameras = batch.cameras
    depth_m = batch.depth_values.shape[-1] if batch.depth_values is not None else 0
    use_pose_opt = trainer.pose_module is not None
    key = (
        "aux",
        n,
        jax.tree.structure(cameras),
        cameras.num_cameras,
        sh_degree,
        use_pose_opt,
        trainer.cfg.post_processing,
        depth_m,
        use_cute(jnp.float32),
        use_pallas(jnp.float32),
        geometry_weights,
        float(trainer.cfg.depth_lambda) if depth_m > 0 else 0.0,
        max_isects,
    )
    fn = trainer._jit_step_cache.get(key) if compiled else None
    if fn is not None:
        trainer._jit_step_cache.move_to_end(key)
        return fn

    loss_cfg = LossConfig.from_trainer(trainer)
    normal_w, dist_w = geometry_weights
    use_geom = trainer.cfg.mode == "2dgs" and (normal_w > 0 or dist_w > 0)

    config = render_config(
        trainer.cfg,
        cameras,
        sh_degree,
        depth=loss_cfg.normal_loss_depth if depth_m or use_geom else None,
        geometry=use_geom,
        max_intersections=max_isects,
    )
    options = StepOptions(camera_grad=use_pose_opt, alpha_grad=not compiled, depth_normals=use_geom)
    render: Any = render_2d if trainer.cfg.mode == "2dgs" else render_3d

    def _loss_and_grad(values: LossInputs, batch: TrainBatch, pending_isects):
        def _loss_fn(args: LossInputs):
            cams = batch.cameras
            if use_pose_opt:
                cams = cams.replace(
                    viewmats=apply_pose_deltas_to_viewmats(
                        args.pose_embeds, cams.viewmats, batch.image_ids
                    )
                )
            out = render(
                activated(args.params),
                cams,
                config,
                means2d_perturbation=args.means2d,
                options=options,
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
            # Keep the large intersection buffers inside the compiled computation.
            return loss, (out.radii, _intersection_stats(out, loss, pending_isects))

        return jax.value_and_grad(_loss_fn, has_aux=True)(values)

    if not compiled:
        return _loss_and_grad
    return trainer._cache_put_jit(key, jax.jit(_loss_and_grad))
