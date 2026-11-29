# SPDX-FileCopyrightText: Copyright (c) 2026 jax-gs contributors.
# SPDX-License-Identifier: Apache-2.0

"""Flax NNX + gsplat-API trainer for 3DGS, 2DGS, and 3DGUT."""

from __future__ import annotations

import argparse
import functools
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from .._constants import get_backend
from .._ops import adam as _selective_adam_op
from ..data import Frame
from ..exporter import export_splats
from ..init_utils import knn_scale_init
from ..io_manager.colmap import load_colmap_images, load_colmap_points
from ..losses import fused_l1_ssim_loss, opacity_reg_loss, scale_reg_loss
from ..optimizers import SelectiveAdam
from ..rendering import rasterization, rasterization_2dgs
from ..scene import GaussianScene
from ..stage import Stage
from ..strategy import DefaultStrategy, MCMCStrategy
from ..strategy.ops import reset_opa
from .bucket import bucket_capacity


@dataclass
class TrainConfig:
    """Configuration for 3DGS / 2DGS / 3DGUT training."""

    max_steps: int = 30_000
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    init_opacity: float = 0.1
    init_scale: float = 1.0
    means_lr: float = 1.6e-4
    scales_lr: float = 5e-3
    opacities_lr: float = 5e-2
    quats_lr: float = 1e-3
    sh0_lr: float = 2.5e-3
    shN_lr: float = 2.5e-3 / 20.0
    ssim_lambda: float = 0.2
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    strategy: Literal["default", "mcmc"] = "default"
    mode: Literal["3dgs", "2dgs", "3dgut"] = "3dgs"
    packed: bool = False
    absgrad: bool = False
    antialiased: bool = False
    tile_size: int = 16
    cap_max: int = 1_000_000
    seed: int = 42
    use_jit: bool = True
    use_bucketing: bool = False
    bucket_min_size: int = 1024
    bucket_step: int | None = None


def _rgb_to_sh0(rgb: Array) -> Array:
    C0 = 0.28209479177387814
    return (rgb - 0.5) / C0


def create_splats_from_points(
    points: Array,
    colors: Array,
    *,
    sh_degree: int = 3,
    init_opacity: float = 0.1,
    init_scale: float = 1.0,
    scene_id: str = "scene",
) -> GaussianScene:
    """Initialize a :class:`GaussianScene` from a point cloud ``(N, 3)`` & RGB ``(N, 3)``."""
    pts = jnp.asarray(points, dtype=jnp.float32)
    rgb = jnp.clip(jnp.asarray(colors, dtype=jnp.float32), 0.0, 1.0)
    n = int(pts.shape[0])

    if n >= 4:
        log_avg_dist = knn_scale_init(pts, k=3)
        scales = (log_avg_dist + math.log(max(init_scale, 1e-6)))[:, None]
        scales = jnp.broadcast_to(scales, (n, 3))
    else:
        scales = jnp.full((n, 3), math.log(max(init_scale * 0.1, 1e-4)), dtype=jnp.float32)

    quats = jnp.zeros((n, 4), dtype=jnp.float32).at[:, 0].set(1.0)
    opa_clamped = max(1e-6, min(1.0 - 1e-6, float(init_opacity)))
    opacities = jnp.full((n,), math.log(opa_clamped / (1.0 - opa_clamped)), dtype=jnp.float32)
    sh0 = _rgb_to_sh0(rgb)[:, None, :]
    n_shn = (sh_degree + 1) ** 2 - 1
    shN = jnp.zeros((n, n_shn, 3), dtype=jnp.float32)

    return GaussianScene.from_splats(
        {
            "means": nnx.Param(pts),
            "scales": nnx.Param(scales),
            "quats": nnx.Param(quats),
            "opacities": nnx.Param(opacities),
            "sh0": nnx.Param(sh0),
            "shN": nnx.Param(shN),
        },
        id=scene_id,
    )


class Trainer:
    """End-to-end Flax NNX Gaussian Splatting trainer using ``Stage`` & ``Strategy``."""

    def __init__(
        self,
        scene: GaussianScene,
        config: Optional[TrainConfig] = None,
        scene_scale: float = 1.0,
    ) -> None:
        self.scene = scene
        self.cfg = config or TrainConfig()
        self.scene_scale = float(scene_scale)

        lr_map = {
            "means": self.cfg.means_lr * self.scene_scale,
            "scales": self.cfg.scales_lr,
            "quats": self.cfg.quats_lr,
            "opacities": self.cfg.opacities_lr,
            "sh0": self.cfg.sh0_lr,
            "shN": self.cfg.shN_lr,
        }
        self.optimizers: dict[str, SelectiveAdam] = {
            name: SelectiveAdam([param], lr=lr_map.get(name, 1e-3), eps=1e-15)
            for name, param in self.scene.splats.items()
        }

        if self.cfg.strategy == "mcmc":
            self.strategy = MCMCStrategy(cap_max=self.cfg.cap_max, verbose=False)
        else:
            self.strategy = DefaultStrategy(absgrad=self.cfg.absgrad, verbose=False)
        self.strategy.check_sanity(self.scene.splats, self.optimizers)
        self.strategy_state = (
            self.strategy.initialize_state()
            if isinstance(self.strategy, MCMCStrategy)
            else self.strategy.initialize_state(scene_scale=self.scene_scale)
        )

        self.stage = Stage()
        self.stage.add_scene(self.scene, self._render_splats)
        self._jit_step_cache: dict[tuple[Any, ...], Any] = {}

    def _get_jit_step(
        self,
        *,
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
    ):
        use_fused6 = (
            jax.default_backend() == "gpu"
            and get_backend() != "jax"
            and len(opt_hparams) == 6
            and len({(b1, b2, eps) for _, b1, b2, eps in opt_hparams}) == 1
        )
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
            use_fused6,
            opt_hparams,
        )
        fn = self._jit_step_cache.get(key)
        if fn is None:
            is_2dgs = self.cfg.mode == "2dgs"
            ssim_lambda = float(self.cfg.ssim_lambda)
            opacity_reg = float(self.cfg.opacity_reg)
            scale_reg = float(self.cfg.scale_reg)
            scale_x = float(width) / 2.0 * float(c)
            scale_y = float(height) / 2.0 * float(c)
            inv_max_wh = 1.0 / float(max(width, height))
            names_6 = tuple(name for name, _, _, _ in opt_hparams)
            shared_b1, shared_b2, shared_eps = (
                (opt_hparams[0][1], opt_hparams[0][2], opt_hparams[0][3])
                if opt_hparams
                else (0.9, 0.999, 1e-15)
            )

            @functools.partial(jax.jit, donate_argnums=(1, 2))
            def _compiled_step(
                params: dict[str, Array],
                exp_avgs: dict[str, Array],
                exp_avg_sqs: dict[str, Array],
                lrs: dict[str, Array],
                viewmats: Array,
                Ks: Array,
                target_rgb: Array,
                grad2d: Array,
                count: Array,
                radii_stat: Array,
                n_active: Array,
            ):
                carrier = None if is_2dgs else jnp.zeros((c, cap, 2), dtype=jnp.float32)
                grad2d_carrier = jnp.zeros((c, cap, 2), dtype=jnp.float32) if is_2dgs else None
                active_mask = (jnp.arange(cap, dtype=jnp.int32) < n_active) if is_bucketed else None

                def _loss_fn(p_dict, c_m2d, c_g2d):
                    out = self._render_splats(
                        splats=p_dict,
                        viewmats=viewmats,
                        Ks=Ks,
                        width=width,
                        height=height,
                        sh_degree=sh_degree,
                        means2d_grad_carrier=c_m2d,
                        gradient_2dgs_carrier=c_g2d,
                    )
                    renders = out[0]
                    info = out[-1]
                    loss = fused_l1_ssim_loss(renders, target_rgb, ssim_lambda=ssim_lambda)
                    if opacity_reg > 0.0:
                        if active_mask is not None:
                            op_sum = jnp.sum(
                                jnp.where(active_mask, jax.nn.sigmoid(p_dict["opacities"]), 0.0)
                            )
                            loss = loss + opacity_reg * (
                                op_sum / jnp.maximum(n_active.astype(jnp.float32), 1.0)
                            )
                        else:
                            loss = loss + opacity_reg * opacity_reg_loss(p_dict["opacities"])
                    if scale_reg > 0.0:
                        if active_mask is not None:
                            sc_sum = jnp.sum(
                                jnp.where(active_mask[:, None], jnp.exp(p_dict["scales"]), 0.0)
                            )
                            loss = loss + scale_reg * (
                                sc_sum / jnp.maximum(3.0 * n_active.astype(jnp.float32), 1.0)
                            )
                        else:
                            loss = loss + scale_reg * scale_reg_loss(p_dict["scales"])
                    return loss, info["radii"]

                (loss, radii), (param_grads, m2d_grad, g2d_grad) = jax.value_and_grad(
                    _loss_fn, argnums=(0, 1, 2), has_aux=True
                )(params, carrier, grad2d_carrier)

                radii_f = jnp.asarray(radii, dtype=jnp.float32)
                sel_2d = jnp.all(radii_f > 0.0, axis=-1).reshape(-1, cap)
                if active_mask is not None:
                    sel_2d = sel_2d & active_mask[None, :]
                vis = jnp.any(sel_2d, axis=0)

                new_params = dict(params)
                new_exp_avgs = dict(exp_avgs)
                new_exp_avg_sqs = dict(exp_avg_sqs)
                if use_fused6:
                    from ..kernels.selective_adam import selective_adam_fused6_cute

                    p_tup = tuple(params[k] for k in names_6)
                    g_tup = tuple(param_grads[k].astype(params[k].dtype) for k in names_6)
                    m_tup = tuple(exp_avgs[k] for k in names_6)
                    v_tup = tuple(exp_avg_sqs[k] for k in names_6)
                    lr_vec = jnp.stack([lrs[k] for k in names_6])
                    p_out, m_out, v_out = selective_adam_fused6_cute(
                        p_tup, g_tup, m_tup, v_tup, vis, lr_vec, shared_b1, shared_b2, shared_eps
                    )
                    for idx_k, k_name in enumerate(names_6):
                        new_params[k_name] = p_out[idx_k]
                        new_exp_avgs[k_name] = m_out[idx_k]
                        new_exp_avg_sqs[k_name] = v_out[idx_k]
                else:
                    for name, b1, b2, eps in opt_hparams:
                        p_new, m_new, v_new = _selective_adam_op(
                            params[name],
                            param_grads[name].astype(params[name].dtype),
                            exp_avgs[name],
                            exp_avg_sqs[name],
                            vis,
                            lrs[name],
                            b1,
                            b2,
                            eps,
                        )
                        new_params[name] = p_new
                        new_exp_avgs[name] = m_new
                        new_exp_avg_sqs[name] = v_new

                new_grad2d = grad2d
                new_count = count
                new_radii_stat = radii_stat
                if update_default_stats:
                    raw_2d = g2d_grad if (use_g2d_grad and g2d_grad is not None) else m2d_grad
                    scale_xy = jnp.array([scale_x, scale_y], dtype=jnp.float32)
                    g2d_scaled = raw_2d.reshape(-1, cap, 2) * scale_xy
                    grad_norm_2d = jnp.where(sel_2d, jnp.linalg.norm(g2d_scaled, axis=-1), 0.0)
                    new_grad2d = grad2d + jnp.sum(grad_norm_2d, axis=0)
                    new_count = count + jnp.sum(sel_2d.astype(jnp.float32), axis=0)
                    if need_radii_stat:
                        rad_2d = jnp.where(
                            sel_2d, jnp.max(radii_f.reshape(-1, cap, 2), axis=-1), 0.0
                        )
                        new_radii_stat = jnp.maximum(
                            radii_stat, jnp.max(rad_2d, axis=0) * inv_max_wh
                        )

                return (
                    loss,
                    new_params,
                    new_exp_avgs,
                    new_exp_avg_sqs,
                    new_grad2d,
                    new_count,
                    new_radii_stat,
                )

            fn = _compiled_step
            self._jit_step_cache[key] = fn
        return fn

    def _render_splats(
        self,
        *,
        splats: dict[str, Any],
        viewmats: Array,
        Ks: Array,
        width: int,
        height: int,
        sh_degree: int,
        means2d_grad_carrier: Optional[Array] = None,
        gradient_2dgs_carrier: Optional[Array] = None,
    ):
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
        scales = jnp.exp(
            splats["scales"].get_value()
            if isinstance(splats["scales"], nnx.Variable)
            else splats["scales"]
        )
        opacities = jax.nn.sigmoid(
            splats["opacities"].get_value()
            if isinstance(splats["opacities"], nnx.Variable)
            else splats["opacities"]
        )
        sh0 = (
            splats["sh0"].get_value() if isinstance(splats["sh0"], nnx.Variable) else splats["sh0"]
        )
        shN = (
            splats["shN"].get_value() if isinstance(splats["shN"], nnx.Variable) else splats["shN"]
        )
        colors: Any = (sh0, shN) if not self.cfg.packed else jnp.concatenate([sh0, shN], axis=1)

        if self.cfg.mode == "2dgs":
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
                sh_degree=sh_degree,
                packed=self.cfg.packed,
                absgrad=self.cfg.absgrad,
                tile_size=self.cfg.tile_size,
                gradient_2dgs_carrier=gradient_2dgs_carrier,
            )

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
            sh_degree=sh_degree,
            packed=self.cfg.packed,
            absgrad=self.cfg.absgrad,
            tile_size=self.cfg.tile_size,
            rasterize_mode="antialiased" if self.cfg.antialiased else "classic",
            with_ut=(self.cfg.mode == "3dgut"),
            with_eval3d=(self.cfg.mode == "3dgut"),
            means2d_grad_carrier=means2d_grad_carrier,
        )

    def train_step(
        self,
        step: int,
        viewmats: Array,
        Ks: Array,
        target_rgb: Array,
        *,
        sync_loss: bool = True,
    ) -> dict[str, Any]:
        """Run one forward + backward + optimizer + densification step."""
        height, width = int(target_rgb.shape[-3]), int(target_rgb.shape[-2])
        sh_degree = min(step // max(self.cfg.sh_degree_interval, 1), self.cfg.sh_degree)
        n = self.scene.num_gaussians()
        C = int(viewmats.shape[0])

        is_default = type(self.strategy) is DefaultStrategy
        is_mcmc = type(self.strategy) is MCMCStrategy

        if self.cfg.use_jit and not self.cfg.packed and (is_default or is_mcmc):
            raw_params = {k: v.get_value() for k, v in self.scene.splats.items()}
            exp_avgs: dict[str, Array] = {}
            exp_avg_sqs: dict[str, Array] = {}
            lrs: dict[str, Array] = {}
            opt_hparams_list: list[tuple[str, float, float, float]] = []
            for name, opt in self.optimizers.items():
                if name not in raw_params:
                    continue
                group = opt.param_groups[0]
                p = group["params"][0]
                st = opt._ensure_state(p, raw_params[name])
                exp_avgs[name] = st["exp_avg"]
                exp_avg_sqs[name] = st["exp_avg_sq"]
                lrs[name] = jnp.asarray(group["lr"], dtype=jnp.float32)
                b1, b2 = group["betas"]
                opt_hparams_list.append((name, float(b1), float(b2), float(group["eps"])))

            update_default_stats = is_default and step < self.strategy.refine_stop_iter
            need_radii_stat = update_default_stats and self.strategy.refine_scale2d_stop_iter > 0
            use_g2d_grad = is_default and self.cfg.mode == "2dgs"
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
                    else jnp.zeros((1,), dtype=jnp.float32)
                )
            else:
                grad2d_in = jnp.zeros((1,), dtype=jnp.float32)
                count_in = jnp.zeros((1,), dtype=jnp.float32)
                radii_in = jnp.zeros((1,), dtype=jnp.float32)

            cap = (
                bucket_capacity(n, min_bucket=self.cfg.bucket_min_size, step=self.cfg.bucket_step)
                if self.cfg.use_bucketing
                else n
            )
            pad = cap - n
            is_bucketed = self.cfg.use_bucketing
            if pad > 0:
                padded_params: dict[str, Array] = {}
                padded_m: dict[str, Array] = {}
                padded_v: dict[str, Array] = {}
                for k_name, arr in raw_params.items():
                    pw = ((0, pad),) + ((0, 0),) * (arr.ndim - 1)
                    if k_name == "means":
                        padded_params[k_name] = jnp.pad(arr, pw, constant_values=1e12)
                    elif k_name == "opacities":
                        padded_params[k_name] = jnp.pad(arr, pw, constant_values=-100.0)
                    elif k_name == "scales":
                        padded_params[k_name] = jnp.pad(arr, pw, constant_values=-10.0)
                    elif k_name == "quats":
                        q_tail = jnp.broadcast_to(
                            jnp.array([1.0, 0.0, 0.0, 0.0], dtype=arr.dtype), (pad, 4)
                        )
                        padded_params[k_name] = jnp.concatenate([arr, q_tail], axis=0)
                    else:
                        padded_params[k_name] = jnp.pad(arr, pw, constant_values=0.0)
                    if k_name in exp_avgs:
                        padded_m[k_name] = jnp.pad(exp_avgs[k_name], pw, constant_values=0.0)
                        padded_v[k_name] = jnp.pad(exp_avg_sqs[k_name], pw, constant_values=0.0)
                params_in, m_in, v_in = padded_params, padded_m, padded_v
                if update_default_stats:
                    grad2d_in = jnp.pad(grad2d_in, ((0, pad),), constant_values=0.0)
                    count_in = jnp.pad(count_in, ((0, pad),), constant_values=0.0)
                    if need_radii_stat:
                        radii_in = jnp.pad(radii_in, ((0, pad),), constant_values=0.0)
            else:
                params_in, m_in, v_in = raw_params, exp_avgs, exp_avg_sqs

            compiled_step = self._get_jit_step(
                cap=cap,
                c=C,
                height=height,
                width=width,
                sh_degree=sh_degree,
                update_default_stats=update_default_stats,
                need_radii_stat=need_radii_stat,
                use_g2d_grad=use_g2d_grad,
                is_bucketed=is_bucketed,
                opt_hparams=tuple(opt_hparams_list),
            )
            (
                loss,
                new_params,
                new_exp_avgs,
                new_exp_avg_sqs,
                new_grad2d,
                new_count,
                new_radii_stat,
            ) = compiled_step(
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
                jnp.asarray(n, dtype=jnp.int32),
            )

            for name, opt in self.optimizers.items():
                if name not in new_params:
                    continue
                group = opt.param_groups[0]
                p = group["params"][0]
                st = opt.state[opt._param_key(p)]
                if pad > 0:
                    st["exp_avg"] = new_exp_avgs[name][:n]
                    st["exp_avg_sq"] = new_exp_avg_sqs[name][:n]
                    opt._set_value(p, new_params[name][:n])
                else:
                    st["exp_avg"] = new_exp_avgs[name]
                    st["exp_avg_sq"] = new_exp_avg_sqs[name]
                    opt._set_value(p, new_params[name])

            if is_default:
                if update_default_stats:
                    self.strategy_state["grad2d"] = new_grad2d[:n] if pad > 0 else new_grad2d
                    self.strategy_state["count"] = new_count[:n] if pad > 0 else new_count
                    if need_radii_stat:
                        self.strategy_state["radii"] = (
                            new_radii_stat[:n] if pad > 0 else new_radii_stat
                        )
                    if (
                        step > self.strategy.refine_start_iter
                        and step % self.strategy.refine_every == 0
                        and step % self.strategy.reset_every
                        >= self.strategy.pause_refine_after_reset
                    ):
                        n_dupli, n_split = self.strategy._grow_gs(
                            self.scene.splats,
                            self.optimizers,
                            self.strategy_state,
                            step,
                            scene=self.scene,
                        )
                        n_prune = self.strategy._prune_gs(
                            self.scene.splats,
                            self.optimizers,
                            self.strategy_state,
                            step,
                            scene=self.scene,
                        )
                        if self.strategy.verbose:
                            n_now = self.scene.num_gaussians()
                            print(
                                f"Step {step}: {n_dupli} duplicated, {n_split} split, "
                                f"{n_prune} pruned. Now having {n_now} GSs.",
                                flush=True,
                            )
                        self.strategy_state["grad2d"] = jnp.zeros_like(
                            self.strategy_state["grad2d"]
                        )
                        self.strategy_state["count"] = jnp.zeros_like(self.strategy_state["count"])
                        if self.strategy.refine_scale2d_stop_iter > 0:
                            self.strategy_state["radii"] = jnp.zeros_like(
                                self.strategy_state["radii"]
                            )
                    if step % self.strategy.reset_every == 0 and step > 0:
                        reset_opa(
                            self.scene.splats,
                            self.optimizers,
                            self.strategy_state,
                            value=self.strategy.prune_opa * 2.0,
                        )
            else:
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

            return {
                "loss": float(loss) if sync_loss else loss,
                "num_gaussians": self.scene.num_gaussians(),
            }

        raw_params = {k: v.get_value() for k, v in self.scene.splats.items()}
        carrier = (
            jnp.zeros((C, n, 2), dtype=jnp.float32)
            if (self.cfg.mode != "2dgs" and not self.cfg.packed)
            else None
        )
        grad2d_carrier = (
            jnp.zeros((C, n, 2), dtype=jnp.float32)
            if (self.cfg.mode == "2dgs" and not self.cfg.packed)
            else None
        )

        def _loss_fn(p_dict, c_m2d, c_g2d):
            out = self._render_splats(
                splats=p_dict,
                viewmats=viewmats,
                Ks=Ks,
                width=width,
                height=height,
                sh_degree=sh_degree,
                means2d_grad_carrier=c_m2d,
                gradient_2dgs_carrier=c_g2d,
            )
            renders = out[0]
            info = out[-1]
            loss = fused_l1_ssim_loss(renders, target_rgb, ssim_lambda=self.cfg.ssim_lambda)
            if self.cfg.opacity_reg > 0.0:
                loss = loss + self.cfg.opacity_reg * opacity_reg_loss(p_dict["opacities"])
            if self.cfg.scale_reg > 0.0:
                loss = loss + self.cfg.scale_reg * scale_reg_loss(p_dict["scales"])
            return loss, info

        (loss, info), (param_grads, m2d_grad, g2d_grad) = jax.value_and_grad(
            _loss_fn, argnums=(0, 1, 2), has_aux=True
        )(raw_params, carrier, grad2d_carrier)

        if m2d_grad is not None:
            if self.cfg.absgrad:
                info["means2d_absgrad"] = m2d_grad
            else:
                info["means2d_grad"] = m2d_grad
        if g2d_grad is not None:
            info["gradient_2dgs_grad"] = g2d_grad

        self.strategy.step_pre_backward(
            self.scene.splats, self.optimizers, self.strategy_state, step, info
        )

        # Visibility mask for SelectiveAdam
        radii = info.get("radii")
        if radii is not None:
            if self.cfg.packed and "gaussian_ids" in info:
                vis = jnp.zeros((n,), dtype=jnp.bool_).at[info["gaussian_ids"]].set(True)
            else:
                vis = jnp.any(jnp.all(radii > 0, axis=-1), axis=0)
        else:
            vis = jnp.ones((n,), dtype=jnp.bool_)

        for name, opt in self.optimizers.items():
            if name in param_grads:
                opt.step(visibility=vis, grads=param_grads[name])

        if isinstance(self.strategy, MCMCStrategy):
            lr_means = self.optimizers["means"].param_groups[0]["lr"]
            self.strategy.step_post_backward(
                self.scene.splats,
                self.optimizers,
                self.strategy_state,
                step,
                info,
                lr=lr_means,
                scene=self.scene,
            )
        else:
            self.strategy.step_post_backward(
                self.scene.splats,
                self.optimizers,
                self.strategy_state,
                step,
                info,
                packed=self.cfg.packed,
                scene=self.scene,
            )

        return {
            "loss": float(loss),
            "num_gaussians": self.scene.num_gaussians(),
        }

    def export(
        self,
        path: str | Path,
        format: Literal["ply", "splat", "ply_compressed"] = "ply",
    ) -> bytes:
        s = self.scene.splats
        return export_splats(
            means=s["means"].get_value(),
            scales=s["scales"].get_value(),
            quats=s["quats"].get_value(),
            opacities=s["opacities"].get_value(),
            sh0=s["sh0"].get_value(),
            shN=s["shN"].get_value(),
            format=format,
            save_to=str(path),
        )


def train(
    frames: list[Frame],
    points: Array,
    colors: Array,
    config: Optional[TrainConfig] = None,
    *,
    output_ply: Optional[str | Path] = None,
) -> Trainer:
    """Train a Gaussian splat scene from COLMAP frames and initial points."""
    cfg = config or TrainConfig()
    cam_centers = np.stack([f.camera.center for f in frames], axis=0)
    scene_scale = max(
        float(np.linalg.norm(cam_centers - cam_centers.mean(axis=0), axis=-1).max()),
        1.0,
    )
    scene = create_splats_from_points(
        points,
        colors,
        sh_degree=cfg.sh_degree,
        init_opacity=cfg.init_opacity,
        init_scale=cfg.init_scale,
    )
    trainer = Trainer(scene, cfg, scene_scale=scene_scale)
    rng = np.random.default_rng(cfg.seed)

    for step in range(cfg.max_steps):
        frame = frames[int(rng.integers(0, len(frames)))]
        target = frame.load_image()[None]
        viewmats = jnp.asarray(frame.camera.viewmat[None], dtype=jnp.float32)
        Ks = jnp.asarray(frame.camera.K[None], dtype=jnp.float32)
        metrics = trainer.train_step(step, viewmats, Ks, target)
        if step % 500 == 0 or step == cfg.max_steps - 1:
            print(
                f"step={step} loss={metrics['loss']:.4f} gaussians={metrics['num_gaussians']}",
                flush=True,
            )

    if output_ply is not None:
        trainer.export(output_ply)
    return trainer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train 3DGS/2DGS/3DGUT with jaxgs")
    parser.add_argument("scene", type=Path, help="COLMAP scene directory")
    parser.add_argument("--images", default="images")
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--mode", choices=("3dgs", "2dgs", "3dgut"), default="3dgs")
    parser.add_argument("--strategy", choices=("default", "mcmc"), default="default")
    parser.add_argument("--output", type=Path, default=Path("splats.ply"))
    args = parser.parse_args(argv)

    frames = load_colmap_images(args.scene, args.images, resolution=args.resolution)
    points, colors = load_colmap_points(args.scene)
    cfg = TrainConfig(
        max_steps=args.steps,
        mode=args.mode,
        strategy=args.strategy,
    )
    train(frames, points, colors, cfg, output_ply=args.output)


__all__ = ["TrainConfig", "Trainer", "create_splats_from_points", "main", "train"]
