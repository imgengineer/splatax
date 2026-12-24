# SPDX-FileCopyrightText: Copyright 2024 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""3DGS & 3DGUT multi-view trainer in JAX + Flax NNX (port of gsplat simple_trainer.py).

Supports:
- Full-model COLMAP datasets via :class:`splatax.io_manager.ColmapParser` /
  :class:`splatax.io_manager.ColmapDataset` (``--data_type colmap --data_dir ...``),
  NVIDIA NCore v4 captures (``--data_type ncore --data_dir /path/to/sequence.json``),
  OR a built-in synthetic multi-view scene when ``--data_dir`` is omitted.
- ``DefaultStrategy`` and ``MCMCStrategy`` with ``SelectiveAdam`` and
  exponential ``means_lr`` decay (``--means_lr_final``).
- Classic 3DGS (``--with_ut`` off) and 3DGUT / Eval3D (``--with_ut --with_eval3d``;
  auto-enabled for NCore FTheta/Fisheye/distorted cameras).
- Optional per-view 3D Bilateral Grid (``--use_bilateral_grid``) via
  :class:`splatax.training.BilateralGrid`.
- Optional Orbax checkpoint save/resume (``--checkpoint_dir`` / ``--resume_from``),
  ``PngCompression`` export, and ``.ply`` saving.

Usage:
    uv run python examples/simple_trainer.py --max_steps 100
    uv run python examples/simple_trainer.py --data_dir data/garden --strategy mcmc --normalize --max_steps 30000
    uv run python examples/simple_trainer.py --data_type ncore --data_dir seq.json --ncore_camera_ids camera_front --with_ut --with_eval3d
    uv run python examples/simple_trainer.py --with_ut --with_eval3d --use_bilateral_grid
"""

from __future__ import annotations

import argparse
import math
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx

from splatax import (
    DefaultStrategy,
    MCMCStrategy,
    PngCompression,
    SelectiveAdam,
    export_splats,
    rasterization,
    ssim,
)
from splatax.data import (
    DEFAULT_NUM_WORKERS,
    Frame,
    close_dataloader_iterator,
    make_u8_to_f32_transfer,
    parse_cache_images_arg,
    prefetch_to_device,
)
from splatax.io_manager.colmap import ColmapDataset, ColmapParser
from splatax.io_manager.ncore import CameraRenderData, NCoreDataset, NCoreParser
from splatax.losses import (
    fused_l1_ssim_loss,
    opacity_reg_loss,
    scale_reg_loss,
)
from splatax.training.checkpoint import (
    _restore_optax_adam_state,
    load_checkpoint as load_orbax_checkpoint,
    save_checkpoint as save_orbax_checkpoint,
)
from splatax.training.modules import BilateralGrid, exponential_lr_decay
from splatax.training.trainer import create_splats_from_points


@dataclass
class Config:
    data_type: Literal["colmap", "ncore"] = "colmap"
    data_dir: Path | None = None
    images: str = "images"
    resolution: int = 4
    normalize: bool = False
    test_every: int = 0
    data_factor: float = 1.0
    ncore_camera_ids: list[str] = field(default_factory=list)
    ncore_lidar_ids: list[str] = field(default_factory=list)
    ncore_seek_offset_sec: float | None = None
    ncore_duration_sec: float | None = None
    ncore_max_lidar_points: int = 500_000
    ncore_normalize_world_space: bool = False
    ncore_rolling_shutter: bool = False
    result_dir: Path = Path("results/simple_trainer")
    checkpoint_dir: Path | None = None
    save_steps: list[int] = field(default_factory=lambda: [7000])
    resume_from: Path | None = None
    max_steps: int = 1000
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    init_opacity: float = 0.1
    init_scale: float = 1.0
    means_lr: float = 1.6e-4
    means_lr_final: float | None = 1.6e-6
    scales_lr: float = 5e-3
    opacities_lr: float = 5e-2
    quats_lr: float = 1e-3
    sh0_lr: float = 2.5e-3
    shN_lr: float = 2.5e-3 / 20.0
    ssim_lambda: float = 0.2
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    strategy: Literal["default", "mcmc"] = "default"
    cap_max: int = 1_000_000
    packed: bool = False
    absgrad: bool = False
    antialiased: bool = False
    with_ut: bool = False
    with_eval3d: bool = False
    deterministic: bool = False
    use_bilateral_grid: bool = False
    bilateral_grid_tv_weight: float = 10.0
    compress_png: bool = False
    save_ply: bool = False
    log_every: int = 25
    seed: int = 42
    cache_images: bool | Literal["auto"] = False
    num_workers: int = DEFAULT_NUM_WORKERS


def _make_synthetic_dataset(
    num_views: int = 8,
    width: int = 96,
    height: int = 96,
    num_gt_splats: int = 128,
    seed: int = 0,
):
    """Create a synthetic multi-view dataset rendered from ground-truth Gaussians."""
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4, k5 = jax.random.split(key, 5)
    gt_means = jax.random.uniform(k1, (num_gt_splats, 3), minval=-0.8, maxval=0.8)
    gt_quats = jax.random.normal(k2, (num_gt_splats, 4))
    gt_quats = gt_quats / jnp.maximum(jnp.linalg.norm(gt_quats, axis=-1, keepdims=True), 1e-12)
    gt_scales = jax.random.uniform(k3, (num_gt_splats, 3), minval=0.04, maxval=0.10)
    gt_opas = jax.random.uniform(k4, (num_gt_splats,), minval=0.6, maxval=0.98)
    gt_colors = jax.random.uniform(k5, (num_gt_splats, 3), minval=0.1, maxval=0.95)

    focal = 1.0 * float(width)
    K = jnp.array(
        [[focal, 0.0, width / 2.0], [0.0, focal, height / 2.0], [0.0, 0.0, 1.0]],
        dtype=jnp.float32,
    )
    views = []
    for i in range(num_views):
        az = 2.0 * math.pi * i / num_views
        eye = np.array([3.2 * math.sin(az), 0.35, 3.2 * math.cos(az)], dtype=np.float32)
        fwd = -eye / np.linalg.norm(eye)
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
        right /= np.linalg.norm(right)
        up = np.cross(right, fwd)
        c2w = np.eye(4, dtype=np.float32)
        c2w[:3, 0] = right
        c2w[:3, 1] = -up
        c2w[:3, 2] = fwd
        c2w[:3, 3] = eye
        vm = jnp.asarray(np.linalg.inv(c2w), dtype=jnp.float32)
        rgb, _, _ = rasterization(
            gt_means, gt_quats, gt_scales, gt_opas, gt_colors, vm[None], K[None], width, height
        )
        views.append((vm[None], K[None], rgb, None))

    init_pts = gt_means + jax.random.normal(k1, gt_means.shape) * 0.15
    init_rgb = jnp.full((num_gt_splats, 3), 0.5, dtype=jnp.float32)
    return views, init_pts, init_rgb, 3.2


def _load_dataset(cfg: Config):
    if cfg.data_dir is None:
        views, pts, cols, scale = _make_synthetic_dataset(seed=cfg.seed)
        return views, [], None, None, None, None, pts, cols, scale

    if cfg.data_type == "ncore":
        if cfg.cache_images is not False:
            raise ValueError("cache_images is not supported for data_type='ncore'.")
        parser = NCoreParser(
            meta_json_path=cfg.data_dir,
            factor=1.0 / cfg.data_factor if cfg.data_factor > 1 else 1.0,
            camera_ids=cfg.ncore_camera_ids or None,
            lidar_ids=cfg.ncore_lidar_ids or None,
            seek_offset_sec=cfg.ncore_seek_offset_sec,
            duration_sec=cfg.ncore_duration_sec,
            max_lidar_points=cfg.ncore_max_lidar_points,
            normalize_world_space=cfg.ncore_normalize_world_space,
            seed=cfg.seed,
        )
        trainset = NCoreDataset(parser, split="train", normalize_image=True)
        cam_data = [parser.camera_render_data[cid] for cid in parser.camera_ids]
        pts = jnp.asarray(parser.points, dtype=jnp.float32)
        cols = jnp.asarray(parser.points_rgb, dtype=jnp.float32) / 255.0
        scene_scale = max(parser.scene_scale * 1.1, 1.0)
        return None, [], None, None, trainset, cam_data, pts, cols, scene_scale

    colmap_parser = ColmapParser(
        cfg.data_dir,
        factor=max(int(cfg.resolution), 1),
        normalize=cfg.normalize,
        test_every=max(int(cfg.test_every), 1),
        images_dir=None if cfg.images == "images" else cfg.images,
    )
    use_split = cfg.test_every > 0 and len(colmap_parser.image_names) > 1
    colmap_trainset = ColmapDataset(colmap_parser, split="train" if use_split else "all")
    train_frames = colmap_trainset.to_frames(load_depths=False)
    val_frames: list[Frame] = (
        ColmapDataset(colmap_parser, split="val").to_frames(load_depths=False) if use_split else []
    )
    colmap_cameras = [
        (
            jnp.asarray(f.camera.viewmat[None], dtype=jnp.float32),
            jnp.asarray(f.camera.K[None], dtype=jnp.float32),
            jnp.asarray(f.mask[None], dtype=jnp.bool_) if f.mask is not None else None,
        )
        for f in train_frames
    ]
    pts = jnp.asarray(colmap_parser.points, dtype=jnp.float32)
    cols = jnp.asarray(colmap_parser.points_rgb, dtype=jnp.float32) / 255.0
    # As in gsplat. ColmapParser gives cameras that share one position an extent of 1e-6.
    extent = float(colmap_parser.scene_scale)
    scene_scale = 1.1 * extent if extent > 1e-6 else 1.0
    return None, val_frames, colmap_trainset, colmap_cameras, None, None, pts, cols, scene_scale


def run_training(cfg: Config) -> dict[str, float]:
    if cfg.deterministic and cfg.use_bilateral_grid:
        # The bilateral grid's backward scatter-adds every pixel's gradient into its cells.
        raise ValueError("--deterministic does not support --use_bilateral_grid")
    (
        views,
        val_frames,
        colmap_trainset,
        colmap_cameras,
        ncore_trainset,
        ncore_cam_data,
        init_pts,
        init_rgb,
        scene_scale,
    ) = _load_dataset(cfg)
    if ncore_trainset is not None:
        num_views = len(ncore_trainset)
    elif colmap_trainset is not None:
        num_views = len(colmap_trainset)
    else:
        assert views is not None
        num_views = len(views)
    scene = create_splats_from_points(
        init_pts,
        init_rgb,
        sh_degree=cfg.sh_degree,
        init_opacity=cfg.init_opacity,
        init_scale=cfg.init_scale,
    )

    lr_map = {
        "means": cfg.means_lr * scene_scale,
        "scales": cfg.scales_lr,
        "quats": cfg.quats_lr,
        "opacities": cfg.opacities_lr,
        "sh0": cfg.sh0_lr,
        "shN": cfg.shN_lr,
    }
    optimizers = {
        name: SelectiveAdam([param], lr=lr_map[name], eps=1e-15)
        for name, param in scene.splats.items()
    }
    strategy = (
        MCMCStrategy(cap_max=cfg.cap_max, verbose=False)
        if cfg.strategy == "mcmc"
        else DefaultStrategy(
            absgrad=cfg.absgrad, grow_grad2d=0.0006 if cfg.absgrad else 0.0002, verbose=False
        )
    )
    strategy.check_sanity(scene.splats, optimizers)
    strategy_state = (
        strategy.initialize_state()
        if isinstance(strategy, MCMCStrategy)
        else strategy.initialize_state(scene_scale=scene_scale)
    )

    bil_grids = BilateralGrid(num_views=num_views) if cfg.use_bilateral_grid else None
    bil_opt = nnx.Optimizer(bil_grids, optax.adam(2e-3), wrt=nnx.Param) if bil_grids else None

    normalize = cfg.ncore_normalize_world_space if cfg.data_type == "ncore" else cfg.normalize
    start_step = 0
    if cfg.resume_from is not None:
        loaded = load_orbax_checkpoint(cfg.resume_from)
        saved_strategy = loaded["metadata"].get("strategy")
        if saved_strategy is not None and saved_strategy != cfg.strategy:
            raise ValueError(
                f"Checkpoint strategy {saved_strategy!r} does not match {cfg.strategy!r}"
            )
        saved_normalize = loaded["metadata"].get("normalize")
        if saved_normalize is not None and saved_normalize != normalize:
            raise ValueError(
                f"The checkpoint was trained with normalize={saved_normalize}, this run has "
                f"normalize={normalize}, so its cameras are in another coordinate frame"
            )
        for name, arr in loaded["splats"].items():
            if name in scene.splats:
                scene.splats[name].set_value(jnp.asarray(arr, dtype=jnp.float32))
        scene.resize_trivial_topology(loaded["num_gaussians"])
        for name, opt in optimizers.items():
            if name in loaded["opt_lrs"]:
                opt.param_groups[0]["lr"] = float(loaded["opt_lrs"][name])
            if name in loaded["opt_exp_avg"] and name in scene.splats:
                p = opt.param_groups[0]["params"][0]
                opt.state[opt._param_key(p)] = {
                    "step": jnp.float32(loaded["opt_steps"].get(name, loaded["step"] + 1)),
                    "exp_avg": jnp.asarray(loaded["opt_exp_avg"][name], dtype=jnp.float32),
                    "exp_avg_sq": jnp.asarray(loaded["opt_exp_avg_sq"][name], dtype=jnp.float32),
                }
        if loaded.get("strategy_state"):
            strategy_state.update(loaded["strategy_state"])
        # The learning rate of the positions goes on with the same scale as the strategy.
        scene_scale = loaded["metadata"].get(
            "scene_scale", strategy_state.get("scene_scale", scene_scale)
        )
        start_step = int(loaded["step"]) + 1
        aux_loaded = loaded.get("aux") or {}
        if bil_grids is not None and "bilateral_grid" in aux_loaded:
            grid_state = aux_loaded["bilateral_grid"]
            bil_grids.grids.set_value(jnp.asarray(grid_state["params"]["grids"], dtype=jnp.float32))
            if bil_opt is not None and "opt_leaves" in grid_state:
                nnx.update(
                    bil_opt, _restore_optax_adam_state(nnx.state(bil_opt), grid_state["opt_leaves"])
                )
        print(
            f"Resumed Orbax checkpoint from {cfg.resume_from} "
            f"(start_step={start_step}, N={scene.num_gaussians()})"
        )

    u8_to_f32 = make_u8_to_f32_transfer() if (colmap_trainset is not None or val_frames) else None
    colmap_iter = None
    if colmap_trainset is not None and cfg.max_steps > start_step:
        colmap_loader = colmap_trainset.to_grain_dataloader(
            shuffle=True,
            seed=cfg.seed,
            steps=cfg.max_steps,
            start_step=start_step,
            cache_images=cfg.cache_images,
            pin_memory=True,
            worker_count=cfg.num_workers,
            include_metadata=False,
        )
        colmap_iter = iter(colmap_loader)
        colmap_iter.start_prefetch()
        colmap_items = prefetch_to_device(colmap_iter)

    t0 = time.perf_counter()
    last_loss = 0.0
    last_psnr = 0.0
    last_ssim = 0.0
    completed_loader = False
    jit_step_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
    jit_cache_max = 8
    max_isects_demand = 0

    def _bucket_isects(count: int) -> int:
        if count <= 1024:
            return 1024
        bit = 1 << (count - 1).bit_length()
        half = (bit >> 1) + (bit >> 2)
        return half if count <= half else bit

    try:
        for step in range(start_step, cfg.max_steps):
            if cfg.means_lr_final is not None:
                optimizers["means"].param_groups[0]["lr"] = exponential_lr_decay(
                    step,
                    cfg.means_lr * scene_scale,
                    cfg.means_lr_final * scene_scale,
                    cfg.max_steps,
                )

            cam_render: CameraRenderData | None = None
            viewmats_rs = None
            valid_mask = None
            if ncore_trainset is not None:
                view_idx = step % num_views
                sample = ncore_trainset[view_idx]
                viewmats = jnp.asarray(sample["viewmat"][None], dtype=jnp.float32)
                Ks = jnp.asarray(sample["K"][None], dtype=jnp.float32)
                target_rgb = jnp.asarray(sample["image"][None], dtype=jnp.float32)
                if "mask" in sample:
                    valid_mask = jnp.asarray(sample["mask"][None], dtype=jnp.bool_)
                assert ncore_cam_data is not None
                cam_render = ncore_cam_data[sample["camera_idx"]]
                if cfg.ncore_rolling_shutter:
                    viewmats_rs = jnp.asarray(sample["viewmat_end"][None], dtype=jnp.float32)
            elif colmap_iter is not None:
                assert colmap_cameras is not None and u8_to_f32 is not None
                view_idx, rgb_u8 = next(colmap_items)
                viewmats, Ks, valid_mask = colmap_cameras[int(view_idx)]
                target_rgb = u8_to_f32(rgb_u8)
            else:
                assert views is not None
                view_idx = step % num_views
                viewmats, Ks, target_rgb, valid_mask = views[view_idx]

            height, width = int(target_rgb.shape[1]), int(target_rgb.shape[2])
            sh_degree = min(step // max(cfg.sh_degree_interval, 1), cfg.sh_degree)
            n = scene.num_gaussians()

            extra_rast_kwargs = (
                cam_render.to_rasterization_kwargs(use_rolling_shutter=cfg.ncore_rolling_shutter)
                if cam_render is not None
                else {}
            )
            use_ut = cfg.with_ut or (cam_render is not None and cam_render.requires_ut)
            use_eval3d = cfg.with_eval3d or (cam_render is not None and cam_render.requires_ut)
            effective_packed = cfg.packed and not (use_ut or use_eval3d)
            if viewmats_rs is not None:
                extra_rast_kwargs["viewmats_rs"] = viewmats_rs

            raw_params = {k: v.get_value() for k, v in scene.splats.items()}
            n_cams = int(viewmats.shape[0])
            carrier = jnp.zeros((n_cams, n, 2), dtype=jnp.float32)
            bil_graphdef, bil_state = (
                nnx.split(bil_grids, nnx.Param) if bil_grids is not None else (None, None)
            )
            view_idx_arr = jnp.array([view_idx], dtype=jnp.int32)
            need_log = (
                (step + 1) % max(cfg.log_every, 1) == 0
                or step == start_step
                or step == cfg.max_steps - 1
            )

            def _eval_loss(
                p_dict,
                c_m2d,
                b_state,
                vm,
                ks,
                tgt,
                v_idx,
                v_mask,
                rast_kw: dict[str, Any],
                *,
                w_img: int,
                h_img: int,
                deg: int,
                ut_on: bool,
                eval3d_on: bool,
                packed_on: bool,
                bg_def: Any,
                max_isects_arg: int | None = None,
                jitted: bool = False,
            ):
                colors: Any = (
                    jnp.concatenate([p_dict["sh0"], p_dict["shN"]], axis=1)
                    if packed_on
                    else (p_dict["sh0"], p_dict["shN"])
                )
                renders, _alphas, info_out = rasterization(
                    means=p_dict["means"],
                    quats=p_dict["quats"],
                    scales=jnp.exp(p_dict["scales"]),
                    opacities=jax.nn.sigmoid(p_dict["opacities"]),
                    colors=colors,
                    viewmats=vm,
                    Ks=ks,
                    width=w_img,
                    height=h_img,
                    sh_degree=deg,
                    packed=packed_on,
                    absgrad=cfg.absgrad,
                    max_isects=max_isects_arg,
                    rasterize_mode="antialiased" if (cfg.antialiased and not ut_on) else "classic",
                    with_ut=ut_on,
                    with_eval3d=eval3d_on,
                    means2d_grad_carrier=c_m2d,
                    deterministic=cfg.deterministic,
                    _compute_cam_grad=not jitted,
                    _has_alpha_grad=not jitted,
                    _skip_isect_tail=jitted,
                    **rast_kw,
                )
                pred_out = renders
                target = tgt
                tv = jnp.zeros((), dtype=jnp.float32)
                if bg_def is not None and b_state is not None:
                    bg_mod = nnx.merge(bg_def, b_state)
                    pred_out = bg_mod(pred_out, v_idx)
                    tv = cfg.bilateral_grid_tv_weight * bg_mod.tv_loss()
                if v_mask is not None:
                    pred_out = jnp.where(v_mask[..., None], pred_out, 0.0)
                    target = jnp.where(v_mask[..., None], target, 0.0)
                loss_val = fused_l1_ssim_loss(pred_out, target, ssim_lambda=cfg.ssim_lambda) + tv
                if cfg.opacity_reg > 0.0:
                    loss_val = loss_val + cfg.opacity_reg * opacity_reg_loss(p_dict["opacities"])
                if cfg.scale_reg > 0.0:
                    loss_val = loss_val + cfg.scale_reg * scale_reg_loss(p_dict["scales"])
                return loss_val, info_out, pred_out

            jit_key: tuple[Any, ...] | None = None
            static_extra: tuple[tuple[str, Any], ...] = ()
            dyn_keys: tuple[str, ...] = ()
            dyn_vals: tuple[jax.Array, ...] = ()
            max_isects_cur: int | None = None
            max_isects_bound = 0
            if not effective_packed and n > 0:
                s_items: list[tuple[str, Any]] = []
                d_keys: list[str] = []
                d_vals: list[jax.Array] = []
                for k_name in sorted(extra_rast_kwargs):
                    val = extra_rast_kwargs[k_name]
                    if isinstance(val, (jax.Array, np.ndarray)):
                        arr = jnp.asarray(val)
                        d_keys.append(k_name)
                        d_vals.append(arr)
                    else:
                        s_items.append((k_name, val))
                static_extra = tuple(s_items)
                dyn_keys = tuple(d_keys)
                dyn_vals = tuple(d_vals)
                dyn_sig = tuple(
                    (k_n, v_a.shape, str(v_a.dtype))
                    for k_n, v_a in zip(dyn_keys, dyn_vals, strict=True)
                )
                max_isects_bound = n * n_cams * math.ceil(width / 16) * math.ceil(height / 16)
                max_isects_cur = min(
                    max_isects_bound, max(n * n_cams * 32, 8192, max_isects_demand)
                )
                cand_key = (
                    n,
                    n_cams,
                    height,
                    width,
                    sh_degree,
                    use_ut,
                    use_eval3d,
                    valid_mask is not None,
                    bil_graphdef is not None,
                    static_extra,
                    dyn_sig,
                    max_isects_cur,
                )
                try:
                    hash(cand_key)
                except TypeError:
                    jit_key = None
                else:
                    jit_key = cand_key

            if jit_key is not None:
                step_fn = jit_step_cache.get(jit_key)
                if step_fn is None:
                    s_extra_dict = dict(static_extra)
                    d_keys_cap = dyn_keys
                    mi_cap = max_isects_cur
                    w_cap, h_cap, deg_cap = width, height, sh_degree
                    ut_cap, eval3d_cap, bg_def_cap = use_ut, use_eval3d, bil_graphdef

                    @jax.jit
                    def _jitted_val_and_grad(
                        p_dict, c_m2d, b_state, vm, ks, tgt, v_idx, v_mask, d_vals_t
                    ):
                        rast_kw = dict(s_extra_dict)
                        for k_n, v_a in zip(d_keys_cap, d_vals_t, strict=True):
                            rast_kw[k_n] = v_a

                        def _inner(p_d, cm, bs):
                            lv, inf, pr = _eval_loss(
                                p_d,
                                cm,
                                bs,
                                vm,
                                ks,
                                tgt,
                                v_idx,
                                v_mask,
                                rast_kw,
                                w_img=w_cap,
                                h_img=h_cap,
                                deg=deg_cap,
                                ut_on=ut_cap,
                                eval3d_on=eval3d_cap,
                                packed_on=False,
                                bg_def=bg_def_cap,
                                max_isects_arg=mi_cap,
                                jitted=True,
                            )
                            isect_stat = jnp.stack(
                                [inf["max_isects_required"], inf["isect_overflow"]]
                            ).astype(jnp.int32)
                            return lv, (inf["radii"], isect_stat, pr)

                        return jax.value_and_grad(_inner, argnums=(0, 1, 2), has_aux=True)(
                            p_dict, c_m2d, b_state
                        )

                    jit_step_cache[jit_key] = _jitted_val_and_grad
                    while len(jit_step_cache) > jit_cache_max:
                        jit_step_cache.popitem(last=False)
                    step_fn = _jitted_val_and_grad
                else:
                    jit_step_cache.move_to_end(jit_key)

                (loss, (radii_out, isect_stat, pred)), (p_grads, m2d_grad, b_grads) = step_fn(
                    raw_params,
                    carrier,
                    bil_state,
                    viewmats,
                    Ks,
                    target_rgb,
                    view_idx_arr,
                    valid_mask,
                    dyn_vals,
                )
                info: dict[str, Any] = {
                    "radii": radii_out,
                    "width": width,
                    "height": height,
                    "n_cameras": n_cams,
                    "n_batches": 1,
                    "means2d": carrier,
                }
                if need_log or step < start_step + 20 or step % 50 == 0:
                    req_pairs, overflowed = (int(v) for v in np.asarray(isect_stat))
                    if overflowed:
                        max_isects_demand = max(
                            max_isects_demand, min(_bucket_isects(req_pairs * 2), max_isects_bound)
                        )
            else:

                def _loss_fn(p_dict, c_m2d, b_state):
                    lv, inf, pr = _eval_loss(
                        p_dict,
                        c_m2d,
                        b_state,
                        viewmats,
                        Ks,
                        target_rgb,
                        view_idx_arr,
                        valid_mask,
                        extra_rast_kwargs,
                        w_img=width,
                        h_img=height,
                        deg=sh_degree,
                        ut_on=use_ut,
                        eval3d_on=use_eval3d,
                        packed_on=effective_packed,
                        bg_def=bil_graphdef,
                    )
                    return lv, (inf, pr)

                (loss, (info, pred)), (p_grads, m2d_grad, b_grads) = jax.value_and_grad(
                    _loss_fn, argnums=(0, 1, 2), has_aux=True
                )(raw_params, carrier, bil_state)

            if m2d_grad is not None:
                info["means2d_absgrad" if cfg.absgrad else "means2d_grad"] = m2d_grad

            strategy.step_pre_backward(scene.splats, optimizers, strategy_state, step, info)

            radii = info.get("radii")
            if radii is not None:
                if effective_packed and info.get("gaussian_ids") is not None:
                    vis = jnp.zeros((n,), dtype=jnp.bool_).at[info["gaussian_ids"]].set(True)
                else:
                    vis = jnp.any(jnp.all(radii > 0, axis=-1), axis=0)
            else:
                vis = jnp.ones((n,), dtype=jnp.bool_)

            for name, opt in optimizers.items():
                opt.step(visibility=vis, grads=p_grads[name])

            if bil_opt is not None and b_grads is not None:
                bil_opt.update(bil_grids, b_grads)

            if isinstance(strategy, MCMCStrategy):
                strategy.step_post_backward(
                    scene.splats,
                    optimizers,
                    strategy_state,
                    step,
                    info,
                    lr=optimizers["means"].param_groups[0]["lr"],
                    scene=scene,
                )
            else:
                strategy.step_post_backward(
                    scene.splats,
                    optimizers,
                    strategy_state,
                    step,
                    info,
                    packed=effective_packed,
                    scene=scene,
                )

            last_loss = float(loss)
            if need_log:
                pred_clip = jnp.clip(pred, 0.0, 1.0)
                mse = float(jnp.mean((pred_clip - target_rgb) ** 2))
                last_psnr = -10.0 * math.log10(max(mse, 1e-10))
                last_ssim = float(ssim(pred_clip, target_rgb))
                print(
                    f"Step {step + 1:5d}/{cfg.max_steps} | N={scene.num_gaussians():7d} | "
                    f"Loss={last_loss:.4f} | PSNR={last_psnr:.2f} dB | SSIM={last_ssim:.4f}"
                )
            if cfg.checkpoint_dir is not None and step + 1 in (*cfg.save_steps, cfg.max_steps):
                save_orbax_checkpoint(
                    cfg.checkpoint_dir / f"step_{step + 1:06d}",
                    splats=scene.splats,
                    step=step,
                    optimizers=optimizers,
                    strategy_state=strategy_state,
                    aux_state=(
                        {
                            "bilateral_grid": {
                                "params": {"grids": bil_grids.grids.get_value()},
                                "opt_state": nnx.state(bil_opt),
                            }
                        }
                        if bil_grids is not None and bil_opt is not None
                        else None
                    ),
                    metadata={
                        "sh_degree": cfg.sh_degree,
                        "strategy": cfg.strategy,
                        "normalize": normalize,
                        "scene_scale": scene_scale,
                    },
                )
        if colmap_iter is not None:
            # Exhaust StopIteration so Grain's multiprocessing iterator shuts down cleanly.
            next(colmap_iter, None)
        completed_loader = True
    finally:
        if not completed_loader:
            close_dataloader_iterator(colmap_iter)

    elapsed = time.perf_counter() - t0
    if cfg.save_ply or cfg.compress_png:
        cfg.result_dir.mkdir(parents=True, exist_ok=True)
        splats_np = {k: v.get_value() for k, v in scene.splats.items()}
        if cfg.save_ply:
            export_splats(
                means=splats_np["means"],
                scales=splats_np["scales"],
                quats=splats_np["quats"],
                opacities=splats_np["opacities"],
                sh0=splats_np["sh0"],
                shN=splats_np["shN"],
                format="ply",
                save_to=str(cfg.result_dir / "splats.ply"),
            )
        if cfg.compress_png:
            PngCompression().compress(str(cfg.result_dir / "compressed"), splats_np)

    result: dict[str, float] = {
        "loss": last_loss,
        "psnr": last_psnr,
        "ssim": last_ssim,
        "num_gaussians": float(scene.num_gaussians()),
    }

    if val_frames:
        assert u8_to_f32 is not None
        val_psnrs: list[float] = []
        raw_params = {k: v.get_value() for k, v in scene.splats.items()}
        colors = jnp.concatenate([raw_params["sh0"], raw_params["shN"]], axis=1)
        for f in val_frames:
            vm = jnp.asarray(f.camera.viewmat[None], dtype=jnp.float32)
            K = jnp.asarray(f.camera.K[None], dtype=jnp.float32)
            tgt = u8_to_f32(f.load_rgb())
            h, w = int(tgt.shape[1]), int(tgt.shape[2])
            pred_val, _, _ = rasterization(
                means=raw_params["means"],
                quats=raw_params["quats"],
                scales=jnp.exp(raw_params["scales"]),
                opacities=jax.nn.sigmoid(raw_params["opacities"]),
                colors=colors,
                viewmats=vm,
                Ks=K,
                width=w,
                height=h,
                sh_degree=cfg.sh_degree,
                packed=False,
                rasterize_mode="antialiased"
                if (cfg.antialiased and not cfg.with_ut)
                else "classic",
                with_ut=cfg.with_ut,
                with_eval3d=cfg.with_eval3d,
            )
            mse_v = float(jnp.mean((jnp.clip(pred_val, 0.0, 1.0) - tgt) ** 2))
            val_psnrs.append(-10.0 * math.log10(max(mse_v, 1e-10)))
        result["val_psnr"] = float(np.mean(val_psnrs))
        print(f"Val ({len(val_frames)} views) | PSNR={result['val_psnr']:.2f} dB")

    print(f"Done in {elapsed:.2f}s | Final N={scene.num_gaussians()} | PSNR={last_psnr:.2f} dB")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="3DGS / 3DGUT trainer in JAX + Flax NNX.")
    parser.add_argument("--data_type", choices=["colmap", "ncore"], default="colmap")
    parser.add_argument("--data_dir", type=Path, default=None)
    parser.add_argument("--images", type=str, default="images")
    parser.add_argument("--resolution", type=int, default=4)
    parser.add_argument("--normalize", action="store_true")
    parser.add_argument("--test_every", type=int, default=0)
    parser.add_argument("--data_factor", type=float, default=1.0)
    parser.add_argument("--ncore_camera_ids", nargs="*", default=[])
    parser.add_argument("--ncore_lidar_ids", nargs="*", default=[])
    parser.add_argument("--ncore_seek_offset_sec", type=float, default=None)
    parser.add_argument("--ncore_duration_sec", type=float, default=None)
    parser.add_argument("--ncore_max_lidar_points", type=int, default=500_000)
    parser.add_argument("--ncore_normalize_world_space", action="store_true")
    parser.add_argument("--ncore_rolling_shutter", action="store_true")
    parser.add_argument("--result_dir", type=Path, default=Path("results/simple_trainer"))
    parser.add_argument("--checkpoint_dir", type=Path, default=None)
    parser.add_argument(
        "--save_steps",
        type=int,
        nargs="*",
        default=[7000],
        help="Steps after which to save a checkpoint to --checkpoint_dir, in addition to the "
        "last step (default: 7000)",
    )
    parser.add_argument("--resume_from", type=Path, default=None)
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--sh_degree", type=int, default=3)
    parser.add_argument(
        "--means_lr_final",
        type=float,
        default=1.6e-6,
        help="Learning rate of the positions at the last step, after an exponential decay from "
        "1.6e-4 (default: 1.6e-6)",
    )
    parser.add_argument("--strategy", choices=["default", "mcmc"], default="default")
    parser.add_argument(
        "--init_opacity", type=float, default=0.1, help="Default: 0.1, with --strategy mcmc 0.5"
    )
    parser.add_argument(
        "--init_scale",
        type=float,
        default=1.0,
        help="Factor on the initial scales (default: 1.0, with --strategy mcmc 0.1)",
    )
    parser.add_argument(
        "--opacity_reg", type=float, default=0.0, help="Default: 0, with --strategy mcmc 0.01"
    )
    parser.add_argument(
        "--scale_reg", type=float, default=0.0, help="Default: 0, with --strategy mcmc 0.01"
    )
    parser.add_argument(
        "--cap_max",
        type=int,
        default=1_000_000,
        help="Maximum number of Gaussians with --strategy mcmc (default: 1000000)",
    )
    parser.add_argument("--packed", action="store_true")
    parser.add_argument("--absgrad", action="store_true")
    parser.add_argument("--antialiased", action="store_true")
    parser.add_argument("--with_ut", action="store_true")
    parser.add_argument("--with_eval3d", action="store_true")
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Bitwise-reproducible 3DGS gradients (rasterization(deterministic=True))",
    )
    parser.add_argument("--use_bilateral_grid", action="store_true")
    parser.add_argument("--compress_png", action="store_true")
    parser.add_argument("--save_ply", action="store_true")
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--cache_images",
        nargs="?",
        const="true",
        default="false",
        help="Cache decoded uint8 training images in Host RAM / pinned_host (true/false/auto)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of Grain DataLoader worker processes when streaming from disk (default: 4)",
    )
    args = parser.parse_args()
    if args.strategy == "mcmc":
        # The settings of 3DGS-MCMC. Options given on the command line take precedence.
        parser.set_defaults(init_opacity=0.5, init_scale=0.1, opacity_reg=0.01, scale_reg=0.01)
        args = parser.parse_args()
    cfg_kwargs = vars(args)
    cfg_kwargs["cache_images"] = parse_cache_images_arg(cfg_kwargs["cache_images"])
    run_training(Config(**cfg_kwargs))


if __name__ == "__main__":
    main()
