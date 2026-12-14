# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Flax NNX + gsplat-API trainer for 3DGS, 2DGS, and 3DGUT."""

from __future__ import annotations

import argparse
import functools
import math
import os
import time
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax import Array

from .._ops import _use_cute, _use_pallas
from ..data import (
    DEFAULT_NUM_WORKERS,
    Frame,
    close_dataloader_iterator,
    make_u8_to_f32_transfer,
    parse_cache_images_arg,
    prefetch_to_device,
    training_frame_dataloader,
)
from ..exporter import export_splats
from ..init_utils import knn_scale_init
from ..io_manager.colmap import (
    ColmapDataset,
    ColmapParser,
    load_colmap_images,
    load_colmap_points,
)
from ..losses import (
    depth_l1_loss,
    fused_l1_ssim_loss,
    opacity_reg_loss,
    scale_reg_loss,
    total_variation_loss,
)
from ..metrics import LPIPS, compute_image_metrics
from ..optimizers import SelectiveAdam
from ..rendering import rasterization, rasterization_2dgs
from ..scene import GaussianScene
from ..stage import Stage
from ..strategy import DefaultStrategy, MCMCStrategy
from ..strategy.ops import (
    _array_device,
    _gpu_gather_bucket_moment,
    _gpu_gather_bucket_param,
    _gpu_mcmc_inplace_moment,
    _gpu_mcmc_inplace_param,
    _gpu_morton_order_bucket,
    _gpu_permute_bucket_array,
    _gpu_reset_bucket_opacity,
    _inject_noise_means_bucket_jit,
    _next_rng_key,
    _put_on_device,
    plan_default_refine_device,
    plan_mcmc_refine_device,
    plan_mcmc_refine_gpu,
)
from ._step import build_compiled_train_step
from .bucket import bucket_capacity
from .checkpoint import (
    _restore_optax_adam_state,
    load_checkpoint as _load_orbax_checkpoint,
    save_checkpoint as _save_orbax_checkpoint,
)
from .modules import (
    PPISP,
    BilateralGrid,
    CameraOptModule,
    PPISPConfig,
    apply_bilateral_grid,
    apply_pose_deltas_to_viewmats,
    apply_ppisp,
    exponential_lr_decay,
    ppisp_regularization_loss,
)

_SHARED_JIT_STEP_CACHE_MAXSIZE = 32
_SHARED_JIT_STEP_CACHE: OrderedDict[Any, Callable[..., Any]] = OrderedDict()


def _make_pure_render_splats_fn(
    *,
    mode: str,
    packed: bool,
    absgrad: bool,
    tile_size: int,
    antialiased: bool,
    deterministic: bool,
    near_plane: float | None,
    far_plane: float | None,
    visible_only_projection: bool = False,
):
    """Build a stateless render callback so compiled `Trainer` steps can be shared across runs."""

    def _render(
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
        _raw_scales_opacities: tuple[Array, Array] | None = None,
        _projection_grad_carriers: tuple[Array, ...] | None = None,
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
        _bf16_aos: bool = False,
        _sh3_nvfp4: bool = False,
    ):
        means = splats["means"]
        quats = splats["quats"]
        if _raw_scales_opacities is not None:
            scales, opacities = _raw_scales_opacities
        else:
            scales = scales_activated if scales_activated is not None else jnp.exp(splats["scales"])
            opacities = (
                opacities_activated
                if opacities_activated is not None
                else jax.nn.sigmoid(splats["opacities"])
            )
        sh0, shN = splats["sh0"], splats["shN"]
        colors: Any = (sh0, shN) if not packed else jnp.concatenate([sh0, shN], axis=1)
        if mode == "2dgs":
            near_2d = 0.2 if near_plane is None else float(near_plane)
            far_2d = 200.0 if far_plane is None else float(far_plane)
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
                render_mode=render_mode_override or "RGB",  # type: ignore[arg-type]
                packed=packed,
                absgrad=absgrad,
                distloss=bool(distloss_override),
                tile_size=tile_size,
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
                _sh3_nvfp4=_sh3_nvfp4,
            )
        has_non_pinhole = (
            camera_model != "pinhole" or radial_coeffs is not None or tangential_coeffs is not None
        )
        use_ut = (mode == "3dgut") or has_non_pinhole
        near_3d = 0.01 if near_plane is None else float(near_plane)
        far_3d = 1e10 if far_plane is None else float(far_plane)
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
            packed=packed,
            absgrad=absgrad,
            tile_size=tile_size,
            max_isects=max_isects,
            rasterize_mode="antialiased" if antialiased else "classic",
            with_ut=use_ut,
            with_eval3d=use_ut,
            camera_model=camera_model,  # type: ignore[arg-type]
            radial_coeffs=radial_coeffs,
            tangential_coeffs=tangential_coeffs,
            means2d_grad_carrier=means2d_grad_carrier,
            deterministic=deterministic,
            _skip_shN_grad=_skip_shN_grad,
            _compute_cam_grad=_compute_cam_grad,
            _has_alpha_grad=_has_alpha_grad,
            _visible_only_projection=visible_only_projection,
            _projection_grad_carriers=_projection_grad_carriers,
            _defer_activation_bwd=_raw_scales_opacities is not None,
            _means_sh=_means_sh,
            _skip_isect_tail=_skip_isect_tail,
            _defer_sh_bwd=_defer_sh_bwd,
            _packed_slots=_packed_slots,
            _active_sh_degree=_active_sh_degree,
            _shn_v_gate=_shn_v_gate,
            _bf16_aos=_bf16_aos,
            _sh3_nvfp4=_sh3_nvfp4,
        )

    return _render


@functools.partial(jax.jit, static_argnums=(2,))
def _downsample_view(target_rgb: Array, Ks: Array, factor: int) -> tuple[Array, Array]:
    """Box-downsample RGB target by integer ``factor`` and rescale camera intrinsics consistently."""
    h, w, ch = int(target_rgb.shape[-3]), int(target_rgb.shape[-2]), int(target_rgb.shape[-1])
    hd, wd = h // factor, w // factor
    lead = target_rgb.shape[:-3]
    crop = target_rgb[..., : hd * factor, : wd * factor, :]
    img = (
        crop.astype(jnp.float32) * jnp.float32(1.0 / 255.0)
        if crop.dtype == jnp.uint8
        else crop.astype(jnp.float32)
    )
    ds = img.reshape(*lead, hd, factor, wd, factor, ch).mean(axis=(-4, -2))
    ks_ds = Ks.at[..., :2, :].divide(jnp.float32(factor))
    return ds, ks_ds


def _xla_deterministic_ops_enabled() -> bool:
    """Whether ``XLA_FLAGS`` turns on ``--xla_gpu_deterministic_ops`` (the last setting wins).

    XLA reads the variable when JAX initializes its GPU backend, so it must be set before that.
    """
    enabled = False
    for token in os.environ.get("XLA_FLAGS", "").split():
        name, _, value = token.partition("=")
        if name == "--xla_gpu_deterministic_ops":
            enabled = value.lower() in ("", "true", "1")
    return enabled


def _sample_depth_at_points(depth_map: Array, points_2d: Array) -> Array:
    """Differentiable bilinear sampling of ``depth_map [H, W]`` at ``points_2d [M, 2]`` ``(u, v)``."""
    h, w = int(depth_map.shape[0]), int(depth_map.shape[1])
    u = jnp.clip(points_2d[:, 0], 0.0, float(max(w - 1, 0)))
    v = jnp.clip(points_2d[:, 1], 0.0, float(max(h - 1, 0)))
    u0 = jnp.floor(u).astype(jnp.int32)
    v0 = jnp.floor(v).astype(jnp.int32)
    u1 = jnp.minimum(u0 + 1, w - 1)
    v1 = jnp.minimum(v0 + 1, h - 1)
    wu = u - u0.astype(jnp.float32)
    wv = v - v0.astype(jnp.float32)
    d00 = depth_map[v0, u0]
    d01 = depth_map[v0, u1]
    d10 = depth_map[v1, u0]
    d11 = depth_map[v1, u1]
    return (1.0 - wv) * ((1.0 - wu) * d00 + wu * d01) + wv * ((1.0 - wu) * d10 + wu * d11)


def parse_resolution_schedule_arg(spec: str) -> tuple[tuple[int, int], ...]:
    """Parse a comma-separated ``until_step:factor`` resolution schedule string.

    An empty or whitespace-only string returns ``()``. For example, ``"4000:4,10000:2"``
    returns ``((4000, 4), (10000, 2))``. Raises ``ValueError`` on malformed entries or
    values outside ``until_step >= 0`` and ``factor >= 1``.
    """
    text = spec.strip()
    if not text:
        return ()
    pairs: list[tuple[int, int]] = []
    for raw_item in text.split(","):
        item = raw_item.strip()
        parts = item.split(":")
        if len(parts) != 2 or not parts[0].strip() or not parts[1].strip():
            raise ValueError(
                f"Invalid resolution schedule entry {raw_item!r}; expected 'until_step:factor'"
            )
        try:
            until_step = int(parts[0].strip())
            factor = int(parts[1].strip())
        except ValueError as exc:
            raise ValueError(
                f"Invalid resolution schedule entry {raw_item!r}; step and factor must be integers"
            ) from exc
        if until_step < 0 or factor < 1:
            raise ValueError(
                "resolution_schedule entries must satisfy until_step >= 0 and factor >= 1, "
                f"got {(until_step, factor)!r}"
            )
        pairs.append((until_step, factor))
    return tuple(sorted(pairs))


@dataclass
class TrainConfig:
    """Configuration for 3DGS / 2DGS / 3DGUT training."""

    max_steps: int = 30_000
    sh_degree: int = 3
    sh_degree_interval: int = 1000
    init_opacity: float = 0.1
    init_scale: float = 1.0
    means_lr: float = 1.6e-4
    means_lr_final: float | None = None
    means_lr_delay_steps: int = 0
    means_lr_delay_mult: float = 1.0
    scales_lr: float = 5e-3
    opacities_lr: float = 5e-2
    quats_lr: float = 1e-3
    sh0_lr: float = 2.5e-3
    shN_lr: float = 2.5e-3 / 20.0
    shN_param_dtype: Literal["float32", "bfloat16"] = "float32"
    shN_moment_dtype: Literal["float32", "bfloat16", "bfloat16_row", "rmsprop_row"] = "float32"
    raster_aos_dtype: Literal["float32", "bfloat16"] = "float32"
    shN_quant: Literal["none", "nvfp4"] = "none"
    shn_active_ratio: float = 1.0
    shn_active_start_iter: int = 15_000
    shn_active_update_every: int = 500
    resolution_schedule: tuple[tuple[int, int], ...] = ()
    tile_bwd_keep_ratio: float = 1.0
    tile_bwd_start_iter: int = 0
    tile_bwd_stop_iter: int | None = None
    adam_bias_correction: bool = True
    ssim_lambda: float = 0.2
    opacity_reg: float = 0.0
    scale_reg: float = 0.0
    normal_loss_weight: float = 0.0
    normal_start_iter: int = 0
    dist_loss_weight: float = 0.0
    dist_start_iter: int = 0
    near_plane: float | None = None
    far_plane: float | None = None
    depth_loss: bool = False
    depth_lambda: float = 1e-2
    pose_opt: bool = False
    pose_opt_lr: float = 1e-5
    pose_opt_reg: float = 1e-6
    post_processing: Literal["none", "bilateral_grid", "ppisp"] = "none"
    bilateral_grid_shape: tuple[int, int, int] = (16, 16, 8)
    bilateral_grid_lr: float = 2e-3
    bilateral_grid_tv_weight: float = 10.0
    ppisp_lr: float = 2e-3
    ppisp_reg_weight: float = 1.0
    lpips_net: Literal["alex", "vgg"] = "alex"
    eval_color_correct: bool = False
    strategy: Literal["default", "mcmc"] = "default"
    mode: Literal["3dgs", "2dgs", "3dgut"] = "3dgs"
    packed: bool = False
    absgrad: bool = False
    antialiased: bool = False
    tile_size: int = 16
    cap_max: int = 1_000_000
    grow_budget_max: int | None = None
    post_prune_every: int = 0
    post_prune_stop_iter: int = 0
    post_prune_opa: float = 0.015
    seed: int = 42
    deterministic: bool = False
    use_jit: bool = True
    use_bucketing: bool = False
    bucket_min_size: int = 1024
    bucket_step: int | None = None
    jit_cache_maxsize: int = 32
    adaptive_max_isects: bool = True
    cache_images: bool | Literal["auto"] = False
    num_workers: int = DEFAULT_NUM_WORKERS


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


class Trainer:
    """End-to-end Flax NNX Gaussian Splatting trainer using ``Stage`` & ``Strategy``."""

    def __init__(
        self,
        scene: GaussianScene,
        config: TrainConfig | None = None,
        scene_scale: float = 1.0,
        *,
        num_views: int = 1,
        num_cameras: int = 1,
    ) -> None:
        self.scene = scene
        self.cfg = config or TrainConfig()
        if self.cfg.deterministic:
            # The bilateral grid, 2DGS and 3DGUT still accumulate gradients with float atomics
            # or scatter-adds. The depth loss samples the rendered depth bilinearly, whose
            # backward is an XLA scatter-add: reproducible on CPU or with XLA's deterministic ops.
            depth_ok = jax.default_backend() == "cpu" or _xla_deterministic_ops_enabled()
            unsupported = [
                name
                for name, on in (
                    (f"mode={self.cfg.mode!r}", self.cfg.mode != "3dgs"),
                    (
                        "post_processing='bilateral_grid'",
                        self.cfg.post_processing == "bilateral_grid",
                    ),
                    (
                        "depth_loss without XLA_FLAGS=--xla_gpu_deterministic_ops=true",
                        self.cfg.depth_loss and not depth_ok,
                    ),
                )
                if on
            ]
            if unsupported:
                raise ValueError(
                    "TrainConfig(deterministic=True) supports 3DGS training without "
                    "post_processing='bilateral_grid'; on GPU, depth_loss also needs "
                    f"XLA_FLAGS=--xla_gpu_deterministic_ops=true; got {', '.join(unsupported)}"
                )
        self.scene_scale = float(scene_scale)
        self.num_views = max(int(num_views), 1)
        self.num_cameras = max(int(num_cameras), 1)
        self._base_means_lr = float(self.cfg.means_lr) * self.scene_scale
        self._final_means_lr = (
            float(self.cfg.means_lr_final) * self.scene_scale
            if self.cfg.means_lr_final is not None
            else None
        )
        self.last_eval_metrics: dict[str, float] | None = None

        lr_map = {
            "means": self._base_means_lr,
            "scales": self.cfg.scales_lr,
            "quats": self.cfg.quats_lr,
            "opacities": self.cfg.opacities_lr,
            "sh0": self.cfg.sh0_lr,
            "shN": self.cfg.shN_lr,
        }
        self._res_schedule: tuple[tuple[int, int], ...] = tuple(
            sorted((int(s), int(f)) for s, f in self.cfg.resolution_schedule)
        )
        for until_s, ds_f in self._res_schedule:
            if until_s < 0 or ds_f < 1:
                raise ValueError(
                    "resolution_schedule entries must be (until_step >= 0, factor >= 1), "
                    f"got {(until_s, ds_f)!r}"
                )
        if not (0.0 < float(self.cfg.shn_active_ratio) <= 1.0):
            raise ValueError(
                f"shn_active_ratio must be in (0, 1], got {self.cfg.shn_active_ratio!r}"
            )
        if float(self.cfg.shn_active_ratio) < 1.0 and self.cfg.shN_moment_dtype not in (
            "bfloat16_row",
            "rmsprop_row",
        ):
            raise ValueError(
                "shn_active_ratio < 1.0 requires shN_moment_dtype='bfloat16_row' or 'rmsprop_row'"
            )
        if not (0.0 < float(self.cfg.tile_bwd_keep_ratio) <= 1.0):
            raise ValueError(
                f"tile_bwd_keep_ratio must be in (0, 1], got {self.cfg.tile_bwd_keep_ratio!r}"
            )
        if self.cfg.grow_budget_max is not None and int(self.cfg.grow_budget_max) < 1:
            raise ValueError(f"grow_budget_max must be >= 1, got {self.cfg.grow_budget_max!r}")
        if int(self.cfg.post_prune_every) < 0 or int(self.cfg.post_prune_stop_iter) < 0:
            raise ValueError(
                "post_prune_every and post_prune_stop_iter must be >= 0, got "
                f"({self.cfg.post_prune_every!r}, {self.cfg.post_prune_stop_iter!r})"
            )
        if int(self.cfg.post_prune_every) > 0 and int(self.cfg.post_prune_stop_iter) == 0:
            raise ValueError(
                "post_prune_every > 0 requires post_prune_stop_iter > 0 (typically >= refine_stop_iter)"
            )
        if (self.cfg.grow_budget_max is not None or int(self.cfg.post_prune_every) > 0) and (
            self.cfg.strategy != "default" or not self.cfg.use_bucketing
        ):
            raise ValueError(
                "grow_budget_max and post_prune_every require strategy='default' and use_bucketing=True"
            )
        if self.cfg.shN_param_dtype not in ("float32", "bfloat16"):
            raise ValueError(
                f"shN_param_dtype must be 'float32' or 'bfloat16', got {self.cfg.shN_param_dtype!r}"
            )
        if self.cfg.raster_aos_dtype not in ("float32", "bfloat16"):
            raise ValueError(
                "raster_aos_dtype must be 'float32' or 'bfloat16', "
                f"got {self.cfg.raster_aos_dtype!r}"
            )
        if self.cfg.shN_quant not in ("none", "nvfp4"):
            raise ValueError(f"shN_quant must be 'none' or 'nvfp4', got {self.cfg.shN_quant!r}")
        if self.cfg.shN_moment_dtype not in ("float32", "bfloat16", "bfloat16_row", "rmsprop_row"):
            raise ValueError(
                "shN_moment_dtype must be 'float32', 'bfloat16', 'bfloat16_row', or 'rmsprop_row', "
                f"got {self.cfg.shN_moment_dtype!r}"
            )
        if self.cfg.shN_param_dtype == "bfloat16" and "shN" in self.scene.splats:
            shn_entry = self.scene.splats["shN"]
            if isinstance(shn_entry, nnx.Variable):
                val_shn = shn_entry.get_value()
                if val_shn.dtype != jnp.bfloat16:
                    shn_entry.set_value(val_shn.astype(jnp.bfloat16))
            elif jnp.asarray(shn_entry).dtype != jnp.bfloat16:
                self.scene.splats["shN"] = jnp.asarray(shn_entry, dtype=jnp.bfloat16)
        shn_m_dtype = (
            jnp.bfloat16
            if self.cfg.shN_moment_dtype in ("bfloat16", "bfloat16_row")
            else (jnp.float32 if self.cfg.shN_moment_dtype == "float32" else None)
        )
        shn_row_v = self.cfg.shN_moment_dtype in ("bfloat16_row", "rmsprop_row")
        shn_drop_m = self.cfg.shN_moment_dtype == "rmsprop_row"
        self.optimizers: dict[str, SelectiveAdam] = {
            name: SelectiveAdam(
                [param],
                lr=lr_map.get(name, 1e-3),
                eps=1e-15,
                moment_dtype=shn_m_dtype if name == "shN" else None,
                row_second_moment=shn_row_v if name == "shN" else False,
                drop_first_moment=shn_drop_m if name == "shN" else False,
            )
            for name, param in self.scene.splats.items()
        }

        self.pose_module: CameraOptModule | None = None
        self._pose_tx: optax.GradientTransformation | None = None
        self._pose_opt_state: Any = None
        if self.cfg.pose_opt:
            self.pose_module = CameraOptModule(num_views=self.num_views)
            self._pose_tx = optax.adamw(
                learning_rate=float(self.cfg.pose_opt_lr),
                weight_decay=float(self.cfg.pose_opt_reg),
                eps=1e-15,
            )
            self._pose_opt_state = self._pose_tx.init(self.pose_module.embeds.get_value())

        self.bilateral_grid: BilateralGrid | None = None
        self.ppisp: PPISP | None = None
        self._post_tx: optax.GradientTransformation | None = None
        self._post_opt_state: Any = None
        if self.cfg.post_processing == "bilateral_grid":
            gx, gy, gw = self.cfg.bilateral_grid_shape
            self.bilateral_grid = BilateralGrid(
                num_views=self.num_views, grid_X=gx, grid_Y=gy, grid_W=gw
            )
            self._post_tx = optax.adam(learning_rate=float(self.cfg.bilateral_grid_lr), eps=1e-15)
            self._post_opt_state = self._post_tx.init(self.bilateral_grid.grids.get_value())
        elif self.cfg.post_processing == "ppisp":
            self.ppisp = PPISP(
                num_cameras=self.num_cameras,
                num_frames=self.num_views,
                config=PPISPConfig(),
            )
            self._post_tx = optax.adam(learning_rate=float(self.cfg.ppisp_lr), eps=1e-15)
            self._post_opt_state = self._post_tx.init(self.ppisp.param_dict())
        elif self.cfg.post_processing != "none":
            raise ValueError(
                f"Unknown post_processing {self.cfg.post_processing!r}; "
                "expected 'none', 'bilateral_grid', or 'ppisp'."
            )

        self.strategy: MCMCStrategy | DefaultStrategy
        if self.cfg.strategy == "mcmc":
            self.strategy = MCMCStrategy(cap_max=self.cfg.cap_max, verbose=False)
        else:
            if self.cfg.mode == "3dgut":
                warnings.warn(
                    "TrainConfig(mode='3dgut', strategy='default'): 3DGUT (with_eval3d=True) "
                    "does not backpropagate through means2d, so DefaultStrategy will not densify. "
                    "Use strategy='mcmc' for 3DGUT training.",
                    UserWarning,
                    stacklevel=2,
                )
            key_for_grad: Literal["means2d", "gradient_2dgs"] = (
                "gradient_2dgs" if self.cfg.mode == "2dgs" else "means2d"
            )
            self.strategy = DefaultStrategy(
                absgrad=self.cfg.absgrad,
                grow_budget_max=self.cfg.grow_budget_max,
                post_prune_every=int(self.cfg.post_prune_every),
                post_prune_stop_iter=int(self.cfg.post_prune_stop_iter),
                post_prune_opa=float(self.cfg.post_prune_opa),
                key_for_gradient=key_for_grad,
                verbose=False,
            )
        self.strategy.check_sanity(self.scene.splats, self.optimizers)
        self.strategy_state = (
            self.strategy.initialize_state()
            if isinstance(self.strategy, MCMCStrategy)
            else self.strategy.initialize_state(scene_scale=self.scene_scale)
        )

        self.stage = Stage()
        self.stage.add_scene(self.scene, self._render_splats)
        self._jit_step_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._jit_eval_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._lr_cache: tuple[tuple[float, ...], Array] | None = None
        self._mcmc_scale_cache: tuple[float, Array] | None = None
        self._zero_f32_scalar: Array = jnp.asarray(0.0, dtype=jnp.float32)
        self._shn_v_thr: float = -1.0
        self._shn_v_thr_arr: Array = jnp.asarray(-1.0, dtype=jnp.float32)
        self._n_scalar_cache: tuple[int, Array] | None = None
        self._sh_deg_scalar_cache: dict[int, Array] = {}
        self._owned_param_ids: set[int] = set()
        self._dummy_grad2d_1: Array | None = jnp.zeros((1,), dtype=jnp.float32)
        self._dummy_count_1: Array | None = jnp.zeros((1,), dtype=jnp.float32)
        self._dummy_radii_1: Array | None = jnp.zeros((1,), dtype=jnp.float32)
        self._bucket: dict[str, Any] | None = None
        self._bucket_dirty: bool = False
        self._morton_initialized: bool = False
        self._morton_post_refine_done: bool = False
        self._last_morton_step: int = -1
        self._syncing_bucket: bool = False
        self._hooked_param_ids: set[int] = set()
        self._lpips_fn: LPIPS | None = None
        self._max_isects_cap: int = 0
        self._max_isects_demand: int = 0
        if self.cfg.use_bucketing:
            self._attach_bucket_hooks()

    def current_means_lr(self, step: int) -> float:
        """Compute current learning rate for ``means`` (with optional exponential decay)."""
        if self._final_means_lr is None:
            return self._base_means_lr
        return exponential_lr_decay(
            step=step,
            lr_init=self._base_means_lr,
            lr_final=self._final_means_lr,
            max_steps=max(self.cfg.max_steps, 1),
            lr_delay_steps=self.cfg.means_lr_delay_steps,
            lr_delay_mult=self.cfg.means_lr_delay_mult,
        )

    def _raw_num_gaussians(self) -> int:
        if self._bucket is not None:
            return int(self._bucket["n"])
        means_entry = self.scene.splats["means"]
        return (
            int(means_entry.get_raw_value().shape[0])
            if isinstance(means_entry, nnx.Variable)
            else int(jnp.asarray(means_entry).shape[0])
        )

    def _on_bucket_read(self) -> None:
        if self._bucket_dirty and not self._syncing_bucket:
            self._flush_bucket()

    def _on_bucket_write(self) -> None:
        if not self._syncing_bucket:
            self._flush_and_drop_bucket()

    def _invalidate_bucket(self) -> None:
        self._bucket = None
        self._bucket_dirty = False
        self._morton_initialized = False
        self._morton_post_refine_done = False
        self._last_morton_step = -1
        self._trivial_ci_dirty = False

    def _maybe_morton_reorder_bucket(self, step: int, *, just_refined: bool) -> None:
        """Periodically sort active bucketed Gaussians in 3D Morton order on GPU.

        Preserves identical optimization semantics while collapsing warp/CTA visibility
        fragmentation caused by appended densification children and MCMC relocations.
        """
        b = self._bucket
        if b is None or self.cfg.deterministic:
            return
        n_cur = int(b["n"])
        cap_cur = int(b["cap"])
        if n_cur < 65_536 or "means" not in b["params"]:
            return
        if not (type(self.scene) is GaussianScene and self.scene._is_trivial_topology()):
            return
        means_arr = b["params"]["means"]
        dev = _array_device(means_arr)
        if dev is None or dev.platform != "gpu":
            return
        refine_stop = int(self.strategy.refine_stop_iter)
        due_init = not self._morton_initialized
        due_periodic = just_refined and (step - self._last_morton_step >= 500)
        due_post_refine = (
            not self._morton_post_refine_done
            and step >= refine_stop
            and self._last_morton_step < step
        )
        if not (due_init or due_periodic or due_post_refine):
            return

        order = _gpu_morton_order_bucket(means_arr, jnp.asarray(n_cur, dtype=jnp.int32))
        del means_arr
        for group_key in ("params", "exp_avgs", "exp_avg_sqs"):
            group = b[group_key]
            for k_name in list(group.keys()):
                cur_arr = group[k_name]
                if (
                    isinstance(cur_arr, jax.Array)
                    and cur_arr.ndim >= 1
                    and cur_arr.shape[0] == cap_cur
                ):
                    del cur_arr
                    group[k_name] = _gpu_permute_bucket_array(group.pop(k_name), order)
                else:
                    del cur_arr
        for stat_key in ("grad2d", "count", "radii"):
            cur_stat = b[stat_key]
            if (
                isinstance(cur_stat, jax.Array)
                and cur_stat.ndim >= 1
                and cur_stat.shape[0] == cap_cur
            ):
                del cur_stat
                b[stat_key] = _gpu_permute_bucket_array(b.pop(stat_key), order)
            else:
                del cur_stat
        del order
        self._morton_initialized = True
        self._last_morton_step = step
        if step >= refine_stop:
            self._morton_post_refine_done = True
        self._bucket_dirty = True

    def _flush_bucket(self) -> None:
        if not self._bucket_dirty or self._bucket is None or self._syncing_bucket:
            return
        self._syncing_bucket = True
        try:
            b = self._bucket
            n = int(b["n"])
            new_params = b["params"]
            new_m = b["exp_avgs"]
            new_v = b["exp_avg_sqs"]
            dev = _array_device(new_params["means"]) if "means" in new_params else None
            for name, opt in self.optimizers.items():
                if name not in new_params:
                    continue
                p = opt.param_groups[0]["params"][0]
                st = opt.state[opt._param_key(p)]
                st["exp_avg"] = _put_on_device(np.asarray(new_m[name])[:n], dev)
                st["exp_avg_sq"] = _put_on_device(np.asarray(new_v[name])[:n], dev)
                new_p = opt._set_value(p, _put_on_device(np.asarray(new_params[name])[:n], dev))
                if new_p is not p:
                    old_key = opt._param_key(p)
                    opt.param_groups[0]["params"][0] = new_p
                    opt.state[opt._param_key(new_p)] = opt.state.pop(old_key)
                    if name in self.scene.splats:
                        self.scene.splats[name] = new_p
            if b["update_default_stats"]:
                self.strategy_state["grad2d"] = _put_on_device(np.asarray(b["grad2d"])[:n], dev)
                self.strategy_state["count"] = _put_on_device(np.asarray(b["count"])[:n], dev)
                if b["need_radii_stat"]:
                    self.strategy_state["radii"] = _put_on_device(np.asarray(b["radii"])[:n], dev)
            if b.get("has_mcmc_rng"):
                self.strategy_state["_rng_key"] = b["mcmc_rng_key"]
            if getattr(self, "_trivial_ci_dirty", False):
                self.scene.resize_trivial_topology(n)
                self._trivial_ci_dirty = False
            self._bucket_dirty = False
        finally:
            self._syncing_bucket = False

    def _release_synced_arrays(self, update_default_stats: bool, need_radii_stat: bool) -> None:
        """Drop what ``_flush_bucket`` writes, once a step has made the bucket newer than it.

        Reading a hooked parameter, an optimizer state or ``strategy_state`` flushes the bucket
        first, so these arrays are not read again. Kept, they are a second copy of every parameter
        and Adam moment on the device.
        """
        self._syncing_bucket = True
        try:
            for name, opt in self.optimizers.items():
                p = opt.param_groups[0]["params"][0]
                if name not in self.scene.splats or id(p) not in self._hooked_param_ids:
                    continue
                st = opt.state[opt._param_key(p)]
                st["exp_avg"] = st["exp_avg"][:0]
                st["exp_avg_sq"] = st["exp_avg_sq"][:0]
                p.set_raw_value(p.get_raw_value()[:0])
            if update_default_stats:
                self.strategy_state["grad2d"] = None
                self.strategy_state["count"] = None
                if need_radii_stat:
                    self.strategy_state["radii"] = None
        finally:
            self._syncing_bucket = False

    def _flush_and_drop_bucket(self) -> None:
        self._flush_bucket()
        self._invalidate_bucket()

    def sync_bucket(self) -> None:
        """Synchronize any buffered bucketed state back into ``scene``, ``optimizers``, and ``strategy_state``."""
        self._flush_bucket()

    @staticmethod
    def _chain_var_hook(existing: Any, new_hook: Callable[[Any, Any], Any]) -> Any:
        if existing is None:
            return new_hook
        if isinstance(existing, tuple):
            return (*existing, new_hook)
        return (existing, new_hook)

    def _attach_bucket_hooks(self) -> None:
        if not isinstance(self.strategy_state, _BucketSyncDict):
            self.strategy_state = _BucketSyncDict(
                self.strategy_state,
                on_read=self._on_bucket_read,
                on_write=self._on_bucket_write,
            )
        for name, opt in self.optimizers.items():
            if name not in self.scene.splats:
                continue
            group = opt.param_groups[0]
            p = group["params"][0]
            raw_val = p.get_raw_value() if isinstance(p, nnx.Variable) else jnp.asarray(p)
            st = opt._ensure_state(p, raw_val)
            p_key = opt._param_key(p)
            if not isinstance(st, _BucketSyncDict):
                opt.state[p_key] = _BucketSyncDict(
                    st,
                    on_read=self._on_bucket_read,
                    on_write=self._on_bucket_write,
                )
            if isinstance(p, nnx.Variable) and id(p) not in self._hooked_param_ids:
                meta = p._var_metadata
                if meta is None:
                    meta = {}
                    p._var_metadata = meta

                def _on_get(var: Any, val: Any, *, _tr: Trainer = self) -> Any:
                    if _tr._bucket_dirty and not _tr._syncing_bucket:
                        _tr._flush_bucket()
                        return var.get_raw_value()
                    return val

                def _on_set(var: Any, val: Any, *, _tr: Trainer = self) -> Any:
                    del var
                    if not _tr._syncing_bucket:
                        _tr._flush_and_drop_bucket()
                    return val

                # Prepend read hook so we flush before any user hook inspects val;
                # run write hook before overwriting so other dirty fields are saved first.
                prev_get = meta.get("on_get_value")
                meta["on_get_value"] = (
                    (_on_get, prev_get)
                    if (prev_get is not None and not isinstance(prev_get, tuple))
                    else ((_on_get, *prev_get) if isinstance(prev_get, tuple) else _on_get)
                )
                meta["on_set_value"] = self._chain_var_hook(meta.get("on_set_value"), _on_set)
                self._hooked_param_ids.add(id(p))

    @staticmethod
    def _bucket_pair_cap(n: int) -> int:
        if n <= 1024:
            return 1024
        bit = 1 << (n - 1).bit_length()
        half = (bit >> 1) + (bit >> 2)
        return half if n <= half else bit

    def _pair_arena_bounds(self, n_entries: int, width: int, height: int) -> tuple[int, int]:
        """Static default and physical upper bound of the tile-Gaussian pair arena."""
        tile_sz = int(self.cfg.tile_size)
        bound = n_entries * math.ceil(width / tile_sz) * math.ceil(height / tile_sz)
        default_per_g = 64 if tile_sz <= 8 else 32
        return min(bound, max(n_entries * default_per_g, 8192)), bound

    def _with_isect_demand(self, max_isects: int | None, static: int, bound: int) -> int | None:
        """Lift ``max_isects`` to what an observed overflow required (never below ``static``)."""
        if self._max_isects_demand <= 0:
            return max_isects
        return min(max(self._max_isects_demand, max_isects or static), bound)

    def _note_isect_stat(self, isect_stat: Array, max_isects: int | None, bound: int) -> int:
        """Record a pair-arena overflow reported by a jitted step; returns the pairs required."""
        required, overflowed = (int(v) for v in np.asarray(isect_stat))
        if overflowed:
            self._max_isects_demand = max(
                self._max_isects_demand, min(self._bucket_pair_cap(required * 2), bound)
            )
            arena = "the static default" if max_isects is None else f"max_isects={max_isects:,}"
            warnings.warn(
                f"Tile-Gaussian intersections overflowed {arena} ({required:,} required), so "
                "recent training renders dropped Gaussians; growing max_isects to "
                f"{self._max_isects_demand:,}.",
                RuntimeWarning,
                stacklevel=3,
            )
        return required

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
        shn_param_bf16: bool = False,
        bf16_aos: bool = False,
        shn_quant: Literal["none", "nvfp4"] = "none",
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
        is_2dgs = self.cfg.mode == "2dgs"
        need_2d_geom = is_2dgs and (
            float(normal_loss_weight) > 0.0 or float(dist_loss_weight) > 0.0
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
            bool(shn_param_bf16),
            bool(bf16_aos),
            shn_quant,
            bool(enable_tile_bwd_sampling),
            bool(enable_shn_v_gate),
        )
        fn = self._jit_step_cache.get(key)
        if fn is not None:
            self._jit_step_cache.move_to_end(key)
            return fn
        can_share = (
            aux_config is None
            and type(self)._render_splats is Trainer._render_splats
            and "_render_splats" not in self.__dict__
        )
        # Only the fused trainer tail (and fused projection Adam) can consume partially written
        # projection gradients. When scale_reg > 0, scales updates all active rows in fused Adam.
        fuse_projection_activations = (
            can_share
            and fused6_backend == "pallas"
            and self.cfg.mode == "3dgs"
            and self.cfg.strategy in ("default", "mcmc")
            and not self.cfg.packed
        )
        visible_only_projection = (
            fused6_backend == "pallas"
            and self.cfg.mode == "3dgs"
            and self.cfg.strategy in ("default", "mcmc")
            and (self.cfg.scale_reg == 0.0 or (fuse_projection_activations and sh_degree > 0))
        )
        shared_key: Any = None
        if can_share:
            shared_key = (
                self.cfg.mode,
                bool(self.cfg.packed),
                bool(self.cfg.absgrad),
                int(self.cfg.tile_size),
                bool(self.cfg.antialiased),
                bool(self.cfg.deterministic),
                None if self.cfg.near_plane is None else float(self.cfg.near_plane),
                None if self.cfg.far_plane is None else float(self.cfg.far_plane),
                float(self.cfg.ssim_lambda),
                float(self.cfg.opacity_reg),
                float(self.cfg.scale_reg),
                bool(jax.config.jax_enable_x64),
                visible_only_projection,
                fuse_projection_activations,
                key,
            )
            fn = _SHARED_JIT_STEP_CACHE.get(shared_key)
            if fn is not None:
                _SHARED_JIT_STEP_CACHE.move_to_end(shared_key)
        if fn is None:
            render_fn = (
                _make_pure_render_splats_fn(
                    mode=self.cfg.mode,
                    packed=bool(self.cfg.packed),
                    absgrad=bool(self.cfg.absgrad),
                    tile_size=int(self.cfg.tile_size),
                    antialiased=bool(self.cfg.antialiased),
                    deterministic=bool(self.cfg.deterministic),
                    near_plane=self.cfg.near_plane,
                    far_plane=self.cfg.far_plane,
                    visible_only_projection=visible_only_projection,
                )
                if can_share
                else self._render_splats
            )
            fn = build_compiled_train_step(
                render_splats_fn=render_fn,
                is_2dgs=is_2dgs,
                cap=cap,
                c=c,
                height=height,
                width=width,
                sh_degree=sh_degree,
                ssim_lambda=float(self.cfg.ssim_lambda),
                opacity_reg=float(self.cfg.opacity_reg),
                scale_reg=float(self.cfg.scale_reg),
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
                antialiased=bool(self.cfg.antialiased),
                absgrad=bool(self.cfg.absgrad),
                opt_hparams=opt_hparams,
                max_isects=max_isects,
                enable_mcmc_noise=enable_mcmc_noise,
                mcmc_noise_t=mcmc_noise_t,
                mcmc_noise_k=mcmc_noise_k,
                aux_config=aux_config,
                shn_moment_mode=shn_moment_mode,
                shn_param_bf16=bool(shn_param_bf16),
                bf16_aos=bool(bf16_aos),
                shn_quant=shn_quant,
                enable_tile_bwd_sampling=bool(enable_tile_bwd_sampling),
                tile_size=int(self.cfg.tile_size),
                enable_shn_v_gate=bool(enable_shn_v_gate),
            )
            if can_share:
                _SHARED_JIT_STEP_CACHE[shared_key] = fn
                while len(_SHARED_JIT_STEP_CACHE) > _SHARED_JIT_STEP_CACHE_MAXSIZE:
                    _, s_evicted = _SHARED_JIT_STEP_CACHE.popitem(last=False)
                    if hasattr(s_evicted, "clear_cache"):
                        s_evicted.clear_cache()
        self._jit_step_cache[key] = fn
        max_sz = int(self.cfg.jit_cache_maxsize)
        if max_sz > 0:
            while len(self._jit_step_cache) > max_sz:
                _, evicted = self._jit_step_cache.popitem(last=False)
                if not can_share and hasattr(evicted, "clear_cache"):
                    evicted.clear_cache()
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
        _bf16_aos: bool = False,
        _sh3_nvfp4: bool = False,
    ):
        if splats is self.scene.splats and self._bucket_dirty and not self._syncing_bucket:
            self._flush_bucket()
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
        sh0 = (
            splats["sh0"].get_value() if isinstance(splats["sh0"], nnx.Variable) else splats["sh0"]
        )
        shN = (
            splats["shN"].get_value() if isinstance(splats["shN"], nnx.Variable) else splats["shN"]
        )
        colors: Any = (sh0, shN) if not self.cfg.packed else jnp.concatenate([sh0, shN], axis=1)

        if self.cfg.mode == "2dgs":
            need_2dgs_geom = self.cfg.normal_loss_weight > 0.0 or self.cfg.dist_loss_weight > 0.0
            rmode_2d = render_mode_override or ("RGB+ED" if need_2dgs_geom else "RGB")
            use_dist_2d = (
                bool(distloss_override)
                if distloss_override is not None
                else (self.cfg.dist_loss_weight > 0.0)
            )
            near_2d = 0.2 if self.cfg.near_plane is None else float(self.cfg.near_plane)
            far_2d = 200.0 if self.cfg.far_plane is None else float(self.cfg.far_plane)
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
                packed=self.cfg.packed,
                absgrad=self.cfg.absgrad,
                distloss=use_dist_2d,
                tile_size=self.cfg.tile_size,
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
                _sh3_nvfp4=_sh3_nvfp4,
            )

        has_non_pinhole = (
            camera_model != "pinhole" or radial_coeffs is not None or tangential_coeffs is not None
        )
        use_ut = (self.cfg.mode == "3dgut") or has_non_pinhole
        near_3d = 0.01 if self.cfg.near_plane is None else float(self.cfg.near_plane)
        far_3d = 1e10 if self.cfg.far_plane is None else float(self.cfg.far_plane)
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
            packed=self.cfg.packed,
            absgrad=self.cfg.absgrad,
            tile_size=self.cfg.tile_size,
            max_isects=max_isects,
            rasterize_mode="antialiased" if self.cfg.antialiased else "classic",
            with_ut=use_ut,
            with_eval3d=use_ut,
            camera_model=camera_model,  # type: ignore[arg-type]
            radial_coeffs=radial_coeffs,
            tangential_coeffs=tangential_coeffs,
            means2d_grad_carrier=means2d_grad_carrier,
            deterministic=self.cfg.deterministic,
            _skip_shN_grad=_skip_shN_grad,
            _compute_cam_grad=_compute_cam_grad,
            _has_alpha_grad=_has_alpha_grad,
            _means_sh=_means_sh,
            _skip_isect_tail=_skip_isect_tail,
            _defer_sh_bwd=_defer_sh_bwd,
            _packed_slots=_packed_slots,
            _active_sh_degree=_active_sh_degree,
            _shn_v_gate=_shn_v_gate,
            _bf16_aos=_bf16_aos,
            _sh3_nvfp4=_sh3_nvfp4,
        )

    def _take_dummy_stat(self, attr: str, device: Any | None = None) -> Array:
        buf = getattr(self, attr)
        if buf is None:
            return jnp.zeros((1,), dtype=jnp.float32, device=device)
        setattr(self, attr, None)
        return jax.device_put(buf, device) if device is not None else buf

    @staticmethod
    def _pad_param_host(k_name: str, arr_np: np.ndarray, cap: int) -> np.ndarray:
        n_cur = int(arr_np.shape[0])
        if n_cur >= cap:
            return arr_np
        out = np.empty((cap, *arr_np.shape[1:]), dtype=arr_np.dtype)
        out[:n_cur] = arr_np
        if k_name == "means":
            out[n_cur:] = 1e12
        elif k_name == "opacities":
            out[n_cur:] = -100.0
        elif k_name == "scales":
            out[n_cur:] = -10.0
        elif k_name == "quats":
            out[n_cur:] = (1.0, 0.0, 0.0, 0.0)
        else:
            out[n_cur:] = 0.0
        return out

    @staticmethod
    def _pad_zeros_host(arr_np: np.ndarray, cap: int) -> np.ndarray:
        n_cur = int(arr_np.shape[0])
        if n_cur >= cap:
            return arr_np
        out = np.zeros((cap, *arr_np.shape[1:]), dtype=arr_np.dtype)
        out[:n_cur] = arr_np
        return out

    @classmethod
    def _pad_splats_and_moments(
        cls,
        raw_params: dict[str, Array],
        exp_avgs: dict[str, Array],
        exp_avg_sqs: dict[str, Array],
        pad: int,
    ) -> tuple[dict[str, Array], dict[str, Array], dict[str, Array]]:
        padded_params: dict[str, Array] = {}
        padded_m: dict[str, Array] = {}
        padded_v: dict[str, Array] = {}
        dev = _array_device(raw_params["means"]) if "means" in raw_params else None
        for k_name, arr in raw_params.items():
            arr_np = np.asarray(arr)
            cap = int(arr_np.shape[0]) + pad
            padded_params[k_name] = _put_on_device(cls._pad_param_host(k_name, arr_np, cap), dev)
            if k_name in exp_avgs:
                padded_m[k_name] = _put_on_device(
                    cls._pad_zeros_host(np.asarray(exp_avgs[k_name]), cap), dev
                )
                padded_v[k_name] = _put_on_device(
                    cls._pad_zeros_host(np.asarray(exp_avg_sqs[k_name]), cap), dev
                )
        return padded_params, padded_m, padded_v

    def _cache_put_jit(self, key: tuple[Any, ...], fn: Any) -> Any:
        self._jit_step_cache[key] = fn
        max_sz = int(self.cfg.jit_cache_maxsize)
        if max_sz > 0:
            while len(self._jit_step_cache) > max_sz:
                _, evicted = self._jit_step_cache.popitem(last=False)
                if hasattr(evicted, "clear_cache"):
                    evicted.clear_cache()
        return fn

    def _get_packed_count_fn(
        self,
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
            self.cfg.mode,
            bool(self.cfg.antialiased),
            self.cfg.near_plane,
            self.cfg.far_plane,
        )
        fn = self._jit_step_cache.get(key)
        if fn is not None:
            self._jit_step_cache.move_to_end(key)
            return fn

        is_2dgs = self.cfg.mode == "2dgs"
        calc_comp = bool(self.cfg.antialiased)
        near_2d = 0.2 if self.cfg.near_plane is None else float(self.cfg.near_plane)
        far_2d = 200.0 if self.cfg.far_plane is None else float(self.cfg.far_plane)
        near_3d = 0.01 if self.cfg.near_plane is None else float(self.cfg.near_plane)
        far_3d = 1e10 if self.cfg.far_plane is None else float(self.cfg.far_plane)

        from ..pallas.projection import (
            fully_fused_projection_2dgs_pallas,
            fully_fused_projection_pallas,
        )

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

        return self._cache_put_jit(key, _count)

    def _get_aux_jit_fn(
        self,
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
            float(self.cfg.normal_loss_weight),
            float(self.cfg.dist_loss_weight),
            float(self.cfg.depth_lambda) if depth_m > 0 else 0.0,
            max_isects,
            packed_cap,
        )
        fn = self._jit_step_cache.get(key)
        if fn is not None:
            self._jit_step_cache.move_to_end(key)
            return fn

        is_2dgs = self.cfg.mode == "2dgs"
        ssim_lambda = float(self.cfg.ssim_lambda)
        opacity_reg = float(self.cfg.opacity_reg)
        scale_reg = float(self.cfg.scale_reg)
        normal_w = float(self.cfg.normal_loss_weight)
        dist_w = float(self.cfg.dist_loss_weight)
        depth_w = float(self.cfg.depth_lambda)
        bg_tv_w = float(self.cfg.bilateral_grid_tv_weight)
        ppisp_reg_w = float(self.cfg.ppisp_reg_weight)
        ppisp_cfg = self.ppisp.config if self.ppisp is not None else PPISPConfig()
        scene_scale = self.scene_scale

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
                    apply_pose_deltas_to_viewmats(pe, viewmats, image_ids)
                    if use_pose_opt
                    else viewmats
                )
                out = self._render_splats(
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
                    _bf16_aos=(self.cfg.raster_aos_dtype == "bfloat16"),
                    _sh3_nvfp4=(self.cfg.shN_quant == "nvfp4"),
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
                isect_stat = jnp.stack(
                    [info["max_isects_required"], info["isect_overflow"]]
                ).astype(jnp.int32)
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

        return self._cache_put_jit(key, _aux_val_and_grad)

    def train_step(
        self,
        step: int,
        viewmats: Array,
        Ks: Array,
        target_rgb: Array,
        *,
        sync_loss: bool = True,
        image_ids: Array | None = None,
        camera_ids: Array | None = None,
        depth_points: Array | None = None,
        depth_values: Array | None = None,
        camera_model: str = "pinhole",
        radial_coeffs: Array | None = None,
        tangential_coeffs: Array | None = None,
    ) -> dict[str, Any]:
        """Run one forward + backward + optimizer + densification step."""
        if self._res_schedule:
            ds_factor = 1
            for until_s, ds_f in self._res_schedule:
                if step < until_s:
                    ds_factor = ds_f
                    break
            if ds_factor > 1:
                h_raw, w_raw = int(target_rgb.shape[-3]), int(target_rgb.shape[-2])
                if h_raw // ds_factor >= 16 and w_raw // ds_factor >= 16:
                    target_rgb, Ks = _downsample_view(target_rgb, Ks, ds_factor)
                    if depth_points is not None:
                        depth_points = depth_points.at[..., :2].divide(jnp.float32(ds_factor))
        height, width = int(target_rgb.shape[-3]), int(target_rgb.shape[-2])
        sh_degree = min(step // max(self.cfg.sh_degree_interval, 1), self.cfg.sh_degree)
        n = self._raw_num_gaussians()
        C = int(viewmats.shape[0])

        if self._final_means_lr is not None and "means" in self.optimizers:
            self.optimizers["means"].param_groups[0]["lr"] = self.current_means_lr(step)

        is_default = type(self.strategy) is DefaultStrategy
        is_mcmc = type(self.strategy) is MCMCStrategy
        has_depth = (
            self.cfg.depth_loss
            and depth_points is not None
            and depth_values is not None
            and int(depth_points.shape[0]) > 0
        )
        has_aux = (
            self.pose_module is not None
            or self.bilateral_grid is not None
            or self.ppisp is not None
            or has_depth
            or camera_model != "pinhole"
            or radial_coeffs is not None
            or tangential_coeffs is not None
        )

        if self.cfg.use_jit and not self.cfg.packed and (is_default or is_mcmc):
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
                cap = bucket_capacity(
                    n, min_bucket=self.cfg.bucket_min_size, step=self.cfg.bucket_step
                )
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
                bucket_base_hit
                and b is not None
                and b["update_default_stats"]
                and not update_default_stats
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
                    self.strategy_state["grad2d"] = _put_on_device(
                        np.asarray(b["grad2d"])[:n], dev_b
                    )
                    self.strategy_state["count"] = _put_on_device(np.asarray(b["count"])[:n], dev_b)
                    if b["need_radii_stat"]:
                        self.strategy_state["radii"] = _put_on_device(
                            np.asarray(b["radii"])[:n], dev_b
                        )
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
                        grad2d_in = _put_on_device(
                            self._pad_zeros_host(np.asarray(grad2d_in), cap), dev_p
                        )
                        count_in = _put_on_device(
                            self._pad_zeros_host(np.asarray(count_in), cap), dev_p
                        )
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
                        k: (arr if id(arr) in owned else arr.copy())
                        for k, arr in raw_params.items()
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
                    if self._mcmc_scale_cache is None or self._mcmc_scale_cache[0] != ns_val:
                        self._mcmc_scale_cache = (ns_val, jnp.asarray(ns_val, dtype=jnp.float32))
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
                depth_m = (
                    int(depth_points.shape[0]) if has_depth and depth_points is not None else 0
                )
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
                bg_tv_w = (
                    float(self.cfg.bilateral_grid_tv_weight)
                    if post_mode == "bilateral_grid"
                    else 0.0
                )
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
                pose_state_val = (
                    self._pose_opt_state if pose_tx is not None else self._zero_f32_scalar
                )
                if post_mode == "bilateral_grid" and self.bilateral_grid is not None:
                    post_params_val: Any = self.bilateral_grid.grids.get_value()
                elif post_mode == "ppisp" and self.ppisp is not None:
                    post_params_val = self.ppisp.param_dict()
                else:
                    post_params_val = self._zero_f32_scalar
                post_state_val = (
                    self._post_opt_state if post_tx is not None else self._zero_f32_scalar
                )
                aux_in = (
                    pose_embeds_val,
                    pose_state_val,
                    post_params_val,
                    post_state_val,
                    img_ids_arr,
                    cam_ids_arr,
                    jnp.asarray(radial_coeffs, dtype=jnp.float32)
                    if has_radial
                    else self._zero_f32_scalar,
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
                and type(self)._render_splats is Trainer._render_splats
                and "_render_splats" not in self.__dict__
                and not (has_aux and aux_config is not None and aux_config.get("use_pose_opt"))
                and len(opt_hparams_list) == 6
                and {name for name, _, _, _ in opt_hparams_list}
                == {"means", "scales", "quats", "opacities", "sh0", "shN"}
                and len({(b1, b2, eps) for _, b1, b2, eps in opt_hparams_list}) == 1
                and "sh0" in params_in
                and "shN" in params_in
                and params_in["means"].dtype == jnp.float32
                and params_in["sh0"].dtype == jnp.float32
                and params_in["shN"].dtype in (jnp.float32, jnp.bfloat16)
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
                    shn_mode: Literal["float32", "bfloat16", "bfloat16_row", "rmsprop_row"] = (
                        "rmsprop_row"
                    )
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
                if self._shn_v_thr < 0.0 or (
                    (step - int(self.cfg.shn_active_start_iter)) % upd_every == 0
                ):
                    q_val = 1.0 - float(self.cfg.shn_active_ratio)
                    self._shn_v_thr = float(jnp.quantile(v_in["shN"][:n].reshape(-1), q_val))
                    self._shn_v_thr_arr = jnp.asarray(self._shn_v_thr, dtype=jnp.float32)
            shn_param_bf16 = bool("shN" in params_in and params_in["shN"].dtype == jnp.bfloat16)
            need_shn_sr_seed = (shn_mode == "bfloat16") or shn_param_bf16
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
                shn_param_bf16=shn_param_bf16,
                bf16_aos=(self.cfg.raster_aos_dtype == "bfloat16"),
                shn_quant=self.cfg.shN_quant,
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
                extra_args.extend(
                    (
                        jnp.asarray(eff_normal_w, dtype=jnp.float32),
                        jnp.asarray(eff_dist_w, dtype=jnp.float32),
                    )
                )
            if can_dyn_sh:
                sh_arr = self._sh_deg_scalar_cache.get(sh_degree)
                if sh_arr is None:
                    sh_arr = jnp.asarray(sh_degree, dtype=jnp.int32)
                    self._sh_deg_scalar_cache[sh_degree] = sh_arr
                extra_args.append(sh_arr)
            if need_shn_sr_seed:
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
                tb_seed = (
                    int(step) ^ ((int(self.cfg.seed) * 0x85EBCA6B) & 0xFFFFFFFF)
                ) & 0xFFFFFFFF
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
            if should_check_pc:
                pc_val = self._note_isect_stat(isect_stat, max_isects_for_step, max_isects_bound)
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
                            and step % self.strategy.reset_every
                            >= self.strategy.pause_refine_after_reset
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
                    max_logit = jnp.asarray(
                        np.log(v_clamped / (1.0 - v_clamped)), dtype=jnp.float32
                    )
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
                        new_exp_avg_sqs["opacities"] = jnp.zeros(
                            v_shape, dtype=v_dtype, device=dev_op
                        )

                if should_refine_default:
                    # Device refine: for single-component scenes without signal arrays, keep
                    # counts, split noise, and component_index updates entirely on device (12B D2H).
                    radii_dummy: Array | None = None if need_radii_stat else new_radii_stat
                    trivial_scene = (
                        type(self.scene) is GaussianScene and self.scene._is_trivial_topology()
                    )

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
                        target_budget_val = round(
                            n0_b + (n_max_b - n0_b) * (1.0 - (1.0 - u_b) ** 2)
                        )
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
                        new_radii_stat
                        if (need_radii_stat and not should_post_prune_default)
                        else None,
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
                            self.scene.on_duplicate(
                                jnp.asarray(events["duplicate"], dtype=jnp.int32)
                            )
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
                                b_m[k_name] = _gpu_gather_bucket_moment(
                                    old_m, src_idx_dev, keep_mom_dev
                                )
                                del old_m
                                b_v[k_name] = _gpu_gather_bucket_moment(
                                    old_v, src_idx_dev, keep_mom_dev
                                )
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
                    trivial_scene = (
                        type(self.scene) is GaussianScene and self.scene._is_trivial_topology()
                    )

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
                                f"Step {step}: relocated {n_reloc}, added {n_add}. "
                                f"Now having {n_new} GSs.",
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
                                b_m[k_name] = _gpu_mcmc_inplace_moment(
                                    old_m, sampled_idx, add_dst_idx
                                )
                                del old_m
                                b_v[k_name] = _gpu_mcmc_inplace_moment(
                                    old_v, sampled_idx, add_dst_idx
                                )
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
                                b_m[k_name] = _gpu_gather_bucket_moment(
                                    old_m, src_idx_m_dev, keep_mom_dev
                                )
                                del old_m
                                b_v[k_name] = _gpu_gather_bucket_moment(
                                    old_v, src_idx_m_dev, keep_mom_dev
                                )
                                del old_v
                            del src_idx_m_dev, keep_mom_dev
                    else:
                        self._syncing_bucket = True
                        try:
                            if new_mcmc_rng is not None:
                                self.strategy_state["_rng_key"] = new_mcmc_rng
                            binoms_np = getattr(self, "_binoms_host_np", None)
                            if binoms_np is None:
                                binoms_np = np.asarray(
                                    self.strategy_state["binoms"], dtype=np.float32
                                )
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
                            self.scene.on_sample_add(
                                jnp.asarray(events["sample_add"], dtype=jnp.int32)
                            )

                        if self.strategy.verbose:
                            print(
                                f"Step {step}: relocated {n_reloc}, added {n_add}. "
                                f"Now having {n_new} GSs.",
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
                            b_m[k_name] = _gpu_gather_bucket_moment(
                                old_m, src_idx_m_dev, keep_mom_dev
                            )
                            del old_m
                            b_v[k_name] = _gpu_gather_bucket_moment(
                                old_v, src_idx_m_dev, keep_mom_dev
                            )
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
                            and step % self.strategy.reset_every
                            >= self.strategy.pause_refine_after_reset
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
                "loss": float(loss) if sync_loss else loss,
                "num_gaussians": n,
            }

        if self._bucket is not None:
            self._flush_and_drop_bucket()
            n = self._raw_num_gaussians()
        raw_params = {k: v.get_value() for k, v in self.scene.splats.items()}
        carrier = jnp.zeros((C, n, 2), dtype=jnp.float32) if self.cfg.mode != "2dgs" else None
        grad2d_carrier = (
            jnp.zeros((C, n, 2), dtype=jnp.float32) if self.cfg.mode == "2dgs" else None
        )
        use_pose_opt = self.pose_module is not None
        post_mode = self.cfg.post_processing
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
            else jnp.zeros((1, 9), dtype=jnp.float32)
        )
        if post_mode == "bilateral_grid" and self.bilateral_grid is not None:
            post_params_val = self.bilateral_grid.grids.get_value()
        elif post_mode == "ppisp" and self.ppisp is not None:
            post_params_val = self.ppisp.param_dict()
        else:
            post_params_val = jnp.zeros((1,), dtype=jnp.float32)

        depth_m = int(depth_points.shape[0]) if has_depth and depth_points is not None else 0
        dp_arr = (
            jnp.asarray(depth_points, dtype=jnp.float32)
            if has_depth and depth_points is not None
            else jnp.zeros((0, 2), dtype=jnp.float32)
        )
        dv_arr = (
            jnp.asarray(depth_values, dtype=jnp.float32)
            if has_depth and depth_values is not None
            else jnp.zeros((0,), dtype=jnp.float32)
        )
        rad_arr = (
            jnp.asarray(radial_coeffs, dtype=jnp.float32)
            if radial_coeffs is not None
            else jnp.zeros((1,), dtype=jnp.float32)
        )
        tan_arr = (
            jnp.asarray(tangential_coeffs, dtype=jnp.float32)
            if tangential_coeffs is not None
            else jnp.zeros((1,), dtype=jnp.float32)
        )

        isect_check: tuple[Array, int | None, int] | None = None
        packed_slots_arr = jnp.zeros((0,), dtype=jnp.int32)
        packed_cap: int | None = None
        has_non_pinhole = (
            camera_model != "pinhole" or radial_coeffs is not None or tangential_coeffs is not None
        )
        can_packed_jit = (
            self.cfg.use_jit
            and self.cfg.packed
            and (is_default or is_mcmc)
            and self.cfg.mode in ("3dgs", "2dgs")
            and not has_non_pinhole
            and n > 0
            and _use_pallas(raw_params["means"].dtype)
        )
        if can_packed_jit:
            count_fn = self._get_packed_count_fn(
                n=n,
                c=C,
                height=height,
                width=width,
                camera_model=camera_model,
                use_pose_opt=use_pose_opt,
            )
            packed_slots_arr = count_fn(
                raw_params["means"],
                raw_params["quats"],
                raw_params["scales"],
                raw_params["opacities"],
                pose_embeds_val,
                viewmats,
                Ks,
                img_ids_arr,
            )
            nnz_pk = int(packed_slots_arr[-1])
            if nnz_pk > 0:
                packed_cap = min(self._bucket_pair_cap(nnz_pk), n * C)

        if self.cfg.use_jit and (not self.cfg.packed or packed_cap is not None):
            arena_entries = packed_cap if packed_cap is not None else n * C
            max_isects_static, _ = self._pair_arena_bounds(arena_entries, width, height)
            _, max_isects_bound = self._pair_arena_bounds(n * C, width, height)
            max_isects_aux = self._with_isect_demand(None, max_isects_static, max_isects_bound)
            aux_fn = self._get_aux_jit_fn(
                n=n,
                c=C,
                height=height,
                width=width,
                sh_degree=sh_degree,
                camera_model=camera_model,
                has_radial=(radial_coeffs is not None),
                has_tangential=(tangential_coeffs is not None),
                use_pose_opt=use_pose_opt,
                post_mode=post_mode,
                depth_m=depth_m,
                max_isects=max_isects_aux,
                packed_cap=packed_cap,
            )
            (
                (loss, (radii_out, isect_stat, b_ids_out, c_ids_out, g_ids_out)),
                (param_grads, m2d_grad, g2d_grad, pose_grad, post_grad),
            ) = aux_fn(
                raw_params,
                carrier,
                grad2d_carrier,
                pose_embeds_val,
                post_params_val,
                viewmats,
                Ks,
                target_rgb,
                img_ids_arr,
                cam_ids_arr,
                rad_arr,
                tan_arr,
                dp_arr,
                dv_arr,
                packed_slots_arr,
            )
            if sync_loss or step < 20 or (step < 500 and step % 50 == 0) or step % 500 == 0:
                isect_check = (isect_stat, max_isects_aux, max_isects_bound)
            info: dict[str, Any] = {
                "radii": radii_out,
                "width": width,
                "height": height,
                "n_cameras": C,
                "n_batches": 1,
                "means2d": carrier,
                "gradient_2dgs": grad2d_carrier,
            }
            if packed_cap is not None:
                if b_ids_out is not None:
                    info["batch_ids"] = b_ids_out
                info["camera_ids"] = c_ids_out
                info["gaussian_ids"] = g_ids_out
        else:
            ppisp_cfg = self.ppisp.config if self.ppisp is not None else PPISPConfig()

            def _loss_fn(p_dict, c_m2d, c_g2d, pe, pp):
                vm_eff = (
                    apply_pose_deltas_to_viewmats(pe, viewmats, img_ids_arr)
                    if use_pose_opt
                    else viewmats
                )
                out = self._render_splats(
                    splats=p_dict,
                    viewmats=vm_eff,
                    Ks=Ks,
                    width=width,
                    height=height,
                    sh_degree=sh_degree,
                    means2d_grad_carrier=c_m2d,
                    gradient_2dgs_carrier=c_g2d,
                    render_mode_override="RGB+ED" if has_depth else None,
                    camera_model=camera_model,
                    radial_coeffs=radial_coeffs,
                    tangential_coeffs=tangential_coeffs,
                    _compute_cam_grad=use_pose_opt,
                )
                renders = out[0][..., :3]
                out_info = out[-1]
                if post_mode == "bilateral_grid":
                    renders = apply_bilateral_grid(pp, renders, img_ids_arr)
                elif post_mode == "ppisp":
                    renders = apply_ppisp(pp, renders, img_ids_arr, cam_ids_arr)
                loss_val = fused_l1_ssim_loss(renders, target_rgb, ssim_lambda=self.cfg.ssim_lambda)
                if self.cfg.mode == "2dgs":
                    if self.cfg.normal_loss_weight > 0.0 and out[3] is not None:
                        n_dot = jnp.sum(out[2] * jax.lax.stop_gradient(out[3]), axis=-1)
                        loss_val = loss_val + self.cfg.normal_loss_weight * jnp.mean(1.0 - n_dot)
                    if self.cfg.dist_loss_weight > 0.0 and out[4] is not None:
                        loss_val = loss_val + self.cfg.dist_loss_weight * jnp.mean(out[4])
                if has_depth:
                    pred_depth = out[0][0, ..., 3]
                    sampled = _sample_depth_at_points(pred_depth, dp_arr)
                    loss_val = loss_val + self.cfg.depth_lambda * depth_l1_loss(
                        sampled, dv_arr, scene_scale=self.scene_scale
                    )
                if post_mode == "bilateral_grid" and self.cfg.bilateral_grid_tv_weight > 0.0:
                    loss_val = loss_val + self.cfg.bilateral_grid_tv_weight * total_variation_loss(
                        pp
                    )
                elif post_mode == "ppisp" and self.cfg.ppisp_reg_weight > 0.0:
                    loss_val = loss_val + self.cfg.ppisp_reg_weight * ppisp_regularization_loss(
                        pp, ppisp_cfg
                    )
                if self.cfg.opacity_reg > 0.0:
                    loss_val = loss_val + self.cfg.opacity_reg * opacity_reg_loss(
                        p_dict["opacities"]
                    )
                if self.cfg.scale_reg > 0.0:
                    loss_val = loss_val + self.cfg.scale_reg * scale_reg_loss(p_dict["scales"])
                return loss_val, out_info

            (loss, info), (param_grads, m2d_grad, g2d_grad, pose_grad, post_grad) = (
                jax.value_and_grad(_loss_fn, argnums=(0, 1, 2, 3, 4), has_aux=True)(
                    raw_params, carrier, grad2d_carrier, pose_embeds_val, post_params_val
                )
            )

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
            if self.cfg.packed and info.get("gaussian_ids") is not None:
                valid_pk = jnp.all(radii > 0, axis=-1)
                vis = jnp.zeros((n,), dtype=jnp.bool_).at[info["gaussian_ids"]].max(valid_pk)
            else:
                vis = jnp.any(jnp.all(radii > 0, axis=-1), axis=0)
        else:
            vis = jnp.ones((n,), dtype=jnp.bool_)

        t_adam = max(int(step) + 1, 1)
        for name, opt in self.optimizers.items():
            if name in param_grads:
                vis_for_opt = (
                    None
                    if (
                        (name == "opacities" and self.cfg.opacity_reg > 0.0)
                        or (name == "scales" and self.cfg.scale_reg > 0.0)
                    )
                    else vis
                )
                group = opt.param_groups[0]
                orig_lr = float(group["lr"])
                if self.cfg.adam_bias_correction:
                    b1_f, b2_f = float(group["betas"][0]), float(group["betas"][1])
                    bc1_e = 1.0 if opt.drop_first_moment else (1.0 - (b1_f**t_adam))
                    group["lr"] = orig_lr * (math.sqrt(1.0 - (b2_f**t_adam)) / bc1_e)
                try:
                    opt.step(visibility=vis_for_opt, grads=param_grads[name])
                finally:
                    group["lr"] = orig_lr

        if use_pose_opt and self.pose_module is not None and self._pose_tx is not None:
            updates, self._pose_opt_state = self._pose_tx.update(
                pose_grad, self._pose_opt_state, pose_embeds_val
            )
            self.pose_module.embeds.set_value(optax.apply_updates(pose_embeds_val, updates))

        if (
            post_mode == "bilateral_grid"
            and self.bilateral_grid is not None
            and self._post_tx is not None
        ):
            updates, self._post_opt_state = self._post_tx.update(
                post_grad, self._post_opt_state, post_params_val
            )
            self.bilateral_grid.grids.set_value(optax.apply_updates(post_params_val, updates))
        elif post_mode == "ppisp" and self.ppisp is not None and self._post_tx is not None:
            updates, self._post_opt_state = self._post_tx.update(
                post_grad, self._post_opt_state, post_params_val
            )
            self.ppisp.set_param_dict(optax.apply_updates(post_params_val, updates))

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
        if isect_check is not None:
            # Read only now: reading right after the backward pass would keep the host from
            # queueing the parameter updates that follow while the device is still busy.
            self._note_isect_stat(*isect_check)

        return {
            "loss": float(loss) if sync_loss else loss,
            "num_gaussians": self.scene.num_gaussians(),
        }

    def evaluate(
        self,
        val_frames: Sequence[Frame],
        *,
        sh_degree: int | None = None,
        color_correct: bool | None = None,
        lpips_fn: LPIPS | None = None,
    ) -> dict[str, float]:
        """Evaluate rendered novel views on ``val_frames`` using PSNR, SSIM, and LPIPS."""
        if not val_frames:
            raise ValueError("val_frames must be non-empty")
        self._flush_bucket()
        deg = self.cfg.sh_degree if sh_degree is None else int(sh_degree)
        do_cc = self.cfg.eval_color_correct if color_correct is None else bool(color_correct)
        if lpips_fn is not None:
            lp = lpips_fn
        else:
            if self._lpips_fn is None:
                self._lpips_fn = LPIPS(net=self.cfg.lpips_net)
            lp = self._lpips_fn

        totals: dict[str, float] = {"psnr": 0.0, "ssim": 0.0, "lpips": 0.0}
        if do_cc:
            totals.update({"cc_psnr": 0.0, "cc_ssim": 0.0, "cc_lpips": 0.0})
        render_ms_total = 0.0
        use_jit_eval = (
            bool(self.cfg.use_jit)
            and (not self.cfg.packed)
            and type(self)._render_splats is Trainer._render_splats
            and "_render_splats" not in self.__dict__
        )
        splat_vals: dict[str, Array] | None = (
            {
                k: (v.get_value() if isinstance(v, nnx.Variable) else v)
                for k, v in self.scene.splats.items()
            }
            if use_jit_eval
            else None
        )
        if splat_vals is not None and self._shn_v_thr >= 0.0 and "shN" in self.optimizers:
            opt_s = self.optimizers["shN"]
            p_s = opt_s.param_groups[0]["params"][0]
            st_s = opt_s.state.get(opt_s._param_key(p_s))
            if st_s is not None and "exp_avg_sq" in st_s:
                splat_vals["shN"] = jnp.where(
                    st_s["exp_avg_sq"] > jnp.float32(self._shn_v_thr),
                    splat_vals["shN"],
                    jnp.float32(0.0),
                )
        splat_sig = (
            tuple((k, tuple(v.shape), v.dtype) for k, v in sorted(splat_vals.items()))
            if splat_vals is not None
            else ()
        )
        is_2dgs = self.cfg.mode == "2dgs"

        for frame in val_frames:
            cam = frame.camera
            vm = jnp.asarray(cam.viewmat[None], dtype=jnp.float32)
            K = jnp.asarray(cam.K[None], dtype=jnp.float32)
            rad = (
                jnp.asarray(cam.radial_coeffs[None], dtype=jnp.float32)
                if cam.radial_coeffs is not None
                else None
            )
            tan = (
                jnp.asarray(cam.tangential_coeffs[None], dtype=jnp.float32)
                if cam.tangential_coeffs is not None
                else None
            )
            t0 = time.perf_counter()
            if splat_vals is not None:
                ev_key = (
                    splat_sig,
                    int(cam.width),
                    int(cam.height),
                    deg,
                    str(cam.camera_model),
                    None if rad is None else (tuple(rad.shape), rad.dtype),
                    None if tan is None else (tuple(tan.shape), tan.dtype),
                    bool(jax.config.jax_enable_x64),
                )
                ev_fn = self._jit_eval_cache.get(ev_key)
                if ev_fn is None:
                    pure_render = _make_pure_render_splats_fn(
                        mode=self.cfg.mode,
                        packed=False,
                        absgrad=bool(self.cfg.absgrad),
                        tile_size=int(self.cfg.tile_size),
                        antialiased=bool(self.cfg.antialiased),
                        deterministic=bool(self.cfg.deterministic),
                        near_plane=self.cfg.near_plane,
                        far_plane=self.cfg.far_plane,
                    )
                    w_i, h_i, cm_s = int(cam.width), int(cam.height), str(cam.camera_model)

                    @jax.jit
                    def _ev_compiled(
                        sp: dict[str, Array],
                        vm_in: Array,
                        k_in: Array,
                        rad_in: Array | None,
                        tan_in: Array | None,
                        _pr: Any = pure_render,
                        _w: int = w_i,
                        _h: int = h_i,
                        _deg: int = deg,
                        _cm: str = cm_s,
                        _is_2d: bool = is_2dgs,
                    ) -> Array:
                        out_j = _pr(
                            splats=sp,
                            viewmats=vm_in,
                            Ks=k_in,
                            width=_w,
                            height=_h,
                            sh_degree=_deg,
                            camera_model=_cm,
                            radial_coeffs=rad_in,
                            tangential_coeffs=tan_in,
                            _compute_cam_grad=False,
                            _has_alpha_grad=False,
                            render_mode_override="RGB" if _is_2d else None,
                            distloss_override=False if _is_2d else None,
                            _skip_aux_outputs=_is_2d,
                        )
                        return jnp.clip(out_j[0][0, ..., :3], 0.0, 1.0)

                    ev_fn = _ev_compiled
                    self._jit_eval_cache[ev_key] = ev_fn
                    max_ev = max(int(self.cfg.jit_cache_maxsize), 1)
                    while len(self._jit_eval_cache) > max_ev:
                        _, evicted = self._jit_eval_cache.popitem(last=False)
                        if hasattr(evicted, "clear_cache"):
                            evicted.clear_cache()
                else:
                    self._jit_eval_cache.move_to_end(ev_key)
                pred = ev_fn(splat_vals, vm, K, rad, tan)
            else:
                out = self._render_splats(
                    splats=self.scene.splats,
                    viewmats=vm,
                    Ks=K,
                    width=cam.width,
                    height=cam.height,
                    sh_degree=deg,
                    camera_model=cam.camera_model,
                    radial_coeffs=rad,
                    tangential_coeffs=tan,
                    _compute_cam_grad=False,
                    _has_alpha_grad=False,
                    render_mode_override="RGB" if is_2dgs else None,
                    distloss_override=False if is_2dgs else None,
                    _skip_aux_outputs=is_2dgs,
                )
                pred = jnp.clip(out[0][0, ..., :3], 0.0, 1.0)
            jax.block_until_ready(pred)
            render_ms_total += (time.perf_counter() - t0) * 1000.0

            gt = frame.load_image()
            m = compute_image_metrics(pred, gt, color_correct=do_cc, lpips_fn=lp)
            for k in totals:
                totals[k] += m[k]

        n_val = float(len(val_frames))
        result = {k: v / n_val for k, v in totals.items()}
        result["render_time_ms"] = render_ms_total / n_val
        result["num_frames"] = n_val
        result["num_gaussians"] = float(self.scene.num_gaussians())
        self.last_eval_metrics = result
        return result

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step: int = 0,
        overwrite: bool = True,
    ) -> Path:
        """Persist full training state (splats, moments, strategy, aux modules) via Orbax."""
        self._flush_bucket()
        aux_state: dict[str, Any] = {}
        if self.pose_module is not None:
            aux_state["pose_opt"] = {
                "params": {"embeds": self.pose_module.embeds.get_value()},
                "opt_state": self._pose_opt_state,
            }
        if self.bilateral_grid is not None:
            aux_state["bilateral_grid"] = {
                "params": {"grids": self.bilateral_grid.grids.get_value()},
                "opt_state": self._post_opt_state,
            }
        if self.ppisp is not None:
            aux_state["ppisp"] = {
                "params": self.ppisp.param_dict(),
                "opt_state": self._post_opt_state,
            }
        return _save_orbax_checkpoint(
            path,
            splats=self.scene.splats,
            step=step,
            optimizers=self.optimizers,
            strategy_state=dict(self.strategy_state),
            aux_state=aux_state or None,
            metadata={
                "scene_scale": self.scene_scale,
                "num_views": self.num_views,
                "num_cameras": self.num_cameras,
                "config": self.cfg,
            },
            overwrite=overwrite,
        )

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore full training state from an Orbax checkpoint and return its saved ``step``."""
        self._invalidate_bucket()
        ckpt = _load_orbax_checkpoint(path)
        saved_splats: dict[str, Array] = ckpt["splats"]
        saved_m: dict[str, Array] = ckpt["opt_exp_avg"]
        saved_v: dict[str, Array] = ckpt["opt_exp_avg_sq"]
        saved_lrs: dict[str, float] = ckpt["opt_lrs"]

        self._syncing_bucket = True
        try:
            for name, arr in saved_splats.items():
                if name in self.scene.splats:
                    entry = self.scene.splats[name]
                    if isinstance(entry, nnx.Variable):
                        entry.set_value(arr)
                    else:
                        self.scene.splats[name] = arr
                if name in self.optimizers:
                    opt = self.optimizers[name]
                    group = opt.param_groups[0]
                    p = group["params"][0]
                    if name in saved_lrs:
                        group["lr"] = float(saved_lrs[name])
                    if not isinstance(p, nnx.Variable):
                        old_key = opt._param_key(p)
                        group["params"][0] = arr
                        st = opt.state.pop(old_key, None) or {}
                        opt.state[opt._param_key(arr)] = st
                        p = arr
                    st = opt._ensure_state(p, arr)
                    fallback_dtype = opt.moment_dtype if opt.moment_dtype is not None else arr.dtype
                    use_row_v = (
                        opt.row_second_moment and arr.ndim > 1 and math.prod(arr.shape[1:]) > 1
                    )
                    use_drop_m = use_row_v and opt.drop_first_moment
                    m_fallback_shape = (
                        (arr.shape[0], 0) + (1,) * (arr.ndim - 2) if use_drop_m else arr.shape
                    )
                    m_fallback_dtype = arr.dtype if use_drop_m else fallback_dtype
                    v_fallback_shape = (
                        (arr.shape[0],) + (1,) * (arr.ndim - 1) if use_row_v else arr.shape
                    )
                    v_fallback_dtype = jnp.float32 if use_row_v else fallback_dtype
                    st["exp_avg"] = (
                        saved_m[name]
                        if name in saved_m
                        else jnp.zeros(m_fallback_shape, dtype=m_fallback_dtype)
                    )
                    st["exp_avg_sq"] = (
                        saved_v[name]
                        if name in saved_v
                        else jnp.zeros(v_fallback_shape, dtype=v_fallback_dtype)
                    )

            self.strategy_state.clear()
            self.strategy_state.update(ckpt["strategy_state"])

            aux = ckpt.get("aux", {})
            if "pose_opt" in aux and self.pose_module is not None:
                self.pose_module.embeds.set_value(aux["pose_opt"]["params"]["embeds"])
                if "opt_leaves" in aux["pose_opt"] and self._pose_opt_state is not None:
                    self._pose_opt_state = _restore_optax_adam_state(
                        self._pose_opt_state, aux["pose_opt"]["opt_leaves"]
                    )
            if "bilateral_grid" in aux and self.bilateral_grid is not None:
                self.bilateral_grid.grids.set_value(aux["bilateral_grid"]["params"]["grids"])
                if "opt_leaves" in aux["bilateral_grid"] and self._post_opt_state is not None:
                    self._post_opt_state = _restore_optax_adam_state(
                        self._post_opt_state, aux["bilateral_grid"]["opt_leaves"]
                    )
            if "ppisp" in aux and self.ppisp is not None:
                self.ppisp.set_param_dict(aux["ppisp"]["params"])
                if "opt_leaves" in aux["ppisp"] and self._post_opt_state is not None:
                    self._post_opt_state = _restore_optax_adam_state(
                        self._post_opt_state, aux["ppisp"]["opt_leaves"]
                    )
        finally:
            self._syncing_bucket = False

        self._owned_param_ids = set()
        if self.cfg.use_bucketing:
            self._attach_bucket_hooks()
        return int(ckpt["step"])

    def export(
        self,
        path: str | Path,
        format: Literal["ply", "splat", "ply_compressed"] = "ply",
    ) -> bytes:
        """Write the current splats to ``path`` in ``format`` and return the encoded bytes.

        Buffered bucketed state is synchronized first, as in :meth:`sync_bucket`. The splats
        must include ``sh0`` and ``shN``. The encoding is done by
        :func:`~splatax.export_splats`, which omits Gaussians with non-finite values.
        """
        self._flush_bucket()
        s = self.scene.splats
        shn_exp = s["shN"].get_value()
        if self._shn_v_thr >= 0.0 and "shN" in self.optimizers:
            opt_s = self.optimizers["shN"]
            p_s = opt_s.param_groups[0]["params"][0]
            st_s = opt_s.state.get(opt_s._param_key(p_s))
            if st_s is not None and "exp_avg_sq" in st_s:
                shn_exp = jnp.where(
                    st_s["exp_avg_sq"] > jnp.float32(self._shn_v_thr), shn_exp, jnp.float32(0.0)
                )
        return export_splats(
            means=s["means"].get_value(),
            scales=s["scales"].get_value(),
            quats=s["quats"].get_value(),
            opacities=s["opacities"].get_value(),
            sh0=s["sh0"].get_value(),
            shN=shn_exp,
            format=format,
            save_to=str(path),
        )


def train(
    frames: list[Frame],
    points: Array,
    colors: Array,
    config: TrainConfig | None = None,
    *,
    val_frames: list[Frame] | None = None,
    output_ply: str | Path | None = None,
    checkpoint_dir: str | Path | None = None,
    resume_from: str | Path | None = None,
    save_steps: Sequence[int] = (),
    eval_steps: Sequence[int] = (),
    log_every: int = 500,
) -> Trainer:
    """Train a Gaussian splat scene from COLMAP frames and initial points."""
    cfg = config or TrainConfig()
    if not frames:
        raise ValueError("frames must be non-empty")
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
    num_cameras = max((int(f.camera_idx) for f in frames), default=0) + 1
    trainer = Trainer(
        scene,
        cfg,
        scene_scale=scene_scale,
        num_views=len(frames),
        num_cameras=num_cameras,
    )
    start_step = 0
    if resume_from is not None:
        start_step = trainer.load_checkpoint(resume_from) + 1

    save_set = {int(s) for s in save_steps}
    eval_set = {int(s) for s in eval_steps}

    if cfg.max_steps > start_step:
        viewmats_dev = [jnp.asarray(f.camera.viewmat[None], dtype=jnp.float32) for f in frames]
        Ks_dev = [jnp.asarray(f.camera.K[None], dtype=jnp.float32) for f in frames]
        rad_dev = [
            (
                jnp.asarray(f.camera.radial_coeffs[None], dtype=jnp.float32)
                if f.camera.radial_coeffs is not None
                else None
            )
            for f in frames
        ]
        tan_dev = [
            (
                jnp.asarray(f.camera.tangential_coeffs[None], dtype=jnp.float32)
                if f.camera.tangential_coeffs is not None
                else None
            )
            for f in frames
        ]
        img_ids_dev = [jnp.asarray([i], dtype=jnp.int32) for i in range(len(frames))]
        cam_ids_dev = [jnp.asarray([int(f.camera_idx)], dtype=jnp.int32) for f in frames]
        depth_pts_dev = [
            (jnp.asarray(f.depth_points, dtype=jnp.float32) if f.depth_points is not None else None)
            for f in frames
        ]
        depth_vals_dev = [
            (jnp.asarray(f.depth_values, dtype=jnp.float32) if f.depth_values is not None else None)
            for f in frames
        ]

        u8_to_f32 = make_u8_to_f32_transfer()
        loader = training_frame_dataloader(
            frames,
            steps=cfg.max_steps,
            seed=cfg.seed,
            start_step=start_step,
            shuffle=True,
            cache_images=cfg.cache_images,
            pin_memory=True,
            worker_count=cfg.num_workers,
        )
        data_iter = iter(loader)
        data_iter.start_prefetch()

        need_view_ids = cfg.pose_opt or cfg.post_processing != "none"
        completed = False
        try:
            for offset, (frame_idx, rgb_u8) in enumerate(prefetch_to_device(data_iter)):
                step = start_step + offset
                target = u8_to_f32(rgb_u8)
                f_i = int(frame_idx)
                frame_obj = frames[f_i]
                should_log = (log_every > 0 and step % log_every == 0) or step == cfg.max_steps - 1
                step_kwargs: dict[str, Any] = {}
                if need_view_ids:
                    step_kwargs["image_ids"] = img_ids_dev[f_i]
                    step_kwargs["camera_ids"] = cam_ids_dev[f_i]
                if cfg.depth_loss and depth_pts_dev[f_i] is not None:
                    step_kwargs["depth_points"] = depth_pts_dev[f_i]
                    step_kwargs["depth_values"] = depth_vals_dev[f_i]
                if frame_obj.camera.camera_model != "pinhole":
                    step_kwargs["camera_model"] = frame_obj.camera.camera_model
                if rad_dev[f_i] is not None:
                    step_kwargs["radial_coeffs"] = rad_dev[f_i]
                if tan_dev[f_i] is not None:
                    step_kwargs["tangential_coeffs"] = tan_dev[f_i]
                metrics = trainer.train_step(
                    step,
                    viewmats_dev[f_i],
                    Ks_dev[f_i],
                    target,
                    sync_loss=should_log,
                    **step_kwargs,
                )
                if should_log:
                    print(
                        f"step={step} loss={metrics['loss']:.4f} gaussians={metrics['num_gaussians']}",
                        flush=True,
                    )
                if checkpoint_dir is not None and (step + 1) in save_set:
                    trainer.save_checkpoint(
                        Path(checkpoint_dir) / f"step_{step + 1:06d}", step=step
                    )
                if val_frames and (step + 1) in eval_set:
                    ev = trainer.evaluate(val_frames)
                    print(
                        f"[eval step={step + 1}] PSNR={ev['psnr']:.2f} "
                        f"SSIM={ev['ssim']:.4f} LPIPS={ev['lpips']:.4f}",
                        flush=True,
                    )
            completed = True
        finally:
            if not completed:
                close_dataloader_iterator(data_iter)

    if output_ply is not None:
        trainer.export(output_ply)
    return trainer


def main(argv: list[str] | None = None) -> None:
    """Run the ``splatax-train`` command-line trainer.

    Parses ``argv`` (``sys.argv[1:]`` when ``None``), loads the COLMAP scene directory given as
    the positional argument, builds a :class:`~splatax.training.TrainConfig` from the options
    and calls :func:`~splatax.training.train`. The trained splats are written as PLY to
    ``--output`` (``splats.ply`` by default). With ``--checkpoint-dir``, a checkpoint is saved
    after the last step; with ``--test-every N``, every ``N``-th view is held out and evaluated
    after the last step. ``splatax-train --help`` lists all options.
    """
    parser = argparse.ArgumentParser(description="Train 3DGS/2DGS/3DGUT with splatax")
    parser.add_argument("scene", type=Path, help="COLMAP scene directory")
    parser.add_argument("--images", default="images")
    parser.add_argument("--resolution", type=int, default=-1)
    parser.add_argument(
        "--factor", type=int, default=None, help="COLMAP downscale factor (uses ColmapParser)"
    )
    parser.add_argument("--normalize", action="store_true", help="Normalize COLMAP world space")
    parser.add_argument(
        "--test-every", type=int, default=0, help="Hold out every N-th view for validation"
    )
    parser.add_argument(
        "--no-undistort", action="store_true", help="Keep native distortion for 3DGUT"
    )
    parser.add_argument("--steps", type=int, default=30_000)
    parser.add_argument("--mode", choices=("3dgs", "2dgs", "3dgut"), default="3dgs")
    parser.add_argument("--strategy", choices=("default", "mcmc"), default="default")
    parser.add_argument("--means-lr-final", type=float, default=None)
    parser.add_argument(
        "--shN-param-dtype",
        dest="shN_param_dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help=(
            "Parameter storage dtype for higher-order SH (shN): float32 (default) or "
            "bfloat16 (halves shN VRAM with unbiased stochastic rounding in SelectiveAdam)."
        ),
    )
    parser.add_argument(
        "--shN-moment-dtype",
        dest="shN_moment_dtype",
        choices=("float32", "bfloat16", "bfloat16_row", "rmsprop_row"),
        default="float32",
        help=(
            "SelectiveAdam moment storage for higher-order SH (shN): float32 (default), "
            "bfloat16 (BF16 m + stochastic-rounded BF16 v), bfloat16_row "
            "(BF16 m + per-Gaussian FP32 scalar v), or rmsprop_row "
            "(drop m, keep per-Gaussian FP32 scalar v and skip zero-grad shN updates)."
        ),
    )
    parser.add_argument(
        "--raster-aos-dtype",
        dest="raster_aos_dtype",
        choices=("float32", "bfloat16"),
        default="float32",
        help=(
            "Rasterizer tile-local AoS payload precision on Pallas 16x16 RGB: float32 (48 B/GS, "
            "default) or bfloat16 (32 B/GS with exact FP32 means2d and packed bf16x2 attributes)."
        ),
    )
    parser.add_argument(
        "--shN-quant",
        dest="shN_quant",
        choices=("none", "nvfp4"),
        default="none",
        help=(
            "In-training higher-order SH quantization: none (default) or nvfp4 "
            "(Blackwell hardware E2M1/E4M3 QAT with STE backward for 32 B/GS NVFP4 deployment)."
        ),
    )
    parser.add_argument(
        "--shn-active-ratio",
        type=float,
        default=1.0,
        help=(
            "Fraction of Gaussians keeping active higher-order SH via v_row Fisher gating "
            "in (0, 1]; requires bfloat16_row or rmsprop_row when < 1.0 (default: 1.0)."
        ),
    )
    parser.add_argument(
        "--shn-active-start-iter",
        type=int,
        default=15_000,
        help="Iteration to enable v_row Fisher SH gating (default: 15000).",
    )
    parser.add_argument(
        "--shn-active-update-every",
        type=int,
        default=500,
        help="Refresh interval in steps for the v_row Fisher quantile threshold (default: 500).",
    )
    parser.add_argument(
        "--tile-bwd-keep-ratio",
        type=float,
        default=1.0,
        help=(
            "Fraction of 16x16 tiles retained during rasterization backward via gradient-norm "
            "importance sampling in (0, 1] (default: 1.0)."
        ),
    )
    parser.add_argument(
        "--tile-bwd-start-iter",
        type=int,
        default=0,
        help="Iteration to start tile backward importance sampling (default: 0).",
    )
    parser.add_argument(
        "--tile-bwd-stop-iter",
        type=int,
        default=None,
        help="Exclusive iteration to stop tile backward sampling for full-image cooldown.",
    )
    parser.add_argument(
        "--resolution-schedule",
        type=str,
        default="",
        help=(
            "Comma-separated 'until_step:factor' box-downsampling schedule, e.g. "
            "'4000:4,10000:2' (default: disabled)."
        ),
    )
    parser.add_argument(
        "--use-bucketing",
        action="store_true",
        help="Pad per-Gaussian tensors to capacity buckets (required by grow-budget/post-prune).",
    )
    parser.add_argument(
        "--bucket-step",
        type=int,
        help="Enable fixed-size capacity buckets (e.g. 1048576 for large scenes). "
        "Larger steps reduce JIT recompilation at the cost of extra padding.",
    )
    parser.add_argument(
        "--grow-budget-max",
        type=int,
        default=None,
        help=(
            "Optional DefaultStrategy quadratic Gaussian budget ceiling via top-k grad2d "
            "(requires --strategy default and --use-bucketing)."
        ),
    )
    parser.add_argument(
        "--post-prune-every",
        type=int,
        default=0,
        help=(
            "Opacity pruning interval after refine_stop_iter for DefaultStrategy; "
            "0 disables (requires --use-bucketing and --post-prune-stop-iter)."
        ),
    )
    parser.add_argument(
        "--post-prune-stop-iter",
        type=int,
        default=0,
        help="Inclusive final iteration for post-densification opacity pruning (default: 0).",
    )
    parser.add_argument(
        "--post-prune-opa",
        type=float,
        default=0.015,
        help="Opacity threshold used during post-densification pruning (default: 0.015).",
    )
    parser.add_argument("--pose-opt", action="store_true")
    parser.add_argument("--depth-loss", action="store_true")
    parser.add_argument(
        "--post-processing",
        choices=("none", "bilateral_grid", "ppisp"),
        default="none",
    )
    parser.add_argument(
        "--deterministic",
        action="store_true",
        help="Bitwise-reproducible 3DGS gradients (see TrainConfig.deterministic)",
    )
    parser.add_argument(
        "--cache-images",
        nargs="?",
        const="true",
        default="false",
        help="Cache decoded uint8 training images in Host RAM / pinned_host (true/false/auto)",
    )
    parser.add_argument(
        "--num-workers",
        type=int,
        default=DEFAULT_NUM_WORKERS,
        help="Number of Grain DataLoader worker processes when streaming from disk (default: 4)",
    )
    parser.add_argument("--checkpoint-dir", type=Path, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=Path("splats.ply"))
    args = parser.parse_args(argv)
    if args.bucket_step is not None and args.bucket_step <= 0:
        parser.error("--bucket-step must be positive")
    try:
        resolution_schedule = parse_resolution_schedule_arg(args.resolution_schedule)
    except ValueError as exc:
        parser.error(str(exc))

    val_frames: list[Frame] | None = None
    if args.factor is not None or args.normalize or args.test_every > 0 or args.depth_loss:
        colmap_parser = ColmapParser(
            args.scene,
            factor=args.factor or 1,
            normalize=args.normalize,
            test_every=max(args.test_every, 1) if args.test_every > 0 else 8,
            undistort=not args.no_undistort,
            images_dir=args.images if args.images != "images" else None,
        )
        split_train: Literal["train", "all"] = "train" if args.test_every > 0 else "all"
        frames = ColmapDataset(
            colmap_parser, split=split_train, load_depths=args.depth_loss
        ).to_frames()
        if args.test_every > 0:
            val_frames = ColmapDataset(colmap_parser, split="val").to_frames()
        points = jnp.asarray(colmap_parser.points, dtype=jnp.float32)
        colors = jnp.asarray(colmap_parser.points_rgb, dtype=jnp.float32) / 255.0
    else:
        frames = load_colmap_images(
            args.scene, args.images, resolution=args.resolution, undistort=not args.no_undistort
        )
        points, colors = load_colmap_points(args.scene)

    cfg = TrainConfig(
        max_steps=args.steps,
        mode=args.mode,
        strategy=args.strategy,
        means_lr_final=args.means_lr_final,
        shN_param_dtype=args.shN_param_dtype,
        shN_moment_dtype=args.shN_moment_dtype,
        raster_aos_dtype=args.raster_aos_dtype,
        shN_quant=args.shN_quant,
        shn_active_ratio=args.shn_active_ratio,
        shn_active_start_iter=args.shn_active_start_iter,
        shn_active_update_every=args.shn_active_update_every,
        resolution_schedule=resolution_schedule,
        tile_bwd_keep_ratio=args.tile_bwd_keep_ratio,
        tile_bwd_start_iter=args.tile_bwd_start_iter,
        tile_bwd_stop_iter=args.tile_bwd_stop_iter,
        use_bucketing=args.use_bucketing or args.bucket_step is not None,
        bucket_step=args.bucket_step,
        grow_budget_max=args.grow_budget_max,
        post_prune_every=args.post_prune_every,
        post_prune_stop_iter=args.post_prune_stop_iter,
        post_prune_opa=args.post_prune_opa,
        pose_opt=args.pose_opt,
        depth_loss=args.depth_loss,
        post_processing=args.post_processing,
        deterministic=args.deterministic,
        cache_images=parse_cache_images_arg(args.cache_images),
        num_workers=args.num_workers,
    )
    save_steps = (args.steps,) if args.checkpoint_dir is not None else ()
    eval_steps = (args.steps,) if val_frames else ()
    train(
        frames,
        points,
        colors,
        cfg,
        val_frames=val_frames,
        output_ply=args.output,
        checkpoint_dir=args.checkpoint_dir,
        resume_from=args.resume_from,
        save_steps=save_steps,
        eval_steps=eval_steps,
    )


__all__ = ["TrainConfig", "Trainer", "create_splats_from_points", "main", "train"]
