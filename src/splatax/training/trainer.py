# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Flax NNX + gsplat-API trainer for 3DGS, 2DGS, and 3DGUT."""

from __future__ import annotations

import argparse
import math
import warnings
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Optional

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from .._ops import _use_cute, _use_pallas
from ..data import Frame, image_dataset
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
from ._step import build_compiled_train_step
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
    normal_loss_weight: float = 0.0
    dist_loss_weight: float = 0.0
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
    jit_cache_maxsize: int = 32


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
            if self.cfg.mode == "3dgut":
                warnings.warn(
                    "TrainConfig(mode='3dgut', strategy='default'): 3DGUT (with_eval3d=True) "
                    "does not backpropagate through means2d, so DefaultStrategy will not densify. "
                    "Use strategy='mcmc' for 3DGUT training.",
                    UserWarning,
                    stacklevel=2,
                )
            key_for_grad = "gradient_2dgs" if self.cfg.mode == "2dgs" else "means2d"
            self.strategy = DefaultStrategy(
                absgrad=self.cfg.absgrad,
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
        self._lr_cache: dict[str, tuple[float, Array]] = {}
        self._mcmc_scale_cache: tuple[float, Array] | None = None
        self._zero_f32_scalar: Array = jnp.asarray(0.0, dtype=jnp.float32)
        self._n_scalar_cache: tuple[int, Array] | None = None
        self._owned_param_ids: set[int] = set()
        self._dummy_grad2d_1: Array | None = jnp.zeros((1,), dtype=jnp.float32)
        self._dummy_count_1: Array | None = jnp.zeros((1,), dtype=jnp.float32)
        self._dummy_radii_1: Array | None = jnp.zeros((1,), dtype=jnp.float32)
        self._bucket: dict[str, Any] | None = None
        self._bucket_dirty: bool = False
        self._syncing_bucket: bool = False
        self._hooked_param_ids: set[int] = set()
        if self.cfg.use_bucketing:
            self._attach_bucket_hooks()

    def _raw_num_gaussians(self) -> int:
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
            for name, opt in self.optimizers.items():
                if name not in new_params:
                    continue
                p = opt.param_groups[0]["params"][0]
                st = opt.state[opt._param_key(p)]
                st["exp_avg"] = new_m[name][:n]
                st["exp_avg_sq"] = new_v[name][:n]
                new_p = opt._set_value(p, new_params[name][:n])
                if new_p is not p:
                    old_key = opt._param_key(p)
                    opt.param_groups[0]["params"][0] = new_p
                    opt.state[opt._param_key(new_p)] = opt.state.pop(old_key)
                    if name in self.scene.splats:
                        self.scene.splats[name] = new_p
            if b["update_default_stats"]:
                self.strategy_state["grad2d"] = b["grad2d"][:n]
                self.strategy_state["count"] = b["count"][:n]
                if b["need_radii_stat"]:
                    self.strategy_state["radii"] = b["radii"][:n]
            if b.get("has_mcmc_rng"):
                self.strategy_state["_rng_key"] = b["mcmc_rng_key"]
            self._bucket_dirty = False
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
        enable_mcmc_noise: bool = False,
        mcmc_noise_t: float = 0.005,
        mcmc_noise_k: float = 100.0,
    ):
        use_cute_f32 = _use_cute(jnp.float32)
        use_pallas_f32 = _use_pallas(jnp.float32)
        can_fuse6 = (
            len(opt_hparams) == 6 and len({(b1, b2, eps) for _, b1, b2, eps in opt_hparams}) == 1
        )
        fused6_backend: Literal["none", "cute", "pallas"] = (
            "cute"
            if (can_fuse6 and use_cute_f32)
            else ("pallas" if (can_fuse6 and use_pallas_f32) else "none")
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
            float(self.cfg.normal_loss_weight),
            float(self.cfg.dist_loss_weight),
            bool(enable_mcmc_noise),
            float(mcmc_noise_t) if enable_mcmc_noise else 0.0,
            float(mcmc_noise_k) if enable_mcmc_noise else 0.0,
        )
        fn = self._jit_step_cache.get(key)
        if fn is not None:
            self._jit_step_cache.move_to_end(key)
            return fn
        fn = build_compiled_train_step(
            render_splats_fn=self._render_splats,
            is_2dgs=(self.cfg.mode == "2dgs"),
            cap=cap,
            c=c,
            height=height,
            width=width,
            sh_degree=sh_degree,
            ssim_lambda=float(self.cfg.ssim_lambda),
            opacity_reg=float(self.cfg.opacity_reg),
            scale_reg=float(self.cfg.scale_reg),
            normal_loss_weight=float(self.cfg.normal_loss_weight),
            dist_loss_weight=float(self.cfg.dist_loss_weight),
            update_default_stats=update_default_stats,
            need_radii_stat=need_radii_stat,
            use_g2d_grad=use_g2d_grad,
            is_bucketed=is_bucketed,
            fused6_backend=fused6_backend,
            opt_hparams=opt_hparams,
            enable_mcmc_noise=enable_mcmc_noise,
            mcmc_noise_t=mcmc_noise_t,
            mcmc_noise_k=mcmc_noise_k,
        )
        self._jit_step_cache[key] = fn
        max_sz = int(self.cfg.jit_cache_maxsize)
        if max_sz > 0:
            while len(self._jit_step_cache) > max_sz:
                _, evicted = self._jit_step_cache.popitem(last=False)
                if hasattr(evicted, "clear_cache"):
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
        means2d_grad_carrier: Optional[Array] = None,
        gradient_2dgs_carrier: Optional[Array] = None,
        scales_activated: Optional[Array] = None,
        opacities_activated: Optional[Array] = None,
        _skip_shN_grad: bool = False,
        _compute_cam_grad: bool = True,
        _has_alpha_grad: bool = True,
        _means_sh: Optional[Array] = None,
        _skip_isect_tail: bool = False,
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
                render_mode="RGB+ED" if need_2dgs_geom else "RGB",
                packed=self.cfg.packed,
                absgrad=self.cfg.absgrad,
                distloss=(self.cfg.dist_loss_weight > 0.0),
                tile_size=self.cfg.tile_size,
                gradient_2dgs_carrier=gradient_2dgs_carrier,
                _skip_shN_grad=_skip_shN_grad,
                _compute_cam_grad=_compute_cam_grad,
                _means_sh=_means_sh,
                _skip_isect_tail=_skip_isect_tail,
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
            _skip_shN_grad=_skip_shN_grad,
            _compute_cam_grad=_compute_cam_grad,
            _has_alpha_grad=_has_alpha_grad,
            _means_sh=_means_sh,
            _skip_isect_tail=_skip_isect_tail,
        )

    def _take_dummy_stat(self, attr: str) -> Array:
        buf = getattr(self, attr)
        if buf is None:
            return jnp.zeros((1,), dtype=jnp.float32)
        setattr(self, attr, None)
        return buf

    @staticmethod
    def _pad_splats_and_moments(
        raw_params: dict[str, Array],
        exp_avgs: dict[str, Array],
        exp_avg_sqs: dict[str, Array],
        pad: int,
    ) -> tuple[dict[str, Array], dict[str, Array], dict[str, Array]]:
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
        return padded_params, padded_m, padded_v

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
        n = self._raw_num_gaussians()
        C = int(viewmats.shape[0])

        is_default = type(self.strategy) is DefaultStrategy
        is_mcmc = type(self.strategy) is MCMCStrategy

        if self.cfg.use_jit and not self.cfg.packed and (is_default or is_mcmc):
            lrs: dict[str, Array] = {}
            opt_hparams_list: list[tuple[str, float, float, float]] = []
            for name, opt in self.optimizers.items():
                if name not in self.scene.splats:
                    continue
                group = opt.param_groups[0]
                lr_val = float(group["lr"])
                cached_lr = self._lr_cache.get(name)
                if cached_lr is None or cached_lr[0] != lr_val:
                    lr_arr = jnp.asarray(lr_val, dtype=jnp.float32)
                    self._lr_cache[name] = (lr_val, lr_arr)
                else:
                    lr_arr = cached_lr[1]
                lrs[name] = lr_arr
                b1, b2 = group["betas"]
                opt_hparams_list.append((name, float(b1), float(b2), float(group["eps"])))

            update_default_stats = is_default and step < self.strategy.refine_stop_iter
            need_radii_stat = update_default_stats and self.strategy.refine_scale2d_stop_iter > 0
            use_g2d_grad = is_default and self.cfg.mode == "2dgs"

            cap = (
                bucket_capacity(n, min_bucket=self.cfg.bucket_min_size, step=self.cfg.bucket_step)
                if self.cfg.use_bucketing
                else n
            )
            pad = cap - n
            is_bucketed = self.cfg.use_bucketing
            cur_param_ids = {k: id(v) for k, v in self.scene.splats.items()} if pad > 0 else {}

            b = self._bucket
            bucket_hit = (
                pad > 0
                and b is not None
                and b["n"] == n
                and b["cap"] == cap
                and b["update_default_stats"] == update_default_stats
                and b["need_radii_stat"] == need_radii_stat
                and b.get("has_mcmc_rng", False) == is_mcmc
                and b["param_ids"] == cur_param_ids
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

                if pad > 0:
                    params_in, m_in, v_in = self._pad_splats_and_moments(
                        raw_params, exp_avgs, exp_avg_sqs, pad
                    )
                    if update_default_stats:
                        grad2d_in = jnp.pad(grad2d_in, ((0, pad),), constant_values=0.0)
                        count_in = jnp.pad(count_in, ((0, pad),), constant_values=0.0)
                        if need_radii_stat:
                            radii_in = jnp.pad(radii_in, ((0, pad),), constant_values=0.0)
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
            if is_mcmc:
                assert isinstance(self.strategy, MCMCStrategy)
                should_refine_mcmc = (
                    step < self.strategy.refine_stop_iter
                    and step > self.strategy.refine_start_iter
                    and step % self.strategy.refine_every == 0
                )
                noise_stop = (
                    float(self.strategy.noise_injection_stop_iter)
                    if self.strategy.noise_injection_stop_iter >= 0
                    else float("inf")
                )
                if step < noise_stop and not should_refine_mcmc:
                    lr_means_val = float(self.optimizers["means"].param_groups[0]["lr"])
                    ns_val = lr_means_val * float(self.strategy.noise_lr)
                    if self._mcmc_scale_cache is None or self._mcmc_scale_cache[0] != ns_val:
                        self._mcmc_scale_cache = (ns_val, jnp.asarray(ns_val, dtype=jnp.float32))
                    mcmc_noise_scale_arr = self._mcmc_scale_cache[1]
                else:
                    mcmc_noise_scale_arr = self._zero_f32_scalar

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
                enable_mcmc_noise=is_mcmc,
                mcmc_noise_t=float(self.strategy.noise_opacity_t) if is_mcmc else 0.005,
                mcmc_noise_k=float(self.strategy.noise_opacity_k) if is_mcmc else 100.0,
            )
            if self._n_scalar_cache is None or self._n_scalar_cache[0] != n:
                self._n_scalar_cache = (n, jnp.asarray(n, dtype=jnp.int32))
            n_arr = self._n_scalar_cache[1]

            new_mcmc_rng: Array | None = None
            if is_mcmc:
                assert mcmc_noise_scale_arr is not None and mcmc_rng_in is not None
                (
                    loss,
                    new_params,
                    new_exp_avgs,
                    new_exp_avg_sqs,
                    new_grad2d,
                    new_count,
                    new_radii_stat,
                    new_mcmc_rng,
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
                    n_arr,
                    mcmc_noise_scale_arr,
                    mcmc_rng_in,
                )
            else:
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
                    n_arr,
                )

            if pad > 0:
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

                if is_default:
                    if update_default_stats:
                        should_refine = (
                            step > self.strategy.refine_start_iter
                            and step % self.strategy.refine_every == 0
                            and step % self.strategy.reset_every
                            >= self.strategy.pause_refine_after_reset
                        )
                        should_reset = step % self.strategy.reset_every == 0 and step > 0
                        if should_refine or should_reset:
                            self._flush_and_drop_bucket()
                            if should_refine:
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
                                self.strategy_state["count"] = jnp.zeros_like(
                                    self.strategy_state["count"]
                                )
                                if self.strategy.refine_scale2d_stop_iter > 0:
                                    self.strategy_state["radii"] = jnp.zeros_like(
                                        self.strategy_state["radii"]
                                    )
                            if should_reset:
                                reset_opa(
                                    self.scene.splats,
                                    self.optimizers,
                                    self.strategy_state,
                                    value=self.strategy.prune_opa * 2.0,
                                )
                            self._attach_bucket_hooks()
                            n = self._raw_num_gaussians()
                elif should_refine_mcmc:
                    # Only flush & drop bucket on periodic MCMC relocation/add steps;
                    # non-refine steps already fused position noise injection inside JIT!
                    self._flush_and_drop_bucket()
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
                    self._attach_bucket_hooks()
                    n = self._raw_num_gaussians()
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
                            self.strategy_state["count"] = jnp.zeros_like(
                                self.strategy_state["count"]
                            )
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
                        n = self._raw_num_gaussians()
                    else:
                        self._dummy_grad2d_1 = new_grad2d
                        self._dummy_count_1 = new_count
                        self._dummy_radii_1 = new_radii_stat
                else:
                    self._dummy_grad2d_1 = new_grad2d
                    self._dummy_count_1 = new_count
                    self._dummy_radii_1 = new_radii_stat
                    if should_refine_mcmc:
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
            renders = out[0][..., :3]
            info = out[-1]
            loss = fused_l1_ssim_loss(renders, target_rgb, ssim_lambda=self.cfg.ssim_lambda)
            if self.cfg.mode == "2dgs":
                if self.cfg.normal_loss_weight > 0.0 and out[3] is not None:
                    n_dot = jnp.sum(out[2] * jax.lax.stop_gradient(out[3]), axis=-1)
                    loss = loss + self.cfg.normal_loss_weight * jnp.mean(1.0 - n_dot)
                if self.cfg.dist_loss_weight > 0.0 and out[4] is not None:
                    loss = loss + self.cfg.dist_loss_weight * jnp.mean(out[4])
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
            if self.cfg.packed and info.get("gaussian_ids") is not None:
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
            "loss": float(loss) if sync_loss else loss,
            "num_gaussians": self.scene.num_gaussians(),
        }

    def export(
        self,
        path: str | Path,
        format: Literal["ply", "splat", "ply_compressed"] = "ply",
    ) -> bytes:
        self._flush_bucket()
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
    trainer = Trainer(scene, cfg, scene_scale=scene_scale)
    if cfg.max_steps > 0:
        rng = np.random.default_rng(cfg.seed)
        schedule = rng.integers(0, len(frames), size=cfg.max_steps)
        viewmats_dev = [jnp.asarray(f.camera.viewmat[None], dtype=jnp.float32) for f in frames]
        Ks_dev = [jnp.asarray(f.camera.K[None], dtype=jnp.float32) for f in frames]
        scheduled_frames = [frames[int(i)] for i in schedule]
        rgb_iter = iter(image_dataset(scheduled_frames))
        inv_255 = np.float32(1.0 / 255.0)

        for step, frame_idx in enumerate(schedule):
            rgb_u8 = next(rgb_iter)
            target = jnp.asarray(rgb_u8, dtype=jnp.float32)[None] * inv_255
            f_i = int(frame_idx)
            should_log = (log_every > 0 and step % log_every == 0) or step == cfg.max_steps - 1
            metrics = trainer.train_step(
                step,
                viewmats_dev[f_i],
                Ks_dev[f_i],
                target,
                sync_loss=should_log,
            )
            if should_log:
                print(
                    f"step={step} loss={metrics['loss']:.4f} gaussians={metrics['num_gaussians']}",
                    flush=True,
                )

    if output_ply is not None:
        trainer.export(output_ply)
    return trainer


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Train 3DGS/2DGS/3DGUT with splatax")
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
