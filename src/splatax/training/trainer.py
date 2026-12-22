# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Flax NNX + gsplat-API trainer for 3DGS, 2DGS, and 3DGUT."""

from __future__ import annotations

import math
import warnings
from collections import OrderedDict
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
import numpy as np
import optax
from flax import nnx
from jax import Array

from .._ops import _use_pallas
from ..data import Frame
from ..io_manager.colmap import (
    ColmapDataset as ColmapDataset,
    ColmapParser as ColmapParser,
    load_colmap_images as load_colmap_images,
    load_colmap_points as load_colmap_points,
)
from ..losses import (
    depth_l1_loss,
    fused_l1_ssim_loss,
    opacity_reg_loss,
    scale_reg_loss,
    total_variation_loss,
)
from ..metrics import LPIPS
from ..optimizers import SelectiveAdam
from ..scene import GaussianScene
from ..stage import Stage
from ..strategy import DefaultStrategy, MCMCStrategy
from ..strategy.ops import (
    _array_device,
    _gpu_morton_order_bucket,
    _gpu_permute_bucket_array,
    _put_on_device,
)
from ._bucket_sync import (
    _BucketSyncDict,
    _make_pure_render_splats_fn as _make_pure_render_splats_fn,
)
from ._cli import main as main, train as train
from ._config import (
    TrainConfig as TrainConfig,
    _downsample_view as _downsample_view,
    _sample_depth_at_points,
    _xla_deterministic_ops_enabled,
    create_splats_from_points as create_splats_from_points,
    parse_resolution_schedule_arg as parse_resolution_schedule_arg,
)
from ._eval import (
    evaluate_trainer,
    export_trainer,
    load_trainer_checkpoint,
    save_trainer_checkpoint,
)
from ._step_runner import run_compiled_train_step
from ._trainer_compiled import (
    get_trainer_aux_jit_fn,
    get_trainer_jit_step,
    get_trainer_packed_count_fn,
    render_trainer_splats,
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
        if self.cfg.shN_moment_dtype not in ("float32", "bfloat16", "bfloat16_row", "rmsprop_row"):
            raise ValueError(
                "shN_moment_dtype must be 'float32', 'bfloat16', 'bfloat16_row', or 'rmsprop_row', "
                f"got {self.cfg.shN_moment_dtype!r}"
            )
        shn_m_dtype = (
            jnp.bfloat16 if self.cfg.shN_moment_dtype in ("bfloat16", "bfloat16_row") else None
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
        self._reg_w_scalar_cache: dict[float, Array] = {}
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

    def _note_isect_stat(
        self, isect_stat: Array | np.ndarray, max_isects: int | None, bound: int
    ) -> int:
        """Record a pair-arena overflow reported by a jitted step; returns the pairs required."""
        arr = np.asarray(isect_stat)
        required, overflowed = int(arr[0]), int(arr[1])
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
        enable_tile_bwd_sampling: bool = False,
        enable_shn_v_gate: bool = False,
    ):
        return get_trainer_jit_step(
            self,
            trainer_cls=Trainer,
            shared_cache=_SHARED_JIT_STEP_CACHE,
            shared_maxsize=_SHARED_JIT_STEP_CACHE_MAXSIZE,
            cap=cap,
            c=c,
            height=height,
            width=width,
            sh_degree=sh_degree,
            update_default_stats=update_default_stats,
            need_radii_stat=need_radii_stat,
            use_g2d_grad=use_g2d_grad,
            is_bucketed=is_bucketed,
            opt_hparams=opt_hparams,
            normal_loss_weight=normal_loss_weight,
            dist_loss_weight=dist_loss_weight,
            max_isects=max_isects,
            enable_mcmc_noise=enable_mcmc_noise,
            mcmc_noise_t=mcmc_noise_t,
            mcmc_noise_k=mcmc_noise_k,
            aux_key=aux_key,
            aux_config=aux_config,
            dynamic_sh_degree=dynamic_sh_degree,
            shn_moment_mode=shn_moment_mode,
            enable_tile_bwd_sampling=enable_tile_bwd_sampling,
            enable_shn_v_gate=enable_shn_v_gate,
        )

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
        _camera_space_normals: bool = False,
        _skip_depth_normal: bool = False,
    ):
        return render_trainer_splats(
            self,
            splats=splats,
            viewmats=viewmats,
            Ks=Ks,
            width=width,
            height=height,
            sh_degree=sh_degree,
            means2d_grad_carrier=means2d_grad_carrier,
            gradient_2dgs_carrier=gradient_2dgs_carrier,
            scales_activated=scales_activated,
            opacities_activated=opacities_activated,
            render_mode_override=render_mode_override,
            distloss_override=distloss_override,
            max_isects=max_isects,
            camera_model=camera_model,
            radial_coeffs=radial_coeffs,
            tangential_coeffs=tangential_coeffs,
            _skip_shN_grad=_skip_shN_grad,
            _compute_cam_grad=_compute_cam_grad,
            _has_alpha_grad=_has_alpha_grad,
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
        return get_trainer_packed_count_fn(
            self,
            n=n,
            c=c,
            height=height,
            width=width,
            camera_model=camera_model,
            use_pose_opt=use_pose_opt,
        )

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
        geometry_weights: tuple[float, float],
        max_isects: int | None = None,
        packed_cap: int | None = None,
    ):
        return get_trainer_aux_jit_fn(
            self,
            n=n,
            c=c,
            height=height,
            width=width,
            sh_degree=sh_degree,
            camera_model=camera_model,
            has_radial=has_radial,
            has_tangential=has_tangential,
            use_pose_opt=use_pose_opt,
            post_mode=post_mode,
            depth_m=depth_m,
            geometry_weights=geometry_weights,
            max_isects=max_isects,
            packed_cap=packed_cap,
        )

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
            return run_compiled_train_step(
                self,
                Trainer,
                step,
                viewmats,
                Ks,
                target_rgb,
                height=height,
                width=width,
                sh_degree=sh_degree,
                n=n,
                C=C,
                is_default=is_default,
                is_mcmc=is_mcmc,
                has_depth=has_depth,
                has_aux=has_aux,
                sync_loss=sync_loss,
                image_ids=image_ids,
                camera_ids=camera_ids,
                depth_points=depth_points,
                depth_values=depth_values,
                camera_model=camera_model,
                radial_coeffs=radial_coeffs,
                tangential_coeffs=tangential_coeffs,
            )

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

        normal_w, dist_w = self.cfg._geometry_weights(step)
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
                geometry_weights=(normal_w, dist_w),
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
                    render_mode_override="RGB+ED" if has_depth or normal_w or dist_w else "RGB",
                    distloss_override=dist_w > 0,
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
                    if normal_w > 0.0 and out[3] is not None:
                        n_dot = jnp.sum(out[2] * jax.lax.stop_gradient(out[3] * out[1]), axis=-1)
                        loss_val = loss_val + normal_w * jnp.mean(1.0 - n_dot)
                    if dist_w > 0.0 and out[4] is not None:
                        loss_val = loss_val + dist_w * jnp.mean(out[4])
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
        return evaluate_trainer(
            self,
            Trainer,
            val_frames,
            sh_degree=sh_degree,
            color_correct=color_correct,
            lpips_fn=lpips_fn,
        )

    def save_checkpoint(
        self,
        path: str | Path,
        *,
        step: int = 0,
        overwrite: bool = True,
    ) -> Path:
        """Persist full training state (splats, moments, strategy, aux modules) via Orbax."""
        return save_trainer_checkpoint(self, path, step=step, overwrite=overwrite)

    def load_checkpoint(self, path: str | Path) -> int:
        """Restore full training state from an Orbax checkpoint and return its saved ``step``."""
        return load_trainer_checkpoint(self, path)

    def export(
        self,
        path: str | Path,
        format: Literal["ply", "splat", "ply_compressed"] = "ply",
    ) -> bytes:
        """Write the current splats to ``path`` in ``format`` and return the encoded bytes."""
        return export_trainer(self, path, format=format)
