# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Flax NNX + gsplat-API trainer for 3DGS, 2DGS, and 3DGUT."""

from __future__ import annotations

import math
import warnings
import weakref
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

from .._backend_utils import _check_isects
from .._constants import MAX_ISECTS
from .._ops import _use_pallas
from ..data import Frame
from ..io_manager.colmap import (
    ColmapDataset as ColmapDataset,
    ColmapParser as ColmapParser,
    load_colmap_images as load_colmap_images,
    load_colmap_points as load_colmap_points,
)
from ..metrics import LPIPS
from ..optimizers import SelectiveAdam
from ..scene import GaussianScene
from ..scene.components.gaussian_scene import _is_trainable
from ..stage import Stage
from ..strategy import DefaultStrategy, MCMCStrategy
from ..strategy.ops import (
    _array_device,
    _gpu_morton_order_bucket,
    _gpu_permute_bucket_array,
    _put_on_device,
)
from ._bucket_sync import _BucketSyncDict
from ._cli import main as main, train as train
from ._config import (
    TrainConfig as TrainConfig,
    _downsample_mask,
    _downsample_view as _downsample_view,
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
from ._render import (
    _make_pure_render_splats_fn as _make_pure_render_splats_fn,
    make_trainer_render,
)
from ._step_runner import run_compiled_train_step
from ._step_types import AuxState, LossInputs, StepSpec, TrainBatch
from ._trainer_compiled import (
    get_trainer_jit_step,
    get_trainer_loss_and_grad,
    get_trainer_packed_count_fn,
)
from .modules import (
    PPISP,
    BilateralGrid,
    CameraOptModule,
    PPISPConfig,
    exponential_lr_decay,
)

_SHARED_JIT_STEP_CACHE_MAXSIZE = 32
_SHARED_JIT_STEP_CACHE: OrderedDict[Any, Callable[..., Any]] = OrderedDict()


class Trainer:
    """End-to-end Flax NNX Gaussian Splatting trainer using ``Stage`` & ``Strategy``.

    The trainer keeps a copy of ``config`` as ``cfg``, whose fields cannot be changed.
    """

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
        self.cfg = (config or TrainConfig())._fixed_copy()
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
        if self.cfg.antialiased and self.cfg.mode != "3dgs":
            raise ValueError(f"antialiased=True requires mode='3dgs', got {self.cfg.mode!r}")
        self._set_scene_scale(scene_scale)
        self.num_views = max(int(num_views), 1)
        self.num_cameras = max(int(num_cameras), 1)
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
        if float(self.cfg.shn_active_ratio) < 1.0 and not _use_pallas(jnp.float32):
            warnings.warn(
                "TrainConfig.shn_active_ratio has no effect: only the Pallas backend can drop "
                "higher-order SH coefficients during training.",
                UserWarning,
                stacklevel=2,
            )
        if not (0.0 < float(self.cfg.tile_bwd_keep_ratio) <= 1.0):
            raise ValueError(
                f"tile_bwd_keep_ratio must be in (0, 1], got {self.cfg.tile_bwd_keep_ratio!r}"
            )
        if self.cfg.normal_loss_depth not in ("expected", "accumulated"):
            raise ValueError(
                "normal_loss_depth must be 'expected' or 'accumulated', "
                f"got {self.cfg.normal_loss_depth!r}"
            )
        if self.cfg.normal_loss_depth == "accumulated" and self.cfg.depth_loss:
            raise ValueError("depth_loss=True requires normal_loss_depth='expected'")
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
            if _is_trainable(param)
        }
        self._frozen_splats = tuple(k for k in self.scene.splats if k not in self.optimizers)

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
                grow_grad2d=float(self.cfg.grow_grad2d),
                prune_opa=float(self.cfg.prune_opa),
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
        # The default seed (42) keeps the key that strategies start from without one, key(0).
        self.strategy_state["_rng_key"] = jax.random.key(int(self.cfg.seed) ^ 42)

        self.stage = Stage()
        self.stage.add_scene(self.scene, self._render_splats)
        self._jit_step_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._jit_eval_cache: OrderedDict[tuple[Any, ...], Any] = OrderedDict()
        self._lr_cache: tuple[tuple[float, ...], Array] | None = None
        self._mcmc_scale_cache: tuple[float, Array] | None = None
        self._zero_f32_scalar: Array = jnp.asarray(0.0, dtype=jnp.float32)
        self._set_shn_threshold(-1.0)
        self._n_scalar_cache: tuple[int, Array] | None = None
        self._sh_deg_scalar_cache: dict[int, Array] = {}
        self._reg_w_scalar_cache: dict[float, Array] = {}
        # The parameters that the last step returned: the next one may donate them.
        self._owned_params: dict[str, weakref.ref[Array]] = {}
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
        self._pending_isects: Array | None = None
        self._empty_isects: tuple[Any, Array] | None = None
        if self.cfg.use_bucketing:
            self._attach_bucket_hooks()

    def _set_scene_scale(self, scene_scale: float) -> None:
        self.scene_scale = float(scene_scale)
        self._base_means_lr = float(self.cfg.means_lr) * self.scene_scale
        self._final_means_lr = (
            float(self.cfg.means_lr_final) * self.scene_scale
            if self.cfg.means_lr_final is not None
            else None
        )

    def _set_shn_threshold(self, value: float) -> None:
        """Set the second moment up to which rows of ``shN`` are dropped (negative: keep all)."""
        self._shn_v_thr = value
        self._shn_v_thr_arr = jnp.asarray(value, dtype=jnp.float32)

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
            for name in self._frozen_splats:
                self.scene.splats[name].set_value(
                    _put_on_device(np.asarray(new_params[name])[:n], dev)
                )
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
        and Adam moment on the device. The placeholders are deleted arrays, so that a read without
        the hooks (``nnx.state``, ``jax.tree``) raises instead of returning an empty model.
        """

        def placeholder(x: Array) -> Array:
            # Not x.delete(): the caller may still hold x.
            empty = x[:0]
            empty.delete()
            return empty

        self._syncing_bucket = True
        try:
            for name, opt in self.optimizers.items():
                p = opt.param_groups[0]["params"][0]
                if name not in self.scene.splats or id(p) not in self._hooked_param_ids:
                    continue
                st = opt.state[opt._param_key(p)]
                st["exp_avg"] = placeholder(st["exp_avg"])
                st["exp_avg_sq"] = placeholder(st["exp_avg_sq"])
                p.set_raw_value(placeholder(p.get_raw_value()))
            for name in self._frozen_splats:
                p = self.scene.splats[name]
                p.set_raw_value(placeholder(p.get_raw_value()))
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
        """Synchronize any buffered bucketed state back into ``scene``, ``optimizers``, and ``strategy_state``.

        ``get_value()`` of a parameter, :meth:`evaluate`, :meth:`export` and :meth:`save_checkpoint`
        do this themselves. Call it before reading the model with functions that bypass
        ``get_value()``, such as ``nnx.state``, ``nnx.split`` and ``jax.tree.leaves``. Otherwise
        they return deleted arrays.
        """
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
        for p in self.scene.splats.values():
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
        return min(half if n <= half else bit, MAX_ISECTS)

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
        self._pending_isects = None
        required, overflowed = _check_isects(int(arr[0])), int(arr[1])
        if overflowed:
            self._max_isects_demand = max(
                self._max_isects_demand,
                min(self._bucket_pair_cap(required * 2), max(bound, required)),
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

    @staticmethod
    def _step_device(*step_inputs: Array) -> jax.Device | None:
        """Return the device to which a step on ``step_inputs`` commits its outputs, if any.

        JAX compiles a step again when an input changes from uncommitted to committed. The arrays
        that a step takes from the last one are therefore committed for the first step too.
        """
        return next((_array_device(x) for x in step_inputs if getattr(x, "committed", False)), None)

    def _isect_record(self, *step_inputs: Array) -> Array:
        """Return the record of the last unchecked step, or an empty one after a check."""
        if self._pending_isects is not None:
            return self._pending_isects
        dev = self._step_device(*step_inputs)
        if self._empty_isects is None or self._empty_isects[0] != dev:
            self._empty_isects = (dev, _put_on_device(np.zeros((3,), dtype=np.int32), dev))
        return self._empty_isects[1]

    def _get_jit_step(self, spec: StepSpec, aux_key: tuple[Any, ...] | None):
        return get_trainer_jit_step(
            self,
            trainer_cls=Trainer,
            shared_cache=_SHARED_JIT_STEP_CACHE,
            shared_maxsize=_SHARED_JIT_STEP_CACHE_MAXSIZE,
            spec=spec,
            aux_key=aux_key,
        )

    def _render_splats(
        self,
        *,
        splats: dict[str, Any],
        render_mode_override: str | None = None,
        distloss_override: bool | None = None,
        **kwargs: Any,
    ):
        """Unwrap NNX parameters for the stage and for non-shared training calls."""
        if splats is self.scene.splats:
            self._flush_bucket()
        if self.cfg.mode == "2dgs":
            if render_mode_override is None:
                need_depth = self.cfg.normal_loss_weight > 0 or self.cfg.dist_loss_weight > 0
                render_mode_override = "RGB+ED" if need_depth else "RGB"
            if distloss_override is None:
                distloss_override = self.cfg.dist_loss_weight > 0
        return make_trainer_render(self.cfg)(
            splats={
                k: v.get_value() if isinstance(v, nnx.Variable) else v for k, v in splats.items()
            },
            render_mode_override=render_mode_override,
            distloss_override=distloss_override,
            **kwargs,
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

    def _read_aux_state(self) -> AuxState:
        if self.bilateral_grid is not None:
            post = self.bilateral_grid.grids.get_value()
        elif self.ppisp is not None:
            post = self.ppisp.param_dict()
        else:
            post = None
        return AuxState(
            pose_embeds=self.pose_module.embeds.get_value()
            if self.pose_module is not None
            else None,
            pose_opt_state=self._pose_opt_state,
            post_params=post,
            post_opt_state=self._post_opt_state,
        )

    def _write_aux_state(self, aux: AuxState) -> None:
        if self.pose_module is not None:
            self.pose_module.embeds.set_value(aux.pose_embeds)
            self._pose_opt_state = aux.pose_opt_state
        if self.bilateral_grid is not None:
            self.bilateral_grid.grids.set_value(aux.post_params)
            self._post_opt_state = aux.post_opt_state
        elif self.ppisp is not None:
            self.ppisp.set_param_dict(aux.post_params)
            self._post_opt_state = aux.post_opt_state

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
        mask: Array | None = None,
        camera_model: str = "pinhole",
        radial_coeffs: Array | None = None,
        tangential_coeffs: Array | None = None,
    ) -> dict[str, Any]:
        """Run one forward + backward + optimizer + densification step.

        The image loss leaves out the pixels where ``mask``, ``[C, H, W]``, is false: they are black
        in both images.

        With ``TrainConfig.depth_loss``, ``depth_points`` holds the pixel coordinates ``(u, v)`` of
        the depth samples of every camera, ``[C, M, 2]``, and ``depth_values`` their depths
        ``[C, M]``. For a single camera, the first axis can be left out. The loss ignores samples
        whose depth is not positive. Each ``M`` compiles its own step, so pad views with fewer
        samples with the depth 0.
        """
        if mask is not None:
            mask = jnp.asarray(mask, dtype=jnp.bool_)
            if mask.shape != target_rgb.shape[:-1]:
                raise ValueError(
                    f"mask {mask.shape} must have the shape {target_rgb.shape[:-1]} of target_rgb"
                )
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
                    if mask is not None:
                        mask = _downsample_mask(mask, ds_factor)
                    if depth_points is not None:
                        depth_points = depth_points.at[..., :2].divide(jnp.float32(ds_factor))
        sh_degree = min(step // max(self.cfg.sh_degree_interval, 1), self.cfg.sh_degree)
        n = self._raw_num_gaussians()
        if n == 0:
            raise ValueError(
                "Cannot train an empty Gaussian scene. Check initialization or pruning."
            )
        C = int(viewmats.shape[0])

        if self._final_means_lr is not None and "means" in self.optimizers:
            self.optimizers["means"].param_groups[0]["lr"] = self.current_means_lr(step)

        is_default = type(self.strategy) is DefaultStrategy
        is_mcmc = type(self.strategy) is MCMCStrategy
        has_depth = (
            self.cfg.depth_loss
            and depth_points is not None
            and depth_values is not None
            and depth_points.size > 0
        )
        if has_depth:
            assert depth_points is not None and depth_values is not None
            shape = depth_values.shape
            if C > 1 or len(shape) > 1:
                shape = (C, shape[-1])
            if depth_values.shape != shape or depth_points.shape != (*shape, 2):
                raise ValueError(
                    f"depth_points {depth_points.shape} and depth_values {depth_values.shape} "
                    f"must have the shapes [C, M, 2] and [C, M] for the C={C} cameras"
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

        img_ids_arr = cam_ids_arr = None
        if has_aux:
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
        batch = TrainBatch(
            viewmats=viewmats,
            Ks=Ks,
            target_rgb=target_rgb,
            image_ids=img_ids_arr,
            camera_ids=cam_ids_arr,
            radial_coeffs=jnp.asarray(radial_coeffs, dtype=jnp.float32)
            if radial_coeffs is not None
            else None,
            tangential_coeffs=jnp.asarray(tangential_coeffs, dtype=jnp.float32)
            if tangential_coeffs is not None
            else None,
            depth_points=jnp.asarray(depth_points, dtype=jnp.float32) if has_depth else None,
            depth_values=jnp.asarray(depth_values, dtype=jnp.float32) if has_depth else None,
            mask=mask,
        )

        if self.cfg.use_jit and not self.cfg.packed and (is_default or is_mcmc):
            return run_compiled_train_step(
                self,
                Trainer,
                step,
                batch,
                sh_degree=sh_degree,
                n=n,
                has_aux=has_aux,
                sync_loss=sync_loss,
                camera_model=camera_model,
            )

        if self._bucket is not None:
            self._flush_and_drop_bucket()
            n = self._raw_num_gaussians()
        aux = self._read_aux_state()
        loss, info, gradients, isect_check = self._fallback_gradients(
            step,
            batch,
            aux,
            n=n,
            sh_degree=sh_degree,
            camera_model=camera_model,
            sync_loss=sync_loss,
        )

        self.strategy.step_pre_backward(
            self.scene.splats, self.optimizers, self.strategy_state, step, info
        )

        self._apply_splat_gradients(step, n, info, gradients.params)
        if self._pose_tx is not None or self._post_tx is not None:
            self._write_aux_state(
                aux.apply_gradients(
                    gradients.pose_embeds,
                    gradients.post_params,
                    pose_tx=self._pose_tx,
                    post_tx=self._post_tx,
                )
            )

        if isinstance(self.strategy, MCMCStrategy):
            lr_means = (
                self.optimizers["means"].param_groups[0]["lr"]
                if "means" in self.optimizers
                else 0.0
            )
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

    def _fallback_gradients(
        self,
        step: int,
        batch: TrainBatch,
        aux: AuxState,
        *,
        n: int,
        sh_degree: int,
        camera_model: str,
        sync_loss: bool,
    ):
        """Render and differentiate packed, eager or custom-strategy training steps."""
        height, width = int(batch.target_rgb.shape[-3]), int(batch.target_rgb.shape[-2])
        C = int(batch.viewmats.shape[0])
        raw_params = {k: v.get_value() for k, v in self.scene.splats.items()}
        carrier = jnp.zeros((C, n, 2), dtype=jnp.float32) if self.cfg.mode != "2dgs" else None
        grad2d_carrier = (
            jnp.zeros((C, n, 2), dtype=jnp.float32) if self.cfg.mode == "2dgs" else None
        )
        use_pose_opt = self.pose_module is not None
        isect_check: tuple[Array, int | None, int] | None = None
        packed_slots_arr = jnp.zeros((0,), dtype=jnp.int32)
        packed_cap: int | None = None
        has_non_pinhole = (
            camera_model != "pinhole"
            or batch.radial_coeffs is not None
            or batch.tangential_coeffs is not None
        )
        can_packed_jit = (
            self.cfg.use_jit
            and self.cfg.packed
            and type(self.strategy) in (DefaultStrategy, MCMCStrategy)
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
                aux.pose_embeds,
                batch.viewmats,
                batch.Ks,
                batch.image_ids,
            )
            nnz_pk = int(packed_slots_arr[-1])
            if nnz_pk > 0:
                packed_cap = min(self._bucket_pair_cap(nnz_pk), n * C)
        elif self.cfg.use_jit and self.cfg.packed:
            warnings.warn(
                "TrainConfig(packed=True) runs this training step without compilation, which is "
                "much slower: only the Pallas backend compiles packed steps, for 3DGS and 2DGS "
                "with pinhole cameras. Use packed=False.",
                UserWarning,
                stacklevel=3,
            )

        compiled = self.cfg.use_jit and (not self.cfg.packed or packed_cap is not None)
        max_isects_aux = None
        if compiled:
            arena_entries = packed_cap if packed_cap is not None else n * C
            max_isects_static, _ = self._pair_arena_bounds(arena_entries, width, height)
            _, max_isects_bound = self._pair_arena_bounds(n * C, width, height)
            max_isects_aux = self._with_isect_demand(None, max_isects_static, max_isects_bound)
        loss_and_grad = get_trainer_loss_and_grad(
            self,
            n=n,
            batch=batch,
            sh_degree=sh_degree,
            camera_model=camera_model,
            geometry_weights=self.cfg._geometry_weights(step),
            max_isects=max_isects_aux,
            packed_cap=packed_cap,
            compiled=compiled,
        )
        values = LossInputs(
            params=raw_params,
            means2d=carrier,
            gradient_2dgs=grad2d_carrier,
            pose_embeds=aux.pose_embeds,
            post_params=aux.post_params,
        )
        (loss, (info, isect_stat)), gradients = loss_and_grad(
            values,
            batch,
            packed_slots_arr,
            self._isect_record(raw_params["means"], batch.target_rgb),
        )
        if compiled:
            if sync_loss or step < 20 or (step < 500 and step % 50 == 0) or step % 500 == 0:
                isect_check = (isect_stat, max_isects_aux, max_isects_bound)
            else:
                self._pending_isects = isect_stat
            info.update(
                width=width,
                height=height,
                n_cameras=C,
                n_batches=1,
                means2d=carrier,
                gradient_2dgs=grad2d_carrier,
            )
        if gradients.means2d is not None:
            info["means2d_absgrad" if self.cfg.absgrad else "means2d_grad"] = gradients.means2d
        if gradients.gradient_2dgs is not None:
            info["gradient_2dgs_grad"] = gradients.gradient_2dgs
        return loss, info, gradients, isect_check

    def _apply_splat_gradients(
        self, step: int, n: int, info: dict[str, Any], param_grads: dict[str, Array]
    ) -> None:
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

    def evaluate(
        self,
        val_frames: Sequence[Frame],
        *,
        sh_degree: int | None = None,
        color_correct: bool | None = None,
        lpips_fn: LPIPS | None = None,
    ) -> dict[str, float]:
        """Evaluate rendered novel views on ``val_frames`` using PSNR, SSIM, and LPIPS.

        Pixels where ``Frame.mask`` is false are black in both images.

        With ``post_processing="ppisp"``, the renders get the learned vignetting and response curve
        of the camera ``Frame.camera_idx``. Corrections of single training images (the exposure and
        colors of the PPISP, the bilateral grid and the camera poses) are not applied, because
        held-out views have none.
        """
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
        """Restore full training state from an Orbax checkpoint and return its saved ``step``.

        This includes the scene scale, which replaces that of the constructor.
        """
        return load_trainer_checkpoint(self, path)

    def export(
        self,
        path: str | Path,
        format: Literal["ply", "splat", "ply_compressed"] = "ply",
    ) -> bytes:
        """Write the current splats to ``path`` in ``format`` and return the encoded bytes."""
        return export_trainer(self, path, format=format)
