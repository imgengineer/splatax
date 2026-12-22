# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Evaluation, Orbax checkpoint save/load, and splat export helpers for Trainer."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from functools import partial
from pathlib import Path
from typing import Any, Literal

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

from ..data import Frame
from ..exporter import export_splats
from ..metrics import LPIPS, compute_image_metrics
from ..scene import GaussianScene
from ._bucket_sync import _make_pure_render_splats_fn
from .checkpoint import (
    _restore_optax_adam_state,
    load_checkpoint as _load_orbax_checkpoint,
    save_checkpoint as _save_orbax_checkpoint,
)


def _render_eval_frame(
    render: Callable[..., tuple[Array, Array, Array]], *args: Any, max_isects: int | None
) -> tuple[Array, int | None]:
    """Retry a truncated frame before scoring it, retaining the larger capacity for later views."""
    image, required, overflow = render(*args, max_isects=max_isects)
    if bool(overflow):
        max_isects = 1 << (int(required) - 1).bit_length()
        image, required, overflow = render(*args, max_isects=max_isects)
        if bool(overflow):
            raise RuntimeError(
                f"Evaluation still overflowed {max_isects=} ({int(required)} required)"
            )
    return image, max_isects


def evaluate_trainer(
    self: Any,
    trainer_cls: type[Any],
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
        and type(self)._render_splats is trainer_cls._render_splats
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
            cached = self._jit_eval_cache.get(ev_key)
            if cached is None:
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

                @partial(jax.jit, static_argnames=("max_isects",))
                def _ev_compiled(
                    sp: dict[str, Array],
                    vm_in: Array,
                    k_in: Array,
                    rad_in: Array | None,
                    tan_in: Array | None,
                    *,
                    max_isects: int | None,
                    _pr: Any = pure_render,
                    _w: int = w_i,
                    _h: int = h_i,
                    _deg: int = deg,
                    _cm: str = cm_s,
                    _is_2d: bool = is_2dgs,
                ) -> tuple[Array, Array, Array]:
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
                        max_isects=max_isects,
                        _compute_cam_grad=False,
                        _has_alpha_grad=False,
                        render_mode_override="RGB" if _is_2d else None,
                        distloss_override=False if _is_2d else None,
                        _skip_aux_outputs=_is_2d,
                    )
                    meta = out_j[-1]
                    image = jnp.clip(out_j[0][0, ..., :3], 0.0, 1.0)
                    return image, meta["max_isects_required"], meta["isect_overflow"]

                ev_fn = _ev_compiled
                capacity = None
                max_ev = max(int(self.cfg.jit_cache_maxsize), 1)
                while len(self._jit_eval_cache) >= max_ev:
                    _, (evicted, _) = self._jit_eval_cache.popitem(last=False)
                    if hasattr(evicted, "clear_cache"):
                        evicted.clear_cache()
            else:
                ev_fn, capacity = cached
                self._jit_eval_cache.move_to_end(ev_key)
            pred, capacity = _render_eval_frame(
                ev_fn, splat_vals, vm, K, rad, tan, max_isects=capacity
            )
            self._jit_eval_cache[ev_key] = (ev_fn, capacity)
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


def save_trainer_checkpoint(
    self: Any,
    path: str | Path,
    *,
    step: int = 0,
    overwrite: bool = True,
) -> Path:
    """Persist full training state (splats, moments, strategy, aux modules) via Orbax."""
    self._flush_bucket()
    aux_state: dict[str, Any] = {}
    if not self.scene._is_trivial_topology():
        aux_state["scene"] = {"params": {"component_index": self.scene.component_index}}
        if self.scene.signal:
            aux_state["signal"] = {"params": self.scene.signal}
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
            "component_names": list(self.scene.component_names),
            "scene_scale": self.scene_scale,
            "num_views": self.num_views,
            "num_cameras": self.num_cameras,
            "config": self.cfg,
        },
        overwrite=overwrite,
    )


def load_trainer_checkpoint(self: Any, path: str | Path) -> int:
    """Restore full training state from an Orbax checkpoint and return its saved ``step``."""
    ckpt = _load_orbax_checkpoint(path)
    saved_splats: dict[str, Array] = ckpt["splats"]
    saved_m: dict[str, Array] = ckpt["opt_exp_avg"]
    saved_v: dict[str, Array] = ckpt["opt_exp_avg_sq"]
    saved_lrs: dict[str, float] = ckpt["opt_lrs"]

    # The bucket may hold the only copy of the current model. Validate the incoming
    # arrays and decode auxiliary states before discarding it or changing any parameters.
    if set(saved_splats) != set(self.scene.splats):
        raise ValueError("Checkpoint splat names do not match the trainer's scene")
    aux = ckpt["aux"]
    restored = GaussianScene(self.scene.id)
    restored.splats = nnx.Dict({k: nnx.Param(v) for k, v in saved_splats.items()})
    restored.component_names = ckpt["metadata"].get("component_names", self.scene.component_names)
    if "scene" in aux:
        restored.component_index = aux["scene"]["params"]["component_index"]
        restored.signal = aux.get("signal", {}).get("params", {})
    elif "component_names" not in ckpt["metadata"] and not self.scene._is_trivial_topology():
        # Legacy checkpoints have no topology. Only reuse a compatible existing layout.
        restored.component_index = self.scene.component_index
        restored.signal = self.scene.signal
    else:
        restored.resize_trivial_topology(ckpt["num_gaussians"])
    restored.validate()

    for key, module, state in (
        ("pose_opt", self.pose_module, self._pose_opt_state),
        ("bilateral_grid", self.bilateral_grid, self._post_opt_state),
        ("ppisp", self.ppisp, self._post_opt_state),
    ):
        if module is None or key not in aux:
            continue
        entry_aux = aux[key]
        expected = {"pose_opt": {"embeds"}, "bilateral_grid": {"grids"}}
        keys = set(module.param_dict()) if key == "ppisp" else expected[key]
        if set(entry_aux["params"]) != keys:
            raise ValueError(f"Invalid checkpoint parameters for {key}")
        if "opt_leaves" in entry_aux and state is not None:
            entry_aux["opt_state"] = _restore_optax_adam_state(state, entry_aux["opt_leaves"])

    self._invalidate_bucket()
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
                # Older checkpoints only stored the zero-based training step.
                st["step"] = jnp.float32(ckpt["opt_steps"].get(name, ckpt["step"] + 1))
                fallback_dtype = opt.moment_dtype if opt.moment_dtype is not None else arr.dtype
                use_row_v = opt.row_second_moment and arr.ndim > 1 and math.prod(arr.shape[1:]) > 1
                use_drop_m = use_row_v and opt.drop_first_moment
                m_fallback_shape = (
                    (arr.shape[0], 0) + (1,) * (arr.ndim - 2) if use_drop_m else arr.shape
                )
                m_fallback_dtype = arr.dtype if use_drop_m else fallback_dtype
                v_fallback_shape = (
                    (arr.shape[0],) + (1,) * (arr.ndim - 1) if use_row_v else arr.shape
                )
                v_fallback_dtype = arr.dtype if use_row_v else fallback_dtype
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

        self.scene.component_names = restored.component_names
        self.scene.component_index = restored.component_index
        self.scene.signal = restored.signal
        self.strategy_state.clear()
        self.strategy_state.update(ckpt["strategy_state"])

        if "pose_opt" in aux and self.pose_module is not None:
            self.pose_module.embeds.set_value(aux["pose_opt"]["params"]["embeds"])
            self._pose_opt_state = aux["pose_opt"].get("opt_state", self._pose_opt_state)
        if "bilateral_grid" in aux and self.bilateral_grid is not None:
            self.bilateral_grid.grids.set_value(aux["bilateral_grid"]["params"]["grids"])
            self._post_opt_state = aux["bilateral_grid"].get("opt_state", self._post_opt_state)
        if "ppisp" in aux and self.ppisp is not None:
            self.ppisp.set_param_dict(aux["ppisp"]["params"])
            self._post_opt_state = aux["ppisp"].get("opt_state", self._post_opt_state)
    finally:
        self._syncing_bucket = False

    self._owned_param_ids = set()
    if self.cfg.use_bucketing:
        self._attach_bucket_hooks()
    return int(ckpt["step"])


def export_trainer(
    self: Any,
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
