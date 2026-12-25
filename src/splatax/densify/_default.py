# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Default 3DGS/2DGS densification & pruning strategy matching gsplat.strategy.default."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any, Literal

import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from .._src.params import _unwrap_array as _unwrap
from ._base import Strategy
from ._ops_common import (
    _array_device,
    _is_per_gaussian_state_tensor,
    _next_rng_key,
    _np_max_scale,
    _np_sigmoid,
    _put_on_device,
    remove,
    reset_opa,
)
from ._ops_default import duplicate, refine_default_host_arrays, split


@dataclass
class DefaultStrategy(Strategy):
    """Original 3DGS / AbsGS / 2DGS densification and pruning strategy."""

    prune_opa: float = 0.005
    grow_grad2d: float = 0.0002
    grow_scale3d: float = 0.01
    grow_scale2d: float = 0.05
    prune_scale3d: float = 0.1
    prune_scale2d: float = 0.15
    refine_scale2d_stop_iter: int = 0
    refine_start_iter: int = 500
    refine_stop_iter: int = 15_000
    reset_every: int = 3000
    refine_every: int = 100
    pause_refine_after_reset: int = 0
    absgrad: bool = False
    revised_opacity: bool = False
    grow_budget_max: int | None = None
    post_prune_every: int = 0
    post_prune_stop_iter: int = 0
    post_prune_opa: float = 0.015
    verbose: bool = False
    key_for_gradient: Literal["means2d", "gradient_2dgs"] = "means2d"

    def initialize_state(self, scene_scale: float = 1.0) -> dict[str, Any]:
        """Return the initial strategy state; call once before the training loop.

        The state holds ``scene_scale``, which multiplies ``grow_scale3d`` and
        ``prune_scale3d``, and the per-Gaussian statistics that :meth:`step_post_backward`
        allocates on its first call and then accumulates: the screen-space gradient norms
        ``"grad2d"``, the visibility counts ``"count"`` and, when
        ``refine_scale2d_stop_iter > 0``, the largest 2D radii ``"radii"``, normalized by
        ``max(width, height)``.
        """
        state: dict[str, Any] = {
            "grad2d": None,
            "count": None,
            "scene_scale": float(scene_scale),
        }
        if self.refine_scale2d_stop_iter > 0:
            state["radii"] = None
        return state

    def check_sanity(
        self,
        params: Mapping[str, Any],
        optimizers: Mapping[str, Any],
    ) -> None:
        """Check ``params`` and ``optimizers``; call once before the training loop.

        In addition to the checks of the base class :class:`~splatax.Strategy`, ``params``
        must contain ``means``, ``scales``, ``quats`` and ``opacities``. A failed check raises
        ``ValueError``.
        """
        super().check_sanity(params, optimizers)
        for key in ("means", "scales", "quats", "opacities"):
            if key not in params:
                raise ValueError(f"DefaultStrategy requires {key!r} in params")

    def step_pre_backward(
        self,
        params: MutableMapping[str, Any],
        optimizers: MutableMapping[str, Any],
        state: dict[str, Any],
        step: int,
        info: dict[str, Any],
    ) -> None:
        """Check that ``info`` contains the ``key_for_gradient`` entry.

        The training loop calls this hook once per step, after the gradients have been
        computed and before the optimizer step. A missing entry raises ``KeyError``. If the
        entry has a ``retain_grad`` method, the method is called; JAX arrays have none.
        """
        del params, optimizers, state, step
        if self.key_for_gradient not in info:
            raise KeyError(f"Expected {self.key_for_gradient!r} in info")
        # JAX arrays are functional; if a PyTorch-like shim with retain_grad exists, call it.
        target = info[self.key_for_gradient]
        if hasattr(target, "retain_grad"):
            target.retain_grad()

    def _extract_grads(self, info: dict[str, Any]) -> Array:
        """Read 2D screen-space gradient from info dict (supports both JAX explicit keys & .grad)."""
        if self.absgrad:
            for k in (f"{self.key_for_gradient}_absgrad", "means2d_absgrad", "absgrad"):
                if k in info and info[k] is not None:
                    return jnp.asarray(info[k], dtype=jnp.float32)
            obj = info.get(self.key_for_gradient)
            if obj is not None and getattr(obj, "absgrad", None) is not None:
                return jnp.asarray(obj.absgrad, dtype=jnp.float32)
        for k in (f"{self.key_for_gradient}_grad", "means2d_grad", "gradient_2dgs_grad"):
            if k in info and info[k] is not None:
                return jnp.asarray(info[k], dtype=jnp.float32)
        obj = info.get(self.key_for_gradient)
        if obj is not None and getattr(obj, "grad", None) is not None:
            return jnp.asarray(obj.grad, dtype=jnp.float32)
        raise KeyError(
            f"Missing 2D gradient in info for key {self.key_for_gradient!r}. "
            f"Pass '{self.key_for_gradient}_grad' (or '{self.key_for_gradient}_absgrad' when absgrad=True) in info."
        )

    def _update_state(
        self,
        params: MutableMapping[str, Any],
        state: dict[str, Any],
        info: dict[str, Any],
        packed: bool = False,
    ) -> None:
        required = ("width", "height", "n_cameras", "radii") + (("gaussian_ids",) if packed else ())
        for req in required:
            if req not in info:
                raise KeyError(f"Missing required key {req!r} in info")

        grads = self._extract_grads(info)
        width = float(info["width"])
        height = float(info["height"])
        n_cameras = float(info["n_cameras"])
        scale_xy = jnp.array([width / 2.0 * n_cameras, height / 2.0 * n_cameras], dtype=jnp.float32)
        grads = grads * scale_xy

        n_gaussian = int(_unwrap(params["means"]).shape[0])
        if state["grad2d"] is None:
            state["grad2d"] = jnp.zeros((n_gaussian,), dtype=jnp.float32)
        if state["count"] is None:
            state["count"] = jnp.zeros((n_gaussian,), dtype=jnp.float32)
        if self.refine_scale2d_stop_iter > 0 and state.get("radii") is None:
            state["radii"] = jnp.zeros((n_gaussian,), dtype=jnp.float32)

        radii_all = jnp.asarray(info["radii"], dtype=jnp.float32)
        if packed:
            gs_ids = jnp.asarray(info["gaussian_ids"], dtype=jnp.int32)
            # If caller passed full [C, N, 2] carrier grads even when packed=True, gather packed entries
            if grads.ndim >= 3 and info.get("camera_ids") is not None:
                c_ids = jnp.asarray(info["camera_ids"], dtype=jnp.int32)
                b_ids = info.get("batch_ids")
                if b_ids is not None and grads.ndim == 4:
                    grads_sel = grads[jnp.asarray(b_ids, jnp.int32), c_ids, gs_ids]
                else:
                    grads_sel = grads.reshape(-1, n_gaussian, 2)[c_ids, gs_ids]
            else:
                grads_sel = grads
            valid_pk = jnp.all(radii_all > 0.0, axis=-1)
            radii_sel = jnp.where(valid_pk, jnp.max(radii_all, axis=-1), 0.0)
            grad_norm = jnp.where(valid_pk, jnp.linalg.norm(grads_sel, axis=-1), 0.0)
            n_cams = int(info["n_cameras"])
            one_scene = int(info.get("n_batches", 1)) == 1  # (camera, Gaussian) pairs are unique
            if n_cams > 1 and one_scene and info.get("camera_ids") is not None:
                # A Gaussian has an entry for each camera that sees it, and a scatter-add of
                # these entries adds in no fixed order on GPU. Placing them per camera and
                # summing over the cameras adds in a fixed order; ``max`` also ensures padded
                # zero-radius tail slots mapped to (0, 0) cannot overwrite a visible entry.
                c_ids = jnp.asarray(info["camera_ids"], dtype=jnp.int32)
                per_cam = jnp.zeros((n_cams, n_gaussian), dtype=jnp.float32)
                per_cam = per_cam.at[c_ids, gs_ids].max(grad_norm)
                state["grad2d"] = state["grad2d"] + jnp.sum(per_cam, axis=0)
            else:
                state["grad2d"] = state["grad2d"].at[gs_ids].add(grad_norm)
            state["count"] = state["count"].at[gs_ids].add(valid_pk.astype(jnp.float32))
            if self.refine_scale2d_stop_iter > 0:
                norm_rad = radii_sel / max(width, height)
                state["radii"] = state["radii"].at[gs_ids].max(norm_rad)
        else:
            sel_2d = jnp.all(radii_all > 0.0, axis=-1).reshape(-1, n_gaussian)
            grads_2d = grads.reshape(-1, n_gaussian, 2)
            grad_norm_2d = jnp.where(sel_2d, jnp.linalg.norm(grads_2d, axis=-1), 0.0)
            state["grad2d"] = state["grad2d"] + jnp.sum(grad_norm_2d, axis=0)
            state["count"] = state["count"] + jnp.sum(sel_2d.astype(jnp.float32), axis=0)
            if self.refine_scale2d_stop_iter > 0:
                rad_2d = jnp.max(radii_all.reshape(-1, n_gaussian, 2), axis=-1)
                rad_2d = jnp.where(sel_2d, rad_2d, 0.0)
                norm_rad = jnp.max(rad_2d, axis=0) / max(width, height)
                state["radii"] = jnp.maximum(state["radii"], norm_rad)

    def _grow_gs(
        self,
        params: MutableMapping[str, Any],
        optimizers: MutableMapping[str, Any],
        state: dict[str, Any],
        step: int,
        scene: Any | None = None,
    ) -> tuple[int, int]:
        count_np = np.maximum(np.asarray(state["count"], dtype=np.float32), np.float32(1.0))
        grads_np = np.asarray(state["grad2d"], dtype=np.float32) / count_np
        is_grad_high = grads_np > self.grow_grad2d
        max_scale = _np_max_scale(_unwrap(params["scales"]))
        is_small = max_scale <= self.grow_scale3d * state["scene_scale"]
        is_dupli = is_grad_high & is_small
        n_dupli = int(np.count_nonzero(is_dupli))

        is_split = is_grad_high & (~is_small)
        if step < self.refine_scale2d_stop_iter:
            is_split = is_split | (np.asarray(state["radii"], dtype=np.float32) > self.grow_scale2d)
        n_split = int(np.count_nonzero(is_split))

        if n_dupli > 0:
            duplicate(params, optimizers, state, mask=is_dupli, scene=scene)
        if n_dupli > 0:
            is_split = np.concatenate([is_split, np.zeros((n_dupli,), dtype=np.bool_)], axis=0)
        if n_split > 0:
            split(
                params,
                optimizers,
                state,
                mask=is_split,
                revised_opacity=self.revised_opacity,
                scene=scene,
            )
        return n_dupli, n_split

    def _prune_gs(
        self,
        params: MutableMapping[str, Any],
        optimizers: MutableMapping[str, Any],
        state: dict[str, Any],
        step: int,
        scene: Any | None = None,
    ) -> int:
        is_prune = (
            _np_sigmoid(np.asarray(_unwrap(params["opacities"]), dtype=np.float32).reshape(-1))
            < self.prune_opa
        )
        if step > self.reset_every:
            is_too_big = _np_max_scale(_unwrap(params["scales"])) > (
                self.prune_scale3d * state["scene_scale"]
            )
            if step < self.refine_scale2d_stop_iter:
                is_too_big = is_too_big | (
                    np.asarray(state["radii"], dtype=np.float32) > self.prune_scale2d
                )
            is_prune = is_prune | is_too_big
        n_prune = int(np.count_nonzero(is_prune))
        if n_prune > 0:
            remove(params, optimizers, state, mask=is_prune, scene=scene)
        return n_prune

    def _refine_and_reset_fused(
        self,
        params: MutableMapping[str, Any],
        optimizers: MutableMapping[str, Any],
        state: dict[str, Any],
        step: int,
        *,
        should_refine: bool,
        should_reset: bool,
        scene: Any | None = None,
    ) -> tuple[int, int, int]:
        """Single D2H -> host NumPy refine/prune/reset -> single H2D (zero XLA compiles)."""
        if should_reset and not should_refine:
            reset_opa(params, optimizers, state, value=self.prune_opa * 2.0)
            return 0, 0, 0

        dev = _array_device(_unwrap(params["means"]))
        p_np: dict[str, np.ndarray] = {}
        m_np: dict[str, np.ndarray] = {}
        v_np: dict[str, np.ndarray] = {}
        for name, old_p in params.items():
            p_np[name] = np.asarray(_unwrap(old_p))
            opt = optimizers.get(name)
            if opt is not None and hasattr(opt, "state"):
                st = opt.state.get(id(old_p))
                if st is not None:
                    if "exp_avg" in st and st["exp_avg"] is not None:
                        m_np[name] = np.asarray(st["exp_avg"])
                    if "exp_avg_sq" in st and st["exp_avg_sq"] is not None:
                        v_np[name] = np.asarray(st["exp_avg_sq"])
        n_expected = int(p_np["means"].shape[0])
        s_np: dict[str, np.ndarray] = {}
        for k, v in state.items():
            if _is_per_gaussian_state_tensor(k, v, expected_n=n_expected):
                s_np[k] = np.asarray(v)

        refine_rng_key = _next_rng_key(state) if should_refine else None
        p_new, m_new, v_new, s_new, n_dupli, n_split, n_prune, events = refine_default_host_arrays(
            p_np,
            m_np,
            v_np,
            s_np,
            scene_scale=float(state["scene_scale"]),
            step=step,
            should_refine=should_refine,
            should_reset=should_reset,
            grow_grad2d=self.grow_grad2d,
            grow_scale3d=self.grow_scale3d,
            grow_scale2d=self.grow_scale2d,
            prune_opa=self.prune_opa,
            prune_scale3d=self.prune_scale3d,
            prune_scale2d=self.prune_scale2d,
            refine_scale2d_stop_iter=self.refine_scale2d_stop_iter,
            reset_every=self.reset_every,
            revised_opacity=self.revised_opacity,
            rng_key=refine_rng_key,
        )

        for name in list(params.keys()):
            old_p = params[name]
            new_val = _put_on_device(p_new[name], dev)
            if isinstance(old_p, nnx.Variable):
                old_p.set_value(new_val)
                new_p = old_p
            else:
                params[name] = new_val
                new_p = new_val
            opt = optimizers.get(name)
            if opt is not None:
                old_key = id(old_p)
                new_key = id(new_p)
                if hasattr(opt, "state"):
                    st = opt.state.pop(old_key, None)
                    if st is not None:
                        if name in m_new:
                            st["exp_avg"] = _put_on_device(m_new[name], dev)
                        if name in v_new:
                            st["exp_avg_sq"] = _put_on_device(v_new[name], dev)
                        opt.state[new_key] = st
                if hasattr(opt, "param_groups"):
                    for group in opt.param_groups:
                        group["params"] = [new_p]

        for k, arr_np in s_new.items():
            state[k] = _put_on_device(arr_np, dev)

        if scene is not None:
            if "duplicate" in events and hasattr(scene, "on_duplicate"):
                scene.on_duplicate(jnp.asarray(events["duplicate"], dtype=jnp.int32))
            if "split" in events and hasattr(scene, "on_split"):
                sel_s, rest_s = events["split"]
                scene.on_split(
                    jnp.asarray(sel_s, dtype=jnp.int32), jnp.asarray(rest_s, dtype=jnp.int32)
                )
            if "remove" in events and hasattr(scene, "on_remove"):
                scene.on_remove(jnp.asarray(events["remove"], dtype=jnp.bool_))

        return n_dupli, n_split, n_prune

    def step_post_backward(
        self,
        params: MutableMapping[str, Any],
        optimizers: MutableMapping[str, Any],
        state: dict[str, Any],
        step: int,
        info: dict[str, Any],
        packed: bool = False,
        scene: Any | None = None,
    ) -> None:
        """Accumulate gradient statistics and periodically densify, prune and reset opacities.

        The training loop calls this hook once per step, after the optimizer step. From
        ``refine_stop_iter`` on it does nothing. Before that, it adds the screen-space gradient
        norms in ``info`` to ``state``. Every ``refine_every`` steps after
        ``refine_start_iter``, except for ``pause_refine_after_reset`` steps from each opacity
        reset, it duplicates small and splits large Gaussians whose average gradient exceeds
        ``grow_grad2d``, prunes the Gaussians with an opacity below ``prune_opa`` and, after
        ``reset_every`` steps, the oversized ones, and resets the statistics. Every
        ``reset_every`` steps, it clamps the opacities to at most ``2 * prune_opa`` and zeroes
        their optimizer moments.

        Args:
            info: Rasterization info with ``width``, ``height``, ``n_cameras``, ``radii`` and
                the 2D gradient under ``<key_for_gradient>_grad``, or under
                ``<key_for_gradient>_absgrad`` when ``absgrad`` is set; with ``packed``, also
                ``gaussian_ids``.
            packed: Whether ``info`` comes from packed rasterization.
            scene: Optional scene whose ``on_duplicate``, ``on_split`` and ``on_remove`` hooks
                are called with the changes.
        """
        if step >= self.refine_stop_iter:
            return
        self._update_state(params, state, info, packed=packed)
        should_refine = (
            step > self.refine_start_iter
            and step % self.refine_every == 0
            and step % self.reset_every >= self.pause_refine_after_reset
        )
        should_reset = step % self.reset_every == 0 and step > 0 and "opacities" in optimizers
        if should_refine or should_reset:
            n_dupli, n_split, n_prune = self._refine_and_reset_fused(
                params,
                optimizers,
                state,
                step,
                should_refine=should_refine,
                should_reset=should_reset,
                scene=scene,
            )
            if should_refine and self.verbose:
                n_now = int(_unwrap(params["means"]).shape[0])
                print(
                    f"Step {step}: {n_dupli} duplicated, {n_split} split, "
                    f"{n_prune} pruned. Now having {n_now} GSs.",
                    flush=True,
                )


__all__ = ["DefaultStrategy"]
