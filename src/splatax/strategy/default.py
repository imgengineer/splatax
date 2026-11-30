"""Default 3DGS/2DGS densification & pruning strategy matching gsplat.strategy.default."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, MutableMapping

import jax
import jax.numpy as jnp
from jax import Array

from .base import Strategy
from .ops import _unwrap, duplicate, remove, reset_opa, split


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
    verbose: bool = False
    key_for_gradient: Literal["means2d", "gradient_2dgs"] = "means2d"

    def initialize_state(self, scene_scale: float = 1.0) -> dict[str, Any]:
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
        params: MutableMapping[str, Any],
        optimizers: MutableMapping[str, Any],
    ) -> None:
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
            radii_sel = jnp.max(radii_all, axis=-1)
            grad_norm = jnp.linalg.norm(grads_sel, axis=-1)
            state["grad2d"] = state["grad2d"].at[gs_ids].add(grad_norm)
            state["count"] = state["count"].at[gs_ids].add(jnp.ones_like(grad_norm))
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
        count = jnp.maximum(state["count"], 1.0)
        grads = state["grad2d"] / count
        is_grad_high = grads > self.grow_grad2d
        max_scale = jnp.max(jnp.exp(_unwrap(params["scales"])), axis=-1)
        is_small = max_scale <= self.grow_scale3d * state["scene_scale"]
        is_dupli = is_grad_high & is_small
        n_dupli = int(jnp.sum(is_dupli))

        is_split = is_grad_high & (~is_small)
        if step < self.refine_scale2d_stop_iter:
            is_split = is_split | (state["radii"] > self.grow_scale2d)
        n_split = int(jnp.sum(is_split))

        if n_dupli > 0:
            duplicate(params, optimizers, state, mask=is_dupli, scene=scene)
        is_split = jnp.concatenate([is_split, jnp.zeros((n_dupli,), dtype=jnp.bool_)], axis=0)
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
        is_prune = jax.nn.sigmoid(_unwrap(params["opacities"]).reshape(-1)) < self.prune_opa
        if step > self.reset_every:
            is_too_big = (
                jnp.max(jnp.exp(_unwrap(params["scales"])), axis=-1)
                > self.prune_scale3d * state["scene_scale"]
            )
            if step < self.refine_scale2d_stop_iter:
                is_too_big = is_too_big | (state["radii"] > self.prune_scale2d)
            is_prune = is_prune | is_too_big
        n_prune = int(jnp.sum(is_prune))
        if n_prune > 0:
            remove(params, optimizers, state, mask=is_prune, scene=scene)
        return n_prune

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
        if step >= self.refine_stop_iter:
            return
        self._update_state(params, state, info, packed=packed)
        if (
            step > self.refine_start_iter
            and step % self.refine_every == 0
            and step % self.reset_every >= self.pause_refine_after_reset
        ):
            n_dupli, n_split = self._grow_gs(params, optimizers, state, step, scene=scene)
            n_prune = self._prune_gs(params, optimizers, state, step, scene=scene)
            if self.verbose:
                n_now = int(_unwrap(params["means"]).shape[0])
                print(
                    f"Step {step}: {n_dupli} duplicated, {n_split} split, "
                    f"{n_prune} pruned. Now having {n_now} GSs.",
                    flush=True,
                )
            state["grad2d"] = jnp.zeros_like(state["grad2d"])
            state["count"] = jnp.zeros_like(state["count"])
            if self.refine_scale2d_stop_iter > 0:
                state["radii"] = jnp.zeros_like(state["radii"])
        if step % self.reset_every == 0 and step > 0:
            reset_opa(params, optimizers, state, value=self.prune_opa * 2.0)


__all__ = ["DefaultStrategy"]
