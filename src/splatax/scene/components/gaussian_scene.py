# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any, Mapping

import jax
import jax.numpy as jnp
from flax import nnx
from jax import Array

from .base import Scene


def _idx_dtype():
    return jnp.int64 if jax.config.jax_enable_x64 else jnp.int32


def _unwrap(value: Any) -> Array:
    if isinstance(value, nnx.Variable):
        return jnp.asarray(value.get_value())
    return jnp.asarray(value)


def _wrap_param(value: Any, requires_grad: bool = True) -> nnx.Variable:
    if isinstance(value, nnx.Variable):
        return value
    arr = jnp.asarray(value)
    return nnx.Param(arr) if requires_grad else nnx.BatchStat(arr)


def _is_trainable(value: Any) -> bool:
    if isinstance(value, nnx.Param):
        return True
    if isinstance(value, nnx.Variable):
        return False
    return True


class GaussianScene(Scene, nnx.Module):
    """Wrapper around Gaussian splat parameters (Flax NNX) and extra signal data."""

    signal: dict[str, Array] = nnx.data()
    component_index: Array = nnx.data()

    def __init__(self, id: str) -> None:
        Scene.__init__(self, id)
        self.splats: nnx.Dict[str, Any] = nnx.Dict()
        self.signal = {}
        self.component_names: list[str] = []
        self.component_index = jnp.zeros((0,), dtype=_idx_dtype())

    def put(self, name: str, component: Mapping[str, Any]) -> None:
        """Add a named component to the scene.

        Pads existing signal rows for the new component to keep everything aligned.
        """
        if not name:
            raise ValueError("component name must not be empty")
        if name in self.component_names:
            raise ValueError(f"Component {name!r} already exists in scene")
        if not component or "means" not in component:
            raise ValueError("component splats must not be empty")

        n_new = int(_unwrap(component["means"]).shape[0])
        if len(self.splats) == 0:
            self.splats = nnx.Dict({k: _wrap_param(v) for k, v in component.items()})
            self.component_names = [name]
            self.component_index = jnp.zeros((n_new,), dtype=_idx_dtype())
        else:
            new_splats: dict[str, Any] = {}
            for key in self.splats:
                old_v = self.splats[key]
                cat_arr = jnp.concatenate([_unwrap(old_v), _unwrap(component[key])], axis=0)
                new_splats[key] = _wrap_param(cat_arr, requires_grad=_is_trainable(old_v))
            self.splats = nnx.Dict(new_splats)
            self.component_names.append(name)
            self.component_index = jnp.concatenate(
                [
                    self.component_index,
                    jnp.full(
                        (n_new,),
                        len(self.component_names) - 1,
                        dtype=self.component_index.dtype,
                    ),
                ],
                axis=0,
            )
            for key, value in self.signal.items():
                pad = jnp.zeros((n_new, *value.shape[1:]), dtype=value.dtype)
                self.signal[key] = jnp.concatenate([value, pad], axis=0)

        self.validate()

    @classmethod
    def from_splats(
        cls,
        splats: Mapping[str, Any],
        id: str,
        signal: dict[str, Array] | None = None,
    ) -> GaussianScene:
        if len(splats) == 0 or "means" not in splats:
            raise ValueError("from_splats requires a non-empty mapping containing 'means'")
        scene = cls(id)
        if signal is not None:
            scene.signal = {k: jnp.asarray(v) for k, v in signal.items()}
        scene.put(id, splats)
        return scene

    def validate(self) -> None:
        required_keys = ("means", "scales", "quats", "opacities")
        missing = [key for key in required_keys if key not in self.splats]
        if len(self.splats) > 0 and missing:
            raise ValueError(f"missing required splat keys: {missing}")

        n = self.num_gaussians()
        if not all(_unwrap(v).shape[0] == n for v in self.splats.values()):
            raise ValueError(f"every splat array must have leading dim == num_gaussians: {n}")
        if not all(v.shape[0] == n for v in self.signal.values()):
            raise ValueError(f"every signal array must have leading dim == num_gaussians: {n}")
        if self.component_index.shape != (n,):
            raise ValueError(f"component_index shape {tuple(self.component_index.shape)} != ({n},)")
        if len(self.splats) > 0:
            if len(self.component_names) == 0:
                raise ValueError("component_names must not be empty")
            if n > 0:
                if int(jnp.min(self.component_index)) < 0:
                    raise ValueError("component_index must be non-negative")
                if int(jnp.max(self.component_index)) >= len(self.component_names):
                    raise ValueError("component_index refers to an unknown component")

    def num_gaussians(self) -> int:
        if "means" not in self.splats:
            return 0
        return int(_unwrap(self.splats["means"]).shape[0])

    def _component_id(self, component: str | int) -> int:
        if isinstance(component, int):
            if component < 0 or component >= len(self.component_names):
                raise KeyError(f"Unknown component index: {component}")
            return component
        try:
            return self.component_names.index(component)
        except ValueError as exc:
            raise KeyError(f"Unknown component name: {component}") from exc

    def get(self, component: str | int) -> dict[str, object]:
        component_id = self._component_id(component)
        mask = self.component_index == component_id
        return {
            "name": self.component_names[component_id],
            "index": component_id,
            "mask": mask,
            "splats": {key: _unwrap(value)[mask] for key, value in self.splats.items()},
            "signal": {key: value[mask] for key, value in self.signal.items()},
        }

    def state_dict(self) -> dict[str, object]:
        return {
            "id": self.id,
            "splats": {
                key: jnp.array(_unwrap(value), copy=True) for key, value in self.splats.items()
            },
            "splats_requires_grad": {
                key: _is_trainable(value) for key, value in self.splats.items()
            },
            "signal": {key: jnp.array(value, copy=True) for key, value in self.signal.items()},
            "component_names": list(self.component_names),
            "component_index": jnp.array(self.component_index, copy=True),
        }

    @classmethod
    def from_state_dict(cls, state: dict[str, Any]) -> GaussianScene:
        if "id" not in state:
            raise KeyError("state_dict missing required 'id' entry")

        scene = cls(state["id"])
        requires_grad_map: dict[str, bool] = state.get("splats_requires_grad", {})
        scene.splats = nnx.Dict(
            {
                key: _wrap_param(
                    jnp.array(value, copy=True),
                    requires_grad=requires_grad_map.get(key, True),
                )
                for key, value in state["splats"].items()
            }
        )
        scene.signal = {k: jnp.array(v, copy=True) for k, v in state.get("signal", {}).items()}
        scene.component_names = list(state.get("component_names", []))

        has_splats = "means" in scene.splats
        component_index = state.get("component_index")
        if component_index is None:
            n = int(_unwrap(scene.splats["means"]).shape[0]) if has_splats else 0
            component_index = jnp.zeros((n,), dtype=_idx_dtype())
        else:
            component_index = jnp.array(component_index, copy=True)
        scene.component_index = component_index
        if has_splats and not scene.component_names:
            scene.component_names = [state["id"]]

        scene.validate()
        return scene

    def _cat_signal(self, indices: Array) -> None:
        idx = jnp.asarray(indices)
        for key, value in self.signal.items():
            self.signal[key] = jnp.concatenate([value, value[idx]], axis=0)

    def on_duplicate(self, sel: Array) -> None:
        idx = jnp.asarray(sel)
        self.component_index = jnp.concatenate(
            [self.component_index, self.component_index[idx]], axis=0
        )
        self._cat_signal(idx)

    def on_split(self, sel: Array, rest: Array) -> None:
        sel_i = jnp.asarray(sel)
        rest_i = jnp.asarray(rest)
        self.component_index = jnp.concatenate(
            [
                self.component_index[rest_i],
                self.component_index[sel_i],
                self.component_index[sel_i],
            ],
            axis=0,
        )
        for key, value in self.signal.items():
            self.signal[key] = jnp.concatenate(
                [value[rest_i], value[sel_i], value[sel_i]],
                axis=0,
            )

    def on_remove(self, remove_mask: Array) -> None:
        keep = ~jnp.asarray(remove_mask, dtype=jnp.bool_)
        self.component_index = self.component_index[keep]
        for key, value in self.signal.items():
            self.signal[key] = value[keep]

    def on_relocate(self, dead_indices: Array, sampled_indices: Array) -> None:
        dead_i = jnp.asarray(dead_indices)
        samp_i = jnp.asarray(sampled_indices)
        self.component_index = self.component_index.at[dead_i].set(self.component_index[samp_i])
        for key, value in self.signal.items():
            self.signal[key] = value.at[dead_i].set(value[samp_i])

    def on_sample_add(self, sampled_indices: Array) -> None:
        idx = jnp.asarray(sampled_indices)
        self.component_index = jnp.concatenate(
            [self.component_index, self.component_index[idx]], axis=0
        )
        self._cat_signal(idx)

    def on_permute(self, order: Array) -> None:
        ord_i = jnp.asarray(order)
        self.component_index = self.component_index[ord_i]
        for key, value in self.signal.items():
            self.signal[key] = value[ord_i]


__all__ = ["GaussianScene"]
