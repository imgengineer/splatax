# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from flax import nnx
from jax import Array

from ..params import _unwrap_array as _unwrap
from .base import Scene, _idx_dtype


def _wrap_param(value: Any, requires_grad: bool = True) -> nnx.Variable:
    if isinstance(value, nnx.Variable):
        return value
    arr = jnp.asarray(value)
    return nnx.Param(arr) if requires_grad else nnx.BatchStat(arr)


def _is_trainable(value: Any) -> bool:
    if isinstance(value, nnx.Param):
        # ``requires_grad=False`` metadata freezes a parameter, as in ``Strategy.check_sanity``.
        return bool(getattr(value, "requires_grad", True))
    return not isinstance(value, nnx.Variable)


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

        Pads existing signal rows for the new component to keep everything aligned. A component
        that does not fit raises an error and leaves the scene unchanged.
        """
        if not name:
            raise ValueError("component name must not be empty")
        if name in self.component_names:
            raise ValueError(f"Component {name!r} already exists in scene")
        if not component or "means" not in component:
            raise ValueError("component splats must not be empty")

        n_new = int(_unwrap(component["means"]).shape[0])
        previous = (
            self.splats,
            dict(self.signal),
            list(self.component_names),
            self.component_index,
        )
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

        try:
            self.validate()
        except Exception:
            self.splats, self.signal, self.component_names, self.component_index = previous
            raise

    @classmethod
    def from_splats(
        cls,
        splats: Mapping[str, Any],
        id: str,
        signal: dict[str, Array] | None = None,
    ) -> GaussianScene:
        """Create a scene with ``splats`` as its only component, named ``id`` like the scene.

        Values that are not ``nnx.Variable`` instances are wrapped in ``nnx.Param``. The
        optional ``signal`` arrays must have one row per Gaussian.

        Raises:
            ValueError: If ``splats`` has no ``"means"`` entry or the scene is inconsistent.
        """
        if len(splats) == 0 or "means" not in splats:
            raise ValueError("from_splats requires a non-empty mapping containing 'means'")
        scene = cls(id)
        if signal is not None:
            scene.signal = {k: jnp.asarray(v) for k, v in signal.items()}
        scene.put(id, splats)
        return scene

    def validate(self) -> None:
        """Check the consistency of the scene and raise ``ValueError`` if it is violated.

        A scene with splats must contain ``means``, ``scales``, ``quats`` and ``opacities``
        and at least one component. Every splat and signal array must have one row per
        Gaussian, and ``component_index`` must have shape ``(N,)`` and refer only to existing
        components.
        """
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
        """Return the number of Gaussians, the number of rows of ``means`` (``0`` if absent)."""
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
        """Return the Gaussians of one component, selected by name or index.

        Returns:
            Dictionary with the component ``"name"`` and ``"index"``, its boolean row
            ``"mask"`` of shape ``(N,)``, and the ``"splats"`` and ``"signal"`` arrays
            restricted to its rows. The splats are plain arrays, not ``nnx.Variable``
            instances.

        Raises:
            KeyError: If the component does not exist.
        """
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
        """Return a snapshot of the scene that :meth:`from_state_dict` restores.

        The dictionary holds the ``"id"``, copies of the ``"splats"`` and ``"signal"`` arrays,
        the ``"component_names"`` and ``"component_index"``, and ``"splats_requires_grad"``,
        which is ``False`` for the splats held in an ``nnx.Variable`` other than ``nnx.Param``
        and for those held in an ``nnx.Param`` with ``requires_grad=False`` metadata.
        """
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
        """Rebuild a scene from a dictionary produced by :meth:`state_dict`.

        Each splat is copied and wrapped in ``nnx.Param``, or in ``nnx.BatchStat`` when
        ``"splats_requires_grad"`` marks it ``False``. Without ``"component_names"`` and
        ``"component_index"``, the splats form a single component named after ``"id"``; a
        missing ``"signal"`` entry means no signal arrays. The result is validated.

        Raises:
            KeyError: If ``state`` has no ``"id"`` entry.
        """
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

    @staticmethod
    def _put_like(arr_np: np.ndarray, ref: Array) -> Array:
        arr_c = np.ascontiguousarray(arr_np)
        try:
            devs = ref.devices()
            if len(devs) == 1:
                return jax.device_put(arr_c, next(iter(devs)))
        except Exception:
            pass
        return jnp.asarray(arr_c)

    def _cat_signal(self, idx_np: np.ndarray) -> None:
        for key, value in self.signal.items():
            v_np = np.asarray(value)
            self.signal[key] = self._put_like(np.concatenate([v_np, v_np[idx_np]], axis=0), value)

    def _is_trivial_topology(self) -> bool:
        """True when there is at most one component and no per-Gaussian signal arrays."""
        return len(self.component_names) <= 1 and not self.signal

    def resize_trivial_topology(self, n_new: int) -> bool:
        """Resize ``component_index`` to ``n_new`` rows without replaying the topology event.

        Applies only to a scene of exact type :class:`GaussianScene` with at most one component
        and no signal arrays; a subclass may keep further per-Gaussian state in its hooks and is
        therefore excluded. The new array is built on the host and moved with ``device_put``
        rather than created with ``jnp.zeros((n_new,))``, so that varying ``n_new`` does not
        trigger an XLA compilation per shape.

        Returns:
            ``True`` if the scene qualified and ``component_index`` now has ``n_new`` rows;
            ``False`` otherwise, in which case nothing was changed and the caller must replay
            the event.
        """
        if type(self) is GaussianScene and self._is_trivial_topology():
            if int(self.component_index.shape[0]) != n_new:
                dtype = np.dtype(self.component_index.dtype)
                self.component_index = self._put_like(
                    np.zeros((n_new,), dtype=dtype), self.component_index
                )
            return True
        return False

    def on_duplicate(self, sel: Array) -> None:
        """Append copies of the ``component_index`` and ``signal`` rows ``sel``."""
        if self._is_trivial_topology() and self.resize_trivial_topology(
            int(self.component_index.shape[0]) + int(sel.shape[0])
        ):
            return
        idx_np = np.asarray(sel, dtype=np.intp)
        ci_np = np.asarray(self.component_index)
        self.component_index = self._put_like(
            np.concatenate([ci_np, ci_np[idx_np]], axis=0), self.component_index
        )
        if self.signal:
            self._cat_signal(idx_np)

    def on_split(self, sel: Array, rest: Array) -> None:
        """Rebuild ``component_index`` and ``signal`` as rows ``rest`` and two copies of ``sel``."""
        if self._is_trivial_topology() and self.resize_trivial_topology(
            int(rest.shape[0]) + 2 * int(sel.shape[0])
        ):
            return
        sel_np = np.asarray(sel, dtype=np.intp)
        rest_np = np.asarray(rest, dtype=np.intp)
        ci_np = np.asarray(self.component_index)
        ci_sel = ci_np[sel_np]
        self.component_index = self._put_like(
            np.concatenate([ci_np[rest_np], ci_sel, ci_sel], axis=0), self.component_index
        )
        for key, value in self.signal.items():
            v_np = np.asarray(value)
            v_sel = v_np[sel_np]
            self.signal[key] = self._put_like(
                np.concatenate([v_np[rest_np], v_sel, v_sel], axis=0), value
            )

    def on_remove(self, remove_mask: Array) -> None:
        """Drop the ``component_index`` and ``signal`` rows where ``remove_mask`` is ``True``."""
        if self._is_trivial_topology() and self.resize_trivial_topology(
            int(remove_mask.shape[0]) - int(jnp.sum(remove_mask))
        ):
            return
        keep_np = ~np.asarray(remove_mask, dtype=np.bool_)
        ci_np = np.asarray(self.component_index)
        self.component_index = self._put_like(ci_np[keep_np], self.component_index)
        for key, value in self.signal.items():
            v_np = np.asarray(value)
            self.signal[key] = self._put_like(v_np[keep_np], value)

    def on_relocate(self, dead_indices: Array, sampled_indices: Array) -> None:
        """Copy the ``component_index`` and ``signal`` rows of the relocation sources.

        Row ``dead_indices[i]`` receives the values of row ``sampled_indices[i]``.
        """
        if self._is_trivial_topology():
            return
        dead_np = np.asarray(dead_indices, dtype=np.intp)
        samp_np = np.asarray(sampled_indices, dtype=np.intp)
        ci_np = np.asarray(self.component_index).copy()
        ci_np[dead_np] = ci_np[samp_np]
        self.component_index = self._put_like(ci_np, self.component_index)
        for key, value in self.signal.items():
            v_np = np.asarray(value).copy()
            v_np[dead_np] = v_np[samp_np]
            self.signal[key] = self._put_like(v_np, value)

    def on_sample_add(self, sampled_indices: Array) -> None:
        """Append copies of the ``component_index`` and ``signal`` rows ``sampled_indices``."""
        if self._is_trivial_topology() and self.resize_trivial_topology(
            int(self.component_index.shape[0]) + int(sampled_indices.shape[0])
        ):
            return
        idx_np = np.asarray(sampled_indices, dtype=np.intp)
        ci_np = np.asarray(self.component_index)
        self.component_index = self._put_like(
            np.concatenate([ci_np, ci_np[idx_np]], axis=0), self.component_index
        )
        if self.signal:
            self._cat_signal(idx_np)

    def on_permute(self, order: Array) -> None:
        """Reorder the ``component_index`` and ``signal`` rows by ``order``.

        New row ``i`` is old row ``order[i]``.
        """
        if self._is_trivial_topology():
            return
        ord_np = np.asarray(order, dtype=np.intp)
        ci_np = np.asarray(self.component_index)
        self.component_index = self._put_like(ci_np[ord_np], self.component_index)
        for key, value in self.signal.items():
            v_np = np.asarray(value)
            self.signal[key] = self._put_like(v_np[ord_np], value)


__all__ = ["GaussianScene"]
