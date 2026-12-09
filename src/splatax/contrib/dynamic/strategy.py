# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""DynamicStrategy — deformable extension of :class:`DefaultStrategy`."""

from __future__ import annotations

from typing import Any, Dict, MutableMapping, Optional

import jax.numpy as jnp

from splatax.strategy import DefaultStrategy

from .deformation import DeformationTable  # noqa: F401

__all__ = ["DynamicStrategy"]


class DynamicStrategy(DefaultStrategy):
    """Deformable-aware densification / pruning strategy.

    Stores ``state["dynamic_mask"]`` as a boolean array of shape ``(N,)`` so
    ``splatax.strategy.ops`` automatically resizes it in lock-step with
    ``params["means"]`` on duplicate, split, and prune.
    """

    def check_sanity(
        self,
        params: MutableMapping[str, Any],
        optimizers: Dict[str, Any],
    ) -> None:
        super().check_sanity(params, optimizers)

    def initialize_state(
        self,
        scene_scale: float = 1.0,
        num_gaussians: int = 0,
        device: Optional[object] = None,
        init_dynamic: bool = True,
    ) -> Dict[str, Any]:
        del device
        state = super().initialize_state(scene_scale=scene_scale)
        state["dynamic_mask"] = jnp.full((num_gaussians,), bool(init_dynamic), dtype=jnp.bool_)
        return state

    def step_pre_backward(
        self,
        params: MutableMapping[str, Any],
        optimizers: Dict[str, Any],
        state: Dict[str, Any],
        step: int,
        info: Dict[str, Any],
    ) -> None:
        super().step_pre_backward(params, optimizers, state, step, info)

    def step_post_backward(
        self,
        params: MutableMapping[str, Any],
        optimizers: Dict[str, Any],
        state: Dict[str, Any],
        step: int,
        info: Dict[str, Any],
        packed: bool = False,
    ) -> None:
        if "dynamic_mask" not in state:
            raise RuntimeError(
                "DynamicStrategy.step_post_backward called before "
                "initialize_state(...). Call "
                "`state = strategy.initialize_state(scene_scale=..., "
                "num_gaussians=N)` first."
            )
        super().step_post_backward(
            params=params,
            optimizers=optimizers,
            state=state,
            step=step,
            info=info,
            packed=packed,
        )
