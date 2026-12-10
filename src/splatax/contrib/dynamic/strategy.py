# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""DynamicStrategy — deformable extension of :class:`DefaultStrategy`."""

from __future__ import annotations

from collections.abc import Mapping, MutableMapping
from typing import Any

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
        params: Mapping[str, Any],
        optimizers: Mapping[str, Any],
    ) -> None:
        """Check ``params`` and ``optimizers`` as :class:`~splatax.DefaultStrategy` does.

        Call once before the training loop. A failed check raises ``ValueError``.
        """
        super().check_sanity(params, optimizers)

    def initialize_state(
        self,
        scene_scale: float = 1.0,
        num_gaussians: int = 0,
        device: object | None = None,
        init_dynamic: bool = True,
    ) -> dict[str, Any]:
        """Return the :class:`~splatax.DefaultStrategy` state plus a ``"dynamic_mask"`` entry.

        ``"dynamic_mask"`` is a boolean array of shape ``(num_gaussians,)`` filled with
        ``init_dynamic``. ``num_gaussians`` must equal the current number of Gaussians,
        because the strategy ops resize only state arrays of that length; otherwise
        :meth:`step_post_backward` raises ``ValueError``. ``device`` is ignored. Call once
        before the training loop.
        """
        del device
        state = super().initialize_state(scene_scale=scene_scale)
        state["dynamic_mask"] = jnp.full((num_gaussians,), bool(init_dynamic), dtype=jnp.bool_)
        return state

    def step_pre_backward(
        self,
        params: MutableMapping[str, Any],
        optimizers: MutableMapping[str, Any],
        state: dict[str, Any],
        step: int,
        info: dict[str, Any],
    ) -> None:
        """Check that ``info`` contains the ``key_for_gradient`` entry.

        Behaves as :class:`~splatax.DefaultStrategy` does. The training loop calls this hook
        once per step, after the gradients have been computed and before the optimizer step.
        """
        super().step_pre_backward(params, optimizers, state, step, info)

    def step_post_backward(  # type: ignore[override]
        self,
        params: MutableMapping[str, Any],
        optimizers: MutableMapping[str, Any],
        state: dict[str, Any],
        step: int,
        info: dict[str, Any],
        packed: bool = False,
    ) -> None:
        """Run the :class:`~splatax.DefaultStrategy` update, keeping ``"dynamic_mask"`` aligned.

        The training loop calls this hook once per step, after the optimizer step. The
        ``"dynamic_mask"`` entry of ``state`` is duplicated, split and pruned together with the
        Gaussians. This method has no ``scene`` argument, so no scene topology hooks are
        called.

        Raises:
            RuntimeError: If ``state`` has no ``"dynamic_mask"`` entry, that is, if it was not
                created by :meth:`initialize_state`.
            ValueError: If the length of ``"dynamic_mask"`` differs from the number of
                Gaussians, for example because :meth:`initialize_state` was called without
                ``num_gaussians``.
        """
        if "dynamic_mask" not in state:
            raise RuntimeError(
                "DynamicStrategy.step_post_backward called before "
                "initialize_state(...). Call "
                "`state = strategy.initialize_state(scene_scale=..., "
                "num_gaussians=N)` first."
            )
        n = int(jnp.shape(params["means"])[0])
        if int(state["dynamic_mask"].shape[0]) != n:
            raise ValueError(
                f"state['dynamic_mask'] has {state['dynamic_mask'].shape[0]} entries, but there "
                f"are {n} Gaussians. Create the state with "
                f"`strategy.initialize_state(scene_scale=..., num_gaussians={n})`."
            )
        super().step_post_backward(
            params=params,
            optimizers=optimizers,
            state=state,
            step=step,
            info=info,
            packed=packed,
        )
