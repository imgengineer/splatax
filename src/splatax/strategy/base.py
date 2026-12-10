# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Base densification strategy class matching gsplat.strategy.base."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from flax import nnx


@dataclass
class Strategy:
    """Base class for Gaussian densification/pruning strategies."""

    def check_sanity(
        self,
        params: Mapping[str, Any],
        optimizers: Mapping[str, Any],
    ) -> None:
        """Check that ``params`` and ``optimizers`` match; call once before the training loop.

        Every trainable parameter must have an optimizer under the same key and vice versa. A
        parameter counts as trainable unless it has a false ``requires_grad`` attribute or is an
        ``nnx.Variable`` other than ``nnx.Param``, such as the ``nnx.BatchStat`` that
        :meth:`~splatax.scene.GaussianScene.from_state_dict` restores for a splat whose
        ``"splats_requires_grad"`` entry is ``False``. An optimizer that exposes ``param_groups``
        must have exactly one group. A mismatch raises ``ValueError``.
        """
        trainable = set()
        for name, p in params.items():
            if isinstance(p, nnx.Variable) and not isinstance(p, nnx.Param):
                continue
            req = getattr(p, "requires_grad", True)
            if req:
                trainable.add(name)
        opt_names = set(optimizers.keys())
        if trainable != opt_names:
            raise ValueError(
                f"Trainable params {sorted(trainable)} do not match optimizers {sorted(opt_names)}"
            )
        for name, opt in optimizers.items():
            groups = getattr(opt, "param_groups", None)
            if groups is not None and len(groups) != 1:
                raise ValueError(f"Optimizer {name!r} must have exactly 1 param_group")

    def step_pre_backward(self, *args: Any, **kwargs: Any) -> None:
        """Process the current training step before the optimizer step.

        The training loop calls this hook once per step with
        ``(params, optimizers, state, step, info)``, after the gradients have been computed and
        before the optimizer step. The base implementation does nothing.
        """
        pass

    def step_post_backward(self, *args: Any, **kwargs: Any) -> None:
        """Process the current training step after the optimizer step.

        The training loop calls this hook once per step with
        ``(params, optimizers, state, step, info)`` and strategy-specific keyword arguments,
        after the optimizer step. Subclasses densify, prune or relocate Gaussians here. The
        base implementation does nothing.
        """
        pass


__all__ = ["Strategy"]
