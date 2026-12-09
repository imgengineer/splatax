# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Base densification strategy class matching gsplat.strategy.base."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass
class Strategy:
    """Base class for Gaussian densification/pruning strategies."""

    def check_sanity(
        self,
        params: Mapping[str, Any],
        optimizers: Mapping[str, Any],
    ) -> None:
        trainable = set()
        for name, p in params.items():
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
        pass

    def step_post_backward(self, *args: Any, **kwargs: Any) -> None:
        pass


__all__ = ["Strategy"]
