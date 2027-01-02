# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Strategy of short trainings."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, TypeVar

import jax
import jax.numpy as jnp
import optax
from jax import Array

from ._default import DefaultStats, DefaultStrategy
from ._ops_common import _is_gaussians, apply_change, find_gaussians
from ._ops_fast import FastLimits, PruneMetric, plan_fast_refinement

_Params = TypeVar("_Params")


@dataclasses.dataclass(frozen=True, kw_only=True)
class FastStrategy:
    """Densification for trainings of about 1,000 steps with several images each.

    It follows `InstantGS <https://arxiv.org/abs/2612.29510>`_. Every ``refine_every`` steps between
    ``refine_start_iter`` and ``refine_stop_iter``, each Gaussian with a large gradient is split
    into two along its longest axis, and transparent ones are removed. Every ``prune_every`` steps,
    it removes the Gaussians whose absence would change the loss least instead of splitting any, and
    sets all moments of the optimizer to zero.

    The gradients are sums of absolute values as in AbsGS, for which the rendering needs
    ``RenderConfig(absgrad=True)``. The other functions work like those of
    :class:`DefaultStrategy`::

        stats = strategy.init(params)
        ...
        stats = strategy.accumulate(stats, means2d_grad, info.radii, width=width, height=height)
        ...
        params, opt_state, stats, parents = strategy.refine(step, params, opt_state, stats)

    Attributes:
        grow_grad2d: Average norm of the gradient of the projected center above which a Gaussian is
            split, in image coordinates that run from -1 to 1. The two halves have 0.8 times its
            opacity; it stays if that is less than ``prune_opa``.
        prune_opa: Opacity below which a Gaussian is removed.
        prune_fraction: Fraction of the Gaussians that it removes every ``prune_every`` steps: those
            with the smallest gradients of the loss by the logarithm of the opacity, whose average
            squares follow from the second moments of Adam.
        prune_every: Number of steps between two of these removals, a multiple of ``refine_every``.
        refine_start_iter: Step after which the refinements start.
        refine_stop_iter: Step at which they stop.
        refine_every: Number of steps between two refinements.
        final_prune_iter: Optional step at or after ``refine_stop_iter`` for one last removal.
            It keeps the optimizer moments and never splits a Gaussian.
        final_prune_opa: The number of Gaussians below this opacity determines how many to
            remove at the last prune. If none would survive, keep one with the greatest opacity.
        final_prune_metric: ``"opacity"`` removes those below the threshold. ``"importance"``
            removes the same number with the lowest scores. The score is the squared gradient
            estimate from periodic pruning multiplied by the squared opacity.
        cap_max: Largest number of Gaussians. Those with the largest gradients take precedence.
    """

    grow_grad2d: float = 0.00045
    prune_opa: float = 0.005
    prune_fraction: float = 0.25
    prune_every: int = 200
    refine_start_iter: int = 60
    refine_stop_iter: int = 700
    refine_every: int = 40
    cap_max: int = 2_500_000
    final_prune_iter: int | None = None
    final_prune_opa: float = 0.05
    final_prune_metric: PruneMetric = "opacity"

    def __post_init__(self) -> None:
        if self.refine_every <= 0 or (self.prune_fraction > 0 and self.prune_every <= 0):
            raise ValueError("refine_every and the period of enabled pruning must be positive")
        if self.final_prune_iter is not None and self.final_prune_iter < self.refine_stop_iter:
            raise ValueError("final_prune_iter must be at or after refine_stop_iter")
        if self.final_prune_metric not in ("opacity", "importance"):
            raise ValueError("final_prune_metric must be 'opacity' or 'importance'")
        if not 0 <= self.final_prune_opa <= 1:
            raise ValueError("final_prune_opa must be in [0, 1]")
        if not 0.0 <= self.prune_fraction < 1.0:
            raise ValueError(f"prune_fraction must be in [0, 1), got {self.prune_fraction}")

    def init(self, params: Any) -> DefaultStats:
        """Empty statistics of ``params``, for the start of the training."""
        return DefaultStrategy().init(params)

    def accumulate(
        self, stats: DefaultStats, means2d_grad: Array, radii: Array, *, width: int, height: int
    ) -> DefaultStats:
        """Add one training step to the statistics, see :meth:`DefaultStrategy.accumulate`."""
        return DefaultStrategy().accumulate(stats, means2d_grad, radii, width=width, height=height)

    def refines_at(self, step: int) -> bool:
        """Whether :meth:`refine` changes the Gaussians after step ``step``."""
        return step == self.final_prune_iter or (
            self.refine_start_iter < step < self.refine_stop_iter and step % self.refine_every == 0
        )

    def refine(
        self, step: int, params: _Params, opt_state: Any, stats: DefaultStats
    ) -> tuple[_Params, Any, DefaultStats, Array | None]:
        """Split and prune if that is due after step ``step``.

        This runs on the host, not inside ``jax.jit``, because the shapes change.

        Args:
            step: Number of the training step, from 0.
            params: :class:`~splatax.Gaussians`, or a pytree that contains them and other arrays
                with one row per Gaussian.
            opt_state: State of :func:`splatax.optim.selective_adam`, ``optax.adam`` or an optimizer
                that contains one of them for the opacities.
            stats: Statistics of the steps since the last refinement.

        Returns:
            New parameters, new optimizer state, new statistics, and the former index of each
            Gaussian, ``(M,)``, or ``None`` if the Gaussians are the same as before.
        """
        if not self.refines_at(step):
            return params, opt_state, stats, None
        parents = None
        limits = fast_limits(self, step, stats.grad2d.shape[0])
        change = plan_fast_refinement(
            find_gaussians(params),
            None if limits.final_metric == "opacity" else opacity_moments(opt_state),
            stats.grad2d,
            stats.count,
            limits,
        )
        if change is not None:
            params, opt_state = apply_change(params, opt_state, change)
            parents = jnp.asarray(change.parents, dtype=jnp.int32)
        stats = self.init(params).replace(num_initial=stats.num_initial)
        return params, opt_state, stats, parents


def fast_limits(strategy: FastStrategy, step: int, n: int) -> FastLimits:
    """Thresholds of the refinement of ``n`` Gaussians after step ``step``."""
    if step == strategy.final_prune_iter:
        return FastLimits(
            math.inf, strategy.final_prune_opa, 0, strategy.cap_max, strategy.final_prune_metric
        )
    prunes = strategy.prune_fraction > 0 and step % strategy.prune_every == 0
    return FastLimits(
        grow_grad2d=math.inf if prunes else strategy.grow_grad2d,
        prune_opa=strategy.prune_opa,
        num_pruned=int(strategy.prune_fraction * n) if prunes else 0,
        max_gaussians=strategy.cap_max,
    )


def opacity_moments(opt_state: Any) -> Array:
    """Second moments of the opacity logits in the state of an Adam optimizer."""
    for name in ("exp_avg_sq", "nu"):
        moments = [x for _, x in optax.tree.get_all_with_path(opt_state, name)]
        for x in jax.tree.leaves(moments, is_leaf=_is_gaussians):
            # An optimizer of other parameters has something else in the place of the array.
            if _is_gaussians(x) and hasattr(x.logit_opacities, "shape"):
                return x.logit_opacities
    raise ValueError("FastStrategy needs the second moments of Adam, which opt_state lacks")
