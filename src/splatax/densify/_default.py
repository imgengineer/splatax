# SPDX-FileCopyrightText: Copyright 2024-2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Strategy of 3D Gaussian Splatting."""

from __future__ import annotations

import dataclasses
import math
from typing import Any, TypeVar

import jax.numpy as jnp
from jax import Array

from .._src.pytree import PyTreeNode, field
from ._ops_common import apply_change, find_gaussians, reset_opacities
from ._ops_default import RefinementLimits, plan_refinement

_Params = TypeVar("_Params")


class DefaultStats(PyTreeNode):
    """Statistics of the training steps since the last refinement.

    Attributes:
        grad2d: Sum of the norms of the gradients of the projected centers, ``(N,)``.
        count: Number of images in which the Gaussian was visible, ``(N,)``.
        radii: Largest radius in an image, as a fraction of its longer side, ``(N,)``, or ``None``
            if the strategy does not use it.
        num_initial: Number of Gaussians at the start of the training.
    """

    grad2d: Array
    count: Array
    radii: Array | None = None
    num_initial: int = field(pytree_node=False, default=0)


@dataclasses.dataclass(frozen=True, kw_only=True)
class DefaultStrategy:
    """Densification and pruning of `3D Gaussian Splatting <https://arxiv.org/abs/2308.04079>`_.

    Every ``refine_every`` steps between ``refine_start_iter`` and ``refine_stop_iter``, small
    Gaussians with a large gradient are duplicated, large ones are split, and transparent and
    oversized ones are removed. Every ``reset_every`` steps, the opacities are lowered.

    In a training loop of your own, call :meth:`accumulate` inside the compiled step and
    :meth:`refine` after it::

        stats = strategy.init(params)
        ...
        stats = strategy.accumulate(stats, means2d_grad, info.radii, width=width, height=height)
        ...
        params, opt_state, stats, parents = strategy.refine(step, params, opt_state, stats, key)

    Attributes:
        prune_opa: Opacity below which a Gaussian is removed. An opacity reset limits the opacities
            to twice this value.
        grow_grad2d: Average norm of the gradient of the projected center above which a Gaussian is
            duplicated or split, in image coordinates that run from -1 to 1.
        grow_scale3d: Scale, relative to that of the scene, up to which a Gaussian is duplicated
            and above which it is split.
        grow_scale2d: Radius in an image, as a fraction of its longer side, above which a Gaussian
            is split.
        prune_scale3d: Scale, relative to that of the scene, above which a Gaussian is removed after
            the first opacity reset.
        prune_scale2d: Radius in an image, as a fraction of its longer side, above which a Gaussian
            is removed after the first opacity reset.
        refine_scale2d_stop_iter: Step at which ``grow_scale2d`` and ``prune_scale2d`` stop to have
            an effect.
        refine_start_iter: Step after which the refinements start.
        refine_stop_iter: Step at which refinements and opacity resets stop.
        reset_every: Number of steps between two opacity resets.
        refine_every: Number of steps between two refinements.
        pause_refine_after_reset: Number of steps without refinement after an opacity reset.
        absgrad: The gradients are sums of absolute values as in AbsGS, which needs a larger
            ``grow_grad2d``, such as 0.0008. The rendering needs ``RenderConfig(absgrad=True)``.
        revised_opacity: Lower the opacity of the two halves of a split Gaussian so that they cover
            as much as the original.
        grow_budget_max: Number of Gaussians to grow to until ``refine_stop_iter``, or ``None`` for
            no limit. The limit rises from the initial number, fast at first. The Gaussians with the
            largest gradients take precedence.
        post_prune_every: Number of steps between two removals of transparent Gaussians after
            ``refine_stop_iter``; 0 for none.
        post_prune_stop_iter: Last step of these removals.
        post_prune_opa: Opacity below which they remove a Gaussian.
    """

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

    def __post_init__(self) -> None:
        if self.grow_budget_max is not None and self.grow_budget_max < 1:
            raise ValueError(f"grow_budget_max must be at least 1, got {self.grow_budget_max}")
        if self.post_prune_every < 0 or self.post_prune_stop_iter < 0:
            raise ValueError(
                "post_prune_every and post_prune_stop_iter must not be negative, got "
                f"{self.post_prune_every} and {self.post_prune_stop_iter}"
            )
        if self.post_prune_every > 0 and self.post_prune_stop_iter == 0:
            raise ValueError("post_prune_every needs post_prune_stop_iter, the last step")

    def init(self, params: Any) -> DefaultStats:
        """Empty statistics of ``params``, for the start of the training.

        Args:
            params: :class:`~splatax.Gaussians`, or a pytree that contains them.
        """
        n = find_gaussians(params).means.shape[0]
        return DefaultStats(
            grad2d=jnp.zeros(n, dtype=jnp.float32),
            count=jnp.zeros(n, dtype=jnp.float32),
            radii=jnp.zeros(n, dtype=jnp.float32) if self.refine_scale2d_stop_iter > 0 else None,
            num_initial=n,
        )

    def accumulate(
        self, stats: DefaultStats, means2d_grad: Array, radii: Array, *, width: int, height: int
    ) -> DefaultStats:
        """Add one training step to the statistics. Works inside ``jax.jit``.

        Args:
            stats: Statistics of the steps before.
            means2d_grad: Gradient of the loss with respect to the argument
                ``means2d_perturbation`` of :func:`splatax.render`, ``(C, N, 2)``.
            radii: :attr:`splatax.RenderInfo.radii <splatax.rendering.RenderInfo.radii>`,
                ``(C, N, 2)``.
            width: Width of the images.
            height: Height of the images.

        Returns:
            New statistics.
        """
        num_cameras = radii.shape[0]
        is_visible = jnp.all(radii > 0.0, axis=-1)
        size = jnp.array([width, height], dtype=jnp.float32)
        norms = jnp.linalg.norm(means2d_grad * (size / 2.0 * num_cameras), axis=-1)
        max_radii = stats.radii
        if max_radii is not None:
            fractions = jnp.where(is_visible, jnp.max(radii, axis=-1), 0.0) / max(width, height)
            max_radii = jnp.maximum(max_radii, jnp.max(fractions, axis=0))
        return stats.replace(
            grad2d=stats.grad2d + jnp.sum(jnp.where(is_visible, norms, 0.0), axis=0),
            count=stats.count + jnp.sum(is_visible, axis=0, dtype=jnp.float32),
            radii=max_radii,
        )

    def refines_at(self, step: int) -> bool:
        """Whether :meth:`refine` densifies and prunes after step ``step``."""
        return (
            self.refine_start_iter < step < self.refine_stop_iter
            and step % self.refine_every == 0
            and step % self.reset_every >= self.pause_refine_after_reset
        )

    def resets_at(self, step: int) -> bool:
        """Whether :meth:`refine` lowers the opacities after step ``step``."""
        return 0 < step < self.refine_stop_iter and step % self.reset_every == 0

    def prunes_at(self, step: int) -> bool:
        """Whether :meth:`refine` only removes transparent Gaussians after step ``step``."""
        return (
            self.post_prune_every > 0
            and self.refine_stop_iter <= step <= self.post_prune_stop_iter
            and step % self.post_prune_every == 0
        )

    def refine(
        self,
        step: int,
        params: _Params,
        opt_state: Any,
        stats: DefaultStats,
        key: Array,
        *,
        scene_scale: float = 1.0,
    ) -> tuple[_Params, Any, DefaultStats, Array | None]:
        """Densify, prune and lower the opacities if they are due after step ``step``.

        This runs on the host, not inside ``jax.jit``, because the shapes change.

        Args:
            step: Number of the training step, from 0.
            params: :class:`~splatax.Gaussians`, or a pytree that contains them and other arrays
                with one row per Gaussian.
            opt_state: State of an Optax optimizer of ``params``.
            stats: Statistics of the steps since the last refinement.
            key: Random key, another one for each step.
            scene_scale: Size of the scene, which multiplies ``grow_scale3d`` and
                ``prune_scale3d``.

        Returns:
            New parameters, new optimizer state, new statistics, and the former index of each
            Gaussian, ``(M,)``, or ``None`` if the Gaussians are the same as before.
        """
        parents = None
        if self.refines_at(step) or self.prunes_at(step):
            change = plan_refinement(
                find_gaussians(params),
                stats.grad2d,
                stats.count,
                stats.radii if step < self.refine_scale2d_stop_iter else None,
                refinement_limits(self, step, scene_scale, stats.num_initial),
                key,
                revised_opacity=self.revised_opacity,
            )
            if change is not None:
                params, opt_state = apply_change(params, opt_state, change)
                parents = jnp.asarray(change.parents, dtype=jnp.int32)
            stats = self.init(params).replace(num_initial=stats.num_initial)
        if self.resets_at(step):
            params, opt_state = reset_opacities(params, opt_state, 2.0 * self.prune_opa)
        return params, opt_state, stats, parents


def refinement_limits(
    strategy: DefaultStrategy, step: int, scene_scale: float, num_initial: int
) -> RefinementLimits:
    """Thresholds of the refinement after step ``step``."""
    only_prunes = strategy.prunes_at(step)
    budget = None
    if strategy.grow_budget_max is not None and not only_prunes:
        duration = max(strategy.refine_stop_iter - strategy.refine_start_iter, 1)
        left = 1.0 - max(0.0, min(1.0, (step - strategy.refine_start_iter) / duration))
        growth = max(strategy.grow_budget_max - num_initial, 0)
        budget = round(num_initial + growth * (1.0 - left**2))
    return RefinementLimits(
        grow_grad2d=math.inf if only_prunes else strategy.grow_grad2d,
        grow_scale3d=strategy.grow_scale3d * scene_scale,
        grow_scale2d=strategy.grow_scale2d,
        prune_opa=strategy.post_prune_opa if only_prunes else strategy.prune_opa,
        prune_scale3d=math.inf if only_prunes else strategy.prune_scale3d * scene_scale,
        prune_scale2d=strategy.prune_scale2d,
        prune_too_big=step > strategy.reset_every,
        max_gaussians=budget,
    )
