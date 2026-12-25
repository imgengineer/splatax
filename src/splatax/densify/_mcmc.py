# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Strategy of 3DGS-MCMC."""

from __future__ import annotations

import dataclasses
from typing import Any, TypeVar

import jax.numpy as jnp
from jax import Array

from ._ops_common import KeySequence, apply_change, find_gaussians
from ._ops_mcmc import add_noise, plan_mcmc_refinement

_Params = TypeVar("_Params")


@dataclasses.dataclass(frozen=True, kw_only=True)
class MCMCStrategy:
    """Relocation, growth and exploration noise of `3DGS-MCMC <https://arxiv.org/abs/2404.09591>`_.

    Every ``refine_every`` steps between ``refine_start_iter`` and ``refine_stop_iter``, the
    Gaussians with an opacity of at most ``min_opacity`` move to others, and the number of
    Gaussians grows by 5 %, up to ``cap_max``. Noise moves the centers of transparent Gaussians.

    In a training loop of your own, call :meth:`add_noise` after the optimizer, inside the compiled
    step, and :meth:`refine` after each step::

        params = strategy.add_noise(step, params, key, means_lr)
        ...
        params, opt_state, parents = strategy.refine(step, params, opt_state, key)

    Attributes:
        cap_max: Largest number of Gaussians.
        noise_lr: Factor of the noise, in addition to the learning rate of the centers.
        refine_start_iter: Step after which the refinements start.
        refine_stop_iter: Step at which they stop.
        noise_injection_stop_iter: Step at which the noise stops; never if it is negative.
        refine_every: Number of steps between two refinements.
        min_opacity: Opacity up to which a Gaussian is relocated, and the smallest one of a copy.
        noise_opacity_t: Opacity at which the noise has half its strength.
        noise_opacity_k: How fast the noise fades out around ``noise_opacity_t``.
    """

    cap_max: int = 1_000_000
    noise_lr: float = 5e5
    refine_start_iter: int = 500
    refine_stop_iter: int = 25_000
    noise_injection_stop_iter: int = -1
    refine_every: int = 100
    min_opacity: float = 0.005
    noise_opacity_t: float = 0.005
    noise_opacity_k: float = 100.0

    def refines_at(self, step: int) -> bool:
        """Whether :meth:`refine` changes the Gaussians after step ``step``."""
        return (
            self.refine_start_iter < step < self.refine_stop_iter and step % self.refine_every == 0
        )

    def adds_noise_at(self, step: Any) -> Any:
        """Whether :meth:`add_noise` moves the Gaussians at step ``step``."""
        return self.noise_injection_stop_iter < 0 or step < self.noise_injection_stop_iter

    def add_noise(
        self, step: int | Array, params: _Params, key: Array, means_lr: float | Array
    ) -> _Params:
        """Add the exploration noise to the centers. Works inside ``jax.jit``.

        Args:
            step: Number of the training step, from 0.
            params: :class:`~splatax.Gaussians`, or a pytree that contains them.
            key: Random key, another one for each step.
            means_lr: Learning rate of the centers in this step.

        Returns:
            New parameters.
        """
        scale = jnp.where(self.adds_noise_at(step), means_lr * self.noise_lr, 0.0)
        return add_noise(params, key, scale, t=self.noise_opacity_t, k=self.noise_opacity_k)

    def refine(
        self, step: int, params: _Params, opt_state: Any, key: Array
    ) -> tuple[_Params, Any, Array | None]:
        """Relocate and add Gaussians if they are due after step ``step``.

        This runs on the host, not inside ``jax.jit``, because the shapes change.

        Args:
            step: Number of the training step, from 0.
            params: :class:`~splatax.Gaussians`, or a pytree that contains them and other arrays
                with one row per Gaussian.
            opt_state: State of an Optax optimizer of ``params``.
            key: Random key, another one for each step.

        Returns:
            New parameters, new optimizer state, and the former index of each Gaussian, ``(M,)``,
            or ``None`` if the Gaussians are unchanged.
        """
        if not self.refines_at(step):
            return params, opt_state, None
        change = plan_mcmc_refinement(
            find_gaussians(params),
            KeySequence(key),
            cap_max=self.cap_max,
            min_opacity=self.min_opacity,
        )
        if change is None:
            return params, opt_state, None
        params, opt_state = apply_change(params, opt_state, change)
        return params, opt_state, jnp.asarray(change.parents, dtype=jnp.int32)
