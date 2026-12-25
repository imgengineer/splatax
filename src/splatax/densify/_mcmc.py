# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""3DGS-MCMC densification & relocation strategy matching gsplat.strategy.mcmc."""

from __future__ import annotations

import math
from collections.abc import Mapping, MutableMapping
from dataclasses import dataclass
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array

from .._src.params import _unwrap_array as _unwrap
from ._base import Strategy
from ._ops_mcmc import (
    DEFAULT_MCMC_OPACITY_K,
    DEFAULT_MCMC_OPACITY_T,
    inject_noise_to_position,
    relocate,
    sample_add,
)


def _build_binoms(n_max: int = 51) -> Array:
    table = np.zeros((n_max, n_max), dtype=np.float32)
    for n in range(n_max):
        for k in range(n + 1):
            table[n, k] = float(math.comb(n, k))
    return jnp.asarray(table, dtype=jnp.float32)


@dataclass
class MCMCStrategy(Strategy):
    """3DGS as Markov Chain Monte Carlo (Kheradmand et al., 2024)."""

    cap_max: int = 1_000_000
    noise_lr: float = 5e5
    refine_start_iter: int = 500
    refine_stop_iter: int = 25_000
    noise_injection_stop_iter: int = -1
    refine_every: int = 100
    min_opacity: float = 0.005
    verbose: bool = False
    noise_opacity_t: float = DEFAULT_MCMC_OPACITY_T
    noise_opacity_k: float = DEFAULT_MCMC_OPACITY_K

    def initialize_state(self) -> dict[str, Any]:
        """Return the initial strategy state; call once before the training loop.

        The state holds ``"binoms"``, a ``(51, 51)`` table whose entry ``[n, k]`` is the
        binomial coefficient of ``n`` and ``k`` (zero for ``k > n``). The relocation and
        growth steps of :meth:`step_post_backward` use it.
        """
        return {"binoms": _build_binoms(51)}

    def check_sanity(
        self,
        params: Mapping[str, Any],
        optimizers: Mapping[str, Any],
    ) -> None:
        """Check ``params`` and ``optimizers``; call once before the training loop.

        In addition to the checks of the base class :class:`~splatax.Strategy`, ``params``
        must contain ``means``, ``scales``, ``quats`` and ``opacities``. A failed check raises
        ``ValueError``.
        """
        super().check_sanity(params, optimizers)
        for key in ("means", "scales", "quats", "opacities"):
            if key not in params:
                raise ValueError(f"MCMCStrategy requires {key!r} in params")

    def _relocate_gs(
        self,
        params: MutableMapping[str, Any],
        optimizers: MutableMapping[str, Any],
        binoms: Array,
        state: dict[str, Any],
        scene: Any | None = None,
    ) -> int:
        dead_mask = jax.nn.sigmoid(_unwrap(params["opacities"]).reshape(-1)) <= self.min_opacity
        n_dead = int(jnp.sum(dead_mask))
        if n_dead > 0:
            relocate(
                params,
                optimizers,
                state=state,
                mask=dead_mask,
                binoms=binoms,
                min_opacity=self.min_opacity,
                scene=scene,
            )
        return n_dead

    def _add_new_gs(
        self,
        params: MutableMapping[str, Any],
        optimizers: MutableMapping[str, Any],
        binoms: Array,
        state: dict[str, Any],
        scene: Any | None = None,
    ) -> int:
        current_n = int(_unwrap(params["means"]).shape[0])
        n_target = min(self.cap_max, int(1.05 * current_n))
        n_gs = max(0, n_target - current_n)
        if n_gs > 0:
            sample_add(
                params,
                optimizers,
                state=state,
                n=n_gs,
                binoms=binoms,
                min_opacity=self.min_opacity,
                scene=scene,
            )
        return n_gs

    def step_post_backward(
        self,
        params: MutableMapping[str, Any],
        optimizers: MutableMapping[str, Any],
        state: dict[str, Any],
        step: int,
        info: dict[str, Any],
        lr: float,
        scene: Any | None = None,
    ) -> None:
        """Periodically relocate and add Gaussians, and add noise to the means.

        The training loop calls this hook once per step, after the optimizer step. Every
        ``refine_every`` steps with ``refine_start_iter < step < refine_stop_iter``, the
        Gaussians with an opacity of at most ``min_opacity`` are relocated by splitting live
        Gaussians sampled in proportion to their opacity, and then the number of Gaussians
        ``N`` grows to ``min(cap_max, int(1.05 * N))`` by splitting Gaussians sampled the same
        way. At every step before ``noise_injection_stop_iter`` (at all steps when it is
        negative), noise shaped by each Gaussian's covariance, scaled by ``lr * noise_lr`` and
        gated by opacity through ``noise_opacity_t`` and ``noise_opacity_k`` is added to the
        means. ``info`` is not used.

        Args:
            lr: Current learning rate of the ``means`` optimizer.
            scene: Optional scene whose ``on_relocate`` and ``on_sample_add`` hooks are called
                with the changes.
        """
        del info
        binoms = state["binoms"]
        if (
            step < self.refine_stop_iter
            and step > self.refine_start_iter
            and step % self.refine_every == 0
        ):
            n_relocated = self._relocate_gs(params, optimizers, binoms, state, scene=scene)
            n_added = self._add_new_gs(params, optimizers, binoms, state, scene=scene)
            if self.verbose:
                n_now = int(_unwrap(params["means"]).shape[0])
                print(
                    f"Step {step}: relocated {n_relocated}, added {n_added}. "
                    f"Now having {n_now} GSs.",
                    flush=True,
                )

        noise_stop = (
            float(self.noise_injection_stop_iter)
            if self.noise_injection_stop_iter >= 0
            else float("inf")
        )
        if step < noise_stop:
            inject_noise_to_position(
                params,
                optimizers,
                state=state,
                noise_scale=float(lr) * self.noise_lr,
                t=self.noise_opacity_t,
                k=self.noise_opacity_k,
            )


__all__ = ["MCMCStrategy"]
