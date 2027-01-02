# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Convert a base schedule to training steps, before loading images or creating state."""

from __future__ import annotations

import dataclasses
import math
from typing import TypedDict

from ..densify import DefaultStrategy, FastStrategy, MCMCStrategy


class _RefinementSteps(TypedDict):
    refine_start_iter: int
    refine_stop_iter: int
    refine_every: int


@dataclasses.dataclass(frozen=True)
class StepScaler:
    """Scale step numbers with gsplat's truncation towards zero."""

    factor: float

    def __post_init__(self) -> None:
        if not math.isfinite(self.factor) or self.factor <= 0:
            raise ValueError("--steps-scaler must be finite and positive")

    def __call__(self, step: int) -> int:
        if self.factor == 1 or step < 0:
            return step  # Keep disabled cutoffs, e.g. MCMC's -1.
        product = step * self.factor
        if not math.isfinite(product):
            raise ValueError("--steps-scaler makes the step count too large")
        return int(product)

    def total(self, steps: int) -> int:
        result = self(steps)
        if result < 1:
            raise ValueError("--steps-scaler must leave at least one training step")
        return result

    def period(self, steps: int) -> int:
        """A positive interval must stay usable as a divisor. Zero can mean disabled."""
        return max(self(steps), 1) if steps > 0 else steps

    def schedule(self, pairs: tuple[tuple[int, int], ...]) -> tuple[tuple[int, int], ...]:
        """Scale ``(until_step, value)`` phases, dropping phases truncated to zero length."""
        if self.factor == 1:
            return pairs
        scaled: list[tuple[int, int]] = []
        prev = 0
        for until, value in pairs:
            step = self(until)
            if step > prev:
                scaled.append((step, value))
                prev = step
        return tuple(scaled)

    def strategy(
        self, strategy: DefaultStrategy | FastStrategy | MCMCStrategy
    ) -> DefaultStrategy | FastStrategy | MCMCStrategy:
        """Return an independent strategy with the scaled densification schedule."""
        if self.factor == 1:
            return strategy
        common = _RefinementSteps(
            refine_start_iter=self(strategy.refine_start_iter),
            refine_stop_iter=self(strategy.refine_stop_iter),
            refine_every=self.period(strategy.refine_every),
        )
        if isinstance(strategy, MCMCStrategy):
            return dataclasses.replace(
                strategy,
                **common,
                noise_injection_stop_iter=self(strategy.noise_injection_stop_iter),
            )
        if isinstance(strategy, FastStrategy):
            # Periodic pruning replaces a split. Keep it on a refinement step
            # even if a fractional scale truncates the interval.
            every, remainder = divmod(strategy.prune_every, strategy.refine_every)
            prune = (
                self.period(strategy.prune_every) if remainder else every * common["refine_every"]
            )
            final = strategy.final_prune_iter
            return dataclasses.replace(
                strategy,
                **common,
                prune_every=prune,
                final_prune_iter=None if final is None else self(final),
            )
        return dataclasses.replace(
            strategy,
            **common,
            reset_every=self.period(strategy.reset_every),
            post_prune_every=self.period(strategy.post_prune_every),
            post_prune_stop_iter=self.period(strategy.post_prune_stop_iter),
        )
