# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Learning-rate schedules."""

from __future__ import annotations

import math


def exponential_lr_decay(
    step: int,
    lr_init: float,
    lr_final: float,
    max_steps: int,
    *,
    lr_delay_steps: int = 0,
    lr_delay_mult: float = 1.0,
) -> float:
    """Log-linear exponential LR decay with optional cosine warmup (Plenoxels / 3DGS / gsplat)."""
    if step < 0 or (lr_init <= 0.0 and lr_final <= 0.0):
        return 0.0
    if lr_delay_steps > 0:
        frac = min(max(float(step) / float(lr_delay_steps), 0.0), 1.0)
        delay_rate = lr_delay_mult + (1.0 - lr_delay_mult) * math.sin(0.5 * math.pi * frac)
    else:
        delay_rate = 1.0
    t = min(max(float(step) / float(max(max_steps, 1)), 0.0), 1.0)
    log_lerp = math.exp(
        math.log(max(lr_init, 1e-30)) * (1.0 - t) + math.log(max(lr_final, 1e-30)) * t
    )
    return float(delay_rate * log_lerp)
