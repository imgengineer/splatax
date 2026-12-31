# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Densification and pruning of the Gaussians during training."""

from ._default import DefaultStats, DefaultStrategy
from ._fast import FastStrategy
from ._mcmc import MCMCStrategy
from ._ops_common import remove, reset_opacities
from ._ops_default import duplicate, split
from ._ops_mcmc import add_noise, relocate, sample_add
from ._padding import bucket_capacity, pad, unpad
from ._relocation import compute_relocation

__all__ = [
    "DefaultStats",
    "DefaultStrategy",
    "FastStrategy",
    "MCMCStrategy",
    "add_noise",
    "bucket_capacity",
    "compute_relocation",
    "duplicate",
    "pad",
    "relocate",
    "remove",
    "reset_opacities",
    "sample_add",
    "split",
    "unpad",
]
