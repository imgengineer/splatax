# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Densification and pruning of the Gaussians during training."""

from ._base import Strategy
from ._default import DefaultStrategy
from ._dynamic import DynamicStrategy
from ._mcmc import MCMCStrategy
from ._ops_common import remove, reset_opa
from ._ops_default import duplicate, refine_default_host_arrays, split
from ._ops_mcmc import (
    DEFAULT_MCMC_OPACITY_K,
    DEFAULT_MCMC_OPACITY_T,
    inject_noise_to_position,
    relocate,
    sample_add,
)
from ._relocation import compute_relocation

__all__ = [
    "DEFAULT_MCMC_OPACITY_K",
    "DEFAULT_MCMC_OPACITY_T",
    "DefaultStrategy",
    "DynamicStrategy",
    "MCMCStrategy",
    "Strategy",
    "compute_relocation",
    "duplicate",
    "inject_noise_to_position",
    "refine_default_host_arrays",
    "relocate",
    "remove",
    "reset_opa",
    "sample_add",
    "split",
]
