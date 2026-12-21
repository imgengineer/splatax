# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Parameter/optimizer/state topology mutation ops matching gsplat.strategy.ops."""

from __future__ import annotations

from ._ops_common import (
    _array_device as _array_device,
    _gpu_gather_bucket_moment as _gpu_gather_bucket_moment,
    _gpu_gather_bucket_param as _gpu_gather_bucket_param,
    _gpu_morton_order_bucket as _gpu_morton_order_bucket,
    _gpu_permute_bucket_array as _gpu_permute_bucket_array,
    _gpu_reset_bucket_opacity as _gpu_reset_bucket_opacity,
    _is_per_gaussian_state_tensor as _is_per_gaussian_state_tensor,
    _next_rng_key as _next_rng_key,
    _np_max_scale as _np_max_scale,
    _np_sigmoid as _np_sigmoid,
    _put_on_device as _put_on_device,
    _unwrap as _unwrap,
    remove,
    reset_opa,
)
from ._ops_default import (
    duplicate,
    plan_default_refine_device as plan_default_refine_device,
    refine_default_host_arrays,
    split,
)
from ._ops_mcmc import (
    DEFAULT_MCMC_OPACITY_K,
    DEFAULT_MCMC_OPACITY_T,
    _gpu_mcmc_inplace_moment as _gpu_mcmc_inplace_moment,
    _gpu_mcmc_inplace_param as _gpu_mcmc_inplace_param,
    _gpu_multinomial_sample_2level as _gpu_multinomial_sample_2level,
    _inject_noise_means as _inject_noise_means,
    _inject_noise_means_bucket_jit as _inject_noise_means_bucket_jit,
    inject_noise_to_position,
    plan_mcmc_refine_device as plan_mcmc_refine_device,
    plan_mcmc_refine_gpu as plan_mcmc_refine_gpu,
    relocate,
    sample_add,
)

__all__ = [
    "DEFAULT_MCMC_OPACITY_K",
    "DEFAULT_MCMC_OPACITY_T",
    "duplicate",
    "inject_noise_to_position",
    "refine_default_host_arrays",
    "relocate",
    "remove",
    "reset_opa",
    "sample_add",
    "split",
]
