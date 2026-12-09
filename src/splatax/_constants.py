# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared numerical constants matching upstream gsplat 1.6.0."""

import os

ALPHA_THRESHOLD: float = 1.0 / 255.0
MAX_ALPHA: float = 0.99
TRANSMITTANCE_THRESHOLD: float = 1e-4
MIN_COMPENSATION: float = 0.005
MIN_ONE_MINUS_ALPHA: float = 1e-6
GAUSSIAN_EXTEND: float = 3.33
FILTER_INV_SQUARE_2DGS: float = 2.0
ANGLE_TO_PIXEL_SCALING_FACTOR: float = 1024.0
SH_C0: float = 0.28209479177387814

# Backend selection priority: Pallas Mosaic GPU (sm_90+) -> CuTe DSL -> pure JAX.
# Pallas Mosaic GPU and CuTe DSL are each complete, standalone GPU backends; under
# SPLATAX_BACKEND=auto, backend selection is strictly mutually exclusive (no cross-GPU
# per-op fallback):
#   SPLATAX_BACKEND=auto   (default): Pallas Mosaic GPU exclusively on Hopper/Blackwell (sm_90+),
#                                     CuTe DSL exclusively on pre-Hopper GPUs, else pure JAX
#   SPLATAX_BACKEND=pallas : force Pallas Mosaic GPU kernels (errors if Pallas GPU unavailable)
#   SPLATAX_BACKEND=cute   : force CuTe DSL GPU kernels (errors if CUDA/CUTLASS unavailable)
#   SPLATAX_BACKEND=jax    : force pure-JAX reference implementation everywhere
DEFAULT_BACKEND_ENV = "SPLATAX_BACKEND"


def get_backend() -> str:
    return os.environ.get(DEFAULT_BACKEND_ENV, "auto").lower()


def bits_for_count(n: int) -> int:
    """Minimum number of bits needed to represent integers in [0, n)."""
    return (n - 1).bit_length() if n > 1 else 0
