# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared numerical constants matching gsplat 1.6.0."""

import os

ALPHA_THRESHOLD: float = 1.0 / 255.0
MAX_ALPHA: float = 0.99
TRANSMITTANCE_THRESHOLD: float = 1e-4
MIN_COMPENSATION: float = 0.005
MIN_ONE_MINUS_ALPHA: float = 1e-6
GAUSSIAN_EXTEND: float = 3.33
FILTER_INV_SQUARE_2DGS: float = 2.0
# The fast kernels for surfels compute the intersections relative to the 2D mean. That of a surfel
# next to the plane of the camera can be 1e8 pixels away, where rounding errors would decide which
# pixels it covers. The kernels then take the nearest point that is at most this many pixels outside
# of the image. The low-pass filter around the mean, with a radius below 3 pixels, does not reach
# the image from there either.
REFERENCE_MARGIN_2DGS: float = 16.0
ANGLE_TO_PIXEL_SCALING_FACTOR: float = 1024.0
SH_C0: float = 0.28209479177387814
# Real spherical harmonics (SH) basis constants (degrees 1..4)
SH_C1: float = 0.48860251190292
SH_C2_0: float = 1.092548430592079
SH_C2_2: float = 0.9461746957575601
SH_C2_2B: float = 0.3153915652525201
SH_C2_4: float = 0.5462742152960395
SH_C3_0: float = -0.5900435899266435
SH_C3_1: float = 1.445305721320277
SH_C3_2A: float = -2.285228997322329
SH_C3_2B: float = 0.4570457994644658
SH_C3_3A: float = 1.865881662950577
SH_C3_3B: float = 1.119528997770346
SH_C4_0: float = 0.6258357354491763
SH_C4_1: float = -1.770130769779931
SH_C4_2A: float = 3.31161143515146
SH_C4_2B: float = 0.47308734787878
SH_C4_3A: float = -4.683325804901025
SH_C4_3B: float = 2.007139630671868
SH_C4_4A: float = 1.984313483298443
SH_C4_4B: float = 1.006230589874905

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

# Largest capacity of the tile-Gaussian intersection buffer: its offsets are int32, and it grows
# in powers of two.
MAX_ISECTS: int = 1 << 30


def get_backend() -> str:
    return os.environ.get(DEFAULT_BACKEND_ENV, "auto").lower()


def bits_for_count(n: int) -> int:
    """Minimum number of bits needed to represent integers in [0, n)."""
    return (n - 1).bit_length() if n > 1 else 0
