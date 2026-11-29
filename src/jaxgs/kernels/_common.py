"""Shared CuTe DSL primitives and mathematical constants used across GPU kernels."""

from __future__ import annotations

import cutlass.cute as cute

# Fast exp2-based Gaussian evaluation constants
_NEG_LOG2E = -1.4426950408889634
_NEG_HALF_LOG2E = -0.7213475204444817

# Real spherical harmonics (SH) basis constants (degrees 1..4)
_C1 = 0.48860251190292
_C2_0 = 1.092548430592079
_C2_2 = 0.9461746957575601
_C2_2B = 0.3153915652525201
_C2_4 = 0.5462742152960395
_C3_0 = -0.5900435899266435
_C3_1 = 1.445305721320277
_C3_2A = -2.285228997322329
_C3_2B = 0.4570457994644658
_C3_3A = 1.865881662950577
_C3_3B = 1.119528997770346
_C4_0 = 0.6258357354491763
_C4_1 = -1.770130769779931
_C4_2A = 3.31161143515146
_C4_2B = 0.47308734787878
_C4_3A = -4.683325804901025
_C4_3B = 2.007139630671868
_C4_4A = 1.984313483298443
_C4_4B = 1.006230589874905


@cute.jit
def _warp_sum(value):
    """Warp-wide FP32 reduction returning the sum in lane 0."""
    value += cute.arch.shuffle_sync_down(value, 16)
    value += cute.arch.shuffle_sync_down(value, 8)
    value += cute.arch.shuffle_sync_down(value, 4)
    value += cute.arch.shuffle_sync_down(value, 2)
    value += cute.arch.shuffle_sync_down(value, 1)
    return value


@cute.kernel
def _zero_buf(buf: cute.Tensor, count: int):
    """Zero-initialize a flat float32 GPU tensor."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    if i < count:
        buf[i] = cute.Float32(0.0)


__all__ = [
    "_C1",
    "_C2_0",
    "_C2_2",
    "_C2_2B",
    "_C2_4",
    "_C3_0",
    "_C3_1",
    "_C3_2A",
    "_C3_2B",
    "_C3_3A",
    "_C3_3B",
    "_C4_0",
    "_C4_1",
    "_C4_2A",
    "_C4_2B",
    "_C4_3A",
    "_C4_3B",
    "_C4_4A",
    "_C4_4B",
    "_NEG_HALF_LOG2E",
    "_NEG_LOG2E",
    "_warp_sum",
    "_zero_buf",
]
