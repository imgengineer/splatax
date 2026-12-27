# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared MLIR geometry, warp-reduction, and sub-tile helpers for Pallas Mosaic GPU kernels."""

from __future__ import annotations

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, math as math_d

from ._ptx import _ptx_rsqrt_approx, _ptx_shfl_bfly_i32, _ptx_vote_ballot, _shfl_bfly


def _subtile_shape(tile_size: int, target_h: int, target_w: int) -> tuple[int, int, int, int]:
    """Return ``(sub_h, sub_w, subs_y, subs_x)`` covering a ``tile_size x tile_size`` tile."""
    sub_h = min(tile_size, target_h)
    sub_w = min(tile_size, target_w)
    return (
        sub_h,
        sub_w,
        (tile_size + sub_h - 1) // sub_h,
        (tile_size + sub_w - 1) // sub_w,
    )


def _mlir_lanes_with_same(value: ir.Value, num_bits: int, counts: ir.Value) -> ir.Value:
    """Mask of the lanes with the same ``value`` below ``2**num_bits``, of those where ``counts``.

    Takes one vote per bit. The time of ``match.any.sync`` grows with the number of different
    values in the warp. It is shorter for a few of them, and several times longer for the low digits
    of a radix sort.
    """
    i32 = ir.IntegerType.get_signless(32)
    zero, all_lanes = arith.constant(i32, 0), arith.constant(i32, -1)
    same = _ptx_vote_ballot(counts)
    for bit in range(num_bits):
        digit = arith.andi(value, arith.constant(i32, 1 << bit))
        is_set = arith.cmpi(arith.CmpIPredicate.ne, digit, zero)
        lanes = _ptx_vote_ballot(is_set)
        same = arith.andi(same, arith.select(is_set, lanes, arith.xori(lanes, all_lanes)))
    return same


def _mlir_warp_sum_f32(val: ir.Value) -> ir.Value:
    """Full-warp butterfly sum of an ``f32`` value across all 32 lanes."""
    acc = val
    for delta in (16, 8, 4, 2, 1):
        acc = arith.addf(acc, _shfl_bfly(acc, delta))
    return acc


def _mlir_warp_max_i32(val: ir.Value) -> ir.Value:
    """Full-warp butterfly signed max of an ``i32`` value across all 32 lanes."""
    acc = val
    for delta in (16, 8, 4, 2, 1):
        acc = arith.maxsi(acc, _ptx_shfl_bfly_i32(acc, delta))
    return acc


def _mlir_quat_to_rot_unit(
    w: ir.Value,
    x: ir.Value,
    y: ir.Value,
    z: ir.Value,
    c1_f: ir.Value | None = None,
    c2_f: ir.Value | None = None,
    cm2_f: ir.Value | None = None,
) -> tuple[ir.Value, ...]:
    """Build 3x3 rotation matrix rows from normalized quaternion ``(w, x, y, z)``."""
    if c1_f is None or c2_f is None or cm2_f is None:
        f32 = ir.F32Type.get()
        if c1_f is None:
            c1_f = arith.constant(f32, 1.0)
        if c2_f is None:
            c2_f = arith.constant(f32, 2.0)
        if cm2_f is None:
            cm2_f = arith.constant(f32, -2.0)
    xx, yy, zz = arith.mulf(x, x), arith.mulf(y, y), arith.mulf(z, z)
    xy, xz, yz = arith.mulf(x, y), arith.mulf(x, z), arith.mulf(y, z)
    wx, wy, wz = arith.mulf(w, x), arith.mulf(w, y), arith.mulf(w, z)
    return (
        math_d.fma(cm2_f, arith.addf(yy, zz), c1_f),
        arith.mulf(c2_f, arith.subf(xy, wz)),
        arith.mulf(c2_f, arith.addf(xz, wy)),
        arith.mulf(c2_f, arith.addf(xy, wz)),
        math_d.fma(cm2_f, arith.addf(xx, zz), c1_f),
        arith.mulf(c2_f, arith.subf(yz, wx)),
        arith.mulf(c2_f, arith.subf(xz, wy)),
        arith.mulf(c2_f, arith.addf(yz, wx)),
        math_d.fma(cm2_f, arith.addf(xx, yy), c1_f),
    )


def _mlir_quat_to_rot(
    qw: ir.Value, qx: ir.Value, qy: ir.Value, qz: ir.Value
) -> tuple[ir.Value, ...]:
    """Convert unnormalized quaternion ``(w, x, y, z)`` to ``(q_inv, w, x, y, z, r00..r22)``."""
    f32 = ir.F32Type.get()
    c1 = arith.constant(f32, 1.0)
    c2 = arith.constant(f32, 2.0)
    cm2 = arith.constant(f32, -2.0)
    c_eps = arith.constant(f32, 1e-12)
    norm2 = math_d.fma(qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz))))
    q_inv = _ptx_rsqrt_approx(
        arith.select(arith.cmpf(arith.CmpFPredicate.OGT, norm2, c_eps), norm2, c_eps)
    )
    w = arith.mulf(qw, q_inv)
    x = arith.mulf(qx, q_inv)
    y = arith.mulf(qy, q_inv)
    z = arith.mulf(qz, q_inv)
    rot = _mlir_quat_to_rot_unit(w, x, y, z, c1, c2, cm2)
    return (q_inv, w, x, y, z, *rot)


def _mlir_gq_from_vr(
    vr00: ir.Value,
    vr01: ir.Value,
    vr02: ir.Value,
    vr10: ir.Value,
    vr11: ir.Value,
    vr12: ir.Value,
    vr20: ir.Value,
    vr21: ir.Value,
    vr22: ir.Value,
    qw: ir.Value,
    qx: ir.Value,
    qy: ir.Value,
    qz: ir.Value,
    q_inv: ir.Value,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """Compute unnormalized quaternion gradient ``(gq0..3)`` from 3x3 rotation gradient ``vr``."""
    f32 = ir.F32Type.get()
    c2 = arith.constant(f32, 2.0)
    cm2 = arith.constant(f32, -2.0)
    vw = arith.mulf(
        c2,
        math_d.fma(
            qx,
            arith.subf(vr21, vr12),
            math_d.fma(qy, arith.subf(vr02, vr20), arith.mulf(qz, arith.subf(vr10, vr01))),
        ),
    )
    vx = arith.mulf(
        c2,
        math_d.fma(
            cm2,
            arith.mulf(qx, arith.addf(vr11, vr22)),
            math_d.fma(
                qy,
                arith.addf(vr01, vr10),
                math_d.fma(qz, arith.addf(vr02, vr20), arith.mulf(qw, arith.subf(vr21, vr12))),
            ),
        ),
    )
    vy = arith.mulf(
        c2,
        math_d.fma(
            cm2,
            arith.mulf(qy, arith.addf(vr00, vr22)),
            math_d.fma(
                qx,
                arith.addf(vr01, vr10),
                math_d.fma(qz, arith.addf(vr12, vr21), arith.mulf(qw, arith.subf(vr02, vr20))),
            ),
        ),
    )
    vz = arith.mulf(
        c2,
        math_d.fma(
            cm2,
            arith.mulf(qz, arith.addf(vr00, vr11)),
            math_d.fma(
                qx,
                arith.addf(vr02, vr20),
                math_d.fma(qy, arith.addf(vr12, vr21), arith.mulf(qw, arith.subf(vr10, vr01))),
            ),
        ),
    )
    dot_vq = math_d.fma(vw, qw, math_d.fma(vx, qx, math_d.fma(vy, qy, arith.mulf(vz, qz))))
    neg_dvq = arith.negf(dot_vq)
    return (
        arith.mulf(math_d.fma(neg_dvq, qw, vw), q_inv),
        arith.mulf(math_d.fma(neg_dvq, qx, vx), q_inv),
        arith.mulf(math_d.fma(neg_dvq, qy, vy), q_inv),
        arith.mulf(math_d.fma(neg_dvq, qz, vz), q_inv),
    )
