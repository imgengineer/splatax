# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared SH bases and element updaters of SelectiveAdam (CuTe DSL)."""

from __future__ import annotations

import cutlass
import cutlass.cute as cute

from ..constants import (
    SH_C1 as _C1,
    SH_C2_0 as _C2_0,
    SH_C2_2 as _C2_2,
    SH_C2_2B as _C2_2B,
    SH_C2_4 as _C2_4,
    SH_C3_0 as _C3_0,
    SH_C3_1 as _C3_1,
    SH_C3_2A as _C3_2A,
    SH_C3_2B as _C3_2B,
    SH_C3_3A as _C3_3A,
    SH_C3_3B as _C3_3B,
    SH_C4_0 as _C4_0,
    SH_C4_1 as _C4_1,
    SH_C4_2A as _C4_2A,
    SH_C4_2B as _C4_2B,
    SH_C4_3A as _C4_3A,
    SH_C4_3B as _C4_3B,
    SH_C4_4A as _C4_4A,
    SH_C4_4B as _C4_4B,
)


@cute.jit
def _has(word: cutlass.Uint32, row) -> cutlass.Boolean:
    """Whether bit ``row`` of ``word`` is set."""
    return ((word >> cutlass.Uint32(row)) & cutlass.Uint32(1)) != cutlass.Uint32(0)


@cute.jit
def _adam_update_elem(
    p: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    idx,
    gv: cute.Float32,
    lr_val: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
):
    mv = b1 * m[idx] + one_m_b1 * gv
    vv = b2 * v[idx] + one_m_b2 * gv * gv
    p[idx] = p[idx] - lr_val * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
    m[idx] = mv
    v[idx] = vv


@cute.jit
def _adam_update_elem_pv(
    p: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    idx,
    pv: cute.Float32,
    gv: cute.Float32,
    lr_val: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
):
    mv = b1 * m[idx] + one_m_b1 * gv
    vv = b2 * v[idx] + one_m_b2 * gv * gv
    p[idx] = pv - lr_val * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
    m[idx] = mv
    v[idx] = vv


@cute.jit
def _adam_update_elem_cs(
    p: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    idx,
    gv: cute.Float32,
    lr_val: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
):
    m_old = cute.arch.load(m.iterator + idx, cutlass.Float32, cop="cs")
    v_old = cute.arch.load(v.iterator + idx, cutlass.Float32, cop="cs")
    if gv != cute.Float32(0.0) or m_old != cute.Float32(0.0) or v_old != cute.Float32(0.0):
        pv = cute.arch.load(p.iterator + idx, cutlass.Float32, cop="cs")
        mv = b1 * m_old + one_m_b1 * gv
        vv = b2 * v_old + one_m_b2 * gv * gv
        pv_new = pv - lr_val * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
        cute.arch.store(p.iterator + idx, pv_new, cop="cs")
        cute.arch.store(m.iterator + idx, mv, cop="cs")
        cute.arch.store(v.iterator + idx, vv, cop="cs")


@cute.jit
def _compute_sh_bases_from_unit_dir(
    x: cute.Float32,
    y: cute.Float32,
    z: cute.Float32,
    bv: cute.Tensor,
    degree: cutlass.Constexpr,
):
    """Compute real SH bases bv[1..(degree+1)^2-1] from a unit view direction (x, y, z)."""
    bv[1] = cute.Float32(-_C1) * y
    bv[2] = cute.Float32(_C1) * z
    bv[3] = cute.Float32(-_C1) * x
    if cutlass.const_expr(degree >= 2):
        xx = x * x
        yy = y * y
        zz = z * z
        xy = x * y
        yz = y * z
        xz = x * z
        c1 = xx - yy
        s1 = cute.Float32(2.0) * xy
        bv[4] = cute.Float32(_C2_0) * xy
        bv[5] = cute.Float32(-_C2_0) * yz
        bv[6] = cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
        bv[7] = cute.Float32(-_C2_0) * xz
        bv[8] = cute.Float32(_C2_4) * c1
        if cutlass.const_expr(degree >= 3):
            c2 = x * c1 - y * s1
            s2 = x * s1 + y * c1
            bv[9] = cute.Float32(_C3_0) * s2
            bv[10] = cute.Float32(_C3_1) * z * s1
            bv[11] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * y
            bv[12] = z * (cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B))
            bv[13] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * x
            bv[14] = cute.Float32(_C3_1) * z * c1
            bv[15] = cute.Float32(_C3_0) * c2
            if cutlass.const_expr(degree >= 4):
                c3 = x * c2 - y * s2
                s3 = x * s2 + y * c2
                bv[16] = cute.Float32(_C4_0) * s3
                bv[17] = cute.Float32(_C4_1) * z * s2
                bv[18] = (cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)) * s1
                bv[19] = z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * y
                bv[20] = cute.Float32(_C4_4A) * zz * (
                    cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B)
                ) - cute.Float32(_C4_4B) * (cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B))
                bv[21] = z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * x
                bv[22] = (cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)) * c1
                bv[23] = cute.Float32(_C4_1) * z * c2
                bv[24] = cute.Float32(_C4_0) * c3
