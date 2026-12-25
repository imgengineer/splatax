# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared SelectiveAdam constants, SH-dir helpers, and element updaters (CuTe DSL)."""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
import jax

from ..constants import (
    SH_C0,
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

_INV_SH_C0 = 1.0 / SH_C0


_SHN_CS_MAX_ROWS_BLACKWELL = 524_288


@functools.lru_cache(maxsize=1)
def _is_blackwell() -> bool:
    """Return True when targeting NVIDIA Blackwell (sm_100+, e.g. RTX 5090 sm_120)."""
    try:
        cc = jax.devices("gpu")[0].compute_capability
        return int(str(cc).split(".")[0]) >= 10
    except Exception:
        return False


@cute.jit
def _load_f32_opt_cs(t: cute.Tensor, idx, use_cs: cutlass.Constexpr) -> cute.Float32:
    if cutlass.const_expr(use_cs):
        return cute.arch.load(t.iterator + idx, cutlass.Float32, cop="cs")
    return t[idx]


@cute.jit
def _adam_update_elem_pmv(
    p: cute.Tensor,
    m: cute.Tensor,
    v: cute.Tensor,
    idx,
    pv: cute.Float32,
    m_old: cute.Float32,
    v_old: cute.Float32,
    gv: cute.Float32,
    lr_val: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    use_cs: cutlass.Constexpr,
):
    if gv != cute.Float32(0.0) or m_old != cute.Float32(0.0) or v_old != cute.Float32(0.0):
        mv = b1 * m_old + one_m_b1 * gv
        vv = b2 * v_old + one_m_b2 * gv * gv
        pv_new = pv - lr_val * mv * cute.arch.rcp_approx(cute.sqrt(vv) + eps)
        if cutlass.const_expr(use_cs):
            cute.arch.store(p.iterator + idx, pv_new, cop="cs")
            cute.arch.store(m.iterator + idx, mv, cop="cs")
            cute.arch.store(v.iterator + idx, vv, cop="cs")
        else:
            p[idx] = pv_new
            m[idx] = mv
            v[idx] = vv


@cute.jit
def _finish_shn_wave(
    p_shN: cute.Tensor,
    m_shN: cute.Tensor,
    v_shN: cute.Tensor,
    s_bv: cute.Tensor,
    s_vo: cute.Tensor,
    s_c: cute.Tensor,
    k_w,
    g_w,
    pv_w: cute.Float32,
    mv_w: cute.Float32,
    vv_w: cute.Float32,
    hvo_mask,
    lr_shn: cute.Float32,
    b1: float,
    b2: float,
    one_m_b1: float,
    one_m_b2: float,
    eps: float,
    bv_stride: cutlass.Constexpr,
    sm_stride: cutlass.Constexpr,
    need_dir_grad: cutlass.Constexpr,
    use_shn_cs: cutlass.Constexpr,
):
    r_w = k_w // 45
    col_w = k_w - r_w * 45
    gv_w = cute.Float32(0.0)
    if (hvo_mask & (cutlass.Uint32(1) << cutlass.Uint32(r_w))) != cutlass.Uint32(0):
        if cutlass.const_expr(need_dir_grad):
            s_c[r_w * sm_stride + col_w] = pv_w
        band_w = col_w // 3
        ch_w = col_w - band_w * 3
        gv_w = s_bv[r_w * bv_stride + band_w] * s_vo[r_w * 3 + ch_w]
    _adam_update_elem_pmv(
        p_shN,
        m_shN,
        v_shN,
        g_w,
        pv_w,
        mv_w,
        vv_w,
        gv_w,
        lr_shn,
        b1,
        b2,
        one_m_b1,
        one_m_b2,
        eps,
        use_shn_cs,
    )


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


@cute.jit
def _sh_dir_grad_from_vb(
    x: cute.Float32,
    y: cute.Float32,
    z: cute.Float32,
    vb: cute.Tensor,
    g: cute.Tensor,
    degree: cutlass.Constexpr,
):
    """Write to ``g[0..2]`` the gradient of ``sum_k vb[k] * Y_k`` (bands 1 and up) w.r.t. the
    unit view direction ``(x, y, z)``. Same terms as the SH backward kernels of ``sh.py``."""
    gx = cute.Float32(0.0)
    gy = cute.Float32(0.0)
    gz = cute.Float32(0.0)
    gy += cute.Float32(-_C1) * vb[1]
    gz += cute.Float32(_C1) * vb[2]
    gx += cute.Float32(-_C1) * vb[3]
    if cutlass.const_expr(degree >= 2):
        xx = x * x
        yy = y * y
        zz = z * z
        xy = x * y
        yz = y * z
        xz = x * z
        c1 = xx - yy
        s1 = cute.Float32(2.0) * xy
        gx += cute.Float32(_C2_0) * y * vb[4]
        gy += cute.Float32(_C2_0) * x * vb[4]
        gy += cute.Float32(-_C2_0) * z * vb[5]
        gz += cute.Float32(-_C2_0) * y * vb[5]
        gz += cute.Float32(2.0 * _C2_2) * z * vb[6]
        gx += cute.Float32(-_C2_0) * z * vb[7]
        gz += cute.Float32(-_C2_0) * x * vb[7]
        gx += cute.Float32(2.0 * _C2_4) * x * vb[8]
        gy += cute.Float32(-2.0 * _C2_4) * y * vb[8]
        if cutlass.const_expr(degree >= 3):
            c2 = x * c1 - y * s1
            s2 = x * s1 + y * c1
            gx += cute.Float32(3.0 * _C3_0) * s1 * vb[9]
            gy += cute.Float32(3.0 * _C3_0) * c1 * vb[9]
            gx += cute.Float32(2.0 * _C3_1) * yz * vb[10]
            gy += cute.Float32(2.0 * _C3_1) * xz * vb[10]
            gz += cute.Float32(_C3_1) * s1 * vb[10]
            gy += (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * vb[11]
            gz += cute.Float32(2.0 * _C3_2A) * yz * vb[11]
            gz += (cute.Float32(3.0 * _C3_3A) * zz - cute.Float32(_C3_3B)) * vb[12]
            gx += (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * vb[13]
            gz += cute.Float32(2.0 * _C3_2A) * xz * vb[13]
            gx += cute.Float32(2.0 * _C3_1) * xz * vb[14]
            gy += cute.Float32(-2.0 * _C3_1) * yz * vb[14]
            gz += cute.Float32(_C3_1) * c1 * vb[14]
            gx += cute.Float32(3.0 * _C3_0) * c1 * vb[15]
            gy += cute.Float32(-3.0 * _C3_0) * s1 * vb[15]
            if cutlass.const_expr(degree >= 4):
                gx += cute.Float32(4.0 * _C4_0) * s2 * vb[16]
                gy += cute.Float32(4.0 * _C4_0) * c2 * vb[16]
                gx += cute.Float32(3.0 * _C4_1) * z * s1 * vb[17]
                gy += cute.Float32(3.0 * _C4_1) * z * c1 * vb[17]
                gz += cute.Float32(_C4_1) * s2 * vb[17]
                f18 = cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)
                gx += cute.Float32(2.0) * f18 * y * vb[18]
                gy += cute.Float32(2.0) * f18 * x * vb[18]
                gz += cute.Float32(2.0 * _C4_2A) * z * s1 * vb[18]
                gy += z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * vb[19]
                gz += (cute.Float32(3.0 * _C4_3A) * zz + cute.Float32(_C4_3B)) * y * vb[19]
                gz += (
                    cute.Float32(4.0 * _C4_4A * _C3_3A) * zz * z
                    - cute.Float32(2.0 * (_C4_4A * _C3_3B + _C4_4B * _C2_2)) * z
                ) * vb[20]
                gx += z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * vb[21]
                gz += (cute.Float32(3.0 * _C4_3A) * zz + cute.Float32(_C4_3B)) * x * vb[21]
                gx += cute.Float32(2.0) * f18 * x * vb[22]
                gy += cute.Float32(-2.0) * f18 * y * vb[22]
                gz += cute.Float32(2.0 * _C4_2A) * z * c1 * vb[22]
                gx += cute.Float32(3.0 * _C4_1) * z * c1 * vb[23]
                gy += cute.Float32(-3.0 * _C4_1) * z * s1 * vb[23]
                gz += cute.Float32(_C4_1) * c2 * vb[23]
                gx += cute.Float32(4.0 * _C4_0) * c2 * vb[24]
                gy += cute.Float32(-4.0 * _C4_0) * s2 * vb[24]
    g[0] = gx
    g[1] = gy
    g[2] = gz
