# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL spherical harmonics forward and backward kernels."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
from cutlass.memory import SmemAllocator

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
from ._common import _fns_b32, _ld_global_v4_f32_cs, _warp_sum, _zero_vec4


@cute.kernel
def _sh_fwd_kernel(
    dirs: cute.Tensor,  # [M * 3] f32
    coeffs: cute.Tensor,  # [M_c * K_stride * D] f32
    masks: cute.Tensor,  # [M] i8 (or [1])
    out: cute.Tensor,  # [M * D] f32
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: cutlass.Constexpr,
    degree: cutlass.Constexpr,
    cdim: cutlass.Constexpr,
    coeff_mode: cutlass.Constexpr,  # 0: per-entry [M], 1: [B, N] broadcast C, 2: [N] broadcast B*C
    has_mask: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 256 + tid
    if idx < m_count:
        active = True
        if cutlass.const_expr(has_mask):
            active = masks[idx] != 0
        if not active:
            for d in cutlass.range_constexpr(cdim):
                out[idx * cdim + d] = cute.Float32(0.0)
        else:
            c_idx = idx
            if cutlass.const_expr(coeff_mode == 1):
                b = idx // (n_cams * n_gauss)
                n = idx - (idx // n_gauss) * n_gauss
                c_idx = b * n_gauss + n
            elif cutlass.const_expr(coeff_mode == 2):
                c_idx = idx - (idx // n_gauss) * n_gauss

            base_c = c_idx * k_stride * cdim
            num_bases = (degree + 1) * (degree + 1)
            bv = cute.make_rmem_tensor(num_bases, cutlass.Float32)

            x = dirs[idx * 3]
            y = dirs[idx * 3 + 1]
            z = dirs[idx * 3 + 2]
            bv[0] = cute.Float32(SH_C0)
            if cutlass.const_expr(degree >= 1):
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
                bv[4] = cute.Float32(_C2_0) * xy
                bv[5] = cute.Float32(-_C2_0) * yz
                bv[6] = cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
                bv[7] = cute.Float32(-_C2_0) * xz
                bv[8] = cute.Float32(_C2_4) * (xx - yy)
                if cutlass.const_expr(degree >= 3):
                    c1 = xx - yy
                    s1 = cute.Float32(2.0) * xy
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

            for d in cutlass.range_constexpr(cdim):
                acc = cute.Float32(0.0)
                for k in cutlass.range_constexpr(num_bases):
                    acc = acc + bv[k] * cute.Float32(coeffs[base_c + k * cdim + d])
                out[idx * cdim + d] = acc


@cute.kernel
def _sh_bwd_kernel(
    dirs: cute.Tensor,
    coeffs: cute.Tensor,
    masks: cute.Tensor,
    v_out: cute.Tensor,
    g_dirs: cute.Tensor,
    g_coeffs: cute.Tensor,
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: cutlass.Constexpr,
    degree: cutlass.Constexpr,
    cdim: cutlass.Constexpr,
    coeff_mode: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    direct_coeff_store: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 256 + tid
    if idx < m_count:
        active = True
        if cutlass.const_expr(has_mask):
            active = masks[idx] != 0
        if active:
            vo_reg = cute.make_rmem_tensor(cdim, cutlass.Float32)
            has_vout = False
            for d in cutlass.range_constexpr(cdim):
                v_d = v_out[idx * cdim + d]
                vo_reg[d] = v_d
                if v_d != cute.Float32(0.0):
                    has_vout = True
            if has_vout:
                c_idx = idx
                if cutlass.const_expr(coeff_mode == 1):
                    b = idx // (n_cams * n_gauss)
                    n = idx - (idx // n_gauss) * n_gauss
                    c_idx = b * n_gauss + n
                elif cutlass.const_expr(coeff_mode == 2):
                    c_idx = idx - (idx // n_gauss) * n_gauss
                base_c = c_idx * k_stride * cdim
                num_bases = (degree + 1) * (degree + 1)
                bv = cute.make_rmem_tensor(num_bases, cutlass.Float32)
                vb = cute.make_rmem_tensor(num_bases, cutlass.Float32)

                x = dirs[idx * 3]
                y = dirs[idx * 3 + 1]
                z = dirs[idx * 3 + 2]
                xx = x * x
                yy = y * y
                zz = z * z
                xy = x * y
                yz = y * z
                xz = x * z
                c1 = cute.Float32(0.0)
                s1 = cute.Float32(0.0)
                c2 = cute.Float32(0.0)
                s2 = cute.Float32(0.0)
                c3 = cute.Float32(0.0)
                s3 = cute.Float32(0.0)
                if cutlass.const_expr(degree >= 2):
                    c1 = xx - yy
                    s1 = cute.Float32(2.0) * xy
                if cutlass.const_expr(degree >= 3):
                    c2 = x * c1 - y * s1
                    s2 = x * s1 + y * c1
                if cutlass.const_expr(degree >= 4):
                    c3 = x * c2 - y * s2
                    s3 = x * s2 + y * c2

                bv[0] = cute.Float32(SH_C0)
                if cutlass.const_expr(degree >= 1):
                    bv[1] = cute.Float32(-_C1) * y
                    bv[2] = cute.Float32(_C1) * z
                    bv[3] = cute.Float32(-_C1) * x
                if cutlass.const_expr(degree >= 2):
                    bv[4] = cute.Float32(_C2_0) * xy
                    bv[5] = cute.Float32(-_C2_0) * yz
                    bv[6] = cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
                    bv[7] = cute.Float32(-_C2_0) * xz
                    bv[8] = cute.Float32(_C2_4) * c1
                if cutlass.const_expr(degree >= 3):
                    bv[9] = cute.Float32(_C3_0) * s2
                    bv[10] = cute.Float32(_C3_1) * z * s1
                    bv[11] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * y
                    bv[12] = z * (cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B))
                    bv[13] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * x
                    bv[14] = cute.Float32(_C3_1) * z * c1
                    bv[15] = cute.Float32(_C3_0) * c2
                if cutlass.const_expr(degree >= 4):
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

                for k in cutlass.range_constexpr(num_bases):
                    s_vb = cute.Float32(0.0)
                    bvk = bv[k]
                    for d in cutlass.range_constexpr(cdim):
                        vo = vo_reg[d]
                        s_vb = s_vb + vo * cute.Float32(coeffs[base_c + k * cdim + d])
                        gc_val = vo * bvk
                        if cutlass.const_expr(direct_coeff_store):
                            g_coeffs[base_c + k * cdim + d] = gc_val
                        else:
                            if gc_val != 0.0:
                                cute.arch.atomic_add(
                                    g_coeffs.iterator + base_c + k * cdim + d, gc_val
                                )
                    vb[k] = s_vb

                vx = cute.Float32(0.0)
                vy = cute.Float32(0.0)
                vz = cute.Float32(0.0)
                if cutlass.const_expr(degree >= 1):
                    vy += cute.Float32(-_C1) * vb[1]
                    vz += cute.Float32(_C1) * vb[2]
                    vx += cute.Float32(-_C1) * vb[3]
                if cutlass.const_expr(degree >= 2):
                    vx += cute.Float32(_C2_0) * y * vb[4]
                    vy += cute.Float32(_C2_0) * x * vb[4]
                    vy += cute.Float32(-_C2_0) * z * vb[5]
                    vz += cute.Float32(-_C2_0) * y * vb[5]
                    vz += cute.Float32(2.0 * _C2_2) * z * vb[6]
                    vx += cute.Float32(-_C2_0) * z * vb[7]
                    vz += cute.Float32(-_C2_0) * x * vb[7]
                    vx += cute.Float32(2.0 * _C2_4) * x * vb[8]
                    vy += cute.Float32(-2.0 * _C2_4) * y * vb[8]
                if cutlass.const_expr(degree >= 3):
                    # ds2/dx = 6xy = 3*s1, ds2/dy = 3(x^2 - y^2) = 3*c1
                    # dc2/dx = 3(x^2 - y^2) = 3*c1, dc2/dy = -6xy = -3*s1
                    vx += cute.Float32(3.0 * _C3_0) * s1 * vb[9]
                    vy += cute.Float32(3.0 * _C3_0) * c1 * vb[9]
                    vx += cute.Float32(2.0 * _C3_1) * yz * vb[10]
                    vy += cute.Float32(2.0 * _C3_1) * xz * vb[10]
                    vz += cute.Float32(_C3_1) * s1 * vb[10]
                    vy += (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * vb[11]
                    vz += cute.Float32(2.0 * _C3_2A) * yz * vb[11]
                    vz += (cute.Float32(3.0 * _C3_3A) * zz - cute.Float32(_C3_3B)) * vb[12]
                    vx += (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * vb[13]
                    vz += cute.Float32(2.0 * _C3_2A) * xz * vb[13]
                    vx += cute.Float32(2.0 * _C3_1) * xz * vb[14]
                    vy += cute.Float32(-2.0 * _C3_1) * yz * vb[14]
                    vz += cute.Float32(_C3_1) * c1 * vb[14]
                    vx += cute.Float32(3.0 * _C3_0) * c1 * vb[15]
                    vy += cute.Float32(-3.0 * _C3_0) * s1 * vb[15]
                if cutlass.const_expr(degree >= 4):
                    # ds3/dx = 4*s2, ds3/dy = 4*c2; dc3/dx = 4*c2, dc3/dy = -4*s2
                    vx += cute.Float32(4.0 * _C4_0) * s2 * vb[16]
                    vy += cute.Float32(4.0 * _C4_0) * c2 * vb[16]
                    vx += cute.Float32(3.0 * _C4_1) * z * s1 * vb[17]
                    vy += cute.Float32(3.0 * _C4_1) * z * c1 * vb[17]
                    vz += cute.Float32(_C4_1) * s2 * vb[17]
                    f18 = cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)
                    vx += cute.Float32(2.0) * f18 * y * vb[18]
                    vy += cute.Float32(2.0) * f18 * x * vb[18]
                    vz += cute.Float32(2.0 * _C4_2A) * z * s1 * vb[18]
                    vy += z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * vb[19]
                    vz += (cute.Float32(3.0 * _C4_3A) * zz + cute.Float32(_C4_3B)) * y * vb[19]
                    vz += (
                        cute.Float32(4.0 * _C4_4A * _C3_3A) * zz * z
                        - cute.Float32(2.0 * (_C4_4A * _C3_3B + _C4_4B * _C2_2)) * z
                    ) * vb[20]
                    vx += z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * vb[21]
                    vz += (cute.Float32(3.0 * _C4_3A) * zz + cute.Float32(_C4_3B)) * x * vb[21]
                    vx += cute.Float32(2.0) * f18 * x * vb[22]
                    vy += cute.Float32(-2.0) * f18 * y * vb[22]
                    vz += cute.Float32(2.0 * _C4_2A) * z * c1 * vb[22]
                    vx += cute.Float32(3.0 * _C4_1) * z * c1 * vb[23]
                    vy += cute.Float32(-3.0 * _C4_1) * z * s1 * vb[23]
                    vz += cute.Float32(_C4_1) * c2 * vb[23]
                    vx += cute.Float32(4.0 * _C4_0) * c2 * vb[24]
                    vy += cute.Float32(-4.0 * _C4_0) * s2 * vb[24]

                g_dirs[idx * 3] = vx
                g_dirs[idx * 3 + 1] = vy
                g_dirs[idx * 3 + 2] = vz


@cute.jit
def launch_sh_fwd(
    stream: cuda.CUstream,
    dirs: cute.Tensor,
    coeffs: cute.Tensor,
    masks: cute.Tensor,
    out: cute.Tensor,
    *,
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: cutlass.Constexpr,
    degree: cutlass.Constexpr,
    cdim: cutlass.Constexpr,
    coeff_mode: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
):
    if m_count > 0:
        _sh_fwd_kernel(
            dirs,
            coeffs,
            masks,
            out,
            m_count,
            n_cams,
            n_gauss,
            k_stride,
            degree,
            cdim,
            coeff_mode,
            has_mask,
        ).launch(grid=[(m_count + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _zero_sh_bwd_kernel(
    g_coeffs: cute.Tensor,
    g_dirs: cute.Tensor,
    n_coeffs: int,
    n_dirs: int,
    zero_dirs: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    _zero_vec4(g_coeffs, n_coeffs, i, z)
    if cutlass.const_expr(zero_dirs):
        _zero_vec4(g_dirs, n_dirs, i, z)


@cute.jit
def launch_sh_bwd(
    stream: cuda.CUstream,
    dirs: cute.Tensor,
    coeffs: cute.Tensor,
    masks: cute.Tensor,
    v_out: cute.Tensor,
    g_dirs: cute.Tensor,
    g_coeffs: cute.Tensor,
    *,
    m_count: int,
    c_total_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: cutlass.Constexpr,
    degree: cutlass.Constexpr,
    cdim: cutlass.Constexpr,
    coeff_mode: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    direct_coeff_store: cutlass.Constexpr,
):
    c_z = max(c_total_elems, 1)
    d_z = m_count * 3
    max_n = max(c_z, d_z)
    n_v4 = (max_n + 3) // 4
    _zero_sh_bwd_kernel(g_coeffs, g_dirs, c_z, d_z, m_count > 0).launch(
        grid=[(n_v4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream
    )
    if m_count > 0:
        _sh_bwd_kernel(
            dirs,
            coeffs,
            masks,
            v_out,
            g_dirs,
            g_coeffs,
            m_count,
            n_cams,
            n_gauss,
            k_stride,
            degree,
            cdim,
            coeff_mode,
            has_mask,
            direct_coeff_store,
        ).launch(grid=[(m_count + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _sh_dense_fwd_kernel(
    means: cute.Tensor,  # [B * N * 3] f32
    o_cam: cute.Tensor,  # [B * C * 3] f32
    c0: cute.Tensor,  # full coeffs if not split_sh, else sh0 [M_c * D]
    cN: cute.Tensor,  # dummy [1] if not split_sh, else shN [M_c * k_n_stride * D]
    masks: cute.Tensor,  # [M] i8 (or [1])
    out: cute.Tensor,  # [M * D] f32
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: cutlass.Constexpr,  # full K if not split_sh, else k_n_stride (K - 1)
    degree: cutlass.Constexpr,
    cdim: cutlass.Constexpr,
    coeff_mode: cutlass.Constexpr,  # 0: per-entry [M], 1: [B, N], 2: [N]
    has_mask: cutlass.Constexpr,
    mask_is_radii: cutlass.Constexpr,
    visible_only: cutlass.Constexpr,
    split_sh: cutlass.Constexpr,
    clamp_rgb: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    idx = bidx * 256 + tid
    if idx < m_count:
        active = True
        if cutlass.const_expr(mask_is_radii):
            active = (masks[idx * 2] > 0) and (masks[idx * 2 + 1] > 0)
        elif cutlass.const_expr(has_mask):
            active = masks[idx] != 0
        if not active:
            if cutlass.const_expr(not visible_only):
                fill_val = cute.Float32(0.5) if cutlass.const_expr(clamp_rgb) else cute.Float32(0.0)
                for d in cutlass.range_constexpr(cdim):
                    out[idx * cdim + d] = fill_val
        else:
            bc = idx // n_gauss
            n = idx - bc * n_gauss
            b = bc // n_cams
            c_idx = idx
            if cutlass.const_expr(coeff_mode == 1):
                c_idx = b * n_gauss + n
            elif cutlass.const_expr(coeff_mode == 2):
                c_idx = n

            num_bases = (degree + 1) * (degree + 1)
            bv = cute.make_rmem_tensor(num_bases, cutlass.Float32)
            bv[0] = cute.Float32(SH_C0)

            if cutlass.const_expr(degree >= 1):
                bn = b * n_gauss + n
                vx = means[bn * 3] + o_cam[bc * 3]
                vy = means[bn * 3 + 1] + o_cam[bc * 3 + 1]
                vz = means[bn * 3 + 2] + o_cam[bc * 3 + 2]
                n2 = vx * vx + vy * vy + vz * vz
                inv_n = cute.rsqrt(n2) if n2 > cute.Float32(1e-24) else cute.Float32(0.0)
                x = vx * inv_n
                y = vy * inv_n
                z = vz * inv_n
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
                    bv[4] = cute.Float32(_C2_0) * xy
                    bv[5] = cute.Float32(-_C2_0) * yz
                    bv[6] = cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
                    bv[7] = cute.Float32(-_C2_0) * xz
                    bv[8] = cute.Float32(_C2_4) * (xx - yy)
                    if cutlass.const_expr(degree >= 3):
                        c1 = xx - yy
                        s1 = cute.Float32(2.0) * xy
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
                            ) - cute.Float32(_C4_4B) * (
                                cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
                            )
                            bv[21] = z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * x
                            bv[22] = (cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)) * c1
                            bv[23] = cute.Float32(_C4_1) * z * c2
                            bv[24] = cute.Float32(_C4_0) * c3

            if cutlass.const_expr(split_sh):
                base_0 = c_idx * cdim
                base_n = c_idx * k_stride * cdim
                for d in cutlass.range_constexpr(cdim):
                    acc = bv[0] * cute.Float32(c0[base_0 + d])
                    if cutlass.const_expr(degree >= 1):
                        for k in cutlass.range_constexpr(1, num_bases):
                            acc = acc + bv[k] * cute.Float32(cN[base_n + (k - 1) * cdim + d])
                    if cutlass.const_expr(clamp_rgb):
                        acc = cute.max(acc + cute.Float32(0.5), cute.Float32(0.0))
                    out[idx * cdim + d] = acc
            else:
                base_c = c_idx * k_stride * cdim
                for d in cutlass.range_constexpr(cdim):
                    acc = cute.Float32(0.0)
                    for k in cutlass.range_constexpr(num_bases):
                        acc = acc + bv[k] * cute.Float32(c0[base_c + k * cdim + d])
                    if cutlass.const_expr(clamp_rgb):
                        acc = cute.max(acc + cute.Float32(0.5), cute.Float32(0.0))
                    out[idx * cdim + d] = acc


@cute.kernel
def _sh_dense_bwd_kernel(
    means: cute.Tensor,
    o_cam: cute.Tensor,
    c0: cute.Tensor,
    cN: cute.Tensor,
    masks: cute.Tensor,
    fwd_out: cute.Tensor,  # used only if clamp_rgb else dummy [1]
    v_out: cute.Tensor,
    g_means: cute.Tensor,
    g_o_cam: cute.Tensor,
    g_c0: cute.Tensor,
    g_cN: cute.Tensor,
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: cutlass.Constexpr,
    degree: cutlass.Constexpr,
    cdim: cutlass.Constexpr,
    coeff_mode: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    mask_is_radii: cutlass.Constexpr,
    direct_coeff_store: cutlass.Constexpr,
    single_cam: cutlass.Constexpr,
    split_sh: cutlass.Constexpr,
    clamp_rgb: cutlass.Constexpr,
    skip_shN_grad: cutlass.Constexpr,
    need_means_grad: cutlass.Constexpr,
    zero_direct_means: cutlass.Constexpr,
    zero_direct_c0: cutlass.Constexpr,
    zero_direct_cN: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    idx = bidx * 256 + tid

    smem = SmemAllocator()
    s_o = smem.allocate_tensor(
        cutlass.Float32, cute.make_layout(24 if (degree >= 1 and compute_cam_grad) else 1)
    )
    if cutlass.const_expr(not (degree >= 1 and compute_cam_grad)):
        if bidx == 0 and tid == 0:
            g_o_cam[0] = cute.Float32(0.0)

    first_bc = (bidx * 256) // n_gauss
    last_idx = cute.min(bidx * 256 + 255, m_count - 1)
    last_bc = last_idx // n_gauss
    same_bc = first_bc == last_bc

    go_x = cute.Float32(0.0)
    go_y = cute.Float32(0.0)
    go_z = cute.Float32(0.0)
    my_bc = cutlass.Int32(0)
    has_dir_grad = False

    if idx < m_count:
        if cutlass.const_expr(not need_means_grad):
            if bidx == 0 and tid == 0:
                g_means[0] = cute.Float32(0.0)
        if cutlass.const_expr(zero_direct_cN):
            if idx == 0:
                g_cN[0] = cute.Float32(0.0)
        gm_x = cute.Float32(0.0)
        gm_y = cute.Float32(0.0)
        gm_z = cute.Float32(0.0)
        gc0_reg = cute.make_rmem_tensor(cdim, cutlass.Float32)
        if cutlass.const_expr(zero_direct_c0):
            for d in cutlass.range_constexpr(cdim):
                gc0_reg[d] = cute.Float32(0.0)

        active = True
        if cutlass.const_expr(mask_is_radii):
            active = (masks[idx * 2] > 0) and (masks[idx * 2 + 1] > 0)
        elif cutlass.const_expr(has_mask):
            active = masks[idx] != 0
        if active:
            vo_reg = cute.make_rmem_tensor(cdim, cutlass.Float32)
            has_vout = False
            for d in cutlass.range_constexpr(cdim):
                v_d = v_out[idx * cdim + d]
                if cutlass.const_expr(clamp_rgb):
                    if fwd_out[idx * cdim + d] <= cute.Float32(0.0):
                        v_d = cute.Float32(0.0)
                vo_reg[d] = v_d
                if v_d != cute.Float32(0.0):
                    has_vout = True
            if has_vout:
                bc = idx // n_gauss
                n = idx - bc * n_gauss
                b = bc // n_cams
                my_bc = bc
                c_idx = idx
                if cutlass.const_expr(coeff_mode == 1):
                    c_idx = b * n_gauss + n
                elif cutlass.const_expr(coeff_mode == 2):
                    c_idx = n

                num_bases = (degree + 1) * (degree + 1)
                bv = cute.make_rmem_tensor(num_bases, cutlass.Float32)
                vb = cute.make_rmem_tensor(num_bases, cutlass.Float32)
                bv[0] = cute.Float32(SH_C0)

                x = cute.Float32(0.0)
                y = cute.Float32(0.0)
                z = cute.Float32(0.0)
                n2 = cute.Float32(0.0)
                inv_n = cute.Float32(0.0)
                xx = cute.Float32(0.0)
                yy = cute.Float32(0.0)
                zz = cute.Float32(0.0)
                xy = cute.Float32(0.0)
                yz = cute.Float32(0.0)
                xz = cute.Float32(0.0)
                c1 = cute.Float32(0.0)
                s1 = cute.Float32(0.0)
                c2 = cute.Float32(0.0)
                s2 = cute.Float32(0.0)
                c3 = cute.Float32(0.0)
                s3 = cute.Float32(0.0)

                if cutlass.const_expr(degree >= 1):
                    bn = b * n_gauss + n
                    vx_r = means[bn * 3] + o_cam[bc * 3]
                    vy_r = means[bn * 3 + 1] + o_cam[bc * 3 + 1]
                    vz_r = means[bn * 3 + 2] + o_cam[bc * 3 + 2]
                    n2 = vx_r * vx_r + vy_r * vy_r + vz_r * vz_r
                    inv_n = cute.rsqrt(n2) if n2 > cute.Float32(1e-24) else cute.Float32(0.0)
                    x = vx_r * inv_n
                    y = vy_r * inv_n
                    z = vz_r * inv_n
                    if cutlass.const_expr(not (split_sh and skip_shN_grad)):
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
                        if cutlass.const_expr(not (split_sh and skip_shN_grad)):
                            bv[4] = cute.Float32(_C2_0) * xy
                            bv[5] = cute.Float32(-_C2_0) * yz
                            bv[6] = cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
                            bv[7] = cute.Float32(-_C2_0) * xz
                            bv[8] = cute.Float32(_C2_4) * c1
                    if cutlass.const_expr(degree >= 3):
                        c2 = x * c1 - y * s1
                        s2 = x * s1 + y * c1
                        if cutlass.const_expr(not (split_sh and skip_shN_grad)):
                            bv[9] = cute.Float32(_C3_0) * s2
                            bv[10] = cute.Float32(_C3_1) * z * s1
                            bv[11] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * y
                            bv[12] = z * (cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B))
                            bv[13] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * x
                            bv[14] = cute.Float32(_C3_1) * z * c1
                            bv[15] = cute.Float32(_C3_0) * c2
                    if cutlass.const_expr(degree >= 4):
                        if cutlass.const_expr(not (split_sh and skip_shN_grad)):
                            c3 = x * c2 - y * s2
                            s3 = x * s2 + y * c2
                            bv[16] = cute.Float32(_C4_0) * s3
                            bv[17] = cute.Float32(_C4_1) * z * s2
                            bv[18] = (cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)) * s1
                            bv[19] = z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * y
                            bv[20] = cute.Float32(_C4_4A) * zz * (
                                cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B)
                            ) - cute.Float32(_C4_4B) * (
                                cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
                            )
                            bv[21] = z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * x
                            bv[22] = (cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)) * c1
                            bv[23] = cute.Float32(_C4_1) * z * c2
                            bv[24] = cute.Float32(_C4_0) * c3

                if cutlass.const_expr(split_sh):
                    base_0 = c_idx * cdim
                    s_vb0 = cute.Float32(0.0)
                    for d in cutlass.range_constexpr(cdim):
                        vo = vo_reg[d]
                        s_vb0 = s_vb0 + vo * cute.Float32(c0[base_0 + d])
                        gc_val = vo * bv[0]
                        if cutlass.const_expr(zero_direct_c0):
                            gc0_reg[d] = gc_val
                        elif cutlass.const_expr(direct_coeff_store):
                            g_c0[base_0 + d] = gc_val
                        else:
                            if gc_val != 0.0:
                                cute.arch.atomic_add(g_c0.iterator + base_0 + d, gc_val)
                    vb[0] = s_vb0
                    if cutlass.const_expr(degree >= 1):
                        base_n = c_idx * k_stride * cdim
                        for k in cutlass.range_constexpr(1, num_bases):
                            s_vb = cute.Float32(0.0)
                            off_k = base_n + (k - 1) * cdim
                            for d in cutlass.range_constexpr(cdim):
                                vo = vo_reg[d]
                                s_vb = s_vb + vo * cute.Float32(cN[off_k + d])
                                if cutlass.const_expr(not skip_shN_grad):
                                    gc_val = vo * bv[k]
                                    if cutlass.const_expr(direct_coeff_store):
                                        g_cN[off_k + d] = gc_val
                                    else:
                                        if gc_val != 0.0:
                                            cute.arch.atomic_add(g_cN.iterator + off_k + d, gc_val)
                            vb[k] = s_vb
                else:
                    base_c = c_idx * k_stride * cdim
                    for k in cutlass.range_constexpr(num_bases):
                        s_vb = cute.Float32(0.0)
                        bvk = bv[k]
                        for d in cutlass.range_constexpr(cdim):
                            vo = vo_reg[d]
                            s_vb = s_vb + vo * cute.Float32(c0[base_c + k * cdim + d])
                            gc_val = vo * bvk
                            if cutlass.const_expr(direct_coeff_store):
                                g_c0[base_c + k * cdim + d] = gc_val
                            else:
                                if gc_val != 0.0:
                                    cute.arch.atomic_add(
                                        g_c0.iterator + base_c + k * cdim + d, gc_val
                                    )
                        vb[k] = s_vb

                if cutlass.const_expr(degree >= 1):
                    gx = cute.Float32(0.0)
                    gy = cute.Float32(0.0)
                    gz = cute.Float32(0.0)
                    gy += cute.Float32(-_C1) * vb[1]
                    gz += cute.Float32(_C1) * vb[2]
                    gx += cute.Float32(-_C1) * vb[3]
                    if cutlass.const_expr(degree >= 2):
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

                    if n2 > cute.Float32(1e-24):
                        dot_gd = gx * x + gy * y + gz * z
                        gm_x = (gx - dot_gd * x) * inv_n
                        gm_y = (gy - dot_gd * y) * inv_n
                        gm_z = (gz - dot_gd * z) * inv_n
                        bn = b * n_gauss + n
                        if cutlass.const_expr(not zero_direct_means):
                            if cutlass.const_expr(single_cam):
                                g_means[bn * 3] = gm_x
                                g_means[bn * 3 + 1] = gm_y
                                g_means[bn * 3 + 2] = gm_z
                            else:
                                cute.arch.atomic_add(g_means.iterator + bn * 3, gm_x)
                                cute.arch.atomic_add(g_means.iterator + bn * 3 + 1, gm_y)
                                cute.arch.atomic_add(g_means.iterator + bn * 3 + 2, gm_z)
                        go_x = gm_x
                        go_y = gm_y
                        go_z = gm_z
                        has_dir_grad = True
        if cutlass.const_expr(zero_direct_means):
            g_means[idx * 3] = gm_x
            g_means[idx * 3 + 1] = gm_y
            g_means[idx * 3 + 2] = gm_z
        if cutlass.const_expr(zero_direct_c0):
            for d in cutlass.range_constexpr(cdim):
                g_c0[idx * cdim + d] = gc0_reg[d]

    if cutlass.const_expr(degree >= 1 and compute_cam_grad):
        if same_bc:
            go_x = _warp_sum(go_x)
            go_y = _warp_sum(go_y)
            go_z = _warp_sum(go_z)
            if lane == 0:
                s_o[warp * 3] = go_x
                s_o[warp * 3 + 1] = go_y
                s_o[warp * 3 + 2] = go_z
            cute.arch.sync_threads()
            if tid == 0:
                tx_s = cute.Float32(0.0)
                ty_s = cute.Float32(0.0)
                tz_s = cute.Float32(0.0)
                for w_i in cutlass.range_constexpr(8):
                    tx_s += s_o[w_i * 3]
                    ty_s += s_o[w_i * 3 + 1]
                    tz_s += s_o[w_i * 3 + 2]
                ob = first_bc * 3
                if tx_s != 0.0:
                    cute.arch.atomic_add(g_o_cam.iterator + ob, tx_s)
                if ty_s != 0.0:
                    cute.arch.atomic_add(g_o_cam.iterator + ob + 1, ty_s)
                if tz_s != 0.0:
                    cute.arch.atomic_add(g_o_cam.iterator + ob + 2, tz_s)
        else:
            if has_dir_grad:
                ob = my_bc * 3
                cute.arch.atomic_add(g_o_cam.iterator + ob, go_x)
                cute.arch.atomic_add(g_o_cam.iterator + ob + 1, go_y)
                cute.arch.atomic_add(g_o_cam.iterator + ob + 2, go_z)


@cute.kernel
def _sh_dense_fwd_coalesced_kernel(
    means: cute.Tensor,
    o_cam: cute.Tensor,
    c0: cute.Tensor,
    cN: cute.Tensor,
    masks: cute.Tensor,
    out: cute.Tensor,
    m_count: int,
    n_gauss: int,
    k_stride: cutlass.Constexpr,
    degree: cutlass.Constexpr,
    cdim: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    mask_is_radii: cutlass.Constexpr,
    visible_only: cutlass.Constexpr,
    split_sh: cutlass.Constexpr,
    clamp_rgb: cutlass.Constexpr,
):
    """Coalesced 32-row SMEM SH forward: 1-barrier overlapped basis + streaming coeff load."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    lane = tid & 31
    warp = tid >> 5
    g_base = bidx * 32
    block_rows = cute.min(cutlass.Int32(32), m_count - g_base)

    num_bases: cutlass.Constexpr = (degree + 1) * (degree + 1)
    row_elems: cutlass.Constexpr = k_stride * cdim
    active_elems: cutlass.Constexpr = ((num_bases - 1) if split_sh else num_bases) * cdim
    sm_stride: cutlass.Constexpr = active_elems | 1

    smem = SmemAllocator()
    s_bv = smem.allocate_tensor(cutlass.Float32, cute.make_layout(32 * num_bases))
    s_c = smem.allocate_tensor(cutlass.Float32, cute.make_layout(32 * sm_stride), byte_alignment=16)

    # Barrier-free per-warp visibility ballot (single 32B L1-broadcast sector when masked)
    idx_l = g_base + lane
    active_l = False
    if idx_l < m_count:
        if cutlass.const_expr(mask_is_radii):
            active_l = (masks[idx_l * 2] > 0) and (masks[idx_l * 2 + 1] > 0)
        elif cutlass.const_expr(has_mask):
            active_l = masks[idx_l] != 0
        else:
            active_l = True
    act_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(active_l))
    n_act = cutlass.Int32(cute.arch.popc(act_mask))

    if n_act == 0:
        if cutlass.const_expr(not visible_only):
            if tid < block_rows * cdim:
                out[g_base * cdim + tid] = (
                    cute.Float32(0.5) if cutlass.const_expr(clamp_rgb) else cute.Float32(0.0)
                )
    else:
        # Overlap Warp 0 SH basis computation with Warps 1..7 streaming coefficient loads
        if warp == 0:
            if active_l:
                bc = idx_l // n_gauss
                vx = means[idx_l * 3] + o_cam[bc * 3]
                vy = means[idx_l * 3 + 1] + o_cam[bc * 3 + 1]
                vz = means[idx_l * 3 + 2] + o_cam[bc * 3 + 2]
                n2 = vx * vx + vy * vy + vz * vz
                inv_n = cute.rsqrt(n2) if n2 > cute.Float32(1e-24) else cute.Float32(0.0)
                x = vx * inv_n
                y = vy * inv_n
                z = vz * inv_n
                bv_b = lane * num_bases
                s_bv[bv_b] = cute.Float32(SH_C0)
                s_bv[bv_b + 1] = cute.Float32(-_C1) * y
                s_bv[bv_b + 2] = cute.Float32(_C1) * z
                s_bv[bv_b + 3] = cute.Float32(-_C1) * x
                if cutlass.const_expr(degree >= 2):
                    xx = x * x
                    yy = y * y
                    zz = z * z
                    xy = x * y
                    yz = y * z
                    xz = x * z
                    c1 = xx - yy
                    s1 = cute.Float32(2.0) * xy
                    s_bv[bv_b + 4] = cute.Float32(_C2_0) * xy
                    s_bv[bv_b + 5] = cute.Float32(-_C2_0) * yz
                    s_bv[bv_b + 6] = cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
                    s_bv[bv_b + 7] = cute.Float32(-_C2_0) * xz
                    s_bv[bv_b + 8] = cute.Float32(_C2_4) * c1
                    if cutlass.const_expr(degree >= 3):
                        c2 = x * c1 - y * s1
                        s2 = x * s1 + y * c1
                        s_bv[bv_b + 9] = cute.Float32(_C3_0) * s2
                        s_bv[bv_b + 10] = cute.Float32(_C3_1) * z * s1
                        s_bv[bv_b + 11] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * y
                        s_bv[bv_b + 12] = z * (cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B))
                        s_bv[bv_b + 13] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * x
                        s_bv[bv_b + 14] = cute.Float32(_C3_1) * z * c1
                        s_bv[bv_b + 15] = cute.Float32(_C3_0) * c2
                        if cutlass.const_expr(degree >= 4):
                            c3 = x * c2 - y * s2
                            s3 = x * s2 + y * c2
                            s_bv[bv_b + 16] = cute.Float32(_C4_0) * s3
                            s_bv[bv_b + 17] = cute.Float32(_C4_1) * z * s2
                            s_bv[bv_b + 18] = (
                                cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)
                            ) * s1
                            s_bv[bv_b + 19] = (
                                z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * y
                            )
                            s_bv[bv_b + 20] = cute.Float32(_C4_4A) * zz * (
                                cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B)
                            ) - cute.Float32(_C4_4B) * (
                                cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
                            )
                            s_bv[bv_b + 21] = (
                                z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * x
                            )
                            s_bv[bv_b + 22] = (
                                cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)
                            ) * c1
                            s_bv[bv_b + 23] = cute.Float32(_C4_1) * z * c2
                            s_bv[bv_b + 24] = cute.Float32(_C4_0) * c3
        else:
            t_ld = tid - 32
            base_e = g_base * row_elems
            if (
                cutlass.const_expr(
                    c0.element_type == cutlass.Float32
                    and active_elems == row_elems
                    and row_elems >= 4
                )
                and block_rows == 32
                and n_act >= 24
            ):
                src_ptr = cN.iterator if cutlass.const_expr(split_sh) else c0.iterator
                block_vecs: cutlass.Constexpr = (32 * row_elems) // 4
                v_i = t_ld
                while v_i < block_vecs:
                    k0 = v_i * 4
                    x0, x1, x2, x3 = _ld_global_v4_f32_cs(src_ptr + base_e + k0)
                    if cutlass.const_expr(sm_stride == row_elems):
                        s_c[k0] = x0
                        s_c[k0 + 1] = x1
                        s_c[k0 + 2] = x2
                        s_c[k0 + 3] = x3
                    else:
                        r0 = k0 // row_elems
                        c0_k = k0 - r0 * row_elems
                        s_c[r0 * sm_stride + c0_k] = x0
                        c1_raw = c0_k + 1
                        r1 = r0 + 1 if c1_raw >= row_elems else r0
                        c1_k = c1_raw - row_elems if c1_raw >= row_elems else c1_raw
                        s_c[r1 * sm_stride + c1_k] = x1
                        c2_raw = c0_k + 2
                        r2 = r0 + 1 if c2_raw >= row_elems else r0
                        c2_k = c2_raw - row_elems if c2_raw >= row_elems else c2_raw
                        s_c[r2 * sm_stride + c2_k] = x2
                        c3_raw = c0_k + 3
                        r3 = r0 + 1 if c3_raw >= row_elems else r0
                        c3_k = c3_raw - row_elems if c3_raw >= row_elems else c3_raw
                        s_c[r3 * sm_stride + c3_k] = x3
                    v_i += 224
            else:
                total_act = n_act * active_elems
                k = t_ld
                while k < total_act:
                    vr = k // active_elems
                    col = k - vr * active_elems
                    r_a = (
                        _fns_b32(act_mask, cutlass.Uint32(0), vr + 1)
                        if cutlass.const_expr(has_mask)
                        else vr
                    )
                    g_off = base_e + r_a * row_elems + col
                    if cutlass.const_expr(c0.element_type == cutlass.Float32):
                        src_ptr = cN.iterator if cutlass.const_expr(split_sh) else c0.iterator
                        s_c[r_a * sm_stride + col] = cute.arch.load(
                            src_ptr + g_off, cutlass.Float32, cop="cs"
                        )
                    else:
                        s_c[r_a * sm_stride + col] = cute.Float32(
                            cN[g_off] if cutlass.const_expr(split_sh) else c0[g_off]
                        )
                    k += 224

        cute.arch.sync_threads()

        if tid < block_rows * cdim:
            r = tid // cdim
            d = tid - r * cdim
            if (act_mask & (cutlass.Uint32(1) << cutlass.Uint32(r))) != cutlass.Uint32(0):
                bv_b = r * num_bases
                sc_b = r * sm_stride + d
                if cutlass.const_expr(split_sh):
                    acc = s_bv[bv_b] * cute.Float32(c0[(g_base + r) * cdim + d])
                    for kb in cutlass.range_constexpr(1, num_bases):
                        acc = acc + s_bv[bv_b + kb] * s_c[sc_b + (kb - 1) * cdim]
                else:
                    acc = cute.Float32(0.0)
                    for kb in cutlass.range_constexpr(num_bases):
                        acc = acc + s_bv[bv_b + kb] * s_c[sc_b + kb * cdim]
                if cutlass.const_expr(clamp_rgb):
                    acc = cute.arch.fmax(acc + cute.Float32(0.5), cute.Float32(0.0))
                out[g_base * cdim + tid] = acc
            elif cutlass.const_expr(not visible_only):
                out[g_base * cdim + tid] = (
                    cute.Float32(0.5) if cutlass.const_expr(clamp_rgb) else cute.Float32(0.0)
                )


@cute.kernel
def _sh_dense_bwd_coalesced_kernel(
    means: cute.Tensor,
    o_cam: cute.Tensor,
    c0: cute.Tensor,
    cN: cute.Tensor,
    masks: cute.Tensor,
    fwd_out: cute.Tensor,
    v_out: cute.Tensor,
    g_means: cute.Tensor,
    g_o_cam: cute.Tensor,
    g_c0: cute.Tensor,
    g_cN: cute.Tensor,
    m_count: int,
    n_gauss: int,
    k_stride: cutlass.Constexpr,
    degree: cutlass.Constexpr,
    cdim: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    mask_is_radii: cutlass.Constexpr,
    split_sh: cutlass.Constexpr,
    clamp_rgb: cutlass.Constexpr,
    skip_shN_grad: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
):
    """Coalesced 32-row SMEM SH backward avoiding strided DRAM coeff reads/writes."""
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    g_base = bidx * 32
    block_rows = cute.min(cutlass.Int32(32), m_count - g_base)

    num_bases: cutlass.Constexpr = (degree + 1) * (degree + 1)
    row_elems: cutlass.Constexpr = k_stride * cdim
    active_elems: cutlass.Constexpr = ((num_bases - 1) if split_sh else num_bases) * cdim
    sm_stride: cutlass.Constexpr = active_elems | 1
    need_bv: cutlass.Constexpr = not (split_sh and skip_shN_grad)

    smem = SmemAllocator()
    s_has_vo = smem.allocate_tensor(cutlass.Int32, cute.make_layout(32))
    s_vo_rows = smem.allocate_tensor(cutlass.Int32, cute.make_layout(32))
    s_nvo = smem.allocate_tensor(cutlass.Int32, cute.make_layout(1))
    s_vo = smem.allocate_tensor(cutlass.Float32, cute.make_layout(32 * cdim if need_bv else 1))
    s_bv = smem.allocate_tensor(cutlass.Float32, cute.make_layout(32 * num_bases if need_bv else 1))
    s_c = smem.allocate_tensor(cutlass.Float32, cute.make_layout(32 * sm_stride), byte_alignment=16)

    if bidx == 0 and tid == 0:
        if cutlass.const_expr(not compute_cam_grad):
            g_o_cam[0] = cute.Float32(0.0)
        if cutlass.const_expr((not split_sh) or skip_shN_grad):
            g_cN[0] = cute.Float32(0.0)

    r = tid
    idx = g_base + r
    in_r = (tid < 32) and (idx < m_count)
    has_vo = False
    my_bc = cutlass.Int32(0)
    n2 = cute.Float32(0.0)
    inv_n = cute.Float32(0.0)
    x = cute.Float32(0.0)
    y = cute.Float32(0.0)
    z = cute.Float32(0.0)
    xx = cute.Float32(0.0)
    yy = cute.Float32(0.0)
    zz = cute.Float32(0.0)
    xy = cute.Float32(0.0)
    yz = cute.Float32(0.0)
    xz = cute.Float32(0.0)
    c1 = cute.Float32(0.0)
    s1 = cute.Float32(0.0)
    c2 = cute.Float32(0.0)
    s2 = cute.Float32(0.0)
    vo_reg = cute.make_rmem_tensor(cdim, cutlass.Float32)
    for d in cutlass.range_constexpr(cdim):
        vo_reg[d] = cute.Float32(0.0)

    if tid < 32:
        if in_r:
            if cutlass.const_expr(mask_is_radii):
                active = (masks[idx * 2] > 0) and (masks[idx * 2 + 1] > 0)
            elif cutlass.const_expr(has_mask):
                active = masks[idx] != 0
            else:
                active = True
            if active:
                for d in cutlass.range_constexpr(cdim):
                    v_d = v_out[idx * cdim + d]
                    if cutlass.const_expr(clamp_rgb):
                        if fwd_out[idx * cdim + d] <= cute.Float32(0.0):
                            v_d = cute.Float32(0.0)
                    vo_reg[d] = v_d
                    if v_d != cute.Float32(0.0):
                        has_vo = True
        s_has_vo[r] = cutlass.Int32(1) if has_vo else cutlass.Int32(0)
        if cutlass.const_expr(split_sh):
            if in_r:
                for d in cutlass.range_constexpr(cdim):
                    g_c0[idx * cdim + d] = vo_reg[d] * cute.Float32(SH_C0)
        if has_vo:
            if cutlass.const_expr(need_bv):
                for d in cutlass.range_constexpr(cdim):
                    s_vo[r * cdim + d] = vo_reg[d]
            my_bc = idx // n_gauss
            vx_r = means[idx * 3] + o_cam[my_bc * 3]
            vy_r = means[idx * 3 + 1] + o_cam[my_bc * 3 + 1]
            vz_r = means[idx * 3 + 2] + o_cam[my_bc * 3 + 2]
            n2 = vx_r * vx_r + vy_r * vy_r + vz_r * vz_r
            inv_n = cute.rsqrt(n2) if n2 > cute.Float32(1e-24) else cute.Float32(0.0)
            x = vx_r * inv_n
            y = vy_r * inv_n
            z = vz_r * inv_n
            if cutlass.const_expr(degree >= 2):
                xx = x * x
                yy = y * y
                zz = z * z
                xy = x * y
                yz = y * z
                xz = x * z
                c1 = xx - yy
                s1 = cute.Float32(2.0) * xy
            if cutlass.const_expr(degree >= 3):
                c2 = x * c1 - y * s1
                s2 = x * s1 + y * c1
            if cutlass.const_expr(need_bv):
                bv_b = r * num_bases
                s_bv[bv_b] = cute.Float32(SH_C0)
                s_bv[bv_b + 1] = cute.Float32(-_C1) * y
                s_bv[bv_b + 2] = cute.Float32(_C1) * z
                s_bv[bv_b + 3] = cute.Float32(-_C1) * x
                if cutlass.const_expr(degree >= 2):
                    s_bv[bv_b + 4] = cute.Float32(_C2_0) * xy
                    s_bv[bv_b + 5] = cute.Float32(-_C2_0) * yz
                    s_bv[bv_b + 6] = cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B)
                    s_bv[bv_b + 7] = cute.Float32(-_C2_0) * xz
                    s_bv[bv_b + 8] = cute.Float32(_C2_4) * c1
                if cutlass.const_expr(degree >= 3):
                    s_bv[bv_b + 9] = cute.Float32(_C3_0) * s2
                    s_bv[bv_b + 10] = cute.Float32(_C3_1) * z * s1
                    s_bv[bv_b + 11] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * y
                    s_bv[bv_b + 12] = z * (cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B))
                    s_bv[bv_b + 13] = (cute.Float32(_C3_2A) * zz + cute.Float32(_C3_2B)) * x
                    s_bv[bv_b + 14] = cute.Float32(_C3_1) * z * c1
                    s_bv[bv_b + 15] = cute.Float32(_C3_0) * c2
                if cutlass.const_expr(degree >= 4):
                    c3 = x * c2 - y * s2
                    s3 = x * s2 + y * c2
                    s_bv[bv_b + 16] = cute.Float32(_C4_0) * s3
                    s_bv[bv_b + 17] = cute.Float32(_C4_1) * z * s2
                    s_bv[bv_b + 18] = (cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)) * s1
                    s_bv[bv_b + 19] = z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * y
                    s_bv[bv_b + 20] = cute.Float32(_C4_4A) * zz * (
                        cute.Float32(_C3_3A) * zz - cute.Float32(_C3_3B)
                    ) - cute.Float32(_C4_4B) * (cute.Float32(_C2_2) * zz - cute.Float32(_C2_2B))
                    s_bv[bv_b + 21] = z * (cute.Float32(_C4_3A) * zz + cute.Float32(_C4_3B)) * x
                    s_bv[bv_b + 22] = (cute.Float32(_C4_2A) * zz - cute.Float32(_C4_2B)) * c1
                    s_bv[bv_b + 23] = cute.Float32(_C4_1) * z * c2
                    s_bv[bv_b + 24] = cute.Float32(_C4_0) * c3
        vo_mask = cutlass.Uint32(cute.arch.vote_ballot_sync(has_vo))
        if has_vo:
            rank = cutlass.Int32(cute.arch.popc(vo_mask & cute.arch.lanemask_lt()))
            s_vo_rows[rank] = r
        if tid == 0:
            s_nvo[0] = cutlass.Int32(cute.arch.popc(vo_mask))
    cute.arch.sync_threads()

    n_vo = s_nvo[0]
    if cutlass.const_expr(not need_bv):
        if n_vo != 0:
            base_e = g_base * row_elems
            if (
                cutlass.const_expr(
                    c0.element_type == cutlass.Float32
                    and active_elems == row_elems
                    and row_elems >= 4
                )
                and block_rows == 32
                and n_vo >= 24
            ):
                src_ptr = cN.iterator if cutlass.const_expr(split_sh) else c0.iterator
                block_vecs: cutlass.Constexpr = (32 * row_elems) // 4
                v_i = tid
                while v_i < block_vecs:
                    k0 = v_i * 4
                    x0, x1, x2, x3 = _ld_global_v4_f32_cs(src_ptr + base_e + k0)
                    if cutlass.const_expr(sm_stride == row_elems):
                        s_c[k0] = x0
                        s_c[k0 + 1] = x1
                        s_c[k0 + 2] = x2
                        s_c[k0 + 3] = x3
                    else:
                        r0 = k0 // row_elems
                        c0_k = k0 - r0 * row_elems
                        s_c[r0 * sm_stride + c0_k] = x0
                        c1_raw = c0_k + 1
                        r1 = r0 + 1 if c1_raw >= row_elems else r0
                        c1_k = c1_raw - row_elems if c1_raw >= row_elems else c1_raw
                        s_c[r1 * sm_stride + c1_k] = x1
                        c2_raw = c0_k + 2
                        r2 = r0 + 1 if c2_raw >= row_elems else r0
                        c2_k = c2_raw - row_elems if c2_raw >= row_elems else c2_raw
                        s_c[r2 * sm_stride + c2_k] = x2
                        c3_raw = c0_k + 3
                        r3 = r0 + 1 if c3_raw >= row_elems else r0
                        c3_k = c3_raw - row_elems if c3_raw >= row_elems else c3_raw
                        s_c[r3 * sm_stride + c3_k] = x3
                    v_i += 256
            else:
                total_vo = n_vo * active_elems
                k = tid
                while k < total_vo:
                    vr = k // active_elems
                    col = k - vr * active_elems
                    r_k = s_vo_rows[vr]
                    g_off = base_e + r_k * row_elems + col
                    if cutlass.const_expr(c0.element_type == cutlass.Float32):
                        src_ptr = cN.iterator if cutlass.const_expr(split_sh) else c0.iterator
                        s_c[r_k * sm_stride + col] = cute.arch.load(
                            src_ptr + g_off, cutlass.Float32, cop="cs"
                        )
                    else:
                        s_c[r_k * sm_stride + col] = cute.Float32(
                            cN[g_off] if cutlass.const_expr(split_sh) else c0[g_off]
                        )
                    k += 256
            cute.arch.sync_threads()
    else:
        total_e = block_rows * row_elems
        base_e = g_base * row_elems
        k = tid
        while k < total_e:
            r_k = k // row_elems
            col = k - r_k * row_elems
            if s_has_vo[r_k] != 0 and col < active_elems:
                if cutlass.const_expr(c0.element_type == cutlass.Float32):
                    src_ptr = cN.iterator if cutlass.const_expr(split_sh) else c0.iterator
                    s_c[r_k * sm_stride + col] = cute.arch.load(
                        src_ptr + base_e + k, cutlass.Float32, cop="cs"
                    )
                else:
                    s_c[r_k * sm_stride + col] = cute.Float32(
                        cN[base_e + k] if cutlass.const_expr(split_sh) else c0[base_e + k]
                    )
                band = col // cdim
                d_k = col - band * cdim
                bk = (band + 1) if cutlass.const_expr(split_sh) else band
                dst = g_cN if cutlass.const_expr(split_sh) else g_c0
                dst[base_e + k] = s_vo[r_k * cdim + d_k] * s_bv[r_k * num_bases + bk]
            else:
                dst = g_cN if cutlass.const_expr(split_sh) else g_c0
                dst[base_e + k] = cute.Float32(0.0)
            k += 256
        cute.arch.sync_threads()

    if tid < 32:
        gm_x = cute.Float32(0.0)
        gm_y = cute.Float32(0.0)
        gm_z = cute.Float32(0.0)
        has_dir_grad = False
        if has_vo:
            vb = cute.make_rmem_tensor(num_bases, cutlass.Float32)
            sc_b = r * sm_stride
            for kb in cutlass.range_constexpr(1, num_bases):
                s_vb = cute.Float32(0.0)
                off_k = sc_b + ((kb - 1) if cutlass.const_expr(split_sh) else kb) * cdim
                for d in cutlass.range_constexpr(cdim):
                    s_vb = s_vb + vo_reg[d] * s_c[off_k + d]
                vb[kb] = s_vb

            gx = cute.Float32(0.0)
            gy = cute.Float32(0.0)
            gz = cute.Float32(0.0)
            gy += cute.Float32(-_C1) * vb[1]
            gz += cute.Float32(_C1) * vb[2]
            gx += cute.Float32(-_C1) * vb[3]
            if cutlass.const_expr(degree >= 2):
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

            if n2 > cute.Float32(1e-24):
                dot_gd = gx * x + gy * y + gz * z
                gm_x = (gx - dot_gd * x) * inv_n
                gm_y = (gy - dot_gd * y) * inv_n
                gm_z = (gz - dot_gd * z) * inv_n
                has_dir_grad = True
        if in_r:
            g_means[idx * 3] = gm_x
            g_means[idx * 3 + 1] = gm_y
            g_means[idx * 3 + 2] = gm_z
        if cutlass.const_expr(compute_cam_grad):
            first_bc = g_base // n_gauss
            last_bc = (g_base + block_rows - 1) // n_gauss
            if first_bc == last_bc:
                go_x = _warp_sum(gm_x)
                go_y = _warp_sum(gm_y)
                go_z = _warp_sum(gm_z)
                if tid == 0:
                    ob = first_bc * 3
                    if go_x != 0.0:
                        cute.arch.atomic_add(g_o_cam.iterator + ob, go_x)
                    if go_y != 0.0:
                        cute.arch.atomic_add(g_o_cam.iterator + ob + 1, go_y)
                    if go_z != 0.0:
                        cute.arch.atomic_add(g_o_cam.iterator + ob + 2, go_z)
            elif has_dir_grad:
                ob = my_bc * 3
                cute.arch.atomic_add(g_o_cam.iterator + ob, gm_x)
                cute.arch.atomic_add(g_o_cam.iterator + ob + 1, gm_y)
                cute.arch.atomic_add(g_o_cam.iterator + ob + 2, gm_z)


@cute.jit
def launch_sh_dense_fwd(
    stream: cuda.CUstream,
    means: cute.Tensor,
    o_cam: cute.Tensor,
    c0: cute.Tensor,
    cN: cute.Tensor,
    masks: cute.Tensor,
    out: cute.Tensor,
    *,
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: cutlass.Constexpr,
    degree: cutlass.Constexpr,
    cdim: cutlass.Constexpr,
    coeff_mode: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    mask_is_radii: cutlass.Constexpr,
    visible_only: cutlass.Constexpr,
    direct_coeff_store: cutlass.Constexpr,
    single_cam: cutlass.Constexpr,
    split_sh: cutlass.Constexpr,
    clamp_rgb: cutlass.Constexpr,
):
    if m_count > 0:
        if cutlass.const_expr(
            degree >= 1 and cdim <= 4 and k_stride <= 25 and direct_coeff_store and single_cam
        ):
            _sh_dense_fwd_coalesced_kernel(
                means,
                o_cam,
                c0,
                cN,
                masks,
                out,
                m_count,
                n_gauss,
                k_stride,
                degree,
                cdim,
                has_mask,
                mask_is_radii,
                visible_only,
                split_sh,
                clamp_rgb,
            ).launch(grid=[(m_count + 31) // 32, 1, 1], block=[256, 1, 1], stream=stream)
        else:
            _sh_dense_fwd_kernel(
                means,
                o_cam,
                c0,
                cN,
                masks,
                out,
                m_count,
                n_cams,
                n_gauss,
                k_stride,
                degree,
                cdim,
                coeff_mode,
                has_mask,
                mask_is_radii,
                visible_only,
                split_sh,
                clamp_rgb,
            ).launch(grid=[(m_count + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)


@cute.kernel
def _zero_sh_dense_bwd_kernel(
    g_means: cute.Tensor,
    g_o_cam: cute.Tensor,
    g_c0: cute.Tensor,
    g_cN: cute.Tensor,
    n_means: int,
    n_ocam: int,
    n_c0: int,
    n_cN: int,
    z_means: cutlass.Constexpr,
    z_ocam: cutlass.Constexpr,
    z_c0: cutlass.Constexpr,
    z_cN: cutlass.Constexpr,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    z = cute.Float32(0.0)
    if cutlass.const_expr(z_means):
        _zero_vec4(g_means, n_means, i, z)
    if cutlass.const_expr(z_ocam):
        _zero_vec4(g_o_cam, n_ocam, i, z)
    if cutlass.const_expr(z_c0):
        _zero_vec4(g_c0, n_c0, i, z)
    if cutlass.const_expr(z_cN):
        _zero_vec4(g_cN, n_cN, i, z)


@cute.jit
def launch_sh_dense_bwd(
    stream: cuda.CUstream,
    means: cute.Tensor,
    o_cam: cute.Tensor,
    c0: cute.Tensor,
    cN: cute.Tensor,
    masks: cute.Tensor,
    fwd_out: cute.Tensor,
    v_out: cute.Tensor,
    g_means: cute.Tensor,
    g_o_cam: cute.Tensor,
    g_c0: cute.Tensor,
    g_cN: cute.Tensor,
    *,
    m_count: int,
    bn_elems: int,
    bc_elems: int,
    c0_elems: int,
    cn_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: cutlass.Constexpr,
    degree: cutlass.Constexpr,
    cdim: cutlass.Constexpr,
    coeff_mode: cutlass.Constexpr,
    has_mask: cutlass.Constexpr,
    mask_is_radii: cutlass.Constexpr,
    direct_coeff_store: cutlass.Constexpr,
    single_cam: cutlass.Constexpr,
    split_sh: cutlass.Constexpr,
    clamp_rgb: cutlass.Constexpr,
    skip_shN_grad: cutlass.Constexpr,
    need_means_grad: cutlass.Constexpr,
    zero_direct_means: cutlass.Constexpr,
    zero_direct_c0: cutlass.Constexpr,
    zero_direct_cN: cutlass.Constexpr,
    compute_cam_grad: cutlass.Constexpr,
):
    need_goc: cutlass.Constexpr = degree >= 1 and compute_cam_grad
    if m_count == 0:
        gm_z = bn_elems if cutlass.const_expr(need_means_grad) else 1
        goc_z = bc_elems if cutlass.const_expr(need_goc) else 1
        cn_z = cn_elems if cutlass.const_expr(split_sh and not skip_shN_grad) else 1
        max_n = max(gm_z, goc_z, c0_elems, cn_z)
        n_v4 = (max_n + 3) // 4
        _zero_sh_dense_bwd_kernel(
            g_means, g_o_cam, g_c0, g_cN, gm_z, goc_z, c0_elems, cn_z, True, True, True, True
        ).launch(grid=[(n_v4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
    else:
        use_coalesced_bwd: cutlass.Constexpr = (
            degree >= 1
            and cdim <= 4
            and k_stride <= 25
            and direct_coeff_store
            and single_cam
            and zero_direct_means
            and (zero_direct_c0 or not split_sh)
        )
        full_dst_matches = (
            cn_elems == m_count * k_stride * cdim
            if cutlass.const_expr(split_sh)
            else c0_elems == m_count * k_stride * cdim
        )
        if cutlass.const_expr(use_coalesced_bwd) and full_dst_matches:
            if cutlass.const_expr(need_goc):
                n_v4 = (bc_elems + 3) // 4
                _zero_sh_dense_bwd_kernel(
                    g_means,
                    g_o_cam,
                    g_c0,
                    g_cN,
                    0,
                    bc_elems,
                    0,
                    0,
                    False,
                    True,
                    False,
                    False,
                ).launch(grid=[(n_v4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
            _sh_dense_bwd_coalesced_kernel(
                means,
                o_cam,
                c0,
                cN,
                masks,
                fwd_out,
                v_out,
                g_means,
                g_o_cam,
                g_c0,
                g_cN,
                m_count,
                n_gauss,
                k_stride,
                degree,
                cdim,
                has_mask,
                mask_is_radii,
                split_sh,
                clamp_rgb,
                skip_shN_grad,
                compute_cam_grad,
            ).launch(grid=[(m_count + 31) // 32, 1, 1], block=[256, 1, 1], stream=stream)
        else:
            zm: cutlass.Constexpr = need_means_grad and not zero_direct_means
            zo: cutlass.Constexpr = need_goc
            zc0: cutlass.Constexpr = not zero_direct_c0
            zcn: cutlass.Constexpr = not zero_direct_cN
            if cutlass.const_expr(zm or zo or zc0 or zcn):
                max_n = max(
                    bn_elems if cutlass.const_expr(zm) else 0,
                    bc_elems if cutlass.const_expr(zo) else 0,
                    c0_elems if cutlass.const_expr(zc0) else 0,
                    cn_elems if cutlass.const_expr(zcn) else 0,
                )
                if max_n > 0:
                    n_v4 = (max_n + 3) // 4
                    _zero_sh_dense_bwd_kernel(
                        g_means,
                        g_o_cam,
                        g_c0,
                        g_cN,
                        bn_elems,
                        bc_elems,
                        c0_elems,
                        cn_elems,
                        zm,
                        zo,
                        zc0,
                        zcn,
                    ).launch(grid=[(n_v4 + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
            _sh_dense_bwd_kernel(
                means,
                o_cam,
                c0,
                cN,
                masks,
                fwd_out,
                v_out,
                g_means,
                g_o_cam,
                g_c0,
                g_cN,
                m_count,
                n_cams,
                n_gauss,
                k_stride,
                degree,
                cdim,
                coeff_mode,
                has_mask,
                mask_is_radii,
                direct_coeff_store,
                single_cam,
                split_sh,
                clamp_rgb,
                skip_shN_grad,
                need_means_grad,
                zero_direct_means,
                zero_direct_c0,
                zero_direct_cN,
                compute_cam_grad,
            ).launch(grid=[(m_count + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
