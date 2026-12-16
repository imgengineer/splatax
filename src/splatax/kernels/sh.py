# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""CuTe DSL GPU Spherical Harmonics (degrees 0..4) forward & backward kernels."""

from __future__ import annotations

import functools
import math

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import jax
import jax.numpy as jnp
from cutlass.memory import SmemAllocator
from jax import Array

from .._constants import SH_C0
from ..pallas._vma import vary_outputs, vma_bwd, vma_fwd
from ._common import (
    _C1,
    _C2_0,
    _C2_2,
    _C2_2B,
    _C2_4,
    _C3_0,
    _C3_1,
    _C3_2A,
    _C3_2B,
    _C3_3A,
    _C3_3B,
    _C4_0,
    _C4_1,
    _C4_2A,
    _C4_2B,
    _C4_3A,
    _C4_3B,
    _C4_4A,
    _C4_4B,
    _fns_b32,
    _ld_global_v4_f32_cs,
    _warp_sum,
    _zero_vec4,
)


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


@functools.lru_cache(maxsize=256)
def _get_sh_fwd_call(
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_sh_fwd,
        compile_key=launch_sh_fwd,
        output_shape_dtype=jax.ShapeDtypeStruct((m_count * cdim,), jnp.float32),
        use_static_tensors=True,
        vmap_method="sequential",
        m_count=m_count,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        degree=degree,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
    )


@functools.lru_cache(maxsize=256)
def _get_sh_bwd_call(
    m_count: int,
    c_total_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_sh_bwd,
        compile_key=launch_sh_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((m_count * 3,), jnp.float32),
            jax.ShapeDtypeStruct((max(c_total_elems, 1),), jnp.float32),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        m_count=m_count,
        c_total_elems=c_total_elems,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        degree=degree,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        direct_coeff_store=direct_coeff_store,
    )


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7, 8, 9, 10, 11, 12))
@vary_outputs
def _sh_cute_op(
    d_flat,
    c_flat,
    m_arg,
    m_count: int,
    c_total_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
):
    del c_total_elems, direct_coeff_store
    fwd = _get_sh_fwd_call(m_count, n_cams, n_gauss, k_stride, degree, cdim, coeff_mode, has_mask)
    return fwd(d_flat, c_flat, m_arg)


def _sh_cute_fwd(
    d_flat,
    c_flat,
    m_arg,
    m_count,
    c_total_elems,
    n_cams,
    n_gauss,
    k_stride,
    degree,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
):
    out = _sh_cute_op(
        d_flat,
        c_flat,
        m_arg,
        m_count,
        c_total_elems,
        n_cams,
        n_gauss,
        k_stride,
        degree,
        cdim,
        coeff_mode,
        has_mask,
        direct_coeff_store,
    )
    return out, (d_flat, c_flat, m_arg)


def _sh_cute_bwd(
    m_count,
    c_total_elems,
    n_cams,
    n_gauss,
    k_stride,
    degree,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
    res,
    v_out,
):
    d_flat, c_flat, m_arg = res
    bwd = _get_sh_bwd_call(
        m_count,
        c_total_elems,
        n_cams,
        n_gauss,
        k_stride,
        degree,
        cdim,
        coeff_mode,
        has_mask,
        direct_coeff_store,
    )
    gd, gc = bwd(d_flat, c_flat, m_arg, v_out.astype(jnp.float32).reshape(-1))
    return gd, gc[:c_total_elems].astype(c_flat.dtype), None


_sh_cute_op.defvjp(vma_fwd(_sh_cute_fwd), vma_bwd(_sh_cute_bwd))


# ---------------------------------------------------------------------------
# Fused dense SH kernel: computes normalized view dirs in registers (zero
# [B, C, N, 3] intermediate) and supports zero-copy split (sh0, shN) + clamp_rgb.
# ---------------------------------------------------------------------------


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


@functools.lru_cache(maxsize=256)
def _get_sh_dense_fwd_call(
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    mask_is_radii: bool,
    visible_only: bool,
    direct_coeff_store: bool,
    single_cam: bool,
    split_sh: bool,
    clamp_rgb: bool,
):
    from cutlass.jax import cutlass_call

    return cutlass_call(
        launch_sh_dense_fwd,
        compile_key=launch_sh_dense_fwd,
        output_shape_dtype=jax.ShapeDtypeStruct((m_count * cdim,), jnp.float32),
        use_static_tensors=True,
        vmap_method="sequential",
        m_count=m_count,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        degree=degree,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        mask_is_radii=mask_is_radii,
        visible_only=visible_only,
        direct_coeff_store=direct_coeff_store,
        single_cam=single_cam,
        split_sh=split_sh,
        clamp_rgb=clamp_rgb,
    )


@functools.lru_cache(maxsize=256)
def _get_sh_dense_bwd_call(
    m_count: int,
    bn_elems: int,
    bc_elems: int,
    c0_elems: int,
    cn_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    mask_is_radii: bool,
    direct_coeff_store: bool,
    single_cam: bool,
    split_sh: bool,
    clamp_rgb: bool,
    skip_shN_grad: bool,
    compute_cam_grad: bool,
):
    from cutlass.jax import cutlass_call

    need_means_grad = degree >= 1
    goc_elems = bc_elems if (degree >= 1 and compute_cam_grad) else 1
    return cutlass_call(
        launch_sh_dense_bwd,
        compile_key=launch_sh_dense_bwd,
        output_shape_dtype=(
            jax.ShapeDtypeStruct((bn_elems if need_means_grad else 1,), jnp.float32),
            jax.ShapeDtypeStruct((goc_elems,), jnp.float32),
            jax.ShapeDtypeStruct((c0_elems,), jnp.float32),
            jax.ShapeDtypeStruct(
                (cn_elems if (split_sh and not skip_shN_grad) else 1,), jnp.float32
            ),
        ),
        use_static_tensors=True,
        vmap_method="sequential",
        m_count=m_count,
        bn_elems=bn_elems,
        bc_elems=bc_elems,
        c0_elems=c0_elems,
        cn_elems=cn_elems,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        degree=degree,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        mask_is_radii=mask_is_radii,
        direct_coeff_store=direct_coeff_store,
        single_cam=single_cam,
        split_sh=split_sh,
        clamp_rgb=clamp_rgb,
        skip_shN_grad=skip_shN_grad,
        need_means_grad=need_means_grad,
        zero_direct_means=bool(
            need_means_grad and single_cam and m_count > 0 and bn_elems == m_count * 3
        ),
        zero_direct_c0=bool(
            direct_coeff_store and split_sh and m_count > 0 and c0_elems == m_count * cdim
        ),
        zero_direct_cN=bool((not split_sh) or skip_shN_grad),
        compute_cam_grad=compute_cam_grad,
    )


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(5, 26)),
)
@vary_outputs
def _sh_dense_cute_op(
    m_flat,
    ocam_flat,
    c0_flat,
    cn_flat,
    m_arg,
    m_count: int,
    bn_elems: int,
    bc_elems: int,
    c0_elems: int,
    cn_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    degree: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    mask_is_radii: bool,
    visible_only: bool,
    direct_coeff_store: bool,
    single_cam: bool,
    split_sh: bool,
    clamp_rgb: bool,
    skip_shN_grad: bool,
    compute_cam_grad: bool,
    defer_bwd: bool,
):
    del (
        bn_elems,
        bc_elems,
        c0_elems,
        cn_elems,
        skip_shN_grad,
        compute_cam_grad,
        defer_bwd,
    )
    fwd = _get_sh_dense_fwd_call(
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
        direct_coeff_store,
        single_cam,
        split_sh,
        clamp_rgb,
    )
    return fwd(m_flat, ocam_flat, c0_flat, cn_flat, m_arg)


def _sh_dense_cute_fwd(
    m_flat,
    ocam_flat,
    c0_flat,
    cn_flat,
    m_arg,
    m_count,
    bn_elems,
    bc_elems,
    c0_elems,
    cn_elems,
    n_cams,
    n_gauss,
    k_stride,
    degree,
    cdim,
    coeff_mode,
    has_mask,
    mask_is_radii,
    visible_only,
    direct_coeff_store,
    single_cam,
    split_sh,
    clamp_rgb,
    skip_shN_grad,
    compute_cam_grad,
    defer_bwd,
):
    out = _sh_dense_cute_op(
        m_flat,
        ocam_flat,
        c0_flat,
        cn_flat,
        m_arg,
        m_count,
        bn_elems,
        bc_elems,
        c0_elems,
        cn_elems,
        n_cams,
        n_gauss,
        k_stride,
        degree,
        cdim,
        coeff_mode,
        has_mask,
        mask_is_radii,
        visible_only,
        direct_coeff_store,
        single_cam,
        split_sh,
        clamp_rgb,
        skip_shN_grad,
        compute_cam_grad,
        defer_bwd,
    )
    saved_out = out if clamp_rgb else jnp.zeros((1,), dtype=jnp.float32)
    return out, (m_flat, ocam_flat, c0_flat, cn_flat, m_arg, saved_out)


def _sh_dense_cute_bwd(
    m_count,
    bn_elems,
    bc_elems,
    c0_elems,
    cn_elems,
    n_cams,
    n_gauss,
    k_stride,
    degree,
    cdim,
    coeff_mode,
    has_mask,
    mask_is_radii,
    visible_only,
    direct_coeff_store,
    single_cam,
    split_sh,
    clamp_rgb,
    skip_shN_grad,
    compute_cam_grad,
    defer_bwd,
    res,
    v_out,
):
    del visible_only
    m_flat, ocam_flat, c0_flat, cn_flat, m_arg, saved_out = res
    if defer_bwd:
        # The caller does the backward pass itself (the trainer's fused tail kernel, which loads
        # the coefficients anyway). It gets dL/dcolors in the place of the sh0 gradient.
        return None, None, v_out.astype(c0_flat.dtype).reshape(c0_flat.shape), None, None
    bwd = _get_sh_dense_bwd_call(
        m_count,
        bn_elems,
        bc_elems,
        c0_elems,
        cn_elems,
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
        compute_cam_grad,
    )
    gm, go, gc0, gcn = bwd(
        m_flat,
        ocam_flat,
        c0_flat,
        cn_flat,
        m_arg,
        saved_out,
        v_out.astype(jnp.float32).reshape(-1),
    )
    gm_ret = gm if degree >= 1 else jnp.zeros_like(m_flat)
    go_ret = go if (degree >= 1 and compute_cam_grad) else jnp.zeros_like(ocam_flat)
    gcn_ret = (
        gcn.astype(cn_flat.dtype) if (split_sh and not skip_shN_grad) else jnp.zeros_like(cn_flat)
    )
    return gm_ret, go_ret, gc0.astype(c0_flat.dtype), gcn_ret, None


_sh_dense_cute_op.defvjp(vma_fwd(_sh_dense_cute_fwd), vma_bwd(_sh_dense_cute_bwd))


def _compute_o_cam(viewmats: Array, viewmats_rs: Array | None = None) -> Array:
    p = jax.lax.Precision.HIGHEST
    R0 = viewmats[..., :3, :3]
    t0 = viewmats[..., :3, 3]
    o_cam = jnp.einsum("...ji,...j->...i", R0, t0, precision=p)
    if viewmats_rs is not None:
        R1 = viewmats_rs[..., :3, :3]
        t1 = viewmats_rs[..., :3, 3]
        o_cam = 0.5 * (o_cam + jnp.einsum("...ji,...j->...i", R1, t1, precision=p))
    return o_cam


def spherical_harmonics_cute(
    degrees_to_use: int,
    means: Array,
    viewmats: Array,
    coeffs: Array | tuple[Array, Array],
    masks: Array | None = None,
    batch_ids: Array | None = None,
    camera_ids: Array | None = None,
    gaussian_ids: Array | None = None,
    viewmats_rs: Array | None = None,
    *,
    clamp_rgb: bool = False,
    skip_shN_grad: bool = False,
    compute_cam_grad: bool = True,
    defer_bwd: bool = False,
    visible_only: bool = False,
    radii_mask: Array | None = None,
) -> Array:
    """CuTe GPU Spherical Harmonics evaluation with fused view-dir & optional split (sh0, shN).

    ``defer_bwd`` is for a caller that does the backward pass itself: the gradient w.r.t. ``sh0``
    is then ``dL/dcolors`` as it arrives (no clamp mask, no SH factor), and the gradients w.r.t.
    the means, the cameras and ``shN`` are zero. Only for split float32 coefficients of one camera.
    """
    from .._impl.sh import _sh_view_dirs

    if not 0 <= degrees_to_use <= 4:
        raise ValueError(f"degrees_to_use must be in [0, 4], got {degrees_to_use}")
    num_bases = (degrees_to_use + 1) ** 2
    is_split = isinstance(coeffs, tuple)

    # Fused dense path: computes normalized view directions in registers (zero [B, C, N, 3] temp)
    if gaussian_ids is None and means.shape[:-2] == viewmats.shape[:-3]:
        batch_shape = means.shape[:-2]
        n_cams = int(viewmats.shape[-3])
        n_gauss = int(means.shape[-2])
        out_batch_shape = (*batch_shape, n_cams, n_gauss)
        m_count = int(math.prod(out_batch_shape)) if out_batch_shape else 1

        if is_split:
            sh0, shN = coeffs
            cdim = int(sh0.shape[-1])
            k_n = int(shN.shape[-2])
            if 1 + k_n < num_bases:
                raise ValueError(
                    f"split coeffs need at least {num_bases} bases for degree {degrees_to_use}, "
                    f"got {1 + k_n}"
                )
            k_stride = max(k_n, 1)
        else:
            cdim = int(coeffs.shape[-1])
            if coeffs.shape[-2] < num_bases:
                raise ValueError(
                    f"coeffs needs at least {num_bases} bases for degree {degrees_to_use}, "
                    f"got {coeffs.shape[-2]}"
                )
            k_stride = int(coeffs.shape[-2])

        if m_count == 0:
            return jnp.zeros((*out_batch_shape, cdim), dtype=jnp.float32)

        c_lead = coeffs[0].shape[:-2] if is_split else coeffs.shape[:-2]
        batch_shape_m = means.shape[:-2]
        coeff_mode: int | None = None
        if c_lead == out_batch_shape:
            coeff_mode = 0
        elif c_lead == (*batch_shape_m, n_gauss) or (
            len(c_lead) == len(out_batch_shape)
            and c_lead[:-2] == batch_shape_m
            and c_lead[-2] == 1
            and c_lead[-1] == n_gauss
        ):
            coeff_mode = 1
        elif c_lead == (n_gauss,) or (
            len(c_lead) >= 1 and all(d == 1 for d in c_lead[:-1]) and c_lead[-1] == n_gauss
        ):
            coeff_mode = 2
        if coeff_mode is not None:
            use_radii_mask = radii_mask is not None and tuple(radii_mask.shape) == (
                *out_batch_shape,
                2,
            )
            has_mask = use_radii_mask or (masks is not None)
            if use_radii_mask:
                assert radii_mask is not None
                mask_arg = radii_mask.astype(jnp.int32).reshape(-1)
            elif masks is not None:
                mask_arg = jnp.broadcast_to(masks, out_batch_shape).astype(jnp.int8).reshape(-1)
            else:
                mask_arg = jnp.zeros((1,), dtype=jnp.int8)
            direct_coeff_store = (
                coeff_mode == 0
                or (coeff_mode == 1 and n_cams == 1)
                or (coeff_mode == 2 and m_count == n_gauss)
            )
            vm_o = viewmats if compute_cam_grad else jax.lax.stop_gradient(viewmats)
            vm_rs_o = (
                viewmats_rs
                if (viewmats_rs is None or compute_cam_grad)
                else jax.lax.stop_gradient(viewmats_rs)
            )
            o_cam = _compute_o_cam(vm_o, vm_rs_o)
            m_flat = means.astype(jnp.float32).reshape(-1)
            ocam_flat = o_cam.astype(jnp.float32).reshape(-1)
            if is_split:
                sh0, shN = coeffs
                c_dtype = (
                    sh0.dtype
                    if sh0.dtype == shN.dtype
                    and sh0.dtype in (jnp.float32, jnp.float16, jnp.bfloat16)
                    else jnp.float32
                )
                c0_flat = sh0.astype(c_dtype).reshape(-1)
                cn_flat = (
                    shN.astype(c_dtype).reshape(-1)
                    if shN.size > 0
                    else jnp.zeros((1,), dtype=c_dtype)
                )
                c0_elems = max(int(c0_flat.size), 1)
                cn_elems = max(int(cn_flat.size), 1)
            else:
                c_dtype = (
                    coeffs.dtype
                    if coeffs.dtype in (jnp.float32, jnp.float16, jnp.bfloat16)
                    else jnp.float32
                )
                c0_flat = coeffs.astype(c_dtype).reshape(-1)
                cn_flat = jnp.zeros((1,), dtype=c_dtype)
                c0_elems = max(int(c0_flat.size), 1)
                cn_elems = 1
            if defer_bwd and not (
                is_split
                and c_dtype == jnp.float32
                and n_cams == 1
                and direct_coeff_store
                and int(c0_flat.size) == m_count * cdim
            ):
                raise ValueError(
                    "defer_bwd needs split float32 coefficients (sh0, shN) of a single camera"
                )

            out_flat = _sh_dense_cute_op(
                m_flat,
                ocam_flat,
                c0_flat,
                cn_flat,
                mask_arg,
                m_count,
                max(int(m_flat.size), 1),
                max(int(ocam_flat.size), 1),
                c0_elems,
                cn_elems,
                n_cams,
                n_gauss,
                k_stride,
                degrees_to_use,
                cdim,
                coeff_mode,
                has_mask,
                use_radii_mask,
                bool(visible_only and has_mask),
                direct_coeff_store,
                n_cams == 1,
                is_split,
                clamp_rgb,
                bool(skip_shN_grad and is_split),
                bool(compute_cam_grad),
                bool(defer_bwd),
            )
            return out_flat.reshape(*out_batch_shape, cdim)

    # Packed / broadcast fallback path
    if defer_bwd:
        raise ValueError("defer_bwd is not supported for packed or broadcast inputs")
    vm_d = viewmats if compute_cam_grad else jax.lax.stop_gradient(viewmats)
    vm_rs_d = (
        viewmats_rs
        if (viewmats_rs is None or compute_cam_grad)
        else jax.lax.stop_gradient(viewmats_rs)
    )
    if is_split:
        shN_in = jax.lax.stop_gradient(coeffs[1]) if skip_shN_grad else coeffs[1]
        coeffs_arr = jnp.concatenate([coeffs[0], shN_in], axis=-2)
    else:
        coeffs_arr = coeffs
    if coeffs_arr.shape[-2] < num_bases:
        raise ValueError(
            f"coeffs needs at least {num_bases} bases for degree {degrees_to_use}, "
            f"got {coeffs_arr.shape[-2]}"
        )

    dirs = _sh_view_dirs(means, vm_d, vm_rs_d, batch_ids, camera_ids, gaussian_ids)
    out_batch_shape = dirs.shape[:-1]
    m_count = int(math.prod(out_batch_shape)) if out_batch_shape else 1
    k_stride = int(coeffs_arr.shape[-2])
    cdim = int(coeffs_arr.shape[-1])

    if gaussian_ids is not None:
        coeff_mode = 0
        n_cams = 1
        n_gauss = m_count
    else:
        n_cams = int(viewmats.shape[-3])
        n_gauss = int(means.shape[-2])
        if coeffs_arr.ndim == 3 and dirs.ndim >= 4:
            coeff_mode = 2
        elif coeffs_arr.ndim == dirs.ndim:
            coeff_mode = 1
        else:
            coeff_mode = 0

    if m_count == 0:
        return jnp.zeros((*out_batch_shape, cdim), dtype=jnp.float32)

    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else jnp.broadcast_to(masks, out_batch_shape).astype(jnp.int8).reshape(-1)
    )
    c_total_elems = int(coeffs_arr.size)
    direct_coeff_store = (
        coeff_mode == 0
        or (coeff_mode == 1 and n_cams == 1)
        or (coeff_mode == 2 and m_count == n_gauss)
    )

    c_dtype = (
        coeffs_arr.dtype
        if coeffs_arr.dtype in (jnp.float32, jnp.float16, jnp.bfloat16)
        else jnp.float32
    )
    out_flat = _sh_cute_op(
        dirs.astype(jnp.float32).reshape(-1),
        coeffs_arr.astype(c_dtype).reshape(-1),
        mask_arg,
        m_count,
        c_total_elems,
        n_cams,
        n_gauss,
        k_stride,
        degrees_to_use,
        cdim,
        coeff_mode,
        has_mask,
        direct_coeff_store,
    )
    out = out_flat.reshape(*out_batch_shape, cdim)
    return jnp.maximum(out + 0.5, 0.0) if clamp_rgb else out


__all__ = ["spherical_harmonics_cute"]
