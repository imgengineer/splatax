# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU Spherical Harmonics (degrees 0..4) forward & analytical backward kernels."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.pallas import cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, llvm, math as math_d, memref as memref_d, scf

from .._constants import (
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
from .._math import _fixed_order_sum, _take_fixed_order
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _emit_atomic_add_elem,
    _is_blackwell,
    _is_hopper_or_newer,
    _memref_ptr,
    _mlir_nvfp4_shn_dot,
    _ptx_cp_async_4_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ld_global_bf16_as_f32,
    _ptx_ld_global_cs_f32,
    _ptx_ld_global_v2_i32,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v8_f32,
    _ptx_ld_shared_f32,
    _ptx_mbar_wait_parity,
    _ptx_popc,
    _ptx_rsqrt_approx,
    _ptx_st_global_cs_f32,
    _ptx_st_global_cs_v4_f32,
    _ptx_st_shared_f32,
    _ptx_st_shared_v4_f32,
    _ptx_tma_1d_load_2buf,
    _ptx_vote_ballot,
    _shfl_bfly,
    _smem_addr_u32,
    _smem_base_u32,
    mgpu_any_cta,
    mgpu_arange,
    mgpu_atomic_add,
    mgpu_call,
    mgpu_full,
    mgpu_load,
    mgpu_program_id,
    mgpu_store,
    mgpu_zero_buffers,
    mgpu_zeros,
)
from ._vma import vary_outputs, vma_bwd, vma_fwd


def _sh_bases_and_derivs(x, y, z, deg: int):
    """Return tuple of SH basis values (len (deg+1)^2) and optionally derivatives."""
    xx = x * x
    yy = y * y
    zz = z * z
    xy = x * y
    yz = y * z
    xz = x * z
    z0 = jnp.zeros_like(x)
    b = [jnp.full_like(x, jnp.float32(SH_C0))]
    dbx = [z0]
    dby = [z0]
    dbz = [z0]
    if deg >= 1:
        c1 = jnp.float32(_C1)
        mc1 = jnp.float32(-_C1)
        b.extend([mc1 * y, c1 * z, mc1 * x])
        dbx.extend([z0, z0, jnp.full_like(x, mc1)])
        dby.extend([jnp.full_like(x, mc1), z0, z0])
        dbz.extend([z0, jnp.full_like(x, c1), z0])
    if deg >= 2:
        c20 = jnp.float32(_C2_0)
        mc20 = jnp.float32(-_C2_0)
        c22 = jnp.float32(_C2_2)
        c22b = jnp.float32(_C2_2B)
        c24 = jnp.float32(_C2_4)
        b.extend(
            [
                c20 * xy,
                mc20 * yz,
                c22 * zz - c22b,
                mc20 * xz,
                c24 * (xx - yy),
            ]
        )
        dbx.extend([c20 * y, z0, z0, mc20 * z, jnp.float32(2.0 * _C2_4) * x])
        dby.extend([c20 * x, mc20 * z, z0, z0, jnp.float32(-2.0 * _C2_4) * y])
        dbz.extend([z0, mc20 * y, jnp.float32(2.0 * _C2_2) * z, mc20 * x, z0])
    if deg >= 3:
        c30 = jnp.float32(_C3_0)
        c31 = jnp.float32(_C3_1)
        c32a = jnp.float32(_C3_2A)
        c32b = jnp.float32(_C3_2B)
        c33a = jnp.float32(_C3_3A)
        c33b = jnp.float32(_C3_3B)
        b.extend(
            [
                c30 * y * (jnp.float32(3.0) * xx - yy),
                jnp.float32(2.0 * _C3_1) * xy * z,
                y * (c32a * zz + c32b),
                z * (c33a * zz - c33b),
                x * (c32a * zz + c32b),
                c31 * z * (xx - yy),
                c30 * x * (xx - jnp.float32(3.0) * yy),
            ]
        )
        dbx.extend(
            [
                jnp.float32(6.0 * _C3_0) * xy,
                jnp.float32(2.0 * _C3_1) * yz,
                z0,
                z0,
                c32a * zz + c32b,
                jnp.float32(2.0 * _C3_1) * xz,
                jnp.float32(3.0 * _C3_0) * (xx - yy),
            ]
        )
        dby.extend(
            [
                jnp.float32(3.0 * _C3_0) * (xx - yy),
                jnp.float32(2.0 * _C3_1) * xz,
                c32a * zz + c32b,
                z0,
                z0,
                jnp.float32(-2.0 * _C3_1) * yz,
                jnp.float32(-6.0 * _C3_0) * xy,
            ]
        )
        dbz.extend(
            [
                z0,
                jnp.float32(2.0 * _C3_1) * xy,
                jnp.float32(2.0 * _C3_2A) * yz,
                jnp.float32(3.0 * _C3_3A) * zz - c33b,
                jnp.float32(2.0 * _C3_2A) * xz,
                c31 * (xx - yy),
                z0,
            ]
        )
    if deg >= 4:
        c40 = jnp.float32(_C4_0)
        c41 = jnp.float32(_C4_1)
        c42a = jnp.float32(_C4_2A)
        c42b = jnp.float32(_C4_2B)
        c43a = jnp.float32(_C4_3A)
        c43b = jnp.float32(_C4_3B)
        f4 = jnp.float32(4.0)
        f3 = jnp.float32(3.0)
        f2 = jnp.float32(2.0)
        # Exact b[20] = c44a * z^2 * (c33a * z^2 - c33b) - c44b * (c22 * z^2 - c22b)
        p4_a = jnp.float32(_C4_4A * _C3_3A)
        p4_b = jnp.float32(-(_C4_4A * _C3_3B + _C4_4B * _C2_2))
        p4_c = jnp.float32(_C4_4B * _C2_2B)
        q42 = c42a * zz - c42b
        q43 = c43a * zz + c43b
        dq43 = f3 * c43a * zz + c43b
        b.extend(
            [
                f4 * c40 * xy * (xx - yy),
                c41 * yz * (f3 * xx - yy),
                f2 * xy * q42,
                yz * q43,
                p4_a * zz * zz + p4_b * zz + p4_c,
                xz * q43,
                (xx - yy) * q42,
                c41 * xz * (xx - f3 * yy),
                c40 * (xx * (xx - f3 * yy) - yy * (f3 * xx - yy)),
            ]
        )
        dbx.extend(
            [
                f4 * c40 * y * (f3 * xx - yy),
                jnp.float32(6.0 * _C4_1) * xy * z,
                f2 * y * q42,
                z0,
                z0,
                z * q43,
                f2 * x * q42,
                f3 * c41 * z * (xx - yy),
                f4 * c40 * x * (xx - f3 * yy),
            ]
        )
        dby.extend(
            [
                f4 * c40 * x * (xx - f3 * yy),
                f3 * c41 * z * (xx - yy),
                f2 * x * q42,
                z * q43,
                z0,
                z0,
                jnp.float32(-2.0) * y * q42,
                jnp.float32(-6.0 * _C4_1) * xy * z,
                f4 * c40 * y * (yy - f3 * xx),
            ]
        )
        dbz.extend(
            [
                z0,
                c41 * y * (f3 * xx - yy),
                f4 * c42a * xy * z,
                y * dq43,
                f4 * p4_a * zz * z + f2 * p4_b * z,
                x * dq43,
                f2 * c42a * z * (xx - yy),
                c41 * x * (xx - f3 * yy),
                z0,
            ]
        )
    return b, dbx, dby, dbz


def _mlir_sh_bases_eval(x: ir.Value, y: ir.Value, z: ir.Value, deg: int) -> list[ir.Value]:
    """Evaluate SH basis functions (len ``(deg+1)^2``) for scalar MLIR ``f32`` unit direction."""
    f32 = ir.F32Type.get()

    def c(v: float) -> ir.Value:
        return arith.constant(f32, float(v))

    b: list[ir.Value] = [c(SH_C0)]
    if deg >= 1:
        b.extend([arith.mulf(c(-_C1), y), arith.mulf(c(_C1), z), arith.mulf(c(-_C1), x)])
    if deg >= 2:
        xx, yy, zz = arith.mulf(x, x), arith.mulf(y, y), arith.mulf(z, z)
        xy, yz, xz = arith.mulf(x, y), arith.mulf(y, z), arith.mulf(x, z)
        xmy = arith.subf(xx, yy)
        b.extend(
            [
                arith.mulf(c(_C2_0), xy),
                arith.mulf(c(-_C2_0), yz),
                math_d.fma(c(_C2_2), zz, c(-_C2_2B)),
                arith.mulf(c(-_C2_0), xz),
                arith.mulf(c(_C2_4), xmy),
            ]
        )
    if deg >= 3:
        c3 = c(3.0)
        q32 = math_d.fma(c(_C3_2A), zz, c(_C3_2B))
        b.extend(
            [
                arith.mulf(arith.mulf(c(_C3_0), y), math_d.fma(c3, xx, arith.negf(yy))),
                arith.mulf(arith.mulf(c(2.0 * _C3_1), xy), z),
                arith.mulf(y, q32),
                arith.mulf(z, math_d.fma(c(_C3_3A), zz, c(-_C3_3B))),
                arith.mulf(x, q32),
                arith.mulf(arith.mulf(c(_C3_1), z), xmy),
                arith.mulf(arith.mulf(c(_C3_0), x), math_d.fma(c(-3.0), yy, xx)),
            ]
        )
    if deg >= 4:
        f2 = c(2.0)
        f3 = c(3.0)
        p4_a = c(_C4_4A * _C3_3A)
        p4_b = c(-(_C4_4A * _C3_3B + _C4_4B * _C2_2))
        p4_c = c(_C4_4B * _C2_2B)
        q42 = math_d.fma(c(_C4_2A), zz, c(-_C4_2B))
        q43 = math_d.fma(c(_C4_3A), zz, c(_C4_3B))
        t3xx_yy = math_d.fma(f3, xx, arith.negf(yy))
        txx_3yy = math_d.fma(c(-3.0), yy, xx)
        b.extend(
            [
                arith.mulf(arith.mulf(c(4.0 * _C4_0), xy), xmy),
                arith.mulf(arith.mulf(c(_C4_1), yz), t3xx_yy),
                arith.mulf(arith.mulf(f2, xy), q42),
                arith.mulf(yz, q43),
                math_d.fma(math_d.fma(p4_a, zz, p4_b), zz, p4_c),
                arith.mulf(xz, q43),
                arith.mulf(xmy, q42),
                arith.mulf(arith.mulf(c(_C4_1), xz), txx_3yy),
                arith.mulf(
                    c(_C4_0),
                    arith.subf(arith.mulf(xx, txx_3yy), arith.mulf(yy, t3xx_yy)),
                ),
            ]
        )
    return b


def _mlir_sh_deriv_accum(
    x: ir.Value,
    y: ir.Value,
    z: ir.Value,
    vc_sums: list[ir.Value],
    deg: int,
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """Accumulate ``(vgx, vgy, vgz)`` from per-band dot products ``vc_sums[1..num_bases-1]``."""
    f32 = ir.F32Type.get()

    def c(v: float) -> ir.Value:
        return arith.constant(f32, float(v))

    # deg >= 1: bands 1, 2, 3
    vgx = arith.mulf(c(-_C1), vc_sums[3])
    vgy = arith.mulf(c(-_C1), vc_sums[1])
    vgz = arith.mulf(c(_C1), vc_sums[2])
    if deg >= 2:
        xx, yy, zz = arith.mulf(x, x), arith.mulf(y, y), arith.mulf(z, z)
        xy, yz, xz = arith.mulf(x, y), arith.mulf(y, z), arith.mulf(x, z)
        xmy = arith.subf(xx, yy)
        c20, mc20 = c(_C2_0), c(-_C2_0)
        # band 4: c20 * xy
        vgx = math_d.fma(arith.mulf(c20, y), vc_sums[4], vgx)
        vgy = math_d.fma(arith.mulf(c20, x), vc_sums[4], vgy)
        # band 5: -c20 * yz
        vgy = math_d.fma(arith.mulf(mc20, z), vc_sums[5], vgy)
        vgz = math_d.fma(arith.mulf(mc20, y), vc_sums[5], vgz)
        # band 6: c22 * zz - c22b
        vgz = math_d.fma(arith.mulf(c(2.0 * _C2_2), z), vc_sums[6], vgz)
        # band 7: -c20 * xz
        vgx = math_d.fma(arith.mulf(mc20, z), vc_sums[7], vgx)
        vgz = math_d.fma(arith.mulf(mc20, x), vc_sums[7], vgz)
        # band 8: c24 * (xx - yy)
        vgx = math_d.fma(arith.mulf(c(2.0 * _C2_4), x), vc_sums[8], vgx)
        vgy = math_d.fma(arith.mulf(c(-2.0 * _C2_4), y), vc_sums[8], vgy)
    if deg >= 3:
        c30_3 = c(3.0 * _C3_0)
        c30_6 = c(6.0 * _C3_0)
        c31_2 = c(2.0 * _C3_1)
        q32 = math_d.fma(c(_C3_2A), zz, c(_C3_2B))
        # band 9
        vgx = math_d.fma(arith.mulf(c30_6, xy), vc_sums[9], vgx)
        vgy = math_d.fma(arith.mulf(c30_3, xmy), vc_sums[9], vgy)
        # band 10
        vgx = math_d.fma(arith.mulf(c31_2, yz), vc_sums[10], vgx)
        vgy = math_d.fma(arith.mulf(c31_2, xz), vc_sums[10], vgy)
        vgz = math_d.fma(arith.mulf(c31_2, xy), vc_sums[10], vgz)
        # band 11
        vgy = math_d.fma(q32, vc_sums[11], vgy)
        vgz = math_d.fma(arith.mulf(c(2.0 * _C3_2A), yz), vc_sums[11], vgz)
        # band 12
        vgz = math_d.fma(math_d.fma(c(3.0 * _C3_3A), zz, c(-_C3_3B)), vc_sums[12], vgz)
        # band 13
        vgx = math_d.fma(q32, vc_sums[13], vgx)
        vgz = math_d.fma(arith.mulf(c(2.0 * _C3_2A), xz), vc_sums[13], vgz)
        # band 14
        vgx = math_d.fma(arith.mulf(c31_2, xz), vc_sums[14], vgx)
        vgy = math_d.fma(arith.mulf(c(-2.0 * _C3_1), yz), vc_sums[14], vgy)
        vgz = math_d.fma(arith.mulf(c(_C3_1), xmy), vc_sums[14], vgz)
        # band 15
        vgx = math_d.fma(arith.mulf(c30_3, xmy), vc_sums[15], vgx)
        vgy = math_d.fma(arith.mulf(c(-6.0 * _C3_0), xy), vc_sums[15], vgy)
    if deg >= 4:
        f2 = c(2.0)
        f3 = c(3.0)
        p4_a = c(_C4_4A * _C3_3A)
        p4_b = c(-(_C4_4A * _C3_3B + _C4_4B * _C2_2))
        q42 = math_d.fma(c(_C4_2A), zz, c(-_C4_2B))
        q43 = math_d.fma(c(_C4_3A), zz, c(_C4_3B))
        dq43 = math_d.fma(c(3.0 * _C4_3A), zz, c(_C4_3B))
        t3xx_yy = math_d.fma(f3, xx, arith.negf(yy))
        txx_3yy = math_d.fma(c(-3.0), yy, xx)
        tyy_3xx = math_d.fma(c(-3.0), xx, yy)
        # band 16
        vgx = math_d.fma(arith.mulf(arith.mulf(c(4.0 * _C4_0), y), t3xx_yy), vc_sums[16], vgx)
        vgy = math_d.fma(arith.mulf(arith.mulf(c(4.0 * _C4_0), x), txx_3yy), vc_sums[16], vgy)
        # band 17
        vgx = math_d.fma(arith.mulf(arith.mulf(c(6.0 * _C4_1), xy), z), vc_sums[17], vgx)
        vgy = math_d.fma(arith.mulf(arith.mulf(c(3.0 * _C4_1), z), xmy), vc_sums[17], vgy)
        vgz = math_d.fma(arith.mulf(arith.mulf(c(_C4_1), y), t3xx_yy), vc_sums[17], vgz)
        # band 18
        vgx = math_d.fma(arith.mulf(arith.mulf(f2, y), q42), vc_sums[18], vgx)
        vgy = math_d.fma(arith.mulf(arith.mulf(f2, x), q42), vc_sums[18], vgy)
        vgz = math_d.fma(arith.mulf(arith.mulf(c(4.0 * _C4_2A), xy), z), vc_sums[18], vgz)
        # band 19
        vgy = math_d.fma(arith.mulf(z, q43), vc_sums[19], vgy)
        vgz = math_d.fma(arith.mulf(y, dq43), vc_sums[19], vgz)
        # band 20
        vgz = math_d.fma(
            math_d.fma(
                arith.mulf(c(4.0), p4_a), arith.mulf(zz, z), arith.mulf(arith.mulf(f2, p4_b), z)
            ),
            vc_sums[20],
            vgz,
        )
        # band 21
        vgx = math_d.fma(arith.mulf(z, q43), vc_sums[21], vgx)
        vgz = math_d.fma(arith.mulf(x, dq43), vc_sums[21], vgz)
        # band 22
        vgx = math_d.fma(arith.mulf(arith.mulf(f2, x), q42), vc_sums[22], vgx)
        vgy = math_d.fma(arith.mulf(arith.mulf(c(-2.0), y), q42), vc_sums[22], vgy)
        vgz = math_d.fma(arith.mulf(arith.mulf(c(2.0 * _C4_2A), z), xmy), vc_sums[22], vgz)
        # band 23
        vgx = math_d.fma(arith.mulf(arith.mulf(c(3.0 * _C4_1), z), xmy), vc_sums[23], vgx)
        vgy = math_d.fma(arith.mulf(arith.mulf(c(-6.0 * _C4_1), xy), z), vc_sums[23], vgy)
        vgz = math_d.fma(arith.mulf(arith.mulf(c(_C4_1), x), txx_3yy), vc_sums[23], vgz)
        # band 24
        vgx = math_d.fma(arith.mulf(arith.mulf(c(4.0 * _C4_0), x), txx_3yy), vc_sums[24], vgx)
        vgy = math_d.fma(arith.mulf(arith.mulf(c(4.0 * _C4_0), y), tyy_3xx), vc_sums[24], vgy)
    return vgx, vgy, vgz


def _mlir_load_ocam(
    ocr: ir.Value, bc_r: ir.Value, inline_vm: bool
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """Load camera center ``o_cam`` either directly (stride 3) or as ``-R^T @ t`` from ``viewmats``."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    if not inline_vm:
        oc_b = arith.index_cast(idx_ty, arith.muli(bc_r, arith.constant(i32, 3)))
        return (
            memref_d.load(ocr, [oc_b]),
            memref_d.load(ocr, [arith.addi(oc_b, arith.constant(idx_ty, 1))]),
            memref_d.load(ocr, [arith.addi(oc_b, arith.constant(idx_ty, 2))]),
        )
    vb = arith.index_cast(idx_ty, arith.shli(bc_r, arith.constant(i32, 4)))

    def _lv(k: int) -> ir.Value:
        return memref_d.load(ocr, [vb if k == 0 else arith.addi(vb, arith.constant(idx_ty, k))])

    r00, r01, r02, t0 = _lv(0), _lv(1), _lv(2), _lv(3)
    r10, r11, r12, t1 = _lv(4), _lv(5), _lv(6), _lv(7)
    r20, r21, r22, t2 = _lv(8), _lv(9), _lv(10), _lv(11)
    oc0 = arith.negf(math_d.fma(r00, t0, math_d.fma(r10, t1, arith.mulf(r20, t2))))
    oc1 = arith.negf(math_d.fma(r01, t0, math_d.fma(r11, t1, arith.mulf(r21, t2))))
    oc2 = arith.negf(math_d.fma(r02, t0, math_d.fma(r12, t1, arith.mulf(r22, t2))))
    return oc0, oc1, oc2


def _mlir_view_sh_bases(
    mr: ir.Value,
    m_b: ir.Value,
    ocr: ir.Value,
    bc_r: ir.Value,
    inline_vm: bool,
    deg: int,
    adegr: ir.Value | None,
) -> list[ir.Value]:
    """Normalized view direction and active SH bases for both dense and compact RGB."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_idx = arith.constant(idx_ty, 0)
    c1_idx = arith.constant(idx_ty, 1)
    c2_idx = arith.constant(idx_ty, 2)
    c0_f32 = arith.constant(f32, 0.0)
    c_eps = arith.constant(f32, 1e-24)
    oc0, oc1, oc2 = _mlir_load_ocam(ocr, bc_r, inline_vm)
    dx = arith.subf(memref_d.load(mr, [m_b]), oc0)
    dy = arith.subf(memref_d.load(mr, [arith.addi(m_b, c1_idx)]), oc1)
    dz = arith.subf(memref_d.load(mr, [arith.addi(m_b, c2_idx)]), oc2)
    r2 = math_d.fma(dz, dz, math_d.fma(dy, dy, arith.mulf(dx, dx)))
    ok_n = arith.cmpf(arith.CmpFPredicate.OGT, r2, c_eps)
    inv_n = arith.select(ok_n, _ptx_rsqrt_approx(arith.select(ok_n, r2, c_eps)), c0_f32)
    x = arith.mulf(dx, inv_n)
    y = arith.mulf(dy, inv_n)
    z = arith.mulf(dz, inv_n)
    bvs = _mlir_sh_bases_eval(x, y, z, deg)
    if adegr is not None:
        act_deg_v = memref_d.load(adegr, [c0_idx])
        for kb in range(1, len(bvs)):
            bvs[kb] = arith.select(
                arith.cmpi(
                    arith.CmpIPredicate.sge,
                    act_deg_v,
                    arith.constant(i32, math.isqrt(kb)),
                ),
                bvs[kb],
                c0_f32,
            )
    return bvs


def _mlir_ptr_aligned_16(m_ref: ir.Value, align_bytes: int = 16) -> ir.Value:
    i64 = ir.IntegerType.get_signless(64)
    p_int = llvm.ptrtoint(i64, _memref_ptr(m_ref))
    return arith.cmpi(
        arith.CmpIPredicate.eq,
        arith.andi(p_int, arith.constant(i64, align_bytes - 1)),
        arith.constant(i64, 0),
    )


def _sh_dense_fwd_coalesced_pallas(
    means_1d: Array,
    ocam_1d: Array,
    c0_1d: Array,
    cN_1d: Array,
    mask_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    k_stride: int,
    deg: int,
    cdim: int,
    has_mask: bool,
    is_split: bool,
    clamp_rgb: bool,
    inline_vm: bool = False,
    active_deg_1d: Array | None = None,
    v_gate_1d: Array | None = None,
    visible_only: bool = False,
    shn_nvfp4: bool = False,
) -> Array:
    """Overlapped 32-row SMEM SH forward with 1D TMA bulk load (Hopper+) & active-row compaction."""
    m_count = B * C * N
    cN_is_bf16 = bool(is_split and cN_1d.dtype == jnp.bfloat16)
    is_rad_mask = bool(has_mask and mask_1d.dtype == jnp.int32)
    has_v_gate = bool(v_gate_1d is not None and has_mask and is_split and B * C == 1)
    has_act_deg = active_deg_1d is not None and (not has_v_gate or int(active_deg_1d.size) >= 2)
    act_deg_arg = active_deg_1d if active_deg_1d is not None else jnp.zeros((1,), dtype=jnp.int32)
    v_gate_arg = v_gate_1d if v_gate_1d is not None else jnp.zeros((1,), dtype=jnp.float32)
    num_bases = (deg + 1) ** 2
    row_elems = ((k_stride - 1) if is_split else k_stride) * cdim
    active_elems = ((num_bases - 1) if is_split else num_bases) * cdim
    sm_stride = active_elems | 1
    # Odd s_bv row stride: rows map to distinct banks for the warp-0 stores and Phase-3 reads.
    bv_stride = num_bases | 1
    out_elems = m_count * cdim
    exact_row_match = row_elems == active_elems
    flat_smem = exact_row_match and (sm_stride == row_elems)
    # On Blackwell (sm_100+), 256-bit L2-cached ld.global.v8.f32 outperforms 1D TMA on 5.7 KB
    # SH3 tiles (~10% lower warm-L2 latency, matching cold-L2) by avoiding mbarrier overhead.
    use_bw_v8 = bool(
        (not cN_is_bf16)
        and _is_blackwell()
        and flat_smem
        and row_elems > 0
        and (32 * row_elems) % 8 == 0
    )
    can_tma = bool(
        (not cN_is_bf16) and flat_smem and row_elems > 0 and _is_hopper_or_newer() and not use_bw_v8
    )
    # Single warpgroup (128t) raises Phase-3 active ratio to 96/128 = 75% and doubles TMA CTA concurrency.
    n_wg = 1 if can_tma else 2
    loader_threads = n_wg * 128 - 32
    tile_bytes = 32 * row_elems * 4

    def kernel(
        m_ref,
        oc_ref,
        c0_ref,
        cN_ref,
        msk_ref,
        adeg_ref,
        vg_ref,
        out_ref,
        s_rows,
        s_meta,
        s_bv,
        s_c,
        s_mbar,
    ):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 7,
                _REF_WO,
                *(_REF_RW,) * 5,
            ),
            return_type=(),
        )
        def _run_fwd(ctx, mr, ocr, c0r, cnr, mskr, adegr, vgr, outr, srows, smeta, sbv, sc, smbar):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            bid_i32 = arith.index_cast(i32, bid)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c3_i32 = arith.constant(i32, 3)
            c4_i32 = arith.constant(i32, 4)
            c32_i32 = arith.constant(i32, 32)
            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c_mcnt = arith.constant(i32, m_count)
            c_N = arith.constant(i32, N)
            c_C = arith.constant(i32, C)
            c_cdim = arith.constant(i32, cdim)
            c_row_e = arith.constant(i32, row_elems)
            c_act_e = arith.constant(i32, active_elems)
            c_sms_i32 = arith.constant(i32, sm_stride)
            c_bvs_i32 = arith.constant(i32, bv_stride)
            b_sbv = _smem_base_u32(sbv)
            b_sc = _smem_base_u32(sc)
            b_mbar = _smem_base_u32(smbar)

            g_base = arith.muli(bid_i32, c32_i32)
            block_rows = arith.minsi(c32_i32, arith.subi(c_mcnt, g_base))
            n_out = arith.muli(block_rows, c_cdim)
            out_idx = arith.index_cast(idx_ty, arith.addi(arith.muli(g_base, c_cdim), tid_i32))
            in_out = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, n_out)
            r_out = tid_i32 if cdim == 1 else arith.divui(tid_i32, c_cdim)
            d_out = c0_i32 if cdim == 1 else arith.subi(tid_i32, arith.muli(r_out, c_cdim))

            # Phase 1 (only when masked): Warp 0 loads masks, builds vis_mask & compacted s_rows.
            c0_vis_mask = c0_i32
            if has_mask:
                if_w0m = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
                with ir.InsertionPoint(if_w0m.then_block):
                    idx_r = arith.addi(g_base, tid_i32)
                    in_r = arith.cmpi(arith.CmpIPredicate.slt, idx_r, c_mcnt)
                    res_m_tys = [i1, i1] if has_v_gate else [i1]
                    v_thr_f32 = (
                        arith.bitcast(
                            f32,
                            memref_d.load(adegr, [arith.constant(idx_ty, 1 if has_act_deg else 0)]),
                        )
                        if has_v_gate
                        else c0_f32
                    )
                    if_m = scf.IfOp(in_r, res_m_tys, has_else=True)
                    with ir.InsertionPoint(if_m.then_block):
                        if is_rad_mask:
                            r2_i64 = arith.shli(arith.extsi(i64, idx_r), arith.constant(i64, 1))
                            rx_m, ry_m = _ptx_ld_global_v2_i32(mskr, r2_i64)
                            vis_m = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sgt, rx_m, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.sgt, ry_m, c0_i32),
                            )
                        else:
                            mv = memref_d.load(mskr, [arith.index_cast(idx_ty, idx_r)])
                            vis_m = arith.cmpi(arith.CmpIPredicate.ne, arith.extsi(i32, mv), c0_i32)
                        if has_v_gate:
                            if_vg = scf.IfOp(vis_m, [i1], has_else=True)
                            with ir.InsertionPoint(if_vg.then_block):
                                vg_v = memref_d.load(vgr, [arith.index_cast(idx_ty, idx_r)])
                                scf.yield_([arith.cmpf(arith.CmpFPredicate.OGT, vg_v, v_thr_f32)])
                            with ir.InsertionPoint(if_vg.else_block):
                                scf.yield_([arith.constant(i1, 0)])
                            scf.yield_([if_vg.results[0], vis_m])
                        else:
                            scf.yield_([vis_m])
                    with ir.InsertionPoint(if_m.else_block):
                        scf.yield_([arith.constant(i1, 0)] * len(res_m_tys))
                    act_r = if_m.results[0]
                    vmask = _ptx_vote_ballot(act_r)
                    orig_vmask = _ptx_vote_ballot(if_m.results[1]) if has_v_gate else vmask
                    below = arith.subi(arith.shli(c1_i32, tid_i32), c1_i32)
                    rank = _ptx_popc(arith.andi(vmask, below))
                    if_ar = scf.IfOp(act_r)
                    with ir.InsertionPoint(if_ar.then_block):
                        memref_d.store(tid_i32, srows, [arith.index_cast(idx_ty, rank)])
                        scf.yield_([])
                    if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                    with ir.InsertionPoint(if_t0.then_block):
                        memref_d.store(vmask, smeta, [c0_idx])
                        memref_d.store(_ptx_popc(vmask), smeta, [c1_idx])
                        if has_v_gate:
                            memref_d.store(orig_vmask, smeta, [arith.constant(idx_ty, 2)])
                        scf.yield_([])
                    scf.yield_([])
                gpu_d.barrier()
                vis_mask = memref_d.load(smeta, [c0_idx])
                n_act = memref_d.load(smeta, [c1_idx])
                c0_vis_mask = (
                    memref_d.load(smeta, [arith.constant(idx_ty, 2)]) if has_v_gate else vis_mask
                )
            else:
                # All rows in [0, block_rows) are active; skip Phase 1 & Barrier 1 completely!
                is_full_blk = arith.cmpi(arith.CmpIPredicate.eq, block_rows, c32_i32)
                vis_mask = arith.select(
                    is_full_blk,
                    arith.constant(i32, -1),
                    arith.subi(arith.shli(c1_i32, block_rows), c1_i32),
                )
                n_act = block_rows

            def _emit_bases_w0() -> None:
                if_in_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, n_act))
                with ir.InsertionPoint(if_in_act.then_block):
                    r_i32 = memref_d.load(srows, [tid]) if has_mask else tid_i32
                    idx_r = arith.addi(g_base, r_i32)
                    if B * C == 1:
                        bc_r = c0_i32
                        bn_r = idx_r
                    elif C == 1:
                        bc_r = arith.divui(idx_r, c_N)
                        bn_r = idx_r
                    else:
                        bc_r = arith.divui(idx_r, c_N)
                        b_r = arith.divui(bc_r, c_C)
                        n_r = arith.subi(idx_r, arith.muli(bc_r, c_N))
                        bn_r = arith.addi(arith.muli(b_r, c_N), n_r)
                    m_b = arith.index_cast(idx_ty, arith.muli(bn_r, c3_i32))
                    bvs = _mlir_view_sh_bases(
                        mr, m_b, ocr, bc_r, inline_vm, deg, adegr if has_act_deg else None
                    )
                    bv_u32 = _smem_addr_u32(b_sbv, arith.muli(r_i32, c_bvs_i32))
                    for kb in range(num_bases):
                        _ptx_st_shared_f32(bvs[kb], bv_u32, kb * 4)
                    scf.yield_([])

            # Phase 2 (OVERLAPPED!):
            #   - Hopper+ flat_smem dense block: 1D TMA bulk loads s_c while Warp 0 computes s_bv!
            #   - Otherwise: Warp 0 computes s_bv while remaining warps load cached v8/v4/compacted.
            any_v = arith.cmpi(arith.CmpIPredicate.ne, vis_mask, c0_i32)
            row_vis_out = (
                arith.cmpi(
                    arith.CmpIPredicate.ne,
                    arith.andi(arith.shrui(vis_mask, r_out), c1_i32),
                    c0_i32,
                )
                if has_mask
                else arith.constant(i1, 1)
            )
            row_c0_out = (
                arith.cmpi(
                    arith.CmpIPredicate.ne,
                    arith.andi(arith.shrui(c0_vis_mask, r_out), c1_i32),
                    c0_i32,
                )
                if has_v_gate
                else row_vis_out
            )
            # Load split sh0 only for active visible output lanes, overlapping Phase-2 shN loads.
            if is_split:
                if_c0p = scf.IfOp(arith.andi(in_out, row_c0_out), [f32], has_else=True)
                with ir.InsertionPoint(if_c0p.then_block):
                    scf.yield_([memref_d.load(c0r, [out_idx])])
                with ir.InsertionPoint(if_c0p.else_block):
                    scf.yield_([c0_f32])
                c0_pre: ir.Value | None = if_c0p.results[0]
            else:
                c0_pre = None
            if_any = scf.IfOp(any_v)
            with ir.InsertionPoint(if_any.then_block):
                c_src = cnr if is_split else c0r
                base_e_i64 = arith.muli(arith.extsi(i64, g_base), arith.constant(i64, row_elems))
                use_dense = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.eq, block_rows, c32_i32),
                    arith.cmpi(arith.CmpIPredicate.sge, n_act, arith.constant(i32, 24)),
                )
                if can_tma:
                    use_tma = arith.andi(use_dense, _mlir_ptr_aligned_16(c_src))
                    if_tma = scf.IfOp(use_tma, has_else=True)
                    with ir.InsertionPoint(if_tma.then_block):
                        _ptx_tma_1d_load_2buf(
                            tid_i32, b_mbar, b_sc, c_src, base_e_i64, tile_bytes, f32
                        )
                        if_w0t = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
                        with ir.InsertionPoint(if_w0t.then_block):
                            _emit_bases_w0()
                            scf.yield_([])
                        gpu_d.barrier()
                        _ptx_mbar_wait_parity(b_mbar, 0)
                        scf.yield_([])
                    with ir.InsertionPoint(if_tma.else_block):
                        if_w0s = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32), has_else=True
                        )
                        with ir.InsertionPoint(if_w0s.then_block):
                            _emit_bases_w0()
                            scf.yield_([])
                        with ir.InsertionPoint(if_w0s.else_block):
                            w_tid = arith.subi(tid_i32, c32_i32)
                            total_act = arith.muli(n_act, c_act_e)
                            base_e_idx = arith.index_cast(idx_ty, arith.muli(g_base, c_row_e))
                            w_ld = scf.WhileOp([i32], [w_tid])
                            wb = w_ld.before.blocks.append(i32)
                            wa = w_ld.after.blocks.append(i32)
                            with ir.InsertionPoint(wb):
                                scf.ConditionOp(
                                    arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], total_act),
                                    [wb.arguments[0]],
                                )
                            with ir.InsertionPoint(wa):
                                k_v = wa.arguments[0]
                                ai = arith.divui(k_v, c_act_e)
                                col_k = arith.subi(k_v, arith.muli(ai, c_act_e))
                                r_k = (
                                    memref_d.load(srows, [arith.index_cast(idx_ty, ai)])
                                    if has_mask
                                    else ai
                                )
                                g_off = arith.addi(
                                    base_e_idx,
                                    arith.addi(
                                        arith.muli(
                                            arith.index_cast(idx_ty, r_k),
                                            arith.constant(idx_ty, row_elems),
                                        ),
                                        arith.index_cast(idx_ty, col_k),
                                    ),
                                )
                                s_off_i32 = arith.addi(arith.muli(r_k, c_sms_i32), col_k)
                                # Asynchronous 4-byte copy: the loop issues all of this thread's
                                # copies without waiting on each load.
                                _ptx_cp_async_4_u32(
                                    _smem_addr_u32(b_sc, s_off_i32),
                                    c_src,
                                    arith.index_cast(i64, g_off),
                                    c4_i32,
                                )
                                scf.yield_([arith.addi(k_v, arith.constant(i32, loader_threads))])
                            _ptx_cp_async_commit()
                            _ptx_cp_async_wait_all()
                            scf.yield_([])
                        gpu_d.barrier()
                        scf.yield_([])
                else:
                    if_w0b = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32), has_else=True
                    )
                    with ir.InsertionPoint(if_w0b.then_block):
                        _emit_bases_w0()
                        scf.yield_([])
                    with ir.InsertionPoint(if_w0b.else_block):
                        w_tid = arith.subi(tid_i32, c32_i32)

                        def _emit_scalar_loader() -> None:
                            total_act = arith.muli(n_act, c_act_e)
                            base_e_idx = arith.index_cast(idx_ty, arith.muli(g_base, c_row_e))
                            w_ld = scf.WhileOp([i32], [w_tid])
                            wb = w_ld.before.blocks.append(i32)
                            wa = w_ld.after.blocks.append(i32)
                            with ir.InsertionPoint(wb):
                                scf.ConditionOp(
                                    arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], total_act),
                                    [wb.arguments[0]],
                                )
                            with ir.InsertionPoint(wa):
                                k_v = wa.arguments[0]
                                ai = arith.divui(k_v, c_act_e)
                                col_k = arith.subi(k_v, arith.muli(ai, c_act_e))
                                r_k = (
                                    memref_d.load(srows, [arith.index_cast(idx_ty, ai)])
                                    if has_mask
                                    else ai
                                )
                                g_off = arith.addi(
                                    base_e_idx,
                                    arith.addi(
                                        arith.muli(
                                            arith.index_cast(idx_ty, r_k),
                                            arith.constant(idx_ty, row_elems),
                                        ),
                                        arith.index_cast(idx_ty, col_k),
                                    ),
                                )
                                s_off_i32 = arith.addi(arith.muli(r_k, c_sms_i32), col_k)
                                if cN_is_bf16:
                                    _ptx_st_shared_f32(
                                        _ptx_ld_global_bf16_as_f32(c_src, g_off),
                                        _smem_addr_u32(b_sc, s_off_i32),
                                    )
                                else:
                                    # Asynchronous 4-byte copy: the loop issues all of this thread's
                                    # copies without waiting on each load.
                                    _ptx_cp_async_4_u32(
                                        _smem_addr_u32(b_sc, s_off_i32),
                                        c_src,
                                        arith.index_cast(i64, g_off),
                                        c4_i32,
                                    )
                                scf.yield_([arith.addi(k_v, arith.constant(i32, loader_threads))])
                            if not cN_is_bf16:
                                _ptx_cp_async_commit()
                                _ptx_cp_async_wait_all()

                        if cN_is_bf16:
                            _emit_scalar_loader()
                        else:
                            vec_align = 32 if (use_bw_v8 and flat_smem) else 16
                            use_vec = arith.andi(use_dense, _mlir_ptr_aligned_16(c_src, vec_align))
                            if_v4 = scf.IfOp(use_vec, has_else=True)
                            with ir.InsertionPoint(if_v4.then_block):
                                if use_bw_v8 and flat_smem:
                                    n_vec = arith.constant(i32, 4 * row_elems)
                                    w_v8 = scf.WhileOp([i32], [w_tid])
                                    wb8 = w_v8.before.blocks.append(i32)
                                    wa8 = w_v8.after.blocks.append(i32)
                                    with ir.InsertionPoint(wb8):
                                        scf.ConditionOp(
                                            arith.cmpi(
                                                arith.CmpIPredicate.slt, wb8.arguments[0], n_vec
                                            ),
                                            [wb8.arguments[0]],
                                        )
                                    with ir.InsertionPoint(wa8):
                                        vi = wa8.arguments[0]
                                        k0 = arith.shli(vi, arith.constant(i32, 3))
                                        vs = _ptx_ld_global_v8_f32(
                                            c_src, arith.addi(base_e_i64, arith.extsi(i64, k0))
                                        )
                                        sa = _smem_addr_u32(b_sc, k0)
                                        _ptx_st_shared_v4_f32(*vs[:4], sa, 0)
                                        _ptx_st_shared_v4_f32(*vs[4:], sa, 16)
                                        scf.yield_(
                                            [arith.addi(vi, arith.constant(i32, loader_threads))]
                                        )
                                else:
                                    n_vec = arith.constant(i32, 8 * row_elems)
                                    w_v4 = scf.WhileOp([i32], [w_tid])
                                    wb4 = w_v4.before.blocks.append(i32)
                                    wa4 = w_v4.after.blocks.append(i32)
                                    with ir.InsertionPoint(wb4):
                                        scf.ConditionOp(
                                            arith.cmpi(
                                                arith.CmpIPredicate.slt, wb4.arguments[0], n_vec
                                            ),
                                            [wb4.arguments[0]],
                                        )
                                    with ir.InsertionPoint(wa4):
                                        vi = wa4.arguments[0]
                                        k0 = arith.shli(vi, arith.constant(i32, 2))
                                        g_vec_off = arith.addi(base_e_i64, arith.extsi(i64, k0))
                                        # Normal L2-cached wide load (avoids evicting SH tables on 96MB L2).
                                        v0, v1, v2, v3 = _ptx_ld_global_v4_f32(c_src, g_vec_off)
                                        if flat_smem:
                                            _ptx_st_shared_v4_f32(
                                                v0, v1, v2, v3, _smem_addr_u32(b_sc, k0), 0
                                            )
                                        else:
                                            r_cur = arith.divui(k0, c_row_e)
                                            c_cur = arith.subi(k0, arith.muli(r_cur, c_row_e))
                                            s_off_i32 = arith.addi(
                                                arith.muli(r_cur, c_sms_i32), c_cur
                                            )
                                            c_pad_step = arith.constant(
                                                i32, sm_stride - row_elems + 1
                                            )
                                            for u_i, val_u in enumerate((v0, v1, v2, v3)):
                                                if u_i > 0:
                                                    c_next = arith.addi(c_cur, c1_i32)
                                                    wrap = arith.cmpi(
                                                        arith.CmpIPredicate.eq, c_next, c_row_e
                                                    )
                                                    c_cur = arith.select(wrap, c0_i32, c_next)
                                                    s_off_i32 = arith.addi(
                                                        s_off_i32,
                                                        arith.select(wrap, c_pad_step, c1_i32),
                                                    )
                                                if exact_row_match:
                                                    _ptx_st_shared_f32(
                                                        val_u, _smem_addr_u32(b_sc, s_off_i32)
                                                    )
                                                else:
                                                    if_col = scf.IfOp(
                                                        arith.cmpi(
                                                            arith.CmpIPredicate.slt,
                                                            c_cur,
                                                            c_act_e,
                                                        )
                                                    )
                                                    with ir.InsertionPoint(if_col.then_block):
                                                        _ptx_st_shared_f32(
                                                            val_u, _smem_addr_u32(b_sc, s_off_i32)
                                                        )
                                                        scf.yield_([])
                                        scf.yield_(
                                            [arith.addi(vi, arith.constant(i32, loader_threads))]
                                        )
                                scf.yield_([])
                            with ir.InsertionPoint(if_v4.else_block):
                                _emit_scalar_loader()
                                scf.yield_([])
                        scf.yield_([])
                    gpu_d.barrier()
                scf.yield_([])

            # Phase 3: block_rows * cdim <= 128 threads compute dot products & coalesced store.
            # Keep visible DC-only rows even when the optional SHN gate skips their bases.
            if_out = scf.IfOp(arith.andi(in_out, row_c0_out) if visible_only else in_out)
            with ir.InsertionPoint(if_out.then_block):
                r_o = r_out
                d_o = d_out
                row_vis = row_vis_out
                if_ao = scf.IfOp(row_vis, [f32], has_else=True)
                with ir.InsertionPoint(if_ao.then_block):
                    bv_u32 = _smem_addr_u32(b_sbv, arith.muli(r_o, c_bvs_i32))
                    sc_u32 = _smem_addr_u32(b_sc, arith.addi(arith.muli(r_o, c_sms_i32), d_o))
                    if is_split:
                        assert c0_pre is not None
                        acc = arith.mulf(_ptx_ld_shared_f32(bv_u32, 0), c0_pre)
                        if shn_nvfp4 and num_bases > 1:
                            act_deg_p3 = memref_d.load(adegr, [c0_idx]) if has_act_deg else None
                            c_vals_p3: list[ir.Value] = []
                            b_vals_p3: list[ir.Value] = []
                            for kb in range(1, num_bases):
                                cv_kb = _ptx_ld_shared_f32(sc_u32, (kb - 1) * cdim * 4)
                                if act_deg_p3 is not None:
                                    cv_kb = arith.select(
                                        arith.cmpi(
                                            arith.CmpIPredicate.sge,
                                            act_deg_p3,
                                            arith.constant(i32, math.isqrt(kb)),
                                        ),
                                        cv_kb,
                                        c0_f32,
                                    )
                                c_vals_p3.append(cv_kb)
                                b_vals_p3.append(_ptx_ld_shared_f32(bv_u32, kb * 4))
                            acc = arith.addf(acc, _mlir_nvfp4_shn_dot(c_vals_p3, b_vals_p3))
                        else:
                            for kb in range(1, num_bases):
                                b_v = _ptx_ld_shared_f32(bv_u32, kb * 4)
                                acc = math_d.fma(
                                    b_v, _ptx_ld_shared_f32(sc_u32, (kb - 1) * cdim * 4), acc
                                )
                    else:
                        acc = c0_f32
                        for kb in range(num_bases):
                            acc = math_d.fma(
                                _ptx_ld_shared_f32(bv_u32, kb * 4),
                                _ptx_ld_shared_f32(sc_u32, kb * cdim * 4),
                                acc,
                            )
                    if clamp_rgb:
                        shifted = arith.addf(acc, c05_f32)
                        acc = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, shifted, c0_f32), shifted, c0_f32
                        )
                    scf.yield_([acc])
                with ir.InsertionPoint(if_ao.else_block):
                    if has_v_gate:
                        assert c0_pre is not None
                        d_acc = arith.mulf(arith.constant(f32, 0.28209479177387814), c0_pre)
                        if clamp_rgb:
                            d_sh = arith.addf(d_acc, c05_f32)
                            d_acc = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, d_sh, c0_f32), d_sh, c0_f32
                            )
                        scf.yield_(
                            [arith.select(row_c0_out, d_acc, c05_f32 if clamp_rgb else c0_f32)]
                        )
                    else:
                        scf.yield_([c05_f32 if clamp_rgb else c0_f32])
                memref_d.store(if_ao.results[0], outr, [out_idx])
                scf.yield_([])

        _run_fwd(
            m_ref,
            oc_ref,
            c0_ref,
            cN_ref,
            msk_ref,
            adeg_ref,
            vg_ref,
            out_ref,
            s_rows,
            s_meta,
            s_bv,
            s_c,
            s_mbar,
        )

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((out_elems,), jnp.float32),
        grid=(cdiv(m_count, 32),),
        scratch_types=(
            plgpu.SMEM((32 if has_mask else 1,), jnp.int32),
            plgpu.SMEM(((3 if has_v_gate else 2) if has_mask else 1,), jnp.int32),
            plgpu.SMEM((32 * bv_stride,), jnp.float32),
            plgpu.SMEM((32 * sm_stride,), jnp.float32),
            plgpu.SMEM((2,), jnp.int32),
        ),
        num_threads=n_wg,
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(means_1d, ocam_1d, c0_1d, cN_1d, mask_1d, act_deg_arg, v_gate_arg)


def _sh_dense_bwd_coalesced_pallas(
    means_1d: Array,
    ocam_1d: Array,
    c0_1d: Array,
    cN_1d: Array,
    mask_1d: Array,
    fwd_out_1d: Array,
    v_out_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    m_elems: int,
    oc_elems: int,
    c0_elems: int,
    cN_elems: int,
    k_stride: int,
    deg: int,
    cdim: int,
    has_mask: bool,
    is_split: bool,
    clamp_rgb: bool,
    skip_cn: bool,
    compute_cam_grad: bool,
    inline_vm: bool = False,
) -> tuple[Array, Array, Array, Array]:
    """Coalesced 256-thread 32-row SMEM SH backward (eliminates strided g_shN stores)."""
    m_count = B * C * N
    cN_is_bf16 = bool(is_split and cN_1d.dtype == jnp.bfloat16)
    is_rad_mask = bool(has_mask and mask_1d.dtype == jnp.int32)
    num_bases = (deg + 1) ** 2
    row_elems = ((k_stride - 1) if is_split else k_stride) * cdim
    active_elems = ((num_bases - 1) if is_split else num_bases) * cdim
    sm_stride = active_elems | 1
    need_goc = bool(compute_cam_grad)
    need_gcN = bool(is_split and (not skip_cn) and (k_stride > 1))
    need_bv = not (is_split and skip_cn)
    exact_row_match_py = row_elems == active_elems
    flat_smem_py = exact_row_match_py and (sm_stride == row_elems)

    n_blk = cdiv(m_count, 32)
    # With B == 1, each 32-row block writes its camera-origin gradient to a slot of its own and the
    # slots are added in a fixed order after the kernel (bitwise reproducible); otherwise goc is
    # accumulated with atomics.
    goc_elems = n_blk * 3 if B == 1 else oc_elems
    out_specs: list[tuple[str, int]] = [("gc0", c0_elems), ("gm", m_elems)]
    if need_goc:
        out_specs.append(("goc", goc_elems))
    if need_gcN:
        out_specs.append(("gcN", cN_elems))

    ro_args = (means_1d, ocam_1d, c0_1d, cN_1d, mask_1d, fwd_out_1d, v_out_1d)
    n_ro = len(ro_args)
    # For B == 1 every CTA unconditionally stores its own 3 goc slots, so only the multi-batch
    # atomic path needs a pre-zeroed aliased goc buffer.
    need_goc_zero = need_goc and (B != 1)
    if need_goc_zero:
        goc_zero = mgpu_zero_buffers([goc_elems])[0]
        goc_out_idx = next(i for i, (nm, _) in enumerate(out_specs) if nm == "goc")
        aliases: dict[int, int] | None = {n_ro: goc_out_idx}
        call_args = (*ro_args, goc_zero)
    else:
        aliases = None
        call_args = ro_args

    def kernel(*k_args):
        m_ref, oc_ref, c0_ref, cN_ref, msk_ref, fout_ref, vout_ref = k_args[:n_ro]
        out_start = n_ro + (1 if need_goc_zero else 0)
        out_refs = k_args[out_start : out_start + len(out_specs)]
        s_refs = k_args[out_start + len(out_specs) :]
        out_map = {name: ref for (name, _), ref in zip(out_specs, out_refs, strict=True)}
        gc0_ref = out_map["gc0"]
        gm_ref = out_map["gm"]
        goc_ref = out_map.get("goc")
        gcN_ref = out_map.get("gcN")

        # Pack only needed refs into inline_mgpu
        ref_list: list[object] = [
            m_ref,
            oc_ref,
            c0_ref,
            cN_ref,
            msk_ref,
            fout_ref,
            vout_ref,
            gc0_ref,
            gm_ref,
        ]
        ref_types: list[object] = [
            *(_REF_RO,) * 7,
            _REF_WO,
            _REF_WO,
        ]
        goc_slot = -1
        if goc_ref is not None:
            goc_slot = len(ref_list)
            ref_list.append(goc_ref)
            ref_types.append(_REF_RW if need_goc_zero else _REF_WO)
        gcN_slot = -1
        if gcN_ref is not None:
            gcN_slot = len(ref_list)
            ref_list.append(gcN_ref)
            ref_types.append(_REF_WO)
        sm_start = len(ref_list)
        ref_list.extend(s_refs)
        ref_types.extend(_REF_RW for _ in s_refs)

        @plgpu.inline_mgpu(arg_types=tuple(ref_types), return_type=())
        def _run_bwd(ctx, *ir_args):
            del ctx
            mr, ocr, c0r, cnr, mskr, foutr, voutr, gc0r, gmr = ir_args[:9]
            gocr = ir_args[goc_slot] if goc_slot >= 0 else None
            gcnr = ir_args[gcN_slot] if gcN_slot >= 0 else None
            shvo, sany, svo, sbv, sc = ir_args[sm_start : sm_start + 5]

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            bid_i32 = arith.index_cast(i32, bid)
            c0_i1 = arith.constant(i1, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c3_i32 = arith.constant(i32, 3)
            c32_i32 = arith.constant(i32, 32)
            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c0_f32 = arith.constant(f32, 0.0)
            c_sh0 = arith.constant(f32, SH_C0)
            c_eps = arith.constant(f32, 1e-24)
            c_mcnt = arith.constant(i32, m_count)
            c_N = arith.constant(i32, N)
            c_cdim = arith.constant(i32, cdim)
            c_row_e = arith.constant(i32, row_elems)
            c_act_e = arith.constant(i32, active_elems)
            c_sms_i32 = arith.constant(i32, sm_stride)
            b_svo = _smem_base_u32(svo)
            b_sbv = _smem_base_u32(sbv)
            b_sc = _smem_base_u32(sc)
            exact_row_match = exact_row_match_py
            flat_smem_b = flat_smem_py

            g_base = arith.muli(bid_i32, c32_i32)
            block_rows = arith.minsi(c32_i32, arith.subi(c_mcnt, g_base))

            # Phase 1: Warp 0 loads v_out, writes gc0 (if split), computes unit dir & bases.
            # Yield [has_vo, bc_r, inv_n, x, y, z, *vo_reg] so Phase 3 reuses them without SMEM reload!
            p1_tys = [i1, i32, f32, f32, f32, f32, *([f32] * cdim)]
            if_w0 = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32), p1_tys, has_else=True
            )
            with ir.InsertionPoint(if_w0.then_block):
                idx_r = arith.addi(g_base, tid_i32)
                in_r = arith.cmpi(arith.CmpIPredicate.slt, idx_r, c_mcnt)
                vo_tys = [i1, *([f32] * cdim)]
                if_in = scf.IfOp(in_r, vo_tys, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    if has_mask:
                        if is_rad_mask:
                            i64_m = ir.IntegerType.get_signless(64)
                            r2_b = arith.shli(arith.extsi(i64_m, idx_r), arith.constant(i64_m, 1))
                            rx_m, ry_m = _ptx_ld_global_v2_i32(mskr, r2_b)
                            act_m = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sgt, rx_m, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.sgt, ry_m, c0_i32),
                            )
                        else:
                            mv = memref_d.load(mskr, [arith.index_cast(idx_ty, idx_r)])
                            act_m = arith.cmpi(arith.CmpIPredicate.ne, arith.extsi(i32, mv), c0_i32)
                    else:
                        act_m = arith.constant(i1, 1)
                    if_am = scf.IfOp(act_m, vo_tys, has_else=True)
                    with ir.InsertionPoint(if_am.then_block):
                        v_base = arith.index_cast(idx_ty, arith.muli(idx_r, c_cdim))
                        vos: list[ir.Value] = []
                        nz = c0_i1
                        for d in range(cdim):
                            v_off = (
                                v_base if d == 0 else arith.addi(v_base, arith.constant(idx_ty, d))
                            )
                            vd = memref_d.load(voutr, [v_off])
                            if clamp_rgb:
                                fd = memref_d.load(foutr, [v_off])
                                vd = arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, fd, c0_f32), vd, c0_f32
                                )
                            vos.append(vd)
                            nz = arith.ori(nz, arith.cmpf(arith.CmpFPredicate.UNE, vd, c0_f32))
                        scf.yield_([nz, *vos])
                    with ir.InsertionPoint(if_am.else_block):
                        scf.yield_([c0_i1, *([c0_f32] * cdim)])
                    if is_split:
                        v_base = arith.index_cast(idx_ty, arith.muli(idx_r, c_cdim))
                        for d in range(cdim):
                            v_off = (
                                v_base if d == 0 else arith.addi(v_base, arith.constant(idx_ty, d))
                            )
                            memref_d.store(arith.mulf(if_am.results[1 + d], c_sh0), gc0r, [v_off])
                    scf.yield_(list(if_am.results))
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c0_i1, *([c0_f32] * cdim)])

                has_vo = if_in.results[0]
                vo_vals = list(if_in.results[1:])
                memref_d.store(arith.extui(i32, has_vo), shvo, [tid])

                if_hvo = scf.IfOp(has_vo, [i32, f32, f32, f32, f32], has_else=True)
                with ir.InsertionPoint(if_hvo.then_block):
                    if need_bv:
                        sv_u32 = _smem_addr_u32(b_svo, arith.muli(tid_i32, c_cdim))
                        for d in range(cdim):
                            _ptx_st_shared_f32(vo_vals[d], sv_u32, d * 4)
                    bc_r = c0_i32 if B == 1 else arith.divui(idx_r, c_N)
                    m_b = arith.index_cast(idx_ty, arith.muli(idx_r, c3_i32))
                    oc0, oc1, oc2 = _mlir_load_ocam(ocr, bc_r, inline_vm)
                    dx = arith.subf(memref_d.load(mr, [m_b]), oc0)
                    dy = arith.subf(memref_d.load(mr, [arith.addi(m_b, c1_idx)]), oc1)
                    dz = arith.subf(memref_d.load(mr, [arith.addi(m_b, c2_idx)]), oc2)
                    r2 = math_d.fma(dz, dz, math_d.fma(dy, dy, arith.mulf(dx, dx)))
                    ok_n = arith.cmpf(arith.CmpFPredicate.OGT, r2, c_eps)
                    inv_n = arith.select(
                        ok_n, _ptx_rsqrt_approx(arith.select(ok_n, r2, c_eps)), c0_f32
                    )
                    x = arith.mulf(dx, inv_n)
                    y = arith.mulf(dy, inv_n)
                    z = arith.mulf(dz, inv_n)
                    if need_bv:
                        bvs = _mlir_sh_bases_eval(x, y, z, deg)
                        bv_u32 = _smem_addr_u32(
                            b_sbv, arith.muli(tid_i32, arith.constant(i32, num_bases))
                        )
                        for kb in range(num_bases):
                            _ptx_st_shared_f32(bvs[kb], bv_u32, kb * 4)
                    scf.yield_([bc_r, inv_n, x, y, z])
                with ir.InsertionPoint(if_hvo.else_block):
                    scf.yield_([c0_i32, c0_f32, c0_f32, c0_f32, c0_f32])

                vis_mask_w0 = _ptx_vote_ballot(has_vo)
                if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0.then_block):
                    memref_d.store(vis_mask_w0, sany, [c0_idx])
                    scf.yield_([])
                scf.yield_([has_vo, *list(if_hvo.results), *vo_vals])
            with ir.InsertionPoint(if_w0.else_block):
                scf.yield_([c0_i1, c0_i32, c0_f32, c0_f32, c0_f32, c0_f32, *([c0_f32] * cdim)])
            gpu_d.barrier()

            # Phase 2: All 256 threads stream coalesced .cs loads of c_src into s_c and .cs stores
            # of gc_dst (keeps all 256 threads active and avoids evicting shN from L2).
            vis_mask = memref_d.load(sany, [c0_idx])
            any_v = arith.cmpi(arith.CmpIPredicate.ne, vis_mask, c0_i32)
            need_p2 = arith.constant(i1, 1) if need_bv else any_v
            c_src = cnr if is_split else c0r
            gc_dst = gcnr if is_split else gc0r

            if_p2 = scf.IfOp(need_p2)
            with ir.InsertionPoint(if_p2.then_block):
                total_e = arith.muli(block_rows, c_row_e)
                base_e_i32 = arith.muli(g_base, c_row_e)
                base_e = arith.index_cast(idx_ty, base_e_i32)

                def _emit_p2_active() -> None:
                    w_st = scf.WhileOp([i32], [tid_i32])
                    wb = w_st.before.blocks.append(i32)
                    wa = w_st.after.blocks.append(i32)
                    with ir.InsertionPoint(wb):
                        k_v = wb.arguments[0]
                        scf.ConditionOp(arith.cmpi(arith.CmpIPredicate.slt, k_v, total_e), [k_v])
                    with ir.InsertionPoint(wa):
                        k_v = wa.arguments[0]
                        r_k = arith.divui(k_v, c_row_e)
                        col_k = arith.subi(k_v, arith.muli(r_k, c_row_e))
                        g_off = arith.addi(base_e, arith.index_cast(idx_ty, k_v))
                        row_act = arith.cmpi(
                            arith.CmpIPredicate.ne,
                            arith.andi(arith.shrui(vis_mask, r_k), c1_i32),
                            c0_i32,
                        )
                        act_elem = (
                            row_act
                            if exact_row_match
                            else arith.andi(
                                row_act, arith.cmpi(arith.CmpIPredicate.slt, col_k, c_act_e)
                            )
                        )
                        if need_bv:
                            assert gc_dst is not None
                            if_ae = scf.IfOp(act_elem, [f32], has_else=True)
                            with ir.InsertionPoint(if_ae.then_block):
                                val_c = (
                                    _ptx_ld_global_bf16_as_f32(c_src, g_off, cop_cs=True)
                                    if cN_is_bf16
                                    else _ptx_ld_global_cs_f32(c_src, g_off)
                                )
                                s_off_i32 = (
                                    k_v
                                    if flat_smem_b
                                    else arith.addi(arith.muli(r_k, c_sms_i32), col_k)
                                )
                                _ptx_st_shared_f32(val_c, _smem_addr_u32(b_sc, s_off_i32))
                                kb_raw = col_k if cdim == 1 else arith.divui(col_k, c_cdim)
                                d_k = (
                                    c0_i32
                                    if cdim == 1
                                    else arith.subi(col_k, arith.muli(kb_raw, c_cdim))
                                )
                                kb_i = arith.addi(kb_raw, c1_i32) if is_split else kb_raw
                                bv_i = arith.addi(
                                    arith.muli(r_k, arith.constant(i32, num_bases)), kb_i
                                )
                                vo_i = arith.addi(arith.muli(r_k, c_cdim), d_k)
                                scf.yield_(
                                    [
                                        arith.mulf(
                                            _ptx_ld_shared_f32(_smem_addr_u32(b_sbv, bv_i)),
                                            _ptx_ld_shared_f32(_smem_addr_u32(b_svo, vo_i)),
                                        )
                                    ]
                                )
                            with ir.InsertionPoint(if_ae.else_block):
                                scf.yield_([c0_f32])
                            _ptx_st_global_cs_f32(if_ae.results[0], gc_dst, g_off)
                        else:
                            if_ae = scf.IfOp(act_elem)
                            with ir.InsertionPoint(if_ae.then_block):
                                val_c = (
                                    _ptx_ld_global_bf16_as_f32(c_src, g_off, cop_cs=True)
                                    if cN_is_bf16
                                    else _ptx_ld_global_cs_f32(c_src, g_off)
                                )
                                s_off_i32 = (
                                    k_v
                                    if flat_smem_b
                                    else arith.addi(arith.muli(r_k, c_sms_i32), col_k)
                                )
                                _ptx_st_shared_f32(val_c, _smem_addr_u32(b_sc, s_off_i32))
                                scf.yield_([])
                        scf.yield_([arith.addi(k_v, arith.constant(i32, 256))])

                if need_bv:
                    assert gc_dst is not None
                    if_av2 = scf.IfOp(any_v, has_else=True)
                    with ir.InsertionPoint(if_av2.then_block):
                        _emit_p2_active()
                        scf.yield_([])
                    with ir.InsertionPoint(if_av2.else_block):
                        # Fast vectorized zero-fill when all 32 rows in the CTA are inactive.
                        i64 = ir.IntegerType.get_signless(64)
                        base_e_i64 = arith.extsi(i64, base_e_i32)
                        al_ok = arith.andi(
                            arith.cmpi(
                                arith.CmpIPredicate.eq,
                                arith.andi(base_e_i32, arith.constant(i32, 3)),
                                c0_i32,
                            ),
                            _mlir_ptr_aligned_16(gc_dst),
                        )
                        if_al = scf.IfOp(al_ok, has_else=True)
                        with ir.InsertionPoint(if_al.then_block):
                            tot4 = arith.shrui(total_e, arith.constant(i32, 2))
                            wz = scf.WhileOp([i32], [tid_i32])
                            wzb = wz.before.blocks.append(i32)
                            wza = wz.after.blocks.append(i32)
                            with ir.InsertionPoint(wzb):
                                kv = wzb.arguments[0]
                                scf.ConditionOp(arith.cmpi(arith.CmpIPredicate.slt, kv, tot4), [kv])
                            with ir.InsertionPoint(wza):
                                kv = wza.arguments[0]
                                off64 = arith.addi(
                                    base_e_i64,
                                    arith.shli(arith.extsi(i64, kv), arith.constant(i64, 2)),
                                )
                                _ptx_st_global_cs_v4_f32(
                                    c0_f32, c0_f32, c0_f32, c0_f32, gc_dst, off64
                                )
                                scf.yield_([arith.addi(kv, arith.constant(i32, 256))])
                            tail0 = arith.shli(tot4, arith.constant(i32, 2))
                            tk = arith.addi(tail0, tid_i32)
                            if_tk = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tk, total_e))
                            with ir.InsertionPoint(if_tk.then_block):
                                _ptx_st_global_cs_f32(
                                    c0_f32, gc_dst, arith.addi(base_e, arith.index_cast(idx_ty, tk))
                                )
                                scf.yield_([])
                            scf.yield_([])
                        with ir.InsertionPoint(if_al.else_block):
                            wzs = scf.WhileOp([i32], [tid_i32])
                            wzsb = wzs.before.blocks.append(i32)
                            wzsa = wzs.after.blocks.append(i32)
                            with ir.InsertionPoint(wzsb):
                                kv = wzsb.arguments[0]
                                scf.ConditionOp(
                                    arith.cmpi(arith.CmpIPredicate.slt, kv, total_e), [kv]
                                )
                            with ir.InsertionPoint(wzsa):
                                kv = wzsa.arguments[0]
                                _ptx_st_global_cs_f32(
                                    c0_f32, gc_dst, arith.addi(base_e, arith.index_cast(idx_ty, kv))
                                )
                                scf.yield_([arith.addi(kv, arith.constant(i32, 256))])
                            scf.yield_([])
                        scf.yield_([])
                else:
                    _emit_p2_active()
                scf.yield_([])
            # Sync only needed before warp 0 reads s_c when any row was active.
            if_sync = scf.IfOp(any_v)
            with ir.InsertionPoint(if_sync.then_block):
                gpu_d.barrier()
                scf.yield_([])

            # Phase 3: Warp 0 computes g_means (and g_o_cam) directly from s_c.
            if_p3 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, tid_i32, c32_i32))
            with ir.InsertionPoint(if_p3.then_block):
                idx_r = arith.addi(g_base, tid_i32)
                in_r = arith.cmpi(arith.CmpIPredicate.slt, idx_r, c_mcnt)
                has_vo = if_w0.results[0]
                bc_r = if_w0.results[1]
                inv_n = if_w0.results[2]
                x, y, z = if_w0.results[3], if_w0.results[4], if_w0.results[5]
                vo_vals = list(if_w0.results[6 : 6 + cdim])

                if_gm = scf.IfOp(has_vo, [f32, f32, f32], has_else=True)
                with ir.InsertionPoint(if_gm.then_block):
                    sc_row_u32 = _smem_addr_u32(b_sc, arith.muli(tid_i32, c_sms_i32))
                    vc_sums: list[ir.Value] = [c0_f32]
                    for kb in range(1, num_bases):
                        base_k = (kb - 1) * cdim if is_split else kb * cdim
                        vc = c0_f32
                        for d in range(cdim):
                            vc = math_d.fma(
                                vo_vals[d], _ptx_ld_shared_f32(sc_row_u32, (base_k + d) * 4), vc
                            )
                        vc_sums.append(vc)
                    vgx, vgy, vgz = _mlir_sh_deriv_accum(x, y, z, vc_sums, deg)
                    dot = math_d.fma(vgz, z, math_d.fma(vgy, y, arith.mulf(vgx, x)))
                    gd0 = arith.mulf(math_d.fma(arith.negf(dot), x, vgx), inv_n)
                    gd1 = arith.mulf(math_d.fma(arith.negf(dot), y, vgy), inv_n)
                    gd2 = arith.mulf(math_d.fma(arith.negf(dot), z, vgz), inv_n)
                    scf.yield_([gd0, gd1, gd2])
                with ir.InsertionPoint(if_gm.else_block):
                    scf.yield_([c0_f32, c0_f32, c0_f32])

                gd0, gd1, gd2 = if_gm.results[0], if_gm.results[1], if_gm.results[2]
                if_wgm = scf.IfOp(in_r)
                with ir.InsertionPoint(if_wgm.then_block):
                    m_b = arith.index_cast(idx_ty, arith.muli(idx_r, c3_i32))
                    memref_d.store(gd0, gmr, [m_b])
                    memref_d.store(gd1, gmr, [arith.addi(m_b, c1_idx)])
                    memref_d.store(gd2, gmr, [arith.addi(m_b, c2_idx)])
                    scf.yield_([])

                if gocr is not None:
                    if B == 1:
                        # All 32 lanes belong to bc=0 -> 15 warp shuffles + this block's 3 slots.
                        go0 = arith.negf(gd0)
                        go1 = arith.negf(gd1)
                        go2 = arith.negf(gd2)
                        for delta in (16, 8, 4, 2, 1):
                            go0 = arith.addf(go0, _shfl_bfly(go0, delta))
                            go1 = arith.addf(go1, _shfl_bfly(go1, delta))
                            go2 = arith.addf(go2, _shfl_bfly(go2, delta))
                        if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                        with ir.InsertionPoint(if_l0.then_block):
                            slot0 = arith.muli(bid_i32, c3_i32)
                            for j, gv in enumerate((go0, go1, go2)):
                                slot_j = (
                                    slot0 if j == 0 else arith.addi(slot0, arith.constant(i32, j))
                                )
                                memref_d.store(gv, gocr, [arith.index_cast(idx_ty, slot_j)])
                            scf.yield_([])
                    else:
                        first_bc = arith.divui(g_base, c_N)
                        last_idx = arith.subi(
                            arith.addi(g_base, block_rows), arith.constant(i32, 1)
                        )
                        same_bc = arith.cmpi(
                            arith.CmpIPredicate.eq, first_bc, arith.divui(last_idx, c_N)
                        )
                        if_sbc = scf.IfOp(same_bc, has_else=True)
                        with ir.InsertionPoint(if_sbc.then_block):
                            go0, go1, go2 = arith.negf(gd0), arith.negf(gd1), arith.negf(gd2)
                            for delta in (16, 8, 4, 2, 1):
                                go0 = arith.addf(go0, _shfl_bfly(go0, delta))
                                go1 = arith.addf(go1, _shfl_bfly(go1, delta))
                                go2 = arith.addf(go2, _shfl_bfly(go2, delta))
                            if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                            with ir.InsertionPoint(if_l0.then_block):
                                ob = arith.muli(first_bc, c3_i32)
                                for j, gv in enumerate((go0, go1, go2)):
                                    if_nz = scf.IfOp(
                                        arith.cmpf(arith.CmpFPredicate.ONE, gv, c0_f32)
                                    )
                                    with ir.InsertionPoint(if_nz.then_block):
                                        off_o = (
                                            ob if j == 0 else arith.addi(ob, arith.constant(i32, j))
                                        )
                                        _emit_atomic_add_elem(gocr, off_o, gv, True)
                                        scf.yield_([])
                                scf.yield_([])
                            scf.yield_([])
                        with ir.InsertionPoint(if_sbc.else_block):
                            if_ha = scf.IfOp(has_vo)
                            with ir.InsertionPoint(if_ha.then_block):
                                ob = arith.muli(bc_r, c3_i32)
                                _emit_atomic_add_elem(gocr, ob, arith.negf(gd0), True)
                                _emit_atomic_add_elem(
                                    gocr,
                                    arith.addi(ob, arith.constant(i32, 1)),
                                    arith.negf(gd1),
                                    True,
                                )
                                _emit_atomic_add_elem(
                                    gocr,
                                    arith.addi(ob, arith.constant(i32, 2)),
                                    arith.negf(gd2),
                                    True,
                                )
                                scf.yield_([])
                            scf.yield_([])
                scf.yield_([])

        _run_bwd(*ref_list)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for _, sz in out_specs),
        grid=(cdiv(m_count, 32),),
        input_output_aliases=aliases,
        scratch_types=(
            plgpu.SMEM((32,), jnp.int32),
            plgpu.SMEM((1,), jnp.int32),
            plgpu.SMEM((32 * cdim if need_bv else 1,), jnp.float32),
            plgpu.SMEM((32 * num_bases if need_bv else 1,), jnp.float32),
            plgpu.SMEM((32 * sm_stride,), jnp.float32),
        ),
        num_threads=2,
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(*call_args)
    res_t = tuple(res) if isinstance(res, (tuple, list)) else (res,)
    out_map_r = {name: arr for (name, _), arr in zip(out_specs, res_t, strict=True)}
    z1 = jnp.zeros((1,), dtype=jnp.float32)
    goc_ret = out_map_r.get("goc")
    if goc_ret is None:
        goc_ret = jnp.zeros((oc_elems,), dtype=jnp.float32) if compute_cam_grad else z1
    elif B == 1:
        goc_ret = _fixed_order_sum(goc_ret.reshape(n_blk, 3), axis=0)
    return out_map_r["gm"], goc_ret, out_map_r["gc0"], out_map_r.get("gcN", z1)


def _sh_dense_fwd_pallas(
    means_1d: Array,
    ocam_1d: Array,
    c0_1d: Array,
    cN_1d: Array,
    mask_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    is_split: bool,
    clamp_rgb: bool,
    inline_vm: bool = False,
    active_deg_1d: Array | None = None,
    v_gate_1d: Array | None = None,
    visible_only: bool = False,
    shn_nvfp4: bool = False,
) -> Array:
    if (
        deg >= 1
        and cdim <= 4
        and k_stride <= 25
        and (coeff_mode == 0 or (coeff_mode == 1 and C == 1) or (coeff_mode == 2 and B * C == 1))
    ):
        return _sh_dense_fwd_coalesced_pallas(
            means_1d,
            ocam_1d,
            c0_1d,
            cN_1d,
            mask_1d,
            B=B,
            C=C,
            N=N,
            k_stride=k_stride,
            deg=deg,
            cdim=cdim,
            has_mask=has_mask,
            is_split=is_split,
            clamp_rgb=clamp_rgb,
            inline_vm=inline_vm,
            active_deg_1d=active_deg_1d,
            v_gate_1d=v_gate_1d,
            visible_only=visible_only,
            shn_nvfp4=shn_nvfp4,
        )
    if cN_1d.dtype != jnp.float32:
        cN_1d = cN_1d.astype(jnp.float32)
    if active_deg_1d is not None:
        raise ValueError("active_degree requires the coalesced dense Pallas SH forward path")
    num_bases = (deg + 1) ** 2
    block = 128
    bc_total = B * C
    n_blocks = cdiv(N, block)
    out_elems = B * C * N * cdim

    def kernel(m_ref, oc_ref, c0_ref, cN_ref, msk_ref, out_ref):
        bc = mgpu_program_id(0)
        nb = mgpu_program_id(1)
        b_idx = bc // jnp.int32(C)
        n = nb * jnp.int32(block) + mgpu_arange(block, dtype=jnp.int32)
        in_b = n < jnp.int32(N)
        idx = bc * jnp.int32(N) + n
        if has_mask:
            if mask_1d.dtype == jnp.int32:
                idx2 = idx * jnp.int32(2)
                vis = (
                    in_b
                    & (mgpu_load(msk_ref, idx2, mask=in_b, other=0) > jnp.int32(0))
                    & (mgpu_load(msk_ref, idx2 + jnp.int32(1), mask=in_b, other=0) > jnp.int32(0))
                )
            else:
                vis = in_b & (
                    mgpu_load(msk_ref, idx, mask=in_b, other=0, upcast_i8_to_i32=True) != 0
                )
            any_vis = mgpu_any_cta(vis)
        else:
            vis = in_b
            any_vis = jnp.bool_(True)

        def _do_vis(_):
            bn = b_idx * jnp.int32(N) + n
            if deg > 0:
                dx = (
                    mgpu_load(m_ref, bn * jnp.int32(3), mask=vis, other=0.0)
                    - oc_ref[bc * jnp.int32(3)]
                )
                dy = (
                    mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(1), mask=vis, other=0.0)
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(1)]
                )
                dz = (
                    mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(2), mask=vis, other=0.0)
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(2)]
                )
                r2 = dx * dx + dy * dy + dz * dz
                inv_n = jnp.where(
                    r2 > jnp.float32(1e-24),
                    lax.rsqrt(jnp.maximum(r2, jnp.float32(1e-24))),
                    jnp.float32(0.0),
                )
                x, y, z = dx * inv_n, dy * inv_n, dz * inv_n
            else:
                x = mgpu_zeros(block, jnp.float32)
                y = x
                z = x

            bases, _, _, _ = _sh_bases_and_derivs(x, y, z, deg)
            if coeff_mode == 0:
                g_id = idx
            elif coeff_mode == 1:
                g_id = bn
            else:
                g_id = n

            if is_split:
                accs = [
                    bases[0]
                    * mgpu_load(
                        c0_ref,
                        g_id * jnp.int32(cdim) + jnp.int32(ch),
                        mask=vis,
                        other=0.0,
                    )
                    for ch in range(cdim)
                ]
                for k in range(1, num_bases):
                    bk = bases[k]
                    base_k = (g_id * jnp.int32(k_stride - 1) + jnp.int32(k - 1)) * jnp.int32(cdim)
                    for ch in range(cdim):
                        ck = mgpu_load(cN_ref, base_k + jnp.int32(ch), mask=vis, other=0.0)
                        accs[ch] = accs[ch] + bk * ck
            else:
                accs = [mgpu_zeros(block, jnp.float32) for _ in range(cdim)]
                for k in range(num_bases):
                    bk = bases[k]
                    base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
                    for ch in range(cdim):
                        ck = mgpu_load(c0_ref, base_k + jnp.int32(ch), mask=vis, other=0.0)
                        accs[ch] = accs[ch] + bk * ck

            for ch in range(cdim):
                out_v = jnp.where(vis, accs[ch], jnp.float32(0.0))
                if clamp_rgb:
                    out_v = jnp.maximum(out_v + jnp.float32(0.5), jnp.float32(0.0))
                mgpu_store(out_ref, idx * jnp.int32(cdim) + jnp.int32(ch), out_v, mask=in_b)
            return None

        def _do_empty(_):
            fill = mgpu_full(block, 0.5 if clamp_rgb else 0.0, jnp.float32)
            for ch in range(cdim):
                mgpu_store(out_ref, idx * jnp.int32(cdim) + jnp.int32(ch), fill, mask=in_b)
            return None

        if has_mask:
            lax.cond(any_vis, _do_vis, _do_empty, None)
        else:
            _do_vis(None)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((out_elems,), jnp.float32),
        grid=(bc_total, n_blocks),
        compiler_params=None,
    )(means_1d, ocam_1d, c0_1d, cN_1d, mask_1d)


def _sh_dense_bwd_pallas(
    means_1d: Array,
    ocam_1d: Array,
    c0_1d: Array,
    cN_1d: Array,
    mask_1d: Array,
    fwd_out_1d: Array,
    v_out_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    m_elems: int,
    oc_elems: int,
    c0_elems: int,
    cN_elems: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
    single_cam: bool,
    is_split: bool,
    clamp_rgb: bool,
    skip_shN_grad: bool = False,
    compute_cam_grad: bool = True,
    inline_vm: bool = False,
) -> tuple[Array, Array, Array, Array]:
    skip_cn = bool(skip_shN_grad and is_split)
    if deg >= 1 and cdim <= 4 and k_stride <= 25 and direct_coeff_store and single_cam:
        return _sh_dense_bwd_coalesced_pallas(
            means_1d,
            ocam_1d,
            c0_1d,
            cN_1d,
            mask_1d,
            fwd_out_1d,
            v_out_1d,
            B=B,
            C=C,
            N=N,
            m_elems=m_elems,
            oc_elems=oc_elems,
            c0_elems=c0_elems,
            cN_elems=cN_elems,
            k_stride=k_stride,
            deg=deg,
            cdim=cdim,
            has_mask=has_mask,
            is_split=is_split,
            clamp_rgb=clamp_rgb,
            skip_cn=skip_cn,
            compute_cam_grad=compute_cam_grad,
            inline_vm=inline_vm,
        )
    if cN_1d.dtype != jnp.float32:
        cN_1d = cN_1d.astype(jnp.float32)
    num_bases = (deg + 1) ** 2
    block = 128
    bc_total = B * C
    n_blocks = cdiv(N, block)
    need_gm = deg > 0
    need_goc = bool(deg > 0 and compute_cam_grad)
    need_gcN = bool(is_split and (not skip_cn) and (k_stride > 1))

    out_specs: list[tuple[str, int]] = [("gc0", c0_elems)]
    if need_gm:
        out_specs.append(("gm", m_elems))
    if need_goc:
        # Each block writes its camera-origin gradient to a slot of its own; the slots are added
        # in a fixed order after the kernel (bitwise reproducible, unlike atomic adds).
        out_specs.append(("goc", bc_total * n_blocks * 3))
    if need_gcN:
        out_specs.append(("gcN", cN_elems))

    all_direct = direct_coeff_store and (not need_gm or single_cam) and (not need_goc)
    ro_args = (means_1d, ocam_1d, c0_1d, cN_1d, mask_1d, fwd_out_1d, v_out_1d)
    n_ro = len(ro_args)
    n_out = len(out_specs)
    zero_bufs = () if all_direct else mgpu_zero_buffers([sz for _, sz in out_specs])

    def kernel(*k_args):
        m_ref, oc_ref, c0_ref, cN_ref, msk_ref, fout_ref, vout_ref = k_args[:n_ro]
        out_refs = k_args[n_ro:] if all_direct else k_args[n_ro + n_out :]
        out_map = {name: ref for (name, _), ref in zip(out_specs, out_refs, strict=True)}
        gc0_ref = out_map["gc0"]
        gm_ref = out_map.get("gm")
        goc_ref = out_map.get("goc")
        gcN_ref = out_map.get("gcN")

        bc = mgpu_program_id(0)
        nb = mgpu_program_id(1)
        b_idx = bc // jnp.int32(C)
        n = nb * jnp.int32(block) + mgpu_arange(block, dtype=jnp.int32)
        in_b = n < jnp.int32(N)
        idx = bc * jnp.int32(N) + n
        bn = b_idx * jnp.int32(N) + n
        if coeff_mode == 0:
            g_id = idx
        elif coeff_mode == 1:
            g_id = bn
        else:
            g_id = n

        if has_mask:
            if mask_1d.dtype == jnp.int32:
                idx2 = idx * jnp.int32(2)
                vis = (
                    in_b
                    & (mgpu_load(msk_ref, idx2, mask=in_b, other=0) > jnp.int32(0))
                    & (mgpu_load(msk_ref, idx2 + jnp.int32(1), mask=in_b, other=0) > jnp.int32(0))
                )
            else:
                vis = in_b & (
                    mgpu_load(msk_ref, idx, mask=in_b, other=0, upcast_i8_to_i32=True) != 0
                )
        else:
            vis = in_b

        v_chs = []
        v_abs_sum = mgpu_zeros(block, jnp.float32)
        for ch in range(cdim):
            v_ch = mgpu_load(
                vout_ref,
                idx * jnp.int32(cdim) + jnp.int32(ch),
                mask=vis,
                other=0.0,
            )
            if clamp_rgb:
                f_ch = mgpu_load(
                    fout_ref,
                    idx * jnp.int32(cdim) + jnp.int32(ch),
                    mask=vis,
                    other=0.0,
                )
                v_ch = jnp.where(f_ch > jnp.float32(0.0), v_ch, jnp.float32(0.0))
            v_ch = jnp.where(vis, v_ch, jnp.float32(0.0))
            v_chs.append(v_ch)
            v_abs_sum = v_abs_sum + jnp.abs(v_ch)

        act = vis & (v_abs_sum > jnp.float32(0.0))
        any_act = mgpu_any_cta(act)
        store_mask = in_b if all_direct else act
        z0 = jnp.float32(0.0)

        def _do_zero_direct(_):
            zb = mgpu_zeros(block, jnp.float32)
            if is_split:
                for ch in range(cdim):
                    mgpu_store(gc0_ref, g_id * jnp.int32(cdim) + jnp.int32(ch), zb, mask=in_b)
                if gcN_ref is not None:
                    for k in range(1, k_stride):
                        base_k = (g_id * jnp.int32(k_stride - 1) + jnp.int32(k - 1)) * jnp.int32(
                            cdim
                        )
                        for ch in range(cdim):
                            mgpu_store(gcN_ref, base_k + jnp.int32(ch), zb, mask=in_b)
            else:
                for k in range(k_stride):
                    base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
                    for ch in range(cdim):
                        mgpu_store(gc0_ref, base_k + jnp.int32(ch), zb, mask=in_b)
            if gm_ref is not None:
                mgpu_store(gm_ref, bn * jnp.int32(3), zb, mask=in_b)
                mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(1), zb, mask=in_b)
                mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(2), zb, mask=in_b)
            return None

        def _do_bwd(_):
            if deg > 0:
                dx = (
                    mgpu_load(m_ref, bn * jnp.int32(3), mask=act, other=0.0)
                    - oc_ref[bc * jnp.int32(3)]
                )
                dy = (
                    mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(1), mask=act, other=0.0)
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(1)]
                )
                dz = (
                    mgpu_load(m_ref, bn * jnp.int32(3) + jnp.int32(2), mask=act, other=0.0)
                    - oc_ref[bc * jnp.int32(3) + jnp.int32(2)]
                )
                r2 = dx * dx + dy * dy + dz * dz
                inv_n = jnp.where(
                    r2 > jnp.float32(1e-24),
                    lax.rsqrt(jnp.maximum(r2, jnp.float32(1e-24))),
                    jnp.float32(0.0),
                )
                x, y, z = dx * inv_n, dy * inv_n, dz * inv_n
            else:
                inv_n = mgpu_zeros(block, jnp.float32)
                x = y = z = inv_n

            bases, dbx, dby, dbz = _sh_bases_and_derivs(x, y, z, deg)

            vgx = mgpu_zeros(block, jnp.float32)
            vgy = mgpu_zeros(block, jnp.float32)
            vgz = mgpu_zeros(block, jnp.float32)
            zb = mgpu_zeros(block, jnp.float32)

            if is_split:
                b0 = bases[0]
                for ch in range(cdim):
                    c0_idx = g_id * jnp.int32(cdim) + jnp.int32(ch)
                    g0_val = jnp.where(act, b0 * v_chs[ch], z0) if all_direct else (b0 * v_chs[ch])
                    if direct_coeff_store:
                        mgpu_store(gc0_ref, c0_idx, g0_val, mask=store_mask)
                    else:
                        mgpu_atomic_add(gc0_ref, c0_idx, g0_val, mask=act)
                for k in range(1, num_bases):
                    bk = bases[k]
                    bx_k = dbx[k]
                    by_k = dby[k]
                    bz_k = dbz[k]
                    base_k = (g_id * jnp.int32(k_stride - 1) + jnp.int32(k - 1)) * jnp.int32(cdim)
                    vc_sum = mgpu_zeros(block, jnp.float32)
                    for ch in range(cdim):
                        c_idx = base_k + jnp.int32(ch)
                        if gcN_ref is not None:
                            gk_val = (
                                jnp.where(act, bk * v_chs[ch], z0)
                                if all_direct
                                else (bk * v_chs[ch])
                            )
                            if direct_coeff_store:
                                mgpu_store(gcN_ref, c_idx, gk_val, mask=store_mask)
                            else:
                                mgpu_atomic_add(gcN_ref, c_idx, gk_val, mask=act)
                        if deg > 0:
                            ck = mgpu_load(cN_ref, c_idx, mask=act, other=0.0)
                            vc_sum = vc_sum + v_chs[ch] * ck
                    if deg > 0:
                        vgx = vgx + vc_sum * bx_k
                        vgy = vgy + vc_sum * by_k
                        vgz = vgz + vc_sum * bz_k
                if all_direct and gcN_ref is not None:
                    for k in range(num_bases, k_stride):
                        base_k = (g_id * jnp.int32(k_stride - 1) + jnp.int32(k - 1)) * jnp.int32(
                            cdim
                        )
                        for ch in range(cdim):
                            mgpu_store(gcN_ref, base_k + jnp.int32(ch), zb, mask=in_b)
            else:
                for k in range(num_bases):
                    bk = bases[k]
                    base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
                    vc_sum = mgpu_zeros(block, jnp.float32)
                    for ch in range(cdim):
                        c_idx = base_k + jnp.int32(ch)
                        gk_val = (
                            jnp.where(act, bk * v_chs[ch], z0) if all_direct else (bk * v_chs[ch])
                        )
                        if direct_coeff_store:
                            mgpu_store(gc0_ref, c_idx, gk_val, mask=store_mask)
                        else:
                            mgpu_atomic_add(gc0_ref, c_idx, gk_val, mask=act)
                        if deg > 0 and k > 0:
                            ck = mgpu_load(c0_ref, c_idx, mask=act, other=0.0)
                            vc_sum = vc_sum + v_chs[ch] * ck
                    if deg > 0 and k > 0:
                        vgx = vgx + vc_sum * dbx[k]
                        vgy = vgy + vc_sum * dby[k]
                        vgz = vgz + vc_sum * dbz[k]
                if all_direct:
                    for k in range(num_bases, k_stride):
                        base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
                        for ch in range(cdim):
                            mgpu_store(gc0_ref, base_k + jnp.int32(ch), zb, mask=in_b)

            if gm_ref is not None:
                dot = vgx * x + vgy * y + vgz * z
                gd0 = jnp.where(act, (vgx - dot * x) * inv_n, z0)
                gd1 = jnp.where(act, (vgy - dot * y) * inv_n, z0)
                gd2 = jnp.where(act, (vgz - dot * z) * inv_n, z0)
                if single_cam:
                    mgpu_store(gm_ref, bn * jnp.int32(3), gd0, mask=store_mask)
                    mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(1), gd1, mask=store_mask)
                    mgpu_store(gm_ref, bn * jnp.int32(3) + jnp.int32(2), gd2, mask=store_mask)
                else:
                    mgpu_atomic_add(gm_ref, bn * jnp.int32(3), gd0, mask=act)
                    mgpu_atomic_add(gm_ref, bn * jnp.int32(3) + jnp.int32(1), gd1, mask=act)
                    mgpu_atomic_add(gm_ref, bn * jnp.int32(3) + jnp.int32(2), gd2, mask=act)

                if goc_ref is not None:
                    goc0_s = jnp.float32(-1.0) * jnp.sum(gd0)
                    goc1_s = jnp.float32(-1.0) * jnp.sum(gd1)
                    goc2_s = jnp.float32(-1.0) * jnp.sum(gd2)
                    slot = (bc * jnp.int32(n_blocks) + nb) * jnp.int32(3)
                    mgpu_store(goc_ref, slot, goc0_s)
                    mgpu_store(goc_ref, slot + jnp.int32(1), goc1_s)
                    mgpu_store(goc_ref, slot + jnp.int32(2), goc2_s)
            return None

        lax.cond(any_act, _do_bwd, _do_zero_direct if all_direct else (lambda _: None), None)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for _, sz in out_specs),
        grid=(bc_total, n_blocks),
        input_output_aliases=None if all_direct else {n_ro + i: i for i in range(n_out)},
        compiler_params=None,
    )(*ro_args, *zero_bufs)
    res_t = tuple(res) if isinstance(res, (tuple, list)) else (res,)
    out_map_r = {name: arr for (name, _), arr in zip(out_specs, res_t, strict=True)}
    z1 = jnp.zeros((1,), dtype=jnp.float32)
    gm_ret = out_map_r.get("gm")
    if gm_ret is None:
        gm_ret = jnp.zeros((m_elems,), dtype=jnp.float32)
    goc_ret = out_map_r.get("goc")
    if goc_ret is None:
        goc_ret = jnp.zeros((oc_elems,), dtype=jnp.float32) if compute_cam_grad else z1
    else:
        goc_ret = _fixed_order_sum(goc_ret.reshape(bc_total, n_blocks, 3), axis=1).reshape(-1)
        goc_ret = jnp.pad(goc_ret, (0, oc_elems - goc_ret.shape[0]))
    return gm_ret, goc_ret, out_map_r["gc0"], out_map_r.get("gcN", z1)


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(7, 32)),
)
@vary_outputs
def _sh_dense_pallas_op(
    m_flat,
    oc_flat,
    c0_flat,
    cN_flat,
    msk_flat,
    act_deg_flat,
    v_gate_flat,
    B: int,
    C: int,
    N: int,
    m_elems: int,
    oc_elems: int,
    c0_elems: int,
    cN_elems: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
    single_cam: bool,
    is_split: bool,
    clamp_rgb: bool,
    skip_shN_grad: bool,
    compute_cam_grad: bool,
    defer_bwd: bool,
    visible_only: bool,
    inline_vm: bool,
    has_act_deg: bool,
    has_v_gate: bool,
    shn_nvfp4: bool,
    cN_is_bf16: bool,
):
    del (
        m_elems,
        oc_elems,
        c0_elems,
        cN_elems,
        direct_coeff_store,
        single_cam,
        skip_shN_grad,
        compute_cam_grad,
        defer_bwd,
        visible_only,
        cN_is_bf16,
    )
    return _sh_dense_fwd_pallas(
        m_flat,
        oc_flat,
        c0_flat,
        cN_flat,
        msk_flat,
        B=B,
        C=C,
        N=N,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        is_split=is_split,
        clamp_rgb=clamp_rgb,
        inline_vm=inline_vm,
        active_deg_1d=act_deg_flat if (has_act_deg or has_v_gate) else None,
        v_gate_1d=v_gate_flat if has_v_gate else None,
        shn_nvfp4=shn_nvfp4,
    )


def _sh_dense_pallas_fwd(
    m_flat,
    oc_flat,
    c0_flat,
    cN_flat,
    msk_flat,
    act_deg_flat,
    v_gate_flat,
    B,
    C,
    N,
    m_elems,
    oc_elems,
    c0_elems,
    cN_elems,
    k_stride,
    deg,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
    single_cam,
    is_split,
    clamp_rgb,
    skip_shN_grad,
    compute_cam_grad,
    defer_bwd,
    visible_only,
    inline_vm,
    has_act_deg,
    has_v_gate,
    shn_nvfp4,
    cN_is_bf16,
):
    del (
        m_elems,
        oc_elems,
        c0_elems,
        cN_elems,
        direct_coeff_store,
        single_cam,
        skip_shN_grad,
        compute_cam_grad,
        cN_is_bf16,
    )
    out = _sh_dense_fwd_pallas(
        m_flat,
        oc_flat,
        c0_flat,
        cN_flat,
        msk_flat,
        B=B,
        C=C,
        N=N,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        is_split=is_split,
        clamp_rgb=clamp_rgb,
        inline_vm=inline_vm,
        active_deg_1d=act_deg_flat if (has_act_deg or has_v_gate) else None,
        v_gate_1d=v_gate_flat if has_v_gate else None,
        visible_only=visible_only,
        shn_nvfp4=shn_nvfp4,
    )
    if defer_bwd:
        z1 = jnp.zeros((1,), dtype=jnp.float32)
        return out, (z1, z1, z1, z1, z1, z1)
    return out, (
        m_flat,
        oc_flat,
        c0_flat,
        cN_flat,
        msk_flat,
        out if clamp_rgb else jnp.zeros((1,), dtype=jnp.float32),
    )


def _sh_dense_pallas_bwd(
    B,
    C,
    N,
    m_elems,
    oc_elems,
    c0_elems,
    cN_elems,
    k_stride,
    deg,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
    single_cam,
    is_split,
    clamp_rgb,
    skip_shN_grad,
    compute_cam_grad,
    defer_bwd,
    visible_only,
    inline_vm,
    has_act_deg,
    has_v_gate,
    shn_nvfp4,
    cN_is_bf16,
    res,
    v_out,
):
    del has_act_deg, has_v_gate, visible_only, shn_nvfp4
    cN_grad_dtype = jnp.bfloat16 if cN_is_bf16 else jnp.float32
    if defer_bwd:
        return (
            jnp.broadcast_to(jnp.float32(0.0), (m_elems,)),
            jnp.broadcast_to(jnp.float32(0.0), (max(B * C * 16, 1) if inline_vm else oc_elems,)),
            v_out.astype(jnp.float32).reshape(-1),
            jnp.broadcast_to(jnp.zeros((), dtype=cN_grad_dtype), (cN_elems,)),
            None,
            None,
            None,
        )
    m_flat, oc_flat, c0_flat, cN_flat, msk_flat, fwd_out = res
    gm, goc, gc0, gcN = _sh_dense_bwd_pallas(
        m_flat,
        oc_flat,
        c0_flat,
        cN_flat,
        msk_flat,
        fwd_out,
        v_out.astype(jnp.float32).reshape(-1),
        B=B,
        C=C,
        N=N,
        m_elems=m_elems,
        oc_elems=oc_elems,
        c0_elems=c0_elems,
        cN_elems=cN_elems,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        direct_coeff_store=direct_coeff_store,
        single_cam=single_cam,
        is_split=is_split,
        clamp_rgb=clamp_rgb,
        skip_shN_grad=skip_shN_grad,
        compute_cam_grad=compute_cam_grad,
        inline_vm=inline_vm,
    )
    if not compute_cam_grad:
        goc_ret = jnp.broadcast_to(jnp.float32(0.0), oc_flat.shape)
    elif inline_vm:
        # Exact VJP of o_cam = -R^T @ t back into flattened (B*C, 4, 4) viewmats.
        vm_b = oc_flat.reshape(B * C, 4, 4)
        goc_b = goc.reshape(B * C, 3)
        R_b = vm_b[:, :3, :3]
        t_b = vm_b[:, :3, 3]
        g_R = -t_b[:, :, None] * goc_b[:, None, :]
        g_t = -jnp.einsum("bij,bj->bi", R_b, goc_b, precision=jax.lax.Precision.HIGHEST)
        g_vm = jnp.zeros_like(vm_b).at[:, :3, :3].set(g_R).at[:, :3, 3].set(g_t)
        goc_ret = g_vm.reshape(-1)
    else:
        goc_ret = goc
    gcN_ret = (
        jnp.broadcast_to(jnp.zeros((), dtype=cN_grad_dtype), cN_flat.shape)
        if (skip_shN_grad and is_split)
        else (gcN.astype(cN_grad_dtype) if cN_is_bf16 else gcN)
    )
    return gm, goc_ret, gc0, gcN_ret, None, None, None


_sh_dense_pallas_op.defvjp(vma_fwd(_sh_dense_pallas_fwd), vma_bwd(_sh_dense_pallas_bwd))


def _compute_o_cam(viewmats: Array, viewmats_rs: Array | None) -> Array:
    p = jax.lax.Precision.HIGHEST
    R = viewmats[..., :3, :3].astype(jnp.float32)
    t = viewmats[..., :3, 3].astype(jnp.float32)
    o_start = -jnp.einsum("...ji,...j->...i", R, t, precision=p)
    if viewmats_rs is None:
        return o_start
    R_end = viewmats_rs[..., :3, :3].astype(jnp.float32)
    t_end = viewmats_rs[..., :3, 3].astype(jnp.float32)
    o_end = -jnp.einsum("...ji,...j->...i", R_end, t_end, precision=p)
    return 0.5 * (o_start + o_end)


def _sh_view_dirs(
    means: Array,
    viewmats: Array,
    viewmats_rs: Array | None,
    batch_ids: Array | None,
    camera_ids: Array | None,
    gaussian_ids: Array | None,
) -> Array:
    o_cam = _compute_o_cam(viewmats, viewmats_rs)
    if gaussian_ids is not None:
        g_idx = gaussian_ids.astype(jnp.int32)
        c_idx = jnp.zeros_like(g_idx) if camera_ids is None else camera_ids.astype(jnp.int32)
        b_idx = jnp.zeros_like(g_idx) if batch_ids is None else batch_ids.astype(jnp.int32)
        m_flat = means.reshape((-1, means.shape[-2], 3))
        n_cams = int(o_cam.shape[-2])
        # Every packed entry reads its camera's origin, so the gradient of a plain gather would
        # be a scatter-add of all entries into a few rows, in no fixed order on GPU.
        o_sel = _take_fixed_order(o_cam.reshape((-1, 3)), b_idx * n_cams + c_idx)
        return m_flat[b_idx, g_idx] - o_sel
    return means[..., None, :, :] - o_cam[..., :, None, :]


def _sh_dirs_fwd_pallas(
    dirs_1d: Array,
    coeffs_1d: Array,
    mask_1d: Array,
    *,
    m_count: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
) -> Array:
    num_bases = (deg + 1) ** 2
    block = 128
    n_blocks = cdiv(m_count, block)
    out_elems = m_count * cdim

    def kernel(d_ref, c_ref, msk_ref, out_ref):
        nb = mgpu_program_id(0)
        idx = nb * jnp.int32(block) + mgpu_arange(block, dtype=jnp.int32)
        in_b = idx < jnp.int32(m_count)
        if has_mask:
            vis = in_b & (mgpu_load(msk_ref, idx, mask=in_b, other=0, upcast_i8_to_i32=True) != 0)
        else:
            vis = in_b
        z0 = jnp.float32(0.0)
        if deg > 0:
            dx = mgpu_load(d_ref, idx * jnp.int32(3), mask=vis, other=z0)
            dy = mgpu_load(d_ref, idx * jnp.int32(3) + jnp.int32(1), mask=vis, other=z0)
            dz = mgpu_load(d_ref, idx * jnp.int32(3) + jnp.int32(2), mask=vis, other=z0)
            r2 = dx * dx + dy * dy + dz * dz
            inv_n = jnp.where(
                r2 > jnp.float32(1e-24),
                lax.rsqrt(jnp.maximum(r2, jnp.float32(1e-24))),
                z0,
            )
            x, y, z = dx * inv_n, dy * inv_n, dz * inv_n
        else:
            x = mgpu_zeros(block, jnp.float32)
            y = x
            z = x

        bases, _, _, _ = _sh_bases_and_derivs(x, y, z, deg)
        if coeff_mode == 0:
            g_id = idx
        elif coeff_mode == 1:
            bc = idx // jnp.int32(n_gauss)
            b_idx = bc // jnp.int32(n_cams)
            n = idx - bc * jnp.int32(n_gauss)
            g_id = b_idx * jnp.int32(n_gauss) + n
        else:
            g_id = idx % jnp.int32(n_gauss)

        accs = [mgpu_zeros(block, jnp.float32) for _ in range(cdim)]
        for k in range(num_bases):
            bk = bases[k]
            base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
            for ch in range(cdim):
                ck = mgpu_load(c_ref, base_k + jnp.int32(ch), mask=vis, other=z0)
                accs[ch] = accs[ch] + bk * ck

        out_base = idx * jnp.int32(cdim)
        for ch in range(cdim):
            mgpu_store(out_ref, out_base + jnp.int32(ch), jnp.where(vis, accs[ch], z0), mask=in_b)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((out_elems,), jnp.float32),
        grid=(n_blocks,),
    )(dirs_1d, coeffs_1d, mask_1d)


def _sh_dirs_bwd_pallas(
    dirs_1d: Array,
    coeffs_1d: Array,
    mask_1d: Array,
    v_out_1d: Array,
    *,
    m_count: int,
    c_total_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
) -> tuple[Array, Array]:
    num_bases = (deg + 1) ** 2
    block = 128
    n_blocks = cdiv(m_count, block)
    d_elems = max(m_count * 3, 1)
    c_elems = max(c_total_elems, 1)

    if direct_coeff_store and k_stride == num_bases and c_elems == m_count * k_stride * cdim:
        zero_bufs: tuple[Array, ...] = ()
        aliases: dict[int, int] | None = None
    else:
        zero_bufs = mgpu_zero_buffers([c_elems])
        aliases = {4: 1}

    def kernel(*k_args):
        d_ref, c_ref, msk_ref, v_ref = k_args[:4]
        off = 4 + len(zero_bufs)
        gd_ref, gc_ref = k_args[off], k_args[off + 1]
        nb = mgpu_program_id(0)
        idx = nb * jnp.int32(block) + mgpu_arange(block, dtype=jnp.int32)
        in_b = idx < jnp.int32(m_count)
        if has_mask:
            vis = in_b & (mgpu_load(msk_ref, idx, mask=in_b, other=0, upcast_i8_to_i32=True) != 0)
        else:
            vis = in_b
        z0 = jnp.float32(0.0)
        if deg > 0:
            dx = mgpu_load(d_ref, idx * jnp.int32(3), mask=vis, other=z0)
            dy = mgpu_load(d_ref, idx * jnp.int32(3) + jnp.int32(1), mask=vis, other=z0)
            dz = mgpu_load(d_ref, idx * jnp.int32(3) + jnp.int32(2), mask=vis, other=z0)
            r2 = dx * dx + dy * dy + dz * dz
            inv_n = jnp.where(
                r2 > jnp.float32(1e-24),
                lax.rsqrt(jnp.maximum(r2, jnp.float32(1e-24))),
                z0,
            )
            x, y, z = dx * inv_n, dy * inv_n, dz * inv_n
        else:
            x = mgpu_zeros(block, jnp.float32)
            y = x
            z = x
            inv_n = x

        bases, dbx, dby, dbz = _sh_bases_and_derivs(x, y, z, deg)
        if coeff_mode == 0:
            g_id = idx
        elif coeff_mode == 1:
            bc = idx // jnp.int32(n_gauss)
            b_idx = bc // jnp.int32(n_cams)
            n = idx - bc * jnp.int32(n_gauss)
            g_id = b_idx * jnp.int32(n_gauss) + n
        else:
            g_id = idx % jnp.int32(n_gauss)

        v_base = idx * jnp.int32(cdim)
        v_chs = [
            jnp.where(vis, mgpu_load(v_ref, v_base + jnp.int32(ch), mask=vis, other=z0), z0)
            for ch in range(cdim)
        ]

        vgx = mgpu_zeros(block, jnp.float32)
        vgy = vgx
        vgz = vgx
        for k in range(num_bases):
            bk = bases[k]
            base_k = (g_id * jnp.int32(k_stride) + jnp.int32(k)) * jnp.int32(cdim)
            vc_sum = mgpu_zeros(block, jnp.float32)
            for ch in range(cdim):
                c_idx = base_k + jnp.int32(ch)
                gk_val = jnp.where(vis, bk * v_chs[ch], z0)
                if direct_coeff_store:
                    mgpu_store(gc_ref, c_idx, gk_val, mask=in_b)
                else:
                    mgpu_atomic_add(gc_ref, c_idx, gk_val, mask=vis)
                if deg > 0 and k > 0:
                    ck = mgpu_load(c_ref, c_idx, mask=vis, other=z0)
                    vc_sum = vc_sum + v_chs[ch] * ck
            if deg > 0 and k > 0:
                vgx = vgx + vc_sum * dbx[k]
                vgy = vgy + vc_sum * dby[k]
                vgz = vgz + vc_sum * dbz[k]

        if deg > 0:
            dot = vgx * x + vgy * y + vgz * z
            gd0 = jnp.where(vis, (vgx - dot * x) * inv_n, z0)
            gd1 = jnp.where(vis, (vgy - dot * y) * inv_n, z0)
            gd2 = jnp.where(vis, (vgz - dot * z) * inv_n, z0)
        else:
            gd0 = mgpu_zeros(block, jnp.float32)
            gd1 = gd0
            gd2 = gd0
        mgpu_store(gd_ref, idx * jnp.int32(3), gd0, mask=in_b)
        mgpu_store(gd_ref, idx * jnp.int32(3) + jnp.int32(1), gd1, mask=in_b)
        mgpu_store(gd_ref, idx * jnp.int32(3) + jnp.int32(2), gd2, mask=in_b)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((d_elems,), jnp.float32),
            jax.ShapeDtypeStruct((c_elems,), jnp.float32),
        ),
        grid=(n_blocks,),
        input_output_aliases=aliases,
    )(dirs_1d, coeffs_1d, mask_1d, v_out_1d, *zero_bufs)


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
)
@vary_outputs
def _sh_dirs_pallas_op(
    dirs_1d,
    coeffs_1d,
    mask_1d,
    m_count: int,
    c_total_elems: int,
    n_cams: int,
    n_gauss: int,
    k_stride: int,
    deg: int,
    cdim: int,
    coeff_mode: int,
    has_mask: bool,
    direct_coeff_store: bool,
):
    del c_total_elems, direct_coeff_store
    return _sh_dirs_fwd_pallas(
        dirs_1d,
        coeffs_1d,
        mask_1d,
        m_count=m_count,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
    )


def _sh_dirs_pallas_fwd(
    dirs_1d,
    coeffs_1d,
    mask_1d,
    m_count,
    c_total_elems,
    n_cams,
    n_gauss,
    k_stride,
    deg,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
):
    out = _sh_dirs_fwd_pallas(
        dirs_1d,
        coeffs_1d,
        mask_1d,
        m_count=m_count,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
    )
    return out, (dirs_1d, coeffs_1d, mask_1d)


def _sh_dirs_pallas_bwd(
    m_count,
    c_total_elems,
    n_cams,
    n_gauss,
    k_stride,
    deg,
    cdim,
    coeff_mode,
    has_mask,
    direct_coeff_store,
    res,
    v_out,
):
    dirs_1d, coeffs_1d, mask_1d = res
    gd, gc = _sh_dirs_bwd_pallas(
        dirs_1d,
        coeffs_1d,
        mask_1d,
        v_out.astype(jnp.float32).reshape(-1),
        m_count=m_count,
        c_total_elems=c_total_elems,
        n_cams=n_cams,
        n_gauss=n_gauss,
        k_stride=k_stride,
        deg=deg,
        cdim=cdim,
        coeff_mode=coeff_mode,
        has_mask=has_mask,
        direct_coeff_store=direct_coeff_store,
    )
    return gd, gc, None


_sh_dirs_pallas_op.defvjp(vma_fwd(_sh_dirs_pallas_fwd), vma_bwd(_sh_dirs_pallas_bwd))


def spherical_harmonics_pallas(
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
    active_degree: Array | None = None,
    shn_v_gate: tuple[Array, Array] | None = None,
    shn_nvfp4: bool = False,
) -> Array:
    """Pallas Mosaic GPU spherical harmonics (degrees 0..4, FP32/FP16/BF16, dense & packed)."""
    if not 0 <= degrees_to_use <= 4:
        raise ValueError(f"degrees_to_use must be in [0, 4], got {degrees_to_use}")
    num_bases = (degrees_to_use + 1) ** 2
    is_split = isinstance(coeffs, tuple)

    # Dense fast path (handles 3DGS / 2DGS / 3DGUT training, rendering, and rolling shutter)
    if gaussian_ids is None and means.shape[:-2] == viewmats.shape[:-3]:
        batch_shape = means.shape[:-2]
        B = int(math.prod(batch_shape)) if batch_shape else 1
        n_cams = int(viewmats.shape[-3])
        n_gauss = int(means.shape[-2])
        out_batch_shape = (*batch_shape, n_cams, n_gauss)
        if is_split:
            sh0, shN = coeffs[0], coeffs[1]
            c_lead_ok = int(sh0.shape[-2]) == 1
            k_stride = int(sh0.shape[-2]) + int(shN.shape[-2])
            cdim = int(sh0.shape[-1])
            c_lead = sh0.shape[:-2]
            c_dtype = sh0.dtype
        else:
            c_lead_ok = True
            k_stride = int(coeffs.shape[-2])
            cdim = int(coeffs.shape[-1])
            c_lead = coeffs.shape[:-2]
            c_dtype = coeffs.dtype
        if k_stride < num_bases:
            raise ValueError(
                f"coeffs needs at least {num_bases} bases for degree {degrees_to_use}, "
                f"got {k_stride}"
            )
        if B * n_cams * n_gauss == 0:
            return jnp.zeros((*out_batch_shape, cdim), dtype=jnp.float32)

        coeff_mode: int | None = None
        if c_lead_ok:
            if c_lead == out_batch_shape:
                coeff_mode = 0
            elif c_lead == (*batch_shape, n_gauss) or (
                len(c_lead) == len(out_batch_shape)
                and c_lead[:-2] == batch_shape
                and c_lead[-2] == 1
                and c_lead[-1] == n_gauss
            ):
                coeff_mode = 1
            elif c_lead == (n_gauss,) or (
                len(c_lead) >= 1 and all(d == 1 for d in c_lead[:-1]) and c_lead[-1] == n_gauss
            ):
                coeff_mode = 2
        if coeff_mode is not None:
            direct_coeff_store = (
                coeff_mode == 0
                or (coeff_mode == 1 and n_cams == 1)
                or (coeff_mode == 2 and B * n_cams == 1)
            )

            vm_o = viewmats if compute_cam_grad else jax.lax.stop_gradient(viewmats)
            vm_rs_o = (
                viewmats_rs
                if (viewmats_rs is None or compute_cam_grad)
                else jax.lax.stop_gradient(viewmats_rs)
            )
            inline_vm = bool(
                viewmats_rs is None
                and degrees_to_use >= 1
                and cdim <= 4
                and k_stride <= 25
                and direct_coeff_store
                and n_cams == 1
            )
            if inline_vm:
                oc_flat = vm_o.astype(jnp.float32).reshape(-1)
                oc_grad_elems = max(B * n_cams * 3, 1)
            else:
                ocam = _compute_o_cam(vm_o, vm_rs_o)
                oc_flat = ocam.astype(jnp.float32).reshape(-1)
                oc_grad_elems = max(int(oc_flat.size), 1)

            m_flat = means.astype(jnp.float32).reshape(-1)
            use_rad_mask = (
                radii_mask is not None
                and radii_mask.dtype == jnp.int32
                and radii_mask.shape == (*out_batch_shape, 2)
            )
            has_mask = use_rad_mask or (masks is not None)
            if use_rad_mask:
                assert radii_mask is not None
                mask_arg = radii_mask.reshape(-1)
            elif masks is not None:
                mask_arg = jnp.broadcast_to(masks, out_batch_shape).astype(jnp.int8).reshape(-1)
            else:
                mask_arg = jnp.zeros((1,), dtype=jnp.int8)
            if is_split:
                c0_flat = coeffs[0].astype(jnp.float32).reshape(-1)
                coalesced_ok = (
                    degrees_to_use >= 1 and cdim <= 4 and k_stride <= 25 and direct_coeff_store
                )
                cN_is_bf16 = bool(
                    coalesced_ok
                    and coeffs[1].size > 0
                    and coeffs[0].dtype == jnp.float32
                    and coeffs[1].dtype == jnp.bfloat16
                )
                cN_flat = (
                    coeffs[1].reshape(-1)
                    if cN_is_bf16
                    else (
                        coeffs[1].astype(jnp.float32).reshape(-1)
                        if coeffs[1].size > 0
                        else jnp.zeros((1,), dtype=jnp.float32)
                    )
                )
                c0_elems = max(int(c0_flat.size), 1)
                cN_elems = max(int(cN_flat.size), 1)
                eff_shn_nvfp4 = bool(shn_nvfp4 and coalesced_ok and _is_blackwell())
            else:
                c0_flat = coeffs.astype(jnp.float32).reshape(-1)
                cN_flat = jnp.zeros((1,), dtype=jnp.float32)
                c0_elems = max(int(c0_flat.size), 1)
                cN_elems = 1
                cN_is_bf16 = False
                eff_shn_nvfp4 = False
            if defer_bwd and not (
                is_split
                and c_dtype == jnp.float32
                and n_cams == 1
                and direct_coeff_store
                and int(c0_flat.size) == B * n_cams * n_gauss * cdim
            ):
                raise ValueError(
                    "defer_bwd needs split float32 sh0 (with float32/bfloat16 shN) of a single camera"
                )

            if active_degree is not None and not defer_bwd:
                raise ValueError("active_degree requires defer_bwd=True")
            has_act_deg = active_degree is not None
            has_v_gate = shn_v_gate is not None
            if has_v_gate and not (defer_bwd and has_mask and is_split and B * n_cams == 1):
                raise ValueError(
                    "shn_v_gate requires single-camera masked split SH with defer_bwd=True"
                )
            meta_deg: list[Array] = []
            if active_degree is not None:
                meta_deg.append(jnp.asarray(active_degree, dtype=jnp.int32).reshape(1))
            if shn_v_gate is not None:
                vg_arr, vg_thr = shn_v_gate
                meta_deg.append(
                    jax.lax.bitcast_convert_type(
                        jnp.asarray(vg_thr, dtype=jnp.float32).reshape(1), jnp.int32
                    )
                )
                v_gate_arg = jnp.asarray(vg_arr, dtype=jnp.float32).reshape(-1)
            else:
                v_gate_arg = jnp.zeros((1,), dtype=jnp.float32)
            act_deg_arg = (
                jnp.concatenate(meta_deg, axis=0) if meta_deg else jnp.zeros((1,), dtype=jnp.int32)
            )
            out_flat = _sh_dense_pallas_op(
                m_flat,
                oc_flat,
                c0_flat,
                cN_flat,
                mask_arg,
                act_deg_arg,
                v_gate_arg,
                B,
                n_cams,
                n_gauss,
                max(int(m_flat.size), 1),
                oc_grad_elems,
                c0_elems,
                cN_elems,
                k_stride,
                degrees_to_use,
                cdim,
                coeff_mode,
                has_mask,
                direct_coeff_store,
                n_cams == 1,
                is_split,
                clamp_rgb,
                bool(skip_shN_grad and is_split),
                bool(compute_cam_grad),
                bool(defer_bwd),
                bool(visible_only and defer_bwd and use_rad_mask),
                inline_vm,
                has_act_deg,
                has_v_gate,
                eff_shn_nvfp4,
                cN_is_bf16,
            )
            return out_flat.reshape(*out_batch_shape, cdim)

    # Packed / broadcast Pallas Mosaic GPU path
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
    out_flat = _sh_dirs_pallas_op(
        dirs.astype(jnp.float32).reshape(-1),
        coeffs_arr.astype(jnp.float32).reshape(-1),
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


__all__ = ["spherical_harmonics_pallas"]
