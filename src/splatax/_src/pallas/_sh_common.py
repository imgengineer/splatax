# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared spherical harmonics basis, derivative, and view-dir MLIR helpers."""

from __future__ import annotations

from collections.abc import Callable

import jax
import jax.numpy as jnp
from jax import (
    Array,
)
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    llvm,
    math as math_d,
    memref as memref_d,
    scf,
)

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
from ._ptx import _load_as_f32, _memref_ptr, _ptx_rsqrt_approx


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
) -> list[ir.Value]:
    """SH bases in the normalized view direction for both dense and compact RGB."""
    idx_ty = ir.IndexType.get()
    f32 = ir.F32Type.get()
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
    return _mlir_sh_bases_eval(x, y, z, deg)


def _mlir_sh_color(
    sh0: list[ir.Value],
    shN_r: ir.Value,
    row: ir.Value,
    view_bases: Callable[[], list[ir.Value]],
    bands: int,
    degree: ir.Value,
) -> list[ir.Value]:
    """Color of Gaussian ``row`` (index), clamped to at least 0.

    ``sh0`` are its loaded coefficients of degree 0. The other ``bands`` coefficients, float32 or
    float16, are loaded only up to ``degree`` (int32), which may be smaller than the degree that
    they are for. ``view_bases`` loads the position and evaluates the basis functions.
    """
    index, i32 = ir.IndexType.get(), ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    zero, half = arith.constant(f32, 0.0), arith.constant(f32, 0.5)
    first = arith.muli(row, arith.constant(index, 3 * bands))
    bases: list[ir.Value] = []

    def add_degree(d: int, color: list[ir.Value]) -> list[ir.Value]:
        """``color`` with the degrees from ``d`` on."""
        if (d + 1) ** 2 - 1 > bands:
            return color
        is_on = arith.cmpi(arith.CmpIPredicate.sge, degree, arith.constant(i32, d))
        if_on = scf.IfOp(is_on, [f32] * 3, has_else=True)
        with ir.InsertionPoint(if_on.then_block):
            if d == 1:
                bases.extend(view_bases())
            new = list(color)
            for k in range(d * d, (d + 1) ** 2):
                for c in range(3):
                    at = arith.addi(first, arith.constant(index, 3 * (k - 1) + c))
                    new[c] = math_d.fma(bases[k], _load_as_f32(shN_r, at), new[c])
            scf.yield_(add_degree(d + 1, new))
        with ir.InsertionPoint(if_on.else_block):
            scf.yield_(color)
        return list(if_on.results)

    color = add_degree(1, [arith.mulf(arith.constant(f32, SH_C0), x) for x in sh0])
    shifted = [arith.addf(x, half) for x in color]
    return [arith.select(arith.cmpf(arith.CmpFPredicate.OGT, x, zero), x, zero) for x in shifted]


def _mlir_ptr_aligned_16(m_ref: ir.Value, align_bytes: int = 16) -> ir.Value:
    i64 = ir.IntegerType.get_signless(64)
    p_int = llvm.ptrtoint(i64, _memref_ptr(m_ref))
    return arith.cmpi(
        arith.CmpIPredicate.eq,
        arith.andi(p_int, arith.constant(i64, align_bytes - 1)),
        arith.constant(i64, 0),
    )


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
