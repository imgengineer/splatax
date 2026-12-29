# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared Eval3D Pallas culling, AoS packing, and ray/quat helpers."""

from __future__ import annotations

import math

import jax
import jax.numpy as jnp
from jax import (
    Array,
    lax,
)
from jax.pallas import (
    cdiv,
    mosaic_gpu as plgpu,
)
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    math as math_d,
    memref as memref_d,
    scf,
)

from ..constants import ALPHA_THRESHOLD
from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_WO, _extract_splat, inline_mgpu, mgpu_load
from ._mlir_math import _mlir_quat_to_rot
from ._ptx import _ptx_abs, _ptx_lg2_approx, _ptx_rcp_approx, _ptx_st_global_v4_f32, _shfl_bfly

_NEG_HALF_LOG2E: float = -0.7213475204444817


_FWD_CHUNK_EVAL3D: int = 64


_FWD_FUSED_SOA_CHUNK_EVAL3D: int = 64


_BWD_CHUNK_EVAL3D: int = 32


def _pack_aos_eval3d_pallas(
    m_1d: Array,
    q_1d: Array,
    s_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    ro_1d: Array,
    *,
    bn_count: int,
    in_count: int,
    C: int,
    N: int,
    cdim: int,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    save_bwd_state: bool,
    fwd_stride: int,
) -> tuple[Array, Array]:
    """Precompute R(q), inv_s, R^T*inv_s, pinhole gro and pack 16B-aligned dual Eval3D AoS."""
    if in_count <= 0 or bn_count <= 0:
        return jnp.zeros((1,), dtype=jnp.float32), jnp.zeros((1,), dtype=jnp.float32)

    n_col_stored = cdim - 1 if use_hit_distance else cdim
    bwd_sz = bn_count * 16 if save_bwd_state else 1

    def kernel(m_ref, q_ref, s_ref, col_ref, opa_ref, ro_ref, pf_ref, pb_ref):
        bid_arg = mgpu_program_id(0)

        @inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RO,
                _REF_RO,
                _REF_RO,
                _REF_RO,
                _REF_RO,
                _REF_WO,
                _REF_WO,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _pack(ctx, m_ir, q_ir, s_ir, col_ir, opa_ir, ro_ir, pf_ir, pb_ir, bid_fa):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            bid = _extract_splat(bid_fa)
            i_i32 = arith.addi(
                arith.muli(bid, arith.constant(i32, 256)), arith.index_cast(i32, tid)
            )
            c0_f32 = arith.constant(f32, 0.0)
            c_s_eps = arith.constant(f32, 1e-8)

            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, i_i32, arith.constant(i32, in_count))
            )
            with ir.InsertionPoint(if_in.then_block):
                c_N = arith.constant(i32, N)
                c_C = arith.constant(i32, C)
                img_id = arith.divui(i_i32, c_N)
                g_local = arith.remui(i_i32, c_N)
                b_idx = arith.divui(img_id, c_C)
                cam_local = arith.remui(img_id, c_C)
                bg_i32 = arith.addi(arith.muli(b_idx, c_N), g_local)
                bg_idx = arith.index_cast(idx_ty, bg_i32)
                i_idx = arith.index_cast(idx_ty, i_i32)

                g4 = arith.muli(bg_idx, arith.constant(idx_ty, 4))
                qw = memref_d.load(q_ir, [g4])
                qx = memref_d.load(q_ir, [arith.addi(g4, arith.constant(idx_ty, 1))])
                qy = memref_d.load(q_ir, [arith.addi(g4, arith.constant(idx_ty, 2))])
                qz = memref_d.load(q_ir, [arith.addi(g4, arith.constant(idx_ty, 3))])
                qn_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _mlir_quat_to_rot(
                    qw, qx, qy, qz
                )

                g3 = arith.muli(bg_idx, arith.constant(idx_ty, 3))
                s0 = memref_d.load(s_ir, [g3])
                s1 = memref_d.load(s_ir, [arith.addi(g3, arith.constant(idx_ty, 1))])
                s2 = memref_d.load(s_ir, [arith.addi(g3, arith.constant(idx_ty, 2))])
                is0 = _ptx_rcp_approx(
                    arith.select(arith.cmpf(arith.CmpFPredicate.OGT, s0, c_s_eps), s0, c_s_eps)
                )
                is1 = _ptx_rcp_approx(
                    arith.select(arith.cmpf(arith.CmpFPredicate.OGT, s1, c_s_eps), s1, c_s_eps)
                )
                is2 = _ptx_rcp_approx(
                    arith.select(arith.cmpf(arith.CmpFPredicate.OGT, s2, c_s_eps), s2, c_s_eps)
                )
                # Row-major RS = S^-1 R^T
                rs00, rs01, rs02 = arith.mulf(r00, is0), arith.mulf(r10, is0), arith.mulf(r20, is0)
                rs10, rs11, rs12 = arith.mulf(r01, is1), arith.mulf(r11, is1), arith.mulf(r21, is1)
                rs20, rs21, rs22 = arith.mulf(r02, is2), arith.mulf(r12, is2), arith.mulf(r22, is2)

                m0 = memref_d.load(m_ir, [g3])
                m1 = memref_d.load(m_ir, [arith.addi(g3, arith.constant(idx_ty, 1))])
                m2 = memref_d.load(m_ir, [arith.addi(g3, arith.constant(idx_ty, 2))])
                if pinhole_inline:
                    cb = arith.muli(arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, 16))
                    dm0 = arith.subf(memref_d.load(ro_ir, [cb]), m0)
                    dm1 = arith.subf(
                        memref_d.load(ro_ir, [arith.addi(cb, arith.constant(idx_ty, 1))]), m1
                    )
                    dm2 = arith.subf(
                        memref_d.load(ro_ir, [arith.addi(cb, arith.constant(idx_ty, 2))]), m2
                    )
                    p9 = math_d.fma(rs00, dm0, math_d.fma(rs01, dm1, arith.mulf(rs02, dm2)))
                    p10 = math_d.fma(rs10, dm0, math_d.fma(rs11, dm1, arith.mulf(rs12, dm2)))
                    p11 = math_d.fma(rs20, dm0, math_d.fma(rs21, dm1, arith.mulf(rs22, dm2)))
                else:
                    p9, p10, p11 = m0, m1, m2

                base_i64 = arith.muli(arith.extsi(i64, i_i32), arith.constant(i64, fwd_stride))
                _ptx_st_global_v4_f32(rs00, rs01, rs02, rs10, pf_ir, base_i64)
                _ptx_st_global_v4_f32(
                    rs11, rs12, rs20, rs21, pf_ir, arith.addi(base_i64, arith.constant(i64, 4))
                )
                _ptx_st_global_v4_f32(
                    rs22, p9, p10, p11, pf_ir, arith.addi(base_i64, arith.constant(i64, 8))
                )

                tail: list[ir.Value] = [memref_d.load(opa_ir, [i_idx])]
                gc_b = i_idx if cdim == 1 else arith.muli(i_idx, arith.constant(idx_ty, cdim))
                for c in range(n_col_stored):
                    tail.append(
                        memref_d.load(
                            col_ir,
                            [gc_b if c == 0 else arith.addi(gc_b, arith.constant(idx_ty, c))],
                        )
                    )
                if return_normals:
                    tail.extend((r02, r12, r22))
                if use_hit_distance:
                    tail.extend((s0, s1, s2))
                while len(tail) < fwd_stride - 12:
                    tail.append(c0_f32)
                for v_i in range((fwd_stride - 12) // 4):
                    _ptx_st_global_v4_f32(
                        tail[v_i * 4],
                        tail[v_i * 4 + 1],
                        tail[v_i * 4 + 2],
                        tail[v_i * 4 + 3],
                        pf_ir,
                        arith.addi(base_i64, arith.constant(i64, 12 + v_i * 4)),
                    )

                if save_bwd_state:
                    if_c0 = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.eq, cam_local, arith.constant(i32, 0))
                    )
                    with ir.InsertionPoint(if_c0.then_block):
                        bb_i64 = arith.muli(arith.extsi(i64, bg_i32), arith.constant(i64, 16))
                        _ptx_st_global_v4_f32(m0, m1, m2, qn_inv, pb_ir, bb_i64)
                        _ptx_st_global_v4_f32(
                            w, x, y, z, pb_ir, arith.addi(bb_i64, arith.constant(i64, 4))
                        )
                        _ptx_st_global_v4_f32(
                            s0, s1, s2, is0, pb_ir, arith.addi(bb_i64, arith.constant(i64, 8))
                        )
                        _ptx_st_global_v4_f32(
                            is1,
                            is2,
                            c0_f32,
                            c0_f32,
                            pb_ir,
                            arith.addi(bb_i64, arith.constant(i64, 12)),
                        )
                        scf.yield_([])
                scf.yield_([])

        _pack(m_ref, q_ref, s_ref, col_ref, opa_ref, ro_ref, pf_ref, pb_ref, bid_arg)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((in_count * fwd_stride,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_sz,), jnp.float32),
        ),
        grid=(cdiv(in_count, 256),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(m_1d, q_1d, s_1d, col_1d, opa_1d, ro_1d)


# Test hook: False makes the fused kernels visit every Gaussian of each chunk, as before culling.
_CULL_EVAL3D: bool = True


# Slack keeping `_mlir_eval3d_reaches_box` conservative against float32 rounding: relative slack on
# every interval and product magnitude, and relative and absolute slack on the threshold.
_CULL3D_REL: float = 1.0e-5


_CULL3D_S2_REL: float = 1.0e-4


_CULL3D_S2_ABS: float = 2.0e-3


def _mlir_warp_box(
    vecs: list[tuple[ir.Value, ir.Value, ir.Value]], valid: list[ir.Value]
) -> tuple[list[ir.Value], list[ir.Value]]:
    """Return ``(centre, radius)`` of the axis-aligned box that holds the valid ``vecs`` of a warp.

    All 32 lanes must call this. Invalid entries are ignored, and a NaN entry makes the box NaN.
    """
    f32 = ir.F32Type.get()
    pos_inf = arith.constant(f32, math.inf)
    neg_inf = arith.constant(f32, -math.inf)
    c05 = arith.constant(f32, 0.5)
    rel = arith.constant(f32, _CULL3D_REL)
    centre: list[ir.Value] = []
    radius: list[ir.Value] = []
    for comp in range(3):
        lo, hi = pos_inf, neg_inf
        for vec, ok in zip(vecs, valid, strict=True):
            lo = arith.select(ok, arith.minimumf(lo, vec[comp]), lo)
            hi = arith.select(ok, arith.maximumf(hi, vec[comp]), hi)
        for delta in (16, 8, 4, 2, 1):
            lo = arith.minimumf(lo, _shfl_bfly(lo, delta))
            hi = arith.maximumf(hi, _shfl_bfly(hi, delta))
        c = arith.mulf(c05, arith.addf(lo, hi))
        r = arith.mulf(c05, arith.subf(hi, lo))
        centre.append(c)
        radius.append(math_d.fma(rel, arith.addf(_ptx_abs(c), r), r))
    return centre, radius


def _mlir_eval3d_reaches_box(
    rs: list[ir.Value],
    v: list[ir.Value],
    op: ir.Value,
    ro_box: tuple[list[ir.Value], list[ir.Value]] | None,
    rd_box: tuple[list[ir.Value], list[ir.Value]],
) -> ir.Value:
    """Return ``i1``: False only if a Gaussian cannot reach ``alpha >= ALPHA_THRESHOLD`` on any ray
    whose direction lies in ``rd_box`` and whose origin lies in ``ro_box``.

    The kernels whiten each ray with ``RS = S^-1 R^T``: ``grd_r = RS @ rd``, and ``gro = v`` for
    pinhole rays (``ro_box`` None) or ``gro = RS @ (ro - v)`` otherwise. They reach the threshold
    only where ``|gro x grd_r|^2 / max(|grd_r|^2, 1e-16)`` is at most
    ``2 ln(op / ALPHA_THRESHOLD)``. Over the boxes every component of ``grd_r``, ``gro`` and their
    cross product lies in an interval, which bounds that ratio from below. The slack covers the
    float32 rounding of the kernels and of this test, and NaN or infinite inputs never cull.
    """
    f32 = ir.F32Type.get()
    i1 = ir.IntegerType.get_signless(1)
    c0_f = arith.constant(f32, 0.0)
    rel = arith.constant(f32, _CULL3D_REL)
    a_rs = [_ptx_abs(x) for x in rs]

    def _clamp0(x: ir.Value) -> ir.Value:
        # NaN maps to 0, which is always a valid lower bound.
        return arith.select(arith.cmpf(arith.CmpFPredicate.OGT, x, c0_f), x, c0_f)

    def _rs_row(i: int, ctr: list[ir.Value], rad: list[ir.Value]) -> tuple[ir.Value, ir.Value]:
        """Centre and half-width plus slack of ``(RS @ x)_i`` for ``x`` in ``ctr +- rad``."""
        a0, a1, a2 = a_rs[3 * i], a_rs[3 * i + 1], a_rs[3 * i + 2]
        mid = math_d.fma(
            rs[3 * i], ctr[0], math_d.fma(rs[3 * i + 1], ctr[1], arith.mulf(rs[3 * i + 2], ctr[2]))
        )
        half = math_d.fma(a0, rad[0], math_d.fma(a1, rad[1], arith.mulf(a2, rad[2])))
        size = arith.addf(
            math_d.fma(
                a0,
                _ptx_abs(ctr[0]),
                math_d.fma(a1, _ptx_abs(ctr[1]), arith.mulf(a2, _ptx_abs(ctr[2]))),
            ),
            half,
        )
        return mid, math_d.fma(rel, size, half)

    rd_c, rd_r = rd_box
    w = [_rs_row(i, rd_c, rd_r) for i in range(3)]
    if ro_box is None:
        # Pinhole rays: the kernels use the same whitened origin v, so it is exact.
        g = [(v[i], c0_f) for i in range(3)]
    else:
        ro_c, ro_r = ro_box
        d_c = [arith.subf(ro_c[j], v[j]) for j in range(3)]
        g = [_rs_row(i, d_c, ro_r) for i in range(3)]
    w_hi = [arith.addf(_ptx_abs(m), h) for m, h in w]
    g_hi = [arith.addf(_ptx_abs(m), h) for m, h in g]

    def _cross_lb(j: int, k: int) -> ir.Value:
        """Lower bound of ``|g_j w_k - g_k w_j|`` over the boxes."""
        (gj, gjh), (gk, gkh) = g[j], g[k]
        (wj, wjh), (wk, wkh) = w[j], w[k]
        mid = math_d.fma(gj, wk, arith.negf(arith.mulf(gk, wj)))
        half = arith.addf(
            math_d.fma(_ptx_abs(gj), wkh, arith.mulf(gjh, w_hi[k])),
            math_d.fma(_ptx_abs(gk), wjh, arith.mulf(gkh, w_hi[j])),
        )
        size = math_d.fma(g_hi[j], w_hi[k], arith.mulf(g_hi[k], w_hi[j]))
        return _clamp0(arith.subf(_ptx_abs(mid), math_d.fma(rel, size, half)))

    lb = [_cross_lb(1, 2), _cross_lb(2, 0), _cross_lb(0, 1)]
    num = math_d.fma(lb[0], lb[0], math_d.fma(lb[1], lb[1], arith.mulf(lb[2], lb[2])))
    den = arith.maximumf(
        math_d.fma(w_hi[0], w_hi[0], math_d.fma(w_hi[1], w_hi[1], arith.mulf(w_hi[2], w_hi[2]))),
        arith.constant(f32, 1e-16),
    )
    s2 = arith.mulf(
        arith.constant(f32, float(2.0 * math.log(2.0))),
        _ptx_lg2_approx(arith.mulf(op, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD)))),
    )
    s2_hi = math_d.fma(
        s2,
        arith.constant(f32, float(1.0 + _CULL3D_S2_REL)),
        arith.constant(f32, float(_CULL3D_S2_ABS)),
    )
    miss = arith.cmpf(arith.CmpFPredicate.OGT, num, arith.mulf(s2_hi, den))
    return arith.xori(miss, arith.constant(i1, 1))


_BWD_SPLIT_STRIDE: int = 256


def _load_rays(
    ro_ref,
    rd_ref,
    rv_ref,
    img_id,
    xs,
    ys,
    pix_idx,
    in_img,
    pinhole_inline: bool,
):
    if pinhole_inline:
        cb = img_id * jnp.int32(16)
        ro0 = ro_ref[cb]
        ro1 = ro_ref[cb + jnp.int32(1)]
        ro2 = ro_ref[cb + jnp.int32(2)]
        dc0 = (xs.astype(jnp.float32) + jnp.float32(0.5) - ro_ref[cb + jnp.int32(14)]) * ro_ref[
            cb + jnp.int32(12)
        ]
        dc1 = (ys.astype(jnp.float32) + jnp.float32(0.5) - ro_ref[cb + jnp.int32(15)]) * ro_ref[
            cb + jnp.int32(13)
        ]
        inv_d = lax.rsqrt(dc0 * dc0 + dc1 * dc1 + jnp.float32(1.0))
        dc0 = dc0 * inv_d
        dc1 = dc1 * inv_d
        dc2 = inv_d
        rd0 = (
            ro_ref[cb + jnp.int32(3)] * dc0
            + ro_ref[cb + jnp.int32(4)] * dc1
            + ro_ref[cb + jnp.int32(5)] * dc2
        )
        rd1 = (
            ro_ref[cb + jnp.int32(6)] * dc0
            + ro_ref[cb + jnp.int32(7)] * dc1
            + ro_ref[cb + jnp.int32(8)] * dc2
        )
        rd2 = (
            ro_ref[cb + jnp.int32(9)] * dc0
            + ro_ref[cb + jnp.int32(10)] * dc1
            + ro_ref[cb + jnp.int32(11)] * dc2
        )
        r_ok = in_img
        return ro0, ro1, ro2, rd0, rd1, rd2, r_ok
    ro0 = mgpu_load(ro_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
    ro1 = mgpu_load(
        ro_ref, pix_idx * jnp.int32(3) + jnp.int32(1), mask=in_img, other=jnp.float32(0.0)
    )
    ro2 = mgpu_load(
        ro_ref, pix_idx * jnp.int32(3) + jnp.int32(2), mask=in_img, other=jnp.float32(0.0)
    )
    rd0 = mgpu_load(rd_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
    rd1 = mgpu_load(
        rd_ref, pix_idx * jnp.int32(3) + jnp.int32(1), mask=in_img, other=jnp.float32(0.0)
    )
    rd2 = mgpu_load(
        rd_ref, pix_idx * jnp.int32(3) + jnp.int32(2), mask=in_img, other=jnp.float32(1.0)
    )
    rv = mgpu_load(rv_ref, pix_idx, mask=in_img, other=jnp.int32(0), upcast_i8_to_i32=True)
    return ro0, ro1, ro2, rd0, rd1, rd2, in_img & (rv != jnp.int32(0))


def _quat_to_rot(qw, qx, qy, qz):
    q_inv = lax.rsqrt(jnp.maximum(qw * qw + qx * qx + qy * qy + qz * qz, jnp.float32(1e-12)))
    w, x, y, z = qw * q_inv, qx * q_inv, qy * q_inv, qz * q_inv
    r00 = jnp.float32(1.0) - jnp.float32(2.0) * (y * y + z * z)
    r01 = jnp.float32(2.0) * (x * y - w * z)
    r02 = jnp.float32(2.0) * (x * z + w * y)
    r10 = jnp.float32(2.0) * (x * y + w * z)
    r11 = jnp.float32(1.0) - jnp.float32(2.0) * (x * x + z * z)
    r12 = jnp.float32(2.0) * (y * z - w * x)
    r20 = jnp.float32(2.0) * (x * z - w * y)
    r21 = jnp.float32(2.0) * (y * z + w * x)
    r22 = jnp.float32(1.0) - jnp.float32(2.0) * (x * x + y * y)
    return q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22
