# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU Eval3D world-space ray-Gaussian forward & analytical backward rasterizer."""

from __future__ import annotations

import contextlib
import functools
import math
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.experimental import pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import math as math_d
from jaxlib.mlir.dialects import memref as memref_d

from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _emit_atomic_add_elem,
    _emit_atomic_add_v4_f32,
    _extract_splat,
    _is_blackwell,
    _mlir_reduce_bg_and_last,
    _mlir_splitk_dispatch_bwd,
    _mlir_splitk_load_planes,
    _mlir_splitk_store_planes,
    _mlir_warp_reduce_store_packed,
    _ptx_abs,
    _ptx_bar_red_or_cta,
    _ptx_bar_warp_sync,
    _ptx_brev,
    _ptx_clz,
    _ptx_cp_async_16,
    _ptx_cp_async_16_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ex2_approx,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v8_f32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v4_f32,
    _ptx_lg2_approx,
    _ptx_rcp_approx,
    _ptx_redux_max_s32,
    _ptx_rsqrt_approx,
    _ptx_st_global_v4_f32,
    _ptx_st_shared_f32,
    _ptx_st_shared_i32,
    _ptx_vote_any,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
    mgpu_any_cta,
    mgpu_arange,
    mgpu_atomic_add,
    mgpu_build_tile_order_lpt,
    mgpu_call,
    mgpu_flush_smem_atomics,
    mgpu_full,
    mgpu_load,
    mgpu_planar_snake_2d,
    mgpu_prefetch_chunk_to_smem,
    mgpu_program_id,
    mgpu_smem_load_scalar,
    mgpu_store,
    mgpu_warp_reduce_store_pack,
    mgpu_zero_buffers,
    mgpu_zeros,
)
from ._vma import vary_outputs, vma_bwd, vma_fwd

_NEG_HALF_LOG2E: float = -0.7213475204444817
_FWD_CHUNK_EVAL3D: int = 64
_FWD_FUSED_SOA_CHUNK_EVAL3D: int = 64
_BWD_CHUNK_EVAL3D: int = 32
_NO_REDUCE = plgpu.CompilerParams(reduction_scratch_bytes=0)


def _subtile_shape(tile_size: int, target_h: int, target_w: int) -> tuple[int, int, int, int]:
    sub_h = min(tile_size, target_h)
    sub_w = min(tile_size, target_w)
    return (
        sub_h,
        sub_w,
        (tile_size + sub_h - 1) // sub_h,
        (tile_size + sub_w - 1) // sub_w,
    )


def _eval3d_fwd_stride(cdim: int, use_hit_distance: bool, return_normals: bool) -> int:
    """16B-aligned float32 stride for precomputed Eval3D forward AoS tuples."""
    n_col = cdim - 1 if use_hit_distance else cdim
    raw = 13 + n_col + (3 if return_normals else 0) + (3 if use_hit_distance else 0)
    return ((raw + 3) // 4) * 4


def _should_use_aos_eval3d(
    tile_size: int,
    cdim: int,
    bn_count: int,
    in_count: int,
    n_isects: int,
    save_bwd_state: bool,
) -> bool:
    """Gate precomputed dual-AoS packing for 8x8 and 16x16 Eval3D tiles with cdim <= 4."""
    return (
        tile_size in (8, 16)
        and cdim <= 4
        and bn_count > 0
        and in_count > 0
        and n_isects > 0
        and (save_bwd_state or n_isects >= 2 * in_count)
    )


def _mlir_quat_to_rot(
    qw: ir.Value, qx: ir.Value, qy: ir.Value, qz: ir.Value
) -> tuple[ir.Value, ...]:
    """Convert unit/unnormalized quaternion (w, x, y, z) to normalized parts and 3x3 rotmat."""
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
    xx = arith.mulf(x, x)
    yy = arith.mulf(y, y)
    zz = arith.mulf(z, z)
    xy = arith.mulf(x, y)
    xz = arith.mulf(x, z)
    yz = arith.mulf(y, z)
    wx = arith.mulf(w, x)
    wy = arith.mulf(w, y)
    wz = arith.mulf(w, z)
    r00 = math_d.fma(cm2, arith.addf(yy, zz), c1)
    r01 = arith.mulf(c2, arith.subf(xy, wz))
    r02 = arith.mulf(c2, arith.addf(xz, wy))
    r10 = arith.mulf(c2, arith.addf(xy, wz))
    r11 = math_d.fma(cm2, arith.addf(xx, zz), c1)
    r12 = arith.mulf(c2, arith.subf(yz, wx))
    r20 = arith.mulf(c2, arith.subf(xz, wy))
    r21 = arith.mulf(c2, arith.addf(yz, wx))
    r22 = math_d.fma(cm2, arith.addf(xx, yy), c1)
    return q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22


def _mlir_unit_quat_to_rot(
    w: ir.Value, x: ir.Value, y: ir.Value, z: ir.Value
) -> tuple[ir.Value, ...]:
    """Reconstruct 3x3 rotation matrix from already-normalized quaternion (w, x, y, z)."""
    f32 = ir.F32Type.get()
    c1 = arith.constant(f32, 1.0)
    c2 = arith.constant(f32, 2.0)
    cm2 = arith.constant(f32, -2.0)
    xx = arith.mulf(x, x)
    yy = arith.mulf(y, y)
    zz = arith.mulf(z, z)
    xy = arith.mulf(x, y)
    xz = arith.mulf(x, z)
    yz = arith.mulf(y, z)
    wx = arith.mulf(w, x)
    wy = arith.mulf(w, y)
    wz = arith.mulf(w, z)
    r00 = math_d.fma(cm2, arith.addf(yy, zz), c1)
    r01 = arith.mulf(c2, arith.subf(xy, wz))
    r02 = arith.mulf(c2, arith.addf(xz, wy))
    r10 = arith.mulf(c2, arith.addf(xy, wz))
    r11 = math_d.fma(cm2, arith.addf(xx, zz), c1)
    r12 = arith.mulf(c2, arith.subf(yz, wx))
    r20 = arith.mulf(c2, arith.subf(xz, wy))
    r21 = arith.mulf(c2, arith.addf(yz, wx))
    r22 = math_d.fma(cm2, arith.addf(xx, yy), c1)
    return r00, r01, r02, r10, r11, r12, r20, r21, r22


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

        @plgpu.inline_mgpu(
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
        grid=(pl.cdiv(in_count, 256),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(m_1d, q_1d, s_1d, col_1d, opa_1d, ro_1d)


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
    """Compute unnormalized quaternion gradient (gq0..3) from 3x3 rotation gradient vr."""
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


# Slack keeping `_mlir_eval3d_reaches_box` conservative against float32 rounding: relative slack on
# every interval and product magnitude, and relative and absolute slack on the threshold.
_CULL3D_REL: float = 1.0e-5
_CULL3D_S2_REL: float = 1.0e-4
_CULL3D_S2_ABS: float = 2.0e-3
# Test hook: False makes the fused kernels visit every Gaussian of each chunk, as before culling.
_CULL_EVAL3D: bool = True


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
            lo = arith.minimumf(lo, mgpu.utils.shfl_bfly(lo, delta))
            hi = arith.maximumf(hi, mgpu.utils.shfl_bfly(hi, delta))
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
_BWD_MAX_CKPTS_CAP: int = 16_384


def _bwd_split_max_ckpts(
    tile_size: int,
    cdim: int,
    use_aos: bool,
    pinhole_inline: bool,
    compute_ray_grad: bool,
    n_isects: int,
) -> int:
    """Return bounded interior checkpoint capacity for Split-K Eval3D backward (0 = disabled)."""
    stride = _BWD_SPLIT_STRIDE
    if (
        stride <= 0
        or (not use_aos)
        or tile_size != 16
        or cdim > 4
        or (compute_ray_grad and not pinhole_inline)
        or n_isects < 32 * stride
    ):
        return 0
    return min(n_isects // stride, _BWD_MAX_CKPTS_CAP)


def _backward_eval3d_pallas_fused(
    packed_fwd_1d: Array,
    packed_bwd_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    zero_bufs: tuple[Array, ...],
    *,
    zero_sizes: list[int],
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    compute_ray_grad: bool,
    fwd_stride: int,
    tile_size: int = 16,
    has_alpha_grad: bool = True,
    has_normal_grad: bool = True,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Fused MLIR Eval3D backward: fwd-only AoS cp.async, flush-deferred gm/gq/gs & split-16 reduce."""
    is_t8 = tile_size == 8
    pixels = n_imgs * height * width
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = 16 if is_t8 else _BWD_CHUNK_EVAL3D
    n_col_stored = cdim - 1 if use_hit_distance else cdim
    nor_off = 13 + n_col_stored
    sc_off = nor_off + (3 if return_normals else 0)
    eff_normal_grad = return_normals and has_normal_grad
    need_tf_vabg = has_alpha_grad or has_bg
    hd_off = 16 + n_col_stored
    vn_off = hd_off + (3 if use_hit_distance else 0)
    n_red_fields = vn_off + (3 if eff_normal_grad else 0)
    grad_stride = n_red_fields | 1
    n_vecs_fwd = fwd_stride // 4
    n_alias = len(zero_sizes)
    direct_ray_out = compute_ray_grad and not pinhole_inline
    out_sizes = list(zero_sizes)
    if direct_ray_out:
        out_sizes.extend((pixels * 3, pixels * 3))
    n_out = len(out_sizes)
    last_isect = max(n_isects - 1, 0)
    use_split = (
        (not is_t8)
        and (not direct_ray_out)
        and split_state is not None
        and split_max_ckpts > 0
        and n_isects > 0
    )
    n_ck_ch = 1 + cdim + (3 if return_normals else 0)

    # Pass ONLY live read-only buffers to minimize kernel parameter & 64-bit pointer register pressure.
    ro_arrays: list[Array] = [
        packed_fwd_1d,
        packed_bwd_1d,
        ro_1d,
        off_1d,
        fid_1d,
        ft_1d,
        ll_1d,
        v_rgb_1d,
    ]
    if not pinhole_inline:
        ro_arrays.extend((rd_1d, rv_1d))
    if has_bg:
        ro_arrays.append(bg_1d)
    if has_mask:
        ro_arrays.append(msk_1d)
    if has_alpha_grad:
        ro_arrays.append(v_alpha_1d)
    if eff_normal_grad:
        ro_arrays.append(v_rnor_1d)
    if use_split:
        assert split_state is not None
        out_rgb_s, out_nor_s, ck_cnt_s, ck_meta_s, ck_buf_s, tile_lseg_s = split_state
        ro_arrays.extend((out_rgb_s, ck_cnt_s, ck_meta_s, ck_buf_s, tile_lseg_s))
        if eff_normal_grad:
            ro_arrays.append(out_nor_s)
    has_to = (not is_t8) and (tile_order_1d is not None)
    if has_to:
        assert tile_order_1d is not None
        ro_arrays.append(tile_order_1d)
    n_ro = len(ro_arrays)
    grid_tiles = (
        pl.cdiv(total_tiles, 4)
        if is_t8
        else ((split_max_ckpts + total_tiles) if use_split else total_tiles)
    )

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_alias : n_ro + n_alias + n_out]
        scratch_refs = k_args[n_ro + n_alias + n_out :]
        raw_bid = mgpu_program_id(0)
        raw_tg = (
            jnp.maximum(raw_bid - jnp.int32(split_max_ckpts), jnp.int32(0))
            if use_split
            else raw_bid
        )
        if has_to:
            tile_global_arg = jnp.int32(0)
        elif is_t8:
            if tw % 4 == 0:
                gx = tw // 4
                if n_imgs == 1:
                    gy_s, gx_s = mgpu_planar_snake_2d(raw_tg, th, gx, tile_width=4)
                    tile_global_arg = gy_s * jnp.int32(gx) + gx_s
                else:
                    gpi_c = jnp.int32(th * gx)
                    img_s = raw_tg // gpi_c
                    gy_s, gx_s = mgpu_planar_snake_2d(raw_tg % gpi_c, th, gx, tile_width=4)
                    tile_global_arg = img_s * gpi_c + gy_s * jnp.int32(gx) + gx_s
            else:
                tile_global_arg = raw_tg
        elif n_imgs == 1:
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg, th, tw, tile_width=8)
            tile_global_arg = ty_s * jnp.int32(tw) + tx_s
        else:
            ntpi_c = jnp.int32(num_tiles_per_img)
            img_s = raw_tg // ntpi_c
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg % ntpi_c, th, tw, tile_width=8)
            tile_global_arg = img_s * ntpi_c + ty_s * jnp.int32(tw) + tx_s

        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *((_REF_RW,) * n_alias),
            *((_REF_WO,) * (n_out - n_alias)),
            *((plgpu.RefType(),) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_bwd_eval3d(ctx, *ir_args):
            del ctx
            pf_ir, pb_ir, ro_ir, off_ir, fid_ir, ft_ir, ll_ir, vrgb_ir = ir_args[:8]
            ri_ro = 8
            if not pinhole_inline:
                rd_ir, rv_ir = ir_args[ri_ro], ir_args[ri_ro + 1]
                ri_ro += 2
            else:
                rd_ir = rv_ir = None
            bg_ir = ir_args[ri_ro] if has_bg else None
            if has_bg:
                ri_ro += 1
            msk_ir = ir_args[ri_ro] if has_mask else None
            if has_mask:
                ri_ro += 1
            va_ir = ir_args[ri_ro] if has_alpha_grad else None
            if has_alpha_grad:
                ri_ro += 1
            vnor_ir = ir_args[ri_ro] if eff_normal_grad else None
            if eff_normal_grad:
                ri_ro += 1
            if use_split:
                out_rgb_ro_ir, ckpt_cnt_ro_ir, ckpt_meta_ro_ir, ckpt_buf_ro_ir, tile_lseg_ro_ir = (
                    ir_args[ri_ro : ri_ro + 5]
                )
                ri_ro += 5
                out_nor_ro_ir = ir_args[ri_ro] if eff_normal_grad else None
            else:
                out_rgb_ro_ir = out_nor_ro_ir = None
                ckpt_cnt_ro_ir = ckpt_meta_ro_ir = ckpt_buf_ro_ir = tile_lseg_ro_ir = None

            g_out = ir_args[n_ro : n_ro + n_out]
            g_m_ir, g_q_ir, g_s_ir, g_col_ir, g_opa_ir = g_out[:5]
            cur_o = 5
            g_bg_ir = g_out[cur_o] if has_bg else None
            if has_bg:
                cur_o += 1
            g_ro_ir = g_out[cur_o] if compute_ray_grad else None
            if compute_ray_grad:
                cur_o += 1
            g_rd_ir = g_out[cur_o] if direct_ray_out else None

            smem_ir = ir_args[n_ro + n_out : -1]
            if is_t8:
                s_fwd_ir, s_idx_ir, s_grad_ir, s_whit_ir = smem_ir[:4]
                s_wmax_ir = s_wbg_ir = s_cam_ir = None
            else:
                s_fwd_ir, s_idx_ir, s_grad_ir, s_whit_ir, s_wmax_ir = smem_ir[:5]
                cur_s = 5
                s_wbg_ir = smem_ir[cur_s] if has_bg else None
                if has_bg:
                    cur_s += 1
                s_cam_ir = smem_ir[cur_s] if (compute_ray_grad and pinhole_inline) else None
            to_ir = ir_args[n_ro - 1] if has_to else None

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_i32 = arith.constant(i32, 0)
            cm1_i32 = arith.constant(i32, -1)
            _cta_ir_stack = contextlib.ExitStack()
            if use_split:
                assert (
                    ckpt_cnt_ro_ir is not None
                    and ckpt_meta_ro_ir is not None
                    and tile_lseg_ro_ir is not None
                )
                raw_bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
                cta_active, bid_val, seg_start, seg_end, ckpt_slot = _mlir_splitk_dispatch_bwd(
                    raw_bid_i32,
                    to_ir,
                    _extract_splat(ir_args[-1]),
                    ckpt_cnt_ro_ir,
                    ckpt_meta_ro_ir,
                    tile_lseg_ro_ir,
                    split_max_ckpts,
                    split_stride,
                    n_isects,
                    total_tiles,
                )
                if_act_cta = scf.IfOp(cta_active)
                _cta_ir_stack.enter_context(ir.InsertionPoint(if_act_cta.then_block))
                _cta_ir_stack.callback(scf.yield_, [])
            else:
                bid_val = (
                    memref_d.load(to_ir, [gpu_d.block_id(gpu_d.Dimension.x)])
                    if to_ir is not None
                    else _extract_splat(ir_args[-1])
                )
                seg_start = c0_i32
                seg_end = arith.constant(i32, n_isects)
                ckpt_slot = cm1_i32
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_idx = arith.index_cast(idx_ty, warp)

            # 32-bit SMEM base addresses: slashes 64-bit %rd address regs!
            b_fwd = _smem_base_u32(s_fwd_ir)
            b_sidx = _smem_base_u32(s_idx_ir)
            b_grad = _smem_base_u32(s_grad_ir)
            b_whit = _smem_base_u32(s_whit_ir)
            b_cam = _smem_base_u32(s_cam_ir) if s_cam_ir is not None else None

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c32_i32 = arith.constant(i32, chunk_sz)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            cm05_f32 = arith.constant(f32, -0.5)
            cm1_f32 = arith.constant(f32, -1.0)
            c2_f32 = arith.constant(f32, 2.0)
            c_neg_half_log2e = arith.constant(f32, float(_NEG_HALF_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_min_oma = arith.constant(f32, float(MIN_ONE_MINUS_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_s_eps = arith.constant(f32, 1e-8)
            c_hd_eps = arith.constant(f32, 1e-12)
            c_grd_eps = arith.constant(f32, 1e-16)

            if is_t8:
                raw_tile = arith.addi(arith.muli(bid_val, arith.constant(i32, 4)), warp)
                is_valid_tile = arith.cmpi(
                    arith.CmpIPredicate.slt, raw_tile, arith.constant(i32, total_tiles)
                )
                tile_global = arith.select(is_valid_tile, raw_tile, c0_i32)
            else:
                is_valid_tile = c1_i1
                tile_global = bid_val

            img_id = arith.divui(tile_global, arith.constant(i32, num_tiles_per_img))
            b_idx = arith.divui(img_id, arith.constant(i32, C))
            b_off_i32 = arith.muli(b_idx, arith.constant(i32, N))
            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            # Horizontal 2-pixel pairing inside 8x8 tile (1 warp/tile) or 4 8x8 quadrants (16x16)
            lx0 = arith.muli(arith.andi(lane, arith.constant(i32, 3)), arith.constant(i32, 2))
            ly = arith.shrui(lane, arith.constant(i32, 2))
            if is_t8:
                px0_i = arith.addi(arith.muli(tx, arith.constant(i32, 8)), lx0)
                py_i = arith.addi(arith.muli(ty, arith.constant(i32, 8)), ly)
            else:
                wx = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
                wy = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 8))
                px0_i = arith.addi(arith.addi(arith.muli(tx, arith.constant(i32, 16)), wx), lx0)
                py_i = arith.addi(arith.addi(arith.muli(ty, arith.constant(i32, 16)), wy), ly)
            px1_i = arith.addi(px0_i, c1_i32)

            in_y = arith.andi(
                is_valid_tile,
                arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
            )
            in0 = arith.andi(
                in_y, arith.cmpi(arith.CmpIPredicate.slt, px0_i, arith.constant(i32, width))
            )
            in1 = arith.andi(
                in_y, arith.cmpi(arith.CmpIPredicate.slt, px1_i, arith.constant(i32, width))
            )
            pix0_idx = arith.addi(
                arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                        arith.index_cast(idx_ty, py_i),
                    ),
                    c_w_idx,
                ),
                arith.index_cast(idx_ty, px0_i),
            )
            pix1_idx = arith.addi(pix0_idx, arith.constant(idx_ty, 1))
            px0_f = arith.addf(arith.sitofp(f32, px0_i), c05_f32)
            px1_f = arith.addf(px0_f, c1_f32)
            py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)
            px_fs = (px0_f, px1_f)

            pin_ro: tuple[ir.Value, ir.Value, ir.Value] | None = None
            cr: list[ir.Value] = []
            inv_fx = inv_fy = cx_c = cy_c = c0_f32
            pix_ro: list[tuple[ir.Value, ir.Value, ir.Value]] = []
            pix_rd: list[tuple[ir.Value, ir.Value, ir.Value]] = []
            pix_rok: list[ir.Value] = []
            if pinhole_inline:
                cb_idx = arith.muli(arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, 16))

                def _ld_cam(off_c: int) -> ir.Value:
                    return memref_d.load(
                        ro_ir,
                        [
                            cb_idx
                            if off_c == 0
                            else arith.addi(cb_idx, arith.constant(idx_ty, off_c))
                        ],
                    )

                pin_ro = (_ld_cam(0), _ld_cam(1), _ld_cam(2))
                cr = [_ld_cam(3 + i) for i in range(9)]
                inv_fx, inv_fy = _ld_cam(12), _ld_cam(13)
                cx_c, cy_c = _ld_cam(14), _ld_cam(15)
                dc1_raw = arith.mulf(arith.subf(py_f, cy_c), inv_fy)
                dc1_sq_p1 = math_d.fma(dc1_raw, dc1_raw, c1_f32)
                for p, in_p in enumerate((in0, in1)):
                    dc0_raw = arith.mulf(arith.subf(px_fs[p], cx_c), inv_fx)
                    inv_d = _ptx_rsqrt_approx(math_d.fma(dc0_raw, dc0_raw, dc1_sq_p1))
                    dc0 = arith.mulf(dc0_raw, inv_d)
                    dc1 = arith.mulf(dc1_raw, inv_d)
                    dc2 = inv_d
                    rd0_p = math_d.fma(cr[0], dc0, math_d.fma(cr[1], dc1, arith.mulf(cr[2], dc2)))
                    rd1_p = math_d.fma(cr[3], dc0, math_d.fma(cr[4], dc1, arith.mulf(cr[5], dc2)))
                    rd2_p = math_d.fma(cr[6], dc0, math_d.fma(cr[7], dc1, arith.mulf(cr[8], dc2)))
                    pix_ro.append(pin_ro)
                    pix_rd.append((rd0_p, rd1_p, rd2_p))
                    pix_rok.append(in_p)
            else:
                for in_p, pix_p in ((in0, pix0_idx), (in1, pix1_idx)):
                    if_ray = scf.IfOp(in_p, [f32] * 6 + [i1], has_else=True)
                    with ir.InsertionPoint(if_ray.then_block):
                        p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                        rv_raw = memref_d.load(rv_ir, [pix_p])
                        if isinstance(rv_raw.type, ir.IntegerType) and rv_raw.type.width == 1:
                            rv_ok = rv_raw
                        else:
                            rv_ok = arith.cmpi(
                                arith.CmpIPredicate.ne, rv_raw, arith.constant(rv_raw.type, 0)
                            )
                        scf.yield_(
                            [
                                memref_d.load(ro_ir, [p3]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                memref_d.load(rd_ir, [p3]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                rv_ok,
                            ]
                        )
                    with ir.InsertionPoint(if_ray.else_block):
                        scf.yield_([c0_f32, c0_f32, c0_f32, c0_f32, c0_f32, c1_f32, c0_i1])
                    rr = list(if_ray.results)
                    pix_ro.append((rr[0], rr[1], rr[2]))
                    pix_rd.append((rr[3], rr[4], rr[5]))
                    pix_rok.append(arith.andi(in_p, rr[6]))

            # Ray boxes of this warp's pixels for the per-warp culling.
            cull_rd_box = _mlir_warp_box(pix_rd, pix_rok) if _CULL_EVAL3D else None
            cull_ro_box = (
                _mlir_warp_box(pix_ro, pix_rok) if _CULL_EVAL3D and not pinhole_inline else None
            )

            tile_idx = arith.index_cast(idx_ty, tile_global)
            start = memref_d.load(off_ir, [tile_idx])
            if has_mask:
                msk_raw = memref_d.load(msk_ir, [tile_idx])
                if isinstance(msk_raw.type, ir.IntegerType) and msk_raw.type.width == 1:
                    msk_ok = msk_raw
                else:
                    msk_ok = arith.cmpi(
                        arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                    )
            else:
                msk_ok = None

            pix_lasts: list[ir.Value] = []
            pix_tfs: list[ir.Value] = []
            pix_vas: list[ir.Value] = []
            pix_vns: list[list[ir.Value]] = []
            pix_vrs: list[list[ir.Value]] = []
            n_va = 1 if has_alpha_grad else 0
            n_rn = 3 if eff_normal_grad else 0
            n_f_pix = n_va + n_rn + cdim
            pix_res_tys = [f32, *([f32] * n_f_pix)]
            for p, (in_p, pix_p) in enumerate(((in0, pix0_idx), (in1, pix1_idx))):
                if_ll = scf.IfOp(pix_rok[p], [i32], has_else=True)
                with ir.InsertionPoint(if_ll.then_block):
                    scf.yield_([memref_d.load(ll_ir, [pix_p])])
                with ir.InsertionPoint(if_ll.else_block):
                    scf.yield_([cm1_i32])
                ml_v = if_ll.results[0]
                if msk_ok is not None:
                    ml_v = arith.select(msk_ok, ml_v, cm1_i32)
                pix_lasts.append(ml_v)

                if_in = scf.IfOp(in_p, pix_res_tys, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    tf_p = memref_d.load(ft_ir, [pix_p])
                    va_list = [memref_d.load(va_ir, [pix_p])] if has_alpha_grad else []
                    if eff_normal_grad:
                        p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                        vn_p = [
                            memref_d.load(vnor_ir, [p3]),
                            memref_d.load(vnor_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                            memref_d.load(vnor_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                        ]
                    else:
                        vn_p = []
                    base_c = pix_p if cdim == 1 else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                    vr_p = [
                        memref_d.load(
                            vrgb_ir,
                            [base_c if c == 0 else arith.addi(base_c, arith.constant(idx_ty, c))],
                        )
                        for c in range(cdim)
                    ]
                    scf.yield_([tf_p, *va_list, *vn_p, *vr_p])
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c1_f32, *([c0_f32] * n_f_pix)])
                vals = list(if_in.results)
                pix_tfs.append(vals[0])
                ri_p = 1
                if has_alpha_grad:
                    pix_vas.append(vals[ri_p])
                    ri_p += 1
                if eff_normal_grad:
                    pix_vns.append(vals[ri_p : ri_p + 3])
                    ri_p += 3
                pix_vrs.append(vals[ri_p : ri_p + cdim])

            my_pair_max = arith.select(
                arith.cmpi(arith.CmpIPredicate.sgt, pix_lasts[0], pix_lasts[1]),
                pix_lasts[0],
                pix_lasts[1],
            )
            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32)
            if is_t8:
                bg_dots: list[ir.Value] = [c0_f32, c0_f32]
                if has_bg:
                    assert g_bg_ir is not None
                    bg_base_i32 = (
                        img_id if cdim == 1 else arith.muli(img_id, arith.constant(i32, cdim))
                    )
                    bg_base = arith.index_cast(idx_ty, bg_base_i32)
                    bg_vals = [
                        memref_d.load(
                            bg_ir,
                            [bg_base if c == 0 else arith.addi(bg_base, arith.constant(idx_ty, c))],
                        )
                        for c in range(cdim)
                    ]
                    bg_dots = []
                    for p in range(2):
                        d_b = arith.mulf(bg_vals[0], pix_vrs[p][0])
                        for c in range(1, cdim):
                            d_b = math_d.fma(bg_vals[c], pix_vrs[p][c], d_b)
                        bg_dots.append(d_b)
                    for c in range(cdim):
                        acc_bg = math_d.fma(
                            pix_tfs[0],
                            pix_vrs[0][c],
                            arith.mulf(pix_tfs[1], pix_vrs[1][c]),
                        )
                        for delta in (16, 8, 4, 2, 1):
                            acc_bg = arith.addf(acc_bg, mgpu.utils.shfl_bfly(acc_bg, delta))
                        if_l0_bg = scf.IfOp(
                            arith.andi(is_l0, arith.cmpf(arith.CmpFPredicate.ONE, acc_bg, c0_f32))
                        )
                        with ir.InsertionPoint(if_l0_bg.then_block):
                            bg_dst = (
                                bg_base_i32
                                if c == 0
                                else arith.addi(bg_base_i32, arith.constant(i32, c))
                            )
                            _emit_atomic_add_elem(g_bg_ir, bg_dst, acc_bg, True)
                            scf.yield_([])
                if n_isects > 0:
                    wmax = _ptx_redux_max_s32(my_pair_max)
                    warp_max: ir.Value | None = wmax
                    block_max_last: ir.Value | None = wmax
                else:
                    warp_max = None
                    block_max_last = None
            else:
                bg_dots, warp_max, block_max_last = _mlir_reduce_bg_and_last(
                    pix_lasts=pix_lasts,
                    pix_tfs=pix_tfs,
                    pix_vrs=pix_vrs,
                    bg_ir=bg_ir,
                    g_bg_ir=g_bg_ir,
                    s_wbg_ir=s_wbg_ir,
                    s_wmax_ir=s_wmax_ir,
                    img_id=img_id,
                    tid=tid,
                    tid_i32=tid_i32,
                    warp_idx=warp_idx,
                    is_l0=is_l0,
                    cdim=cdim,
                    has_bg=has_bg,
                    n_isects=n_isects,
                    emit_bg_atomic=(
                        arith.cmpi(arith.CmpIPredicate.slt, ckpt_slot, c0_i32)
                        if use_split
                        else None
                    ),
                )

            tf_vabgs: list[ir.Value] = []
            if need_tf_vabg:
                for p in range(2):
                    if has_alpha_grad and has_bg:
                        tf_vabgs.append(arith.mulf(pix_tfs[p], arith.subf(pix_vas[p], bg_dots[p])))
                    elif has_alpha_grad:
                        tf_vabgs.append(arith.mulf(pix_tfs[p], pix_vas[p]))
                    else:
                        tf_vabgs.append(arith.negf(arith.mulf(pix_tfs[p], bg_dots[p])))

            rg_final: list[ir.Value] = [c0_f32] * (12 if compute_ray_grad else 0)
            if n_isects > 0:
                assert warp_max is not None and block_max_last is not None
                warp_slot_base_i32 = (
                    arith.muli(warp, arith.constant(i32, 2 * chunk_sz)) if is_t8 else c0_i32
                )
                idx2_off_t8 = 4 * 2 * chunk_sz

                def _issue_rev_aos_chunk(buf_slot: ir.Value, b_step_v: ir.Value) -> None:
                    if is_t8:
                        lane_g = arith.andi(lane, arith.constant(i32, 15))
                        half = arith.shrui(lane, arith.constant(i32, 4))
                        is_h0 = arith.cmpi(arith.CmpIPredicate.eq, half, c0_i32)
                        p_step = arith.subi(b_step_v, lane_g)
                        g_pos = arith.addi(start, p_step)
                        p_valid = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sge, p_step, c0_i32),
                            arith.cmpi(
                                arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)
                            ),
                        )
                        if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_pvalid.then_block):
                            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                        with ir.InsertionPoint(if_pvalid.else_block):
                            scf.yield_([cm1_i32])
                        flat_g = if_pvalid.results[0]
                        p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32)
                        if_gbn = scf.IfOp(p_gid_ok, [i32], has_else=True)
                        with ir.InsertionPoint(if_gbn.then_block):
                            scf.yield_(
                                [arith.addi(b_off_i32, arith.remui(flat_g, arith.constant(i32, N)))]
                            )
                        with ir.InsertionPoint(if_gbn.else_block):
                            scf.yield_([c0_i32])
                        g_bn = if_gbn.results[0]
                        buf_off = arith.addi(warp_slot_base_i32, arith.muli(buf_slot, c32_i32))
                        s_idx_i32 = arith.addi(buf_off, lane_g)
                        if_h0 = scf.IfOp(is_h0)
                        with ir.InsertionPoint(if_h0.then_block):
                            si_u32 = _smem_addr_u32(b_sidx, s_idx_i32)
                            _ptx_st_shared_i32(flat_g, si_u32, 0)
                            _ptx_st_shared_i32(g_bn, si_u32, idx2_off_t8 * 4)
                            scf.yield_([])
                        if_pg = scf.IfOp(p_gid_ok)
                        with ir.InsertionPoint(if_pg.then_block):
                            sf_base_u32 = _smem_addr_u32(
                                b_fwd, arith.muli(s_idx_i32, arith.constant(i32, fwd_stride))
                            )
                            gf_base = arith.muli(
                                arith.extsi(i64, flat_g), arith.constant(i64, fwd_stride)
                            )
                            for v_i in range(0, n_vecs_fwd, 2):
                                if v_i + 1 < n_vecs_fwd:
                                    v_off = arith.select(
                                        is_h0,
                                        arith.constant(i32, v_i * 4),
                                        arith.constant(i32, (v_i + 1) * 4),
                                    )
                                    _ptx_cp_async_16_u32(
                                        _smem_addr_u32(sf_base_u32, v_off),
                                        pf_ir,
                                        arith.addi(gf_base, arith.extsi(i64, v_off)),
                                    )
                                else:
                                    if_ev = scf.IfOp(is_h0)
                                    with ir.InsertionPoint(if_ev.then_block):
                                        _ptx_cp_async_16_u32(
                                            sf_base_u32,
                                            pf_ir,
                                            arith.addi(gf_base, arith.constant(i64, v_i * 4)),
                                            v_i * 16,
                                        )
                                        scf.yield_([])
                            scf.yield_([])
                        _ptx_cp_async_commit()
                        return

                    buf_off = arith.muli(buf_slot, c32_i32)
                    p_step = arith.subi(b_step_v, lane)
                    g_pos = arith.addi(start, p_step)
                    p_valid = arith.andi(
                        arith.cmpi(
                            arith.CmpIPredicate.sge, p_step, seg_start if use_split else c0_i32
                        ),
                        arith.cmpi(arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)),
                    )
                    if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
                    with ir.InsertionPoint(if_pvalid.then_block):
                        scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                    with ir.InsertionPoint(if_pvalid.else_block):
                        scf.yield_([cm1_i32])
                    flat_g = if_pvalid.results[0]
                    p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32)
                    if_gbn = scf.IfOp(p_gid_ok, [i32], has_else=True)
                    with ir.InsertionPoint(if_gbn.then_block):
                        scf.yield_(
                            [arith.addi(b_off_i32, arith.remui(flat_g, arith.constant(i32, N)))]
                        )
                    with ir.InsertionPoint(if_gbn.else_block):
                        scf.yield_([c0_i32])
                    g_bn = if_gbn.results[0]
                    s_idx_i32 = arith.addi(buf_off, lane)
                    is_w0 = arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32)
                    if_w0 = scf.IfOp(is_w0)
                    with ir.InsertionPoint(if_w0.then_block):
                        si_u32 = _smem_addr_u32(b_sidx, s_idx_i32)
                        _ptx_st_shared_i32(flat_g, si_u32, 0)
                        _ptx_st_shared_i32(g_bn, si_u32, 2 * chunk_sz * 4)
                        scf.yield_([])
                    if_pg = scf.IfOp(p_gid_ok)
                    with ir.InsertionPoint(if_pg.then_block):
                        sf_base_u32 = _smem_addr_u32(
                            b_fwd, arith.muli(s_idx_i32, arith.constant(i32, fwd_stride))
                        )
                        gf_base = arith.muli(
                            arith.extsi(i64, flat_g), arith.constant(i64, fwd_stride)
                        )
                        w4_i32 = arith.shli(warp, arith.constant(i32, 2))
                        _ptx_cp_async_16_u32(
                            _smem_addr_u32(sf_base_u32, w4_i32),
                            pf_ir,
                            arith.addi(gf_base, arith.extsi(i64, w4_i32)),
                        )
                        for extra_v in range(4, n_vecs_fwd):
                            if_ev = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.eq, warp, arith.constant(i32, extra_v - 4)
                                )
                            )
                            with ir.InsertionPoint(if_ev.then_block):
                                _ptx_cp_async_16_u32(
                                    sf_base_u32,
                                    pf_ir,
                                    arith.addi(gf_base, arith.constant(i64, extra_v * 4)),
                                    extra_v * 16,
                                )
                                scf.yield_([])
                        scf.yield_([])
                    _ptx_cp_async_commit()

                def _emit_nz_g(
                    t_ref: ir.Value, g_id: ir.Value, stride: int, offset: int, val: ir.Value
                ) -> None:
                    if_nz = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, val, c0_f32))
                    with ir.InsertionPoint(if_nz.then_block):
                        base_i32 = (
                            g_id if stride == 1 else arith.muli(g_id, arith.constant(i32, stride))
                        )
                        out_i32 = (
                            base_i32
                            if offset == 0
                            else arith.addi(base_i32, arith.constant(i32, offset))
                        )
                        _emit_atomic_add_elem(t_ref, out_i32, val, True)
                        scf.yield_([])

                def _emit_nz_g_v4(
                    t_ref: ir.Value,
                    g_id: ir.Value,
                    v0: ir.Value,
                    v1: ir.Value,
                    v2: ir.Value,
                    v3: ir.Value,
                ) -> None:
                    nz01 = arith.ori(
                        arith.cmpf(arith.CmpFPredicate.ONE, v0, c0_f32),
                        arith.cmpf(arith.CmpFPredicate.ONE, v1, c0_f32),
                    )
                    nz23 = arith.ori(
                        arith.cmpf(arith.CmpFPredicate.ONE, v2, c0_f32),
                        arith.cmpf(arith.CmpFPredicate.ONE, v3, c0_f32),
                    )
                    if_nz4 = scf.IfOp(arith.ori(nz01, nz23))
                    with ir.InsertionPoint(if_nz4.then_block):
                        _emit_atomic_add_v4_f32(
                            t_ref, arith.shli(g_id, arith.constant(i32, 2)), v0, v1, v2, v3
                        )
                        scf.yield_([])

                use_bw_v8 = _is_blackwell()

                def _flush_eval3d_t8(cur_off_i32_v: ir.Value) -> None:
                    _ptx_bar_warp_sync()
                    if_l16 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, lane, c32_i32))
                    with ir.InsertionPoint(if_l16.then_block):
                        wk_l = arith.addi(arith.muli(warp, arith.constant(i32, chunk_sz)), lane)
                        h0 = _ptx_ld_shared_i32(_smem_addr_u32(b_whit, wk_l))
                        if_h0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, h0, c0_i32))
                        with ir.InsertionPoint(if_h0.then_block):
                            idx_slot = arith.addi(cur_off_i32_v, lane)
                            si_u32 = _smem_addr_u32(b_sidx, idx_slot)
                            fg_out = _ptx_ld_shared_i32(si_u32, 0)
                            if_fg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, fg_out, c0_i32))
                            with ir.InsertionPoint(if_fg.then_block):
                                bg_out = _ptx_ld_shared_i32(si_u32, idx2_off_t8 * 4)
                                sg_w0 = _smem_addr_u32(
                                    b_grad, arith.muli(wk_l, arith.constant(i32, grad_stride))
                                )

                                def _ld_w0(f_i: int) -> ir.Value:
                                    return _ptx_ld_shared_f32(sg_w0, f_i * 4)

                                bb_i64 = arith.muli(
                                    arith.extsi(i64, bg_out), arith.constant(i64, 16)
                                )
                                if use_bw_v8:
                                    m0, m1, m2, q_inv, qw, qx, qy, qz = _ptx_ld_global_v8_f32(
                                        pb_ir, bb_i64
                                    )
                                    s0, s1, s2, is0, is1, is2, _, _ = _ptx_ld_global_v8_f32(
                                        pb_ir, arith.addi(bb_i64, arith.constant(i64, 8))
                                    )
                                else:
                                    m0, m1, m2, q_inv = _ptx_ld_global_v4_f32(pb_ir, bb_i64)
                                    qw, qx, qy, qz = _ptx_ld_global_v4_f32(
                                        pb_ir, arith.addi(bb_i64, arith.constant(i64, 4))
                                    )
                                    s0, s1, s2, is0 = _ptx_ld_global_v4_f32(
                                        pb_ir, arith.addi(bb_i64, arith.constant(i64, 8))
                                    )
                                    is1, is2 = _ptx_ld_global_v2_f32(
                                        pb_ir, arith.addi(bb_i64, arith.constant(i64, 12))
                                    )
                                r00, r01, r02, r10, r11, r12, r20, r21, r22 = (
                                    _mlir_unit_quat_to_rot(qw, qx, qy, qz)
                                )
                                vrtd0 = arith.mulf(_ld_w0(0), is0)
                                vrtd1 = arith.mulf(_ld_w0(1), is1)
                                vrtd2 = arith.mulf(_ld_w0(2), is2)
                                gm0 = arith.negf(
                                    math_d.fma(
                                        r00, vrtd0, math_d.fma(r01, vrtd1, arith.mulf(r02, vrtd2))
                                    )
                                )
                                gm1 = arith.negf(
                                    math_d.fma(
                                        r10, vrtd0, math_d.fma(r11, vrtd1, arith.mulf(r12, vrtd2))
                                    )
                                )
                                gm2 = arith.negf(
                                    math_d.fma(
                                        r20, vrtd0, math_d.fma(r21, vrtd1, arith.mulf(r22, vrtd2))
                                    )
                                )
                                _emit_nz_g(g_m_ir, bg_out, 3, 0, gm0)
                                _emit_nz_g(g_m_ir, bg_out, 3, 1, gm1)
                                _emit_nz_g(g_m_ir, bg_out, 3, 2, gm2)

                                gs_hds = (
                                    [_ld_w0(hd_off), _ld_w0(hd_off + 1), _ld_w0(hd_off + 2)]
                                    if use_hit_distance
                                    else [c0_f32, c0_f32, c0_f32]
                                )
                                for j, (sj, isj) in enumerate(((s0, is0), (s1, is1), (s2, is2))):
                                    gsj = arith.subf(
                                        gs_hds[j],
                                        arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, sj, c_s_eps),
                                            arith.mulf(_ld_w0(3 + j), isj),
                                            c0_f32,
                                        ),
                                    )
                                    _emit_nz_g(g_s_ir, bg_out, 3, j, gsj)

                                if pinhole_inline:
                                    assert pin_ro is not None
                                    dm0 = arith.subf(pin_ro[0], m0)
                                    dm1 = arith.subf(pin_ro[1], m1)
                                    dm2 = arith.subf(pin_ro[2], m2)
                                    vr00 = math_d.fma(dm0, vrtd0, arith.mulf(_ld_w0(6), is0))
                                    vr01 = math_d.fma(dm0, vrtd1, arith.mulf(_ld_w0(7), is1))
                                    vr02 = math_d.fma(dm0, vrtd2, arith.mulf(_ld_w0(8), is2))
                                    vr10 = math_d.fma(dm1, vrtd0, arith.mulf(_ld_w0(9), is0))
                                    vr11 = math_d.fma(dm1, vrtd1, arith.mulf(_ld_w0(10), is1))
                                    vr12 = math_d.fma(dm1, vrtd2, arith.mulf(_ld_w0(11), is2))
                                    vr20 = math_d.fma(dm2, vrtd0, arith.mulf(_ld_w0(12), is0))
                                    vr21 = math_d.fma(dm2, vrtd1, arith.mulf(_ld_w0(13), is1))
                                    vr22 = math_d.fma(dm2, vrtd2, arith.mulf(_ld_w0(14), is2))
                                else:
                                    vr00 = arith.mulf(_ld_w0(6), is0)
                                    vr01 = arith.mulf(_ld_w0(7), is1)
                                    vr02 = arith.mulf(_ld_w0(8), is2)
                                    vr10 = arith.mulf(_ld_w0(9), is0)
                                    vr11 = arith.mulf(_ld_w0(10), is1)
                                    vr12 = arith.mulf(_ld_w0(11), is2)
                                    vr20 = arith.mulf(_ld_w0(12), is0)
                                    vr21 = arith.mulf(_ld_w0(13), is1)
                                    vr22 = arith.mulf(_ld_w0(14), is2)
                                if eff_normal_grad:
                                    vr02 = arith.addf(vr02, _ld_w0(vn_off))
                                    vr12 = arith.addf(vr12, _ld_w0(vn_off + 1))
                                    vr22 = arith.addf(vr22, _ld_w0(vn_off + 2))
                                gq0, gq1, gq2, gq3 = _mlir_gq_from_vr(
                                    vr00,
                                    vr01,
                                    vr02,
                                    vr10,
                                    vr11,
                                    vr12,
                                    vr20,
                                    vr21,
                                    vr22,
                                    qw,
                                    qx,
                                    qy,
                                    qz,
                                    q_inv,
                                )
                                _emit_nz_g_v4(g_q_ir, bg_out, gq0, gq1, gq2, gq3)
                                _emit_nz_g(g_opa_ir, fg_out, 1, 0, _ld_w0(15))
                                for c in range(n_col_stored):
                                    _emit_nz_g(g_col_ir, fg_out, cdim, c, _ld_w0(16 + c))
                                scf.yield_([])
                            scf.yield_([])
                        scf.yield_([])

                def _flush_eval3d_t16(cur_off_i32_v: ir.Value, cur_whit_base_v: ir.Value) -> None:
                    idx_slot = arith.addi(cur_off_i32_v, lane)
                    si_u32 = _smem_addr_u32(b_sidx, idx_slot)
                    fg_out = _ptx_ld_shared_i32(si_u32, 0)
                    if_fg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, fg_out, c0_i32))
                    with ir.InsertionPoint(if_fg.then_block):
                        sw_lane = _smem_addr_u32(b_whit, arith.addi(cur_whit_base_v, lane))
                        hs = [_ptx_ld_shared_i32(sw_lane, w * chunk_sz * 4) for w in range(4)]
                        any_h = arith.ori(arith.ori(hs[0], hs[1]), arith.ori(hs[2], hs[3]))
                        if_any_h = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, any_h, c0_i32))
                        with ir.InsertionPoint(if_any_h.then_block):
                            bg_out = _ptx_ld_shared_i32(si_u32, 2 * chunk_sz * 4)
                            bb_i64 = arith.muli(arith.extsi(i64, bg_out), arith.constant(i64, 16))
                            h_bools = [
                                arith.cmpi(arith.CmpIPredicate.ne, h_w, c0_i32) for h_w in hs
                            ]
                            sg_lane = _smem_addr_u32(
                                b_grad, arith.muli(lane, arith.constant(i32, grad_stride))
                            )
                            w_stride_b = chunk_sz * grad_stride * 4

                            def _sum_4w(f_idx: int) -> ir.Value:
                                acc = arith.select(
                                    h_bools[0], _ptx_ld_shared_f32(sg_lane, f_idx * 4), c0_f32
                                )
                                for w_i in range(1, 4):
                                    wv = arith.select(
                                        h_bools[w_i],
                                        _ptx_ld_shared_f32(sg_lane, w_i * w_stride_b + f_idx * 4),
                                        c0_f32,
                                    )
                                    acc = arith.addf(acc, wv)
                                return acc

                            # Warp 0: g_quats (4)
                            if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                            with ir.InsertionPoint(if_w0.then_block):
                                bb_idx = arith.index_cast(idx_ty, bb_i64)
                                is0 = memref_d.load(
                                    pb_ir, [arith.addi(bb_idx, arith.constant(idx_ty, 11))]
                                )
                                is1, is2 = _ptx_ld_global_v2_f32(
                                    pb_ir, arith.addi(bb_i64, arith.constant(i64, 12))
                                )
                                if pinhole_inline:
                                    assert pin_ro is not None
                                    if use_bw_v8:
                                        m0, m1, m2, q_inv, qw, qx, qy, qz = _ptx_ld_global_v8_f32(
                                            pb_ir, bb_i64
                                        )
                                    else:
                                        m0, m1, m2, q_inv = _ptx_ld_global_v4_f32(pb_ir, bb_i64)
                                        qw, qx, qy, qz = _ptx_ld_global_v4_f32(
                                            pb_ir, arith.addi(bb_i64, arith.constant(i64, 4))
                                        )
                                    dm0 = arith.subf(pin_ro[0], m0)
                                    dm1 = arith.subf(pin_ro[1], m1)
                                    dm2 = arith.subf(pin_ro[2], m2)
                                    vrtd0 = arith.mulf(_sum_4w(0), is0)
                                    vrtd1 = arith.mulf(_sum_4w(1), is1)
                                    vrtd2 = arith.mulf(_sum_4w(2), is2)
                                    vr00 = math_d.fma(dm0, vrtd0, arith.mulf(_sum_4w(6), is0))
                                    vr01 = math_d.fma(dm0, vrtd1, arith.mulf(_sum_4w(7), is1))
                                    vr02 = math_d.fma(dm0, vrtd2, arith.mulf(_sum_4w(8), is2))
                                    vr10 = math_d.fma(dm1, vrtd0, arith.mulf(_sum_4w(9), is0))
                                    vr11 = math_d.fma(dm1, vrtd1, arith.mulf(_sum_4w(10), is1))
                                    vr12 = math_d.fma(dm1, vrtd2, arith.mulf(_sum_4w(11), is2))
                                    vr20 = math_d.fma(dm2, vrtd0, arith.mulf(_sum_4w(12), is0))
                                    vr21 = math_d.fma(dm2, vrtd1, arith.mulf(_sum_4w(13), is1))
                                    vr22 = math_d.fma(dm2, vrtd2, arith.mulf(_sum_4w(14), is2))
                                else:
                                    qw, qx, qy, qz = _ptx_ld_global_v4_f32(
                                        pb_ir, arith.addi(bb_i64, arith.constant(i64, 4))
                                    )
                                    q_inv = memref_d.load(
                                        pb_ir, [arith.addi(bb_idx, arith.constant(idx_ty, 3))]
                                    )
                                    vr00 = arith.mulf(_sum_4w(6), is0)
                                    vr01 = arith.mulf(_sum_4w(7), is1)
                                    vr02 = arith.mulf(_sum_4w(8), is2)
                                    vr10 = arith.mulf(_sum_4w(9), is0)
                                    vr11 = arith.mulf(_sum_4w(10), is1)
                                    vr12 = arith.mulf(_sum_4w(11), is2)
                                    vr20 = arith.mulf(_sum_4w(12), is0)
                                    vr21 = arith.mulf(_sum_4w(13), is1)
                                    vr22 = arith.mulf(_sum_4w(14), is2)
                                if eff_normal_grad:
                                    vr02 = arith.addf(vr02, _sum_4w(vn_off))
                                    vr12 = arith.addf(vr12, _sum_4w(vn_off + 1))
                                    vr22 = arith.addf(vr22, _sum_4w(vn_off + 2))
                                gq0, gq1, gq2, gq3 = _mlir_gq_from_vr(
                                    vr00,
                                    vr01,
                                    vr02,
                                    vr10,
                                    vr11,
                                    vr12,
                                    vr20,
                                    vr21,
                                    vr22,
                                    qw,
                                    qx,
                                    qy,
                                    qz,
                                    q_inv,
                                )
                                _emit_nz_g_v4(g_q_ir, bg_out, gq0, gq1, gq2, gq3)
                                scf.yield_([])

                            # Warp 1: g_means (3) + g_opacities (1)
                            if_w1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32))
                            with ir.InsertionPoint(if_w1.then_block):
                                qw, qx, qy, qz = _ptx_ld_global_v4_f32(
                                    pb_ir, arith.addi(bb_i64, arith.constant(i64, 4))
                                )
                                bb_idx = arith.index_cast(idx_ty, bb_i64)
                                is0 = memref_d.load(
                                    pb_ir, [arith.addi(bb_idx, arith.constant(idx_ty, 11))]
                                )
                                is1, is2 = _ptx_ld_global_v2_f32(
                                    pb_ir, arith.addi(bb_i64, arith.constant(i64, 12))
                                )
                                r00, r01, r02, r10, r11, r12, r20, r21, r22 = (
                                    _mlir_unit_quat_to_rot(qw, qx, qy, qz)
                                )
                                vrtd0 = arith.mulf(_sum_4w(0), is0)
                                vrtd1 = arith.mulf(_sum_4w(1), is1)
                                vrtd2 = arith.mulf(_sum_4w(2), is2)
                                gm0 = arith.negf(
                                    math_d.fma(
                                        r00, vrtd0, math_d.fma(r01, vrtd1, arith.mulf(r02, vrtd2))
                                    )
                                )
                                gm1 = arith.negf(
                                    math_d.fma(
                                        r10, vrtd0, math_d.fma(r11, vrtd1, arith.mulf(r12, vrtd2))
                                    )
                                )
                                gm2 = arith.negf(
                                    math_d.fma(
                                        r20, vrtd0, math_d.fma(r21, vrtd1, arith.mulf(r22, vrtd2))
                                    )
                                )
                                _emit_nz_g(g_m_ir, bg_out, 3, 0, gm0)
                                _emit_nz_g(g_m_ir, bg_out, 3, 1, gm1)
                                _emit_nz_g(g_m_ir, bg_out, 3, 2, gm2)
                                _emit_nz_g(g_opa_ir, fg_out, 1, 0, _sum_4w(15))
                                scf.yield_([])

                            # Warp 2: g_scales (3)
                            if_w2 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 2))
                            )
                            with ir.InsertionPoint(if_w2.then_block):
                                if use_bw_v8:
                                    s0, s1, s2, is0, is1, is2, _, _ = _ptx_ld_global_v8_f32(
                                        pb_ir, arith.addi(bb_i64, arith.constant(i64, 8))
                                    )
                                else:
                                    s0, s1, s2, is0 = _ptx_ld_global_v4_f32(
                                        pb_ir, arith.addi(bb_i64, arith.constant(i64, 8))
                                    )
                                    is1, is2 = _ptx_ld_global_v2_f32(
                                        pb_ir, arith.addi(bb_i64, arith.constant(i64, 12))
                                    )
                                gs_hds = (
                                    [_sum_4w(hd_off), _sum_4w(hd_off + 1), _sum_4w(hd_off + 2)]
                                    if use_hit_distance
                                    else [c0_f32, c0_f32, c0_f32]
                                )
                                for j, (sj, isj) in enumerate(((s0, is0), (s1, is1), (s2, is2))):
                                    gsj = arith.subf(
                                        gs_hds[j],
                                        arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, sj, c_s_eps),
                                            arith.mulf(_sum_4w(3 + j), isj),
                                            c0_f32,
                                        ),
                                    )
                                    _emit_nz_g(g_s_ir, bg_out, 3, j, gsj)
                                scf.yield_([])

                            # Warp 3: g_colors
                            if_w3 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 3))
                            )
                            with ir.InsertionPoint(if_w3.then_block):
                                for c in range(n_col_stored):
                                    _emit_nz_g(g_col_ir, fg_out, cdim, c, _sum_4w(16 + c))
                                scf.yield_([])
                            scf.yield_([])
                        scf.yield_([])

                # Carry floats: [T0, T1, *buf0, *buf1, *(bn0..2 p0, p1), *(gro0..2, grd0..2 p0, p1)]
                n_bn_st = 6 if eff_normal_grad else 0
                n_rg_st = 12 if compute_ray_grad else 0
                st_f_cnt = 2 + 2 * cdim + n_bn_st + n_rg_st
                in_tys = [f32] * st_f_cnt
                seg_top = (
                    arith.minsi(block_max_last, arith.subi(seg_end, c1_i32))
                    if use_split
                    else block_max_last
                )
                seg_lo = seg_start if use_split else c0_i32

                if_has_work = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.sge, seg_top, seg_lo),
                    [f32] * n_rg_st if compute_ray_grad else [],
                    has_else=compute_ray_grad,
                )
                with ir.InsertionPoint(if_has_work.then_block):
                    if not is_t8:
                        _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, tid_i32))
                    _issue_rev_aos_chunk(c0_i32, seg_top)
                    _ptx_cp_async_wait_all()
                    if is_t8:
                        _ptx_bar_warp_sync()
                    else:
                        gpu_d.barrier()

                    if use_split:
                        assert out_rgb_ro_ir is not None and ckpt_buf_ro_ir is not None
                        is_int_seg = arith.cmpi(arith.CmpIPredicate.sge, ckpt_slot, c0_i32)
                        ch_want = [
                            0,
                            *range(1, 1 + cdim),
                            *(range(1 + cdim, 4 + cdim) if eff_normal_grad else ()),
                        ]
                        lpix0 = arith.ori(
                            arith.shli(arith.addi(wy, ly), arith.constant(i32, 4)),
                            arith.addi(wx, lx0),
                        )
                        lpix1 = arith.addi(lpix0, c1_i32)
                        p_in_cnt = len(ch_want)
                        p_res: list[list[ir.Value]] = []
                        for p, (pix_p, lpix_p) in enumerate(((pix0_idx, lpix0), (pix1_idx, lpix1))):
                            need_ck = arith.andi(
                                is_int_seg,
                                arith.cmpi(arith.CmpIPredicate.sge, pix_lasts[p], seg_end),
                            )
                            if_cp = scf.IfOp(need_ck, [f32] * p_in_cnt, has_else=True)
                            with ir.InsertionPoint(if_cp.then_block):
                                loaded = _mlir_splitk_load_planes(
                                    ckpt_buf_ro_ir, ckpt_slot, lpix_p, n_ck_ch, ch_want
                                )
                                ck_t = loaded[0]
                                ck_acc = loaded[1 : 1 + cdim]
                                ck_nor = loaded[1 + cdim :] if eff_normal_grad else []
                                base_c = (
                                    pix_p
                                    if cdim == 1
                                    else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                                )
                                bg_base_c = (
                                    arith.index_cast(
                                        idx_ty,
                                        img_id
                                        if cdim == 1
                                        else arith.muli(img_id, arith.constant(i32, cdim)),
                                    )
                                    if has_bg
                                    else arith.constant(idx_ty, 0)
                                )
                                ib: list[ir.Value] = []
                                for c in range(cdim):
                                    out_c = memref_d.load(
                                        out_rgb_ro_ir,
                                        [
                                            base_c
                                            if c == 0
                                            else arith.addi(base_c, arith.constant(idx_ty, c))
                                        ],
                                    )
                                    if has_bg:
                                        assert bg_ir is not None
                                        bg_c = memref_d.load(
                                            bg_ir,
                                            [
                                                bg_base_c
                                                if c == 0
                                                else arith.addi(
                                                    bg_base_c, arith.constant(idx_ty, c)
                                                )
                                            ],
                                        )
                                        out_c = arith.subf(out_c, arith.mulf(pix_tfs[p], bg_c))
                                    ib.append(arith.subf(out_c, ck_acc[c]))
                                ibn: list[ir.Value] = []
                                if eff_normal_grad:
                                    assert out_nor_ro_ir is not None
                                    p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                                    for j in range(3):
                                        on_j = memref_d.load(
                                            out_nor_ro_ir,
                                            [
                                                p3
                                                if j == 0
                                                else arith.addi(p3, arith.constant(idx_ty, j))
                                            ],
                                        )
                                        ibn.append(arith.subf(on_j, ck_nor[j]))
                                scf.yield_([ck_t, *ib, *ibn])
                            with ir.InsertionPoint(if_cp.else_block):
                                scf.yield_([pix_tfs[p], *([c0_f32] * (p_in_cnt - 1))])
                            p_res.append(list(if_cp.results))
                        init_floats: list[ir.Value] = [
                            p_res[0][0],
                            p_res[1][0],
                            *p_res[0][1 : 1 + cdim],
                            *p_res[1][1 : 1 + cdim],
                        ]
                        if eff_normal_grad:
                            init_floats.extend(p_res[0][1 + cdim : 4 + cdim])
                            init_floats.extend(p_res[1][1 + cdim : 4 + cdim])
                        if compute_ray_grad:
                            init_floats.extend([c0_f32] * n_rg_st)
                    else:
                        init_floats = [pix_tfs[0], pix_tfs[1], *([c0_f32] * (st_f_cnt - 2))]

                    iter_types = [i32, i32, *in_tys]
                    init_vals = [seg_top, c0_i32, *init_floats]
                    w_loop = scf.WhileOp(iter_types, init_vals)
                    w_before = w_loop.before.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_before):
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.sge, w_before.arguments[0], seg_lo),
                            list(w_before.arguments),
                        )
                    w_after = w_loop.after.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_after):
                        base_step = w_after.arguments[0]
                        cur_buf = w_after.arguments[1]
                        w_floats = list(w_after.arguments[2:])
                        next_step = arith.subi(base_step, c32_i32)
                        has_next = arith.cmpi(arith.CmpIPredicate.sge, next_step, seg_lo)
                        nxt_buf = arith.subi(c1_i32, cur_buf)

                        if is_t8:
                            if_zwh = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, lane, c32_i32))
                            with ir.InsertionPoint(if_zwh.then_block):
                                zwh_i32 = arith.addi(
                                    arith.muli(warp, arith.constant(i32, chunk_sz)), lane
                                )
                                _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, zwh_i32))
                                scf.yield_([])
                            _ptx_bar_warp_sync()

                        if_issue = scf.IfOp(has_next)
                        with ir.InsertionPoint(if_issue.then_block):
                            _issue_rev_aos_chunk(nxt_buf, next_step)
                            if not is_t8:
                                nxt_wh_i32 = arith.addi(
                                    arith.muli(nxt_buf, arith.constant(i32, 4 * chunk_sz)), tid_i32
                                )
                                _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, nxt_wh_i32))
                            scf.yield_([])
                        cur_off_i32 = arith.addi(warp_slot_base_i32, arith.muli(cur_buf, c32_i32))
                        cur_whit_base_i32 = (
                            None
                            if is_t8
                            else arith.muli(cur_buf, arith.constant(i32, 4 * chunk_sz))
                        )

                        chunk_low = arith.maxsi(
                            arith.subi(base_step, arith.constant(i32, chunk_sz - 1)), seg_lo
                        )
                        if_active_w = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.sle, chunk_low, warp_max),
                            in_tys,
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_active_w.then_block):
                            k_start = arith.maxsi(arith.subi(base_step, warp_max), c0_i32)
                            k_end = arith.minsi(
                                arith.addi(arith.subi(base_step, seg_lo), c1_i32), c32_i32
                            )
                            # Each lane culls one Gaussian of the chunk against this warp's
                            # rays, and the loop skips the ones that cannot reach them. As in the
                            # 2DGS backward, the counter loop stays and the skip is a uniform test.
                            slot_l = arith.addi(cur_off_i32, lane)
                            g_l = _ptx_ld_shared_i32(_smem_addr_u32(b_sidx, slot_l))
                            if _CULL_EVAL3D:
                                assert cull_rd_box is not None
                                sf_l = _smem_addr_u32(
                                    b_fwd, arith.muli(slot_l, arith.constant(i32, fwd_stride))
                                )
                                cull_vals = [
                                    x
                                    for off in (0, 16, 32)
                                    for x in _ptx_ld_shared_v4_f32(sf_l, off)
                                ]
                                reach_l = _mlir_eval3d_reaches_box(
                                    cull_vals[:9],
                                    cull_vals[9:12],
                                    _ptx_ld_shared_f32(sf_l, 48),
                                    cull_ro_box,
                                    cull_rd_box,
                                )
                            else:
                                reach_l = c1_i1
                            k_mask = _ptx_vote_ballot(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sge, g_l, c0_i32), reach_l
                                )
                            )
                            k_loop = scf.ForOp(k_start, k_end, c1_i32, w_floats)
                            with ir.InsertionPoint(k_loop.body):
                                k_i32 = k_loop.induction_variable
                                slot_k = arith.addi(cur_off_i32, k_i32)
                                k_st = list(k_loop.inner_iter_args)
                                if_gk = scf.IfOp(
                                    arith.cmpi(
                                        arith.CmpIPredicate.ne,
                                        arith.andi(arith.shrui(k_mask, k_i32), c1_i32),
                                        c0_i32,
                                    ),
                                    in_tys,
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_gk.then_block):
                                    step_k = arith.subi(base_step, k_i32)
                                    sf_k = _smem_addr_u32(
                                        b_fwd,
                                        arith.muli(slot_k, arith.constant(i32, fwd_stride)),
                                    )

                                    def _ld_f(off_f: int) -> ir.Value:
                                        return _ptx_ld_shared_f32(sf_k, off_f * 4)

                                    # Compact deferred accumulators across p=0,1:
                                    # summed: [v_gro(3), gs_raw_d(3), *(avr(9) if non-pinhole),
                                    #          g_op(1), *(gs_hd(3)), *(avn(3))]
                                    # per-pixel rank-1 factors: [fac, *(v_grdr(3) if pinhole)]
                                    n_sum_f = (
                                        7
                                        + (0 if pinhole_inline else 9)
                                        + (3 if use_hit_distance else 0)
                                        + (3 if eff_normal_grad else 0)
                                    )
                                    n_pfac = 4 if pinhole_inline else 1
                                    n_pair_def = n_sum_f + 2 * n_pfac
                                    pair_tys = [i1, *in_tys, *([f32] * n_pair_def)]
                                    if_pair = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.sle, step_k, my_pair_max),
                                        pair_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_pair.then_block):
                                        t_pair = [k_st[0], k_st[1]]
                                        b_pair = [
                                            k_st[2 : 2 + cdim],
                                            k_st[2 + cdim : 2 + 2 * cdim],
                                        ]
                                        cur_off_st = 2 + 2 * cdim
                                        bn_pair = (
                                            [
                                                k_st[cur_off_st : cur_off_st + 3],
                                                k_st[cur_off_st + 3 : cur_off_st + 6],
                                            ]
                                            if eff_normal_grad
                                            else [[], []]
                                        )
                                        cur_off_st += n_bn_st
                                        rg_pair = (
                                            [
                                                k_st[cur_off_st : cur_off_st + 6],
                                                k_st[cur_off_st + 6 : cur_off_st + 12],
                                            ]
                                            if compute_ray_grad
                                            else [[], []]
                                        )

                                        any_p = c0_i1
                                        sum_acc = [c0_f32] * n_sum_f
                                        pfac_pair: list[list[ir.Value]] = [
                                            [c0_f32] * n_pfac,
                                            [c0_f32] * n_pfac,
                                        ]
                                        pix_state_tys = [
                                            i1,
                                            f32,
                                            *(
                                                [f32]
                                                * (
                                                    cdim
                                                    + (3 if eff_normal_grad else 0)
                                                    + (6 if compute_ray_grad else 0)
                                                    + n_sum_f
                                                    + n_pfac
                                                )
                                            ),
                                        ]

                                        for p in range(2):
                                            cur_t = t_pair[p]
                                            cur_b = b_pair[p]
                                            cur_bn = bn_pair[p]
                                            cur_rg = rg_pair[p]
                                            rd0, rd1, rd2 = pix_rd[p]
                                            # Load rs00..rs22 row-by-row inline so 9 regs die before if_hit!
                                            if pinhole_inline:
                                                gro0_e, gro1_e, gro2_e = (
                                                    _ld_f(9),
                                                    _ld_f(10),
                                                    _ld_f(11),
                                                )
                                                d0_p = d1_p = d2_p = c0_f32
                                                grd_r0 = math_d.fma(
                                                    _ld_f(0),
                                                    rd0,
                                                    math_d.fma(
                                                        _ld_f(1), rd1, arith.mulf(_ld_f(2), rd2)
                                                    ),
                                                )
                                                grd_r1 = math_d.fma(
                                                    _ld_f(3),
                                                    rd0,
                                                    math_d.fma(
                                                        _ld_f(4), rd1, arith.mulf(_ld_f(5), rd2)
                                                    ),
                                                )
                                                grd_r2 = math_d.fma(
                                                    _ld_f(6),
                                                    rd0,
                                                    math_d.fma(
                                                        _ld_f(7), rd1, arith.mulf(_ld_f(8), rd2)
                                                    ),
                                                )
                                            else:
                                                d0_p = arith.subf(pix_ro[p][0], _ld_f(9))
                                                d1_p = arith.subf(pix_ro[p][1], _ld_f(10))
                                                d2_p = arith.subf(pix_ro[p][2], _ld_f(11))
                                                r0, r1, r2 = _ld_f(0), _ld_f(1), _ld_f(2)
                                                gro0_e = math_d.fma(
                                                    r0,
                                                    d0_p,
                                                    math_d.fma(r1, d1_p, arith.mulf(r2, d2_p)),
                                                )
                                                grd_r0 = math_d.fma(
                                                    r0,
                                                    rd0,
                                                    math_d.fma(r1, rd1, arith.mulf(r2, rd2)),
                                                )
                                                r0, r1, r2 = _ld_f(3), _ld_f(4), _ld_f(5)
                                                gro1_e = math_d.fma(
                                                    r0,
                                                    d0_p,
                                                    math_d.fma(r1, d1_p, arith.mulf(r2, d2_p)),
                                                )
                                                grd_r1 = math_d.fma(
                                                    r0,
                                                    rd0,
                                                    math_d.fma(r1, rd1, arith.mulf(r2, rd2)),
                                                )
                                                r0, r1, r2 = _ld_f(6), _ld_f(7), _ld_f(8)
                                                gro2_e = math_d.fma(
                                                    r0,
                                                    d0_p,
                                                    math_d.fma(r1, d1_p, arith.mulf(r2, d2_p)),
                                                )
                                                grd_r2 = math_d.fma(
                                                    r0,
                                                    rd0,
                                                    math_d.fma(r1, rd1, arith.mulf(r2, rd2)),
                                                )
                                            gr_norm2 = math_d.fma(
                                                grd_r0,
                                                grd_r0,
                                                math_d.fma(
                                                    grd_r1, grd_r1, arith.mulf(grd_r2, grd_r2)
                                                ),
                                            )
                                            grd_inv = _ptx_rsqrt_approx(
                                                arith.select(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGT,
                                                        gr_norm2,
                                                        c_grd_eps,
                                                    ),
                                                    gr_norm2,
                                                    c_grd_eps,
                                                )
                                            )
                                            # grd_r0..2 die right here (v_grdr*grd_r == tmp*grd)!
                                            grd0 = arith.mulf(grd_r0, grd_inv)
                                            grd1 = arith.mulf(grd_r1, grd_inv)
                                            grd2 = arith.mulf(grd_r2, grd_inv)
                                            t_hit = arith.negf(
                                                math_d.fma(
                                                    grd0,
                                                    gro0_e,
                                                    math_d.fma(
                                                        grd1, gro1_e, arith.mulf(grd2, gro2_e)
                                                    ),
                                                )
                                            )
                                            cx = math_d.fma(
                                                grd1, gro2_e, arith.negf(arith.mulf(grd2, gro1_e))
                                            )
                                            cy = math_d.fma(
                                                grd2, gro0_e, arith.negf(arith.mulf(grd0, gro2_e))
                                            )
                                            cz = math_d.fma(
                                                grd0, gro1_e, arith.negf(arith.mulf(grd1, gro0_e))
                                            )
                                            dist2 = math_d.fma(
                                                cx, cx, math_d.fma(cy, cy, arith.mulf(cz, cz))
                                            )
                                            vis = _ptx_ex2_approx(
                                                arith.mulf(c_neg_half_log2e, dist2)
                                            )
                                            raw_a = arith.mulf(_ld_f(12), vis)
                                            alpha = arith.select(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OLT, raw_a, c_max_alpha
                                                ),
                                                raw_a,
                                                c_max_alpha,
                                            )
                                            hit_p = arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.sle, step_k, pix_lasts[p]
                                                ),
                                                arith.andi(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGE, t_hit, c0_f32
                                                    ),
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGE, alpha, c_alpha_thr
                                                    ),
                                                ),
                                            )
                                            if_hit = scf.IfOp(hit_p, pix_state_tys, has_else=True)
                                            with ir.InsertionPoint(if_hit.then_block):
                                                one_m_a = arith.subf(c1_f32, alpha)
                                                denom = arith.select(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGT,
                                                        c_min_oma,
                                                        one_m_a,
                                                    ),
                                                    c_min_oma,
                                                    one_m_a,
                                                )
                                                ra = _ptx_rcp_approx(denom)
                                                t_b = arith.mulf(cur_t, ra)
                                                fac = arith.mulf(alpha, t_b)
                                                va_t = (
                                                    arith.mulf(tf_vabgs[p], ra)
                                                    if need_tf_vabg
                                                    else c0_f32
                                                )

                                                buf_new: list[ir.Value] = []
                                                hv0 = hv1 = hv2 = hd = c0_f32
                                                s0_h = s1_h = s2_h = c0_f32
                                                if use_hit_distance:
                                                    s0_h = _ld_f(sc_off)
                                                    s1_h = _ld_f(sc_off + 1)
                                                    s2_h = _ld_f(sc_off + 2)
                                                    hv0 = arith.mulf(arith.mulf(s0_h, grd0), t_hit)
                                                    hv1 = arith.mulf(arith.mulf(s1_h, grd1), t_hit)
                                                    hv2 = arith.mulf(arith.mulf(s2_h, grd2), t_hit)
                                                    hd = math_d.sqrt(
                                                        math_d.fma(
                                                            hv0,
                                                            hv0,
                                                            math_d.fma(
                                                                hv1, hv1, arith.mulf(hv2, hv2)
                                                            ),
                                                        )
                                                    )
                                                for c in range(cdim):
                                                    vr_c = pix_vrs[p][c]
                                                    if use_hit_distance and c == cdim - 1:
                                                        va_t = math_d.fma(
                                                            arith.subf(
                                                                arith.mulf(hd, t_b),
                                                                arith.mulf(cur_b[c], ra),
                                                            ),
                                                            vr_c,
                                                            va_t,
                                                        )
                                                        buf_new.append(
                                                            math_d.fma(hd, fac, cur_b[c])
                                                        )
                                                    else:
                                                        col_c = _ld_f(13 + c)
                                                        va_t = math_d.fma(
                                                            arith.subf(
                                                                arith.mulf(col_c, t_b),
                                                                arith.mulf(cur_b[c], ra),
                                                            ),
                                                            vr_c,
                                                            va_t,
                                                        )
                                                        buf_new.append(
                                                            math_d.fma(col_c, fac, cur_b[c])
                                                        )

                                                bn_new: list[ir.Value] = []
                                                avn_p: list[ir.Value] = []
                                                if eff_normal_grad:
                                                    nr02 = _ld_f(nor_off)
                                                    nr12 = _ld_f(nor_off + 1)
                                                    nr22 = _ld_f(nor_off + 2)
                                                    n_dot = math_d.fma(
                                                        nr02,
                                                        rd0,
                                                        math_d.fma(
                                                            nr12, rd1, arith.mulf(nr22, rd2)
                                                        ),
                                                    )
                                                    sign_n = arith.select(
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.OGT, n_dot, c0_f32
                                                        ),
                                                        cm1_f32,
                                                        c1_f32,
                                                    )
                                                    nvs = (
                                                        arith.mulf(sign_n, nr02),
                                                        arith.mulf(sign_n, nr12),
                                                        arith.mulf(sign_n, nr22),
                                                    )
                                                    for j in range(3):
                                                        va_t = math_d.fma(
                                                            arith.subf(
                                                                arith.mulf(nvs[j], t_b),
                                                                arith.mulf(cur_bn[j], ra),
                                                            ),
                                                            pix_vns[p][j],
                                                            va_t,
                                                        )
                                                        bn_new.append(
                                                            math_d.fma(nvs[j], fac, cur_bn[j])
                                                        )
                                                    sn_fac = arith.mulf(sign_n, fac)
                                                    avn_p = [
                                                        arith.mulf(sn_fac, pix_vns[p][j])
                                                        for j in range(3)
                                                    ]

                                                unclamped = arith.cmpf(
                                                    arith.CmpFPredicate.OLE, raw_a, c_max_alpha
                                                )
                                                va_m = arith.select(unclamped, va_t, c0_f32)
                                                gop_p = arith.mulf(vis, va_m)
                                                v_d2 = arith.mulf(cm05_f32, arith.mulf(raw_a, va_m))
                                                vc_mul = arith.mulf(c2_f32, v_d2)
                                                vcx = arith.mulf(vc_mul, cx)
                                                vcy = arith.mulf(vc_mul, cy)
                                                vcz = arith.mulf(vc_mul, cz)

                                                # In pinhole_inline, reload gro from SMEM so gro dies before color loop
                                                if pinhole_inline:
                                                    gro0, gro1, gro2 = (
                                                        _ld_f(9),
                                                        _ld_f(10),
                                                        _ld_f(11),
                                                    )
                                                else:
                                                    gro0, gro1, gro2 = gro0_e, gro1_e, gro2_e
                                                v_grd0 = math_d.fma(
                                                    gro1, vcz, arith.negf(arith.mulf(gro2, vcy))
                                                )
                                                v_grd1 = math_d.fma(
                                                    gro2, vcx, arith.negf(arith.mulf(gro0, vcz))
                                                )
                                                v_grd2 = math_d.fma(
                                                    gro0, vcy, arith.negf(arith.mulf(gro1, vcx))
                                                )
                                                v_gro0 = math_d.fma(
                                                    vcy, grd2, arith.negf(arith.mulf(vcz, grd1))
                                                )
                                                v_gro1 = math_d.fma(
                                                    vcz, grd0, arith.negf(arith.mulf(vcx, grd2))
                                                )
                                                v_gro2 = math_d.fma(
                                                    vcx, grd1, arith.negf(arith.mulf(vcy, grd0))
                                                )

                                                gs_hd_p: list[ir.Value] = []
                                                if use_hit_distance:
                                                    v_hd = arith.mulf(fac, pix_vrs[p][cdim - 1])
                                                    inv_hd = arith.select(
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.OGT, hd, c_hd_eps
                                                        ),
                                                        arith.mulf(v_hd, _ptx_rcp_approx(hd)),
                                                        c0_f32,
                                                    )
                                                    vhv0 = arith.mulf(hv0, inv_hd)
                                                    vhv1 = arith.mulf(hv1, inv_hd)
                                                    vhv2 = arith.mulf(hv2, inv_hd)
                                                    gs_hd_p = [
                                                        arith.mulf(arith.mulf(vhv0, grd0), t_hit),
                                                        arith.mulf(arith.mulf(vhv1, grd1), t_hit),
                                                        arith.mulf(arith.mulf(vhv2, grd2), t_hit),
                                                    ]
                                                    v_grd0 = math_d.fma(
                                                        arith.mulf(vhv0, s0_h), t_hit, v_grd0
                                                    )
                                                    v_grd1 = math_d.fma(
                                                        arith.mulf(vhv1, s1_h), t_hit, v_grd1
                                                    )
                                                    v_grd2 = math_d.fma(
                                                        arith.mulf(vhv2, s2_h), t_hit, v_grd2
                                                    )
                                                    v_thit = math_d.fma(
                                                        arith.mulf(vhv0, s0_h),
                                                        grd0,
                                                        math_d.fma(
                                                            arith.mulf(vhv1, s1_h),
                                                            grd1,
                                                            arith.mulf(
                                                                arith.mulf(vhv2, s2_h), grd2
                                                            ),
                                                        ),
                                                    )
                                                    neg_vth = arith.negf(v_thit)
                                                    v_grd0 = math_d.fma(neg_vth, gro0, v_grd0)
                                                    v_grd1 = math_d.fma(neg_vth, gro1, v_grd1)
                                                    v_grd2 = math_d.fma(neg_vth, gro2, v_grd2)
                                                    v_gro0 = math_d.fma(neg_vth, grd0, v_gro0)
                                                    v_gro1 = math_d.fma(neg_vth, grd1, v_gro1)
                                                    v_gro2 = math_d.fma(neg_vth, grd2, v_gro2)

                                                dot_vg = math_d.fma(
                                                    v_grd0,
                                                    grd0,
                                                    math_d.fma(
                                                        v_grd1, grd1, arith.mulf(v_grd2, grd2)
                                                    ),
                                                )
                                                neg_dvg = arith.negf(dot_vg)
                                                tmp_g0 = math_d.fma(neg_dvg, grd0, v_grd0)
                                                tmp_g1 = math_d.fma(neg_dvg, grd1, v_grd1)
                                                tmp_g2 = math_d.fma(neg_dvg, grd2, v_grd2)
                                                v_grdr0 = arith.mulf(tmp_g0, grd_inv)
                                                v_grdr1 = arith.mulf(tmp_g1, grd_inv)
                                                v_grdr2 = arith.mulf(tmp_g2, grd_inv)

                                                rg_new: list[ir.Value] = []
                                                if compute_ray_grad:
                                                    rs00, rs01, rs02 = (
                                                        _ld_f(0),
                                                        _ld_f(1),
                                                        _ld_f(2),
                                                    )
                                                    rs10, rs11, rs12 = (
                                                        _ld_f(3),
                                                        _ld_f(4),
                                                        _ld_f(5),
                                                    )
                                                    rs20, rs21, rs22 = (
                                                        _ld_f(6),
                                                        _ld_f(7),
                                                        _ld_f(8),
                                                    )
                                                    rg_new = [
                                                        math_d.fma(
                                                            rs00,
                                                            v_gro0,
                                                            math_d.fma(
                                                                rs10,
                                                                v_gro1,
                                                                math_d.fma(rs20, v_gro2, cur_rg[0]),
                                                            ),
                                                        ),
                                                        math_d.fma(
                                                            rs01,
                                                            v_gro0,
                                                            math_d.fma(
                                                                rs11,
                                                                v_gro1,
                                                                math_d.fma(rs21, v_gro2, cur_rg[1]),
                                                            ),
                                                        ),
                                                        math_d.fma(
                                                            rs02,
                                                            v_gro0,
                                                            math_d.fma(
                                                                rs12,
                                                                v_gro1,
                                                                math_d.fma(rs22, v_gro2, cur_rg[2]),
                                                            ),
                                                        ),
                                                        math_d.fma(
                                                            rs00,
                                                            v_grdr0,
                                                            math_d.fma(
                                                                rs10,
                                                                v_grdr1,
                                                                math_d.fma(
                                                                    rs20, v_grdr2, cur_rg[3]
                                                                ),
                                                            ),
                                                        ),
                                                        math_d.fma(
                                                            rs01,
                                                            v_grdr0,
                                                            math_d.fma(
                                                                rs11,
                                                                v_grdr1,
                                                                math_d.fma(
                                                                    rs21, v_grdr2, cur_rg[4]
                                                                ),
                                                            ),
                                                        ),
                                                        math_d.fma(
                                                            rs02,
                                                            v_grdr0,
                                                            math_d.fma(
                                                                rs12,
                                                                v_grdr1,
                                                                math_d.fma(
                                                                    rs22, v_grdr2, cur_rg[5]
                                                                ),
                                                            ),
                                                        ),
                                                    ]

                                                if pinhole_inline:
                                                    # v_grdr*grd_r == tmp_g*grd; v_gro*gro deferred!
                                                    gs_raw_p = [
                                                        arith.mulf(tmp_g0, grd0),
                                                        arith.mulf(tmp_g1, grd1),
                                                        arith.mulf(tmp_g2, grd2),
                                                    ]
                                                    avr_p: list[ir.Value] = []
                                                    pfac_p = [fac, v_grdr0, v_grdr1, v_grdr2]
                                                else:
                                                    gs_raw_p = [
                                                        math_d.fma(
                                                            v_gro0, gro0, arith.mulf(tmp_g0, grd0)
                                                        ),
                                                        math_d.fma(
                                                            v_gro1, gro1, arith.mulf(tmp_g1, grd1)
                                                        ),
                                                        math_d.fma(
                                                            v_gro2, gro2, arith.mulf(tmp_g2, grd2)
                                                        ),
                                                    ]
                                                    avr_p = [
                                                        math_d.fma(
                                                            d0_p, v_gro0, arith.mulf(rd0, v_grdr0)
                                                        ),
                                                        math_d.fma(
                                                            d0_p, v_gro1, arith.mulf(rd0, v_grdr1)
                                                        ),
                                                        math_d.fma(
                                                            d0_p, v_gro2, arith.mulf(rd0, v_grdr2)
                                                        ),
                                                        math_d.fma(
                                                            d1_p, v_gro0, arith.mulf(rd1, v_grdr0)
                                                        ),
                                                        math_d.fma(
                                                            d1_p, v_gro1, arith.mulf(rd1, v_grdr1)
                                                        ),
                                                        math_d.fma(
                                                            d1_p, v_gro2, arith.mulf(rd1, v_grdr2)
                                                        ),
                                                        math_d.fma(
                                                            d2_p, v_gro0, arith.mulf(rd2, v_grdr0)
                                                        ),
                                                        math_d.fma(
                                                            d2_p, v_gro1, arith.mulf(rd2, v_grdr1)
                                                        ),
                                                        math_d.fma(
                                                            d2_p, v_gro2, arith.mulf(rd2, v_grdr2)
                                                        ),
                                                    ]
                                                    pfac_p = [fac]
                                                sum_delta = [
                                                    v_gro0,
                                                    v_gro1,
                                                    v_gro2,
                                                    *gs_raw_p,
                                                    *avr_p,
                                                    gop_p,
                                                    *gs_hd_p,
                                                    *avn_p,
                                                ]
                                                new_sum = (
                                                    sum_delta
                                                    if p == 0
                                                    else [
                                                        arith.addf(sum_acc[i], sum_delta[i])
                                                        for i in range(n_sum_f)
                                                    ]
                                                )
                                                scf.yield_(
                                                    [
                                                        c1_i1,
                                                        t_b,
                                                        *buf_new,
                                                        *bn_new,
                                                        *rg_new,
                                                        *new_sum,
                                                        *pfac_p,
                                                    ]
                                                )
                                            with ir.InsertionPoint(if_hit.else_block):
                                                bn_v = cur_bn if eff_normal_grad else []
                                                rg_v = cur_rg if compute_ray_grad else []
                                                scf.yield_(
                                                    [
                                                        c0_i1 if p == 0 else any_p,
                                                        cur_t,
                                                        *cur_b,
                                                        *bn_v,
                                                        *rg_v,
                                                        *(
                                                            [c0_f32] * n_sum_f
                                                            if p == 0
                                                            else sum_acc
                                                        ),
                                                        *([c0_f32] * n_pfac),
                                                    ]
                                                )
                                            pr = list(if_hit.results)
                                            ri_p = 0
                                            any_p = pr[ri_p]
                                            ri_p += 1
                                            t_pair[p] = pr[ri_p]
                                            ri_p += 1
                                            b_pair[p] = pr[ri_p : ri_p + cdim]
                                            ri_p += cdim
                                            if eff_normal_grad:
                                                bn_pair[p] = pr[ri_p : ri_p + 3]
                                                ri_p += 3
                                            if compute_ray_grad:
                                                rg_pair[p] = pr[ri_p : ri_p + 6]
                                                ri_p += 6
                                            sum_acc = pr[ri_p : ri_p + n_sum_f]
                                            pfac_pair[p] = pr[ri_p + n_sum_f :]

                                        bn_out = (
                                            [*bn_pair[0], *bn_pair[1]] if eff_normal_grad else []
                                        )
                                        rg_out = (
                                            [*rg_pair[0], *rg_pair[1]] if compute_ray_grad else []
                                        )
                                        scf.yield_(
                                            [
                                                any_p,
                                                t_pair[0],
                                                t_pair[1],
                                                *b_pair[0],
                                                *b_pair[1],
                                                *bn_out,
                                                *rg_out,
                                                *sum_acc,
                                                *pfac_pair[0],
                                                *pfac_pair[1],
                                            ]
                                        )
                                    with ir.InsertionPoint(if_pair.else_block):
                                        scf.yield_([c0_i1, *k_st, *([c0_f32] * n_pair_def)])

                                    ar = list(if_pair.results)
                                    any_w_p = ar[0]
                                    st_next = ar[1 : 1 + st_f_cnt]
                                    d_raw = ar[1 + st_f_cnt :]
                                    s_out = d_raw[:n_sum_f]
                                    pf0 = d_raw[n_sum_f : n_sum_f + n_pfac]
                                    pf1 = d_raw[n_sum_f + n_pfac :]
                                    vgro_o = s_out[0:3]
                                    gsd_o = s_out[3:6]
                                    cur_si = 6
                                    if pinhole_inline:
                                        gs_red: list[Any] = [
                                            (
                                                lambda j=j: math_d.fma(
                                                    _ld_f(9 + j), vgro_o[j], gsd_o[j]
                                                )
                                            )
                                            for j in range(3)
                                        ]
                                        avr_red: list[Any] = [
                                            (
                                                lambda i=i, j=j: math_d.fma(
                                                    pix_rd[0][i],
                                                    pf0[1 + j],
                                                    arith.mulf(pix_rd[1][i], pf1[1 + j]),
                                                )
                                            )
                                            for i in range(3)
                                            for j in range(3)
                                        ]
                                    else:
                                        gs_red = list(gsd_o)
                                        avr_red = list(s_out[cur_si : cur_si + 9])
                                        cur_si += 9
                                    gop_o = s_out[cur_si]
                                    cur_si += 1
                                    gshd_o = s_out[cur_si : cur_si + 3] if use_hit_distance else []
                                    if use_hit_distance:
                                        cur_si += 3
                                    avn_o = s_out[cur_si : cur_si + 3] if eff_normal_grad else []
                                    gcol_red: list[Any] = [
                                        (
                                            lambda c=c: math_d.fma(
                                                pf0[0],
                                                pix_vrs[0][c],
                                                arith.mulf(pf1[0], pix_vrs[1][c]),
                                            )
                                        )
                                        for c in range(n_col_stored)
                                    ]
                                    red_fields: list[Any] = [
                                        *vgro_o,
                                        *gs_red,
                                        *avr_red,
                                        gop_o,
                                        *gcol_red,
                                        *gshd_o,
                                        *avn_o,
                                    ]
                                    _mlir_warp_reduce_store_packed(
                                        any_w_p,
                                        red_fields,
                                        s_grad_ir,
                                        s_whit_ir,
                                        warp,
                                        lane,
                                        k_i32,
                                        is_l0,
                                        chunk_sz,
                                        c1_i32,
                                        grad_stride,
                                        whit_base=cur_whit_base_i32,
                                        s_grad_u32=b_grad,
                                        s_whit_u32=b_whit,
                                        group_sz=8,
                                    )
                                    scf.yield_(st_next)
                                with ir.InsertionPoint(if_gk.else_block):
                                    scf.yield_(k_st)
                                scf.yield_(list(if_gk.results))
                            scf.yield_(list(k_loop.results))
                        with ir.InsertionPoint(if_active_w.else_block):
                            scf.yield_(w_floats)

                        if is_t8:
                            _flush_eval3d_t8(cur_off_i32)
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                _ptx_bar_warp_sync()
                                scf.yield_([])
                        else:
                            assert cur_whit_base_i32 is not None
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                scf.yield_([])
                            gpu_d.barrier()
                            _flush_eval3d_t16(cur_off_i32, cur_whit_base_i32)
                            if_b2 = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_b2.then_block):
                                gpu_d.barrier()
                                scf.yield_([])
                        scf.yield_([next_step, nxt_buf, *list(if_active_w.results)])

                    if compute_ray_grad:
                        w_end = list(w_loop.results[2:])
                        scf.yield_(w_end[st_f_cnt - 12 :])
                    else:
                        scf.yield_([])
                if compute_ray_grad:
                    with ir.InsertionPoint(if_has_work.else_block):
                        scf.yield_([c0_f32] * 12)
                    rg_final = list(if_has_work.results)

            # Epilogue: fused ray / pinhole camera gradients (ZERO 2nd pass!)
            if compute_ray_grad:
                assert g_ro_ir is not None
                if pinhole_inline:
                    gp = [c0_f32] * 16
                    dy_p = arith.subf(py_f, cy_c)
                    u1 = arith.mulf(dy_p, inv_fy)
                    u1_sq_p1 = math_d.fma(u1, u1, c1_f32)
                    for p in range(2):
                        if_ok = scf.IfOp(pix_rok[p], [f32] * 16, has_else=True)
                        with ir.InsertionPoint(if_ok.then_block):
                            gro_a0, gro_a1, gro_a2 = rg_final[p * 6 : p * 6 + 3]
                            grd_a0, grd_a1, grd_a2 = rg_final[p * 6 + 3 : p * 6 + 6]
                            dx_p = arith.subf(px_fs[p], cx_c)
                            u0 = arith.mulf(dx_p, inv_fx)
                            inv_d = _ptx_rsqrt_approx(math_d.fma(u0, u0, u1_sq_p1))
                            dc0 = arith.mulf(u0, inv_d)
                            dc1 = arith.mulf(u1, inv_d)
                            dc2 = inv_d
                            g_dc0 = math_d.fma(
                                cr[0], grd_a0, math_d.fma(cr[3], grd_a1, arith.mulf(cr[6], grd_a2))
                            )
                            g_dc1 = math_d.fma(
                                cr[1], grd_a0, math_d.fma(cr[4], grd_a1, arith.mulf(cr[7], grd_a2))
                            )
                            g_dc2 = math_d.fma(
                                cr[2], grd_a0, math_d.fma(cr[5], grd_a1, arith.mulf(cr[8], grd_a2))
                            )
                            dot_gdc = math_d.fma(
                                g_dc0, dc0, math_d.fma(g_dc1, dc1, arith.mulf(g_dc2, dc2))
                            )
                            neg_dgdc = arith.negf(dot_gdc)
                            g_u0 = arith.mulf(math_d.fma(neg_dgdc, dc0, g_dc0), inv_d)
                            g_u1 = arith.mulf(math_d.fma(neg_dgdc, dc1, g_dc1), inv_d)
                            d_gp = [
                                gro_a0,
                                gro_a1,
                                gro_a2,
                                arith.mulf(grd_a0, dc0),
                                arith.mulf(grd_a0, dc1),
                                arith.mulf(grd_a0, dc2),
                                arith.mulf(grd_a1, dc0),
                                arith.mulf(grd_a1, dc1),
                                arith.mulf(grd_a1, dc2),
                                arith.mulf(grd_a2, dc0),
                                arith.mulf(grd_a2, dc1),
                                arith.mulf(grd_a2, dc2),
                                arith.mulf(g_u0, dx_p),
                                arith.mulf(g_u1, dy_p),
                                arith.mulf(arith.negf(g_u0), inv_fx),
                                arith.mulf(arith.negf(g_u1), inv_fy),
                            ]
                            scf.yield_([arith.addf(gp[j], d_gp[j]) for j in range(16)])
                        with ir.InsertionPoint(if_ok.else_block):
                            scf.yield_(gp)
                        gp = list(if_ok.results)

                    # 16-shuffle butterfly-packed warp reduction
                    level: list[ir.Value] = list(gp)
                    for step in range(5):
                        bit = 4 - step
                        delta = 1 << bit
                        if step < 4:
                            half = len(level) // 2
                            shifted = (
                                lane if bit == 0 else arith.shrui(lane, arith.constant(i32, bit))
                            )
                            upper = arith.cmpi(
                                arith.CmpIPredicate.ne, arith.andi(shifted, c1_i32), c0_i32
                            )
                            merged: list[ir.Value] = []
                            for j in range(half):
                                a_v, b_v = level[j], level[j + half]
                                keep = arith.select(upper, b_v, a_v)
                                send = arith.select(upper, a_v, b_v)
                                merged.append(arith.addf(keep, mgpu.utils.shfl_bfly(send, delta)))
                            level = merged
                        else:
                            level = [arith.addf(level[0], mgpu.utils.shfl_bfly(level[0], delta))]
                    if is_t8:
                        if_cam_em = scf.IfOp(
                            arith.andi(
                                arith.cmpi(
                                    arith.CmpIPredicate.eq, arith.andi(lane, c1_i32), c0_i32
                                ),
                                arith.cmpf(arith.CmpFPredicate.ONE, level[0], c0_f32),
                            )
                        )
                        with ir.InsertionPoint(if_cam_em.then_block):
                            k_c_i32 = arith.shrui(lane, c1_i32)
                            cam_base_i32 = arith.muli(img_id, arith.constant(i32, 16))
                            _emit_atomic_add_elem(
                                g_ro_ir, arith.addi(cam_base_i32, k_c_i32), level[0], True
                            )
                            scf.yield_([])
                    else:
                        assert b_cam is not None
                        if_cam_st = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane, c1_i32), c0_i32)
                        )
                        with ir.InsertionPoint(if_cam_st.then_block):
                            k_c_i32 = arith.shrui(lane, c1_i32)
                            s_off_i32 = arith.addi(
                                arith.shli(warp, arith.constant(i32, 4)), k_c_i32
                            )
                            _ptx_st_shared_f32(level[0], _smem_addr_u32(b_cam, s_off_i32))
                            scf.yield_([])
                        gpu_d.barrier()
                        if_cam_fl = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, 16))
                        )
                        with ir.InsertionPoint(if_cam_fl.then_block):
                            c_u32 = _smem_addr_u32(b_cam, tid_i32)
                            acc_c = _ptx_ld_shared_f32(c_u32, 0)
                            for w in range(1, 4):
                                acc_c = arith.addf(acc_c, _ptx_ld_shared_f32(c_u32, w * 16 * 4))
                            if_nz_c = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, acc_c, c0_f32))
                            with ir.InsertionPoint(if_nz_c.then_block):
                                cam_base_i32 = arith.muli(img_id, arith.constant(i32, 16))
                                _emit_atomic_add_elem(
                                    g_ro_ir, arith.addi(cam_base_i32, tid_i32), acc_c, True
                                )
                                scf.yield_([])
                            scf.yield_([])
                else:
                    assert g_rd_ir is not None
                    for p, (in_p, pix_p) in enumerate(((in0, pix0_idx), (in1, pix1_idx))):
                        if_st_rg = scf.IfOp(in_p)
                        with ir.InsertionPoint(if_st_rg.then_block):
                            p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                            for j in range(3):
                                v_ro = arith.select(pix_rok[p], rg_final[p * 6 + j], c0_f32)
                                v_rd = arith.select(pix_rok[p], rg_final[p * 6 + 3 + j], c0_f32)
                                off_j = p3 if j == 0 else arith.addi(p3, arith.constant(idx_ty, j))
                                memref_d.store(v_ro, g_ro_ir, [off_j])
                                memref_d.store(v_rd, g_rd_ir, [off_j])
                            scf.yield_([])
            if use_split:
                _cta_ir_stack.close()

        _run_bwd_eval3d(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    if is_t8:
        scratch_list = [
            plgpu.SMEM((4 * 2 * chunk_sz * fwd_stride,), jnp.float32),
            plgpu.SMEM((4 * 4 * chunk_sz,), jnp.int32),
            plgpu.SMEM((4 * chunk_sz * grad_stride,), jnp.float32),
            plgpu.SMEM((4 * chunk_sz,), jnp.int32),
        ]
    else:
        scratch_list = [
            plgpu.SMEM((2 * chunk_sz * fwd_stride,), jnp.float32),
            plgpu.SMEM((4 * chunk_sz,), jnp.int32),
            plgpu.SMEM((4 * chunk_sz * grad_stride,), jnp.float32),
            plgpu.SMEM((2 * 4 * chunk_sz,), jnp.int32),
            plgpu.SMEM((4,), jnp.int32),
        ]
        if has_bg:
            scratch_list.append(plgpu.SMEM((4 * cdim,), jnp.float32))
        if compute_ray_grad and pinhole_inline:
            scratch_list.append(plgpu.SMEM((4 * 16,), jnp.float32))

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in out_sizes),
        grid=(grid_tiles,),
        input_output_aliases={n_ro + i: i for i in range(n_alias)},
        scratch_types=tuple(scratch_list),
        uninit_outputs=True,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(*ro_arrays, *zero_bufs)
    gm, gq, gs, gcol, gop = res[:5]
    cur_r = 5
    gbg = res[cur_r] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    if has_bg:
        cur_r += 1
    if compute_ray_grad:
        g_ro = res[cur_r]
        cur_r += 1
        g_rd = res[cur_r] if direct_ray_out else jnp.zeros_like(rd_1d)
    else:
        g_ro = jnp.zeros_like(ro_1d)
        g_rd = jnp.zeros_like(rd_1d)
    return gm, gq, gs, gcol, gop, gbg, g_ro, g_rd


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


def _forward_eval3d_pallas_fused(
    packed_fwd_1d: Array,
    m_1d: Array,
    q_1d: Array,
    s_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    *,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    use_aos: bool,
    fwd_stride: int,
    tile_size: int = 16,
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
) -> tuple[Array, ...]:
    """Fused Eval3D forward: 4x8x8/CTA (0 CTA barriers) or 256-thread 16x16 (cdim <= 4)."""
    is_t8 = tile_size == 8
    n_pix = 2 if is_t8 else 1
    pixels = n_imgs * height * width
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = (
        (16 if use_aos else 32)
        if is_t8
        else (_FWD_CHUNK_EVAL3D if use_aos else _FWD_FUSED_SOA_CHUNK_EVAL3D)
    )
    use_split = (not is_t8) and split_max_ckpts > 0 and use_aos and save_bwd_state and n_isects > 0
    if use_split and (split_stride < chunk_sz or (split_stride & (split_stride - 1)) != 0):
        raise ValueError(f"split_stride must be a power of two >= {chunk_sz}, got {split_stride}")
    n_ck_ch = 1 + cdim + (3 if return_normals else 0)

    n_col_stored = cdim - 1 if use_hit_distance else cdim
    nor_off = 13 + n_col_stored
    sc_off = nor_off + (3 if return_normals else 0)
    n_attr = sc_off + (3 if use_hit_distance else 0)
    n_vecs = fwd_stride // 4
    base_ro = 9 if use_aos else 13
    has_to = (not is_t8) and (tile_order_1d is not None)
    n_ro = base_ro + int(has_to)
    n_alias = 1 if use_split else 0
    n_out = 10 if use_split else 6

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_alias : n_ro + n_alias + n_out]
        scratch_refs = k_args[n_ro + n_alias + n_out :]
        raw_tg = mgpu_program_id(0)
        if has_to:
            tile_global_arg = jnp.int32(0)
        elif is_t8:
            if tw % 4 == 0:
                gx = tw // 4
                if n_imgs == 1:
                    gy_s, gx_s = mgpu_planar_snake_2d(raw_tg, th, gx, tile_width=4)
                    tile_global_arg = gy_s * jnp.int32(gx) + gx_s
                else:
                    gpi_c = jnp.int32(th * gx)
                    img_s = raw_tg // gpi_c
                    gy_s, gx_s = mgpu_planar_snake_2d(raw_tg % gpi_c, th, gx, tile_width=4)
                    tile_global_arg = img_s * gpi_c + gy_s * jnp.int32(gx) + gx_s
            else:
                tile_global_arg = raw_tg
        elif n_imgs == 1:
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg, th, tw, tile_width=8)
            tile_global_arg = ty_s * jnp.int32(tw) + tx_s
        else:
            ntpi_c = jnp.int32(num_tiles_per_img)
            img_s = raw_tg // ntpi_c
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg % ntpi_c, th, tw, tile_width=8)
            tile_global_arg = img_s * ntpi_c + ty_s * jnp.int32(tw) + tx_s

        out_arg_types: tuple[object, ...] = (
            (*((_REF_WO,) * 6), _REF_RW, _REF_WO, _REF_WO, _REF_WO) if use_split else (_REF_WO,) * 6
        )
        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *out_arg_types,
            *((plgpu.RefType(),) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_fwd_eval3d(ctx, *ir_args):
            del ctx
            if use_aos:
                pf_ir, ro_ir, rd_ir, rv_ir, off_ir, fid_ir, bg_ir, msk_ir, pc_ir = ir_args[:base_ro]
                m_ir = q_ir = s_ir = col_ir = opa_ir = None
            else:
                (
                    m_ir,
                    q_ir,
                    s_ir,
                    col_ir,
                    opa_ir,
                    ro_ir,
                    rd_ir,
                    rv_ir,
                    off_ir,
                    fid_ir,
                    bg_ir,
                    msk_ir,
                    pc_ir,
                ) = ir_args[:base_ro]
                pf_ir = None
            to_ir = ir_args[base_ro] if has_to else None
            out_ir = ir_args[n_ro : n_ro + n_out]
            out_rgb_ir, out_alpha_ir, out_nor_ir, out_ft_ir, out_ll_ir, out_cnt_ir = out_ir[:6]
            if use_split:
                ckpt_cnt_ir, ckpt_meta_ir, ckpt_buf_ir, tile_lseg_ir = out_ir[6:10]
            else:
                ckpt_cnt_ir = ckpt_meta_ir = ckpt_buf_ir = tile_lseg_ir = None
            s_idx_ir, s_attr_ir = ir_args[n_ro + n_out : n_ro + n_out + 2]
            s_ckpt_ir = ir_args[n_ro + n_out + 2] if use_split else None
            bid_val = (
                memref_d.load(to_ir, [gpu_d.block_id(gpu_d.Dimension.x)])
                if to_ir is not None
                else _extract_splat(ir_args[-1])
            )

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            lane_idx = arith.index_cast(idx_ty, lane)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c_chunk_i32 = arith.constant(i32, chunk_sz)
            c_nisects_i32 = arith.constant(i32, n_isects)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            cm1_f32 = arith.constant(f32, -1.0)
            c_neg_half_log2e = arith.constant(f32, float(_NEG_HALF_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_trans_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))
            c_s_eps = arith.constant(f32, 1e-8)
            c_grd_eps = arith.constant(f32, 1e-16)

            if is_t8:
                raw_tile = arith.addi(arith.muli(bid_val, arith.constant(i32, 4)), warp)
                is_valid_tile = arith.cmpi(
                    arith.CmpIPredicate.slt, raw_tile, arith.constant(i32, total_tiles)
                )
                tile_global = arith.select(is_valid_tile, raw_tile, c0_i32)
            else:
                is_valid_tile = c1_i1
                tile_global = bid_val

            img_id = arith.divui(tile_global, arith.constant(i32, num_tiles_per_img))
            b_idx = arith.divui(img_id, arith.constant(i32, C))
            b_off_i32 = arith.muli(b_idx, arith.constant(i32, N))
            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            if is_t8:
                lx0 = arith.muli(arith.andi(lane, arith.constant(i32, 3)), arith.constant(i32, 2))
                ly = arith.shrui(lane, arith.constant(i32, 2))
                px0_i = arith.addi(arith.muli(tx, arith.constant(i32, 8)), lx0)
                px1_i = arith.addi(px0_i, c1_i32)
                py_i = arith.addi(arith.muli(ty, arith.constant(i32, 8)), ly)
                in_y = arith.andi(
                    is_valid_tile,
                    arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
                )
                pix_ins = [
                    arith.andi(
                        in_y, arith.cmpi(arith.CmpIPredicate.slt, px0_i, arith.constant(i32, width))
                    ),
                    arith.andi(
                        in_y, arith.cmpi(arith.CmpIPredicate.slt, px1_i, arith.constant(i32, width))
                    ),
                ]
                pix0_idx = arith.addi(
                    arith.muli(
                        arith.addi(
                            arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                            arith.index_cast(idx_ty, py_i),
                        ),
                        c_w_idx,
                    ),
                    arith.index_cast(idx_ty, px0_i),
                )
                pix_idxs = [pix0_idx, arith.addi(pix0_idx, arith.constant(idx_ty, 1))]
                px0_f = arith.addf(arith.sitofp(f32, px0_i), c05_f32)
                px_fs = [px0_f, arith.addf(px0_f, c1_f32)]
                py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)
            else:
                # 8 warps x 32 lanes -> 1 pixel/thread in 8x4 warp tiles covering 16x16
                wx = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
                wy = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 4))
                lx = arith.andi(lane, arith.constant(i32, 7))
                ly = arith.shrui(lane, arith.constant(i32, 3))
                px_i = arith.addi(arith.addi(arith.muli(tx, arith.constant(i32, 16)), wx), lx)
                py_i = arith.addi(arith.addi(arith.muli(ty, arith.constant(i32, 16)), wy), ly)
                pix_ins = [
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
                        arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width)),
                    )
                ]
                pix_idxs = [
                    arith.addi(
                        arith.muli(
                            arith.addi(
                                arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                                arith.index_cast(idx_ty, py_i),
                            ),
                            c_w_idx,
                        ),
                        arith.index_cast(idx_ty, px_i),
                    )
                ]
                px_fs = [arith.addf(arith.sitofp(f32, px_i), c05_f32)]
                py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)

            if use_split:
                assert s_ckpt_ir is not None
                if_init_ls = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_init_ls.then_block):
                    memref_d.store(c0_i32, s_ckpt_ir, [arith.constant(idx_ty, 1)])
                    scf.yield_([])

            # Ray setup (shared pinhole cam or per-pixel dense rays)
            pin_ro: tuple[ir.Value, ir.Value, ir.Value] | None = None
            pix_ro: list[tuple[ir.Value, ir.Value, ir.Value]] = []
            pix_rd: list[tuple[ir.Value, ir.Value, ir.Value]] = []
            pix_rok: list[ir.Value] = []
            if pinhole_inline:
                cb_idx = arith.muli(arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, 16))

                def _ld_cam(off_c: int) -> ir.Value:
                    return memref_d.load(
                        ro_ir,
                        [
                            cb_idx
                            if off_c == 0
                            else arith.addi(cb_idx, arith.constant(idx_ty, off_c))
                        ],
                    )

                if not use_aos:
                    pin_ro = (_ld_cam(0), _ld_cam(1), _ld_cam(2))
                cr = [_ld_cam(3 + i) for i in range(9)]
                inv_fx, inv_fy = _ld_cam(12), _ld_cam(13)
                cx_c, cy_c = _ld_cam(14), _ld_cam(15)
                dc1_raw = arith.mulf(arith.subf(py_f, cy_c), inv_fy)
                dc1_sq_p1 = math_d.fma(dc1_raw, dc1_raw, c1_f32)
                for p in range(n_pix):
                    dc0_raw = arith.mulf(arith.subf(px_fs[p], cx_c), inv_fx)
                    inv_d = _ptx_rsqrt_approx(math_d.fma(dc0_raw, dc0_raw, dc1_sq_p1))
                    dc0 = arith.mulf(dc0_raw, inv_d)
                    dc1 = arith.mulf(dc1_raw, inv_d)
                    dc2 = inv_d
                    rd0_p = math_d.fma(cr[0], dc0, math_d.fma(cr[1], dc1, arith.mulf(cr[2], dc2)))
                    rd1_p = math_d.fma(cr[3], dc0, math_d.fma(cr[4], dc1, arith.mulf(cr[5], dc2)))
                    rd2_p = math_d.fma(cr[6], dc0, math_d.fma(cr[7], dc1, arith.mulf(cr[8], dc2)))
                    pix_ro.append((c0_f32, c0_f32, c0_f32))
                    pix_rd.append((rd0_p, rd1_p, rd2_p))
                    pix_rok.append(pix_ins[p])
            else:
                for p in range(n_pix):
                    in_p = pix_ins[p]
                    pix_p = pix_idxs[p]
                    if_ray = scf.IfOp(in_p, [f32] * 6 + [i1], has_else=True)
                    with ir.InsertionPoint(if_ray.then_block):
                        p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                        rv_raw = memref_d.load(rv_ir, [pix_p])
                        if isinstance(rv_raw.type, ir.IntegerType) and rv_raw.type.width == 1:
                            rv_ok = rv_raw
                        else:
                            rv_ok = arith.cmpi(
                                arith.CmpIPredicate.ne, rv_raw, arith.constant(rv_raw.type, 0)
                            )
                        scf.yield_(
                            [
                                memref_d.load(ro_ir, [p3]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                memref_d.load(rd_ir, [p3]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                rv_ok,
                            ]
                        )
                    with ir.InsertionPoint(if_ray.else_block):
                        scf.yield_([c0_f32, c0_f32, c0_f32, c0_f32, c0_f32, c1_f32, c0_i1])
                    rr = list(if_ray.results)
                    pix_ro.append((rr[0], rr[1], rr[2]))
                    pix_rd.append((rr[3], rr[4], rr[5]))
                    pix_rok.append(arith.andi(in_p, rr[6]))

            # Ray boxes of this warp's pixels for the per-warp culling.
            cull_rd_box = _mlir_warp_box(pix_rd, pix_rok) if _CULL_EVAL3D else None
            cull_ro_box = (
                _mlir_warp_box(pix_ro, pix_rok) if _CULL_EVAL3D and not pinhole_inline else None
            )

            tile_idx = arith.index_cast(idx_ty, tile_global)
            start = memref_d.load(off_ir, [tile_idx])
            next_tg = arith.addi(tile_global, c1_i32)
            if_next_off = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, next_tg, arith.constant(i32, total_tiles)),
                [i32],
                has_else=True,
            )
            with ir.InsertionPoint(if_next_off.then_block):
                scf.yield_([memref_d.load(off_ir, [arith.index_cast(idx_ty, next_tg)])])
            with ir.InsertionPoint(if_next_off.else_block):
                if has_pair_count:
                    pc_raw = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                    pc_hi = arith.select(
                        arith.cmpi(arith.CmpIPredicate.slt, pc_raw, c_nisects_i32),
                        pc_raw,
                        c_nisects_i32,
                    )
                    pc_clip = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sgt, pc_hi, c0_i32), pc_hi, c0_i32
                    )
                    scf.yield_([pc_clip])
                else:
                    scf.yield_([c_nisects_i32])
            end_raw = if_next_off.results[0]
            end = arith.select(
                arith.cmpi(arith.CmpIPredicate.slt, end_raw, c_nisects_i32), end_raw, c_nisects_i32
            )
            if has_mask:
                msk_raw = memref_d.load(msk_ir, [tile_idx])
                if isinstance(msk_raw.type, ir.IntegerType) and msk_raw.type.width == 1:
                    msk_ok = msk_raw
                else:
                    msk_ok = arith.cmpi(
                        arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                    )
                end = arith.select(msk_ok, end, start)

            # Per-pixel state: [T, last, cnt, alive, *acc, *(nor0..2 if return_normals)]
            n_nor_st = 3 if return_normals else 0
            pix_state_tys = [f32, i32, i32, i1, *([f32] * (cdim + n_nor_st))]
            pix_st_len = len(pix_state_tys)
            all_state_tys = pix_state_tys * n_pix
            init_st: list[ir.Value] = []
            for p in range(n_pix):
                init_st.extend(
                    [c1_f32, cm1_i32, c0_i32, pix_rok[p], *([c0_f32] * (cdim + n_nor_st))]
                )

            def _thr_alive(st_vec: list[ir.Value]) -> ir.Value:
                return arith.ori(st_vec[3], st_vec[pix_st_len + 3]) if is_t8 else st_vec[3]

            warp_idx_base_t8 = arith.muli(warp, arith.constant(i32, chunk_sz))
            warp_attr_base_t8 = arith.index_cast(
                idx_ty, arith.muli(warp, arith.constant(i32, n_attr * chunk_sz))
            )

            def _cull_masks(batch_len: ir.Value, cur_buf_off: ir.Value | None) -> list[ir.Value]:
                """Ballots of the chunk entries 0-31 and 32-63 that may reach this warp's rays.

                Invalid ids stay in the masks so that they still end the pixels, as before culling.
                """
                masks: list[ir.Value] = []
                for half_i in range((chunk_sz + 31) // 32):
                    k_l = lane if half_i == 0 else arith.addi(lane, arith.constant(i32, 32))
                    # Lanes past a 16-entry chunk read a valid slot and are masked out below.
                    k_a = (
                        arith.andi(k_l, arith.constant(i32, chunk_sz - 1)) if chunk_sz < 32 else k_l
                    )
                    if use_aos:
                        assert cur_buf_off is not None
                        slot_l = arith.addi(cur_buf_off, k_a)
                        g_l = memref_d.load(s_idx_ir, [arith.index_cast(idx_ty, slot_l)])
                    elif is_t8:
                        g_l = memref_d.load(
                            s_idx_ir, [arith.index_cast(idx_ty, arith.addi(warp_idx_base_t8, k_a))]
                        )
                    else:
                        g_l = memref_d.load(s_idx_ir, [arith.index_cast(idx_ty, k_a)])
                    if _CULL_EVAL3D:
                        assert cull_rd_box is not None
                        if use_aos:
                            sb_l = _smem_addr_u32(
                                _smem_base_u32(s_attr_ir),
                                arith.muli(slot_l, arith.constant(i32, fwd_stride)),
                            )
                            cull_vals = [
                                x for off in (0, 16, 32) for x in _ptx_ld_shared_v4_f32(sb_l, off)
                            ]
                            cull_vals.append(_ptx_ld_shared_f32(sb_l, 48))
                        else:
                            a_base = arith.index_cast(idx_ty, k_a)
                            if is_t8:
                                a_base = arith.addi(warp_attr_base_t8, a_base)
                            cull_vals = [
                                memref_d.load(
                                    s_attr_ir,
                                    [
                                        a_base
                                        if f == 0
                                        else arith.addi(
                                            a_base, arith.constant(idx_ty, f * chunk_sz)
                                        )
                                    ],
                                )
                                for f in range(13)
                            ]
                        reach_l = _mlir_eval3d_reaches_box(
                            cull_vals[:9], cull_vals[9:12], cull_vals[12], cull_ro_box, cull_rd_box
                        )
                    else:
                        reach_l = c1_i1
                    masks.append(
                        _ptx_vote_ballot(
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.slt, k_l, batch_len),
                                arith.ori(
                                    arith.cmpi(arith.CmpIPredicate.slt, g_l, c0_i32), reach_l
                                ),
                            )
                        )
                    )
                if len(masks) == 1:
                    masks.append(c0_i32)
                return masks

            def _emit_k_loop(
                st_in: list[ir.Value],
                batch_len: ir.Value,
                batch_off: ir.Value,
                cur_buf_off: ir.Value | None,
            ) -> list[ir.Value]:
                k_types = [i32, i32, *all_state_tys]
                k_loop = scf.WhileOp(k_types, [*_cull_masks(batch_len, cur_buf_off), *st_in])
                k_before = k_loop.before.blocks.append(*k_types)
                with ir.InsertionPoint(k_before):
                    any_w = _ptx_vote_any(_thr_alive(list(k_before.arguments[2:])))
                    scf.condition(
                        arith.andi(
                            arith.cmpi(
                                arith.CmpIPredicate.ne,
                                arith.ori(k_before.arguments[0], k_before.arguments[1]),
                                c0_i32,
                            ),
                            any_w,
                        ),
                        list(k_before.arguments),
                    )
                k_after = k_loop.after.blocks.append(*k_types)
                with ir.InsertionPoint(k_after):
                    m_lo, m_hi = k_after.arguments[0], k_after.arguments[1]
                    lo_nz = arith.cmpi(arith.CmpIPredicate.ne, m_lo, c0_i32)
                    m_cur = arith.select(lo_nz, m_lo, m_hi)
                    k_bit = _ptx_clz(_ptx_brev(m_cur))
                    k_cur = arith.select(lo_nz, k_bit, arith.addi(k_bit, arith.constant(i32, 32)))
                    m_rest = arith.andi(m_cur, arith.subi(m_cur, c1_i32))
                    next_masks = [
                        arith.select(lo_nz, m_rest, m_lo),
                        arith.select(lo_nz, m_hi, m_rest),
                    ]
                    all_in = list(k_after.arguments[2:])
                    p_states_in = [
                        all_in[p * pix_st_len : (p + 1) * pix_st_len] for p in range(n_pix)
                    ]

                    if use_aos:
                        assert cur_buf_off is not None
                        slot_k = arith.index_cast(idx_ty, arith.addi(cur_buf_off, k_cur))
                        flat_gk = memref_d.load(s_idx_ir, [slot_k])
                        k_aos_base = arith.muli(slot_k, arith.constant(idx_ty, fwd_stride))

                        def _ld_attr(field: int) -> ir.Value:
                            return memref_d.load(
                                s_attr_ir,
                                [
                                    k_aos_base
                                    if field == 0
                                    else arith.addi(k_aos_base, arith.constant(idx_ty, field))
                                ],
                            )
                    else:
                        k_idx = arith.index_cast(idx_ty, k_cur)
                        if is_t8:
                            slot_k = arith.index_cast(idx_ty, arith.addi(warp_idx_base_t8, k_cur))
                            flat_gk = memref_d.load(s_idx_ir, [slot_k])
                            k_soa_base = arith.addi(warp_attr_base_t8, k_idx)

                            def _ld_attr(field: int) -> ir.Value:
                                return memref_d.load(
                                    s_attr_ir,
                                    [
                                        k_soa_base
                                        if field == 0
                                        else arith.addi(
                                            k_soa_base,
                                            arith.constant(idx_ty, field * chunk_sz),
                                        )
                                    ],
                                )
                        else:
                            flat_gk = memref_d.load(s_idx_ir, [k_idx])

                            def _ld_attr(field: int) -> ir.Value:
                                return memref_d.load(
                                    s_attr_ir,
                                    [
                                        k_idx
                                        if field == 0
                                        else arith.addi(
                                            arith.constant(idx_ty, field * chunk_sz), k_idx
                                        )
                                    ],
                                )

                    if_gk = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.sge, flat_gk, c0_i32),
                        all_state_tys,
                        has_else=True,
                    )
                    with ir.InsertionPoint(if_gk.then_block):
                        rs00, rs01, rs02 = _ld_attr(0), _ld_attr(1), _ld_attr(2)
                        rs10, rs11, rs12 = _ld_attr(3), _ld_attr(4), _ld_attr(5)
                        rs20, rs21, rs22 = _ld_attr(6), _ld_attr(7), _ld_attr(8)
                        v9, v10, v11 = _ld_attr(9), _ld_attr(10), _ld_attr(11)
                        op_attr = _ld_attr(12)

                        p_states_out: list[ir.Value] = []
                        for p in range(n_pix):
                            pst = p_states_in[p]
                            cur_T, cur_last, cur_cnt, cur_alive = pst[:4]
                            cur_acc = pst[4 : 4 + cdim]
                            cur_nor = pst[4 + cdim :]
                            ro0, ro1, ro2 = pix_ro[p]
                            rd0, rd1, rd2 = pix_rd[p]

                            if_al = scf.IfOp(cur_alive, pix_state_tys, has_else=True)
                            with ir.InsertionPoint(if_al.then_block):
                                if pinhole_inline:
                                    gro0, gro1, gro2 = v9, v10, v11
                                else:
                                    d0_p = arith.subf(ro0, v9)
                                    d1_p = arith.subf(ro1, v10)
                                    d2_p = arith.subf(ro2, v11)
                                    gro0 = math_d.fma(
                                        rs00,
                                        d0_p,
                                        math_d.fma(rs01, d1_p, arith.mulf(rs02, d2_p)),
                                    )
                                    gro1 = math_d.fma(
                                        rs10,
                                        d0_p,
                                        math_d.fma(rs11, d1_p, arith.mulf(rs12, d2_p)),
                                    )
                                    gro2 = math_d.fma(
                                        rs20,
                                        d0_p,
                                        math_d.fma(rs21, d1_p, arith.mulf(rs22, d2_p)),
                                    )

                                grd_r0 = math_d.fma(
                                    rs00, rd0, math_d.fma(rs01, rd1, arith.mulf(rs02, rd2))
                                )
                                grd_r1 = math_d.fma(
                                    rs10, rd0, math_d.fma(rs11, rd1, arith.mulf(rs12, rd2))
                                )
                                grd_r2 = math_d.fma(
                                    rs20, rd0, math_d.fma(rs21, rd1, arith.mulf(rs22, rd2))
                                )
                                gr_norm2 = math_d.fma(
                                    grd_r0,
                                    grd_r0,
                                    math_d.fma(grd_r1, grd_r1, arith.mulf(grd_r2, grd_r2)),
                                )
                                grd_inv = _ptx_rsqrt_approx(
                                    arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, gr_norm2, c_grd_eps),
                                        gr_norm2,
                                        c_grd_eps,
                                    )
                                )
                                grd0 = arith.mulf(grd_r0, grd_inv)
                                grd1 = arith.mulf(grd_r1, grd_inv)
                                grd2 = arith.mulf(grd_r2, grd_inv)
                                t_hit = arith.negf(
                                    math_d.fma(
                                        grd0,
                                        gro0,
                                        math_d.fma(grd1, gro1, arith.mulf(grd2, gro2)),
                                    )
                                )
                                if_thit = scf.IfOp(
                                    arith.cmpf(arith.CmpFPredicate.OGE, t_hit, c0_f32),
                                    pix_state_tys,
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_thit.then_block):
                                    cx = math_d.fma(grd1, gro2, arith.negf(arith.mulf(grd2, gro1)))
                                    cy = math_d.fma(grd2, gro0, arith.negf(arith.mulf(grd0, gro2)))
                                    cz = math_d.fma(grd0, gro1, arith.negf(arith.mulf(grd1, gro0)))
                                    dist2 = math_d.fma(
                                        cx, cx, math_d.fma(cy, cy, arith.mulf(cz, cz))
                                    )
                                    raw_a = arith.mulf(
                                        op_attr,
                                        _ptx_ex2_approx(arith.mulf(c_neg_half_log2e, dist2)),
                                    )
                                    alpha = arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_alpha),
                                        raw_a,
                                        c_max_alpha,
                                    )
                                    if_alpha = scf.IfOp(
                                        arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_alpha_thr),
                                        pix_state_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_alpha.then_block):
                                        next_T = arith.mulf(cur_T, arith.subf(c1_f32, alpha))
                                        if_keep = scf.IfOp(
                                            arith.cmpf(
                                                arith.CmpFPredicate.OGT, next_T, c_trans_thr
                                            ),
                                            pix_state_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_keep.then_block):
                                            fac = arith.mulf(alpha, cur_T)
                                            acc_new: list[ir.Value] = []
                                            for c in range(cdim):
                                                if use_hit_distance and c == cdim - 1:
                                                    hv0 = arith.mulf(
                                                        arith.mulf(_ld_attr(sc_off), grd0),
                                                        t_hit,
                                                    )
                                                    hv1 = arith.mulf(
                                                        arith.mulf(_ld_attr(sc_off + 1), grd1),
                                                        t_hit,
                                                    )
                                                    hv2 = arith.mulf(
                                                        arith.mulf(_ld_attr(sc_off + 2), grd2),
                                                        t_hit,
                                                    )
                                                    cv = math_d.sqrt(
                                                        math_d.fma(
                                                            hv0,
                                                            hv0,
                                                            math_d.fma(
                                                                hv1, hv1, arith.mulf(hv2, hv2)
                                                            ),
                                                        )
                                                    )
                                                else:
                                                    cv = _ld_attr(13 + c)
                                                acc_new.append(math_d.fma(fac, cv, cur_acc[c]))
                                            nor_new: list[ir.Value] = []
                                            if return_normals:
                                                nr02 = _ld_attr(nor_off)
                                                nr12 = _ld_attr(nor_off + 1)
                                                nr22 = _ld_attr(nor_off + 2)
                                                ndot = math_d.fma(
                                                    nr02,
                                                    rd0,
                                                    math_d.fma(nr12, rd1, arith.mulf(nr22, rd2)),
                                                )
                                                sign_n = arith.select(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGT, ndot, c0_f32
                                                    ),
                                                    cm1_f32,
                                                    c1_f32,
                                                )
                                                fs = arith.mulf(fac, sign_n)
                                                nor_new = [
                                                    math_d.fma(fs, nr02, cur_nor[0]),
                                                    math_d.fma(fs, nr12, cur_nor[1]),
                                                    math_d.fma(fs, nr22, cur_nor[2]),
                                                ]
                                            scf.yield_(
                                                [
                                                    next_T,
                                                    arith.addi(batch_off, k_cur),
                                                    arith.addi(cur_cnt, c1_i32),
                                                    c1_i1,
                                                    *acc_new,
                                                    *nor_new,
                                                ]
                                            )
                                        with ir.InsertionPoint(if_keep.else_block):
                                            scf.yield_(
                                                [
                                                    cur_T,
                                                    cur_last,
                                                    cur_cnt,
                                                    c0_i1,
                                                    *cur_acc,
                                                    *cur_nor,
                                                ]
                                            )
                                        scf.yield_(list(if_keep.results))
                                    with ir.InsertionPoint(if_alpha.else_block):
                                        scf.yield_(pst)
                                    scf.yield_(list(if_alpha.results))
                                with ir.InsertionPoint(if_thit.else_block):
                                    scf.yield_(pst)
                                scf.yield_(list(if_thit.results))
                            with ir.InsertionPoint(if_al.else_block):
                                scf.yield_(pst)
                            p_states_out.extend(if_al.results)
                        scf.yield_(p_states_out)
                    with ir.InsertionPoint(if_gk.else_block):
                        dead_out: list[ir.Value] = []
                        for p in range(n_pix):
                            ps = p_states_in[p]
                            dead_out.extend([ps[0], ps[1], ps[2], c0_i1, *ps[4:]])
                        scf.yield_(dead_out)
                    scf.yield_([*next_masks, *list(if_gk.results)])
                return list(k_loop.results[2:])

            if n_isects > 0:
                init_active = (
                    _ptx_vote_any(_thr_alive(init_st))
                    if is_t8
                    else _ptx_bar_red_or_cta(_thr_alive(init_st))
                )
                has_work = arith.andi(arith.cmpi(arith.CmpIPredicate.slt, start, end), init_active)
                if_work = scf.IfOp(has_work, all_state_tys, has_else=True)
                with ir.InsertionPoint(if_work.then_block):
                    if use_aos:
                        assert pf_ir is not None
                        warp_aos_base_t8 = (
                            arith.muli(warp, arith.constant(i32, 2 * chunk_sz)) if is_t8 else c0_i32
                        )

                        def _issue_fwd_aos_chunk(buf_slot: ir.Value, b_start_v: ir.Value) -> None:
                            if is_t8:
                                lane_g = arith.andi(lane, arith.constant(i32, 15))
                                half = arith.shrui(lane, arith.constant(i32, 4))
                                is_h0 = arith.cmpi(arith.CmpIPredicate.eq, half, c0_i32)
                                g_pos = arith.addi(b_start_v, lane_g)
                                in_rng = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                                if_fg = scf.IfOp(in_rng, [i32], has_else=True)
                                with ir.InsertionPoint(if_fg.then_block):
                                    scf.yield_(
                                        [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                    )
                                with ir.InsertionPoint(if_fg.else_block):
                                    scf.yield_([cm1_i32])
                                flat_g = if_fg.results[0]
                                buf_off = arith.addi(
                                    warp_aos_base_t8, arith.muli(buf_slot, c_chunk_i32)
                                )
                                s_slot = arith.index_cast(idx_ty, arith.addi(buf_off, lane_g))
                                if_h0 = scf.IfOp(is_h0)
                                with ir.InsertionPoint(if_h0.then_block):
                                    memref_d.store(flat_g, s_idx_ir, [s_slot])
                                    scf.yield_([])
                                if_pg = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32)
                                )
                                with ir.InsertionPoint(if_pg.then_block):
                                    sf_base = arith.muli(s_slot, arith.constant(idx_ty, fwd_stride))
                                    gf_base = arith.muli(
                                        arith.extsi(i64, flat_g),
                                        arith.constant(i64, fwd_stride),
                                    )
                                    for v_i in range(0, n_vecs, 2):
                                        if v_i + 1 < n_vecs:
                                            v_off = arith.select(
                                                is_h0,
                                                arith.constant(i32, v_i * 4),
                                                arith.constant(i32, (v_i + 1) * 4),
                                            )
                                            _ptx_cp_async_16(
                                                s_attr_ir,
                                                arith.addi(
                                                    sf_base, arith.index_cast(idx_ty, v_off)
                                                ),
                                                pf_ir,
                                                arith.addi(gf_base, arith.extsi(i64, v_off)),
                                            )
                                        else:
                                            if_ev = scf.IfOp(is_h0)
                                            with ir.InsertionPoint(if_ev.then_block):
                                                _ptx_cp_async_16(
                                                    s_attr_ir,
                                                    arith.addi(
                                                        sf_base, arith.constant(idx_ty, v_i * 4)
                                                    ),
                                                    pf_ir,
                                                    arith.addi(
                                                        gf_base, arith.constant(i64, v_i * 4)
                                                    ),
                                                )
                                                scf.yield_([])
                                    scf.yield_([])
                                _ptx_cp_async_commit()
                                return

                            buf_off = arith.muli(buf_slot, c_chunk_i32)
                            # All 8 warps cooperate across 64 Gaussians: 2 halves x 4 sub-warps.
                            half_f = arith.shrui(warp, arith.constant(i32, 2))
                            sub_w = arith.andi(warp, arith.constant(i32, 3))
                            sub_w_idx = arith.index_cast(idx_ty, sub_w)
                            slot_local = arith.addi(
                                arith.muli(half_f, arith.constant(i32, 32)), lane
                            )
                            g_pos = arith.addi(b_start_v, slot_local)
                            in_rng = arith.cmpi(arith.CmpIPredicate.slt, g_pos, end)
                            if_fg = scf.IfOp(in_rng, [i32], has_else=True)
                            with ir.InsertionPoint(if_fg.then_block):
                                scf.yield_(
                                    [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                )
                            with ir.InsertionPoint(if_fg.else_block):
                                scf.yield_([cm1_i32])
                            flat_g = if_fg.results[0]
                            s_slot = arith.index_cast(idx_ty, arith.addi(buf_off, slot_local))
                            is_sw0 = arith.cmpi(arith.CmpIPredicate.eq, sub_w, c0_i32)
                            if_sw0 = scf.IfOp(is_sw0)
                            with ir.InsertionPoint(if_sw0.then_block):
                                memref_d.store(flat_g, s_idx_ir, [s_slot])
                                scf.yield_([])
                            if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32))
                            with ir.InsertionPoint(if_pg.then_block):
                                sf_base = arith.muli(s_slot, arith.constant(idx_ty, fwd_stride))
                                gf_base = arith.muli(
                                    arith.extsi(i64, flat_g),
                                    arith.constant(i64, fwd_stride),
                                )
                                _ptx_cp_async_16(
                                    s_attr_ir,
                                    arith.addi(
                                        sf_base, arith.muli(sub_w_idx, arith.constant(idx_ty, 4))
                                    ),
                                    pf_ir,
                                    arith.addi(
                                        gf_base,
                                        arith.muli(arith.extsi(i64, sub_w), arith.constant(i64, 4)),
                                    ),
                                )
                                for extra_v in range(4, n_vecs):
                                    if_ev = scf.IfOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.eq,
                                            sub_w,
                                            arith.constant(i32, extra_v - 4),
                                        )
                                    )
                                    with ir.InsertionPoint(if_ev.then_block):
                                        _ptx_cp_async_16(
                                            s_attr_ir,
                                            arith.addi(
                                                sf_base, arith.constant(idx_ty, extra_v * 4)
                                            ),
                                            pf_ir,
                                            arith.addi(gf_base, arith.constant(i64, extra_v * 4)),
                                        )
                                        scf.yield_([])
                                scf.yield_([])
                            _ptx_cp_async_commit()

                        _issue_fwd_aos_chunk(c0_i32, start)
                        _ptx_cp_async_wait_all()
                        if is_t8:
                            _ptx_bar_warp_sync()
                        else:
                            gpu_d.barrier()

                        w_types = [i32, i32, i1, *all_state_tys]
                        w_loop = scf.WhileOp(w_types, [start, c0_i32, c1_i1, *init_st])
                        w_before = w_loop.before.blocks.append(*w_types)
                        with ir.InsertionPoint(w_before):
                            w_cond = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.slt, w_before.arguments[0], end),
                                w_before.arguments[2],
                            )
                            scf.condition(w_cond, list(w_before.arguments))

                        w_after = w_loop.after.blocks.append(*w_types)
                        with ir.InsertionPoint(w_after):
                            b_start = w_after.arguments[0]
                            cur_buf = w_after.arguments[1]
                            w_pix_init = list(w_after.arguments[3:])
                            next_b_start = arith.addi(b_start, c_chunk_i32)
                            nxt_buf = arith.xori(cur_buf, c1_i32)
                            has_next = arith.cmpi(arith.CmpIPredicate.slt, next_b_start, end)
                            if_pref = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_pref.then_block):
                                _issue_fwd_aos_chunk(nxt_buf, next_b_start)
                                scf.yield_([])
                            rem = arith.subi(end, b_start)
                            batch_len = arith.select(
                                arith.cmpi(arith.CmpIPredicate.slt, rem, c_chunk_i32),
                                rem,
                                c_chunk_i32,
                            )
                            cur_buf_off = (
                                arith.addi(warp_aos_base_t8, arith.muli(cur_buf, c_chunk_i32))
                                if is_t8
                                else arith.muli(cur_buf, c_chunk_i32)
                            )
                            k_res = _emit_k_loop(
                                w_pix_init, batch_len, arith.subi(b_start, start), cur_buf_off
                            )
                            if_hn = scf.IfOp(has_next, [i1], has_else=True)
                            with ir.InsertionPoint(if_hn.then_block):
                                _ptx_cp_async_wait_all()
                                if is_t8:
                                    _ptx_bar_warp_sync()
                                    scf.yield_([_ptx_vote_any(_thr_alive(k_res))])
                                else:
                                    scf.yield_([_ptx_bar_red_or_cta(_thr_alive(k_res))])
                            with ir.InsertionPoint(if_hn.else_block):
                                scf.yield_([c0_i1])
                            next_active = if_hn.results[0]
                            if use_split:
                                assert (
                                    ckpt_cnt_ir is not None
                                    and ckpt_meta_ir is not None
                                    and ckpt_buf_ir is not None
                                    and s_ckpt_ir is not None
                                )
                                rel_next = arith.subi(next_b_start, start)
                                at_bnd = arith.cmpi(
                                    arith.CmpIPredicate.eq,
                                    arith.andi(rel_next, arith.constant(i32, split_stride - 1)),
                                    c0_i32,
                                )
                                ck_planes = [
                                    k_res[0],
                                    *k_res[4 : 4 + cdim],
                                    *(k_res[4 + cdim : 4 + cdim + 3] if return_normals else ()),
                                ]
                                _mlir_splitk_store_planes(
                                    arith.andi(arith.andi(has_next, next_active), at_bnd),
                                    tile_global,
                                    rel_next,
                                    ck_planes,
                                    ckpt_cnt_ir,
                                    ckpt_meta_ir,
                                    ckpt_buf_ir,
                                    s_ckpt_ir,
                                    tid_i32,
                                    warp,
                                    lane,
                                    split_max_ckpts,
                                )
                            scf.yield_([next_b_start, nxt_buf, next_active, *k_res])
                        scf.yield_(list(w_loop.results[3:]))
                    else:
                        assert (
                            m_ir is not None
                            and q_ir is not None
                            and s_ir is not None
                            and col_ir is not None
                            and opa_ir is not None
                        )
                        w_types = [i32, i1, *all_state_tys]
                        w_loop = scf.WhileOp(w_types, [start, c1_i1, *init_st])
                        w_before = w_loop.before.blocks.append(*w_types)
                        with ir.InsertionPoint(w_before):
                            w_cond = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.slt, w_before.arguments[0], end),
                                w_before.arguments[1],
                            )
                            scf.condition(w_cond, list(w_before.arguments))

                        w_after = w_loop.after.blocks.append(*w_types)
                        with ir.InsertionPoint(w_after):
                            b_start = w_after.arguments[0]
                            w_pix_init = list(w_after.arguments[2:])
                            rem = arith.subi(end, b_start)
                            batch_len = arith.select(
                                arith.cmpi(arith.CmpIPredicate.slt, rem, c_chunk_i32),
                                rem,
                                c_chunk_i32,
                            )
                            pf_tid_i32 = lane if is_t8 else tid_i32
                            pf_tid_idx = lane_idx if is_t8 else tid

                            def _st_attr(row: int, val: ir.Value) -> None:
                                if is_t8:
                                    base_s = arith.addi(warp_attr_base_t8, pf_tid_idx)
                                    s_off = (
                                        base_s
                                        if row == 0
                                        else arith.addi(
                                            base_s, arith.constant(idx_ty, row * chunk_sz)
                                        )
                                    )
                                else:
                                    s_off = (
                                        pf_tid_idx
                                        if row == 0
                                        else arith.addi(
                                            arith.constant(idx_ty, row * chunk_sz), pf_tid_idx
                                        )
                                    )
                                memref_d.store(val, s_attr_ir, [s_off])

                            if_pf = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.slt, pf_tid_i32, batch_len)
                            )
                            with ir.InsertionPoint(if_pf.then_block):
                                flat_g = memref_d.load(
                                    fid_ir,
                                    [arith.index_cast(idx_ty, arith.addi(b_start, pf_tid_i32))],
                                )
                                s_idx_dst = (
                                    arith.index_cast(
                                        idx_ty, arith.addi(warp_idx_base_t8, pf_tid_i32)
                                    )
                                    if is_t8
                                    else pf_tid_idx
                                )
                                memref_d.store(flat_g, s_idx_ir, [s_idx_dst])
                                if_pg = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, flat_g, c0_i32)
                                )
                                with ir.InsertionPoint(if_pg.then_block):
                                    g_bn_idx = arith.index_cast(
                                        idx_ty,
                                        arith.addi(
                                            b_off_i32,
                                            arith.remui(flat_g, arith.constant(i32, N)),
                                        ),
                                    )
                                    flat_g_idx = arith.index_cast(idx_ty, flat_g)
                                    q4 = arith.muli(g_bn_idx, arith.constant(idx_ty, 4))
                                    qw = memref_d.load(q_ir, [q4])
                                    qx = memref_d.load(
                                        q_ir, [arith.addi(q4, arith.constant(idx_ty, 1))]
                                    )
                                    qy = memref_d.load(
                                        q_ir, [arith.addi(q4, arith.constant(idx_ty, 2))]
                                    )
                                    qz = memref_d.load(
                                        q_ir, [arith.addi(q4, arith.constant(idx_ty, 3))]
                                    )
                                    (
                                        _,
                                        _,
                                        _,
                                        _,
                                        _,
                                        r00,
                                        r01,
                                        r02,
                                        r10,
                                        r11,
                                        r12,
                                        r20,
                                        r21,
                                        r22,
                                    ) = _mlir_quat_to_rot(qw, qx, qy, qz)

                                    g3 = arith.muli(g_bn_idx, arith.constant(idx_ty, 3))
                                    s0 = memref_d.load(s_ir, [g3])
                                    s1 = memref_d.load(
                                        s_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                    )
                                    s2 = memref_d.load(
                                        s_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                    )
                                    is0 = _ptx_rcp_approx(
                                        arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s0, c_s_eps),
                                            s0,
                                            c_s_eps,
                                        )
                                    )
                                    is1 = _ptx_rcp_approx(
                                        arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s1, c_s_eps),
                                            s1,
                                            c_s_eps,
                                        )
                                    )
                                    is2 = _ptx_rcp_approx(
                                        arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, s2, c_s_eps),
                                            s2,
                                            c_s_eps,
                                        )
                                    )
                                    rs00, rs01, rs02 = (
                                        arith.mulf(r00, is0),
                                        arith.mulf(r10, is0),
                                        arith.mulf(r20, is0),
                                    )
                                    rs10, rs11, rs12 = (
                                        arith.mulf(r01, is1),
                                        arith.mulf(r11, is1),
                                        arith.mulf(r21, is1),
                                    )
                                    rs20, rs21, rs22 = (
                                        arith.mulf(r02, is2),
                                        arith.mulf(r12, is2),
                                        arith.mulf(r22, is2),
                                    )
                                    for row_i, val_rs in enumerate(
                                        (rs00, rs01, rs02, rs10, rs11, rs12, rs20, rs21, rs22)
                                    ):
                                        _st_attr(row_i, val_rs)

                                    m0 = memref_d.load(m_ir, [g3])
                                    m1 = memref_d.load(
                                        m_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                    )
                                    m2 = memref_d.load(
                                        m_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                    )
                                    if pinhole_inline:
                                        assert pin_ro is not None
                                        dm0 = arith.subf(pin_ro[0], m0)
                                        dm1 = arith.subf(pin_ro[1], m1)
                                        dm2 = arith.subf(pin_ro[2], m2)
                                        _st_attr(
                                            9,
                                            math_d.fma(
                                                rs00,
                                                dm0,
                                                math_d.fma(rs01, dm1, arith.mulf(rs02, dm2)),
                                            ),
                                        )
                                        _st_attr(
                                            10,
                                            math_d.fma(
                                                rs10,
                                                dm0,
                                                math_d.fma(rs11, dm1, arith.mulf(rs12, dm2)),
                                            ),
                                        )
                                        _st_attr(
                                            11,
                                            math_d.fma(
                                                rs20,
                                                dm0,
                                                math_d.fma(rs21, dm1, arith.mulf(rs22, dm2)),
                                            ),
                                        )
                                    else:
                                        _st_attr(9, m0)
                                        _st_attr(10, m1)
                                        _st_attr(11, m2)

                                    _st_attr(12, memref_d.load(opa_ir, [flat_g_idx]))
                                    gc_b = (
                                        flat_g_idx
                                        if cdim == 1
                                        else arith.muli(flat_g_idx, arith.constant(idx_ty, cdim))
                                    )
                                    for c in range(n_col_stored):
                                        _st_attr(
                                            13 + c,
                                            memref_d.load(
                                                col_ir,
                                                [
                                                    gc_b
                                                    if c == 0
                                                    else arith.addi(gc_b, arith.constant(idx_ty, c))
                                                ],
                                            ),
                                        )
                                    if return_normals:
                                        _st_attr(nor_off, r02)
                                        _st_attr(nor_off + 1, r12)
                                        _st_attr(nor_off + 2, r22)
                                    if use_hit_distance:
                                        _st_attr(sc_off, s0)
                                        _st_attr(sc_off + 1, s1)
                                        _st_attr(sc_off + 2, s2)
                                    scf.yield_([])
                                scf.yield_([])

                            if is_t8:
                                _ptx_bar_warp_sync()
                            else:
                                gpu_d.barrier()
                            k_res = _emit_k_loop(
                                w_pix_init, batch_len, arith.subi(b_start, start), None
                            )
                            if is_t8:
                                _ptx_bar_warp_sync()
                                next_active = _ptx_vote_any(_thr_alive(k_res))
                            else:
                                next_active = _ptx_bar_red_or_cta(_thr_alive(k_res))
                            scf.yield_([arith.addi(b_start, c_chunk_i32), next_active, *k_res])
                        scf.yield_(list(w_loop.results[2:]))
                with ir.InsertionPoint(if_work.else_block):
                    scf.yield_(init_st)
                final_all_st = list(if_work.results)
            else:
                final_all_st = init_st

            bg_vals: list[ir.Value] = []
            if has_bg:
                bg_base = (
                    arith.index_cast(idx_ty, img_id)
                    if cdim == 1
                    else arith.muli(arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, cdim))
                )
                bg_vals = [
                    memref_d.load(
                        bg_ir,
                        [bg_base if c == 0 else arith.addi(bg_base, arith.constant(idx_ty, c))],
                    )
                    for c in range(cdim)
                ]

            for p in range(n_pix):
                if_st = scf.IfOp(pix_ins[p])
                with ir.InsertionPoint(if_st.then_block):
                    pst = final_all_st[p * pix_st_len : (p + 1) * pix_st_len]
                    T_f, last_f, cnt_f = pst[0], pst[1], pst[2]
                    acc_f = pst[4 : 4 + cdim]
                    nor_f = pst[4 + cdim :]
                    pix_p = pix_idxs[p]
                    base_c = pix_p if cdim == 1 else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                    for c in range(cdim):
                        val_c = math_d.fma(T_f, bg_vals[c], acc_f[c]) if has_bg else acc_f[c]
                        memref_d.store(
                            val_c,
                            out_rgb_ir,
                            [base_c if c == 0 else arith.addi(base_c, arith.constant(idx_ty, c))],
                        )
                    memref_d.store(arith.subf(c1_f32, T_f), out_alpha_ir, [pix_p])
                    if return_normals:
                        p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                        memref_d.store(nor_f[0], out_nor_ir, [p3])
                        memref_d.store(
                            nor_f[1], out_nor_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]
                        )
                        memref_d.store(
                            nor_f[2], out_nor_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]
                        )
                    if save_bwd_state:
                        memref_d.store(T_f, out_ft_ir, [pix_p])
                    memref_d.store(last_f, out_ll_ir, [pix_p])
                    memref_d.store(cnt_f, out_cnt_ir, [pix_p])
                    scf.yield_([])

            if use_split:
                assert tile_lseg_ir is not None and s_ckpt_ir is not None
                if_lseg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_lseg.then_block):
                    memref_d.store(
                        memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 1)]),
                        tile_lseg_ir,
                        [arith.index_cast(idx_ty, tile_global)],
                    )
                    scf.yield_([])

            if not return_normals or not save_bwd_state:
                is_t0 = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.eq, bid_val, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32),
                )
                if_z0 = scf.IfOp(is_t0)
                with ir.InsertionPoint(if_z0.then_block):
                    z0 = arith.constant(idx_ty, 0)
                    if not return_normals:
                        memref_d.store(c0_f32, out_nor_ir, [z0])
                    if not save_bwd_state:
                        memref_d.store(c0_f32, out_ft_ir, [z0])
                    scf.yield_([])

        _run_fwd_eval3d(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    call_inputs = (
        (packed_fwd_1d, ro_1d, rd_1d, rv_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)
        if use_aos
        else (
            m_1d,
            q_1d,
            s_1d,
            col_1d,
            opa_1d,
            ro_1d,
            rd_1d,
            rv_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            pc_1d,
        )
    )
    if has_to:
        assert tile_order_1d is not None
        call_inputs = (*call_inputs, tile_order_1d)
    if use_split:
        call_inputs = (*call_inputs, lax.optimization_barrier(jnp.zeros((1,), dtype=jnp.int32)))
    if is_t8:
        scratch_types = (
            (
                plgpu.SMEM((4 * 2 * chunk_sz,), jnp.int32),
                plgpu.SMEM((4 * 2 * chunk_sz * fwd_stride,), jnp.float32),
            )
            if use_aos
            else (
                plgpu.SMEM((4 * chunk_sz,), jnp.int32),
                plgpu.SMEM((4 * n_attr * chunk_sz,), jnp.float32),
            )
        )
    else:
        scratch_types = (
            (
                plgpu.SMEM((2 * chunk_sz,), jnp.int32),
                plgpu.SMEM((2 * chunk_sz * fwd_stride,), jnp.float32),
                *((plgpu.SMEM((2,), jnp.int32),) if use_split else ()),
            )
            if use_aos
            else (
                plgpu.SMEM((chunk_sz,), jnp.int32),
                plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            )
        )
    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels if save_bwd_state else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
            *(
                (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((split_max_ckpts * 2,), jnp.int32),
                    jax.ShapeDtypeStruct((split_max_ckpts * n_ck_ch * 256,), jnp.float32),
                    jax.ShapeDtypeStruct((total_tiles,), jnp.int32),
                )
                if use_split
                else ()
            ),
        ),
        grid=(pl.cdiv(total_tiles, 4),) if is_t8 else (total_tiles,),
        input_output_aliases={n_ro: 6} if use_split else {},
        scratch_types=scratch_types,
        num_threads=1 if is_t8 else 2,
        uninit_outputs=True,
        compiler_params=_NO_REDUCE,
        pdl_wait=True,
        pdl_launch=True,
    )(*call_inputs)


def _forward_eval3d_pallas(
    m_1d: Array,
    q_1d: Array,
    s_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    *,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    packed_fwd_1d: Array | None = None,
    use_aos: bool = False,
    fwd_stride: int = 16,
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
):
    if tile_size in (8, 16) and cdim <= 4:
        pf = packed_fwd_1d if packed_fwd_1d is not None else jnp.zeros((1,), dtype=jnp.float32)
        return _forward_eval3d_pallas_fused(
            pf,
            m_1d,
            q_1d,
            s_1d,
            col_1d,
            opa_1d,
            ro_1d,
            rd_1d,
            rv_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            pc_1d,
            n_imgs=n_imgs,
            C=C,
            N=N,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            pinhole_inline=pinhole_inline,
            has_pair_count=has_pair_count,
            save_bwd_state=save_bwd_state,
            use_aos=use_aos and packed_fwd_1d is not None,
            fwd_stride=fwd_stride,
            tile_size=tile_size,
            tile_order_1d=tile_order_1d,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
        )
    pixels = n_imgs * height * width
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, ((n_pix + 127) // 128) * 128)
    chunk_sz = _FWD_CHUNK_EVAL3D
    prefetch_col = cdim <= 8

    def kernel(
        m_ref,
        q_ref,
        s_ref,
        col_ref,
        opa_ref,
        ro_ref,
        rd_ref,
        rv_ref,
        off_ref,
        fid_ref,
        bg_ref,
        msk_ref,
        pc_ref,
        out_rgb_ref,
        out_alpha_ref,
        out_nor_ref,
        out_ft_ref,
        out_ll_ref,
        out_cnt_ref,
        s_idx_ref,
        s_attr_ref,
    ):
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        b_idx = img_id // jnp.int32(C)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        start = off_ref[tile_global]
        next_t = jnp.minimum(tile_global + jnp.int32(1), jnp.int32(total_tiles - 1))
        next_off = off_ref[next_t]
        last_end = (
            jnp.clip(pc_ref[jnp.int32(0)], jnp.int32(0), jnp.int32(n_isects))
            if has_pair_count
            else jnp.int32(n_isects)
        )
        end = jnp.where(tile_global + jnp.int32(1) < jnp.int32(total_tiles), next_off, last_end)
        if has_mask:
            end = jnp.where(
                mgpu_load(msk_ref, tile_global, upcast_i8_to_i32=True) != jnp.int32(0),
                end,
                start,
            )

        idx_flat = mgpu_arange(vec_n, jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        tile_ly = sub_y * jnp.int32(sub_h) + ly
        tile_lx = sub_x * jnp.int32(sub_w) + lx
        ys = ty * jnp.int32(tile_size) + tile_ly
        xs = tx * jnp.int32(tile_size) + tile_lx
        in_img = (
            (idx_flat < jnp.int32(n_pix))
            & (tile_ly < jnp.int32(tile_size))
            & (tile_lx < jnp.int32(tile_size))
            & (ys < jnp.int32(height))
            & (xs < jnp.int32(width))
        )
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs

        ro0, ro1, ro2, rd0, rd1, rd2, r_ok = _load_rays(
            ro_ref, rd_ref, rv_ref, img_id, xs, ys, pix_idx, in_img, pinhole_inline
        )

        z1d = mgpu_zeros(vec_n, jnp.float32)
        acc0 = tuple(z1d for _ in range(cdim))
        t0 = mgpu_full(vec_n, jnp.float32(1.0), jnp.float32)
        alive0 = r_ok
        last0 = mgpu_full(vec_n, jnp.int32(-1), jnp.int32)
        cnt0 = mgpu_zeros(vec_n, jnp.int32)
        n_init = z1d if return_normals else jnp.float32(0.0)

        fwd_fields: list[tuple[bool, object, int, int, float]] = [
            (True, m_ref, 3, 0, 0.0),
            (True, m_ref, 3, 1, 0.0),
            (True, m_ref, 3, 2, 0.0),
            (True, q_ref, 4, 0, 1.0),
            (True, q_ref, 4, 1, 0.0),
            (True, q_ref, 4, 2, 0.0),
            (True, q_ref, 4, 3, 0.0),
            (True, s_ref, 3, 0, 1.0),
            (True, s_ref, 3, 1, 1.0),
            (True, s_ref, 3, 2, 1.0),
            (False, opa_ref, 1, 0, 0.0),
        ]
        col_row: list[int] = []
        if prefetch_col:
            for c in range(cdim):
                if not (use_hit_distance and c == cdim - 1):
                    col_row.append(len(fwd_fields))
                    fwd_fields.append((False, col_ref, cdim, c, 0.0))
                else:
                    col_row.append(-1)

        def cond(carry):
            idx = carry[0]
            alive = carry[6]
            return (idx < end) & mgpu_any_cta(alive)

        def body(carry):
            idx, acc, n0, n1, n2, T, alive, last_local, cnt = carry
            mgpu_prefetch_chunk_to_smem(
                fid_ref,
                s_idx_ref,
                s_attr_ref,
                base_step=idx,
                start=start,
                end_or_last=end,
                chunk_sz=chunk_sz,
                reverse=False,
                field_specs=fwd_fields,
                b_offset=b_idx * jnp.int32(N),
                mod_n_gauss=N,
            )

            def step_k(k, st):
                acc_s, n0_s, n1_s, n2_s, T_s, alive_s, last_s, cnt_s = st
                cur = idx + jnp.int32(k)
                k_i32 = jnp.int32(k)
                flat_g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
                g_ok = flat_g >= jnp.int32(0)
                fg = jnp.maximum(flat_g, jnp.int32(0))

                qw = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                qx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                qy = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                qz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot(
                    qw, qx, qy, qz
                )
                s0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                s1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)
                s2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                is0 = jnp.float32(1.0) / jnp.maximum(s0, jnp.float32(1e-8))
                is1 = jnp.float32(1.0) / jnp.maximum(s1, jnp.float32(1e-8))
                is2 = jnp.float32(1.0) / jnp.maximum(s2, jnp.float32(1e-8))
                rs00, rs10, rs20 = r00 * is0, r10 * is0, r20 * is0
                rs01, rs11, rs21 = r01 * is1, r11 * is1, r21 * is1
                rs02, rs12, rs22 = r02 * is2, r12 * is2, r22 * is2

                mx = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                mz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                d0 = ro0 - mx
                d1 = ro1 - my
                d2_v = ro2 - mz

                gro0 = rs00 * d0 + rs10 * d1 + rs20 * d2_v
                gro1 = rs01 * d0 + rs11 * d1 + rs21 * d2_v
                gro2 = rs02 * d0 + rs12 * d1 + rs22 * d2_v
                grd_r0 = rs00 * rd0 + rs10 * rd1 + rs20 * rd2
                grd_r1 = rs01 * rd0 + rs11 * rd1 + rs21 * rd2
                grd_r2 = rs02 * rd0 + rs12 * rd1 + rs22 * rd2
                grd_inv = lax.rsqrt(
                    jnp.maximum(
                        grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2, jnp.float32(1e-16)
                    )
                )
                grd0 = grd_r0 * grd_inv
                grd1 = grd_r1 * grd_inv
                grd2 = grd_r2 * grd_inv
                t_hit = jnp.float32(0.0) - (grd0 * gro0 + grd1 * gro1 + grd2 * gro2)

                cx = grd1 * gro2 - grd2 * gro1
                cy = grd2 * gro0 - grd0 * gro2
                cz = grd0 * gro1 - grd1 * gro0
                dist2 = cx * cx + cy * cy + cz * cz
                op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                alpha = jnp.minimum(
                    jnp.float32(MAX_ALPHA),
                    op * jnp.exp2(jnp.float32(_NEG_HALF_LOG2E) * dist2),
                )
                hit = (
                    alive_s
                    & g_ok
                    & (t_hit >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                next_T = T_s * (jnp.float32(1.0) - alpha)
                keep = next_T > jnp.float32(TRANSMITTANCE_THRESHOLD)
                contrib = hit & keep
                fac = jnp.where(contrib, alpha * T_s, jnp.float32(0.0))

                base_c = fg * jnp.int32(cdim)
                acc_list = []
                for c in range(cdim):
                    if use_hit_distance and c == cdim - 1:
                        hv0 = s0 * grd0 * t_hit
                        hv1 = s1 * grd1 * t_hit
                        hv2 = s2 * grd2 * t_hit
                        hd = jnp.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                        acc_list.append(acc_s[c] + fac * hd)
                    else:
                        cv = (
                            mgpu_smem_load_scalar(
                                s_attr_ref, jnp.int32(col_row[c] * chunk_sz) + k_i32
                            )
                            if prefetch_col
                            else col_ref[base_c + jnp.int32(c)]
                        )
                        acc_list.append(acc_s[c] + fac * cv)

                if return_normals:
                    n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                    sign_n = jnp.where(
                        n_dot > jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0)
                    )
                    n0_n = n0_s + fac * (sign_n * r02)
                    n1_n = n1_s + fac * (sign_n * r12)
                    n2_n = n2_s + fac * (sign_n * r22)
                else:
                    n0_n, n1_n, n2_n = n0_s, n1_s, n2_s

                T_n = jnp.where(contrib, next_T, T_s)
                last_n = jnp.where(contrib, cur - start, last_s)
                cnt_n = jnp.where(contrib, cnt_s + jnp.int32(1), cnt_s)
                alive_n = jnp.where(hit, keep, alive_s & g_ok)
                return (tuple(acc_list), n0_n, n1_n, n2_n, T_n, alive_n, last_n, cnt_n)

            st_n = lax.fori_loop(
                0,
                chunk_sz,
                step_k,
                (acc, n0, n1, n2, T, alive, last_local, cnt),
            )
            return (idx + jnp.int32(chunk_sz), *st_n)

        if n_isects > 0:
            _, acc, n0, n1, n2, T, _, last_local, cnt = lax.while_loop(
                cond, body, (start, acc0, n_init, n_init, n_init, t0, alive0, last0, cnt0)
            )
        else:
            acc, n0, n1, n2, T, last_local, cnt = acc0, n_init, n_init, n_init, t0, last0, cnt0

        for c in range(cdim):
            val = acc[c]
            if has_bg:
                val = val + T * bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
            mgpu_store(out_rgb_ref, pix_idx * jnp.int32(cdim) + jnp.int32(c), val, mask=in_img)
        mgpu_store(out_alpha_ref, pix_idx, jnp.float32(1.0) - T, mask=in_img)
        if return_normals:
            mgpu_store(out_nor_ref, pix_idx * jnp.int32(3), n0, mask=in_img)
            mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), n1, mask=in_img)
            mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), n2, mask=in_img)
        if save_bwd_state:
            mgpu_store(out_ft_ref, pix_idx, T, mask=in_img)
        mgpu_store(out_ll_ref, pix_idx, last_local, mask=in_img)
        mgpu_store(out_cnt_ref, pix_idx, cnt, mask=in_img)

    n_attr = 11 + (
        len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
        if prefetch_col
        else 0
    )
    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3 if return_normals else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels if save_bwd_state else 1,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
            jax.ShapeDtypeStruct((pixels,), jnp.int32),
        ),
        grid=(total_tiles, subs_per_tile),
        scratch_types=(
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
    )(m_1d, q_1d, s_1d, col_1d, opa_1d, ro_1d, rd_1d, rv_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)


def _backward_eval3d_pallas(
    m_1d: Array,
    q_1d: Array,
    s_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    *,
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    packed_fwd_1d: Array | None = None,
    packed_bwd_1d: Array | None = None,
    fwd_stride: int = 16,
    compute_ray_grad: bool = False,
    has_alpha_grad: bool = True,
    has_normal_grad: bool = True,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
):
    bn_alloc = max(B * N, 1)
    in_alloc = max(n_imgs * N, 1)
    bg_alloc = n_imgs * cdim if has_bg else 1

    if n_isects == 0 and not has_bg:
        return (
            jnp.zeros((bn_alloc * 3,), dtype=jnp.float32),
            jnp.zeros((bn_alloc * 4,), dtype=jnp.float32),
            jnp.zeros((bn_alloc * 3,), dtype=jnp.float32),
            jnp.zeros((in_alloc * cdim,), dtype=jnp.float32),
            jnp.zeros((in_alloc,), dtype=jnp.float32),
            jnp.zeros((bg_alloc,), dtype=jnp.float32),
            jnp.zeros_like(ro_1d),
            jnp.zeros_like(rd_1d),
        )

    if tile_size in (8, 16) and cdim <= 4:
        eff_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals)
        if n_isects > 0:
            if packed_fwd_1d is None or packed_bwd_1d is None:
                packed_fwd_1d, packed_bwd_1d = _pack_aos_eval3d_pallas(
                    m_1d,
                    q_1d,
                    s_1d,
                    col_1d,
                    opa_1d,
                    ro_1d,
                    bn_count=B * N,
                    in_count=n_imgs * N,
                    C=C,
                    N=N,
                    cdim=cdim,
                    use_hit_distance=use_hit_distance,
                    return_normals=return_normals,
                    pinhole_inline=pinhole_inline,
                    save_bwd_state=True,
                    fwd_stride=eff_stride,
                )
        else:
            if packed_fwd_1d is None:
                packed_fwd_1d = jnp.zeros((1,), dtype=jnp.float32)
            if packed_bwd_1d is None:
                packed_bwd_1d = jnp.zeros((1,), dtype=jnp.float32)
        zero_sizes = [bn_alloc * 3, bn_alloc * 4, bn_alloc * 3, in_alloc * cdim, in_alloc]
        if has_bg:
            zero_sizes.append(bg_alloc)
        if compute_ray_grad and pinhole_inline:
            zero_sizes.append(int(ro_1d.size))
        zero_bufs = mgpu_zero_buffers(zero_sizes)
        return _backward_eval3d_pallas_fused(
            packed_fwd_1d,
            packed_bwd_1d,
            ro_1d,
            rd_1d,
            rv_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            ft_1d,
            ll_1d,
            v_rgb_1d,
            v_alpha_1d,
            v_rnor_1d,
            zero_bufs,
            zero_sizes=zero_sizes,
            n_imgs=n_imgs,
            C=C,
            N=N,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            pinhole_inline=pinhole_inline,
            compute_ray_grad=compute_ray_grad,
            fwd_stride=eff_stride,
            tile_size=tile_size,
            has_alpha_grad=has_alpha_grad,
            has_normal_grad=has_normal_grad,
            tile_order_1d=tile_order_1d,
            split_state=split_state,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
        )

    del packed_fwd_1d, packed_bwd_1d, fwd_stride
    zero_sizes = [bn_alloc * 3, bn_alloc * 4, bn_alloc * 3, in_alloc * cdim, in_alloc]
    if has_bg:
        zero_sizes.append(bg_alloc)
    zero_bufs = mgpu_zero_buffers(zero_sizes)

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, ((n_pix + 127) // 128) * 128)
    chunk_sz = _BWD_CHUNK_EVAL3D
    prefetch_col = cdim <= 8
    batch_col = cdim <= 8
    n_ro = 17
    n_grad_bufs = len(zero_sizes)

    def kernel(*k_args):
        (
            m_ref,
            q_ref,
            s_ref,
            col_ref,
            opa_ref,
            ro_ref,
            rd_ref,
            rv_ref,
            off_ref,
            fid_ref,
            bg_ref,
            msk_ref,
            ft_ref,
            ll_ref,
            vrgb_ref,
            va_ref,
            vnor_ref,
        ) = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        s_idx_ref, s_attr_ref, s_grad_ref = k_args[n_ro + 2 * n_grad_bufs :]
        g_m_ref, g_q_ref, g_s_ref, g_col_ref, g_opa_ref = out_refs[:5]
        g_bg_ref = out_refs[5] if has_bg else None
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        b_idx = img_id // jnp.int32(C)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        idx_flat = mgpu_arange(vec_n, jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        tile_ly = sub_y * jnp.int32(sub_h) + ly
        tile_lx = sub_x * jnp.int32(sub_w) + lx
        ys = ty * jnp.int32(tile_size) + tile_ly
        xs = tx * jnp.int32(tile_size) + tile_lx
        in_img = (
            (idx_flat < jnp.int32(n_pix))
            & (tile_ly < jnp.int32(tile_size))
            & (tile_lx < jnp.int32(tile_size))
            & (ys < jnp.int32(height))
            & (xs < jnp.int32(width))
        )
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs

        ro0, ro1, ro2, rd0, rd1, rd2, r_ok = _load_rays(
            ro_ref, rd_ref, rv_ref, img_id, xs, ys, pix_idx, in_img, pinhole_inline
        )

        start = off_ref[tile_global]
        my_last = mgpu_load(ll_ref, pix_idx, mask=r_ok, other=jnp.int32(-1))
        if has_mask:
            msk_ok = mgpu_load(msk_ref, tile_global, upcast_i8_to_i32=True) != jnp.int32(0)
            my_last = lax.cond(
                msk_ok,
                lambda x: x,
                lambda _: mgpu_full(vec_n, jnp.int32(-1), jnp.int32),
                my_last,
            )
        T_final = mgpu_load(ft_ref, pix_idx, mask=in_img, other=jnp.float32(1.0))
        v_a = mgpu_load(va_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
        vr = tuple(
            mgpu_load(
                vrgb_ref,
                pix_idx * jnp.int32(cdim) + jnp.int32(c),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            for c in range(cdim)
        )
        z1d = mgpu_zeros(vec_n, jnp.float32)
        if return_normals:
            vn0 = mgpu_load(vnor_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
            vn1 = mgpu_load(
                vnor_ref,
                pix_idx * jnp.int32(3) + jnp.int32(1),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            vn2 = mgpu_load(
                vnor_ref,
                pix_idx * jnp.int32(3) + jnp.int32(2),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            bn_init = z1d
        else:
            vn0 = vn1 = vn2 = jnp.float32(0.0)
            bn_init = jnp.float32(0.0)

        bg_dot = z1d
        if has_bg:
            for c in range(cdim):
                bg_c = bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
                bg_dot = bg_dot + bg_c * vr[c]
                bg_grad = jnp.sum(jnp.where(in_img, T_final * vr[c], jnp.float32(0.0)))
                mgpu_atomic_add(
                    g_bg_ref,
                    img_id * jnp.int32(cdim) + jnp.int32(c),
                    bg_grad,
                    mask=(bg_grad != jnp.float32(0.0)),
                )
        tf_vabg = T_final * (v_a - bg_dot) if has_bg else T_final * v_a

        bwd_fields: list[tuple[bool, object, int, int, float]] = [
            (True, m_ref, 3, 0, 0.0),
            (True, m_ref, 3, 1, 0.0),
            (True, m_ref, 3, 2, 0.0),
            (True, q_ref, 4, 0, 1.0),
            (True, q_ref, 4, 1, 0.0),
            (True, q_ref, 4, 2, 0.0),
            (True, q_ref, 4, 3, 0.0),
            (True, s_ref, 3, 0, 1.0),
            (True, s_ref, 3, 1, 1.0),
            (True, s_ref, 3, 2, 1.0),
            (False, opa_ref, 1, 0, 0.0),
        ]
        col_row: list[int] = []
        if prefetch_col:
            for c in range(cdim):
                if not (use_hit_distance and c == cdim - 1):
                    col_row.append(len(bwd_fields))
                    bwd_fields.append((False, col_ref, cdim, c, 0.0))
                else:
                    col_row.append(-1)

        flush_specs: list[tuple[int, bool, object, int, int]] = [
            (0, True, g_m_ref, 3, 0),
            (1, True, g_m_ref, 3, 1),
            (2, True, g_m_ref, 3, 2),
            (3, True, g_q_ref, 4, 0),
            (4, True, g_q_ref, 4, 1),
            (5, True, g_q_ref, 4, 2),
            (6, True, g_q_ref, 4, 3),
            (7, True, g_s_ref, 3, 0),
            (8, True, g_s_ref, 3, 1),
            (9, True, g_s_ref, 3, 2),
            (10, False, g_opa_ref, 1, 0),
        ]
        if batch_col:
            row_c = 11
            for c in range(cdim):
                if not (use_hit_distance and c == cdim - 1):
                    flush_specs.append((row_c, False, g_col_ref, cdim, c))
                    row_c += 1

        if n_isects > 0:
            block_max_last = jnp.max(my_last)
            buf0 = tuple(z1d for _ in range(cdim))
            last_isect = max(n_isects - 1, 0)

            def cond(carry):
                return carry[0] >= jnp.int32(0)

            def body(carry):
                base_step, T, buf, bn0, bn1, bn2 = carry
                mgpu_prefetch_chunk_to_smem(
                    fid_ref,
                    s_idx_ref,
                    s_attr_ref,
                    base_step=base_step,
                    start=start,
                    end_or_last=jnp.int32(last_isect),
                    chunk_sz=chunk_sz,
                    reverse=True,
                    field_specs=bwd_fields,
                    s_grad=s_grad_ref,
                    n_grad_rows=len(flush_specs),
                    grad_warps=4,
                    b_offset=b_idx * jnp.int32(N),
                    mod_n_gauss=N,
                )

                def inner(k, st):
                    T_s, buf_s, bn0_s, bn1_s, bn2_s, any_c = st
                    step = base_step - jnp.int32(k)
                    k_i32 = jnp.int32(k)
                    flat_g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
                    fg = jnp.maximum(flat_g, jnp.int32(0))

                    qw = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                    qx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                    qy = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                    qz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                    q_inv, w, x, y, z, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot(
                        qw, qx, qy, qz
                    )
                    s0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                    s1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)
                    s2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                    is0 = jnp.float32(1.0) / jnp.maximum(s0, jnp.float32(1e-8))
                    is1 = jnp.float32(1.0) / jnp.maximum(s1, jnp.float32(1e-8))
                    is2 = jnp.float32(1.0) / jnp.maximum(s2, jnp.float32(1e-8))
                    rs00, rs10, rs20 = r00 * is0, r10 * is0, r20 * is0
                    rs01, rs11, rs21 = r01 * is1, r11 * is1, r21 * is1
                    rs02, rs12, rs22 = r02 * is2, r12 * is2, r22 * is2

                    mx = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                    my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                    mz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                    d0 = ro0 - mx
                    d1 = ro1 - my
                    d2_v = ro2 - mz

                    gro0 = rs00 * d0 + rs10 * d1 + rs20 * d2_v
                    gro1 = rs01 * d0 + rs11 * d1 + rs21 * d2_v
                    gro2 = rs02 * d0 + rs12 * d1 + rs22 * d2_v
                    grd_r0 = rs00 * rd0 + rs10 * rd1 + rs20 * rd2
                    grd_r1 = rs01 * rd0 + rs11 * rd1 + rs21 * rd2
                    grd_r2 = rs02 * rd0 + rs12 * rd1 + rs22 * rd2
                    grd_inv = lax.rsqrt(
                        jnp.maximum(
                            grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2, jnp.float32(1e-16)
                        )
                    )
                    grd0 = grd_r0 * grd_inv
                    grd1 = grd_r1 * grd_inv
                    grd2 = grd_r2 * grd_inv
                    t_hit = jnp.float32(0.0) - (grd0 * gro0 + grd1 * gro1 + grd2 * gro2)

                    cx = grd1 * gro2 - grd2 * gro1
                    cy = grd2 * gro0 - grd0 * gro2
                    cz = grd0 * gro1 - grd1 * gro0
                    dist2 = cx * cx + cy * cy + cz * cz
                    vis = jnp.exp2(jnp.float32(_NEG_HALF_LOG2E) * dist2)
                    op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                    raw_alpha = op * vis
                    alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                    hit = (
                        (flat_g >= jnp.int32(0))
                        & r_ok
                        & (step <= my_last)
                        & (t_hit >= jnp.float32(0.0))
                        & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                    )
                    any_hit = mgpu_any_cta(hit)

                    def _do_hit(_):
                        ra = jnp.float32(1.0) / jnp.maximum(
                            jnp.float32(MIN_ONE_MINUS_ALPHA), jnp.float32(1.0) - alpha
                        )
                        T_b = jnp.where(hit, T_s * ra, T_s)
                        fac = jnp.where(hit, alpha * T_b, jnp.float32(0.0))
                        va_term = tf_vabg * ra

                        base_c = fg * jnp.int32(cdim)
                        buf_list = []
                        col_grad_vecs = []
                        hv0 = hv1 = hv2 = hd = z1d
                        for c in range(cdim):
                            if use_hit_distance and c == cdim - 1:
                                hv0 = s0 * grd0 * t_hit
                                hv1 = s1 * grd1 * t_hit
                                hv2 = s2 * grd2 * t_hit
                                hd = jnp.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                                va_term = va_term + (hd * T_b - buf_s[c] * ra) * vr[c]
                                buf_list.append(buf_s[c] + hd * fac)
                            else:
                                col_c = (
                                    mgpu_smem_load_scalar(
                                        s_attr_ref, jnp.int32(col_row[c] * chunk_sz) + k_i32
                                    )
                                    if prefetch_col
                                    else col_ref[base_c + jnp.int32(c)]
                                )
                                gc_pix = fac * vr[c]
                                if batch_col:
                                    col_grad_vecs.append(gc_pix)
                                else:
                                    gc_sum = jnp.sum(gc_pix)
                                    mgpu_atomic_add(
                                        g_col_ref,
                                        base_c + jnp.int32(c),
                                        gc_sum,
                                        mask=(gc_sum != jnp.float32(0.0)),
                                    )
                                va_term = va_term + (col_c * T_b - buf_s[c] * ra) * vr[c]
                                buf_list.append(buf_s[c] + col_c * fac)

                        sign_n = jnp.float32(1.0)
                        if return_normals:
                            n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                            sign_n = jnp.where(
                                n_dot > jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0)
                            )
                            nv0 = sign_n * r02
                            nv1 = sign_n * r12
                            nv2 = sign_n * r22
                            va_term = (
                                va_term
                                + (nv0 * T_b - bn0_s * ra) * vn0
                                + (nv1 * T_b - bn1_s * ra) * vn1
                                + (nv2 * T_b - bn2_s * ra) * vn2
                            )
                            bn0_n = bn0_s + nv0 * fac
                            bn1_n = bn1_s + nv1 * fac
                            bn2_n = bn2_s + nv2 * fac
                        else:
                            bn0_n, bn1_n, bn2_n = bn0_s, bn1_s, bn2_s

                        unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                        va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                        gop_p = vis * va_m

                        v_d2 = jnp.float32(-0.5) * raw_alpha * va_m
                        vcx = jnp.float32(2.0) * v_d2 * cx
                        vcy = jnp.float32(2.0) * v_d2 * cy
                        vcz = jnp.float32(2.0) * v_d2 * cz
                        v_grd0 = gro1 * vcz - gro2 * vcy
                        v_grd1 = gro2 * vcx - gro0 * vcz
                        v_grd2 = gro0 * vcy - gro1 * vcx
                        v_gro0 = vcy * grd2 - vcz * grd1
                        v_gro1 = vcz * grd0 - vcx * grd2
                        v_gro2 = vcx * grd1 - vcy * grd0

                        gs0_hd = z1d
                        gs1_hd = z1d
                        gs2_hd = z1d
                        if use_hit_distance:
                            v_hd = fac * vr[cdim - 1]
                            hd_ok = hd > jnp.float32(1e-12)
                            inv_hd = jnp.where(
                                hd_ok,
                                v_hd / jnp.where(hd_ok, hd, jnp.float32(1.0)),
                                jnp.float32(0.0),
                            )
                            vhv0 = hv0 * inv_hd
                            vhv1 = hv1 * inv_hd
                            vhv2 = hv2 * inv_hd
                            gs0_hd = vhv0 * grd0 * t_hit
                            gs1_hd = vhv1 * grd1 * t_hit
                            gs2_hd = vhv2 * grd2 * t_hit
                            v_grd0 = v_grd0 + vhv0 * s0 * t_hit
                            v_grd1 = v_grd1 + vhv1 * s1 * t_hit
                            v_grd2 = v_grd2 + vhv2 * s2 * t_hit
                            v_thit = vhv0 * s0 * grd0 + vhv1 * s1 * grd1 + vhv2 * s2 * grd2
                            v_grd0 = v_grd0 - v_thit * gro0
                            v_grd1 = v_grd1 - v_thit * gro1
                            v_grd2 = v_grd2 - v_thit * gro2
                            v_gro0 = v_gro0 - v_thit * grd0
                            v_gro1 = v_gro1 - v_thit * grd1
                            v_gro2 = v_gro2 - v_thit * grd2

                        dot_vg = v_grd0 * grd0 + v_grd1 * grd1 + v_grd2 * grd2
                        v_grdr0 = (v_grd0 - dot_vg * grd0) * grd_inv
                        v_grdr1 = (v_grd1 - dot_vg * grd1) * grd_inv
                        v_grdr2 = (v_grd2 - dot_vg * grd2) * grd_inv

                        s0_m = (s0 > jnp.float32(1e-8)).astype(jnp.float32) * is0
                        s1_m = (s1 > jnp.float32(1e-8)).astype(jnp.float32) * is1
                        s2_m = (s2 > jnp.float32(1e-8)).astype(jnp.float32) * is2

                        vrtr0 = v_grdr0 * is0
                        vrtr1 = v_grdr1 * is1
                        vrtr2 = v_grdr2 * is2

                        if use_hit_distance:
                            gs0_p = gs0_hd - s0_m * (v_gro0 * gro0 + v_grdr0 * grd_r0)
                            gs1_p = gs1_hd - s1_m * (v_gro1 * gro1 + v_grdr1 * grd_r1)
                            gs2_p = gs2_hd - s2_m * (v_gro2 * gro2 + v_grdr2 * grd_r2)
                        else:
                            gs0_p = jnp.float32(-1.0) * s0_m * (v_gro0 * gro0 + v_grdr0 * grd_r0)
                            gs1_p = jnp.float32(-1.0) * s1_m * (v_gro1 * gro1 + v_grdr1 * grd_r1)
                            gs2_p = jnp.float32(-1.0) * s2_m * (v_gro2 * gro2 + v_grdr2 * grd_r2)

                        vrtd0 = v_gro0 * is0
                        vrtd1 = v_gro1 * is1
                        vrtd2 = v_gro2 * is2

                        gm0_p = jnp.float32(-1.0) * (r00 * vrtd0 + r01 * vrtd1 + r02 * vrtd2)
                        gm1_p = jnp.float32(-1.0) * (r10 * vrtd0 + r11 * vrtd1 + r12 * vrtd2)
                        gm2_p = jnp.float32(-1.0) * (r20 * vrtd0 + r21 * vrtd1 + r22 * vrtd2)

                        vr00 = d0 * vrtd0 + rd0 * vrtr0
                        vr01 = d0 * vrtd1 + rd0 * vrtr1
                        vr02 = d0 * vrtd2 + rd0 * vrtr2
                        vr10 = d1 * vrtd0 + rd1 * vrtr0
                        vr11 = d1 * vrtd1 + rd1 * vrtr1
                        vr12 = d1 * vrtd2 + rd1 * vrtr2
                        vr20 = d2_v * vrtd0 + rd2 * vrtr0
                        vr21 = d2_v * vrtd1 + rd2 * vrtr1
                        vr22 = d2_v * vrtd2 + rd2 * vrtr2
                        if return_normals:
                            vr02 = vr02 + sign_n * fac * vn0
                            vr12 = vr12 + sign_n * fac * vn1
                            vr22 = vr22 + sign_n * fac * vn2

                        vw_p = jnp.float32(2.0) * (
                            y * vr02 + z * vr10 + x * vr21 - z * vr01 - x * vr12 - y * vr20
                        )
                        vx_p = jnp.float32(2.0) * (
                            y * vr01
                            + z * vr02
                            + y * vr10
                            - jnp.float32(2.0) * x * vr11
                            - w * vr12
                            + z * vr20
                            + w * vr21
                            - jnp.float32(2.0) * x * vr22
                        )
                        vy_p = jnp.float32(2.0) * (
                            jnp.float32(-2.0) * y * vr00
                            + x * vr01
                            + w * vr02
                            + x * vr10
                            + z * vr12
                            - w * vr20
                            + z * vr21
                            - jnp.float32(2.0) * y * vr22
                        )
                        vz_p = jnp.float32(2.0) * (
                            jnp.float32(-2.0) * z * vr00
                            - w * vr01
                            + x * vr02
                            + w * vr10
                            - jnp.float32(2.0) * z * vr11
                            + y * vr12
                            + x * vr20
                            + y * vr21
                        )
                        dot_p = vw_p * w + vx_p * x + vy_p * y + vz_p * z
                        gq0_p = (vw_p - dot_p * w) * q_inv
                        gq1_p = (vx_p - dot_p * x) * q_inv
                        gq2_p = (vy_p - dot_p * y) * q_inv
                        gq3_p = (vz_p - dot_p * z) * q_inv

                        pack_vecs = [
                            gm0_p,
                            gm1_p,
                            gm2_p,
                            gq0_p,
                            gq1_p,
                            gq2_p,
                            gq3_p,
                            gs0_p,
                            gs1_p,
                            gs2_p,
                            gop_p,
                            *col_grad_vecs,
                        ]
                        mgpu_warp_reduce_store_pack(
                            s_grad_ref, k, chunk_sz, pack_vecs, active_mask=hit
                        )

                        return (T_b, tuple(buf_list), bn0_n, bn1_n, bn2_n, any_c | any_hit)

                    return lax.cond(any_hit, _do_hit, lambda _: st, None)

                init_st = (T, buf, bn0, bn1, bn2, jnp.bool_(False))
                T_n, buf_n, bn0_n, bn1_n, bn2_n, chunk_any = lax.fori_loop(
                    0, chunk_sz, inner, init_st
                )

                def _flush(_):
                    mgpu_flush_smem_atomics(
                        s_idx_ref,
                        s_grad_ref,
                        chunk_sz=chunk_sz,
                        flush_specs=flush_specs,
                        grad_warps=4,
                    )
                    return None

                lax.cond(chunk_any, _flush, lambda _: None, None)
                return (base_step - jnp.int32(chunk_sz), T_n, buf_n, bn0_n, bn1_n, bn2_n)

            lax.while_loop(cond, body, (block_max_last, T_final, buf0, bn_init, bn_init, bn_init))

    n_attr = len(
        bwd_fields_count := [0]
        * (
            11
            + (
                len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
                if prefetch_col
                else 0
            )
        )
    )
    n_grad = 11 + (
        len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
        if batch_col
        else 0
    )
    del bwd_fields_count
    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(total_tiles, subs_per_tile),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=(
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            plgpu.SMEM((4 * n_grad * chunk_sz,), jnp.float32),
        ),
    )(
        m_1d,
        q_1d,
        s_1d,
        col_1d,
        opa_1d,
        ro_1d,
        rd_1d,
        rv_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        ft_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        *zero_bufs,
    )
    gm, gq, gs, gcol, gop = res[:5]
    gbg = res[5] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    if compute_ray_grad:
        return gm, gq, gs, gcol, gop, gbg, None, None
    return gm, gq, gs, gcol, gop, gbg, jnp.zeros_like(ro_1d), jnp.zeros_like(rd_1d)


def _backward_eval3d_ray_grads_pallas(
    m_1d: Array,
    q_1d: Array,
    s_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    *,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
) -> tuple[Array, Array]:
    """Dedicated Pallas kernel for Eval3D camera/ray gradients (DCE'd when unused)."""
    if n_isects == 0:
        return jnp.zeros_like(ro_1d), jnp.zeros_like(rd_1d)

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, ((n_pix + 127) // 128) * 128)
    chunk_sz = _BWD_CHUNK_EVAL3D
    prefetch_col = cdim <= 8
    ro_sz = int(ro_1d.size)
    rd_sz = int(rd_1d.size)
    zero_bufs = (
        mgpu_zero_buffers([ro_sz, rd_sz])
        if pinhole_inline
        else [
            jnp.zeros((ro_sz,), dtype=jnp.float32),
            jnp.zeros((rd_sz,), dtype=jnp.float32),
        ]
    )
    n_ro = 17

    def kernel(*k_args):
        (
            m_ref,
            q_ref,
            s_ref,
            col_ref,
            opa_ref,
            ro_ref,
            rd_ref,
            rv_ref,
            off_ref,
            fid_ref,
            bg_ref,
            msk_ref,
            ft_ref,
            ll_ref,
            vrgb_ref,
            va_ref,
            vnor_ref,
        ) = k_args[:n_ro]
        g_ro_ref, g_rd_ref = k_args[n_ro + 2 : n_ro + 4]
        s_idx_ref, s_attr_ref = k_args[n_ro + 4 :]

        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        b_idx = img_id // jnp.int32(C)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        idx_flat = mgpu_arange(vec_n, jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        tile_ly = sub_y * jnp.int32(sub_h) + ly
        tile_lx = sub_x * jnp.int32(sub_w) + lx
        ys = ty * jnp.int32(tile_size) + tile_ly
        xs = tx * jnp.int32(tile_size) + tile_lx
        in_img = (
            (idx_flat < jnp.int32(n_pix))
            & (tile_ly < jnp.int32(tile_size))
            & (tile_lx < jnp.int32(tile_size))
            & (ys < jnp.int32(height))
            & (xs < jnp.int32(width))
        )
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs

        ro0, ro1, ro2, rd0, rd1, rd2, r_ok = _load_rays(
            ro_ref, rd_ref, rv_ref, img_id, xs, ys, pix_idx, in_img, pinhole_inline
        )

        start = off_ref[tile_global]
        my_last = mgpu_load(ll_ref, pix_idx, mask=r_ok, other=jnp.int32(-1))
        if has_mask:
            msk_ok = mgpu_load(msk_ref, tile_global, upcast_i8_to_i32=True) != jnp.int32(0)
            my_last = lax.cond(
                msk_ok,
                lambda x: x,
                lambda _: mgpu_full(vec_n, jnp.int32(-1), jnp.int32),
                my_last,
            )
        T_final = mgpu_load(ft_ref, pix_idx, mask=in_img, other=jnp.float32(1.0))
        v_a = mgpu_load(va_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
        vr = tuple(
            mgpu_load(
                vrgb_ref,
                pix_idx * jnp.int32(cdim) + jnp.int32(c),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            for c in range(cdim)
        )
        z1d = mgpu_zeros(vec_n, jnp.float32)
        if return_normals:
            vn0 = mgpu_load(vnor_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
            vn1 = mgpu_load(
                vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), mask=in_img, other=jnp.float32(0.0)
            )
            vn2 = mgpu_load(
                vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), mask=in_img, other=jnp.float32(0.0)
            )
            bn_init = z1d
        else:
            vn0 = vn1 = vn2 = jnp.float32(0.0)
            bn_init = jnp.float32(0.0)

        bg_dot = z1d
        if has_bg:
            for c in range(cdim):
                bg_c = bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
                bg_dot = bg_dot + bg_c * vr[c]
        tf_vabg = T_final * (v_a - bg_dot) if has_bg else T_final * v_a

        bwd_fields: list[tuple[bool, object, int, int, float]] = [
            (True, m_ref, 3, 0, 0.0),
            (True, m_ref, 3, 1, 0.0),
            (True, m_ref, 3, 2, 0.0),
            (True, q_ref, 4, 0, 1.0),
            (True, q_ref, 4, 1, 0.0),
            (True, q_ref, 4, 2, 0.0),
            (True, q_ref, 4, 3, 0.0),
            (True, s_ref, 3, 0, 1.0),
            (True, s_ref, 3, 1, 1.0),
            (True, s_ref, 3, 2, 1.0),
            (False, opa_ref, 1, 0, 0.0),
        ]
        col_row: list[int] = []
        if prefetch_col:
            for c in range(cdim):
                if not (use_hit_distance and c == cdim - 1):
                    col_row.append(len(bwd_fields))
                    bwd_fields.append((False, col_ref, cdim, c, 0.0))
                else:
                    col_row.append(-1)

        block_max_last = jnp.max(my_last)
        buf0 = tuple(z1d for _ in range(cdim))
        last_isect = max(n_isects - 1, 0)

        def cond(carry):
            return carry[0] >= jnp.int32(0)

        def body(carry):
            base_step, T, buf, bn0, bn1, bn2, gro_a0, gro_a1, gro_a2, grd_a0, grd_a1, grd_a2 = carry
            mgpu_prefetch_chunk_to_smem(
                fid_ref,
                s_idx_ref,
                s_attr_ref,
                base_step=base_step,
                start=start,
                end_or_last=jnp.int32(last_isect),
                chunk_sz=chunk_sz,
                reverse=True,
                field_specs=bwd_fields,
                s_grad=None,
                n_grad_rows=0,
                grad_warps=4,
                b_offset=b_idx * jnp.int32(N),
                mod_n_gauss=N,
            )

            def inner(k, st):
                T_s, buf_s, bn0_s, bn1_s, bn2_s, roa0, roa1, roa2, rda0, rda1, rda2 = st
                step = base_step - jnp.int32(k)
                k_i32 = jnp.int32(k)
                flat_g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
                fg = jnp.maximum(flat_g, jnp.int32(0))

                qw = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                qx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                qy = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                qz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                _, _, _, _, _, r00, r01, r02, r10, r11, r12, r20, r21, r22 = _quat_to_rot(
                    qw, qx, qy, qz
                )
                s0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                s1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)
                s2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                is0 = jnp.float32(1.0) / jnp.maximum(s0, jnp.float32(1e-8))
                is1 = jnp.float32(1.0) / jnp.maximum(s1, jnp.float32(1e-8))
                is2 = jnp.float32(1.0) / jnp.maximum(s2, jnp.float32(1e-8))
                rs00, rs10, rs20 = r00 * is0, r10 * is0, r20 * is0
                rs01, rs11, rs21 = r01 * is1, r11 * is1, r21 * is1
                rs02, rs12, rs22 = r02 * is2, r12 * is2, r22 * is2

                mx = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                mz = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                d0 = ro0 - mx
                d1 = ro1 - my
                d2_v = ro2 - mz

                gro0 = rs00 * d0 + rs10 * d1 + rs20 * d2_v
                gro1 = rs01 * d0 + rs11 * d1 + rs21 * d2_v
                gro2 = rs02 * d0 + rs12 * d1 + rs22 * d2_v
                grd_r0 = rs00 * rd0 + rs10 * rd1 + rs20 * rd2
                grd_r1 = rs01 * rd0 + rs11 * rd1 + rs21 * rd2
                grd_r2 = rs02 * rd0 + rs12 * rd1 + rs22 * rd2
                grd_inv = lax.rsqrt(
                    jnp.maximum(
                        grd_r0 * grd_r0 + grd_r1 * grd_r1 + grd_r2 * grd_r2, jnp.float32(1e-16)
                    )
                )
                grd0 = grd_r0 * grd_inv
                grd1 = grd_r1 * grd_inv
                grd2 = grd_r2 * grd_inv
                t_hit = jnp.float32(0.0) - (grd0 * gro0 + grd1 * gro1 + grd2 * gro2)

                cx = grd1 * gro2 - grd2 * gro1
                cy = grd2 * gro0 - grd0 * gro2
                cz = grd0 * gro1 - grd1 * gro0
                dist2 = cx * cx + cy * cy + cz * cz
                vis = jnp.exp2(jnp.float32(_NEG_HALF_LOG2E) * dist2)
                op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                raw_alpha = op * vis
                alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                hit = (
                    (flat_g >= jnp.int32(0))
                    & r_ok
                    & (step <= my_last)
                    & (t_hit >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                any_hit = mgpu_any_cta(hit)

                def _do_hit(_):
                    ra = jnp.float32(1.0) / jnp.maximum(
                        jnp.float32(MIN_ONE_MINUS_ALPHA), jnp.float32(1.0) - alpha
                    )
                    T_b = jnp.where(hit, T_s * ra, T_s)
                    fac = jnp.where(hit, alpha * T_b, jnp.float32(0.0))
                    va_term = tf_vabg * ra
                    base_c = fg * jnp.int32(cdim)
                    buf_list = []
                    hv0 = hv1 = hv2 = hd = z1d
                    for c in range(cdim):
                        if use_hit_distance and c == cdim - 1:
                            hv0 = s0 * grd0 * t_hit
                            hv1 = s1 * grd1 * t_hit
                            hv2 = s2 * grd2 * t_hit
                            hd = jnp.sqrt(hv0 * hv0 + hv1 * hv1 + hv2 * hv2)
                            va_term = va_term + (hd * T_b - buf_s[c] * ra) * vr[c]
                            buf_list.append(buf_s[c] + hd * fac)
                        else:
                            col_c = (
                                mgpu_smem_load_scalar(
                                    s_attr_ref, jnp.int32(col_row[c] * chunk_sz) + k_i32
                                )
                                if prefetch_col
                                else col_ref[base_c + jnp.int32(c)]
                            )
                            va_term = va_term + (col_c * T_b - buf_s[c] * ra) * vr[c]
                            buf_list.append(buf_s[c] + col_c * fac)

                    if return_normals:
                        n_dot = r02 * rd0 + r12 * rd1 + r22 * rd2
                        sign_n = jnp.where(
                            n_dot > jnp.float32(0.0), jnp.float32(-1.0), jnp.float32(1.0)
                        )
                        nv0 = sign_n * r02
                        nv1 = sign_n * r12
                        nv2 = sign_n * r22
                        va_term = (
                            va_term
                            + (nv0 * T_b - bn0_s * ra) * vn0
                            + (nv1 * T_b - bn1_s * ra) * vn1
                            + (nv2 * T_b - bn2_s * ra) * vn2
                        )
                        bn0_n = bn0_s + nv0 * fac
                        bn1_n = bn1_s + nv1 * fac
                        bn2_n = bn2_s + nv2 * fac
                    else:
                        bn0_n, bn1_n, bn2_n = bn0_s, bn1_s, bn2_s

                    unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                    va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                    v_d2 = jnp.float32(-0.5) * raw_alpha * va_m
                    vcx = jnp.float32(2.0) * v_d2 * cx
                    vcy = jnp.float32(2.0) * v_d2 * cy
                    vcz = jnp.float32(2.0) * v_d2 * cz
                    v_grd0 = gro1 * vcz - gro2 * vcy
                    v_grd1 = gro2 * vcx - gro0 * vcz
                    v_grd2 = gro0 * vcy - gro1 * vcx
                    v_gro0 = vcy * grd2 - vcz * grd1
                    v_gro1 = vcz * grd0 - vcx * grd2
                    v_gro2 = vcx * grd1 - vcy * grd0

                    if use_hit_distance:
                        v_hd = fac * vr[cdim - 1]
                        hd_ok = hd > jnp.float32(1e-12)
                        inv_hd = jnp.where(
                            hd_ok,
                            v_hd / jnp.where(hd_ok, hd, jnp.float32(1.0)),
                            jnp.float32(0.0),
                        )
                        vhv0 = hv0 * inv_hd
                        vhv1 = hv1 * inv_hd
                        vhv2 = hv2 * inv_hd
                        v_grd0 = v_grd0 + vhv0 * s0 * t_hit
                        v_grd1 = v_grd1 + vhv1 * s1 * t_hit
                        v_grd2 = v_grd2 + vhv2 * s2 * t_hit
                        v_thit = vhv0 * s0 * grd0 + vhv1 * s1 * grd1 + vhv2 * s2 * grd2
                        v_grd0 = v_grd0 - v_thit * gro0
                        v_grd1 = v_grd1 - v_thit * gro1
                        v_grd2 = v_grd2 - v_thit * gro2
                        v_gro0 = v_gro0 - v_thit * grd0
                        v_gro1 = v_gro1 - v_thit * grd1
                        v_gro2 = v_gro2 - v_thit * grd2

                    dot_vg = v_grd0 * grd0 + v_grd1 * grd1 + v_grd2 * grd2
                    v_grdr0 = (v_grd0 - dot_vg * grd0) * grd_inv
                    v_grdr1 = (v_grd1 - dot_vg * grd1) * grd_inv
                    v_grdr2 = (v_grd2 - dot_vg * grd2) * grd_inv

                    vrtr0 = v_grdr0 * is0
                    vrtr1 = v_grdr1 * is1
                    vrtr2 = v_grdr2 * is2
                    vrtd0 = v_gro0 * is0
                    vrtd1 = v_gro1 * is1
                    vrtd2 = v_gro2 * is2

                    gro_p0 = jnp.where(
                        hit, r00 * vrtd0 + r01 * vrtd1 + r02 * vrtd2, jnp.float32(0.0)
                    )
                    gro_p1 = jnp.where(
                        hit, r10 * vrtd0 + r11 * vrtd1 + r12 * vrtd2, jnp.float32(0.0)
                    )
                    gro_p2 = jnp.where(
                        hit, r20 * vrtd0 + r21 * vrtd1 + r22 * vrtd2, jnp.float32(0.0)
                    )
                    grd_p0 = jnp.where(
                        hit, r00 * vrtr0 + r01 * vrtr1 + r02 * vrtr2, jnp.float32(0.0)
                    )
                    grd_p1 = jnp.where(
                        hit, r10 * vrtr0 + r11 * vrtr1 + r12 * vrtr2, jnp.float32(0.0)
                    )
                    grd_p2 = jnp.where(
                        hit, r20 * vrtr0 + r21 * vrtr1 + r22 * vrtr2, jnp.float32(0.0)
                    )

                    return (
                        T_b,
                        tuple(buf_list),
                        bn0_n,
                        bn1_n,
                        bn2_n,
                        roa0 + gro_p0,
                        roa1 + gro_p1,
                        roa2 + gro_p2,
                        rda0 + grd_p0,
                        rda1 + grd_p1,
                        rda2 + grd_p2,
                    )

                return lax.cond(any_hit, _do_hit, lambda _: st, None)

            T_n, buf_n, bn0_n, bn1_n, bn2_n, ra0, ra1, ra2, da0, da1, da2 = lax.fori_loop(
                0,
                chunk_sz,
                inner,
                (T, buf, bn0, bn1, bn2, gro_a0, gro_a1, gro_a2, grd_a0, grd_a1, grd_a2),
            )
            return (
                base_step - jnp.int32(chunk_sz),
                T_n,
                buf_n,
                bn0_n,
                bn1_n,
                bn2_n,
                ra0,
                ra1,
                ra2,
                da0,
                da1,
                da2,
            )

        out_carry = lax.while_loop(
            cond,
            body,
            (
                block_max_last,
                T_final,
                buf0,
                bn_init,
                bn_init,
                bn_init,
                z1d,
                z1d,
                z1d,
                z1d,
                z1d,
                z1d,
            ),
        )
        gro_acc0, gro_acc1, gro_acc2, grd_acc0, grd_acc1, grd_acc2 = out_carry[6:12]
        valid_out = in_img & r_ok
        if pinhole_inline:
            cb = img_id * jnp.int32(16)
            inv_fx_c = ro_ref[cb + jnp.int32(12)]
            inv_fy_c = ro_ref[cb + jnp.int32(13)]
            cx_c = ro_ref[cb + jnp.int32(14)]
            cy_c = ro_ref[cb + jnp.int32(15)]
            dx_p = xs.astype(jnp.float32) + jnp.float32(0.5) - cx_c
            dy_p = ys.astype(jnp.float32) + jnp.float32(0.5) - cy_c
            u0 = dx_p * inv_fx_c
            u1 = dy_p * inv_fy_c
            inv_d = lax.rsqrt(u0 * u0 + u1 * u1 + jnp.float32(1.0))
            dc0 = u0 * inv_d
            dc1 = u1 * inv_d
            dc2 = inv_d
            cr0_c = ro_ref[cb + jnp.int32(3)]
            cr1_c = ro_ref[cb + jnp.int32(4)]
            cr2_c = ro_ref[cb + jnp.int32(5)]
            cr3_c = ro_ref[cb + jnp.int32(6)]
            cr4_c = ro_ref[cb + jnp.int32(7)]
            cr5_c = ro_ref[cb + jnp.int32(8)]
            cr6_c = ro_ref[cb + jnp.int32(9)]
            cr7_c = ro_ref[cb + jnp.int32(10)]
            cr8_c = ro_ref[cb + jnp.int32(11)]
            g_dc0 = cr0_c * grd_acc0 + cr3_c * grd_acc1 + cr6_c * grd_acc2
            g_dc1 = cr1_c * grd_acc0 + cr4_c * grd_acc1 + cr7_c * grd_acc2
            g_dc2 = cr2_c * grd_acc0 + cr5_c * grd_acc1 + cr8_c * grd_acc2
            dot_gdc = g_dc0 * dc0 + g_dc1 * dc1 + g_dc2 * dc2
            g_u0 = (g_dc0 - dot_gdc * dc0) * inv_d
            g_u1 = (g_dc1 - dot_gdc * dc1) * inv_d
            gp_vals = (
                gro_acc0,
                gro_acc1,
                gro_acc2,
                grd_acc0 * dc0,
                grd_acc0 * dc1,
                grd_acc0 * dc2,
                grd_acc1 * dc0,
                grd_acc1 * dc1,
                grd_acc1 * dc2,
                grd_acc2 * dc0,
                grd_acc2 * dc1,
                grd_acc2 * dc2,
                g_u0 * dx_p,
                g_u1 * dy_p,
                jnp.float32(-1.0) * g_u0 * inv_fx_c,
                jnp.float32(-1.0) * g_u1 * inv_fy_c,
            )
            for idx_p, gv in enumerate(gp_vals):
                s_val = jnp.sum(jnp.where(valid_out, gv, jnp.float32(0.0)))
                mgpu_atomic_add(
                    g_ro_ref, cb + jnp.int32(idx_p), s_val, mask=(s_val != jnp.float32(0.0))
                )
        else:
            mgpu_store(
                g_ro_ref, pix_idx * jnp.int32(3), jnp.where(valid_out, gro_acc0, z1d), mask=in_img
            )
            mgpu_store(
                g_ro_ref,
                pix_idx * jnp.int32(3) + jnp.int32(1),
                jnp.where(valid_out, gro_acc1, z1d),
                mask=in_img,
            )
            mgpu_store(
                g_ro_ref,
                pix_idx * jnp.int32(3) + jnp.int32(2),
                jnp.where(valid_out, gro_acc2, z1d),
                mask=in_img,
            )
            mgpu_store(
                g_rd_ref, pix_idx * jnp.int32(3), jnp.where(valid_out, grd_acc0, z1d), mask=in_img
            )
            mgpu_store(
                g_rd_ref,
                pix_idx * jnp.int32(3) + jnp.int32(1),
                jnp.where(valid_out, grd_acc1, z1d),
                mask=in_img,
            )
            mgpu_store(
                g_rd_ref,
                pix_idx * jnp.int32(3) + jnp.int32(2),
                jnp.where(valid_out, grd_acc2, z1d),
                mask=in_img,
            )

    n_attr = 11 + (
        len([x for x in range(cdim) if not (use_hit_distance and x == cdim - 1)])
        if prefetch_col
        else 0
    )
    res_rg = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((ro_sz,), jnp.float32),
            jax.ShapeDtypeStruct((rd_sz,), jnp.float32),
        ),
        grid=(total_tiles, subs_per_tile),
        input_output_aliases={n_ro: 0, n_ro + 1: 1},
        scratch_types=(
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
    )(
        m_1d,
        q_1d,
        s_1d,
        col_1d,
        opa_1d,
        ro_1d,
        rd_1d,
        rv_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        ft_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        *zero_bufs,
    )
    return res_rg[0], res_rg[1]


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=(13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30),
)
@vary_outputs
def _eval3d_pallas_op(
    m_bn,
    q_bn,
    s_bn,
    col_in,
    opa_in,
    bg,
    ro_a,
    rd_a,
    rv_a,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    B: int,
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    has_pair_count: bool,
    compute_ray_grad: bool,
):
    del compute_ray_grad
    fwd_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals)
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, False)
    if use_aos:
        packed_fwd, _ = _pack_aos_eval3d_pallas(
            m_bn.reshape(-1),
            q_bn.reshape(-1),
            s_bn.reshape(-1),
            col_in.reshape(-1),
            opa_in.reshape(-1),
            ro_a,
            bn_count=B * N,
            in_count=n_imgs * N,
            C=C,
            N=N,
            cdim=cdim,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            pinhole_inline=pinhole_inline,
            save_bwd_state=False,
            fwd_stride=fwd_stride,
        )
    else:
        packed_fwd = jnp.zeros((1,), dtype=jnp.float32)
    total_tiles = n_imgs * tw * th
    use_lpt_fwd = (
        tile_size == 16
        and cdim <= 4
        and 4096 <= total_tiles <= 32768
        and n_isects >= total_tiles * 64
    )
    tile_order_1d = (
        mgpu_build_tile_order_lpt(
            off_a,
            pc_a,
            n_imgs=n_imgs,
            th=th,
            tw=tw,
            n_isects=n_isects,
            has_pair_count=has_pair_count,
        )
        if use_lpt_fwd
        else None
    )
    rgb, alpha, rnor, _, last_local, cnt = _forward_eval3d_pallas(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        n_imgs=n_imgs,
        C=C,
        N=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
        has_pair_count=has_pair_count,
        save_bwd_state=False,
        packed_fwd_1d=packed_fwd,
        use_aos=use_aos,
        fwd_stride=fwd_stride,
        tile_order_1d=tile_order_1d,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    )


def _eval3d_pallas_fwd(
    m_bn,
    q_bn,
    s_bn,
    col_in,
    opa_in,
    bg,
    ro_a,
    rd_a,
    rv_a,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    pinhole_inline,
    has_pair_count,
    compute_ray_grad,
):
    m_bn = m_bn.value
    q_bn = q_bn.value
    s_bn = s_bn.value
    col_in = col_in.value
    opa_in = opa_in.value
    bg = bg.value
    ro_a = ro_a.value
    rd_a = rd_a.value
    rv_a = rv_a.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    fwd_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals)
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, True)
    placeholder = jnp.zeros((1,), dtype=jnp.float32)
    if use_aos:
        packed_fwd, packed_bwd = _pack_aos_eval3d_pallas(
            m_bn.reshape(-1),
            q_bn.reshape(-1),
            s_bn.reshape(-1),
            col_in.reshape(-1),
            opa_in.reshape(-1),
            ro_a,
            bn_count=B * N,
            in_count=n_imgs * N,
            C=C,
            N=N,
            cdim=cdim,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            pinhole_inline=pinhole_inline,
            save_bwd_state=True,
            fwd_stride=fwd_stride,
        )
    else:
        packed_fwd = placeholder
        packed_bwd = placeholder
    total_tiles = n_imgs * tw * th
    use_lpt = (
        tile_size == 16
        and cdim <= 4
        and 256 <= total_tiles <= 32768
        and n_isects >= total_tiles * 64
    )
    tile_order_1d = (
        mgpu_build_tile_order_lpt(
            off_a,
            pc_a,
            n_imgs=n_imgs,
            th=th,
            tw=tw,
            n_isects=n_isects,
            has_pair_count=has_pair_count,
        )
        if use_lpt
        else None
    )
    i32_dummy = jnp.zeros((1,), dtype=jnp.int32)
    to_res = tile_order_1d if tile_order_1d is not None else i32_dummy
    split_max_ckpts = _bwd_split_max_ckpts(
        tile_size, cdim, use_aos, pinhole_inline, compute_ray_grad, n_isects
    )
    fwd_out = _forward_eval3d_pallas(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        n_imgs=n_imgs,
        C=C,
        N=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
        has_pair_count=has_pair_count,
        save_bwd_state=True,
        packed_fwd_1d=packed_fwd,
        use_aos=use_aos,
        fwd_stride=fwd_stride,
        tile_order_1d=tile_order_1d if total_tiles >= 4096 else None,
        split_max_ckpts=split_max_ckpts,
        split_stride=_BWD_SPLIT_STRIDE,
    )
    rgb, alpha, rnor, final_t, last_local, cnt = fwd_out[:6]
    if split_max_ckpts > 0:
        ckpt_cnt, ckpt_meta, ckpt_buf, tile_lseg = fwd_out[6:10]
        split_res = (
            rgb,
            rnor if return_normals else placeholder,
            ckpt_cnt,
            ckpt_meta,
            ckpt_buf,
            tile_lseg,
        )
    else:
        split_res = (placeholder, placeholder, i32_dummy, i32_dummy, placeholder, i32_dummy)
    saved_m = placeholder if use_aos else m_bn
    saved_q = placeholder if use_aos else q_bn
    saved_s = placeholder if use_aos else s_bn
    saved_col = placeholder if use_aos else col_in
    saved_opa = placeholder if use_aos else opa_in
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3) if return_normals else rnor,
        last_local,
        cnt,
    ), (
        saved_m,
        saved_q,
        saved_s,
        saved_col,
        saved_opa,
        packed_fwd,
        packed_bwd,
        bg,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        to_res,
        *split_res,
    )


def _eval3d_pallas_bwd(
    B,
    n_imgs,
    C,
    N,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    use_hit_distance,
    return_normals,
    pinhole_inline,
    has_pair_count,
    compute_ray_grad,
    res,
    cotangents,
):
    del has_pair_count
    (
        m_bn,
        q_bn,
        s_bn,
        col_in,
        opa_in,
        packed_fwd,
        packed_bwd,
        bg,
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        to_v,
    ) = res[:17]
    split_res = res[17:23]
    total_tiles = n_imgs * tw * th
    use_lpt = (
        tile_size == 16
        and cdim <= 4
        and 256 <= total_tiles <= 32768
        and n_isects >= total_tiles * 64
    )
    v_rgb, v_alpha, v_rnor, _, _ = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    has_normal_grad = return_normals and (not isinstance(v_rnor, SymZero))
    fused_ok = tile_size in (8, 16) and cdim <= 4
    n_pix = n_imgs * height * width
    v_rgb_f = (
        jnp.zeros((n_pix * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_f = (
        jnp.zeros((1 if fused_ok else n_pix,), dtype=jnp.float32)
        if not has_alpha_grad
        else v_alpha.astype(jnp.float32).reshape(-1)
    )
    v_rnor_f = (
        jnp.zeros((1 if (fused_ok or not return_normals) else n_pix * 3,), dtype=jnp.float32)
        if not has_normal_grad
        else v_rnor.astype(jnp.float32).reshape(-1)
    )
    fwd_stride = _eval3d_fwd_stride(cdim, use_hit_distance, return_normals)
    use_aos = _should_use_aos_eval3d(tile_size, cdim, B * N, n_imgs * N, n_isects, True)
    split_max_ckpts = _bwd_split_max_ckpts(
        tile_size, cdim, use_aos, pinhole_inline, compute_ray_grad, n_isects
    )
    gm, gq, gs, gcol, gop, gbg, g_ro, g_rd = _backward_eval3d_pallas(
        m_bn.reshape(-1),
        q_bn.reshape(-1),
        s_bn.reshape(-1),
        col_in.reshape(-1),
        opa_in.reshape(-1),
        ro_a,
        rd_a,
        rv_a,
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb_f,
        v_alpha_f,
        v_rnor_f,
        B=B,
        n_imgs=n_imgs,
        C=C,
        N=N,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        use_hit_distance=use_hit_distance,
        return_normals=return_normals,
        pinhole_inline=pinhole_inline,
        packed_fwd_1d=packed_fwd if use_aos else None,
        packed_bwd_1d=packed_bwd if use_aos else None,
        fwd_stride=fwd_stride,
        compute_ray_grad=compute_ray_grad,
        has_alpha_grad=has_alpha_grad,
        has_normal_grad=has_normal_grad,
        tile_order_1d=to_v if use_lpt else None,
        split_state=split_res if split_max_ckpts > 0 else None,
        split_max_ckpts=split_max_ckpts,
        split_stride=_BWD_SPLIT_STRIDE,
    )
    if compute_ray_grad and g_ro is None:
        g_ro, g_rd = _backward_eval3d_ray_grads_pallas(
            m_bn.reshape(-1),
            q_bn.reshape(-1),
            s_bn.reshape(-1),
            col_in.reshape(-1),
            opa_in.reshape(-1),
            ro_a,
            rd_a,
            rv_a,
            off_a,
            fid_a,
            bg,
            msk_a,
            final_t,
            last_local,
            v_rgb_f,
            v_alpha_f,
            v_rnor_f,
            n_imgs=n_imgs,
            C=C,
            N=N,
            width=width,
            height=height,
            tile_size=tile_size,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            use_hit_distance=use_hit_distance,
            return_normals=return_normals,
            pinhole_inline=pinhole_inline,
        )
    assert g_ro is not None and g_rd is not None
    return (
        gm[: B * N * 3].reshape(B, N, 3),
        gq[: B * N * 4].reshape(B, N, 4),
        gs[: B * N * 3].reshape(B, N, 3),
        gcol[: n_imgs * N * cdim].reshape(n_imgs * N, cdim),
        gop[: n_imgs * N],
        gbg if has_bg else jnp.zeros_like(bg),
        g_ro,
        g_rd,
        None,
        None,
        None,
        None,
        None,
    )


_eval3d_pallas_op.defvjp(
    vma_fwd(_eval3d_pallas_fwd), vma_bwd(_eval3d_pallas_bwd), symbolic_zeros=True
)


def rasterize_eval3d_pallas(
    means: Array,
    quats: Array,
    scales: Array,
    colors: Array,
    opacities: Array,
    ray_o: Array | None,
    ray_d: Array | None,
    ray_valid: Array | None,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    use_hit_distance: bool = False,
    return_normals: bool = False,
    return_sample_counts: bool = False,
    return_last_ids: bool = True,
    pinhole_cam: Array | None = None,
    *,
    pair_count: Array | None = None,
    compute_ray_grad: bool = False,
) -> tuple[Array, Array, Array | None, Array | None, Array | None]:
    """Pallas Mosaic GPU Eval3D ray-Gaussian rasterizer with exact custom_vjp."""
    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(isect_offsets.shape[-3])
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = B * C
    D = int(colors.shape[-1])
    n_isects = int(flatten_ids.shape[0])
    out_shape = (*batch_shape, C, image_height, image_width)
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        return (
            jnp.zeros((*out_shape, D), dtype=jnp.float32),
            jnp.zeros((*out_shape, 1), dtype=jnp.float32),
            jnp.zeros((*out_shape, 3), dtype=jnp.float32) if return_normals else None,
            jnp.zeros((n_imgs * image_height * image_width,), dtype=jnp.int32)
            if return_last_ids
            else None,
            jnp.zeros(out_shape, dtype=jnp.int32) if return_sample_counts else None,
        )

    means_bn = means.astype(jnp.float32).reshape(B, N, 3)
    quats_bn = quats.astype(jnp.float32).reshape(B, N, 4)
    scales_bn = scales.astype(jnp.float32).reshape(B, N, 3)
    colors_in = colors.astype(jnp.float32).reshape(n_imgs * N, D)
    opas_in = opacities.astype(jnp.float32).reshape(n_imgs * N)
    pinhole_inline = pinhole_cam is not None
    if pinhole_inline:
        ro_raw = pinhole_cam.astype(jnp.float32).reshape(-1)
        ro_1d = ro_raw if compute_ray_grad else jax.lax.stop_gradient(ro_raw)
        rd_1d = jnp.zeros((1,), dtype=jnp.float32)
        rv_1d = jnp.zeros((1,), dtype=jnp.int8)
    else:
        assert ray_o is not None and ray_d is not None and ray_valid is not None
        ro_raw = (
            jnp.broadcast_to(ray_o, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
        rd_raw = (
            jnp.broadcast_to(ray_d, (n_imgs, image_height, image_width, 3))
            .astype(jnp.float32)
            .reshape(-1)
        )
        ro_1d = ro_raw if compute_ray_grad else jax.lax.stop_gradient(ro_raw)
        rd_1d = rd_raw if compute_ray_grad else jax.lax.stop_gradient(rd_raw)
        rv_1d = jax.lax.stop_gradient(
            jnp.broadcast_to(ray_valid, (n_imgs, image_height, image_width))
            .astype(jnp.int8)
            .reshape(-1)
        )
    offsets_1d = isect_offsets.astype(jnp.int32).reshape(-1)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else _normalize_backgrounds(backgrounds, (*batch_shape, C), n_imgs, D, jnp.float32).reshape(
            -1
        )
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, (*batch_shape, C), n_imgs, TH, TW, jnp.int8).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    rgb, alpha, rnor, last_local, cnt = _eval3d_pallas_op(
        means_bn,
        quats_bn,
        scales_bn,
        colors_in,
        opas_in,
        bg_arg,
        ro_1d,
        rd_1d,
        rv_1d,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        B,
        n_imgs,
        C,
        N,
        image_width,
        image_height,
        tile_size,
        TW,
        TH,
        n_isects,
        D,
        has_bg,
        has_mask,
        use_hit_distance,
        return_normals,
        pinhole_inline,
        has_pc,
        bool(compute_ray_grad),
    )
    out_shape = (*batch_shape, C, image_height, image_width)
    return (
        rgb.reshape(*out_shape, D),
        alpha.reshape(*out_shape, 1),
        last_local.reshape(*out_shape) if return_last_ids else None,
        cnt.reshape(*out_shape) if return_sample_counts else None,
        rnor.reshape(*out_shape, 3) if return_normals else None,
    )


__all__ = ["rasterize_eval3d_pallas"]
