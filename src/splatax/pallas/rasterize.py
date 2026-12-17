# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU 3DGS tile-sorted forward & analytical backward rasterizer."""

from __future__ import annotations

import contextlib
import functools
import math
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.pallas import align_to, cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, math as math_d, memref as memref_d, scf

from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    SH_C0,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import _fixed_order_sum, _normalize_backgrounds, _normalize_tile_masks
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _emit_atomic_add_elem,
    _emit_atomic_add_v2_f32,
    _extract_splat,
    _inline_ptx,
    _is_blackwell,
    _mlir_butterfly_warp_sums,
    _mlir_flush_chunk_grads_packed,
    _mlir_splitk_dispatch_bwd,
    _mlir_splitk_load_planes,
    _mlir_splitk_store_planes,
    _mlir_warp_reduce_store_packed,
    _ptx_abs,
    _ptx_bar_red_or_cta,
    _ptx_brev,
    _ptx_clz,
    _ptx_cp_async_16_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ex2_approx,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v2_i32,
    _ptx_ld_global_v4_f32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v2_f32,
    _ptx_ld_shared_v4_f32,
    _ptx_lg2_approx,
    _ptx_rcp_approx,
    _ptx_redux_max_s32,
    _ptx_shfl_idx_i32,
    _ptx_sqrt_approx,
    _ptx_st_global_v2_i32,
    _ptx_st_global_v4_f32,
    _ptx_st_global_v8_f32,
    _ptx_st_shared_f32,
    _ptx_st_shared_i32,
    _ptx_st_shared_v4_f32,
    _ptx_vote_any,
    _ptx_vote_ballot,
    _shfl_bfly,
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
    mgpu_zero_buffers_warp32,
    mgpu_zeros,
)
from ._mlir_math import (
    _mlir_warp_sum_f32,
    _subtile_shape,
)
from ._vma import vary_outputs, vma_bwd, vma_fwd
from .sh import _mlir_view_sh_bases

_NEG_LOG2E: float = -1.4426950408889634
_NEG_HALF_LOG2E: float = -0.5 * 1.4426950408889634
_NEG_LN2: float = -0.6931471805599453
_NEG_2LN2: float = -1.3862943611198906
_FWD_CHUNK: int = 32
_FWD_FUSED_AOS_CHUNK: int = 64
_FWD_FUSED_SOA_CHUNK: int = 64
_BWD_CHUNK: int = 32
# Lanes that share one segment in the deterministic row reduction (a power of two <= 32).
_DET_GROUP: int = 8


class DetPerm(NamedTuple):
    """Gaussian-major layout of the (tile, Gaussian) pairs for the deterministic backward.

    Instead of adding each pair's gradients atomically, the backward writes them to row
    ``rows[pos]`` of a buffer and sums every segment of rows in a fixed order: segment ``i`` is
    ``[ends[i - 1], ends[i])`` (from 0 for ``i == 0``), both ends clamped to ``limits[1]``.
    ``isect_tiles_pallas`` returns this layout for free; ``_det_perm_from_ids`` builds it.
    """

    rows: Array  # int32[n_isects]: row of the pair at sorted position ``pos``
    ends: Array  # int32[n_seg]: inclusive prefix sum of the segment lengths
    seg: Array | None  # int32[n_seg]: Gaussian of segment ``i``; ``None`` means Gaussian ``i``
    limits: Array  # int32[2]: (active segments, rows); later segments and rows are ignored


# Margins keeping `_mlir_reaches_rect` strictly conservative in float32 (matching CuTe).
_CULL_Q_MAX: float = 1.0e4
_CULL_SIGMA_REL: float = 4.0e-6
_CULL_SIGMA_ABS: float = 1.0e-3
_CULL_EXTENT_REL: float = 2.0e-3
_CULL_EXTENT_ABS: float = 1.0e-3


def _mlir_cull_terms(
    c0: ir.Value, c1: ir.Value, c2: ir.Value, op: ir.Value
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """Return the squared radius bound, reciprocal determinant and validity flag."""
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    c1_f = arith.constant(f32, 1.0)

    cc = arith.mulf(c0, c2)
    det = arith.subf(cc, arith.mulf(c1, c1))
    # Conservative culling already carries 2e-3 relative margin >> 1-ULP SFU approx error.
    inv = _ptx_rcp_approx(det)
    s2_num = math_d.fma(
        arith.constant(f32, float(2.0 * math.log(2.0))),
        _ptx_lg2_approx(arith.mulf(op, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD)))),
        arith.constant(f32, float(2.0 * _CULL_SIGMA_ABS)),
    )
    s2_den = math_d.fma(arith.constant(f32, float(-_CULL_SIGMA_REL)), arith.mulf(cc, inv), c1_f)
    s2 = arith.mulf(s2_num, _ptx_rcp_approx(s2_den))
    pos_def = arith.andi(
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OGT, c0, c0_f),
            arith.cmpf(arith.CmpFPredicate.OGT, det, c0_f),
        ),
        arith.cmpf(arith.CmpFPredicate.OLT, cc, arith.mulf(arith.constant(f32, _CULL_Q_MAX), det)),
    )
    return s2, inv, pos_def


def _mlir_cull_limit(c0: ir.Value, c1: ir.Value, c2: ir.Value, op: ir.Value) -> ir.Value:
    """Store the maximum contributing sigma, leaving unsafe conics to the pixel test."""
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    s2, _, pos_def = _mlir_cull_terms(c0, c1, c2, op)
    half_s2 = arith.mulf(arith.constant(f32, 0.5 * (1.0 + _CULL_EXTENT_REL)), s2)
    limit = arith.select(pos_def, half_s2, arith.constant(f32, math.inf))
    return arith.select(
        arith.cmpf(arith.CmpFPredicate.OLE, op, c0_f), arith.constant(f32, -math.inf), limit
    )


def _mlir_ellipse_min_sigma_le(
    mx: ir.Value,
    my: ir.Value,
    c0: ir.Value,
    c1: ir.Value,
    c2: ir.Value,
    limit: ir.Value,
    cx: ir.Value,
    cy: ir.Value,
    hx: float,
    hy: float,
) -> ir.Value:
    """Test the minimum of the SPD conic over a rectangle with one quadratic evaluation.

    Clamp the center to the box, then minimize along each axis through this point.
    Moving both coordinates away from their clamped values would require
    |c1*dy| > c0*|dx| and |c1*dx| > c2*|dy|, contradicting c1**2 < c0*c2.
    The two coordinates together therefore give the constrained minimizer.
    """
    f32 = ir.F32Type.get()
    c05_f = arith.constant(f32, 0.5)
    c_hx = arith.constant(f32, float(hx + _CULL_EXTENT_ABS))
    c_hy = arith.constant(f32, float(hy + _CULL_EXTENT_ABS))
    x_min = arith.subf(cx, c_hx)
    x_max = arith.addf(cx, c_hx)
    y_min = arith.subf(cy, c_hy)
    y_max = arith.addf(cy, c_hy)

    def _clamp(v: ir.Value, lo: ir.Value, hi: ir.Value) -> ir.Value:
        return arith.minnumf(arith.maxnumf(v, lo), hi)

    xe = _clamp(mx, x_min, x_max)
    ye = _clamp(my, y_min, y_max)
    c1_inv_c2 = arith.mulf(c1, _ptx_rcp_approx(c2))
    c1_inv_c0 = arith.mulf(c1, _ptx_rcp_approx(c0))

    dx_v = arith.subf(mx, xe)
    py_v = _clamp(math_d.fma(c1_inv_c2, dx_v, my), y_min, y_max)

    dy_h = arith.subf(my, ye)
    px_h = _clamp(math_d.fma(c1_inv_c0, dy_h, mx), x_min, x_max)
    dx = arith.subf(mx, px_h)
    dy = arith.subf(my, py_v)
    diag = math_d.fma(c0, arith.mulf(dx, dx), arith.mulf(c2, arith.mulf(dy, dy)))
    s_min = math_d.fma(c1, arith.mulf(dx, dy), arith.mulf(c05_f, diag))
    unbounded = arith.cmpf(arith.CmpFPredicate.OEQ, limit, arith.constant(f32, math.inf))
    return arith.ori(unbounded, arith.cmpf(arith.CmpFPredicate.OLE, s_min, limit))


def _mlir_subtile_hits(
    addr: ir.Value,
    cull_slot: int,
    cx: ir.Value,
    cy: ir.Value,
    *,
    split_x: bool,
    scaled_conic: bool = False,
) -> tuple[ir.Value, ir.Value]:
    """Cull two 4x4 forward half-warps or top/bottom 8x4 backward regions sharing rcp & axis."""
    f32 = ir.F32Type.get()
    c05_f = arith.constant(f32, 0.5)
    mx, my, c0, c1 = _ptx_ld_shared_v4_f32(addr, 0)
    c2 = _ptx_ld_shared_f32(addr, 16)
    limit = _ptx_ld_shared_f32(addr, cull_slot * 4)
    hx = 1.5 if split_x else 3.5
    hy = 1.5
    c_hx = arith.constant(f32, float(hx + _CULL_EXTENT_ABS))
    c_hy = arith.constant(f32, float(hy + _CULL_EXTENT_ABS))

    def _clamp(v: ir.Value, lo: ir.Value, hi: ir.Value) -> ir.Value:
        return arith.minnumf(arith.maxnumf(v, lo), hi)

    c1_eff = arith.mulf(c05_f, c1) if scaled_conic else c1
    c1_inv_c2 = arith.mulf(c1_eff, _ptx_rcp_approx(c2))
    c1_inv_c0 = arith.mulf(c1_eff, _ptx_rcp_approx(c0))
    unbounded = arith.cmpf(
        arith.CmpFPredicate.OEQ,
        limit,
        arith.constant(f32, -math.inf if scaled_conic else math.inf),
    )

    def _eval_hit(dx: ir.Value, dy: ir.Value) -> ir.Value:
        if scaled_conic:
            e_min = math_d.fma(
                dx,
                math_d.fma(c0, dx, arith.mulf(c1, dy)),
                arith.mulf(arith.mulf(c2, dy), dy),
            )
            return arith.ori(unbounded, arith.cmpf(arith.CmpFPredicate.OGE, e_min, limit))
        diag = math_d.fma(c0, arith.mulf(dx, dx), arith.mulf(c2, arith.mulf(dy, dy)))
        s_min = math_d.fma(c1, arith.mulf(dx, dy), arith.mulf(c05_f, diag))
        return arith.ori(unbounded, arith.cmpf(arith.CmpFPredicate.OLE, s_min, limit))

    if split_x:
        y_min = arith.subf(cy, c_hy)
        y_max = arith.addf(cy, c_hy)
        ye = _clamp(my, y_min, y_max)
        px_h_base = math_d.fma(c1_inv_c0, arith.subf(my, ye), mx)

        def _hit_x(offset: float) -> ir.Value:
            cx_h = arith.addf(cx, arith.constant(f32, offset))
            x_min = arith.subf(cx_h, c_hx)
            x_max = arith.addf(cx_h, c_hx)
            xe = _clamp(mx, x_min, x_max)
            py_v = _clamp(math_d.fma(c1_inv_c2, arith.subf(mx, xe), my), y_min, y_max)
            px_h = _clamp(px_h_base, x_min, x_max)
            return _eval_hit(arith.subf(mx, px_h), arith.subf(my, py_v))

        return _hit_x(-2.0), _hit_x(2.0)

    x_min = arith.subf(cx, c_hx)
    x_max = arith.addf(cx, c_hx)
    xe = _clamp(mx, x_min, x_max)
    py_v_base = math_d.fma(c1_inv_c2, arith.subf(mx, xe), my)

    def _hit_y(offset: float) -> ir.Value:
        cy_h = arith.addf(cy, arith.constant(f32, offset))
        y_min = arith.subf(cy_h, c_hy)
        y_max = arith.addf(cy_h, c_hy)
        ye = _clamp(my, y_min, y_max)
        px_h = _clamp(math_d.fma(c1_inv_c0, arith.subf(my, ye), mx), x_min, x_max)
        py_v = _clamp(py_v_base, y_min, y_max)
        return _eval_hit(arith.subf(mx, px_h), arith.subf(my, py_v))

    return _hit_y(-2.0), _hit_y(2.0)


def _mlir_reaches_rect(
    mx: ir.Value,
    my: ir.Value,
    c0: ir.Value,
    c1: ir.Value,
    c2: ir.Value,
    op: ir.Value,
    cx: ir.Value,
    cy: ir.Value,
    hx: float,
    hy: float,
) -> ir.Value:
    """Compute the culling limit inline for records without padding."""
    limit = _mlir_cull_limit(c0, c1, c2, op)
    return _mlir_ellipse_min_sigma_le(mx, my, c0, c1, c2, limit, cx, cy, hx, hy)


def _mlir_rect_reach(e: ir.Value, h: float) -> ir.Value:
    """Return the culling half-extent along one axis for a rectangle of half-size ``h``."""
    f32 = ir.F32Type.get()
    return math_d.fma(
        e,
        arith.constant(f32, float(1.0 + _CULL_EXTENT_REL)),
        arith.constant(f32, float(h + _CULL_EXTENT_ABS)),
    )


def _mlir_cull_extents(
    c0: ir.Value, c1: ir.Value, c2: ir.Value, op: ir.Value
) -> tuple[ir.Value, ir.Value]:
    """Fold the culling terms into per-axis extents ``(ex, ey)`` for `_mlir_reaches_rect_ext`.

    ``-inf`` marks a Gaussian that can never reach ``ALPHA_THRESHOLD``. ``+inf`` marks one that
    the bound does not cover (conic not positive definite or too ill-conditioned), which must
    never be culled.
    """
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    pos_inf = arith.constant(f32, math.inf)
    neg_inf = arith.constant(f32, -math.inf)

    s2, inv, pos_def = _mlir_cull_terms(c0, c1, c2, op)
    s2_inv = arith.mulf(s2, inv)
    ex = _ptx_sqrt_approx(arith.mulf(s2_inv, c2))
    ey = _ptx_sqrt_approx(arith.mulf(s2_inv, c0))
    never = arith.ori(
        arith.cmpf(arith.CmpFPredicate.OLE, op, c0_f),
        arith.andi(pos_def, arith.cmpf(arith.CmpFPredicate.OLT, s2, c0_f)),
    )
    return (
        arith.select(never, neg_inf, arith.select(pos_def, ex, pos_inf)),
        arith.select(never, neg_inf, arith.select(pos_def, ey, pos_inf)),
    )


def _mlir_reaches_rect_ext(
    mx: ir.Value,
    my: ir.Value,
    ex: ir.Value,
    ey: ir.Value,
    cx: ir.Value,
    cy: ir.Value,
    hx: float,
    hy: float,
) -> ir.Value:
    """Conservative box test for the warp-per-tile 8x8 kernels."""
    i1 = ir.IntegerType.get_signless(1)
    out_box = arith.ori(
        arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(arith.subf(mx, cx)), _mlir_rect_reach(ex, hx)),
        arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(arith.subf(my, cy)), _mlir_rect_reach(ey, hy)),
    )
    return arith.xori(out_box, arith.constant(i1, 1))


def _aos_stride_3dgs(cdim: int) -> int:
    return 8 if cdim <= 2 else (12 if cdim <= 4 else 16)


_L2_RADII_SKIP_MAX_BYTES: int = 32_000_000
_L2_RADII_SKIP_MAX_BYTES_BLACKWELL: int = 96_000_000


def _aos_cull_slot_3dgs(cdim: int, aos_stride: int) -> int | None:
    """The final two padding slots store 8x8 extents or a 16x16 sigma limit."""
    slot = aos_stride - 2
    return slot if slot >= 6 + cdim else None


def _aos_gid_slot_3dgs(cdim: int, aos_stride: int) -> int | None:
    """Free padding slot inside a 3DGS AoS record used to store the original Gaussian index."""
    used = 6 + cdim
    cull_slot = _aos_cull_slot_3dgs(cdim, aos_stride)
    limit = aos_stride if cull_slot is None else cull_slot
    return used if used < limit else None


_BWD_SPLIT_STRIDE: int = 128
_BWD_MAX_CKPTS_CAP: int = 16_384
_FWD_SPLIT_MIN_LEN_3DGS: int = 3584
_FWD_SPLIT_MAX_TILES_3DGS: int = 32
_FWD_SPLIT_MAX_TASKS_3DGS: int = 512


def _plan_fwd_split_3dgs(
    off_1d: Array,
    pc_1d: Array,
    to_1d: Array,
    *,
    total_tiles: int,
    n_isects: int,
    has_pair_count: bool,
    fwd_seg: int,
    min_len: int = _FWD_SPLIT_MIN_LEN_3DGS,
    max_tiles: int = _FWD_SPLIT_MAX_TILES_3DGS,
    max_tasks: int = _FWD_SPLIT_MAX_TASKS_3DGS,
) -> tuple[Array, Array, Array, Array]:
    """Single-CTA planner splitting extreme-depth LPT prefix 3DGS tiles into ``fwd_seg`` chunks.

    Uses adaptive length threshold ``max(min_len, 2 * mean_tile_len)`` so balanced frames emit
    zero split tasks while heavy straggler tiles parallelize across idle SMs.
    """
    eff_max_tiles = min(int(max_tiles), int(total_tiles), 256)
    eff_max_tasks = int(max_tasks)
    eff_seg = int(fwd_seg)
    eff_min = max(int(min_len), eff_seg * 2)

    def kernel(off_ref, pc_ref, to_ref, meta_ref, tinfo_ref, task_ref, flag_ref, s_wsum_ref):
        @plgpu.inline_mgpu(
            arg_types=(_REF_RO, _REF_RO, _REF_RO, _REF_WO, _REF_WO, _REF_WO, _REF_WO, _REF_RW),
            return_type=(),
        )
        def _plan(ctx, off_ir, pc_ir, to_ir, meta_ir, tinfo_ir, task_ir, flag_ir, sw_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            c0 = arith.constant(i32, 0)
            c1 = arith.constant(i32, 1)
            c3 = arith.constant(i32, 3)
            c7 = arith.constant(i32, 7)
            c8 = arith.constant(i32, 8)
            c31 = arith.constant(i32, 31)
            c256 = arith.constant(i32, 256)
            c0_i1 = arith.constant(i1, 0)
            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c8_idx = arith.constant(idx_ty, 8)
            c_tot = arith.constant(i32, int(total_tiles))
            c_nis = arith.constant(i32, int(n_isects))
            c_seg = arith.constant(i32, eff_seg)
            c_seg_m1 = arith.constant(i32, eff_seg - 1)
            c_mtiles = arith.constant(i32, eff_max_tiles)
            c_mtasks = arith.constant(i32, eff_max_tasks)

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, c31)
            warp_idx = arith.index_cast(idx_ty, warp_i32)
            lane_idx = arith.index_cast(idx_ty, lane_i32)

            if has_pair_count:
                raw_pc = memref_d.load(pc_ir, [c0_idx])
                end_cap = arith.minsi(arith.maxsi(raw_pc, c0), c_nis)
            else:
                end_cap = c_nis
            avg_len = arith.divui(end_cap, c_tot)
            rel_thr = arith.muli(avg_len, c3)
            thr_len = arith.maxsi(arith.constant(i32, eff_min), rel_thr)

            # Zero per-tile split membership flags.
            zl = scf.WhileOp([i32], [tid_i32])
            zl_b = zl.before.blocks.append(i32)
            with ir.InsertionPoint(zl_b):
                scf.condition(
                    arith.cmpi(arith.CmpIPredicate.slt, zl_b.arguments[0], c_tot),
                    [zl_b.arguments[0]],
                )
            zl_a = zl.after.blocks.append(i32)
            with ir.InsertionPoint(zl_a):
                pos = zl_a.arguments[0]
                memref_d.store(c0, flag_ir, [arith.index_cast(idx_ty, pos)])
                scf.yield_([arith.addi(pos, c256)])
            gpu_d.barrier()

            def _scan_256(val: ir.Value) -> tuple[ir.Value, ir.Value, ir.Value]:
                v = val
                for delta in (1, 2, 4, 8, 16):
                    up = _inline_ptx(
                        f"shfl.sync.up.b32 $0, $1, {delta}, 0x0, 0xffffffff;",
                        v,
                        result_types=i32,
                        has_side_effects=True,
                        convergent=True,
                    )
                    v = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta)),
                        arith.addi(v, up),
                        v,
                    )
                if_l31 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c31))
                with ir.InsertionPoint(if_l31.then_block):
                    memref_d.store(v, sw_ir, [warp_idx])
                    scf.yield_([])
                gpu_d.barrier()
                if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp_i32, c0))
                with ir.InsertionPoint(if_w0.then_block):
                    in8 = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, c8)
                    if_r8 = scf.IfOp(in8, [i32], has_else=True)
                    with ir.InsertionPoint(if_r8.then_block):
                        scf.yield_([memref_d.load(sw_ir, [lane_idx])])
                    with ir.InsertionPoint(if_r8.else_block):
                        scf.yield_([c0])
                    wv = if_r8.results[0]
                    ws = wv
                    for delta in (1, 2, 4):
                        up8 = _inline_ptx(
                            f"shfl.sync.up.b32 $0, $1, {delta}, 0x0, 0xffffffff;",
                            ws,
                            result_types=i32,
                            has_side_effects=True,
                            convergent=True,
                        )
                        ws = arith.select(
                            arith.cmpi(
                                arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta)
                            ),
                            arith.addi(ws, up8),
                            ws,
                        )
                    if_s8 = scf.IfOp(in8)
                    with ir.InsertionPoint(if_s8.then_block):
                        memref_d.store(arith.subi(ws, wv), sw_ir, [lane_idx])
                        scf.yield_([])
                    if_l7 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c7))
                    with ir.InsertionPoint(if_l7.then_block):
                        memref_d.store(ws, sw_ir, [c8_idx])
                        scf.yield_([])
                    scf.yield_([])
                gpu_d.barrier()
                incl = arith.addi(v, memref_d.load(sw_ir, [warp_idx]))
                excl = arith.subi(incl, val)
                grand = memref_d.load(sw_ir, [c8_idx])
                gpu_d.barrier()
                return excl, incl, grand

            if_cand = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_mtiles),
                [i32, i1, i32],
                has_else=True,
            )
            with ir.InsertionPoint(if_cand.then_block):
                tg = memref_d.load(to_ir, [arith.index_cast(idx_ty, tid_i32)])
                st = arith.minsi(memref_d.load(off_ir, [arith.index_cast(idx_ty, tg)]), end_cap)
                tg1 = arith.addi(tg, c1)
                if_en = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, tg1, c_tot), [i32], has_else=True
                )
                with ir.InsertionPoint(if_en.then_block):
                    scf.yield_(
                        [
                            arith.minsi(
                                memref_d.load(off_ir, [arith.index_cast(idx_ty, tg1)]), end_cap
                            )
                        ]
                    )
                with ir.InsertionPoint(if_en.else_block):
                    scf.yield_([end_cap])
                ln = arith.maxsi(arith.subi(if_en.results[0], st), c0)
                deep = arith.cmpi(arith.CmpIPredicate.sge, ln, thr_len)
                nseg_raw = arith.divui(arith.addi(ln, c_seg_m1), c_seg)
                nseg = arith.select(deep, nseg_raw, c0)
                scf.yield_([tg, deep, nseg])
            with ir.InsertionPoint(if_cand.else_block):
                scf.yield_([c0, c0_i1, c0])
            tg_v, deep_v, nseg_v = if_cand.results[0], if_cand.results[1], if_cand.results[2]

            first_t, end_t, _ = _scan_256(nseg_v)
            fits = arith.andi(deep_v, arith.cmpi(arith.CmpIPredicate.sle, end_t, c_mtasks))
            slot_v, _, n_split_tiles = _scan_256(arith.select(fits, c1, c0))

            if_fit = scf.IfOp(fits)
            with ir.InsertionPoint(if_fit.then_block):
                memref_d.store(c1, flag_ir, [arith.index_cast(idx_ty, tg_v)])
                tb = arith.index_cast(idx_ty, arith.muli(slot_v, c3))
                memref_d.store(tg_v, tinfo_ir, [tb])
                memref_d.store(first_t, tinfo_ir, [arith.addi(tb, c1_idx)])
                memref_d.store(nseg_v, tinfo_ir, [arith.addi(tb, c2_idx)])
                if_last = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.eq, slot_v, arith.subi(n_split_tiles, c1))
                )
                with ir.InsertionPoint(if_last.then_block):
                    memref_d.store(end_t, meta_ir, [c1_idx])
                    scf.yield_([])
                tl = scf.WhileOp([i32], [c0])
                tl_b = tl.before.blocks.append(i32)
                with ir.InsertionPoint(tl_b):
                    scf.condition(
                        arith.cmpi(arith.CmpIPredicate.slt, tl_b.arguments[0], nseg_v),
                        [tl_b.arguments[0]],
                    )
                tl_a = tl.after.blocks.append(i32)
                with ir.InsertionPoint(tl_a):
                    si = tl_a.arguments[0]
                    t_i64 = arith.shli(
                        arith.extui(i64, arith.addi(first_t, si)), arith.constant(i64, 1)
                    )
                    _ptx_st_global_v2_i32(tg_v, arith.muli(si, c_seg), task_ir, t_i64)
                    scf.yield_([arith.addi(si, c1)])
                scf.yield_([])

            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0))
            with ir.InsertionPoint(if_t0.then_block):
                memref_d.store(n_split_tiles, meta_ir, [c0_idx])
                if_z = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, n_split_tiles, c0))
                with ir.InsertionPoint(if_z.then_block):
                    memref_d.store(c0, meta_ir, [c1_idx])
                    scf.yield_([])
                scf.yield_([])

        _plan(off_ref, pc_ref, to_ref, meta_ref, tinfo_ref, task_ref, flag_ref, s_wsum_ref)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((2,), jnp.int32),
            jax.ShapeDtypeStruct((eff_max_tiles * 3,), jnp.int32),
            jax.ShapeDtypeStruct((eff_max_tasks * 2,), jnp.int32),
            jax.ShapeDtypeStruct((int(total_tiles),), jnp.int32),
        ),
        grid=(1,),
        scratch_types=(plgpu.SMEM((9,), jnp.int32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(off_1d, pc_1d, to_1d)


def _combine_fwd_split_3dgs(
    split_meta: Array,
    tile_info: Array,
    part_buf: Array,
    part_last: Array,
    bg_1d: Array,
    out_rgb: Array,
    out_alpha: Array,
    out_ft: Array,
    out_ll: Array,
    ckpt_cnt: Array,
    ckpt_meta: Array,
    ckpt_buf: Array,
    tile_lseg: Array,
    *,
    n_imgs: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    cdim: int,
    has_bg: bool,
    save_bwd_state: bool,
    use_split: bool,
    split_max_ckpts: int,
    fwd_seg: int,
    max_tiles: int,
    adaptive_split: bool = False,
    double_stride_tag: bool = False,
) -> tuple[Array, ...]:
    """Associative front-to-back merge of sparse Split-K 3DGS forward partial tile segments."""
    num_tiles_per_img = tw * th
    n_pch = 1 + cdim
    n_ro = 5
    rw_in: tuple[Array, ...] = (
        out_rgb,
        out_alpha,
        out_ft,
        out_ll,
        *((ckpt_cnt, ckpt_meta, ckpt_buf, tile_lseg) if use_split else ()),
    )
    n_rw = len(rw_in)
    out_specs = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in rw_in)
    aliases = {n_ro + i: i for i in range(n_rw)}
    ch_all = list(range(n_pch))
    eff_max_tiles = min(int(max_tiles), int(n_imgs * num_tiles_per_img), 256)

    def kernel(*k_refs):
        ro_refs = k_refs[:n_ro]
        out_refs = k_refs[n_ro + n_rw : n_ro + 2 * n_rw]
        sc_refs = k_refs[n_ro + 2 * n_rw :]

        @plgpu.inline_mgpu(
            arg_types=(*((_REF_RO,) * n_ro), *((_REF_RW,) * n_rw), *(_REF_RW for _ in sc_refs)),
            return_type=(),
        )
        def _merge(ctx, *ir_args):
            del ctx
            meta_ir, tinfo_ir, pbuf_ir, plast_ir, bg_ir = ir_args[:n_ro]
            o_ir = ir_args[n_ro : n_ro + n_rw]
            rgb_ir, alp_ir, ft_ir, ll_ir = o_ir[:4]
            if use_split:
                ck_cnt_ir, ck_meta_ir, ck_buf_ir, tlseg_ir = o_ir[4:8]
                s_ckpt_ir = ir_args[n_ro + n_rw]
            else:
                ck_cnt_ir = ck_meta_ir = ck_buf_ir = tlseg_ir = s_ckpt_ir = None

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0 = arith.constant(i32, 0)
            c1 = arith.constant(i32, 1)
            c3 = arith.constant(i32, 3)
            cm1 = arith.constant(i32, -1)
            c_nohit = arith.constant(i32, 0x3FFFFFFF)
            c_killed = arith.constant(i32, 0x40000000)
            c_seg = arith.constant(i32, int(fwd_seg))
            c0_f = arith.constant(f32, 0.0)
            c1_f = arith.constant(f32, 1.0)
            c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            n_stiles = memref_d.load(meta_ir, [c0_idx])
            if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, bid_i32, n_stiles))
            with ir.InsertionPoint(if_act.then_block):
                tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
                warp = arith.shrui(tid_i32, arith.constant(i32, 5))
                lane = arith.andi(tid_i32, arith.constant(i32, 31))
                tb = arith.index_cast(idx_ty, arith.muli(bid_i32, c3))
                tg = memref_d.load(tinfo_ir, [tb])
                first_t = memref_d.load(tinfo_ir, [arith.addi(tb, c1_idx)])
                n_tasks = memref_d.load(tinfo_ir, [arith.addi(tb, c2_idx)])

                img_id = arith.divui(tg, arith.constant(i32, num_tiles_per_img))
                tloc = arith.remui(tg, arith.constant(i32, num_tiles_per_img))
                ty = arith.divui(tloc, arith.constant(i32, tw))
                tx = arith.remui(tloc, arith.constant(i32, tw))
                lx_tile = arith.ori(
                    arith.shli(arith.andi(warp, c1), c3),
                    arith.andi(lane, arith.constant(i32, 7)),
                )
                ly_tile = arith.ori(
                    arith.shli(arith.shrui(warp, c1), arith.constant(i32, 2)),
                    arith.shrui(lane, c3),
                )
                lpix = arith.ori(arith.shli(ly_tile, arith.constant(i32, 4)), lx_tile)
                lpix64 = arith.extui(i64, lpix)
                px_i = arith.addi(arith.shli(tx, arith.constant(i32, 4)), lx_tile)
                py_i = arith.addi(arith.shli(ty, arith.constant(i32, 4)), ly_tile)
                in_p = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width)),
                    arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
                )
                pix_idx = arith.addi(
                    arith.muli(
                        arith.addi(
                            arith.muli(
                                arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, height)
                            ),
                            arith.index_cast(idx_ty, py_i),
                        ),
                        arith.constant(idx_ty, width),
                    ),
                    arith.index_cast(idx_ty, px_i),
                )
                if use_split:
                    assert s_ckpt_ir is not None
                    if_i0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0))
                    with ir.InsertionPoint(if_i0.then_block):
                        memref_d.store(c0, s_ckpt_ir, [c1_idx])
                        scf.yield_([])
                    gpu_d.barrier()

                w_tys = [i32, i1, f32, i32, i1, *([f32] * cdim)]
                w_init = [c0, _ptx_bar_red_or_cta(in_p), c1_f, cm1, in_p, *([c0_f] * cdim)]
                wl = scf.WhileOp(w_tys, w_init)
                wb = wl.before.blocks.append(*w_tys)
                with ir.InsertionPoint(wb):
                    scf.condition(
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], n_tasks),
                            wb.arguments[1],
                        ),
                        list(wb.arguments),
                    )
                wa = wl.after.blocks.append(*w_tys)
                with ir.InsertionPoint(wa):
                    si = wa.arguments[0]
                    t_cur, last_cur, alive_cur = wa.arguments[2], wa.arguments[3], wa.arguments[4]
                    acc_cur = list(wa.arguments[5 : 5 + cdim])
                    task_id = arith.addi(first_t, si)
                    if cdim == 3:
                        v4_off64 = arith.shli(
                            arith.addi(
                                arith.shli(arith.extui(i64, task_id), arith.constant(i64, 8)),
                                lpix64,
                            ),
                            arith.constant(i64, 2),
                        )
                        t_seg, a0_s, a1_s, a2_s = _ptx_ld_global_v4_f32(pbuf_ir, v4_off64)
                        acc_seg = [a0_s, a1_s, a2_s]
                    else:
                        loaded = _mlir_splitk_load_planes(pbuf_ir, task_id, lpix, n_pch, ch_all)
                        t_seg = loaded[0]
                        acc_seg = loaded[1 : 1 + cdim]
                    poff64 = arith.addi(
                        arith.shli(arith.extui(i64, task_id), arith.constant(i64, 8)), lpix64
                    )
                    l_enc = memref_d.load(plast_ir, [arith.index_cast(idx_ty, poff64)])
                    l_raw = arith.andi(l_enc, c_nohit)
                    has_hit = arith.cmpi(arith.CmpIPredicate.ne, l_raw, c_nohit)
                    seg_kill = arith.cmpi(arith.CmpIPredicate.ne, arith.andi(l_enc, c_killed), c0)
                    t_prod = arith.mulf(t_cur, t_seg)
                    t_nxt = arith.select(alive_cur, t_prod, t_cur)
                    acc_nxt = [
                        arith.select(
                            alive_cur, math_d.fma(t_cur, acc_seg[c], acc_cur[c]), acc_cur[c]
                        )
                        for c in range(cdim)
                    ]
                    rel_hit = arith.addi(arith.muli(si, c_seg), l_raw)
                    last_nxt = arith.select(arith.andi(alive_cur, has_hit), rel_hit, last_cur)
                    keep_al = arith.andi(
                        arith.xori(seg_kill, c1_i1),
                        arith.cmpf(arith.CmpFPredicate.OGT, t_prod, c_t_thr),
                    )
                    alive_nxt = arith.select(alive_cur, keep_al, c0_i1)
                    s_nxt = arith.addi(si, c1)
                    next_cta = _ptx_bar_red_or_cta(alive_nxt)
                    if use_split:
                        assert (
                            ck_cnt_ir is not None
                            and ck_meta_ir is not None
                            and ck_buf_ir is not None
                            and s_ckpt_ir is not None
                        )
                        ck_end_tasks = (
                            arith.subi(n_tasks, arith.constant(i32, 3))
                            if adaptive_split
                            else n_tasks
                        )
                        want_ck = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.slt, s_nxt, ck_end_tasks), next_cta
                        )
                        _mlir_splitk_store_planes(
                            want_ck,
                            tg,
                            arith.muli(s_nxt, c_seg),
                            [t_nxt, *acc_nxt],
                            ck_cnt_ir,
                            ck_meta_ir,
                            ck_buf_ir,
                            s_ckpt_ir,
                            tid_i32,
                            warp,
                            lane,
                            split_max_ckpts,
                            double_stride_tag=double_stride_tag,
                        )
                    scf.yield_([s_nxt, next_cta, t_nxt, last_nxt, alive_nxt, *acc_nxt])

                t_f, last_f = wl.results[2], wl.results[3]
                acc_f = list(wl.results[5 : 5 + cdim])
                if_st = scf.IfOp(in_p)
                with ir.InsertionPoint(if_st.then_block):
                    base_c = (
                        pix_idx if cdim == 1 else arith.muli(pix_idx, arith.constant(idx_ty, cdim))
                    )
                    bg_base = (
                        arith.index_cast(idx_ty, img_id)
                        if cdim == 1
                        else arith.muli(
                            arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, cdim)
                        )
                    )
                    for c in range(cdim):
                        if has_bg:
                            bg_c = memref_d.load(
                                bg_ir,
                                [
                                    bg_base
                                    if c == 0
                                    else arith.addi(bg_base, arith.constant(idx_ty, c))
                                ],
                            )
                            val_c = math_d.fma(t_f, bg_c, acc_f[c])
                        else:
                            val_c = acc_f[c]
                        memref_d.store(
                            val_c,
                            rgb_ir,
                            [base_c if c == 0 else arith.addi(base_c, arith.constant(idx_ty, c))],
                        )
                    memref_d.store(arith.subf(c1_f, t_f), alp_ir, [pix_idx])
                    if save_bwd_state:
                        memref_d.store(t_f, ft_ir, [pix_idx])
                        memref_d.store(last_f, ll_ir, [pix_idx])
                    scf.yield_([])
                if use_split:
                    assert tlseg_ir is not None and s_ckpt_ir is not None
                    if_ls = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0))
                    with ir.InsertionPoint(if_ls.then_block):
                        memref_d.store(
                            memref_d.load(s_ckpt_ir, [c1_idx]),
                            tlseg_ir,
                            [arith.index_cast(idx_ty, tg)],
                        )
                        scf.yield_([])
                scf.yield_([])

        _merge(*ro_refs, *out_refs, *sc_refs)

    return tuple(
        mgpu_call(
            kernel,
            out_shape=out_specs,
            grid=(eff_max_tiles,),
            input_output_aliases=aliases,
            scratch_types=(plgpu.SMEM((2,), jnp.int32),) if use_split else (),
            uninit_outputs=True,
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )(split_meta, tile_info, part_buf, part_last, bg_1d, *rw_in)
    )


def _bwd_split_max_ckpts(
    tile_size: int, cdim: int, use_aos: bool, deterministic: bool, n_isects: int
) -> int:
    """Return bounded interior checkpoint slot capacity for Split-K 3DGS backward (0 = disabled)."""
    stride = _BWD_SPLIT_STRIDE
    if (
        stride <= 0
        or (not use_aos)
        or deterministic
        or tile_size != 16
        or cdim > 4
        or n_isects < 64 * stride
    ):
        return 0
    return min(n_isects // stride, _BWD_MAX_CKPTS_CAP)


def _should_use_lpt_3dgs(tile_size: int, cdim: int, total_tiles: int, n_isects: int) -> bool:
    """Gate single-CTA 32-bucket LPT tile dispatch on fused 16x16 grids with enough work."""
    return (
        tile_size == 16
        and cdim <= 8
        and 256 <= total_tiles <= 32768
        and n_isects >= total_tiles * 64
    )


def _should_use_aos_3dgs(
    tile_size: int, cdim: int, m_count: int, n_isects: int, save_bwd_state: bool
) -> bool:
    """Gate AoS packing for fused 8x8/16x16 tiles with cdim <= 8 when reused or dense (>= 2x)."""
    return (
        tile_size in (8, 16)
        and cdim <= 8
        and m_count > 0
        and n_isects > 0
        and (save_bwd_state or n_isects >= 2 * m_count)
    )


def _pack_aos_3dgs_pallas(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    *,
    m_count: int,
    cdim: int,
    aos_stride: int,
    tile_size: int = 16,
    vis_order_1d: Array | None = None,
    vis_count_1d: Array | None = None,
    radii_1d: Array | None = None,
    gid_slot: int | None = None,
    sh3: tuple[Array, Array, Array, Array] | None = None,
) -> Array:
    """Pack SoA 3DGS attributes into 16B-aligned AoS tuples (8/12/16 f32s) via v4/v8 stores.

    When ``vis_order_1d`` and ``vis_count_1d`` are provided, packs only visible primitives
    ``vid in [0, vis_count)`` gathered from ``gid = vis_order_1d[vid]`` into sequential
    compact slots with early CTA exit. Otherwise, when ``radii_1d`` is provided, skips
    culled Gaussians (``rx <= 0`` or ``ry <= 0``). When padding permits, store the
    8x8 box extents or 16x16 sigma limit once for reuse by all intersected tiles.
    """
    if m_count <= 0:
        return jnp.zeros((1,), dtype=jnp.float32)

    use_compact = vis_order_1d is not None and vis_count_1d is not None
    use_radii = (not use_compact) and radii_1d is not None
    ord_arg = vis_order_1d if use_compact else jnp.zeros((1,), dtype=jnp.int32)
    cnt_arg = vis_count_1d if use_compact else jnp.zeros((1,), dtype=jnp.int32)
    rad_arg = radii_1d if use_radii else jnp.zeros((1,), dtype=jnp.int32)
    use_bw_v8 = bool(_is_blackwell() and aos_stride % 8 == 0)
    cull_slot = _aos_cull_slot_3dgs(cdim, aos_stride)

    sh_args = () if sh3 is None else sh3
    n_inputs = 7 + len(sh_args)

    def kernel(*refs):
        block_id_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(*(_REF_RO,) * n_inputs, _REF_WO, plgpu.Layout.WG_SPLAT),
            return_type=(),
        )
        def _pack(ctx, m2d_ir, con_ir, col_ir, opa_ir, ord_ir, cnt_ir, rad_ir, *rest):
            *sh_refs, out_ir, bid_fa = rest
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_i32 = arith.constant(i32, 0)
            c_m = arith.constant(i32, m_count)
            bid = _extract_splat(bid_fa)
            cta_base = arith.muli(bid, arith.constant(i32, 256))
            lim = (
                arith.minsi(
                    arith.maxsi(memref_d.load(cnt_ir, [arith.constant(idx_ty, 0)]), c0_i32), c_m
                )
                if use_compact
                else c_m
            )
            if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, cta_base, lim))
            with ir.InsertionPoint(if_cta.then_block):
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                out_i32 = arith.addi(cta_base, arith.index_cast(i32, tid))
                c0_f32 = arith.constant(f32, 0.0)
                if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, out_i32, lim))
                with ir.InsertionPoint(if_in.then_block):
                    src_i32 = (
                        memref_d.load(ord_ir, [arith.index_cast(idx_ty, out_i32)])
                        if use_compact
                        else out_i32
                    )
                    g2_i64 = arith.shli(arith.extsi(i64, src_i32), arith.constant(i64, 1))

                    def _emit_pack() -> None:
                        gi = arith.index_cast(idx_ty, src_i32)
                        gb_i64 = arith.muli(
                            arith.extsi(i64, out_i32), arith.constant(i64, aos_stride)
                        )
                        g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                        gc = gi if cdim == 1 else arith.muli(gi, arith.constant(idx_ty, cdim))

                        mx, my = _ptx_ld_global_v2_f32(m2d_ir, g2_i64)
                        c0 = memref_d.load(con_ir, [g3])
                        c1 = memref_d.load(con_ir, [arith.addi(g3, arith.constant(idx_ty, 1))])
                        c2 = memref_d.load(con_ir, [arith.addi(g3, arith.constant(idx_ty, 2))])
                        op = memref_d.load(opa_ir, [gi])
                        cols = [
                            memref_d.load(
                                col_ir,
                                [gc if c == 0 else arith.addi(gc, arith.constant(idx_ty, c))],
                            )
                            for c in range(cdim)
                        ]
                        if sh_refs:
                            means_ir, vm_ir, shn_ir, degree_ir = sh_refs
                            # Match the dense split SH forward's DC multiply and FMA order,
                            # skipping means/viewmat/rsqrt and inactive shN loads per band.
                            cols = [arith.mulf(arith.constant(f32, float(SH_C0)), v) for v in cols]
                            act_deg = memref_d.load(degree_ir, [arith.constant(idx_ty, 0)])
                            if_d1 = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.sge, act_deg, arith.constant(i32, 1)
                                ),
                                [f32, f32, f32],
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_d1.then_block):
                                bases = _mlir_view_sh_bases(
                                    means_ir, g3, vm_ir, c0_i32, True, 3, None
                                )
                                shn_base = arith.muli(gi, arith.constant(idx_ty, 45))

                                def _accum_band(
                                    cur: list[ir.Value], k_lo: int, k_hi: int
                                ) -> list[ir.Value]:
                                    out_c = list(cur)
                                    for k in range(k_lo, k_hi):
                                        basis = bases[1 + k]
                                        for ch in range(3):
                                            off = arith.addi(
                                                shn_base, arith.constant(idx_ty, 3 * k + ch)
                                            )
                                            coeff = memref_d.load(shn_ir, [off])
                                            out_c[ch] = math_d.fma(basis, coeff, out_c[ch])
                                    return out_c

                                c_d1 = _accum_band(cols, 0, 3)
                                if_d2 = scf.IfOp(
                                    arith.cmpi(
                                        arith.CmpIPredicate.sge, act_deg, arith.constant(i32, 2)
                                    ),
                                    [f32, f32, f32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_d2.then_block):
                                    c_d2 = _accum_band(c_d1, 3, 8)
                                    if_d3 = scf.IfOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.sge, act_deg, arith.constant(i32, 3)
                                        ),
                                        [f32, f32, f32],
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_d3.then_block):
                                        scf.yield_(_accum_band(c_d2, 8, 15))
                                    with ir.InsertionPoint(if_d3.else_block):
                                        scf.yield_(c_d2)
                                    scf.yield_(list(if_d3.results))
                                with ir.InsertionPoint(if_d2.else_block):
                                    scf.yield_(c_d1)
                                scf.yield_(list(if_d2.results))
                            with ir.InsertionPoint(if_d1.else_block):
                                scf.yield_(cols)
                            cols = list(if_d1.results)
                            for ch, val in enumerate(cols):
                                shifted = arith.addf(val, arith.constant(f32, 0.5))
                                cols[ch] = arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, shifted, c0_f32),
                                    shifted,
                                    c0_f32,
                                )
                        scale_aos = tile_size == 16 and cull_slot is not None
                        if scale_aos:
                            assert cull_slot is not None
                            c_nh = arith.constant(f32, float(_NEG_HALF_LOG2E))
                            c_nl = arith.constant(f32, float(_NEG_LOG2E))
                            cull_e = arith.mulf(_mlir_cull_limit(c0, c1, c2, op), c_nl)
                            s0 = arith.mulf(c0, c_nh)
                            s1 = arith.mulf(c1, c_nl)
                            s2 = arith.mulf(c2, c_nh)
                            vals: list[ir.Value] = [mx, my, s0, s1, s2, op, *cols]
                        else:
                            vals = [mx, my, c0, c1, c2, op, *cols]
                        while len(vals) < aos_stride:
                            vals.append(c0_f32)
                        if use_compact and gid_slot is not None:
                            vals[gid_slot] = arith.bitcast(f32, src_i32)
                        if cull_slot is not None:
                            if tile_size == 8:
                                vals[cull_slot], vals[cull_slot + 1] = _mlir_cull_extents(
                                    c0, c1, c2, op
                                )
                            else:
                                vals[cull_slot] = cull_e
                        if use_bw_v8:
                            for v_i in range(aos_stride // 8):
                                off_i64 = (
                                    gb_i64
                                    if v_i == 0
                                    else arith.addi(gb_i64, arith.constant(i64, v_i * 8))
                                )
                                _ptx_st_global_v8_f32(*vals[v_i * 8 : v_i * 8 + 8], out_ir, off_i64)
                        else:
                            for v_i in range(aos_stride // 4):
                                off_i64 = (
                                    gb_i64
                                    if v_i == 0
                                    else arith.addi(gb_i64, arith.constant(i64, v_i * 4))
                                )
                                _ptx_st_global_v4_f32(
                                    vals[v_i * 4],
                                    vals[v_i * 4 + 1],
                                    vals[v_i * 4 + 2],
                                    vals[v_i * 4 + 3],
                                    out_ir,
                                    off_i64,
                                )

                    if use_radii:
                        rx, ry = _ptx_ld_global_v2_i32(rad_ir, g2_i64)
                        vis = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                            arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                        )
                        if_vis = scf.IfOp(vis)
                        with ir.InsertionPoint(if_vis.then_block):
                            _emit_pack()
                            scf.yield_([])
                    else:
                        _emit_pack()
                    scf.yield_([])
                scf.yield_([])

        _pack(*refs, block_id_arg)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m_count * aos_stride,), jnp.float32),
        grid=(cdiv(m_count, 256),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(m2d_1d, con_1d, col_1d, opa_1d, ord_arg, cnt_arg, rad_arg, *sh_args)


def _store_rgb_warp_grads(
    grads: list[ir.Value], lane: ir.Value, row_base_u32: ir.Value, warp: ir.Value
) -> None:
    """Reduce 9 (RGB) or 11 (RGB+absgrad) warp fields and store ``[k, field, warp]``.

    Fields ``>= 8`` rotate their warp slot by ``(warp + 1) & 3`` so field 8/9/10 never
    collide on the same SMEM bank as field 0/1/2 (eliminates 2-way STS bank conflicts).
    """
    n_f = len(grads)
    assert n_f in (9, 11)
    i32 = ir.IntegerType.get_signless(32)
    zero = arith.constant(i32, 0)
    one = arith.constant(i32, 1)
    two = arith.constant(i32, 2)
    three = arith.constant(i32, 3)
    # Pair fields by lane bit at each step. For 9 fields: 9→5→3→2→1 (12 shfl).
    # For 11 fields: 11→6→3→2→1 (13 shfl).
    level = grads
    for delta in (16, 8, 4, 2):
        upper = arith.cmpi(
            arith.CmpIPredicate.ne, arith.andi(lane, arith.constant(i32, delta)), zero
        )
        half = len(level) // 2
        merged = []
        for j in range(half):
            a, b = level[j], level[j + half]
            keep = arith.select(upper, b, a)
            send = arith.select(upper, a, b)
            merged.append(arith.addf(keep, _shfl_bfly(send, delta)))
        if len(level) % 2:
            tail = level[-1]
            merged.append(arith.addf(tail, _shfl_bfly(tail, delta)))
        level = merged
    value = arith.addf(level[0], _shfl_bfly(level[0], 1))

    first = arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane, three), zero)
    w_rot = arith.andi(arith.addi(warp, one), three)
    if n_f == 9:
        # Lanes 0,4,...,28 write fields 0..7. Only lane 2 writes the replicated tail (field 8).
        extra = arith.cmpi(arith.CmpIPredicate.eq, lane, two)
        if_st = scf.IfOp(arith.ori(first, extra))
        with ir.InsertionPoint(if_st.then_block):
            field = arith.select(extra, arith.constant(i32, 8), arith.shrui(lane, two))
            w_slot = arith.select(extra, w_rot, warp)
            slot_i32 = arith.ori(arith.shli(field, two), w_slot)
            _ptx_st_shared_f32(value, _smem_addr_u32(row_base_u32, slot_i32))
            scf.yield_([])
    else:
        # Lanes 0,4,...,28 hold fields {0,1,3,4,5,6,8,9} = q + (q>>2) + ((q>>1)&1).
        # Lanes 2, 18, 10 hold the three tail fields 2, 7, 10 respectively.
        l2 = arith.cmpi(arith.CmpIPredicate.eq, lane, two)
        l10 = arith.cmpi(arith.CmpIPredicate.eq, lane, arith.constant(i32, 10))
        l18 = arith.cmpi(arith.CmpIPredicate.eq, lane, arith.constant(i32, 18))
        extra = arith.ori(arith.ori(l2, l10), l18)
        if_st = scf.IfOp(arith.ori(first, extra))
        with ir.InsertionPoint(if_st.then_block):
            q = arith.shrui(lane, two)
            b4 = arith.shrui(q, two)
            b3 = arith.andi(arith.shrui(q, one), one)
            f_first = arith.addi(arith.addi(q, b4), b3)
            f_extra = arith.select(
                l10,
                arith.constant(i32, 10),
                arith.select(l18, arith.constant(i32, 7), two),
            )
            field = arith.select(first, f_first, f_extra)
            is_hi = arith.cmpi(arith.CmpIPredicate.uge, field, arith.constant(i32, 8))
            w_slot = arith.select(is_hi, w_rot, warp)
            slot_i32 = arith.ori(arith.shli(field, two), w_slot)
            _ptx_st_shared_f32(value, _smem_addr_u32(row_base_u32, slot_i32))
            scf.yield_([])


def _backward_3dgs_pallas_fused(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    final_t_1d: Array,
    last_local_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    packed_1d: Array,
    zero_bufs: tuple[Array, ...],
    *,
    zero_sizes: list[int],
    n_imgs: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    compute_absgrad: bool,
    has_alpha_grad: bool,
    use_aos: bool,
    aos_stride: int,
    deterministic: bool = False,
    det_perm: DetPerm | None = None,
    gid_slot: int | None = None,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    zero_radii_1d: Array | None = None,
    mask_sh_grad: bool = False,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Fused MLIR 8x8 quadrant backward kernel with packed warp reduction & double-buffered cp.async.

    With ``deterministic`` the kernel adds no floats atomically. Each tile writes its background
    partial sum to its own slot, and with ``det_perm`` each flush writes the pair's gradients to
    row ``det_perm.rows[pos]`` and marks the row in a zero-initialized ``flags`` buffer. Both live
    at the end of ``zero_bufs`` (``[..., bg partials, flags]``). ``_fixed_order_sum`` and
    ``_det_reduce_rows_pallas`` then add them in an order that does not depend on scheduling.
    """
    det = det_perm is not None  # rows mode; needs pairs, so ``n_isects > 0``
    det_bg = deterministic and has_bg
    if det:
        assert deterministic and use_aos
    # Row layout = flush order: means2d (2), conic (3), opacity, colors (cdim)[, absgrad (2)].
    n_row = 6 + cdim + (2 if compute_absgrad else 0)
    n_extra_out = 1 if det else 0  # the uninitialized rows buffer
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _BWD_CHUNK
    n_attr = 6 + cdim
    n_fields = 6 + cdim + (2 if compute_absgrad else 0)
    grad_stride = n_fields | 1
    # 9..12 fields reduce cheaper as 8 + rest than padded to one 16-wide butterfly.
    red_group_sz = 8 if 9 <= n_fields <= 12 else 16
    n_grad_bufs = len(zero_sizes)
    last_isect = max(n_isects - 1, 0)
    n_vecs = aos_stride // 4
    cull_slot = _aos_cull_slot_3dgs(cdim, aos_stride) if use_aos else None

    # Pass ONLY live read-only buffers so unused 64-bit GMEM pointers never occupy kernel params/regs.
    ro_arrays: list[Array] = [off_1d, fid_1d, final_t_1d, last_local_1d, v_rgb_1d]
    if use_aos:
        ro_arrays.append(packed_1d)
    else:
        ro_arrays.extend((m2d_1d, con_1d, col_1d, opa_1d))
    if has_bg:
        ro_arrays.append(bg_1d)
    if has_mask:
        ro_arrays.append(msk_1d)
    if has_alpha_grad:
        ro_arrays.append(v_alpha_1d)
    if det:
        assert det_perm is not None
        ro_arrays.append(det_perm.rows)
    use_split = (not det) and split_state is not None and split_max_ckpts > 0
    # In the fused trainer's RGB pass the pixel cotangent g is constant throughout
    # traversal. Carry dot(g, back_rgb) instead of three running color sums. Keep
    # RGB checkpoints and color gradients, and the original order in deterministic mode.
    scalar_back = (
        zero_radii_1d is not None
        and use_aos
        and cdim == 3
        and not (deterministic or has_bg or has_alpha_grad or has_mask)
    )
    back_dim = 1 if scalar_back else cdim
    n_ck_ch = 1 + cdim
    if use_split:
        assert split_state is not None
        ro_arrays.extend(split_state)
    has_to = tile_order_1d is not None
    if tile_order_1d is not None:
        ro_arrays.append(tile_order_1d)
    n_ro = len(ro_arrays)
    grid_tiles = (split_max_ckpts + total_tiles) if use_split else total_tiles

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs + n_extra_out]
        scratch_refs = k_args[n_ro + 2 * n_grad_bufs + n_extra_out :]
        if has_to:
            tile_global_arg = jnp.int32(0)
        else:
            raw_bid = mgpu_program_id(0)
            raw_tg = (
                jnp.maximum(raw_bid - jnp.int32(split_max_ckpts), jnp.int32(0))
                if use_split
                else raw_bid
            )
            if n_imgs == 1:
                ty_s, tx_s = mgpu_planar_snake_2d(raw_tg, th, tw, tile_width=8)
                tile_global_arg = ty_s * jnp.int32(tw) + tx_s
            else:
                ntpi_c = jnp.int32(num_tiles_per_img)
                img_s = raw_tg // ntpi_c
                ty_s, tx_s = mgpu_planar_snake_2d(raw_tg % ntpi_c, th, tw, tile_width=8)
                tile_global_arg = img_s * ntpi_c + ty_s * jnp.int32(tw) + tx_s

        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *((_REF_RW,) * n_grad_bufs),
            *((_REF_WO,) * n_extra_out),
            *((_REF_RW,) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_bwd(ctx, *ir_args):
            del ctx
            off_ir, fid_ir, ft_ir, ll_ir, vrgb_ir = ir_args[:5]
            ri = 5
            if use_aos:
                packed_ir = ir_args[ri]
                m2d_ir = con_ir = col_ir = opa_ir = None
                ri += 1
            else:
                m2d_ir, con_ir, col_ir, opa_ir = ir_args[ri : ri + 4]
                packed_ir = None
                ri += 4
            bg_ir = ir_args[ri] if has_bg else None
            if has_bg:
                ri += 1
            msk_ir = ir_args[ri] if has_mask else None
            if has_mask:
                ri += 1
            va_ir = ir_args[ri] if has_alpha_grad else None

            g_out = ir_args[n_ro : n_ro + n_grad_bufs]
            g_m2d_ir, g_con_ir, g_col_ir, g_opa_ir = g_out[:4]
            cur_o = 4
            g_bg_ir = g_out[cur_o] if has_bg else None
            if has_bg:
                cur_o += 1
            g_abs_ir = g_out[cur_o] if compute_absgrad else None
            # Deterministic mode: [..., bg partials (det_bg), flags (det)] + the rows output (det).
            flags_ir = g_out[n_grad_bufs - 1] if det else None
            bg_part_ir = g_out[n_grad_bufs - 1 - int(det)] if det_bg else None
            rows_ir = ir_args[n_ro + n_grad_bufs] if det else None
            to_ir = ir_args[n_ro - 1] if has_to else None
            split_base = n_ro - int(has_to) - (5 if use_split else 0)
            if use_split:
                (
                    out_rgb_ro_ir,
                    ckpt_cnt_ro_ir,
                    ckpt_meta_ro_ir,
                    ckpt_buf_ro_ir,
                    tile_lseg_ro_ir,
                ) = ir_args[split_base : split_base + 5]
            else:
                out_rgb_ro_ir = ckpt_cnt_ro_ir = ckpt_meta_ro_ir = None
                ckpt_buf_ro_ir = tile_lseg_ro_ir = None
            det_rows_ir = ir_args[split_base - 1] if det else None

            smem_ir = ir_args[n_ro + n_grad_bufs + n_extra_out : -1]
            if scalar_back:
                s_aos_ir, s_idx_ir, s_grad_ir, s_wmax_ir = smem_ir
                s_attr_ir = s_whit_ir = None
            elif use_aos:
                s_aos_ir, s_idx_ir, s_grad_ir, s_whit_ir, s_wmax_ir = smem_ir[:5]
                s_attr_ir = None
            else:
                s_idx_ir, s_attr_ir, s_grad_ir, s_whit_ir, s_wmax_ir = smem_ir[:5]
                s_aos_ir = None
            s_wbg_ir = smem_ir[5] if has_bg else None

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            raw_bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            if use_split:
                assert (
                    ckpt_cnt_ro_ir is not None
                    and ckpt_meta_ro_ir is not None
                    and tile_lseg_ro_ir is not None
                )
                if scalar_back and has_to and n_imgs == 1:
                    # Swap the lightest third of LPT tails with the first checkpoint slots.
                    # Short tiles can then finish behind the fixed-length segments. Swap
                    # equal ranges even when some slots are empty; no count load needed.
                    span = min(total_tiles // 3, split_max_ckpts)
                    width_i32 = arith.constant(i32, span)
                    pos = arith.subi(raw_bid_i32, arith.constant(i32, total_tiles - span))
                    swapped = arith.select(
                        arith.cmpi(arith.CmpIPredicate.ult, pos, width_i32),
                        arith.addi(raw_bid_i32, width_i32),
                        arith.subi(raw_bid_i32, width_i32),
                    )
                    raw_bid_i32 = arith.select(
                        arith.cmpi(arith.CmpIPredicate.ult, pos, arith.constant(i32, 2 * span)),
                        swapped,
                        raw_bid_i32,
                    )
                cta_active, tile_global, seg_start, seg_end, ckpt_slot = _mlir_splitk_dispatch_bwd(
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
                    allow_double_stride=True,
                )
                if_act_cta = scf.IfOp(cta_active)
                _cta_ir_stack.enter_context(ir.InsertionPoint(if_act_cta.then_block))
                _cta_ir_stack.callback(scf.yield_, [])
            else:
                tile_global = (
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

            # 32-bit SMEM base addresses (avoids 64-bit %rd address regs in inner reverse loop!).
            b_aos = _smem_base_u32(s_aos_ir) if s_aos_ir is not None else None
            b_attr = _smem_base_u32(s_attr_ir) if s_attr_ir is not None else None
            b_idx = _smem_base_u32(s_idx_ir)
            b_grad = _smem_base_u32(s_grad_ir)
            b_whit = _smem_base_u32(s_whit_ir) if s_whit_ir is not None else None
            b_wmax = _smem_base_u32(s_wmax_ir)
            b_wbg = _smem_base_u32(s_wbg_ir) if s_wbg_ir is not None else None

            c32_i32 = arith.constant(i32, chunk_sz)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            cm1_f32 = arith.constant(f32, -1.0)
            c_neg_log2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))

            c_ntpi = arith.constant(i32, num_tiles_per_img)
            img_id = arith.divui(tile_global, c_ntpi)
            tile_local = arith.subi(tile_global, arith.muli(img_id, c_ntpi))
            c_tw = arith.constant(i32, tw)
            ty = arith.divui(tile_local, c_tw)
            tx = arith.subi(tile_local, arith.muli(ty, c_tw))

            wx = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
            wy = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 8))
            wx_base = arith.addi(arith.muli(tx, arith.constant(i32, 16)), wx)
            wy_base = arith.addi(arith.muli(ty, arith.constant(i32, 16)), wy)
            w_cx = arith.addf(arith.sitofp(f32, wx_base), arith.constant(f32, 4.0))
            w_cy = arith.addf(arith.sitofp(f32, wy_base), arith.constant(f32, 4.0))
            # Split each 8x8 quadrant into contiguous top/bottom 8x4 halves for
            # coalesced 8-pixel loads and independent per-half warp culling.
            lx = arith.andi(lane, arith.constant(i32, 7))
            ly0 = arith.shrui(lane, arith.constant(i32, 3))
            px_i = arith.addi(wx_base, lx)
            py0_i = arith.addi(wy_base, ly0)
            py1_i = arith.addi(py0_i, arith.constant(i32, 4))

            in_x = arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width))
            in0 = arith.andi(
                in_x, arith.cmpi(arith.CmpIPredicate.slt, py0_i, arith.constant(i32, height))
            )
            in1 = arith.andi(
                in_x, arith.cmpi(arith.CmpIPredicate.slt, py1_i, arith.constant(i32, height))
            )
            pix0_idx = arith.addi(
                arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                        arith.index_cast(idx_ty, py0_i),
                    ),
                    c_w_idx,
                ),
                arith.index_cast(idx_ty, px_i),
            )
            pix1_idx = arith.addi(pix0_idx, arith.constant(idx_ty, 4 * width))
            px_f = arith.addf(arith.sitofp(f32, px_i), c05_f32)
            py0_f = arith.addf(arith.sitofp(f32, py0_i), c05_f32)

            tile_idx = arith.index_cast(idx_ty, tile_global)
            start = memref_d.load(off_ir, [tile_idx])
            if has_mask:
                assert msk_ir is not None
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
            pix_vrs: list[list[ir.Value]] = []
            pix_res_tys = [i32, f32, *([f32] if has_alpha_grad else []), *([f32] * cdim)]
            for in_p, pix_p in ((in0, pix0_idx), (in1, pix1_idx)):
                if_in = scf.IfOp(in_p, pix_res_tys, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    base_p = pix_p if cdim == 1 else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                    vr_p = [
                        memref_d.load(
                            vrgb_ir,
                            [base_p if c == 0 else arith.addi(base_p, arith.constant(idx_ty, c))],
                        )
                        for c in range(cdim)
                    ]
                    has_g_p = arith.cmpf(arith.CmpFPredicate.UNE, vr_p[0], c0_f32)
                    for c_g in range(1, cdim):
                        has_g_p = arith.ori(
                            has_g_p, arith.cmpf(arith.CmpFPredicate.UNE, vr_p[c_g], c0_f32)
                        )
                    if has_alpha_grad:
                        assert va_ir is not None
                        va_p = memref_d.load(va_ir, [pix_p])
                        has_g_p = arith.ori(
                            has_g_p, arith.cmpf(arith.CmpFPredicate.UNE, va_p, c0_f32)
                        )
                    if_hg = scf.IfOp(has_g_p, [i32, f32], has_else=True)
                    with ir.InsertionPoint(if_hg.then_block):
                        scf.yield_([memref_d.load(ll_ir, [pix_p]), memref_d.load(ft_ir, [pix_p])])
                    with ir.InsertionPoint(if_hg.else_block):
                        scf.yield_([cm1_i32, c1_f32])
                    ml_p, tf_p = if_hg.results[0], if_hg.results[1]
                    if has_alpha_grad:
                        scf.yield_([ml_p, tf_p, va_p, *vr_p])
                    else:
                        scf.yield_([ml_p, tf_p, *vr_p])
                with ir.InsertionPoint(if_in.else_block):
                    if has_alpha_grad:
                        scf.yield_([cm1_i32, c1_f32, c0_f32, *([c0_f32] * cdim)])
                    else:
                        scf.yield_([cm1_i32, c1_f32, *([c0_f32] * cdim)])
                vals = list(if_in.results)
                ml_masked = (
                    arith.select(msk_ok, vals[0], cm1_i32) if msk_ok is not None else vals[0]
                )
                pix_lasts.append(ml_masked)
                pix_tfs.append(vals[1])
                if has_alpha_grad:
                    pix_vas.append(vals[2])
                    pix_vrs.append(vals[3:])
                else:
                    pix_vas.append(c0_f32)
                    pix_vrs.append(vals[2:])

            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32)
            bg_dots = [c0_f32, c0_f32]
            bg_cs: list[ir.Value] = []
            if has_bg:
                assert bg_ir is not None and g_bg_ir is not None and b_wbg is not None
                bg_base_i32 = img_id if cdim == 1 else arith.muli(img_id, arith.constant(i32, cdim))
                bg_base_idx = arith.index_cast(idx_ty, bg_base_i32)
                wbg_w_addr = _smem_addr_u32(b_wbg, warp)
                for c in range(cdim):
                    bg_c = memref_d.load(
                        bg_ir,
                        [
                            bg_base_idx
                            if c == 0
                            else arith.addi(bg_base_idx, arith.constant(idx_ty, c))
                        ],
                    )
                    bg_cs.append(bg_c)
                    bg_dots[0] = math_d.fma(bg_c, pix_vrs[0][c], bg_dots[0])
                    bg_dots[1] = math_d.fma(bg_c, pix_vrs[1][c], bg_dots[1])
                    wbg = math_d.fma(
                        pix_tfs[0],
                        pix_vrs[0][c],
                        arith.mulf(pix_tfs[1], pix_vrs[1][c]),
                    )
                    wbg = _mlir_warp_sum_f32(wbg)
                    if_l0_bg = scf.IfOp(is_l0)
                    with ir.InsertionPoint(if_l0_bg.then_block):
                        _ptx_st_shared_f32(wbg, wbg_w_addr, c * 4 * 4)
                        scf.yield_([])

            if n_isects > 0:
                wm_top_v = _ptx_redux_max_s32(pix_lasts[0])
                wm_bot_v = _ptx_redux_max_s32(pix_lasts[1])
                warp_max = arith.maxsi(wm_top_v, wm_bot_v)
                if_l0_mx = scf.IfOp(is_l0)
                with ir.InsertionPoint(if_l0_mx.then_block):
                    _ptx_st_shared_i32(warp_max, _smem_addr_u32(b_wmax, warp))
                    _ptx_st_shared_f32(w_cx, _smem_addr_u32(b_wmax, warp), 16)
                    _ptx_st_shared_f32(w_cy, _smem_addr_u32(b_wmax, warp), 32)
                    _ptx_st_shared_i32(wm_top_v, _smem_addr_u32(b_wmax, warp), 56)
                    _ptx_st_shared_i32(wm_bot_v, _smem_addr_u32(b_wmax, warp), 72)
                    scf.yield_([])
                if_t0_st = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0_st.then_block):
                    _ptx_st_shared_i32(start, b_wmax, 48)
                    _ptx_st_shared_i32(seg_start, b_wmax, 52)
                    scf.yield_([])

            if has_bg or n_isects > 0:
                gpu_d.barrier()

            if has_bg:
                assert g_bg_ir is not None and b_wbg is not None
                is_final_seg = (
                    arith.cmpi(arith.CmpIPredicate.slt, ckpt_slot, c0_i32) if use_split else c1_i1
                )
                if_bg_ch = scf.IfOp(
                    arith.andi(
                        is_final_seg,
                        arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, cdim)),
                    )
                )
                with ir.InsertionPoint(if_bg_ch.then_block):
                    ch_addr = _smem_addr_u32(b_wbg, arith.shli(tid_i32, arith.constant(i32, 2)))
                    bg_sum = _ptx_ld_shared_f32(ch_addr, 0)
                    for w in range(1, 4):
                        bg_sum = arith.addf(bg_sum, _ptx_ld_shared_f32(ch_addr, w * 4))
                    if_nz_bg = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, bg_sum, c0_f32))
                    with ir.InsertionPoint(if_nz_bg.then_block):
                        if det_bg:
                            assert bg_part_ir is not None
                            slot_bg = arith.addi(
                                arith.muli(tile_global, arith.constant(i32, cdim)), tid_i32
                            )
                            memref_d.store(bg_sum, bg_part_ir, [arith.index_cast(idx_ty, slot_bg)])
                        else:
                            _emit_atomic_add_elem(
                                g_bg_ir, arith.addi(bg_base_i32, tid_i32), bg_sum, True
                            )
                        scf.yield_([])
                    scf.yield_([])

            need_tf_vabg = has_alpha_grad or has_bg
            tf_vabgs: list[ir.Value] = []
            for p in range(2):
                if has_alpha_grad:
                    term = arith.subf(pix_vas[p], bg_dots[p]) if has_bg else pix_vas[p]
                    tf_vabgs.append(arith.mulf(pix_tfs[p], term))
                elif has_bg:
                    tf_vabgs.append(arith.mulf(cm1_f32, arith.mulf(pix_tfs[p], bg_dots[p])))
                else:
                    tf_vabgs.append(c0_f32)

            if n_isects > 0:
                block_max_last = _ptx_ld_shared_i32(b_wmax, 0)
                for w in range(1, 4):
                    block_max_last = arith.maxsi(block_max_last, _ptx_ld_shared_i32(b_wmax, w * 4))

                flush_targets: list[tuple[bool, ir.Value, int, int]] = [
                    (False, g_m2d_ir, 2, 0),
                    (False, g_m2d_ir, 2, 1),
                    (False, g_con_ir, 3, 0),
                    (False, g_con_ir, 3, 1),
                    (False, g_con_ir, 3, 2),
                    (False, g_opa_ir, 1, 0),
                    *[(False, g_col_ir, cdim, c) for c in range(cdim)],
                ]
                if compute_absgrad:
                    assert g_abs_ir is not None
                    flush_targets.extend(((False, g_abs_ir, 2, 0), (False, g_abs_ir, 2, 1)))

                def _issue_rev_aos_chunk(buf_slot: ir.Value, b_step_v: ir.Value) -> None:
                    assert b_aos is not None and packed_ir is not None
                    buf_off = arith.muli(buf_slot, c32_i32)
                    if_vecs = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.slt, warp, arith.constant(i32, n_vecs))
                    )
                    with ir.InsertionPoint(if_vecs.then_block):
                        start_s = _ptx_ld_shared_i32(b_wmax, 48)
                        seg_st_s = _ptx_ld_shared_i32(b_wmax, 52)
                        p_step = arith.subi(b_step_v, lane)
                        g_pos = arith.addi(start_s, p_step)
                        p_valid = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sge, p_step, seg_st_s),
                            arith.cmpi(
                                arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)
                            ),
                        )
                        if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_pvalid.then_block):
                            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                        with ir.InsertionPoint(if_pvalid.else_block):
                            scf.yield_([cm1_i32])
                        p_gid = if_pvalid.results[0]
                        s_idx_i32 = arith.addi(buf_off, lane)
                        if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                        with ir.InsertionPoint(if_w0.then_block):
                            _ptx_st_shared_i32(p_gid, _smem_addr_u32(b_idx, s_idx_i32))
                            scf.yield_([])
                        if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32))
                        with ir.InsertionPoint(if_pg.then_block):
                            s_aos_u32 = _smem_addr_u32(
                                b_aos,
                                arith.addi(
                                    arith.muli(s_idx_i32, arith.constant(i32, aos_stride)),
                                    arith.shli(warp, arith.constant(i32, 2)),
                                ),
                            )
                            g_off_i64 = arith.addi(
                                arith.muli(
                                    arith.extsi(i64, p_gid), arith.constant(i64, aos_stride)
                                ),
                                arith.extsi(i64, arith.shli(warp, arith.constant(i32, 2))),
                            )
                            _ptx_cp_async_16_u32(s_aos_u32, packed_ir, g_off_i64)
                            scf.yield_([])
                        scf.yield_([])
                    _ptx_cp_async_commit()

                seg_top = (
                    arith.minsi(block_max_last, arith.subi(seg_end, c1_i32))
                    if use_split
                    else block_max_last
                )

                def _emit_bwd_loop() -> None:
                    def _dot_pixel_grad(pixel: int, rgb: list[ir.Value]) -> ir.Value:
                        dot = c0_f32
                        for c in range(cdim):
                            dot = math_d.fma(rgb[c], pix_vrs[pixel][c], dot)
                        return dot

                    if use_split:
                        assert out_rgb_ro_ir is not None and ckpt_buf_ro_ir is not None
                        is_int_seg = arith.cmpi(arith.CmpIPredicate.sge, ckpt_slot, c0_i32)
                        ch_want = list(range(n_ck_ch))
                        lpix0 = arith.ori(
                            arith.shli(arith.addi(wy, ly0), arith.constant(i32, 4)),
                            arith.addi(wx, lx),
                        )
                        lpix1 = arith.addi(lpix0, arith.constant(i32, 64))
                        p_res: list[list[ir.Value]] = []
                        for p, (in_p, pix_p, lpix_p) in enumerate(
                            ((in0, pix0_idx, lpix0), (in1, pix1_idx, lpix1))
                        ):
                            need_ck = arith.andi(
                                is_int_seg,
                                arith.andi(
                                    in_p, arith.cmpi(arith.CmpIPredicate.sge, pix_lasts[p], seg_end)
                                ),
                            )
                            if_cp = scf.IfOp(need_ck, [f32] * (1 + back_dim), has_else=True)
                            with ir.InsertionPoint(if_cp.then_block):
                                loaded = _mlir_splitk_load_planes(
                                    ckpt_buf_ro_ir, ckpt_slot, lpix_p, n_ck_ch, ch_want
                                )
                                p_base = (
                                    pix_p
                                    if cdim == 1
                                    else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                                )
                                ib: list[ir.Value] = []
                                for c in range(cdim):
                                    orgb = memref_d.load(
                                        out_rgb_ro_ir,
                                        [
                                            p_base
                                            if c == 0
                                            else arith.addi(p_base, arith.constant(idx_ty, c))
                                        ],
                                    )
                                    nobg = (
                                        arith.subf(orgb, arith.mulf(pix_tfs[p], bg_cs[c]))
                                        if has_bg
                                        else orgb
                                    )
                                    ib.append(arith.subf(nobg, loaded[1 + c]))
                                if scalar_back:
                                    ib = [_dot_pixel_grad(p, ib)]
                                scf.yield_([loaded[0], *ib])
                            with ir.InsertionPoint(if_cp.else_block):
                                scf.yield_([pix_tfs[p], *([c0_f32] * back_dim)])
                            p_res.append(list(if_cp.results))
                        init_tb = [p_res[0][0], p_res[1][0], *p_res[0][1:], *p_res[1][1:]]
                    else:
                        init_tb = [pix_tfs[0], pix_tfs[1], *([c0_f32] * (2 * back_dim))]

                    in_tys = [f32] * (2 + 2 * back_dim)
                    if use_aos:
                        iter_types = [i32, i32, *in_tys]
                        init_vals = [seg_top, c0_i32, *init_tb]
                    else:
                        iter_types = [i32, *in_tys]
                        init_vals = [seg_top, *init_tb]
                    w_loop = scf.WhileOp(iter_types, init_vals)
                    w_before = w_loop.before.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_before):
                        b_step = w_before.arguments[0]
                        scf.condition(
                            arith.cmpi(
                                arith.CmpIPredicate.sge, b_step, _ptx_ld_shared_i32(b_wmax, 52)
                            ),
                            list(w_before.arguments),
                        )
                    w_after = w_loop.after.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_after):
                        base_step = w_after.arguments[0]
                        cur_buf = w_after.arguments[1] if use_aos else c0_i32
                        f_base = 2 if use_aos else 1
                        t0_w = w_after.arguments[f_base]
                        t1_w = w_after.arguments[f_base + 1]
                        b0_w = list(w_after.arguments[f_base + 2 : f_base + 2 + back_dim])
                        b1_w = list(w_after.arguments[f_base + 2 + back_dim :])

                        # 1. Stage prefetch (double-buffered cp.async or SoA)
                        next_step = arith.subi(base_step, c32_i32)
                        if use_aos:
                            has_next = arith.cmpi(
                                arith.CmpIPredicate.sge,
                                next_step,
                                _ptx_ld_shared_i32(b_wmax, 52),
                            )
                            nxt_buf = arith.subi(c1_i32, cur_buf)
                            if_issue = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_issue.then_block):
                                _issue_rev_aos_chunk(nxt_buf, next_step)
                                if not scalar_back:
                                    nxt_wh_i32 = arith.addi(
                                        arith.muli(nxt_buf, arith.constant(i32, 4 * chunk_sz)),
                                        tid_i32,
                                    )
                                    _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, nxt_wh_i32))
                                scf.yield_([])
                            cur_off_i32 = arith.muli(cur_buf, c32_i32)
                            cur_whit_base_i32: ir.Value | None = (
                                None
                                if scalar_back
                                else arith.muli(cur_buf, arith.constant(i32, 4 * chunk_sz))
                            )
                        else:
                            assert (
                                b_attr is not None
                                and m2d_ir is not None
                                and con_ir is not None
                                and col_ir is not None
                                and opa_ir is not None
                            )
                            _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, tid_i32))
                            has_next = c0_i1
                            nxt_buf = c0_i32
                            cur_off_i32 = c0_i32
                            cur_whit_base_i32 = None
                            p_step = arith.subi(base_step, lane)
                            g_pos = arith.addi(start, p_step)
                            p_valid = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sge, p_step, c0_i32),
                                arith.cmpi(
                                    arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)
                                ),
                            )
                            if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
                            with ir.InsertionPoint(if_pvalid.then_block):
                                scf.yield_(
                                    [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                )
                            with ir.InsertionPoint(if_pvalid.else_block):
                                scf.yield_([cm1_i32])
                            p_gid = if_pvalid.results[0]
                            p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                            p_gid_idx = arith.index_cast(idx_ty, p_gid)
                            s_attr_lane = _smem_addr_u32(b_attr, lane)

                            def _store_attr_row(row: int, val: ir.Value) -> None:
                                _ptx_st_shared_f32(val, s_attr_lane, row * chunk_sz * 4)

                            if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                            with ir.InsertionPoint(if_w0.then_block):
                                _ptx_st_shared_i32(p_gid, _smem_addr_u32(b_idx, lane))
                                if_ld0 = scf.IfOp(p_gid_ok, [f32, f32], has_else=True)
                                with ir.InsertionPoint(if_ld0.then_block):
                                    g2 = arith.muli(p_gid_idx, arith.constant(idx_ty, 2))
                                    scf.yield_(
                                        [
                                            memref_d.load(m2d_ir, [g2]),
                                            memref_d.load(
                                                m2d_ir, [arith.addi(g2, arith.constant(idx_ty, 1))]
                                            ),
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld0.else_block):
                                    scf.yield_([c0_f32, c0_f32])
                                _store_attr_row(0, if_ld0.results[0])
                                _store_attr_row(1, if_ld0.results[1])
                                scf.yield_([])

                            if_w1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32))
                            with ir.InsertionPoint(if_w1.then_block):
                                if_ld1 = scf.IfOp(p_gid_ok, [f32, f32, f32], has_else=True)
                                with ir.InsertionPoint(if_ld1.then_block):
                                    g3 = arith.muli(p_gid_idx, arith.constant(idx_ty, 3))
                                    scf.yield_(
                                        [
                                            memref_d.load(con_ir, [g3]),
                                            memref_d.load(
                                                con_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                            ),
                                            memref_d.load(
                                                con_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                            ),
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld1.else_block):
                                    scf.yield_([c0_f32, c0_f32, c0_f32])
                                _store_attr_row(2, if_ld1.results[0])
                                _store_attr_row(3, if_ld1.results[1])
                                _store_attr_row(4, if_ld1.results[2])
                                scf.yield_([])

                            w2_cols = [c for c in range(cdim) if c % 2 == 0]
                            w2_n = 1 + len(w2_cols)
                            if_w2 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 2))
                            )
                            with ir.InsertionPoint(if_w2.then_block):
                                if_ld2 = scf.IfOp(p_gid_ok, [f32] * w2_n, has_else=True)
                                with ir.InsertionPoint(if_ld2.then_block):
                                    lds2 = [memref_d.load(opa_ir, [p_gid_idx])]
                                    if w2_cols:
                                        gc_b = (
                                            p_gid_idx
                                            if cdim == 1
                                            else arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
                                        )
                                        for cc in w2_cols:
                                            lds2.append(
                                                memref_d.load(
                                                    col_ir,
                                                    [
                                                        gc_b
                                                        if cc == 0
                                                        else arith.addi(
                                                            gc_b, arith.constant(idx_ty, cc)
                                                        )
                                                    ],
                                                )
                                            )
                                    scf.yield_(lds2)
                                with ir.InsertionPoint(if_ld2.else_block):
                                    scf.yield_([c0_f32] * w2_n)
                                _store_attr_row(5, if_ld2.results[0])
                                for j, cc in enumerate(w2_cols):
                                    _store_attr_row(6 + cc, if_ld2.results[1 + j])
                                scf.yield_([])

                            w3_cols = [c for c in range(cdim) if c % 2 == 1]
                            if w3_cols:
                                if_w3 = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 3))
                                )
                                with ir.InsertionPoint(if_w3.then_block):
                                    if_ld3 = scf.IfOp(p_gid_ok, [f32] * len(w3_cols), has_else=True)
                                    with ir.InsertionPoint(if_ld3.then_block):
                                        gc_b = arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
                                        scf.yield_(
                                            [
                                                memref_d.load(
                                                    col_ir,
                                                    [arith.addi(gc_b, arith.constant(idx_ty, cc))],
                                                )
                                                for cc in w3_cols
                                            ]
                                        )
                                    with ir.InsertionPoint(if_ld3.else_block):
                                        scf.yield_([c0_f32] * len(w3_cols))
                                    for j, cc in enumerate(w3_cols):
                                        _store_attr_row(6 + cc, if_ld3.results[j])
                                    scf.yield_([])

                            gpu_d.barrier()

                        # 2. Inner 32-Gaussian reverse pass: 8x8 per-warp culling + deferred CTA flush
                        wm_c = _ptx_ld_shared_i32(_smem_addr_u32(b_wmax, warp))
                        chunk_low = arith.maxsi(
                            arith.subi(base_step, arith.constant(i32, chunk_sz - 1)), c0_i32
                        )
                        if_active_w = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.sle, chunk_low, wm_c),
                            in_tys,
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_active_w.then_block):
                            k_start = arith.maxsi(arith.subi(base_step, wm_c), c0_i32)
                            k_end = arith.minsi(arith.addi(base_step, c1_i32), c32_i32)

                            # Conservative 8x8 quadrant culling + top/bottom 8x4 half split!
                            w_cx_c = _ptx_ld_shared_f32(_smem_addr_u32(b_wmax, warp), 16)
                            w_cy_c = _ptx_ld_shared_f32(_smem_addr_u32(b_wmax, warp), 32)
                            in_k_rng = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sge, lane, k_start),
                                arith.cmpi(arith.CmpIPredicate.slt, lane, k_end),
                            )
                            if_cull = scf.IfOp(in_k_rng, [i1, i1], has_else=True)
                            with ir.InsertionPoint(if_cull.then_block):
                                slot_l = arith.addi(cur_off_i32, lane) if use_aos else lane
                                g_l = _ptx_ld_shared_i32(_smem_addr_u32(b_idx, slot_l))
                                if_gl = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, g_l, c0_i32),
                                    [i1, i1],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_gl.then_block):
                                    step_l = arith.subi(base_step, lane)
                                    wm_t_c = _ptx_ld_shared_i32(_smem_addr_u32(b_wmax, warp), 56)
                                    wm_b_c = _ptx_ld_shared_i32(_smem_addr_u32(b_wmax, warp), 72)
                                    top_step_ok = arith.cmpi(
                                        arith.CmpIPredicate.sle, step_l, wm_t_c
                                    )
                                    bot_step_ok = arith.cmpi(
                                        arith.CmpIPredicate.sle, step_l, wm_b_c
                                    )
                                    if cull_slot is not None:
                                        assert b_aos is not None
                                        sb_l = _smem_addr_u32(
                                            b_aos,
                                            arith.muli(slot_l, arith.constant(i32, aos_stride)),
                                        )
                                        top_hit, bot_hit = _mlir_subtile_hits(
                                            sb_l,
                                            cull_slot,
                                            w_cx_c,
                                            w_cy_c,
                                            split_x=False,
                                            scaled_conic=True,
                                        )
                                        rt_l = arith.andi(top_hit, top_step_ok)
                                        rb_l = arith.andi(bot_hit, bot_step_ok)
                                    elif use_aos:
                                        assert b_aos is not None
                                        sb_l = _smem_addr_u32(
                                            b_aos,
                                            arith.muli(slot_l, arith.constant(i32, aos_stride)),
                                        )
                                        mx_l, my_l, c0_l, c1_l = _ptx_ld_shared_v4_f32(sb_l, 0)
                                        c2_l, op_l = _ptx_ld_shared_v2_f32(sb_l, 16)
                                    else:
                                        assert b_attr is not None
                                        sa_l = _smem_addr_u32(b_attr, lane)
                                        mx_l = _ptx_ld_shared_f32(sa_l, 0)
                                        my_l = _ptx_ld_shared_f32(sa_l, chunk_sz * 4)
                                        c0_l = _ptx_ld_shared_f32(sa_l, 2 * chunk_sz * 4)
                                        c1_l = _ptx_ld_shared_f32(sa_l, 3 * chunk_sz * 4)
                                        c2_l = _ptx_ld_shared_f32(sa_l, 4 * chunk_sz * 4)
                                        op_l = _ptx_ld_shared_f32(sa_l, 5 * chunk_sz * 4)
                                    if cull_slot is None:
                                        reach_l = _mlir_reaches_rect(
                                            mx_l,
                                            my_l,
                                            c0_l,
                                            c1_l,
                                            c2_l,
                                            op_l,
                                            w_cx_c,
                                            w_cy_c,
                                            3.5,
                                            3.5,
                                        )
                                        rt_l = arith.andi(reach_l, top_step_ok)
                                        rb_l = arith.andi(reach_l, bot_step_ok)
                                    scf.yield_([rt_l, rb_l])
                                with ir.InsertionPoint(if_gl.else_block):
                                    scf.yield_([c0_i1, c0_i1])
                                scf.yield_([if_gl.results[0], if_gl.results[1]])
                            with ir.InsertionPoint(if_cull.else_block):
                                scf.yield_([c0_i1, c0_i1])
                            mask_top0 = _ptx_vote_ballot(if_cull.results[0])
                            mask_bot0 = _ptx_vote_ballot(if_cull.results[1])
                            b_aos_c = (
                                _smem_addr_u32(
                                    b_aos, arith.muli(cur_off_i32, arith.constant(i32, aos_stride))
                                )
                                if use_aos and b_aos is not None
                                else None
                            )
                            k_tys = [i32, i32, *in_tys]
                            k_loop = scf.WhileOp(
                                k_tys, [mask_top0, mask_bot0, t0_w, t1_w, *b0_w, *b1_w]
                            )
                            k_before = k_loop.before.blocks.append(*k_tys)
                            with ir.InsertionPoint(k_before):
                                scf.condition(
                                    arith.cmpi(
                                        arith.CmpIPredicate.ne,
                                        arith.ori(k_before.arguments[0], k_before.arguments[1]),
                                        c0_i32,
                                    ),
                                    list(k_before.arguments),
                                )
                            k_after = k_loop.after.blocks.append(*k_tys)
                            with ir.InsertionPoint(k_after):
                                m_top = k_after.arguments[0]
                                m_bot = k_after.arguments[1]
                                mask_v = arith.ori(m_top, m_bot)
                                k_i32 = _ptx_clz(_ptx_brev(mask_v))
                                bit_k = arith.xori(
                                    mask_v, arith.andi(mask_v, arith.subi(mask_v, c1_i32))
                                )
                                do_top = arith.cmpi(
                                    arith.CmpIPredicate.ne, arith.andi(m_top, bit_k), c0_i32
                                )
                                do_bot = arith.cmpi(
                                    arith.CmpIPredicate.ne, arith.andi(m_bot, bit_k), c0_i32
                                )
                                not_bit = arith.xori(bit_k, cm1_i32)
                                next_top = arith.andi(m_top, not_bit)
                                next_bot = arith.andi(m_bot, not_bit)
                                cur_ts = [k_after.arguments[2], k_after.arguments[3]]
                                cur_bufs = [
                                    list(k_after.arguments[4 : 4 + back_dim]),
                                    list(k_after.arguments[4 + back_dim :]),
                                ]
                                step_k = arith.subi(base_step, k_i32)

                                def _eval_pair():
                                    # Both pixels check their own last step below.
                                    if use_aos:
                                        assert b_aos_c is not None
                                        sb_k = _smem_addr_u32(
                                            b_aos_c,
                                            arith.muli(k_i32, arith.constant(i32, aos_stride)),
                                        )
                                        mx, my, c0_attr, c1_attr = _ptx_ld_shared_v4_f32(sb_k, 0)
                                        c2_attr, op_attr = _ptx_ld_shared_v2_f32(sb_k, 16)

                                        def _ld_cols() -> list[ir.Value]:
                                            if cdim == 3:
                                                r_c, g_c = _ptx_ld_shared_v2_f32(sb_k, 24)
                                                return [r_c, g_c, _ptx_ld_shared_f32(sb_k, 32)]
                                            return [
                                                _ptx_ld_shared_f32(sb_k, (6 + c) * 4)
                                                for c in range(cdim)
                                            ]
                                    else:
                                        assert b_attr is not None
                                        sa_k = _smem_addr_u32(b_attr, k_i32)

                                        def _ld_attr(row: int) -> ir.Value:
                                            return _ptx_ld_shared_f32(sa_k, row * chunk_sz * 4)

                                        mx = _ld_attr(0)
                                        my = _ld_attr(1)
                                        c0_attr = _ld_attr(2)
                                        c1_attr = _ld_attr(3)
                                        c2_attr = _ld_attr(4)
                                        op_attr = _ld_attr(5)

                                        def _ld_cols() -> list[ir.Value]:
                                            return [_ld_attr(6 + c) for c in range(cdim)]

                                    pair_rgb = _ld_cols() if scalar_back else None
                                    scaled_aos = use_aos and cull_slot is not None
                                    dx = arith.subf(mx, px_f)
                                    if not scaled_aos:
                                        half_c0 = arith.mulf(c05_f32, c0_attr)
                                        half_c2 = arith.mulf(c05_f32, c2_attr)
                                    dy0 = arith.subf(my, py0_f)

                                    any_p = c0_i1
                                    t_pair = [cur_ts[0], cur_ts[1]]
                                    b_pair = [list(cur_bufs[0]), list(cur_bufs[1])]
                                    grads = [c0_f32] * n_fields
                                    pix_state_tys = [i1, *([f32] * (1 + back_dim + n_fields))]

                                    for p in range(2):
                                        cur_t = t_pair[p]
                                        cur_b = b_pair[p]
                                        if_half = scf.IfOp(
                                            do_top if p == 0 else do_bot,
                                            pix_state_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_half.then_block):
                                            dy_p = (
                                                dy0
                                                if p == 0
                                                else arith.subf(dy0, arith.constant(f32, 4.0))
                                            )
                                            if scaled_aos:
                                                e_p = math_d.fma(
                                                    dx,
                                                    math_d.fma(
                                                        c0_attr, dx, arith.mulf(c1_attr, dy_p)
                                                    ),
                                                    arith.mulf(arith.mulf(c2_attr, dy_p), dy_p),
                                                )
                                                vis_p = _ptx_ex2_approx(e_p)
                                                sig_ok = arith.cmpf(
                                                    arith.CmpFPredicate.OLE, e_p, c0_f32
                                                )
                                            else:
                                                half_tyy = arith.mulf(
                                                    half_c2,
                                                    arith.mulf(dy_p, dy_p),
                                                )
                                                c1_dy = arith.mulf(c1_attr, dy_p)
                                                sig_p = math_d.fma(
                                                    math_d.fma(half_c0, dx, c1_dy), dx, half_tyy
                                                )
                                                vis_p = _ptx_ex2_approx(
                                                    arith.mulf(c_neg_log2e, sig_p)
                                                )
                                                sig_ok = arith.cmpf(
                                                    arith.CmpFPredicate.OGE, sig_p, c0_f32
                                                )
                                            ra_p = arith.mulf(op_attr, vis_p)
                                            a_p = arith.minnumf(ra_p, c_max_alpha)
                                            hit_p = arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.sle, step_k, pix_lasts[p]
                                                ),
                                                arith.andi(
                                                    sig_ok,
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGE, a_p, c_alpha_thr
                                                    ),
                                                ),
                                            )
                                            if_hit = scf.IfOp(hit_p, pix_state_tys, has_else=True)
                                            with ir.InsertionPoint(if_hit.then_block):
                                                cols = (
                                                    pair_rgb if pair_rgb is not None else _ld_cols()
                                                )
                                                one_minus_a = arith.subf(c1_f32, a_p)
                                                # MAX_ALPHA = 0.99 keeps this denominator well above MIN_ONE_MINUS_ALPHA.
                                                ra = _ptx_rcp_approx(one_minus_a)
                                                t_prev = arith.mulf(cur_t, ra)
                                                fac = arith.mulf(a_p, t_prev)
                                                if scalar_back:
                                                    d = _dot_pixel_grad(p, cols)
                                                    va_term = math_d.fma(
                                                        t_prev,
                                                        d,
                                                        arith.negf(arith.mulf(cur_b[0], ra)),
                                                    )
                                                    buf_new = [math_d.fma(d, fac, cur_b[0])]
                                                else:
                                                    va_term = (
                                                        arith.mulf(tf_vabgs[p], ra)
                                                        if need_tf_vabg
                                                        else c0_f32
                                                    )
                                                    buf_new = []
                                                    for c in range(cdim):
                                                        va_term = math_d.fma(
                                                            arith.subf(
                                                                arith.mulf(cols[c], t_prev),
                                                                arith.mulf(cur_b[c], ra),
                                                            ),
                                                            pix_vrs[p][c],
                                                            va_term,
                                                        )
                                                        buf_new.append(
                                                            math_d.fma(cols[c], fac, cur_b[c])
                                                        )
                                                unclamped = arith.cmpf(
                                                    arith.CmpFPredicate.OLE,
                                                    ra_p,
                                                    c_max_alpha,
                                                )
                                                va_m = arith.select(unclamped, va_term, c0_f32)
                                                v_sigma = arith.negf(arith.mulf(ra_p, va_m))
                                                vx = arith.mulf(v_sigma, dx)
                                                vy = arith.mulf(v_sigma, dy_p)
                                                if compute_absgrad:
                                                    if scaled_aos:
                                                        c_u2 = arith.constant(f32, float(_NEG_2LN2))
                                                        c_u1 = arith.constant(f32, float(_NEG_LN2))
                                                        c0_u = arith.mulf(c0_attr, c_u2)
                                                        c1_u = arith.mulf(c1_attr, c_u1)
                                                        c2_u = arith.mulf(c2_attr, c_u2)
                                                    else:
                                                        c0_u, c1_u, c2_u = (
                                                            c0_attr,
                                                            c1_attr,
                                                            c2_attr,
                                                        )
                                                    gmx_p = math_d.fma(
                                                        c0_u, vx, arith.mulf(c1_u, vy)
                                                    )
                                                    gmy_p = math_d.fma(
                                                        c1_u, vx, arith.mulf(c2_u, vy)
                                                    )
                                                    if p == 0:
                                                        new_grads: list[ir.Value] = [
                                                            gmx_p,
                                                            gmy_p,
                                                            arith.mulf(vx, dx)
                                                            if scalar_back
                                                            else arith.mulf(
                                                                c05_f32, arith.mulf(vx, dx)
                                                            ),
                                                            arith.mulf(vx, dy_p),
                                                            arith.mulf(vy, dy_p)
                                                            if scalar_back
                                                            else arith.mulf(
                                                                c05_f32, arith.mulf(vy, dy_p)
                                                            ),
                                                            arith.mulf(vis_p, va_m),
                                                            *(
                                                                arith.mulf(fac, g)
                                                                for g in pix_vrs[0]
                                                            ),
                                                            _ptx_abs(gmx_p),
                                                            _ptx_abs(gmy_p),
                                                        ]
                                                    else:
                                                        new_grads = [
                                                            arith.addf(grads[0], gmx_p),
                                                            arith.addf(grads[1], gmy_p),
                                                            math_d.fma(vx, dx, grads[2])
                                                            if scalar_back
                                                            else math_d.fma(
                                                                c05_f32,
                                                                arith.mulf(vx, dx),
                                                                grads[2],
                                                            ),
                                                            math_d.fma(vx, dy_p, grads[3]),
                                                            math_d.fma(vy, dy_p, grads[4])
                                                            if scalar_back
                                                            else math_d.fma(
                                                                c05_f32,
                                                                arith.mulf(vy, dy_p),
                                                                grads[4],
                                                            ),
                                                            math_d.fma(vis_p, va_m, grads[5]),
                                                            *(
                                                                math_d.fma(fac, g, grads[6 + c_i])
                                                                for c_i, g in enumerate(pix_vrs[1])
                                                            ),
                                                            arith.addf(
                                                                grads[6 + cdim], _ptx_abs(gmx_p)
                                                            ),
                                                            arith.addf(
                                                                grads[7 + cdim], _ptx_abs(gmy_p)
                                                            ),
                                                        ]
                                                else:
                                                    # Defer linear c0/c1/c2 & 0.5* to CTA flush!
                                                    if p == 0:
                                                        new_grads = [
                                                            vx,
                                                            vy,
                                                            arith.mulf(vx, dx),
                                                            arith.mulf(vx, dy_p),
                                                            arith.mulf(vy, dy_p),
                                                            arith.mulf(vis_p, va_m),
                                                            *(
                                                                arith.mulf(fac, g)
                                                                for g in pix_vrs[0]
                                                            ),
                                                        ]
                                                    else:
                                                        new_grads = [
                                                            arith.addf(grads[0], vx),
                                                            arith.addf(grads[1], vy),
                                                            math_d.fma(vx, dx, grads[2]),
                                                            math_d.fma(vx, dy_p, grads[3]),
                                                            math_d.fma(vy, dy_p, grads[4]),
                                                            math_d.fma(vis_p, va_m, grads[5]),
                                                            *(
                                                                math_d.fma(fac, g, grads[6 + c_i])
                                                                for c_i, g in enumerate(pix_vrs[1])
                                                            ),
                                                        ]
                                                scf.yield_([c1_i1, t_prev, *buf_new, *new_grads])
                                            with ir.InsertionPoint(if_hit.else_block):
                                                scf.yield_(
                                                    [
                                                        c0_i1 if p == 0 else any_p,
                                                        cur_t,
                                                        *cur_b,
                                                        *([c0_f32] * n_fields if p == 0 else grads),
                                                    ]
                                                )
                                            scf.yield_(list(if_hit.results))
                                        with ir.InsertionPoint(if_half.else_block):
                                            scf.yield_(
                                                [
                                                    c0_i1 if p == 0 else any_p,
                                                    cur_t,
                                                    *cur_b,
                                                    *([c0_f32] * n_fields if p == 0 else grads),
                                                ]
                                            )
                                        pr = list(if_half.results)
                                        any_p = pr[0]
                                        t_pair[p] = pr[1]
                                        b_pair[p] = pr[2 : 2 + back_dim]
                                        grads = pr[2 + back_dim :]
                                    return any_p, *t_pair, *b_pair, grads

                                any_p_w, t0_out, t1_out, b0_out, b1_out, grads_out = _eval_pair()

                                if scalar_back:
                                    row_base = _smem_addr_u32(
                                        b_grad,
                                        arith.muli(k_i32, arith.constant(i32, 4 * grad_stride)),
                                    )
                                    _store_rgb_warp_grads(grads_out, lane, row_base, warp)
                                else:
                                    _mlir_warp_reduce_store_packed(
                                        any_p_w,
                                        grads_out,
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
                                        group_sz=red_group_sz,
                                    )
                                scf.yield_([next_top, next_bot, t0_out, t1_out, *b0_out, *b1_out])
                            scf.yield_(list(k_loop.results[2:]))
                        with ir.InsertionPoint(if_active_w.else_block):
                            scf.yield_([t0_w, t1_w, *b0_w, *b1_w])

                        # 3. Barrier + packed SMEM flush to global atomics
                        if compute_absgrad and not scalar_back:

                            def _det_row(b_step_v: ir.Value = base_step) -> ir.Value:
                                assert det_rows_ir is not None
                                pos = arith.addi(start, arith.subi(b_step_v, lane))
                                return memref_d.load(det_rows_ir, [arith.index_cast(idx_ty, pos)])

                            _mlir_flush_chunk_grads_packed(
                                s_idx_ir,
                                s_grad_ir,
                                s_whit_ir,
                                flush_targets,
                                warp,
                                lane,
                                chunk_sz,
                                grad_stride,
                                idx_slot_base=cur_off_i32 if use_aos else None,
                                whit_base=cur_whit_base_i32,
                                trailing_barrier=not use_aos,
                                s_idx_u32=b_idx,
                                s_grad_u32=b_grad,
                                s_whit_u32=b_whit,
                                det_rows=(rows_ir, flags_ir, _det_row) if det else None,
                                gid_slot=gid_slot,
                                s_aos_u32=b_aos,
                                aos_stride=aos_stride,
                                mask_sh_grad_ref=g_col_ir if mask_sh_grad else None,
                            )
                        else:
                            # CTA-level flush applies linear c0/c1/c2 & 0.5* once per Gaussian!
                            gpu_d.barrier()
                            slot_fl = arith.addi(cur_off_i32, lane) if use_aos else lane
                            g_fl = _ptx_ld_shared_i32(_smem_addr_u32(b_idx, slot_fl))
                            if_gfl = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_fl, c0_i32))
                            with ir.InsertionPoint(if_gfl.then_block):
                                if scalar_back:
                                    # Missing warp contributions are already zero.
                                    have_grad = c1_i1
                                else:
                                    wh_lane = (
                                        lane
                                        if cur_whit_base_i32 is None
                                        else arith.addi(cur_whit_base_i32, lane)
                                    )
                                    sw_lane = _smem_addr_u32(b_whit, wh_lane)
                                    whs = [
                                        _ptx_ld_shared_i32(sw_lane, w * chunk_sz * 4)
                                        for w in range(4)
                                    ]
                                    any_wh = arith.ori(
                                        arith.ori(whs[0], whs[1]), arith.ori(whs[2], whs[3])
                                    )
                                    have_grad = arith.cmpi(arith.CmpIPredicate.ne, any_wh, c0_i32)
                                if_any = scf.IfOp(have_grad)
                                with ir.InsertionPoint(if_any.then_block):
                                    if use_aos:
                                        assert b_aos is not None
                                        sb_fl = _smem_addr_u32(
                                            b_aos,
                                            arith.muli(slot_fl, arith.constant(i32, aos_stride)),
                                        )
                                        if gid_slot is not None and not det:
                                            g_fl = _ptx_ld_shared_i32(sb_fl, gid_slot * 4)
                                    sg_lane = _smem_addr_u32(
                                        b_grad,
                                        arith.muli(lane, arith.constant(i32, grad_stride)),
                                        elem_shift=4 if scalar_back else 2,
                                    )
                                    w_stride_b = chunk_sz * grad_stride * 4

                                    def _sum_4w(f_idx: int) -> ir.Value:
                                        if scalar_back:
                                            # One aligned load; retain the exact ((w0+w1)+w2)+w3
                                            # order (fields >= 8 rotate warp slots by +1 mod 4).
                                            v0, v1, v2, v3 = _ptx_ld_shared_v4_f32(
                                                sg_lane, f_idx * 16
                                            )
                                            _ptx_st_shared_v4_f32(
                                                c0_f32,
                                                c0_f32,
                                                c0_f32,
                                                c0_f32,
                                                sg_lane,
                                                f_idx * 16,
                                            )
                                            order = (
                                                (v1, v2, v3, v0) if f_idx >= 8 else (v0, v1, v2, v3)
                                            )
                                            acc = order[0]
                                            for v in order[1:]:
                                                acc = arith.addf(acc, v)
                                            return acc
                                        acc_v = arith.select(
                                            arith.cmpi(arith.CmpIPredicate.ne, whs[0], c0_i32),
                                            _ptx_ld_shared_f32(sg_lane, f_idx * 4),
                                            c0_f32,
                                        )
                                        for w_i in range(1, 4):
                                            wv = arith.select(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.ne, whs[w_i], c0_i32
                                                ),
                                                _ptx_ld_shared_f32(
                                                    sg_lane, w_i * w_stride_b + f_idx * 4
                                                ),
                                                c0_f32,
                                            )
                                            acc_v = arith.addf(acc_v, wv)
                                        return acc_v

                                    if det:
                                        # Every warp writes its fields of this pair's row.
                                        assert det_rows_ir is not None and rows_ir is not None
                                        g_pos_fl = arith.addi(start, arith.subi(base_step, lane))
                                        q_fl = memref_d.load(
                                            det_rows_ir, [arith.index_cast(idx_ty, g_pos_fl)]
                                        )
                                        q_row = arith.muli(q_fl, arith.constant(i32, n_row))

                                    def _put_row(f_row: int, val_r: ir.Value) -> None:
                                        memref_d.store(
                                            val_r,
                                            rows_ir,
                                            [
                                                arith.index_cast(
                                                    idx_ty,
                                                    arith.addi(q_row, arith.constant(i32, f_row)),
                                                )
                                            ],
                                        )

                                    def _emit_nz(
                                        g_ref: ir.Value, stride_g: int, off_g: int, val_g: ir.Value
                                    ) -> None:
                                        if det:
                                            base_f = (
                                                2
                                                if g_ref is g_con_ir
                                                else (5 if g_ref is g_opa_ir else 6)
                                            )
                                            _put_row(base_f + off_g, val_g)
                                            return
                                        nz = arith.cmpf(arith.CmpFPredicate.ONE, val_g, c0_f32)
                                        if mask_sh_grad and g_ref is g_col_ir:
                                            # All tiles see the same clamped SH color. Mask only
                                            # its gradient, never RGB in the alpha derivative.
                                            rgb = _ptx_ld_shared_f32(sb_fl, (6 + off_g) * 4)
                                            nz = arith.andi(
                                                nz, arith.cmpf(arith.CmpFPredicate.OGT, rgb, c0_f32)
                                            )
                                        if_nz = scf.IfOp(nz)
                                        with ir.InsertionPoint(if_nz.then_block):
                                            go = (
                                                g_fl
                                                if stride_g == 1
                                                else arith.muli(g_fl, arith.constant(i32, stride_g))
                                            )
                                            if off_g != 0:
                                                go = arith.addi(go, arith.constant(i32, off_g))
                                            _emit_atomic_add_elem(g_ref, go, val_g, True)
                                            scf.yield_([])

                                    if scalar_back:
                                        # Balance global atomics across all 4 warps (2 each for
                                        # RGB; 2/2/2/3 for RGB+absgrad) instead of 1/3/3/1.
                                        if_fw0 = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32)
                                        )
                                        with ir.InsertionPoint(if_fw0.then_block):
                                            vx_f = _sum_4w(0)
                                            vy_f = _sum_4w(1)
                                            if compute_absgrad:
                                                gmx, gmy = vx_f, vy_f
                                            else:
                                                c0_f, c1_f = _ptx_ld_shared_v2_f32(sb_fl, 8)
                                                c2_f = _ptx_ld_shared_f32(sb_fl, 16)
                                                if use_aos and cull_slot is not None:
                                                    c_u2 = arith.constant(f32, float(_NEG_2LN2))
                                                    c_u1 = arith.constant(f32, float(_NEG_LN2))
                                                    c0_f = arith.mulf(c0_f, c_u2)
                                                    c1_f = arith.mulf(c1_f, c_u1)
                                                    c2_f = arith.mulf(c2_f, c_u2)
                                                gmx = math_d.fma(c0_f, vx_f, arith.mulf(c1_f, vy_f))
                                                gmy = math_d.fma(c1_f, vx_f, arith.mulf(c2_f, vy_f))
                                            if_m2d = scf.IfOp(
                                                arith.ori(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.ONE, gmx, c0_f32
                                                    ),
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.ONE, gmy, c0_f32
                                                    ),
                                                )
                                            )
                                            with ir.InsertionPoint(if_m2d.then_block):
                                                _emit_atomic_add_v2_f32(
                                                    g_m2d_ir,
                                                    arith.shli(g_fl, c1_i32),
                                                    gmx,
                                                    gmy,
                                                )
                                                scf.yield_([])
                                            _emit_nz(g_opa_ir, 1, 0, _sum_4w(5))
                                            scf.yield_([])

                                        if_fw1 = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32)
                                        )
                                        with ir.InsertionPoint(if_fw1.then_block):
                                            _emit_nz(
                                                g_con_ir, 3, 0, arith.mulf(c05_f32, _sum_4w(2))
                                            )
                                            _emit_nz(g_con_ir, 3, 1, _sum_4w(3))
                                            scf.yield_([])

                                        if_fw2 = scf.IfOp(
                                            arith.cmpi(
                                                arith.CmpIPredicate.eq, warp, arith.constant(i32, 2)
                                            )
                                        )
                                        with ir.InsertionPoint(if_fw2.then_block):
                                            _emit_nz(
                                                g_con_ir, 3, 2, arith.mulf(c05_f32, _sum_4w(4))
                                            )
                                            _emit_nz(g_col_ir, 3, 0, _sum_4w(6))
                                            scf.yield_([])

                                        if_fw3 = scf.IfOp(
                                            arith.cmpi(
                                                arith.CmpIPredicate.eq, warp, arith.constant(i32, 3)
                                            )
                                        )
                                        with ir.InsertionPoint(if_fw3.then_block):
                                            _emit_nz(g_col_ir, 3, 1, _sum_4w(7))
                                            _emit_nz(g_col_ir, 3, 2, _sum_4w(8))
                                            if compute_absgrad:
                                                assert g_abs_ir is not None
                                                ax_f = _sum_4w(9)
                                                ay_f = _sum_4w(10)
                                                if_abs = scf.IfOp(
                                                    arith.ori(
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.ONE, ax_f, c0_f32
                                                        ),
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.ONE, ay_f, c0_f32
                                                        ),
                                                    )
                                                )
                                                with ir.InsertionPoint(if_abs.then_block):
                                                    _emit_atomic_add_v2_f32(
                                                        g_abs_ir,
                                                        arith.shli(g_fl, c1_i32),
                                                        ax_f,
                                                        ay_f,
                                                    )
                                                    scf.yield_([])
                                            scf.yield_([])
                                    else:
                                        if_fw0 = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32)
                                        )
                                        with ir.InsertionPoint(if_fw0.then_block):
                                            vx_f = _sum_4w(0)
                                            vy_f = _sum_4w(1)
                                            if use_aos:
                                                c0_f, c1_f = _ptx_ld_shared_v2_f32(sb_fl, 8)
                                                c2_f = _ptx_ld_shared_f32(sb_fl, 16)
                                                if cull_slot is not None:
                                                    c_u2 = arith.constant(f32, float(_NEG_2LN2))
                                                    c_u1 = arith.constant(f32, float(_NEG_LN2))
                                                    c0_f = arith.mulf(c0_f, c_u2)
                                                    c1_f = arith.mulf(c1_f, c_u1)
                                                    c2_f = arith.mulf(c2_f, c_u2)
                                            else:
                                                assert b_attr is not None
                                                sa_fl = _smem_addr_u32(b_attr, lane)
                                                c0_f = _ptx_ld_shared_f32(sa_fl, 2 * chunk_sz * 4)
                                                c1_f = _ptx_ld_shared_f32(sa_fl, 3 * chunk_sz * 4)
                                                c2_f = _ptx_ld_shared_f32(sa_fl, 4 * chunk_sz * 4)
                                            gmx = math_d.fma(c0_f, vx_f, arith.mulf(c1_f, vy_f))
                                            gmy = math_d.fma(c1_f, vx_f, arith.mulf(c2_f, vy_f))
                                            if det:
                                                assert flags_ir is not None
                                                _put_row(0, gmx)
                                                _put_row(1, gmy)
                                                memref_d.store(
                                                    arith.constant(f32, 1.0),
                                                    flags_ir,
                                                    [arith.index_cast(idx_ty, q_fl)],
                                                )
                                            else:
                                                if_m2d = scf.IfOp(
                                                    arith.ori(
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.ONE, gmx, c0_f32
                                                        ),
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.ONE, gmy, c0_f32
                                                        ),
                                                    )
                                                )
                                                with ir.InsertionPoint(if_m2d.then_block):
                                                    _emit_atomic_add_v2_f32(
                                                        g_m2d_ir,
                                                        arith.shli(g_fl, c1_i32),
                                                        gmx,
                                                        gmy,
                                                    )
                                                    scf.yield_([])
                                            scf.yield_([])

                                        if_fw1 = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32)
                                        )
                                        with ir.InsertionPoint(if_fw1.then_block):
                                            _emit_nz(
                                                g_con_ir, 3, 0, arith.mulf(c05_f32, _sum_4w(2))
                                            )
                                            _emit_nz(g_con_ir, 3, 1, _sum_4w(3))
                                            _emit_nz(
                                                g_con_ir, 3, 2, arith.mulf(c05_f32, _sum_4w(4))
                                            )
                                            scf.yield_([])

                                        if_fw2 = scf.IfOp(
                                            arith.cmpi(
                                                arith.CmpIPredicate.eq, warp, arith.constant(i32, 2)
                                            )
                                        )
                                        with ir.InsertionPoint(if_fw2.then_block):
                                            _emit_nz(g_opa_ir, 1, 0, _sum_4w(5))
                                            for c in range(0, cdim, 2):
                                                _emit_nz(g_col_ir, cdim, c, _sum_4w(6 + c))
                                            scf.yield_([])

                                        if cdim > 1:
                                            if_fw3 = scf.IfOp(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.eq,
                                                    warp,
                                                    arith.constant(i32, 3),
                                                )
                                            )
                                            with ir.InsertionPoint(if_fw3.then_block):
                                                for c in range(1, cdim, 2):
                                                    _emit_nz(g_col_ir, cdim, c, _sum_4w(6 + c))
                                                scf.yield_([])
                                    scf.yield_([])
                                scf.yield_([])
                            if not use_aos:
                                gpu_d.barrier()

                        kr = list(if_active_w.results)
                        if use_aos:
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                gpu_d.barrier()
                                scf.yield_([])
                            scf.yield_([next_step, nxt_buf, *kr])
                        else:
                            scf.yield_([next_step, *kr])

                if use_aos:
                    if_has_work = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, seg_top, seg_start))
                    with ir.InsertionPoint(if_has_work.then_block):
                        _issue_rev_aos_chunk(c0_i32, seg_top)
                        if scalar_back:
                            # Clear all 32 x grad_stride float4 partials once while chunk 0
                            # prefetches; each chunk's flush re-zeroes consumed slots in place.
                            assert chunk_sz == 32 and grad_stride in (9, 11)
                            addr_init = _smem_addr_u32(b_grad, tid_i32, elem_shift=4)
                            zeros = (c0_f32,) * 4
                            _ptx_st_shared_v4_f32(*zeros, addr_init)
                            _ptx_st_shared_v4_f32(*zeros, addr_init, 128 * 16)
                            rem_f4 = chunk_sz * grad_stride - 256
                            if_rem_init = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, rem_f4)
                                )
                            )
                            with ir.InsertionPoint(if_rem_init.then_block):
                                _ptx_st_shared_v4_f32(*zeros, addr_init, 256 * 16)
                                scf.yield_([])
                        else:
                            _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, tid_i32))
                        _ptx_cp_async_wait_all()
                        gpu_d.barrier()
                        _emit_bwd_loop()
                        scf.yield_([])
                else:
                    _emit_bwd_loop()
            if use_split:
                _cta_ir_stack.close()

        with contextlib.ExitStack() as _cta_ir_stack:
            _run_bwd(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    if use_aos:
        scratch_list = [
            plgpu.SMEM((2 * chunk_sz * aos_stride,), jnp.float32),
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((4 * chunk_sz * grad_stride,), jnp.float32),
        ]
        if not scalar_back:
            scratch_list.append(plgpu.SMEM((2 * 4 * chunk_sz,), jnp.int32))
        scratch_list.append(plgpu.SMEM((24,), jnp.int32))
    else:
        scratch_list = [
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            plgpu.SMEM((4 * chunk_sz * grad_stride,), jnp.float32),
            plgpu.SMEM((4 * chunk_sz,), jnp.int32),
            plgpu.SMEM((24,), jnp.int32),
        ]
    if has_bg:
        scratch_list.append(plgpu.SMEM((4 * cdim,), jnp.float32))

    rows_shape = (jax.ShapeDtypeStruct((n_isects * n_row,), jnp.float32),) if det else ()
    res = mgpu_call(
        kernel,
        out_shape=(
            *(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
            *rows_shape,
        ),
        grid=(grid_tiles,),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=tuple(scratch_list),
        uninit_outputs=True,  # the rows buffer: the reduction reads only flagged rows
        pdl_wait=True,
        pdl_launch=True,
    )(*ro_arrays, *zero_bufs)
    gm, gc, gcol, gop = res[:4]
    cur_r = 4
    gbg = res[cur_r] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    if has_bg:
        cur_r += 1
    gabs = res[cur_r] if compute_absgrad else jnp.zeros((1,), dtype=jnp.float32)
    if det:
        assert det_perm is not None
        outs = [gm, gc, gcol, gop, *([gabs] if compute_absgrad else [])]
        cols = [(0, 2, 0), (0, 2, 1), (1, 3, 0), (1, 3, 1), (1, 3, 2), (3, 1, 0)]
        cols += [(2, cdim, c) for c in range(cdim)]
        if compute_absgrad:
            cols += [(4, 2, 0), (4, 2, 1)]
        outs = _det_reduce_rows_pallas(res[n_grad_bufs], res[n_grad_bufs - 1], det_perm, outs, cols)
        gm, gc, gcol, gop = outs[:4]
        if compute_absgrad:
            gabs = outs[4]
    if det_bg:
        bg_part = res[n_grad_bufs - 1 - int(det)].reshape(n_imgs, num_tiles_per_img, cdim)
        gbg = _fixed_order_sum(bg_part, axis=1).reshape(-1)
    return gm, gc, gcol, gop, gbg, gabs


def _forward_3dgs_pallas_fused(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    packed_1d: Array,
    *,
    n_imgs: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    use_aos: bool,
    aos_stride: int,
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    adaptive_split: bool = False,
    fwd_split_plan: tuple[Array, Array, Array] | None = None,
    fwd_split_max_tasks: int = 0,
    fwd_split_seg: int = _BWD_SPLIT_STRIDE,
) -> tuple[Array, ...]:
    """Fused 256-thread (1 pix/thread, 8x4 warp tile) forward kernel with cp.async AoS."""
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _FWD_FUSED_AOS_CHUNK if use_aos else _FWD_FUSED_SOA_CHUNK
    use_split = split_max_ckpts > 0 and use_aos and save_bwd_state and n_isects > 0
    if use_split and (split_stride < chunk_sz or (split_stride & (split_stride - 1)) != 0):
        raise ValueError(f"split_stride must be a power of two >= {chunk_sz}, got {split_stride}")
    use_fwd_split = (
        fwd_split_plan is not None
        and fwd_split_max_tasks > 0
        and tile_order_1d is not None
        and use_aos
        and (not has_mask)
        and n_isects > 0
    )
    n_ck_ch = 1 + cdim
    n_attr = 6 + cdim
    n_vecs = aos_stride // 4
    cull_slot = _aos_cull_slot_3dgs(cdim, aos_stride) if use_aos else None
    has_to = tile_order_1d is not None
    n_ro = 10 + int(has_to) + (3 if use_fwd_split else 0)
    n_alias = 1 if use_split else 0
    n_wo = 4 + (4 if use_split else 0) + (2 if use_fwd_split else 0)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_alias : n_ro + n_alias + n_wo]
        scratch_refs = k_args[n_ro + n_alias + n_wo :]
        if has_to:
            tile_global_arg = jnp.int32(0)
        else:
            raw_tg = mgpu_program_id(0)
            if n_imgs == 1:
                ty_s, tx_s = mgpu_planar_snake_2d(raw_tg, th, tw, tile_width=8)
                tile_global_arg = ty_s * jnp.int32(tw) + tx_s
            else:
                ntpi_c = jnp.int32(num_tiles_per_img)
                img_s = raw_tg // ntpi_c
                ty_s, tx_s = mgpu_planar_snake_2d(raw_tg % ntpi_c, th, tw, tile_width=8)
                tile_global_arg = img_s * ntpi_c + ty_s * jnp.int32(tw) + tx_s

        out_arg_types: tuple[object, ...] = (
            *((_REF_WO,) * 4),
            *((_REF_RW, _REF_WO, _REF_WO, _REF_WO) if use_split else ()),
            *((_REF_WO, _REF_WO) if use_fwd_split else ()),
        )
        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *out_arg_types,
            *((_REF_RW,) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_fwd(ctx, *ir_args):
            del ctx
            (
                m2d_ir,
                con_ir,
                col_ir,
                opa_ir,
                off_ir,
                fid_ir,
                bg_ir,
                msk_ir,
                pc_ir,
                packed_ir,
            ) = ir_args[:10]
            to_ir = ir_args[10] if has_to else None
            if use_fwd_split:
                fs_base = 10 + int(has_to)
                fs_meta_ir, fs_task_ir, fs_flag_ir = ir_args[fs_base : fs_base + 3]
            else:
                fs_meta_ir = fs_task_ir = fs_flag_ir = None
            out_ir = ir_args[n_ro : n_ro + n_wo]
            out_rgb_ir, out_alpha_ir, out_ft_ir, out_ll_ir = out_ir[:4]
            if use_split:
                ckpt_cnt_ir, ckpt_meta_ir, ckpt_buf_ir, tile_lseg_ir = out_ir[4:8]
            else:
                ckpt_cnt_ir = ckpt_meta_ir = ckpt_buf_ir = tile_lseg_ir = None
            if use_fwd_split:
                pb_base = 4 + (4 if use_split else 0)
                part_buf_ir, part_last_ir = out_ir[pb_base : pb_base + 2]
            else:
                part_buf_ir = part_last_ir = None
            smem_ir = ir_args[n_ro + n_wo : -1]
            if n_isects > 0:
                if use_aos:
                    s_aos_ir, s_idx_ir, s_ckpt_ir = smem_ir
                    s_attr_ir = None
                else:
                    s_idx_ir, s_attr_ir, s_ckpt_ir = smem_ir
                    s_aos_ir = None
            else:
                s_aos_ir = None
                s_idx_ir = None
                s_attr_ir = None
                s_ckpt_ir = None

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            raw_bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            _cta_stack = contextlib.ExitStack()
            if use_fwd_split:
                assert (
                    fs_meta_ir is not None
                    and fs_task_ir is not None
                    and fs_flag_ir is not None
                    and to_ir is not None
                )
                c_max_ft = arith.constant(i32, int(fwd_split_max_tasks))
                is_split_task = arith.cmpi(arith.CmpIPredicate.slt, raw_bid_i32, c_max_ft)
                if_dsp = scf.IfOp(is_split_task, [i1, i32, i32], has_else=True)
                with ir.InsertionPoint(if_dsp.then_block):
                    nt_tot = memref_d.load(fs_meta_ir, [arith.constant(idx_ty, 1)])
                    t_ok = arith.cmpi(arith.CmpIPredicate.ult, raw_bid_i32, nt_tot)
                    if_tok = scf.IfOp(t_ok, [i32, i32], has_else=True)
                    with ir.InsertionPoint(if_tok.then_block):
                        t2_i64 = arith.shli(arith.extui(i64, raw_bid_i32), arith.constant(i64, 1))
                        tg_s, sr_s = _ptx_ld_global_v2_i32(fs_task_ir, t2_i64)
                        scf.yield_([tg_s, sr_s])
                    with ir.InsertionPoint(if_tok.else_block):
                        scf.yield_([c0_i32, c0_i32])
                    scf.yield_([t_ok, if_tok.results[0], if_tok.results[1]])
                with ir.InsertionPoint(if_dsp.else_block):
                    t_ord = arith.subi(raw_bid_i32, c_max_ft)
                    tg_n = memref_d.load(to_ir, [arith.index_cast(idx_ty, t_ord)])
                    is_norm = arith.cmpi(
                        arith.CmpIPredicate.eq,
                        memref_d.load(fs_flag_ir, [arith.index_cast(idx_ty, tg_n)]),
                        c0_i32,
                    )
                    scf.yield_([is_norm, tg_n, c0_i32])
                cta_ok, tile_global, fwd_seg_rel = (
                    if_dsp.results[0],
                    if_dsp.results[1],
                    if_dsp.results[2],
                )
                if_cta = scf.IfOp(cta_ok)
                _cta_stack.enter_context(ir.InsertionPoint(if_cta.then_block))
                _cta_stack.callback(scf.yield_, [])
            else:
                is_split_task = c0_i1
                fwd_seg_rel = c0_i32
                tile_global = (
                    memref_d.load(to_ir, [gpu_d.block_id(gpu_d.Dimension.x)])
                    if to_ir is not None
                    else _extract_splat(ir_args[-1])
                )

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane = arith.andi(tid_i32, arith.constant(i32, 31))

            cm1_i32 = arith.constant(i32, -1)
            c_chunk_i32 = arith.constant(i32, chunk_sz)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            c_neg_log2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            # 8 warps of 8x4, each split into left/right 4x4 half-warps (lanes 0..15 / 16..31)
            # with a separate visibility mask for each half-warp.
            wx_base = arith.addi(
                arith.muli(tx, arith.constant(i32, 16)),
                arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8)),
            )
            wy_base = arith.addi(
                arith.muli(ty, arith.constant(i32, 16)),
                arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 4)),
            )
            w_cx = arith.addf(arith.sitofp(f32, wx_base), arith.constant(f32, 4.0))
            w_cy = arith.addf(arith.sitofp(f32, wy_base), arith.constant(f32, 2.0))
            hw_x = arith.shli(arith.shrui(lane, arith.constant(i32, 4)), arith.constant(i32, 2))
            px_i = arith.addi(wx_base, arith.ori(hw_x, arith.andi(lane, arith.constant(i32, 3))))
            py_i = arith.addi(
                wy_base,
                arith.andi(arith.shrui(lane, arith.constant(i32, 2)), arith.constant(i32, 3)),
            )
            in_p = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
                arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width)),
            )
            px_f = arith.addf(arith.sitofp(f32, px_i), c05_f32)
            py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)

            ep_tys = [f32, i32, *([f32] * cdim)]
            b_meta_f = _smem_base_u32(s_ckpt_ir) if s_ckpt_ir is not None else None
            if n_isects > 0:
                assert s_ckpt_ir is not None and b_meta_f is not None and s_idx_ir is not None
                b_idx_init = _smem_base_u32(s_idx_ir)
                b_aos_f = _smem_base_u32(s_aos_ir) if use_aos else None
                b_attr_f = _smem_base_u32(s_attr_ir) if not use_aos else None
                if_l0_meta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32))
                with ir.InsertionPoint(if_l0_meta.then_block):
                    _ptx_st_shared_f32(w_cx, _smem_addr_u32(b_meta_f, warp), 32)
                    _ptx_st_shared_f32(w_cy, _smem_addr_u32(b_meta_f, warp), 64)
                    scf.yield_([])
                tile_idx = arith.index_cast(idx_ty, tile_global)
                start = memref_d.load(off_ir, [tile_idx])
                next_t = arith.addi(tile_global, c1_i32)
                is_last_tile = arith.cmpi(
                    arith.CmpIPredicate.sge, next_t, arith.constant(i32, total_tiles)
                )
                clamped_next_t = arith.select(
                    is_last_tile, arith.constant(i32, total_tiles - 1), next_t
                )
                next_off = memref_d.load(off_ir, [arith.index_cast(idx_ty, clamped_next_t)])
                if has_pair_count:
                    pc_raw = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                    pc_pos = arith.select(
                        arith.cmpi(arith.CmpIPredicate.slt, pc_raw, c0_i32), c0_i32, pc_raw
                    )
                    last_end = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sgt, pc_pos, arith.constant(i32, n_isects)),
                        arith.constant(i32, n_isects),
                        pc_pos,
                    )
                else:
                    last_end = arith.constant(i32, n_isects)
                end = arith.select(is_last_tile, last_end, next_off)
                if has_mask:
                    msk_raw = memref_d.load(msk_ir, [tile_idx])
                    if isinstance(msk_raw.type, ir.IntegerType) and msk_raw.type.width == 1:
                        msk_ok = msk_raw
                    else:
                        msk_ok = arith.cmpi(
                            arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                        )
                    end = arith.select(msk_ok, end, start)
                if use_fwd_split:
                    seg_start = arith.addi(start, fwd_seg_rel)
                    rem_seg = arith.maxsi(arith.subi(end, seg_start), c0_i32)
                    seg_len = arith.minsi(rem_seg, arith.constant(i32, int(fwd_split_seg)))
                    start = arith.select(is_split_task, seg_start, start)
                    end_rel = arith.select(is_split_task, seg_len, arith.subi(end, start))
                else:
                    end_rel = arith.subi(end, start)
                if_t0_meta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0_meta.then_block):
                    if use_split:
                        memref_d.store(c0_i32, s_ckpt_ir, [arith.constant(idx_ty, 1)])
                    _ptx_st_shared_i32(tile_global, b_meta_f, 8)
                    _ptx_st_shared_i32(start, b_meta_f, 12)
                    _ptx_st_shared_i32(end_rel, b_meta_f, 16)
                    cutoff_v = (
                        arith.minui(
                            arith.shrui(last_end, arith.constant(i32, 11)),
                            arith.constant(i32, 6 * split_stride),
                        )
                        if (use_split and adaptive_split)
                        else c0_i32
                    )
                    _ptx_st_shared_i32(cutoff_v, b_meta_f, 20)
                    _ptx_st_shared_i32(b_idx_init, b_meta_f, 24)
                    if use_fwd_split:
                        _ptx_st_shared_i32(arith.extui(i32, is_split_task), b_meta_f, 28)
                        _ptx_st_shared_i32(raw_bid_i32, b_meta_f, 96)
                    scf.yield_([])
                gpu_d.barrier()

                work_tys = [i1, *ep_tys] if use_fwd_split else ep_tys
                has_work = arith.cmpi(arith.CmpIPredicate.sgt, end_rel, c0_i32)
                if_work = scf.IfOp(has_work, work_tys, has_else=True)
                with ir.InsertionPoint(if_work.then_block):

                    def _issue_fwd_aos_chunk(buf_off: ir.Value, rel_base_v: ir.Value) -> None:
                        assert b_aos_f is not None
                        # One lane issues all 16-byte copies for one Gaussian.
                        load = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_chunk_i32))
                        with ir.InsertionPoint(load.then_block):
                            start_s = _ptx_ld_shared_i32(b_meta_f, 12)
                            end_rel_s = _ptx_ld_shared_i32(b_meta_f, 16)
                            b_idx_s = _ptx_ld_shared_i32(b_meta_f, 24)
                            rel_pos = arith.addi(rel_base_v, tid_i32)
                            p_valid = arith.cmpi(arith.CmpIPredicate.slt, rel_pos, end_rel_s)
                            if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                            with ir.InsertionPoint(if_pv.then_block):
                                g_pos = arith.addi(start_s, rel_pos)
                                scf.yield_(
                                    [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                )
                            with ir.InsertionPoint(if_pv.else_block):
                                scf.yield_([cm1_i32])
                            p_gid = if_pv.results[0]
                            s_idx_off = arith.addi(buf_off, tid_i32)
                            _ptx_st_shared_i32(p_gid, _smem_addr_u32(b_idx_s, s_idx_off))
                            if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32))
                            with ir.InsertionPoint(if_pg.then_block):
                                s_aos_u32 = _smem_addr_u32(
                                    b_aos_f, arith.muli(s_idx_off, arith.constant(i32, aos_stride))
                                )
                                g_base = arith.muli(
                                    arith.extsi(i64, p_gid), arith.constant(i64, aos_stride)
                                )
                                for v in range(n_vecs):
                                    g_off = arith.addi(g_base, arith.constant(i64, 4 * v))
                                    _ptx_cp_async_16_u32(s_aos_u32, packed_ir, g_off, v * 16)
                                scf.yield_([])
                            scf.yield_([])
                        _ptx_cp_async_commit()

                    def _load_fwd_soa_chunk(rel_base_v: ir.Value) -> None:
                        assert s_idx_ir is not None and s_attr_ir is not None
                        start_s = _ptx_ld_shared_i32(b_meta_f, 12)
                        end_rel_s = _ptx_ld_shared_i32(b_meta_f, 16)
                        k_off = arith.andi(tid_i32, arith.constant(i32, chunk_sz - 1))
                        k_off_idx = arith.index_cast(idx_ty, k_off)
                        grp = arith.shrui(tid_i32, arith.constant(i32, 6))
                        rel_pos = arith.addi(rel_base_v, k_off)
                        p_valid = arith.cmpi(arith.CmpIPredicate.slt, rel_pos, end_rel_s)
                        if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_pv.then_block):
                            g_pos = arith.addi(start_s, rel_pos)
                            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                        with ir.InsertionPoint(if_pv.else_block):
                            scf.yield_([cm1_i32])
                        p_gid = if_pv.results[0]
                        p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                        p_gid_idx = arith.index_cast(idx_ty, p_gid)

                        def _store_row(row: int, val: ir.Value) -> None:
                            s_off = (
                                k_off_idx
                                if row == 0
                                else arith.addi(arith.constant(idx_ty, row * chunk_sz), k_off_idx)
                            )
                            memref_d.store(val, s_attr_ir, [s_off])

                        if_g0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c0_i32))
                        with ir.InsertionPoint(if_g0.then_block):
                            memref_d.store(p_gid, s_idx_ir, [k_off_idx])
                            if_ld0 = scf.IfOp(p_gid_ok, [f32] * 3, has_else=True)
                            with ir.InsertionPoint(if_ld0.then_block):
                                g2 = arith.muli(p_gid_idx, arith.constant(idx_ty, 2))
                                g3 = arith.muli(p_gid_idx, arith.constant(idx_ty, 3))
                                scf.yield_(
                                    [
                                        memref_d.load(m2d_ir, [g2]),
                                        memref_d.load(
                                            m2d_ir, [arith.addi(g2, arith.constant(idx_ty, 1))]
                                        ),
                                        memref_d.load(con_ir, [g3]),
                                    ]
                                )
                            with ir.InsertionPoint(if_ld0.else_block):
                                scf.yield_([c0_f32] * 3)
                            for r in range(3):
                                _store_row(r, if_ld0.results[r])
                            scf.yield_([])

                        if_g1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c1_i32))
                        with ir.InsertionPoint(if_g1.then_block):
                            if_ld1 = scf.IfOp(p_gid_ok, [f32] * 3, has_else=True)
                            with ir.InsertionPoint(if_ld1.then_block):
                                g3 = arith.muli(p_gid_idx, arith.constant(idx_ty, 3))
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            con_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                        memref_d.load(
                                            con_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                        memref_d.load(opa_ir, [p_gid_idx]),
                                    ]
                                )
                            with ir.InsertionPoint(if_ld1.else_block):
                                scf.yield_([c0_f32] * 3)
                            for r in range(3):
                                _store_row(3 + r, if_ld1.results[r])
                            scf.yield_([])

                        g2_cols = [c for c in range(cdim) if c % 2 == 0]
                        if g2_cols:
                            if_g2 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 2))
                            )
                            with ir.InsertionPoint(if_g2.then_block):
                                if_ld2 = scf.IfOp(p_gid_ok, [f32] * len(g2_cols), has_else=True)
                                with ir.InsertionPoint(if_ld2.then_block):
                                    gc = (
                                        p_gid_idx
                                        if cdim == 1
                                        else arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
                                    )
                                    scf.yield_(
                                        [
                                            memref_d.load(
                                                col_ir,
                                                [
                                                    gc
                                                    if cc == 0
                                                    else arith.addi(gc, arith.constant(idx_ty, cc))
                                                ],
                                            )
                                            for cc in g2_cols
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld2.else_block):
                                    scf.yield_([c0_f32] * len(g2_cols))
                                for j, cc in enumerate(g2_cols):
                                    _store_row(6 + cc, if_ld2.results[j])
                                scf.yield_([])

                        g3_cols = [c for c in range(cdim) if c % 2 == 1]
                        if g3_cols:
                            if_g3 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 3))
                            )
                            with ir.InsertionPoint(if_g3.then_block):
                                if_ld3 = scf.IfOp(p_gid_ok, [f32] * len(g3_cols), has_else=True)
                                with ir.InsertionPoint(if_ld3.then_block):
                                    gc = arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
                                    scf.yield_(
                                        [
                                            memref_d.load(
                                                col_ir, [arith.addi(gc, arith.constant(idx_ty, cc))]
                                            )
                                            for cc in g3_cols
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld3.else_block):
                                    scf.yield_([c0_f32] * len(g3_cols))
                                for j, cc in enumerate(g3_cols):
                                    _store_row(6 + cc, if_ld3.results[j])
                                scf.yield_([])
                        gpu_d.barrier()

                    init_any = _ptx_bar_red_or_cta(in_p)
                    if use_aos:
                        _issue_fwd_aos_chunk(c0_i32, c0_i32)
                        _ptx_cp_async_wait_all()
                        gpu_d.barrier()
                        outer_tys = [i32, i32, i1, i1, *ep_tys]
                        outer_init = [
                            c0_i32,
                            c0_i32,
                            init_any,
                            in_p,
                            c1_f32,
                            cm1_i32,
                            *([c0_f32] * cdim),
                        ]
                    else:
                        outer_tys = [i32, i1, i1, *ep_tys]
                        outer_init = [
                            c0_i32,
                            init_any,
                            in_p,
                            c1_f32,
                            cm1_i32,
                            *([c0_f32] * cdim),
                        ]

                    chunk_loop = scf.WhileOp(outer_tys, outer_init)
                    c_before = chunk_loop.before.blocks.append(*outer_tys)
                    with ir.InsertionPoint(c_before):
                        rel_b = c_before.arguments[0]
                        any_b = c_before.arguments[2 if use_aos else 1]
                        scf.condition(
                            arith.andi(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt,
                                    rel_b,
                                    _ptx_ld_shared_i32(b_meta_f, 16),
                                ),
                                any_b,
                            ),
                            list(c_before.arguments),
                        )
                    c_after = chunk_loop.after.blocks.append(*outer_tys)
                    with ir.InsertionPoint(c_after):
                        rel_w = c_after.arguments[0]
                        cur_off_i32_f = c_after.arguments[1] if use_aos else c0_i32
                        s_base = 3 if use_aos else 2
                        a_w = c_after.arguments[s_base]
                        t_w = c_after.arguments[s_base + 1]
                        last_w = c_after.arguments[s_base + 2]
                        acc_w = list(c_after.arguments[s_base + 3 : s_base + 3 + cdim])

                        if use_aos:
                            pref_rel = arith.addi(rel_w, c_chunk_i32)
                            if_issue = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt,
                                    pref_rel,
                                    _ptx_ld_shared_i32(b_meta_f, 16),
                                )
                            )
                            with ir.InsertionPoint(if_issue.then_block):
                                _issue_fwd_aos_chunk(
                                    arith.xori(cur_off_i32_f, c_chunk_i32), pref_rel
                                )
                                scf.yield_([])
                        else:
                            _load_fwd_soa_chunk(rel_w)

                        k_state_tys = [i1, *ep_tys]
                        k_tys = [i32, *k_state_tys]
                        cur_state: list[ir.Value] = [a_w, t_w, last_w, *acc_w]
                        c_aos_str_i32 = arith.constant(i32, aos_stride)
                        for half_i in range(2):
                            h_off_i32 = arith.constant(i32, half_i * 32)
                            alive_bal = _ptx_vote_ballot(cur_state[0])
                            if_wa_h = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.ne, alive_bal, c0_i32),
                                k_state_tys,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_wa_h.then_block):
                                k_l_i32 = lane if half_i == 0 else arith.addi(h_off_i32, lane)
                                slot_l_i32 = (
                                    arith.addi(cur_off_i32_f, k_l_i32) if use_aos else k_l_i32
                                )
                                b_idx_c = _ptx_ld_shared_i32(b_meta_f, 24)
                                g_l = _ptx_ld_shared_i32(_smem_addr_u32(b_idx_c, slot_l_i32))
                                if_gl = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, g_l, c0_i32),
                                    [i1, i1],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_gl.then_block):
                                    w_cx_c = _ptx_ld_shared_f32(_smem_addr_u32(b_meta_f, warp), 32)
                                    w_cy_c = _ptx_ld_shared_f32(_smem_addr_u32(b_meta_f, warp), 64)
                                    if cull_slot is not None:
                                        assert b_aos_f is not None
                                        sb_l_u32 = _smem_addr_u32(
                                            b_aos_f, arith.muli(slot_l_i32, c_aos_str_i32)
                                        )
                                        rl_l, rr_l = _mlir_subtile_hits(
                                            sb_l_u32,
                                            cull_slot,
                                            w_cx_c,
                                            w_cy_c,
                                            split_x=True,
                                            scaled_conic=True,
                                        )
                                    elif use_aos:
                                        assert b_aos_f is not None
                                        sb_l_u32 = _smem_addr_u32(
                                            b_aos_f, arith.muli(slot_l_i32, c_aos_str_i32)
                                        )
                                        mx_l, my_l, c0_l, c1_l = _ptx_ld_shared_v4_f32(sb_l_u32, 0)
                                        c2_l, op_l = _ptx_ld_shared_v2_f32(sb_l_u32, 16)
                                    else:
                                        assert b_attr_f is not None
                                        sa_l_u32 = _smem_addr_u32(b_attr_f, k_l_i32)
                                        mx_l = _ptx_ld_shared_f32(sa_l_u32, 0)
                                        my_l = _ptx_ld_shared_f32(sa_l_u32, chunk_sz * 4)
                                        c0_l = _ptx_ld_shared_f32(sa_l_u32, 2 * chunk_sz * 4)
                                        c1_l = _ptx_ld_shared_f32(sa_l_u32, 3 * chunk_sz * 4)
                                        c2_l = _ptx_ld_shared_f32(sa_l_u32, 4 * chunk_sz * 4)
                                        op_l = _ptx_ld_shared_f32(sa_l_u32, 5 * chunk_sz * 4)
                                    if cull_slot is None:
                                        reach_l = _mlir_reaches_rect(
                                            mx_l,
                                            my_l,
                                            c0_l,
                                            c1_l,
                                            c2_l,
                                            op_l,
                                            w_cx_c,
                                            w_cy_c,
                                            3.5,
                                            1.5,
                                        )
                                        rl_l = reach_l
                                        rr_l = reach_l
                                    scf.yield_([rl_l, rr_l])
                                with ir.InsertionPoint(if_gl.else_block):
                                    scf.yield_([c0_i1, c0_i1])
                                alive_l = arith.cmpi(
                                    arith.CmpIPredicate.ne,
                                    arith.andi(alive_bal, arith.constant(i32, 0xFFFF)),
                                    c0_i32,
                                )
                                alive_r = arith.cmpi(
                                    arith.CmpIPredicate.ne,
                                    arith.shrui(alive_bal, arith.constant(i32, 16)),
                                    c0_i32,
                                )
                                mask_l = arith.select(
                                    alive_l, _ptx_vote_ballot(if_gl.results[0]), c0_i32
                                )
                                mask_r = arith.select(
                                    alive_r, _ptx_vote_ballot(if_gl.results[1]), c0_i32
                                )
                                hit_mask0 = arith.select(
                                    arith.cmpi(
                                        arith.CmpIPredicate.sge, lane, arith.constant(i32, 16)
                                    ),
                                    mask_r,
                                    mask_l,
                                )

                                b_aos_h = (
                                    _smem_addr_u32(
                                        b_aos_f,
                                        arith.muli(
                                            arith.addi(cur_off_i32_f, h_off_i32)
                                            if half_i == 1
                                            else cur_off_i32_f,
                                            c_aos_str_i32,
                                        ),
                                    )
                                    if use_aos
                                    else None
                                )
                                rel_h = rel_w if half_i == 0 else arith.addi(rel_w, h_off_i32)
                                k_loop = scf.WhileOp(k_tys, [hit_mask0, *cur_state])
                                k_before = k_loop.before.blocks.append(*k_tys)
                                with ir.InsertionPoint(k_before):
                                    m_cur = k_before.arguments[0]
                                    ka = k_before.arguments[1]
                                    my_act = arith.andi(
                                        ka, arith.cmpi(arith.CmpIPredicate.ne, m_cur, c0_i32)
                                    )
                                    # No warp collectives in the loop. Each pixel can stop
                                    # at its own transmittance cutoff or an empty mask.
                                    scf.condition(my_act, list(k_before.arguments))
                                k_after = k_loop.after.blocks.append(*k_tys)
                                with ir.InsertionPoint(k_after):
                                    m_v = k_after.arguments[0]
                                    k_rel = _ptx_clz(_ptx_brev(m_v))
                                    next_m = arith.andi(m_v, arith.subi(m_v, c1_i32))
                                    cur_t = k_after.arguments[2]
                                    cur_last = k_after.arguments[3]
                                    cur_acc = list(k_after.arguments[4 : 4 + cdim])
                                    if use_aos:
                                        assert b_aos_h is not None
                                        sb_k_u32 = _smem_addr_u32(
                                            b_aos_h, arith.muli(k_rel, c_aos_str_i32)
                                        )
                                        mx_k, my_k, c0_attr, c1_attr = _ptx_ld_shared_v4_f32(
                                            sb_k_u32, 0
                                        )
                                        c2_attr, op_attr = _ptx_ld_shared_v2_f32(sb_k_u32, 16)

                                        def _ld_col(c_i: int) -> ir.Value:
                                            return _ptx_ld_shared_f32(sb_k_u32, (6 + c_i) * 4)
                                    else:
                                        assert b_attr_f is not None
                                        k_i32 = (
                                            k_rel if half_i == 0 else arith.addi(h_off_i32, k_rel)
                                        )
                                        sa_k_u32 = _smem_addr_u32(b_attr_f, k_i32)
                                        mx_k = _ptx_ld_shared_f32(sa_k_u32, 0)
                                        my_k = _ptx_ld_shared_f32(sa_k_u32, chunk_sz * 4)
                                        c0_attr = _ptx_ld_shared_f32(sa_k_u32, 2 * chunk_sz * 4)
                                        c1_attr = _ptx_ld_shared_f32(sa_k_u32, 3 * chunk_sz * 4)
                                        c2_attr = _ptx_ld_shared_f32(sa_k_u32, 4 * chunk_sz * 4)
                                        op_attr = _ptx_ld_shared_f32(sa_k_u32, 5 * chunk_sz * 4)

                                        def _ld_col(c_i: int) -> ir.Value:
                                            return _ptx_ld_shared_f32(
                                                sa_k_u32, (6 + c_i) * chunk_sz * 4
                                            )

                                    cols = [_ld_col(c) for c in range(cdim)] if cdim == 3 else None
                                    dx = arith.subf(mx_k, px_f)
                                    dy = arith.subf(my_k, py_f)
                                    if use_aos and cull_slot is not None:
                                        s0_k, s1_k, s2_k = c0_attr, c1_attr, c2_attr
                                    else:
                                        c_nh = arith.constant(f32, float(_NEG_HALF_LOG2E))
                                        s0_k = arith.mulf(c0_attr, c_nh)
                                        s1_k = arith.mulf(c1_attr, c_neg_log2e)
                                        s2_k = arith.mulf(c2_attr, c_nh)
                                    e_p = math_d.fma(
                                        dx,
                                        math_d.fma(s0_k, dx, arith.mulf(s1_k, dy)),
                                        arith.mulf(arith.mulf(s2_k, dy), dy),
                                    )
                                    ok_p = arith.cmpf(arith.CmpFPredicate.OLE, e_p, c0_f32)
                                    ra_p = arith.mulf(op_attr, _ptx_ex2_approx(e_p))
                                    a_p = arith.minnumf(ra_p, c_max_alpha)
                                    hit_p = arith.andi(
                                        ok_p, arith.cmpf(arith.CmpFPredicate.OGE, a_p, c_alpha_thr)
                                    )
                                    fac = arith.mulf(a_p, cur_t)
                                    next_t = arith.subf(cur_t, fac)
                                    keep_p = arith.andi(
                                        hit_p, arith.cmpf(arith.CmpFPredicate.OGT, next_t, c_t_thr)
                                    )
                                    n_alive = arith.select(hit_p, keep_p, arith.constant(i1, 1))
                                    if_keep = scf.IfOp(keep_p, ep_tys, has_else=True)
                                    with ir.InsertionPoint(if_keep.then_block):
                                        new_acc = [
                                            math_d.fma(
                                                fac,
                                                cols[c] if cols is not None else _ld_col(c),
                                                cur_acc[c],
                                            )
                                            for c in range(cdim)
                                        ]
                                        cur_step = arith.addi(rel_h, k_rel)
                                        scf.yield_([next_t, cur_step, *new_acc])
                                    with ir.InsertionPoint(if_keep.else_block):
                                        scf.yield_([cur_t, cur_last, *cur_acc])
                                    scf.yield_([next_m, n_alive, *list(if_keep.results)])
                                scf.yield_(list(k_loop.results[1:]))
                            with ir.InsertionPoint(if_wa_h.else_block):
                                scf.yield_(cur_state)
                            cur_state = list(if_wa_h.results)

                        k_res = cur_state
                        next_alive = k_res[0]
                        rel_next = arith.addi(rel_w, c_chunk_i32)
                        if use_aos:
                            end_rel_e = _ptx_ld_shared_i32(b_meta_f, 16)
                            has_next_e = arith.cmpi(arith.CmpIPredicate.slt, rel_next, end_rel_e)
                            if_wait = scf.IfOp(has_next_e)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                scf.yield_([])
                            next_any = _ptx_bar_red_or_cta(next_alive)
                            if use_split:
                                assert (
                                    ckpt_cnt_ir is not None
                                    and ckpt_meta_ir is not None
                                    and ckpt_buf_ir is not None
                                    and s_ckpt_ir is not None
                                )
                                at_bnd = arith.cmpi(
                                    arith.CmpIPredicate.eq,
                                    arith.andi(rel_next, arith.constant(i32, split_stride - 1)),
                                    c0_i32,
                                )
                                split_next = has_next_e
                                if adaptive_split:
                                    cutoff = _ptx_ld_shared_i32(b_meta_f, 20)
                                    split_next = arith.cmpi(
                                        arith.CmpIPredicate.sgt,
                                        arith.subi(end_rel_e, rel_next),
                                        cutoff,
                                    )
                                not_sp_m = (
                                    arith.cmpi(
                                        arith.CmpIPredicate.eq,
                                        _ptx_ld_shared_i32(b_meta_f, 28),
                                        c0_i32,
                                    )
                                    if use_fwd_split
                                    else c1_i1
                                )
                                _mlir_splitk_store_planes(
                                    arith.andi(
                                        not_sp_m,
                                        arith.andi(arith.andi(split_next, next_any), at_bnd),
                                    ),
                                    _ptx_ld_shared_i32(b_meta_f, 8),
                                    rel_next,
                                    [k_res[1], *k_res[3 : 3 + cdim]],
                                    ckpt_cnt_ir,
                                    ckpt_meta_ir,
                                    ckpt_buf_ir,
                                    s_ckpt_ir,
                                    tid_i32,
                                    warp,
                                    lane,
                                    split_max_ckpts,
                                    half_warp_4x4=True,
                                )
                            scf.yield_(
                                [rel_next, arith.xori(cur_off_i32_f, c_chunk_i32), next_any, *k_res]
                            )
                        else:
                            next_any = _ptx_bar_red_or_cta(next_alive)
                            scf.yield_([rel_next, next_any, *k_res])

                    ep_start = (3 if use_fwd_split else 4) if use_aos else 3
                    scf.yield_(list(chunk_loop.results[ep_start:]))
                with ir.InsertionPoint(if_work.else_block):
                    if use_fwd_split:
                        scf.yield_([in_p, c1_f32, cm1_i32, *([c0_f32] * cdim)])
                    else:
                        scf.yield_([c1_f32, cm1_i32, *([c0_f32] * cdim)])

                if use_fwd_split:
                    alive_out = if_work.results[0]
                    ep_vals = list(if_work.results[1:])
                else:
                    alive_out = in_p
                    ep_vals = list(if_work.results)
            else:
                alive_out = in_p
                ep_vals = [c1_f32, cm1_i32, *([c0_f32] * cdim)]

            t_out = ep_vals[0]
            last_out = ep_vals[1]
            acc_out = ep_vals[2 : 2 + cdim]

            # Recompute epilogue pixel coordinates from px_f/py_f & tile_global
            # so pix_idx/in_p/img_id never occupy live registers across k_loop.
            tg_ep = _ptx_ld_shared_i32(b_meta_f, 8) if b_meta_f is not None else tile_global
            img_ep = arith.divui(tg_ep, arith.constant(i32, num_tiles_per_img))
            px_ep = arith.fptosi(i32, px_f)
            py_ep = arith.fptosi(i32, py_f)
            in_ep = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, py_ep, arith.constant(i32, height)),
                arith.cmpi(arith.CmpIPredicate.slt, px_ep, arith.constant(i32, width)),
            )
            pix_idx_ep = arith.addi(
                arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_ep), c_h_idx),
                        arith.index_cast(idx_ty, py_ep),
                    ),
                    c_w_idx,
                ),
                arith.index_cast(idx_ty, px_ep),
            )

            bg_vals: list[ir.Value] = []
            if has_bg:
                bg_base_idx = arith.index_cast(
                    idx_ty, img_ep if cdim == 1 else arith.muli(img_ep, arith.constant(i32, cdim))
                )
                for c in range(cdim):
                    bg_vals.append(
                        memref_d.load(
                            bg_ir,
                            [
                                bg_base_idx
                                if c == 0
                                else arith.addi(bg_base_idx, arith.constant(idx_ty, c))
                            ],
                        )
                    )

            def _emit_normal_epilogue() -> None:
                if_ep = scf.IfOp(in_ep)
                with ir.InsertionPoint(if_ep.then_block):
                    pix_base = (
                        pix_idx_ep
                        if cdim == 1
                        else arith.muli(pix_idx_ep, arith.constant(idx_ty, cdim))
                    )
                    for c in range(cdim):
                        val = math_d.fma(t_out, bg_vals[c], acc_out[c]) if has_bg else acc_out[c]
                        memref_d.store(
                            val,
                            out_rgb_ir,
                            [
                                pix_base
                                if c == 0
                                else arith.addi(pix_base, arith.constant(idx_ty, c))
                            ],
                        )
                    memref_d.store(arith.subf(c1_f32, t_out), out_alpha_ir, [pix_idx_ep])
                    if save_bwd_state:
                        memref_d.store(t_out, out_ft_ir, [pix_idx_ep])
                        memref_d.store(last_out, out_ll_ir, [pix_idx_ep])
                    scf.yield_([])
                if use_split:
                    assert tile_lseg_ir is not None and s_ckpt_ir is not None
                    if_lseg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                    with ir.InsertionPoint(if_lseg.then_block):
                        final_lseg = memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 1)])
                        memref_d.store(final_lseg, tile_lseg_ir, [arith.index_cast(idx_ty, tg_ep)])
                        scf.yield_([])

            if use_fwd_split:
                assert part_buf_ir is not None and part_last_ir is not None and b_meta_f is not None
                is_sp_ep = arith.cmpi(
                    arith.CmpIPredicate.ne, _ptx_ld_shared_i32(b_meta_f, 28), c0_i32
                )
                raw_bid_ep = _ptx_ld_shared_i32(b_meta_f, 96)
                if_sp_ep = scf.IfOp(is_sp_ep, has_else=True)
                with ir.InsertionPoint(if_sp_ep.then_block):
                    lx_t = arith.andi(px_ep, arith.constant(i32, 15))
                    ly_t = arith.andi(py_ep, arith.constant(i32, 15))
                    lpix64 = arith.extui(
                        i64, arith.ori(arith.shli(ly_t, arith.constant(i32, 4)), lx_t)
                    )
                    c8_i64 = arith.constant(i64, 8)
                    if cdim == 3:
                        v4_off64 = arith.shli(
                            arith.addi(arith.shli(arith.extui(i64, raw_bid_ep), c8_i64), lpix64),
                            arith.constant(i64, 2),
                        )
                        _ptx_st_global_v4_f32(
                            t_out, acc_out[0], acc_out[1], acc_out[2], part_buf_ir, v4_off64
                        )
                    else:
                        tbase64 = arith.muli(
                            arith.extui(i64, raw_bid_ep), arith.constant(i64, n_ck_ch)
                        )
                        part_vals = (t_out, *acc_out)
                        for ch_i, val_ch in enumerate(part_vals):
                            s64 = (
                                tbase64
                                if ch_i == 0
                                else arith.addi(tbase64, arith.constant(i64, ch_i))
                            )
                            off64 = arith.addi(arith.shli(s64, c8_i64), lpix64)
                            memref_d.store(val_ch, part_buf_ir, [arith.index_cast(idx_ty, off64)])
                    c_nohit = arith.constant(i32, 0x3FFFFFFF)
                    c_killed = arith.constant(i32, 0x40000000)
                    base_l = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sge, last_out, c0_i32), last_out, c_nohit
                    )
                    l_enc = arith.select(alive_out, base_l, arith.ori(base_l, c_killed))
                    poff64 = arith.addi(arith.shli(arith.extui(i64, raw_bid_ep), c8_i64), lpix64)
                    memref_d.store(l_enc, part_last_ir, [arith.index_cast(idx_ty, poff64)])
                    scf.yield_([])
                with ir.InsertionPoint(if_sp_ep.else_block):
                    _emit_normal_epilogue()
                    scf.yield_([])
            else:
                _emit_normal_epilogue()
            _cta_stack.close()

        _run_fwd(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    if n_isects > 0:
        if use_aos:
            scratch_types: tuple[object, ...] = (
                plgpu.SMEM((2 * chunk_sz * aos_stride,), jnp.float32),
                plgpu.SMEM((2 * chunk_sz,), jnp.int32),
                plgpu.SMEM((28 if use_fwd_split else 24,), jnp.int32),
            )
        else:
            scratch_types = (
                plgpu.SMEM((chunk_sz,), jnp.int32),
                plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
                plgpu.SMEM((24,), jnp.int32),
            )
    else:
        scratch_types = ()

    fwd_call_args: tuple[Array, ...] = (
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        pc_1d,
        packed_1d,
        *([tile_order_1d] if tile_order_1d is not None else ()),
        *(fwd_split_plan if (use_fwd_split and fwd_split_plan is not None) else ()),
        *([jax.lax.optimization_barrier(jnp.zeros((1,), dtype=jnp.int32))] if use_split else ()),
    )
    out_shapes: tuple[jax.ShapeDtypeStruct, ...] = (
        jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
        jax.ShapeDtypeStruct((pixels,), jnp.float32),
        jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
        jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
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
        *(
            (
                jax.ShapeDtypeStruct((int(fwd_split_max_tasks) * n_ck_ch * 256,), jnp.float32),
                jax.ShapeDtypeStruct((int(fwd_split_max_tasks) * 256,), jnp.int32),
            )
            if use_fwd_split
            else ()
        ),
    )
    return mgpu_call(
        kernel,
        out_shape=out_shapes,
        grid=(total_tiles + (int(fwd_split_max_tasks) if use_fwd_split else 0),),
        input_output_aliases={n_ro: 4} if use_split else {},
        scratch_types=scratch_types,
        uninit_outputs=(use_split or use_fwd_split),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(*fwd_call_args)


def _t8_group_id_arg(n_imgs: int, th: int, tw: int) -> Array:
    """Return serpentine group index for 4x(8x8)/CTA (32x8 strip) dispatch."""
    raw_g = mgpu_program_id(0)
    if tw % 4 != 0:
        return raw_g
    gx = tw // 4
    if n_imgs == 1:
        gy_s, gx_s = mgpu_planar_snake_2d(raw_g, th, gx, tile_width=4)
        return gy_s * jnp.int32(gx) + gx_s
    gpi_c = jnp.int32(th * gx)
    img_s = raw_g // gpi_c
    gy_s, gx_s = mgpu_planar_snake_2d(raw_g % gpi_c, th, gx, tile_width=4)
    return img_s * gpi_c + gy_s * jnp.int32(gx) + gx_s


def _mlir_shfl_idx_f32(val: ir.Value, src_lane: ir.Value) -> ir.Value:
    """Broadcast a float32 register from ``src_lane`` across all 32 warp lanes."""
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    return arith.bitcast(f32, _ptx_shfl_idx_i32(arith.bitcast(i32, val), src_lane))


def _mlir_load_3dgs_t8_lane(
    p_valid: ir.Value,
    g_pos: ir.Value,
    fid_ir: ir.Value,
    packed_ir: ir.Value,
    m2d_ir: ir.Value,
    con_ir: ir.Value,
    col_ir: ir.Value,
    opa_ir: ir.Value,
    w_cx: ir.Value,
    w_cy: ir.Value,
    *,
    cdim: int,
    use_aos: bool,
    aos_stride: int,
    cull_slot: int | None,
    gid_slot: int | None,
) -> tuple[ir.Value, ir.Value, list[ir.Value]]:
    """Load one Gaussian per warp lane (zero SMEM) and test reachability against its 8x8 tile."""
    idx_ty = ir.IndexType.get()
    i1 = ir.IntegerType.get_signless(1)
    i32 = ir.IntegerType.get_signless(32)
    i64 = ir.IntegerType.get_signless(64)
    f32 = ir.F32Type.get()
    c0_i1 = arith.constant(i1, 0)
    c0_i32 = arith.constant(i32, 0)
    cm1_i32 = arith.constant(i32, -1)
    c0_f32 = arith.constant(f32, 0.0)
    n_attr = 6 + cdim
    res_tys = [i1, i32, *([f32] * n_attr)]
    if_v = scf.IfOp(p_valid, res_tys, has_else=True)
    with ir.InsertionPoint(if_v.then_block):
        gid_l = memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])
        gid_ok = arith.cmpi(arith.CmpIPredicate.sge, gid_l, c0_i32)
        if_g = scf.IfOp(gid_ok, res_tys, has_else=True)
        with ir.InsertionPoint(if_g.then_block):
            if use_aos:
                need = max(
                    n_attr,
                    (cull_slot + 2) if cull_slot is not None else 0,
                    (gid_slot + 1) if gid_slot is not None else 0,
                )
                n_v4 = (need + 3) // 4
                base64 = arith.muli(arith.extsi(i64, gid_l), arith.constant(i64, aos_stride))
                raw: list[ir.Value] = []
                for vi in range(n_v4):
                    off64 = base64 if vi == 0 else arith.addi(base64, arith.constant(i64, vi * 4))
                    raw.extend(_ptx_ld_global_v4_f32(packed_ir, off64))
                attrs = raw[:n_attr]
                out_gid = arith.bitcast(i32, raw[gid_slot]) if gid_slot is not None else gid_l
                if cull_slot is not None:
                    reach = _mlir_reaches_rect_ext(
                        attrs[0], attrs[1], raw[cull_slot], raw[cull_slot + 1], w_cx, w_cy, 3.5, 3.5
                    )
                else:
                    reach = _mlir_reaches_rect(
                        attrs[0],
                        attrs[1],
                        attrs[2],
                        attrs[3],
                        attrs[4],
                        attrs[5],
                        w_cx,
                        w_cy,
                        3.5,
                        3.5,
                    )
            else:
                g_idx = arith.index_cast(idx_ty, gid_l)
                m_idx = arith.muli(g_idx, arith.constant(idx_ty, 2))
                c_idx = arith.muli(g_idx, arith.constant(idx_ty, 3))
                col_idx = g_idx if cdim == 1 else arith.muli(g_idx, arith.constant(idx_ty, cdim))
                mx = memref_d.load(m2d_ir, [m_idx])
                my = memref_d.load(m2d_ir, [arith.addi(m_idx, arith.constant(idx_ty, 1))])
                c0 = memref_d.load(con_ir, [c_idx])
                c1 = memref_d.load(con_ir, [arith.addi(c_idx, arith.constant(idx_ty, 1))])
                c2 = memref_d.load(con_ir, [arith.addi(c_idx, arith.constant(idx_ty, 2))])
                op = memref_d.load(opa_ir, [g_idx])
                cols = [
                    memref_d.load(
                        col_ir,
                        [col_idx if c == 0 else arith.addi(col_idx, arith.constant(idx_ty, c))],
                    )
                    for c in range(cdim)
                ]
                attrs = [mx, my, c0, c1, c2, op, *cols]
                out_gid = gid_l
                reach = _mlir_reaches_rect(mx, my, c0, c1, c2, op, w_cx, w_cy, 3.5, 3.5)
            scf.yield_([reach, out_gid, *attrs])
        with ir.InsertionPoint(if_g.else_block):
            scf.yield_([c0_i1, cm1_i32, *([c0_f32] * n_attr)])
        scf.yield_(list(if_g.results))
    with ir.InsertionPoint(if_v.else_block):
        scf.yield_([c0_i1, cm1_i32, *([c0_f32] * n_attr)])
    out = list(if_v.results)
    return out[0], out[1], out[2:]


def _forward_3dgs_pallas_t8(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    packed_1d: Array,
    *,
    n_imgs: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    use_aos: bool,
    aos_stride: int,
) -> tuple[Array, Array, Array, Array]:
    """Zero-barrier, zero-SMEM 4x(8x8)/CTA forward kernel (1 warp/tile, 2 horiz pix/lane)."""
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    num_groups = (total_tiles + 3) // 4
    cull_slot = _aos_cull_slot_3dgs(cdim, aos_stride) if use_aos else None

    def kernel(*k_args):
        ro_refs = k_args[:10]
        out_refs = k_args[10:14]
        group_id_arg = _t8_group_id_arg(n_imgs, th, tw)

        @plgpu.inline_mgpu(
            arg_types=(*(_REF_RO,) * 10, *(_REF_WO,) * 4, plgpu.Layout.WG_SPLAT),
            return_type=(),
        )
        def _run_fwd_t8(ctx, *ir_args):
            del ctx
            (
                m2d_ir,
                con_ir,
                col_ir,
                opa_ir,
                off_ir,
                fid_ir,
                bg_ir,
                msk_ir,
                pc_ir,
                packed_ir,
            ) = ir_args[:10]
            out_rgb_ir, out_alpha_ir, out_ft_ir, out_ll_ir = ir_args[10:14]
            group_id = _extract_splat(ir_args[14])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            tile_global = arith.ori(arith.shli(group_id, arith.constant(i32, 2)), warp)
            if_tile = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, tile_global, arith.constant(i32, total_tiles))
            )
            with ir.InsertionPoint(if_tile.then_block):
                c0_f32 = arith.constant(f32, 0.0)
                c05_f32 = arith.constant(f32, 0.5)
                c1_f32 = arith.constant(f32, 1.0)
                c_neg20_f32 = arith.constant(f32, -20.0)
                c_neg_log2e = arith.constant(f32, float(_NEG_LOG2E))
                c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
                c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
                c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))
                c_w_idx = arith.constant(idx_ty, width)
                c_h_idx = arith.constant(idx_ty, height)

                img_id = arith.divui(tile_global, arith.constant(i32, num_tiles_per_img))
                tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
                ty = arith.divui(tile_local, arith.constant(i32, tw))
                tx = arith.remui(tile_local, arith.constant(i32, tw))
                tx_px = arith.shli(tx, arith.constant(i32, 3))
                ty_px = arith.shli(ty, arith.constant(i32, 3))
                w_cx = arith.addf(arith.sitofp(f32, tx_px), arith.constant(f32, 4.0))
                w_cy = arith.addf(arith.sitofp(f32, ty_px), arith.constant(f32, 4.0))
                px0_i = arith.addi(
                    tx_px, arith.shli(arith.andi(lane, arith.constant(i32, 3)), c1_i32)
                )
                px1_i = arith.addi(px0_i, c1_i32)
                py_i = arith.addi(ty_px, arith.shrui(lane, arith.constant(i32, 2)))
                in_y = arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height))
                in_ps = [
                    arith.andi(
                        in_y, arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width))
                    )
                    for px_i in (px0_i, px1_i)
                ]
                px_fs = [arith.addf(arith.sitofp(f32, px_i), c05_f32) for px_i in (px0_i, px1_i)]
                py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)
                row_idx = arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                        arith.index_cast(idx_ty, py_i),
                    ),
                    c_w_idx,
                )
                pix_idxs = [
                    arith.addi(row_idx, arith.index_cast(idx_ty, px_i)) for px_i in (px0_i, px1_i)
                ]

                p_stride = 3 + cdim
                state_tys = [i1, f32, i32, *([f32] * cdim)] * 2
                init_state: list[ir.Value] = []
                for p in range(2):
                    init_state.extend([in_ps[p], c1_f32, cm1_i32, *([c0_f32] * cdim)])
                if n_isects > 0:
                    tile_idx = arith.index_cast(idx_ty, tile_global)
                    start = memref_d.load(off_ir, [tile_idx])
                    next_tile = arith.addi(tile_global, c1_i32)
                    is_last = arith.cmpi(
                        arith.CmpIPredicate.sge, next_tile, arith.constant(i32, total_tiles)
                    )
                    clamped_next = arith.select(
                        is_last, arith.constant(i32, total_tiles - 1), next_tile
                    )
                    next_off = memref_d.load(off_ir, [arith.index_cast(idx_ty, clamped_next)])
                    if has_pair_count:
                        pc_raw = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                        pc_pos = arith.maxsi(pc_raw, c0_i32)
                        last_end = arith.minsi(pc_pos, arith.constant(i32, n_isects))
                    else:
                        last_end = arith.constant(i32, n_isects)
                    end = arith.select(is_last, last_end, next_off)
                    if has_mask:
                        msk_raw = memref_d.load(msk_ir, [tile_idx])
                        msk_ok = (
                            msk_raw
                            if isinstance(msk_raw.type, ir.IntegerType) and msk_raw.type.width == 1
                            else arith.cmpi(
                                arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                            )
                        )
                        end = arith.select(msk_ok, end, start)
                    outer_tys = [i32, *state_tys]
                    c_loop = scf.WhileOp(outer_tys, [start, *init_state])
                    cb = c_loop.before.blocks.append(*outer_tys)
                    with ir.InsertionPoint(cb):
                        any_a = _ptx_vote_any(
                            arith.ori(cb.arguments[1], cb.arguments[1 + p_stride])
                        )
                        scf.condition(
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.slt, cb.arguments[0], end), any_a
                            ),
                            list(cb.arguments),
                        )
                    ca = c_loop.after.blocks.append(*outer_tys)
                    with ir.InsertionPoint(ca):
                        idx_w = ca.arguments[0]
                        g_pos = arith.addi(idx_w, lane)
                        reach_l, _, attrs_l = _mlir_load_3dgs_t8_lane(
                            arith.cmpi(arith.CmpIPredicate.slt, g_pos, end),
                            g_pos,
                            fid_ir,
                            packed_ir,
                            m2d_ir,
                            con_ir,
                            col_ir,
                            opa_ir,
                            w_cx,
                            w_cy,
                            cdim=cdim,
                            use_aos=use_aos,
                            aos_stride=aos_stride,
                            cull_slot=cull_slot,
                            gid_slot=None,
                        )
                        hit_mask0 = _ptx_vote_ballot(reach_l)
                        k_loop = scf.WhileOp([i32, *state_tys], [hit_mask0, *ca.arguments[1:]])
                        kb = k_loop.before.blocks.append(i32, *state_tys)
                        with ir.InsertionPoint(kb):
                            any_ka = _ptx_vote_any(
                                arith.ori(kb.arguments[1], kb.arguments[1 + p_stride])
                            )
                            scf.condition(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.ne, kb.arguments[0], c0_i32),
                                    any_ka,
                                ),
                                list(kb.arguments),
                            )
                        ka = k_loop.after.blocks.append(i32, *state_tys)
                        with ir.InsertionPoint(ka):
                            m_v = ka.arguments[0]
                            k_rel = _ptx_clz(_ptx_brev(m_v))
                            next_m = arith.andi(m_v, arith.subi(m_v, c1_i32))
                            mx_k = _mlir_shfl_idx_f32(attrs_l[0], k_rel)
                            my_k = _mlir_shfl_idx_f32(attrs_l[1], k_rel)
                            c0_k = _mlir_shfl_idx_f32(attrs_l[2], k_rel)
                            c1_k = _mlir_shfl_idx_f32(attrs_l[3], k_rel)
                            c2_k = _mlir_shfl_idx_f32(attrs_l[4], k_rel)
                            op_k = _mlir_shfl_idx_f32(attrs_l[5], k_rel)
                            dy = arith.subf(my_k, py_f)
                            c2_dy2 = arith.mulf(c2_k, arith.mulf(dy, dy))
                            c1_dy = arith.mulf(c1_k, dy)
                            p_cur = [
                                list(ka.arguments[1 + p * p_stride : 1 + (p + 1) * p_stride])
                                for p in range(2)
                            ]
                            p_meta = []
                            for p in range(2):
                                dx = arith.subf(mx_k, px_fs[p])
                                q_diag = math_d.fma(c0_k, arith.mulf(dx, dx), c2_dy2)
                                sig_p = math_d.fma(c1_dy, dx, arith.mulf(c05_f32, q_diag))
                                ok_p = arith.andi(
                                    p_cur[p][0],
                                    arith.cmpf(arith.CmpFPredicate.OGE, sig_p, c0_f32),
                                )
                                exp_arg = arith.select(
                                    ok_p, arith.mulf(c_neg_log2e, sig_p), c_neg20_f32
                                )
                                ra_p = arith.mulf(op_k, _ptx_ex2_approx(exp_arg))
                                a_p = arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OLT, ra_p, c_max_alpha),
                                    ra_p,
                                    c_max_alpha,
                                )
                                hit_p = arith.andi(
                                    ok_p, arith.cmpf(arith.CmpFPredicate.OGE, a_p, c_alpha_thr)
                                )
                                nt_p = arith.mulf(p_cur[p][1], arith.subf(c1_f32, a_p))
                                keep_p = arith.andi(
                                    hit_p, arith.cmpf(arith.CmpFPredicate.OGT, nt_p, c_t_thr)
                                )
                                n_alive = arith.select(hit_p, keep_p, p_cur[p][0])
                                p_meta.append((n_alive, keep_p, a_p, nt_p))
                            any_keep = _ptx_vote_any(arith.ori(p_meta[0][1], p_meta[1][1]))
                            if_ak = scf.IfOp(any_keep, state_tys, has_else=True)
                            with ir.InsertionPoint(if_ak.then_block):
                                col_k = [
                                    _mlir_shfl_idx_f32(attrs_l[6 + c], k_rel) for c in range(cdim)
                                ]
                                cur_step = arith.subi(arith.addi(idx_w, k_rel), start)
                                nxt_state: list[ir.Value] = []
                                for p in range(2):
                                    n_alive, keep_p, a_p, nt_p = p_meta[p]
                                    cur_t, cur_last = p_cur[p][1], p_cur[p][2]
                                    fac = arith.mulf(a_p, cur_t)
                                    nxt_state.append(n_alive)
                                    nxt_state.append(arith.select(keep_p, nt_p, cur_t))
                                    nxt_state.append(arith.select(keep_p, cur_step, cur_last))
                                    for c in range(cdim):
                                        acc_c = p_cur[p][3 + c]
                                        nxt_state.append(
                                            arith.select(
                                                keep_p, math_d.fma(fac, col_k[c], acc_c), acc_c
                                            )
                                        )
                                scf.yield_(nxt_state)
                            with ir.InsertionPoint(if_ak.else_block):
                                scf.yield_(
                                    [
                                        p_meta[0][0],
                                        *p_cur[0][1:],
                                        p_meta[1][0],
                                        *p_cur[1][1:],
                                    ]
                                )
                            scf.yield_([next_m, *if_ak.results])
                        scf.yield_(
                            [arith.addi(idx_w, arith.constant(i32, 32)), *k_loop.results[1:]]
                        )
                    final_state = list(c_loop.results[1:])
                else:
                    final_state = init_state

                bg_vals: list[ir.Value] = []
                if has_bg:
                    bg_base = arith.index_cast(
                        idx_ty,
                        img_id if cdim == 1 else arith.muli(img_id, arith.constant(i32, cdim)),
                    )
                    for c in range(cdim):
                        bg_vals.append(
                            memref_d.load(
                                bg_ir,
                                [
                                    bg_base
                                    if c == 0
                                    else arith.addi(bg_base, arith.constant(idx_ty, c))
                                ],
                            )
                        )
                for p in range(2):
                    ps = final_state[p * p_stride : (p + 1) * p_stride]
                    t_out, last_out = ps[1], ps[2]
                    if_ep = scf.IfOp(in_ps[p])
                    with ir.InsertionPoint(if_ep.then_block):
                        p_idx = pix_idxs[p]
                        p_base = (
                            p_idx if cdim == 1 else arith.muli(p_idx, arith.constant(idx_ty, cdim))
                        )
                        for c in range(cdim):
                            val = math_d.fma(t_out, bg_vals[c], ps[3 + c]) if has_bg else ps[3 + c]
                            memref_d.store(
                                val,
                                out_rgb_ir,
                                [
                                    p_base
                                    if c == 0
                                    else arith.addi(p_base, arith.constant(idx_ty, c))
                                ],
                            )
                        memref_d.store(arith.subf(c1_f32, t_out), out_alpha_ir, [p_idx])
                        if save_bwd_state:
                            memref_d.store(t_out, out_ft_ir, [p_idx])
                            memref_d.store(last_out, out_ll_ir, [p_idx])
                        scf.yield_([])
                scf.yield_([])

        _run_fwd_t8(*ro_refs, *out_refs, group_id_arg)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
        ),
        grid=(num_groups,),
        num_threads=1,
        pdl_wait=True,
        pdl_launch=True,
    )(m2d_1d, con_1d, col_1d, opa_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d, packed_1d)


def _backward_3dgs_pallas_t8(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    final_t_1d: Array,
    last_local_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    packed_1d: Array,
    zero_bufs: list[Array],
    *,
    zero_sizes: list[int],
    n_imgs: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    compute_absgrad: bool,
    has_alpha_grad: bool,
    use_aos: bool,
    aos_stride: int,
    gid_slot: int | None,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Zero-barrier, zero-SMEM 4x(8x8)/CTA backward kernel with butterfly warp reduction."""
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    num_groups = (total_tiles + 3) // 4
    cull_slot = _aos_cull_slot_3dgs(cdim, aos_stride) if use_aos else None
    n_ro = 13
    n_grad_bufs = len(zero_sizes)
    n_fields = 6 + cdim + (2 if compute_absgrad else 0)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        group_id_arg = _t8_group_id_arg(n_imgs, th, tw)

        @plgpu.inline_mgpu(
            arg_types=(*(_REF_RO,) * n_ro, *(_REF_RW,) * n_grad_bufs, plgpu.Layout.WG_SPLAT),
            return_type=(),
        )
        def _run_bwd_t8(ctx, *ir_args):
            del ctx
            (
                m2d_ir,
                con_ir,
                col_ir,
                opa_ir,
                off_ir,
                fid_ir,
                bg_ir,
                msk_ir,
                ft_ir,
                ll_ir,
                vr_ir,
                va_ir,
                packed_ir,
            ) = ir_args[:n_ro]
            g_m2d_ir, g_con_ir, g_col_ir, g_opa_ir = ir_args[n_ro : n_ro + 4]
            cur_g = n_ro + 4
            g_bg_ir = ir_args[cur_g] if has_bg else None
            if has_bg:
                cur_g += 1
            g_abs_ir = ir_args[cur_g] if compute_absgrad else None
            group_id = _extract_splat(ir_args[n_ro + n_grad_bufs])

            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            tile_global = arith.ori(arith.shli(group_id, arith.constant(i32, 2)), warp)
            if_tile = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, tile_global, arith.constant(i32, total_tiles))
            )
            with ir.InsertionPoint(if_tile.then_block):
                c0_f32 = arith.constant(f32, 0.0)
                c05_f32 = arith.constant(f32, 0.5)
                c1_f32 = arith.constant(f32, 1.0)
                cm1_f32 = arith.constant(f32, -1.0)
                c_neg20_f32 = arith.constant(f32, -20.0)
                c_neg_log2e = arith.constant(f32, float(_NEG_LOG2E))
                c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
                c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
                c_min_oma = arith.constant(f32, float(MIN_ONE_MINUS_ALPHA))
                c_w_idx = arith.constant(idx_ty, width)
                c_h_idx = arith.constant(idx_ty, height)

                img_id = arith.divui(tile_global, arith.constant(i32, num_tiles_per_img))
                tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
                ty = arith.divui(tile_local, arith.constant(i32, tw))
                tx = arith.remui(tile_local, arith.constant(i32, tw))
                tx_px = arith.shli(tx, arith.constant(i32, 3))
                ty_px = arith.shli(ty, arith.constant(i32, 3))
                w_cx = arith.addf(arith.sitofp(f32, tx_px), arith.constant(f32, 4.0))
                w_cy = arith.addf(arith.sitofp(f32, ty_px), arith.constant(f32, 4.0))
                px0_i = arith.addi(
                    tx_px, arith.shli(arith.andi(lane, arith.constant(i32, 3)), c1_i32)
                )
                px1_i = arith.addi(px0_i, c1_i32)
                py_i = arith.addi(ty_px, arith.shrui(lane, arith.constant(i32, 2)))
                in_y = arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height))
                px_fs = [arith.addf(arith.sitofp(f32, px_i), c05_f32) for px_i in (px0_i, px1_i)]
                py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)
                row_idx = arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                        arith.index_cast(idx_ty, py_i),
                    ),
                    c_w_idx,
                )

                pix_tfs: list[ir.Value] = []
                pix_lasts: list[ir.Value] = []
                pix_vas: list[ir.Value] = []
                pix_vrs: list[list[ir.Value]] = []
                ld_tys = [f32, i32, *([f32] if has_alpha_grad else []), *([f32] * cdim)]
                for px_i in (px0_i, px1_i):
                    in_p = arith.andi(
                        in_y, arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width))
                    )
                    if_lp = scf.IfOp(in_p, ld_tys, has_else=True)
                    with ir.InsertionPoint(if_lp.then_block):
                        p_idx = arith.addi(row_idx, arith.index_cast(idx_ty, px_i))
                        p_base = (
                            p_idx if cdim == 1 else arith.muli(p_idx, arith.constant(idx_ty, cdim))
                        )
                        ft_v = memref_d.load(ft_ir, [p_idx])
                        ll_v = memref_d.load(ll_ir, [p_idx])
                        vrs = [
                            memref_d.load(
                                vr_ir,
                                [
                                    p_base
                                    if c == 0
                                    else arith.addi(p_base, arith.constant(idx_ty, c))
                                ],
                            )
                            for c in range(cdim)
                        ]
                        if has_alpha_grad:
                            scf.yield_([ft_v, ll_v, memref_d.load(va_ir, [p_idx]), *vrs])
                        else:
                            scf.yield_([ft_v, ll_v, *vrs])
                    with ir.InsertionPoint(if_lp.else_block):
                        scf.yield_(
                            [
                                c0_f32,
                                cm1_i32,
                                *([c0_f32] if has_alpha_grad else []),
                                *([c0_f32] * cdim),
                            ]
                        )
                    vals = list(if_lp.results)
                    pix_tfs.append(vals[0])
                    pix_lasts.append(vals[1])
                    if has_alpha_grad:
                        pix_vas.append(vals[2])
                        pix_vrs.append(vals[3:])
                    else:
                        pix_vas.append(c0_f32)
                        pix_vrs.append(vals[2:])

                is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32)
                bg_dots = [c0_f32, c0_f32]
                if has_bg:
                    assert g_bg_ir is not None
                    bg_base_i32 = (
                        img_id if cdim == 1 else arith.muli(img_id, arith.constant(i32, cdim))
                    )
                    bg_base_idx = arith.index_cast(idx_ty, bg_base_i32)
                    for c in range(cdim):
                        bg_c = memref_d.load(
                            bg_ir,
                            [
                                bg_base_idx
                                if c == 0
                                else arith.addi(bg_base_idx, arith.constant(idx_ty, c))
                            ],
                        )
                        bg_dots[0] = math_d.fma(bg_c, pix_vrs[0][c], bg_dots[0])
                        bg_dots[1] = math_d.fma(bg_c, pix_vrs[1][c], bg_dots[1])
                        wbg = math_d.fma(
                            pix_tfs[0], pix_vrs[0][c], arith.mulf(pix_tfs[1], pix_vrs[1][c])
                        )
                        wbg = _mlir_warp_sum_f32(wbg)
                        if_bg = scf.IfOp(
                            arith.andi(is_l0, arith.cmpf(arith.CmpFPredicate.ONE, wbg, c0_f32))
                        )
                        with ir.InsertionPoint(if_bg.then_block):
                            dst = (
                                bg_base_i32
                                if c == 0
                                else arith.addi(bg_base_i32, arith.constant(i32, c))
                            )
                            _emit_atomic_add_elem(g_bg_ir, dst, wbg, True)
                            scf.yield_([])

                if n_isects > 0:
                    need_tf_vabg = has_alpha_grad or has_bg
                    tf_vabgs: list[ir.Value] = []
                    for p in range(2):
                        if has_alpha_grad:
                            term = arith.subf(pix_vas[p], bg_dots[p]) if has_bg else pix_vas[p]
                            tf_vabgs.append(arith.mulf(pix_tfs[p], term))
                        elif has_bg:
                            tf_vabgs.append(arith.mulf(cm1_f32, arith.mulf(pix_tfs[p], bg_dots[p])))
                        else:
                            tf_vabgs.append(c0_f32)
                    tile_idx = arith.index_cast(idx_ty, tile_global)
                    start = memref_d.load(off_ir, [tile_idx])
                    next_tile = arith.addi(tile_global, c1_i32)
                    is_last = arith.cmpi(
                        arith.CmpIPredicate.sge, next_tile, arith.constant(i32, total_tiles)
                    )
                    clamped_next = arith.select(
                        is_last, arith.constant(i32, total_tiles - 1), next_tile
                    )
                    end = arith.select(
                        is_last,
                        arith.constant(i32, n_isects),
                        memref_d.load(off_ir, [arith.index_cast(idx_ty, clamped_next)]),
                    )
                    if has_mask:
                        msk_raw = memref_d.load(msk_ir, [tile_idx])
                        msk_ok = (
                            msk_raw
                            if isinstance(msk_raw.type, ir.IntegerType) and msk_raw.type.width == 1
                            else arith.cmpi(
                                arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                            )
                        )
                        end = arith.select(msk_ok, end, start)
                    warp_max = _ptx_redux_max_s32(arith.maxsi(pix_lasts[0], pix_lasts[1]))
                    hi0 = arith.minsi(arith.subi(end, c1_i32), arith.addi(start, warp_max))
                    targets: list[tuple[ir.Value, int, int]] = [
                        (g_m2d_ir, 2, 0),
                        (g_m2d_ir, 2, 1),
                        (g_con_ir, 3, 0),
                        (g_con_ir, 3, 1),
                        (g_con_ir, 3, 2),
                        (g_opa_ir, 1, 0),
                        *[(g_col_ir, cdim, c) for c in range(cdim)],
                    ]
                    if compute_absgrad:
                        assert g_abs_ir is not None
                        targets.extend([(g_abs_ir, 2, 0), (g_abs_ir, 2, 1)])
                    p_stride = 1 + cdim
                    tb_tys = [f32] * (2 * p_stride)
                    init_tb = [pix_tfs[0], *([c0_f32] * cdim), pix_tfs[1], *([c0_f32] * cdim)]
                    c_loop = scf.WhileOp([i32, *tb_tys], [hi0, *init_tb])
                    cb = c_loop.before.blocks.append(i32, *tb_tys)
                    with ir.InsertionPoint(cb):
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.sge, cb.arguments[0], start),
                            list(cb.arguments),
                        )
                    ca = c_loop.after.blocks.append(i32, *tb_tys)
                    with ir.InsertionPoint(ca):
                        hi_w = ca.arguments[0]
                        base = arith.subi(hi_w, arith.constant(i32, 31))
                        g_pos = arith.addi(base, lane)
                        reach_l, gid_l, attrs_l = _mlir_load_3dgs_t8_lane(
                            arith.cmpi(arith.CmpIPredicate.sge, g_pos, start),
                            g_pos,
                            fid_ir,
                            packed_ir,
                            m2d_ir,
                            con_ir,
                            col_ir,
                            opa_ir,
                            w_cx,
                            w_cy,
                            cdim=cdim,
                            use_aos=use_aos,
                            aos_stride=aos_stride,
                            cull_slot=cull_slot,
                            gid_slot=gid_slot,
                        )
                        hit_mask0 = _ptx_vote_ballot(reach_l)
                        k_loop = scf.WhileOp([i32, *tb_tys], [hit_mask0, *ca.arguments[1:]])
                        kb = k_loop.before.blocks.append(i32, *tb_tys)
                        with ir.InsertionPoint(kb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.ne, kb.arguments[0], c0_i32),
                                list(kb.arguments),
                            )
                        ka = k_loop.after.blocks.append(i32, *tb_tys)
                        with ir.InsertionPoint(ka):
                            m_v = ka.arguments[0]
                            k_rel = arith.subi(arith.constant(i32, 31), _ptx_clz(m_v))
                            next_m = arith.xori(m_v, arith.shli(c1_i32, k_rel))
                            cur_step = arith.subi(arith.addi(base, k_rel), start)
                            mx_k = _mlir_shfl_idx_f32(attrs_l[0], k_rel)
                            my_k = _mlir_shfl_idx_f32(attrs_l[1], k_rel)
                            c0_k = _mlir_shfl_idx_f32(attrs_l[2], k_rel)
                            c1_k = _mlir_shfl_idx_f32(attrs_l[3], k_rel)
                            c2_k = _mlir_shfl_idx_f32(attrs_l[4], k_rel)
                            op_k = _mlir_shfl_idx_f32(attrs_l[5], k_rel)
                            dy = arith.subf(my_k, py_f)
                            c2_dy2 = arith.mulf(c2_k, arith.mulf(dy, dy))
                            c1_dy = arith.mulf(c1_k, dy)
                            tb_in = list(ka.arguments[1:])
                            p_eval = []
                            for p in range(2):
                                dx = arith.subf(mx_k, px_fs[p])
                                q_diag = math_d.fma(c0_k, arith.mulf(dx, dx), c2_dy2)
                                sig_p = math_d.fma(c1_dy, dx, arith.mulf(c05_f32, q_diag))
                                ok_p = arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sle, cur_step, pix_lasts[p]),
                                    arith.cmpf(arith.CmpFPredicate.OGE, sig_p, c0_f32),
                                )
                                exp_arg = arith.select(
                                    ok_p, arith.mulf(c_neg_log2e, sig_p), c_neg20_f32
                                )
                                vis_p = _ptx_ex2_approx(exp_arg)
                                ra_p = arith.mulf(op_k, vis_p)
                                a_p = arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OLT, ra_p, c_max_alpha),
                                    ra_p,
                                    c_max_alpha,
                                )
                                hit_p = arith.andi(
                                    ok_p, arith.cmpf(arith.CmpFPredicate.OGE, a_p, c_alpha_thr)
                                )
                                p_eval.append((hit_p, dx, vis_p, ra_p, a_p))
                            warp_hit = _ptx_vote_any(arith.ori(p_eval[0][0], p_eval[1][0]))
                            if_wh = scf.IfOp(warp_hit, tb_tys, has_else=True)
                            with ir.InsertionPoint(if_wh.then_block):
                                gid_k = _ptx_shfl_idx_i32(gid_l, k_rel)
                                col_k = [
                                    _mlir_shfl_idx_f32(attrs_l[6 + c], k_rel) for c in range(cdim)
                                ]
                                tb_out: list[ir.Value] = []
                                grads = [c0_f32] * n_fields
                                for p in range(2):
                                    hit_p, dx_p, vis_p, ra_p, a_p = p_eval[p]
                                    cur_t = tb_in[p * p_stride]
                                    cur_b = tb_in[p * p_stride + 1 : (p + 1) * p_stride]
                                    if_h = scf.IfOp(
                                        hit_p, [f32] * (p_stride + n_fields), has_else=True
                                    )
                                    with ir.InsertionPoint(if_h.then_block):
                                        oma = arith.subf(c1_f32, a_p)
                                        denom = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, oma, c_min_oma),
                                            oma,
                                            c_min_oma,
                                        )
                                        ra = _ptx_rcp_approx(denom)
                                        t_prev = arith.mulf(cur_t, ra)
                                        fac = arith.mulf(a_p, t_prev)
                                        va_term = (
                                            arith.mulf(tf_vabgs[p], ra) if need_tf_vabg else c0_f32
                                        )
                                        buf_new: list[ir.Value] = []
                                        gcol_p: list[ir.Value] = []
                                        for c in range(cdim):
                                            vr_c = pix_vrs[p][c]
                                            gcol_p.append(arith.mulf(fac, vr_c))
                                            va_term = math_d.fma(
                                                arith.subf(
                                                    arith.mulf(col_k[c], t_prev),
                                                    arith.mulf(cur_b[c], ra),
                                                ),
                                                vr_c,
                                                va_term,
                                            )
                                            buf_new.append(math_d.fma(col_k[c], fac, cur_b[c]))
                                        unclamped = arith.cmpf(
                                            arith.CmpFPredicate.OLE, ra_p, c_max_alpha
                                        )
                                        va_m = arith.select(unclamped, va_term, c0_f32)
                                        v_sigma = arith.mulf(cm1_f32, arith.mulf(ra_p, va_m))
                                        vx = arith.mulf(v_sigma, dx_p)
                                        vy = arith.mulf(v_sigma, dy)
                                        gmx_p = math_d.fma(c0_k, vx, arith.mulf(c1_k, vy))
                                        gmy_p = math_d.fma(c1_k, vx, arith.mulf(c2_k, vy))
                                        contrib = [
                                            gmx_p,
                                            gmy_p,
                                            arith.mulf(c05_f32, arith.mulf(vx, dx_p)),
                                            arith.mulf(vx, dy),
                                            arith.mulf(c05_f32, arith.mulf(vy, dy)),
                                            arith.mulf(vis_p, va_m),
                                            *gcol_p,
                                        ]
                                        if compute_absgrad:
                                            contrib.extend([_ptx_abs(gmx_p), _ptx_abs(gmy_p)])
                                        new_g = (
                                            contrib
                                            if p == 0
                                            else [
                                                arith.addf(grads[i], contrib[i])
                                                for i in range(n_fields)
                                            ]
                                        )
                                        scf.yield_([t_prev, *buf_new, *new_g])
                                    with ir.InsertionPoint(if_h.else_block):
                                        scf.yield_(
                                            [
                                                cur_t,
                                                *cur_b,
                                                *([c0_f32] * n_fields if p == 0 else grads),
                                            ]
                                        )
                                    hr = list(if_h.results)
                                    tb_out.extend(hr[:p_stride])
                                    grads = hr[p_stride:]
                                red_val, shift_out = _mlir_butterfly_warp_sums(grads, lane)
                                f_local = arith.shrui(lane, arith.constant(i32, shift_out))
                                low_mask = arith.constant(i32, (1 << shift_out) - 1)
                                do_at = arith.andi(
                                    arith.andi(
                                        arith.cmpi(
                                            arith.CmpIPredicate.eq,
                                            arith.andi(lane, low_mask),
                                            c0_i32,
                                        ),
                                        arith.cmpi(
                                            arith.CmpIPredicate.slt,
                                            f_local,
                                            arith.constant(i32, n_fields),
                                        ),
                                    ),
                                    arith.cmpf(arith.CmpFPredicate.ONE, red_val, c0_f32),
                                )
                                if_at = scf.IfOp(do_at)
                                with ir.InsertionPoint(if_at.then_block):
                                    for fi, (ref_f, st_f, off_f) in enumerate(targets):
                                        if_fi = scf.IfOp(
                                            arith.cmpi(
                                                arith.CmpIPredicate.eq,
                                                f_local,
                                                arith.constant(i32, fi),
                                            )
                                        )
                                        with ir.InsertionPoint(if_fi.then_block):
                                            dst = (
                                                gid_k
                                                if st_f == 1
                                                else arith.muli(gid_k, arith.constant(i32, st_f))
                                            )
                                            if off_f != 0:
                                                dst = arith.addi(dst, arith.constant(i32, off_f))
                                            _emit_atomic_add_elem(ref_f, dst, red_val, True)
                                            scf.yield_([])
                                    scf.yield_([])
                                scf.yield_(tb_out)
                            with ir.InsertionPoint(if_wh.else_block):
                                scf.yield_(tb_in)
                            scf.yield_([next_m, *if_wh.results])
                        scf.yield_([arith.subi(hi_w, arith.constant(i32, 32)), *k_loop.results[1:]])
                scf.yield_([])

        _run_bwd_t8(*ro_refs, *out_refs, group_id_arg)

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(num_groups,),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        num_threads=1,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        final_t_1d,
        last_local_1d,
        v_rgb_1d,
        v_alpha_1d,
        packed_1d,
        *zero_bufs,
    )
    gm, gc, gcol, gop = res[:4]
    cur_r = 4
    gbg = res[cur_r] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    if has_bg:
        cur_r += 1
    gabs = res[cur_r] if compute_absgrad else jnp.zeros((1,), dtype=jnp.float32)
    return gm, gc, gcol, gop, gbg, gabs


def _forward_3dgs_pallas(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    *,
    packed_1d: Array | None = None,
    use_aos: bool = False,
    aos_stride: int = 12,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    adaptive_split: bool = False,
) -> tuple[Array, ...]:
    if tile_size == 16 and cdim <= 8:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        total_tiles_f = n_imgs * tw * th
        use_bwd_split_f = split_max_ckpts > 0 and use_aos and save_bwd_state and n_isects > 0
        use_fwd_split = (
            use_aos
            and tile_order_1d is not None
            and (not has_mask)
            and cdim <= 4
            and total_tiles_f >= 64
            and n_isects >= _FWD_SPLIT_MIN_LEN_3DGS
        )
        if use_fwd_split:
            assert tile_order_1d is not None
            fs_seg = 2 * int(split_stride)
            fs_meta, fs_tinfo, fs_task, fs_flag = _plan_fwd_split_3dgs(
                off_1d,
                pc_1d,
                tile_order_1d,
                total_tiles=total_tiles_f,
                n_isects=n_isects,
                has_pair_count=has_pair_count,
                fwd_seg=fs_seg,
                min_len=_FWD_SPLIT_MIN_LEN_3DGS,
                max_tiles=_FWD_SPLIT_MAX_TILES_3DGS,
                max_tasks=_FWD_SPLIT_MAX_TASKS_3DGS,
            )
            raw_fwd = _forward_3dgs_pallas_fused(
                m2d_1d,
                con_1d,
                col_1d,
                opa_1d,
                off_1d,
                fid_1d,
                bg_1d,
                msk_1d,
                pc_1d,
                packed_arg,
                n_imgs=n_imgs,
                width=width,
                height=height,
                tw=tw,
                th=th,
                n_isects=n_isects,
                cdim=cdim,
                has_bg=has_bg,
                has_mask=has_mask,
                has_pair_count=has_pair_count,
                save_bwd_state=save_bwd_state,
                use_aos=use_aos,
                aos_stride=aos_stride,
                tile_order_1d=tile_order_1d,
                split_max_ckpts=split_max_ckpts,
                split_stride=split_stride,
                adaptive_split=adaptive_split,
                fwd_split_plan=(fs_meta, fs_task, fs_flag),
                fwd_split_max_tasks=_FWD_SPLIT_MAX_TASKS_3DGS,
                fwd_split_seg=fs_seg,
            )
            n_base = 8 if use_bwd_split_f else 4
            part_buf, part_last = raw_fwd[n_base], raw_fwd[n_base + 1]
            dummy_i32 = jnp.zeros((1,), dtype=jnp.int32)
            dummy_f32 = jnp.zeros((1,), dtype=jnp.float32)
            return _combine_fwd_split_3dgs(
                fs_meta,
                fs_tinfo,
                part_buf,
                part_last,
                bg_1d,
                raw_fwd[0],
                raw_fwd[1],
                raw_fwd[2],
                raw_fwd[3],
                raw_fwd[4] if use_bwd_split_f else dummy_i32,
                raw_fwd[5] if use_bwd_split_f else dummy_i32,
                raw_fwd[6] if use_bwd_split_f else dummy_f32,
                raw_fwd[7] if use_bwd_split_f else dummy_i32,
                n_imgs=n_imgs,
                width=width,
                height=height,
                tw=tw,
                th=th,
                cdim=cdim,
                has_bg=has_bg,
                save_bwd_state=save_bwd_state,
                use_split=use_bwd_split_f,
                split_max_ckpts=split_max_ckpts,
                fwd_seg=fs_seg,
                max_tiles=_FWD_SPLIT_MAX_TILES_3DGS,
                adaptive_split=adaptive_split,
                double_stride_tag=True,
            )
        return _forward_3dgs_pallas_fused(
            m2d_1d,
            con_1d,
            col_1d,
            opa_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            pc_1d,
            packed_arg,
            n_imgs=n_imgs,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            has_pair_count=has_pair_count,
            save_bwd_state=save_bwd_state,
            use_aos=use_aos,
            aos_stride=aos_stride,
            tile_order_1d=tile_order_1d,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
            adaptive_split=adaptive_split,
        )
    if tile_size == 8 and cdim <= 8:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        return _forward_3dgs_pallas_t8(
            m2d_1d,
            con_1d,
            col_1d,
            opa_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            pc_1d,
            packed_arg,
            n_imgs=n_imgs,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            has_pair_count=has_pair_count,
            save_bwd_state=save_bwd_state,
            use_aos=use_aos,
            aos_stride=aos_stride,
        )
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_h = 16 if cdim <= 4 else 8
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, target_h, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, align_to(n_pix, 128))
    chunk_sz = _FWD_CHUNK
    prefetch_col = cdim <= 8
    n_attr = 6 + (cdim if prefetch_col else 0)

    def kernel(
        m2d_ref,
        con_ref,
        col_ref,
        opa_ref,
        off_ref,
        fid_ref,
        bg_ref,
        msk_ref,
        pc_ref,
        out_rgb_ref,
        out_alpha_ref,
        out_final_t_ref,
        out_last_local_ref,
        s_idx_ref,
        s_attr_ref,
    ):
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        start = off_ref[tile_global]
        next_t = jnp.minimum(tile_global + jnp.int32(1), jnp.int32(total_tiles - 1))
        next_off = off_ref[next_t]
        if has_pair_count:
            last_end = jnp.clip(pc_ref[jnp.int32(0)], jnp.int32(0), jnp.int32(n_isects))
        else:
            last_end = jnp.int32(n_isects)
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
        px_f = xs.astype(jnp.float32) + jnp.float32(0.5)
        py_f = ys.astype(jnp.float32) + jnp.float32(0.5)

        acc0 = tuple(mgpu_zeros(vec_n, jnp.float32) for _ in range(cdim))
        t0 = mgpu_full(vec_n, jnp.float32(1.0), jnp.float32)
        alive0 = in_img
        last0 = mgpu_full(vec_n, jnp.int32(-1), jnp.int32)

        fwd_fields: list[tuple[bool, object, int, int, float]] = [
            (False, m2d_ref, 2, 0, 0.0),
            (False, m2d_ref, 2, 1, 0.0),
            (False, con_ref, 3, 0, 0.0),
            (False, con_ref, 3, 1, 0.0),
            (False, con_ref, 3, 2, 0.0),
            (False, opa_ref, 1, 0, 0.0),
        ]
        if prefetch_col:
            for c in range(cdim):
                fwd_fields.append((False, col_ref, cdim, c, 0.0))

        def cond(carry):
            idx, _, _, alive, _ = carry
            return (idx < end) & mgpu_any_cta(alive)

        def body(carry):
            idx, acc, T, alive, last_local = carry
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
            )

            def step_k(k, st):
                acc_s, T_s, alive_s, last_s = st
                cur = idx + jnp.int32(k)
                g = mgpu_smem_load_scalar(s_idx_ref, k)
                g_ok = g >= jnp.int32(0)
                gs = jnp.maximum(g, jnp.int32(0))
                mx = mgpu_smem_load_scalar(s_attr_ref, k)
                my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + jnp.int32(k))
                c0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + jnp.int32(k))
                c1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + jnp.int32(k))
                c2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + jnp.int32(k))
                op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + jnp.int32(k))

                dx = mx - px_f
                dy = my - py_f
                sigma = jnp.float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                alpha = jnp.minimum(
                    jnp.float32(MAX_ALPHA),
                    op * jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0))),
                )
                hit = (
                    alive_s
                    & g_ok
                    & (sigma >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                next_T = T_s * (jnp.float32(1.0) - alpha)
                keep = next_T > jnp.float32(TRANSMITTANCE_THRESHOLD)
                contrib = hit & keep
                fac = jnp.where(contrib, alpha * T_s, jnp.float32(0.0))

                base_c = gs * jnp.int32(cdim)
                acc_n = tuple(
                    acc_s[c]
                    + fac
                    * (
                        mgpu_smem_load_scalar(
                            s_attr_ref, jnp.int32((6 + c) * chunk_sz) + jnp.int32(k)
                        )
                        if prefetch_col
                        else col_ref[base_c + jnp.int32(c)]
                    )
                    for c in range(cdim)
                )
                T_n = jnp.where(contrib, next_T, T_s)
                last_n = jnp.where(contrib, cur - start, last_s)
                alive_n = jnp.where(hit, keep, alive_s & g_ok)
                return (acc_n, T_n, alive_n, last_n)

            acc_n, T_n, alive_n, last_n = lax.fori_loop(
                0, chunk_sz, step_k, (acc, T, alive, last_local)
            )
            return (idx + jnp.int32(chunk_sz), acc_n, T_n, alive_n, last_n)

        if n_isects > 0:
            _, acc, T, _, last_local = lax.while_loop(cond, body, (start, acc0, t0, alive0, last0))
        else:
            acc, T, last_local = acc0, t0, last0

        for c in range(cdim):
            val = acc[c]
            if has_bg:
                val = val + T * bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
            mgpu_store(out_rgb_ref, pix_idx * jnp.int32(cdim) + jnp.int32(c), val, mask=in_img)
        mgpu_store(out_alpha_ref, pix_idx, jnp.float32(1.0) - T, mask=in_img)
        if save_bwd_state:
            mgpu_store(out_final_t_ref, pix_idx, T, mask=in_img)
            mgpu_store(out_last_local_ref, pix_idx, last_local, mask=in_img)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
        ),
        grid=(total_tiles, subs_per_tile),
        scratch_types=(
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
        compiler_params=None,
    )(m2d_1d, con_1d, col_1d, opa_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)


def _det_reduce_rows_pallas(
    rows_1d: Array,
    flags_1d: Array,
    perm: DetPerm,
    outs: list[Array],
    cols: list[tuple[int, int, int]],
) -> list[Array]:
    """Add each segment's flagged rows, in a fixed order, into the zero-initialized gradients.

    A row holds ``len(cols)`` values. Column ``k``, with ``(i, stride, off) = cols[k]``, is added
    into ``outs[i][g * stride + off]`` for the segment's Gaussian ``g``. ``_DET_GROUP`` lanes own
    one segment: lane ``s`` adds the segment's rows ``s``, ``s + _DET_GROUP``, ... in order, and
    a fixed ``shfl.sync.down`` tree combines the lanes, so the sums do not depend on scheduling.
    A row whose flag is zero was never written and is skipped. Gaussians without a non-empty
    active segment keep their zero gradient.
    """
    n_row, n_out = len(cols), len(outs)
    n_seg = int(perm.ends.shape[0])
    if n_seg <= 0:
        return list(outs)
    has_seg = perm.seg is not None
    group = _DET_GROUP
    segs_per_block = 256 // group
    shfl_c = ((32 - group) << 8) | 31  # shuffle within aligned groups of ``group`` lanes
    in_arrays = [rows_1d, flags_1d, perm.ends, *([perm.seg] if has_seg else []), perm.limits]
    n_in = len(in_arrays)

    def kernel(*refs):
        in_refs, out_refs = refs[:n_in], refs[n_in + n_out : n_in + 2 * n_out]
        bid_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(*((_REF_RO,) * n_in), *((_REF_RW,) * n_out), plgpu.Layout.WG_SPLAT),
            return_type=(),
        )
        def _red(ctx, *ir_args):
            del ctx
            rows_ir, flags_ir, ends_ir = ir_args[:3]
            seg_ir = ir_args[3] if has_seg else None
            lim_ir = ir_args[n_in - 1]
            out_irs = ir_args[n_in : n_in + n_out]
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c0_f32 = arith.constant(f32, 0.0)
            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            sub = arith.andi(tid, arith.constant(i32, group - 1))
            seg_i = arith.addi(
                arith.muli(_extract_splat(ir_args[-1]), arith.constant(i32, segs_per_block)),
                arith.shrui(tid, arith.constant(i32, group.bit_length() - 1)),
            )
            n_act = arith.minsi(
                memref_d.load(lim_ir, [arith.constant(idx_ty, 0)]), arith.constant(i32, n_seg)
            )
            n_rows = memref_d.load(lim_ir, [arith.constant(idx_ty, 1)])
            active = arith.cmpi(arith.CmpIPredicate.slt, seg_i, n_act)
            seg_ci = arith.minsi(seg_i, arith.constant(i32, n_seg - 1))
            seg_c = arith.index_cast(idx_ty, seg_ci)
            prev_c = arith.index_cast(idx_ty, arith.maxsi(arith.subi(seg_ci, c1_i32), c0_i32))
            has_prev = arith.andi(active, arith.cmpi(arith.CmpIPredicate.sgt, seg_i, c0_i32))
            seg_s = arith.select(
                has_prev, arith.minsi(memref_d.load(ends_ir, [prev_c]), n_rows), c0_i32
            )
            seg_e = arith.select(
                active, arith.minsi(memref_d.load(ends_ir, [seg_c]), n_rows), c0_i32
            )

            loop = scf.ForOp(
                arith.index_cast(idx_ty, arith.addi(seg_s, sub)),
                arith.index_cast(idx_ty, seg_e),
                arith.constant(idx_ty, group),
                [c0_f32] * n_row,
            )
            with ir.InsertionPoint(loop.body):
                r = loop.induction_variable
                acc_in = list(loop.inner_iter_args)
                written = arith.cmpf(arith.CmpFPredicate.ONE, memref_d.load(flags_ir, [r]), c0_f32)
                if_w = scf.IfOp(written, [f32] * n_row, has_else=True)
                with ir.InsertionPoint(if_w.then_block):
                    base = arith.muli(r, arith.constant(idx_ty, n_row))
                    scf.yield_(
                        [
                            arith.addf(
                                acc_in[f],
                                memref_d.load(
                                    rows_ir,
                                    [
                                        base
                                        if f == 0
                                        else arith.addi(base, arith.constant(idx_ty, f))
                                    ],
                                ),
                            )
                            for f in range(n_row)
                        ]
                    )
                with ir.InsertionPoint(if_w.else_block):
                    scf.yield_(acc_in)
                scf.yield_(list(if_w.results))
            acc = list(loop.results)
            delta = group // 2
            while delta >= 1:
                acc = [
                    arith.addf(
                        a,
                        _inline_ptx(
                            f"shfl.sync.down.b32 $0, $1, {delta}, {shfl_c}, 0xffffffff;",
                            a,
                            result_types=f32,
                            has_side_effects=True,
                            convergent=True,
                        ),
                    )
                    for a in acc
                ]
                delta //= 2

            do_store = arith.andi(
                arith.cmpi(arith.CmpIPredicate.eq, sub, c0_i32),
                arith.cmpi(arith.CmpIPredicate.slt, seg_s, seg_e),
            )
            if_st = scf.IfOp(do_store)
            with ir.InsertionPoint(if_st.then_block):
                g = memref_d.load(seg_ir, [seg_c]) if seg_ir is not None else seg_c
                gi = arith.index_cast(idx_ty, g) if seg_ir is not None else seg_c

                for val, (i, stride, off) in zip(acc, cols, strict=True):
                    ix = arith.muli(gi, arith.constant(idx_ty, stride)) if stride != 1 else gi
                    if off:
                        ix = arith.addi(ix, arith.constant(idx_ty, off))
                    memref_d.store(val, out_irs[i], [ix])
                scf.yield_([])

        _red(*in_refs, *out_refs, bid_arg)

    return list(
        mgpu_call(
            kernel,
            out_shape=tuple(jax.ShapeDtypeStruct(a.shape, jnp.float32) for a in outs),
            grid=(cdiv(n_seg, segs_per_block),),
            num_threads=2,
            input_output_aliases={n_in + i: i for i in range(n_out)},
            pdl_wait=True,
            pdl_launch=True,
        )(*in_arrays, *outs)
    )


def _det_perm_from_ids(
    fid_1d: Array, pc_1d: Array | None, *, n_isects: int, m_count: int
) -> DetPerm:
    """Build the deterministic row layout from sorted ``flatten_ids`` with XLA.

    Segments follow Gaussian ids, and each segment keeps its pairs in sorted (tile) order. Used
    when the caller has no layout from ``isect_tiles_pallas``. Pairs at or after ``pair_count``
    (the unsorted tail of a padded arena) and negative ids are left out.
    """
    m_alloc = max(m_count, 1)
    valid = fid_1d >= 0
    if pc_1d is not None:
        pc = jnp.clip(pc_1d.reshape(-1)[0], 0, n_isects)
        valid = valid & (jnp.arange(n_isects, dtype=jnp.int32) < pc)
    key = jnp.where(valid, fid_1d, m_alloc).astype(jnp.int32)
    order = jnp.argsort(key, stable=True).astype(jnp.int32)
    rows = (
        jnp.zeros((n_isects,), jnp.int32)
        .at[order]
        .set(jnp.arange(n_isects, dtype=jnp.int32), unique_indices=True)
    )
    counts = jnp.zeros((m_alloc,), jnp.int32).at[key].add(1, mode="drop")
    return DetPerm(
        rows=rows,
        ends=jnp.cumsum(counts, dtype=jnp.int32),
        seg=None,
        limits=jnp.array([m_alloc, n_isects], jnp.int32),
    )


def _backward_3dgs_pallas(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    final_t_1d: Array,
    last_local_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    *,
    packed_1d: Array | None = None,
    use_aos: bool = False,
    aos_stride: int = 12,
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    compute_absgrad: bool,
    has_alpha_grad: bool = True,
    deterministic: bool = False,
    det_perm: DetPerm | None = None,
    gid_slot: int | None = None,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    zero_radii_1d: Array | None = None,
    mask_sh_grad: bool = False,
    zero_words: bool = False,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    m_alloc = max(m_count, 1)
    bg_alloc = n_imgs * cdim if has_bg else 1
    abs_alloc = m_alloc * 2 if compute_absgrad else 1
    fused = tile_size == 16 and cdim <= 8
    if deterministic and not fused:
        raise NotImplementedError(
            "deterministic rasterization supports 16x16 tiles and at most 8 channels per call; "
            f"got tile_size={tile_size}, channels={cdim}"
        )

    if n_isects == 0 and not has_bg:
        return (
            jnp.zeros((m_alloc * 2,), dtype=jnp.float32),
            jnp.zeros((m_alloc * 3,), dtype=jnp.float32),
            jnp.zeros((m_alloc * cdim,), dtype=jnp.float32),
            jnp.zeros((m_alloc,), dtype=jnp.float32),
            jnp.zeros((bg_alloc,), dtype=jnp.float32),
            jnp.zeros((abs_alloc,), dtype=jnp.float32),
        )

    zero_sizes = [m_alloc * 2, m_alloc * 3, m_alloc * cdim, m_alloc]
    row_mults = [2, 3, cdim, -1]
    if has_bg:
        zero_sizes.append(bg_alloc)
        row_mults.append(0)
    if compute_absgrad:
        zero_sizes.append(abs_alloc)
        row_mults.append(2)
    if deterministic and has_bg:
        zero_sizes.append(n_imgs * tw * th * cdim)  # per-tile background partial sums
    if det_perm is not None:
        zero_sizes.append(n_isects)  # row flags
    if mask_sh_grad and zero_radii_1d is not None:
        # Keep the four gradient buffers out of the forward sort/pack live set.
        # Otherwise XLA can schedule their zero fill as early as projection.
        zero_radii_1d, v_rgb_1d = jax.lax.optimization_barrier((zero_radii_1d, v_rgb_1d))
    zero_bufs = (
        mgpu_zero_buffers_warp32(
            zero_sizes, row_mults, zero_radii_1d, m_count, vis_words=zero_words
        )
        if zero_radii_1d is not None and m_count > 0 and (not deterministic) and det_perm is None
        else mgpu_zero_buffers(zero_sizes)
    )

    if fused:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        return _backward_3dgs_pallas_fused(
            m2d_1d,
            con_1d,
            col_1d,
            opa_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            final_t_1d,
            last_local_1d,
            v_rgb_1d,
            v_alpha_1d,
            packed_arg,
            zero_bufs,
            zero_sizes=zero_sizes,
            n_imgs=n_imgs,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            compute_absgrad=compute_absgrad,
            has_alpha_grad=has_alpha_grad,
            use_aos=use_aos,
            aos_stride=aos_stride,
            deterministic=deterministic,
            det_perm=det_perm,
            gid_slot=gid_slot,
            tile_order_1d=tile_order_1d,
            split_state=split_state,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
            zero_radii_1d=zero_radii_1d,
            mask_sh_grad=mask_sh_grad,
        )
    if tile_size == 8 and cdim <= 8:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        return _backward_3dgs_pallas_t8(
            m2d_1d,
            con_1d,
            col_1d,
            opa_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            final_t_1d,
            last_local_1d,
            v_rgb_1d,
            v_alpha_1d,
            packed_arg,
            zero_bufs,
            zero_sizes=zero_sizes,
            n_imgs=n_imgs,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            compute_absgrad=compute_absgrad,
            has_alpha_grad=has_alpha_grad,
            use_aos=use_aos,
            aos_stride=aos_stride,
            gid_slot=gid_slot,
        )

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_h = 16 if cdim <= 4 else 8
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, target_h, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, align_to(n_pix, 128))
    chunk_sz = _BWD_CHUNK
    prefetch_col = cdim <= 8
    batch_col = cdim <= 8
    n_attr = 6 + (cdim if prefetch_col else 0)
    n_grad = 6 + (cdim if batch_col else 0) + (2 if compute_absgrad else 0)
    n_ro = 12
    n_grad_bufs = len(zero_sizes)

    def kernel(*k_args):
        (
            m2d_ref,
            con_ref,
            col_ref,
            opa_ref,
            off_ref,
            fid_ref,
            bg_ref,
            msk_ref,
            ft_ref,
            ll_ref,
            vrgb_ref,
            va_ref,
        ) = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        s_idx_ref, s_attr_ref, s_grad_ref = k_args[n_ro + 2 * n_grad_bufs :]
        g_m2d_ref, g_con_ref, g_col_ref, g_opa_ref = out_refs[:4]
        cur_o = 4
        g_bg_ref = out_refs[cur_o] if has_bg else None
        if has_bg:
            cur_o += 1
        g_abs_ref = out_refs[cur_o] if compute_absgrad else None
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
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
        px_f = xs.astype(jnp.float32) + jnp.float32(0.5)
        py_f = ys.astype(jnp.float32) + jnp.float32(0.5)

        start = off_ref[tile_global]
        my_last = mgpu_load(ll_ref, pix_idx, mask=in_img, other=jnp.int32(-1))
        if has_mask:
            msk_ok = mgpu_load(msk_ref, tile_global, upcast_i8_to_i32=True) != jnp.int32(0)
            my_last = lax.cond(
                msk_ok,
                lambda x: x,
                lambda _: mgpu_full(vec_n, jnp.int32(-1), jnp.int32),
                my_last,
            )
        T_final = mgpu_load(ft_ref, pix_idx, mask=in_img, other=jnp.float32(1.0))
        z1d = mgpu_zeros(vec_n, jnp.float32)
        v_a = (
            mgpu_load(va_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
            if has_alpha_grad
            else z1d
        )

        vr = tuple(
            mgpu_load(
                vrgb_ref,
                pix_idx * jnp.int32(cdim) + jnp.int32(c),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            for c in range(cdim)
        )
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
        if has_alpha_grad:
            tf_vabg = T_final * (v_a - bg_dot) if has_bg else T_final * v_a
        else:
            tf_vabg = jnp.float32(-1.0) * T_final * bg_dot if has_bg else z1d

        bwd_fields: list[tuple[bool, object, int, int, float]] = [
            (False, m2d_ref, 2, 0, 0.0),
            (False, m2d_ref, 2, 1, 0.0),
            (False, con_ref, 3, 0, 0.0),
            (False, con_ref, 3, 1, 0.0),
            (False, con_ref, 3, 2, 0.0),
            (False, opa_ref, 1, 0, 0.0),
        ]
        if prefetch_col:
            for c in range(cdim):
                bwd_fields.append((False, col_ref, cdim, c, 0.0))

        flush_specs: list[tuple[int, bool, object, int, int]] = [
            (0, False, g_m2d_ref, 2, 0),
            (1, False, g_m2d_ref, 2, 1),
            (2, False, g_con_ref, 3, 0),
            (3, False, g_con_ref, 3, 1),
            (4, False, g_con_ref, 3, 2),
            (5, False, g_opa_ref, 1, 0),
        ]
        if batch_col:
            for c in range(cdim):
                flush_specs.append((6 + c, False, g_col_ref, cdim, c))
        if compute_absgrad:
            abs_base = 6 + (cdim if batch_col else 0)
            flush_specs.append((abs_base, False, g_abs_ref, 2, 0))
            flush_specs.append((abs_base + 1, False, g_abs_ref, 2, 1))

        if n_isects > 0:
            block_max_last = jnp.max(my_last)
            buf0 = tuple(z1d for _ in range(cdim))
            last_isect = max(n_isects - 1, 0)

            def cond(carry):
                base_step, _, _ = carry
                return base_step >= jnp.int32(0)

            def body(carry):
                base_step, T, buf = carry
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
                    n_grad_rows=n_grad,
                    grad_warps=4,
                )

                def inner(k, st):
                    T_s, buf_s, any_c = st
                    step = base_step - jnp.int32(k)
                    g = mgpu_smem_load_scalar(s_idx_ref, k)
                    gs = jnp.maximum(g, jnp.int32(0))
                    mx = mgpu_smem_load_scalar(s_attr_ref, k)
                    my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + jnp.int32(k))
                    c0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + jnp.int32(k))
                    c1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + jnp.int32(k))
                    c2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + jnp.int32(k))
                    op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + jnp.int32(k))

                    dx = mx - px_f
                    dy = my - py_f
                    sigma = jnp.float32(0.5) * (c0 * dx * dx + c2 * dy * dy) + c1 * dx * dy
                    vis = jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0)))
                    raw_alpha = op * vis
                    alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                    hit = (
                        (g >= jnp.int32(0))
                        & in_img
                        & (step <= my_last)
                        & (sigma >= jnp.float32(0.0))
                        & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                    )
                    any_hit = mgpu_any_cta(hit)

                    def _do_hit(_):
                        ra = jnp.float32(1.0) / jnp.maximum(
                            jnp.float32(MIN_ONE_MINUS_ALPHA), jnp.float32(1.0) - alpha
                        )
                        T_prev = jnp.where(hit, T_s * ra, T_s)
                        fac = jnp.where(hit, alpha * T_prev, jnp.float32(0.0))
                        va_term = tf_vabg * ra
                        base_c = gs * jnp.int32(cdim)
                        buf_list = []
                        col_grad_vecs = []
                        for c in range(cdim):
                            col_c = (
                                mgpu_smem_load_scalar(
                                    s_attr_ref, jnp.int32((6 + c) * chunk_sz) + jnp.int32(k)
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
                            va_term = va_term + (col_c * T_prev - buf_s[c] * ra) * vr[c]
                            buf_list.append(buf_s[c] + col_c * fac)

                        unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                        va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                        v_sigma = jnp.float32(-1.0) * raw_alpha * va_m
                        vx = v_sigma * dx
                        vy = v_sigma * dy
                        gmx_pix = c0 * vx + c1 * vy
                        gmy_pix = c1 * vx + c2 * vy
                        pack_vecs = [
                            gmx_pix,
                            gmy_pix,
                            jnp.float32(0.5) * vx * dx,
                            vx * dy,
                            jnp.float32(0.5) * vy * dy,
                            vis * va_m,
                            *col_grad_vecs,
                        ]
                        if compute_absgrad:
                            pack_vecs.extend((jnp.abs(gmx_pix), jnp.abs(gmy_pix)))
                        mgpu_warp_reduce_store_pack(
                            s_grad_ref, k, chunk_sz, pack_vecs, active_mask=hit
                        )

                        return (T_prev, tuple(buf_list), any_c | any_hit)

                    return lax.cond(any_hit, _do_hit, lambda _: st, None)

                T_n, buf_n, chunk_any = lax.fori_loop(
                    0, chunk_sz, inner, (T, buf, jnp.bool_(False))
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
                return (base_step - jnp.int32(chunk_sz), T_n, buf_n)

            lax.while_loop(cond, body, (block_max_last, T_final, buf0))

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(total_tiles, subs_per_tile),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=(
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            plgpu.SMEM((4 * n_grad * chunk_sz,), jnp.float32),
        ),
        compiler_params=None,
    )(
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        final_t_1d,
        last_local_1d,
        v_rgb_1d,
        v_alpha_1d,
        *zero_bufs,
    )
    gm, gc, gcol, gop = res[:4]
    cur_r = 4
    gbg = res[cur_r] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    if has_bg:
        cur_r += 1
    gabs = res[cur_r] if compute_absgrad else jnp.zeros((1,), dtype=jnp.float32)
    return gm, gc, gcol, gop, gbg, gabs


@functools.partial(jax.custom_vjp, nondiff_argnums=tuple(range(16, 37)))
@vary_outputs
def _rast3d_pallas_op(
    m2d,
    con,
    col,
    opa,
    bg,
    carrier,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    dp_rows,
    dp_ends,
    dp_seg,
    dp_lim,
    compact_aos,
    rad_a,
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    has_carrier: bool,
    has_pair_count: bool,
    has_alpha_grad: bool,
    deterministic: bool,
    has_det_perm: bool,
    has_compact_vis: bool,
    has_radii: bool,
    has_zero_radii: bool,
    mask_sh_grad: bool,
    zero_words: bool,
):
    del carrier, has_carrier, has_alpha_grad, deterministic, has_det_perm, has_zero_radii
    del dp_rows, dp_ends, dp_seg, dp_lim, mask_sh_grad, zero_words
    m2d_1d = m2d.reshape(-1)
    con_1d = con.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    aos_stride = _aos_stride_3dgs(cdim)
    use_aos = has_compact_vis or _should_use_aos_3dgs(tile_size, cdim, m_count, n_isects, False)
    packed_1d = compact_aos
    if use_aos and not has_compact_vis:
        packed_1d = _pack_aos_3dgs_pallas(
            m2d_1d,
            con_1d,
            col_1d,
            opa_1d,
            m_count=m_count,
            cdim=cdim,
            aos_stride=aos_stride,
            tile_size=tile_size,
            radii_1d=rad_a if has_radii else None,
        )
    total_tiles = n_imgs * tw * th
    use_lpt_fwd = _should_use_lpt_3dgs(tile_size, cdim, total_tiles, n_isects)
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
    rgb, alpha, _, _ = _forward_3dgs_pallas(
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        has_pair_count=has_pair_count,
        save_bwd_state=False,
        tile_order_1d=tile_order_1d,
    )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    )


def _rast3d_pallas_fwd(
    m2d,
    con,
    col,
    opa,
    bg,
    carrier,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    dp_rows,
    dp_ends,
    dp_seg,
    dp_lim,
    compact_aos,
    rad_a,
    m_count,
    n_imgs,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    has_carrier,
    has_pair_count,
    has_alpha_grad,
    deterministic,
    has_det_perm,
    has_compact_vis,
    has_radii,
    has_zero_radii,
    mask_sh_grad,
    zero_words,
):
    del has_det_perm, zero_words
    m2d = m2d.value
    con = con.value
    col = col.value
    opa = opa.value
    bg = bg.value
    carrier = carrier.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    dp = (dp_rows.value, dp_ends.value, dp_seg.value, dp_lim.value)
    rad_v = rad_a.value
    m2d_1d = m2d.reshape(-1)
    con_1d = con.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    aos_stride = _aos_stride_3dgs(cdim)
    use_aos = (
        has_compact_vis
        or mask_sh_grad
        or _should_use_aos_3dgs(tile_size, cdim, m_count, n_isects, True)
    )
    packed_1d = compact_aos.value
    if use_aos and not has_compact_vis:
        packed_1d = _pack_aos_3dgs_pallas(
            m2d_1d,
            con_1d,
            col_1d,
            opa_1d,
            m_count=m_count,
            cdim=cdim,
            aos_stride=aos_stride,
            tile_size=tile_size,
            radii_1d=rad_v if has_radii else None,
        )
    total_tiles = n_imgs * tw * th
    use_lpt = _should_use_lpt_3dgs(tile_size, cdim, total_tiles, n_isects)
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
    split_max_ckpts = _bwd_split_max_ckpts(tile_size, cdim, use_aos, deterministic, n_isects)
    fwd_out = _forward_3dgs_pallas(
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        has_pair_count=has_pair_count,
        save_bwd_state=True,
        tile_order_1d=tile_order_1d,
        split_max_ckpts=split_max_ckpts,
        split_stride=_BWD_SPLIT_STRIDE,
        adaptive_split=(
            has_zero_radii
            and use_lpt
            and has_pair_count
            and n_imgs == 1
            and cdim == 3
            and not (has_bg or has_mask or has_alpha_grad)
        ),
    )
    rgb, alpha, final_t, last_local = fwd_out[:4]
    placeholder = jnp.zeros((1,), dtype=jnp.float32)
    i32_dummy = jnp.zeros((1,), dtype=jnp.int32)
    to_res = tile_order_1d if tile_order_1d is not None else i32_dummy
    if split_max_ckpts > 0:
        ckpt_cnt, ckpt_meta, ckpt_buf, tile_lseg = fwd_out[4:8]
        split_res = (rgb, ckpt_cnt, ckpt_meta, ckpt_buf, tile_lseg)
    else:
        split_res = (placeholder, i32_dummy, i32_dummy, placeholder, i32_dummy)
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
    ), (
        placeholder if use_aos else m2d,
        placeholder if use_aos else con,
        placeholder if use_aos else col,
        placeholder if use_aos else opa,
        packed_1d,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        last_local,
        pc_a,
        *dp,
        to_res,
        *split_res,
        rad_v if has_zero_radii else i32_dummy,
    )


def _rast3d_pallas_bwd(
    m_count,
    n_imgs,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    has_carrier,
    has_pair_count,
    has_alpha_grad,
    deterministic,
    has_det_perm,
    has_compact_vis,
    has_radii,
    has_zero_radii,
    mask_sh_grad,
    zero_words,
    res,
    cotangents,
):
    del has_radii
    m2d, con, col, opa, packed_1d, bg, off_a, fid_a, msk_a, final_t, last_local, pc_a = res[:12]
    dp_rows, dp_ends, dp_seg, dp_lim, to_v = res[12:17]
    split_res = res[17:22]
    zero_rad_v = res[22]
    use_lpt = _should_use_lpt_3dgs(tile_size, cdim, n_imgs * tw * th, n_isects)
    aos_stride = _aos_stride_3dgs(cdim)
    gid_slot = _aos_gid_slot_3dgs(cdim, aos_stride) if has_compact_vis else None
    use_aos = (
        has_compact_vis
        or mask_sh_grad
        or _should_use_aos_3dgs(tile_size, cdim, m_count, n_isects, True)
    )
    split_max_ckpts = _bwd_split_max_ckpts(tile_size, cdim, use_aos, deterministic, n_isects)
    v_rgb, v_alpha = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    eff_alpha_grad = bool(has_alpha_grad) and (not isinstance(v_alpha, SymZero))
    v_rgb_arg = (
        jnp.zeros((n_imgs * height * width * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_arg = (
        v_alpha.astype(jnp.float32).reshape(-1)
        if eff_alpha_grad
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    m_alloc = max(m_count, 1)
    det_perm: DetPerm | None = None
    if deterministic and use_aos:  # ``use_aos`` implies pairs and Gaussians to sum over
        det_perm = (
            DetPerm(rows=dp_rows, ends=dp_ends, seg=dp_seg, limits=dp_lim)
            if has_det_perm
            else _det_perm_from_ids(
                fid_a, pc_a if has_pair_count else None, n_isects=n_isects, m_count=m_count
            )
        )
    gm, gc, gcol, gop, gbg, gabs = _backward_3dgs_pallas(
        m2d.reshape(-1),
        con.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        last_local,
        v_rgb_arg,
        v_alpha_arg,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        m_count=m_count,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        compute_absgrad=has_carrier,
        has_alpha_grad=eff_alpha_grad,
        deterministic=deterministic,
        det_perm=det_perm,
        gid_slot=gid_slot,
        tile_order_1d=to_v if use_lpt else None,
        split_state=split_res if split_max_ckpts > 0 else None,
        split_max_ckpts=split_max_ckpts,
        split_stride=_BWD_SPLIT_STRIDE,
        zero_radii_1d=zero_rad_v if has_zero_radii else None,
        mask_sh_grad=mask_sh_grad and use_aos,
        zero_words=zero_words,
    )
    return (
        gm.reshape(m_alloc, 2),
        gc.reshape(m_alloc, 3),
        gcol.reshape(m_alloc, cdim),
        gop.reshape(m_alloc),
        gbg if has_bg else jnp.zeros_like(bg),
        gabs.reshape(m_alloc, 2) if has_carrier else jnp.zeros((m_alloc, 2), dtype=jnp.float32),
        *((None,) * 10),
    )


_rast3d_pallas_op.defvjp(
    vma_fwd(_rast3d_pallas_fwd), vma_bwd(_rast3d_pallas_bwd), symbolic_zeros=True
)


def rasterize_3dgs_pallas(
    means2d: Array,
    conics: Array,
    colors: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    absgrad: bool = False,
    absgrad_carrier: Array | None = None,
    *,
    pair_count: Array | None = None,
    has_alpha_grad: bool = True,
    deterministic: bool = False,
    det_perm: DetPerm | None = None,
    compact_vis: tuple[Array, Array] | None = None,
    radii: Array | None = None,
    vis_words: Array | None = None,
    skip_invisible_zero: bool = False,
    mask_sh_grad: bool = False,
    sh3: tuple[Array, Array, Array, Array] | None = None,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU 3DGS tile-sorted rasterizer with exact custom_vjp.

    ``deterministic=True`` makes the backward bitwise reproducible: it sums each Gaussian's
    per-tile gradients in a fixed order instead of adding them atomically. ``det_perm``, the
    layout returned by ``isect_tiles_pallas(..., return_det_perm=True)`` for these
    ``flatten_ids``, saves building it here. ``vis_words`` (one bit per row of ``radii``, as
    returned by the projection with a tile-count spec) lets the backward zero fill skip
    reading ``radii``.
    """
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])
    if mask_sh_grad and (tile_size != 16 or D != 3 or deterministic):
        raise ValueError("mask_sh_grad requires non-deterministic 16x16 RGB tiles")
    if deterministic and (tile_size != 16 or D > 8):
        raise NotImplementedError(
            "rasterize_to_pixels(deterministic=True) on the Pallas backend supports "
            f"tile_size=16 and at most 8 channels; got tile_size={tile_size}, channels={D}"
        )
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        return (
            jnp.zeros((*batch_img_shape, image_height, image_width, D), dtype=jnp.float32),
            jnp.zeros((*batch_img_shape, image_height, image_width, 1), dtype=jnp.float32),
        )

    m2d_flat = means2d.astype(jnp.float32).reshape(-1, 2)
    con_flat = conics.astype(jnp.float32).reshape(-1, 3)
    col_flat = colors.astype(jnp.float32).reshape(-1, D)
    opa_flat = opacities.astype(jnp.float32).reshape(-1)

    m2d_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else m2d_flat
    con_safe = jnp.zeros((1, 3), dtype=jnp.float32) if M == 0 else con_flat
    col_safe = jnp.zeros((1, D), dtype=jnp.float32) if M == 0 else col_flat
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_flat
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    offsets_1d = isect_offsets.astype(jnp.int32).reshape(-1)

    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else _normalize_backgrounds(backgrounds, batch_img_shape, n_imgs, D, jnp.float32).reshape(
            -1
        )
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, batch_img_shape, n_imgs, TH, TW, jnp.int8).reshape(-1)
    )
    has_carrier = absgrad and absgrad_carrier is not None
    carrier_arg = (
        jnp.zeros((1, 2), dtype=jnp.float32)
        if M == 0
        else (
            jnp.zeros_like(m2d_safe)
            if not has_carrier
            else absgrad_carrier.astype(jnp.float32).reshape(-1, 2)
        )
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    has_det_perm = deterministic and det_perm is not None and n_isects > 0 and M > 0
    if has_det_perm:
        assert det_perm is not None and det_perm.seg is not None
        dp_args = (det_perm.rows, det_perm.ends, det_perm.seg, det_perm.limits)
    else:
        dp_args = (jnp.zeros((1,), dtype=jnp.int32),) * 4

    has_compact_vis = compact_vis is not None and n_isects > 0 and M > 0
    aos_stride_req = _aos_stride_3dgs(D)
    if sh3 is not None and not (has_compact_vis and mask_sh_grad and n_imgs == 1):
        raise ValueError("SH3 packing requires compact single-camera RGB with deferred gradients")
    if has_compact_vis:
        if (
            tile_size != 16
            or D > 8
            or deterministic
            or _aos_gid_slot_3dgs(D, aos_stride_req) is None
        ):
            raise ValueError(
                "compact_vis requires non-deterministic tile_size=16 with a free "
                "AoS index slot (channels in {1, 3, 5, 6, 7})"
            )
        assert compact_vis is not None
        # Compact IDs always require AoS. Pack once, keeping AD on the original inputs:
        # the raster VJP scatters by gid, and the trainer's SH0 carries dL/dRGB.
        compact_aos = _pack_aos_3dgs_pallas(
            lax.stop_gradient(m2d_flat.reshape(-1)),
            lax.stop_gradient(con_flat.reshape(-1)),
            lax.stop_gradient(col_flat.reshape(-1)),
            lax.stop_gradient(opa_flat),
            m_count=M,
            cdim=D,
            aos_stride=aos_stride_req,
            tile_size=tile_size,
            vis_order_1d=compact_vis[0].astype(jnp.int32).reshape(-1),
            vis_count_1d=jnp.asarray(compact_vis[1], dtype=jnp.int32).reshape(1),
            gid_slot=_aos_gid_slot_3dgs(D, aos_stride_req),
            sh3=lax.stop_gradient(sh3),
        )
    else:
        compact_aos = jnp.zeros((1,), dtype=jnp.float32)
    l2_radii_max = (
        _L2_RADII_SKIP_MAX_BYTES_BLACKWELL if _is_blackwell() else _L2_RADII_SKIP_MAX_BYTES
    )
    has_radii = (
        (not has_compact_vis)
        and radii is not None
        and M > 0
        and M * aos_stride_req * 4 <= l2_radii_max
    )
    has_zero_radii = bool(
        skip_invisible_zero
        and (not deterministic)
        and radii is not None
        and M >= 65_536
        and int(radii.size) == 2 * M
    )
    # The zero fill reads one visibility word per 32 rows when the words follow the flat row
    # order: one camera, or whole words per camera.
    zero_words = bool(
        has_zero_radii
        and (not has_radii)
        and vis_words is not None
        and vis_words.ndim >= 1
        and (
            int(vis_words.size) * 32 == M
            or int(vis_words.size) == int(vis_words.shape[-1]) == -(-M // 32)
        )
    )
    if zero_words:
        assert vis_words is not None
        rad_arg = vis_words.astype(jnp.int32).reshape(-1)
    elif has_radii or has_zero_radii:
        assert radii is not None
        rad_arg = radii.astype(jnp.int32).reshape(-1)
    else:
        rad_arg = jnp.zeros((1,), dtype=jnp.int32)

    rgb, alpha = _rast3d_pallas_op(
        m2d_safe,
        con_safe,
        col_safe,
        opa_safe,
        bg_arg,
        carrier_arg,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        *dp_args,
        compact_aos,
        rad_arg,
        M,
        n_imgs,
        image_width,
        image_height,
        tile_size,
        TW,
        TH,
        n_isects,
        D,
        has_bg,
        has_mask,
        has_carrier,
        has_pc,
        bool(has_alpha_grad),
        bool(deterministic),
        has_det_perm,
        has_compact_vis,
        has_radii,
        has_zero_radii,
        mask_sh_grad,
        zero_words,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
    )


__all__ = ["rasterize_3dgs_pallas"]
