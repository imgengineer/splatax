# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared 3DGS Pallas culling, AoS packing, Split-K planning, and deterministic helpers."""

from __future__ import annotations

import math
import sys
from typing import NamedTuple

import jax
import jax.numpy as jnp
from jax import Array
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

from ..constants import ALPHA_THRESHOLD, SH_C0, TRANSMITTANCE_THRESHOLD
from ._mgpu import _is_blackwell, mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat
from ._ptx import (
    _inline_ptx,
    _ptx_abs,
    _ptx_bar_red_or_cta,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v2_i32,
    _ptx_ld_global_v4_f32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_v4_f32,
    _ptx_lg2_approx,
    _ptx_rcp_approx,
    _ptx_sqrt_approx,
    _ptx_st_global_v2_i32,
    _ptx_st_global_v4_f32,
    _ptx_st_global_v8_f32,
    _ptx_st_shared_f32,
    _shfl_bfly,
    _smem_addr_u32,
)
from ._sh_common import _mlir_view_sh_bases
from ._splitk import _mlir_splitk_load_planes, _mlir_splitk_store_planes


def _get_cull_q_max() -> float:
    mod = sys.modules.get("splatax._src.pallas.rasterize")
    return float(getattr(mod, "_CULL_Q_MAX", 1.0e4)) if mod is not None else 1.0e4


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
        arith.cmpf(
            arith.CmpFPredicate.OLT, cc, arith.mulf(arith.constant(f32, _get_cull_q_max()), det)
        ),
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
