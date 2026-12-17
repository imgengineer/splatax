# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU tile intersection (AABB + AccuTile), depth-first sort & offset encode."""

from __future__ import annotations

from collections.abc import Sequence

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, math as math_d, memref as memref_d, scf

from .._constants import ALPHA_THRESHOLD, FILTER_INV_SQUARE_2DGS, GAUSSIAN_EXTEND, bits_for_count
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _inline_ptx,
    _is_blackwell,
    _ptx_atom_global_add_u32,
    _ptx_bar_warp_sync,
    _ptx_brev,
    _ptx_clz,
    _ptx_lanemask_lt,
    _ptx_ld_global_relaxed_u32,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v2_i32,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v4_i32,
    _ptx_ld_global_v4_u16_as_i32,
    _ptx_ld_global_v8_i32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_u16_as_i32,
    _ptx_mbar_wait_parity,
    _ptx_popc,
    _ptx_rcp_approx,
    _ptx_red_global_add_u32,
    _ptx_red_shared_add_u32_1,
    _ptx_shfl_idx_i32,
    _ptx_sqrt_approx,
    _ptx_st_bulk_shared_zero,
    _ptx_st_global_relaxed_u32,
    _ptx_st_global_v2_f32,
    _ptx_st_global_v4_i32,
    _ptx_st_global_v8_i32,
    _ptx_st_shared_i32,
    _ptx_st_shared_u16_from_i32,
    _ptx_tma_1d_load_2buf,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
    _warp_barrier,
    mgpu_call,
)
from ._vma import vary_like
from .rasterize import DetPerm

_EMIT_WCAP = 256
_COMPACT_DEPTH_MIN = 1_000_000
_COMPACT_VIS_IDS_MIN = 1_000_000


def _accutile_tsm1(tile_size: int) -> float:
    """Discrete pixel-center width ``tile_size - 1`` (plus rounding slack) for power-of-2 tiles."""
    if tile_size >= 1 and (tile_size & (tile_size - 1)) == 0:
        return float(tile_size - 1) + 1e-4
    return float(tile_size)


def _mlir_accutile_span_bounds(
    emin: ir.Value,
    emax: ir.Value,
    v0: ir.Value,
    v1: ir.Value,
    c_tsm1: ir.Value,
    c_inv_ts: ir.Value,
    c1_f: ir.Value,
) -> tuple[ir.Value, ir.Value]:
    """Map continuous chord interval ``[emin, emax]`` to discrete pixel-center tile span."""
    i32 = ir.IntegerType.get_signless(32)
    first_raw = arith.fptosi(i32, math_d.ceil(arith.mulf(arith.subf(emin, c_tsm1), c_inv_ts)))
    end_raw = arith.fptosi(i32, arith.addf(math_d.floor(arith.mulf(emax, c_inv_ts)), c1_f))
    return (
        arith.minsi(arith.maxsi(first_raw, v0), v1),
        arith.minsi(arith.maxsi(end_raw, v0), v1),
    )


def _mlir_lp_disk_setup(
    mx: ir.Value,
    my: ir.Value,
    opa_ok: ir.Value,
    t_lp: ir.Value,
    lp_inv_sq: float,
    is_y: ir.Value,
    clip_bounds: tuple[ir.Value, ir.Value, ir.Value, ir.Value] | None,
    tile_size: int,
    tile_width: int,
    tile_height: int,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value, ir.Value, ir.Value, ir.Value, ir.Value]:
    """Per-thread MLIR setup for the 2DGS isotropic screen-space low-pass disk."""
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c0_f = arith.constant(f32, 0.0)
    c05_f = arith.constant(f32, 0.5)
    c1_f = arith.constant(f32, 1.0)
    c_tsm1 = arith.constant(f32, _accutile_tsm1(tile_size))
    c_inv_ts = arith.constant(f32, float(1.0 / tile_size))
    d_ok = arith.andi(opa_ok, arith.cmpf(arith.CmpFPredicate.OGT, t_lp, c0_f))
    safe_t = arith.select(d_ok, t_lp, c0_f)
    r_lp = math_d.fma(
        _ptx_sqrt_approx(arith.mulf(safe_t, arith.constant(f32, float(1.0 / lp_inv_sq)))),
        arith.constant(f32, 1.005),
        arith.constant(f32, 1e-3),
    )
    r2_lp = arith.mulf(r_lp, r_lp)
    dpx = arith.subf(mx, c05_f)
    dpy = arith.subf(my, c05_f)
    if clip_bounds is not None:
        cx0, cx1, cy0, cy1 = clip_bounds
    else:
        cx0 = cy0 = c0_i32
        cx1 = arith.constant(i32, tile_width)
        cy1 = arith.constant(i32, tile_height)
    dx0, dx1 = _mlir_accutile_span_bounds(
        arith.subf(dpx, r_lp), arith.addf(dpx, r_lp), cx0, cx1, c_tsm1, c_inv_ts, c1_f
    )
    dy0, dy1 = _mlir_accutile_span_bounds(
        arith.subf(dpy, r_lp), arith.addf(dpy, r_lp), cy0, cy1, c_tsm1, c_inv_ts, c1_f
    )
    d_valid = arith.andi(
        d_ok,
        arith.andi(
            arith.cmpi(arith.CmpIPredicate.sgt, dx1, dx0),
            arith.cmpi(arith.CmpIPredicate.sgt, dy1, dy0),
        ),
    )
    return (
        d_valid,
        arith.select(is_y, dpy, dpx),
        arith.select(is_y, dpx, dpy),
        r2_lp,
        arith.select(is_y, dy0, dx0),
        arith.select(is_y, dy1, dx1),
        arith.select(is_y, dx0, dy0),
        arith.select(is_y, dx1, dy1),
    )


def _mlir_lp_disk_span(
    u: ir.Value,
    line: ir.Value,
    c_tsm1: ir.Value,
    c_inv_ts: ir.Value,
    c1_f: ir.Value,
    d_state: tuple[ir.Value, ...],
) -> tuple[ir.Value, ir.Value]:
    """Return the discrete tile span ``[df, de)`` of the low-pass disk on strip ``u``."""
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c0_f = arith.constant(f32, 0.0)
    d_valid, d_pu, d_pv, r2_lp, d_u0, d_u1, d_v0, d_v1 = d_state
    in_du = arith.andi(
        d_valid,
        arith.andi(
            arith.cmpi(arith.CmpIPredicate.sge, u, d_u0),
            arith.cmpi(arith.CmpIPredicate.slt, u, d_u1),
        ),
    )
    lo_gap = arith.subf(line, d_pu)
    hi_gap = arith.subf(d_pu, arith.addf(line, c_tsm1))
    gap = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, lo_gap, hi_gap), lo_gap, hi_gap)
    du = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, gap, c0_f), gap, c0_f)
    rem2 = math_d.fma(arith.negf(du), du, r2_lp)
    hit = arith.andi(in_du, arith.cmpf(arith.CmpFPredicate.OGE, rem2, c0_f))
    vh = _ptx_sqrt_approx(arith.select(hit, rem2, c0_f))
    df, de = _mlir_accutile_span_bounds(
        arith.subf(d_pv, vh), arith.addf(d_pv, vh), d_v0, d_v1, c_tsm1, c_inv_ts, c1_f
    )
    return arith.select(hit, df, c0_i32), arith.select(hit, de, c0_i32)


def _mlir_union_spans(
    ef: ir.Value, ee: ir.Value, df: ir.Value, de: ir.Value
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value, ir.Value]:
    """Unite ``[ef, ee)`` and ``[df, de)`` into disjoint ascending ``(a0, l0, a1, l1, tot)``."""
    i1 = ir.IntegerType.get_signless(1)
    i32 = ir.IntegerType.get_signless(32)
    c0_i32 = arith.constant(i32, 0)
    el = arith.maxsi(arith.subi(ee, ef), c0_i32)
    dl = arith.maxsi(arith.subi(de, df), c0_i32)
    e_empty = arith.cmpi(arith.CmpIPredicate.eq, el, c0_i32)
    d_empty = arith.cmpi(arith.CmpIPredicate.eq, dl, c0_i32)
    swap = arith.ori(
        e_empty,
        arith.andi(
            arith.xori(d_empty, arith.constant(i1, 1)),
            arith.cmpi(arith.CmpIPredicate.slt, df, ef),
        ),
    )
    e_end = arith.addi(ef, el)
    d_end = arith.addi(df, dl)
    a0 = arith.select(swap, df, ef)
    ae = arith.select(swap, d_end, e_end)
    b0 = arith.select(swap, ef, df)
    be = arith.select(swap, e_end, d_end)
    l0 = arith.subi(ae, a0)
    b_empty = arith.cmpi(arith.CmpIPredicate.eq, b0, be)
    a1 = arith.maxsi(ae, b0)
    e1 = arith.maxsi(ae, be)
    l1 = arith.select(b_empty, c0_i32, arith.subi(e1, a1))
    return a0, l0, a1, l1, arith.addi(l0, l1)


def _mlir_eval_2dgs_ell_conic(
    mx: ir.Value,
    my: ir.Value,
    rx: ir.Value,
    ry: ir.Value,
    ms: Sequence[ir.Value],
    t: ir.Value,
    *,
    include_lp_pad: bool = True,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value, ir.Value]:
    """Emit conservative opacity-aware enclosing ellipse ``(ex, ey, a, b, c)`` for a 2DGS surfel."""
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    c05_f = arith.constant(f32, 0.5)
    c1_f = arith.constant(f32, 1.0)
    c_inv_flt = arith.constant(f32, float(1.0 / FILTER_INV_SQUARE_2DGS))
    M00, M01, M02, M10, M11, M12, M20, M21, M22 = ms
    m2_sq = math_d.fma(M20, M20, arith.mulf(M21, M21))
    d_t = math_d.fma(t, m2_sq, arith.negf(arith.mulf(M22, M22)))
    d_ok = arith.cmpf(arith.CmpFPredicate.OLT, d_t, arith.constant(f32, -1e-5))
    safe_dt = arith.select(d_ok, d_t, arith.constant(f32, -1.0))
    inv_dt = arith.divf(c1_f, safe_dt)
    ex = arith.mulf(
        inv_dt,
        math_d.fma(t, math_d.fma(M00, M20, arith.mulf(M01, M21)), arith.negf(arith.mulf(M02, M22))),
    )
    ey = arith.mulf(
        inv_dt,
        math_d.fma(t, math_d.fma(M10, M20, arith.mulf(M11, M21)), arith.negf(arith.mulf(M12, M22))),
    )
    q00 = math_d.fma(
        t, math_d.fma(M00, M00, arith.mulf(M01, M01)), arith.negf(arith.mulf(M02, M02))
    )
    q01 = math_d.fma(
        t, math_d.fma(M00, M10, arith.mulf(M01, M11)), arith.negf(arith.mulf(M02, M12))
    )
    q11 = math_d.fma(
        t, math_d.fma(M10, M10, arith.mulf(M11, M11)), arith.negf(arith.mulf(M12, M12))
    )
    s00 = math_d.fma(ex, ex, arith.negf(arith.mulf(inv_dt, q00)))
    s01 = math_d.fma(ex, ey, arith.negf(arith.mulf(inv_dt, q01)))
    s11 = math_d.fma(ey, ey, arith.negf(arith.mulf(inv_dt, q11)))
    if include_lp_pad:
        ddx = arith.subf(ex, mx)
        ddy = arith.subf(ey, my)
        dm = _ptx_sqrt_approx(math_d.fma(ddx, ddx, arith.mulf(ddy, ddy)))
        r_lp = _ptx_sqrt_approx(arith.mulf(t, c_inv_flt))
        r2 = arith.addf(r_lp, dm)
        pad = math_d.fma(r2, r2, arith.constant(f32, 1e-4))
    else:
        pad = arith.constant(f32, 1e-4)
    inv_t = arith.divf(arith.constant(f32, 1.005), t)
    e00 = arith.addf(s00, pad)
    e11 = arith.addf(s11, pad)
    c00 = arith.mulf(e00, inv_t)
    c01 = arith.mulf(s01, inv_t)
    c11 = arith.mulf(e11, inv_t)
    det = math_d.fma(c00, c11, arith.negf(arith.mulf(c01, c01)))
    rx_f = arith.sitofp(f32, rx)
    ry_f = arith.sitofp(f32, ry)
    lim_x = arith.mulf(rx_f, arith.constant(f32, 1.25))
    lim_y = arith.mulf(ry_f, arith.constant(f32, 1.25))
    lim_x2 = arith.mulf(lim_x, lim_x)
    lim_y2 = arith.mulf(lim_y, lim_y)
    fin_ok = arith.andi(
        arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(det, det), c0_f),
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(ex, ex), c0_f),
            arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(ey, ey), c0_f),
        ),
    )
    use_ell = arith.andi(
        arith.andi(d_ok, fin_ok),
        arith.andi(
            arith.andi(
                arith.cmpf(arith.CmpFPredicate.OGT, s00, arith.constant(f32, -1e-4)),
                arith.cmpf(arith.CmpFPredicate.OGT, s11, arith.constant(f32, -1e-4)),
            ),
            arith.andi(
                arith.cmpf(arith.CmpFPredicate.OGT, det, arith.constant(f32, 1e-12)),
                arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OLE, e00, lim_x2),
                    arith.cmpf(arith.CmpFPredicate.OLE, e11, lim_y2),
                ),
            ),
        ),
    )
    safe_det = arith.select(use_ell, det, c1_f)
    inv_det = arith.divf(c1_f, safe_det)
    rx_fb = arith.addf(rx_f, c1_f)
    ry_fb = arith.addf(ry_f, c1_f)
    t_half = arith.mulf(c05_f, t)
    fb_a = arith.divf(t_half, arith.mulf(rx_fb, rx_fb))
    fb_c = arith.divf(t_half, arith.mulf(ry_fb, ry_fb))
    return (
        arith.select(use_ell, ex, mx),
        arith.select(use_ell, ey, my),
        arith.select(use_ell, arith.mulf(c11, inv_det), fb_a),
        arith.select(use_ell, arith.negf(arith.mulf(c01, inv_det)), c0_f),
        arith.select(use_ell, arith.mulf(c00, inv_det), fb_c),
    )


def _mlir_store_2dgs_ell_conic(
    mx: ir.Value,
    my: ir.Value,
    rx: ir.Value,
    ry: ir.Value,
    ms: Sequence[ir.Value],
    opa: ir.Value,
    om2_ir: ir.Value,
    ocon_ir: ir.Value,
    g2_i64: ir.Value,
    g3_idx: ir.Value,
    *,
    include_lp_pad: bool = True,
    tile_count_spec: tuple[int, int, int, float] | tuple[int, int, int, float, bool] | None = None,
) -> ir.Value | None:
    """Compute and store ``(ell_m2d, ell_con)`` for a visible 2DGS surfel when above alpha cutoff.

    When ``tile_count_spec = (tile_size, tile_width, tile_height, lp_filter_inv_sq[, inline_meta])``
    is given, also returns the inline AccuTile + low-pass disk tile count (``i32``).
    """
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c0_f = arith.constant(f32, 0.0)
    c2_f = arith.constant(f32, 2.0)
    c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
    c_inv_athr = arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
    c_ext2 = arith.constant(f32, float(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND))
    want_cnt = tile_count_spec is not None
    if_op = scf.IfOp(
        arith.cmpf(arith.CmpFPredicate.OGE, opa, c_athr),
        [i32] if want_cnt else [],
        has_else=want_cnt,
    )
    with ir.InsertionPoint(if_op.then_block):
        t_raw = arith.mulf(c2_f, math_d.log(arith.mulf(opa, c_inv_athr)))
        t = arith.select(arith.cmpf(arith.CmpFPredicate.OLT, t_raw, c_ext2), t_raw, c_ext2)
        if_t = scf.IfOp(
            arith.cmpf(arith.CmpFPredicate.OGT, t, c0_f),
            [i32] if want_cnt else [],
            has_else=want_cnt,
        )
        with ir.InsertionPoint(if_t.then_block):
            omx, omy, oa, ob, oc = _mlir_eval_2dgs_ell_conic(
                mx, my, rx, ry, ms, t, include_lp_pad=include_lp_pad
            )
            _ptx_st_global_v2_f32(omx, omy, om2_ir, g2_i64)
            memref_d.store(oa, ocon_ir, [g3_idx])
            memref_d.store(ob, ocon_ir, [arith.addi(g3_idx, arith.constant(idx_ty, 1))])
            memref_d.store(oc, ocon_ir, [arith.addi(g3_idx, arith.constant(idx_ty, 2))])
            if tile_count_spec is not None:
                tc_ts, tc_tw, tc_th, lp_inv_sq = tile_count_spec[:4]
                tc_inl = bool(tile_count_spec[4]) if len(tile_count_spec) > 4 else False
                cnt_v = _mlir_accutile_count_2dgs(
                    mx,
                    my,
                    rx,
                    ry,
                    omx,
                    omy,
                    oa,
                    ob,
                    oc,
                    opa,
                    tile_size=tc_ts,
                    tile_width=tc_tw,
                    tile_height=tc_th,
                    lp_filter_inv_sq=lp_inv_sq,
                    inline_meta=tc_inl,
                )
                scf.yield_([cnt_v])
            else:
                scf.yield_([])
        if want_cnt:
            with ir.InsertionPoint(if_t.else_block):
                scf.yield_([c0_i32])
            scf.yield_([if_t.results[0]])
        else:
            scf.yield_([])
    if want_cnt:
        with ir.InsertionPoint(if_op.else_block):
            scf.yield_([c0_i32])
        return if_op.results[0]
    return None


def conics_from_2dgs_pallas(
    means2d: Array,
    radii: Array,
    ray_transforms: Array,
    opacities: Array,
    *,
    include_lp_pad: bool = True,
) -> tuple[Array, Array]:
    """Build provably conservative opacity-aware enclosing AccuTile ellipses for 2DGS surfels.

    Returns ``(ell_means2d, ell_conics)`` matching ``means2d`` shape (and trailing dim 3 for
    conics), skipping writes for culled or below-threshold surfels. Intended to be paired with
    ``isect_tiles_pallas(means2d, radii, ..., conics=ell_conics, opacities=opacities,
    ell_means2d=ell_means2d)`` so tile bounds are intersected with the projected AABB.
    """
    orig_m2d_shape = means2d.shape
    n_entries = int(opacities.size)
    if n_entries == 0:
        return (
            means2d.astype(jnp.float32),
            jnp.zeros((*orig_m2d_shape[:-1], 3), dtype=jnp.float32),
        )
    m2d_1d = means2d.astype(jnp.float32).reshape(-1)
    rad_1d = radii.astype(jnp.int32).reshape(-1)
    rt_1d = ray_transforms.astype(jnp.float32).reshape(-1)
    opa_1d = opacities.astype(jnp.float32).reshape(-1)
    block = 256

    def kernel(m2r, radr, rtr, opar, om2r, oconr):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 4,
                *(_REF_WO,) * 2,
            ),
            return_type=(),
        )
        def _run(ctx, m2_ir, rad_ir, rt_ir, opa_ir, om2_ir, ocon_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            g_i32 = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)
            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, g_i32, arith.constant(i32, n_entries))
            )
            with ir.InsertionPoint(if_in.then_block):
                c0_i32 = arith.constant(i32, 0)
                c1_idx = arith.constant(idx_ty, 1)
                c2_idx = arith.constant(idx_ty, 2)
                c0_f = arith.constant(f32, 0.0)
                c2_f = arith.constant(f32, 2.0)
                c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
                c_inv_athr = arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
                c_ext2 = arith.constant(f32, float(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND))
                g_idx = arith.index_cast(idx_ty, g_i32)
                g2_i64 = arith.shli(arith.extsi(i64, g_i32), arith.constant(i64, 1))
                rx, ry = _ptx_ld_global_v2_i32(rad_ir, g2_i64)
                vis = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                )
                out_tys = [i32, i32, f32, f32, f32, f32, f32]
                if_vis = scf.IfOp(vis, out_tys, has_else=True)
                with ir.InsertionPoint(if_vis.then_block):
                    opa = memref_d.load(opa_ir, [g_idx])
                    ok_opa = arith.cmpf(arith.CmpFPredicate.OGE, opa, c_athr)
                    if_op = scf.IfOp(ok_opa, out_tys, has_else=True)
                    with ir.InsertionPoint(if_op.then_block):
                        t_raw = arith.mulf(c2_f, math_d.log(arith.mulf(opa, c_inv_athr)))
                        t = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, t_raw, c_ext2), t_raw, c_ext2
                        )
                        ok_t = arith.cmpf(arith.CmpFPredicate.OGT, t, c0_f)
                        if_t = scf.IfOp(ok_t, out_tys, has_else=True)
                        with ir.InsertionPoint(if_t.then_block):
                            mx, my = _ptx_ld_global_v2_f32(m2_ir, g2_i64)
                            g9 = arith.muli(g_idx, arith.constant(idx_ty, 9))

                            def _lrt(j: int) -> ir.Value:
                                return memref_d.load(
                                    rt_ir,
                                    [g9 if j == 0 else arith.addi(g9, arith.constant(idx_ty, j))],
                                )

                            M00, M01, M02 = _lrt(0), _lrt(1), _lrt(2)
                            M10, M11, M12 = _lrt(3), _lrt(4), _lrt(5)
                            M20, M21, M22 = _lrt(6), _lrt(7), _lrt(8)
                            out_mx, out_my, out_a, out_b, out_c = _mlir_eval_2dgs_ell_conic(
                                mx,
                                my,
                                rx,
                                ry,
                                (M00, M01, M02, M10, M11, M12, M20, M21, M22),
                                t,
                                include_lp_pad=include_lp_pad,
                            )
                            scf.yield_([rx, ry, out_mx, out_my, out_a, out_b, out_c])
                        with ir.InsertionPoint(if_t.else_block):
                            scf.yield_([c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f])
                        scf.yield_(list(if_t.results))
                    with ir.InsertionPoint(if_op.else_block):
                        scf.yield_([c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f])
                    scf.yield_(list(if_op.results))
                with ir.InsertionPoint(if_vis.else_block):
                    scf.yield_([c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f])
                orx, _ory, omx, omy, oa, ob, oc = if_vis.results
                has_out = arith.cmpi(arith.CmpIPredicate.sgt, orx, c0_i32)
                if_st = scf.IfOp(has_out)
                with ir.InsertionPoint(if_st.then_block):
                    _ptx_st_global_v2_f32(omx, omy, om2_ir, g2_i64)
                    g3 = arith.muli(g_idx, arith.constant(idx_ty, 3))
                    memref_d.store(oa, ocon_ir, [g3])
                    memref_d.store(ob, ocon_ir, [arith.addi(g3, c1_idx)])
                    memref_d.store(oc, ocon_ir, [arith.addi(g3, c2_idx)])
                    scf.yield_([])
                scf.yield_([])

        _run(m2r, radr, rtr, opar, om2r, oconr)

    om2, ocon = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_entries * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_entries * 3,), jnp.float32),
        ),
        grid=(cdiv(n_entries, block),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(m2d_1d, rad_1d, rt_1d, opa_1d)
    return om2.reshape(orig_m2d_shape), ocon.reshape((*orig_m2d_shape[:-1], 3))


def conics_from_3dgut_pinhole_pallas(
    means: Array,
    quats: Array,
    scales: Array,
    viewmats: Array,
    Ks: Array,
    means2d: Array,
    radii: Array,
    opacities: Array,
) -> tuple[Array, Array]:
    """Build conservative opacity-aware silhouette ellipses for pinhole 3DGUT Gaussians.

    Computes the exact perspective projection dual conic of each 3D Mahalanobis ellipsoid
    ``{p : (p - mu)^T Sigma^-1 (p - mu) <= t}`` with ``t = 2 ln(opacity / ALPHA_THRESHOLD)`` in
    a mean-shifted normalized camera frame to avoid catastrophic cancellation, falling back to an
    AABB-covering diagonal ellipse for Gaussians near ``z = 0``, non-standard intrinsics, or
    degenerate scales/quaternions. Pair with ``isect_tiles_pallas(..., ell_means2d=ell_means2d)``
    so tile coverage is intersected with the projected AABB.
    """
    orig_m2d_shape = means2d.shape
    n_entries = int(opacities.size)
    if n_entries == 0:
        return (
            means2d.astype(jnp.float32),
            jnp.zeros((*orig_m2d_shape[:-1], 3), dtype=jnp.float32),
        )
    batch_shape = orig_m2d_shape[:-3]
    c_dim = int(orig_m2d_shape[-3])
    n_pts = int(orig_m2d_shape[-2])
    b_dim = n_entries // (c_dim * n_pts)
    cn = c_dim * n_pts
    means_1d = jnp.broadcast_to(means, (*batch_shape, n_pts, 3)).astype(jnp.float32).reshape(-1)
    quats_1d = jnp.broadcast_to(quats, (*batch_shape, n_pts, 4)).astype(jnp.float32).reshape(-1)
    scales_1d = jnp.broadcast_to(scales, (*batch_shape, n_pts, 3)).astype(jnp.float32).reshape(-1)
    vms_1d = (
        jnp.broadcast_to(viewmats, (*orig_m2d_shape[:-2], 4, 4)).astype(jnp.float32).reshape(-1)
    )
    ks_1d = jnp.broadcast_to(Ks, (*orig_m2d_shape[:-2], 3, 3)).astype(jnp.float32).reshape(-1)
    m2d_1d = means2d.astype(jnp.float32).reshape(-1)
    rad_1d = radii.astype(jnp.int32).reshape(-1)
    opa_1d = opacities.astype(jnp.float32).reshape(-1)
    block = 256

    def kernel(mr, qr, sr, vmr, kr, m2r, radr, opar, om2r, oconr):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 8,
                *(_REF_WO,) * 2,
            ),
            return_type=(),
        )
        def _run(ctx, m_ir, q_ir, s_ir, vm_ir, k_ir, m2_ir, rad_ir, opa_ir, om2_ir, ocon_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            g_i32 = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)
            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, g_i32, arith.constant(i32, n_entries))
            )
            with ir.InsertionPoint(if_in.then_block):
                c0_i32 = arith.constant(i32, 0)
                c1_idx = arith.constant(idx_ty, 1)
                c2_idx = arith.constant(idx_ty, 2)
                c0_f = arith.constant(f32, 0.0)
                c05_f = arith.constant(f32, 0.5)
                c1_f = arith.constant(f32, 1.0)
                c2_f = arith.constant(f32, 2.0)
                cm2_f = arith.constant(f32, -2.0)
                c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
                c_inv_athr = arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
                c_ext2 = arith.constant(f32, float(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND))
                g_idx = arith.index_cast(idx_ty, g_i32)
                g2_i64 = arith.shli(arith.extsi(i64, g_i32), arith.constant(i64, 1))
                rx, ry = _ptx_ld_global_v2_i32(rad_ir, g2_i64)
                vis = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                )
                if_vis = scf.IfOp(vis)
                with ir.InsertionPoint(if_vis.then_block):
                    opa = memref_d.load(opa_ir, [g_idx])
                    if_op = scf.IfOp(arith.cmpf(arith.CmpFPredicate.OGE, opa, c_athr))
                    with ir.InsertionPoint(if_op.then_block):
                        t_raw = arith.mulf(c2_f, math_d.log(arith.mulf(opa, c_inv_athr)))
                        t_in_range = arith.cmpf(arith.CmpFPredicate.OLE, t_raw, c_ext2)
                        t = arith.select(t_in_range, t_raw, c_ext2)
                        if_t = scf.IfOp(arith.cmpf(arith.CmpFPredicate.OGT, t, c0_f))
                        with ir.InsertionPoint(if_t.then_block):
                            if b_dim == 1:
                                b_i32 = c0_i32
                                rem_i32 = g_i32
                            else:
                                c_cn = arith.constant(i32, cn)
                                b_i32 = arith.divsi(g_i32, c_cn)
                                rem_i32 = arith.subi(g_i32, arith.muli(b_i32, c_cn))
                            if c_dim == 1:
                                c_i32 = c0_i32
                                n_i32 = rem_i32
                            else:
                                c_n = arith.constant(i32, n_pts)
                                c_i32 = arith.divsi(rem_i32, c_n)
                                n_i32 = arith.subi(rem_i32, arith.muli(c_i32, c_n))
                            g_bn_i32 = (
                                n_i32
                                if b_dim == 1
                                else arith.addi(
                                    arith.muli(b_i32, arith.constant(i32, n_pts)), n_i32
                                )
                            )
                            g_bc_i32 = (
                                c_i32
                                if b_dim == 1
                                else arith.addi(
                                    arith.muli(b_i32, arith.constant(i32, c_dim)), c_i32
                                )
                            )
                            bn3 = arith.muli(
                                arith.index_cast(idx_ty, g_bn_i32), arith.constant(idx_ty, 3)
                            )
                            bn4_i64 = arith.shli(arith.extsi(i64, g_bn_i32), arith.constant(i64, 2))
                            bc16_i64 = arith.shli(
                                arith.extsi(i64, g_bc_i32), arith.constant(i64, 4)
                            )
                            bc9 = arith.muli(
                                arith.index_cast(idx_ty, g_bc_i32), arith.constant(idx_ty, 9)
                            )

                            def _ld(ref: ir.Value, base: ir.Value, off: int) -> ir.Value:
                                return memref_d.load(
                                    ref,
                                    [
                                        base
                                        if off == 0
                                        else arith.addi(base, arith.constant(idx_ty, off))
                                    ],
                                )

                            px_w, py_w, pz_w = (
                                _ld(m_ir, bn3, 0),
                                _ld(m_ir, bn3, 1),
                                _ld(m_ir, bn3, 2),
                            )
                            sx, sy, sz = _ld(s_ir, bn3, 0), _ld(s_ir, bn3, 1), _ld(s_ir, bn3, 2)
                            qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, bn4_i64)
                            v00, v01, v02, v03 = _ptx_ld_global_v4_f32(vm_ir, bc16_i64)
                            v10, v11, v12, v13 = _ptx_ld_global_v4_f32(
                                vm_ir, arith.addi(bc16_i64, arith.constant(i64, 4))
                            )
                            v20, v21, v22, v23 = _ptx_ld_global_v4_f32(
                                vm_ir, arith.addi(bc16_i64, arith.constant(i64, 8))
                            )
                            k00, k01, k02 = _ld(k_ir, bc9, 0), _ld(k_ir, bc9, 1), _ld(k_ir, bc9, 2)
                            k10, k11, k12 = _ld(k_ir, bc9, 3), _ld(k_ir, bc9, 4), _ld(k_ir, bc9, 5)
                            k20, k21, k22 = _ld(k_ir, bc9, 6), _ld(k_ir, bc9, 7), _ld(k_ir, bc9, 8)
                            mx, my = _ptx_ld_global_v2_f32(m2_ir, g2_i64)

                            q_eps = arith.constant(f32, 1e-12)
                            q_n2 = math_d.fma(
                                qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz)))
                            )
                            q_ok = arith.cmpf(arith.CmpFPredicate.OGT, q_n2, q_eps)
                            q_inv = arith.divf(c1_f, math_d.sqrt(arith.select(q_ok, q_n2, c1_f)))
                            w, x = arith.mulf(qw, q_inv), arith.mulf(qx, q_inv)
                            y, z = arith.mulf(qy, q_inv), arith.mulf(qz, q_inv)
                            xx, yy, zz = arith.mulf(x, x), arith.mulf(y, y), arith.mulf(z, z)
                            xy, xz, yz = arith.mulf(x, y), arith.mulf(x, z), arith.mulf(y, z)
                            wx, wy, wz = arith.mulf(w, x), arith.mulf(w, y), arith.mulf(w, z)
                            aw00 = arith.mulf(math_d.fma(cm2_f, arith.addf(yy, zz), c1_f), sx)
                            aw01 = arith.mulf(arith.mulf(c2_f, arith.subf(xy, wz)), sy)
                            aw02 = arith.mulf(arith.mulf(c2_f, arith.addf(xz, wy)), sz)
                            aw10 = arith.mulf(arith.mulf(c2_f, arith.addf(xy, wz)), sx)
                            aw11 = arith.mulf(math_d.fma(cm2_f, arith.addf(xx, zz), c1_f), sy)
                            aw12 = arith.mulf(arith.mulf(c2_f, arith.subf(yz, wx)), sz)
                            aw20 = arith.mulf(arith.mulf(c2_f, arith.subf(xz, wy)), sx)
                            aw21 = arith.mulf(arith.mulf(c2_f, arith.addf(yz, wx)), sy)
                            aw22 = arith.mulf(math_d.fma(cm2_f, arith.addf(xx, yy), c1_f), sz)

                            def _dot3(a0, a1, a2, b0, b1, b2):
                                return math_d.fma(a0, b0, math_d.fma(a1, b1, arith.mulf(a2, b2)))

                            mx_c = arith.addf(_dot3(v00, v01, v02, px_w, py_w, pz_w), v03)
                            my_c = arith.addf(_dot3(v10, v11, v12, px_w, py_w, pz_w), v13)
                            mz_c = arith.addf(_dot3(v20, v21, v22, px_w, py_w, pz_w), v23)
                            ac00 = _dot3(v00, v01, v02, aw00, aw10, aw20)
                            ac01 = _dot3(v00, v01, v02, aw01, aw11, aw21)
                            ac02 = _dot3(v00, v01, v02, aw02, aw12, aw22)
                            ac10 = _dot3(v10, v11, v12, aw00, aw10, aw20)
                            ac11 = _dot3(v10, v11, v12, aw01, aw11, aw21)
                            ac12 = _dot3(v10, v11, v12, aw02, aw12, aw22)
                            ac20 = _dot3(v20, v21, v22, aw00, aw10, aw20)
                            ac21 = _dot3(v20, v21, v22, aw01, aw11, aw21)
                            ac22 = _dot3(v20, v21, v22, aw02, aw12, aw22)

                            mz_ok = arith.cmpf(
                                arith.CmpFPredicate.OGT, mz_c, arith.constant(f32, 1e-6)
                            )
                            safe_mz = arith.select(mz_ok, mz_c, c1_f)
                            inv_mz = arith.divf(c1_f, safe_mz)
                            ix, iy = arith.mulf(mx_c, inv_mz), arith.mulf(my_c, inv_mz)
                            b00 = math_d.fma(arith.negf(ix), ac20, ac00)
                            b01 = math_d.fma(arith.negf(ix), ac21, ac01)
                            b02 = math_d.fma(arith.negf(ix), ac22, ac02)
                            b10 = math_d.fma(arith.negf(iy), ac20, ac10)
                            b11 = math_d.fma(arith.negf(iy), ac21, ac11)
                            b12 = math_d.fma(arith.negf(iy), ac22, ac12)

                            mz2 = arith.mulf(mz_c, mz_c)
                            w_sq = _dot3(ac20, ac21, ac22, ac20, ac21, ac22)
                            d_neg = math_d.fma(arith.negf(t), w_sq, mz2)
                            d_ok = arith.andi(
                                mz_ok,
                                arith.cmpf(
                                    arith.CmpFPredicate.OGT,
                                    d_neg,
                                    arith.mulf(arith.constant(f32, 1e-4), mz2),
                                ),
                            )
                            safe_d = arith.select(d_ok, d_neg, c1_f)
                            t_inv_d = arith.divf(t, safe_d)
                            c0 = _dot3(b00, b01, b02, ac20, ac21, ac22)
                            c1 = _dot3(b10, b11, b12, ac20, ac21, ac22)
                            dx_n = arith.negf(arith.mulf(t_inv_d, c0))
                            dy_n = arith.negf(arith.mulf(t_inv_d, c1))
                            ex_n = arith.addf(ix, dx_n)
                            ey_n = arith.addf(iy, dy_n)
                            sn00 = math_d.fma(
                                t_inv_d, _dot3(b00, b01, b02, b00, b01, b02), arith.mulf(dx_n, dx_n)
                            )
                            sn01 = math_d.fma(
                                t_inv_d, _dot3(b00, b01, b02, b10, b11, b12), arith.mulf(dx_n, dy_n)
                            )
                            sn11 = math_d.fma(
                                t_inv_d, _dot3(b10, b11, b12, b10, b11, b12), arith.mulf(dy_n, dy_n)
                            )
                            ex = math_d.fma(k00, ex_n, k02)
                            ey = math_d.fma(k11, ey_n, k12)
                            s00 = arith.mulf(arith.mulf(k00, k00), sn00)
                            s01 = arith.mulf(arith.mulf(k00, k11), sn01)
                            s11 = arith.mulf(arith.mulf(k11, k11), sn11)
                            tr_s = arith.addf(s00, s11)
                            tr_cl = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, tr_s, c1_f), tr_s, c1_f
                            )
                            pad = math_d.fma(
                                arith.constant(f32, 1e-3), tr_cl, arith.constant(f32, 0.01)
                            )
                            e00 = arith.addf(s00, pad)
                            e11 = arith.addf(s11, pad)
                            inv_t = arith.divf(arith.constant(f32, 1.005), t)
                            c00 = arith.mulf(e00, inv_t)
                            c01 = arith.mulf(s01, inv_t)
                            c11 = arith.mulf(e11, inv_t)
                            det = math_d.fma(c00, c11, arith.negf(arith.mulf(c01, c01)))
                            rx_f = arith.sitofp(f32, rx)
                            ry_f = arith.sitofp(f32, ry)
                            lim_x = arith.mulf(rx_f, arith.constant(f32, 1.25))
                            lim_y = arith.mulf(ry_f, arith.constant(f32, 1.25))
                            k_ok = arith.andi(
                                arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OEQ, k01, c0_f),
                                    arith.cmpf(arith.CmpFPredicate.OEQ, k10, c0_f),
                                ),
                                arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OEQ, k20, c0_f),
                                    arith.andi(
                                        arith.cmpf(arith.CmpFPredicate.OEQ, k21, c0_f),
                                        arith.cmpf(arith.CmpFPredicate.OEQ, k22, c1_f),
                                    ),
                                ),
                            )
                            fin_ok = arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(det, det), c0_f),
                                arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(ex, ex), c0_f),
                                    arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(ey, ey), c0_f),
                                ),
                            )
                            use_ell = arith.andi(
                                arith.andi(arith.andi(d_ok, t_in_range), arith.andi(q_ok, k_ok)),
                                arith.andi(
                                    fin_ok,
                                    arith.andi(
                                        arith.cmpf(arith.CmpFPredicate.OGT, det, q_eps),
                                        arith.andi(
                                            arith.cmpf(
                                                arith.CmpFPredicate.OLE,
                                                e00,
                                                arith.mulf(lim_x, lim_x),
                                            ),
                                            arith.cmpf(
                                                arith.CmpFPredicate.OLE,
                                                e11,
                                                arith.mulf(lim_y, lim_y),
                                            ),
                                        ),
                                    ),
                                ),
                            )
                            inv_det = arith.divf(c1_f, arith.select(use_ell, det, c1_f))
                            rx_fb = arith.addf(rx_f, c1_f)
                            ry_fb = arith.addf(ry_f, c1_f)
                            t_half = arith.mulf(c05_f, t)
                            fb_a = arith.divf(t_half, arith.mulf(rx_fb, rx_fb))
                            fb_c = arith.divf(t_half, arith.mulf(ry_fb, ry_fb))
                            omx = arith.select(use_ell, ex, mx)
                            omy = arith.select(use_ell, ey, my)
                            oa = arith.select(use_ell, arith.mulf(c11, inv_det), fb_a)
                            ob = arith.select(use_ell, arith.negf(arith.mulf(c01, inv_det)), c0_f)
                            oc = arith.select(use_ell, arith.mulf(c00, inv_det), fb_c)
                            _ptx_st_global_v2_f32(omx, omy, om2_ir, g2_i64)
                            g3 = arith.muli(g_idx, arith.constant(idx_ty, 3))
                            memref_d.store(oa, ocon_ir, [g3])
                            memref_d.store(ob, ocon_ir, [arith.addi(g3, c1_idx)])
                            memref_d.store(oc, ocon_ir, [arith.addi(g3, c2_idx)])
                            scf.yield_([])
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])

        _run(mr, qr, sr, vmr, kr, m2r, radr, opar, om2r, oconr)

    om2, ocon = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_entries * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_entries * 3,), jnp.float32),
        ),
        grid=(cdiv(n_entries, block),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(means_1d, quats_1d, scales_1d, vms_1d, ks_1d, m2d_1d, rad_1d, opa_1d)
    return om2.reshape(orig_m2d_shape), ocon.reshape((*orig_m2d_shape[:-1], 3))


def _bucket_pairs(n: int) -> int:
    if n <= 1024:
        return 1024
    bit = 1 << (n - 1).bit_length()
    half = (bit >> 1) + (bit >> 2)
    return half if n <= half else bit


def _mlir_accutile_chord(
    px: ir.Value,
    py: ir.Value,
    a: ir.Value,
    b: ir.Value,
    c: ir.Value,
    disc: ir.Value,
    t: ir.Value,
    is_y: ir.Value,
    coord: ir.Value,
) -> tuple[ir.Value, ir.Value]:
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    c1_f = arith.constant(f32, 1.0)
    pu = arith.select(is_y, py, px)
    pv = arith.select(is_y, px, py)
    coeff = arith.select(is_y, a, c)
    delta = arith.subf(coord, pu)
    rad = math_d.fma(disc, arith.mulf(delta, delta), arith.mulf(t, coeff))
    rad = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, rad, c0_f), rad, c0_f)
    root = math_d.sqrt(rad)
    mid = arith.mulf(arith.negf(b), delta)
    safe_c = arith.select(arith.cmpf(arith.CmpFPredicate.ONE, coeff, c0_f), coeff, c1_f)
    inv_c = _ptx_rcp_approx(safe_c)
    return (
        math_d.fma(arith.subf(mid, root), inv_c, pv),
        math_d.fma(arith.addf(mid, root), inv_c, pv),
    )


def _mlir_aabb_tile_bounds(
    mx: ir.Value,
    my: ir.Value,
    rx_i32: ir.Value,
    ry_i32: ir.Value,
    tile_size: int,
    tile_width: int,
    tile_height: int,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value]:
    """Compute clamped tile AABB ``(x0, x1, y0, y1)`` matching the non-AccuTile bounds."""
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c_tw = arith.constant(i32, tile_width)
    c_th = arith.constant(i32, tile_height)
    c_inv_ts = arith.constant(f32, float(1.0 / tile_size))
    rx_f = arith.sitofp(f32, rx_i32)
    ry_f = arith.sitofp(f32, ry_i32)
    x0 = arith.minsi(
        arith.maxsi(
            arith.fptosi(i32, math_d.floor(arith.mulf(arith.subf(mx, rx_f), c_inv_ts))), c0_i32
        ),
        c_tw,
    )
    x1 = arith.minsi(
        arith.maxsi(
            arith.fptosi(i32, math_d.ceil(arith.mulf(arith.addf(mx, rx_f), c_inv_ts))), c0_i32
        ),
        c_tw,
    )
    y0 = arith.minsi(
        arith.maxsi(
            arith.fptosi(i32, math_d.floor(arith.mulf(arith.subf(my, ry_f), c_inv_ts))), c0_i32
        ),
        c_th,
    )
    y1 = arith.minsi(
        arith.maxsi(
            arith.fptosi(i32, math_d.ceil(arith.mulf(arith.addf(my, ry_f), c_inv_ts))), c0_i32
        ),
        c_th,
    )
    return x0, x1, y0, y1


def _mlir_accutile_setup(
    mx: ir.Value,
    my: ir.Value,
    a: ir.Value,
    b: ir.Value,
    c: ir.Value,
    opa: ir.Value,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    clip_bounds: tuple[ir.Value, ir.Value, ir.Value, ir.Value] | None = None,
):
    """Per-thread MLIR AccuTile ellipse bounding-box and scan-axis setup (zero CTA sync)."""
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c_tw = arith.constant(i32, tile_width)
    c_th = arith.constant(i32, tile_height)
    c0_f = arith.constant(f32, 0.0)
    c1_f = arith.constant(f32, 1.0)
    cm1_f = arith.constant(f32, -1.0)
    c05_f = arith.constant(f32, 0.5)
    c2_f = arith.constant(f32, 2.0)
    c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
    c_inv_athr = arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
    c_ext2 = arith.constant(f32, float(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND))
    c_ts = arith.constant(f32, float(tile_size))
    c_inv_ts = arith.constant(f32, float(1.0 / tile_size))

    disc = arith.subf(arith.mulf(b, b), arith.mulf(a, c))
    opa_ok = arith.cmpf(arith.CmpFPredicate.OGE, opa, c_athr)
    valid = arith.andi(
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OLT, disc, c0_f),
            arith.cmpf(arith.CmpFPredicate.OGT, a, c0_f),
        ),
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OGT, c, c0_f),
            opa_ok,
        ),
    )
    safe_opa = arith.select(opa_ok, opa, c1_f)
    t_log = arith.mulf(c2_f, math_d.log(arith.mulf(safe_opa, c_inv_athr)))
    t = arith.select(arith.cmpf(arith.CmpFPredicate.OLT, t_log, c_ext2), t_log, c_ext2)
    valid = arith.andi(valid, arith.cmpf(arith.CmpFPredicate.OGT, t, c0_f))
    safe_disc = arith.select(valid, disc, cm1_f)
    safe_a = arith.select(valid, a, c1_f)
    safe_c = arith.select(valid, c, c1_f)
    inv_disc = arith.divf(arith.negf(t), safe_disc)

    px = arith.subf(mx, c05_f)
    py = arith.subf(my, c05_f)
    xe_in = arith.mulf(inv_disc, safe_c)
    ye_in = arith.mulf(inv_disc, safe_a)
    x_ext = math_d.sqrt(arith.select(arith.cmpf(arith.CmpFPredicate.OGT, xe_in, c0_f), xe_in, c0_f))
    y_ext = math_d.sqrt(arith.select(arith.cmpf(arith.CmpFPredicate.OGT, ye_in, c0_f), ye_in, c0_f))
    xmin, xmax = arith.subf(px, x_ext), arith.addf(px, x_ext)
    ymin, ymax = arith.subf(py, y_ext), arith.addf(py, y_ext)

    def _clip_i32(v_f: ir.Value, hi_c: ir.Value) -> ir.Value:
        vi = arith.fptosi(i32, math_d.floor(v_f))
        return arith.minsi(arith.maxsi(vi, c0_i32), hi_c)

    c_tsm1 = arith.constant(f32, _accutile_tsm1(tile_size))
    x0 = arith.minsi(
        arith.maxsi(
            arith.fptosi(i32, math_d.ceil(arith.mulf(arith.subf(xmin, c_tsm1), c_inv_ts))), c0_i32
        ),
        c_tw,
    )
    x1 = _clip_i32(arith.mulf(arith.addf(xmax, c_ts), c_inv_ts), c_tw)
    y0 = arith.minsi(
        arith.maxsi(
            arith.fptosi(i32, math_d.ceil(arith.mulf(arith.subf(ymin, c_tsm1), c_inv_ts))), c0_i32
        ),
        c_th,
    )
    y1 = _clip_i32(arith.mulf(arith.addf(ymax, c_ts), c_inv_ts), c_th)
    if clip_bounds is not None:
        cx0, cx1, cy0, cy1 = clip_bounds
        x0 = arith.maxsi(x0, cx0)
        x1 = arith.minsi(x1, cx1)
        y0 = arith.maxsi(y0, cy0)
        y1 = arith.minsi(y1, cy1)
    valid = arith.andi(
        valid,
        arith.andi(
            arith.cmpi(arith.CmpIPredicate.sgt, x1, x0),
            arith.cmpi(arith.CmpIPredicate.sgt, y1, y0),
        ),
    )

    bx_c = arith.divf(arith.mulf(b, x_ext), safe_c)
    by_a = arith.divf(arith.mulf(b, y_ext), safe_a)
    argmin_x, argmax_x = arith.addf(py, bx_c), arith.subf(py, bx_c)
    argmin_y, argmax_y = arith.addf(px, by_a), arith.subf(px, by_a)
    is_y = arith.cmpi(arith.CmpIPredicate.slt, arith.subi(y1, y0), arith.subi(x1, x0))

    u0 = arith.select(is_y, y0, x0)
    u1 = arith.select(is_y, y1, x1)
    v0 = arith.select(is_y, x0, y0)
    v1 = arith.select(is_y, x1, y1)
    bu_min = arith.select(is_y, ymin, xmin)
    bu_max = arith.select(is_y, ymax, xmax)
    bv_min = arith.select(is_y, xmin, ymin)
    bv_max = arith.select(is_y, xmax, ymax)
    arg_min = arith.select(is_y, argmin_x, argmin_y)
    arg_max = arith.select(is_y, argmax_x, argmax_y)
    return (
        valid,
        px,
        py,
        safe_a,
        b,
        safe_c,
        safe_disc,
        t,
        is_y,
        u0,
        u1,
        v0,
        v1,
        bu_min,
        bu_max,
        bv_min,
        bv_max,
        arg_min,
        arg_max,
    )


def _mlir_decode_inline_count(v: ir.Value) -> ir.Value:
    """Decode tile count from packed 3x3 inline metadata (bit 31 = 1) or plain non-negative count."""
    i32 = ir.IntegerType.get_signless(32)
    mask = arith.andi(arith.shrui(v, arith.constant(i32, 16)), arith.constant(i32, 0x1FF))
    return arith.select(
        arith.cmpi(arith.CmpIPredicate.slt, v, arith.constant(i32, 0)),
        _ptx_popc(mask),
        v,
    )


def should_use_inline_meta_3dgs(
    n_entries: int,
    n_imgs_total: int,
    tile_width: int,
    tile_height: int,
    *,
    sort: bool = True,
    packed: bool = False,
    x64: bool = False,
    use_accutile: bool = True,
    has_lp: bool = False,
    is_padded_call: bool = False,
    return_det_perm: bool = False,
    return_compact_vis: bool = False,
    coalesced_emit: bool | None = None,
) -> bool:
    """Return whether ``isect_tiles_pallas`` packs 3x3 inline tile bitmasks into ``counts``."""
    tile_n_bits = bits_for_count(tile_width * tile_height)
    num_tile_keys = max(n_imgs_total << tile_n_bits, 1)
    use_depth_first = sort and num_tile_keys <= (1 << 24)
    want_compact_emit = (
        return_compact_vis
        and is_padded_call
        and use_depth_first
        and (not packed)
        and (not return_det_perm)
        and (not x64)
    )
    eff_coalesced = (not use_accutile) if coalesced_emit is None else bool(coalesced_emit)
    compact_thresh = _COMPACT_VIS_IDS_MIN if want_compact_emit else _COMPACT_DEPTH_MIN
    del has_lp  # Both 3DGS and 2DGS (with low-pass disk union) support 3x3 inline bitmasks.
    return (
        use_accutile
        and (not packed)
        and (not x64)
        and n_imgs_total == 1
        and num_tile_keys <= 65534
        and use_depth_first
        and n_entries >= compact_thresh
        and (not eff_coalesced)
    )


def _mlir_accutile_count_3dgs(
    mx: ir.Value,
    my: ir.Value,
    a: ir.Value,
    b: ir.Value,
    c: ir.Value,
    opa: ir.Value,
    *,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    inline_meta: bool,
) -> ir.Value:
    """Emit per-Gaussian 3DGS AccuTile count (or 3x3 inline bitmask metadata) in MLIR."""
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c1_i32 = arith.constant(i32, 1)
    c_inv_ts = arith.constant(f32, float(1.0 / tile_size))

    (
        valid,
        px,
        py,
        sa,
        sb,
        sc,
        sdisc,
        t,
        is_y,
        u0,
        u1,
        v0,
        v1,
        bu_min,
        bu_max,
        bv_min,
        bv_max,
        arg_min,
        arg_max,
    ) = _mlir_accutile_setup(mx, my, a, b, c, opa, tile_size, tile_width, tile_height, None)

    if_v = scf.IfOp(valid, [i32], has_else=True)
    with ir.InsertionPoint(if_v.then_block):
        c_ts = arith.constant(f32, float(tile_size))
        c_tsm1 = arith.constant(f32, _accutile_tsm1(tile_size))
        c1_f = arith.constant(f32, 1.0)
        line0 = arith.mulf(arith.sitofp(f32, u0), c_ts)
        in_ch0 = arith.andi(
            arith.cmpf(arith.CmpFPredicate.OLE, bu_min, line0),
            arith.cmpf(arith.CmpFPredicate.OLE, line0, bu_max),
        )
        cmin0, cmax0 = _mlir_accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, line0)
        lmin0 = arith.select(in_ch0, cmin0, bv_max)
        lmax0 = arith.select(in_ch0, cmax0, bv_min)
        if inline_meta:
            c3_i32 = arith.constant(i32, 3)
            can_inl = arith.andi(
                arith.cmpi(arith.CmpIPredicate.sle, arith.subi(u1, u0), c3_i32),
                arith.cmpi(arith.CmpIPredicate.sle, arith.subi(v1, v0), c3_i32),
            )
            w_op = scf.WhileOp(
                [i32, f32, f32, f32, i32, i32],
                [u0, line0, lmin0, lmax0, c0_i32, c0_i32],
            )
            wb = w_op.before.blocks.append(i32, f32, f32, f32, i32, i32)
            wa = w_op.after.blocks.append(i32, f32, f32, f32, i32, i32)
        else:
            can_inl = None
            w_op = scf.WhileOp([i32, f32, f32, f32, i32], [u0, line0, lmin0, lmax0, c0_i32])
            wb = w_op.before.blocks.append(i32, f32, f32, f32, i32)
            wa = w_op.after.blocks.append(i32, f32, f32, f32, i32)
        with ir.InsertionPoint(wb):
            scf.ConditionOp(
                arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], u1),
                list(wb.arguments),
            )
        with ir.InsertionPoint(wa):
            if inline_meta:
                u, line, lmin, lmax, cnt, fmask = wa.arguments
            else:
                u, line, lmin, lmax, cnt = wa.arguments
                fmask = c0_i32
            next_line = arith.addf(line, c_ts)
            in_ch = arith.andi(
                arith.cmpf(arith.CmpFPredicate.OLE, bu_min, next_line),
                arith.cmpf(arith.CmpFPredicate.OLE, next_line, bu_max),
            )
            cmin, cmax = _mlir_accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, next_line)
            umin = arith.select(in_ch, cmin, bv_max)
            umax = arith.select(in_ch, cmax, bv_min)
            emin = arith.select(arith.cmpf(arith.CmpFPredicate.OLT, lmin, umin), lmin, umin)
            emax = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, lmax, umax), lmax, umax)
            emin = arith.select(
                arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OLE, line, arg_min),
                    arith.cmpf(arith.CmpFPredicate.OLT, arg_min, next_line),
                ),
                bv_min,
                emin,
            )
            emax = arith.select(
                arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OLE, line, arg_max),
                    arith.cmpf(arith.CmpFPredicate.OLT, arg_max, next_line),
                ),
                bv_max,
                emax,
            )
            first, end = _mlir_accutile_span_bounds(emin, emax, v0, v1, c_tsm1, c_inv_ts, c1_f)
            span = arith.maxsi(arith.subi(end, first), c0_i32)
            if inline_meta:
                assert can_inl is not None
                sp_c = arith.minsi(span, arith.constant(i32, 3))
                v_rel = arith.minsi(
                    arith.maxsi(arith.subi(first, v0), c0_i32),
                    arith.constant(i32, 2),
                )
                u_rel = arith.minsi(
                    arith.maxsi(arith.subi(u, u0), c0_i32),
                    arith.constant(i32, 2),
                )
                v_bits = arith.shli(arith.subi(arith.shli(c1_i32, sp_c), c1_i32), v_rel)
                row_bits = arith.shli(v_bits, arith.muli(u_rel, arith.constant(i32, 3)))
                col_pat = arith.ori(
                    arith.ori(
                        arith.andi(v_bits, c1_i32),
                        arith.shli(
                            arith.andi(v_bits, arith.constant(i32, 2)),
                            arith.constant(i32, 2),
                        ),
                    ),
                    arith.shli(
                        arith.andi(v_bits, arith.constant(i32, 4)),
                        arith.constant(i32, 4),
                    ),
                )
                col_bits = arith.shli(col_pat, u_rel)
                step_bits = arith.select(
                    arith.andi(
                        can_inl,
                        arith.cmpi(arith.CmpIPredicate.sgt, span, c0_i32),
                    ),
                    arith.select(is_y, row_bits, col_bits),
                    c0_i32,
                )
                scf.yield_(
                    [
                        arith.addi(u, c1_i32),
                        next_line,
                        umin,
                        umax,
                        arith.addi(cnt, span),
                        arith.ori(fmask, step_bits),
                    ]
                )
            else:
                scf.yield_(
                    [
                        arith.addi(u, c1_i32),
                        next_line,
                        umin,
                        umax,
                        arith.addi(cnt, span),
                    ]
                )
        if inline_meta:
            assert can_inl is not None
            fin_cnt = w_op.results[4]
            fin_mask = w_op.results[5]
            ty0 = arith.select(is_y, u0, v0)
            tx0 = arith.select(is_y, v0, u0)
            t0 = arith.addi(arith.muli(ty0, arith.constant(i32, tile_width)), tx0)
            packed_meta = arith.ori(
                arith.ori(
                    arith.constant(i32, -2147483648),
                    arith.shli(fin_mask, arith.constant(i32, 16)),
                ),
                t0,
            )
            scf.yield_(
                [
                    arith.select(
                        arith.andi(
                            can_inl,
                            arith.cmpi(arith.CmpIPredicate.ne, fin_mask, c0_i32),
                        ),
                        packed_meta,
                        fin_cnt,
                    )
                ]
            )
        else:
            scf.yield_([w_op.results[4]])
    with ir.InsertionPoint(if_v.else_block):
        scf.yield_([c0_i32])
    return if_v.results[0]


def _mlir_accutile_count_2dgs(
    mx: ir.Value,
    my: ir.Value,
    rx: ir.Value,
    ry: ir.Value,
    emx: ir.Value,
    emy: ir.Value,
    a: ir.Value,
    b: ir.Value,
    c: ir.Value,
    opa: ir.Value,
    *,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    lp_filter_inv_sq: float,
    inline_meta: bool = False,
) -> ir.Value:
    """Emit per-surfel 2DGS AccuTile + low-pass disk tile count (or 3x3 inline bitmask) in MLIR."""
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c1_i32 = arith.constant(i32, 1)
    c_inv_ts = arith.constant(f32, float(1.0 / tile_size))

    clip_b = _mlir_aabb_tile_bounds(mx, my, rx, ry, tile_size, tile_width, tile_height)
    (
        valid,
        px,
        py,
        sa,
        sb,
        sc,
        sdisc,
        t,
        is_y,
        u0,
        u1,
        v0,
        v1,
        bu_min,
        bu_max,
        bv_min,
        bv_max,
        arg_min,
        arg_max,
    ) = _mlir_accutile_setup(emx, emy, a, b, c, opa, tile_size, tile_width, tile_height, clip_b)
    d_state = _mlir_lp_disk_setup(
        mx,
        my,
        arith.cmpf(arith.CmpFPredicate.OGE, opa, arith.constant(f32, float(ALPHA_THRESHOLD))),
        t,
        lp_filter_inv_sq,
        is_y,
        clip_b,
        tile_size,
        tile_width,
        tile_height,
    )
    d_val, d_u0, d_u1, d_v0, d_v1 = d_state[0], d_state[4], d_state[5], d_state[6], d_state[7]
    any_valid = arith.ori(valid, d_val)
    lu0 = arith.select(valid, arith.select(d_val, arith.minsi(u0, d_u0), u0), d_u0)
    lu1 = arith.select(valid, arith.select(d_val, arith.maxsi(u1, d_u1), u1), d_u1)
    lv0 = arith.select(valid, arith.select(d_val, arith.minsi(v0, d_v0), v0), d_v0)
    lv1 = arith.select(valid, arith.select(d_val, arith.maxsi(v1, d_v1), v1), d_v1)

    if_v = scf.IfOp(any_valid, [i32], has_else=True)
    with ir.InsertionPoint(if_v.then_block):
        c_ts = arith.constant(f32, float(tile_size))
        c_tsm1 = arith.constant(f32, _accutile_tsm1(tile_size))
        c1_f = arith.constant(f32, 1.0)
        line0 = arith.mulf(arith.sitofp(f32, lu0), c_ts)
        in_ch0 = arith.andi(
            arith.cmpf(arith.CmpFPredicate.OLE, bu_min, line0),
            arith.cmpf(arith.CmpFPredicate.OLE, line0, bu_max),
        )
        cmin0, cmax0 = _mlir_accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, line0)
        lmin0 = arith.select(in_ch0, cmin0, bv_max)
        lmax0 = arith.select(in_ch0, cmax0, bv_min)
        if inline_meta:
            c3_i32 = arith.constant(i32, 3)
            can_inl = arith.andi(
                arith.cmpi(arith.CmpIPredicate.sle, arith.subi(lu1, lu0), c3_i32),
                arith.cmpi(arith.CmpIPredicate.sle, arith.subi(lv1, lv0), c3_i32),
            )
            w_op = scf.WhileOp(
                [i32, f32, f32, f32, i32, i32],
                [lu0, line0, lmin0, lmax0, c0_i32, c0_i32],
            )
            wb = w_op.before.blocks.append(i32, f32, f32, f32, i32, i32)
            wa = w_op.after.blocks.append(i32, f32, f32, f32, i32, i32)
        else:
            can_inl = None
            w_op = scf.WhileOp([i32, f32, f32, f32, i32], [lu0, line0, lmin0, lmax0, c0_i32])
            wb = w_op.before.blocks.append(i32, f32, f32, f32, i32)
            wa = w_op.after.blocks.append(i32, f32, f32, f32, i32)
        with ir.InsertionPoint(wb):
            scf.ConditionOp(
                arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], lu1),
                list(wb.arguments),
            )
        with ir.InsertionPoint(wa):
            if inline_meta:
                u, line, lmin, lmax, cnt, fmask = wa.arguments
            else:
                u, line, lmin, lmax, cnt = wa.arguments
                fmask = c0_i32
            next_line = arith.addf(line, c_ts)
            in_ch = arith.andi(
                arith.cmpf(arith.CmpFPredicate.OLE, bu_min, next_line),
                arith.cmpf(arith.CmpFPredicate.OLE, next_line, bu_max),
            )
            cmin, cmax = _mlir_accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, next_line)
            umin = arith.select(in_ch, cmin, bv_max)
            umax = arith.select(in_ch, cmax, bv_min)
            emin = arith.select(arith.cmpf(arith.CmpFPredicate.OLT, lmin, umin), lmin, umin)
            emax = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, lmax, umax), lmax, umax)
            emin = arith.select(
                arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OLE, line, arg_min),
                    arith.cmpf(arith.CmpFPredicate.OLT, arg_min, next_line),
                ),
                bv_min,
                emin,
            )
            emax = arith.select(
                arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OLE, line, arg_max),
                    arith.cmpf(arith.CmpFPredicate.OLT, arg_max, next_line),
                ),
                bv_max,
                emax,
            )
            first, end = _mlir_accutile_span_bounds(emin, emax, v0, v1, c_tsm1, c_inv_ts, c1_f)
            e_in = arith.andi(
                valid,
                arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sge, u, u0),
                    arith.cmpi(arith.CmpIPredicate.slt, u, u1),
                ),
            )
            ef = arith.select(e_in, first, c0_i32)
            ee = arith.select(e_in, end, c0_i32)
            df, de = _mlir_lp_disk_span(u, line, c_tsm1, c_inv_ts, c1_f, d_state)
            a0, l0, a1, l1, span = _mlir_union_spans(ef, ee, df, de)
            if inline_meta:
                assert can_inl is not None
                c2_i32 = arith.constant(i32, 2)
                c3_i32_l = arith.constant(i32, 3)

                def _seg_bits(st_v: ir.Value, ln_v: ir.Value) -> ir.Value:
                    sp_c = arith.minsi(ln_v, c3_i32_l)
                    v_rel = arith.minsi(arith.maxsi(arith.subi(st_v, lv0), c0_i32), c2_i32)
                    return arith.shli(arith.subi(arith.shli(c1_i32, sp_c), c1_i32), v_rel)

                v_bits = arith.ori(_seg_bits(a0, l0), _seg_bits(a1, l1))
                u_rel = arith.minsi(arith.maxsi(arith.subi(u, lu0), c0_i32), c2_i32)
                row_bits = arith.shli(v_bits, arith.muli(u_rel, c3_i32_l))
                col_pat = arith.ori(
                    arith.ori(
                        arith.andi(v_bits, c1_i32),
                        arith.shli(arith.andi(v_bits, c2_i32), c2_i32),
                    ),
                    arith.shli(arith.andi(v_bits, arith.constant(i32, 4)), arith.constant(i32, 4)),
                )
                col_bits = arith.shli(col_pat, u_rel)
                step_bits = arith.select(
                    arith.andi(can_inl, arith.cmpi(arith.CmpIPredicate.sgt, span, c0_i32)),
                    arith.select(is_y, row_bits, col_bits),
                    c0_i32,
                )
                scf.yield_(
                    [
                        arith.addi(u, c1_i32),
                        next_line,
                        umin,
                        umax,
                        arith.addi(cnt, span),
                        arith.ori(fmask, step_bits),
                    ]
                )
            else:
                scf.yield_([arith.addi(u, c1_i32), next_line, umin, umax, arith.addi(cnt, span)])
        if inline_meta:
            assert can_inl is not None
            fin_cnt = w_op.results[4]
            fin_mask = w_op.results[5]
            ty0 = arith.select(is_y, lu0, lv0)
            tx0 = arith.select(is_y, lv0, lu0)
            t0 = arith.addi(arith.muli(ty0, arith.constant(i32, tile_width)), tx0)
            packed_meta = arith.ori(
                arith.ori(
                    arith.constant(i32, -2147483648),
                    arith.shli(fin_mask, arith.constant(i32, 16)),
                ),
                t0,
            )
            scf.yield_(
                [
                    arith.select(
                        arith.andi(
                            can_inl,
                            arith.cmpi(arith.CmpIPredicate.ne, fin_mask, c0_i32),
                        ),
                        packed_meta,
                        fin_cnt,
                    )
                ]
            )
        else:
            scf.yield_([w_op.results[4]])
    with ir.InsertionPoint(if_v.else_block):
        scf.yield_([c0_i32])
    return if_v.results[0]


def _count_tiles_pallas(
    m2d_1d: Array,
    rad_1d: Array,
    con_1d: Array,
    opa_1d: Array,
    *,
    n_entries: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    use_accutile: bool,
    ell_m2d_1d: Array | None = None,
    lp_filter_inv_sq: float | None = None,
    inline_meta: bool = False,
    aos_geom: bool = False,
) -> Array:
    block = 256
    has_ell = bool(use_accutile and ell_m2d_1d is not None)
    has_lp = bool(use_accutile and lp_filter_inv_sq is not None and lp_filter_inv_sq > 0.0)
    em2_in = ell_m2d_1d if has_ell else jnp.zeros((1,), dtype=jnp.float32)

    def kernel(m2d_ref, rad_ref, con_ref, opa_ref, em2_ref, out_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 5,
                _REF_WO,
            ),
            return_type=(),
        )
        def _run_count(ctx, m2r, radr, conr, opar, em2r, outr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            g_i32 = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)

            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, g_i32, arith.constant(i32, n_entries))
            )
            with ir.InsertionPoint(if_in.then_block):
                g_idx = arith.index_cast(idx_ty, g_i32)
                g2 = arith.muli(g_idx, c2_idx)
                rx = memref_d.load(radr, [g2])
                ry = memref_d.load(radr, [arith.addi(g2, c1_idx)])
                vis = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                )
                if_vis = scf.IfOp(vis, [i32], has_else=True)
                with ir.InsertionPoint(if_vis.then_block):
                    if aos_geom:
                        aos_base = arith.shli(arith.extsi(i64, g_i32), arith.constant(i64, 3))
                        mx, my, a_s, b_s = _ptx_ld_global_v4_f32(m2r, aos_base)
                        c_s, opa = _ptx_ld_global_v2_f32(
                            m2r, arith.addi(aos_base, arith.constant(i64, 4))
                        )
                        c_un2 = arith.constant(f32, -1.3862943611198906)
                        c_un1 = arith.constant(f32, -0.6931471805599453)
                        a = arith.mulf(a_s, c_un2)
                        b = arith.mulf(b_s, c_un1)
                        c = arith.mulf(c_s, c_un2)
                    else:
                        mx = memref_d.load(m2r, [g2])
                        my = memref_d.load(m2r, [arith.addi(g2, c1_idx)])
                    c_inv_ts = arith.constant(f32, float(1.0 / tile_size))
                    if use_accutile:
                        if not aos_geom:
                            g3 = arith.muli(g_idx, c3_idx)
                            a = memref_d.load(conr, [g3])
                            b = memref_d.load(conr, [arith.addi(g3, c1_idx)])
                            c = memref_d.load(conr, [arith.addi(g3, c2_idx)])
                            opa = memref_d.load(opar, [g_idx])
                        if not has_ell and not has_lp:
                            scf.yield_(
                                [
                                    _mlir_accutile_count_3dgs(
                                        mx,
                                        my,
                                        a,
                                        b,
                                        c,
                                        opa,
                                        tile_size=tile_size,
                                        tile_width=tile_width,
                                        tile_height=tile_height,
                                        inline_meta=inline_meta,
                                    )
                                ]
                            )
                        else:
                            emx = memref_d.load(em2r, [g2]) if has_ell else mx
                            emy = memref_d.load(em2r, [arith.addi(g2, c1_idx)]) if has_ell else my
                            clip_b = (
                                _mlir_aabb_tile_bounds(
                                    mx, my, rx, ry, tile_size, tile_width, tile_height
                                )
                                if has_ell
                                else None
                            )
                            (
                                valid,
                                px,
                                py,
                                sa,
                                sb,
                                sc,
                                sdisc,
                                t,
                                is_y,
                                u0,
                                u1,
                                v0,
                                v1,
                                bu_min,
                                bu_max,
                                bv_min,
                                bv_max,
                                arg_min,
                                arg_max,
                            ) = _mlir_accutile_setup(
                                emx, emy, a, b, c, opa, tile_size, tile_width, tile_height, clip_b
                            )
                            if has_lp:
                                assert lp_filter_inv_sq is not None
                                d_state = _mlir_lp_disk_setup(
                                    mx,
                                    my,
                                    arith.cmpf(
                                        arith.CmpFPredicate.OGE,
                                        opa,
                                        arith.constant(f32, float(ALPHA_THRESHOLD)),
                                    ),
                                    t,
                                    lp_filter_inv_sq,
                                    is_y,
                                    clip_b,
                                    tile_size,
                                    tile_width,
                                    tile_height,
                                )
                                d_val, d_u0, d_u1, d_v0, d_v1 = (
                                    d_state[0],
                                    d_state[4],
                                    d_state[5],
                                    d_state[6],
                                    d_state[7],
                                )
                                any_valid = arith.ori(valid, d_val)
                                lu0 = arith.select(
                                    valid, arith.select(d_val, arith.minsi(u0, d_u0), u0), d_u0
                                )
                                lu1 = arith.select(
                                    valid, arith.select(d_val, arith.maxsi(u1, d_u1), u1), d_u1
                                )
                                lv0 = arith.select(
                                    valid, arith.select(d_val, arith.minsi(v0, d_v0), v0), d_v0
                                )
                                lv1 = arith.select(
                                    valid, arith.select(d_val, arith.maxsi(v1, d_v1), v1), d_v1
                                )
                            else:
                                d_state = ()
                                any_valid = valid
                                lu0, lu1 = u0, u1
                                lv0, lv1 = v0, v1
                            if_v = scf.IfOp(any_valid, [i32], has_else=True)
                            with ir.InsertionPoint(if_v.then_block):
                                c_ts = arith.constant(f32, float(tile_size))
                                c_tsm1 = arith.constant(f32, _accutile_tsm1(tile_size))
                                c1_f = arith.constant(f32, 1.0)
                                line0 = arith.mulf(arith.sitofp(f32, lu0), c_ts)
                                in_ch0 = arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OLE, bu_min, line0),
                                    arith.cmpf(arith.CmpFPredicate.OLE, line0, bu_max),
                                )
                                cmin0, cmax0 = _mlir_accutile_chord(
                                    px, py, sa, sb, sc, sdisc, t, is_y, line0
                                )
                                lmin0 = arith.select(in_ch0, cmin0, bv_max)
                                lmax0 = arith.select(in_ch0, cmax0, bv_min)
                                # Independent per-thread loop — ZERO CTA barriers!
                                use_inl = bool(inline_meta)
                                if use_inl:
                                    c3_i32 = arith.constant(i32, 3)
                                    can_inl = arith.andi(
                                        arith.cmpi(
                                            arith.CmpIPredicate.sle, arith.subi(lu1, lu0), c3_i32
                                        ),
                                        arith.cmpi(
                                            arith.CmpIPredicate.sle, arith.subi(lv1, lv0), c3_i32
                                        ),
                                    )
                                    w_op = scf.WhileOp(
                                        [i32, f32, f32, f32, i32, i32],
                                        [lu0, line0, lmin0, lmax0, c0_i32, c0_i32],
                                    )
                                    wb = w_op.before.blocks.append(i32, f32, f32, f32, i32, i32)
                                    wa = w_op.after.blocks.append(i32, f32, f32, f32, i32, i32)
                                else:
                                    can_inl = None
                                    w_op = scf.WhileOp(
                                        [i32, f32, f32, f32, i32],
                                        [lu0, line0, lmin0, lmax0, c0_i32],
                                    )
                                    wb = w_op.before.blocks.append(i32, f32, f32, f32, i32)
                                    wa = w_op.after.blocks.append(i32, f32, f32, f32, i32)
                                with ir.InsertionPoint(wb):
                                    scf.ConditionOp(
                                        arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], lu1),
                                        list(wb.arguments),
                                    )
                                with ir.InsertionPoint(wa):
                                    if use_inl:
                                        u, line, lmin, lmax, cnt, fmask = wa.arguments
                                    else:
                                        u, line, lmin, lmax, cnt = wa.arguments
                                        fmask = c0_i32
                                    next_line = arith.addf(line, c_ts)
                                    in_ch = arith.andi(
                                        arith.cmpf(arith.CmpFPredicate.OLE, bu_min, next_line),
                                        arith.cmpf(arith.CmpFPredicate.OLE, next_line, bu_max),
                                    )
                                    cmin, cmax = _mlir_accutile_chord(
                                        px, py, sa, sb, sc, sdisc, t, is_y, next_line
                                    )
                                    umin = arith.select(in_ch, cmin, bv_max)
                                    umax = arith.select(in_ch, cmax, bv_min)
                                    emin = arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OLT, lmin, umin), lmin, umin
                                    )
                                    emax = arith.select(
                                        arith.cmpf(arith.CmpFPredicate.OGT, lmax, umax), lmax, umax
                                    )
                                    emin = arith.select(
                                        arith.andi(
                                            arith.cmpf(arith.CmpFPredicate.OLE, line, arg_min),
                                            arith.cmpf(arith.CmpFPredicate.OLT, arg_min, next_line),
                                        ),
                                        bv_min,
                                        emin,
                                    )
                                    emax = arith.select(
                                        arith.andi(
                                            arith.cmpf(arith.CmpFPredicate.OLE, line, arg_max),
                                            arith.cmpf(arith.CmpFPredicate.OLT, arg_max, next_line),
                                        ),
                                        bv_max,
                                        emax,
                                    )
                                    first, end = _mlir_accutile_span_bounds(
                                        emin, emax, v0, v1, c_tsm1, c_inv_ts, c1_f
                                    )
                                    if has_lp:
                                        e_in = arith.andi(
                                            valid,
                                            arith.andi(
                                                arith.cmpi(arith.CmpIPredicate.sge, u, u0),
                                                arith.cmpi(arith.CmpIPredicate.slt, u, u1),
                                            ),
                                        )
                                        ef = arith.select(e_in, first, c0_i32)
                                        ee = arith.select(e_in, end, c0_i32)
                                        df, de = _mlir_lp_disk_span(
                                            u, line, c_tsm1, c_inv_ts, c1_f, d_state
                                        )
                                        a0, l0, a1, l1, span = _mlir_union_spans(ef, ee, df, de)
                                    else:
                                        a0 = first
                                        l0 = arith.maxsi(arith.subi(end, first), c0_i32)
                                        a1 = c0_i32
                                        l1 = c0_i32
                                        span = l0
                                    if use_inl:
                                        assert can_inl is not None
                                        c2_i32_l = arith.constant(i32, 2)
                                        c3_i32_l = arith.constant(i32, 3)

                                        def _seg_b(st_v: ir.Value, ln_v: ir.Value) -> ir.Value:
                                            sp_c = arith.minsi(ln_v, c3_i32_l)
                                            v_rel = arith.minsi(
                                                arith.maxsi(arith.subi(st_v, lv0), c0_i32),
                                                c2_i32_l,
                                            )
                                            return arith.shli(
                                                arith.subi(arith.shli(c1_i32, sp_c), c1_i32), v_rel
                                            )

                                        v_bits = (
                                            arith.ori(_seg_b(a0, l0), _seg_b(a1, l1))
                                            if has_lp
                                            else _seg_b(a0, l0)
                                        )
                                        u_rel = arith.minsi(
                                            arith.maxsi(arith.subi(u, lu0), c0_i32),
                                            c2_i32_l,
                                        )
                                        row_bits = arith.shli(v_bits, arith.muli(u_rel, c3_i32_l))
                                        col_pat = arith.ori(
                                            arith.ori(
                                                arith.andi(v_bits, c1_i32),
                                                arith.shli(
                                                    arith.andi(v_bits, c2_i32_l),
                                                    c2_i32_l,
                                                ),
                                            ),
                                            arith.shli(
                                                arith.andi(v_bits, arith.constant(i32, 4)),
                                                arith.constant(i32, 4),
                                            ),
                                        )
                                        col_bits = arith.shli(col_pat, u_rel)
                                        step_bits = arith.select(
                                            arith.andi(
                                                can_inl,
                                                arith.cmpi(arith.CmpIPredicate.sgt, span, c0_i32),
                                            ),
                                            arith.select(is_y, row_bits, col_bits),
                                            c0_i32,
                                        )
                                        scf.yield_(
                                            [
                                                arith.addi(u, c1_i32),
                                                next_line,
                                                umin,
                                                umax,
                                                arith.addi(cnt, span),
                                                arith.ori(fmask, step_bits),
                                            ]
                                        )
                                    else:
                                        scf.yield_(
                                            [
                                                arith.addi(u, c1_i32),
                                                next_line,
                                                umin,
                                                umax,
                                                arith.addi(cnt, span),
                                            ]
                                        )
                                if use_inl:
                                    assert can_inl is not None
                                    fin_cnt = w_op.results[4]
                                    fin_mask = w_op.results[5]
                                    ty0 = arith.select(is_y, lu0, lv0)
                                    tx0 = arith.select(is_y, lv0, lu0)
                                    t0 = arith.addi(
                                        arith.muli(ty0, arith.constant(i32, tile_width)), tx0
                                    )
                                    packed_meta = arith.ori(
                                        arith.ori(
                                            arith.constant(i32, -2147483648),
                                            arith.shli(fin_mask, arith.constant(i32, 16)),
                                        ),
                                        t0,
                                    )
                                    scf.yield_(
                                        [
                                            arith.select(
                                                arith.andi(
                                                    can_inl,
                                                    arith.cmpi(
                                                        arith.CmpIPredicate.ne, fin_mask, c0_i32
                                                    ),
                                                ),
                                                packed_meta,
                                                fin_cnt,
                                            )
                                        ]
                                    )
                                else:
                                    scf.yield_([w_op.results[4]])
                            with ir.InsertionPoint(if_v.else_block):
                                scf.yield_([c0_i32])
                            scf.yield_([if_v.results[0]])
                    else:
                        c_tw = arith.constant(i32, tile_width)
                        c_th = arith.constant(i32, tile_height)
                        rx_f = arith.sitofp(f32, rx)
                        ry_f = arith.sitofp(f32, ry)
                        x0 = arith.minsi(
                            arith.maxsi(
                                arith.fptosi(
                                    i32, math_d.floor(arith.mulf(arith.subf(mx, rx_f), c_inv_ts))
                                ),
                                c0_i32,
                            ),
                            c_tw,
                        )
                        x1 = arith.minsi(
                            arith.maxsi(
                                arith.fptosi(
                                    i32, math_d.ceil(arith.mulf(arith.addf(mx, rx_f), c_inv_ts))
                                ),
                                c0_i32,
                            ),
                            c_tw,
                        )
                        y0 = arith.minsi(
                            arith.maxsi(
                                arith.fptosi(
                                    i32, math_d.floor(arith.mulf(arith.subf(my, ry_f), c_inv_ts))
                                ),
                                c0_i32,
                            ),
                            c_th,
                        )
                        y1 = arith.minsi(
                            arith.maxsi(
                                arith.fptosi(
                                    i32, math_d.ceil(arith.mulf(arith.addf(my, ry_f), c_inv_ts))
                                ),
                                c0_i32,
                            ),
                            c_th,
                        )
                        dx = arith.maxsi(arith.subi(x1, x0), c0_i32)
                        dy = arith.maxsi(arith.subi(y1, y0), c0_i32)
                        scf.yield_([arith.muli(dx, dy)])
                with ir.InsertionPoint(if_vis.else_block):
                    scf.yield_([c0_i32])
                memref_d.store(if_vis.results[0], outr, [g_idx])
                scf.yield_([])

        _run_count(m2d_ref, rad_ref, con_ref, opa_ref, em2_ref, out_ref)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        grid=(cdiv(n_entries, block),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(m2d_1d, rad_1d, con_1d, opa_1d, em2_in)


def _emit_tiles_pallas(
    m2d_1d: Array,
    rad_1d: Array,
    con_1d: Array,
    opa_1d: Array,
    img_1d: Array,
    order: Array,
    counts_ord: Array,
    end_offsets_ord: Array,
    *,
    n_entries: int,
    n_gauss_per_img: int,
    packed: bool,
    ordered: bool,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    use_accutile: bool,
    key_u16: bool = False,
    coalesced_emit: bool = False,
    active_count: Array | None = None,
    emit_vis_ids_1d: Array | None = None,
    ell_m2d_1d: Array | None = None,
    lp_filter_inv_sq: float | None = None,
    inline_meta: bool = False,
    aos_geom: bool = False,
) -> tuple[Array, Array]:
    block = 256
    warps = block // 32
    key_dtype = jnp.uint16 if key_u16 else jnp.uint32
    key_shift = 1 if key_u16 else 2
    has_ac = active_count is not None
    has_vids = emit_vis_ids_1d is not None
    has_ell = bool(use_accutile and ell_m2d_1d is not None)
    has_lp = bool(use_accutile and lp_filter_inv_sq is not None and lp_filter_inv_sq > 0.0)
    # Limit divergent per-thread loops. A separate warp handles each large footprint.
    # Only the per-entry emitter (2DGS) gains from it (2DGS step -1.7%); on the inline-meta
    # path (3DGS training and inference) the split made a 1M synthetic inference frame 8-9%
    # slower and left training unchanged, so that path keeps the single kernel.
    large_min = 16
    split_big = (
        (not coalesced_emit)
        and ((not inline_meta) or has_lp)
        and (n_entries >= 4096)
        and (max_pairs >= 16384)
    )
    # The queued spans are disjoint. At most one straddles the arena boundary.
    big_cap = min(n_entries, cdiv(max_pairs, large_min)) if split_big else 1
    vids_in = emit_vis_ids_1d if has_vids else jnp.zeros((1,), dtype=jnp.int32)
    em2_in = ell_m2d_1d if has_ell else jnp.zeros((1,), dtype=jnp.float32)
    ac_in = (
        jnp.asarray(active_count, dtype=jnp.int32).reshape(1)
        if has_ac
        else jnp.array([n_entries], dtype=jnp.int32)
    )

    def _make_emit_helpers(
        m2r,
        radr,
        conr,
        opar,
        em2r,
        imgr,
        okr,
        ofr,
        s_keys_ir: ir.Value | None,
        s_fids_ir: ir.Value | None,
        lane_i32: ir.Value,
        w_sm_i32: ir.Value | None,
    ):
        idx_ty = ir.IndexType.get()
        i16 = ir.IntegerType.get_signless(16)
        i32 = ir.IntegerType.get_signless(32)
        i64 = ir.IntegerType.get_signless(64)
        f32 = ir.F32Type.get()
        c0_i32 = arith.constant(i32, 0)
        c1_i32 = arith.constant(i32, 1)
        c32_i32 = arith.constant(i32, 32)
        c1_idx = arith.constant(idx_ty, 1)
        c2_idx = arith.constant(idx_ty, 2)
        c3_idx = arith.constant(idx_ty, 3)
        c_tw = arith.constant(i32, tile_width)
        c_th = arith.constant(i32, tile_height)
        c_maxp = arith.constant(i32, max_pairs)
        c_inv_ts = arith.constant(f32, float(1.0 / tile_size))
        sk_base = _smem_base_u32(s_keys_ir) if s_keys_ir is not None else None
        sf_base = _smem_base_u32(s_fids_ir) if s_fids_ir is not None else None

        def _store_gmem(k_i32: ir.Value, fid_v: ir.Value, sl_i32: ir.Value) -> None:
            if_cw = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, sl_i32, c_maxp))
            with ir.InsertionPoint(if_cw.then_block):
                sl_idx = arith.index_cast(idx_ty, sl_i32)
                memref_d.store(arith.trunci(i16, k_i32) if key_u16 else k_i32, okr, [sl_idx])
                memref_d.store(fid_v, ofr, [sl_idx])
                scf.yield_([])

        def _store_smem_w(k_i32: ir.Value, fid_v: ir.Value, rel_slot: ir.Value) -> None:
            assert sk_base is not None and sf_base is not None and w_sm_i32 is not None
            if_ok = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, rel_slot, arith.constant(i32, _EMIT_WCAP))
            )
            with ir.InsertionPoint(if_ok.then_block):
                s_pos = arith.addi(w_sm_i32, rel_slot)
                k_addr = _smem_addr_u32(sk_base, s_pos, key_shift)
                if key_u16:
                    _ptx_st_shared_u16_from_i32(k_i32, k_addr)
                else:
                    _ptx_st_shared_i32(k_i32, k_addr)
                _ptx_st_shared_i32(fid_v, _smem_addr_u32(sf_base, s_pos, 2))
                scf.yield_([])

        def _flush_smem_to_gmem(g_start: ir.Value, count_tot: ir.Value) -> None:
            assert sk_base is not None and sf_base is not None and w_sm_i32 is not None
            _ptx_bar_warp_sync()
            p_for = scf.ForOp(lane_i32, count_tot, c32_i32)
            with ir.InsertionPoint(p_for.body):
                p_v = p_for.induction_variable
                sl_v = arith.addi(g_start, p_v)
                if_cw = scf.IfOp(
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, sl_v, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, sl_v, c_maxp),
                    )
                )
                with ir.InsertionPoint(if_cw.then_block):
                    s_pos = arith.addi(w_sm_i32, p_v)
                    k_addr = _smem_addr_u32(sk_base, s_pos, key_shift)
                    kv = (
                        _ptx_ld_shared_u16_as_i32(k_addr) if key_u16 else _ptx_ld_shared_i32(k_addr)
                    )
                    fv = _ptx_ld_shared_i32(_smem_addr_u32(sf_base, s_pos, 2))
                    sl_idx = arith.index_cast(idx_ty, sl_v)
                    memref_d.store(arith.trunci(i16, kv) if key_u16 else kv, okr, [sl_idx])
                    memref_d.store(fv, ofr, [sl_idx])
                    scf.yield_([])
                scf.yield_([])

        def _prefix_for_fid(flat_id: ir.Value) -> ir.Value:
            if packed:
                img_id = memref_d.load(imgr, [arith.index_cast(idx_ty, flat_id)])
            else:
                img_id = arith.divui(flat_id, arith.constant(i32, n_gauss_per_img))
            return (
                img_id if tile_n_bits == 0 else arith.shli(img_id, arith.constant(i32, tile_n_bits))
            )

        def _emit_one_per_thread(
            flat_id: ir.Value, out_id: ir.Value, base_slot: ir.Value, store_fn
        ) -> None:
            prefix = _prefix_for_fid(flat_id)
            flat_idx = arith.index_cast(idx_ty, flat_id)
            f2 = arith.muli(flat_idx, c2_idx)
            if aos_geom:
                aos_base = arith.shli(arith.extsi(i64, flat_id), arith.constant(i64, 3))
                mx, my, a_s, b_s = _ptx_ld_global_v4_f32(m2r, aos_base)
                c_s, opa = _ptx_ld_global_v2_f32(m2r, arith.addi(aos_base, arith.constant(i64, 4)))
                c_un2 = arith.constant(f32, -1.3862943611198906)
                c_un1 = arith.constant(f32, -0.6931471805599453)
                a = arith.mulf(a_s, c_un2)
                b = arith.mulf(b_s, c_un1)
                c = arith.mulf(c_s, c_un2)
            else:
                mx = memref_d.load(m2r, [f2])
                my = memref_d.load(m2r, [arith.addi(f2, c1_idx)])
            if use_accutile:
                if not aos_geom:
                    f3 = arith.muli(flat_idx, c3_idx)
                    a = memref_d.load(conr, [f3])
                    b = memref_d.load(conr, [arith.addi(f3, c1_idx)])
                    c = memref_d.load(conr, [arith.addi(f3, c2_idx)])
                    opa = memref_d.load(opar, [flat_idx])
                emx = memref_d.load(em2r, [f2]) if has_ell else mx
                emy = memref_d.load(em2r, [arith.addi(f2, c1_idx)]) if has_ell else my
                clip_b = (
                    _mlir_aabb_tile_bounds(
                        mx,
                        my,
                        memref_d.load(radr, [f2]),
                        memref_d.load(radr, [arith.addi(f2, c1_idx)]),
                        tile_size,
                        tile_width,
                        tile_height,
                    )
                    if has_ell
                    else None
                )
                (
                    valid,
                    px,
                    py,
                    sa,
                    sb,
                    sc,
                    sdisc,
                    t,
                    is_y,
                    u0,
                    u1,
                    v0,
                    v1,
                    bu_min,
                    bu_max,
                    bv_min,
                    bv_max,
                    arg_min,
                    arg_max,
                ) = _mlir_accutile_setup(
                    emx, emy, a, b, c, opa, tile_size, tile_width, tile_height, clip_b
                )
                if has_lp:
                    assert lp_filter_inv_sq is not None
                    d_state = _mlir_lp_disk_setup(
                        mx,
                        my,
                        arith.cmpf(
                            arith.CmpFPredicate.OGE,
                            opa,
                            arith.constant(f32, float(ALPHA_THRESHOLD)),
                        ),
                        t,
                        lp_filter_inv_sq,
                        is_y,
                        clip_b,
                        tile_size,
                        tile_width,
                        tile_height,
                    )
                    d_val, d_u0, d_u1 = d_state[0], d_state[4], d_state[5]
                    any_valid = arith.ori(valid, d_val)
                    lu0 = arith.select(valid, arith.select(d_val, arith.minsi(u0, d_u0), u0), d_u0)
                    lu1 = arith.select(valid, arith.select(d_val, arith.maxsi(u1, d_u1), u1), d_u1)
                else:
                    d_state = ()
                    any_valid = valid
                    lu0, lu1 = u0, u1
                if_v = scf.IfOp(any_valid)
                with ir.InsertionPoint(if_v.then_block):
                    c_ts = arith.constant(f32, float(tile_size))
                    c_tsm1 = arith.constant(f32, _accutile_tsm1(tile_size))
                    c1_f = arith.constant(f32, 1.0)
                    line0 = arith.mulf(arith.sitofp(f32, lu0), c_ts)
                    in_ch0 = arith.andi(
                        arith.cmpf(arith.CmpFPredicate.OLE, bu_min, line0),
                        arith.cmpf(arith.CmpFPredicate.OLE, line0, bu_max),
                    )
                    cmin0, cmax0 = _mlir_accutile_chord(px, py, sa, sb, sc, sdisc, t, is_y, line0)
                    lmin0 = arith.select(in_ch0, cmin0, bv_max)
                    lmax0 = arith.select(in_ch0, cmax0, bv_min)
                    uw = scf.WhileOp(
                        [i32, f32, f32, f32, i32], [lu0, line0, lmin0, lmax0, base_slot]
                    )
                    u_b = uw.before.blocks.append(i32, f32, f32, f32, i32)
                    u_a = uw.after.blocks.append(i32, f32, f32, f32, i32)
                    with ir.InsertionPoint(u_b):
                        scf.ConditionOp(
                            arith.cmpi(arith.CmpIPredicate.slt, u_b.arguments[0], lu1),
                            list(u_b.arguments),
                        )
                    with ir.InsertionPoint(u_a):
                        u, line, lmin, lmax, slot = u_a.arguments
                        next_line = arith.addf(line, c_ts)
                        in_ch = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OLE, bu_min, next_line),
                            arith.cmpf(arith.CmpFPredicate.OLE, next_line, bu_max),
                        )
                        cmin, cmax = _mlir_accutile_chord(
                            px, py, sa, sb, sc, sdisc, t, is_y, next_line
                        )
                        umin = arith.select(in_ch, cmin, bv_max)
                        umax = arith.select(in_ch, cmax, bv_min)
                        emin = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, lmin, umin), lmin, umin
                        )
                        emax = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, lmax, umax), lmax, umax
                        )
                        emin = arith.select(
                            arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OLE, line, arg_min),
                                arith.cmpf(arith.CmpFPredicate.OLT, arg_min, next_line),
                            ),
                            bv_min,
                            emin,
                        )
                        emax = arith.select(
                            arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OLE, line, arg_max),
                                arith.cmpf(arith.CmpFPredicate.OLT, arg_max, next_line),
                            ),
                            bv_max,
                            emax,
                        )
                        first, end = _mlir_accutile_span_bounds(
                            emin, emax, v0, v1, c_tsm1, c_inv_ts, c1_f
                        )
                        if has_lp:
                            e_in = arith.andi(
                                valid,
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sge, u, u0),
                                    arith.cmpi(arith.CmpIPredicate.slt, u, u1),
                                ),
                            )
                            ef = arith.select(e_in, first, c0_i32)
                            ee = arith.select(e_in, end, c0_i32)
                            df, de = _mlir_lp_disk_span(u, line, c_tsm1, c_inv_ts, c1_f, d_state)
                            a0, l0, a1, l1, _ = _mlir_union_spans(ef, ee, df, de)
                            span_pairs = ((a0, arith.addi(a0, l0)), (a1, arith.addi(a1, l1)))
                        else:
                            span_pairs = ((first, end),)
                        cur_sl = slot
                        for sp_lo, sp_hi in span_pairs:
                            v_for = scf.ForOp(sp_lo, sp_hi, c1_i32, [cur_sl])
                            with ir.InsertionPoint(v_for.body):
                                v_v = v_for.induction_variable
                                sl_v = v_for.inner_iter_args[0]
                                tid_tile = arith.select(
                                    is_y,
                                    arith.addi(arith.muli(u, c_tw), v_v),
                                    arith.addi(arith.muli(v_v, c_tw), u),
                                )
                                store_fn(arith.ori(prefix, tid_tile), out_id, sl_v)
                                scf.yield_([arith.addi(sl_v, c1_i32)])
                            cur_sl = v_for.results[0]
                        scf.yield_(
                            [
                                arith.addi(u, c1_i32),
                                next_line,
                                umin,
                                umax,
                                cur_sl,
                            ]
                        )
                    scf.yield_([])
            else:
                rx = arith.sitofp(f32, memref_d.load(radr, [f2]))
                ry = arith.sitofp(f32, memref_d.load(radr, [arith.addi(f2, c1_idx)]))
                x0 = arith.minsi(
                    arith.maxsi(
                        arith.fptosi(i32, math_d.floor(arith.mulf(arith.subf(mx, rx), c_inv_ts))),
                        c0_i32,
                    ),
                    c_tw,
                )
                x1 = arith.minsi(
                    arith.maxsi(
                        arith.fptosi(i32, math_d.ceil(arith.mulf(arith.addf(mx, rx), c_inv_ts))),
                        c0_i32,
                    ),
                    c_tw,
                )
                y0 = arith.minsi(
                    arith.maxsi(
                        arith.fptosi(i32, math_d.floor(arith.mulf(arith.subf(my, ry), c_inv_ts))),
                        c0_i32,
                    ),
                    c_th,
                )
                y1 = arith.minsi(
                    arith.maxsi(
                        arith.fptosi(i32, math_d.ceil(arith.mulf(arith.addf(my, ry), c_inv_ts))),
                        c0_i32,
                    ),
                    c_th,
                )
                y_for = scf.ForOp(y0, y1, c1_i32, [base_slot])
                with ir.InsertionPoint(y_for.body):
                    ty = y_for.induction_variable
                    sl_y = y_for.inner_iter_args[0]
                    row_base = arith.muli(ty, c_tw)
                    x_for = scf.ForOp(x0, x1, c1_i32, [sl_y])
                    with ir.InsertionPoint(x_for.body):
                        tx = x_for.induction_variable
                        sl_x = x_for.inner_iter_args[0]
                        store_fn(arith.ori(prefix, arith.addi(row_base, tx)), out_id, sl_x)
                        scf.yield_([arith.addi(sl_x, c1_i32)])
                    scf.yield_([x_for.results[0]])

        def _emit_one_coop_large(b_fid: ir.Value, b_oid: ir.Value, b_base: ir.Value) -> None:
            """32-lane warp-cooperative emitter with 32-lane parallel u-slices for AccuTile."""
            if_okb = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, b_base, c_maxp))
            with ir.InsertionPoint(if_okb.then_block):
                b_pref = _prefix_for_fid(b_fid)
                b_fidx = arith.index_cast(idx_ty, b_fid)
                b_f2 = arith.muli(b_fidx, c2_idx)
                if aos_geom:
                    b_aos = arith.shli(arith.extsi(i64, b_fid), arith.constant(i64, 3))
                    b_mx, b_my, b_as, b_bs = _ptx_ld_global_v4_f32(m2r, b_aos)
                    b_cs, b_opa = _ptx_ld_global_v2_f32(
                        m2r, arith.addi(b_aos, arith.constant(i64, 4))
                    )
                    c_un2 = arith.constant(f32, -1.3862943611198906)
                    c_un1 = arith.constant(f32, -0.6931471805599453)
                    b_a = arith.mulf(b_as, c_un2)
                    b_b = arith.mulf(b_bs, c_un1)
                    b_c = arith.mulf(b_cs, c_un2)
                else:
                    b_mx = memref_d.load(m2r, [b_f2])
                    b_my = memref_d.load(m2r, [arith.addi(b_f2, c1_idx)])
                if use_accutile:
                    if not aos_geom:
                        b_f3 = arith.muli(b_fidx, c3_idx)
                        b_a = memref_d.load(conr, [b_f3])
                        b_b = memref_d.load(conr, [arith.addi(b_f3, c1_idx)])
                        b_c = memref_d.load(conr, [arith.addi(b_f3, c2_idx)])
                        b_opa = memref_d.load(opar, [b_fidx])
                    b_emx = memref_d.load(em2r, [b_f2]) if has_ell else b_mx
                    b_emy = memref_d.load(em2r, [arith.addi(b_f2, c1_idx)]) if has_ell else b_my
                    b_clip = (
                        _mlir_aabb_tile_bounds(
                            b_mx,
                            b_my,
                            memref_d.load(radr, [b_f2]),
                            memref_d.load(radr, [arith.addi(b_f2, c1_idx)]),
                            tile_size,
                            tile_width,
                            tile_height,
                        )
                        if has_ell
                        else None
                    )
                    (
                        valid,
                        px,
                        py,
                        sa,
                        sb,
                        sc,
                        sdisc,
                        t,
                        is_y,
                        u0,
                        u1,
                        v0,
                        v1,
                        bu_min,
                        bu_max,
                        bv_min,
                        bv_max,
                        arg_min,
                        arg_max,
                    ) = _mlir_accutile_setup(
                        b_emx,
                        b_emy,
                        b_a,
                        b_b,
                        b_c,
                        b_opa,
                        tile_size,
                        tile_width,
                        tile_height,
                        b_clip,
                    )
                    if has_lp:
                        assert lp_filter_inv_sq is not None
                        bd_state = _mlir_lp_disk_setup(
                            b_mx,
                            b_my,
                            arith.cmpf(
                                arith.CmpFPredicate.OGE,
                                b_opa,
                                arith.constant(f32, float(ALPHA_THRESHOLD)),
                            ),
                            t,
                            lp_filter_inv_sq,
                            is_y,
                            b_clip,
                            tile_size,
                            tile_width,
                            tile_height,
                        )
                        bd_val, bd_u0, bd_u1 = bd_state[0], bd_state[4], bd_state[5]
                        b_any_valid = arith.ori(valid, bd_val)
                        bu0 = arith.select(
                            valid, arith.select(bd_val, arith.minsi(u0, bd_u0), u0), bd_u0
                        )
                        bu1 = arith.select(
                            valid, arith.select(bd_val, arith.maxsi(u1, bd_u1), u1), bd_u1
                        )
                    else:
                        bd_state = ()
                        b_any_valid = valid
                        bu0, bu1 = u0, u1
                    if_bv = scf.IfOp(b_any_valid)
                    with ir.InsertionPoint(if_bv.then_block):
                        c_ts = arith.constant(f32, float(tile_size))
                        c_tsm1 = arith.constant(f32, _accutile_tsm1(tile_size))
                        c1_f = arith.constant(f32, 1.0)
                        c31_i32 = arith.constant(i32, 31)
                        # Process 32 u-slices in parallel across warp lanes!
                        uw = scf.WhileOp([i32, i32], [bu0, b_base])
                        u_b = uw.before.blocks.append(i32, i32)
                        u_a = uw.after.blocks.append(i32, i32)
                        with ir.InsertionPoint(u_b):
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.slt, u_b.arguments[0], bu1),
                                list(u_b.arguments),
                            )
                        with ir.InsertionPoint(u_a):
                            u_base, cur_off = u_a.arguments
                            u_l = arith.addi(u_base, lane_i32)
                            if_u = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.slt, u_l, bu1),
                                [i32, i32, i32, i32] if has_lp else [i32, i32],
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_u.then_block):
                                line = arith.mulf(arith.sitofp(f32, u_l), c_ts)
                                next_line = arith.addf(line, c_ts)
                                in_l = arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OLE, bu_min, line),
                                    arith.cmpf(arith.CmpFPredicate.OLE, line, bu_max),
                                )
                                cl0, cl1 = _mlir_accutile_chord(
                                    px, py, sa, sb, sc, sdisc, t, is_y, line
                                )
                                lmin = arith.select(in_l, cl0, bv_max)
                                lmax = arith.select(in_l, cl1, bv_min)
                                in_n = arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OLE, bu_min, next_line),
                                    arith.cmpf(arith.CmpFPredicate.OLE, next_line, bu_max),
                                )
                                cn0, cn1 = _mlir_accutile_chord(
                                    px, py, sa, sb, sc, sdisc, t, is_y, next_line
                                )
                                umin = arith.select(in_n, cn0, bv_max)
                                umax = arith.select(in_n, cn1, bv_min)
                                emin = arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OLT, lmin, umin), lmin, umin
                                )
                                emax = arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, lmax, umax), lmax, umax
                                )
                                emin = arith.select(
                                    arith.andi(
                                        arith.cmpf(arith.CmpFPredicate.OLE, line, arg_min),
                                        arith.cmpf(arith.CmpFPredicate.OLT, arg_min, next_line),
                                    ),
                                    bv_min,
                                    emin,
                                )
                                emax = arith.select(
                                    arith.andi(
                                        arith.cmpf(arith.CmpFPredicate.OLE, line, arg_max),
                                        arith.cmpf(arith.CmpFPredicate.OLT, arg_max, next_line),
                                    ),
                                    bv_max,
                                    emax,
                                )
                                first_u, end_u = _mlir_accutile_span_bounds(
                                    emin, emax, v0, v1, c_tsm1, c_inv_ts, c1_f
                                )
                                if has_lp:
                                    e_in = arith.andi(
                                        valid,
                                        arith.andi(
                                            arith.cmpi(arith.CmpIPredicate.sge, u_l, u0),
                                            arith.cmpi(arith.CmpIPredicate.slt, u_l, u1),
                                        ),
                                    )
                                    ef = arith.select(e_in, first_u, c0_i32)
                                    ee = arith.select(e_in, end_u, c0_i32)
                                    df, de = _mlir_lp_disk_span(
                                        u_l, line, c_tsm1, c_inv_ts, c1_f, bd_state
                                    )
                                    a0_u, l0_u, a1_u, _, tot_u = _mlir_union_spans(ef, ee, df, de)
                                    scf.yield_([a0_u, tot_u, l0_u, a1_u])
                                else:
                                    len_u = arith.maxsi(arith.subi(end_u, first_u), c0_i32)
                                    scf.yield_([first_u, len_u])
                            with ir.InsertionPoint(if_u.else_block):
                                scf.yield_([c0_i32] * (4 if has_lp else 2))
                            first_u, len_u = if_u.results[0], if_u.results[1]
                            l0_lane = if_u.results[2] if has_lp else len_u
                            a1_lane = if_u.results[3] if has_lp else c0_i32

                            inc_u = _mlir_warp_scan_inc(len_u, lane_i32, 5)
                            pref_u = arith.subi(inc_u, len_u)
                            chunk_tot = _ptx_shfl_idx_i32(inc_u, c31_i32)

                            def _emit_warp_gmem() -> None:
                                # Four lanes per span, eight spans at a time. The last group
                                # reads zero lengths from if_u for any missing spans.
                                group = arith.shrui(lane_i32, arith.constant(i32, 2))
                                sublane = arith.andi(lane_i32, arith.constant(i32, 3))
                                n_spans = arith.minsi(arith.subi(bu1, u_base), c32_i32)
                                spans = scf.ForOp(c0_i32, n_spans, arith.constant(i32, 8))
                                with ir.InsertionPoint(spans.body):
                                    ul = arith.addi(spans.induction_variable, group)
                                    u_cur = arith.addi(u_base, ul)
                                    fu = _ptx_shfl_idx_i32(first_u, ul)
                                    lu = _ptx_shfl_idx_i32(len_u, ul)
                                    fl0 = _ptx_shfl_idx_i32(l0_lane, ul) if has_lp else lu
                                    fa1 = _ptx_shfl_idx_i32(a1_lane, ul) if has_lp else c0_i32
                                    pu = _ptx_shfl_idx_i32(pref_u, ul)
                                    base_s = arith.addi(cur_off, pu)
                                    dv_for = scf.ForOp(sublane, lu, arith.constant(i32, 4))
                                    with ir.InsertionPoint(dv_for.body):
                                        dv = dv_for.induction_variable
                                        v_v = (
                                            arith.select(
                                                arith.cmpi(arith.CmpIPredicate.slt, dv, fl0),
                                                arith.addi(fu, dv),
                                                arith.addi(fa1, arith.subi(dv, fl0)),
                                            )
                                            if has_lp
                                            else arith.addi(fu, dv)
                                        )
                                        tid_tile = arith.select(
                                            is_y,
                                            arith.addi(arith.muli(u_cur, c_tw), v_v),
                                            arith.addi(arith.muli(v_v, c_tw), u_cur),
                                        )
                                        _store_gmem(
                                            arith.ori(b_pref, tid_tile),
                                            b_oid,
                                            arith.addi(base_s, dv),
                                        )
                                        scf.yield_([])
                                    scf.yield_([])

                            if coalesced_emit and sk_base is not None:
                                can_sm = arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sgt, chunk_tot, c0_i32),
                                    arith.cmpi(
                                        arith.CmpIPredicate.sle,
                                        chunk_tot,
                                        arith.constant(i32, _EMIT_WCAP),
                                    ),
                                )
                                if_sm = scf.IfOp(can_sm, has_else=True)
                                with ir.InsertionPoint(if_sm.then_block):
                                    if_lu = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.sgt, len_u, c0_i32)
                                    )
                                    with ir.InsertionPoint(if_lu.then_block):
                                        dv_for = scf.ForOp(c0_i32, len_u, c1_i32)
                                        with ir.InsertionPoint(dv_for.body):
                                            dv = dv_for.induction_variable
                                            v_v = (
                                                arith.select(
                                                    arith.cmpi(
                                                        arith.CmpIPredicate.slt, dv, l0_lane
                                                    ),
                                                    arith.addi(first_u, dv),
                                                    arith.addi(a1_lane, arith.subi(dv, l0_lane)),
                                                )
                                                if has_lp
                                                else arith.addi(first_u, dv)
                                            )
                                            tid_tile = arith.select(
                                                is_y,
                                                arith.addi(arith.muli(u_l, c_tw), v_v),
                                                arith.addi(arith.muli(v_v, c_tw), u_l),
                                            )
                                            _store_smem_w(
                                                arith.ori(b_pref, tid_tile),
                                                b_oid,
                                                arith.addi(pref_u, dv),
                                            )
                                            scf.yield_([])
                                        scf.yield_([])
                                    _flush_smem_to_gmem(cur_off, chunk_tot)
                                    _ptx_bar_warp_sync()
                                    scf.yield_([])
                                with ir.InsertionPoint(if_sm.else_block):
                                    _emit_warp_gmem()
                                    scf.yield_([])
                            else:
                                _emit_warp_gmem()
                            scf.yield_(
                                [arith.addi(u_base, c32_i32), arith.addi(cur_off, chunk_tot)]
                            )
                        scf.yield_([])
                else:
                    b_rx = arith.sitofp(f32, memref_d.load(radr, [b_f2]))
                    b_ry = arith.sitofp(f32, memref_d.load(radr, [arith.addi(b_f2, c1_idx)]))
                    x0 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.floor(arith.mulf(arith.subf(b_mx, b_rx), c_inv_ts))
                            ),
                            c0_i32,
                        ),
                        c_tw,
                    )
                    x1 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.ceil(arith.mulf(arith.addf(b_mx, b_rx), c_inv_ts))
                            ),
                            c0_i32,
                        ),
                        c_tw,
                    )
                    y0 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.floor(arith.mulf(arith.subf(b_my, b_ry), c_inv_ts))
                            ),
                            c0_i32,
                        ),
                        c_th,
                    )
                    y1 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.ceil(arith.mulf(arith.addf(b_my, b_ry), c_inv_ts))
                            ),
                            c0_i32,
                        ),
                        c_th,
                    )
                    nx = arith.maxsi(arith.subi(x1, x0), c0_i32)
                    ny = arith.maxsi(arith.subi(y1, y0), c0_i32)
                    tot_b = arith.muli(nx, ny)
                    if_tot = scf.IfOp(
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sgt, nx, c0_i32),
                            arith.cmpi(arith.CmpIPredicate.sgt, tot_b, c0_i32),
                        )
                    )
                    with ir.InsertionPoint(if_tot.then_block):
                        k_for = scf.ForOp(lane_i32, tot_b, c32_i32)
                        with ir.InsertionPoint(k_for.body):
                            k_v = k_for.induction_variable
                            dy_v = arith.divui(k_v, nx)
                            dx_v = arith.subi(k_v, arith.muli(dy_v, nx))
                            ty_v = arith.addi(y0, dy_v)
                            tx_v = arith.addi(x0, dx_v)
                            _store_gmem(
                                arith.ori(b_pref, arith.addi(arith.muli(ty_v, c_tw), tx_v)),
                                b_oid,
                                arith.addi(b_base, k_v),
                            )
                            scf.yield_([])
                        scf.yield_([])
                scf.yield_([])

        return (
            sk_base,
            sf_base,
            _store_gmem,
            _store_smem_w,
            _flush_smem_to_gmem,
            _emit_one_per_thread,
            _emit_one_coop_large,
        )

    def _emit_body(
        m2r,
        radr,
        conr,
        opar,
        em2r,
        vidsr,
        imgr,
        ordr,
        cntr,
        endr,
        acr,
        okr,
        ofr,
        s_keys_ir: ir.Value | None,
        s_fids_ir: ir.Value | None,
        big_st_ir: ir.Value | None = None,
        big_j_ir: ir.Value | None = None,
    ) -> None:
        idx_ty = ir.IndexType.get()
        i1 = ir.IntegerType.get_signless(1)
        i32 = ir.IntegerType.get_signless(32)
        i64 = ir.IntegerType.get_signless(64)
        tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
        bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
        lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
        warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
        cta_first = arith.muli(bid_i32, arith.constant(i32, block))
        j_i32 = arith.addi(cta_first, tid_i32)
        c0_i32 = arith.constant(i32, 0)
        c1_i32 = arith.constant(i32, 1)
        c32_i32 = arith.constant(i32, 32)
        c_maxp = arith.constant(i32, max_pairs)
        c_nent = arith.constant(i32, n_entries)

        lim = (
            arith.minsi(
                arith.maxsi(memref_d.load(acr, [arith.constant(idx_ty, 0)]), c0_i32), c_nent
            )
            if has_ac
            else c_nent
        )
        if_cta = (
            scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, cta_first, lim))
            if (has_ac or coalesced_emit)
            else None
        )
        cta_ctx = ir.InsertionPoint(if_cta.then_block) if if_cta is not None else None
        if cta_ctx is not None:
            cta_ctx.__enter__()

        wcap = 288 if (inline_meta and not coalesced_emit) else _EMIT_WCAP
        w_sm_i32 = arith.muli(warp_i32, arith.constant(i32, wcap))
        (
            sk_base,
            sf_base,
            _store_gmem,
            _store_smem_w,
            _flush_smem_to_gmem,
            _emit_one_per_thread,
            _emit_one_coop_large,
        ) = _make_emit_helpers(
            m2r, radr, conr, opar, em2r, imgr, okr, ofr, s_keys_ir, s_fids_ir, lane_i32, w_sm_i32
        )

        in_range = arith.cmpi(arith.CmpIPredicate.slt, j_i32, lim)
        j_idx = arith.index_cast(idx_ty, j_i32)
        if coalesced_emit:
            # Load (cnt, end_off) cleanly even on partial last warp so w_end - w_start is exact.
            if_ce = scf.IfOp(in_range, [i32, i32], has_else=True)
            with ir.InsertionPoint(if_ce.then_block):
                scf.yield_([memref_d.load(cntr, [j_idx]), memref_d.load(endr, [j_idx])])
            with ir.InsertionPoint(if_ce.else_block):
                last_off = memref_d.load(endr, [arith.index_cast(idx_ty, arith.subi(lim, c1_i32))])
                scf.yield_([c0_i32, last_off])
            cnt, end_off = if_ce.results[0], if_ce.results[1]
            offset = arith.subi(end_off, cnt)
            active_mask = _ptx_vote_ballot(arith.cmpi(arith.CmpIPredicate.sgt, cnt, c0_i32))
            if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, active_mask, c0_i32))
            with ir.InsertionPoint(if_act.then_block):
                w_start = _ptx_shfl_idx_i32(offset, c0_i32)
                w_end = _ptx_shfl_idx_i32(end_off, arith.constant(i32, 31))
                w_total = arith.subi(w_end, w_start)
                if_wt = scf.IfOp(
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sgt, w_total, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, w_start, c_maxp),
                    )
                )
                with ir.InsertionPoint(if_wt.then_block):
                    if_id = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.sgt, cnt, c0_i32), [i32, i32], has_else=True
                    )
                    with ir.InsertionPoint(if_id.then_block):
                        raw_id = memref_d.load(ordr, [j_idx]) if ordered else j_i32
                        src_id = (
                            memref_d.load(vidsr, [arith.index_cast(idx_ty, raw_id)])
                            if has_vids
                            else raw_id
                        )
                        scf.yield_([src_id, raw_id])
                    with ir.InsertionPoint(if_id.else_block):
                        scf.yield_([c0_i32, c0_i32])
                    i_val, o_val = if_id.results[0], if_id.results[1]
                    large_mask = _ptx_vote_ballot(arith.cmpi(arith.CmpIPredicate.sgt, cnt, c32_i32))
                    fast_warp = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.eq, large_mask, c0_i32),
                        arith.cmpi(
                            arith.CmpIPredicate.sle, w_total, arith.constant(i32, _EMIT_WCAP)
                        ),
                    )
                    if_fw = scf.IfOp(fast_warp, has_else=True)
                    with ir.InsertionPoint(if_fw.then_block):
                        if_c0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, cnt, c0_i32))
                        with ir.InsertionPoint(if_c0.then_block):
                            _emit_one_per_thread(
                                i_val,
                                o_val,
                                arith.subi(offset, w_start),
                                _store_smem_w,
                            )
                            scf.yield_([])
                        _flush_smem_to_gmem(w_start, w_total)
                        scf.yield_([])
                    with ir.InsertionPoint(if_fw.else_block):
                        c_ff = arith.constant(i32, 0xFF)
                        for q in range(4):
                            l0_i = q * 8
                            l1_i = l0_i + 8
                            q_act = arith.andi(
                                active_mask
                                if l0_i == 0
                                else arith.shrui(active_mask, arith.constant(i32, l0_i)),
                                c_ff,
                            )
                            if_qa = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, q_act, c0_i32))
                            with ir.InsertionPoint(if_qa.then_block):
                                q_start = _ptx_shfl_idx_i32(offset, arith.constant(i32, l0_i))
                                q_end = _ptx_shfl_idx_i32(end_off, arith.constant(i32, l1_i - 1))
                                q_tot = arith.subi(q_end, q_start)
                                if_qt = scf.IfOp(
                                    arith.andi(
                                        arith.cmpi(arith.CmpIPredicate.sgt, q_tot, c0_i32),
                                        arith.cmpi(arith.CmpIPredicate.slt, q_start, c_maxp),
                                    )
                                )
                                with ir.InsertionPoint(if_qt.then_block):
                                    q_large = arith.andi(
                                        large_mask
                                        if l0_i == 0
                                        else arith.shrui(large_mask, arith.constant(i32, l0_i)),
                                        c_ff,
                                    )
                                    if_ql = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.eq, q_large, c0_i32),
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_ql.then_block):
                                        in_q = arith.andi(
                                            arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.sge,
                                                    lane_i32,
                                                    arith.constant(i32, l0_i),
                                                ),
                                                arith.cmpi(
                                                    arith.CmpIPredicate.slt,
                                                    lane_i32,
                                                    arith.constant(i32, l1_i),
                                                ),
                                            ),
                                            arith.cmpi(arith.CmpIPredicate.sgt, cnt, c0_i32),
                                        )
                                        if_iq = scf.IfOp(in_q)
                                        with ir.InsertionPoint(if_iq.then_block):
                                            _emit_one_per_thread(
                                                i_val,
                                                o_val,
                                                arith.subi(offset, q_start),
                                                _store_smem_w,
                                            )
                                            scf.yield_([])
                                        _flush_smem_to_gmem(q_start, q_tot)
                                        _ptx_bar_warp_sync()
                                        scf.yield_([])
                                    with ir.InsertionPoint(if_ql.else_block):
                                        w_rem = scf.WhileOp([i32], [q_act])
                                        wrb = w_rem.before.blocks.append(i32)
                                        wra = w_rem.after.blocks.append(i32)
                                        with ir.InsertionPoint(wrb):
                                            scf.ConditionOp(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.ne,
                                                    wrb.arguments[0],
                                                    c0_i32,
                                                ),
                                                [wrb.arguments[0]],
                                            )
                                        with ir.InsertionPoint(wra):
                                            rm = wra.arguments[0]
                                            bit = _ptx_clz(_ptx_brev(rm))
                                            rm_nxt = arith.andi(rm, arith.subi(rm, c1_i32))
                                            src_l = (
                                                bit
                                                if l0_i == 0
                                                else arith.addi(arith.constant(i32, l0_i), bit)
                                            )
                                            i_l = _ptx_shfl_idx_i32(i_val, src_l)
                                            o_l = (
                                                _ptx_shfl_idx_i32(o_val, src_l) if has_vids else i_l
                                            )
                                            off_l = _ptx_shfl_idx_i32(offset, src_l)
                                            _emit_one_coop_large(i_l, o_l, off_l)
                                            scf.yield_([rm_nxt])
                                        scf.yield_([])
                                    scf.yield_([])
                                scf.yield_([])
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])
        else:
            if_cnt = scf.IfOp(in_range, [i32], has_else=True)
            with ir.InsertionPoint(if_cnt.then_block):
                scf.yield_([memref_d.load(cntr, [j_idx])])
            with ir.InsertionPoint(if_cnt.else_block):
                scf.yield_([c0_i32])
            raw_cnt = if_cnt.results[0]

            if inline_meta:
                # Fast path: when all 32 lanes in a warp carry 3x3 inline bitmasks (<= 288 pairs),
                # stage pairs in per-warp SMEM and flush to GMEM with 100% coalesced 32-lane stores.
                assert sk_base is not None and sf_base is not None
                is_inl = arith.cmpi(arith.CmpIPredicate.slt, raw_cnt, c0_i32)
                all_inl = arith.cmpi(
                    arith.CmpIPredicate.eq, _ptx_vote_ballot(is_inl), arith.constant(i32, -1)
                )
                tw_m3 = arith.constant(i32, tile_width - 3)
                c11_i32 = arith.constant(i32, 11)
                c5_i32 = arith.constant(i32, 5)

                def _emit_inline_mask(
                    raw_v: ir.Value, out_id_v: ir.Value, start_sl: ir.Value, store_f
                ) -> None:
                    t0_v = arith.andi(raw_v, arith.constant(i32, 0xFFFF))
                    mask_v = arith.andi(
                        arith.shrui(raw_v, arith.constant(i32, 16)), arith.constant(i32, 0x1FF)
                    )
                    mw_op = scf.WhileOp([i32, i32], [mask_v, start_sl])
                    mwb = mw_op.before.blocks.append(i32, i32)
                    mwa = mw_op.after.blocks.append(i32, i32)
                    with ir.InsertionPoint(mwb):
                        scf.ConditionOp(
                            arith.cmpi(arith.CmpIPredicate.ne, mwb.arguments[0], c0_i32),
                            list(mwb.arguments),
                        )
                    with ir.InsertionPoint(mwa):
                        cur_m, cur_sl = mwa.arguments
                        bit_i = _ptx_clz(_ptx_brev(cur_m))
                        nxt_m = arith.andi(cur_m, arith.subi(cur_m, c1_i32))
                        dy_i = arith.shrui(arith.muli(bit_i, c11_i32), c5_i32)
                        tk_i = arith.addi(arith.addi(t0_v, bit_i), arith.muli(dy_i, tw_m3))
                        store_f(tk_i, out_id_v, cur_sl)
                        scf.yield_([nxt_m, arith.addi(cur_sl, c1_i32)])

                def _store_smem_unchecked(k_v: ir.Value, f_v: ir.Value, rel_sl: ir.Value) -> None:
                    s_pos = arith.addi(w_sm_i32, rel_sl)
                    k_addr = _smem_addr_u32(sk_base, s_pos, key_shift)
                    if key_u16:
                        _ptx_st_shared_u16_from_i32(k_v, k_addr)
                    else:
                        _ptx_st_shared_i32(k_v, k_addr)
                    _ptx_st_shared_i32(f_v, _smem_addr_u32(sf_base, s_pos, 2))

                if_all_inl = scf.IfOp(all_inl, has_else=True)
                with ir.InsertionPoint(if_all_inl.then_block):
                    mask_a = arith.andi(
                        arith.shrui(raw_cnt, arith.constant(i32, 16)), arith.constant(i32, 0x1FF)
                    )
                    cnt_a = _ptx_popc(mask_a)
                    end_a = memref_d.load(endr, [j_idx])
                    slot_a = arith.subi(end_a, cnt_a)
                    out_id_a = memref_d.load(ordr, [j_idx]) if ordered else j_i32
                    w_start_a = _ptx_shfl_idx_i32(slot_a, c0_i32)
                    w_end_a = _ptx_shfl_idx_i32(end_a, arith.constant(i32, 31))
                    w_tot_a = arith.subi(w_end_a, w_start_a)
                    _emit_inline_mask(
                        raw_cnt, out_id_a, arith.subi(slot_a, w_start_a), _store_smem_unchecked
                    )
                    _flush_smem_to_gmem(w_start_a, w_tot_a)
                    scf.yield_([])
                with ir.InsertionPoint(if_all_inl.else_block):
                    if_inl = scf.IfOp(is_inl)
                    with ir.InsertionPoint(if_inl.then_block):
                        mask_b = arith.andi(
                            arith.shrui(raw_cnt, arith.constant(i32, 16)),
                            arith.constant(i32, 0x1FF),
                        )
                        cnt_b = _ptx_popc(mask_b)
                        slot_b = arith.subi(memref_d.load(endr, [j_idx]), cnt_b)
                        out_id_b = memref_d.load(ordr, [j_idx]) if ordered else j_i32
                        _emit_inline_mask(raw_cnt, out_id_b, slot_b, _store_gmem)
                        scf.yield_([])
                    cnt = arith.select(is_inl, c0_i32, raw_cnt)
            else:
                if_all_inl = None
                cnt = raw_cnt

            def _emit_non_inline(cnt_v: ir.Value) -> None:
                c_large = arith.constant(i32, large_min)
                is_small = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, cnt_v, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.slt, cnt_v, c_large),
                )
                if_sm = scf.IfOp(is_small)
                with ir.InsertionPoint(if_sm.then_block):
                    base_slot = arith.subi(memref_d.load(endr, [j_idx]), cnt_v)
                    out_id = memref_d.load(ordr, [j_idx]) if ordered else j_i32
                    flat_id = (
                        memref_d.load(vidsr, [arith.index_cast(idx_ty, out_id)])
                        if has_vids
                        else out_id
                    )
                    _emit_one_per_thread(flat_id, out_id, base_slot, _store_gmem)
                    scf.yield_([])

                is_big = arith.cmpi(arith.CmpIPredicate.sge, cnt_v, c_large)
                if big_st_ir is not None and big_j_ir is not None:
                    # Enqueue live large Gaussians into big_j via warp-aggregated atomicAdd so a
                    # dedicated warp-per-Gaussian pass distributes them uniformly across all SMs.
                    if_bchk = scf.IfOp(is_big, [i1], has_else=True)
                    with ir.InsertionPoint(if_bchk.then_block):
                        b_base_chk = arith.subi(memref_d.load(endr, [j_idx]), cnt_v)
                        scf.yield_([arith.cmpi(arith.CmpIPredicate.slt, b_base_chk, c_maxp)])
                    with ir.InsertionPoint(if_bchk.else_block):
                        scf.yield_([arith.constant(i1, 0)])
                    is_big_live = if_bchk.results[0]
                    big_mask = _ptx_vote_ballot(is_big_live)
                    if_any_big = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, big_mask, c0_i32))
                    with ir.InsertionPoint(if_any_big.then_block):
                        n_big_w = _ptx_popc(big_mask)
                        if_l0 = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32),
                            [i32],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_l0.then_block):
                            scf.yield_(
                                [
                                    _ptx_atom_global_add_u32(
                                        big_st_ir, arith.constant(i64, 0), n_big_w
                                    )
                                ]
                            )
                        with ir.InsertionPoint(if_l0.else_block):
                            scf.yield_([c0_i32])
                        q_base = _ptx_shfl_idx_i32(if_l0.results[0], c0_i32)
                        if_bl = scf.IfOp(is_big_live)
                        with ir.InsertionPoint(if_bl.then_block):
                            q_rank = _ptx_popc(arith.andi(big_mask, _ptx_lanemask_lt()))
                            q_pos = arith.addi(q_base, q_rank)
                            if_qp = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, q_pos, arith.constant(i32, big_cap)
                                )
                            )
                            with ir.InsertionPoint(if_qp.then_block):
                                memref_d.store(j_i32, big_j_ir, [arith.index_cast(idx_ty, q_pos)])
                                scf.yield_([])
                            scf.yield_([])
                        scf.yield_([])
                else:
                    if_bp = scf.IfOp(is_big, [i32, i32, i32], has_else=True)
                    with ir.InsertionPoint(if_bp.then_block):
                        raw_bid = memref_d.load(ordr, [j_idx]) if ordered else j_i32
                        src_bid = (
                            memref_d.load(vidsr, [arith.index_cast(idx_ty, raw_bid)])
                            if has_vids
                            else raw_bid
                        )
                        scf.yield_(
                            [
                                arith.subi(memref_d.load(endr, [j_idx]), cnt_v),
                                src_bid,
                                raw_bid,
                            ]
                        )
                    with ir.InsertionPoint(if_bp.else_block):
                        scf.yield_([c0_i32, c0_i32, c0_i32])
                    my_base, my_fid, my_oid = if_bp.results[0], if_bp.results[1], if_bp.results[2]

                    big_mask = _ptx_vote_ballot(is_big)
                    if_any_big = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, big_mask, c0_i32))
                    with ir.InsertionPoint(if_any_big.then_block):
                        wb_op = scf.WhileOp([i32], [big_mask])
                        wb_b = wb_op.before.blocks.append(i32)
                        wb_a = wb_op.after.blocks.append(i32)
                        with ir.InsertionPoint(wb_b):
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.ne, wb_b.arguments[0], c0_i32),
                                [wb_b.arguments[0]],
                            )
                        with ir.InsertionPoint(wb_a):
                            m_cur = wb_a.arguments[0]
                            src_lane = _ptx_clz(_ptx_brev(m_cur))
                            m_next = arith.andi(m_cur, arith.subi(m_cur, c1_i32))
                            b_base = _ptx_shfl_idx_i32(my_base, src_lane)
                            b_fid = _ptx_shfl_idx_i32(my_fid, src_lane)
                            b_oid = _ptx_shfl_idx_i32(my_oid, src_lane) if has_vids else b_fid
                            _emit_one_coop_large(b_fid, b_oid, b_base)
                            scf.yield_([m_next])
                        scf.yield_([])

            if if_all_inl is not None:
                with ir.InsertionPoint(if_all_inl.else_block):
                    _emit_non_inline(cnt)
                    scf.yield_([])
            else:
                _emit_non_inline(cnt)

        if cta_ctx is not None:
            scf.yield_([])
            cta_ctx.__exit__(None, None, None)

    # Both emit kernels use a uint32 queue count to keep the aliased zero
    # initializer distinct from the read-only int32 placeholders in XLA.
    def _run_big_phase(
        out_keys: Array, out_fids: Array, big_j: Array, big_state: Array
    ) -> tuple[Array, Array]:
        big_warps = 4
        sm_count = int(getattr(jax.devices()[0], "core_count", 0) or 128)
        big_grid = min(cdiv(big_cap, big_warps), 8 * sm_count)
        total_big_warps = big_grid * big_warps

        def kernel_big(
            m2d_ref,
            rad_ref,
            con_ref,
            opa_ref,
            em2_ref,
            vids_ref,
            img_ref,
            ord_ref,
            cnt_ref,
            end_ref,
            bj_ref,
            big_count_ref,
            _ok_in_ref,
            _of_in_ref,
            ok_out_ref,
            of_out_ref,
        ):
            del _ok_in_ref, _of_in_ref

            @plgpu.inline_mgpu(
                arg_types=(*(_REF_RO,) * 12, _REF_RW, _REF_RW),
                return_type=(),
            )
            def _run_big(
                ctx,
                m2r,
                radr,
                conr,
                opar,
                em2r,
                vidsr,
                imgr,
                ordr,
                cntr,
                endr,
                bjr,
                bstr,
                okr,
                ofr,
            ):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
                bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c_bcap = arith.constant(i32, big_cap)
                c_twarps = arith.constant(i32, total_big_warps)

                n_big = arith.minsi(memref_d.load(bstr, [c0_idx]), c_bcap)
                _, _, _, _, _, _, _emit_one_coop_large = _make_emit_helpers(
                    m2r, radr, conr, opar, em2r, imgr, okr, ofr, None, None, lane_i32, None
                )

                # Interleave the first warp of each CTA, then stride through the queue.
                g_warp = arith.addi(arith.muli(warp_i32, arith.constant(i32, big_grid)), bid_i32)
                tasks = scf.ForOp(g_warp, n_big, c_twarps)
                with ir.InsertionPoint(tasks.body):
                    t_idx = tasks.induction_variable
                    j_v = memref_d.load(bjr, [arith.index_cast(idx_ty, t_idx)])
                    j_idx_l = arith.index_cast(idx_ty, j_v)
                    cnt_l = memref_d.load(cntr, [j_idx_l])
                    end_l = memref_d.load(endr, [j_idx_l])
                    b_base = arith.subi(end_l, cnt_l)
                    b_oid = memref_d.load(ordr, [j_idx_l]) if ordered else j_v
                    b_fid = (
                        memref_d.load(vidsr, [arith.index_cast(idx_ty, b_oid)])
                        if has_vids
                        else b_oid
                    )
                    _emit_one_coop_large(b_fid, b_oid, b_base)
                    scf.yield_([])

            _run_big(
                m2d_ref,
                rad_ref,
                con_ref,
                opa_ref,
                em2_ref,
                vids_ref,
                img_ref,
                ord_ref,
                cnt_ref,
                end_ref,
                bj_ref,
                big_count_ref,
                ok_out_ref,
                of_out_ref,
            )

        ok_f, of_f = mgpu_call(
            kernel_big,
            out_shape=(
                jax.ShapeDtypeStruct((max_pairs,), key_dtype),
                jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
            ),
            grid=(big_grid,),
            input_output_aliases={12: 0, 13: 1},
            uninit_outputs=True,
            num_threads=1,
            pdl_wait=True,
            pdl_launch=True,
        )(
            m2d_1d,
            rad_1d,
            con_1d,
            opa_1d,
            em2_in,
            vids_in,
            img_1d,
            order,
            counts_ord,
            end_offsets_ord,
            big_j,
            big_state,
            out_keys,
            out_fids,
        )
        return ok_f, of_f

    if coalesced_emit or inline_meta:
        smem_wcap = 288 if (inline_meta and not coalesced_emit) else _EMIT_WCAP
        if split_big:

            def kernel_cs(
                m2d_ref,
                rad_ref,
                con_ref,
                opa_ref,
                em2_ref,
                vids_ref,
                img_ref,
                ord_ref,
                cnt_ref,
                end_ref,
                ac_ref,
                _bst_in_ref,
                out_keys_ref,
                out_fids_ref,
                big_j_ref,
                big_st_ref,
                s_keys_ref,
                s_fids_ref,
            ):
                del _bst_in_ref

                @plgpu.inline_mgpu(
                    arg_types=(
                        *(_REF_RO,) * 11,
                        _REF_WO,
                        _REF_WO,
                        _REF_WO,
                        _REF_RW,
                        _REF_RW,
                        _REF_RW,
                    ),
                    return_type=(),
                )
                def _run_emit_cs(
                    ctx,
                    m2r,
                    radr,
                    conr,
                    opar,
                    em2r,
                    vidsr,
                    imgr,
                    ordr,
                    cntr,
                    endr,
                    acr,
                    okr,
                    ofr,
                    bjr,
                    bstr,
                    skr,
                    sfr,
                ):
                    del ctx
                    _emit_body(
                        m2r,
                        radr,
                        conr,
                        opar,
                        em2r,
                        vidsr,
                        imgr,
                        ordr,
                        cntr,
                        endr,
                        acr,
                        okr,
                        ofr,
                        skr,
                        sfr,
                        bstr,
                        bjr,
                    )

                _run_emit_cs(
                    m2d_ref,
                    rad_ref,
                    con_ref,
                    opa_ref,
                    em2_ref,
                    vids_ref,
                    img_ref,
                    ord_ref,
                    cnt_ref,
                    end_ref,
                    ac_ref,
                    out_keys_ref,
                    out_fids_ref,
                    big_j_ref,
                    big_st_ref,
                    s_keys_ref,
                    s_fids_ref,
                )

            ok1, of1, bj1, bst1 = mgpu_call(
                kernel_cs,
                out_shape=(
                    jax.ShapeDtypeStruct((max_pairs,), key_dtype),
                    jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
                    jax.ShapeDtypeStruct((big_cap,), jnp.int32),
                    jax.ShapeDtypeStruct((1,), jnp.uint32),
                ),
                grid=(cdiv(n_entries, block),),
                input_output_aliases={11: 3},
                uninit_outputs=True,
                scratch_types=(
                    plgpu.SMEM((warps * smem_wcap,), key_dtype),
                    plgpu.SMEM((warps * smem_wcap,), jnp.int32),
                ),
                num_threads=2,
                pdl_wait=True,
                pdl_launch=True,
            )(
                m2d_1d,
                rad_1d,
                con_1d,
                opa_1d,
                em2_in,
                vids_in,
                img_1d,
                order,
                counts_ord,
                end_offsets_ord,
                ac_in,
                jnp.zeros((1,), dtype=jnp.uint32),
            )
            return _run_big_phase(ok1, of1, bj1, bst1)

        def kernel_c(
            m2d_ref,
            rad_ref,
            con_ref,
            opa_ref,
            em2_ref,
            vids_ref,
            img_ref,
            ord_ref,
            cnt_ref,
            end_ref,
            ac_ref,
            out_keys_ref,
            out_fids_ref,
            s_keys_ref,
            s_fids_ref,
        ):
            @plgpu.inline_mgpu(
                arg_types=(
                    *(_REF_RO,) * 11,
                    _REF_WO,
                    _REF_WO,
                    _REF_RW,
                    _REF_RW,
                ),
                return_type=(),
            )
            def _run_emit_c(
                ctx,
                m2r,
                radr,
                conr,
                opar,
                em2r,
                vidsr,
                imgr,
                ordr,
                cntr,
                endr,
                acr,
                okr,
                ofr,
                skr,
                sfr,
            ):
                del ctx
                _emit_body(
                    m2r,
                    radr,
                    conr,
                    opar,
                    em2r,
                    vidsr,
                    imgr,
                    ordr,
                    cntr,
                    endr,
                    acr,
                    okr,
                    ofr,
                    skr,
                    sfr,
                )

            _run_emit_c(
                m2d_ref,
                rad_ref,
                con_ref,
                opa_ref,
                em2_ref,
                vids_ref,
                img_ref,
                ord_ref,
                cnt_ref,
                end_ref,
                ac_ref,
                out_keys_ref,
                out_fids_ref,
                s_keys_ref,
                s_fids_ref,
            )

        return mgpu_call(
            kernel_c,
            out_shape=(
                jax.ShapeDtypeStruct((max_pairs,), key_dtype),
                jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
            ),
            grid=(cdiv(n_entries, block),),
            scratch_types=(
                plgpu.SMEM((warps * smem_wcap,), key_dtype),
                plgpu.SMEM((warps * smem_wcap,), jnp.int32),
            ),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )(
            m2d_1d,
            rad_1d,
            con_1d,
            opa_1d,
            em2_in,
            vids_in,
            img_1d,
            order,
            counts_ord,
            end_offsets_ord,
            ac_in,
        )

    if split_big:

        def kernel_s(
            m2d_ref,
            rad_ref,
            con_ref,
            opa_ref,
            em2_ref,
            vids_ref,
            img_ref,
            ord_ref,
            cnt_ref,
            end_ref,
            ac_ref,
            _bst_in_ref,
            out_keys_ref,
            out_fids_ref,
            big_j_ref,
            big_st_ref,
        ):
            del _bst_in_ref

            @plgpu.inline_mgpu(
                arg_types=(
                    *(_REF_RO,) * 11,
                    _REF_WO,
                    _REF_WO,
                    _REF_WO,
                    _REF_RW,
                ),
                return_type=(),
            )
            def _run_emit_s(
                ctx,
                m2r,
                radr,
                conr,
                opar,
                em2r,
                vidsr,
                imgr,
                ordr,
                cntr,
                endr,
                acr,
                okr,
                ofr,
                bjr,
                bstr,
            ):
                del ctx
                _emit_body(
                    m2r,
                    radr,
                    conr,
                    opar,
                    em2r,
                    vidsr,
                    imgr,
                    ordr,
                    cntr,
                    endr,
                    acr,
                    okr,
                    ofr,
                    None,
                    None,
                    bstr,
                    bjr,
                )

            _run_emit_s(
                m2d_ref,
                rad_ref,
                con_ref,
                opa_ref,
                em2_ref,
                vids_ref,
                img_ref,
                ord_ref,
                cnt_ref,
                end_ref,
                ac_ref,
                out_keys_ref,
                out_fids_ref,
                big_j_ref,
                big_st_ref,
            )

        ok1, of1, bj1, bst1 = mgpu_call(
            kernel_s,
            out_shape=(
                jax.ShapeDtypeStruct((max_pairs,), key_dtype),
                jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
                jax.ShapeDtypeStruct((big_cap,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.uint32),
            ),
            grid=(cdiv(n_entries, block),),
            input_output_aliases={11: 3},
            uninit_outputs=True,
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )(
            m2d_1d,
            rad_1d,
            con_1d,
            opa_1d,
            em2_in,
            vids_in,
            img_1d,
            order,
            counts_ord,
            end_offsets_ord,
            ac_in,
            jnp.zeros((1,), dtype=jnp.uint32),
        )
        return _run_big_phase(ok1, of1, bj1, bst1)

    def kernel(
        m2d_ref,
        rad_ref,
        con_ref,
        opa_ref,
        em2_ref,
        vids_ref,
        img_ref,
        ord_ref,
        cnt_ref,
        end_ref,
        ac_ref,
        out_keys_ref,
        out_fids_ref,
    ):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 11,
                _REF_WO,
                _REF_WO,
            ),
            return_type=(),
        )
        def _run_emit(
            ctx, m2r, radr, conr, opar, em2r, vidsr, imgr, ordr, cntr, endr, acr, okr, ofr
        ):
            del ctx
            _emit_body(
                m2r,
                radr,
                conr,
                opar,
                em2r,
                vidsr,
                imgr,
                ordr,
                cntr,
                endr,
                acr,
                okr,
                ofr,
                None,
                None,
            )

        _run_emit(
            m2d_ref,
            rad_ref,
            con_ref,
            opa_ref,
            em2_ref,
            vids_ref,
            img_ref,
            ord_ref,
            cnt_ref,
            end_ref,
            ac_ref,
            out_keys_ref,
            out_fids_ref,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((max_pairs,), key_dtype),
            jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
        ),
        grid=(cdiv(n_entries, block),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m2d_1d,
        rad_1d,
        con_1d,
        opa_1d,
        em2_in,
        vids_in,
        img_1d,
        order,
        counts_ord,
        end_offsets_ord,
        ac_in,
    )


def _digit_plan(num_tiles: int) -> tuple[int, int]:
    """(passes, digit_bits) for keys below ``num_tiles``; up to 8 bits per pass."""
    bits = max(1, (num_tiles - 1).bit_length())
    passes = -(-bits // 8)
    return passes, -(-bits // passes)


def _mlir_warp_scan_inc(val_i32: ir.Value, lane_i32: ir.Value, levels: int = 5) -> ir.Value:
    i32 = ir.IntegerType.get_signless(32)
    inc = val_i32
    for level in range(levels):
        delta = 1 << level
        nbr = _inline_ptx(
            f"shfl.sync.up.b32 $0, $1, {delta}, 0, 0xffffffff;",
            inc,
            result_types=i32,
            has_side_effects=True,
            convergent=True,
        )
        ge = arith.cmpi(arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta))
        inc = arith.select(ge, arith.addi(inc, nbr), inc)
    return inc


def _warp_sum_i32(value: ir.Value) -> ir.Value:
    return _inline_ptx(
        "redux.sync.add.u32 $0, $1, 0xffffffff;",
        value,
        result_types=ir.IntegerType.get_signless(32),
        has_side_effects=True,
        convergent=True,
    )


def _mlir_exclusive_scan_256(
    val_i32: ir.Value,
    shared_smem: ir.Value,
    lane_i32: ir.Value,
    warp_i32: ir.Value,
    *,
    trailing_barrier: bool = True,
) -> tuple[ir.Value, ir.Value]:
    """256-thread (8-warp) block exclusive prefix sum; returns ``(prefix, total)``."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    c0_i32 = arith.constant(i32, 0)
    c8_i32 = arith.constant(i32, 8)
    c31_i32 = arith.constant(i32, 31)

    inc = _mlir_warp_scan_inc(val_i32, lane_i32, 5)
    warp_idx = arith.index_cast(idx_ty, warp_i32)
    if_l31 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c31_i32))
    with ir.InsertionPoint(if_l31.then_block):
        memref_d.store(inc, shared_smem, [warp_idx])
        scf.yield_([])
    gpu_d.barrier()

    # Read the eight warp sums without overwriting them. Lane i contributes
    # warp i's count to the carry only when i precedes the current warp.
    src = arith.index_cast(idx_ty, arith.andi(lane_i32, arith.constant(i32, 7)))
    value = memref_d.load(shared_smem, [src])
    before = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, warp_i32)
    valid = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, c8_i32)
    base = _warp_sum_i32(arith.select(before, value, c0_i32))
    total = _warp_sum_i32(arith.select(valid, value, c0_i32))
    prefix = arith.subi(arith.addi(base, inc), val_i32)
    if trailing_barrier:
        gpu_d.barrier()
    return prefix, total


def _mlir_dual_exclusive_scan_256(
    val_a: ir.Value,
    val_b: ir.Value,
    s_scan: ir.Value,
    lane_i32: ir.Value,
    warp_i32: ir.Value,
) -> tuple[ir.Value, ir.Value]:
    """Two 256-thread exclusive scans sharing one barrier and 16 int32 scratch slots."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    c0_i32 = arith.constant(i32, 0)
    c8_idx = arith.constant(idx_ty, 8)
    c31_i32 = arith.constant(i32, 31)

    inc_a = _mlir_warp_scan_inc(val_a, lane_i32, 5)
    inc_b = _mlir_warp_scan_inc(val_b, lane_i32, 5)
    warp_idx = arith.index_cast(idx_ty, warp_i32)
    if_l31 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c31_i32))
    with ir.InsertionPoint(if_l31.then_block):
        memref_d.store(inc_a, s_scan, [warp_idx])
        memref_d.store(inc_b, s_scan, [arith.addi(c8_idx, warp_idx)])
        scf.yield_([])
    gpu_d.barrier()

    # The eight sums stay read-only until the scatter barrier. In each
    # warp only lanes below its warp index contribute to the carry.
    src = arith.index_cast(idx_ty, arith.andi(lane_i32, arith.constant(i32, 7)))
    before = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, warp_i32)
    wa = memref_d.load(s_scan, [src])
    wb = memref_d.load(s_scan, [arith.addi(c8_idx, src)])
    base_a = _warp_sum_i32(arith.select(before, wa, c0_i32))
    base_b = _warp_sum_i32(arith.select(before, wb, c0_i32))
    return arith.subi(arith.addi(base_a, inc_a), val_a), arith.subi(
        arith.addi(base_b, inc_b), val_b
    )


def _mlir_dual_exclusive_scan_256_u32(
    val_a: ir.Value,
    val_b: ir.Value,
    sscan_base: ir.Value,
    lane_i32: ir.Value,
    warp_i32: ir.Value,
    *,
    byte_off: int = 0,
) -> tuple[ir.Value, ir.Value]:
    """Two 256-thread exclusive scans using a 32-bit packed SMEM base (no 64-bit memref)."""
    i32 = ir.IntegerType.get_signless(32)
    c0_i32 = arith.constant(i32, 0)
    c31_i32 = arith.constant(i32, 31)

    inc_a = _mlir_warp_scan_inc(val_a, lane_i32, 5)
    inc_b = _mlir_warp_scan_inc(val_b, lane_i32, 5)
    if_l31 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c31_i32))
    with ir.InsertionPoint(if_l31.then_block):
        w_addr = _smem_addr_u32(sscan_base, warp_i32, 2)
        _ptx_st_shared_i32(inc_a, w_addr, byte_off=byte_off)
        _ptx_st_shared_i32(inc_b, w_addr, byte_off=byte_off + 32)
        scf.yield_([])
    gpu_d.barrier()

    src = arith.andi(lane_i32, arith.constant(i32, 7))
    before = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, warp_i32)
    s_addr = _smem_addr_u32(sscan_base, src, 2)
    wa = _ptx_ld_shared_i32(s_addr, byte_off=byte_off)
    wb = _ptx_ld_shared_i32(s_addr, byte_off=byte_off + 32)
    base_a = _warp_sum_i32(arith.select(before, wa, c0_i32))
    base_b = _warp_sum_i32(arith.select(before, wb, c0_i32))
    return arith.subi(arith.addi(base_a, inc_a), val_a), arith.subi(
        arith.addi(base_b, inc_b), val_b
    )


def _radix_sort_pairs_onesweep_pallas(
    tile_keys: Array,
    flatten_ids: Array,
    pair_count: Array,
    alloc_pairs: int,
    n_passes: int,
    digit_bits: int,
    *,
    implicit_iota_vals: bool = False,
    return_keys: bool = True,
) -> tuple[Array, Array]:
    """Stable OneSweep LSD radix sort: 1 fused multi-pass global histogram + decoupled-lookback scatter."""
    key_u16 = tile_keys.dtype == jnp.uint16
    key_dtype = jnp.uint16 if key_u16 else jnp.uint32
    key_shift = 1 if key_u16 else 2
    radix_r = 1 << digit_bits
    block = 256
    warps = 8
    items = 8
    chunk = block * items  # 2048 pairs per partition
    chunk_shift = 11
    max_blocks = cdiv(alloc_pairs, chunk)
    sm_count = int(getattr(jax.devices()[0], "core_count", 0) or 128)
    hist_grid = min(max_blocks, max(512, 4 * sm_count))
    scatter_grid = min(max_blocks, 4 * sm_count)
    use_persistent_scatter = max_blocks > scatter_grid
    total_hist = n_passes * radix_r
    total_meta = total_hist + n_passes
    pass_stride = max_blocks * radix_r
    use_bw_v8 = _is_blackwell()
    pc_arr = jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
    stream_hint = ".L1::evict_first.L2::256B"

    # Sub-buffer byte sizes shared by packed single-SMEM OneSweep scatter variants.
    sv_bytes = chunk * 4
    wc_bytes = warps * radix_r * 2
    bo_bytes = radix_r * 2
    om_bytes = radix_r * 4

    def _make_multi_hist_fn():
        def kernel(k0_ref, pc_ref, meta_in_ref, meta_out_ref, ts_out_ref, s_gh_ref):
            del meta_in_ref

            @plgpu.inline_mgpu(
                arg_types=(
                    _REF_RO,
                    _REF_RO,
                    _REF_RW,
                    _REF_WO,
                    _REF_RW,
                ),
                return_type=(),
            )
            def _run_mhist(ctx, k0r, pcr, metar, tsr, sgh):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                i64 = ir.IntegerType.get_signless(64)
                tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
                bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)
                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                active_blocks = arith.select(
                    arith.cmpi(arith.CmpIPredicate.sgt, pc, c0_i32),
                    arith.shrui(
                        arith.addi(pc, arith.constant(i32, chunk - 1)),
                        arith.constant(i32, chunk_shift),
                    ),
                    c0_i32,
                )

                # Zero only active decoupled-lookback status slots (keeps padded allocs cheap).
                gtid = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)
                gstride = arith.constant(i32, hist_grid * block)
                n_words = arith.muli(active_blocks, arith.constant(i32, radix_r))
                zeros8 = (c0_i32,) * 8
                for p in range(n_passes):
                    p_base = arith.constant(i64, p * pass_stride)
                    if use_bw_v8 and radix_r >= 8:
                        n_vec = arith.shrui(n_words, arith.constant(i32, 3))
                        zl = scf.WhileOp([i32], [gtid])
                        zb = zl.before.blocks.append(i32)
                        with ir.InsertionPoint(zb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.slt, zb.arguments[0], n_vec),
                                [zb.arguments[0]],
                            )
                        za = zl.after.blocks.append(i32)
                        with ir.InsertionPoint(za):
                            vi = za.arguments[0]
                            off = arith.addi(
                                p_base, arith.shli(arith.extsi(i64, vi), arith.constant(i64, 3))
                            )
                            _ptx_st_global_v8_i32(zeros8, tsr, off)
                            scf.yield_([arith.addi(vi, gstride)])
                    elif radix_r >= 4:
                        n_vec = arith.shrui(n_words, arith.constant(i32, 2))
                        zl = scf.WhileOp([i32], [gtid])
                        zb = zl.before.blocks.append(i32)
                        with ir.InsertionPoint(zb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.slt, zb.arguments[0], n_vec),
                                [zb.arguments[0]],
                            )
                        za = zl.after.blocks.append(i32)
                        with ir.InsertionPoint(za):
                            vi = za.arguments[0]
                            off = arith.addi(
                                p_base, arith.shli(arith.extsi(i64, vi), arith.constant(i64, 2))
                            )
                            _ptx_st_global_v4_i32(c0_i32, c0_i32, c0_i32, c0_i32, tsr, off)
                            scf.yield_([arith.addi(vi, gstride)])
                    else:
                        zl = scf.WhileOp([i32], [gtid])
                        zb = zl.before.blocks.append(i32)
                        with ir.InsertionPoint(zb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.slt, zb.arguments[0], n_words),
                                [zb.arguments[0]],
                            )
                        za = zl.after.blocks.append(i32)
                        with ir.InsertionPoint(za):
                            vi = za.arguments[0]
                            off = arith.index_cast(idx_ty, arith.addi(p_base, arith.extsi(i64, vi)))
                            memref_d.store(c0_i32, tsr, [off])
                            scf.yield_([arith.addi(vi, gstride)])

                if_h = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, bid_i32, active_blocks))
                with ir.InsertionPoint(if_h.then_block):
                    sgh_base = _smem_base_u32(sgh)
                    if use_bw_v8 and (total_hist * 4) % 8 == 0:
                        _ptx_st_bulk_shared_zero(tid_i32, sgh_base, total_hist * 4)
                    else:
                        for w in range(cdiv(total_hist, block)):
                            pos_h = (
                                tid_i32
                                if w == 0
                                else arith.addi(tid_i32, arith.constant(i32, w * block))
                            )
                            if (w + 1) * block <= total_hist:
                                _ptx_st_shared_i32(c0_i32, _smem_addr_u32(sgh_base, pos_h, 2))
                            else:
                                if_zh = scf.IfOp(
                                    arith.cmpi(
                                        arith.CmpIPredicate.slt,
                                        pos_h,
                                        arith.constant(i32, total_hist),
                                    )
                                )
                                with ir.InsertionPoint(if_zh.then_block):
                                    _ptx_st_shared_i32(c0_i32, _smem_addr_u32(sgh_base, pos_h, 2))
                                    scf.yield_([])
                    gpu_d.barrier()

                    sgh_bases = [
                        sgh_base
                        if p == 0
                        else arith.addi(sgh_base, arith.constant(i32, p * radix_r * 4))
                        for p in range(n_passes)
                    ]
                    c_hgrid = arith.constant(i32, hist_grid)
                    bl = scf.WhileOp([i32], [bid_i32])
                    bb = bl.before.blocks.append(i32)
                    with ir.InsertionPoint(bb):
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.slt, bb.arguments[0], active_blocks),
                            [bb.arguments[0]],
                        )
                    ba = bl.after.blocks.append(i32)
                    with ir.InsertionPoint(ba):
                        blk = ba.arguments[0]
                        first = arith.muli(blk, arith.constant(i32, chunk))
                        is_full = arith.cmpi(
                            arith.CmpIPredicate.sle,
                            arith.addi(first, arith.constant(i32, chunk)),
                            pc,
                        )
                        if_full = scf.IfOp(is_full, has_else=True)
                        with ir.InsertionPoint(if_full.then_block):
                            if key_u16:
                                v4_base = arith.addi(
                                    first, arith.shli(tid_i32, arith.constant(i32, 3))
                                )
                                for sub in range(items // 8):
                                    v4_off = (
                                        v4_base
                                        if sub == 0
                                        else arith.addi(
                                            v4_base, arith.constant(i32, sub * block * 8)
                                        )
                                    )
                                    pws = _ptx_ld_global_v4_u16_as_i32(
                                        k0r, arith.extsi(i64, v4_off), cache_hint=stream_hint
                                    )
                                    for pw in pws:
                                        for p in range(n_passes):
                                            sh_lo = p * digit_bits
                                            sh_hi = 16 + sh_lo
                                            v_lo = (
                                                pw
                                                if sh_lo == 0
                                                else arith.shrui(pw, arith.constant(i32, sh_lo))
                                            )
                                            v_hi = arith.shrui(pw, arith.constant(i32, sh_hi))
                                            d_lo = arith.andi(v_lo, c_mask_i32)
                                            d_hi = arith.andi(v_hi, c_mask_i32)
                                            _ptx_red_shared_add_u32_1(
                                                _smem_addr_u32(sgh_bases[p], d_lo, 2)
                                            )
                                            _ptx_red_shared_add_u32_1(
                                                _smem_addr_u32(sgh_bases[p], d_hi, 2)
                                            )
                            elif use_bw_v8:
                                v8_base = arith.addi(
                                    first, arith.shli(tid_i32, arith.constant(i32, 3))
                                )
                                for sub in range(items // 8):
                                    v8_off = (
                                        v8_base
                                        if sub == 0
                                        else arith.addi(
                                            v8_base, arith.constant(i32, sub * block * 8)
                                        )
                                    )
                                    ks = _ptx_ld_global_v8_i32(
                                        k0r, arith.extsi(i64, v8_off), cache_hint=stream_hint
                                    )
                                    for kv in ks:
                                        for p in range(n_passes):
                                            sh_p = p * digit_bits
                                            vp = (
                                                kv
                                                if sh_p == 0
                                                else arith.shrui(kv, arith.constant(i32, sh_p))
                                            )
                                            dp = arith.andi(vp, c_mask_i32)
                                            _ptx_red_shared_add_u32_1(
                                                _smem_addr_u32(sgh_bases[p], dp, 2)
                                            )
                            else:
                                v4_base = arith.addi(
                                    first, arith.shli(tid_i32, arith.constant(i32, 2))
                                )
                                for s in range(items // 4):
                                    off_v = (
                                        v4_base
                                        if s == 0
                                        else arith.addi(v4_base, arith.constant(i32, s * block * 4))
                                    )
                                    ks = _ptx_ld_global_v4_i32(
                                        k0r, arith.extsi(i64, off_v), cache_hint=stream_hint
                                    )
                                    for kv in ks:
                                        for p in range(n_passes):
                                            sh_p = p * digit_bits
                                            vp = (
                                                kv
                                                if sh_p == 0
                                                else arith.shrui(kv, arith.constant(i32, sh_p))
                                            )
                                            dp = arith.andi(vp, c_mask_i32)
                                            _ptx_red_shared_add_u32_1(
                                                _smem_addr_u32(sgh_bases[p], dp, 2)
                                            )
                            scf.yield_([])
                        with ir.InsertionPoint(if_full.else_block):
                            for s in range(items):
                                off = arith.addi(
                                    arith.addi(first, arith.constant(i32, s * block)), tid_i32
                                )
                                if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, off, pc))
                                with ir.InsertionPoint(if_in.then_block):
                                    raw_k = memref_d.load(k0r, [arith.index_cast(idx_ty, off)])
                                    kv = arith.extui(i32, raw_k) if key_u16 else raw_k
                                    for p in range(n_passes):
                                        sh_p = p * digit_bits
                                        vp = (
                                            kv
                                            if sh_p == 0
                                            else arith.shrui(kv, arith.constant(i32, sh_p))
                                        )
                                        dp = arith.andi(vp, c_mask_i32)
                                        _ptx_red_shared_add_u32_1(
                                            _smem_addr_u32(sgh_bases[p], dp, 2)
                                        )
                                    scf.yield_([])
                            scf.yield_([])
                        scf.yield_([arith.addi(blk, c_hgrid)])
                    gpu_d.barrier()

                    for w in range(cdiv(total_hist, block)):
                        pos_h = (
                            tid_i32
                            if w == 0
                            else arith.addi(tid_i32, arith.constant(i32, w * block))
                        )

                        def _emit_flush(ph: ir.Value) -> None:
                            cnt = _ptx_ld_shared_i32(_smem_addr_u32(sgh_base, ph, 2))
                            if_nz = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, cnt, c0_i32))
                            with ir.InsertionPoint(if_nz.then_block):
                                _ptx_red_global_add_u32(cnt, metar, arith.extsi(i64, ph))
                                scf.yield_([])

                        if (w + 1) * block <= total_hist:
                            _emit_flush(pos_h)
                        else:
                            if_fh = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, pos_h, arith.constant(i32, total_hist)
                                )
                            )
                            with ir.InsertionPoint(if_fh.then_block):
                                _emit_flush(pos_h)
                                scf.yield_([])
                    scf.yield_([])

            _run_mhist(k0_ref, pc_ref, meta_out_ref, ts_out_ref, s_gh_ref)

        return mgpu_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((total_meta,), jnp.int32),
                jax.ShapeDtypeStruct((n_passes * pass_stride,), jnp.int32),
            ),
            grid=(hist_grid,),
            input_output_aliases={2: 0},
            uninit_outputs=True,
            scratch_types=(plgpu.SMEM((total_hist,), jnp.int32),),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )

    def _make_os_scatter_fn(
        *,
        is_iota_pass: bool,
        write_keys: bool,
        const_pass: int | None,
    ):
        # Single packed SMEM buffer: shrinks u32 R=256 from 25.6 KB -> 22.9 KB (4 CTAs/SM = 66.7% occ)
        # and replaces 7 SMEM base regs with 1 base + PTX immediate byte offsets.
        sk_u16 = key_u16 or (not write_keys)
        sk_shift = 1 if sk_u16 else 2
        sk_bytes = chunk * (2 if sk_u16 else 4)
        l_off_sk = 0
        l_off_sv = l_off_sk + sk_bytes
        l_off_wc = l_off_sv + sv_bytes
        l_off_bo = l_off_wc + wc_bytes
        l_off_om = l_off_bo + bo_bytes
        l_off_scan = l_off_om + om_bytes
        l_off_part = l_off_scan + 2 * warps * 4
        l_off_mbar = (
            cdiv(l_off_part + 4, 8) * 8
        )  # 8-byte aligned mbarrier inside single packed SMEM
        l_smem_u32 = cdiv(l_off_mbar + 16, 16) * 4

        # Build exact minimal argument layout & aliases (zero runtime pointer muxing!).
        out_shapes_list: list[jax.ShapeDtypeStruct] = []
        aliases: dict[int, int] = {}
        in_idx = 1  # 0 = k_src
        if not is_iota_pass:
            in_idx += 1  # v_src
        out_idx = 0
        if write_keys:
            aliases[in_idx] = out_idx
            out_shapes_list.append(jax.ShapeDtypeStruct((alloc_pairs,), key_dtype))
            in_idx += 1
            out_idx += 1
        aliases[in_idx] = out_idx
        out_shapes_list.append(jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32))
        in_idx += 1
        out_idx += 1
        aliases[in_idx] = out_idx
        out_shapes_list.append(jax.ShapeDtypeStruct((total_meta,), jnp.int32))
        in_idx += 1
        out_idx += 1
        aliases[in_idx] = out_idx
        out_shapes_list.append(jax.ShapeDtypeStruct((n_passes * pass_stride,), jnp.int32))
        in_idx += 1
        out_idx += 1
        n_in = in_idx + (1 if const_pass is not None else 2)  # + pc_ref [, p_ref]
        n_out = out_idx

        def kernel(*all_refs):
            in_refs = all_refs[:n_in]
            out_refs = all_refs[n_in : n_in + n_out]
            s_buf_ref = all_refs[n_in + n_out]

            cur_in = 0
            k_src_ref = in_refs[cur_in]
            cur_in += 1
            v_src_ref = None
            if not is_iota_pass:
                v_src_ref = in_refs[cur_in]
                cur_in += 1
            # Skip aliased inputs (read/write through out_refs).
            cur_in += n_out
            pc_r = in_refs[cur_in]
            p_r = None if const_pass is not None else in_refs[cur_in + 1]

            cur_out = 0
            k_dst_ref = None
            if write_keys:
                k_dst_ref = out_refs[cur_out]
                cur_out += 1
            v_dst_ref = out_refs[cur_out]
            meta_ref = out_refs[cur_out + 1]
            ts_ref = out_refs[cur_out + 2]

            mgpu_args = [k_src_ref]
            mgpu_types = [_REF_RO]
            if v_src_ref is not None:
                mgpu_args.append(v_src_ref)
                mgpu_types.append(_REF_RO)
            if k_dst_ref is not None:
                mgpu_args.append(k_dst_ref)
                mgpu_types.append(_REF_WO)
            mgpu_args.extend([v_dst_ref, meta_ref, ts_ref, pc_r])
            mgpu_types.extend([_REF_WO, _REF_RW, _REF_RW, _REF_RO])
            if p_r is not None:
                mgpu_args.append(p_r)
                mgpu_types.append(_REF_RO)
            mgpu_args.append(s_buf_ref)
            mgpu_types.append(_REF_RW)

            @plgpu.inline_mgpu(arg_types=tuple(mgpu_types), return_type=())
            def _run_os_scatter(ctx, *ir_args):
                del ctx
                ai = 0
                kr = ir_args[ai]
                ai += 1
                vr = None
                if not is_iota_pass:
                    vr = ir_args[ai]
                    ai += 1
                kout = None
                if write_keys:
                    kout = ir_args[ai]
                    ai += 1
                vout = ir_args[ai]
                metar = ir_args[ai + 1]
                tsr = ir_args[ai + 2]
                pcr = ir_args[ai + 3]
                ai += 4
                pr = None
                if const_pass is None:
                    pr = ir_args[ai]
                    ai += 1
                sbuf = ir_args[ai]

                idx_ty = ir.IndexType.get()
                i1 = ir.IntegerType.get_signless(1)
                i16 = ir.IntegerType.get_signless(16)
                i32 = ir.IntegerType.get_signless(32)
                i64 = ir.IntegerType.get_signless(64)
                tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
                bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c1_i32 = arith.constant(i32, 1)
                c16_i32 = arith.constant(i32, 16)
                c_neg1 = arith.constant(i32, -1)
                c_ffff = arith.constant(i32, 0xFFFF)
                c_rad_i32 = arith.constant(i32, radix_r)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)

                if const_pass is not None:
                    p_val = arith.constant(i32, const_pass)
                    const_shift = const_pass * digit_bits
                    c_shift = arith.constant(i32, const_shift)
                else:
                    assert pr is not None
                    p_val = memref_d.load(pr, [c0_idx])
                    const_shift = None
                    c_shift = arith.muli(p_val, arith.constant(i32, digit_bits))

                warp_rad_i32 = arith.muli(warp_i32, c_rad_i32)
                in_rad = (
                    None
                    if radix_r == block
                    else arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_rad_i32)
                )

                smem_base = _smem_base_u32(sbuf)
                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                active_blocks = arith.select(
                    arith.cmpi(arith.CmpIPredicate.sgt, pc, c0_i32),
                    arith.shrui(
                        arith.addi(pc, arith.constant(i32, chunk - 1)),
                        arith.constant(i32, chunk_shift),
                    ),
                    c0_i32,
                )
                if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, bid_i32, active_blocks))
                with ir.InsertionPoint(if_cta.then_block):
                    # Dynamic partition ticket in SM residency order guarantees deadlock-free lookback.
                    tc_off = (
                        arith.constant(i64, total_hist + const_pass)
                        if const_pass is not None
                        else arith.extsi(i64, arith.addi(arith.constant(i32, total_hist), p_val))
                    )
                    if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                    with ir.InsertionPoint(if_t0.then_block):
                        pid_0 = _ptx_atom_global_add_u32(metar, tc_off, c1_i32)
                        _ptx_st_shared_i32(pid_0, smem_base, byte_off=l_off_part)
                        scf.yield_([])
                    gpu_d.barrier()
                    init_part = _ptx_ld_shared_i32(smem_base, byte_off=l_off_part)

                    if use_persistent_scatter:
                        p_loop = scf.WhileOp([i32], [init_part])
                        p_before = p_loop.before.blocks.append(i32)
                        with ir.InsertionPoint(p_before):
                            scf.condition(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, p_before.arguments[0], active_blocks
                                ),
                                [p_before.arguments[0]],
                            )
                        p_after = p_loop.after.blocks.append(i32)
                        part_ctx = ir.InsertionPoint(p_after)
                        part_ctx.__enter__()
                        part_i32 = p_after.arguments[0]
                    else:
                        part_ctx = None
                        part_i32 = init_part

                    first = arith.muli(part_i32, arith.constant(i32, chunk))
                    is_full = arith.cmpi(
                        arith.CmpIPredicate.sle,
                        arith.addi(first, arith.constant(i32, chunk)),
                        pc,
                    )

                    # 1. Zero s_wc in parallel with 1D TMA bulk-loading all 2048 keys into s_sv
                    #    (free during Steps 1-5A -> zero GMEM stalls inside match.any loop!).
                    def _zero_swc() -> None:
                        if use_bw_v8 and wc_bytes % 8 == 0:
                            _ptx_st_bulk_shared_zero(
                                tid_i32,
                                arith.addi(smem_base, arith.constant(i32, l_off_wc)),
                                wc_bytes,
                            )
                        else:
                            n_wc_u32 = (warps * radix_r) // 2
                            for w in range(cdiv(n_wc_u32, block)):
                                pos_u32 = (
                                    tid_i32
                                    if w == 0
                                    else arith.addi(tid_i32, arith.constant(i32, w * block))
                                )
                                if (w + 1) * block <= n_wc_u32:
                                    _ptx_st_shared_i32(
                                        c0_i32,
                                        _smem_addr_u32(smem_base, pos_u32, 2),
                                        byte_off=l_off_wc,
                                    )
                                else:
                                    if_zw = scf.IfOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.slt,
                                            pos_u32,
                                            arith.constant(i32, n_wc_u32),
                                        )
                                    )
                                    with ir.InsertionPoint(if_zw.then_block):
                                        _ptx_st_shared_i32(
                                            c0_i32,
                                            _smem_addr_u32(smem_base, pos_u32, 2),
                                            byte_off=l_off_wc,
                                        )
                                        scf.yield_([])

                    mbar_u32 = arith.addi(smem_base, arith.constant(i32, l_off_mbar))
                    ssv_base_u32 = arith.addi(smem_base, arith.constant(i32, l_off_sv))
                    if_full_tma = scf.IfOp(is_full, has_else=True)
                    with ir.InsertionPoint(if_full_tma.then_block):
                        _ptx_tma_1d_load_2buf(
                            tid_i32,
                            mbar_u32,
                            ssv_base_u32,
                            kr,
                            arith.extsi(i64, first),
                            chunk * (2 if key_u16 else 4),
                            i16 if key_u16 else i32,
                        )
                        _zero_swc()
                        gpu_d.barrier()
                        _ptx_mbar_wait_parity(mbar_u32, 0)
                        scf.yield_([])
                    with ir.InsertionPoint(if_full_tma.else_block):
                        _zero_swc()
                        c_blk_ld = arith.constant(i32, block)
                        size_ld = arith.subi(pc, first)
                        ld_loop = scf.WhileOp([i32], [tid_i32])
                        ldb = ld_loop.before.blocks.append(i32)
                        with ir.InsertionPoint(ldb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.slt, ldb.arguments[0], size_ld),
                                [ldb.arguments[0]],
                            )
                        lda = ld_loop.after.blocks.append(i32)
                        with ir.InsertionPoint(lda):
                            loc_s = lda.arguments[0]
                            g_s = arith.addi(first, loc_s)
                            rk_s = memref_d.load(kr, [arith.index_cast(idx_ty, g_s)])
                            sk_a = _smem_addr_u32(smem_base, loc_s, key_shift)
                            if key_u16:
                                _ptx_st_shared_u16_from_i32(
                                    arith.extui(i32, rk_s), sk_a, byte_off=l_off_sv
                                )
                            else:
                                _ptx_st_shared_i32(rk_s, sk_a, byte_off=l_off_sv)
                            scf.yield_([arith.addi(loc_s, c_blk_ld)])
                        gpu_d.barrier()
                        scf.yield_([])

                    # 2. Rolled r=0..7 warp multisplit ranking reading keys from TMA-populated s_sv.
                    warp_loc_lane = arith.addi(
                        arith.muli(warp_i32, arith.constant(i32, items * 32)), lane_i32
                    )
                    warp_g_lane = arith.addi(first, warp_loc_lane)
                    below = _ptx_lanemask_lt()
                    swc_warp_base = _smem_addr_u32(smem_base, warp_rad_i32, 1)
                    c8_i32 = arith.constant(i32, 8)
                    c24_i32 = arith.constant(i32, 24)
                    c32_i32 = arith.constant(i32, 32)
                    c_items_i32 = _inline_ptx(
                        "mov.b32 $0, $1;",
                        arith.constant(i32, items),
                        result_types=i32,
                        has_side_effects=False,
                    )

                    def _dig_from_key(kv_v: ir.Value) -> ir.Value:
                        if const_shift == 0:
                            return arith.andi(kv_v, c_mask_i32)
                        return arith.andi(arith.shrui(kv_v, c_shift), c_mask_i32)

                    r_loop = scf.WhileOp([i32, i32, i32], [c0_i32, c0_i32, c0_i32])
                    rb = r_loop.before.blocks.append(i32, i32, i32)
                    with ir.InsertionPoint(rb):
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.slt, rb.arguments[0], c_items_i32),
                            list(rb.arguments),
                        )
                    ra = r_loop.after.blocks.append(i32, i32, i32)
                    with ir.InsertionPoint(ra):
                        r_i, rk0, rk1 = ra.arguments
                        r_off = arith.shli(r_i, arith.constant(i32, 5))  # r * 32
                        i_r = arith.addi(warp_g_lane, r_off)
                        w_loc = arith.addi(warp_loc_lane, r_off)
                        dig_ok = arith.cmpi(arith.CmpIPredicate.slt, i_r, pc)
                        if_ldk = scf.IfOp(dig_ok, [i32], has_else=True)
                        with ir.InsertionPoint(if_ldk.then_block):
                            kv_a = _smem_addr_u32(smem_base, w_loc, key_shift)
                            kv_v = (
                                _ptx_ld_shared_u16_as_i32(kv_a, byte_off=l_off_sv)
                                if key_u16
                                else _ptx_ld_shared_i32(kv_a, byte_off=l_off_sv)
                            )
                            scf.yield_([_dig_from_key(kv_v)])
                        with ir.InsertionPoint(if_ldk.else_block):
                            scf.yield_([c_neg1])
                        dig_r = if_ldk.results[0]

                        peers = _inline_ptx(
                            "match.any.sync.b32 $0, $1, 0xffffffff;",
                            dig_r,
                            result_types=i32,
                            has_side_effects=True,
                            convergent=True,
                        )
                        lt_mask = arith.andi(peers, below)
                        wc_addr = _smem_addr_u32(swc_warp_base, dig_r, 1)
                        if_rk = scf.IfOp(dig_ok, [i32, i32], has_else=True)
                        with ir.InsertionPoint(if_rk.then_block):
                            lt_cnt = _ptx_popc(lt_mask)
                            wc_cur = _ptx_ld_shared_u16_as_i32(wc_addr, byte_off=l_off_wc)
                            scf.yield_([wc_cur, arith.addi(wc_cur, lt_cnt)])
                        with ir.InsertionPoint(if_rk.else_block):
                            scf.yield_([c0_i32, c0_i32])
                        wc_cur_r, rank_r = if_rk.results[0], if_rk.results[1]
                        _warp_barrier()

                        is_leader = arith.andi(
                            dig_ok, arith.cmpi(arith.CmpIPredicate.eq, lt_mask, c0_i32)
                        )
                        if_up = scf.IfOp(is_leader)
                        with ir.InsertionPoint(if_up.then_block):
                            new_wc = arith.addi(wc_cur_r, _ptx_popc(peers))
                            _ptx_st_shared_u16_from_i32(new_wc, wc_addr, byte_off=l_off_wc)
                            scf.yield_([])
                        _warp_barrier()

                        # Push 8-bit rank_r into MSB of 64-bit shift register (rk1:rk0).
                        nxt_rk0 = arith.ori(arith.shrui(rk0, c8_i32), arith.shli(rk1, c24_i32))
                        nxt_rk1 = arith.ori(arith.shrui(rk1, c8_i32), arith.shli(rank_r, c24_i32))
                        scf.yield_([arith.addi(r_i, c1_i32), nxt_rk0, nxt_rk1])
                    rk0_fin, rk1_fin = r_loop.results[1], r_loop.results[2]
                    gpu_d.barrier()

                    # 3. Sum per-warp counts & publish local aggregate (or inclusive for part 0)
                    #    early so subsequent partitions can poll while we run the dual scan.
                    smem_tid_u16 = _smem_addr_u32(smem_base, tid_i32, 1)
                    smem_tid_u32 = _smem_addr_u32(smem_base, tid_i32, 2)
                    gh_base_i32 = (
                        arith.constant(i32, const_pass * radix_r)
                        if const_pass is not None
                        else arith.muli(p_val, c_rad_i32)
                    )
                    c_flag_agg = arith.constant(i32, 0x40000000)
                    c_flag_inc = arith.constant(i32, -0x80000000)
                    c_payload_mask = arith.constant(i32, 0x3FFFFFFF)
                    c2_i32 = arith.constant(i32, 2)
                    c30_i32 = arith.constant(i32, 30)
                    is_part0 = arith.cmpi(arith.CmpIPredicate.eq, part_i32, c0_i32)
                    pass_ts_base = (
                        arith.constant(i64, const_pass * pass_stride)
                        if const_pass is not None
                        else arith.muli(arith.extsi(i64, p_val), arith.constant(i64, pass_stride))
                    )
                    row_stride_i64 = arith.constant(i64, radix_r)
                    my_ts_off = arith.addi(
                        pass_ts_base,
                        arith.addi(
                            arith.muli(arith.extsi(i64, part_i32), row_stride_i64),
                            arith.extsi(i64, tid_i32),
                        ),
                    )
                    pub_tag = arith.select(is_part0, c_flag_inc, c_flag_agg)

                    def _sum_and_publish() -> tuple[ir.Value, ir.Value]:
                        w_step = arith.constant(i32, radix_r * 2)
                        w_end = arith.addi(smem_tid_u16, arith.constant(i32, warps * radix_r * 2))
                        w_loop = scf.WhileOp([i32, i32], [smem_tid_u16, c0_i32])
                        wb = w_loop.before.blocks.append(i32, i32)
                        with ir.InsertionPoint(wb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.ne, wb.arguments[0], w_end),
                                list(wb.arguments),
                            )
                        wa = w_loop.after.blocks.append(i32, i32)
                        with ir.InsertionPoint(wa):
                            w_addr, tot_w = wa.arguments
                            p_w = _ptx_ld_shared_u16_as_i32(w_addr, byte_off=l_off_wc)
                            _ptx_st_shared_u16_from_i32(tot_w, w_addr, byte_off=l_off_wc)
                            scf.yield_([arith.addi(w_addr, w_step), arith.addi(tot_w, p_w)])
                        tot_w = w_loop.results[1]
                        _ptx_st_global_relaxed_u32(arith.ori(pub_tag, tot_w), tsr, my_ts_off)
                        dt_v = memref_d.load(
                            metar, [arith.index_cast(idx_ty, arith.addi(gh_base_i32, tid_i32))]
                        )
                        return tot_w, dt_v

                    if in_rad is not None:
                        if_tot = scf.IfOp(in_rad, [i32, i32], has_else=True)
                        with ir.InsertionPoint(if_tot.then_block):
                            scf.yield_(list(_sum_and_publish()))
                        with ir.InsertionPoint(if_tot.else_block):
                            scf.yield_([c0_i32, c0_i32])
                        val_blk, val_dt = if_tot.results[0], if_tot.results[1]
                    else:
                        val_blk, val_dt = _sum_and_publish()

                    # 4. Dual exclusive scan + decoupled lookback -> s_bo & s_om.
                    pref_b, pref_o = _mlir_dual_exclusive_scan_256_u32(
                        val_blk, val_dt, smem_base, lane_i32, warp_i32, byte_off=l_off_scan
                    )

                    def _lookback_and_store() -> None:
                        _ptx_st_shared_u16_from_i32(pref_b, smem_tid_u16, byte_off=l_off_bo)
                        if_p0 = scf.IfOp(is_part0, [i32], has_else=True)
                        with ir.InsertionPoint(if_p0.then_block):
                            scf.yield_([c0_i32])
                        with ir.InsertionPoint(if_p0.else_block):
                            init_lb_off = arith.subi(my_ts_off, row_stride_i64)
                            lb_loop = scf.WhileOp(
                                [i1, i64, i32], [arith.constant(i1, 1), init_lb_off, c0_i32]
                            )
                            lb_before = lb_loop.before.blocks.append(i1, i64, i32)
                            with ir.InsertionPoint(lb_before):
                                scf.condition(lb_before.arguments[0], list(lb_before.arguments))
                            lb_after = lb_loop.after.blocks.append(i1, i64, i32)
                            with ir.InsertionPoint(lb_after):
                                _, cur_lb_off, cur_excl = lb_after.arguments
                                word = _ptx_ld_global_relaxed_u32(tsr, cur_lb_off)
                                flag = arith.shrui(word, c30_i32)
                                payload = arith.andi(word, c_payload_mask)
                                is_ready = arith.cmpi(arith.CmpIPredicate.ne, flag, c0_i32)
                                is_inc = arith.cmpi(arith.CmpIPredicate.eq, flag, c2_i32)
                                next_excl = arith.select(
                                    is_ready, arith.addi(cur_excl, payload), cur_excl
                                )
                                next_lb_off = arith.select(
                                    is_ready, arith.subi(cur_lb_off, row_stride_i64), cur_lb_off
                                )
                                cont = arith.xori(is_inc, arith.constant(i1, 1))
                                scf.yield_([cont, next_lb_off, next_excl])
                            excl_v = lb_loop.results[2]
                            _ptx_st_global_relaxed_u32(
                                arith.ori(c_flag_inc, arith.addi(excl_v, val_blk)), tsr, my_ts_off
                            )
                            scf.yield_([excl_v])
                        om_val = arith.subi(arith.addi(pref_o, if_p0.results[0]), pref_b)
                        _ptx_st_shared_i32(om_val, smem_tid_u32, byte_off=l_off_om)

                    if in_rad is not None:
                        if_so = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_so.then_block):
                            _lookback_and_store()
                            scf.yield_([])
                    else:
                        _lookback_and_store()
                    gpu_d.barrier()

                    # 5A. Rolled r=0..7: read cached keys from s_sv, pop ranks from (rk1:rk0),
                    #     stage sorted keys to s_sk[slot], push 11-bit slots into (sl3:sl2:sl1:sl0).
                    c_ff_i32 = arith.constant(i32, 0xFF)
                    s5a_loop = scf.WhileOp(
                        [i32, i32, i32, i32, i32, i32, i32],
                        [c0_i32, rk0_fin, rk1_fin, c0_i32, c0_i32, c0_i32, c0_i32],
                    )
                    s5ab = s5a_loop.before.blocks.append(i32, i32, i32, i32, i32, i32, i32)
                    with ir.InsertionPoint(s5ab):
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.slt, s5ab.arguments[0], c_items_i32),
                            list(s5ab.arguments),
                        )
                    s5aa = s5a_loop.after.blocks.append(i32, i32, i32, i32, i32, i32, i32)
                    with ir.InsertionPoint(s5aa):
                        r_i, rk0, rk1, sl0, sl1, sl2, sl3 = s5aa.arguments
                        r_off = arith.shli(r_i, arith.constant(i32, 5))
                        i_r = arith.addi(warp_g_lane, r_off)
                        w_loc = arith.addi(warp_loc_lane, r_off)
                        rk_r = arith.andi(rk0, c_ff_i32)
                        if_st_k = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, i_r, pc), [i32], has_else=True
                        )
                        with ir.InsertionPoint(if_st_k.then_block):
                            kv_a = _smem_addr_u32(smem_base, w_loc, key_shift)
                            kv_v = (
                                _ptx_ld_shared_u16_as_i32(kv_a, byte_off=l_off_sv)
                                if key_u16
                                else _ptx_ld_shared_i32(kv_a, byte_off=l_off_sv)
                            )
                            dig_r = _dig_from_key(kv_v)
                            slot = arith.addi(
                                arith.addi(
                                    _ptx_ld_shared_u16_as_i32(
                                        _smem_addr_u32(smem_base, dig_r, 1), byte_off=l_off_bo
                                    ),
                                    _ptx_ld_shared_u16_as_i32(
                                        _smem_addr_u32(swc_warp_base, dig_r, 1), byte_off=l_off_wc
                                    ),
                                ),
                                rk_r,
                            )
                            sk_a = _smem_addr_u32(smem_base, slot, sk_shift)
                            st_val = kv_v if write_keys else dig_r
                            if sk_u16:
                                _ptx_st_shared_u16_from_i32(st_val, sk_a, byte_off=l_off_sk)
                            else:
                                _ptx_st_shared_i32(st_val, sk_a, byte_off=l_off_sk)
                            scf.yield_([slot])
                        with ir.InsertionPoint(if_st_k.else_block):
                            scf.yield_([c0_i32])
                        slot_r = if_st_k.results[0]
                        nxt_rk0 = arith.ori(arith.shrui(rk0, c8_i32), arith.shli(rk1, c24_i32))
                        nxt_rk1 = arith.shrui(rk1, c8_i32)
                        nxt_sl0 = arith.ori(arith.shrui(sl0, c16_i32), arith.shli(sl1, c16_i32))
                        nxt_sl1 = arith.ori(arith.shrui(sl1, c16_i32), arith.shli(sl2, c16_i32))
                        nxt_sl2 = arith.ori(arith.shrui(sl2, c16_i32), arith.shli(sl3, c16_i32))
                        nxt_sl3 = arith.ori(arith.shrui(sl3, c16_i32), arith.shli(slot_r, c16_i32))
                        scf.yield_(
                            [
                                arith.addi(r_i, c1_i32),
                                nxt_rk0,
                                nxt_rk1,
                                nxt_sl0,
                                nxt_sl1,
                                nxt_sl2,
                                nxt_sl3,
                            ]
                        )
                    sl0_f, sl1_f, sl2_f, sl3_f = s5a_loop.results[3:7]
                    gpu_d.barrier()  # s_sv reads complete; safe to write sorted values into s_sv.

                    # 5B. Stage sorted values into s_sv (4-wide parallel LDG.E on full partitions!).
                    if is_iota_pass:
                        i_end = arith.minsi(
                            arith.addi(warp_g_lane, arith.constant(i32, items * 32)), pc
                        )
                        s5b_loop = scf.WhileOp(
                            [i32, i32, i32, i32, i32],
                            [warp_g_lane, sl0_f, sl1_f, sl2_f, sl3_f],
                        )
                        s5bb = s5b_loop.before.blocks.append(i32, i32, i32, i32, i32)
                        with ir.InsertionPoint(s5bb):
                            scf.condition(
                                arith.cmpi(arith.CmpIPredicate.slt, s5bb.arguments[0], i_end),
                                list(s5bb.arguments),
                            )
                        s5ba = s5b_loop.after.blocks.append(i32, i32, i32, i32, i32)
                        with ir.InsertionPoint(s5ba):
                            i_r, sl0, sl1, sl2, sl3 = s5ba.arguments
                            sl_r = arith.andi(sl0, c_ffff)
                            _ptx_st_shared_i32(
                                i_r,
                                _smem_addr_u32(smem_base, sl_r, 2),
                                byte_off=l_off_sv,
                            )
                            nxt_sl0 = arith.ori(arith.shrui(sl0, c16_i32), arith.shli(sl1, c16_i32))
                            nxt_sl1 = arith.ori(arith.shrui(sl1, c16_i32), arith.shli(sl2, c16_i32))
                            nxt_sl2 = arith.ori(arith.shrui(sl2, c16_i32), arith.shli(sl3, c16_i32))
                            nxt_sl3 = arith.shrui(sl3, c16_i32)
                            scf.yield_(
                                [arith.addi(i_r, c32_i32), nxt_sl0, nxt_sl1, nxt_sl2, nxt_sl3]
                            )
                    else:
                        assert vr is not None
                        if_full_v = scf.IfOp(is_full, has_else=True)
                        with ir.InsertionPoint(if_full_v.then_block):
                            c2_rt = _inline_ptx(
                                "mov.b32 $0, $1;",
                                arith.constant(i32, 2),
                                result_types=i32,
                                has_side_effects=False,
                            )
                            c128_i32 = arith.constant(i32, 128)
                            h_loop = scf.WhileOp(
                                [i32, i32, i32, i32, i32, i32],
                                [c0_i32, warp_g_lane, sl0_f, sl1_f, sl2_f, sl3_f],
                            )
                            hb = h_loop.before.blocks.append(i32, i32, i32, i32, i32, i32)
                            with ir.InsertionPoint(hb):
                                scf.condition(
                                    arith.cmpi(arith.CmpIPredicate.slt, hb.arguments[0], c2_rt),
                                    list(hb.arguments),
                                )
                            ha = h_loop.after.blocks.append(i32, i32, i32, i32, i32, i32)
                            with ir.InsertionPoint(ha):
                                hi, ibase, s0, s1, s2, s3 = ha.arguments
                                v0 = memref_d.load(vr, [arith.index_cast(idx_ty, ibase)])
                                v1 = memref_d.load(
                                    vr, [arith.index_cast(idx_ty, arith.addi(ibase, c32_i32))]
                                )
                                v2 = memref_d.load(
                                    vr,
                                    [
                                        arith.index_cast(
                                            idx_ty, arith.addi(ibase, arith.constant(i32, 64))
                                        )
                                    ],
                                )
                                v3 = memref_d.load(
                                    vr,
                                    [
                                        arith.index_cast(
                                            idx_ty, arith.addi(ibase, arith.constant(i32, 96))
                                        )
                                    ],
                                )
                                _ptx_st_shared_i32(
                                    v0,
                                    _smem_addr_u32(smem_base, arith.andi(s0, c_ffff), 2),
                                    byte_off=l_off_sv,
                                )
                                _ptx_st_shared_i32(
                                    v1,
                                    _smem_addr_u32(smem_base, arith.shrui(s0, c16_i32), 2),
                                    byte_off=l_off_sv,
                                )
                                _ptx_st_shared_i32(
                                    v2,
                                    _smem_addr_u32(smem_base, arith.andi(s1, c_ffff), 2),
                                    byte_off=l_off_sv,
                                )
                                _ptx_st_shared_i32(
                                    v3,
                                    _smem_addr_u32(smem_base, arith.shrui(s1, c16_i32), 2),
                                    byte_off=l_off_sv,
                                )
                                scf.yield_(
                                    [
                                        arith.addi(hi, c1_i32),
                                        arith.addi(ibase, c128_i32),
                                        s2,
                                        s3,
                                        c0_i32,
                                        c0_i32,
                                    ]
                                )
                            scf.yield_([])
                        with ir.InsertionPoint(if_full_v.else_block):
                            i_end = arith.minsi(
                                arith.addi(warp_g_lane, arith.constant(i32, items * 32)), pc
                            )
                            s5b_loop = scf.WhileOp(
                                [i32, i32, i32, i32, i32],
                                [warp_g_lane, sl0_f, sl1_f, sl2_f, sl3_f],
                            )
                            s5bb = s5b_loop.before.blocks.append(i32, i32, i32, i32, i32)
                            with ir.InsertionPoint(s5bb):
                                scf.condition(
                                    arith.cmpi(arith.CmpIPredicate.slt, s5bb.arguments[0], i_end),
                                    list(s5bb.arguments),
                                )
                            s5ba = s5b_loop.after.blocks.append(i32, i32, i32, i32, i32)
                            with ir.InsertionPoint(s5ba):
                                i_r, sl0, sl1, sl2, sl3 = s5ba.arguments
                                sl_r = arith.andi(sl0, c_ffff)
                                val_r = memref_d.load(vr, [arith.index_cast(idx_ty, i_r)])
                                _ptx_st_shared_i32(
                                    val_r,
                                    _smem_addr_u32(smem_base, sl_r, 2),
                                    byte_off=l_off_sv,
                                )
                                nxt_sl0 = arith.ori(
                                    arith.shrui(sl0, c16_i32), arith.shli(sl1, c16_i32)
                                )
                                nxt_sl1 = arith.ori(
                                    arith.shrui(sl1, c16_i32), arith.shli(sl2, c16_i32)
                                )
                                nxt_sl2 = arith.ori(
                                    arith.shrui(sl2, c16_i32), arith.shli(sl3, c16_i32)
                                )
                                nxt_sl3 = arith.shrui(sl3, c16_i32)
                                scf.yield_(
                                    [arith.addi(i_r, c32_i32), nxt_sl0, nxt_sl1, nxt_sl2, nxt_sl3]
                                )
                            scf.yield_([])
                    gpu_d.barrier()

                    # 6. Coalesced GMEM scatter (rolled loop eliminates 7 hoisted slot regs).
                    size = arith.minsi(arith.subi(pc, first), arith.constant(i32, chunk))
                    c_blk = arith.constant(i32, block)
                    s6_loop = scf.WhileOp([i32], [tid_i32])
                    s6_b = s6_loop.before.blocks.append(i32)
                    with ir.InsertionPoint(s6_b):
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.slt, s6_b.arguments[0], size),
                            [s6_b.arguments[0]],
                        )
                    s6_a = s6_loop.after.blocks.append(i32)
                    with ir.InsertionPoint(s6_a):
                        slot = s6_a.arguments[0]
                        sk_a = _smem_addr_u32(smem_base, slot, sk_shift)
                        sv_a = _smem_addr_u32(smem_base, slot, 2)
                        key_v = (
                            _ptx_ld_shared_u16_as_i32(sk_a, byte_off=l_off_sk)
                            if sk_u16
                            else _ptx_ld_shared_i32(sk_a, byte_off=l_off_sk)
                        )
                        val_v = _ptx_ld_shared_i32(sv_a, byte_off=l_off_sv)
                        if not write_keys:
                            dig_w = key_v
                        elif const_shift == 0:
                            dig_w = arith.andi(key_v, c_mask_i32)
                        else:
                            dig_w = arith.andi(arith.shrui(key_v, c_shift), c_mask_i32)
                        pos = arith.addi(
                            _ptx_ld_shared_i32(
                                _smem_addr_u32(smem_base, dig_w, 2), byte_off=l_off_om
                            ),
                            slot,
                        )
                        pos_idx = arith.index_cast(idx_ty, pos)
                        if write_keys:
                            assert kout is not None
                            memref_d.store(
                                arith.trunci(i16, key_v) if key_u16 else key_v,
                                kout,
                                [pos_idx],
                            )
                        memref_d.store(val_v, vout, [pos_idx])
                        scf.yield_([arith.addi(slot, c_blk)])

                    if part_ctx is not None:
                        if_t0n = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                        with ir.InsertionPoint(if_t0n.then_block):
                            if_inv = scf.IfOp(is_full)
                            with ir.InsertionPoint(if_inv.then_block):
                                _inline_ptx(
                                    "mbarrier.inval.shared::cta.b64 [$0];",
                                    mbar_u32,
                                    has_side_effects=True,
                                )
                                scf.yield_([])
                            pid_nxt = _ptx_atom_global_add_u32(metar, tc_off, c1_i32)
                            _ptx_st_shared_i32(pid_nxt, smem_base, byte_off=l_off_part)
                            scf.yield_([])
                        gpu_d.barrier()
                        scf.yield_([_ptx_ld_shared_i32(smem_base, byte_off=l_off_part)])
                        part_ctx.__exit__(None, None, None)
                    scf.yield_([])

            _run_os_scatter(*mgpu_args)

        return mgpu_call(
            kernel,
            out_shape=tuple(out_shapes_list),
            grid=(scatter_grid,),
            input_output_aliases=aliases,
            uninit_outputs=True,
            scratch_types=(plgpu.SMEM((l_smem_u32,), jnp.int32),),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )

    mhist_fn = _make_multi_hist_fn()
    scatter_cache: dict[tuple[bool, bool, int | None], object] = {}

    def _get_scatter(is_iota_pass: bool, write_keys: bool, const_pass: int | None):
        key = (is_iota_pass, write_keys, const_pass)
        fn = scatter_cache.get(key)
        if fn is None:
            fn = _make_os_scatter_fn(
                is_iota_pass=is_iota_pass,
                write_keys=write_keys,
                const_pass=const_pass,
            )
            scatter_cache[key] = fn
        return fn

    meta_init = jnp.zeros((total_meta,), jnp.int32)
    meta, ts = mhist_fn(tile_keys, pc_arr, meta_init)

    k_cur, v_cur = tile_keys, flatten_ids
    k_alt = jax.lax.empty((alloc_pairs,), key_dtype)
    v_alt = jax.lax.empty((alloc_pairs,), jnp.int32)

    # Unroll across the small fixed pass count (1..4) so XLA emits a single CUDA Graph
    # for the entire step with zero per-pass while-loop D2H syncs and zero buffer copies.
    for p in range(n_passes):
        is_iota = implicit_iota_vals and (p == 0)
        write_k = return_keys or (p < n_passes - 1)
        const_p = p if (is_iota or not write_k) else None
        sfn = _get_scatter(is_iota, write_k, const_p)
        call_args: list[Array] = [k_cur]
        if not is_iota:
            call_args.append(v_cur)
        if write_k:
            call_args.append(k_alt)
        call_args.extend([v_alt, meta, ts, pc_arr])
        if const_p is None:
            call_args.append(jnp.asarray(p, dtype=jnp.int32).reshape(1))
        out = sfn(*call_args)
        out = vary_like(out, *call_args)
        if write_k:
            k_new, v_new, meta, ts = out
            k_cur, k_alt = k_new, k_cur
            v_cur, v_alt = v_new, v_cur
        else:
            v_new, meta, ts = out
            v_cur, v_alt = v_new, v_cur
    return k_cur, v_cur


def _radix_sort_pairs_pallas(
    tile_keys: Array,
    flatten_ids: Array,
    pair_count: Array,
    alloc_pairs: int,
    num_tile_keys: int,
    *,
    force_passes: tuple[int, int] | None = None,
    implicit_iota_vals: bool = False,
    return_keys: bool = True,
) -> tuple[Array, Array]:
    """Stable 256-thread / 2048-pair LSD radix sort with u16 keys/SMEM, v4 in-place scan & u32 SMEM."""
    if alloc_pairs <= 0:
        return tile_keys, flatten_ids
    if force_passes is not None:
        n_passes, digit_bits = force_passes
    else:
        if num_tile_keys <= 1:
            return tile_keys, (
                jnp.arange(alloc_pairs, dtype=jnp.int32) if implicit_iota_vals else flatten_ids
            )
        n_passes, digit_bits = _digit_plan(num_tile_keys)
    key_u16 = tile_keys.dtype == jnp.uint16
    if alloc_pairs < (1 << 30) and (
        n_passes >= 3 or (not key_u16 and alloc_pairs >= 4_000_000) or alloc_pairs >= 12_000_000
    ):
        return _radix_sort_pairs_onesweep_pallas(
            tile_keys,
            flatten_ids,
            pair_count,
            alloc_pairs,
            n_passes,
            digit_bits,
            implicit_iota_vals=implicit_iota_vals,
            return_keys=return_keys,
        )
    if implicit_iota_vals:
        flatten_ids = jnp.arange(alloc_pairs, dtype=jnp.int32)
    key_dtype = jnp.uint16 if key_u16 else jnp.uint32
    key_shift = 1 if key_u16 else 2
    radix_r = 1 << digit_bits  # <= 256 -> fits in 1 single 256-thread wave!
    block = 256
    warps = 8
    items = 8
    chunk = block * items  # 2048 pairs per block
    max_blocks = cdiv(alloc_pairs, chunk)
    use_bw_v8 = _is_blackwell()
    hist_stride = (max_blocks + 7) & ~7  # 32B-aligned rows for Blackwell v8 / Hopper v4 scan
    pc_arr = jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
    stream_hint = ".L1::evict_first.L2::256B"

    def _make_hist_fn():
        def kernel(k0_ref, k1_ref, pc_ref, p_ref, h_ref, s_cnt_ref):
            @plgpu.inline_mgpu(
                arg_types=(
                    _REF_RO,
                    _REF_RO,
                    _REF_RO,
                    _REF_RO,
                    _REF_WO,
                    _REF_RW,
                ),
                return_type=(),
            )
            def _run_hist(ctx, k0r, k1r, pcr, pr, hr, scnt):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                i64 = ir.IntegerType.get_signless(64)
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                bid = gpu_d.block_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                bid_i32 = arith.index_cast(i32, bid)
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c_rad_i32 = arith.constant(i32, radix_r)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)
                p_val = memref_d.load(pr, [c0_idx])
                c_shift = arith.muli(p_val, arith.constant(i32, digit_bits))
                is_odd = arith.cmpi(
                    arith.CmpIPredicate.ne, arith.andi(p_val, arith.constant(i32, 1)), c0_i32
                )
                kr = arith.select(is_odd, k1r, k0r)
                c_hstride = arith.constant(idx_ty, hist_stride)
                in_rad = (
                    None
                    if radix_r == block
                    else arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_rad_i32)
                )

                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                first = arith.muli(bid_i32, arith.constant(i32, chunk))
                scnt_base = _smem_base_u32(scnt)
                if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, pc))
                with ir.InsertionPoint(if_cta.then_block):
                    scnt_tid_u32 = _smem_addr_u32(scnt_base, tid_i32, 2)
                    if use_bw_v8 and (radix_r * 4) % 8 == 0:
                        _ptx_st_bulk_shared_zero(tid_i32, scnt_base, radix_r * 4)
                    else:
                        if in_rad is not None:
                            if_z = scf.IfOp(in_rad)
                            with ir.InsertionPoint(if_z.then_block):
                                _ptx_st_shared_i32(c0_i32, scnt_tid_u32)
                                scf.yield_([])
                        else:
                            _ptx_st_shared_i32(c0_i32, scnt_tid_u32)
                    gpu_d.barrier()

                    is_full = arith.cmpi(
                        arith.CmpIPredicate.sle,
                        arith.addi(first, arith.constant(i32, chunk)),
                        pc,
                    )
                    if_full = scf.IfOp(is_full, has_else=True)
                    with ir.InsertionPoint(if_full.then_block):
                        if key_u16:
                            # 1 x ld.global.L1::evict_first.L2::256B.v4.u32 loads all 8 u16 keys!
                            v4_off = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
                            pws = _ptx_ld_global_v4_u16_as_i32(
                                kr, arith.extsi(i64, v4_off), cache_hint=stream_hint
                            )
                            c_hi_shift = arith.addi(arith.constant(i32, 16), c_shift)
                            for pw in pws:
                                dig_lo = arith.andi(arith.shrui(pw, c_shift), c_mask_i32)
                                dig_hi = arith.andi(arith.shrui(pw, c_hi_shift), c_mask_i32)
                                _ptx_red_shared_add_u32_1(_smem_addr_u32(scnt_base, dig_lo, 2))
                                _ptx_red_shared_add_u32_1(_smem_addr_u32(scnt_base, dig_hi, 2))
                        elif use_bw_v8:
                            # Blackwell sm_100+: 1 x 256-bit v8 load = all 8 u32 keys/thread!
                            v8_off = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
                            ks = _ptx_ld_global_v8_i32(
                                kr, arith.extsi(i64, v8_off), cache_hint=stream_hint
                            )
                            for kv in ks:
                                dig = arith.andi(arith.shrui(kv, c_shift), c_mask_i32)
                                _ptx_red_shared_add_u32_1(_smem_addr_u32(scnt_base, dig, 2))
                        else:
                            # Hopper sm_90a: 2 x 128-bit v4 streaming loads = 8 u32 keys/thread!
                            v4_base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 2)))
                            for s in range(items // 4):
                                off_v = (
                                    v4_base
                                    if s == 0
                                    else arith.addi(v4_base, arith.constant(i32, s * block * 4))
                                )
                                ks = _ptx_ld_global_v4_i32(
                                    kr, arith.extsi(i64, off_v), cache_hint=stream_hint
                                )
                                for kv in ks:
                                    dig = arith.andi(arith.shrui(kv, c_shift), c_mask_i32)
                                    _ptx_red_shared_add_u32_1(_smem_addr_u32(scnt_base, dig, 2))
                        scf.yield_([])
                    with ir.InsertionPoint(if_full.else_block):
                        for s in range(items):
                            off = arith.addi(
                                arith.addi(first, arith.constant(i32, s * block)), tid_i32
                            )
                            if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, off, pc))
                            with ir.InsertionPoint(if_in.then_block):
                                raw_k = memref_d.load(kr, [arith.index_cast(idx_ty, off)])
                                kv = arith.extui(i32, raw_k) if key_u16 else raw_k
                                dig = arith.andi(arith.shrui(kv, c_shift), c_mask_i32)
                                _ptx_red_shared_add_u32_1(_smem_addr_u32(scnt_base, dig, 2))
                                scf.yield_([])
                        scf.yield_([])
                    gpu_d.barrier()

                    if in_rad is not None:
                        if_s = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_s.then_block):
                            out_i = arith.addi(arith.muli(tid, c_hstride), bid)
                            memref_d.store(_ptx_ld_shared_i32(scnt_tid_u32), hr, [out_i])
                            scf.yield_([])
                    else:
                        out_i = arith.addi(arith.muli(tid, c_hstride), bid)
                        memref_d.store(_ptx_ld_shared_i32(scnt_tid_u32), hr, [out_i])
                    scf.yield_([])

            _run_hist(k0_ref, k1_ref, pc_ref, p_ref, h_ref, s_cnt_ref)

        return mgpu_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((radix_r * hist_stride,), jnp.int32),
            grid=(max_blocks,),
            scratch_types=(plgpu.SMEM((radix_r,), jnp.int32),),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )

    def _make_scan_blocks_fn():
        """In-place 4-wide v4 exclusive prefix scan over active blocks per digit."""

        def kernel(h_in_ref, pc_ref, h_out_ref, dt_ref, s_scan_ref):
            del h_in_ref

            @plgpu.inline_mgpu(
                arg_types=(
                    _REF_RO,
                    _REF_RW,
                    _REF_WO,
                    _REF_RW,
                ),
                return_type=(),
            )
            def _run_scan(ctx, pcr, hr, dtr, sscan):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                i64 = ir.IntegerType.get_signless(64)
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                dig = gpu_d.block_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                dig_i32 = arith.index_cast(i32, dig)
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                scan_w = 8 if use_bw_v8 else 4
                scan_sh = 3 if use_bw_v8 else 2
                c_scan_sh = arith.constant(i32, scan_sh)
                c_scan_last = arith.constant(i32, scan_w - 1)
                c_step_i32 = arith.constant(i32, block * scan_w)
                row_base_i32 = arith.muli(dig_i32, arith.constant(i32, hist_stride))

                pc = arith.minsi(
                    arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32),
                    arith.constant(i32, alloc_pairs),
                )
                blocks = arith.divui(
                    arith.addi(pc, arith.constant(i32, chunk - 1)), arith.constant(i32, chunk)
                )

                while_op = scf.WhileOp([i32, i32], [c0_i32, c0_i32])
                before_b = while_op.before.blocks.append(i32, i32)
                after_b = while_op.after.blocks.append(i32, i32)
                with ir.InsertionPoint(before_b):
                    st_v, _ = before_b.arguments
                    scf.ConditionOp(
                        arith.cmpi(arith.CmpIPredicate.slt, st_v, blocks),
                        list(before_b.arguments),
                    )
                with ir.InsertionPoint(after_b):
                    st_v, carry_v = after_b.arguments
                    b_v = arith.addi(st_v, arith.shli(tid_i32, c_scan_sh))
                    full_vec = arith.cmpi(
                        arith.CmpIPredicate.slt, arith.addi(b_v, c_scan_last), blocks
                    )
                    hb_i32 = arith.addi(row_base_i32, b_v)
                    hb_i64 = arith.extsi(i64, hb_i32)

                    if_ld = scf.IfOp(full_vec, [i32] * scan_w, has_else=True)
                    with ir.InsertionPoint(if_ld.then_block):
                        if use_bw_v8:
                            scf.yield_(list(_ptx_ld_global_v8_i32(hr, hb_i64)))
                        else:
                            scf.yield_(list(_ptx_ld_global_v4_i32(hr, hb_i64)))
                    with ir.InsertionPoint(if_ld.else_block):
                        vs = []
                        for k in range(scan_w):
                            bk = b_v if k == 0 else arith.addi(b_v, arith.constant(i32, k))
                            if_k = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.slt, bk, blocks),
                                [i32],
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_k.then_block):
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            hr,
                                            [
                                                arith.index_cast(
                                                    idx_ty, arith.addi(row_base_i32, bk)
                                                )
                                            ],
                                        )
                                    ]
                                )
                            with ir.InsertionPoint(if_k.else_block):
                                scf.yield_([c0_i32])
                            vs.append(if_k.results[0])
                        scf.yield_(vs)
                    vals_v = list(if_ld.results)
                    sum_v = vals_v[0]
                    for k in range(1, scan_w):
                        sum_v = arith.addi(sum_v, vals_v[k])
                    pref, tot = _mlir_exclusive_scan_256(
                        sum_v, sscan, lane_i32, warp_i32, trailing_barrier=True
                    )
                    ps = [arith.addi(carry_v, pref)]
                    for k in range(1, scan_w):
                        ps.append(arith.addi(ps[-1], vals_v[k - 1]))
                    if_st = scf.IfOp(full_vec, has_else=True)
                    with ir.InsertionPoint(if_st.then_block):
                        if use_bw_v8:
                            _ptx_st_global_v8_i32(ps, hr, hb_i64)
                        else:
                            _ptx_st_global_v4_i32(ps[0], ps[1], ps[2], ps[3], hr, hb_i64)
                        scf.yield_([])
                    with ir.InsertionPoint(if_st.else_block):
                        for k in range(scan_w - 1):
                            bk = b_v if k == 0 else arith.addi(b_v, arith.constant(i32, k))
                            if_sk = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, bk, blocks))
                            with ir.InsertionPoint(if_sk.then_block):
                                memref_d.store(
                                    ps[k],
                                    hr,
                                    [arith.index_cast(idx_ty, arith.addi(row_base_i32, bk))],
                                )
                                scf.yield_([])
                        scf.yield_([])
                    scf.yield_([arith.addi(st_v, c_step_i32), arith.addi(carry_v, tot)])

                if_dt = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_dt.then_block):
                    memref_d.store(while_op.results[1], dtr, [dig])
                    scf.yield_([])

            _run_scan(pc_ref, h_out_ref, dt_ref, s_scan_ref)

        return mgpu_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((radix_r * hist_stride,), jnp.int32),
                jax.ShapeDtypeStruct((radix_r,), jnp.int32),
            ),
            grid=(radix_r,),
            input_output_aliases={0: 0},
            scratch_types=(plgpu.SMEM((warps,), jnp.int32),),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )

    def _make_scatter_fn():
        def kernel(
            k0_in,
            v0_in,
            k1_in,
            v1_in,
            bo_ref,
            dt_ref,
            pc_ref,
            p_ref,
            k0_out,
            v0_out,
            k1_out,
            v1_out,
            s_sk_ref,
            s_sv_ref,
            s_mbar_ref,
            s_scan_ref,
            s_wc_ref,
            s_bo_ref,
            s_om_ref,
        ):
            del k0_in, v0_in, k1_in, v1_in

            @plgpu.inline_mgpu(
                arg_types=(
                    *(_REF_RW,) * 4,
                    *(_REF_RO,) * 4,
                    *(_REF_RW,) * 7,
                ),
                return_type=(),
            )
            def _run_scatter(
                ctx,
                k0r,
                v0r,
                k1r,
                v1r,
                bor,
                dtr,
                pcr,
                pr,
                ssk,
                ssv,
                smbar,
                sscan,
                swc,
                sbo,
                som,
            ):
                del ctx
                idx_ty = ir.IndexType.get()
                i16 = ir.IntegerType.get_signless(16)
                i32 = ir.IntegerType.get_signless(32)
                i64 = ir.IntegerType.get_signless(64)
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                bid = gpu_d.block_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                bid_i32 = arith.index_cast(i32, bid)
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c_neg1 = arith.constant(i32, -1)
                c_rad_i32 = arith.constant(i32, radix_r)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)
                p_val = memref_d.load(pr, [c0_idx])
                c_shift = arith.muli(p_val, arith.constant(i32, digit_bits))
                is_odd = arith.cmpi(
                    arith.CmpIPredicate.ne, arith.andi(p_val, arith.constant(i32, 1)), c0_i32
                )
                kr = arith.select(is_odd, k1r, k0r)
                vr = arith.select(is_odd, v1r, v0r)
                kout = arith.select(is_odd, k0r, k1r)
                vout = arith.select(is_odd, v0r, v1r)
                c_hstride = arith.constant(idx_ty, hist_stride)
                warp_rad_i32 = arith.muli(warp_i32, c_rad_i32)
                in_rad = (
                    None
                    if radix_r == block
                    else arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_rad_i32)
                )

                # 32-bit SMEM base addresses (eliminates 64-bit %rd address registers!).
                ssk_base = _smem_base_u32(ssk)
                ssv_base = _smem_base_u32(ssv)
                mbar_u32 = _smem_base_u32(smbar)
                swc_base = _smem_base_u32(swc)
                sbo_base = _smem_base_u32(sbo)
                som_base = _smem_base_u32(som)

                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                first = arith.muli(bid_i32, arith.constant(i32, chunk))
                if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, pc))
                with ir.InsertionPoint(if_cta.then_block):
                    is_full = arith.cmpi(
                        arith.CmpIPredicate.sle,
                        arith.addi(first, arith.constant(i32, chunk)),
                        pc,
                    )

                    def _zero_swc() -> None:
                        wc_bytes = warps * radix_r * 2
                        if use_bw_v8 and wc_bytes % 8 == 0:
                            _ptx_st_bulk_shared_zero(tid_i32, swc_base, wc_bytes)
                            return
                        n_wc_u32 = (warps * radix_r) // 2
                        for w in range(cdiv(n_wc_u32, block)):
                            pos_u32 = (
                                tid_i32
                                if w == 0
                                else arith.addi(tid_i32, arith.constant(i32, w * block))
                            )
                            if (w + 1) * block <= n_wc_u32:
                                _ptx_st_shared_i32(c0_i32, _smem_addr_u32(swc_base, pos_u32, 2))
                            else:
                                if_zw = scf.IfOp(
                                    arith.cmpi(
                                        arith.CmpIPredicate.slt,
                                        pos_u32,
                                        arith.constant(i32, n_wc_u32),
                                    )
                                )
                                with ir.InsertionPoint(if_zw.then_block):
                                    _ptx_st_shared_i32(c0_i32, _smem_addr_u32(swc_base, pos_u32, 2))
                                    scf.yield_([])

                    # 1. Hopper/Blackwell 1D TMA bulk-loads keys+vals into s_sk/s_sv in parallel
                    #    with zeroing s_wc (zero extra SMEM, zero GMEM stalls in match.any loop!).
                    if_full_tma = scf.IfOp(is_full, has_else=True)
                    with ir.InsertionPoint(if_full_tma.then_block):
                        first_i64 = arith.extsi(i64, first)
                        _ptx_tma_1d_load_2buf(
                            tid_i32,
                            mbar_u32,
                            ssk_base,
                            kr,
                            first_i64,
                            chunk * (2 if key_u16 else 4),
                            i16 if key_u16 else i32,
                            ssv_base,
                            vr,
                            first_i64,
                            chunk * 4,
                            i32,
                        )
                        _zero_swc()
                        gpu_d.barrier()
                        _ptx_mbar_wait_parity(mbar_u32, 0)
                        scf.yield_([])
                    with ir.InsertionPoint(if_full_tma.else_block):
                        _zero_swc()
                        for s in range(items):
                            loc_s = (
                                tid_i32
                                if s == 0
                                else arith.addi(arith.constant(i32, s * block), tid_i32)
                            )
                            g_s = arith.addi(first, loc_s)
                            if_in_s = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, g_s, pc))
                            with ir.InsertionPoint(if_in_s.then_block):
                                g_idx = arith.index_cast(idx_ty, g_s)
                                rk_s = memref_d.load(kr, [g_idx])
                                sk_a = _smem_addr_u32(ssk_base, loc_s, key_shift)
                                if key_u16:
                                    _ptx_st_shared_u16_from_i32(arith.extui(i32, rk_s), sk_a)
                                else:
                                    _ptx_st_shared_i32(rk_s, sk_a)
                                _ptx_st_shared_i32(
                                    memref_d.load(vr, [g_idx]), _smem_addr_u32(ssv_base, loc_s, 2)
                                )
                                scf.yield_([])
                        gpu_d.barrier()
                        scf.yield_([])

                    # 2. Rank 8 consecutive warp waves from SMEM s_sk ONLY (no own_vals/own_digs!).
                    below = _ptx_lanemask_lt()
                    warp_loc_base = arith.muli(warp_i32, arith.constant(i32, items * 32))
                    warp_loc_lane = arith.addi(warp_loc_base, lane_i32)
                    warp_g_lane = arith.addi(first, warp_loc_lane)
                    ssk_w_addr = _smem_addr_u32(ssk_base, warp_loc_lane, key_shift)
                    swc_warp_base = _smem_addr_u32(swc_base, warp_rad_i32, 1)
                    own_keys: list[ir.Value] = []
                    ranks_packed = [c0_i32, c0_i32]
                    for r in range(items):
                        i_r = (
                            warp_g_lane
                            if r == 0
                            else arith.addi(warp_g_lane, arith.constant(i32, r * 32))
                        )
                        k_boff_r = r * 32 * (1 << key_shift)
                        if_ld = scf.IfOp(
                            arith.ori(is_full, arith.cmpi(arith.CmpIPredicate.slt, i_r, pc)),
                            [i32, i32],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_ld.then_block):
                            kv = (
                                _ptx_ld_shared_u16_as_i32(ssk_w_addr, byte_off=k_boff_r)
                                if key_u16
                                else _ptx_ld_shared_i32(ssk_w_addr, byte_off=k_boff_r)
                            )
                            dig_v = arith.andi(arith.shrui(kv, c_shift), c_mask_i32)
                            scf.yield_([kv, dig_v])
                        with ir.InsertionPoint(if_ld.else_block):
                            scf.yield_([c0_i32, c_neg1])
                        kv_r, dig_r = if_ld.results[0], if_ld.results[1]

                        peers = _inline_ptx(
                            "match.any.sync.b32 $0, $1, 0xffffffff;",
                            dig_r,
                            result_types=i32,
                            has_side_effects=True,
                            convergent=True,
                        )
                        lt_mask = arith.andi(peers, below)
                        dig_ok = arith.cmpi(arith.CmpIPredicate.sge, dig_r, c0_i32)
                        wc_addr = _smem_addr_u32(swc_warp_base, dig_r, 1)

                        if r == 0:
                            # s_wc was zeroed immediately before wave 0.
                            wc_cur_r = c0_i32
                            rank_r = arith.select(dig_ok, _ptx_popc(lt_mask), c0_i32)
                        else:
                            if_rk = scf.IfOp(dig_ok, [i32, i32], has_else=True)
                            with ir.InsertionPoint(if_rk.then_block):
                                lt_cnt = _ptx_popc(lt_mask)
                                wc_cur = _ptx_ld_shared_u16_as_i32(wc_addr)
                                scf.yield_([wc_cur, arith.addi(wc_cur, lt_cnt)])
                            with ir.InsertionPoint(if_rk.else_block):
                                scf.yield_([c0_i32, c0_i32])
                            wc_cur_r, rank_r = if_rk.results[0], if_rk.results[1]
                        _warp_barrier()

                        is_leader = arith.andi(
                            dig_ok, arith.cmpi(arith.CmpIPredicate.eq, lt_mask, c0_i32)
                        )
                        if_up = scf.IfOp(is_leader)
                        with ir.InsertionPoint(if_up.then_block):
                            tot_p = _ptx_popc(peers)
                            new_wc = tot_p if r == 0 else arith.addi(wc_cur_r, tot_p)
                            _ptx_st_shared_u16_from_i32(new_wc, wc_addr)
                            scf.yield_([])
                        _warp_barrier()

                        own_keys.append(kv_r)
                        # Each warp processes 8 * 32 = 256 items -> rank_r in [0, 255] fits in u8.
                        w_rk = r >> 2
                        sh_rk = (r & 3) * 8
                        ranks_packed[w_rk] = (
                            rank_r
                            if sh_rk == 0
                            else arith.ori(
                                ranks_packed[w_rk], arith.shli(rank_r, arith.constant(i32, sh_rk))
                            )
                        )
                    gpu_d.barrier()

                    # 3+4. Fused 1-wave dual scan -> sbo & precomputed out_minus_blk (som)!
                    swc_tid_addr = _smem_addr_u32(swc_base, tid_i32, 1)
                    if in_rad is not None:
                        if_tot = scf.IfOp(in_rad, [i32, i32], has_else=True)
                        with ir.InsertionPoint(if_tot.then_block):
                            tot_w = c0_i32
                            for w in range(warps):
                                boff = w * radix_r * 2
                                p_w = _ptx_ld_shared_u16_as_i32(swc_tid_addr, byte_off=boff)
                                _ptx_st_shared_u16_from_i32(tot_w, swc_tid_addr, byte_off=boff)
                                tot_w = arith.addi(tot_w, p_w)
                            scf.yield_([tot_w, memref_d.load(dtr, [tid])])
                        with ir.InsertionPoint(if_tot.else_block):
                            scf.yield_([c0_i32, c0_i32])
                        val_blk, val_dt = if_tot.results[0], if_tot.results[1]
                    else:
                        tot_w = c0_i32
                        for w in range(warps):
                            boff = w * radix_r * 2
                            p_w = _ptx_ld_shared_u16_as_i32(swc_tid_addr, byte_off=boff)
                            _ptx_st_shared_u16_from_i32(tot_w, swc_tid_addr, byte_off=boff)
                            tot_w = arith.addi(tot_w, p_w)
                        val_blk = tot_w
                        val_dt = memref_d.load(dtr, [tid])

                    pref_b, pref_o = _mlir_dual_exclusive_scan_256(
                        val_blk, val_dt, sscan, lane_i32, warp_i32
                    )
                    if in_rad is not None:
                        if_so = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_so.then_block):
                            _ptx_st_shared_u16_from_i32(
                                pref_b, _smem_addr_u32(sbo_base, tid_i32, 1)
                            )
                            h_idx = arith.addi(arith.muli(tid, c_hstride), bid)
                            om_val = arith.subi(
                                arith.addi(pref_o, memref_d.load(bor, [h_idx])), pref_b
                            )
                            _ptx_st_shared_i32(om_val, _smem_addr_u32(som_base, tid_i32, 2))
                            scf.yield_([])
                    else:
                        _ptx_st_shared_u16_from_i32(pref_b, _smem_addr_u32(sbo_base, tid_i32, 1))
                        h_idx = arith.addi(arith.muli(tid, c_hstride), bid)
                        om_val = arith.subi(arith.addi(pref_o, memref_d.load(bor, [h_idx])), pref_b)
                        _ptx_st_shared_i32(om_val, _smem_addr_u32(som_base, tid_i32, 2))
                    # Read own_vals from TMA-populated s_sv before barrier & Step 5 overwrite!
                    ssv_w_addr = _smem_addr_u32(ssv_base, warp_loc_lane, 2)
                    own_vals = [
                        _ptx_ld_shared_i32(ssv_w_addr, byte_off=r * 32 * 4) for r in range(items)
                    ]
                    gpu_d.barrier()

                    # 5. Stage sorted block into SMEM (recomputes dig_r in 2 ALU cycles -> -8 regs!)
                    c_ff_i32 = arith.constant(i32, 0xFF)
                    for r in range(items):
                        i_r = (
                            warp_g_lane
                            if r == 0
                            else arith.addi(warp_g_lane, arith.constant(i32, r * 32))
                        )
                        if_st_sm = scf.IfOp(
                            arith.ori(is_full, arith.cmpi(arith.CmpIPredicate.slt, i_r, pc))
                        )
                        with ir.InsertionPoint(if_st_sm.then_block):
                            dig_r = arith.andi(arith.shrui(own_keys[r], c_shift), c_mask_i32)
                            w_rk = r >> 2
                            sh_rk = (r & 3) * 8
                            rk_r = arith.andi(
                                ranks_packed[w_rk]
                                if sh_rk == 0
                                else arith.shrui(ranks_packed[w_rk], arith.constant(i32, sh_rk)),
                                c_ff_i32,
                            )
                            slot = arith.addi(
                                arith.addi(
                                    _ptx_ld_shared_u16_as_i32(_smem_addr_u32(sbo_base, dig_r, 1)),
                                    _ptx_ld_shared_u16_as_i32(
                                        _smem_addr_u32(swc_warp_base, dig_r, 1)
                                    ),
                                ),
                                rk_r,
                            )
                            sk_a = _smem_addr_u32(ssk_base, slot, key_shift)
                            if key_u16:
                                _ptx_st_shared_u16_from_i32(own_keys[r], sk_a)
                            else:
                                _ptx_st_shared_i32(own_keys[r], sk_a)
                            _ptx_st_shared_i32(own_vals[r], _smem_addr_u32(ssv_base, slot, 2))
                            scf.yield_([])
                    gpu_d.barrier()

                    # 6. Coalesced GMEM scatter (1 SMEM lookup som[dig] + slot!)
                    size = arith.minsi(arith.subi(pc, first), arith.constant(i32, chunk))
                    ssk_tid_addr = _smem_addr_u32(ssk_base, tid_i32, key_shift)
                    ssv_tid_addr = _smem_addr_u32(ssv_base, tid_i32, 2)
                    for k in range(items):
                        slot = (
                            tid_i32
                            if k == 0
                            else arith.addi(arith.constant(i32, k * block), tid_i32)
                        )
                        if_wr = scf.IfOp(
                            arith.ori(is_full, arith.cmpi(arith.CmpIPredicate.slt, slot, size))
                        )
                        with ir.InsertionPoint(if_wr.then_block):
                            k_boff = k * block * (1 << key_shift)
                            v_boff = k * block * 4
                            key_v = (
                                _ptx_ld_shared_u16_as_i32(ssk_tid_addr, byte_off=k_boff)
                                if key_u16
                                else _ptx_ld_shared_i32(ssk_tid_addr, byte_off=k_boff)
                            )
                            val_v = _ptx_ld_shared_i32(ssv_tid_addr, byte_off=v_boff)
                            dig_w = arith.andi(arith.shrui(key_v, c_shift), c_mask_i32)
                            pos = arith.addi(
                                _ptx_ld_shared_i32(_smem_addr_u32(som_base, dig_w, 2)), slot
                            )
                            pos_idx = arith.index_cast(idx_ty, pos)
                            memref_d.store(
                                arith.trunci(i16, key_v) if key_u16 else key_v, kout, [pos_idx]
                            )
                            memref_d.store(val_v, vout, [pos_idx])
                            scf.yield_([])
                    scf.yield_([])

            _run_scatter(
                k0_out,
                v0_out,
                k1_out,
                v1_out,
                bo_ref,
                dt_ref,
                pc_ref,
                p_ref,
                s_sk_ref,
                s_sv_ref,
                s_mbar_ref,
                s_scan_ref,
                s_wc_ref,
                s_bo_ref,
                s_om_ref,
            )

        return mgpu_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((alloc_pairs,), key_dtype),
                jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
                jax.ShapeDtypeStruct((alloc_pairs,), key_dtype),
                jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
            ),
            grid=(max_blocks,),
            input_output_aliases={0: 0, 1: 1, 2: 2, 3: 3},
            uninit_outputs=True,
            scratch_types=(
                plgpu.SMEM((chunk,), key_dtype),
                plgpu.SMEM((chunk,), jnp.int32),
                plgpu.SMEM((2,), jnp.int64),
                plgpu.SMEM((2 * warps,), jnp.int32),
                plgpu.SMEM((warps * radix_r,), jnp.uint16),
                plgpu.SMEM((radix_r,), jnp.uint16),
                plgpu.SMEM((radix_r,), jnp.int32),
            ),
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )

    hist_fn = _make_hist_fn()
    scan_fn = _make_scan_blocks_fn()
    scatter_fn = _make_scatter_fn()

    def _run_pass(
        p_idx: int | Array, carry: tuple[Array, Array, Array, Array]
    ) -> tuple[Array, Array, Array, Array]:
        k0, v0, k1, v1 = carry
        p_arr = jnp.asarray(p_idx, dtype=jnp.int32).reshape(1)
        h = hist_fn(k0, k1, pc_arr, p_arr)
        blk_offs, digit_totals = scan_fn(h, pc_arr)
        # Keep buffer tuple slots fixed across iterations (kernels flip src/dst by pass parity)
        # so XLA CopyInsertion aliases both ping-pong buffers in place with zero D2D copies.
        out = scatter_fn(k0, v0, k1, v1, blk_offs, digit_totals, pc_arr, p_arr)
        return vary_like(out, k0, v0, k1, v1, pc_arr)

    k_tmp = jax.lax.empty((alloc_pairs,), key_dtype)
    v_tmp = jax.lax.empty((alloc_pairs,), jnp.int32)
    carry: tuple[Array, Array, Array, Array] = (tile_keys, flatten_ids, k_tmp, v_tmp)
    # Unroll across the small fixed pass count (1..2) so XLA fuses the entire
    # training step into one CUDA Graph with zero while-loop D2H syncs.
    for p in range(n_passes):
        carry = _run_pass(p, carry)
    k0_f, v0_f, k1_f, v1_f = carry
    return (k0_f, v0_f) if (n_passes % 2 == 0) else (k1_f, v1_f)


def _scan_block_sums_pallas(
    blk_arr: Array, eff_n_arr: Array, n_entries: int, chunk: int
) -> tuple[Array, Array]:
    """Single-CTA 4-wide v4 in-place exclusive prefix sum over block totals (zero XLA cumsum)."""
    block = 256
    warps = block // 32
    arr_len = int(blk_arr.shape[0])  # n_blocks + 1

    def kernel(a_in_ref, n_ref, a_out_ref, tot_out_ref, s_scan_ref):
        del a_in_ref

        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RW,
                _REF_WO,
                _REF_RW,
            ),
            return_type=(),
        )
        def _run_sbs(ctx, nr, ar, tr, sscan):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_idx = arith.constant(idx_ty, 0)
            c0_i32 = arith.constant(i32, 0)
            c2_i32 = arith.constant(i32, 2)
            c3_i32 = arith.constant(i32, 3)
            c_step = arith.constant(i32, block * 4)

            eff_n = arith.minsi(
                arith.maxsi(memref_d.load(nr, [c0_idx]), c0_i32), arith.constant(i32, n_entries)
            )
            n_blks = arith.divui(
                arith.addi(eff_n, arith.constant(i32, chunk - 1)), arith.constant(i32, chunk)
            )

            w_op = scf.WhileOp([i32, i32], [c0_i32, c0_i32])
            wb = w_op.before.blocks.append(i32, i32)
            wa = w_op.after.blocks.append(i32, i32)
            with ir.InsertionPoint(wb):
                scf.ConditionOp(
                    arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], n_blks),
                    list(wb.arguments),
                )
            with ir.InsertionPoint(wa):
                st_v, carry_v = wa.arguments
                b_v = arith.addi(st_v, arith.shli(tid_i32, c2_i32))
                full_v4 = arith.cmpi(arith.CmpIPredicate.slt, arith.addi(b_v, c3_i32), n_blks)
                b_i64 = arith.extsi(i64, b_v)
                if_ld = scf.IfOp(full_v4, [i32, i32, i32, i32], has_else=True)
                with ir.InsertionPoint(if_ld.then_block):
                    v0, v1, v2, v3 = _ptx_ld_global_v4_i32(ar, b_i64)
                    scf.yield_([v0, v1, v2, v3])
                with ir.InsertionPoint(if_ld.else_block):
                    vs = []
                    for k in range(4):
                        bk = b_v if k == 0 else arith.addi(b_v, arith.constant(i32, k))
                        if_k = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, bk, n_blks), [i32], has_else=True
                        )
                        with ir.InsertionPoint(if_k.then_block):
                            scf.yield_([memref_d.load(ar, [arith.index_cast(idx_ty, bk)])])
                        with ir.InsertionPoint(if_k.else_block):
                            scf.yield_([c0_i32])
                        vs.append(if_k.results[0])
                    scf.yield_(vs)
                v0, v1, v2, v3 = (
                    if_ld.results[0],
                    if_ld.results[1],
                    if_ld.results[2],
                    if_ld.results[3],
                )
                sum4 = arith.addi(arith.addi(v0, v1), arith.addi(v2, v3))
                pref, tot = _mlir_exclusive_scan_256(
                    sum4, sscan, lane_i32, warp_i32, trailing_barrier=True
                )
                p0 = arith.addi(carry_v, pref)
                p1 = arith.addi(p0, v0)
                p2 = arith.addi(p1, v1)
                p3 = arith.addi(p2, v2)
                if_st = scf.IfOp(full_v4, has_else=True)
                with ir.InsertionPoint(if_st.then_block):
                    _ptx_st_global_v4_i32(p0, p1, p2, p3, ar, b_i64)
                    scf.yield_([])
                with ir.InsertionPoint(if_st.else_block):
                    for k, pk in enumerate((p0, p1, p2)):
                        bk = b_v if k == 0 else arith.addi(b_v, arith.constant(i32, k))
                        if_sk = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, bk, n_blks))
                        with ir.InsertionPoint(if_sk.then_block):
                            memref_d.store(pk, ar, [arith.index_cast(idx_ty, bk)])
                            scf.yield_([])
                    scf.yield_([])
                scf.yield_([arith.addi(st_v, c_step), arith.addi(carry_v, tot)])

            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                tot_all = w_op.results[1]
                memref_d.store(tot_all, tr, [c0_idx])
                memref_d.store(tot_all, ar, [arith.index_cast(idx_ty, n_blks)])
                scf.yield_([])

        _run_sbs(n_ref, a_out_ref, tot_out_ref, s_scan_ref)

    blk_offs, total_1 = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((arr_len,), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        ),
        grid=(1,),
        input_output_aliases={0: 0},
        scratch_types=(plgpu.SMEM((warps,), jnp.int32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(blk_arr, eff_n_arr)
    return blk_offs, total_1[0]


def _compact_vis_depth_pallas(
    counts: Array,
    dep_1d: Array,
    n_entries: int,
    *,
    emit_compact_meta: bool = False,
    inline_meta: bool = False,
) -> tuple[Array, ...]:
    """Deterministically compact visible entries (``counts != 0``) via 2048/CTA v4 & single-CTA scan."""
    vis_pred = arith.CmpIPredicate.ne if inline_meta else arith.CmpIPredicate.sgt
    block = 256
    items = 8
    chunk = block * items  # 2048 entries per CTA
    n_blocks = cdiv(n_entries, chunk)

    def count_kernel(cnt_ref, blk_vis_ref, s_scan_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_WO,
                _REF_RW,
            ),
            return_type=(),
        )
        def _run_c(ctx, cntr, bvr, sscan):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c_nent = arith.constant(i32, n_entries)
            first = arith.muli(bid_i32, arith.constant(i32, chunk))
            base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
            is_full = arith.cmpi(
                arith.CmpIPredicate.sle, arith.addi(first, arith.constant(i32, chunk)), c_nent
            )
            if_full = scf.IfOp(is_full, [i32], has_else=True)
            with ir.InsertionPoint(if_full.then_block):
                b64 = arith.extsi(i64, base)
                c0, c1, c2, c3 = _ptx_ld_global_v4_i32(cntr, b64)
                c4, c5, c6, c7 = _ptx_ld_global_v4_i32(
                    cntr, arith.addi(b64, arith.constant(i64, 4))
                )
                acc = c0_i32
                for cv in (c0, c1, c2, c3, c4, c5, c6, c7):
                    acc = arith.addi(
                        acc,
                        arith.select(arith.cmpi(vis_pred, cv, c0_i32), c1_i32, c0_i32),
                    )
                scf.yield_([acc])
            with ir.InsertionPoint(if_full.else_block):
                acc = c0_i32
                for s in range(items):
                    idx_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                    if_in = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.slt, idx_v, c_nent), [i32], has_else=True
                    )
                    with ir.InsertionPoint(if_in.then_block):
                        c_v = memref_d.load(cntr, [arith.index_cast(idx_ty, idx_v)])
                        scf.yield_(
                            [arith.select(arith.cmpi(vis_pred, c_v, c0_i32), c1_i32, c0_i32)]
                        )
                    with ir.InsertionPoint(if_in.else_block):
                        scf.yield_([c0_i32])
                    acc = arith.addi(acc, if_in.results[0])
                scf.yield_([acc])
            _, tot = _mlir_exclusive_scan_256(
                if_full.results[0], sscan, lane_i32, warp_i32, trailing_barrier=False
            )
            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                memref_d.store(tot, bvr, [bid])
                scf.yield_([])

        _run_c(cnt_ref, blk_vis_ref, s_scan_ref)

    blk_vis = mgpu_call(
        count_kernel,
        out_shape=jax.ShapeDtypeStruct((n_blocks + 1,), jnp.int32),
        grid=(n_blocks,),
        scratch_types=(plgpu.SMEM((8,), jnp.int32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(counts)
    blk_vis_offs, vis_count = _scan_block_sums_pallas(
        blk_vis, jnp.array([n_entries], dtype=jnp.int32), n_entries, chunk
    )

    def scatter_kernel(cnt_ref, dep_ref, bvo_ref, keys_out, ids_out, *rest):
        if emit_compact_meta:
            vcnts_out, s_scan_ref, s_k_ref, s_id_ref, s_cnt_ref = rest
        else:
            s_scan_ref, s_k_ref, s_id_ref = rest
            vcnts_out = s_cnt_ref = None

        n_out = 3 if emit_compact_meta else 2
        n_sm = 4 if emit_compact_meta else 3

        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 3,
                *(_REF_WO,) * n_out,
                *(_REF_RW,) * n_sm,
            ),
            return_type=(),
        )
        def _run_s(ctx, cntr, depr, bvor, kout, iout, *s_rest):
            del ctx
            if emit_compact_meta:
                vcout, sscan, sk, sid, scnt = s_rest
            else:
                vcout = scnt = None
                sscan, sk, sid = s_rest
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c31_i32 = arith.constant(i32, 31)
            c0_f32 = arith.constant(f32, 0.0)
            c_sign = arith.constant(i32, -2147483648)
            c_nent = arith.constant(i32, n_entries)

            b_start = memref_d.load(bvor, [bid])
            b_end = memref_d.load(bvor, [arith.addi(bid, arith.constant(idx_ty, 1))])
            b_tot = arith.subi(b_end, b_start)
            if_any = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, b_tot, c0_i32))
            with ir.InsertionPoint(if_any.then_block):
                first = arith.muli(bid_i32, arith.constant(i32, chunk))
                base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
                is_full = arith.cmpi(
                    arith.CmpIPredicate.sle, arith.addi(first, arith.constant(i32, chunk)), c_nent
                )
                ld_tys = [i32] * (1 + items) if emit_compact_meta else [i32]
                if_full = scf.IfOp(is_full, ld_tys, has_else=True)
                with ir.InsertionPoint(if_full.then_block):
                    b64 = arith.extsi(i64, base)
                    c0, c1, c2, c3 = _ptx_ld_global_v4_i32(cntr, b64)
                    c4, c5, c6, c7 = _ptx_ld_global_v4_i32(
                        cntr, arith.addi(b64, arith.constant(i64, 4))
                    )
                    c_all = [c0, c1, c2, c3, c4, c5, c6, c7]
                    mask_v = c0_i32
                    for s, cv in enumerate(c_all):
                        bit_v = arith.select(
                            arith.cmpi(vis_pred, cv, c0_i32),
                            arith.constant(i32, 1 << s),
                            c0_i32,
                        )
                        mask_v = arith.ori(mask_v, bit_v)
                    scf.yield_([mask_v, *c_all] if emit_compact_meta else [mask_v])
                with ir.InsertionPoint(if_full.else_block):
                    mask_v = c0_i32
                    c_all_t: list[ir.Value] = []
                    for s in range(items):
                        idx_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                        if_in = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, idx_v, c_nent), [i32], has_else=True
                        )
                        with ir.InsertionPoint(if_in.then_block):
                            scf.yield_([memref_d.load(cntr, [arith.index_cast(idx_ty, idx_v)])])
                        with ir.InsertionPoint(if_in.else_block):
                            scf.yield_([c0_i32])
                        cv_t = if_in.results[0]
                        c_all_t.append(cv_t)
                        bit_v = arith.select(
                            arith.cmpi(vis_pred, cv_t, c0_i32),
                            arith.constant(i32, 1 << s),
                            c0_i32,
                        )
                        mask_v = arith.ori(mask_v, bit_v)
                    scf.yield_([mask_v, *c_all_t] if emit_compact_meta else [mask_v])
                vis_mask = if_full.results[0]
                c_reg = list(if_full.results[1:]) if emit_compact_meta else []
                acc = _ptx_popc(vis_mask)

                pref, _ = _mlir_exclusive_scan_256(
                    acc, sscan, lane_i32, warp_i32, trailing_barrier=False
                )
                sk_base = _smem_base_u32(sk)
                sid_base = _smem_base_u32(sid)
                scnt_base = _smem_base_u32(scnt) if emit_compact_meta else None
                loc = pref
                for s in range(items):
                    has_s = arith.cmpi(
                        arith.CmpIPredicate.ne,
                        arith.andi(vis_mask, arith.constant(i32, 1 << s)),
                        c0_i32,
                    )
                    if_v = scf.IfOp(has_s, [i32], has_else=True)
                    with ir.InsertionPoint(if_v.then_block):
                        idx_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                        d_f = arith.addf(
                            memref_d.load(depr, [arith.index_cast(idx_ty, idx_v)]), c0_f32
                        )
                        d_i = arith.bitcast(i32, d_f)
                        mask = arith.ori(arith.shrsi(d_i, c31_i32), c_sign)
                        key_i = arith.xori(d_i, mask)
                        _ptx_st_shared_i32(key_i, _smem_addr_u32(sk_base, loc, 2))
                        _ptx_st_shared_i32(idx_v, _smem_addr_u32(sid_base, loc, 2))
                        if emit_compact_meta:
                            assert scnt_base is not None
                            _ptx_st_shared_i32(c_reg[s], _smem_addr_u32(scnt_base, loc, 2))
                        scf.yield_([arith.addi(loc, c1_i32)])
                    with ir.InsertionPoint(if_v.else_block):
                        scf.yield_([loc])
                    loc = if_v.results[0]
                gpu_d.barrier()
                # Coalesced CTA flush from SMEM to GMEM (full 128B sectors).
                sk_t = _smem_addr_u32(sk_base, tid_i32, 2)
                sid_t = _smem_addr_u32(sid_base, tid_i32, 2)
                scnt_t = _smem_addr_u32(scnt_base, tid_i32, 2) if emit_compact_meta else None
                for w in range(items):
                    p_loc = (
                        tid_i32 if w == 0 else arith.addi(tid_i32, arith.constant(i32, w * block))
                    )
                    if_fl = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, p_loc, b_tot))
                    with ir.InsertionPoint(if_fl.then_block):
                        boff = w * block * 4
                        g_idx = arith.index_cast(idx_ty, arith.addi(b_start, p_loc))
                        memref_d.store(_ptx_ld_shared_i32(sk_t, byte_off=boff), kout, [g_idx])
                        memref_d.store(_ptx_ld_shared_i32(sid_t, byte_off=boff), iout, [g_idx])
                        if emit_compact_meta:
                            assert vcout is not None and scnt_t is not None
                            memref_d.store(
                                _ptx_ld_shared_i32(scnt_t, byte_off=boff), vcout, [g_idx]
                            )
                        scf.yield_([])
                scf.yield_([])

        if emit_compact_meta:
            assert vcnts_out is not None and s_cnt_ref is not None
            _run_s(
                cnt_ref,
                dep_ref,
                bvo_ref,
                keys_out,
                ids_out,
                vcnts_out,
                s_scan_ref,
                s_k_ref,
                s_id_ref,
                s_cnt_ref,
            )
        else:
            _run_s(cnt_ref, dep_ref, bvo_ref, keys_out, ids_out, s_scan_ref, s_k_ref, s_id_ref)

    out_shapes = (
        jax.ShapeDtypeStruct((n_entries,), jnp.uint32),
        jax.ShapeDtypeStruct((n_entries,), jnp.int32),
    ) + ((jax.ShapeDtypeStruct((n_entries,), jnp.int32),) if emit_compact_meta else ())
    smem_types = (
        plgpu.SMEM((8,), jnp.int32),
        plgpu.SMEM((chunk,), jnp.int32),
        plgpu.SMEM((chunk,), jnp.int32),
    ) + ((plgpu.SMEM((chunk,), jnp.int32),) if emit_compact_meta else ())
    outs = mgpu_call(
        scatter_kernel,
        out_shape=out_shapes,
        grid=(n_blocks,),
        scratch_types=smem_types,
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(counts, dep_1d, blk_vis_offs)
    return (*outs, vis_count)


def _gather_scan_counts_pallas(
    counts: Array,
    order: Array,
    vis_count: Array | None,
    n_entries: int,
    *,
    inline_meta: bool = False,
) -> tuple[Array, Array, Array]:
    """Gather ``counts[order[0..lim]]`` and inclusive scan via 2048/CTA v4 & single-CTA block scan."""
    block = 256
    items = 8
    chunk = block * items  # 2048 entries per CTA
    n_blocks = cdiv(n_entries, chunk)
    has_vc = vis_count is not None
    vc_arr = (
        jnp.asarray(vis_count, dtype=jnp.int32).reshape(1)
        if has_vc
        else jnp.array([n_entries], dtype=jnp.int32)
    )

    def gather_sum_kernel(cnt_ref, ord_ref, vc_ref, cnt_ord_out, blk_sum_out, s_scan_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 3,
                _REF_WO,
                _REF_WO,
                _REF_RW,
            ),
            return_type=(),
        )
        def _run_gs(ctx, cntr, ordr, vcr, cor, bsr, sscan):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_idx = arith.constant(idx_ty, 0)
            c0_i32 = arith.constant(i32, 0)
            c_nent = arith.constant(i32, n_entries)
            vc = (
                arith.minsi(arith.maxsi(memref_d.load(vcr, [c0_idx]), c0_i32), c_nent)
                if has_vc
                else c_nent
            )
            first = arith.muli(bid_i32, arith.constant(i32, chunk))
            if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, vc), has_else=True)
            with ir.InsertionPoint(if_act.then_block):
                base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
                is_full = arith.cmpi(
                    arith.CmpIPredicate.sle, arith.addi(first, arith.constant(i32, chunk)), vc
                )
                if_full = scf.IfOp(is_full, [i32], has_else=True)
                with ir.InsertionPoint(if_full.then_block):
                    b64 = arith.extsi(i64, base)
                    o0, o1, o2, o3 = _ptx_ld_global_v4_i32(ordr, b64)
                    o4, o5, o6, o7 = _ptx_ld_global_v4_i32(
                        ordr, arith.addi(b64, arith.constant(i64, 4))
                    )
                    c0 = memref_d.load(cntr, [arith.index_cast(idx_ty, o0)])
                    c1 = memref_d.load(cntr, [arith.index_cast(idx_ty, o1)])
                    c2 = memref_d.load(cntr, [arith.index_cast(idx_ty, o2)])
                    c3 = memref_d.load(cntr, [arith.index_cast(idx_ty, o3)])
                    c4 = memref_d.load(cntr, [arith.index_cast(idx_ty, o4)])
                    c5 = memref_d.load(cntr, [arith.index_cast(idx_ty, o5)])
                    c6 = memref_d.load(cntr, [arith.index_cast(idx_ty, o6)])
                    c7 = memref_d.load(cntr, [arith.index_cast(idx_ty, o7)])
                    _ptx_st_global_v4_i32(c0, c1, c2, c3, cor, b64)
                    _ptx_st_global_v4_i32(
                        c4, c5, c6, c7, cor, arith.addi(b64, arith.constant(i64, 4))
                    )
                    if inline_meta:
                        d0, d1, d2, d3 = (_mlir_decode_inline_count(x) for x in (c0, c1, c2, c3))
                        d4, d5, d6, d7 = (_mlir_decode_inline_count(x) for x in (c4, c5, c6, c7))
                    else:
                        d0, d1, d2, d3, d4, d5, d6, d7 = c0, c1, c2, c3, c4, c5, c6, c7
                    s_lo = arith.addi(arith.addi(d0, d1), arith.addi(d2, d3))
                    s_hi = arith.addi(arith.addi(d4, d5), arith.addi(d6, d7))
                    scf.yield_([arith.addi(s_lo, s_hi)])
                with ir.InsertionPoint(if_full.else_block):
                    acc = c0_i32
                    for s in range(items):
                        j_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                        if_in = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, j_v, vc), [i32], has_else=True
                        )
                        with ir.InsertionPoint(if_in.then_block):
                            j_idx = arith.index_cast(idx_ty, j_v)
                            fid = memref_d.load(ordr, [j_idx])
                            c_v = memref_d.load(cntr, [arith.index_cast(idx_ty, fid)])
                            memref_d.store(c_v, cor, [j_idx])
                            scf.yield_([_mlir_decode_inline_count(c_v) if inline_meta else c_v])
                        with ir.InsertionPoint(if_in.else_block):
                            scf.yield_([c0_i32])
                        acc = arith.addi(acc, if_in.results[0])
                    scf.yield_([acc])
                _, tot = _mlir_exclusive_scan_256(
                    if_full.results[0], sscan, lane_i32, warp_i32, trailing_barrier=False
                )
                if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0.then_block):
                    memref_d.store(tot, bsr, [bid])
                    scf.yield_([])
                scf.yield_([])
            with ir.InsertionPoint(if_act.else_block):
                if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0.then_block):
                    memref_d.store(c0_i32, bsr, [bid])
                    scf.yield_([])
                scf.yield_([])

        _run_gs(cnt_ref, ord_ref, vc_ref, cnt_ord_out, blk_sum_out, s_scan_ref)

    counts_ord, blk_sum = mgpu_call(
        gather_sum_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_entries,), jnp.int32),
            jax.ShapeDtypeStruct((n_blocks + 1,), jnp.int32),
        ),
        grid=(n_blocks,),
        scratch_types=(plgpu.SMEM((8,), jnp.int32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(counts, order, vc_arr)
    blk_offs, pair_count = _scan_block_sums_pallas(blk_sum, vc_arr, n_entries, chunk)

    def scan_active_kernel(cnt_ord_ref, blk_off_ref, vc_ref, end_off_out, s_scan_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 3,
                _REF_WO,
                _REF_RW,
            ),
            return_type=(),
        )
        def _run_sa(ctx, cor, bor, vcr, eor, sscan):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_idx = arith.constant(idx_ty, 0)
            c0_i32 = arith.constant(i32, 0)
            c_nent = arith.constant(i32, n_entries)
            vc = (
                arith.minsi(arith.maxsi(memref_d.load(vcr, [c0_idx]), c0_i32), c_nent)
                if has_vc
                else c_nent
            )
            first = arith.muli(bid_i32, arith.constant(i32, chunk))
            if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, vc))
            with ir.InsertionPoint(if_act.then_block):
                b_base = memref_d.load(bor, [bid])
                base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
                is_full = arith.cmpi(
                    arith.CmpIPredicate.sle, arith.addi(first, arith.constant(i32, chunk)), vc
                )
                if_full = scf.IfOp(is_full, has_else=True)
                with ir.InsertionPoint(if_full.then_block):
                    b64 = arith.extsi(i64, base)
                    v0, v1, v2, v3 = _ptx_ld_global_v4_i32(cor, b64)
                    v4, v5, v6, v7 = _ptx_ld_global_v4_i32(
                        cor, arith.addi(b64, arith.constant(i64, 4))
                    )
                    if inline_meta:
                        v0, v1, v2, v3 = (_mlir_decode_inline_count(x) for x in (v0, v1, v2, v3))
                        v4, v5, v6, v7 = (_mlir_decode_inline_count(x) for x in (v4, v5, v6, v7))
                    sum8 = arith.addi(
                        arith.addi(arith.addi(v0, v1), arith.addi(v2, v3)),
                        arith.addi(arith.addi(v4, v5), arith.addi(v6, v7)),
                    )
                    pref, _ = _mlir_exclusive_scan_256(
                        sum8, sscan, lane_i32, warp_i32, trailing_barrier=False
                    )
                    r0 = arith.addi(arith.addi(b_base, pref), v0)
                    r1 = arith.addi(r0, v1)
                    r2 = arith.addi(r1, v2)
                    r3 = arith.addi(r2, v3)
                    r4 = arith.addi(r3, v4)
                    r5 = arith.addi(r4, v5)
                    r6 = arith.addi(r5, v6)
                    r7 = arith.addi(r6, v7)
                    _ptx_st_global_v4_i32(r0, r1, r2, r3, eor, b64)
                    _ptx_st_global_v4_i32(
                        r4, r5, r6, r7, eor, arith.addi(b64, arith.constant(i64, 4))
                    )
                    scf.yield_([])
                with ir.InsertionPoint(if_full.else_block):
                    vals: list[ir.Value] = []
                    js: list[ir.Value] = []
                    acc = c0_i32
                    for s in range(items):
                        j_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                        js.append(j_v)
                        if_in = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, j_v, vc), [i32], has_else=True
                        )
                        with ir.InsertionPoint(if_in.then_block):
                            c_raw = memref_d.load(cor, [arith.index_cast(idx_ty, j_v)])
                            scf.yield_([_mlir_decode_inline_count(c_raw) if inline_meta else c_raw])
                        with ir.InsertionPoint(if_in.else_block):
                            scf.yield_([c0_i32])
                        cv = if_in.results[0]
                        vals.append(cv)
                        acc = arith.addi(acc, cv)
                    pref, _ = _mlir_exclusive_scan_256(
                        acc, sscan, lane_i32, warp_i32, trailing_barrier=False
                    )
                    run = arith.addi(b_base, pref)
                    for s in range(items):
                        run = arith.addi(run, vals[s])
                        j_v = js[s]
                        if_st = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, j_v, vc))
                        with ir.InsertionPoint(if_st.then_block):
                            memref_d.store(run, eor, [arith.index_cast(idx_ty, j_v)])
                            scf.yield_([])
                    scf.yield_([])
                scf.yield_([])

        _run_sa(cnt_ord_ref, blk_off_ref, vc_ref, end_off_out, s_scan_ref)

    end_offsets_ord = mgpu_call(
        scan_active_kernel,
        out_shape=jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        grid=(n_blocks,),
        scratch_types=(plgpu.SMEM((8,), jnp.int32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(counts_ord, blk_offs, vc_arr)
    return counts_ord, end_offsets_ord, pair_count


def _fill_tail_pallas(
    tile_keys: Array, flatten_ids: Array, pair_count: Array, max_pairs: int
) -> tuple[Array, Array]:
    block = 256
    unroll = 4
    step = block * unroll

    def kernel(keys_in_ref, fids_in_ref, pc_ref, keys_out_ref, fids_out_ref):
        del keys_in_ref, fids_in_ref

        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_WO,
                _REF_WO,
            ),
            return_type=(),
        )
        def _run_tail(ctx, pcr, okr, ofr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            c0_idx = arith.constant(idx_ty, 0)
            c0_i32 = arith.constant(i32, 0)
            c_maxp = arith.constant(i32, max_pairs)
            cm1 = arith.constant(i32, -1)
            cnt = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_maxp)
            base = arith.addi(
                cnt, arith.addi(arith.muli(bid_i32, arith.constant(i32, step)), tid_i32)
            )
            if_any = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, base, c_maxp))
            with ir.InsertionPoint(if_any.then_block):
                for u in range(unroll):
                    off = base if u == 0 else arith.addi(base, arith.constant(i32, u * block))
                    if_o = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, off, c_maxp))
                    with ir.InsertionPoint(if_o.then_block):
                        o_idx = arith.index_cast(idx_ty, off)
                        memref_d.store(cm1, okr, [o_idx])
                        memref_d.store(cm1, ofr, [o_idx])
                        scf.yield_([])
                scf.yield_([])

        _run_tail(pc_ref, keys_out_ref, fids_out_ref)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((max_pairs,), jnp.uint32),
            jax.ShapeDtypeStruct((max_pairs,), jnp.int32),
        ),
        grid=(cdiv(max_pairs, step),),
        input_output_aliases={0: 0, 1: 1},
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(tile_keys, flatten_ids, jnp.asarray(pair_count, jnp.int32).reshape(1))


def isect_offset_encode_pallas(
    isect_ids: Array,
    n_images: int,
    tile_width: int,
    tile_height: int,
    *,
    pair_count: Array | None = None,
) -> Array:
    """Pallas Mosaic GPU barrier-free 256-thread tile offset encoder."""
    num_tiles = tile_width * tile_height
    total_tiles = n_images * num_tiles
    tile_n_bits = bits_for_count(num_tiles)
    n_isects = int(isect_ids.shape[0])
    is_i64 = isect_ids.dtype in (jnp.int64, jnp.uint64)
    is_u16 = isect_ids.dtype == jnp.uint16
    out_dtype = jnp.int64 if jax.config.jax_enable_x64 else jnp.int32
    if total_tiles == 0 or n_isects == 0:
        return jnp.zeros((n_images, tile_height, tile_width), dtype=out_dtype)

    ids_in = (
        jax.lax.bitcast_convert_type(isect_ids.astype(jnp.uint64), jnp.uint32).reshape(-1)
        if is_i64
        else (isect_ids.reshape(-1) if is_u16 else isect_ids.astype(jnp.uint32).reshape(-1))
    )
    has_pc = pair_count is not None
    pc_in = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )
    block = 256

    def kernel(ids_ref, pc_ref, out_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RO,
                _REF_WO,
            ),
            return_type=(),
        )
        def _run_enc(ctx, idsr, pcr, outr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            t = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c_ntiles = arith.constant(i32, num_tiles)
            c_nis = arith.constant(i32, n_isects)

            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, t, arith.constant(i32, total_tiles))
            )
            with ir.InsertionPoint(if_in.then_block):
                if n_images == 1:
                    qkey = t
                else:
                    img_id = arith.divui(t, c_ntiles)
                    tile_id = arith.subi(t, arith.muli(img_id, c_ntiles))
                    qkey = arith.ori(
                        img_id
                        if tile_n_bits == 0
                        else arith.shli(img_id, arith.constant(i32, tile_n_bits)),
                        tile_id,
                    )
                hi0 = (
                    arith.minsi(
                        arith.maxsi(memref_d.load(pcr, [arith.constant(idx_ty, 0)]), c0_i32), c_nis
                    )
                    if has_pc
                    else c_nis
                )
                # Independent per-thread binary search — ZERO CTA barriers!
                w_bs = scf.WhileOp([i32, i32], [c0_i32, hi0])
                wb = w_bs.before.blocks.append(i32, i32)
                wa = w_bs.after.blocks.append(i32, i32)
                with ir.InsertionPoint(wb):
                    scf.ConditionOp(
                        arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], wb.arguments[1]),
                        list(wb.arguments),
                    )
                with ir.InsertionPoint(wa):
                    lo_v, hi_v = wa.arguments
                    mid = arith.shrui(arith.addi(lo_v, hi_v), c1_i32)
                    if is_i64:
                        m_idx = arith.index_cast(
                            idx_ty, arith.addi(arith.shli(mid, c1_i32), c1_i32)
                        )
                    else:
                        m_idx = arith.index_cast(idx_ty, mid)
                    raw_k = memref_d.load(idsr, [m_idx])
                    k_mid = arith.extui(i32, raw_k) if is_u16 else raw_k
                    go_r = arith.cmpi(arith.CmpIPredicate.ult, k_mid, qkey)
                    lo_n = arith.select(go_r, arith.addi(mid, c1_i32), lo_v)
                    hi_n = arith.select(go_r, hi_v, mid)
                    scf.yield_([lo_n, hi_n])
                memref_d.store(w_bs.results[0], outr, [arith.index_cast(idx_ty, t)])
                scf.yield_([])

        _run_enc(ids_ref, pc_ref, out_ref)

    offsets = mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((total_tiles,), jnp.int32),
        grid=(cdiv(total_tiles, block),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(ids_in, pc_in)
    return offsets.astype(out_dtype).reshape(n_images, tile_height, tile_width)


def isect_tiles_pallas(
    means2d: Array,
    radii: Array,
    depths: Array,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    sort: bool = True,
    packed: bool = False,
    n_images: int | None = None,
    image_ids: Array | None = None,
    conics: Array | None = None,
    opacities: Array | None = None,
    *,
    max_isects: int | None = None,
    skip_tail: bool = False,
    return_pair_count: bool = False,
    return_required: bool = False,
    coalesced_emit: bool | None = None,
    return_det_perm: bool = False,
    return_compact_vis: bool = False,
    ell_means2d: Array | None = None,
    lp_filter_inv_sq: float | None = None,
    precomputed_counts: tuple[Array, bool] | None = None,
    packed_aos: Array | None = None,
):
    """Pallas Mosaic GPU tile intersection matching isect_tiles_cute semantics 1:1.

    ``return_det_perm=True`` appends the ``DetPerm`` row layout of the sorted pairs for the
    deterministic rasterizer backward, or ``None`` without pairs or without a depth-first sort.
    The pairs are emitted Gaussian-major in depth order before the stable sort by tile, so
    sorting the pre-sort index as the payload gives the layout at the cost of one gather.

    ``return_compact_vis=True`` (when eligible: compacted depth-first sort, unpacked, non-x64,
    padded arena, and ``return_det_perm=False``) emits monotonically ascending compact visible
    indices in ``[0, vis_count)`` directly into ``flatten_ids`` and appends ``(vis_ids, vis_count)``
    (or ``None`` if compaction was not activated).
    """

    def _out(
        res: tuple, perm: DetPerm | None = None, comp: tuple[Array, Array] | None = None
    ) -> tuple:
        if return_det_perm:
            res = (*res, perm)
        if return_compact_vis:
            res = (*res, comp)
        return res

    x64 = bool(jax.config.jax_enable_x64)
    key_dtype = jnp.int64 if x64 else jnp.uint32
    orig_shape = depths.shape
    n_entries = int(depths.size)
    if n_entries == 0:
        res_empty = (
            jnp.zeros(orig_shape, dtype=jnp.int32),
            jnp.zeros((0,), dtype=key_dtype),
            jnp.zeros((0,), dtype=jnp.int32),
        )
        if return_required:
            return _out(
                (*res_empty, jnp.zeros((1,), dtype=jnp.int32), jnp.zeros((1,), dtype=jnp.int32))
            )
        if return_pair_count:
            return _out((*res_empty, jnp.zeros((1,), dtype=jnp.int32)))
        return _out(res_empty)

    n_gauss_per_img = 1 if packed else int(depths.shape[-1])
    n_imgs_total = (
        int(n_images)
        if (packed and n_images is not None)
        else (1 if packed else max(n_entries // max(n_gauss_per_img, 1), 1))
    )
    use_aos_geom = bool(packed_aos is not None and ell_means2d is None)
    use_accutile = (conics is not None and opacities is not None) or use_aos_geom
    tile_n_bits = bits_for_count(tile_width * tile_height)
    num_tile_keys = max(n_imgs_total << tile_n_bits, 1)

    if use_aos_geom:
        assert packed_aos is not None
        m2d_1d = packed_aos.astype(jnp.float32).reshape(-1)
        con_1d = jnp.zeros((1,), jnp.float32)
        opa_1d = jnp.zeros((1,), jnp.float32)
    else:
        m2d_1d = means2d.astype(jnp.float32).reshape(-1)
        con_1d = (
            conics.astype(jnp.float32).reshape(-1) if use_accutile else jnp.zeros((1,), jnp.float32)
        )
        opa_1d = (
            opacities.astype(jnp.float32).reshape(-1)
            if use_accutile
            else jnp.zeros((1,), jnp.float32)
        )
    rad_1d = radii.astype(jnp.int32).reshape(-1)
    dep_1d = depths.astype(jnp.float32).reshape(-1)
    img_1d = (
        image_ids.astype(jnp.int32).reshape(-1)
        if (packed and image_ids is not None)
        else jnp.zeros((1,), jnp.int32)
    )

    ell_m2d_1d = (
        ell_means2d.astype(jnp.float32).reshape(-1)
        if (use_accutile and ell_means2d is not None)
        else None
    )
    use_depth_first = sort and num_tile_keys <= (1 << 24)
    is_padded_call = max_isects is not None or isinstance(depths, jax.core.Tracer)
    want_compact_emit = (
        return_compact_vis
        and is_padded_call
        and use_depth_first
        and (not packed)
        and (not return_det_perm)
        and (not x64)
    )
    eff_coalesced = (not use_accutile) if coalesced_emit is None else bool(coalesced_emit)
    compact_thresh = _COMPACT_VIS_IDS_MIN if want_compact_emit else _COMPACT_DEPTH_MIN
    has_lp = bool(use_accutile and lp_filter_inv_sq is not None and lp_filter_inv_sq > 0.0)
    use_inline_meta = should_use_inline_meta_3dgs(
        n_entries,
        n_imgs_total,
        tile_width,
        tile_height,
        sort=sort,
        packed=packed,
        x64=x64,
        use_accutile=use_accutile,
        has_lp=has_lp,
        is_padded_call=is_padded_call,
        return_det_perm=return_det_perm,
        return_compact_vis=return_compact_vis,
        coalesced_emit=coalesced_emit,
    )
    if (
        precomputed_counts is not None
        and use_accutile
        and (((not has_lp) and (ell_m2d_1d is None)) or (has_lp and (ell_m2d_1d is not None)))
        and bool(precomputed_counts[1]) == use_inline_meta
        and int(precomputed_counts[0].size) == n_entries
    ):
        counts = jax.lax.stop_gradient(precomputed_counts[0]).astype(jnp.int32).reshape(-1)
    else:
        counts = _count_tiles_pallas(
            m2d_1d,
            rad_1d,
            con_1d,
            opa_1d,
            n_entries=n_entries,
            tile_size=tile_size,
            tile_width=tile_width,
            tile_height=tile_height,
            use_accutile=use_accutile,
            ell_m2d_1d=ell_m2d_1d,
            lp_filter_inv_sq=lp_filter_inv_sq,
            inline_meta=use_inline_meta,
            aos_geom=use_aos_geom,
        )

    def _plain_counts() -> Array:
        if not use_inline_meta:
            return counts
        u = counts.astype(jnp.uint32)
        m = jnp.bitwise_and(jnp.right_shift(u, jnp.uint32(16)), jnp.uint32(0x1FF))
        return jnp.where(counts < 0, jax.lax.population_count(m).astype(jnp.int32), counts)

    active_count: Array | None = None
    emit_vis_ids: Array | None = None
    if use_depth_first and n_entries >= compact_thresh:
        if want_compact_emit:
            vis_keys, vis_ids, vis_cnts, vis_count = _compact_vis_depth_pallas(
                counts, dep_1d, n_entries, emit_compact_meta=True, inline_meta=use_inline_meta
            )
            _, order = _radix_sort_pairs_pallas(
                vis_keys,
                jax.lax.empty((n_entries,), jnp.int32),
                vis_count,
                n_entries,
                num_tile_keys=0,
                force_passes=(4, 8),
                implicit_iota_vals=True,
                return_keys=False,
            )
            counts_ord, end_offsets_ord, pair_count = _gather_scan_counts_pallas(
                vis_cnts, order, vis_count, n_entries, inline_meta=use_inline_meta
            )
            emit_vis_ids = vis_ids
        else:
            vis_keys, vis_ids, vis_count = _compact_vis_depth_pallas(
                counts, dep_1d, n_entries, inline_meta=use_inline_meta
            )
            _, order = _radix_sort_pairs_pallas(
                vis_keys,
                vis_ids,
                vis_count,
                n_entries,
                num_tile_keys=0,
                force_passes=(4, 8),
                return_keys=False,
            )
            counts_ord, end_offsets_ord, pair_count = _gather_scan_counts_pallas(
                counts, order, vis_count, n_entries, inline_meta=use_inline_meta
            )
        active_count = vis_count
    elif use_depth_first:
        _, order = jax.lax.sort(
            (dep_1d, jnp.arange(n_entries, dtype=jnp.int32)), num_keys=1, is_stable=True
        )
        if n_entries >= 16384:
            counts_ord, end_offsets_ord, pair_count = _gather_scan_counts_pallas(
                counts, order, None, n_entries
            )
        else:
            counts_ord = counts[order]
            end_offsets_ord = jnp.cumsum(counts_ord, dtype=jnp.int32)
            pair_count = end_offsets_ord[-1]
    else:
        order = jnp.zeros((1,), dtype=jnp.int32)
        counts_ord = counts
        end_offsets_ord = jnp.cumsum(counts_ord, dtype=jnp.int32)
        pair_count = end_offsets_ord[-1]

    slice_exact: int | None = None
    is_padded = max_isects is not None
    if max_isects is None:
        if isinstance(end_offsets_ord, jax.core.Tracer):
            pairs_per_gauss = 64 if tile_size <= 8 else 32
            alloc_pairs = min(
                n_entries * tile_width * tile_height, max(n_entries * pairs_per_gauss, 8192)
            )
            is_padded = True
        else:
            total_isects = int(pair_count)
            if total_isects == 0:
                res_zero = (
                    _plain_counts().reshape(orig_shape),
                    jnp.zeros((0,), dtype=key_dtype),
                    jnp.zeros((0,), dtype=jnp.int32),
                )
                if return_required:
                    return _out(
                        (
                            *res_zero,
                            jnp.zeros((1,), dtype=jnp.int32),
                            jnp.zeros((1,), dtype=jnp.int32),
                        )
                    )
                if return_pair_count:
                    return _out((*res_zero, jnp.zeros((1,), dtype=jnp.int32)))
                return _out(res_zero)
            alloc_pairs = _bucket_pairs(total_isects)
            slice_exact = total_isects
            is_padded = alloc_pairs > total_isects
    else:
        alloc_pairs = int(max_isects)
        if alloc_pairs <= 0:
            res_empty = (
                _plain_counts().reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
            )
            if return_required:
                return _out((*res_empty, jnp.zeros((1,), dtype=jnp.int32), pair_count.reshape(1)))
            if return_pair_count:
                return _out((*res_empty, jnp.zeros((1,), dtype=jnp.int32)))
            return _out(res_empty)

    clamped_pair_count = jnp.minimum(pair_count, jnp.int32(alloc_pairs))
    use_dynamic_radix = use_depth_first and alloc_pairs >= 16384 and num_tile_keys <= (1 << 24)
    use_u16_keys = (
        (not x64)
        and skip_tail
        and use_dynamic_radix
        and num_tile_keys <= 65534
        and slice_exact is None
    )

    tile_keys, flatten_ids = _emit_tiles_pallas(
        m2d_1d,
        rad_1d,
        con_1d,
        opa_1d,
        img_1d,
        order,
        counts_ord,
        end_offsets_ord,
        n_entries=n_entries,
        n_gauss_per_img=n_gauss_per_img,
        packed=packed,
        ordered=use_depth_first,
        tile_size=tile_size,
        tile_width=tile_width,
        tile_height=tile_height,
        tile_n_bits=tile_n_bits,
        max_pairs=alloc_pairs,
        use_accutile=use_accutile,
        key_u16=use_u16_keys,
        coalesced_emit=eff_coalesced,
        active_count=active_count,
        emit_vis_ids_1d=emit_vis_ids,
        ell_m2d_1d=ell_m2d_1d,
        lp_filter_inv_sq=lp_filter_inv_sq,
        inline_meta=use_inline_meta,
        aos_geom=use_aos_geom,
    )

    want_perm = return_det_perm and use_depth_first
    p_sorted: Array | None = None  # pre-sort (Gaussian-major) index of each sorted pair
    if use_dynamic_radix:
        if want_perm:
            presort_fids = flatten_ids
            tile_keys, p_sorted = _radix_sort_pairs_pallas(
                tile_keys,
                jax.lax.empty((alloc_pairs,), jnp.int32),
                clamped_pair_count,
                alloc_pairs,
                num_tile_keys,
                implicit_iota_vals=True,
            )
            flatten_ids = jnp.where(
                jnp.arange(alloc_pairs, dtype=jnp.int32) < clamped_pair_count,
                presort_fids[jnp.clip(p_sorted, 0, alloc_pairs - 1)],
                -1,
            )
        else:
            tile_keys, flatten_ids = _radix_sort_pairs_pallas(
                tile_keys, flatten_ids, clamped_pair_count, alloc_pairs, num_tile_keys
            )
        if is_padded and not skip_tail:
            tile_keys, flatten_ids = _fill_tail_pallas(
                tile_keys, flatten_ids, clamped_pair_count, alloc_pairs
            )
    else:
        if is_padded and (sort or not skip_tail):
            tile_keys, flatten_ids = _fill_tail_pallas(
                tile_keys, flatten_ids, clamped_pair_count, alloc_pairs
            )

        if want_perm:
            presort = jnp.arange(tile_keys.shape[0], dtype=jnp.int32)
            tile_keys, flatten_ids, p_sorted = jax.lax.sort(
                (tile_keys, flatten_ids, presort), num_keys=1, is_stable=True
            )
        elif use_depth_first:
            tile_keys, flatten_ids = jax.lax.sort(
                (tile_keys, flatten_ids), num_keys=1, is_stable=True
            )
        elif sort:
            raw_u32 = jax.lax.bitcast_convert_type(dep_1d[jnp.maximum(flatten_ids, 0)], jnp.uint32)
            depth_keys = raw_u32 ^ jnp.where(
                (raw_u32 >> jnp.uint32(31)) != jnp.uint32(0),
                jnp.uint32(0xFFFFFFFF),
                jnp.uint32(0x80000000),
            )
            if is_padded:
                depth_keys = jnp.where(flatten_ids >= 0, depth_keys, jnp.uint32(0xFFFFFFFF))
            tile_keys, depth_keys, flatten_ids = jax.lax.sort(
                (tile_keys, depth_keys, flatten_ids), num_keys=2, is_stable=True
            )

    if slice_exact is not None:
        tile_keys = tile_keys[:slice_exact]
        flatten_ids = flatten_ids[:slice_exact]
        if p_sorted is not None:
            p_sorted = p_sorted[:slice_exact]

    det_perm: DetPerm | None = None
    if p_sorted is not None:
        # Depth-ordered entry ``i`` emitted its pairs at ``[end_offsets_ord[i-1], end_offsets_ord[i])``
        # (only the first ``active_count`` entries when compacted); pairs past the arena are dropped.
        n_active = (
            jnp.asarray(active_count, dtype=jnp.int32).reshape(1)
            if active_count is not None
            else jnp.full((1,), n_entries, dtype=jnp.int32)
        )
        det_perm = DetPerm(
            rows=p_sorted,
            ends=end_offsets_ord.astype(jnp.int32).reshape(-1),
            seg=order.astype(jnp.int32).reshape(-1),
            limits=jnp.concatenate([n_active, clamped_pair_count.astype(jnp.int32).reshape(1)]),
        )

    if x64:
        depth_keys = jax.lax.bitcast_convert_type(dep_1d[jnp.maximum(flatten_ids, 0)], jnp.uint32)
        if is_padded and slice_exact is None:
            depth_keys = jnp.where(flatten_ids >= 0, depth_keys, jnp.uint32(0xFFFFFFFF))
        isect_ids = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(jnp.int64)
    else:
        isect_ids = tile_keys

    compact_vis = (
        (emit_vis_ids, jnp.asarray(active_count, dtype=jnp.int32).reshape(1))
        if emit_vis_ids is not None and active_count is not None
        else None
    )
    base = (_plain_counts().reshape(orig_shape), isect_ids, flatten_ids)
    if return_required:
        # Unclamped pair count == the ``max_isects`` this input needs to avoid truncation.
        return _out(
            (*base, clamped_pair_count.reshape(1), pair_count.reshape(1)), det_perm, compact_vis
        )
    if return_pair_count:
        return _out((*base, clamped_pair_count.reshape(1)), det_perm, compact_vis)
    return _out(base, det_perm, compact_vis)


__all__ = [
    "conics_from_2dgs_pallas",
    "conics_from_3dgut_pinhole_pallas",
    "isect_offset_encode_pallas",
    "isect_tiles_pallas",
]
