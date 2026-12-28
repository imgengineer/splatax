# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared AccuTile MLIR setup, span, and count helpers for Pallas isect."""

from __future__ import annotations

from collections.abc import Sequence

from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    math as math_d,
    scf,
)

from ..constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND
from ..kernel_utils import _accutile_tsm1
from ._ptx import (
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v4_f32,
    _ptx_popc,
    _ptx_rcp_approx,
    _ptx_sqrt_approx,
)

_EMIT_WCAP = 256

_LOG2E = 1.4426950408889634


def _mlir_row_conic(conic: Sequence[ir.Value]) -> tuple[ir.Value, ...]:
    """Conic as in the rows of the rasterizers, where 2 to its quadratic form is the fall-off."""
    f32 = ir.F32Type.get()
    factors = (-0.5 * _LOG2E, -_LOG2E, -0.5 * _LOG2E)
    return tuple(arith.mulf(x, arith.constant(f32, k)) for x, k in zip(conic, factors, strict=True))


def _mlir_conic_of_row(scaled: Sequence[ir.Value]) -> tuple[ir.Value, ...]:
    """Conic from :func:`_mlir_row_conic`, which can differ from the original in the last bit.

    If the tile lists are computed from the rows, the numbers of tiles need this conic, too. The
    last bit can decide whether an ellipse reaches a tile.
    """
    f32 = ir.F32Type.get()
    factors = (-2.0 / _LOG2E, -1.0 / _LOG2E, -2.0 / _LOG2E)
    return tuple(
        arith.mulf(x, arith.constant(f32, k)) for x, k in zip(scaled, factors, strict=True)
    )


def _mlir_load_row_geometry(rows: ir.Value, i: ir.Value, stride: int) -> tuple[ir.Value, ...]:
    """2D mean, conic and opacity of Gaussian ``i`` from the rows of the rasterizers."""
    i64 = ir.IntegerType.get_signless(64)
    first = arith.muli(arith.extsi(i64, i), arith.constant(i64, stride))
    mx, my, s0, s1 = _ptx_ld_global_v4_f32(rows, first)
    s2, opacity = _ptx_ld_global_v2_f32(rows, arith.addi(first, arith.constant(i64, 4)))
    return mx, my, *_mlir_conic_of_row((s0, s1, s2)), opacity


def _mlir_load_surfel_geometry(
    rows: ir.Value, ellipses: ir.Value, i: ir.Value, stride: int
) -> tuple[ir.Value, ...]:
    """2D mean, opacity, center and conic of the ellipse, and radii (int32) of surfel ``i``.

    They come from two results of :func:`.projection_2dgs.project_rows_2dgs_pallas`.
    """
    i32, i64 = (ir.IntegerType.get_signless(bits) for bits in (32, 64))
    i = arith.extsi(i64, i)
    first = arith.muli(i, arith.constant(i64, stride))
    _, mx, my, opacity = _ptx_ld_global_v4_f32(rows, arith.addi(first, arith.constant(i64, 8)))
    first = arith.muli(i, arith.constant(i64, 8))
    ex, ey, a, b = _ptx_ld_global_v4_f32(ellipses, first)
    c, rx, ry, _ = _ptx_ld_global_v4_f32(ellipses, arith.addi(first, arith.constant(i64, 4)))
    return mx, my, opacity, ex, ey, a, b, c, *(arith.bitcast(i32, x) for x in (rx, ry))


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
