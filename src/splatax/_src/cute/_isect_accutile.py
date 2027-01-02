# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared CuTe DSL AccuTile helpers, constants, and count kernel."""

from __future__ import annotations

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute

from ..constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND
from . import half2
from ._common import (
    _ld_global_v2_f32,
    _ld_global_v4_f32,
    _lg2_approx_ftz,
    _rcp_approx_ftz,
    _sqrt_approx,
)

_TWO_LN2 = 1.3862943611198906


@cute.jit
def _store_tile_key(buf: cute.Tensor, slot, key_v: cutlass.Uint32):
    if cutlass.const_expr(buf.element_type == cutlass.Int16):
        buf[slot] = cutlass.Int16(key_v)
    elif cutlass.const_expr(buf.element_type == cutlass.Uint16):
        buf[slot] = cutlass.Uint16(key_v)
    else:
        buf[slot] = key_v


@cute.jit
def _accutile_chord(px, py, a, b, c, disc, t, is_y, coord):
    pu, pv, coeff = px, py, c
    if is_y:
        pu, pv, coeff = py, px, a
    delta = coord - pu
    # Explicitly rounded, like the discriminant: left to the compiler, each kernel fuses
    # these products into the sums its own way, and the count and emit kernels then
    # disagree on a tile range whose end lies within an ulp of a tile boundary.
    rad = cute.max(
        half2.ffma(delta, half2.fmul(disc, delta), half2.fmul(t, coeff)), cute.Float32(0.0)
    )
    root = _sqrt_approx(rad)
    mid = half2.fmul(-b, delta)
    inv_c = _rcp_approx_ftz(coeff)
    return half2.ffma(half2.fsub(mid, root), inv_c, pv), half2.ffma(
        half2.fadd(mid, root), inv_c, pv
    )


@cute.jit
def _accutile_disc(a, b, c):
    return half2.fsub(half2.fmul(b, b), half2.fmul(a, c))


@cute.jit
def _accutile_span_bounds(emin, emax, v0, v1, tsm1: float, inv_ts: float):
    f_raw = cutlass.Int32(cute.ceil((emin - cute.Float32(tsm1)) * cute.Float32(inv_ts)))
    e_raw = cutlass.Int32(cute.floor(emax * cute.Float32(inv_ts)) + cute.Float32(1.0))
    return cute.min(cute.max(f_raw, v0), v1), cute.min(cute.max(e_raw, v0), v1)


@cute.jit
def _union_spans(ef, ee, df, de):
    el = cute.max(ee - ef, cutlass.Int32(0))
    dl = cute.max(de - df, cutlass.Int32(0))
    e_empty = el == 0
    d_empty = dl == 0
    swap = e_empty or ((not d_empty) and (df < ef))
    e_end = ef + el
    d_end = df + dl
    a0 = df if swap else ef
    ae = d_end if swap else e_end
    b0 = ef if swap else df
    be = e_end if swap else d_end
    l0 = ae - a0
    b_empty = b0 == be
    a1 = cute.max(ae, b0)
    e1 = cute.max(ae, be)
    l1 = cutlass.Int32(0) if b_empty else (e1 - a1)
    return a0, l0, a1, l1, l0 + l1


@cute.jit
def _accutile_ext_setup(
    mx,
    my,
    rx,
    ry,
    emx,
    emy,
    a,
    b,
    c,
    opacity,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tsm1: float,
    inv_ts: float,
    inv_lp_sq: float,
    has_ell: cutlass.Constexpr,
    has_lp: cutlass.Constexpr,
):
    cx0 = cutlass.Int32(0)
    cx1 = cutlass.Int32(tile_width)
    cy0 = cutlass.Int32(0)
    cy1 = cutlass.Int32(tile_height)
    if cutlass.const_expr(has_ell):
        rxf = cute.Float32(rx)
        ryf = cute.Float32(ry)
        cx0 = cute.min(
            cute.max(cutlass.Int32(cute.floor((mx - rxf) * cute.Float32(inv_ts))), 0), tile_width
        )
        cx1 = cute.min(
            cute.max(cutlass.Int32(cute.ceil((mx + rxf) * cute.Float32(inv_ts))), 0), tile_width
        )
        cy0 = cute.min(
            cute.max(cutlass.Int32(cute.floor((my - ryf) * cute.Float32(inv_ts))), 0), tile_height
        )
        cy1 = cute.min(
            cute.max(cutlass.Int32(cute.ceil((my + ryf) * cute.Float32(inv_ts))), 0), tile_height
        )

    disc = _accutile_disc(a, b, c)
    opa_ok = opacity >= cute.Float32(ALPHA_THRESHOLD)
    safe_opa = opacity if opa_ok else cute.Float32(1.0)
    t_log = cute.Float32(_TWO_LN2) * _lg2_approx_ftz(safe_opa * cute.Float32(1.0 / ALPHA_THRESHOLD))
    t = cute.min(t_log, cute.Float32(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND))
    valid = (disc < 0.0) and (a > 0.0) and (c > 0.0) and opa_ok and (t > 0.0)
    safe_disc = disc if valid else cute.Float32(-1.0)
    safe_a = a if valid else cute.Float32(1.0)
    safe_c = c if valid else cute.Float32(1.0)
    inv_disc = (-t) * _rcp_approx_ftz(safe_disc)
    px = emx - cute.Float32(0.5)
    py = emy - cute.Float32(0.5)
    x_ext = _sqrt_approx(cute.max(inv_disc * safe_c, cute.Float32(0.0)))
    y_ext = _sqrt_approx(cute.max(inv_disc * safe_a, cute.Float32(0.0)))
    xmin, xmax = px - x_ext, px + x_ext
    ymin, ymax = py - y_ext, py + y_ext
    x0 = cute.min(
        cute.max(cutlass.Int32(cute.ceil((xmin - cute.Float32(tsm1)) * cute.Float32(inv_ts))), 0),
        tile_width,
    )
    x1 = cute.min(
        cute.max(
            cutlass.Int32(cute.floor((xmax + cute.Float32(tile_size)) * cute.Float32(inv_ts))), 0
        ),
        tile_width,
    )
    y0 = cute.min(
        cute.max(cutlass.Int32(cute.ceil((ymin - cute.Float32(tsm1)) * cute.Float32(inv_ts))), 0),
        tile_height,
    )
    y1 = cute.min(
        cute.max(
            cutlass.Int32(cute.floor((ymax + cute.Float32(tile_size)) * cute.Float32(inv_ts))), 0
        ),
        tile_height,
    )
    if cutlass.const_expr(has_ell):
        x0 = cute.max(x0, cx0)
        x1 = cute.min(x1, cx1)
        y0 = cute.max(y0, cy0)
        y1 = cute.min(y1, cy1)
    valid = valid and (x1 > x0) and (y1 > y0)

    bx_c = b * x_ext * _rcp_approx_ftz(safe_c)
    by_a = b * y_ext * _rcp_approx_ftz(safe_a)
    argmin_x = py + bx_c
    argmax_x = py - bx_c
    argmin_y = px + by_a
    argmax_y = px - by_a
    is_y = (y1 - y0) < (x1 - x0)
    u0 = y0 if is_y else x0
    u1 = y1 if is_y else x1
    v0 = x0 if is_y else y0
    v1 = x1 if is_y else y1
    bu_min = ymin if is_y else xmin
    bu_max = ymax if is_y else xmax
    bv_min = xmin if is_y else ymin
    bv_max = xmax if is_y else ymax
    arg_min = argmin_x if is_y else argmin_y
    arg_max = argmax_x if is_y else argmax_y

    d_valid = False
    d_pu = cute.Float32(0.0)
    d_pv = cute.Float32(0.0)
    r2_lp = cute.Float32(0.0)
    d_u0 = cutlass.Int32(0)
    d_u1 = cutlass.Int32(0)
    d_v0 = cutlass.Int32(0)
    d_v1 = cutlass.Int32(0)
    if cutlass.const_expr(has_lp):
        d_ok = opa_ok and (t > 0.0)
        safe_t = t if d_ok else cute.Float32(0.0)
        r_lp = _sqrt_approx(safe_t * cute.Float32(inv_lp_sq)) * cute.Float32(1.005) + cute.Float32(
            1e-3
        )
        r2_lp = r_lp * r_lp
        dpx = mx - cute.Float32(0.5)
        dpy = my - cute.Float32(0.5)
        dx0, dx1 = _accutile_span_bounds(dpx - r_lp, dpx + r_lp, cx0, cx1, tsm1, inv_ts)
        dy0, dy1 = _accutile_span_bounds(dpy - r_lp, dpy + r_lp, cy0, cy1, tsm1, inv_ts)
        d_valid = d_ok and (dx1 > dx0) and (dy1 > dy0)
        d_pu = dpy if is_y else dpx
        d_pv = dpx if is_y else dpy
        d_u0 = dy0 if is_y else dx0
        d_u1 = dy1 if is_y else dx1
        d_v0 = dx0 if is_y else dy0
        d_v1 = dx1 if is_y else dy1

    any_valid = valid or d_valid
    lu0 = u0
    lu1 = u1
    if cutlass.const_expr(has_lp):
        if valid and d_valid:
            lu0 = cute.min(u0, d_u0)
            lu1 = cute.max(u1, d_u1)
        elif d_valid:
            lu0 = d_u0
            lu1 = d_u1

    return (
        any_valid,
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
        d_valid,
        d_pu,
        d_pv,
        r2_lp,
        d_u0,
        d_u1,
        d_v0,
        d_v1,
        lu0,
        lu1,
    )


@cute.jit
def _accutile_ext_strip_spans(
    u,
    valid,
    px,
    py,
    sa,
    b,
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
    d_valid,
    d_pu,
    d_pv,
    r2_lp,
    d_u0,
    d_u1,
    d_v0,
    d_v1,
    tile_size: int,
    tsm1: float,
    inv_ts: float,
    has_lp: cutlass.Constexpr,
):
    line = cute.Float32(u * tile_size)
    next_line = line + cute.Float32(tile_size)
    ef = cutlass.Int32(0)
    ee = cutlass.Int32(0)
    if valid and u >= u0 and u < u1:
        lmin, lmax = bv_max, bv_min
        if bu_min <= line and line <= bu_max:
            lmin, lmax = _accutile_chord(px, py, sa, b, sc, sdisc, t, is_y, line)
        umin, umax = bv_max, bv_min
        if bu_min <= next_line and next_line <= bu_max:
            umin, umax = _accutile_chord(px, py, sa, b, sc, sdisc, t, is_y, next_line)
        emin = cute.min(lmin, umin)
        emax = cute.max(lmax, umax)
        if line <= arg_min and arg_min < next_line:
            emin = bv_min
        if line <= arg_max and arg_max < next_line:
            emax = bv_max
        ef, ee = _accutile_span_bounds(emin, emax, v0, v1, tsm1, inv_ts)

    if cutlass.const_expr(not has_lp):
        el = cute.max(ee - ef, cutlass.Int32(0))
        return ef, el, cutlass.Int32(0), cutlass.Int32(0), el

    df = cutlass.Int32(0)
    de = cutlass.Int32(0)
    if d_valid and u >= d_u0 and u < d_u1:
        gap = cute.max(line - d_pu, d_pu - (line + cute.Float32(tsm1)))
        du = cute.max(gap, cute.Float32(0.0))
        rem2 = r2_lp - du * du
        if rem2 >= cute.Float32(0.0):
            vh = _sqrt_approx(rem2)
            df, de = _accutile_span_bounds(d_pv - vh, d_pv + vh, d_v0, d_v1, tsm1, inv_ts)
    return _union_spans(ef, ee, df, de)


@cute.jit
def _accutile_ext_process(
    mx,
    my,
    rx,
    ry,
    emx,
    emy,
    a,
    b,
    c,
    opacity,
    img_id,
    flat_id,
    offset,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tile_n_bits: int,
    max_pairs: int,
    tsm1: float,
    inv_ts: float,
    inv_lp_sq: float,
    out_tile_keys,
    out_fids,
    emit: cutlass.Constexpr,
    has_ell: cutlass.Constexpr,
    has_lp: cutlass.Constexpr,
):
    (
        any_valid,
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
        d_valid,
        d_pu,
        d_pv,
        r2_lp,
        d_u0,
        d_u1,
        d_v0,
        d_v1,
        lu0,
        lu1,
    ) = _accutile_ext_setup(
        mx,
        my,
        rx,
        ry,
        emx,
        emy,
        a,
        b,
        c,
        opacity,
        tile_size,
        tile_width,
        tile_height,
        tsm1,
        inv_ts,
        inv_lp_sq,
        has_ell,
        has_lp,
    )
    count = cutlass.Int32(0)
    if any_valid:
        prefix = cutlass.Uint32(img_id) << cutlass.Uint32(tile_n_bits)
        for u in range(lu0, lu1):
            a0, l0, a1, l1, tot = _accutile_ext_strip_spans(
                u,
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
                d_valid,
                d_pu,
                d_pv,
                r2_lp,
                d_u0,
                d_u1,
                d_v0,
                d_v1,
                tile_size,
                tsm1,
                inv_ts,
                has_lp,
            )
            if cutlass.const_expr(emit):
                for p0 in range(l0):
                    slot = offset + count + p0
                    if slot >= 0 and slot < max_pairs:
                        v_cur = a0 + p0
                        tid_v = u * tile_width + v_cur if is_y else v_cur * tile_width + u
                        _store_tile_key(out_tile_keys, slot, prefix | cutlass.Uint32(tid_v))
                        out_fids[slot] = flat_id
                if cutlass.const_expr(has_lp):
                    for p1 in range(l1):
                        slot = offset + count + l0 + p1
                        if slot >= 0 and slot < max_pairs:
                            v_cur = a1 + p1
                            tid_v = u * tile_width + v_cur if is_y else v_cur * tile_width + u
                            _store_tile_key(out_tile_keys, slot, prefix | cutlass.Uint32(tid_v))
                            out_fids[slot] = flat_id
            count += tot
    return count


@cute.jit
def _accutile_process(
    mean_x,
    mean_y,
    a,
    b,
    c,
    opacity,
    img_id,
    flat_id,
    offset,
    tile_size,
    tile_width,
    tile_height,
    tile_n_bits,
    max_pairs,
    out_tile_keys,
    out_fids,
    emit: cutlass.Constexpr,
    inline_meta: cutlass.Constexpr = False,
):
    disc = _accutile_disc(a, b, c)
    count = cutlass.Int32(0)
    if disc < 0.0 and a > 0.0 and c > 0.0 and opacity >= cute.Float32(ALPHA_THRESHOLD):
        t = cute.min(
            cute.Float32(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND),
            cute.Float32(_TWO_LN2) * _lg2_approx_ftz(opacity * cute.Float32(1.0 / ALPHA_THRESHOLD)),
        )
        if t > 0.0:
            inv_ts = _rcp_approx_ftz(cute.Float32(tile_size))
            inv_disc = (-t) * _rcp_approx_ftz(disc)
            px = mean_x - cute.Float32(0.5)
            py = mean_y - cute.Float32(0.5)
            x_ext = _sqrt_approx(cute.max(inv_disc * c, cute.Float32(0.0)))
            y_ext = _sqrt_approx(cute.max(inv_disc * a, cute.Float32(0.0)))
            xmin, xmax = px - x_ext, px + x_ext
            ymin, ymax = py - y_ext, py + y_ext
            x0 = cute.max(0, cute.min(tile_width, cutlass.Int32(cute.floor(xmin * inv_ts))))
            x1 = cute.max(
                0,
                cute.min(
                    tile_width, cutlass.Int32(cute.floor((xmax + cute.Float32(tile_size)) * inv_ts))
                ),
            )
            y0 = cute.max(0, cute.min(tile_height, cutlass.Int32(cute.floor(ymin * inv_ts))))
            y1 = cute.max(
                0,
                cute.min(
                    tile_height,
                    cutlass.Int32(cute.floor((ymax + cute.Float32(tile_size)) * inv_ts)),
                ),
            )
            if x1 > x0 and y1 > y0:
                bx_c = b * x_ext * _rcp_approx_ftz(c)
                by_a = b * y_ext * _rcp_approx_ftz(a)
                argmin_x = py + bx_c
                argmax_x = py - bx_c
                argmin_y = px + by_a
                argmax_y = px - by_a
                is_y = (y1 - y0) < (x1 - x0)
                u0, u1, v0, v1 = x0, x1, y0, y1
                bu_min, bu_max, bv_min, bv_max = xmin, xmax, ymin, ymax
                arg_min, arg_max = argmin_y, argmax_y
                if is_y:
                    u0, u1, v0, v1 = y0, y1, x0, x1
                    bu_min, bu_max, bv_min, bv_max = ymin, ymax, xmin, xmax
                    arg_min, arg_max = argmin_x, argmax_x

                can_inl = False
                fmask = cutlass.Uint32(0)
                if cutlass.const_expr((not emit) and inline_meta):
                    can_inl = (u1 - u0 <= cutlass.Int32(4)) and (v1 - v0 <= cutlass.Int32(4))

                lower_min, lower_max = bv_max, bv_min
                line = cute.Float32(u0 * tile_size)
                if bu_min <= line and line <= bu_max:
                    lower_min, lower_max = _accutile_chord(px, py, a, b, c, disc, t, is_y, line)
                prefix = cutlass.Uint32(img_id) << cutlass.Uint32(tile_n_bits)
                for u in range(u0, u1):
                    next_line = line + cute.Float32(tile_size)
                    upper_min, upper_max = bv_max, bv_min
                    if bu_min <= next_line and next_line <= bu_max:
                        upper_min, upper_max = _accutile_chord(
                            px, py, a, b, c, disc, t, is_y, next_line
                        )
                    emin = cute.min(lower_min, upper_min)
                    emax = cute.max(lower_max, upper_max)
                    if line <= arg_min and arg_min < next_line:
                        emin = bv_min
                    if line <= arg_max and arg_max < next_line:
                        emax = bv_max
                    first = cute.max(v0, cute.min(v1, cutlass.Int32(cute.floor(emin * inv_ts))))
                    end = cute.min(
                        v1,
                        cute.max(v0, cutlass.Int32(cute.floor(emax * inv_ts) + cute.Float32(1.0))),
                    )
                    if cutlass.const_expr(emit):
                        for v in range(first, end):
                            slot = offset + count + (v - first)
                            if slot >= 0 and slot < max_pairs:
                                tid = u * tile_width + v if is_y else v * tile_width + u
                                key_v = prefix | cutlass.Uint32(tid)
                                _store_tile_key(out_tile_keys, slot, key_v)
                                out_fids[slot] = flat_id
                    if end > first:
                        span = end - first
                        count += span
                        if cutlass.const_expr((not emit) and inline_meta):
                            if can_inl:
                                sp_c = cute.min(span, cutlass.Int32(4))
                                v_rel = cute.min(
                                    cute.max(first - v0, cutlass.Int32(0)), cutlass.Int32(3)
                                )
                                u_rel = cute.min(
                                    cute.max(u - u0, cutlass.Int32(0)), cutlass.Int32(3)
                                )
                                v_bits = (
                                    (cutlass.Uint32(1) << cutlass.Uint32(sp_c)) - cutlass.Uint32(1)
                                ) << cutlass.Uint32(v_rel)
                                step_bits = cutlass.Uint32(0)
                                if is_y:
                                    step_bits = v_bits << cutlass.Uint32(u_rel << 2)
                                else:
                                    t_sc = (
                                        v_bits | (v_bits << cutlass.Uint32(6))
                                    ) & cutlass.Uint32(0x0303)
                                    col_pat = (t_sc | (t_sc << cutlass.Uint32(3))) & cutlass.Uint32(
                                        0x1111
                                    )
                                    step_bits = col_pat << cutlass.Uint32(u_rel)
                                fmask = fmask | step_bits
                    lower_min, lower_max = upper_min, upper_max
                    line = next_line
                if cutlass.const_expr((not emit) and inline_meta):
                    if can_inl and fmask != cutlass.Uint32(0):
                        t0 = y0 * tile_width + x0
                        packed_u = (
                            cutlass.Uint32(0x80000000)
                            | (fmask << cutlass.Uint32(15))
                            | cutlass.Uint32(t0)
                        )
                        count = cutlass.Int32(packed_u)
    return count


@cute.jit
def _load_geom_3dgs(
    means2d: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    idx,
    use_aos_geom: cutlass.Constexpr,
):
    """Load (mx, my, a, b, c, op) from either packed 8-float AoS or SoA tensors."""
    if cutlass.const_expr(use_aos_geom):
        base = idx * 8
        mx, my, a, b = _ld_global_v4_f32(means2d.iterator + base)
        c, op = _ld_global_v2_f32(means2d.iterator + base + 4)
        return mx, my, a, b, c, op
    return (
        means2d[idx * 2],
        means2d[idx * 2 + 1],
        conics[idx * 3],
        conics[idx * 3 + 1],
        conics[idx * 3 + 2],
        opacities[idx],
    )


@cute.kernel
def _count_tiles_kernel(
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    ell_means2d: cute.Tensor,
    out_counts: cute.Tensor,
    n_entries: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tsm1: float,
    inv_ts: float,
    inv_lp_sq: float,
    use_accutile: cutlass.Constexpr,
    has_ell: cutlass.Constexpr,
    has_lp: cutlass.Constexpr,
    use_aos_geom: cutlass.Constexpr = False,
    inline_meta: cutlass.Constexpr = False,
):
    tid, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    i = bidx * 256 + tid
    if i < n_entries:
        rx = radii[i * 2]
        ry = radii[i * 2 + 1]
        count = cutlass.Int32(0)
        if rx > 0 and ry > 0:
            if cutlass.const_expr(use_accutile):
                if cutlass.const_expr(has_ell or has_lp):
                    mx = means2d[i * 2]
                    my = means2d[i * 2 + 1]
                    emx = ell_means2d[i * 2] if cutlass.const_expr(has_ell) else mx
                    emy = ell_means2d[i * 2 + 1] if cutlass.const_expr(has_ell) else my
                    count = _accutile_ext_process(
                        mx,
                        my,
                        rx,
                        ry,
                        emx,
                        emy,
                        conics[i * 3],
                        conics[i * 3 + 1],
                        conics[i * 3 + 2],
                        opacities[i],
                        cutlass.Int32(0),
                        cutlass.Int32(0),
                        cutlass.Int32(0),
                        tile_size,
                        tile_width,
                        tile_height,
                        cutlass.Int32(0),
                        cutlass.Int32(0),
                        tsm1,
                        inv_ts,
                        inv_lp_sq,
                        out_counts,
                        out_counts,
                        False,
                        has_ell,
                        has_lp,
                    )
                else:
                    mx, my, a, b, c, op = _load_geom_3dgs(
                        means2d, conics, opacities, i, use_aos_geom
                    )
                    count = _accutile_process(
                        mx,
                        my,
                        a,
                        b,
                        c,
                        op,
                        cutlass.Int32(0),
                        cutlass.Int32(0),
                        cutlass.Int32(0),
                        tile_size,
                        tile_width,
                        tile_height,
                        cutlass.Int32(0),
                        cutlass.Int32(0),
                        out_counts,
                        out_counts,
                        False,
                        inline_meta,
                    )
            else:
                mx = means2d[i * 2]
                my = means2d[i * 2 + 1]
                x0 = cute.max(
                    0, cute.min(tile_width, cutlass.Int32(cute.floor((mx - rx) / tile_size)))
                )
                x1 = cute.max(
                    0, cute.min(tile_width, cutlass.Int32(cute.ceil((mx + rx) / tile_size)))
                )
                y0 = cute.max(
                    0, cute.min(tile_height, cutlass.Int32(cute.floor((my - ry) / tile_size)))
                )
                y1 = cute.max(
                    0, cute.min(tile_height, cutlass.Int32(cute.ceil((my + ry) / tile_size)))
                )
                if x1 > x0 and y1 > y0:
                    count = (x1 - x0) * (y1 - y0)
        out_counts[i] = count


_EMIT_THREADS = 128


_EMIT_WARPS = _EMIT_THREADS // 32


_EMIT_WCAP = 512  # SMEM pairs staged per warp (4 * 512 * 6B = 12KB u16, 16KB u32)


_SPLIT_BIG_LARGE_MIN = 16


_SPLIT_BIG_MIN_ENTRIES = 4096


_SPLIT_BIG_MIN_PAIRS = 16384


@cute.jit
def launch_count_tiles(
    stream: cuda.CUstream,
    means2d: cute.Tensor,
    radii: cute.Tensor,
    conics: cute.Tensor,
    opacities: cute.Tensor,
    ell_means2d: cute.Tensor,
    out_counts: cute.Tensor,
    *,
    n_entries: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    tsm1: float,
    inv_ts: float,
    inv_lp_sq: float,
    use_accutile: cutlass.Constexpr,
    has_ell: cutlass.Constexpr,
    has_lp: cutlass.Constexpr,
    use_aos_geom: cutlass.Constexpr = False,
    inline_meta: cutlass.Constexpr = False,
):
    _count_tiles_kernel(
        means2d,
        radii,
        conics,
        opacities,
        ell_means2d,
        out_counts,
        n_entries,
        tile_size,
        tile_width,
        tile_height,
        tsm1,
        inv_ts,
        inv_lp_sq,
        use_accutile,
        has_ell,
        has_lp,
        use_aos_geom,
        inline_meta,
    ).launch(grid=[(n_entries + 255) // 256, 1, 1], block=[256, 1, 1], stream=stream)
