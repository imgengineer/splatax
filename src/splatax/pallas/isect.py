"""Pallas Mosaic GPU tile intersection (AABB + AccuTile), depth-first sort & offset encode."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.experimental import pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import math as math_d
from jaxlib.mlir.dialects import memref as memref_d

from .._constants import ALPHA_THRESHOLD, GAUSSIAN_EXTEND, bits_for_count
from ._mgpu import (
    _ptx_brev,
    _ptx_clz,
    _ptx_ld_global_v4_i32,
    _ptx_ld_global_v4_u16_as_i32,
    _ptx_rcp_approx,
    _ptx_shfl_idx_i32,
    _ptx_vote_ballot,
    mgpu_call,
)

_NO_REDUCE = plgpu.CompilerParams(reduction_scratch_bytes=0)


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
    valid = arith.andi(
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OLT, disc, c0_f),
            arith.cmpf(arith.CmpFPredicate.OGT, a, c0_f),
        ),
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OGT, c, c0_f),
            arith.cmpf(arith.CmpFPredicate.OGE, opa, c_athr),
        ),
    )
    safe_opa = arith.select(valid, opa, c1_f)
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

    x0 = _clip_i32(arith.mulf(xmin, c_inv_ts), c_tw)
    x1 = _clip_i32(arith.mulf(arith.addf(xmax, c_ts), c_inv_ts), c_tw)
    y0 = _clip_i32(arith.mulf(ymin, c_inv_ts), c_th)
    y1 = _clip_i32(arith.mulf(arith.addf(ymax, c_ts), c_inv_ts), c_th)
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
) -> Array:
    block = 256

    def kernel(m2d_ref, rad_ref, con_ref, opa_ref, out_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                *(plgpu.RefType(write=False),) * 4,
                plgpu.RefType(read=False),
            ),
            return_type=(),
        )
        def _run_count(ctx, m2r, radr, conr, opar, outr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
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
                    mx = memref_d.load(m2r, [g2])
                    my = memref_d.load(m2r, [arith.addi(g2, c1_idx)])
                    c_inv_ts = arith.constant(f32, float(1.0 / tile_size))
                    if use_accutile:
                        g3 = arith.muli(g_idx, c3_idx)
                        a = memref_d.load(conr, [g3])
                        b = memref_d.load(conr, [arith.addi(g3, c1_idx)])
                        c = memref_d.load(conr, [arith.addi(g3, c2_idx)])
                        opa = memref_d.load(opar, [g_idx])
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
                            mx, my, a, b, c, opa, tile_size, tile_width, tile_height
                        )
                        if_v = scf.IfOp(valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_v.then_block):
                            c_ts = arith.constant(f32, float(tile_size))
                            c1_f = arith.constant(f32, 1.0)
                            line0 = arith.mulf(arith.sitofp(f32, u0), c_ts)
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
                            w_op = scf.WhileOp(
                                [i32, f32, f32, f32, i32], [u0, line0, lmin0, lmax0, c0_i32]
                            )
                            wb = w_op.before.blocks.append(i32, f32, f32, f32, i32)
                            wa = w_op.after.blocks.append(i32, f32, f32, f32, i32)
                            with ir.InsertionPoint(wb):
                                scf.ConditionOp(
                                    arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], u1),
                                    list(wb.arguments),
                                )
                            with ir.InsertionPoint(wa):
                                u, line, lmin, lmax, cnt = wa.arguments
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
                                first = arith.minsi(
                                    arith.maxsi(
                                        arith.fptosi(i32, math_d.floor(arith.mulf(emin, c_inv_ts))),
                                        v0,
                                    ),
                                    v1,
                                )
                                end = arith.minsi(
                                    arith.maxsi(
                                        arith.fptosi(
                                            i32,
                                            arith.addf(
                                                math_d.floor(arith.mulf(emax, c_inv_ts)), c1_f
                                            ),
                                        ),
                                        v0,
                                    ),
                                    v1,
                                )
                                span = arith.maxsi(arith.subi(end, first), c0_i32)
                                scf.yield_(
                                    [
                                        arith.addi(u, c1_i32),
                                        next_line,
                                        umin,
                                        umax,
                                        arith.addi(cnt, span),
                                    ]
                                )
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

        _run_count(m2d_ref, rad_ref, con_ref, opa_ref, out_ref)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        grid=(pl.cdiv(n_entries, block),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
    )(m2d_1d, rad_1d, con_1d, opa_1d)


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
    active_count: Array | None = None,
) -> tuple[Array, Array]:
    block = 256
    key_dtype = jnp.uint16 if key_u16 else jnp.uint32
    has_ac = active_count is not None
    ac_in = (
        jnp.asarray(active_count, dtype=jnp.int32).reshape(1)
        if has_ac
        else jnp.array([n_entries], dtype=jnp.int32)
    )

    def kernel(
        m2d_ref,
        rad_ref,
        con_ref,
        opa_ref,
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
                *(plgpu.RefType(write=False),) * 9,
                plgpu.RefType(read=False),
                plgpu.RefType(read=False),
            ),
            return_type=(),
        )
        def _run_emit(ctx, m2r, radr, conr, opar, imgr, ordr, cntr, endr, acr, okr, ofr):
            del ctx
            idx_ty = ir.IndexType.get()
            i16 = ir.IntegerType.get_signless(16)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            cta_first = arith.muli(bid_i32, arith.constant(i32, block))
            j_i32 = arith.addi(cta_first, tid_i32)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c32_i32 = arith.constant(i32, 32)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c3_idx = arith.constant(idx_ty, 3)
            c_tw = arith.constant(i32, tile_width)
            c_th = arith.constant(i32, tile_height)
            c_maxp = arith.constant(i32, max_pairs)
            c_nent = arith.constant(i32, n_entries)
            c_inv_ts = arith.constant(f32, float(1.0 / tile_size))

            lim = (
                arith.minsi(
                    arith.maxsi(memref_d.load(acr, [arith.constant(idx_ty, 0)]), c0_i32), c_nent
                )
                if has_ac
                else c_nent
            )
            if_cta = (
                scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, cta_first, lim)) if has_ac else None
            )
            cta_ctx = ir.InsertionPoint(if_cta.then_block) if if_cta is not None else None
            if cta_ctx is not None:
                cta_ctx.__enter__()

            def _store_key(k_i32: ir.Value, sl_idx: ir.Value) -> None:
                memref_d.store(arith.trunci(i16, k_i32) if key_u16 else k_i32, okr, [sl_idx])

            def _load_meta(
                j_idx_v: ir.Value, cnt_v: ir.Value
            ) -> tuple[ir.Value, ir.Value, ir.Value]:
                end_off = memref_d.load(endr, [j_idx_v])
                base_slot = arith.subi(end_off, cnt_v)
                flat_id = memref_d.load(ordr, [j_idx_v]) if ordered else j_i32
                flat_idx = arith.index_cast(idx_ty, flat_id)
                if packed:
                    img_id = memref_d.load(imgr, [flat_idx])
                else:
                    img_id = arith.divui(flat_id, arith.constant(i32, n_gauss_per_img))
                prefix = (
                    img_id
                    if tile_n_bits == 0
                    else arith.shli(img_id, arith.constant(i32, tile_n_bits))
                )
                return base_slot, flat_id, prefix

            in_range = arith.cmpi(arith.CmpIPredicate.slt, j_i32, lim)
            j_idx = arith.index_cast(idx_ty, j_i32)
            if_cnt = scf.IfOp(in_range, [i32], has_else=True)
            with ir.InsertionPoint(if_cnt.then_block):
                scf.yield_([memref_d.load(cntr, [j_idx])])
            with ir.InsertionPoint(if_cnt.else_block):
                scf.yield_([c0_i32])
            cnt = if_cnt.results[0]

            # Phase A: per-thread fast path for small Gaussians (0 < cnt < 32).
            is_small = arith.andi(
                arith.cmpi(arith.CmpIPredicate.sgt, cnt, c0_i32),
                arith.cmpi(arith.CmpIPredicate.slt, cnt, c32_i32),
            )
            if_sm = scf.IfOp(is_small)
            with ir.InsertionPoint(if_sm.then_block):
                base_slot, flat_id, prefix = _load_meta(j_idx, cnt)
                flat_idx = arith.index_cast(idx_ty, flat_id)
                f2 = arith.muli(flat_idx, c2_idx)
                mx = memref_d.load(m2r, [f2])
                my = memref_d.load(m2r, [arith.addi(f2, c1_idx)])

                if use_accutile:
                    f3 = arith.muli(flat_idx, c3_idx)
                    a = memref_d.load(conr, [f3])
                    b = memref_d.load(conr, [arith.addi(f3, c1_idx)])
                    c = memref_d.load(conr, [arith.addi(f3, c2_idx)])
                    opa = memref_d.load(opar, [flat_idx])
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
                        mx, my, a, b, c, opa, tile_size, tile_width, tile_height
                    )
                    if_v = scf.IfOp(valid)
                    with ir.InsertionPoint(if_v.then_block):
                        c_ts = arith.constant(f32, float(tile_size))
                        c1_f = arith.constant(f32, 1.0)
                        line0 = arith.mulf(arith.sitofp(f32, u0), c_ts)
                        in_ch0 = arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OLE, bu_min, line0),
                            arith.cmpf(arith.CmpFPredicate.OLE, line0, bu_max),
                        )
                        cmin0, cmax0 = _mlir_accutile_chord(
                            px, py, sa, sb, sc, sdisc, t, is_y, line0
                        )
                        lmin0 = arith.select(in_ch0, cmin0, bv_max)
                        lmax0 = arith.select(in_ch0, cmax0, bv_min)

                        uw = scf.WhileOp(
                            [i32, f32, f32, f32, i32], [u0, line0, lmin0, lmax0, base_slot]
                        )
                        u_b = uw.before.blocks.append(i32, f32, f32, f32, i32)
                        u_a = uw.after.blocks.append(i32, f32, f32, f32, i32)
                        with ir.InsertionPoint(u_b):
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.slt, u_b.arguments[0], u1),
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
                            first = arith.minsi(
                                arith.maxsi(
                                    arith.fptosi(i32, math_d.floor(arith.mulf(emin, c_inv_ts))),
                                    v0,
                                ),
                                v1,
                            )
                            end = arith.minsi(
                                arith.maxsi(
                                    arith.fptosi(
                                        i32,
                                        arith.addf(math_d.floor(arith.mulf(emax, c_inv_ts)), c1_f),
                                    ),
                                    v0,
                                ),
                                v1,
                            )
                            v_for = scf.ForOp(first, end, c1_i32, [slot])
                            with ir.InsertionPoint(v_for.body):
                                v_v = v_for.induction_variable
                                sl_v = v_for.inner_iter_args[0]
                                if_cw = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, sl_v, c_maxp))
                                with ir.InsertionPoint(if_cw.then_block):
                                    tid_tile = arith.select(
                                        is_y,
                                        arith.addi(arith.muli(u, c_tw), v_v),
                                        arith.addi(arith.muli(v_v, c_tw), u),
                                    )
                                    sl_idx = arith.index_cast(idx_ty, sl_v)
                                    _store_key(arith.ori(prefix, tid_tile), sl_idx)
                                    memref_d.store(flat_id, ofr, [sl_idx])
                                    scf.yield_([])
                                scf.yield_([arith.addi(sl_v, c1_i32)])
                            scf.yield_(
                                [
                                    arith.addi(u, c1_i32),
                                    next_line,
                                    umin,
                                    umax,
                                    v_for.results[0],
                                ]
                            )
                        scf.yield_([])
                else:
                    rx = arith.sitofp(f32, memref_d.load(radr, [f2]))
                    ry = arith.sitofp(f32, memref_d.load(radr, [arith.addi(f2, c1_idx)]))
                    x0 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.floor(arith.mulf(arith.subf(mx, rx), c_inv_ts))
                            ),
                            c0_i32,
                        ),
                        c_tw,
                    )
                    x1 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.ceil(arith.mulf(arith.addf(mx, rx), c_inv_ts))
                            ),
                            c0_i32,
                        ),
                        c_tw,
                    )
                    y0 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.floor(arith.mulf(arith.subf(my, ry), c_inv_ts))
                            ),
                            c0_i32,
                        ),
                        c_th,
                    )
                    y1 = arith.minsi(
                        arith.maxsi(
                            arith.fptosi(
                                i32, math_d.ceil(arith.mulf(arith.addf(my, ry), c_inv_ts))
                            ),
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
                            if_cw = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, sl_x, c_maxp))
                            with ir.InsertionPoint(if_cw.then_block):
                                sl_idx = arith.index_cast(idx_ty, sl_x)
                                _store_key(arith.ori(prefix, arith.addi(row_base, tx)), sl_idx)
                                memref_d.store(flat_id, ofr, [sl_idx])
                                scf.yield_([])
                            scf.yield_([arith.addi(sl_x, c1_i32)])
                        scf.yield_([x_for.results[0]])
                scf.yield_([])

            # Phase B: warp-cooperative coalesced emit for large Gaussians (cnt >= 32).
            is_big = arith.cmpi(arith.CmpIPredicate.sge, cnt, c32_i32)
            if_bp = scf.IfOp(is_big, [i32, i32, i32], has_else=True)
            with ir.InsertionPoint(if_bp.then_block):
                scf.yield_(list(_load_meta(j_idx, cnt)))
            with ir.InsertionPoint(if_bp.else_block):
                scf.yield_([c0_i32, c0_i32, c0_i32])
            my_base, my_fid, my_pref = if_bp.results[0], if_bp.results[1], if_bp.results[2]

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
                    b_pref = _ptx_shfl_idx_i32(my_pref, src_lane)
                    b_fidx = arith.index_cast(idx_ty, b_fid)
                    b_f2 = arith.muli(b_fidx, c2_idx)
                    b_mx = memref_d.load(m2r, [b_f2])
                    b_my = memref_d.load(m2r, [arith.addi(b_f2, c1_idx)])

                    if use_accutile:
                        b_f3 = arith.muli(b_fidx, c3_idx)
                        b_a = memref_d.load(conr, [b_f3])
                        b_b = memref_d.load(conr, [arith.addi(b_f3, c1_idx)])
                        b_c = memref_d.load(conr, [arith.addi(b_f3, c2_idx)])
                        b_opa = memref_d.load(opar, [b_fidx])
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
                            b_mx, b_my, b_a, b_b, b_c, b_opa, tile_size, tile_width, tile_height
                        )
                        if_bv = scf.IfOp(valid)
                        with ir.InsertionPoint(if_bv.then_block):
                            c_ts = arith.constant(f32, float(tile_size))
                            c1_f = arith.constant(f32, 1.0)
                            line0 = arith.mulf(arith.sitofp(f32, u0), c_ts)
                            in_ch0 = arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OLE, bu_min, line0),
                                arith.cmpf(arith.CmpFPredicate.OLE, line0, bu_max),
                            )
                            cmin0, cmax0 = _mlir_accutile_chord(
                                px, py, sa, sb, sc, sdisc, t, is_y, line0
                            )
                            lmin0 = arith.select(in_ch0, cmin0, bv_max)
                            lmax0 = arith.select(in_ch0, cmax0, bv_min)
                            uw = scf.WhileOp(
                                [i32, f32, f32, f32, i32], [u0, line0, lmin0, lmax0, b_base]
                            )
                            u_b = uw.before.blocks.append(i32, f32, f32, f32, i32)
                            u_a = uw.after.blocks.append(i32, f32, f32, f32, i32)
                            with ir.InsertionPoint(u_b):
                                scf.ConditionOp(
                                    arith.cmpi(arith.CmpIPredicate.slt, u_b.arguments[0], u1),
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
                                first = arith.minsi(
                                    arith.maxsi(
                                        arith.fptosi(i32, math_d.floor(arith.mulf(emin, c_inv_ts))),
                                        v0,
                                    ),
                                    v1,
                                )
                                end = arith.minsi(
                                    arith.maxsi(
                                        arith.fptosi(
                                            i32,
                                            arith.addf(
                                                math_d.floor(arith.mulf(emax, c_inv_ts)), c1_f
                                            ),
                                        ),
                                        v0,
                                    ),
                                    v1,
                                )
                                span = arith.maxsi(arith.subi(end, first), c0_i32)
                                dv_for = scf.ForOp(lane_i32, span, c32_i32)
                                with ir.InsertionPoint(dv_for.body):
                                    dv = dv_for.induction_variable
                                    sl_v = arith.addi(slot, dv)
                                    if_cw = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.slt, sl_v, c_maxp)
                                    )
                                    with ir.InsertionPoint(if_cw.then_block):
                                        v_v = arith.addi(first, dv)
                                        tid_tile = arith.select(
                                            is_y,
                                            arith.addi(arith.muli(u, c_tw), v_v),
                                            arith.addi(arith.muli(v_v, c_tw), u),
                                        )
                                        sl_idx = arith.index_cast(idx_ty, sl_v)
                                        _store_key(arith.ori(b_pref, tid_tile), sl_idx)
                                        memref_d.store(b_fid, ofr, [sl_idx])
                                        scf.yield_([])
                                    scf.yield_([])
                                scf.yield_(
                                    [
                                        arith.addi(u, c1_i32),
                                        next_line,
                                        umin,
                                        umax,
                                        arith.addi(slot, span),
                                    ]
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
                                sl_v = arith.addi(b_base, k_v)
                                if_cw = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, sl_v, c_maxp))
                                with ir.InsertionPoint(if_cw.then_block):
                                    dy_v = arith.divui(k_v, nx)
                                    dx_v = arith.subi(k_v, arith.muli(dy_v, nx))
                                    ty_v = arith.addi(y0, dy_v)
                                    tx_v = arith.addi(x0, dx_v)
                                    sl_idx = arith.index_cast(idx_ty, sl_v)
                                    _store_key(
                                        arith.ori(b_pref, arith.addi(arith.muli(ty_v, c_tw), tx_v)),
                                        sl_idx,
                                    )
                                    memref_d.store(b_fid, ofr, [sl_idx])
                                    scf.yield_([])
                                scf.yield_([])
                            scf.yield_([])
                    scf.yield_([m_next])
                scf.yield_([])
            if cta_ctx is not None:
                scf.yield_([])
                cta_ctx.__exit__(None, None, None)

        _run_emit(
            m2d_ref,
            rad_ref,
            con_ref,
            opa_ref,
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
        grid=(pl.cdiv(n_entries, block),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
    )(m2d_1d, rad_1d, con_1d, opa_1d, img_1d, order, counts_ord, end_offsets_ord, ac_in)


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
        nbr = mgpu.utils.inline_ptx(
            f"shfl.sync.up.b32 $0, $1, {delta}, 0, 0xffffffff;",
            inc,
            result_types=i32,
            has_side_effects=True,
            convergent=True,
        )
        ge = arith.cmpi(arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta))
        inc = arith.select(ge, arith.addi(inc, nbr), inc)
    return inc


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

    if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp_i32, c0_i32))
    with ir.InsertionPoint(if_w0.then_block):
        lt8 = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, c8_i32)
        if_lt8 = scf.IfOp(lt8, [i32], has_else=True)
        with ir.InsertionPoint(if_lt8.then_block):
            scf.yield_([memref_d.load(shared_smem, [arith.index_cast(idx_ty, lane_i32)])])
        with ir.InsertionPoint(if_lt8.else_block):
            scf.yield_([c0_i32])
        w_tot = if_lt8.results[0]
        w_inc = _mlir_warp_scan_inc(w_tot, lane_i32, 3)
        if_st = scf.IfOp(lt8)
        with ir.InsertionPoint(if_st.then_block):
            memref_d.store(
                arith.subi(w_inc, w_tot), shared_smem, [arith.index_cast(idx_ty, lane_i32)]
            )
            scf.yield_([])
        if_tot = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, arith.constant(i32, 7)))
        with ir.InsertionPoint(if_tot.then_block):
            memref_d.store(w_inc, shared_smem, [arith.constant(idx_ty, 8)])
            scf.yield_([])
        scf.yield_([])
    gpu_d.barrier()

    prefix = arith.subi(arith.addi(memref_d.load(shared_smem, [warp_idx]), inc), val_i32)
    total = memref_d.load(shared_smem, [arith.constant(idx_ty, 8)])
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
    """Fused dual 256-thread exclusive scan in 2 barriers (``s_scan`` has 16 int32 slots)."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    c0_i32 = arith.constant(i32, 0)
    c8_i32 = arith.constant(i32, 8)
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

    if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp_i32, c0_i32))
    with ir.InsertionPoint(if_w0.then_block):
        lt8 = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, c8_i32)
        if_lt8 = scf.IfOp(lt8, [i32, i32], has_else=True)
        with ir.InsertionPoint(if_lt8.then_block):
            l_idx = arith.index_cast(idx_ty, lane_i32)
            scf.yield_(
                [memref_d.load(s_scan, [l_idx]), memref_d.load(s_scan, [arith.addi(c8_idx, l_idx)])]
            )
        with ir.InsertionPoint(if_lt8.else_block):
            scf.yield_([c0_i32, c0_i32])
        wa_tot, wb_tot = if_lt8.results[0], if_lt8.results[1]
        wa_inc = _mlir_warp_scan_inc(wa_tot, lane_i32, 3)
        wb_inc = _mlir_warp_scan_inc(wb_tot, lane_i32, 3)
        if_st = scf.IfOp(lt8)
        with ir.InsertionPoint(if_st.then_block):
            l_idx = arith.index_cast(idx_ty, lane_i32)
            memref_d.store(arith.subi(wa_inc, wa_tot), s_scan, [l_idx])
            memref_d.store(arith.subi(wb_inc, wb_tot), s_scan, [arith.addi(c8_idx, l_idx)])
            scf.yield_([])
        scf.yield_([])
    gpu_d.barrier()

    pref_a = arith.subi(arith.addi(memref_d.load(s_scan, [warp_idx]), inc_a), val_a)
    pref_b = arith.subi(
        arith.addi(memref_d.load(s_scan, [arith.addi(c8_idx, warp_idx)]), inc_b), val_b
    )
    return pref_a, pref_b


def _radix_sort_pairs_pallas(
    tile_keys: Array,
    flatten_ids: Array,
    pair_count: Array,
    alloc_pairs: int,
    num_tile_keys: int,
    *,
    force_passes: tuple[int, int] | None = None,
) -> tuple[Array, Array]:
    """Stable 256-thread / 2048-pair LSD radix sort with u16 keys/SMEM, v4 hist & match.any.

    Reuses a single compiled pass across all ``n_passes`` via ``lax.fori_loop`` + dynamic shift.
    """
    if force_passes is not None:
        n_passes, digit_bits = force_passes
    else:
        if num_tile_keys <= 1:
            return tile_keys, flatten_ids
        n_passes, digit_bits = _digit_plan(num_tile_keys)
    key_u16 = tile_keys.dtype == jnp.uint16
    key_dtype = jnp.uint16 if key_u16 else jnp.uint32
    radix_r = 1 << digit_bits  # <= 256 -> fits in 1 single 256-thread wave!
    block = 256
    warps = 8
    items = 8
    chunk = block * items  # 2048 pairs per block (half the blocks!)
    max_blocks = pl.cdiv(alloc_pairs, chunk)
    pc_arr = jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)

    def _hist_pass(k_in: Array, shift_arr: Array) -> Array:
        def kernel(k_ref, pc_ref, sh_ref, h_ref, s_cnt_ref):
            @plgpu.inline_mgpu(
                arg_types=(
                    plgpu.RefType(write=False),
                    plgpu.RefType(write=False),
                    plgpu.RefType(write=False),
                    plgpu.RefType(read=False),
                    plgpu.RefType(),
                ),
                return_type=(),
            )
            def _run_hist(ctx, kr, pcr, shr, hr, scnt):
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
                c1_i32 = arith.constant(i32, 1)
                c_rad_i32 = arith.constant(i32, radix_r)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)
                c_shift = memref_d.load(shr, [c0_idx])
                c_maxb = arith.constant(idx_ty, max_blocks)
                in_rad = (
                    None
                    if radix_r == block
                    else arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_rad_i32)
                )

                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                first = arith.muli(bid_i32, arith.constant(i32, chunk))
                if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, pc))
                with ir.InsertionPoint(if_cta.then_block):
                    if in_rad is not None:
                        if_z = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_z.then_block):
                            memref_d.store(c0_i32, scnt, [tid])
                            scf.yield_([])
                    else:
                        memref_d.store(c0_i32, scnt, [tid])
                    gpu_d.barrier()

                    is_full = arith.cmpi(
                        arith.CmpIPredicate.sle,
                        arith.addi(first, arith.constant(i32, chunk)),
                        pc,
                    )
                    if_full = scf.IfOp(is_full, has_else=True)
                    with ir.InsertionPoint(if_full.then_block):
                        if key_u16:
                            # 1 x ld.global.v4.u32 loads all 8 u16 keys per thread!
                            v4_off = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 3)))
                            pws = _ptx_ld_global_v4_u16_as_i32(kr, arith.extsi(i64, v4_off))
                            c_hi_shift = arith.addi(arith.constant(i32, 16), c_shift)
                            for pw in pws:
                                dig_lo = arith.andi(arith.shrui(pw, c_shift), c_mask_i32)
                                dig_hi = arith.andi(arith.shrui(pw, c_hi_shift), c_mask_i32)
                                memref_d.atomic_rmw(
                                    arith.AtomicRMWKind.addi,
                                    c1_i32,
                                    scnt,
                                    [arith.index_cast(idx_ty, dig_lo)],
                                )
                                memref_d.atomic_rmw(
                                    arith.AtomicRMWKind.addi,
                                    c1_i32,
                                    scnt,
                                    [arith.index_cast(idx_ty, dig_hi)],
                                )
                        else:
                            # Branch-free 128-bit v4 loads: 2 x ld.global.v4.u32 = 8 keys/thread!
                            v4_base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 2)))
                            for s in range(items // 4):
                                off_v = (
                                    v4_base
                                    if s == 0
                                    else arith.addi(v4_base, arith.constant(i32, s * block * 4))
                                )
                                ks = _ptx_ld_global_v4_i32(kr, arith.extsi(i64, off_v))
                                for kv in ks:
                                    dig = arith.andi(arith.shrui(kv, c_shift), c_mask_i32)
                                    memref_d.atomic_rmw(
                                        arith.AtomicRMWKind.addi,
                                        c1_i32,
                                        scnt,
                                        [arith.index_cast(idx_ty, dig)],
                                    )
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
                                memref_d.atomic_rmw(
                                    arith.AtomicRMWKind.addi,
                                    c1_i32,
                                    scnt,
                                    [arith.index_cast(idx_ty, dig)],
                                )
                                scf.yield_([])
                        scf.yield_([])
                    gpu_d.barrier()

                    if in_rad is not None:
                        if_s = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_s.then_block):
                            out_i = arith.addi(arith.muli(tid, c_maxb), bid)
                            memref_d.store(memref_d.load(scnt, [tid]), hr, [out_i])
                            scf.yield_([])
                    else:
                        out_i = arith.addi(arith.muli(tid, c_maxb), bid)
                        memref_d.store(memref_d.load(scnt, [tid]), hr, [out_i])
                    scf.yield_([])

            _run_hist(k_ref, pc_ref, sh_ref, h_ref, s_cnt_ref)

        return mgpu_call(
            kernel,
            out_shape=jax.ShapeDtypeStruct((radix_r * max_blocks,), jnp.int32),
            grid=(max_blocks,),
            scratch_types=(plgpu.SMEM((radix_r,), jnp.int32),),
            num_threads=2,
            compiler_params=_NO_REDUCE,
        )(k_in, pc_arr, shift_arr)

    def _scan_blocks_pass(histograms: Array) -> tuple[Array, Array]:
        def kernel(h_ref, pc_ref, bo_ref, dt_ref, s_scan_ref):
            @plgpu.inline_mgpu(
                arg_types=(
                    plgpu.RefType(write=False),
                    plgpu.RefType(write=False),
                    plgpu.RefType(read=False),
                    plgpu.RefType(read=False),
                    plgpu.RefType(),
                ),
                return_type=(),
            )
            def _run_scan(ctx, hr, pcr, bor, dtr, sscan):
                del ctx
                idx_ty = ir.IndexType.get()
                i32 = ir.IntegerType.get_signless(32)
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                dig = gpu_d.block_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i32 = arith.constant(i32, 0)
                c_block_i32 = arith.constant(i32, block)
                c_maxb = arith.constant(idx_ty, max_blocks)
                dig_base = arith.muli(dig, c_maxb)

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
                    b_v = arith.addi(st_v, tid_i32)
                    in_b = arith.cmpi(arith.CmpIPredicate.slt, b_v, blocks)
                    hb_idx = arith.addi(dig_base, arith.index_cast(idx_ty, b_v))
                    if_ld = scf.IfOp(in_b, [i32], has_else=True)
                    with ir.InsertionPoint(if_ld.then_block):
                        scf.yield_([memref_d.load(hr, [hb_idx])])
                    with ir.InsertionPoint(if_ld.else_block):
                        scf.yield_([c0_i32])
                    pref, tot = _mlir_exclusive_scan_256(
                        if_ld.results[0], sscan, lane_i32, warp_i32, trailing_barrier=True
                    )
                    if_st = scf.IfOp(in_b)
                    with ir.InsertionPoint(if_st.then_block):
                        memref_d.store(arith.addi(carry_v, pref), bor, [hb_idx])
                        scf.yield_([])
                    scf.yield_([arith.addi(st_v, c_block_i32), arith.addi(carry_v, tot)])

                if_dt = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_dt.then_block):
                    memref_d.store(while_op.results[1], dtr, [dig])
                    scf.yield_([])

            _run_scan(h_ref, pc_ref, bo_ref, dt_ref, s_scan_ref)

        return mgpu_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((radix_r * max_blocks,), jnp.int32),
                jax.ShapeDtypeStruct((radix_r,), jnp.int32),
            ),
            grid=(radix_r,),
            scratch_types=(plgpu.SMEM((warps + 1,), jnp.int32),),
            num_threads=2,
            compiler_params=_NO_REDUCE,
        )(histograms, pc_arr)

    def _scatter_pass(
        k_in: Array, v_in: Array, blk_offs: Array, digit_totals: Array, shift_arr: Array
    ) -> tuple[Array, Array]:
        def kernel(
            k_ref,
            v_ref,
            bo_ref,
            dt_ref,
            pc_ref,
            sh_ref,
            k_out,
            v_out,
            s_scan_ref,
            s_wc_ref,
            s_bo_ref,
            s_oo_ref,
            s_sk_ref,
            s_sv_ref,
        ):
            @plgpu.inline_mgpu(
                arg_types=(
                    *(plgpu.RefType(write=False),) * 6,
                    plgpu.RefType(read=False),
                    plgpu.RefType(read=False),
                    *(plgpu.RefType(),) * 6,
                ),
                return_type=(),
            )
            def _run_scatter(
                ctx, kr, vr, bor, dtr, pcr, shr, kout, vout, sscan, swc, sbo, soo, ssk, ssv
            ):
                del ctx
                idx_ty = ir.IndexType.get()
                i16 = ir.IntegerType.get_signless(16)
                i32 = ir.IntegerType.get_signless(32)
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                bid = gpu_d.block_id(gpu_d.Dimension.x)
                tid_i32 = arith.index_cast(i32, tid)
                bid_i32 = arith.index_cast(i32, bid)
                lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
                warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
                c0_idx = arith.constant(idx_ty, 0)
                c0_i16 = arith.constant(i16, 0)
                c0_i32 = arith.constant(i32, 0)
                c1_i32 = arith.constant(i32, 1)
                c_neg1 = arith.constant(i32, -1)
                c_rad_i32 = arith.constant(i32, radix_r)
                c_rad_idx = arith.constant(idx_ty, radix_r)
                c_mask_i32 = arith.constant(i32, radix_r - 1)
                c_alloc = arith.constant(i32, alloc_pairs)
                c_shift = memref_d.load(shr, [c0_idx])
                c_maxb = arith.constant(idx_ty, max_blocks)
                warp_rad = arith.muli(arith.index_cast(idx_ty, warp_i32), c_rad_idx)
                in_rad = (
                    None
                    if radix_r == block
                    else arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_rad_i32)
                )

                pc = arith.minsi(arith.maxsi(memref_d.load(pcr, [c0_idx]), c0_i32), c_alloc)
                first = arith.muli(bid_i32, arith.constant(i32, chunk))
                if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, pc))
                with ir.InsertionPoint(if_cta.then_block):
                    # 1. Zero uint16 warp_counts[8, radix] in 1 wave!
                    if in_rad is not None:
                        if_zw = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_zw.then_block):
                            for w in range(warps):
                                w_off = (
                                    tid
                                    if w == 0
                                    else arith.addi(arith.constant(idx_ty, w * radix_r), tid)
                                )
                                memref_d.store(c0_i16, swc, [w_off])
                            scf.yield_([])
                    else:
                        for w in range(warps):
                            w_off = (
                                tid
                                if w == 0
                                else arith.addi(arith.constant(idx_ty, w * radix_r), tid)
                            )
                            memref_d.store(c0_i16, swc, [w_off])
                    gpu_d.barrier()

                    # 2. Rank 8 consecutive warp waves using match.any.sync.b32 (is_full fast path!)
                    below = arith.subi(arith.shli(c1_i32, lane_i32), c1_i32)
                    warp_base = arith.addi(
                        first, arith.muli(warp_i32, arith.constant(i32, items * 32))
                    )
                    is_full = arith.cmpi(
                        arith.CmpIPredicate.sle,
                        arith.addi(first, arith.constant(i32, chunk)),
                        pc,
                    )
                    own_keys: list[ir.Value] = []
                    own_vals: list[ir.Value] = []
                    own_digs: list[ir.Value] = []
                    own_ranks: list[ir.Value] = []
                    for r in range(items):
                        i_r = arith.addi(
                            arith.addi(warp_base, arith.constant(i32, r * 32)), lane_i32
                        )
                        if_ld = scf.IfOp(
                            arith.ori(is_full, arith.cmpi(arith.CmpIPredicate.slt, i_r, pc)),
                            [i32, i32, i32],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_ld.then_block):
                            i_idx = arith.index_cast(idx_ty, i_r)
                            raw_k = memref_d.load(kr, [i_idx])
                            kv = arith.extui(i32, raw_k) if key_u16 else raw_k
                            vv = memref_d.load(vr, [i_idx])
                            dig_v = arith.andi(arith.shrui(kv, c_shift), c_mask_i32)
                            scf.yield_([kv, vv, dig_v])
                        with ir.InsertionPoint(if_ld.else_block):
                            scf.yield_([c0_i32, c0_i32, c_neg1])
                        kv_r, vv_r, dig_r = if_ld.results[0], if_ld.results[1], if_ld.results[2]

                        peers = mgpu.utils.inline_ptx(
                            "match.any.sync.b32 $0, $1, 0xffffffff;",
                            dig_r,
                            result_types=i32,
                            has_side_effects=True,
                            convergent=True,
                        )
                        lt_mask = arith.andi(peers, below)
                        dig_ok = arith.cmpi(arith.CmpIPredicate.sge, dig_r, c0_i32)
                        wc_slot = arith.addi(warp_rad, arith.index_cast(idx_ty, dig_r))

                        if_rk = scf.IfOp(dig_ok, [i32], has_else=True)
                        with ir.InsertionPoint(if_rk.then_block):
                            lt_cnt = mgpu.utils.inline_ptx(
                                "popc.b32 $0, $1;", lt_mask, result_types=i32
                            )
                            wc_cur = arith.extui(i32, memref_d.load(swc, [wc_slot]))
                            scf.yield_([arith.addi(wc_cur, lt_cnt)])
                        with ir.InsertionPoint(if_rk.else_block):
                            scf.yield_([c0_i32])
                        rank_r = if_rk.results[0]
                        mgpu.utils.warp_barrier()

                        is_leader = arith.andi(
                            dig_ok, arith.cmpi(arith.CmpIPredicate.eq, lt_mask, c0_i32)
                        )
                        if_up = scf.IfOp(is_leader)
                        with ir.InsertionPoint(if_up.then_block):
                            tot_p = mgpu.utils.inline_ptx(
                                "popc.b32 $0, $1;", peers, result_types=i32
                            )
                            wc_new = arith.addi(
                                arith.extui(i32, memref_d.load(swc, [wc_slot])), tot_p
                            )
                            memref_d.store(arith.trunci(i16, wc_new), swc, [wc_slot])
                            scf.yield_([])
                        mgpu.utils.warp_barrier()

                        own_keys.append(kv_r)
                        own_vals.append(vv_r)
                        own_digs.append(dig_r)
                        own_ranks.append(rank_r)
                    gpu_d.barrier()

                    # 3+4. Fused 1-wave dual scan for block offsets (sbo) AND global offsets (soo)!
                    if in_rad is not None:
                        if_tot = scf.IfOp(in_rad, [i32, i32], has_else=True)
                        with ir.InsertionPoint(if_tot.then_block):
                            tot_w = c0_i32
                            for w in range(warps):
                                wc_off = (
                                    tid
                                    if w == 0
                                    else arith.addi(arith.constant(idx_ty, w * radix_r), tid)
                                )
                                p_w = arith.extui(i32, memref_d.load(swc, [wc_off]))
                                memref_d.store(arith.trunci(i16, tot_w), swc, [wc_off])
                                tot_w = arith.addi(tot_w, p_w)
                            scf.yield_([tot_w, memref_d.load(dtr, [tid])])
                        with ir.InsertionPoint(if_tot.else_block):
                            scf.yield_([c0_i32, c0_i32])
                        val_blk, val_dt = if_tot.results[0], if_tot.results[1]
                    else:
                        tot_w = c0_i32
                        for w in range(warps):
                            wc_off = (
                                tid
                                if w == 0
                                else arith.addi(arith.constant(idx_ty, w * radix_r), tid)
                            )
                            p_w = arith.extui(i32, memref_d.load(swc, [wc_off]))
                            memref_d.store(arith.trunci(i16, tot_w), swc, [wc_off])
                            tot_w = arith.addi(tot_w, p_w)
                        val_blk = tot_w
                        val_dt = memref_d.load(dtr, [tid])

                    pref_b, pref_o = _mlir_dual_exclusive_scan_256(
                        val_blk, val_dt, sscan, lane_i32, warp_i32
                    )
                    if in_rad is not None:
                        if_so = scf.IfOp(in_rad)
                        with ir.InsertionPoint(if_so.then_block):
                            memref_d.store(arith.trunci(i16, pref_b), sbo, [tid])
                            h_idx = arith.addi(arith.muli(tid, c_maxb), bid)
                            memref_d.store(
                                arith.addi(pref_o, memref_d.load(bor, [h_idx])), soo, [tid]
                            )
                            scf.yield_([])
                    else:
                        memref_d.store(arith.trunci(i16, pref_b), sbo, [tid])
                        h_idx = arith.addi(arith.muli(tid, c_maxb), bid)
                        memref_d.store(arith.addi(pref_o, memref_d.load(bor, [h_idx])), soo, [tid])
                    gpu_d.barrier()

                    # 5. Stage sorted block into SMEM
                    for r in range(items):
                        dig_r = own_digs[r]
                        if_st_sm = scf.IfOp(
                            arith.ori(is_full, arith.cmpi(arith.CmpIPredicate.sge, dig_r, c0_i32))
                        )
                        with ir.InsertionPoint(if_st_sm.then_block):
                            d_idx = arith.index_cast(idx_ty, dig_r)
                            wc_off = arith.addi(warp_rad, d_idx)
                            slot = arith.addi(
                                arith.addi(
                                    arith.extui(i32, memref_d.load(sbo, [d_idx])),
                                    arith.extui(i32, memref_d.load(swc, [wc_off])),
                                ),
                                own_ranks[r],
                            )
                            slot_idx = arith.index_cast(idx_ty, slot)
                            memref_d.store(
                                arith.trunci(i16, own_keys[r]) if key_u16 else own_keys[r],
                                ssk,
                                [slot_idx],
                            )
                            memref_d.store(own_vals[r], ssv, [slot_idx])
                            scf.yield_([])
                    gpu_d.barrier()

                    # 6. Coalesced GMEM scatter (branch-free is_full fast path!)
                    size = arith.minsi(arith.subi(pc, first), arith.constant(i32, chunk))
                    for k in range(items):
                        slot = arith.addi(arith.constant(i32, k * block), tid_i32)
                        if_wr = scf.IfOp(
                            arith.ori(is_full, arith.cmpi(arith.CmpIPredicate.slt, slot, size))
                        )
                        with ir.InsertionPoint(if_wr.then_block):
                            slot_idx = arith.index_cast(idx_ty, slot)
                            raw_sk = memref_d.load(ssk, [slot_idx])
                            key_v = arith.extui(i32, raw_sk) if key_u16 else raw_sk
                            val_v = memref_d.load(ssv, [slot_idx])
                            dig_w = arith.index_cast(
                                idx_ty, arith.andi(arith.shrui(key_v, c_shift), c_mask_i32)
                            )
                            pos = arith.subi(
                                arith.addi(memref_d.load(soo, [dig_w]), slot),
                                arith.extui(i32, memref_d.load(sbo, [dig_w])),
                            )
                            pos_idx = arith.index_cast(idx_ty, pos)
                            memref_d.store(raw_sk, kout, [pos_idx])
                            memref_d.store(val_v, vout, [pos_idx])
                            scf.yield_([])
                    scf.yield_([])

            _run_scatter(
                k_ref,
                v_ref,
                bo_ref,
                dt_ref,
                pc_ref,
                sh_ref,
                k_out,
                v_out,
                s_scan_ref,
                s_wc_ref,
                s_bo_ref,
                s_oo_ref,
                s_sk_ref,
                s_sv_ref,
            )

        return mgpu_call(
            kernel,
            out_shape=(
                jax.ShapeDtypeStruct((alloc_pairs,), key_dtype),
                jax.ShapeDtypeStruct((alloc_pairs,), jnp.int32),
            ),
            grid=(max_blocks,),
            scratch_types=(
                plgpu.SMEM((2 * warps,), jnp.int32),
                plgpu.SMEM((warps * radix_r,), jnp.uint16),
                plgpu.SMEM((radix_r,), jnp.uint16),
                plgpu.SMEM((radix_r,), jnp.int32),
                plgpu.SMEM((chunk,), key_dtype),
                plgpu.SMEM((chunk,), jnp.int32),
            ),
            num_threads=2,
            compiler_params=_NO_REDUCE,
        )(k_in, v_in, blk_offs, digit_totals, pc_arr, shift_arr)

    k, v = tile_keys, flatten_ids
    for p in range(n_passes):
        sh_arr = jnp.array([p * digit_bits], dtype=jnp.int32)
        h = _hist_pass(k, sh_arr)
        blk_offs, digit_totals = _scan_blocks_pass(h)
        k, v = _scatter_pass(k, v, blk_offs, digit_totals, sh_arr)
    return k, v


def _compact_vis_depth_pallas(
    counts: Array, dep_1d: Array, n_entries: int
) -> tuple[Array, Array, Array]:
    """Deterministically compact visible entries (``counts > 0``) into ordered depth keys & ids."""
    block = 256
    items = 4
    chunk = block * items  # 1024 entries per CTA
    n_blocks = pl.cdiv(n_entries, chunk)

    def count_kernel(cnt_ref, blk_vis_ref, s_scan_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                plgpu.RefType(write=False),
                plgpu.RefType(read=False),
                plgpu.RefType(),
            ),
            return_type=(),
        )
        def _run_c(ctx, cntr, bvr, sscan):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c_nent = arith.constant(i32, n_entries)
            base = arith.addi(
                arith.muli(bid_i32, arith.constant(i32, chunk)),
                arith.shli(tid_i32, arith.constant(i32, 2)),
            )
            acc = c0_i32
            for s in range(items):
                idx_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                if_in = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, idx_v, c_nent), [i32], has_else=True
                )
                with ir.InsertionPoint(if_in.then_block):
                    c_v = memref_d.load(cntr, [arith.index_cast(idx_ty, idx_v)])
                    scf.yield_(
                        [
                            arith.select(
                                arith.cmpi(arith.CmpIPredicate.sgt, c_v, c0_i32), c1_i32, c0_i32
                            )
                        ]
                    )
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c0_i32])
                acc = arith.addi(acc, if_in.results[0])
            _, tot = _mlir_exclusive_scan_256(
                acc, sscan, lane_i32, warp_i32, trailing_barrier=False
            )
            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                memref_d.store(tot, bvr, [bid])
                scf.yield_([])

        _run_c(cnt_ref, blk_vis_ref, s_scan_ref)

    blk_vis = mgpu_call(
        count_kernel,
        out_shape=jax.ShapeDtypeStruct((n_blocks,), jnp.int32),
        grid=(n_blocks,),
        scratch_types=(plgpu.SMEM((9,), jnp.int32),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
    )(counts)
    blk_vis_end = jnp.cumsum(blk_vis, dtype=jnp.int32)
    vis_count = blk_vis_end[-1]

    def scatter_kernel(cnt_ref, dep_ref, bve_ref, keys_out, ids_out, s_scan_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                *(plgpu.RefType(write=False),) * 3,
                plgpu.RefType(read=False),
                plgpu.RefType(read=False),
                plgpu.RefType(),
            ),
            return_type=(),
        )
        def _run_s(ctx, cntr, depr, bver, kout, iout, sscan):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c31_i32 = arith.constant(i32, 31)
            c_sign = arith.constant(i32, -2147483648)
            c_nent = arith.constant(i32, n_entries)

            b_end = memref_d.load(bver, [bid])
            if_nz_bid = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.sgt, bid_i32, c0_i32), [i32], has_else=True
            )
            with ir.InsertionPoint(if_nz_bid.then_block):
                scf.yield_(
                    [memref_d.load(bver, [arith.index_cast(idx_ty, arith.subi(bid_i32, c1_i32))])]
                )
            with ir.InsertionPoint(if_nz_bid.else_block):
                scf.yield_([c0_i32])
            b_start = if_nz_bid.results[0]

            if_any = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, b_end, b_start))
            with ir.InsertionPoint(if_any.then_block):
                base = arith.addi(
                    arith.muli(bid_i32, arith.constant(i32, chunk)),
                    arith.shli(tid_i32, arith.constant(i32, 2)),
                )
                flags: list[ir.Value] = []
                idxs: list[ir.Value] = []
                acc = c0_i32
                for s in range(items):
                    idx_v = base if s == 0 else arith.addi(base, arith.constant(i32, s))
                    idxs.append(idx_v)
                    if_in = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.slt, idx_v, c_nent), [i32], has_else=True
                    )
                    with ir.InsertionPoint(if_in.then_block):
                        c_v = memref_d.load(cntr, [arith.index_cast(idx_ty, idx_v)])
                        scf.yield_(
                            [
                                arith.select(
                                    arith.cmpi(arith.CmpIPredicate.sgt, c_v, c0_i32), c1_i32, c0_i32
                                )
                            ]
                        )
                    with ir.InsertionPoint(if_in.else_block):
                        scf.yield_([c0_i32])
                    fl = if_in.results[0]
                    flags.append(fl)
                    acc = arith.addi(acc, fl)

                pref, _ = _mlir_exclusive_scan_256(
                    acc, sscan, lane_i32, warp_i32, trailing_barrier=False
                )
                pos = arith.addi(b_start, pref)
                for s in range(items):
                    idx_v = idxs[s]
                    if_v = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.ne, flags[s], c0_i32), [i32], has_else=True
                    )
                    with ir.InsertionPoint(if_v.then_block):
                        d_f = memref_d.load(depr, [arith.index_cast(idx_ty, idx_v)])
                        d_i = arith.bitcast(i32, d_f)
                        mask = arith.ori(arith.shrsi(d_i, c31_i32), c_sign)
                        key_i = arith.xori(d_i, mask)
                        p_idx = arith.index_cast(idx_ty, pos)
                        memref_d.store(key_i, kout, [p_idx])
                        memref_d.store(idx_v, iout, [p_idx])
                        scf.yield_([arith.addi(pos, c1_i32)])
                    with ir.InsertionPoint(if_v.else_block):
                        scf.yield_([pos])
                    pos = if_v.results[0]
                scf.yield_([])

        _run_s(cnt_ref, dep_ref, bve_ref, keys_out, ids_out, s_scan_ref)

    vis_keys, vis_ids = mgpu_call(
        scatter_kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_entries,), jnp.uint32),
            jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        ),
        grid=(n_blocks,),
        scratch_types=(plgpu.SMEM((9,), jnp.int32),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
    )(counts, dep_1d, blk_vis_end)
    return vis_keys, vis_ids, vis_count


def _gather_scan_counts_pallas(
    counts: Array, order: Array, vis_count: Array, n_entries: int
) -> tuple[Array, Array, Array]:
    """Gather ``counts[order[0..vis_count]]`` and compute inclusive prefix sum over active entries."""
    block = 256
    items = 4
    chunk = block * items  # 1024 entries per CTA
    n_blocks = pl.cdiv(n_entries, chunk)
    vc_arr = jnp.asarray(vis_count, dtype=jnp.int32).reshape(1)

    def gather_sum_kernel(cnt_ref, ord_ref, vc_ref, cnt_ord_out, blk_sum_out, s_scan_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                *(plgpu.RefType(write=False),) * 3,
                plgpu.RefType(read=False),
                plgpu.RefType(read=False),
                plgpu.RefType(),
            ),
            return_type=(),
        )
        def _run_gs(ctx, cntr, ordr, vcr, cor, bsr, sscan):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_idx = arith.constant(idx_ty, 0)
            c0_i32 = arith.constant(i32, 0)
            c_nent = arith.constant(i32, n_entries)
            vc = arith.minsi(arith.maxsi(memref_d.load(vcr, [c0_idx]), c0_i32), c_nent)
            first = arith.muli(bid_i32, arith.constant(i32, chunk))
            if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, vc), has_else=True)
            with ir.InsertionPoint(if_act.then_block):
                base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 2)))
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
                        scf.yield_([c_v])
                    with ir.InsertionPoint(if_in.else_block):
                        scf.yield_([c0_i32])
                    acc = arith.addi(acc, if_in.results[0])
                _, tot = _mlir_exclusive_scan_256(
                    acc, sscan, lane_i32, warp_i32, trailing_barrier=False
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
            jax.ShapeDtypeStruct((n_blocks,), jnp.int32),
        ),
        grid=(n_blocks,),
        scratch_types=(plgpu.SMEM((9,), jnp.int32),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
    )(counts, order, vc_arr)
    blk_end = jnp.cumsum(blk_sum, dtype=jnp.int32)
    pair_count = blk_end[-1]

    def scan_active_kernel(cnt_ord_ref, blk_end_ref, vc_ref, end_off_out, s_scan_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                *(plgpu.RefType(write=False),) * 3,
                plgpu.RefType(read=False),
                plgpu.RefType(),
            ),
            return_type=(),
        )
        def _run_sa(ctx, cor, ber, vcr, eor, sscan):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = gpu_d.block_id(gpu_d.Dimension.x)
            bid_i32 = arith.index_cast(i32, bid)
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            c0_idx = arith.constant(idx_ty, 0)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c_nent = arith.constant(i32, n_entries)
            vc = arith.minsi(arith.maxsi(memref_d.load(vcr, [c0_idx]), c0_i32), c_nent)
            first = arith.muli(bid_i32, arith.constant(i32, chunk))
            if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, first, vc))
            with ir.InsertionPoint(if_act.then_block):
                if_nz = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.sgt, bid_i32, c0_i32), [i32], has_else=True
                )
                with ir.InsertionPoint(if_nz.then_block):
                    scf.yield_(
                        [
                            memref_d.load(
                                ber, [arith.index_cast(idx_ty, arith.subi(bid_i32, c1_i32))]
                            )
                        ]
                    )
                with ir.InsertionPoint(if_nz.else_block):
                    scf.yield_([c0_i32])
                b_base = if_nz.results[0]

                base = arith.addi(first, arith.shli(tid_i32, arith.constant(i32, 2)))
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
                        scf.yield_([memref_d.load(cor, [arith.index_cast(idx_ty, j_v)])])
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

        _run_sa(cnt_ord_ref, blk_end_ref, vc_ref, end_off_out, s_scan_ref)

    end_offsets_ord = mgpu_call(
        scan_active_kernel,
        out_shape=jax.ShapeDtypeStruct((n_entries,), jnp.int32),
        grid=(n_blocks,),
        scratch_types=(plgpu.SMEM((9,), jnp.int32),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
    )(counts_ord, blk_end, vc_arr)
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
                plgpu.RefType(write=False),
                plgpu.RefType(read=False),
                plgpu.RefType(read=False),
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
        grid=(pl.cdiv(max_pairs, step),),
        input_output_aliases={0: 0, 1: 1},
        num_threads=2,
        compiler_params=_NO_REDUCE,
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
                plgpu.RefType(write=False),
                plgpu.RefType(write=False),
                plgpu.RefType(read=False),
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
        grid=(pl.cdiv(total_tiles, block),),
        num_threads=2,
        compiler_params=_NO_REDUCE,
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
):
    """Pallas Mosaic GPU tile intersection matching isect_tiles_cute semantics 1:1."""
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
            return (*res_empty, jnp.zeros((1,), dtype=jnp.int32), jnp.zeros((1,), dtype=jnp.int32))
        if return_pair_count:
            return (*res_empty, jnp.zeros((1,), dtype=jnp.int32))
        return res_empty

    n_gauss_per_img = 1 if packed else int(depths.shape[-1])
    n_imgs_total = (
        int(n_images)
        if (packed and n_images is not None)
        else (1 if packed else max(n_entries // max(n_gauss_per_img, 1), 1))
    )
    use_accutile = conics is not None and opacities is not None
    tile_n_bits = bits_for_count(tile_width * tile_height)
    num_tile_keys = max(n_imgs_total << tile_n_bits, 1)

    m2d_1d = means2d.astype(jnp.float32).reshape(-1)
    rad_1d = radii.astype(jnp.int32).reshape(-1)
    dep_1d = depths.astype(jnp.float32).reshape(-1)
    con_1d = (
        conics.astype(jnp.float32).reshape(-1) if use_accutile else jnp.zeros((1,), jnp.float32)
    )
    opa_1d = (
        opacities.astype(jnp.float32).reshape(-1) if use_accutile else jnp.zeros((1,), jnp.float32)
    )
    img_1d = (
        image_ids.astype(jnp.int32).reshape(-1)
        if (packed and image_ids is not None)
        else jnp.zeros((1,), jnp.int32)
    )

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
    )

    use_depth_first = sort and num_tile_keys <= (1 << 24)
    active_count: Array | None = None
    if use_depth_first and n_entries >= 3_000_000:
        vis_keys, vis_ids, vis_count = _compact_vis_depth_pallas(counts, dep_1d, n_entries)
        _, order = _radix_sort_pairs_pallas(
            vis_keys,
            vis_ids,
            vis_count,
            n_entries,
            num_tile_keys=0,
            force_passes=(4, 8),
        )
        counts_ord, end_offsets_ord, pair_count = _gather_scan_counts_pallas(
            counts, order, vis_count, n_entries
        )
        active_count = vis_count
    elif use_depth_first:
        _, order = jax.lax.sort(
            (dep_1d, jnp.arange(n_entries, dtype=jnp.int32)), num_keys=1, is_stable=True
        )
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
                    counts.reshape(orig_shape),
                    jnp.zeros((0,), dtype=key_dtype),
                    jnp.zeros((0,), dtype=jnp.int32),
                )
                if return_required:
                    return (
                        *res_zero,
                        jnp.zeros((1,), dtype=jnp.int32),
                        jnp.zeros((1,), dtype=jnp.int32),
                    )
                if return_pair_count:
                    return (*res_zero, jnp.zeros((1,), dtype=jnp.int32))
                return res_zero
            alloc_pairs = _bucket_pairs(total_isects)
            slice_exact = total_isects
            is_padded = alloc_pairs > total_isects
    else:
        alloc_pairs = int(max_isects)
        if alloc_pairs <= 0:
            res_empty = (
                counts.reshape(orig_shape),
                jnp.zeros((0,), dtype=key_dtype),
                jnp.zeros((0,), dtype=jnp.int32),
            )
            if return_required:
                return (*res_empty, jnp.zeros((1,), dtype=jnp.int32), pair_count.reshape(1))
            if return_pair_count:
                return (*res_empty, jnp.zeros((1,), dtype=jnp.int32))
            return res_empty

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
        active_count=active_count,
    )

    if use_dynamic_radix:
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

        if use_depth_first:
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

    if x64:
        depth_keys = jax.lax.bitcast_convert_type(dep_1d[jnp.maximum(flatten_ids, 0)], jnp.uint32)
        if is_padded and slice_exact is None:
            depth_keys = jnp.where(flatten_ids >= 0, depth_keys, jnp.uint32(0xFFFFFFFF))
        isect_ids = (tile_keys.astype(jnp.int64) << jnp.int64(32)) | depth_keys.astype(jnp.int64)
    else:
        isect_ids = tile_keys

    if return_required:
        # Unclamped pair count == the ``max_isects`` this input needs to avoid truncation.
        return (
            counts.reshape(orig_shape),
            isect_ids,
            flatten_ids,
            clamped_pair_count.reshape(1),
            pair_count.reshape(1),
        )
    if return_pair_count:
        return counts.reshape(orig_shape), isect_ids, flatten_ids, clamped_pair_count.reshape(1)
    return counts.reshape(orig_shape), isect_ids, flatten_ids


__all__ = ["isect_offset_encode_pallas", "isect_tiles_pallas"]
