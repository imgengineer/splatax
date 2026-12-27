# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU tile intersection (AABB + AccuTile), depth-first sort & offset encode."""

from __future__ import annotations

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

from ..constants import ALPHA_THRESHOLD, bits_for_count
from ..kernel_utils import _accutile_tsm1, _bucket_pairs, _check_isects, _isect_end_offsets
from ._isect_accutile import (
    _mlir_aabb_tile_bounds,
    _mlir_accutile_chord,
    _mlir_accutile_count_3dgs,
    _mlir_accutile_setup,
    _mlir_accutile_span_bounds,
    _mlir_lp_disk_setup,
    _mlir_lp_disk_span,
    _mlir_union_spans,
)
from ._isect_compact import (
    DEPTH_KEY_BITS,
    _compact_vis_depth_pallas,
    _fill_tail_pallas,
    _gather_scan_counts_pallas,
)
from ._isect_emit import _emit_tiles_pallas
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO
from ._ptx import (
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v4_f32,
    _ptx_popc,
    _ptx_vote_ballot,
)
from ._rasterize_3dgs_aux import DetPerm
from .pair_sort import _radix_sort_pairs_pallas

_COMPACT_DEPTH_MIN = 1_000_000


_COMPACT_VIS_IDS_MIN = 1_000_000


def should_use_inline_meta_3dgs(
    n_entries: int,
    n_imgs_total: int,
    tile_width: int,
    tile_height: int,
    *,
    sort: bool = True,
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
        and not return_det_perm
        and not x64
    )
    eff_coalesced = (not use_accutile) if coalesced_emit is None else bool(coalesced_emit)
    compact_thresh = _COMPACT_VIS_IDS_MIN if want_compact_emit else _COMPACT_DEPTH_MIN
    del has_lp  # Both 3DGS and 2DGS (with low-pass disk union) support 3x3 inline bitmasks.
    return (
        use_accutile
        and not x64
        and n_imgs_total == 1
        and num_tile_keys <= 65534
        and use_depth_first
        and n_entries >= compact_thresh
        and not eff_coalesced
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


def isect_offset_encode_pallas(
    isect_ids: Array,
    n_images: int,
    tile_width: int,
    tile_height: int,
    *,
    pair_count: Array | None = None,
) -> Array:
    """Find the first of the sorted ``isect_ids`` of each tile, or of the next tile that has any.

    The time of a search is that of the loads that wait for each other. So each thread of a block
    loads a key first, and then the eight lanes that look for a tile load one each in every round,
    after which a ninth of the keys is left.
    """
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
    pc_in = jnp.asarray(n_isects if pair_count is None else pair_count, jnp.int32).reshape(1)
    block, lanes = 128, 8
    tiles_per_block = block // lanes

    def kernel(ids_ref, pc_ref, out_ref, s_ref):
        @plgpu.inline_mgpu(arg_types=(_REF_RO, _REF_RO, _REF_WO, _REF_RW), return_type=())
        def _run_enc(ctx, idsr, pcr, outr, sr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            less = arith.CmpIPredicate.ult

            def c(value: int) -> ir.Value:
                return arith.constant(i32, value)

            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            member = arith.andi(tid, c(lanes - 1))
            group_shift = arith.andi(tid, c(32 - lanes))
            t = arith.addi(
                arith.muli(bid, c(tiles_per_block)), arith.shrui(tid, c(lanes.bit_length() - 1))
            )
            if n_images == 1:
                qkey = t
            else:
                img = arith.divui(t, c(num_tiles))
                tile = arith.subi(t, arith.muli(img, c(num_tiles)))
                qkey = arith.ori(arith.shli(img, c(tile_n_bits)), tile)
            count = memref_d.load(pcr, [arith.constant(idx_ty, 0)])
            count = arith.minsi(arith.maxsi(count, c(0)), c(n_isects))
            last = arith.maxsi(arith.subi(count, c(1)), c(0))

            def key_at(at: ir.Value) -> ir.Value:
                """The key, or the largest number after the last one."""
                row = arith.minui(at, last)
                if is_i64:
                    row = arith.addi(arith.shli(row, c(1)), c(1))
                key = memref_d.load(idsr, [arith.index_castui(idx_ty, row)])
                if is_u16:
                    key = arith.extui(i32, key)
                return arith.select(arith.cmpi(less, at, count), key, c(-1))

            def narrow(load, first: ir.Value, step: ir.Value) -> ir.Value:
                """Add ``step`` for each of eight keys at that distance that is below ``qkey``."""
                end = arith.addi(first, arith.muli(step, arith.addi(member, c(1))))
                key = load(arith.subi(end, c(1)))
                found = _ptx_vote_ballot(arith.cmpi(less, key, qkey))
                found = arith.andi(arith.shrui(found, group_shift), c((1 << lanes) - 1))
                return arith.addi(first, arith.muli(step, _ptx_popc(found)))

            # Each thread loads the last key of an interval of ``width`` keys.
            width = arith.addi(arith.divui(count, c(block)), c(1))
            key = key_at(arith.subi(arith.muli(arith.addi(tid, c(1)), width), c(1)))
            memref_d.store(key, sr, [arith.index_cast(idx_ty, tid)])
            gpu_d.barrier()

            def last_of_interval(at: ir.Value) -> ir.Value:
                row = arith.index_cast(idx_ty, arith.minui(at, c(block - 1)))
                key = memref_d.load(sr, [row])
                return arith.select(arith.cmpi(less, at, c(block)), key, c(-1))

            interval, step = c(0), block + 1
            while step > 1:
                step = cdiv(step, lanes + 1)
                interval = narrow(last_of_interval, interval, c(step))

            loop = scf.WhileOp([i32, i32], [arith.muli(interval, width), width])
            before = loop.before.blocks.append(i32, i32)
            with ir.InsertionPoint(before):
                more = arith.cmpi(arith.CmpIPredicate.ugt, before.arguments[1], c(1))
                scf.ConditionOp(more, list(before.arguments))
            after = loop.after.blocks.append(i32, i32)
            with ir.InsertionPoint(after):
                first, left = after.arguments
                step_v = arith.divui(arith.addi(left, c(lanes)), c(lanes + 1))
                scf.yield_([narrow(key_at, first, step_v), step_v])

            writes = arith.andi(
                arith.cmpi(arith.CmpIPredicate.eq, member, c(0)),
                arith.cmpi(less, t, c(total_tiles)),
            )
            if_out = scf.IfOp(writes)
            with ir.InsertionPoint(if_out.then_block):
                memref_d.store(loop.results[0], outr, [arith.index_cast(idx_ty, t)])
                scf.yield_([])

        _run_enc(ids_ref, pc_ref, out_ref, s_ref)

    offsets = mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((total_tiles,), jnp.int32),
        grid=(cdiv(total_tiles, tiles_per_block),),
        scratch_types=(plgpu.SMEM((block,), jnp.int32),),
        num_threads=1,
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
    tile_words: Array | None = None,
    min_depth: float | None = None,
    packed_aos: Array | None = None,
):
    """Pallas Mosaic GPU tile intersection matching isect_tiles_cute semantics 1:1.

    ``return_det_perm=True`` appends the ``DetPerm`` row layout of the sorted pairs for the
    deterministic rasterizer backward, or ``None`` without pairs or without a depth-first sort.
    The pairs are emitted Gaussian-major in depth order before the stable sort by tile, so
    sorting the pre-sort index as the payload gives the layout at the cost of one gather.

    ``return_compact_vis=True`` (when eligible: compacted depth-first sort, non-x64,
    padded arena, and ``return_det_perm=False``) emits monotonically ascending compact visible
    indices in ``[0, vis_count)`` directly into ``flatten_ids`` and appends ``(vis_ids, vis_count)``
    (or ``None`` if compaction was not activated).

    ``tile_words`` tells which ``precomputed_counts`` are above 0, one bit each. The radii and the
    other counts are then not used. It needs the compacted depth-first sort.

    ``min_depth``, above 0 and not above the depth of any visible Gaussian, makes the depth sort
    faster, whose keys then need fewer bits.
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

    n_gauss_per_img = int(depths.shape[-1])
    n_imgs_total = max(n_entries // max(n_gauss_per_img, 1), 1)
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
        and not return_det_perm
        and not x64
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
        assert tile_words is None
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
    stored_count: Array | None = None
    assert tile_words is None or (use_depth_first and n_entries >= compact_thresh)
    depth_passes = (4, 8 if min_depth is None else DEPTH_KEY_BITS // 4)
    if use_depth_first and n_entries >= compact_thresh:
        if want_compact_emit:
            vis_keys, vis_ids, vis_cnts, vis_count = _compact_vis_depth_pallas(
                counts,
                dep_1d,
                n_entries,
                emit_compact_meta=True,
                inline_meta=use_inline_meta,
                words=None if tile_words is None else tile_words.reshape(-1),
                min_depth=min_depth,
            )
            _, order = _radix_sort_pairs_pallas(
                vis_keys,
                jax.lax.empty((n_entries,), jnp.int32),
                vis_count,
                n_entries,
                num_tile_keys=0,
                force_passes=depth_passes,
                implicit_iota_vals=True,
                return_keys=False,
            )
            counts_ord, end_offsets_ord, pair_count, stored_count = _gather_scan_counts_pallas(
                vis_cnts,
                order,
                vis_count,
                n_entries,
                inline_meta=use_inline_meta,
                capacity=max_isects,
            )
            emit_vis_ids = vis_ids
        else:
            assert tile_words is None
            vis_keys, vis_ids, vis_count = _compact_vis_depth_pallas(
                counts, dep_1d, n_entries, inline_meta=use_inline_meta, min_depth=min_depth
            )
            _, order = _radix_sort_pairs_pallas(
                vis_keys,
                vis_ids,
                vis_count,
                n_entries,
                num_tile_keys=0,
                force_passes=depth_passes,
                return_keys=False,
            )
            counts_ord, end_offsets_ord, pair_count, stored_count = _gather_scan_counts_pallas(
                counts,
                order,
                vis_count,
                n_entries,
                inline_meta=use_inline_meta,
                capacity=max_isects,
            )
        active_count = vis_count
    elif use_depth_first:
        _, order = jax.lax.sort(
            (dep_1d, jnp.arange(n_entries, dtype=jnp.int32)), num_keys=1, is_stable=True
        )
        if n_entries >= 16384:
            counts_ord, end_offsets_ord, pair_count, stored_count = _gather_scan_counts_pallas(
                counts, order, None, n_entries, capacity=max_isects
            )
        else:
            counts_ord = counts[order]
            end_offsets_ord = _isect_end_offsets(counts_ord, tile_width * tile_height)
            pair_count = end_offsets_ord[-1]
    else:
        order = jnp.zeros((1,), dtype=jnp.int32)
        counts_ord = counts
        end_offsets_ord = _isect_end_offsets(counts_ord, tile_width * tile_height)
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
            total_isects = _check_isects(int(pair_count))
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

    clamped_pair_count = stored_count
    if clamped_pair_count is None or max_isects is None:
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
        order,
        counts_ord,
        end_offsets_ord,
        n_entries=n_entries,
        n_gauss_per_img=n_gauss_per_img,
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
