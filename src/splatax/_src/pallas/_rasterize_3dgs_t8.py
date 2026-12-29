# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU T8-grouped 3DGS forward and backward kernels."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    math as math_d,
    memref as memref_d,
    scf,
)

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, MIN_ONE_MINUS_ALPHA, TRANSMITTANCE_THRESHOLD
from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat, inline_mgpu
from ._mlir_math import _mlir_warp_sum_f32
from ._ptx import (
    _emit_atomic_add_elem,
    _ptx_abs,
    _ptx_brev,
    _ptx_clz,
    _ptx_ex2_approx,
    _ptx_ld_global_v4_f32,
    _ptx_rcp_approx,
    _ptx_redux_max_s32,
    _ptx_shfl_idx_i32,
    _ptx_vote_any,
    _ptx_vote_ballot,
)
from ._rasterize_3dgs_aux import (
    _NEG_LOG2E,
    _aos_cull_slot_3dgs,
    _mlir_reaches_rect,
    _mlir_reaches_rect_ext,
)
from ._splitk import _mlir_butterfly_warp_sums
from ._worklist import mgpu_planar_snake_2d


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

        @inline_mgpu(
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

        @inline_mgpu(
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
