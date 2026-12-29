# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU indices-in-range query kernels."""

from __future__ import annotations

import math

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

from ..constants import ALPHA_THRESHOLD, FILTER_INV_SQUARE_2DGS, MAX_ALPHA, TRANSMITTANCE_THRESHOLD
from ..kernel_utils import _bucket_pairs
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, inline_mgpu
from ._ptx import (
    _ptx_bar_red_or_cta,
    _ptx_bar_warp_sync,
    _ptx_brev,
    _ptx_clz,
    _ptx_ex2_approx,
    _ptx_shfl_idx_i32,
    _ptx_vote_any,
    _ptx_vote_ballot,
)
from ._sparse_common import _NEG_LOG2E


def _indices_in_range_pass_pallas(
    t_1d: Array,
    m2d_1d: Array,
    geom_1d: Array,
    opa_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    pix_off_1d: Array,
    *,
    range_start: int,
    range_end: int,
    n_images: int,
    width: int,
    height: int,
    tile_size: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    total_out: int,
    is_2dgs: bool,
    emit: bool,
) -> tuple[Array, Array, Array, Array]:
    pixels_per_tile = tile_size * tile_size
    num_threads = 1 if pixels_per_tile <= 128 else 2
    block_sz = 128 * num_threads
    batch_sz = 128 if (is_2dgs or emit) else block_sz
    total_tiles = n_images * tiles_x * tiles_y
    n_slots = total_tiles * pixels_per_tile
    c_n = max(n_slots, 1) if not emit else 1
    o_n = max(total_out, 1) if emit else 1

    def kernel(
        t_ref,
        m2d_ref,
        geom_ref,
        opa_ref,
        off_ref,
        fid_ref,
        poff_ref,
        ocnt_ref,
        og_ref,
        op_ref,
        oi_ref,
        s_gid_ref,
        s_base_ref,
        s_geom_ref,
        s_buf_ref,
    ):
        @inline_mgpu(
            arg_types=(*(_REF_RO,) * 7, *(_REF_WO,) * 4, *(_REF_RW,) * 4),
            return_type=(),
        )
        def _run(
            ctx,
            tr,
            m2r,
            gr,
            opar,
            offr,
            fidr,
            poffr,
            ocntr,
            ogr,
            opr,
            oir,
            s_gid,
            s_base,
            s_geom,
            s_buf,
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid_idx = gpu_d.thread_id(gpu_d.Dimension.x)
            tile_idx = gpu_d.block_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid_idx)
            tile_global = arith.index_cast(i32, tile_idx)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            lane_idx = arith.index_cast(idx_ty, lane_i32)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c8_i32 = arith.constant(i32, 8)
            c16_i32 = arith.constant(i32, 16)
            c17_i32 = arith.constant(i32, 17)
            c_bsz = arith.constant(i32, batch_sz)
            c_ts = arith.constant(i32, tile_size)
            c_ppt = arith.constant(i32, pixels_per_tile)
            c_tx = arith.constant(i32, tiles_x)
            c_nt = arith.constant(i32, tiles_x * tiles_y)
            c_tot = arith.constant(i32, total_tiles)
            c_nis = arith.constant(i32, n_isects)
            c_w = arith.constant(i32, width)
            c_h = arith.constant(i32, height)

            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c_nlog2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_a = arith.constant(f32, float(MAX_ALPHA))
            c_a_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))
            c_eps = arith.constant(f32, 1e-12)
            c_neps = arith.constant(f32, -1e-12)
            c_f2d = arith.constant(f32, float(FILTER_INV_SQUARE_2DGS))

            img_id = arith.divui(tile_global, c_nt)
            tile_local = arith.subi(tile_global, arith.muli(img_id, c_nt))
            ty = arith.divui(tile_local, c_tx)
            tx = arith.subi(tile_local, arith.muli(ty, c_tx))

            ly = arith.divui(tid_i32, c_ts)
            lx = arith.subi(tid_i32, arith.muli(ly, c_ts))
            px = arith.addi(arith.muli(tx, c_ts), lx)
            py = arith.addi(arith.muli(ty, c_ts), ly)
            in_tile = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_ppt)
            in_img = arith.andi(
                in_tile,
                arith.andi(
                    arith.cmpi(arith.CmpIPredicate.slt, px, c_w),
                    arith.cmpi(arith.CmpIPredicate.slt, py, c_h),
                ),
            )
            pt_i32 = arith.addi(arith.muli(tile_global, c_ppt), tid_i32)
            pt_idx = arith.index_cast(idx_ty, pt_i32)
            pix_in_img = arith.addi(arith.muli(py, c_w), px)
            px_f = arith.addf(arith.sitofp(f32, px), c05_f)
            py_f = arith.addf(arith.sitofp(f32, py), c05_f)

            t_start = arith.minsi(arith.maxsi(memref_d.load(offr, [tile_idx]), c0_i32), c_nis)
            if_next = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, arith.addi(tile_global, c1_i32), c_tot),
                [i32],
                has_else=True,
            )
            with ir.InsertionPoint(if_next.then_block):
                scf.yield_(
                    [
                        memref_d.load(
                            offr, [arith.index_cast(idx_ty, arith.addi(tile_global, c1_i32))]
                        )
                    ]
                )
            with ir.InsertionPoint(if_next.else_block):
                scf.yield_([c_nis])
            t_end = arith.minsi(arith.maxsi(if_next.results[0], t_start), c_nis)
            b_start = arith.addi(t_start, arith.constant(i32, range_start * pixels_per_tile))
            b_end = arith.minsi(
                t_end, arith.addi(t_start, arith.constant(i32, range_end * pixels_per_tile))
            )

            if_in = scf.IfOp(in_img, [f32, i32], has_else=True)
            with ir.InsertionPoint(if_in.then_block):
                t_pos = arith.index_cast(
                    idx_ty, arith.addi(arith.muli(img_id, arith.muli(c_h, c_w)), pix_in_img)
                )
                t_v = memref_d.load(tr, [t_pos])
                p_v = memref_d.load(poffr, [pt_idx]) if emit else c0_i32
                scf.yield_([t_v, p_v])
            with ir.InsertionPoint(if_in.else_block):
                scf.yield_([c0_f, c0_i32])
            t0, pos0 = if_in.results[0], if_in.results[1]
            alive0 = arith.andi(in_img, arith.cmpf(arith.CmpFPredicate.OGT, t0, c_t_thr))

            def _eval_gauss(k_idx: ir.Value) -> tuple[ir.Value, ir.Value]:
                """Evaluate (valid_g, sigma) for SMEM slot ``k_idx``."""
                if is_2dgs:
                    rb = arith.muli(k_idx, arith.constant(idx_ty, 9))
                    r6 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 6))])
                    r7 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 7))])
                    r8 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 8))])
                    z2 = math_d.fma(r6, px_f, math_d.fma(r7, py_f, r8))
                    z2_ok = arith.ori(
                        arith.cmpf(arith.CmpFPredicate.OGT, z2, c_eps),
                        arith.cmpf(arith.CmpFPredicate.OLT, z2, c_neps),
                    )
                    if_z2 = scf.IfOp(z2_ok, [i1, f32], has_else=True)
                    with ir.InsertionPoint(if_z2.then_block):
                        r0 = memref_d.load(s_geom, [rb])
                        r1 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 1))])
                        r2 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 2))])
                        r3 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 3))])
                        r4 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 4))])
                        r5 = memref_d.load(s_geom, [arith.addi(rb, arith.constant(idx_ty, 5))])
                        z0 = math_d.fma(r0, px_f, math_d.fma(r1, py_f, r2))
                        z1 = math_d.fma(r3, px_f, math_d.fma(r4, py_f, r5))
                        inv_z = arith.divf(c1_f, z2)
                        u = arith.mulf(z0, inv_z)
                        v = arith.mulf(z1, inv_z)
                        gw3 = math_d.fma(u, u, arith.mulf(v, v))
                        mx_k = memref_d.load(s_base, [k_idx])
                        my_k = memref_d.load(
                            s_base, [arith.addi(arith.constant(idx_ty, batch_sz), k_idx)]
                        )
                        dx = arith.subf(mx_k, px_f)
                        dy = arith.subf(my_k, py_f)
                        gw2 = arith.mulf(c_f2d, math_d.fma(dx, dx, arith.mulf(dy, dy)))
                        gw = arith.select(arith.cmpf(arith.CmpFPredicate.OLT, gw3, gw2), gw3, gw2)
                        scf.yield_([c1_i1, arith.mulf(c05_f, gw)])
                    with ir.InsertionPoint(if_z2.else_block):
                        scf.yield_([c0_i1, c0_f])
                    return if_z2.results[0], if_z2.results[1]

                mx_k = memref_d.load(s_base, [k_idx])
                my_k = memref_d.load(s_base, [arith.addi(arith.constant(idx_ty, batch_sz), k_idx)])
                c0_k = memref_d.load(s_geom, [k_idx])
                c1_k = memref_d.load(s_geom, [arith.addi(arith.constant(idx_ty, batch_sz), k_idx)])
                c2_k = memref_d.load(
                    s_geom, [arith.addi(arith.constant(idx_ty, 2 * batch_sz), k_idx)]
                )
                dx = arith.subf(mx_k, px_f)
                dy = arith.subf(my_k, py_f)
                sigma = math_d.fma(
                    c05_f,
                    math_d.fma(c0_k, arith.mulf(dx, dx), arith.mulf(c2_k, arith.mulf(dy, dy))),
                    arith.mulf(c1_k, arith.mulf(dx, dy)),
                )
                return arith.cmpf(arith.CmpFPredicate.OGE, sigma, c0_f), sigma

            def _emit_warp_flush(mask_v: ir.Value, bufn_v: ir.Value, pos_v: ir.Value) -> None:
                """Coalesced warp-cooperative flush of buffered Gaussian indices from ``s_buf``."""
                wf = scf.WhileOp([i32], [mask_v])
                wfb = wf.before.blocks.append(i32)
                wfa = wf.after.blocks.append(i32)
                with ir.InsertionPoint(wfb):
                    scf.ConditionOp(
                        arith.cmpi(arith.CmpIPredicate.ne, wfb.arguments[0], c0_i32),
                        [wfb.arguments[0]],
                    )
                with ir.InsertionPoint(wfa):
                    m_cur = wfa.arguments[0]
                    t_lane = _ptx_clz(_ptx_brev(m_cur))
                    m_nxt = arith.andi(m_cur, arith.subi(m_cur, c1_i32))
                    n_t = _ptx_shfl_idx_i32(bufn_v, t_lane)
                    p_t = _ptx_shfl_idx_i32(pos_v, t_lane)
                    px_t = _ptx_shfl_idx_i32(pix_in_img, t_lane)
                    if_l = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, lane_i32, n_t))
                    with ir.InsertionPoint(if_l.then_block):
                        src_t = arith.addi(arith.shli(warp_i32, arith.constant(i32, 5)), t_lane)
                        s_slot = arith.addi(
                            arith.index_cast(idx_ty, arith.muli(src_t, c17_i32)), lane_idx
                        )
                        dst = arith.index_cast(idx_ty, arith.addi(p_t, lane_i32))
                        memref_d.store(memref_d.load(s_buf, [s_slot]), ogr, [dst])
                        memref_d.store(px_t, opr, [dst])
                        memref_d.store(img_id, oir, [dst])
                        scf.yield_([])
                    scf.yield_([m_nxt])

            if_work = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, b_start, b_end),
                [i32],
                has_else=True,
            )
            with ir.InsertionPoint(if_work.then_block):
                init_any = _ptx_bar_red_or_cta(alive0)
                if emit:
                    # State: [batch_start, block_active, alive, T, pos, buf_n]
                    out_tys = [i32, i1, i1, f32, i32, i32]
                    out_init = [b_start, init_any, alive0, t0, pos0, c0_i32]
                else:
                    # State: [batch_start, block_active, alive, T, cnt]
                    out_tys = [i32, i1, i1, f32, i32]
                    out_init = [b_start, init_any, alive0, t0, c0_i32]

                w_out = scf.WhileOp(out_tys, out_init)
                ob = w_out.before.blocks.append(*out_tys)
                oa = w_out.after.blocks.append(*out_tys)
                with ir.InsertionPoint(ob):
                    scf.ConditionOp(
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.slt, ob.arguments[0], b_end),
                            ob.arguments[1],
                        ),
                        list(ob.arguments),
                    )
                with ir.InsertionPoint(oa):
                    bs = oa.arguments[0]
                    al_in = oa.arguments[2]
                    t_in = oa.arguments[3]
                    b_len = arith.minsi(c_bsz, arith.subi(b_end, bs))

                    # Cooperative SMEM load of Gaussian batch.
                    if_ld = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, b_len))
                    with ir.InsertionPoint(if_ld.then_block):
                        g_pos = arith.index_cast(idx_ty, arith.addi(bs, tid_i32))
                        g = memref_d.load(fidr, [g_pos])
                        memref_d.store(g, s_gid, [tid_idx])
                        if_g = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g, c0_i32))
                        with ir.InsertionPoint(if_g.then_block):
                            gi = arith.index_cast(idx_ty, g)
                            g2 = arith.muli(gi, arith.constant(idx_ty, 2))
                            memref_d.store(memref_d.load(m2r, [g2]), s_base, [tid_idx])
                            memref_d.store(
                                memref_d.load(m2r, [arith.addi(g2, arith.constant(idx_ty, 1))]),
                                s_base,
                                [arith.addi(arith.constant(idx_ty, batch_sz), tid_idx)],
                            )
                            memref_d.store(
                                memref_d.load(opar, [gi]),
                                s_base,
                                [arith.addi(arith.constant(idx_ty, 2 * batch_sz), tid_idx)],
                            )
                            if is_2dgs:
                                gb = arith.muli(gi, arith.constant(idx_ty, 9))
                                m00 = memref_d.load(gr, [gb])
                                m01 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 1))])
                                m02 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 2))])
                                m10 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 3))])
                                m11 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 4))])
                                m12 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 5))])
                                m20 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 6))])
                                m21 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 7))])
                                m22 = memref_d.load(gr, [arith.addi(gb, arith.constant(idx_ty, 8))])
                                rb = arith.muli(tid_idx, arith.constant(idx_ty, 9))
                                cofs = [
                                    arith.subf(arith.mulf(m22, m11), arith.mulf(m21, m12)),
                                    arith.subf(arith.mulf(m02, m21), arith.mulf(m01, m22)),
                                    arith.subf(arith.mulf(m01, m12), arith.mulf(m02, m11)),
                                    arith.subf(arith.mulf(m20, m12), arith.mulf(m22, m10)),
                                    arith.subf(arith.mulf(m00, m22), arith.mulf(m02, m20)),
                                    arith.subf(arith.mulf(m02, m10), arith.mulf(m00, m12)),
                                    arith.subf(arith.mulf(m21, m10), arith.mulf(m20, m11)),
                                    arith.subf(arith.mulf(m01, m20), arith.mulf(m00, m21)),
                                    arith.subf(arith.mulf(m00, m11), arith.mulf(m01, m10)),
                                ]
                                for r_i, cv in enumerate(cofs):
                                    memref_d.store(
                                        cv,
                                        s_geom,
                                        [
                                            rb
                                            if r_i == 0
                                            else arith.addi(rb, arith.constant(idx_ty, r_i))
                                        ],
                                    )
                            else:
                                g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                                memref_d.store(memref_d.load(gr, [g3]), s_geom, [tid_idx])
                                memref_d.store(
                                    memref_d.load(gr, [arith.addi(g3, arith.constant(idx_ty, 1))]),
                                    s_geom,
                                    [arith.addi(arith.constant(idx_ty, batch_sz), tid_idx)],
                                )
                                memref_d.store(
                                    memref_d.load(gr, [arith.addi(g3, arith.constant(idx_ty, 2))]),
                                    s_geom,
                                    [arith.addi(arith.constant(idx_ty, 2 * batch_sz), tid_idx)],
                                )
                            scf.yield_([])
                        scf.yield_([])
                    gpu_d.barrier()

                    if emit:
                        pos_in = oa.arguments[4]
                        bufn_in = oa.arguments[5]
                        # Warp-convergent k loop so buffered coalesced flushes run safely.
                        k_tys = [i32, i1, f32, i32, i32]
                        w_k = scf.WhileOp(k_tys, [c0_i32, al_in, t_in, pos_in, bufn_in])
                        kb = w_k.before.blocks.append(*k_tys)
                        ka = w_k.after.blocks.append(*k_tys)
                        with ir.InsertionPoint(kb):
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.slt, kb.arguments[0], b_len),
                                list(kb.arguments),
                            )
                        with ir.InsertionPoint(ka):
                            k_i32, cur_al, cur_t, cur_pos, cur_bn = ka.arguments
                            k_idx = arith.index_cast(idx_ty, k_i32)
                            if_al = scf.IfOp(cur_al, [i1, f32, i32], has_else=True)
                            with ir.InsertionPoint(if_al.then_block):
                                gk = memref_d.load(s_gid, [k_idx])
                                if_g = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, gk, c0_i32),
                                    [i1, f32, i32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_g.then_block):
                                    vg, sig = _eval_gauss(k_idx)
                                    if_vg = scf.IfOp(vg, [i1, f32, i32], has_else=True)
                                    with ir.InsertionPoint(if_vg.then_block):
                                        op_k = memref_d.load(
                                            s_base,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 2 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        raw_a = arith.mulf(
                                            op_k, _ptx_ex2_approx(arith.mulf(c_nlog2e, sig))
                                        )
                                        alpha = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_a),
                                            raw_a,
                                            c_max_a,
                                        )
                                        if_a = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_a_thr),
                                            [i1, f32, i32],
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_a.then_block):
                                            next_t = arith.mulf(cur_t, arith.subf(c1_f, alpha))
                                            if_kp = scf.IfOp(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT, next_t, c_t_thr
                                                ),
                                                [i1, f32, i32],
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_kp.then_block):
                                                bslot = arith.index_cast(
                                                    idx_ty,
                                                    arith.addi(
                                                        arith.muli(tid_i32, c17_i32), cur_bn
                                                    ),
                                                )
                                                memref_d.store(gk, s_buf, [bslot])
                                                scf.yield_(
                                                    [c1_i1, next_t, arith.addi(cur_bn, c1_i32)]
                                                )
                                            with ir.InsertionPoint(if_kp.else_block):
                                                scf.yield_([c0_i1, cur_t, cur_bn])
                                            scf.yield_(list(if_kp.results))
                                        with ir.InsertionPoint(if_a.else_block):
                                            scf.yield_([c1_i1, cur_t, cur_bn])
                                        scf.yield_(list(if_a.results))
                                    with ir.InsertionPoint(if_vg.else_block):
                                        scf.yield_([c1_i1, cur_t, cur_bn])
                                    scf.yield_(list(if_vg.results))
                                with ir.InsertionPoint(if_g.else_block):
                                    scf.yield_([c1_i1, cur_t, cur_bn])
                                scf.yield_(list(if_g.results))
                            with ir.InsertionPoint(if_al.else_block):
                                scf.yield_([c0_i1, cur_t, cur_bn])

                            nxt_al, nxt_t, nxt_bn = (
                                if_al.results[0],
                                if_al.results[1],
                                if_al.results[2],
                            )
                            need_flush = _ptx_vote_any(
                                arith.cmpi(arith.CmpIPredicate.eq, nxt_bn, c16_i32)
                            )
                            if_fl = scf.IfOp(need_flush, [i32, i32], has_else=True)
                            with ir.InsertionPoint(if_fl.then_block):
                                ge8 = arith.cmpi(arith.CmpIPredicate.sge, nxt_bn, c8_i32)
                                fmask = _ptx_vote_ballot(ge8)
                                _emit_warp_flush(fmask, nxt_bn, cur_pos)
                                _ptx_bar_warp_sync()
                                p_new = arith.select(ge8, arith.addi(cur_pos, nxt_bn), cur_pos)
                                bn_new = arith.select(ge8, c0_i32, nxt_bn)
                                scf.yield_([p_new, bn_new])
                            with ir.InsertionPoint(if_fl.else_block):
                                scf.yield_([cur_pos, nxt_bn])
                            scf.yield_(
                                [
                                    arith.addi(k_i32, c1_i32),
                                    nxt_al,
                                    nxt_t,
                                    if_fl.results[0],
                                    if_fl.results[1],
                                ]
                            )

                        next_any = _ptx_bar_red_or_cta(w_k.results[1])
                        scf.yield_(
                            [
                                arith.addi(bs, c_bsz),
                                next_any,
                                w_k.results[1],
                                w_k.results[2],
                                w_k.results[3],
                                w_k.results[4],
                            ]
                        )
                    else:
                        cnt_in = oa.arguments[4]
                        if_al = scf.IfOp(al_in, [i1, f32, i32], has_else=True)
                        with ir.InsertionPoint(if_al.then_block):
                            k_tys = [i32, i1, f32, i32]
                            w_k = scf.WhileOp(k_tys, [c0_i32, c1_i1, t_in, cnt_in])
                            kb = w_k.before.blocks.append(*k_tys)
                            ka = w_k.after.blocks.append(*k_tys)
                            with ir.InsertionPoint(kb):
                                scf.ConditionOp(
                                    arith.andi(
                                        arith.cmpi(arith.CmpIPredicate.slt, kb.arguments[0], b_len),
                                        kb.arguments[1],
                                    ),
                                    list(kb.arguments),
                                )
                            with ir.InsertionPoint(ka):
                                k_i32, _, cur_t, cur_c = ka.arguments
                                k_idx = arith.index_cast(idx_ty, k_i32)
                                gk = memref_d.load(s_gid, [k_idx])
                                if_g = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, gk, c0_i32),
                                    [i1, f32, i32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_g.then_block):
                                    vg, sig = _eval_gauss(k_idx)
                                    if_vg = scf.IfOp(vg, [i1, f32, i32], has_else=True)
                                    with ir.InsertionPoint(if_vg.then_block):
                                        op_k = memref_d.load(
                                            s_base,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 2 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        raw_a = arith.mulf(
                                            op_k, _ptx_ex2_approx(arith.mulf(c_nlog2e, sig))
                                        )
                                        alpha = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_a),
                                            raw_a,
                                            c_max_a,
                                        )
                                        if_a = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_a_thr),
                                            [i1, f32, i32],
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_a.then_block):
                                            next_t = arith.mulf(cur_t, arith.subf(c1_f, alpha))
                                            if_kp = scf.IfOp(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT, next_t, c_t_thr
                                                ),
                                                [i1, f32, i32],
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_kp.then_block):
                                                scf.yield_(
                                                    [c1_i1, next_t, arith.addi(cur_c, c1_i32)]
                                                )
                                            with ir.InsertionPoint(if_kp.else_block):
                                                scf.yield_([c0_i1, cur_t, cur_c])
                                            scf.yield_(list(if_kp.results))
                                        with ir.InsertionPoint(if_a.else_block):
                                            scf.yield_([c1_i1, cur_t, cur_c])
                                        scf.yield_(list(if_a.results))
                                    with ir.InsertionPoint(if_vg.else_block):
                                        scf.yield_([c1_i1, cur_t, cur_c])
                                    scf.yield_(list(if_vg.results))
                                with ir.InsertionPoint(if_g.else_block):
                                    scf.yield_([c1_i1, cur_t, cur_c])
                                scf.yield_([arith.addi(k_i32, c1_i32), *list(if_g.results)])
                            scf.yield_(list(w_k.results[1:]))
                        with ir.InsertionPoint(if_al.else_block):
                            scf.yield_([c0_i1, t_in, cnt_in])

                        next_any = _ptx_bar_red_or_cta(if_al.results[0])
                        scf.yield_(
                            [
                                arith.addi(bs, c_bsz),
                                next_any,
                                if_al.results[0],
                                if_al.results[1],
                                if_al.results[2],
                            ]
                        )

                if emit:
                    # Final coalesced flush of any remaining buffered indices.
                    rem_pos = w_out.results[4]
                    rem_bn = w_out.results[5]
                    fmask_end = _ptx_vote_ballot(
                        arith.cmpi(arith.CmpIPredicate.sgt, rem_bn, c0_i32)
                    )
                    _emit_warp_flush(fmask_end, rem_bn, rem_pos)
                    scf.yield_([c0_i32])
                else:
                    scf.yield_([w_out.results[4]])
            with ir.InsertionPoint(if_work.else_block):
                scf.yield_([c0_i32])

            if not emit:
                if_st = scf.IfOp(in_tile)
                with ir.InsertionPoint(if_st.then_block):
                    memref_d.store(if_work.results[0], ocntr, [pt_idx])
                    scf.yield_([])

        _run(
            t_ref,
            m2d_ref,
            geom_ref,
            opa_ref,
            off_ref,
            fid_ref,
            poff_ref,
            ocnt_ref,
            og_ref,
            op_ref,
            oi_ref,
            s_gid_ref,
            s_base_ref,
            s_geom_ref,
            s_buf_ref,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((c_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
            jax.ShapeDtypeStruct((o_n,), jnp.int32),
        ),
        grid=(total_tiles,),
        scratch_types=(
            plgpu.SMEM((batch_sz,), jnp.int32),
            plgpu.SMEM((3 * batch_sz,), jnp.float32),
            plgpu.SMEM((batch_sz * 9 if is_2dgs else 3 * batch_sz,), jnp.float32),
            plgpu.SMEM((block_sz * 17 if emit else 1,), jnp.int32),
        ),
        num_threads=num_threads,
        pdl_wait=True,
        pdl_launch=True,
    )(t_1d, m2d_1d, geom_1d, opa_1d, off_1d, fid_1d, pix_off_1d)


def _rasterize_to_indices_in_range_pallas_impl(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    geom: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    *,
    is_2dgs: bool,
) -> tuple[Array, Array, Array]:
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            f"rasterize_to_indices_in_range_pallas requires 1 <= tile_size <= 16, got {ts}"
        )
    offsets = jnp.asarray(isect_offsets, dtype=jnp.int32)
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(offsets.shape[:-2])) if offsets.ndim > 2 else 1
    n_isects = int(flatten_ids.shape[0])
    if (
        n_imgs == 0
        or int(image_width) == 0
        or int(image_height) == 0
        or TH == 0
        or TW == 0
        or n_isects == 0
        or range_end <= range_start
        or int(opacities.size) == 0
    ):
        z = jnp.zeros((0,), dtype=jnp.int32)
        return z, z, z

    # A tile holds at most n_isects intersections, so batches from ceil(n_isects / ts**2) on
    # are empty. Clamping to that bound leaves the result unchanged and keeps the kernel's
    # int32 constants range * ts**2 from wrapping for huge ranges such as 2**30 or 10**10.
    max_batches = -(-n_isects // (ts * ts))
    range_start = min(int(range_start), max_batches)
    range_end = min(int(range_end), max_batches)

    t_f = jnp.asarray(transmittances, dtype=jnp.float32).reshape(-1)
    m_f = jnp.asarray(means2d, dtype=jnp.float32).reshape(-1)
    g_f = jnp.asarray(geom, dtype=jnp.float32).reshape(-1)
    o_f = jnp.asarray(opacities, dtype=jnp.float32).reshape(-1)
    off_f = offsets.reshape(-1)
    fids_f = jnp.asarray(flatten_ids, dtype=jnp.int32).reshape(-1)
    d_i32 = jnp.zeros((1,), dtype=jnp.int32)

    counts = _indices_in_range_pass_pallas(
        t_f,
        m_f,
        g_f,
        o_f,
        off_f,
        fids_f,
        d_i32,
        range_start=int(range_start),
        range_end=int(range_end),
        n_images=n_imgs,
        width=int(image_width),
        height=int(image_height),
        tile_size=ts,
        tiles_x=TW,
        tiles_y=TH,
        n_isects=n_isects,
        total_out=0,
        is_2dgs=is_2dgs,
        emit=False,
    )[0]
    n_slots = n_imgs * TH * TW * ts * ts
    counts = counts[:n_slots]
    cum = jnp.cumsum(counts, dtype=jnp.int32)
    if isinstance(cum, jax.core.Tracer):
        raise ValueError(
            "indices_in_range_3dgs has a data-dependent output shape and cannot be traced inside jax.jit"
        )
    total = int(cum[-1])
    if total == 0:
        z = jnp.zeros((0,), dtype=jnp.int32)
        return z, z, z
    pix_offsets = cum - counts
    alloc_out = _bucket_pairs(total)
    _, out_g, out_p, out_i = _indices_in_range_pass_pallas(
        t_f,
        m_f,
        g_f,
        o_f,
        off_f,
        fids_f,
        pix_offsets,
        range_start=int(range_start),
        range_end=int(range_end),
        n_images=n_imgs,
        width=int(image_width),
        height=int(image_height),
        tile_size=ts,
        tiles_x=TW,
        tiles_y=TH,
        n_isects=n_isects,
        total_out=alloc_out,
        is_2dgs=is_2dgs,
        emit=True,
    )
    return out_g[:total], out_p[:total], out_i[:total]


def rasterize_to_indices_in_range_pallas(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    """Pallas Mosaic GPU 3DGS contributing ``(gaussian_ids, pixel_ids, image_ids)`` in batch range."""
    return _rasterize_to_indices_in_range_pallas_impl(
        range_start,
        range_end,
        transmittances,
        means2d,
        conics,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        is_2dgs=False,
    )


def rasterize_to_indices_in_range_2dgs_pallas(
    range_start: int,
    range_end: int,
    transmittances: Array,
    means2d: Array,
    ray_transforms: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
) -> tuple[Array, Array, Array]:
    """Pallas Mosaic GPU 2DGS contributing ``(gaussian_ids, pixel_ids, image_ids)`` in batch range."""
    return _rasterize_to_indices_in_range_pallas_impl(
        range_start,
        range_end,
        transmittances,
        means2d,
        ray_transforms,
        opacities,
        image_width,
        image_height,
        tile_size,
        isect_offsets,
        flatten_ids,
        is_2dgs=True,
    )
