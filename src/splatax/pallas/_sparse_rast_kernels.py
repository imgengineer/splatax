# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU sparse rasterization forward/backward kernels."""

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

from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _emit_atomic_add_elem,
    _ptx_bar_red_or_cta,
    _ptx_ex2_approx,
    _ptx_ld_global_v2_f32,
    _ptx_rcp_approx,
    _ptx_vote_any,
    mgpu_call,
    mgpu_zero_buffers,
)
from ._mlir_math import (
    _mlir_warp_max_i32,
    _mlir_warp_sum_f32,
)
from ._sparse_common import (
    _NEG_LOG2E as _NEG_LOG2E,
    _mlir_decode_active_tile_pits as _mlir_decode_active_tile_pits,
)


def _sparse_rast_fwd_pallas(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    active_tiles: Array,
    tile_offsets: Array,
    fids_1d: Array,
    tpm_u32: Array,
    tpc_1d: Array,
    pmap_1d: Array,
    *,
    n_pix: int,
    n_at: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    bg_shared: bool,
    mask_shared: bool,
    save_bwd: bool,
    n_words_u32: int,
) -> tuple[Array, Array, Array, Array]:
    batch_sz = 256
    cache_col = cdim <= 16
    tiles_per_img = tile_width * tile_height
    n_rgb = max(n_pix * cdim, 1)
    n_alp = max(n_pix, 1)
    n_bwd = n_alp if save_bwd else 1
    zero_rgb, zero_alp = mgpu_zero_buffers((n_rgb, n_alp))

    def kernel(
        m2d_ref,
        con_ref,
        col_ref,
        opa_ref,
        bg_ref,
        msk_ref,
        at_ref,
        off_ref,
        fid_ref,
        tpm_ref,
        tpc_ref,
        pmap_ref,
        _z_rgb_in,
        _z_alp_in,
        out_rgb_ref,
        out_alp_ref,
        out_ft_ref,
        out_ll_ref,
        s_wcnt_ref,
        s_pits_ref,
        s_gid_ref,
        s_attr_ref,
        s_col_ref,
    ):
        del _z_rgb_in, _z_alp_in

        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 12,
                _REF_RW,
                _REF_RW,
                _REF_WO,
                _REF_WO,
                *(_REF_RW,) * 5,
            ),
            return_type=(),
        )
        def _run_fwd(
            ctx,
            m2r,
            conr,
            colr,
            opar,
            bgr,
            mskr,
            atr,
            offr,
            fidr,
            tpmr,
            tpcr,
            pmapr,
            orgb,
            oalp,
            oft,
            oll,
            s_wcnt,
            s_pits,
            s_gid,
            s_attr,
            s_col,
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid_idx = gpu_d.thread_id(gpu_d.Dimension.x)
            at_idx = gpu_d.block_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid_idx)
            at_idx_i32 = arith.index_cast(i32, at_idx)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_idx = arith.index_cast(idx_ty, warp_i32)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c_bsz = arith.constant(i32, batch_sz)
            c_ts = arith.constant(i32, tile_size)
            c_tw = arith.constant(i32, tile_width)
            c_tpi = arith.constant(i32, tiles_per_img)
            c_nis = arith.constant(i32, n_isects)
            c_cdim_idx = arith.constant(idx_ty, cdim)
            c_cdim_i32 = arith.constant(i32, cdim)

            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c_nlog2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_a = arith.constant(f32, float(MAX_ALPHA))
            c_a_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

            tile_id = memref_d.load(atr, [at_idx])
            if_tid = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, tile_id, c0_i32))
            with ir.InsertionPoint(if_tid.then_block):
                if_gt0 = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.sgt, at_idx_i32, c0_i32), [i32], has_else=True
                )
                with ir.InsertionPoint(if_gt0.then_block):
                    scf.yield_(
                        [
                            memref_d.load(
                                tpcr, [arith.index_cast(idx_ty, arith.subi(at_idx_i32, c1_i32))]
                            )
                        ]
                    )
                with ir.InsertionPoint(if_gt0.else_block):
                    scf.yield_([c0_i32])
                prev_c = if_gt0.results[0]
                cur_c = memref_d.load(tpcr, [at_idx])
                n_pix_t = arith.subi(cur_c, prev_c)

                if_npix = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, n_pix_t, c0_i32))
                with ir.InsertionPoint(if_npix.then_block):
                    _mlir_decode_active_tile_pits(
                        tpmr,
                        at_idx_i32,
                        tid_i32,
                        tid_idx,
                        warp_i32,
                        warp_idx,
                        lane_i32,
                        s_wcnt,
                        s_pits,
                        tile_size=tile_size,
                        n_words_u32=n_words_u32,
                    )

                    img_id = arith.divui(tile_id, c_tpi)
                    rem = arith.subi(tile_id, arith.muli(img_id, c_tpi))
                    ty = arith.divui(rem, c_tw)
                    tx = arith.subi(rem, arith.muli(ty, c_tw))

                    if has_mask:
                        m_idx = arith.index_cast(idx_ty, rem if mask_shared else tile_id)
                        m_raw = memref_d.load(mskr, [m_idx])
                        enabled = arith.cmpi(
                            arith.CmpIPredicate.ne, m_raw, arith.constant(m_raw.type, 0)
                        )
                    else:
                        enabled = c1_i1
                    bg_img = c0_i32 if bg_shared else img_id

                    start_raw = memref_d.load(offr, [at_idx])
                    start = arith.minsi(arith.maxsi(start_raw, c0_i32), c_nis)
                    end_raw = memref_d.load(
                        offr, [arith.index_cast(idx_ty, arith.addi(at_idx_i32, c1_i32))]
                    )
                    end_clamped = arith.minsi(arith.maxsi(end_raw, start), c_nis)
                    end = arith.select(enabled, end_clamped, start)

                    active_pix = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, n_pix_t)
                    if_ap = scf.IfOp(active_pix, [f32, f32, i32], has_else=True)
                    with ir.InsertionPoint(if_ap.then_block):
                        pit = memref_d.load(s_pits, [tid_idx])
                        ly = arith.divui(pit, c_ts)
                        lx = arith.subi(pit, arith.muli(ly, c_ts))
                        py = arith.addi(arith.muli(ty, c_ts), ly)
                        px = arith.addi(arith.muli(tx, c_ts), lx)
                        op_v = memref_d.load(
                            pmapr, [arith.index_cast(idx_ty, arith.addi(prev_c, tid_i32))]
                        )
                        scf.yield_(
                            [
                                arith.addf(arith.sitofp(f32, px), c05_f),
                                arith.addf(arith.sitofp(f32, py), c05_f),
                                op_v,
                            ]
                        )
                    with ir.InsertionPoint(if_ap.else_block):
                        scf.yield_([c0_f, c0_f, c0_i32])
                    px_f, py_f, orig_p = if_ap.results[0], if_ap.results[1], if_ap.results[2]

                    if n_isects > 0:
                        init_any = _ptx_bar_red_or_cta(active_pix)
                        st_tys = [i1, f32, i32, *([f32] * cdim)]
                        outer_tys = [i32, i1, *st_tys]
                        outer_init = [
                            start,
                            init_any,
                            active_pix,
                            c1_f,
                            cm1_i32,
                            *([c0_f] * cdim),
                        ]
                        w_out = scf.WhileOp(outer_tys, outer_init)
                        ob = w_out.before.blocks.append(*outer_tys)
                        oa = w_out.after.blocks.append(*outer_tys)
                        with ir.InsertionPoint(ob):
                            scf.ConditionOp(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.slt, ob.arguments[0], end),
                                    ob.arguments[1],
                                ),
                                list(ob.arguments),
                            )
                        with ir.InsertionPoint(oa):
                            b_start = oa.arguments[0]
                            alive_in = oa.arguments[2]
                            t_in = oa.arguments[3]
                            ll_in = oa.arguments[4]
                            acc_in = list(oa.arguments[5 : 5 + cdim])
                            b_len = arith.minsi(c_bsz, arith.subi(end, b_start))

                            if_ld = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, b_len))
                            with ir.InsertionPoint(if_ld.then_block):
                                g_pos = arith.index_cast(idx_ty, arith.addi(b_start, tid_i32))
                                g = memref_d.load(fidr, [g_pos])
                                memref_d.store(g, s_gid, [tid_idx])
                                if_g = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g, c0_i32))
                                with ir.InsertionPoint(if_g.then_block):
                                    gi = arith.index_cast(idx_ty, g)
                                    i64_ty = ir.IntegerType.get_signless(64)
                                    g2_i64 = arith.shli(
                                        arith.extsi(i64_ty, g), arith.constant(i64_ty, 1)
                                    )
                                    g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                                    m2x, m2y = _ptx_ld_global_v2_f32(m2r, g2_i64)
                                    memref_d.store(m2x, s_attr, [tid_idx])
                                    memref_d.store(
                                        m2y,
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(conr, [g3]),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 2 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(
                                            conr, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 3 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(
                                            conr, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 4 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(opar, [gi]),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 5 * batch_sz), tid_idx)],
                                    )
                                    if cache_col:
                                        gb = gi if cdim == 1 else arith.muli(gi, c_cdim_idx)
                                        sb = (
                                            tid_idx
                                            if cdim == 1
                                            else arith.muli(tid_idx, c_cdim_idx)
                                        )
                                        for c in range(cdim):
                                            c_off = arith.constant(idx_ty, c)
                                            cv = memref_d.load(
                                                colr, [gb if c == 0 else arith.addi(gb, c_off)]
                                            )
                                            memref_d.store(
                                                cv, s_col, [sb if c == 0 else arith.addi(sb, c_off)]
                                            )
                                    scf.yield_([])
                                scf.yield_([])
                            gpu_d.barrier()

                            if_al = scf.IfOp(alive_in, st_tys, has_else=True)
                            with ir.InsertionPoint(if_al.then_block):
                                in_tys = [i32, *st_tys]
                                w_in = scf.WhileOp(in_tys, [c0_i32, c1_i1, t_in, ll_in, *acc_in])
                                ib = w_in.before.blocks.append(*in_tys)
                                ia = w_in.after.blocks.append(*in_tys)
                                with ir.InsertionPoint(ib):
                                    scf.ConditionOp(
                                        arith.andi(
                                            arith.cmpi(
                                                arith.CmpIPredicate.slt, ib.arguments[0], b_len
                                            ),
                                            ib.arguments[1],
                                        ),
                                        list(ib.arguments),
                                    )
                                with ir.InsertionPoint(ia):
                                    k_i32 = ia.arguments[0]
                                    cur_t = ia.arguments[2]
                                    cur_ll = ia.arguments[3]
                                    cur_acc = list(ia.arguments[4 : 4 + cdim])
                                    k_idx = arith.index_cast(idx_ty, k_i32)
                                    gk = memref_d.load(s_gid, [k_idx])
                                    if_gk = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.sge, gk, c0_i32),
                                        st_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_gk.then_block):
                                        mx_k = memref_d.load(s_attr, [k_idx])
                                        my_k = memref_d.load(
                                            s_attr,
                                            [arith.addi(arith.constant(idx_ty, batch_sz), k_idx)],
                                        )
                                        c0_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 2 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        c1_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 3 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        c2_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 4 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        dx = arith.subf(mx_k, px_f)
                                        dy = arith.subf(my_k, py_f)
                                        sigma = math_d.fma(
                                            c05_f,
                                            math_d.fma(
                                                c0_k,
                                                arith.mulf(dx, dx),
                                                arith.mulf(c2_k, arith.mulf(dy, dy)),
                                            ),
                                            arith.mulf(c1_k, arith.mulf(dx, dy)),
                                        )
                                        if_sig = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, sigma, c0_f),
                                            st_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_sig.then_block):
                                            op_k = memref_d.load(
                                                s_attr,
                                                [
                                                    arith.addi(
                                                        arith.constant(idx_ty, 5 * batch_sz), k_idx
                                                    )
                                                ],
                                            )
                                            raw_a = arith.mulf(
                                                op_k, _ptx_ex2_approx(arith.mulf(c_nlog2e, sigma))
                                            )
                                            alpha = arith.select(
                                                arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_a),
                                                raw_a,
                                                c_max_a,
                                            )
                                            if_a = scf.IfOp(
                                                arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_a_thr),
                                                st_tys,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_a.then_block):
                                                next_t = arith.mulf(cur_t, arith.subf(c1_f, alpha))
                                                if_keep = scf.IfOp(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGT, next_t, c_t_thr
                                                    ),
                                                    st_tys,
                                                    has_else=True,
                                                )
                                                with ir.InsertionPoint(if_keep.then_block):
                                                    fac = arith.mulf(alpha, cur_t)
                                                    if cache_col:
                                                        cb = (
                                                            k_idx
                                                            if cdim == 1
                                                            else arith.muli(k_idx, c_cdim_idx)
                                                        )
                                                        new_acc = [
                                                            math_d.fma(
                                                                fac,
                                                                memref_d.load(
                                                                    s_col,
                                                                    [
                                                                        cb
                                                                        if c == 0
                                                                        else arith.addi(
                                                                            cb,
                                                                            arith.constant(
                                                                                idx_ty, c
                                                                            ),
                                                                        )
                                                                    ],
                                                                ),
                                                                cur_acc[c],
                                                            )
                                                            for c in range(cdim)
                                                        ]
                                                    else:
                                                        gi_k = arith.index_cast(idx_ty, gk)
                                                        gb = (
                                                            gi_k
                                                            if cdim == 1
                                                            else arith.muli(gi_k, c_cdim_idx)
                                                        )
                                                        new_acc = [
                                                            math_d.fma(
                                                                fac,
                                                                memref_d.load(
                                                                    colr,
                                                                    [
                                                                        gb
                                                                        if c == 0
                                                                        else arith.addi(
                                                                            gb,
                                                                            arith.constant(
                                                                                idx_ty, c
                                                                            ),
                                                                        )
                                                                    ],
                                                                ),
                                                                cur_acc[c],
                                                            )
                                                            for c in range(cdim)
                                                        ]
                                                    step_now = arith.addi(
                                                        arith.subi(b_start, start), k_i32
                                                    )
                                                    scf.yield_([c1_i1, next_t, step_now, *new_acc])
                                                with ir.InsertionPoint(if_keep.else_block):
                                                    scf.yield_([c0_i1, cur_t, cur_ll, *cur_acc])
                                                scf.yield_(list(if_keep.results))
                                            with ir.InsertionPoint(if_a.else_block):
                                                scf.yield_([c1_i1, cur_t, cur_ll, *cur_acc])
                                            scf.yield_(list(if_a.results))
                                        with ir.InsertionPoint(if_sig.else_block):
                                            scf.yield_([c1_i1, cur_t, cur_ll, *cur_acc])
                                        scf.yield_(list(if_sig.results))
                                    with ir.InsertionPoint(if_gk.else_block):
                                        scf.yield_([c0_i1, cur_t, cur_ll, *cur_acc])
                                    scf.yield_([arith.addi(k_i32, c1_i32), *list(if_gk.results)])
                                scf.yield_(list(w_in.results[1:]))
                            with ir.InsertionPoint(if_al.else_block):
                                scf.yield_([c0_i1, t_in, ll_in, *acc_in])

                            res_st = list(if_al.results)
                            next_any = _ptx_bar_red_or_cta(res_st[0])
                            scf.yield_([arith.addi(b_start, c_bsz), next_any, *res_st])

                        t_out = w_out.results[3]
                        ll_out = w_out.results[4]
                        acc_out = list(w_out.results[5 : 5 + cdim])
                    else:
                        t_out = c1_f
                        ll_out = cm1_i32
                        acc_out = [c0_f] * cdim

                    if_wr = scf.IfOp(active_pix)
                    with ir.InsertionPoint(if_wr.then_block):
                        op_idx = arith.index_cast(idx_ty, orig_p)
                        p_base = op_idx if cdim == 1 else arith.muli(op_idx, c_cdim_idx)
                        if has_bg:
                            bg_base = arith.index_cast(
                                idx_ty, bg_img if cdim == 1 else arith.muli(bg_img, c_cdim_i32)
                            )
                            for c in range(cdim):
                                c_off = arith.constant(idx_ty, c)
                                bg_c = memref_d.load(
                                    bgr, [bg_base if c == 0 else arith.addi(bg_base, c_off)]
                                )
                                v_c = math_d.fma(t_out, bg_c, acc_out[c])
                                memref_d.store(
                                    v_c, orgb, [p_base if c == 0 else arith.addi(p_base, c_off)]
                                )
                        else:
                            for c in range(cdim):
                                c_off = arith.constant(idx_ty, c)
                                memref_d.store(
                                    acc_out[c],
                                    orgb,
                                    [p_base if c == 0 else arith.addi(p_base, c_off)],
                                )
                        memref_d.store(arith.subf(c1_f, t_out), oalp, [op_idx])
                        if save_bwd:
                            memref_d.store(t_out, oft, [op_idx])
                            memref_d.store(ll_out, oll, [op_idx])
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])

        _run_fwd(
            m2d_ref,
            con_ref,
            col_ref,
            opa_ref,
            bg_ref,
            msk_ref,
            at_ref,
            off_ref,
            fid_ref,
            tpm_ref,
            tpc_ref,
            pmap_ref,
            out_rgb_ref,
            out_alp_ref,
            out_ft_ref,
            out_ll_ref,
            s_wcnt_ref,
            s_pits_ref,
            s_gid_ref,
            s_attr_ref,
            s_col_ref,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_rgb,), jnp.float32),
            jax.ShapeDtypeStruct((n_alp,), jnp.float32),
            jax.ShapeDtypeStruct((n_bwd,), jnp.float32),
            jax.ShapeDtypeStruct((n_bwd,), jnp.int32),
        ),
        grid=(n_at,),
        input_output_aliases={12: 0, 13: 1},
        uninit_outputs=True,
        scratch_types=(
            plgpu.SMEM((8,), jnp.int32),
            plgpu.SMEM((256,), jnp.int32),
            plgpu.SMEM((batch_sz,), jnp.int32),
            plgpu.SMEM((6 * batch_sz,), jnp.float32),
            plgpu.SMEM((batch_sz * cdim if cache_col else 1,), jnp.float32),
        ),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        bg_1d,
        msk_1d,
        active_tiles,
        tile_offsets,
        fids_1d,
        tpm_u32,
        tpc_1d,
        pmap_1d,
        zero_rgb,
        zero_alp,
    )


def _sparse_rast_bwd_pallas(
    m2d_1d: Array,
    con_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    active_tiles: Array,
    tile_offsets: Array,
    fids_1d: Array,
    tpm_u32: Array,
    tpc_1d: Array,
    pmap_1d: Array,
    final_t_1d: Array,
    last_local_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    *,
    m_count: int,
    bg_elems: int,
    n_at: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    bg_shared: bool,
    mask_shared: bool,
    n_words_u32: int,
) -> tuple[Array, Array, Array, Array, Array]:
    n_m2 = max(m_count * 2, 1)
    n_con = max(m_count * 3, 1)
    n_col = max(m_count * cdim, 1)
    n_op = max(m_count, 1)
    n_bg = max(bg_elems, 1)
    zero_bufs = mgpu_zero_buffers((n_m2, n_con, n_col, n_op, n_bg))
    if n_at == 0 or (n_isects == 0 and not has_bg):
        return zero_bufs

    batch_sz = 256
    cache_col = cdim <= 16
    tiles_per_img = tile_width * tile_height

    def kernel(*k_args):
        ro_refs = k_args[:16]
        out_refs = k_args[21:26]
        scratch_refs = k_args[26:]

        @plgpu.inline_mgpu(
            arg_types=(*(_REF_RO,) * 16, *(_REF_RW,) * 5, *(_REF_RW,) * 6),
            return_type=(),
        )
        def _run_bwd(ctx, *ir_args):
            del ctx
            (
                m2r,
                conr,
                colr,
                opar,
                bgr,
                mskr,
                atr,
                offr,
                fidr,
                tpmr,
                tpcr,
                pmapr,
                ftr,
                llr,
                vrgbr,
                valpr,
            ) = ir_args[:16]
            g_m2r, g_conr, g_colr, g_opar, g_bgr = ir_args[16:21]
            s_wcnt, s_pits, s_wmax, s_gid, s_attr, s_col = ir_args[21:27]

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid_idx = gpu_d.thread_id(gpu_d.Dimension.x)
            at_idx = gpu_d.block_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid_idx)
            at_idx_i32 = arith.index_cast(i32, at_idx)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_idx = arith.index_cast(idx_ty, warp_i32)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c2_i32 = arith.constant(i32, 2)
            c3_i32 = arith.constant(i32, 3)
            cm1_i32 = arith.constant(i32, -1)
            c_bsz = arith.constant(i32, batch_sz)
            c_ts = arith.constant(i32, tile_size)
            c_tw = arith.constant(i32, tile_width)
            c_tpi = arith.constant(i32, tiles_per_img)
            c_nis = arith.constant(i32, n_isects)
            c_cdim_idx = arith.constant(idx_ty, cdim)
            c_cdim_i32 = arith.constant(i32, cdim)
            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32)

            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c_nlog2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_a = arith.constant(f32, float(MAX_ALPHA))
            c_min_oma = arith.constant(f32, float(MIN_ONE_MINUS_ALPHA))
            c_a_thr = arith.constant(f32, float(ALPHA_THRESHOLD))

            tile_id = memref_d.load(atr, [at_idx])
            if_tid = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, tile_id, c0_i32))
            with ir.InsertionPoint(if_tid.then_block):
                if_gt0 = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.sgt, at_idx_i32, c0_i32), [i32], has_else=True
                )
                with ir.InsertionPoint(if_gt0.then_block):
                    scf.yield_(
                        [
                            memref_d.load(
                                tpcr, [arith.index_cast(idx_ty, arith.subi(at_idx_i32, c1_i32))]
                            )
                        ]
                    )
                with ir.InsertionPoint(if_gt0.else_block):
                    scf.yield_([c0_i32])
                prev_c = if_gt0.results[0]
                cur_c = memref_d.load(tpcr, [at_idx])
                n_pix_t = arith.subi(cur_c, prev_c)

                if_npix = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, n_pix_t, c0_i32))
                with ir.InsertionPoint(if_npix.then_block):
                    _mlir_decode_active_tile_pits(
                        tpmr,
                        at_idx_i32,
                        tid_i32,
                        tid_idx,
                        warp_i32,
                        warp_idx,
                        lane_i32,
                        s_wcnt,
                        s_pits,
                        tile_size=tile_size,
                        n_words_u32=n_words_u32,
                    )

                    img_id = arith.divui(tile_id, c_tpi)
                    rem = arith.subi(tile_id, arith.muli(img_id, c_tpi))
                    ty = arith.divui(rem, c_tw)
                    tx = arith.subi(rem, arith.muli(ty, c_tw))

                    if has_mask:
                        m_idx = arith.index_cast(idx_ty, rem if mask_shared else tile_id)
                        m_raw = memref_d.load(mskr, [m_idx])
                        enabled = arith.cmpi(
                            arith.CmpIPredicate.ne, m_raw, arith.constant(m_raw.type, 0)
                        )
                    else:
                        enabled = c1_i1
                    bg_img = c0_i32 if bg_shared else img_id
                    start = arith.minsi(arith.maxsi(memref_d.load(offr, [at_idx]), c0_i32), c_nis)
                    active_pix = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, n_pix_t)

                    # Load per-pixel geometry, final_t, last_local, v_alpha, v_rgb, and bg_dot.
                    load_tys = [f32, f32, f32, f32, f32, i32, *([f32] * cdim)]
                    bg_base_i32 = bg_img if cdim == 1 else arith.muli(bg_img, c_cdim_i32)
                    bg_base_idx = arith.index_cast(idx_ty, bg_base_i32)
                    if_ap = scf.IfOp(active_pix, load_tys, has_else=True)
                    with ir.InsertionPoint(if_ap.then_block):
                        pit = memref_d.load(s_pits, [tid_idx])
                        ly = arith.divui(pit, c_ts)
                        lx = arith.subi(pit, arith.muli(ly, c_ts))
                        py = arith.addi(arith.muli(ty, c_ts), ly)
                        px = arith.addi(arith.muli(tx, c_ts), lx)
                        orig_p = memref_d.load(
                            pmapr, [arith.index_cast(idx_ty, arith.addi(prev_c, tid_i32))]
                        )
                        op_idx = arith.index_cast(idx_ty, orig_p)
                        tf_v = memref_d.load(ftr, [op_idx])
                        va_v = memref_d.load(valpr, [op_idx])
                        ll_raw = memref_d.load(llr, [op_idx])
                        ll_v = arith.select(enabled, ll_raw, cm1_i32)
                        p_base = op_idx if cdim == 1 else arith.muli(op_idx, c_cdim_idx)
                        vr_vals = []
                        bg_d = c0_f
                        for c in range(cdim):
                            c_off = arith.constant(idx_ty, c)
                            gc = memref_d.load(
                                vrgbr, [p_base if c == 0 else arith.addi(p_base, c_off)]
                            )
                            vr_vals.append(gc)
                            if has_bg:
                                bg_c = memref_d.load(
                                    bgr, [bg_base_idx if c == 0 else arith.addi(bg_base_idx, c_off)]
                                )
                                bg_d = math_d.fma(bg_c, gc, bg_d)
                        scf.yield_(
                            [
                                arith.addf(arith.sitofp(f32, px), c05_f),
                                arith.addf(arith.sitofp(f32, py), c05_f),
                                tf_v,
                                va_v,
                                bg_d,
                                ll_v,
                                *vr_vals,
                            ]
                        )
                    with ir.InsertionPoint(if_ap.else_block):
                        scf.yield_([c0_f, c0_f, c1_f, c0_f, c0_f, cm1_i32, *([c0_f] * cdim)])

                    px_f = if_ap.results[0]
                    py_f = if_ap.results[1]
                    t_final = if_ap.results[2]
                    v_a = if_ap.results[3]
                    bg_dot = if_ap.results[4]
                    my_last = if_ap.results[5]
                    vr = list(if_ap.results[6 : 6 + cdim])
                    va_minus_bg = arith.subf(v_a, bg_dot) if has_bg else v_a
                    tf_vabg = arith.mulf(t_final, va_minus_bg)

                    if has_bg:
                        for c in range(cdim):
                            contrib = arith.select(active_pix, arith.mulf(t_final, vr[c]), c0_f)
                            bg_g = _mlir_warp_sum_f32(contrib)
                            if_bg = scf.IfOp(
                                arith.andi(is_l0, arith.cmpf(arith.CmpFPredicate.ONE, bg_g, c0_f))
                            )
                            with ir.InsertionPoint(if_bg.then_block):
                                out_bg = (
                                    bg_base_i32
                                    if c == 0
                                    else arith.addi(bg_base_i32, arith.constant(i32, c))
                                )
                                _emit_atomic_add_elem(g_bgr, out_bg, bg_g, is_f32=True)
                                scf.yield_([])

                    if n_isects > 0:
                        w_max = _mlir_warp_max_i32(my_last)
                        if_wm = scf.IfOp(is_l0)
                        with ir.InsertionPoint(if_wm.then_block):
                            memref_d.store(w_max, s_wmax, [warp_idx])
                            scf.yield_([])
                        gpu_d.barrier()

                        b_max = memref_d.load(s_wmax, [arith.constant(idx_ty, 0)])
                        for w_i in range(1, 8):
                            wm_i = memref_d.load(s_wmax, [arith.constant(idx_ty, w_i)])
                            b_max = arith.select(
                                arith.cmpi(arith.CmpIPredicate.sgt, b_max, wm_i), b_max, wm_i
                            )

                        chunk_end0 = arith.addi(b_max, c1_i32)
                        bwd_tys = [i32, f32, *([f32] * cdim)]
                        w_ch = scf.WhileOp(bwd_tys, [chunk_end0, t_final, *([c0_f] * cdim)])
                        cb = w_ch.before.blocks.append(*bwd_tys)
                        ca = w_ch.after.blocks.append(*bwd_tys)
                        with ir.InsertionPoint(cb):
                            scf.ConditionOp(
                                arith.cmpi(arith.CmpIPredicate.sgt, cb.arguments[0], c0_i32),
                                list(cb.arguments),
                            )
                        with ir.InsertionPoint(ca):
                            ch_end = ca.arguments[0]
                            t_ch = ca.arguments[1]
                            buf_ch = list(ca.arguments[2 : 2 + cdim])
                            ch_start = arith.maxsi(c0_i32, arith.subi(ch_end, c_bsz))
                            ch_len = arith.subi(ch_end, ch_start)

                            if_ld = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, ch_len))
                            with ir.InsertionPoint(if_ld.then_block):
                                g_pos_i32 = arith.addi(arith.addi(start, ch_start), tid_i32)
                                if_gp = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.slt, g_pos_i32, c_nis),
                                    [i32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_gp.then_block):
                                    scf.yield_(
                                        [memref_d.load(fidr, [arith.index_cast(idx_ty, g_pos_i32)])]
                                    )
                                with ir.InsertionPoint(if_gp.else_block):
                                    scf.yield_([cm1_i32])
                                g = if_gp.results[0]
                                memref_d.store(g, s_gid, [tid_idx])
                                if_g = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g, c0_i32))
                                with ir.InsertionPoint(if_g.then_block):
                                    gi = arith.index_cast(idx_ty, g)
                                    i64_ty = ir.IntegerType.get_signless(64)
                                    g2_i64 = arith.shli(
                                        arith.extsi(i64_ty, g), arith.constant(i64_ty, 1)
                                    )
                                    g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                                    m2x, m2y = _ptx_ld_global_v2_f32(m2r, g2_i64)
                                    memref_d.store(m2x, s_attr, [tid_idx])
                                    memref_d.store(
                                        m2y,
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(conr, [g3]),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 2 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(
                                            conr, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 3 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(
                                            conr, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 4 * batch_sz), tid_idx)],
                                    )
                                    memref_d.store(
                                        memref_d.load(opar, [gi]),
                                        s_attr,
                                        [arith.addi(arith.constant(idx_ty, 5 * batch_sz), tid_idx)],
                                    )
                                    if cache_col:
                                        gb = gi if cdim == 1 else arith.muli(gi, c_cdim_idx)
                                        sb = (
                                            tid_idx
                                            if cdim == 1
                                            else arith.muli(tid_idx, c_cdim_idx)
                                        )
                                        for c in range(cdim):
                                            c_off = arith.constant(idx_ty, c)
                                            cv = memref_d.load(
                                                colr, [gb if c == 0 else arith.addi(gb, c_off)]
                                            )
                                            memref_d.store(
                                                cv, s_col, [sb if c == 0 else arith.addi(sb, c_off)]
                                            )
                                    scf.yield_([])
                                scf.yield_([])
                            gpu_d.barrier()

                            # Warp-uniform guard: skip entire chunk for warps above w_max.
                            st_tys = [f32, *([f32] * cdim)]
                            if_wa = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.sle, ch_start, w_max),
                                st_tys,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_wa.then_block):
                                k0 = arith.minsi(
                                    arith.subi(ch_len, c1_i32), arith.subi(w_max, ch_start)
                                )
                                k_tys = [i32, *st_tys]
                                w_k = scf.WhileOp(k_tys, [k0, t_ch, *buf_ch])
                                kb = w_k.before.blocks.append(*k_tys)
                                ka = w_k.after.blocks.append(*k_tys)
                                with ir.InsertionPoint(kb):
                                    scf.ConditionOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.sge, kb.arguments[0], c0_i32
                                        ),
                                        list(kb.arguments),
                                    )
                                with ir.InsertionPoint(ka):
                                    k_i32 = ka.arguments[0]
                                    cur_t = ka.arguments[1]
                                    cur_buf = list(ka.arguments[2 : 2 + cdim])
                                    k_idx = arith.index_cast(idx_ty, k_i32)
                                    step = arith.addi(ch_start, k_i32)
                                    gk = memref_d.load(s_gid, [k_idx])

                                    can_hit = arith.andi(
                                        arith.andi(
                                            arith.cmpi(arith.CmpIPredicate.sge, gk, c0_i32),
                                            active_pix,
                                        ),
                                        arith.cmpi(arith.CmpIPredicate.sle, step, my_last),
                                    )
                                    ev_tys = [i1, f32, f32, f32, f32, f32, f32, f32, f32]
                                    if_ev = scf.IfOp(can_hit, ev_tys, has_else=True)
                                    with ir.InsertionPoint(if_ev.then_block):
                                        mx_k = memref_d.load(s_attr, [k_idx])
                                        my_k = memref_d.load(
                                            s_attr,
                                            [arith.addi(arith.constant(idx_ty, batch_sz), k_idx)],
                                        )
                                        c0_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 2 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        c1_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 3 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        c2_k = memref_d.load(
                                            s_attr,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, 4 * batch_sz), k_idx
                                                )
                                            ],
                                        )
                                        dx = arith.subf(mx_k, px_f)
                                        dy = arith.subf(my_k, py_f)
                                        sigma = math_d.fma(
                                            c05_f,
                                            math_d.fma(
                                                c0_k,
                                                arith.mulf(dx, dx),
                                                arith.mulf(c2_k, arith.mulf(dy, dy)),
                                            ),
                                            arith.mulf(c1_k, arith.mulf(dx, dy)),
                                        )
                                        if_sg = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, sigma, c0_f),
                                            ev_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_sg.then_block):
                                            op_k = memref_d.load(
                                                s_attr,
                                                [
                                                    arith.addi(
                                                        arith.constant(idx_ty, 5 * batch_sz), k_idx
                                                    )
                                                ],
                                            )
                                            vis = _ptx_ex2_approx(arith.mulf(c_nlog2e, sigma))
                                            raw_a = arith.mulf(op_k, vis)
                                            alpha = arith.select(
                                                arith.cmpf(arith.CmpFPredicate.OLT, raw_a, c_max_a),
                                                raw_a,
                                                c_max_a,
                                            )
                                            h_ok = arith.cmpf(
                                                arith.CmpFPredicate.OGE, alpha, c_a_thr
                                            )
                                            scf.yield_(
                                                [h_ok, dx, dy, c0_k, c1_k, c2_k, vis, raw_a, alpha]
                                            )
                                        with ir.InsertionPoint(if_sg.else_block):
                                            scf.yield_([c0_i1] + [c0_f] * 8)
                                        scf.yield_(list(if_sg.results))
                                    with ir.InsertionPoint(if_ev.else_block):
                                        scf.yield_([c0_i1] + [c0_f] * 8)

                                    hit = if_ev.results[0]
                                    dx, dy, c0_k, c1_k, c2_k, vis, raw_a, alpha = if_ev.results[1:]

                                    if_any = scf.IfOp(_ptx_vote_any(hit), st_tys, has_else=True)
                                    with ir.InsertionPoint(if_any.then_block):
                                        # Load color values once per hit (or 0 for non-hit lanes).
                                        hit_tys = [
                                            f32,
                                            f32,
                                            f32,
                                            f32,
                                            f32,
                                            f32,
                                            f32,
                                            f32,
                                            *([f32] * cdim),
                                        ]
                                        if_h = scf.IfOp(hit, hit_tys, has_else=True)
                                        with ir.InsertionPoint(if_h.then_block):
                                            oma_raw = arith.subf(c1_f, alpha)
                                            oma = arith.select(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT, oma_raw, c_min_oma
                                                ),
                                                oma_raw,
                                                c_min_oma,
                                            )
                                            ra = _ptx_rcp_approx(oma)
                                            t_b = arith.mulf(cur_t, ra)
                                            fac = arith.mulf(alpha, t_b)
                                            va_term = arith.mulf(tf_vabg, ra)
                                            new_buf = []
                                            if cache_col:
                                                cb = (
                                                    k_idx
                                                    if cdim == 1
                                                    else arith.muli(k_idx, c_cdim_idx)
                                                )
                                                for c in range(cdim):
                                                    c_off = arith.constant(idx_ty, c)
                                                    cg = memref_d.load(
                                                        s_col,
                                                        [cb if c == 0 else arith.addi(cb, c_off)],
                                                    )
                                                    va_term = math_d.fma(
                                                        arith.subf(
                                                            arith.mulf(cg, t_b),
                                                            arith.mulf(cur_buf[c], ra),
                                                        ),
                                                        vr[c],
                                                        va_term,
                                                    )
                                                    new_buf.append(math_d.fma(cg, fac, cur_buf[c]))
                                            else:
                                                gi_k = arith.index_cast(idx_ty, gk)
                                                gb_idx = (
                                                    gi_k
                                                    if cdim == 1
                                                    else arith.muli(gi_k, c_cdim_idx)
                                                )
                                                for c in range(cdim):
                                                    c_off = arith.constant(idx_ty, c)
                                                    cg = memref_d.load(
                                                        colr,
                                                        [
                                                            gb_idx
                                                            if c == 0
                                                            else arith.addi(gb_idx, c_off)
                                                        ],
                                                    )
                                                    va_term = math_d.fma(
                                                        arith.subf(
                                                            arith.mulf(cg, t_b),
                                                            arith.mulf(cur_buf[c], ra),
                                                        ),
                                                        vr[c],
                                                        va_term,
                                                    )
                                                    new_buf.append(math_d.fma(cg, fac, cur_buf[c]))

                                            unclamped = arith.cmpf(
                                                arith.CmpFPredicate.OLE, raw_a, c_max_a
                                            )
                                            va_u = arith.select(unclamped, va_term, c0_f)
                                            vs = arith.mulf(arith.negf(raw_a), va_u)
                                            gop_l = arith.mulf(vis, va_u)
                                            vx = arith.mulf(vs, dx)
                                            vy = arith.mulf(vs, dy)
                                            gc0_l = arith.mulf(c05_f, arith.mulf(vx, dx))
                                            gc1_l = arith.mulf(vx, dy)
                                            gc2_l = arith.mulf(c05_f, arith.mulf(vy, dy))
                                            gm0_l = math_d.fma(c0_k, vx, arith.mulf(c1_k, vy))
                                            gm1_l = math_d.fma(c1_k, vx, arith.mulf(c2_k, vy))
                                            scf.yield_(
                                                [
                                                    gm0_l,
                                                    gm1_l,
                                                    gc0_l,
                                                    gc1_l,
                                                    gc2_l,
                                                    gop_l,
                                                    fac,
                                                    t_b,
                                                    *new_buf,
                                                ]
                                            )
                                        with ir.InsertionPoint(if_h.else_block):
                                            scf.yield_(
                                                [
                                                    c0_f,
                                                    c0_f,
                                                    c0_f,
                                                    c0_f,
                                                    c0_f,
                                                    c0_f,
                                                    c0_f,
                                                    cur_t,
                                                    *cur_buf,
                                                ]
                                            )

                                        gm0 = _mlir_warp_sum_f32(if_h.results[0])
                                        gm1 = _mlir_warp_sum_f32(if_h.results[1])
                                        gc0 = _mlir_warp_sum_f32(if_h.results[2])
                                        gc1 = _mlir_warp_sum_f32(if_h.results[3])
                                        gc2 = _mlir_warp_sum_f32(if_h.results[4])
                                        gop = _mlir_warp_sum_f32(if_h.results[5])
                                        fac_w = if_h.results[6]
                                        next_t = if_h.results[7]
                                        next_buf = list(if_h.results[8 : 8 + cdim])

                                        if_at0 = scf.IfOp(is_l0)
                                        with ir.InsertionPoint(if_at0.then_block):
                                            g2_i32 = arith.muli(gk, c2_i32)
                                            g3_i32 = arith.muli(gk, c3_i32)
                                            for target_ir, idx_v, val_v in (
                                                (g_m2r, g2_i32, gm0),
                                                (g_m2r, arith.addi(g2_i32, c1_i32), gm1),
                                                (g_conr, g3_i32, gc0),
                                                (g_conr, arith.addi(g3_i32, c1_i32), gc1),
                                                (g_conr, arith.addi(g3_i32, c2_i32), gc2),
                                                (g_opar, gk, gop),
                                            ):
                                                if_nz = scf.IfOp(
                                                    arith.cmpf(arith.CmpFPredicate.ONE, val_v, c0_f)
                                                )
                                                with ir.InsertionPoint(if_nz.then_block):
                                                    _emit_atomic_add_elem(
                                                        target_ir, idx_v, val_v, is_f32=True
                                                    )
                                                    scf.yield_([])
                                            scf.yield_([])

                                        gb_i32 = gk if cdim == 1 else arith.muli(gk, c_cdim_i32)
                                        for c in range(cdim):
                                            gcol_c = _mlir_warp_sum_f32(arith.mulf(fac_w, vr[c]))
                                            if_nz = scf.IfOp(
                                                arith.andi(
                                                    is_l0,
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.ONE, gcol_c, c0_f
                                                    ),
                                                )
                                            )
                                            with ir.InsertionPoint(if_nz.then_block):
                                                out_c = (
                                                    gb_i32
                                                    if c == 0
                                                    else arith.addi(gb_i32, arith.constant(i32, c))
                                                )
                                                _emit_atomic_add_elem(
                                                    g_colr, out_c, gcol_c, is_f32=True
                                                )
                                                scf.yield_([])
                                        scf.yield_([next_t, *next_buf])
                                    with ir.InsertionPoint(if_any.else_block):
                                        scf.yield_([cur_t, *cur_buf])

                                    scf.yield_([arith.subi(k_i32, c1_i32), *list(if_any.results)])
                                scf.yield_(list(w_k.results[1:]))
                            with ir.InsertionPoint(if_wa.else_block):
                                scf.yield_([t_ch, *buf_ch])

                            gpu_d.barrier()
                            scf.yield_([ch_start, *list(if_wa.results)])
                    scf.yield_([])
                scf.yield_([])

        _run_bwd(*ro_refs, *out_refs, *scratch_refs)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_m2,), jnp.float32),
            jax.ShapeDtypeStruct((n_con,), jnp.float32),
            jax.ShapeDtypeStruct((n_col,), jnp.float32),
            jax.ShapeDtypeStruct((n_op,), jnp.float32),
            jax.ShapeDtypeStruct((n_bg,), jnp.float32),
        ),
        grid=(n_at,),
        input_output_aliases={16: 0, 17: 1, 18: 2, 19: 3, 20: 4},
        scratch_types=(
            plgpu.SMEM((8,), jnp.int32),
            plgpu.SMEM((256,), jnp.int32),
            plgpu.SMEM((8,), jnp.int32),
            plgpu.SMEM((batch_sz,), jnp.int32),
            plgpu.SMEM((6 * batch_sz,), jnp.float32),
            plgpu.SMEM((batch_sz * cdim if cache_col else 1,), jnp.float32),
        ),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        bg_1d,
        msk_1d,
        active_tiles,
        tile_offsets,
        fids_1d,
        tpm_u32,
        tpc_1d,
        pmap_1d,
        final_t_1d,
        last_local_1d,
        v_rgb_1d,
        v_alpha_1d,
        *zero_bufs,
    )
