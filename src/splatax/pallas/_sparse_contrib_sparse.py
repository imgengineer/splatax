# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU sparse contributing-Gaussian query kernels."""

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

from .._backend_utils import _safe_contrib_inputs
from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _ptx_bar_red_or_cta,
    _ptx_ex2_approx,
    _ptx_ld_global_v2_f32,
    mgpu_call,
)
from ._sparse_common import (
    _NEG_LOG2E,
    _mlir_decode_active_tile_pits,
    _tpm_to_u32,
)
from ._sparse_contrib_dense import (
    _mlir_contrib_epilogue,
    _mlir_contrib_inner_step,
)


def _contrib_sparse_pallas(
    m2d_1d: Array,
    con_1d: Array,
    opa_1d: Array,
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
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    n_gauss: int,
    k_cap: int,
    mode: int,
    modulo_n_gauss: bool,
    n_words_u32: int,
) -> tuple[Array, Array, Array, Array]:
    batch_sz = 256
    tiles_per_img = tiles_x * tiles_y
    reg_topk = mode == 2 and 0 < k_cap <= 32
    use_gmem_topk = mode == 2 and k_cap > 32
    c_len = max(n_pix, 1) if mode == 0 else 1
    id_len = max(n_pix * k_cap, 1) if mode != 0 else 1

    # Initialize output buffers defensively so any skipped pixel (e.g. partial active_tiles) is deterministic.
    init_cnt = jnp.zeros((c_len,), dtype=jnp.int32)
    init_alp = jnp.zeros((c_len,), dtype=jnp.float32)
    init_ids = jnp.full((id_len,), -1, dtype=jnp.int32)
    init_ws = jnp.zeros((id_len,), dtype=jnp.float32)

    def kernel(
        m2d_ref,
        con_ref,
        opa_ref,
        at_ref,
        off_ref,
        fid_ref,
        tpm_ref,
        tpc_ref,
        pmap_ref,
        _ic_in,
        _ia_in,
        _ii_in,
        _iw_in,
        ocnt_ref,
        oalp_ref,
        oid_ref,
        ow_ref,
        s_wcnt_ref,
        s_pits_ref,
        s_gid_ref,
        s_attr_ref,
    ):
        del _ic_in, _ia_in, _ii_in, _iw_in

        @plgpu.inline_mgpu(
            arg_types=(*(_REF_RO,) * 9, *(_REF_RW,) * 4, *(_REF_RW,) * 4),
            return_type=(),
        )
        def _run(
            ctx,
            m2r,
            conr,
            opar,
            atr,
            offr,
            fidr,
            tpmr,
            tpcr,
            pmapr,
            ocntr,
            oalpr,
            oidr,
            owr,
            s_wcnt,
            s_pits,
            s_gid,
            s_attr,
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
            c_tx = arith.constant(i32, tiles_x)
            c_tpi = arith.constant(i32, tiles_per_img)
            c_nis = arith.constant(i32, n_isects)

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
                    ty = arith.divui(rem, c_tx)
                    tx = arith.subi(rem, arith.muli(ty, c_tx))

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
                    orig_p_idx = arith.index_cast(idx_ty, orig_p)

                    start = arith.minsi(arith.maxsi(memref_d.load(offr, [at_idx]), c0_i32), c_nis)
                    end_raw = memref_d.load(
                        offr, [arith.index_cast(idx_ty, arith.addi(at_idx_i32, c1_i32))]
                    )
                    end = arith.minsi(arith.maxsi(end_raw, start), c_nis)

                    n_tk = k_cap if reg_topk else 0
                    st_tys = [i1, f32, i32, *([i32] * n_tk), *([f32] * n_tk)]
                    init_tk_ids = [cm1_i32] * n_tk
                    init_tk_ws = [c0_f] * n_tk

                    if n_isects > 0:
                        init_any = _ptx_bar_red_or_cta(active_pix)
                        outer_tys = [i32, i1, *st_tys]
                        outer_init = [
                            start,
                            init_any,
                            active_pix,
                            c1_f,
                            c0_i32,
                            *init_tk_ids,
                            *init_tk_ws,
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
                            cnt_in = oa.arguments[4]
                            tk_ids_in = list(oa.arguments[5 : 5 + n_tk])
                            tk_ws_in = list(oa.arguments[5 + n_tk : 5 + 2 * n_tk])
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
                                    scf.yield_([])
                                scf.yield_([])
                            gpu_d.barrier()

                            if_al = scf.IfOp(alive_in, st_tys, has_else=True)
                            with ir.InsertionPoint(if_al.then_block):
                                in_tys = [i32, *st_tys]
                                w_in = scf.WhileOp(
                                    in_tys, [c0_i32, c1_i1, t_in, cnt_in, *tk_ids_in, *tk_ws_in]
                                )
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
                                    cur_cnt = ia.arguments[3]
                                    cur_ids = list(ia.arguments[4 : 4 + n_tk])
                                    cur_ws = list(ia.arguments[4 + n_tk : 4 + 2 * n_tk])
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
                                                    w_v = arith.mulf(alpha, cur_t)
                                                    new_ids, new_ws = _mlir_contrib_inner_step(
                                                        mode=mode,
                                                        k_cap=k_cap,
                                                        reg_topk=reg_topk,
                                                        modulo_n_gauss=modulo_n_gauss,
                                                        n_gauss=n_gauss,
                                                        gk=gk,
                                                        w=w_v,
                                                        cnt=cur_cnt,
                                                        pix_out_idx=orig_p_idx,
                                                        oidr=oidr,
                                                        owr=owr,
                                                        tk_ids=cur_ids,
                                                        tk_ws=cur_ws,
                                                    )
                                                    scf.yield_(
                                                        [
                                                            c1_i1,
                                                            next_t,
                                                            arith.addi(cur_cnt, c1_i32),
                                                            *new_ids,
                                                            *new_ws,
                                                        ]
                                                    )
                                                with ir.InsertionPoint(if_keep.else_block):
                                                    scf.yield_(
                                                        [c0_i1, cur_t, cur_cnt, *cur_ids, *cur_ws]
                                                    )
                                                scf.yield_(list(if_keep.results))
                                            with ir.InsertionPoint(if_a.else_block):
                                                scf.yield_(
                                                    [c1_i1, cur_t, cur_cnt, *cur_ids, *cur_ws]
                                                )
                                            scf.yield_(list(if_a.results))
                                        with ir.InsertionPoint(if_sig.else_block):
                                            scf.yield_([c1_i1, cur_t, cur_cnt, *cur_ids, *cur_ws])
                                        scf.yield_(list(if_sig.results))
                                    with ir.InsertionPoint(if_gk.else_block):
                                        scf.yield_([c0_i1, cur_t, cur_cnt, *cur_ids, *cur_ws])
                                    scf.yield_([arith.addi(k_i32, c1_i32), *list(if_gk.results)])
                                scf.yield_(list(w_in.results[1:]))
                            with ir.InsertionPoint(if_al.else_block):
                                scf.yield_([c0_i1, t_in, cnt_in, *tk_ids_in, *tk_ws_in])

                            res_st = list(if_al.results)
                            next_any = _ptx_bar_red_or_cta(res_st[0])
                            scf.yield_([arith.addi(b_start, c_bsz), next_any, *res_st])

                        t_out = w_out.results[3]
                        cnt_out = w_out.results[4]
                        tk_ids_out = list(w_out.results[5 : 5 + n_tk])
                        tk_ws_out = list(w_out.results[5 + n_tk : 5 + 2 * n_tk])
                    else:
                        t_out = c1_f
                        cnt_out = c0_i32
                        tk_ids_out = init_tk_ids
                        tk_ws_out = init_tk_ws

                    if_wr = scf.IfOp(active_pix)
                    with ir.InsertionPoint(if_wr.then_block):
                        _mlir_contrib_epilogue(
                            mode=mode,
                            k_cap=k_cap,
                            reg_topk=reg_topk,
                            modulo_n_gauss=modulo_n_gauss,
                            n_gauss=n_gauss,
                            t_out=t_out,
                            cnt_out=cnt_out,
                            pix_out_idx=orig_p_idx,
                            ocntr=ocntr,
                            oalpr=oalpr,
                            oidr=oidr,
                            owr=owr,
                            tk_ids=tk_ids_out,
                            tk_ws=tk_ws_out,
                        )
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])

        _run(
            m2d_ref,
            con_ref,
            opa_ref,
            at_ref,
            off_ref,
            fid_ref,
            tpm_ref,
            tpc_ref,
            pmap_ref,
            ocnt_ref,
            oalp_ref,
            oid_ref,
            ow_ref,
            s_wcnt_ref,
            s_pits_ref,
            s_gid_ref,
            s_attr_ref,
        )

    del use_gmem_topk
    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((c_len,), jnp.int32),
            jax.ShapeDtypeStruct((c_len,), jnp.float32),
            jax.ShapeDtypeStruct((id_len,), jnp.int32),
            jax.ShapeDtypeStruct((id_len,), jnp.float32),
        ),
        grid=(n_at,),
        input_output_aliases={9: 0, 10: 1, 11: 2, 12: 3},
        scratch_types=(
            plgpu.SMEM((8,), jnp.int32),
            plgpu.SMEM((256,), jnp.int32),
            plgpu.SMEM((batch_sz,), jnp.int32),
            plgpu.SMEM((6 * batch_sz,), jnp.float32),
        ),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m2d_1d,
        con_1d,
        opa_1d,
        active_tiles,
        tile_offsets,
        fids_1d,
        tpm_u32,
        tpc_1d,
        pmap_1d,
        init_cnt,
        init_alp,
        init_ids,
        init_ws,
    )


def rasterize_num_contributing_gaussians_sparse_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU sparse-pixel count & alpha of contributing Gaussians."""
    del image_width, image_height, packed
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            "rasterize_num_contributing_gaussians_sparse_pallas requires 1 <= tile_size <= 16, "
            f"got {ts}"
        )
    P = int(pixel_map.shape[0])
    AT = int(active_tiles.shape[0])
    if P == 0 or AT == 0:
        return jnp.zeros((P,), dtype=jnp.int32), jnp.zeros((P,), dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    tpm_u32, n_words_u32 = _tpm_to_u32(tile_pixel_mask)
    cnt, alp, _, _ = _contrib_sparse_pallas(
        m2d_s,
        con_s,
        opa_s,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tpm_u32,
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
        n_pix=P,
        n_at=AT,
        tile_size=ts,
        tiles_x=int(tile_width),
        tiles_y=int(tile_height),
        n_isects=n_isects,
        n_gauss=1,
        k_cap=0,
        mode=0,
        modulo_n_gauss=False,
        n_words_u32=n_words_u32,
    )
    return cnt[:P], alp[:P]


def rasterize_contributing_gaussian_ids_sparse_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_contributing_gaussians: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU sparse-pixel contributing Gaussian IDs and weights."""
    del image_width, image_height
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            "rasterize_contributing_gaussian_ids_sparse_pallas requires 1 <= tile_size <= 16, "
            f"got {ts}"
        )
    P = int(pixel_map.shape[0])
    AT = int(active_tiles.shape[0])
    if P == 0:
        return jnp.zeros((0, 0), dtype=jnp.int32), jnp.zeros((0, 0), dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    if isinstance(num_contributing_gaussians, jax.core.Tracer):
        K = min(int(opacities.shape[-1]) if not packed else int(opacities.size), n_isects)
    else:
        K = int(jnp.max(num_contributing_gaussians))
    if K == 0 or AT == 0:
        return jnp.full((P, K), -1, dtype=jnp.int32), jnp.zeros((P, K), dtype=jnp.float32)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    tpm_u32, n_words_u32 = _tpm_to_u32(tile_pixel_mask)
    _, _, ids, ws = _contrib_sparse_pallas(
        m2d_s,
        con_s,
        opa_s,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tpm_u32,
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
        n_pix=P,
        n_at=AT,
        tile_size=ts,
        tiles_x=int(tile_width),
        tiles_y=int(tile_height),
        n_isects=n_isects,
        n_gauss=n_gauss,
        k_cap=K,
        mode=1,
        modulo_n_gauss=not packed,
        n_words_u32=n_words_u32,
    )
    return ids[: P * K].reshape(P, K), ws[: P * K].reshape(P, K)


def rasterize_top_contributing_gaussian_ids_sparse_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    active_tiles: Array,
    tile_offsets: Array,
    flatten_ids: Array,
    tile_pixel_mask: Array,
    tile_pixel_cumsum: Array,
    pixel_map: Array,
    num_depth_samples: int,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_width: int,
    tile_height: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU sparse-pixel top-K contributing Gaussian IDs & weights in arrival order."""
    del image_width, image_height
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            "rasterize_top_contributing_gaussian_ids_sparse_pallas requires 1 <= tile_size <= 16, "
            f"got {ts}"
        )
    P = int(pixel_map.shape[0])
    S = int(num_depth_samples)
    AT = int(active_tiles.shape[0])
    if P == 0 or S <= 0:
        return jnp.zeros((P, max(S, 0)), dtype=jnp.int32), jnp.zeros(
            (P, max(S, 0)), dtype=jnp.float32
        )
    if AT == 0:
        return jnp.full((P, S), -1, dtype=jnp.int32), jnp.zeros((P, S), dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    tpm_u32, n_words_u32 = _tpm_to_u32(tile_pixel_mask)
    _, _, ids, ws = _contrib_sparse_pallas(
        m2d_s,
        con_s,
        opa_s,
        active_tiles.astype(jnp.int32).reshape(-1),
        tile_offsets.astype(jnp.int32).reshape(-1),
        fids_safe,
        tpm_u32,
        tile_pixel_cumsum.astype(jnp.int32).reshape(-1),
        pixel_map.astype(jnp.int32).reshape(-1),
        n_pix=P,
        n_at=AT,
        tile_size=ts,
        tiles_x=int(tile_width),
        tiles_y=int(tile_height),
        n_isects=n_isects,
        n_gauss=n_gauss,
        k_cap=S,
        mode=2,
        modulo_n_gauss=not packed,
        n_words_u32=n_words_u32,
    )
    return ids[: P * S].reshape(P, S), ws[: P * S].reshape(P, S)
