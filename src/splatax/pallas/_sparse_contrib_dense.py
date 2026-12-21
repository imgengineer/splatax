# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU dense contributing-Gaussian query kernels."""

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

from .._backend_utils import _safe_contrib_inputs
from .._constants import (
    ALPHA_THRESHOLD,
    MAX_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _extract_splat,
    _ptx_bar_red_or_cta,
    _ptx_ex2_approx,
    _ptx_ld_global_v2_f32,
    mgpu_call,
    mgpu_planar_snake_2d,
    mgpu_program_id,
)
from ._sparse_common import _NEG_LOG2E


def _mlir_contrib_inner_step(
    *,
    mode: int,
    k_cap: int,
    reg_topk: bool,
    modulo_n_gauss: bool,
    n_gauss: int,
    gk: ir.Value,
    w: ir.Value,
    cnt: ir.Value,
    pix_out_idx: ir.Value,
    oidr: ir.Value,
    owr: ir.Value,
    tk_ids: list[ir.Value],
    tk_ws: list[ir.Value],
) -> tuple[list[ir.Value], list[ir.Value]]:
    """Emit mode-specific per-hit update for contributing Gaussian queries."""
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    c_kcap = arith.constant(i32, k_cap)
    c_kcap_idx = arith.constant(idx_ty, k_cap)

    if mode == 1:
        if_room = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, cnt, c_kcap))
        with ir.InsertionPoint(if_room.then_block):
            gid = arith.remui(gk, arith.constant(i32, n_gauss)) if modulo_n_gauss else gk
            slot = arith.addi(arith.muli(pix_out_idx, c_kcap_idx), arith.index_cast(idx_ty, cnt))
            memref_d.store(gid, oidr, [slot])
            memref_d.store(w, owr, [slot])
            scf.yield_([])
        return tk_ids, tk_ws

    if mode == 2 and k_cap > 0:
        if reg_topk:
            has_room = arith.cmpi(arith.CmpIPredicate.slt, cnt, c_kcap)
            if_rm = scf.IfOp(has_room, [i32] * k_cap + [ir.F32Type.get()] * k_cap, has_else=True)
            with ir.InsertionPoint(if_rm.then_block):
                n_ids = []
                n_ws = []
                for s in range(k_cap):
                    eq_s = arith.cmpi(arith.CmpIPredicate.eq, cnt, arith.constant(i32, s))
                    n_ids.append(arith.select(eq_s, gk, tk_ids[s]))
                    n_ws.append(arith.select(eq_s, w, tk_ws[s]))
                scf.yield_(n_ids + n_ws)
            with ir.InsertionPoint(if_rm.else_block):
                min_p = arith.constant(i32, 0)
                min_v = tk_ws[0]
                for s in range(1, k_cap):
                    lt_s = arith.cmpf(arith.CmpFPredicate.OLT, tk_ws[s], min_v)
                    min_v = arith.select(lt_s, tk_ws[s], min_v)
                    min_p = arith.select(lt_s, arith.constant(i32, s), min_p)
                do_rep = arith.cmpf(arith.CmpFPredicate.OGT, w, min_v)
                n_ids = []
                n_ws = []
                for s in range(k_cap - 1):
                    sh = arith.andi(
                        do_rep, arith.cmpi(arith.CmpIPredicate.sge, arith.constant(i32, s), min_p)
                    )
                    n_ids.append(arith.select(sh, tk_ids[s + 1], tk_ids[s]))
                    n_ws.append(arith.select(sh, tk_ws[s + 1], tk_ws[s]))
                n_ids.append(arith.select(do_rep, gk, tk_ids[k_cap - 1]))
                n_ws.append(arith.select(do_rep, w, tk_ws[k_cap - 1]))
                scf.yield_(n_ids + n_ws)
            return list(if_rm.results[:k_cap]), list(if_rm.results[k_cap:])

        # Fallback for large k_cap > 32: maintain sorted-by-arrival buffer directly in GMEM.
        c0_i32 = arith.constant(i32, 0)
        c1_i32 = arith.constant(i32, 1)
        base_out = arith.muli(pix_out_idx, c_kcap_idx)
        gid = arith.remui(gk, arith.constant(i32, n_gauss)) if modulo_n_gauss else gk
        if_rm = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, cnt, c_kcap), has_else=True)
        with ir.InsertionPoint(if_rm.then_block):
            sl = arith.addi(base_out, arith.index_cast(idx_ty, cnt))
            memref_d.store(gid, oidr, [sl])
            memref_d.store(w, owr, [sl])
            scf.yield_([])
        with ir.InsertionPoint(if_rm.else_block):
            min_v0 = memref_d.load(owr, [base_out])
            f_min = scf.ForOp(c1_i32, c_kcap, c1_i32, [c0_i32, min_v0])
            with ir.InsertionPoint(f_min.body):
                s_i32 = f_min.induction_variable
                mp_c, mv_c = f_min.inner_iter_args[0], f_min.inner_iter_args[1]
                ws_v = memref_d.load(owr, [arith.addi(base_out, arith.index_cast(idx_ty, s_i32))])
                lt_s = arith.cmpf(arith.CmpFPredicate.OLT, ws_v, mv_c)
                scf.yield_([arith.select(lt_s, s_i32, mp_c), arith.select(lt_s, ws_v, mv_c)])
            min_p = f_min.results[0]
            min_v = f_min.results[1]
            if_rep = scf.IfOp(arith.cmpf(arith.CmpFPredicate.OGT, w, min_v))
            with ir.InsertionPoint(if_rep.then_block):
                c_km1 = arith.constant(i32, k_cap - 1)
                f_sh = scf.ForOp(min_p, c_km1, c1_i32)
                with ir.InsertionPoint(f_sh.body):
                    s_i32 = f_sh.induction_variable
                    s_idx = arith.addi(base_out, arith.index_cast(idx_ty, s_i32))
                    sn_idx = arith.addi(s_idx, arith.constant(idx_ty, 1))
                    memref_d.store(memref_d.load(oidr, [sn_idx]), oidr, [s_idx])
                    memref_d.store(memref_d.load(owr, [sn_idx]), owr, [s_idx])
                    scf.yield_([])
                last_sl = arith.addi(base_out, arith.constant(idx_ty, k_cap - 1))
                memref_d.store(gid, oidr, [last_sl])
                memref_d.store(w, owr, [last_sl])
                scf.yield_([])
            scf.yield_([])
        return tk_ids, tk_ws

    return tk_ids, tk_ws


def _mlir_contrib_epilogue(
    *,
    mode: int,
    k_cap: int,
    reg_topk: bool,
    modulo_n_gauss: bool,
    n_gauss: int,
    t_out: ir.Value,
    cnt_out: ir.Value,
    pix_out_idx: ir.Value,
    ocntr: ir.Value,
    oalpr: ir.Value,
    oidr: ir.Value,
    owr: ir.Value,
    tk_ids: list[ir.Value],
    tk_ws: list[ir.Value],
) -> None:
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c1_i32 = arith.constant(i32, 1)
    cm1_i32 = arith.constant(i32, -1)
    c0_f = arith.constant(f32, 0.0)
    c1_f = arith.constant(f32, 1.0)
    c_kcap = arith.constant(i32, k_cap)
    c_kcap_idx = arith.constant(idx_ty, k_cap)

    if mode == 0:
        memref_d.store(cnt_out, ocntr, [pix_out_idx])
        memref_d.store(arith.subf(c1_f, t_out), oalpr, [pix_out_idx])
    elif mode == 1:
        base = arith.muli(pix_out_idx, c_kcap_idx)
        f_pad = scf.ForOp(cnt_out, c_kcap, c1_i32)
        with ir.InsertionPoint(f_pad.body):
            c_i = f_pad.induction_variable
            sl = arith.addi(base, arith.index_cast(idx_ty, c_i))
            memref_d.store(cm1_i32, oidr, [sl])
            memref_d.store(c0_f, owr, [sl])
            scf.yield_([])
    elif mode == 2 and k_cap > 0:
        base = arith.muli(pix_out_idx, c_kcap_idx)
        if reg_topk:
            c_ng = arith.constant(i32, n_gauss)
            for s in range(k_cap):
                raw_g = tk_ids[s]
                if modulo_n_gauss:
                    out_g = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sge, raw_g, c0_i32),
                        arith.remui(raw_g, c_ng),
                        raw_g,
                    )
                else:
                    out_g = raw_g
                sl = base if s == 0 else arith.addi(base, arith.constant(idx_ty, s))
                memref_d.store(out_g, oidr, [sl])
                memref_d.store(tk_ws[s], owr, [sl])
        else:
            f_pad = scf.ForOp(cnt_out, c_kcap, c1_i32)
            with ir.InsertionPoint(f_pad.body):
                c_i = f_pad.induction_variable
                sl = arith.addi(base, arith.index_cast(idx_ty, c_i))
                memref_d.store(cm1_i32, oidr, [sl])
                memref_d.store(c0_f, owr, [sl])
                scf.yield_([])


def _contrib_dense_pallas(
    m2d_1d: Array,
    con_1d: Array,
    opa_1d: Array,
    offsets_1d: Array,
    fids_1d: Array,
    *,
    n_images: int,
    width: int,
    height: int,
    tile_size: int,
    tiles_x: int,
    tiles_y: int,
    n_isects: int,
    n_gauss: int,
    k_cap: int,
    mode: int,
    modulo_n_gauss: bool,
) -> tuple[Array, Array, Array, Array]:
    pixels_per_tile = tile_size * tile_size
    num_threads = 1 if pixels_per_tile <= 128 else 2
    block_sz = 128 * num_threads
    pixels = n_images * height * width
    total_tiles = n_images * tiles_x * tiles_y
    reg_topk = mode == 2 and 0 < k_cap <= 32
    use_gmem_topk = mode == 2 and k_cap > 32

    def kernel(
        m2d_ref,
        con_ref,
        opa_ref,
        off_ref,
        fid_ref,
        ocnt_ref,
        oalp_ref,
        oid_ref,
        ow_ref,
        s_gid_ref,
        s_attr_ref,
    ):
        raw_tg = mgpu_program_id(0)
        if n_images == 1:
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg, tiles_y, tiles_x, tile_width=8)
            tile_global_arg = ty_s * jnp.int32(tiles_x) + tx_s
        else:
            ntpi_c = jnp.int32(tiles_x * tiles_y)
            img_s = raw_tg // ntpi_c
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg % ntpi_c, tiles_y, tiles_x, tile_width=8)
            tile_global_arg = img_s * ntpi_c + ty_s * jnp.int32(tiles_x) + tx_s

        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 5,
                _REF_WO,
                _REF_WO,
                _REF_RW if use_gmem_topk else _REF_WO,
                _REF_RW if use_gmem_topk else _REF_WO,
                _REF_RW,
                _REF_RW,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run(
            ctx, m2r, conr, opar, offr, fidr, ocntr, oalpr, oidr, owr, s_gid, s_attr, tile_g_fa
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid_idx = gpu_d.thread_id(gpu_d.Dimension.x)
            tile_global = _extract_splat(tile_g_fa)
            tile_idx = arith.index_cast(idx_ty, tile_global)
            tid_i32 = arith.index_cast(i32, tid_idx)

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c_bsz = arith.constant(i32, block_sz)
            c_ts = arith.constant(i32, tile_size)
            c_tx = arith.constant(i32, tiles_x)
            c_nt = arith.constant(i32, tiles_x * tiles_y)
            c_tot = arith.constant(i32, total_tiles)
            c_nis = arith.constant(i32, n_isects)

            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c_nlog2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_a = arith.constant(f32, float(MAX_ALPHA))
            c_a_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

            img_id = arith.divui(tile_global, c_nt)
            tile_local = arith.subi(tile_global, arith.muli(img_id, c_nt))
            ty = arith.divui(tile_local, c_tx)
            tx = arith.subi(tile_local, arith.muli(ty, c_tx))

            ly = arith.divui(tid_i32, c_ts)
            lx = arith.subi(tid_i32, arith.muli(ly, c_ts))
            px = arith.addi(arith.muli(tx, c_ts), lx)
            py = arith.addi(arith.muli(ty, c_ts), ly)
            in_img = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, pixels_per_tile)),
                arith.andi(
                    arith.cmpi(arith.CmpIPredicate.slt, px, arith.constant(i32, width)),
                    arith.cmpi(arith.CmpIPredicate.slt, py, arith.constant(i32, height)),
                ),
            )
            pix_i32 = arith.addi(
                arith.muli(
                    arith.addi(arith.muli(img_id, arith.constant(i32, height)), py),
                    arith.constant(i32, width),
                ),
                px,
            )
            pix_idx = arith.index_cast(idx_ty, pix_i32)
            px_f = arith.addf(arith.sitofp(f32, px), c05_f)
            py_f = arith.addf(arith.sitofp(f32, py), c05_f)

            start = arith.minsi(arith.maxsi(memref_d.load(offr, [tile_idx]), c0_i32), c_nis)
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
            end = arith.minsi(arith.maxsi(if_next.results[0], start), c_nis)

            n_tk = k_cap if reg_topk else 0
            st_tys = [i1, f32, i32, *([i32] * n_tk), *([f32] * n_tk)]
            init_tk_ids = [cm1_i32] * n_tk
            init_tk_ws = [c0_f] * n_tk

            if n_isects > 0:
                init_any = _ptx_bar_red_or_cta(in_img)
                outer_tys = [i32, i1, *st_tys]
                outer_init = [start, init_any, in_img, c1_f, c0_i32, *init_tk_ids, *init_tk_ws]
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
                            g2_i64 = arith.shli(arith.extsi(i64_ty, g), arith.constant(i64_ty, 1))
                            g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                            m2x, m2y = _ptx_ld_global_v2_f32(m2r, g2_i64)
                            memref_d.store(m2x, s_attr, [tid_idx])
                            memref_d.store(
                                m2y,
                                s_attr,
                                [arith.addi(arith.constant(idx_ty, block_sz), tid_idx)],
                            )
                            memref_d.store(
                                memref_d.load(conr, [g3]),
                                s_attr,
                                [arith.addi(arith.constant(idx_ty, 2 * block_sz), tid_idx)],
                            )
                            memref_d.store(
                                memref_d.load(conr, [arith.addi(g3, arith.constant(idx_ty, 1))]),
                                s_attr,
                                [arith.addi(arith.constant(idx_ty, 3 * block_sz), tid_idx)],
                            )
                            memref_d.store(
                                memref_d.load(conr, [arith.addi(g3, arith.constant(idx_ty, 2))]),
                                s_attr,
                                [arith.addi(arith.constant(idx_ty, 4 * block_sz), tid_idx)],
                            )
                            memref_d.store(
                                memref_d.load(opar, [gi]),
                                s_attr,
                                [arith.addi(arith.constant(idx_ty, 5 * block_sz), tid_idx)],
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
                                    arith.cmpi(arith.CmpIPredicate.slt, ib.arguments[0], b_len),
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
                                    s_attr, [arith.addi(arith.constant(idx_ty, block_sz), k_idx)]
                                )
                                c0_k = memref_d.load(
                                    s_attr,
                                    [arith.addi(arith.constant(idx_ty, 2 * block_sz), k_idx)],
                                )
                                c1_k = memref_d.load(
                                    s_attr,
                                    [arith.addi(arith.constant(idx_ty, 3 * block_sz), k_idx)],
                                )
                                c2_k = memref_d.load(
                                    s_attr,
                                    [arith.addi(arith.constant(idx_ty, 4 * block_sz), k_idx)],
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
                                        [arith.addi(arith.constant(idx_ty, 5 * block_sz), k_idx)],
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
                                            arith.cmpf(arith.CmpFPredicate.OGT, next_t, c_t_thr),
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
                                                pix_out_idx=pix_idx,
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
                                            scf.yield_([c0_i1, cur_t, cur_cnt, *cur_ids, *cur_ws])
                                        scf.yield_(list(if_keep.results))
                                    with ir.InsertionPoint(if_a.else_block):
                                        scf.yield_([c1_i1, cur_t, cur_cnt, *cur_ids, *cur_ws])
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

            if_wr = scf.IfOp(in_img)
            with ir.InsertionPoint(if_wr.then_block):
                _mlir_contrib_epilogue(
                    mode=mode,
                    k_cap=k_cap,
                    reg_topk=reg_topk,
                    modulo_n_gauss=modulo_n_gauss,
                    n_gauss=n_gauss,
                    t_out=t_out,
                    cnt_out=cnt_out,
                    pix_out_idx=pix_idx,
                    ocntr=ocntr,
                    oalpr=oalpr,
                    oidr=oidr,
                    owr=owr,
                    tk_ids=tk_ids_out,
                    tk_ws=tk_ws_out,
                )
                scf.yield_([])

        _run(
            m2d_ref,
            con_ref,
            opa_ref,
            off_ref,
            fid_ref,
            ocnt_ref,
            oalp_ref,
            oid_ref,
            ow_ref,
            s_gid_ref,
            s_attr_ref,
            tile_global_arg,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((max(pixels, 1) if mode == 0 else 1,), jnp.int32),
            jax.ShapeDtypeStruct((max(pixels, 1) if mode == 0 else 1,), jnp.float32),
            jax.ShapeDtypeStruct((max(pixels * k_cap, 1) if mode != 0 else 1,), jnp.int32),
            jax.ShapeDtypeStruct((max(pixels * k_cap, 1) if mode != 0 else 1,), jnp.float32),
        ),
        grid=(total_tiles,),
        scratch_types=(
            plgpu.SMEM((block_sz,), jnp.int32),
            plgpu.SMEM((6 * block_sz,), jnp.float32),
        ),
        num_threads=num_threads,
        pdl_wait=True,
        pdl_launch=True,
    )(m2d_1d, con_1d, opa_1d, offsets_1d, fids_1d)


def rasterize_num_contributing_gaussians_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU dense per-pixel count & alpha of contributing Gaussians."""
    del packed
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            f"rasterize_num_contributing_gaussians_pallas requires 1 <= tile_size <= 16, got {ts}"
        )
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    if n_imgs == 0 or int(image_width) == 0 or int(image_height) == 0 or TH == 0 or TW == 0:
        out_shape = (*batch_shape, int(image_height), int(image_width))
        return jnp.zeros(out_shape, dtype=jnp.int32), jnp.zeros(out_shape, dtype=jnp.float32)
    n_isects = int(flatten_ids.shape[0])
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    cnt, alp, _, _ = _contrib_dense_pallas(
        m2d_s,
        con_s,
        opa_s,
        offsets.reshape(-1),
        fids_safe,
        n_images=n_imgs,
        width=int(image_width),
        height=int(image_height),
        tile_size=ts,
        tiles_x=TW,
        tiles_y=TH,
        n_isects=n_isects,
        n_gauss=1,
        k_cap=0,
        mode=0,
        modulo_n_gauss=False,
    )
    pixels = n_imgs * int(image_height) * int(image_width)
    return (
        cnt[:pixels].reshape(*batch_shape, int(image_height), int(image_width)),
        alp[:pixels].reshape(*batch_shape, int(image_height), int(image_width)),
    )


def rasterize_contributing_gaussian_ids_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_contributing_gaussians: Array,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU dense contributing Gaussian IDs and alpha-blending weights."""
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            f"rasterize_contributing_gaussian_ids_pallas requires 1 <= tile_size <= 16, got {ts}"
        )
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    if num_contributing_gaussians.size == 0:
        K = 0
    elif isinstance(num_contributing_gaussians, jax.core.Tracer):
        K = min(int(opacities.shape[-1]) if not packed else int(opacities.size), n_isects)
    else:
        K = int(jnp.max(num_contributing_gaussians))
    if (
        K == 0
        or n_imgs == 0
        or int(image_width) == 0
        or int(image_height) == 0
        or TH == 0
        or TW == 0
    ):
        return (
            jnp.zeros((*batch_shape, int(image_height), int(image_width), K), dtype=jnp.int32),
            jnp.zeros((*batch_shape, int(image_height), int(image_width), K), dtype=jnp.float32),
        )
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    _, _, ids, ws = _contrib_dense_pallas(
        m2d_s,
        con_s,
        opa_s,
        offsets.reshape(-1),
        fids_safe,
        n_images=n_imgs,
        width=int(image_width),
        height=int(image_height),
        tile_size=ts,
        tiles_x=TW,
        tiles_y=TH,
        n_isects=n_isects,
        n_gauss=n_gauss,
        k_cap=K,
        mode=1,
        modulo_n_gauss=not packed,
    )
    pixels = n_imgs * int(image_height) * int(image_width)
    return (
        ids[: pixels * K].reshape(*batch_shape, int(image_height), int(image_width), K),
        ws[: pixels * K].reshape(*batch_shape, int(image_height), int(image_width), K),
    )


def rasterize_top_contributing_gaussian_ids_pallas(
    means2d: Array,
    conics: Array,
    opacities: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    tile_offsets: Array,
    flatten_ids: Array,
    num_depth_samples: int,
    packed: bool = False,
) -> tuple[Array, Array]:
    """Pallas Mosaic GPU dense top-K contributing Gaussian IDs & weights in arrival order."""
    ts = int(tile_size)
    if ts <= 0 or ts > 16:
        raise ValueError(
            "rasterize_top_contributing_gaussian_ids_pallas requires 1 <= tile_size <= 16, "
            f"got {ts}"
        )
    offsets = jnp.asarray(tile_offsets, dtype=jnp.int32)
    batch_shape = offsets.shape[:-2]
    TH, TW = int(offsets.shape[-2]), int(offsets.shape[-1])
    n_imgs = int(math.prod(batch_shape)) if batch_shape else 1
    n_isects = int(flatten_ids.shape[0])
    n_gauss = 1 if packed else max(int(opacities.shape[-1]), 1)
    S = int(num_depth_samples)
    if (
        S <= 0
        or n_imgs == 0
        or int(image_width) == 0
        or int(image_height) == 0
        or TH == 0
        or TW == 0
    ):
        return (
            jnp.zeros(
                (*batch_shape, int(image_height), int(image_width), max(S, 0)), dtype=jnp.int32
            ),
            jnp.zeros(
                (*batch_shape, int(image_height), int(image_width), max(S, 0)), dtype=jnp.float32
            ),
        )
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    m2d_s, con_s, opa_s = _safe_contrib_inputs(means2d, conics, opacities)
    _, _, ids, ws = _contrib_dense_pallas(
        m2d_s,
        con_s,
        opa_s,
        offsets.reshape(-1),
        fids_safe,
        n_images=n_imgs,
        width=int(image_width),
        height=int(image_height),
        tile_size=ts,
        tiles_x=TW,
        tiles_y=TH,
        n_isects=n_isects,
        n_gauss=n_gauss,
        k_cap=S,
        mode=2,
        modulo_n_gauss=not packed,
    )
    pixels = n_imgs * int(image_height) * int(image_width)
    return (
        ids[: pixels * S].reshape(*batch_shape, int(image_height), int(image_width), S),
        ws[: pixels * S].reshape(*batch_shape, int(image_height), int(image_width), S),
    )
