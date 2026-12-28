# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused 2DGS forward rasterization kernel."""

from __future__ import annotations

import contextlib
import sys

import jax
import jax.numpy as jnp
from jax import (
    Array,
    lax,
)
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
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    TRANSMITTANCE_THRESHOLD,
)
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _extract_splat,
    _mlir_splitk_store_planes,
    _ptx_abs,
    _ptx_bar_red_or_cta,
    _ptx_brev,
    _ptx_clz,
    _ptx_cp_async_16,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ex2_approx,
    _ptx_ld_global_v2_i32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v4_f32,
    _ptx_rcp_approx,
    _ptx_st_shared_f32,
    _ptx_st_shared_v4_f32,
    _ptx_vote_any,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
    mgpu_call,
    mgpu_planar_snake_2d,
    mgpu_program_id,
)
from ._rasterize_2dgs_aux import (
    _BWD_SPLIT_STRIDE,
    _FWD_CHUNK_2DGS,
    _FWD_FUSED_SOA_CHUNK_2DGS,
    _NEG_LOG2E,
    _mlir_2dgs_reaches_rect,
    _mlir_compute_cofactors,
    _mlir_reference_point,
)


def _get_cull_2dgs() -> bool:
    mod = sys.modules.get("splatax.pallas.rasterize_2dgs")
    return bool(getattr(mod, "_CULL_2DGS", True)) if mod is not None else True


def _forward_2dgs_pallas_fused(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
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
    distloss: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    use_aos: bool,
    aos_stride: int,
    precomputed_cofactors: bool = False,
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    compute_aux: bool = True,
    skip_median: bool = False,
    fwd_split_plan: tuple[Array, Array, Array] | None = None,
    fwd_split_max_tasks: int = 0,
    fwd_split_seg: int = _BWD_SPLIT_STRIDE,
) -> tuple[Array, ...]:
    """Fused 256-thread (1 pix/thread, 8x4 warp tile) 2DGS forward with cofactors & 64-GS cp.async."""
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    aux_pixels = pixels if compute_aux else 1
    compute_median = compute_aux and (not skip_median)
    med_pixels = pixels if compute_median else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _FWD_CHUNK_2DGS if use_aos else _FWD_FUSED_SOA_CHUNK_2DGS
    use_split = split_max_ckpts > 0 and use_aos and save_bwd_state and n_isects > 0
    if use_split and (split_stride < chunk_sz or (split_stride & (split_stride - 1)) != 0):
        raise ValueError(f"split_stride must be a power of two >= {chunk_sz}, got {split_stride}")
    use_fwd_split = (
        fwd_split_plan is not None
        and fwd_split_max_tasks > 0
        and tile_order_1d is not None
        and use_aos
        and (not has_mask)
        and n_isects > 0
    )
    n_med_st = 1 if compute_median else 0
    n_nor_st = 3 if compute_aux else 0
    n_dl_p = 2 if distloss else 0
    n_pch = 1 + cdim + n_nor_st + n_dl_p
    n_ck_ch = 1 + cdim + n_nor_st + (1 if distloss else 0)
    n_attr = 15 + cdim
    n_vecs = aos_stride // 4
    has_to = tile_order_1d is not None
    n_ro = 11 + int(has_to) + (3 if use_fwd_split else 0)
    n_alias = 1 if use_split else 0
    n_out = 8 + (4 if use_split else 0) + (2 if use_fwd_split else 0)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_alias : n_ro + n_alias + n_out]
        scratch_refs = k_args[n_ro + n_alias + n_out :]
        if has_to:
            tile_global_arg = jnp.int32(0)
        else:
            raw_tg = mgpu_program_id(0)
            if n_imgs == 1:
                ty_s, tx_s = mgpu_planar_snake_2d(raw_tg, th, tw, tile_width=8)
                tile_global_arg = ty_s * jnp.int32(tw) + tx_s
            else:
                ntpi_c = jnp.int32(num_tiles_per_img)
                img_s = raw_tg // ntpi_c
                ty_s, tx_s = mgpu_planar_snake_2d(raw_tg % ntpi_c, th, tw, tile_width=8)
                tile_global_arg = img_s * ntpi_c + ty_s * jnp.int32(tw) + tx_s

        out_arg_types: tuple[object, ...] = (
            *((_REF_WO,) * 8),
            *((_REF_RW, _REF_WO, _REF_WO, _REF_WO) if use_split else ()),
            *((_REF_WO, _REF_WO) if use_fwd_split else ()),
        )
        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *out_arg_types,
            *((_REF_RW,) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_fwd_2dgs(ctx, *ir_args):
            del ctx
            (
                m2d_ir,
                rt_ir,
                col_ir,
                opa_ir,
                nor_ir,
                off_ir,
                fid_ir,
                bg_ir,
                msk_ir,
                pc_ir,
                packed_ir,
            ) = ir_args[:11]
            to_ir = ir_args[11] if has_to else None
            if use_fwd_split:
                fs_base = 11 + int(has_to)
                fs_meta_ir, fs_task_ir, fs_flag_ir = ir_args[fs_base : fs_base + 3]
            else:
                fs_meta_ir = fs_task_ir = fs_flag_ir = None
            out_ir = ir_args[n_ro : n_ro + n_out]
            (
                out_rgb_ir,
                out_alpha_ir,
                out_nor_ir,
                out_dist_ir,
                out_med_ir,
                out_ft_ir,
                out_awz_ir,
                out_ll_ir,
            ) = out_ir[:8]
            out_cur = 8
            if use_split:
                ckpt_cnt_ir, ckpt_meta_ir, ckpt_buf_ir, tile_lseg_ir = out_ir[out_cur : out_cur + 4]
                out_cur += 4
            else:
                ckpt_cnt_ir = ckpt_meta_ir = ckpt_buf_ir = tile_lseg_ir = None
            if use_fwd_split:
                part_buf_ir, part_last_ir = out_ir[out_cur : out_cur + 2]
            else:
                part_buf_ir = part_last_ir = None
            smem_ir = ir_args[n_ro + n_out : -1]
            if n_isects > 0:
                if use_aos:
                    s_aos_ir, s_idx_ir, s_ckpt_ir = smem_ir
                    s_attr_ir = None
                else:
                    s_idx_ir, s_attr_ir, s_ckpt_ir = smem_ir
                    s_aos_ir = None
            else:
                s_aos_ir = None
                s_idx_ir = None
                s_attr_ir = None
                s_ckpt_ir = None
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            raw_bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            _cta_stack = contextlib.ExitStack()
            if use_fwd_split:
                assert (
                    fs_meta_ir is not None
                    and fs_task_ir is not None
                    and fs_flag_ir is not None
                    and to_ir is not None
                )
                c_max_ft = arith.constant(i32, int(fwd_split_max_tasks))
                is_split_task = arith.cmpi(arith.CmpIPredicate.slt, raw_bid_i32, c_max_ft)
                if_dsp = scf.IfOp(is_split_task, [i1, i32, i32], has_else=True)
                with ir.InsertionPoint(if_dsp.then_block):
                    nt_tot = memref_d.load(fs_meta_ir, [arith.constant(idx_ty, 1)])
                    t_ok = arith.cmpi(arith.CmpIPredicate.ult, raw_bid_i32, nt_tot)
                    if_tok = scf.IfOp(t_ok, [i32, i32], has_else=True)
                    with ir.InsertionPoint(if_tok.then_block):
                        t2_i64 = arith.shli(arith.extui(i64, raw_bid_i32), arith.constant(i64, 1))
                        tg_s, sr_s = _ptx_ld_global_v2_i32(fs_task_ir, t2_i64)
                        scf.yield_([tg_s, sr_s])
                    with ir.InsertionPoint(if_tok.else_block):
                        scf.yield_([c0_i32, c0_i32])
                    scf.yield_([t_ok, if_tok.results[0], if_tok.results[1]])
                with ir.InsertionPoint(if_dsp.else_block):
                    t_ord = arith.subi(raw_bid_i32, c_max_ft)
                    tg_n = memref_d.load(to_ir, [arith.index_cast(idx_ty, t_ord)])
                    is_norm = arith.cmpi(
                        arith.CmpIPredicate.eq,
                        memref_d.load(fs_flag_ir, [arith.index_cast(idx_ty, tg_n)]),
                        c0_i32,
                    )
                    scf.yield_([is_norm, tg_n, c0_i32])
                cta_ok, tile_global, fwd_seg_rel = (
                    if_dsp.results[0],
                    if_dsp.results[1],
                    if_dsp.results[2],
                )
                if_cta = scf.IfOp(cta_ok)
                _cta_stack.enter_context(ir.InsertionPoint(if_cta.then_block))
                _cta_stack.callback(scf.yield_, [])
            else:
                is_split_task = c0_i1
                fwd_seg_rel = c0_i32
                tile_global = (
                    memref_d.load(to_ir, [gpu_d.block_id(gpu_d.Dimension.x)])
                    if to_ir is not None
                    else _extract_splat(ir_args[-1])
                )

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            cm1_i32 = arith.constant(i32, -1)
            c_chunk_i32 = arith.constant(i32, chunk_sz)
            c_nisects_i32 = arith.constant(i32, n_isects)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            c2_f32 = arith.constant(f32, 2.0)
            c_neg_half_log2e = arith.constant(f32, float(0.5 * _NEG_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_trans_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))
            c_flt_inv2 = arith.constant(f32, float(FILTER_INV_SQUARE_2DGS))
            c_zz_eps = arith.constant(f32, 1e-12)

            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            # 8 warps of spatially coherent 8x4 pixel blocks across the 16x16 tile.
            px_i = arith.addi(
                arith.addi(
                    arith.muli(tx, arith.constant(i32, 16)),
                    arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8)),
                ),
                arith.andi(lane, arith.constant(i32, 7)),
            )
            py_i = arith.addi(
                arith.addi(
                    arith.muli(ty, arith.constant(i32, 16)),
                    arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 4)),
                ),
                arith.shrui(lane, arith.constant(i32, 3)),
            )
            in_p_init = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width)),
                arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
            )
            px_f = arith.addf(arith.sitofp(f32, px_i), c05_f32)
            py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)
            # Centre of this warp's 8x4 block; left/right 4x4 halves are centred at w_cx +- 2.
            w_cx_init = arith.sitofp(
                f32,
                arith.addi(
                    arith.addi(
                        arith.muli(tx, arith.constant(i32, 16)),
                        arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8)),
                    ),
                    arith.constant(i32, 4),
                ),
            )
            w_cy_init = arith.sitofp(
                f32,
                arith.addi(
                    arith.addi(
                        arith.muli(ty, arith.constant(i32, 16)),
                        arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 4)),
                    ),
                    arith.constant(i32, 2),
                ),
            )

            tile_idx = arith.index_cast(idx_ty, tile_global)
            start = memref_d.load(off_ir, [tile_idx])
            next_tg = arith.addi(tile_global, c1_i32)
            if_next_off = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, next_tg, arith.constant(i32, total_tiles)),
                [i32],
                has_else=True,
            )
            with ir.InsertionPoint(if_next_off.then_block):
                scf.yield_([memref_d.load(off_ir, [arith.index_cast(idx_ty, next_tg)])])
            with ir.InsertionPoint(if_next_off.else_block):
                if has_pair_count:
                    pc_raw = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                    pc_hi = arith.select(
                        arith.cmpi(arith.CmpIPredicate.slt, pc_raw, c_nisects_i32),
                        pc_raw,
                        c_nisects_i32,
                    )
                    pc_clip = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sgt, pc_hi, c0_i32), pc_hi, c0_i32
                    )
                    scf.yield_([pc_clip])
                else:
                    scf.yield_([c_nisects_i32])
            end_raw = if_next_off.results[0]
            end = arith.select(
                arith.cmpi(arith.CmpIPredicate.slt, end_raw, c_nisects_i32), end_raw, c_nisects_i32
            )
            if use_fwd_split:
                seg_st = arith.addi(start, fwd_seg_rel)
                seg_en = arith.minsi(
                    arith.addi(seg_st, arith.constant(i32, int(fwd_split_seg))), end
                )
                start = arith.select(is_split_task, seg_st, start)
                end = arith.select(is_split_task, seg_en, end)
            if has_mask:
                msk_raw = memref_d.load(msk_ir, [tile_idx])
                if isinstance(msk_raw.type, ir.IntegerType) and msk_raw.type.width == 1:
                    msk_ok = msk_raw
                else:
                    msk_ok = arith.cmpi(
                        arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                    )
                end = arith.select(msk_ok, end, start)
            end_rel_init = arith.subi(end, start)

            if n_isects > 0:
                assert s_ckpt_ir is not None
                if_t0_m = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0_m.then_block):
                    memref_d.store(c0_i32, s_ckpt_ir, [arith.constant(idx_ty, 1)])
                    memref_d.store(tile_global, s_ckpt_ir, [arith.constant(idx_ty, 2)])
                    memref_d.store(raw_bid_i32, s_ckpt_ir, [arith.constant(idx_ty, 3)])
                    memref_d.store(
                        arith.select(is_split_task, c1_i32, c0_i32),
                        s_ckpt_ir,
                        [arith.constant(idx_ty, 4)],
                    )
                    memref_d.store(start, s_ckpt_ir, [arith.constant(idx_ty, 5)])
                    memref_d.store(end_rel_init, s_ckpt_ir, [arith.constant(idx_ty, 6)])
                    scf.yield_([])
                if_l0_m = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32))
                with ir.InsertionPoint(if_l0_m.then_block):
                    w_idx = arith.index_cast(idx_ty, warp)
                    memref_d.store(
                        arith.bitcast(i32, w_cx_init),
                        s_ckpt_ir,
                        [arith.addi(arith.constant(idx_ty, 8), w_idx)],
                    )
                    memref_d.store(
                        arith.bitcast(i32, w_cy_init),
                        s_ckpt_ir,
                        [arith.addi(arith.constant(idx_ty, 16), w_idx)],
                    )
                    scf.yield_([])
                gpu_d.barrier()

            # Per-pixel state: [T, last, alive, *(med if compute_aux), *(dist, awz if distloss),
            # *(n0, n1, n2 if compute_aux), *acc]
            n_dl_st = 2 if distloss else 0
            n_zeros = n_med_st + n_dl_st + n_nor_st + cdim
            pix_state_tys = [f32, i32, i1, *([f32] * n_zeros)]
            init_p = [c1_f32, cm1_i32, in_p_init, *([c0_f32] * n_zeros)]
            dl_off_st = 3 + n_med_st
            nor_off_st = dl_off_st + n_dl_st
            acc_off_st = nor_off_st + n_nor_st

            if n_isects > 0:
                assert s_ckpt_ir is not None
                has_work = arith.cmpi(arith.CmpIPredicate.sgt, end_rel_init, c0_i32)
                if_work = scf.IfOp(has_work, pix_state_tys, has_else=True)
                with ir.InsertionPoint(if_work.then_block):

                    def _ld_meta(slot: int) -> ir.Value:
                        return memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, slot)])

                    def _issue_fwd_aos_chunk(buf_slot: ir.Value, rel_base: ir.Value) -> None:
                        assert s_aos_ir is not None and s_idx_ir is not None
                        buf_off = arith.muli(buf_slot, c_chunk_i32)
                        # All 8 warps cooperate across 64 Gaussians: 2 halves x 4 sub-warps.
                        half = arith.shrui(warp, arith.constant(i32, 2))
                        sub_w = arith.andi(warp, arith.constant(i32, 3))
                        sub_w_idx = arith.index_cast(idx_ty, sub_w)
                        slot_local = arith.addi(arith.muli(half, arith.constant(i32, 32)), lane)
                        rel_pos = arith.addi(rel_base, slot_local)
                        start_s = _ld_meta(5)
                        end_rel_s = _ld_meta(6)
                        p_valid = arith.cmpi(arith.CmpIPredicate.slt, rel_pos, end_rel_s)
                        if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_pv.then_block):
                            g_pos = arith.addi(start_s, rel_pos)
                            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                        with ir.InsertionPoint(if_pv.else_block):
                            scf.yield_([cm1_i32])
                        p_gid = if_pv.results[0]
                        s_idx_off = arith.index_cast(idx_ty, arith.addi(buf_off, slot_local))
                        is_sw0 = arith.cmpi(arith.CmpIPredicate.eq, sub_w, c0_i32)
                        if_sw0 = scf.IfOp(is_sw0)
                        with ir.InsertionPoint(if_sw0.then_block):
                            memref_d.store(p_gid, s_idx_ir, [s_idx_off])
                            scf.yield_([])
                        if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32))
                        with ir.InsertionPoint(if_pg.then_block):
                            s_base = arith.muli(s_idx_off, arith.constant(idx_ty, aos_stride))
                            g_base = arith.muli(
                                arith.extsi(i64, p_gid), arith.constant(i64, aos_stride)
                            )
                            _ptx_cp_async_16(
                                s_aos_ir,
                                arith.addi(
                                    s_base, arith.muli(sub_w_idx, arith.constant(idx_ty, 4))
                                ),
                                packed_ir,
                                arith.addi(
                                    g_base,
                                    arith.muli(arith.extsi(i64, sub_w), arith.constant(i64, 4)),
                                ),
                            )
                            if n_vecs > 4:
                                if_v4 = scf.IfOp(is_sw0)
                                with ir.InsertionPoint(if_v4.then_block):
                                    _ptx_cp_async_16(
                                        s_aos_ir,
                                        arith.addi(s_base, arith.constant(idx_ty, 16)),
                                        packed_ir,
                                        arith.addi(g_base, arith.constant(i64, 16)),
                                    )
                                    scf.yield_([])
                            scf.yield_([])
                        _ptx_cp_async_commit()

                    b_aos_f = _smem_base_u32(s_aos_ir) if use_aos else None

                    def _convert_aos_cofactors(buf_slot: ir.Value) -> None:
                        assert b_aos_f is not None and s_idx_ir is not None
                        if_c = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_chunk_i32))
                        with ir.InsertionPoint(if_c.then_block):
                            slot_i32 = arith.addi(arith.muli(buf_slot, c_chunk_i32), tid_i32)
                            g_c = memref_d.load(s_idx_ir, [arith.index_cast(idx_ty, slot_i32)])
                            if_gc = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_c, c0_i32))
                            with ir.InsertionPoint(if_gc.then_block):
                                sb_c = _smem_addr_u32(
                                    b_aos_f, arith.muli(slot_i32, arith.constant(i32, aos_stride))
                                )
                                m_vals = [
                                    *_ptx_ld_shared_v4_f32(sb_c, 0),
                                    *_ptx_ld_shared_v4_f32(sb_c, 16),
                                    *_ptx_ld_shared_v4_f32(sb_c, 32)[:3],
                                ]
                                cofs = _mlir_compute_cofactors(*m_vals)
                                _ptx_st_shared_v4_f32(cofs[0], cofs[1], cofs[2], cofs[3], sb_c, 0)
                                _ptx_st_shared_v4_f32(cofs[4], cofs[5], cofs[6], cofs[7], sb_c, 16)
                                _ptx_st_shared_f32(cofs[8], sb_c, 32)
                                scf.yield_([])
                            scf.yield_([])

                    def _load_fwd_soa_chunk(rel_base: ir.Value) -> None:
                        assert s_idx_ir is not None and s_attr_ir is not None
                        k_off = arith.andi(tid_i32, arith.constant(i32, chunk_sz - 1))
                        k_off_idx = arith.index_cast(idx_ty, k_off)
                        grp = arith.shrui(tid_i32, arith.constant(i32, 6))
                        rel_pos = arith.addi(rel_base, k_off)
                        p_valid = arith.cmpi(arith.CmpIPredicate.slt, rel_pos, end_rel_init)
                        if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_pv.then_block):
                            g_pos = arith.addi(start, rel_pos)
                            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                        with ir.InsertionPoint(if_pv.else_block):
                            scf.yield_([cm1_i32])
                        p_gid = if_pv.results[0]
                        p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                        p_gid_idx = arith.index_cast(idx_ty, p_gid)

                        def _st_attr(row: int, val: ir.Value) -> None:
                            s_off = (
                                k_off_idx
                                if row == 0
                                else arith.addi(arith.constant(idx_ty, row * chunk_sz), k_off_idx)
                            )
                            memref_d.store(val, s_attr_ir, [s_off])

                        if_g0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c0_i32))
                        with ir.InsertionPoint(if_g0.then_block):
                            memref_d.store(p_gid, s_idx_ir, [k_off_idx])
                            if_ld0 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                            with ir.InsertionPoint(if_ld0.then_block):
                                g9 = arith.muli(p_gid_idx, arith.constant(idx_ty, 9))
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            rt_ir,
                                            [
                                                g9
                                                if j == 0
                                                else arith.addi(g9, arith.constant(idx_ty, j))
                                            ],
                                        )
                                        for j in range(5)
                                    ]
                                )
                            with ir.InsertionPoint(if_ld0.else_block):
                                scf.yield_([c0_f32] * 5)
                            for j in range(5):
                                _st_attr(j, if_ld0.results[j])
                            scf.yield_([])

                        if_g1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c1_i32))
                        with ir.InsertionPoint(if_g1.then_block):
                            if_ld1 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                            with ir.InsertionPoint(if_ld1.then_block):
                                g9 = arith.muli(p_gid_idx, arith.constant(idx_ty, 9))
                                lds1 = [
                                    memref_d.load(
                                        rt_ir, [arith.addi(g9, arith.constant(idx_ty, j))]
                                    )
                                    for j in range(5, 9)
                                ]
                                lds1.append(memref_d.load(opa_ir, [p_gid_idx]))
                                scf.yield_(lds1)
                            with ir.InsertionPoint(if_ld1.else_block):
                                scf.yield_([c0_f32] * 5)
                            for j, m_i in enumerate(range(5, 9)):
                                _st_attr(m_i, if_ld1.results[j])
                            _st_attr(11, if_ld1.results[4])
                            scf.yield_([])

                        if_g2 = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 2))
                        )
                        with ir.InsertionPoint(if_g2.then_block):
                            if_ld2 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                            with ir.InsertionPoint(if_ld2.then_block):
                                g2 = arith.muli(p_gid_idx, arith.constant(idx_ty, 2))
                                g3 = arith.muli(p_gid_idx, arith.constant(idx_ty, 3))
                                mean = (
                                    memref_d.load(m2d_ir, [g2]),
                                    memref_d.load(
                                        m2d_ir, [arith.addi(g2, arith.constant(idx_ty, 1))]
                                    ),
                                )
                                scf.yield_(
                                    [
                                        *_mlir_reference_point(*mean, width, height),
                                        memref_d.load(nor_ir, [g3]),
                                        memref_d.load(
                                            nor_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                        memref_d.load(
                                            nor_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                    ]
                                )
                            with ir.InsertionPoint(if_ld2.else_block):
                                scf.yield_([c0_f32] * 5)
                            _st_attr(9, if_ld2.results[0])
                            _st_attr(10, if_ld2.results[1])
                            _st_attr(12, if_ld2.results[2])
                            _st_attr(13, if_ld2.results[3])
                            _st_attr(14, if_ld2.results[4])
                            scf.yield_([])

                        if_g3 = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 3))
                        )
                        with ir.InsertionPoint(if_g3.then_block):
                            if_ld3 = scf.IfOp(p_gid_ok, [f32] * cdim, has_else=True)
                            with ir.InsertionPoint(if_ld3.then_block):
                                gc_b = (
                                    p_gid_idx
                                    if cdim == 1
                                    else arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
                                )
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            col_ir,
                                            [
                                                gc_b
                                                if c == 0
                                                else arith.addi(gc_b, arith.constant(idx_ty, c))
                                            ],
                                        )
                                        for c in range(cdim)
                                    ]
                                )
                            with ir.InsertionPoint(if_ld3.else_block):
                                scf.yield_([c0_f32] * cdim)
                            for c in range(cdim):
                                _st_attr(15 + c, if_ld3.results[c])
                            scf.yield_([])
                        gpu_d.barrier()
                        if_cs = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_chunk_i32))
                        with ir.InsertionPoint(if_cs.then_block):
                            g_cs = memref_d.load(s_idx_ir, [tid])
                            if_gcs = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_cs, c0_i32))
                            with ir.InsertionPoint(if_gcs.then_block):
                                m_vals = [
                                    memref_d.load(
                                        s_attr_ir,
                                        [
                                            tid
                                            if j == 0
                                            else arith.addi(
                                                arith.constant(idx_ty, j * chunk_sz), tid
                                            )
                                        ],
                                    )
                                    for j in range(11)
                                ]
                                cofs = _mlir_compute_cofactors(*m_vals)
                                for j in range(9):
                                    memref_d.store(
                                        cofs[j],
                                        s_attr_ir,
                                        [
                                            tid
                                            if j == 0
                                            else arith.addi(
                                                arith.constant(idx_ty, j * chunk_sz), tid
                                            )
                                        ],
                                    )
                                scf.yield_([])
                            scf.yield_([])
                        gpu_d.barrier()

                    init_active = _ptx_bar_red_or_cta(in_p_init)
                    if use_aos:
                        _issue_fwd_aos_chunk(c0_i32, c0_i32)
                        _ptx_cp_async_wait_all()
                        gpu_d.barrier()
                        if not precomputed_cofactors:
                            _convert_aos_cofactors(c0_i32)
                            gpu_d.barrier()
                        w_types = [i32, i32, i1, *pix_state_tys]
                        w_init = [c0_i32, c0_i32, init_active, *init_p]
                    else:
                        w_types = [i32, i1, *pix_state_tys]
                        w_init = [c0_i32, init_active, *init_p]

                    w_loop = scf.WhileOp(w_types, w_init)
                    w_before = w_loop.before.blocks.append(*w_types)
                    with ir.InsertionPoint(w_before):
                        end_rel_b = _ld_meta(6)
                        w_cond = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.slt, w_before.arguments[0], end_rel_b),
                            w_before.arguments[2 if use_aos else 1],
                        )
                        scf.condition(w_cond, list(w_before.arguments))

                    w_after = w_loop.after.blocks.append(*w_types)
                    with ir.InsertionPoint(w_after):
                        rel_w = w_after.arguments[0]
                        cur_buf = w_after.arguments[1] if use_aos else c0_i32
                        w_pix_init = list(w_after.arguments[3 if use_aos else 2 :])
                        next_rel = arith.addi(rel_w, c_chunk_i32)
                        end_rel_w = _ld_meta(6)

                        if use_aos:
                            has_next = arith.cmpi(arith.CmpIPredicate.slt, next_rel, end_rel_w)
                            nxt_buf = arith.subi(c1_i32, cur_buf)
                            if_issue = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_issue.then_block):
                                _issue_fwd_aos_chunk(nxt_buf, next_rel)
                                scf.yield_([])
                            cur_off_i32 = arith.muli(cur_buf, c_chunk_i32)
                        else:
                            _load_fwd_soa_chunk(rel_w)
                            has_next = c0_i1
                            nxt_buf = c0_i32
                            cur_off_i32 = c0_i32

                        rem = arith.subi(end_rel_w, rel_w)
                        batch_len = arith.select(
                            arith.cmpi(arith.CmpIPredicate.slt, rem, c_chunk_i32), rem, c_chunk_i32
                        )
                        w_idx_s = arith.index_cast(idx_ty, warp)
                        b_aos_c = (
                            _smem_addr_u32(
                                b_aos_f, arith.muli(cur_off_i32, arith.constant(i32, aos_stride))
                            )
                            if use_aos and b_aos_f is not None
                            else None
                        )
                        b_idx_c = _smem_addr_u32(_smem_base_u32(s_idx_ir), cur_off_i32)
                        # Process two 32-GS halves sequentially with zero warp collectives inside
                        # k_loop and early skip of half 1 when the warp finishes in half 0.
                        half_state = w_pix_init
                        for half_i in range(2):
                            any_h = _ptx_vote_any(half_state[2])
                            if_h = scf.IfOp(any_h, pix_state_tys, has_else=True)
                            with ir.InsertionPoint(if_h.then_block):
                                k_l = (
                                    lane
                                    if half_i == 0
                                    else arith.addi(lane, arith.constant(i32, 32))
                                )
                                in_lane = arith.cmpi(arith.CmpIPredicate.slt, k_l, batch_len)
                                if_inl = scf.IfOp(in_lane, [i1, i1], has_else=True)
                                with ir.InsertionPoint(if_inl.then_block):
                                    g_l = _ptx_ld_shared_i32(_smem_addr_u32(b_idx_c, k_l))
                                    is_neg = arith.cmpi(arith.CmpIPredicate.slt, g_l, c0_i32)
                                    if _get_cull_2dgs():
                                        if_cull = scf.IfOp(is_neg, [i1], has_else=True)
                                        with ir.InsertionPoint(if_cull.then_block):
                                            scf.yield_([c0_i1])
                                        with ir.InsertionPoint(if_cull.else_block):
                                            if use_aos:
                                                assert b_aos_c is not None
                                                sb_l = _smem_addr_u32(
                                                    b_aos_c,
                                                    arith.muli(
                                                        k_l, arith.constant(i32, aos_stride)
                                                    ),
                                                )
                                                cull_vals = [
                                                    v
                                                    for off in (0, 16, 32)
                                                    for v in _ptx_ld_shared_v4_f32(sb_l, off)
                                                ]
                                            else:
                                                assert s_attr_ir is not None
                                                cull_vals = [
                                                    memref_d.load(
                                                        s_attr_ir,
                                                        [
                                                            arith.index_cast(
                                                                idx_ty,
                                                                arith.addi(
                                                                    k_l,
                                                                    arith.constant(
                                                                        i32, r * chunk_sz
                                                                    ),
                                                                ),
                                                            )
                                                        ],
                                                    )
                                                    for r in range(12)
                                                ]
                                            w_cx_c = arith.bitcast(
                                                f32,
                                                memref_d.load(
                                                    s_ckpt_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 8), w_idx_s
                                                        )
                                                    ],
                                                ),
                                            )
                                            w_cy_c = arith.bitcast(
                                                f32,
                                                memref_d.load(
                                                    s_ckpt_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 16), w_idx_s
                                                        )
                                                    ],
                                                ),
                                            )
                                            scf.yield_(
                                                [
                                                    _mlir_2dgs_reaches_rect(
                                                        cull_vals[:9],
                                                        *cull_vals[9:12],
                                                        w_cx_c,
                                                        w_cy_c,
                                                        3.5,
                                                        1.5,
                                                    )
                                                ]
                                            )
                                        scf.yield_([is_neg, if_cull.results[0]])
                                    else:
                                        scf.yield_([is_neg, arith.xori(is_neg, c1_i1)])
                                with ir.InsertionPoint(if_inl.else_block):
                                    scf.yield_([c0_i1, c0_i1])
                                neg_mask = _ptx_vote_ballot(if_inl.results[0])
                                live_m = _ptx_vote_ballot(if_inl.results[1])
                                has_neg = arith.cmpi(arith.CmpIPredicate.ne, neg_mask, c0_i32)
                                if_neg = scf.IfOp(has_neg, [i32], has_else=True)
                                with ir.InsertionPoint(if_neg.then_block):
                                    n_bef = _ptx_clz(_ptx_brev(neg_mask))
                                    pre_m = arith.subi(arith.shli(c1_i32, n_bef), c1_i32)
                                    scf.yield_([arith.andi(live_m, pre_m)])
                                with ir.InsertionPoint(if_neg.else_block):
                                    scf.yield_([live_m])
                                live0 = if_neg.results[0]

                                k_types = [i32, *pix_state_tys]
                                k_loop = scf.WhileOp(k_types, [live0, *half_state])
                                k_before = k_loop.before.blocks.append(*k_types)
                                with ir.InsertionPoint(k_before):
                                    scf.condition(
                                        arith.andi(
                                            arith.cmpi(
                                                arith.CmpIPredicate.ne,
                                                k_before.arguments[0],
                                                c0_i32,
                                            ),
                                            k_before.arguments[3],
                                        ),
                                        list(k_before.arguments),
                                    )

                                k_after = k_loop.after.blocks.append(*k_types)
                                with ir.InsertionPoint(k_after):
                                    m_cur = k_after.arguments[0]
                                    pst = list(k_after.arguments[1:])
                                    k_bit = _ptx_clz(_ptx_brev(m_cur))
                                    k_cur = (
                                        k_bit
                                        if half_i == 0
                                        else arith.addi(k_bit, arith.constant(i32, 32))
                                    )
                                    m_rest = arith.andi(m_cur, arith.subi(m_cur, c1_i32))
                                    cur_T, cur_last, _cur_alive = pst[:3]
                                    cur_med = pst[3:4] if compute_median else []
                                    cur_dl = pst[dl_off_st:nor_off_st]
                                    cur_n = pst[nor_off_st:acc_off_st]
                                    cur_acc = pst[acc_off_st:]

                                    if use_aos:
                                        assert b_aos_c is not None
                                        sb_k = _smem_addr_u32(
                                            b_aos_c,
                                            arith.muli(k_cur, arith.constant(i32, aos_stride)),
                                        )
                                        c00, c01, c02, c10 = _ptx_ld_shared_v4_f32(sb_k, 0)
                                        c11, c12, c20, c21 = _ptx_ld_shared_v4_f32(sb_k, 16)
                                        c22, mx, my, op_attr = _ptx_ld_shared_v4_f32(sb_k, 32)
                                    else:
                                        assert s_attr_ir is not None
                                        k_idx = arith.index_cast(idx_ty, k_cur)

                                        def _ld_attr(row: int) -> ir.Value:
                                            off = (
                                                k_idx
                                                if row == 0
                                                else arith.addi(
                                                    arith.constant(idx_ty, row * chunk_sz),
                                                    k_idx,
                                                )
                                            )
                                            return memref_d.load(s_attr_ir, [off])

                                        c00, c01, c02 = _ld_attr(0), _ld_attr(1), _ld_attr(2)
                                        c10, c11, c12 = _ld_attr(3), _ld_attr(4), _ld_attr(5)
                                        c20, c21, c22 = _ld_attr(6), _ld_attr(7), _ld_attr(8)
                                        mx, my, op_attr = _ld_attr(9), _ld_attr(10), _ld_attr(11)

                                    dx = arith.subf(mx, px_f)
                                    dy = arith.subf(my, py_f)
                                    neg_dy = arith.negf(dy)
                                    zx = math_d.fma(dx, c10, math_d.fma(neg_dy, c20, c00))
                                    zy = math_d.fma(dx, c11, math_d.fma(neg_dy, c21, c01))
                                    zz = math_d.fma(dx, c12, math_d.fma(neg_dy, c22, c02))
                                    if_zz = scf.IfOp(
                                        arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(zz), c_zz_eps),
                                        pix_state_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_zz.then_block):
                                        inv_zz = _ptx_rcp_approx(zz)
                                        u = arith.mulf(zx, inv_zz)
                                        v = arith.mulf(zy, inv_zz)
                                        gw_3d = math_d.fma(u, u, arith.mulf(v, v))
                                        gw_2d = arith.mulf(
                                            c_flt_inv2, math_d.fma(dx, dx, arith.mulf(dy, dy))
                                        )
                                        gw_min = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OLT, gw_3d, gw_2d),
                                            gw_3d,
                                            gw_2d,
                                        )
                                        raw_a = arith.mulf(
                                            op_attr,
                                            _ptx_ex2_approx(arith.mulf(c_neg_half_log2e, gw_min)),
                                        )
                                        # Ordered OGT keeps NaN as NaN so OGE against ALPHA_THRESHOLD drops it.
                                        alpha = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, raw_a, c_max_alpha),
                                            c_max_alpha,
                                            raw_a,
                                        )
                                        if_alpha = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_alpha_thr),
                                            pix_state_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_alpha.then_block):
                                            fac = arith.mulf(alpha, cur_T)
                                            next_T = arith.subf(cur_T, fac)
                                            if_keep = scf.IfOp(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT,
                                                    next_T,
                                                    c_trans_thr,
                                                ),
                                                pix_state_tys,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_keep.then_block):
                                                if use_aos:
                                                    sn0, sn1, sn2, sc0 = _ptx_ld_shared_v4_f32(
                                                        sb_k, 48
                                                    )
                                                    if cdim == 1:
                                                        c_vals = [sc0]
                                                    else:
                                                        sc1, sc2, sc3, _ = _ptx_ld_shared_v4_f32(
                                                            sb_k, 64
                                                        )
                                                        c_vals = [sc0, sc1, sc2, sc3][:cdim]
                                                    n_vals = (sn0, sn1, sn2)
                                                else:
                                                    c_vals = [_ld_attr(15 + c) for c in range(cdim)]
                                                    n_vals = (
                                                        (_ld_attr(12), _ld_attr(13), _ld_attr(14))
                                                        if compute_aux
                                                        else ()
                                                    )
                                                acc_new = [
                                                    math_d.fma(fac, c_vals[c], cur_acc[c])
                                                    for c in range(cdim)
                                                ]
                                                z_g = c_vals[cdim - 1]
                                                n_new = (
                                                    [
                                                        math_d.fma(fac, n_vals[i], cur_n[i])
                                                        for i in range(3)
                                                    ]
                                                    if compute_aux
                                                    else []
                                                )
                                                if distloss:
                                                    cur_dist, cur_awz = cur_dl
                                                    fz = arith.mulf(fac, z_g)
                                                    dist_n = math_d.fma(
                                                        c2_f32,
                                                        arith.subf(
                                                            arith.mulf(
                                                                fz, arith.subf(c1_f32, cur_T)
                                                            ),
                                                            arith.mulf(fac, cur_awz),
                                                        ),
                                                        cur_dist,
                                                    )
                                                    awz_n = arith.addf(cur_awz, fz)
                                                    dl_new = [dist_n, awz_n]
                                                else:
                                                    dl_new = []
                                                med_new = (
                                                    [
                                                        arith.select(
                                                            arith.cmpf(
                                                                arith.CmpFPredicate.OGT,
                                                                cur_T,
                                                                c05_f32,
                                                            ),
                                                            z_g,
                                                            cur_med[0],
                                                        )
                                                    ]
                                                    if compute_median
                                                    else []
                                                )
                                                scf.yield_(
                                                    [
                                                        next_T,
                                                        arith.addi(rel_w, k_cur),
                                                        c1_i1,
                                                        *med_new,
                                                        *dl_new,
                                                        *n_new,
                                                        *acc_new,
                                                    ]
                                                )
                                            with ir.InsertionPoint(if_keep.else_block):
                                                scf.yield_(
                                                    [
                                                        cur_T,
                                                        cur_last,
                                                        c0_i1,
                                                        *cur_med,
                                                        *cur_dl,
                                                        *cur_n,
                                                        *cur_acc,
                                                    ]
                                                )
                                            scf.yield_(list(if_keep.results))
                                        with ir.InsertionPoint(if_alpha.else_block):
                                            scf.yield_(pst)
                                        scf.yield_(list(if_alpha.results))
                                    with ir.InsertionPoint(if_zz.else_block):
                                        scf.yield_(pst)
                                    scf.yield_([m_rest, *list(if_zz.results)])

                                h_res = list(k_loop.results[1:])
                                h_res[2] = arith.select(has_neg, c0_i1, h_res[2])
                                scf.yield_(h_res)
                            with ir.InsertionPoint(if_h.else_block):
                                scf.yield_(half_state)
                            half_state = list(if_h.results)
                        k_res = half_state
                        if use_aos:
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                scf.yield_([])
                            next_active = _ptx_bar_red_or_cta(k_res[2])
                            if use_split:
                                assert (
                                    ckpt_cnt_ir is not None
                                    and ckpt_meta_ir is not None
                                    and ckpt_buf_ir is not None
                                    and s_ckpt_ir is not None
                                )
                                at_bnd = arith.cmpi(
                                    arith.CmpIPredicate.eq,
                                    arith.andi(next_rel, arith.constant(i32, split_stride - 1)),
                                    c0_i32,
                                )
                                not_sp_m = (
                                    arith.cmpi(arith.CmpIPredicate.eq, _ld_meta(4), c0_i32)
                                    if use_fwd_split
                                    else c1_i1
                                )
                                ck_planes = [
                                    k_res[0],
                                    *k_res[acc_off_st : acc_off_st + cdim],
                                    *(k_res[nor_off_st:acc_off_st] if compute_aux else ()),
                                    *([k_res[dl_off_st]] if distloss else []),
                                ]
                                _mlir_splitk_store_planes(
                                    arith.andi(
                                        not_sp_m,
                                        arith.andi(arith.andi(has_next, next_active), at_bnd),
                                    ),
                                    _ld_meta(2),
                                    next_rel,
                                    ck_planes,
                                    ckpt_cnt_ir,
                                    ckpt_meta_ir,
                                    ckpt_buf_ir,
                                    s_ckpt_ir,
                                    tid_i32,
                                    warp,
                                    lane,
                                    split_max_ckpts,
                                )
                            if not precomputed_cofactors:
                                if_conv = scf.IfOp(arith.andi(has_next, next_active))
                                with ir.InsertionPoint(if_conv.then_block):
                                    _convert_aos_cofactors(nxt_buf)
                                    gpu_d.barrier()
                                    scf.yield_([])
                            scf.yield_([next_rel, nxt_buf, next_active, *k_res])
                        else:
                            next_active = _ptx_bar_red_or_cta(k_res[2])
                            scf.yield_([next_rel, next_active, *k_res])

                    scf.yield_(list(w_loop.results[3 if use_aos else 2 :]))
                with ir.InsertionPoint(if_work.else_block):
                    scf.yield_(init_p)
                final_state = list(if_work.results)
            else:
                final_state = init_p

            # Recompute epilogue pixel coordinates & image index from (px_f, py_f) + SMEM tile_global
            # to keep them out of the inner k_loop live register set.
            tg_ep = (
                memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 2)])
                if n_isects > 0 and s_ckpt_ir is not None
                else tile_global
            )
            img_id_ep = arith.divui(tg_ep, arith.constant(i32, num_tiles_per_img))
            px_ep = arith.fptosi(i32, px_f)
            py_ep = arith.fptosi(i32, py_f)
            in_p = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, px_ep, arith.constant(i32, width)),
                arith.cmpi(arith.CmpIPredicate.slt, py_ep, arith.constant(i32, height)),
            )
            pix_idx = arith.addi(
                arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_id_ep), c_h_idx),
                        arith.index_cast(idx_ty, py_ep),
                    ),
                    c_w_idx,
                ),
                arith.index_cast(idx_ty, px_ep),
            )
            bg_vals: list[ir.Value] = []
            if has_bg:
                bg_base = (
                    arith.index_cast(idx_ty, img_id_ep)
                    if cdim == 1
                    else arith.muli(
                        arith.index_cast(idx_ty, img_id_ep), arith.constant(idx_ty, cdim)
                    )
                )
                bg_vals = [
                    memref_d.load(
                        bg_ir,
                        [bg_base if c == 0 else arith.addi(bg_base, arith.constant(idx_ty, c))],
                    )
                    for c in range(cdim)
                ]

            def _emit_normal_epilogue() -> None:
                if_st = scf.IfOp(in_p)
                with ir.InsertionPoint(if_st.then_block):
                    T_f, last_f, _ = final_state[:3]
                    dl_f = final_state[dl_off_st:nor_off_st]
                    acc_f = final_state[acc_off_st:]
                    base_c = (
                        pix_idx if cdim == 1 else arith.muli(pix_idx, arith.constant(idx_ty, cdim))
                    )
                    for c in range(cdim):
                        val_c = math_d.fma(T_f, bg_vals[c], acc_f[c]) if has_bg else acc_f[c]
                        memref_d.store(
                            val_c,
                            out_rgb_ir,
                            [base_c if c == 0 else arith.addi(base_c, arith.constant(idx_ty, c))],
                        )
                    memref_d.store(arith.subf(c1_f32, T_f), out_alpha_ir, [pix_idx])
                    if compute_aux:
                        n_f = final_state[nor_off_st:acc_off_st]
                        p3 = arith.muli(pix_idx, arith.constant(idx_ty, 3))
                        memref_d.store(n_f[0], out_nor_ir, [p3])
                        memref_d.store(
                            n_f[1], out_nor_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]
                        )
                        memref_d.store(
                            n_f[2], out_nor_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]
                        )
                    if compute_median:
                        memref_d.store(final_state[3], out_med_ir, [pix_idx])
                    memref_d.store(dl_f[0] if distloss else c0_f32, out_dist_ir, [pix_idx])
                    if save_bwd_state:
                        memref_d.store(T_f, out_ft_ir, [pix_idx])
                        memref_d.store(dl_f[1] if distloss else c0_f32, out_awz_ir, [pix_idx])
                        memref_d.store(last_f, out_ll_ir, [pix_idx])
                    scf.yield_([])
                if use_split:
                    assert tile_lseg_ir is not None and s_ckpt_ir is not None
                    if_lseg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                    with ir.InsertionPoint(if_lseg.then_block):
                        memref_d.store(
                            memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 1)]),
                            tile_lseg_ir,
                            [arith.index_cast(idx_ty, tg_ep)],
                        )
                        scf.yield_([])

            if use_fwd_split:
                assert (
                    part_buf_ir is not None and part_last_ir is not None and s_ckpt_ir is not None
                )
                is_sp_ep = arith.cmpi(
                    arith.CmpIPredicate.ne,
                    memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 4)]),
                    c0_i32,
                )
                raw_bid_ep = memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 3)])
                if_sp_ep = scf.IfOp(is_sp_ep, has_else=True)
                with ir.InsertionPoint(if_sp_ep.then_block):
                    T_f, last_f, alive_f = final_state[:3]
                    acc_f = final_state[acc_off_st:]
                    lx_t = arith.ori(
                        arith.shli(arith.andi(warp, c1_i32), arith.constant(i32, 3)),
                        arith.andi(lane, arith.constant(i32, 7)),
                    )
                    ly_t = arith.ori(
                        arith.shli(arith.shrui(warp, c1_i32), arith.constant(i32, 2)),
                        arith.shrui(lane, arith.constant(i32, 3)),
                    )
                    lpix64 = arith.extui(
                        i64, arith.ori(arith.shli(ly_t, arith.constant(i32, 4)), lx_t)
                    )
                    tbase64 = arith.muli(arith.extui(i64, raw_bid_ep), arith.constant(i64, n_pch))
                    c8_i64 = arith.constant(i64, 8)
                    part_vals = (
                        T_f,
                        *acc_f,
                        *(final_state[nor_off_st:acc_off_st] if compute_aux else ()),
                        *(final_state[dl_off_st:nor_off_st] if distloss else ()),
                    )
                    for ch_i, val_ch in enumerate(part_vals):
                        s64 = (
                            tbase64 if ch_i == 0 else arith.addi(tbase64, arith.constant(i64, ch_i))
                        )
                        off64 = arith.addi(arith.shli(s64, c8_i64), lpix64)
                        memref_d.store(val_ch, part_buf_ir, [arith.index_cast(idx_ty, off64)])
                    c_nohit = arith.constant(i32, 0x3FFFFFFF)
                    c_killed = arith.constant(i32, 0x40000000)
                    base_l = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sge, last_f, c0_i32), last_f, c_nohit
                    )
                    l_enc = arith.select(alive_f, base_l, arith.ori(base_l, c_killed))
                    poff64 = arith.addi(arith.shli(arith.extui(i64, raw_bid_ep), c8_i64), lpix64)
                    memref_d.store(l_enc, part_last_ir, [arith.index_cast(idx_ty, poff64)])
                    scf.yield_([])
                with ir.InsertionPoint(if_sp_ep.else_block):
                    _emit_normal_epilogue()
                    scf.yield_([])
            else:
                _emit_normal_epilogue()
            _cta_stack.close()

        _run_fwd_2dgs(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    if n_isects > 0:
        if use_aos:
            scratch_types: tuple[object, ...] = (
                plgpu.SMEM((2 * chunk_sz * aos_stride,), jnp.float32),
                plgpu.SMEM((2 * chunk_sz,), jnp.int32),
                plgpu.SMEM((24,), jnp.int32),
            )
        else:
            scratch_types = (
                plgpu.SMEM((chunk_sz,), jnp.int32),
                plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
                plgpu.SMEM((24,), jnp.int32),
            )
    else:
        scratch_types = ()

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((aux_pixels * 3,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((med_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
            *(
                (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((split_max_ckpts * 2,), jnp.int32),
                    jax.ShapeDtypeStruct((split_max_ckpts * n_ck_ch * 256,), jnp.float32),
                    jax.ShapeDtypeStruct((total_tiles,), jnp.int32),
                )
                if use_split
                else ()
            ),
            *(
                (
                    jax.ShapeDtypeStruct((int(fwd_split_max_tasks) * n_pch * 256,), jnp.float32),
                    jax.ShapeDtypeStruct((int(fwd_split_max_tasks) * 256,), jnp.int32),
                )
                if use_fwd_split
                else ()
            ),
        ),
        grid=((int(fwd_split_max_tasks) + total_tiles) if use_fwd_split else total_tiles,),
        input_output_aliases={n_ro: 8} if use_split else {},
        scratch_types=scratch_types,
        uninit_outputs=use_split,
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        pc_1d,
        packed_1d,
        *([tile_order_1d] if tile_order_1d is not None else ()),
        *(fwd_split_plan if (use_fwd_split and fwd_split_plan is not None) else ()),
        *([lax.optimization_barrier(jnp.zeros((1,), dtype=jnp.int32))] if use_split else ()),
    )
