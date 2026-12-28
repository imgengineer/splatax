# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused 3DGS forward rasterization kernel."""

from __future__ import annotations

import contextlib

import jax
import jax.numpy as jnp
from jax import (
    Array,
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

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, TRANSMITTANCE_THRESHOLD
from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat
from ._ptx import (
    _ptx_bar_red_or_cta,
    _ptx_brev,
    _ptx_clz,
    _ptx_cp_async_16_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ex2_approx,
    _ptx_ld_global_v2_i32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v2_f32,
    _ptx_ld_shared_v4_f32,
    _ptx_st_global_v2_i32,
    _ptx_st_global_v4_f32,
    _ptx_st_shared_f32,
    _ptx_st_shared_i32,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._rasterize_3dgs_aux import (
    _BWD_SPLIT_STRIDE,
    _FWD_FUSED_AOS_CHUNK,
    _FWD_FUSED_SOA_CHUNK,
    _NEG_HALF_LOG2E,
    _NEG_LOG2E,
    _aos_cull_slot_3dgs,
    _mlir_reaches_rect,
    _mlir_subtile_hits,
)
from ._splitk import _mlir_ckpt_doublings, _mlir_splitk_store_planes
from ._worklist import mgpu_planar_snake_2d


def _forward_3dgs_pallas_fused(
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
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    adaptive_split: bool = False,
    fwd_split_plan: tuple[Array, Array, Array] | None = None,
    zero_count: Array | None = None,
    fwd_split_max_tasks: int = 0,
    fwd_split_seg: int = _BWD_SPLIT_STRIDE,
) -> tuple[Array, ...]:
    """Fused 256-thread (1 pix/thread, 8x4 warp tile) forward kernel with cp.async AoS.

    Returns the colors, alphas, and with ``save_bwd_state`` what the backward pass needs: the
    transmittance and the last step of each pixel, and for each tile the first step after its last
    checkpoint and the number of steps until all pixels were opaque (both only if there are pairs).
    With ``split_max_ckpts``, the checkpoints follow: their number, tiles and steps, and planes.
    """
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _FWD_FUSED_AOS_CHUNK if use_aos else _FWD_FUSED_SOA_CHUNK
    use_split = split_max_ckpts > 0 and use_aos and save_bwd_state and n_isects > 0
    if use_split and (split_stride < chunk_sz or (split_stride & (split_stride - 1)) != 0):
        raise ValueError(f"split_stride must be a power of two >= {chunk_sz}, got {split_stride}")
    if zero_count is None:  # The kernel counts its checkpoints from zero.
        zero_count = jax.lax.optimization_barrier(jnp.zeros((1,), dtype=jnp.int32))
    use_fwd_split = (
        fwd_split_plan is not None
        and fwd_split_max_tasks > 0
        and tile_order_1d is not None
        and use_aos
        and (not has_mask)
        and n_isects > 0
    )
    n_ck_ch = 1 + cdim
    n_attr = 6 + cdim
    n_vecs = aos_stride // 4
    cull_slot = _aos_cull_slot_3dgs(cdim, aos_stride) if use_aos else None
    has_to = tile_order_1d is not None
    n_ro = 10 + int(has_to) + (3 if use_fwd_split else 0)
    n_alias = 1 if use_split else 0
    has_tails = save_bwd_state and n_isects > 0
    n_wo = 4 + int(has_tails) + (3 if use_split else 0) + (2 if use_fwd_split else 0)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_alias : n_ro + n_alias + n_wo]
        scratch_refs = k_args[n_ro + n_alias + n_wo :]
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
            *((_REF_WO,) * 4),
            *((_REF_WO,) if has_tails else ()),
            *((_REF_RW, _REF_WO, _REF_WO) if use_split else ()),
            *((_REF_WO, _REF_WO) if use_fwd_split else ()),
        )
        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *out_arg_types,
            *((_REF_RW,) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_fwd(ctx, *ir_args):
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
            to_ir = ir_args[10] if has_to else None
            if use_fwd_split:
                fs_base = 10 + int(has_to)
                fs_meta_ir, fs_task_ir, fs_flag_ir = ir_args[fs_base : fs_base + 3]
            else:
                fs_meta_ir = fs_task_ir = fs_flag_ir = None
            out_ir = ir_args[n_ro : n_ro + n_wo]
            out_rgb_ir, out_alpha_ir, out_ft_ir, out_ll_ir = out_ir[:4]
            tails_ir = out_ir[4] if has_tails else None
            if use_split:
                ckpt_cnt_ir, ckpt_meta_ir, ckpt_buf_ir = out_ir[5:8]
            else:
                ckpt_cnt_ir = ckpt_meta_ir = ckpt_buf_ir = None
            if use_fwd_split:
                part_buf_ir, part_last_ir = out_ir[-2:]
            else:
                part_buf_ir = part_last_ir = None
            smem_ir = ir_args[n_ro + n_wo : -1]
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
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            c_neg_log2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            # 8 warps of 8x4, each split into left/right 4x4 half-warps (lanes 0..15 / 16..31)
            # with a separate visibility mask for each half-warp.
            wx_base = arith.addi(
                arith.muli(tx, arith.constant(i32, 16)),
                arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8)),
            )
            wy_base = arith.addi(
                arith.muli(ty, arith.constant(i32, 16)),
                arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 4)),
            )
            w_cx = arith.addf(arith.sitofp(f32, wx_base), arith.constant(f32, 4.0))
            w_cy = arith.addf(arith.sitofp(f32, wy_base), arith.constant(f32, 2.0))
            hw_x = arith.shli(arith.shrui(lane, arith.constant(i32, 4)), arith.constant(i32, 2))
            px_i = arith.addi(wx_base, arith.ori(hw_x, arith.andi(lane, arith.constant(i32, 3))))
            py_i = arith.addi(
                wy_base,
                arith.andi(arith.shrui(lane, arith.constant(i32, 2)), arith.constant(i32, 3)),
            )
            in_p = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
                arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width)),
            )
            px_f = arith.addf(arith.sitofp(f32, px_i), c05_f32)
            py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)

            ep_tys = [f32, i32, *([f32] * cdim)]
            b_meta_f = _smem_base_u32(s_ckpt_ir) if s_ckpt_ir is not None else None
            if n_isects > 0:
                assert s_ckpt_ir is not None and b_meta_f is not None and s_idx_ir is not None
                b_idx_init = _smem_base_u32(s_idx_ir)
                b_aos_f = _smem_base_u32(s_aos_ir) if use_aos else None
                b_attr_f = _smem_base_u32(s_attr_ir) if not use_aos else None
                if_l0_meta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32))
                with ir.InsertionPoint(if_l0_meta.then_block):
                    _ptx_st_shared_f32(w_cx, _smem_addr_u32(b_meta_f, warp), 32)
                    _ptx_st_shared_f32(w_cy, _smem_addr_u32(b_meta_f, warp), 64)
                    scf.yield_([])
                tile_idx = arith.index_cast(idx_ty, tile_global)
                start = memref_d.load(off_ir, [tile_idx])
                next_t = arith.addi(tile_global, c1_i32)
                is_last_tile = arith.cmpi(
                    arith.CmpIPredicate.sge, next_t, arith.constant(i32, total_tiles)
                )
                clamped_next_t = arith.select(
                    is_last_tile, arith.constant(i32, total_tiles - 1), next_t
                )
                next_off = memref_d.load(off_ir, [arith.index_cast(idx_ty, clamped_next_t)])
                if has_pair_count:
                    pc_raw = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                    pc_pos = arith.select(
                        arith.cmpi(arith.CmpIPredicate.slt, pc_raw, c0_i32), c0_i32, pc_raw
                    )
                    last_end = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sgt, pc_pos, arith.constant(i32, n_isects)),
                        arith.constant(i32, n_isects),
                        pc_pos,
                    )
                else:
                    last_end = arith.constant(i32, n_isects)
                end = arith.select(is_last_tile, last_end, next_off)
                if has_mask:
                    msk_raw = memref_d.load(msk_ir, [tile_idx])
                    if isinstance(msk_raw.type, ir.IntegerType) and msk_raw.type.width == 1:
                        msk_ok = msk_raw
                    else:
                        msk_ok = arith.cmpi(
                            arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                        )
                    end = arith.select(msk_ok, end, start)
                if use_fwd_split:
                    seg_start = arith.addi(start, fwd_seg_rel)
                    rem_seg = arith.maxsi(arith.subi(end, seg_start), c0_i32)
                    seg_len = arith.minsi(rem_seg, arith.constant(i32, int(fwd_split_seg)))
                    start = arith.select(is_split_task, seg_start, start)
                    end_rel = arith.select(is_split_task, seg_len, arith.subi(end, start))
                else:
                    end_rel = arith.subi(end, start)
                if_t0_meta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0_meta.then_block):
                    if has_tails:
                        # The first step after the last checkpoint, and the steps so far
                        memref_d.store(c0_i32, s_ckpt_ir, [arith.constant(idx_ty, 1)])
                        _ptx_st_shared_i32(c0_i32, b_meta_f, 100)
                    _ptx_st_shared_i32(tile_global, b_meta_f, 8)
                    _ptx_st_shared_i32(start, b_meta_f, 12)
                    _ptx_st_shared_i32(end_rel, b_meta_f, 16)
                    # The last segment needs no checkpoint, but takes more time the longer it is.
                    cutoff_v = (
                        arith.minui(
                            arith.shrui(last_end, arith.constant(i32, 11)),
                            arith.constant(i32, 3 * split_stride // 2),
                        )
                        if (use_split and adaptive_split)
                        else c0_i32
                    )
                    _ptx_st_shared_i32(cutoff_v, b_meta_f, 20)
                    _ptx_st_shared_i32(b_idx_init, b_meta_f, 24)
                    if use_split:
                        doublings = _mlir_ckpt_doublings(
                            last_end, split_stride, split_max_ckpts, n_isects
                        )
                        _ptx_st_shared_i32(doublings, b_meta_f, 104)
                    if use_fwd_split:
                        _ptx_st_shared_i32(arith.extui(i32, is_split_task), b_meta_f, 28)
                        _ptx_st_shared_i32(raw_bid_i32, b_meta_f, 96)
                    scf.yield_([])
                gpu_d.barrier()

                work_tys = [i1, *ep_tys] if use_fwd_split else ep_tys
                has_work = arith.cmpi(arith.CmpIPredicate.sgt, end_rel, c0_i32)
                if_work = scf.IfOp(has_work, work_tys, has_else=True)
                with ir.InsertionPoint(if_work.then_block):

                    def _issue_fwd_aos_chunk(buf_off: ir.Value, rel_base_v: ir.Value) -> None:
                        assert b_aos_f is not None
                        # One lane issues all 16-byte copies for one Gaussian.
                        load = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_chunk_i32))
                        with ir.InsertionPoint(load.then_block):
                            start_s = _ptx_ld_shared_i32(b_meta_f, 12)
                            end_rel_s = _ptx_ld_shared_i32(b_meta_f, 16)
                            b_idx_s = _ptx_ld_shared_i32(b_meta_f, 24)
                            rel_pos = arith.addi(rel_base_v, tid_i32)
                            p_valid = arith.cmpi(arith.CmpIPredicate.slt, rel_pos, end_rel_s)
                            if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                            with ir.InsertionPoint(if_pv.then_block):
                                g_pos = arith.addi(start_s, rel_pos)
                                scf.yield_(
                                    [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                )
                            with ir.InsertionPoint(if_pv.else_block):
                                scf.yield_([cm1_i32])
                            p_gid = if_pv.results[0]
                            s_idx_off = arith.addi(buf_off, tid_i32)
                            _ptx_st_shared_i32(p_gid, _smem_addr_u32(b_idx_s, s_idx_off))
                            if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32))
                            with ir.InsertionPoint(if_pg.then_block):
                                s_aos_u32 = _smem_addr_u32(
                                    b_aos_f, arith.muli(s_idx_off, arith.constant(i32, aos_stride))
                                )
                                g_base = arith.muli(
                                    arith.extsi(i64, p_gid), arith.constant(i64, aos_stride)
                                )
                                for v in range(n_vecs):
                                    g_off = arith.addi(g_base, arith.constant(i64, 4 * v))
                                    _ptx_cp_async_16_u32(s_aos_u32, packed_ir, g_off, v * 16)
                                scf.yield_([])
                            scf.yield_([])
                        _ptx_cp_async_commit()

                    def _load_fwd_soa_chunk(rel_base_v: ir.Value) -> None:
                        assert s_idx_ir is not None and s_attr_ir is not None
                        start_s = _ptx_ld_shared_i32(b_meta_f, 12)
                        end_rel_s = _ptx_ld_shared_i32(b_meta_f, 16)
                        k_off = arith.andi(tid_i32, arith.constant(i32, chunk_sz - 1))
                        k_off_idx = arith.index_cast(idx_ty, k_off)
                        grp = arith.shrui(tid_i32, arith.constant(i32, 6))
                        rel_pos = arith.addi(rel_base_v, k_off)
                        p_valid = arith.cmpi(arith.CmpIPredicate.slt, rel_pos, end_rel_s)
                        if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_pv.then_block):
                            g_pos = arith.addi(start_s, rel_pos)
                            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                        with ir.InsertionPoint(if_pv.else_block):
                            scf.yield_([cm1_i32])
                        p_gid = if_pv.results[0]
                        p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                        p_gid_idx = arith.index_cast(idx_ty, p_gid)

                        def _store_row(row: int, val: ir.Value) -> None:
                            s_off = (
                                k_off_idx
                                if row == 0
                                else arith.addi(arith.constant(idx_ty, row * chunk_sz), k_off_idx)
                            )
                            memref_d.store(val, s_attr_ir, [s_off])

                        if_g0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c0_i32))
                        with ir.InsertionPoint(if_g0.then_block):
                            memref_d.store(p_gid, s_idx_ir, [k_off_idx])
                            if_ld0 = scf.IfOp(p_gid_ok, [f32] * 3, has_else=True)
                            with ir.InsertionPoint(if_ld0.then_block):
                                g2 = arith.muli(p_gid_idx, arith.constant(idx_ty, 2))
                                g3 = arith.muli(p_gid_idx, arith.constant(idx_ty, 3))
                                scf.yield_(
                                    [
                                        memref_d.load(m2d_ir, [g2]),
                                        memref_d.load(
                                            m2d_ir, [arith.addi(g2, arith.constant(idx_ty, 1))]
                                        ),
                                        memref_d.load(con_ir, [g3]),
                                    ]
                                )
                            with ir.InsertionPoint(if_ld0.else_block):
                                scf.yield_([c0_f32] * 3)
                            for r in range(3):
                                _store_row(r, if_ld0.results[r])
                            scf.yield_([])

                        if_g1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c1_i32))
                        with ir.InsertionPoint(if_g1.then_block):
                            if_ld1 = scf.IfOp(p_gid_ok, [f32] * 3, has_else=True)
                            with ir.InsertionPoint(if_ld1.then_block):
                                g3 = arith.muli(p_gid_idx, arith.constant(idx_ty, 3))
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            con_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                        memref_d.load(
                                            con_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                        memref_d.load(opa_ir, [p_gid_idx]),
                                    ]
                                )
                            with ir.InsertionPoint(if_ld1.else_block):
                                scf.yield_([c0_f32] * 3)
                            for r in range(3):
                                _store_row(3 + r, if_ld1.results[r])
                            scf.yield_([])

                        g2_cols = [c for c in range(cdim) if c % 2 == 0]
                        if g2_cols:
                            if_g2 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 2))
                            )
                            with ir.InsertionPoint(if_g2.then_block):
                                if_ld2 = scf.IfOp(p_gid_ok, [f32] * len(g2_cols), has_else=True)
                                with ir.InsertionPoint(if_ld2.then_block):
                                    gc = (
                                        p_gid_idx
                                        if cdim == 1
                                        else arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
                                    )
                                    scf.yield_(
                                        [
                                            memref_d.load(
                                                col_ir,
                                                [
                                                    gc
                                                    if cc == 0
                                                    else arith.addi(gc, arith.constant(idx_ty, cc))
                                                ],
                                            )
                                            for cc in g2_cols
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld2.else_block):
                                    scf.yield_([c0_f32] * len(g2_cols))
                                for j, cc in enumerate(g2_cols):
                                    _store_row(6 + cc, if_ld2.results[j])
                                scf.yield_([])

                        g3_cols = [c for c in range(cdim) if c % 2 == 1]
                        if g3_cols:
                            if_g3 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 3))
                            )
                            with ir.InsertionPoint(if_g3.then_block):
                                if_ld3 = scf.IfOp(p_gid_ok, [f32] * len(g3_cols), has_else=True)
                                with ir.InsertionPoint(if_ld3.then_block):
                                    gc = arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
                                    scf.yield_(
                                        [
                                            memref_d.load(
                                                col_ir, [arith.addi(gc, arith.constant(idx_ty, cc))]
                                            )
                                            for cc in g3_cols
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld3.else_block):
                                    scf.yield_([c0_f32] * len(g3_cols))
                                for j, cc in enumerate(g3_cols):
                                    _store_row(6 + cc, if_ld3.results[j])
                                scf.yield_([])
                        gpu_d.barrier()

                    init_any = _ptx_bar_red_or_cta(in_p)
                    if use_aos:
                        _issue_fwd_aos_chunk(c0_i32, c0_i32)
                        _ptx_cp_async_wait_all()
                        gpu_d.barrier()
                        outer_tys = [i32, i32, i1, i1, *ep_tys]
                        outer_init = [
                            c0_i32,
                            c0_i32,
                            init_any,
                            in_p,
                            c1_f32,
                            cm1_i32,
                            *([c0_f32] * cdim),
                        ]
                    else:
                        outer_tys = [i32, i1, i1, *ep_tys]
                        outer_init = [
                            c0_i32,
                            init_any,
                            in_p,
                            c1_f32,
                            cm1_i32,
                            *([c0_f32] * cdim),
                        ]

                    chunk_loop = scf.WhileOp(outer_tys, outer_init)
                    c_before = chunk_loop.before.blocks.append(*outer_tys)
                    with ir.InsertionPoint(c_before):
                        rel_b = c_before.arguments[0]
                        any_b = c_before.arguments[2 if use_aos else 1]
                        scf.condition(
                            arith.andi(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt,
                                    rel_b,
                                    _ptx_ld_shared_i32(b_meta_f, 16),
                                ),
                                any_b,
                            ),
                            list(c_before.arguments),
                        )
                    c_after = chunk_loop.after.blocks.append(*outer_tys)
                    with ir.InsertionPoint(c_after):
                        rel_w = c_after.arguments[0]
                        cur_off_i32_f = c_after.arguments[1] if use_aos else c0_i32
                        s_base = 3 if use_aos else 2
                        a_w = c_after.arguments[s_base]
                        t_w = c_after.arguments[s_base + 1]
                        last_w = c_after.arguments[s_base + 2]
                        acc_w = list(c_after.arguments[s_base + 3 : s_base + 3 + cdim])

                        if use_aos:
                            pref_rel = arith.addi(rel_w, c_chunk_i32)
                            if_issue = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt,
                                    pref_rel,
                                    _ptx_ld_shared_i32(b_meta_f, 16),
                                )
                            )
                            with ir.InsertionPoint(if_issue.then_block):
                                _issue_fwd_aos_chunk(
                                    arith.xori(cur_off_i32_f, c_chunk_i32), pref_rel
                                )
                                scf.yield_([])
                        else:
                            _load_fwd_soa_chunk(rel_w)

                        k_state_tys = [i1, *ep_tys]
                        k_tys = [i32, *k_state_tys]
                        cur_state: list[ir.Value] = [a_w, t_w, last_w, *acc_w]
                        c_aos_str_i32 = arith.constant(i32, aos_stride)
                        for half_i in range(2):
                            h_off_i32 = arith.constant(i32, half_i * 32)
                            alive_bal = _ptx_vote_ballot(cur_state[0])
                            if_wa_h = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.ne, alive_bal, c0_i32),
                                k_state_tys,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_wa_h.then_block):
                                k_l_i32 = lane if half_i == 0 else arith.addi(h_off_i32, lane)
                                slot_l_i32 = (
                                    arith.addi(cur_off_i32_f, k_l_i32) if use_aos else k_l_i32
                                )
                                b_idx_c = _ptx_ld_shared_i32(b_meta_f, 24)
                                g_l = _ptx_ld_shared_i32(_smem_addr_u32(b_idx_c, slot_l_i32))
                                if_gl = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, g_l, c0_i32),
                                    [i1, i1],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_gl.then_block):
                                    w_cx_c = _ptx_ld_shared_f32(_smem_addr_u32(b_meta_f, warp), 32)
                                    w_cy_c = _ptx_ld_shared_f32(_smem_addr_u32(b_meta_f, warp), 64)
                                    if cull_slot is not None:
                                        assert b_aos_f is not None
                                        sb_l_u32 = _smem_addr_u32(
                                            b_aos_f, arith.muli(slot_l_i32, c_aos_str_i32)
                                        )
                                        rl_l, rr_l = _mlir_subtile_hits(
                                            sb_l_u32,
                                            cull_slot,
                                            w_cx_c,
                                            w_cy_c,
                                            split_x=True,
                                            scaled_conic=True,
                                        )
                                    elif use_aos:
                                        assert b_aos_f is not None
                                        sb_l_u32 = _smem_addr_u32(
                                            b_aos_f, arith.muli(slot_l_i32, c_aos_str_i32)
                                        )
                                        mx_l, my_l, c0_l, c1_l = _ptx_ld_shared_v4_f32(sb_l_u32, 0)
                                        c2_l, op_l = _ptx_ld_shared_v2_f32(sb_l_u32, 16)
                                    else:
                                        assert b_attr_f is not None
                                        sa_l_u32 = _smem_addr_u32(b_attr_f, k_l_i32)
                                        mx_l = _ptx_ld_shared_f32(sa_l_u32, 0)
                                        my_l = _ptx_ld_shared_f32(sa_l_u32, chunk_sz * 4)
                                        c0_l = _ptx_ld_shared_f32(sa_l_u32, 2 * chunk_sz * 4)
                                        c1_l = _ptx_ld_shared_f32(sa_l_u32, 3 * chunk_sz * 4)
                                        c2_l = _ptx_ld_shared_f32(sa_l_u32, 4 * chunk_sz * 4)
                                        op_l = _ptx_ld_shared_f32(sa_l_u32, 5 * chunk_sz * 4)
                                    if cull_slot is None:
                                        reach_l = _mlir_reaches_rect(
                                            mx_l,
                                            my_l,
                                            c0_l,
                                            c1_l,
                                            c2_l,
                                            op_l,
                                            w_cx_c,
                                            w_cy_c,
                                            3.5,
                                            1.5,
                                        )
                                        rl_l = reach_l
                                        rr_l = reach_l
                                    scf.yield_([rl_l, rr_l])
                                with ir.InsertionPoint(if_gl.else_block):
                                    scf.yield_([c0_i1, c0_i1])
                                alive_l = arith.cmpi(
                                    arith.CmpIPredicate.ne,
                                    arith.andi(alive_bal, arith.constant(i32, 0xFFFF)),
                                    c0_i32,
                                )
                                alive_r = arith.cmpi(
                                    arith.CmpIPredicate.ne,
                                    arith.shrui(alive_bal, arith.constant(i32, 16)),
                                    c0_i32,
                                )
                                mask_l = arith.select(
                                    alive_l, _ptx_vote_ballot(if_gl.results[0]), c0_i32
                                )
                                mask_r = arith.select(
                                    alive_r, _ptx_vote_ballot(if_gl.results[1]), c0_i32
                                )
                                hit_mask0 = arith.select(
                                    arith.cmpi(
                                        arith.CmpIPredicate.sge, lane, arith.constant(i32, 16)
                                    ),
                                    mask_r,
                                    mask_l,
                                )

                                b_aos_h = (
                                    _smem_addr_u32(
                                        b_aos_f,
                                        arith.muli(
                                            arith.addi(cur_off_i32_f, h_off_i32)
                                            if half_i == 1
                                            else cur_off_i32_f,
                                            c_aos_str_i32,
                                        ),
                                    )
                                    if use_aos
                                    else None
                                )
                                rel_h = rel_w if half_i == 0 else arith.addi(rel_w, h_off_i32)
                                k_loop = scf.WhileOp(k_tys, [hit_mask0, *cur_state])
                                k_before = k_loop.before.blocks.append(*k_tys)
                                with ir.InsertionPoint(k_before):
                                    m_cur = k_before.arguments[0]
                                    ka = k_before.arguments[1]
                                    my_act = arith.andi(
                                        ka, arith.cmpi(arith.CmpIPredicate.ne, m_cur, c0_i32)
                                    )
                                    # No warp collectives in the loop. Each pixel can stop
                                    # at its own transmittance cutoff or an empty mask.
                                    scf.condition(my_act, list(k_before.arguments))
                                k_after = k_loop.after.blocks.append(*k_tys)
                                with ir.InsertionPoint(k_after):
                                    m_v = k_after.arguments[0]
                                    k_rel = _ptx_clz(_ptx_brev(m_v))
                                    next_m = arith.andi(m_v, arith.subi(m_v, c1_i32))
                                    cur_t = k_after.arguments[2]
                                    cur_last = k_after.arguments[3]
                                    cur_acc = list(k_after.arguments[4 : 4 + cdim])
                                    if use_aos:
                                        assert b_aos_h is not None
                                        sb_k_u32 = _smem_addr_u32(
                                            b_aos_h, arith.muli(k_rel, c_aos_str_i32)
                                        )
                                        mx_k, my_k, c0_attr, c1_attr = _ptx_ld_shared_v4_f32(
                                            sb_k_u32, 0
                                        )
                                        c2_attr, op_attr = _ptx_ld_shared_v2_f32(sb_k_u32, 16)

                                        def _ld_col(c_i: int) -> ir.Value:
                                            return _ptx_ld_shared_f32(sb_k_u32, (6 + c_i) * 4)
                                    else:
                                        assert b_attr_f is not None
                                        k_i32 = (
                                            k_rel if half_i == 0 else arith.addi(h_off_i32, k_rel)
                                        )
                                        sa_k_u32 = _smem_addr_u32(b_attr_f, k_i32)
                                        mx_k = _ptx_ld_shared_f32(sa_k_u32, 0)
                                        my_k = _ptx_ld_shared_f32(sa_k_u32, chunk_sz * 4)
                                        c0_attr = _ptx_ld_shared_f32(sa_k_u32, 2 * chunk_sz * 4)
                                        c1_attr = _ptx_ld_shared_f32(sa_k_u32, 3 * chunk_sz * 4)
                                        c2_attr = _ptx_ld_shared_f32(sa_k_u32, 4 * chunk_sz * 4)
                                        op_attr = _ptx_ld_shared_f32(sa_k_u32, 5 * chunk_sz * 4)

                                        def _ld_col(c_i: int) -> ir.Value:
                                            return _ptx_ld_shared_f32(
                                                sa_k_u32, (6 + c_i) * chunk_sz * 4
                                            )

                                    cols = [_ld_col(c) for c in range(cdim)] if cdim == 3 else None
                                    dx = arith.subf(mx_k, px_f)
                                    dy = arith.subf(my_k, py_f)
                                    if use_aos and cull_slot is not None:
                                        s0_k, s1_k, s2_k = c0_attr, c1_attr, c2_attr
                                    else:
                                        c_nh = arith.constant(f32, float(_NEG_HALF_LOG2E))
                                        s0_k = arith.mulf(c0_attr, c_nh)
                                        s1_k = arith.mulf(c1_attr, c_neg_log2e)
                                        s2_k = arith.mulf(c2_attr, c_nh)
                                    # The backward pass undoes the blending, so its exponents have
                                    # to round in the same way.
                                    e_p = math_d.fma(
                                        dy,
                                        math_d.fma(s2_k, dy, arith.mulf(s1_k, dx)),
                                        arith.mulf(s0_k, arith.mulf(dx, dx)),
                                    )
                                    ok_p = arith.cmpf(arith.CmpFPredicate.OLE, e_p, c0_f32)
                                    ra_p = arith.mulf(op_attr, _ptx_ex2_approx(e_p))
                                    a_p = arith.minnumf(ra_p, c_max_alpha)
                                    hit_p = arith.andi(
                                        ok_p, arith.cmpf(arith.CmpFPredicate.OGE, a_p, c_alpha_thr)
                                    )
                                    fac = arith.mulf(a_p, cur_t)
                                    next_t = arith.subf(cur_t, fac)
                                    keep_p = arith.andi(
                                        hit_p, arith.cmpf(arith.CmpFPredicate.OGT, next_t, c_t_thr)
                                    )
                                    n_alive = arith.select(hit_p, keep_p, arith.constant(i1, 1))
                                    if_keep = scf.IfOp(keep_p, ep_tys, has_else=True)
                                    with ir.InsertionPoint(if_keep.then_block):
                                        new_acc = [
                                            math_d.fma(
                                                fac,
                                                cols[c] if cols is not None else _ld_col(c),
                                                cur_acc[c],
                                            )
                                            for c in range(cdim)
                                        ]
                                        cur_step = arith.addi(rel_h, k_rel)
                                        scf.yield_([next_t, cur_step, *new_acc])
                                    with ir.InsertionPoint(if_keep.else_block):
                                        scf.yield_([cur_t, cur_last, *cur_acc])
                                    scf.yield_([next_m, n_alive, *list(if_keep.results)])
                                scf.yield_(list(k_loop.results[1:]))
                            with ir.InsertionPoint(if_wa_h.else_block):
                                scf.yield_(cur_state)
                            cur_state = list(if_wa_h.results)

                        k_res = cur_state
                        next_alive = k_res[0]
                        rel_next = arith.addi(rel_w, c_chunk_i32)
                        if use_aos:
                            end_rel_e = _ptx_ld_shared_i32(b_meta_f, 16)
                            has_next_e = arith.cmpi(arith.CmpIPredicate.slt, rel_next, end_rel_e)
                            if_wait = scf.IfOp(has_next_e)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                scf.yield_([])
                            next_any = _ptx_bar_red_or_cta(next_alive)
                            if use_split:
                                assert (
                                    ckpt_cnt_ir is not None
                                    and ckpt_meta_ir is not None
                                    and ckpt_buf_ir is not None
                                    and s_ckpt_ir is not None
                                )
                                doublings = _ptx_ld_shared_i32(b_meta_f, 104)
                                stride = arith.shli(arith.constant(i32, split_stride), doublings)
                                at_bnd = arith.cmpi(
                                    arith.CmpIPredicate.eq,
                                    arith.andi(rel_next, arith.subi(stride, c1_i32)),
                                    c0_i32,
                                )
                                split_next = has_next_e
                                if adaptive_split:
                                    cutoff = _ptx_ld_shared_i32(b_meta_f, 20)
                                    split_next = arith.cmpi(
                                        arith.CmpIPredicate.sgt,
                                        arith.subi(end_rel_e, rel_next),
                                        cutoff,
                                    )
                                not_sp_m = (
                                    arith.cmpi(
                                        arith.CmpIPredicate.eq,
                                        _ptx_ld_shared_i32(b_meta_f, 28),
                                        c0_i32,
                                    )
                                    if use_fwd_split
                                    else c1_i1
                                )
                                _mlir_splitk_store_planes(
                                    arith.andi(
                                        not_sp_m,
                                        arith.andi(arith.andi(split_next, next_any), at_bnd),
                                    ),
                                    _ptx_ld_shared_i32(b_meta_f, 8),
                                    rel_next,
                                    [k_res[1], *k_res[3 : 3 + cdim]],
                                    ckpt_cnt_ir,
                                    ckpt_meta_ir,
                                    ckpt_buf_ir,
                                    s_ckpt_ir,
                                    tid_i32,
                                    warp,
                                    lane,
                                    split_max_ckpts,
                                    half_warp_4x4=True,
                                    doublings=doublings,
                                )
                            scf.yield_(
                                [rel_next, arith.xori(cur_off_i32_f, c_chunk_i32), next_any, *k_res]
                            )
                        else:
                            next_any = _ptx_bar_red_or_cta(next_alive)
                            scf.yield_([rel_next, next_any, *k_res])

                    if has_tails:
                        if_steps = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                        with ir.InsertionPoint(if_steps.then_block):
                            _ptx_st_shared_i32(chunk_loop.results[0], b_meta_f, 100)
                            scf.yield_([])
                    ep_start = (3 if use_fwd_split else 4) if use_aos else 3
                    scf.yield_(list(chunk_loop.results[ep_start:]))
                with ir.InsertionPoint(if_work.else_block):
                    if use_fwd_split:
                        scf.yield_([in_p, c1_f32, cm1_i32, *([c0_f32] * cdim)])
                    else:
                        scf.yield_([c1_f32, cm1_i32, *([c0_f32] * cdim)])

                if use_fwd_split:
                    alive_out = if_work.results[0]
                    ep_vals = list(if_work.results[1:])
                else:
                    alive_out = in_p
                    ep_vals = list(if_work.results)
            else:
                alive_out = in_p
                ep_vals = [c1_f32, cm1_i32, *([c0_f32] * cdim)]

            t_out = ep_vals[0]
            last_out = ep_vals[1]
            acc_out = ep_vals[2 : 2 + cdim]

            # Recompute epilogue pixel coordinates from px_f/py_f & tile_global
            # so pix_idx/in_p/img_id never occupy live registers across k_loop.
            tg_ep = _ptx_ld_shared_i32(b_meta_f, 8) if b_meta_f is not None else tile_global
            img_ep = arith.divui(tg_ep, arith.constant(i32, num_tiles_per_img))
            px_ep = arith.fptosi(i32, px_f)
            py_ep = arith.fptosi(i32, py_f)
            in_ep = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, py_ep, arith.constant(i32, height)),
                arith.cmpi(arith.CmpIPredicate.slt, px_ep, arith.constant(i32, width)),
            )
            pix_idx_ep = arith.addi(
                arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_ep), c_h_idx),
                        arith.index_cast(idx_ty, py_ep),
                    ),
                    c_w_idx,
                ),
                arith.index_cast(idx_ty, px_ep),
            )

            bg_vals: list[ir.Value] = []
            if has_bg:
                bg_base_idx = arith.index_cast(
                    idx_ty, img_ep if cdim == 1 else arith.muli(img_ep, arith.constant(i32, cdim))
                )
                for c in range(cdim):
                    bg_vals.append(
                        memref_d.load(
                            bg_ir,
                            [
                                bg_base_idx
                                if c == 0
                                else arith.addi(bg_base_idx, arith.constant(idx_ty, c))
                            ],
                        )
                    )

            def _emit_normal_epilogue() -> None:
                if_ep = scf.IfOp(in_ep)
                with ir.InsertionPoint(if_ep.then_block):
                    pix_base = (
                        pix_idx_ep
                        if cdim == 1
                        else arith.muli(pix_idx_ep, arith.constant(idx_ty, cdim))
                    )
                    for c in range(cdim):
                        val = math_d.fma(t_out, bg_vals[c], acc_out[c]) if has_bg else acc_out[c]
                        memref_d.store(
                            val,
                            out_rgb_ir,
                            [
                                pix_base
                                if c == 0
                                else arith.addi(pix_base, arith.constant(idx_ty, c))
                            ],
                        )
                    memref_d.store(arith.subf(c1_f32, t_out), out_alpha_ir, [pix_idx_ep])
                    if save_bwd_state:
                        memref_d.store(t_out, out_ft_ir, [pix_idx_ep])
                        memref_d.store(last_out, out_ll_ir, [pix_idx_ep])
                    scf.yield_([])
                if tails_ir is not None:
                    if_tail = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                    with ir.InsertionPoint(if_tail.then_block):
                        end = arith.minsi(
                            _ptx_ld_shared_i32(b_meta_f, 100), _ptx_ld_shared_i32(b_meta_f, 16)
                        )
                        _ptx_st_global_v2_i32(
                            _ptx_ld_shared_i32(b_meta_f, 4),
                            end,
                            tails_ir,
                            arith.shli(arith.extui(i64, tg_ep), arith.constant(i64, 1)),
                        )
                        scf.yield_([])

            if use_fwd_split:
                assert part_buf_ir is not None and part_last_ir is not None and b_meta_f is not None
                is_sp_ep = arith.cmpi(
                    arith.CmpIPredicate.ne, _ptx_ld_shared_i32(b_meta_f, 28), c0_i32
                )
                raw_bid_ep = _ptx_ld_shared_i32(b_meta_f, 96)
                if_sp_ep = scf.IfOp(is_sp_ep, has_else=True)
                with ir.InsertionPoint(if_sp_ep.then_block):
                    lx_t = arith.andi(px_ep, arith.constant(i32, 15))
                    ly_t = arith.andi(py_ep, arith.constant(i32, 15))
                    lpix64 = arith.extui(
                        i64, arith.ori(arith.shli(ly_t, arith.constant(i32, 4)), lx_t)
                    )
                    c8_i64 = arith.constant(i64, 8)
                    if cdim == 3:
                        v4_off64 = arith.shli(
                            arith.addi(arith.shli(arith.extui(i64, raw_bid_ep), c8_i64), lpix64),
                            arith.constant(i64, 2),
                        )
                        _ptx_st_global_v4_f32(
                            t_out, acc_out[0], acc_out[1], acc_out[2], part_buf_ir, v4_off64
                        )
                    else:
                        tbase64 = arith.muli(
                            arith.extui(i64, raw_bid_ep), arith.constant(i64, n_ck_ch)
                        )
                        part_vals = (t_out, *acc_out)
                        for ch_i, val_ch in enumerate(part_vals):
                            s64 = (
                                tbase64
                                if ch_i == 0
                                else arith.addi(tbase64, arith.constant(i64, ch_i))
                            )
                            off64 = arith.addi(arith.shli(s64, c8_i64), lpix64)
                            memref_d.store(val_ch, part_buf_ir, [arith.index_cast(idx_ty, off64)])
                    c_nohit = arith.constant(i32, 0x3FFFFFFF)
                    c_killed = arith.constant(i32, 0x40000000)
                    base_l = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sge, last_out, c0_i32), last_out, c_nohit
                    )
                    l_enc = arith.select(alive_out, base_l, arith.ori(base_l, c_killed))
                    poff64 = arith.addi(arith.shli(arith.extui(i64, raw_bid_ep), c8_i64), lpix64)
                    memref_d.store(l_enc, part_last_ir, [arith.index_cast(idx_ty, poff64)])
                    scf.yield_([])
                with ir.InsertionPoint(if_sp_ep.else_block):
                    _emit_normal_epilogue()
                    scf.yield_([])
            else:
                _emit_normal_epilogue()
            _cta_stack.close()

        _run_fwd(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    if n_isects > 0:
        if use_aos:
            scratch_types: tuple[object, ...] = (
                plgpu.SMEM((2 * chunk_sz * aos_stride,), jnp.float32),
                plgpu.SMEM((2 * chunk_sz,), jnp.int32),
                plgpu.SMEM((28,), jnp.int32),
            )
        else:
            scratch_types = (
                plgpu.SMEM((chunk_sz,), jnp.int32),
                plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
                plgpu.SMEM((28,), jnp.int32),
            )
    else:
        scratch_types = ()

    fwd_call_args: tuple[Array, ...] = (
        m2d_1d,
        con_1d,
        col_1d,
        opa_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        pc_1d,
        packed_1d,
        *([tile_order_1d] if tile_order_1d is not None else ()),
        *(fwd_split_plan if (use_fwd_split and fwd_split_plan is not None) else ()),
        *([zero_count] if use_split else ()),
    )
    out_shapes: tuple[jax.ShapeDtypeStruct, ...] = (
        jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
        jax.ShapeDtypeStruct((pixels,), jnp.float32),
        jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
        jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
        *((jax.ShapeDtypeStruct((total_tiles * 2,), jnp.int32),) if has_tails else ()),
        *(
            (
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((split_max_ckpts * 2,), jnp.int32),
                jax.ShapeDtypeStruct((split_max_ckpts * n_ck_ch * 256,), jnp.float32),
            )
            if use_split
            else ()
        ),
        *(
            (
                jax.ShapeDtypeStruct((int(fwd_split_max_tasks) * n_ck_ch * 256,), jnp.float32),
                jax.ShapeDtypeStruct((int(fwd_split_max_tasks) * 256,), jnp.int32),
            )
            if use_fwd_split
            else ()
        ),
    )
    return mgpu_call(
        kernel,
        out_shape=out_shapes,
        grid=(total_tiles + (int(fwd_split_max_tasks) if use_fwd_split else 0),),
        input_output_aliases={n_ro: 5} if use_split else {},
        scratch_types=scratch_types,
        uninit_outputs=(use_split or use_fwd_split),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(*fwd_call_args)
