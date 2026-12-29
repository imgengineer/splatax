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
from ._isect_accutile import _mlir_row_conic
from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat
from ._mlir_flow import _compare, _float, _if, _int, _while
from ._ptx import (
    _ptx_bar_red_or_cta,
    _ptx_bfind,
    _ptx_bit,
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
    _INDEX_BITS,
    _NEG_LOG2E,
    _aos_cull_slot_3dgs,
    _mlir_blocks_of_tile,
    _mlir_cull_limit,
    _mlir_reaches_rect,
    _pairs_have_groups,
)
from ._splitk import _mlir_ckpt_doublings, _mlir_splitk_store_planes
from ._worklist import mgpu_planar_snake_2d

#: Bits of the float that a pixel has as its ``y`` once it is opaque, about 1e18, plus the slot of
#: the Gaussian that ended it.
_DEAD: int = 0x5D800000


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
    With ``use_aos``, the last ones are the pairs and the groups of 8 x 4 pixels that they reach, a
    bit for each group from left to right first, for the steps until all pixels were opaque. If
    ``_pairs_have_groups``, these are in the pairs, and otherwise in an array of bytes.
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
    # A warp evaluates two Gaussians at once, so that it waits less for the results.
    at_once = 2 if cdim <= 4 else 1
    n_vecs = aos_stride // 4
    cull_slot = _aos_cull_slot_3dgs(cdim, aos_stride) if use_aos else None
    has_to = tile_order_1d is not None
    n_ro = 10 + int(has_to) + (3 if use_fwd_split else 0)
    n_alias = 1 if use_split else 0
    has_tails = save_bwd_state and n_isects > 0
    has_groups = has_tails and use_aos
    in_pairs = has_groups and _pairs_have_groups(packed_1d.size // aos_stride)
    n_wo = 4 + int(has_tails) + (3 if use_split else 0)
    n_wo += (2 if use_fwd_split else 0) + int(has_groups and not in_pairs)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_alias : n_ro + n_alias + n_wo]
        scratch_refs = k_args[n_ro + n_alias + n_wo + int(in_pairs) :]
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
            *((_REF_WO,) if has_groups and not in_pairs else ()),
        )
        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * 5),
            _REF_RW if in_pairs else _REF_RO,
            *((_REF_RO,) * (n_ro - 6)),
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
            out_ir = list(ir_args[n_ro : n_ro + n_wo])
            groups_ir = fid_ir if in_pairs else out_ir.pop() if has_groups else None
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
                if not use_aos:

                    def _store_center() -> None:
                        _ptx_st_shared_f32(w_cx, _smem_addr_u32(b_meta_f, warp), 32)
                        _ptx_st_shared_f32(w_cy, _smem_addr_u32(b_meta_f, warp), 64)

                    _if(_compare("eq", lane, c0_i32), _store_center)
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
                    if use_aos:  # The corner of the tile
                        for i, first in enumerate((tx, ty)):
                            corner = arith.sitofp(f32, arith.shli(first, _int(4)))
                            _ptx_st_shared_f32(corner, b_meta_f, 32 + 4 * i)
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
                            # The first of 32 Gaussians has the last slot, so that its bit is the
                            # highest one.
                            s_idx_off = arith.addi(buf_off, arith.xori(tid_i32, _int(31)))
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

                    def _find_blocks(buf_off: ir.Value, rel_base_v: ir.Value) -> None:
                        """Replace the indices of a chunk by the blocks that the Gaussians reach.

                        The lanes that have loaded the chunk do this for all warps.
                        """
                        slot = arith.addi(buf_off, tid_i32)
                        place = _smem_addr_u32(_ptx_ld_shared_i32(b_meta_f, 24), slot)

                        def find() -> list[ir.Value]:
                            assert b_aos_f is not None
                            row = _smem_addr_u32(b_aos_f, arith.muli(slot, _int(aos_stride)))
                            mx, my, *conic = _ptx_ld_shared_v4_f32(row, 0)
                            c2, opacity = _ptx_ld_shared_v2_f32(row, 16)
                            conic.append(c2)
                            if cull_slot is not None:
                                limit = _ptx_ld_shared_f32(row, cull_slot * 4)
                            else:
                                limit = _mlir_cull_limit(*conic, opacity)
                                limit = arith.mulf(limit, _float(_NEG_LOG2E))
                                conic = _mlir_row_conic(conic)
                            left, top = _ptx_ld_shared_v2_f32(b_meta_f, 32)
                            mean = arith.subf(mx, left), arith.subf(my, top)
                            return [_mlir_blocks_of_tile(mean, conic, limit)]

                        def replace() -> None:
                            gid = _ptx_ld_shared_i32(place)
                            (blocks,) = _if(_compare("sge", gid, c0_i32), find, [c0_i32], [i32])
                            _ptx_st_shared_i32(blocks, place)
                            step = arith.addi(rel_base_v, arith.xori(tid_i32, _int(31)))

                            def save_groups() -> None:
                                """Join the blocks that are next to each other, and then their bits."""
                                assert groups_ir is not None
                                bits = blocks
                                for shift, mask in (
                                    (1, 0x5555),
                                    (1, 0x3333),
                                    (2, 0x0F0F),
                                    (4, 0x00FF),
                                ):
                                    bits = arith.ori(bits, arith.shrui(bits, _int(shift)))
                                    bits = arith.andi(bits, _int(mask))
                                if in_pairs:
                                    # Pairs without a Gaussian, which have -1, reach no pixel.
                                    bits = arith.shli(bits, _int(_INDEX_BITS))
                                    bits = arith.ori(arith.maxsi(gid, c0_i32), bits)
                                else:
                                    bits = arith.trunci(ir.IntegerType.get_signless(8), bits)
                                pair = arith.addi(_ptx_ld_shared_i32(b_meta_f, 12), step)
                                memref_d.store(bits, groups_ir, [arith.index_cast(idx_ty, pair)])

                            if has_groups:
                                is_pair = _compare("slt", step, _ptx_ld_shared_i32(b_meta_f, 16))
                                _if(is_pair, save_groups)

                        _if(_compare("slt", tid_i32, c_chunk_i32), replace)

                    def _load_fwd_soa_chunk(rel_base_v: ir.Value) -> None:
                        assert s_idx_ir is not None and s_attr_ir is not None
                        start_s = _ptx_ld_shared_i32(b_meta_f, 12)
                        end_rel_s = _ptx_ld_shared_i32(b_meta_f, 16)
                        k_off = arith.andi(tid_i32, arith.constant(i32, chunk_sz - 1))
                        k_off_idx = arith.index_cast(idx_ty, arith.xori(k_off, _int(31)))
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

                    def _hits(slot: ir.Value) -> list[ir.Value]:
                        """Whether the Gaussian in a slot reaches the left and the right block."""
                        place = _smem_addr_u32(_ptx_ld_shared_i32(b_meta_f, 24), slot)
                        found = _ptx_ld_shared_i32(place)
                        if use_aos:
                            blocks = arith.shrui(found, arith.shli(warp, c1_i32))
                            return [
                                _compare("ne", arith.andi(blocks, _int(1 << k)), c0_i32)
                                for k in range(2)
                            ]

                        def test() -> list[ir.Value]:
                            at = _smem_addr_u32(b_attr_f, slot)
                            numbers = [_ptx_ld_shared_f32(at, k * chunk_sz * 4) for k in range(6)]
                            of_warp = _smem_addr_u32(b_meta_f, warp)
                            center = [_ptx_ld_shared_f32(of_warp, k) for k in (32, 64)]
                            return [_mlir_reaches_rect(*numbers, *center, 3.5, 1.5)]

                        (hit,) = _if(_compare("sge", found, c0_i32), test, [c0_i1], [i1])
                        return [hit, hit]

                    def _load_gaussian(base: ir.Value, slot: ir.Value) -> list[ir.Value]:
                        """Mean, conic of ``_mlir_row_conic``, opacity and colors."""
                        if use_aos:
                            at = _smem_addr_u32(base, arith.muli(slot, _int(aos_stride)))
                            row = [*_ptx_ld_shared_v4_f32(at, 0), *_ptx_ld_shared_v4_f32(at, 16)]
                            while len(row) < n_attr:
                                rest, offset = n_attr - len(row), 4 * len(row)
                                if rest > 2:
                                    row += _ptx_ld_shared_v4_f32(at, offset)
                                elif rest == 2:
                                    row += _ptx_ld_shared_v2_f32(at, offset)
                                else:
                                    row.append(_ptx_ld_shared_f32(at, offset))
                        else:
                            at = _smem_addr_u32(base, slot)
                            row = [_ptx_ld_shared_f32(at, k * chunk_sz * 4) for k in range(n_attr)]
                        if cull_slot is None:
                            row[2:5] = _mlir_row_conic(row[2:5])
                        return row[:n_attr]

                    def _shade_32(
                        first_step: ir.Value, first_slot: ir.Value, state: list[ir.Value]
                    ) -> list[ir.Value]:
                        """Blend the Gaussians in 32 slots, the last one first."""
                        alive_bal = _ptx_vote_ballot(state[0])
                        return _if(
                            _compare("ne", alive_bal, c0_i32),
                            lambda: _shade(alive_bal, first_step, first_slot, state),
                            state,
                            [i1, *ep_tys],
                        )

                    def _shade(
                        alive_bal: ir.Value,
                        first_step: ir.Value,
                        first_slot: ir.Value,
                        state: list[ir.Value],
                    ) -> list[ir.Value]:
                        was_alive, t_0, last_0, *acc_0 = state
                        # The Gaussians that reach the block of a lane, if one of its pixels lives
                        bits = c0_i32
                        lanes = (0xFFFF, -0x10000)
                        for k, hit in enumerate(_hits(arith.addi(first_slot, lane))):
                            of_block = _compare("ne", arith.andi(alive_bal, _int(lanes[k])), c0_i32)
                            found = arith.select(of_block, _ptx_vote_ballot(hit), c0_i32)
                            is_mine = _compare("sge", lane, _int(16)) if k else None
                            bits = found if is_mine is None else arith.select(is_mine, found, bits)

                        stride = aos_stride if use_aos else 1
                        base = b_aos_f if use_aos else b_attr_f
                        assert base is not None
                        base = _smem_addr_u32(base, arith.muli(first_slot, _int(stride)))

                        def lives(y: ir.Value) -> ir.Value:
                            return _compare("slt", arith.bitcast(i32, y), _int(_DEAD))

                        def alpha_at(
                            gaussian: list[ir.Value], y: ir.Value
                        ) -> tuple[ir.Value, ir.Value]:
                            """Alpha of a Gaussian at the pixel, and whether it is visible."""
                            mx, my, c0, c1, c2, opacity = gaussian[:6]
                            dx, dy = arith.subf(mx, px_f), arith.subf(my, y)
                            # The backward pass undoes the blending, so its exponents have to
                            # round in the same way.
                            e = math_d.fma(
                                dy,
                                math_d.fma(c2, dy, arith.mulf(c1, dx)),
                                arith.mulf(c0, arith.mulf(dx, dx)),
                            )
                            alpha = arith.minnumf(
                                arith.mulf(opacity, _ptx_ex2_approx(e)), c_max_alpha
                            )
                            seen = arith.andi(
                                _compare("OLE", e, c0_f32), _compare("OGE", alpha, c_alpha_thr)
                            )
                            return alpha, seen

                        def visit(bits: ir.Value, *old: ir.Value) -> list[ir.Value]:
                            """Blend the next Gaussians. All but the first one can be missing."""
                            t, y, *acc = old
                            found, k = [], c0_i32
                            for i in range(at_once):
                                is_there = _compare("ne", bits, c0_i32) if i else None
                                place = _ptx_bfind(bits)
                                k = place if is_there is None else arith.select(is_there, place, k)
                                bits = arith.xori(bits, _ptx_bit(place))
                                gaussian = _load_gaussian(base, k)
                                alpha, seen = alpha_at(gaussian, y)
                                if is_there is not None:
                                    seen = arith.andi(seen, is_there)
                                found.append((k, gaussian[6:], alpha, seen))
                            dies = c0_i1
                            for i, (k, colors, alpha, seen) in enumerate(found):
                                if i:
                                    seen = arith.andi(seen, arith.xori(dies, c1_i1))
                                weight = arith.mulf(alpha, t)
                                rest = arith.subf(t, weight)
                                is_open = _compare("OGT", rest, c_t_thr)
                                blends = arith.andi(seen, is_open)
                                dies = arith.andi(seen, arith.xori(is_open, c1_i1))
                                t = arith.select(blends, rest, t)
                                acc = [
                                    arith.select(blends, math_d.fma(weight, c, a), a)
                                    for c, a in zip(colors, acc, strict=True)
                                ]
                                death = arith.bitcast(f32, arith.addi(k, _int(_DEAD)))
                                y = arith.select(dies, death, y)
                            return [bits, t, y, *acc]

                        # No collectives of the warp in the loop: each lane stops at its own death
                        # or without a further Gaussian.
                        y_0 = arith.select(was_alive, py_f, arith.bitcast(f32, _int(_DEAD)))
                        _, t, y, *acc = _while(
                            [i32, *([f32] * (2 + cdim))],
                            [bits, t_0, y_0, *acc_0],
                            lambda bits, _, y, *__: arith.andi(
                                _compare("ne", bits, c0_i32), lives(y)
                            ),
                            visit,
                        )
                        is_alive = lives(y)
                        has_died = arith.andi(was_alive, arith.xori(is_alive, c1_i1))
                        # Slot k has step 31 - k. The step before the death can be the last one.
                        slot = arith.subi(arith.bitcast(i32, y), _int(_DEAD))
                        before = arith.addi(first_step, arith.subi(_int(30), slot))
                        return [is_alive, t, arith.select(has_died, before, last_0), *acc]

                    init_any = _ptx_bar_red_or_cta(in_p)
                    if use_aos:
                        _issue_fwd_aos_chunk(c0_i32, c0_i32)
                        _ptx_cp_async_wait_all()
                        _find_blocks(c0_i32, c0_i32)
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

                        k_res: list[ir.Value] = [a_w, t_w, last_w, *acc_w]
                        for first in range(0, chunk_sz, 32):
                            k_res = _shade_32(
                                arith.addi(rel_w, _int(first)) if first else rel_w,
                                arith.addi(cur_off_i32_f, _int(first)) if first else cur_off_i32_f,
                                k_res,
                            )
                        next_alive = k_res[0]
                        rel_next = arith.addi(rel_w, c_chunk_i32)
                        if use_aos:
                            end_rel_e = _ptx_ld_shared_i32(b_meta_f, 16)
                            has_next_e = arith.cmpi(arith.CmpIPredicate.slt, rel_next, end_rel_e)
                            if_wait = scf.IfOp(has_next_e)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                _find_blocks(arith.xori(cur_off_i32_f, c_chunk_i32), rel_next)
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
                    alive_e, t_e, last_e, *acc_e = chunk_loop.results[3 if use_aos else 2 :]
                    # A pixel that is still alive can have been blended up to the end.
                    final = arith.subi(_ptx_ld_shared_i32(b_meta_f, 16), c1_i32)
                    last_e = arith.select(alive_e, final, last_e)
                    scf.yield_([*([alive_e] if use_fwd_split else []), t_e, last_e, *acc_e])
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
        *(
            (jax.ShapeDtypeStruct((n_isects,), jnp.int32 if in_pairs else jnp.uint8),)
            if has_groups
            else ()
        ),
    )
    aliases = {n_ro: 5} if use_split else {}
    if in_pairs:
        aliases[5] = len(out_shapes) - 1
    outputs = mgpu_call(
        kernel,
        out_shape=out_shapes,
        grid=(total_tiles + (int(fwd_split_max_tasks) if use_fwd_split else 0),),
        input_output_aliases=aliases,
        scratch_types=scratch_types,
        uninit_outputs=(use_split or use_fwd_split or has_groups),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(*fwd_call_args)
    if not has_groups:
        return outputs
    *outputs, groups = outputs
    if in_pairs:
        return *outputs, groups, jnp.zeros((1,), jnp.uint8)
    return *outputs, fid_1d, groups
