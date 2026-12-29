# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused 2DGS forward rasterization kernel."""

from __future__ import annotations

import contextlib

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

from ..constants import ALPHA_THRESHOLD, FILTER_INV_SQUARE_2DGS, MAX_ALPHA, TRANSMITTANCE_THRESHOLD
from . import _rasterize_2dgs_aux as aux
from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat, inline_mgpu
from ._mlir_flow import _compare, _if, _int, _while
from ._ptx import (
    _ptx_abs,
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
    _ptx_rcp_approx,
    _ptx_st_shared_i32,
    _ptx_st_shared_v4_f32,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._rasterize_2dgs_aux import (
    _BWD_SPLIT_STRIDE,
    _FWD_CHUNK_2DGS,
    _FWD_FUSED_SOA_CHUNK_2DGS,
    _NEG_LOG2E,
    _mlir_2dgs_reaches_rect,
    _mlir_blocks_of_surfel,
    _mlir_compute_cofactors,
)
from ._splitk import _mlir_splitk_store_planes
from ._tile_blocks import _INDEX_BITS, _mlir_groups_of_blocks, _pairs_have_groups
from ._worklist import mgpu_planar_snake_2d

#: Bits of the float that a pixel has as its ``y`` once it is opaque, about 1e18, plus the slot of
#: the surfel that ended it.
_DEAD: int = 0x5D800000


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
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    compute_aux: bool = True,
    skip_median: bool = False,
    fwd_split_plan: tuple[Array, Array, Array] | None = None,
    zero_count: Array | None = None,
    fwd_split_max_tasks: int = 0,
    fwd_split_seg: int = _BWD_SPLIT_STRIDE,
) -> tuple[Array, ...]:
    """Forward rasterizer of surfels for tiles of 16 x 16 pixels, with one thread per pixel.

    Returns the features, alphas, normals, distortion and median depths, and what the backward pass
    needs: the transmittance, the sum of the weighted depths and the last step of each pixel. With
    ``split_max_ckpts``, the checkpoints follow: their number, tiles and steps, planes, and the
    first step behind the last one of each tile. With ``fwd_split_plan``, the results of the
    segments come next. With ``save_bwd_state`` and ``use_aos``, the last ones are the pairs and the
    groups of 8 x 4 pixels that they reach, a bit for each group from left to right first. If
    ``_pairs_have_groups``, these are in the pairs, and otherwise in an array of bytes.
    """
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
    if zero_count is None:  # The kernel counts its checkpoints from zero.
        zero_count = lax.optimization_barrier(jnp.zeros((1,), dtype=jnp.int32))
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
    # A warp evaluates two surfels at once, so that it waits less for the results.
    at_once = 2
    has_to = tile_order_1d is not None
    n_ro = 11 + int(has_to) + (3 if use_fwd_split else 0)
    n_alias = 1 if use_split else 0
    has_groups = save_bwd_state and use_aos and n_isects > 0
    in_pairs = has_groups and _pairs_have_groups(packed_1d.size // aos_stride)
    n_out = 8 + (4 if use_split else 0) + (2 if use_fwd_split else 0)
    n_out += int(has_groups and not in_pairs)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_alias : n_ro + n_alias + n_out]
        scratch_refs = k_args[n_ro + n_alias + n_out + int(in_pairs) :]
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
            *((_REF_WO,) if has_groups and not in_pairs else ()),
        )
        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * 6),
            _REF_RW if in_pairs else _REF_RO,
            *((_REF_RO,) * (n_ro - 7)),
            *out_arg_types,
            *((_REF_RW,) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @inline_mgpu(arg_types=arg_types, return_type=())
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
            out_ir = list(ir_args[n_ro : n_ro + n_out])
            groups_ir = fid_ir if in_pairs else out_ir.pop() if has_groups else None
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

            # 8 warps with 8 x 4 pixels, of which lanes 0 to 15 have the left half and the others
            # the right one.
            x_in_tile = arith.ori(
                arith.shli(arith.andi(warp, c1_i32), _int(3)),
                arith.ori(
                    arith.shli(arith.shrui(lane, _int(4)), _int(2)), arith.andi(lane, _int(3))
                ),
            )
            y_in_tile = arith.ori(
                arith.shli(arith.shrui(warp, c1_i32), _int(2)),
                arith.andi(arith.shrui(lane, _int(2)), _int(3)),
            )
            px_i = arith.addi(arith.shli(tx, _int(4)), x_in_tile)
            py_i = arith.addi(arith.shli(ty, _int(4)), y_in_tile)
            in_p_init = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width)),
                arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
            )
            px_f = arith.addf(arith.sitofp(f32, px_i), c05_f32)
            py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)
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
                    for i, first in enumerate((tx, ty)):  # The corner of the tile
                        corner = arith.bitcast(i32, arith.sitofp(f32, arith.shli(first, _int(4))))
                        memref_d.store(corner, s_ckpt_ir, [arith.constant(idx_ty, 8 + i)])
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

                    b_aos_f = _smem_base_u32(s_aos_ir) if use_aos else None
                    b_idx_f = _smem_base_u32(s_idx_ir)
                    b_meta_f = _smem_base_u32(s_ckpt_ir)
                    b_attr_f = _smem_base_u32(s_attr_ir) if not use_aos else None

                    def _issue_fwd_aos_chunk(buf_slot: ir.Value, rel_base: ir.Value) -> None:
                        """Start to load the next surfels, one per lane."""

                        def issue() -> None:
                            step = arith.addi(rel_base, tid_i32)

                            def index_of_surfel() -> list[ir.Value]:
                                at = arith.index_cast(idx_ty, arith.addi(_ld_meta(5), step))
                                return [memref_d.load(fid_ir, [at])]

                            is_there = _compare("slt", step, _ld_meta(6))
                            (gid,) = _if(is_there, index_of_surfel, [cm1_i32], [i32])
                            # The first of 32 surfels has the last slot, so that its bit is the
                            # highest one.
                            slot = arith.addi(
                                arith.muli(buf_slot, c_chunk_i32), arith.xori(tid_i32, _int(31))
                            )
                            _ptx_st_shared_i32(gid, _smem_addr_u32(b_idx_f, slot))

                            def copy() -> None:
                                to = _smem_addr_u32(b_aos_f, arith.muli(slot, _int(aos_stride)))
                                first = arith.muli(
                                    arith.extsi(i64, gid), arith.constant(i64, aos_stride)
                                )
                                for j in range(0, aos_stride, 4):
                                    at = arith.addi(first, arith.constant(i64, j))
                                    _ptx_cp_async_16_u32(to, packed_ir, at, 4 * j)

                            _if(_compare("sge", gid, c0_i32), copy)

                        _if(_compare("slt", tid_i32, c_chunk_i32), issue)
                        _ptx_cp_async_commit()

                    def _prepare_chunk(buf_slot: ir.Value, rel_base: ir.Value) -> None:
                        """Turn the transforms of a chunk into cofactors, its indices into blocks.

                        Each lane finds for all warps which blocks of 4 x 4 pixels the surfel that it
                        has loaded itself reaches.
                        """
                        slot = arith.addi(
                            arith.muli(buf_slot, c_chunk_i32), arith.xori(tid_i32, _int(31))
                        )
                        place = _smem_addr_u32(b_idx_f, slot)

                        def prepare() -> list[ir.Value]:
                            at = _smem_addr_u32(b_aos_f, arith.muli(slot, _int(aos_stride)))
                            *transform, mx, my, opacity = (
                                x for j in (0, 16, 32) for x in _ptx_ld_shared_v4_f32(at, j)
                            )
                            *cofactors, mx, my = _mlir_compute_cofactors(
                                *transform, mx, my, width=width, height=height
                            )
                            numbers = [*cofactors, mx, my, opacity]
                            for j in (0, 4, 8):
                                _ptx_st_shared_v4_f32(*numbers[j : j + 4], at, 4 * j)
                            if not aux._CULL_2DGS:
                                return [_int((1 << 16) - 1)]

                            def load_cofactors() -> list[ir.Value]:
                                return [
                                    x for j in (0, 16, 32) for x in _ptx_ld_shared_v4_f32(at, j)
                                ][:9]

                            corner = _ptx_ld_shared_v2_f32(b_meta_f, 32)
                            return [
                                _mlir_blocks_of_surfel(
                                    transform, (mx, my), opacity, corner, load_cofactors
                                )
                            ]

                        def replace() -> None:
                            gid = _ptx_ld_shared_i32(place)
                            is_there = _compare("sge", gid, c0_i32)
                            (blocks,) = _if(is_there, prepare, [c0_i32], [i32])
                            _ptx_st_shared_i32(blocks, place)
                            step = arith.addi(rel_base, tid_i32)

                            def save_groups() -> None:
                                assert groups_ir is not None
                                bits = _mlir_groups_of_blocks(blocks)
                                if in_pairs:
                                    # Pairs without a surfel, which have -1, reach no pixel.
                                    bits = arith.shli(bits, _int(_INDEX_BITS))
                                    bits = arith.ori(arith.maxsi(gid, c0_i32), bits)
                                else:
                                    bits = arith.trunci(ir.IntegerType.get_signless(8), bits)
                                pair = arith.index_cast(idx_ty, arith.addi(_ld_meta(5), step))
                                memref_d.store(bits, groups_ir, [pair])

                            if has_groups:
                                _if(_compare("slt", step, _ld_meta(6)), save_groups)

                        _if(_compare("slt", tid_i32, c_chunk_i32), replace)

                    def _load_fwd_soa_chunk(rel_base: ir.Value) -> None:
                        assert s_idx_ir is not None and s_attr_ir is not None
                        k_off = arith.andi(tid_i32, arith.constant(i32, chunk_sz - 1))
                        k_off_idx = arith.index_cast(idx_ty, arith.xori(k_off, _int(31)))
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
                                scf.yield_(
                                    [
                                        memref_d.load(m2d_ir, [g2]),
                                        memref_d.load(
                                            m2d_ir, [arith.addi(g2, arith.constant(idx_ty, 1))]
                                        ),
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
                                cofs = _mlir_compute_cofactors(*m_vals, width=width, height=height)
                                for j in range(11):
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

                    def _hits(slot: ir.Value) -> list[ir.Value]:
                        """Whether the surfel in a slot reaches the left and the right block."""
                        found = _ptx_ld_shared_i32(_smem_addr_u32(b_idx_f, slot))
                        if use_aos:
                            blocks = arith.shrui(found, arith.shli(warp, c1_i32))
                            return [
                                _compare("ne", arith.andi(blocks, _int(1 << k)), c0_i32)
                                for k in range(2)
                            ]

                        def test() -> list[ir.Value]:
                            at = _smem_addr_u32(b_attr_f, slot)
                            shape = [_ptx_ld_shared_f32(at, 4 * k * chunk_sz) for k in range(12)]
                            left, top = _ptx_ld_shared_v2_f32(b_meta_f, 32)
                            x = arith.addi(arith.shli(arith.andi(warp, c1_i32), _int(3)), _int(4))
                            y = arith.addi(arith.shli(arith.shrui(warp, c1_i32), _int(2)), _int(2))
                            center = (
                                arith.addf(left, arith.sitofp(f32, x)),
                                arith.addf(top, arith.sitofp(f32, y)),
                            )
                            return [
                                _mlir_2dgs_reaches_rect(shape[:9], *shape[9:], *center, 3.5, 1.5)
                                if aux._CULL_2DGS
                                else c1_i1
                            ]

                        (hit,) = _if(_compare("sge", found, c0_i32), test, [c0_i1], [i1])
                        return [hit, hit]

                    def _load_numbers(
                        base: ir.Value, slot: ir.Value, part: range
                    ) -> list[ir.Value]:
                        """Some of the numbers of a surfel: the first 12 are its shape."""
                        if not use_aos:
                            at = _smem_addr_u32(base, slot)
                            return [_ptx_ld_shared_f32(at, 4 * k * chunk_sz) for k in part]
                        at = _smem_addr_u32(base, arith.muli(slot, _int(aos_stride)))
                        fours = range(part.start, part.stop, 4)
                        numbers = [x for j in fours for x in _ptx_ld_shared_v4_f32(at, 4 * j)]
                        return numbers[: len(part)]

                    def _shade_32(
                        first_step: ir.Value, first_slot: ir.Value, state: list[ir.Value]
                    ) -> list[ir.Value]:
                        """Blend the surfels in 32 slots, the last one first."""
                        alive_bal = _ptx_vote_ballot(state[2])
                        return _if(
                            _compare("ne", alive_bal, c0_i32),
                            lambda: _shade(alive_bal, first_step, first_slot, state),
                            state,
                            pix_state_tys,
                        )

                    def _shade(
                        alive_bal: ir.Value,
                        first_step: ir.Value,
                        first_slot: ir.Value,
                        state: list[ir.Value],
                    ) -> list[ir.Value]:
                        t_0, last_0, was_alive, *sums_0 = state
                        # The surfels that reach the block of a lane, if one of its pixels lives
                        bits = c0_i32
                        lanes = (0xFFFF, -0x10000)
                        for k, hit in enumerate(_hits(arith.addi(first_slot, lane))):
                            of_block = _compare("ne", arith.andi(alive_bal, _int(lanes[k])), c0_i32)
                            found = arith.select(of_block, _ptx_vote_ballot(hit), c0_i32)
                            is_mine = _compare("sge", lane, _int(16)) if k else None
                            bits = found if is_mine is None else arith.select(is_mine, found, bits)

                        base = b_aos_f if use_aos else b_attr_f
                        stride = aos_stride if use_aos else 1
                        base = _smem_addr_u32(base, arith.muli(first_slot, _int(stride)))

                        def lives(y: ir.Value) -> ir.Value:
                            return _compare("slt", arith.bitcast(i32, y), _int(_DEAD))

                        def alpha_at(
                            shape: list[ir.Value], y: ir.Value
                        ) -> tuple[ir.Value, ir.Value]:
                            """Alpha of a surfel at the pixel, and whether it is visible."""
                            c0, c1, c2 = shape[0:3], shape[3:6], shape[6:9]
                            mx, my, opacity = shape[9:]
                            dx, dy = arith.subf(mx, px_f), arith.subf(my, y)
                            neg_dy = arith.negf(dy)
                            # In this order, two pixels of a column share the inner sum in the
                            # backward kernel, which has to find the same pixels.
                            zx, zy, zz = (
                                math_d.fma(neg_dy, c2[i], math_d.fma(dx, c1[i], c0[i]))
                                for i in range(3)
                            )
                            inv_zz = _ptx_rcp_approx(zz)
                            u, v = arith.mulf(zx, inv_zz), arith.mulf(zy, inv_zz)
                            r2 = math_d.fma(u, u, arith.mulf(v, v))
                            r2_filter = arith.mulf(
                                c_flt_inv2, math_d.fma(dy, dy, arith.mulf(dx, dx))
                            )
                            least = arith.select(_compare("OLT", r2, r2_filter), r2, r2_filter)
                            falloff = _ptx_ex2_approx(arith.mulf(c_neg_half_log2e, least))
                            alpha = arith.mulf(opacity, falloff)
                            # The ordered comparisons drop NaN.
                            alpha = arith.select(
                                _compare("OGT", alpha, c_max_alpha), c_max_alpha, alpha
                            )
                            seen = arith.andi(
                                _compare("OGT", _ptx_abs(zz), c_zz_eps),
                                _compare("OGE", alpha, c_alpha_thr),
                            )
                            return alpha, seen

                        def visit(bits: ir.Value, *old: ir.Value) -> list[ir.Value]:
                            """Blend the next surfels. All but the first one can be missing."""
                            t, y, *sums = old
                            found, k = [], c0_i32
                            for i in range(at_once):
                                is_there = _compare("ne", bits, c0_i32) if i else None
                                place = _ptx_bfind(bits)
                                k = place if is_there is None else arith.select(is_there, place, k)
                                bits = arith.xori(bits, _ptx_bit(place))
                                alpha, seen = alpha_at(_load_numbers(base, k, range(12)), y)
                                if is_there is not None:
                                    seen = arith.andi(seen, is_there)
                                found.append((k, alpha, seen))
                            dies = c0_i1
                            for i, (k, alpha, seen) in enumerate(found):
                                if i:
                                    seen = arith.andi(seen, arith.xori(dies, c1_i1))
                                numbers = _load_numbers(base, k, range(12, 15 + cdim))
                                normal, features = numbers[:3], numbers[3:]
                                depth = features[cdim - 1]
                                weight = arith.mulf(alpha, t)
                                rest = arith.subf(t, weight)
                                is_open = _compare("OGT", rest, c_trans_thr)
                                blends = arith.andi(seen, is_open)
                                dies = arith.andi(seen, arith.xori(is_open, c1_i1))
                                new = []
                                if compute_median:
                                    is_first_half = _compare("OGT", t, c05_f32)
                                    new.append(arith.select(is_first_half, depth, sums[0]))
                                if distloss:
                                    dist, awz = sums[n_med_st : n_med_st + 2]
                                    fz = arith.mulf(weight, depth)
                                    cross = arith.subf(
                                        arith.mulf(fz, arith.subf(c1_f32, t)),
                                        arith.mulf(weight, awz),
                                    )
                                    new += [math_d.fma(c2_f32, cross, dist), arith.addf(awz, fz)]
                                added = [*(normal if compute_aux else ()), *features]
                                new += [
                                    math_d.fma(weight, x, a)
                                    for x, a in zip(added, sums[len(new) :], strict=True)
                                ]
                                sums = [
                                    arith.select(blends, a, b)
                                    for a, b in zip(new, sums, strict=True)
                                ]
                                t = arith.select(blends, rest, t)
                                death = arith.bitcast(f32, arith.addi(k, _int(_DEAD)))
                                y = arith.select(dies, death, y)
                            return [bits, t, y, *sums]

                        # No collectives of the warp in the loop: each lane stops at its own death
                        # or without a further surfel.
                        y_0 = arith.select(was_alive, py_f, arith.bitcast(f32, _int(_DEAD)))
                        _, t, y, *sums = _while(
                            [i32, *([f32] * (2 + len(sums_0)))],
                            [bits, t_0, y_0, *sums_0],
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
                        return [t, arith.select(has_died, before, last_0), is_alive, *sums]

                    init_active = _ptx_bar_red_or_cta(in_p_init)
                    if use_aos:
                        _issue_fwd_aos_chunk(c0_i32, c0_i32)
                        _ptx_cp_async_wait_all()
                        _prepare_chunk(c0_i32, c0_i32)
                        gpu_d.barrier()

                    def chunk(
                        rel_w: ir.Value, buf: ir.Value, _: ir.Value, *state: ir.Value
                    ) -> list[ir.Value]:
                        """Blend 64 surfels while the next ones are loaded."""
                        next_rel = arith.addi(rel_w, c_chunk_i32)
                        has_next = _compare("slt", next_rel, _ld_meta(6))
                        next_buf = arith.xori(buf, c1_i32) if use_aos else buf
                        if use_aos:
                            _if(has_next, lambda: _issue_fwd_aos_chunk(next_buf, next_rel))
                        else:
                            _load_fwd_soa_chunk(rel_w)
                        first_slot = arith.muli(buf, c_chunk_i32) if use_aos else c0_i32
                        state = list(state)
                        for first in range(0, chunk_sz, 32):
                            state = _shade_32(
                                arith.addi(rel_w, _int(first)) if first else rel_w,
                                arith.addi(first_slot, _int(first)) if first else first_slot,
                                state,
                            )

                        def prepare_next() -> None:
                            _ptx_cp_async_wait_all()
                            _prepare_chunk(next_buf, next_rel)

                        if use_aos:
                            _if(has_next, prepare_next)
                        next_active = _ptx_bar_red_or_cta(state[2])
                        if use_split:
                            assert (
                                ckpt_cnt_ir is not None
                                and ckpt_meta_ir is not None
                                and ckpt_buf_ir is not None
                                and s_ckpt_ir is not None
                            )
                            is_boundary = _compare(
                                "eq", arith.andi(next_rel, _int(split_stride - 1)), c0_i32
                            )
                            wants = arith.andi(arith.andi(has_next, next_active), is_boundary)
                            if use_fwd_split:
                                wants = arith.andi(wants, _compare("eq", _ld_meta(4), c0_i32))
                            _mlir_splitk_store_planes(
                                wants,
                                _ld_meta(2),
                                next_rel,
                                [
                                    state[0],
                                    *state[acc_off_st:],
                                    *state[nor_off_st:acc_off_st],
                                    *(state[dl_off_st : dl_off_st + 1] if distloss else ()),
                                ],
                                ckpt_cnt_ir,
                                ckpt_meta_ir,
                                ckpt_buf_ir,
                                s_ckpt_ir,
                                tid_i32,
                                warp,
                                lane,
                                split_max_ckpts,
                                half_warp_4x4=True,
                            )
                        return [next_rel, next_buf, next_active, *state]

                    _, _, _, t_e, last_e, alive_e, *sums_e = _while(
                        [i32, i32, i1, *pix_state_tys],
                        [c0_i32, c0_i32, init_active, *init_p],
                        lambda rel, _, is_active, *__: arith.andi(
                            _compare("slt", rel, _ld_meta(6)), is_active
                        ),
                        chunk,
                    )
                    # A pixel that is still alive can have been blended up to the end.
                    final = arith.subi(_ld_meta(6), c1_i32)
                    last_e = arith.select(alive_e, final, last_e)
                    scf.yield_([t_e, last_e, alive_e, *sums_e])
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
                    lx_t = arith.andi(px_ep, _int(15))
                    ly_t = arith.andi(py_ep, _int(15))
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

    aliases = {n_ro: 8} if use_split else {}
    if in_pairs:
        aliases[6] = n_out
    outputs = mgpu_call(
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
            *(
                (jax.ShapeDtypeStruct((n_isects,), jnp.int32 if in_pairs else jnp.uint8),)
                if has_groups
                else ()
            ),
        ),
        grid=((int(fwd_split_max_tasks) + total_tiles) if use_fwd_split else total_tiles,),
        input_output_aliases=aliases,
        scratch_types=scratch_types,
        uninit_outputs=use_split or has_groups,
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
        *([zero_count] if use_split else ()),
    )
    if not has_groups:
        return outputs
    *outputs, groups = outputs
    if in_pairs:
        return *outputs, groups, jnp.zeros((1,), jnp.uint8)
    return *outputs, fid_1d, groups
