# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused 2DGS backward rasterization kernel."""

from __future__ import annotations

import contextlib
import math
import sys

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
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
)
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _emit_atomic_add_elem,
    _emit_atomic_add_v2_f32,
    _extract_splat,
    _mlir_butterfly_warp_sums,
    _mlir_splitk_dispatch_bwd,
    _mlir_splitk_load_planes,
    _ptx_abs,
    _ptx_brev,
    _ptx_clz,
    _ptx_cp_async_16_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ex2_approx,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v2_f32,
    _ptx_ld_shared_v4_f32,
    _ptx_lg2_approx,
    _ptx_rcp_approx,
    _ptx_redux_max_s32,
    _ptx_st_shared_f32,
    _ptx_st_shared_i32,
    _ptx_st_shared_v2_f32,
    _ptx_st_shared_v4_f32,
    _ptx_vote_any,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
    mgpu_call,
    mgpu_planar_snake_2d,
    mgpu_program_id,
)
from ._mlir_math import _mlir_warp_sum_f32
from ._rasterize_2dgs_aux import (
    _BWD_CHUNK_2DGS,
    _BWD_SPLIT_STRIDE,
    _CULL2D_S2_ABS,
    _CULL2D_S2_REL,
    _NEG_LOG2E,
    _mlir_2dgs_reaches_rect,
    _mlir_compute_cofactors,
)


def _get_cull_2dgs() -> bool:
    mod = sys.modules.get("splatax.pallas.rasterize_2dgs")
    return bool(getattr(mod, "_CULL_2DGS", True)) if mod is not None else True


def _backward_2dgs_pallas_fused(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    awz_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    v_dist_1d: Array,
    packed_1d: Array,
    zero_bufs: tuple[Array, ...],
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
    distloss: bool,
    absgrad: bool,
    use_aos: bool,
    aos_stride: int,
    has_normal_grad: bool = True,
    has_alpha_grad: bool = True,
    gid_slot: int | None = None,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    ckpt_has_dist: bool = False,
    ckpt_has_nor: bool = True,
    dep_split: bool = False,
    mask_sh_grad: bool = False,
) -> tuple[Array, ...]:
    """Fused MLIR 8x8 quadrant 2DGS backward with SMEM cofactors, cp.async AoS & 2-barrier flush.

    With ``dep_split`` the last feature channel's gradient goes to its own buffer (the last of
    ``zero_bufs``, one float per row) and is returned eighth; the color buffer holds the other
    ``cdim - 1`` channels.
    """
    assert not dep_split or use_aos, "dep_split reads feature values from the AoS records"
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _BWD_CHUNK_2DGS
    n_attr = 15 + cdim
    need_tf_vabg = has_alpha_grad or has_bg
    # Group 1: m2d(2), opa(1), rt(9)[, abs_den(2) if absgrad].
    # When not absgrad, g_den = g_mx + g_rt[0..2].m2 / g_my + g_rt[3..5].m2 is linear
    # and deferred to _flush_2dgs_chunk (-2 fields, -10 inner FP32 ops, -1 KB SMEM).
    defer_den = not absgrad
    dx_off = 12
    col_off = 12 if defer_den else 14
    nor_off = col_off + cdim
    n_fields = nor_off + (3 if has_normal_grad else 0)
    grad_stride = n_fields | 1
    cof_stride = 12  # 16B-aligned (3 x float4) for 2x LDS.128 + 1x LDS in k_loop
    n_grad_bufs = len(zero_sizes)
    last_isect = max(n_isects - 1, 0)
    n_vecs = aos_stride // 4
    use_split = use_aos and split_state is not None and split_max_ckpts > 0 and n_isects > 0
    n_ck_ch = 1 + cdim + (3 if ckpt_has_nor else 0) + (1 if ckpt_has_dist else 0)

    # Pack ALL scratch buffers into ONE single plgpu.SMEM to eliminate per-buffer 1 KB Mosaic
    # alignment padding (-4 KB SMEM) and cut 6 SMEM base-pointer registers down to 1!
    # AoS (or SoA attr) sits at byte offset 0.
    smem_cur = 2 * chunk_sz * aos_stride * 4 if use_aos else n_attr * chunk_sz * 4
    off_cof = smem_cur
    smem_cur += chunk_sz * cof_stride * 4
    off_grad = smem_cur
    smem_cur += 4 * chunk_sz * grad_stride * 4
    off_idx = smem_cur
    smem_cur += (2 if use_aos else 1) * chunk_sz * 4
    off_whit = smem_cur
    smem_cur += 4 * 4
    off_wmax = smem_cur
    smem_cur += 8 * 4
    off_wbg = smem_cur
    if has_bg:
        smem_cur += 4 * cdim * 4
    # Stash loop-invariant tf_vabg (2 floats/thread = 1 KB) in SMEM inside the 19 KB
    # (5 CTAs/SM on Blackwell) ceiling to keep dist=False safely <= 95 regs across variants.
    spix_cap = 19456
    off_pix = smem_cur
    use_spix_tfva = bool(need_tf_vabg and smem_cur + 2 * 128 * 4 <= spix_cap)
    if use_spix_tfva:
        smem_cur += 2 * 128 * 4
    smem_total_words = (smem_cur + 3) // 4

    # Pass ONLY live read-only buffers to keep kernel parameter & 64-bit pointer pressure minimal.
    ro_arrays: list[Array] = [off_1d, fid_1d, ft_1d, ll_1d, v_rgb_1d]
    if use_aos:
        ro_arrays.append(packed_1d)
    else:
        ro_arrays.extend((m2d_1d, rt_1d, col_1d, opa_1d, nor_1d))
    if has_bg:
        ro_arrays.append(bg_1d)
    if has_mask:
        ro_arrays.append(msk_1d)
    if has_alpha_grad:
        ro_arrays.append(v_alpha_1d)
    if has_normal_grad:
        ro_arrays.append(v_rnor_1d)
    if distloss:
        ro_arrays.extend((awz_1d, v_dist_1d))
    if use_split:
        assert split_state is not None
        out_rgb_s, out_nor_s, out_dist_s, ck_cnt_s, ck_meta_s, ck_buf_s, tile_lseg_s = split_state
        ro_arrays.extend((out_rgb_s, ck_cnt_s, ck_meta_s, ck_buf_s, tile_lseg_s))
        if has_normal_grad:
            ro_arrays.append(out_nor_s)
        if distloss:
            ro_arrays.append(out_dist_s)
    has_to = tile_order_1d is not None
    if tile_order_1d is not None:
        ro_arrays.append(tile_order_1d)
    n_ro = len(ro_arrays)
    grid_tiles = (split_max_ckpts + total_tiles) if use_split else total_tiles

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        scratch_refs = k_args[n_ro + 2 * n_grad_bufs :]
        if has_to:
            tile_global_arg = jnp.int32(0)
        else:
            raw_bid = mgpu_program_id(0)
            raw_tg = (
                jnp.maximum(raw_bid - jnp.int32(split_max_ckpts), jnp.int32(0))
                if use_split
                else raw_bid
            )
            if n_imgs == 1:
                ty_s, tx_s = mgpu_planar_snake_2d(raw_tg, th, tw, tile_width=8)
                tile_global_arg = ty_s * jnp.int32(tw) + tx_s
            else:
                ntpi_c = jnp.int32(num_tiles_per_img)
                img_s = raw_tg // ntpi_c
                ty_s, tx_s = mgpu_planar_snake_2d(raw_tg % ntpi_c, th, tw, tile_width=8)
                tile_global_arg = img_s * ntpi_c + ty_s * jnp.int32(tw) + tx_s

        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *((_REF_RW,) * n_grad_bufs),
            *((_REF_RW,) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_bwd_2dgs(ctx, *ir_args):
            del ctx
            off_ir, fid_ir, ft_ir, ll_ir, vrgb_ir = ir_args[:5]
            ri = 5
            if use_aos:
                packed_ir = ir_args[ri]
                m2d_ir = rt_ir = col_ir = opa_ir = nor_ir = None
                ri += 1
            else:
                m2d_ir, rt_ir, col_ir, opa_ir, nor_ir = ir_args[ri : ri + 5]
                packed_ir = None
                ri += 5
            bg_ir = ir_args[ri] if has_bg else None
            if has_bg:
                ri += 1
            msk_ir = ir_args[ri] if has_mask else None
            if has_mask:
                ri += 1
            va_ir = ir_args[ri] if has_alpha_grad else None
            if has_alpha_grad:
                ri += 1
            vnor_ir = ir_args[ri] if has_normal_grad else None
            if has_normal_grad:
                ri += 1
            if distloss:
                awz_ir, vdist_ir = ir_args[ri], ir_args[ri + 1]
                ri += 2
            else:
                awz_ir = vdist_ir = None
            if use_split:
                out_rgb_ro_ir, ckpt_cnt_ro_ir, ckpt_meta_ro_ir, ckpt_buf_ro_ir, tile_lseg_ro_ir = (
                    ir_args[ri : ri + 5]
                )
                ri += 5
                out_nor_ro_ir = ir_args[ri] if has_normal_grad else None
                if has_normal_grad:
                    ri += 1
                out_dist_ro_ir = ir_args[ri] if distloss else None
            else:
                out_rgb_ro_ir = out_nor_ro_ir = out_dist_ro_ir = None
                ckpt_cnt_ro_ir = ckpt_meta_ro_ir = ckpt_buf_ro_ir = tile_lseg_ro_ir = None

            to_ir = ir_args[n_ro - 1] if has_to else None
            g_out = ir_args[n_ro : n_ro + n_grad_bufs]
            g_m2d_ir, g_rt_ir, g_col_ir, g_opa_ir, g_nor_ir, g_den_ir = g_out[:6]
            g_bg_ir = g_out[6] if has_bg else None
            g_dep_ir = g_out[n_grad_bufs - 1] if dep_split else None

            smem_ir = ir_args[n_ro + n_grad_bufs]

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_i32 = arith.constant(i32, 0)
            cm1_i32 = arith.constant(i32, -1)
            _cta_ir_stack = contextlib.ExitStack()
            if use_split:
                assert (
                    ckpt_cnt_ro_ir is not None
                    and ckpt_meta_ro_ir is not None
                    and tile_lseg_ro_ir is not None
                )
                raw_bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
                cta_active, tile_global, seg_start, seg_end, ckpt_slot = _mlir_splitk_dispatch_bwd(
                    raw_bid_i32,
                    to_ir,
                    _extract_splat(ir_args[-1]),
                    ckpt_cnt_ro_ir,
                    ckpt_meta_ro_ir,
                    tile_lseg_ro_ir,
                    split_max_ckpts,
                    split_stride,
                    n_isects,
                    total_tiles,
                )
                if_act_cta = scf.IfOp(cta_active)
                _cta_ir_stack.enter_context(ir.InsertionPoint(if_act_cta.then_block))
                _cta_ir_stack.callback(scf.yield_, [])
            else:
                tile_global = (
                    memref_d.load(to_ir, [gpu_d.block_id(gpu_d.Dimension.x)])
                    if to_ir is not None
                    else _extract_splat(ir_args[-1])
                )
                seg_start = c0_i32
                seg_end = arith.constant(i32, n_isects)
                ckpt_slot = cm1_i32
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane = arith.andi(tid_i32, arith.constant(i32, 31))

            # Single 32-bit SMEM base pointer: every sub-buffer is a constant byte offset!
            b_smem = _smem_base_u32(smem_ir)
            b_aos = b_smem if use_aos else None
            b_attr = b_smem if not use_aos else None

            b_pix_t = (
                _smem_addr_u32(
                    b_smem if off_pix == 0 else arith.addi(b_smem, arith.constant(i32, off_pix)),
                    tid_i32,
                )
                if use_spix_tfva
                else None
            )

            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            c32_i32 = arith.constant(i32, chunk_sz)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            c2_f32 = arith.constant(f32, 2.0)
            c_neg_half_log2e = arith.constant(f32, float(0.5 * _NEG_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_min_oma = arith.constant(f32, float(MIN_ONE_MINUS_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_flt_inv2 = arith.constant(f32, float(FILTER_INV_SQUARE_2DGS))
            c_zz_eps = arith.constant(f32, 1e-12)

            c_ntpi = arith.constant(i32, num_tiles_per_img)
            img_id = arith.divui(tile_global, c_ntpi)
            tile_local = arith.subi(tile_global, arith.muli(img_id, c_ntpi))
            c_tw = arith.constant(i32, tw)
            ty = arith.divui(tile_local, c_tw)
            tx = arith.subi(tile_local, arith.muli(ty, c_tw))

            # Vertical 2-pixel pairing per lane so cofactor z(p=1) = z(p=0) + c2 with 3 adds.
            wx0 = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
            wy0 = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 8))
            px_i = arith.addi(
                arith.addi(arith.muli(tx, arith.constant(i32, 16)), wx0),
                arith.andi(lane, arith.constant(i32, 7)),
            )
            py0_i = arith.addi(
                arith.addi(arith.muli(ty, arith.constant(i32, 16)), wy0),
                arith.muli(arith.shrui(lane, arith.constant(i32, 3)), arith.constant(i32, 2)),
            )
            py1_i = arith.addi(py0_i, c1_i32)

            in_x = arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width))
            in0 = arith.andi(
                in_x, arith.cmpi(arith.CmpIPredicate.slt, py0_i, arith.constant(i32, height))
            )
            in1 = arith.andi(
                in_x, arith.cmpi(arith.CmpIPredicate.slt, py1_i, arith.constant(i32, height))
            )
            pix0_idx = arith.addi(
                arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                        arith.index_cast(idx_ty, py0_i),
                    ),
                    c_w_idx,
                ),
                arith.index_cast(idx_ty, px_i),
            )
            pix1_idx = arith.addi(pix0_idx, c_w_idx)
            px_f = arith.addf(arith.sitofp(f32, px_i), c05_f32)
            py0_f = arith.addf(arith.sitofp(f32, py0_i), c05_f32)

            tile_idx = arith.index_cast(idx_ty, tile_global)
            start = memref_d.load(off_ir, [tile_idx])
            seg_lo = seg_start if use_split else c0_i32
            if n_isects > 0:
                # Stash loop-invariant CTA scalars in wmax[4..7]; synchronized by the
                # warp_max/bg CTA barrier below at zero extra cost.
                if_t0_m = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0_m.then_block):
                    _ptx_st_shared_i32(start, b_smem, off_wmax + 4 * 4)
                    _ptx_st_shared_i32(seg_lo, b_smem, off_wmax + 5 * 4)
                    _ptx_st_shared_i32(
                        arith.muli(tx, arith.constant(i32, 16)), b_smem, off_wmax + 6 * 4
                    )
                    _ptx_st_shared_i32(
                        arith.muli(ty, arith.constant(i32, 16)), b_smem, off_wmax + 7 * 4
                    )
                    scf.yield_([])
            if has_mask:
                assert msk_ir is not None
                msk_raw = memref_d.load(msk_ir, [tile_idx])
                if isinstance(msk_raw.type, ir.IntegerType) and msk_raw.type.width == 1:
                    msk_ok = msk_raw
                else:
                    msk_ok = arith.cmpi(
                        arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                    )
            else:
                msk_ok = None

            pix_lasts: list[ir.Value] = []
            pix_tfs: list[ir.Value] = []
            pix_vas: list[ir.Value] = []
            pix_vns: list[list[ir.Value]] = []
            pix_vrs: list[list[ir.Value]] = []
            pix_awz: list[ir.Value] = []
            pix_vd: list[ir.Value] = []
            n_va = 1 if has_alpha_grad else 0
            n_vn = 3 if has_normal_grad else 0
            n_dl = 2 if distloss else 0
            n_f_pix = n_va + n_vn + cdim + n_dl
            pix_res_tys = [i32, f32, *([f32] * n_f_pix)]
            for in_p, pix_p in ((in0, pix0_idx), (in1, pix1_idx)):
                if_in = scf.IfOp(in_p, pix_res_tys, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    ml_p = memref_d.load(ll_ir, [pix_p])
                    tf_p = memref_d.load(ft_ir, [pix_p])
                    if has_alpha_grad:
                        assert va_ir is not None
                        va_list = [memref_d.load(va_ir, [pix_p])]
                    else:
                        va_list = []
                    if has_normal_grad:
                        assert vnor_ir is not None
                        p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                        vn_p = [
                            memref_d.load(vnor_ir, [p3]),
                            memref_d.load(vnor_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                            memref_d.load(vnor_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                        ]
                    else:
                        vn_p = []
                    base_c = pix_p if cdim == 1 else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                    vr_p = [
                        memref_d.load(
                            vrgb_ir,
                            [base_c if c == 0 else arith.addi(base_c, arith.constant(idx_ty, c))],
                        )
                        for c in range(cdim)
                    ]
                    if distloss:
                        assert awz_ir is not None and vdist_ir is not None
                        extra_dl = [
                            memref_d.load(awz_ir, [pix_p]),
                            memref_d.load(vdist_ir, [pix_p]),
                        ]
                    else:
                        extra_dl = []
                    cot_vals = [*va_list, *vn_p, *vr_p, *(extra_dl[1:2] if distloss else [])]
                    has_g_p = arith.cmpf(arith.CmpFPredicate.UNE, cot_vals[0], c0_f32)
                    for cv in cot_vals[1:]:
                        has_g_p = arith.ori(
                            has_g_p, arith.cmpf(arith.CmpFPredicate.UNE, cv, c0_f32)
                        )
                    ml_p = arith.select(has_g_p, ml_p, cm1_i32)
                    scf.yield_([ml_p, tf_p, *va_list, *vn_p, *vr_p, *extra_dl])
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([cm1_i32, c1_f32, *([c0_f32] * n_f_pix)])
                vals = list(if_in.results)
                ml_masked = (
                    arith.select(msk_ok, vals[0], cm1_i32) if msk_ok is not None else vals[0]
                )
                pix_lasts.append(ml_masked)
                pix_tfs.append(vals[1])
                ri_p = 2
                if has_alpha_grad:
                    pix_vas.append(vals[ri_p])
                    ri_p += 1
                if has_normal_grad:
                    pix_vns.append(vals[ri_p : ri_p + 3])
                    ri_p += 3
                pix_vrs.append(vals[ri_p : ri_p + cdim])
                ri_p += cdim
                if distloss:
                    pix_awz.append(vals[ri_p])
                    pix_vd.append(vals[ri_p + 1])

            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32)

            # Inline bg_dot + g_bg + warp_max reduction directly in b_smem (zero extra SMEM buffers!).
            bg_dots = [c0_f32, c0_f32]
            bg_base_i32: ir.Value | None = None
            if has_bg:
                assert bg_ir is not None and g_bg_ir is not None
                bg_base_i32 = img_id if cdim == 1 else arith.muli(img_id, arith.constant(i32, cdim))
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
                    bg_dots[0] = arith.addf(bg_dots[0], arith.mulf(bg_c, pix_vrs[0][c]))
                    bg_dots[1] = arith.addf(bg_dots[1], arith.mulf(bg_c, pix_vrs[1][c]))
                    wbg = arith.addf(
                        arith.mulf(pix_tfs[0], pix_vrs[0][c]),
                        arith.mulf(pix_tfs[1], pix_vrs[1][c]),
                    )
                    wbg = _mlir_warp_sum_f32(wbg)
                    if_l0_bg = scf.IfOp(is_l0)
                    with ir.InsertionPoint(if_l0_bg.then_block):
                        _ptx_st_shared_f32(wbg, _smem_addr_u32(b_smem, warp), off_wbg + c * 4 * 4)
                        scf.yield_([])

            if n_isects > 0:
                my_max = _ptx_redux_max_s32(arith.maxsi(pix_lasts[0], pix_lasts[1]))
                if_l0_mx = scf.IfOp(is_l0)
                with ir.InsertionPoint(if_l0_mx.then_block):
                    _ptx_st_shared_i32(my_max, _smem_addr_u32(b_smem, warp), off_wmax)
                    scf.yield_([])

            if has_bg or n_isects > 0:
                gpu_d.barrier()

            if has_bg:
                assert g_bg_ir is not None and bg_base_i32 is not None
                bg_cond = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, cdim))
                if use_split:
                    bg_cond = arith.andi(
                        bg_cond, arith.cmpi(arith.CmpIPredicate.slt, ckpt_slot, c0_i32)
                    )
                if_bg_ch = scf.IfOp(bg_cond)
                with ir.InsertionPoint(if_bg_ch.then_block):
                    ch_addr = _smem_addr_u32(b_smem, arith.shli(tid_i32, arith.constant(i32, 2)))
                    bg_sum = _ptx_ld_shared_f32(ch_addr, off_wbg)
                    for w in range(1, 4):
                        bg_sum = arith.addf(bg_sum, _ptx_ld_shared_f32(ch_addr, off_wbg + w * 4))
                    if_nz_bg = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, bg_sum, c0_f32))
                    with ir.InsertionPoint(if_nz_bg.then_block):
                        _emit_atomic_add_elem(
                            g_bg_ir, arith.addi(bg_base_i32, tid_i32), bg_sum, True
                        )
                        scf.yield_([])
                    scf.yield_([])

            block_max_last: ir.Value | None = None
            if n_isects > 0:
                block_max_last = _ptx_ld_shared_i32(b_smem, off_wmax)
                for w in range(1, 4):
                    block_max_last = arith.maxsi(
                        block_max_last, _ptx_ld_shared_i32(b_smem, off_wmax + w * 4)
                    )

            tf_vabgs: list[ir.Value] = []
            if need_tf_vabg:
                for p in range(2):
                    if has_alpha_grad and has_bg:
                        tfv = arith.mulf(pix_tfs[p], arith.subf(pix_vas[p], bg_dots[p]))
                    elif has_alpha_grad:
                        tfv = arith.mulf(pix_tfs[p], pix_vas[p])
                    else:
                        tfv = arith.negf(arith.mulf(pix_tfs[p], bg_dots[p]))
                    if use_spix_tfva:
                        assert b_pix_t is not None
                        _ptx_st_shared_f32(tfv, b_pix_t, p * 128 * 4)
                    else:
                        tf_vabgs.append(tfv)

            def _get_tfva(p: int) -> ir.Value:
                if use_spix_tfva:
                    assert b_pix_t is not None
                    return _ptx_ld_shared_f32(b_pix_t, p * 128 * 4)
                return tf_vabgs[p]

            if n_isects > 0:
                assert block_max_last is not None

                def _issue_rev_aos_chunk(buf_slot: ir.Value, b_step_v: ir.Value) -> None:
                    assert b_aos is not None and packed_ir is not None
                    start_c = _ptx_ld_shared_i32(b_smem, off_wmax + 4 * 4)
                    seg_lo_c = _ptx_ld_shared_i32(b_smem, off_wmax + 5 * 4) if use_split else c0_i32
                    buf_off = arith.muli(buf_slot, c32_i32)
                    p_step = arith.subi(b_step_v, lane)
                    g_pos = arith.addi(start_c, p_step)
                    p_valid = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, p_step, seg_lo_c),
                        arith.cmpi(arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)),
                    )
                    if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
                    with ir.InsertionPoint(if_pvalid.then_block):
                        scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                    with ir.InsertionPoint(if_pvalid.else_block):
                        scf.yield_([cm1_i32])
                    p_gid = if_pvalid.results[0]
                    s_idx_i32 = arith.addi(buf_off, lane)
                    is_w0 = arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32)
                    if_w0 = scf.IfOp(is_w0)
                    with ir.InsertionPoint(if_w0.then_block):
                        _ptx_st_shared_i32(p_gid, _smem_addr_u32(b_smem, s_idx_i32), off_idx)
                        scf.yield_([])
                    if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32))
                    with ir.InsertionPoint(if_pg.then_block):
                        s_base_u32 = _smem_addr_u32(
                            b_aos, arith.muli(s_idx_i32, arith.constant(i32, aos_stride))
                        )
                        g_base = arith.muli(
                            arith.extsi(i64, p_gid), arith.constant(i64, aos_stride)
                        )
                        w4_i32 = arith.shli(warp, arith.constant(i32, 2))
                        _ptx_cp_async_16_u32(
                            _smem_addr_u32(s_base_u32, w4_i32),
                            packed_ir,
                            arith.addi(g_base, arith.extsi(i64, w4_i32)),
                        )
                        if n_vecs > 4:
                            if_v4 = scf.IfOp(is_w0)
                            with ir.InsertionPoint(if_v4.then_block):
                                _ptx_cp_async_16_u32(
                                    s_base_u32,
                                    packed_ir,
                                    arith.addi(g_base, arith.constant(i64, 16)),
                                    16 * 4,
                                )
                                scf.yield_([])
                        scf.yield_([])
                    _ptx_cp_async_commit()

                def _compute_cof_chunk(buf_slot: ir.Value) -> None:
                    if_c = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c32_i32))
                    with ir.InsertionPoint(if_c.then_block):
                        cb_c = _smem_addr_u32(
                            b_smem, arith.muli(tid_i32, arith.constant(i32, cof_stride))
                        )
                        if use_aos:
                            assert b_aos is not None
                            slot_c = arith.addi(arith.muli(buf_slot, c32_i32), tid_i32)
                            g_c = _ptx_ld_shared_i32(_smem_addr_u32(b_smem, slot_c), off_idx)
                            if_gc = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_c, c0_i32))
                            with ir.InsertionPoint(if_gc.then_block):
                                sb_c = _smem_addr_u32(
                                    b_aos, arith.muli(slot_c, arith.constant(i32, aos_stride))
                                )
                                m22_c, mx_c, my_c, op_c = _ptx_ld_shared_v4_f32(sb_c, 32)
                                m_vals = [
                                    *_ptx_ld_shared_v4_f32(sb_c, 0),
                                    *_ptx_ld_shared_v4_f32(sb_c, 16),
                                    m22_c,
                                    mx_c,
                                    my_c,
                                ]
                                cofs = _mlir_compute_cofactors(*m_vals)
                                s2_c = arith.mulf(
                                    arith.constant(f32, float(2.0 * math.log(2.0))),
                                    _ptx_lg2_approx(
                                        arith.mulf(
                                            op_c, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
                                        )
                                    ),
                                )
                                s2_hi_c = math_d.fma(
                                    s2_c,
                                    arith.constant(f32, float(1.0 + _CULL2D_S2_REL)),
                                    arith.constant(f32, float(_CULL2D_S2_ABS)),
                                )
                                _ptx_st_shared_v4_f32(
                                    cofs[0], cofs[1], cofs[2], cofs[3], cb_c, off_cof
                                )
                                _ptx_st_shared_v4_f32(
                                    cofs[4], cofs[5], cofs[6], cofs[7], cb_c, off_cof + 16
                                )
                                _ptx_st_shared_v2_f32(cofs[8], s2_hi_c, cb_c, off_cof + 32)
                                scf.yield_([])
                        else:
                            assert b_attr is not None
                            g_c = _ptx_ld_shared_i32(_smem_addr_u32(b_smem, tid_i32), off_idx)
                            if_gc = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_c, c0_i32))
                            with ir.InsertionPoint(if_gc.then_block):
                                sa_c = _smem_addr_u32(b_attr, tid_i32)
                                m_vals = [
                                    _ptx_ld_shared_f32(sa_c, j * chunk_sz * 4) for j in range(11)
                                ]
                                op_c = _ptx_ld_shared_f32(sa_c, 11 * chunk_sz * 4)
                                cofs = _mlir_compute_cofactors(*m_vals)
                                s2_c = arith.mulf(
                                    arith.constant(f32, float(2.0 * math.log(2.0))),
                                    _ptx_lg2_approx(
                                        arith.mulf(
                                            op_c, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
                                        )
                                    ),
                                )
                                s2_hi_c = math_d.fma(
                                    s2_c,
                                    arith.constant(f32, float(1.0 + _CULL2D_S2_REL)),
                                    arith.constant(f32, float(_CULL2D_S2_ABS)),
                                )
                                _ptx_st_shared_v4_f32(
                                    cofs[0], cofs[1], cofs[2], cofs[3], cb_c, off_cof
                                )
                                _ptx_st_shared_v4_f32(
                                    cofs[4], cofs[5], cofs[6], cofs[7], cb_c, off_cof + 16
                                )
                                _ptx_st_shared_v2_f32(cofs[8], s2_hi_c, cb_c, off_cof + 32)
                                scf.yield_([])
                        scf.yield_([])

                def _flush_2dgs_chunk(cur_off_i32_v: ir.Value) -> None:
                    idx_slot = arith.addi(cur_off_i32_v, lane) if use_aos else lane
                    g_flush = _ptx_ld_shared_i32(_smem_addr_u32(b_smem, idx_slot), off_idx)
                    if_gfl = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_flush, c0_i32))
                    with ir.InsertionPoint(if_gfl.then_block):
                        bit_l = arith.shli(c1_i32, lane)
                        hs = [
                            arith.andi(_ptx_ld_shared_i32(b_smem, off_whit + w * 4), bit_l)
                            for w in range(4)
                        ]
                        any_h = arith.ori(arith.ori(hs[0], hs[1]), arith.ori(hs[2], hs[3]))
                        if_any_h = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, any_h, c0_i32))
                        with ir.InsertionPoint(if_any_h.then_block):
                            sb_fl = (
                                _smem_addr_u32(
                                    b_aos,
                                    arith.muli(idx_slot, arith.constant(i32, aos_stride)),
                                )
                                if use_aos and b_aos is not None
                                else None
                            )
                            if use_aos and gid_slot is not None:
                                assert sb_fl is not None
                                g_flush = _ptx_ld_shared_i32(sb_fl, gid_slot * 4)
                            h_bools = [
                                arith.cmpi(arith.CmpIPredicate.ne, h_w, c0_i32) for h_w in hs
                            ]
                            sg_lane = _smem_addr_u32(
                                b_smem, arith.muli(lane, arith.constant(i32, grad_stride))
                            )
                            w_stride_b = chunk_sz * grad_stride * 4

                            def _take_field(f_idx: int) -> ir.Value:
                                acc = arith.select(
                                    h_bools[0],
                                    _ptx_ld_shared_f32(sg_lane, off_grad + f_idx * 4),
                                    c0_f32,
                                )
                                for w_i in range(1, 4):
                                    wv = arith.select(
                                        h_bools[w_i],
                                        _ptx_ld_shared_f32(
                                            sg_lane, off_grad + w_i * w_stride_b + f_idx * 4
                                        ),
                                        c0_f32,
                                    )
                                    acc = arith.addf(acc, wv)
                                return acc

                            def _emit_nz(
                                t_ref: ir.Value, stride: int, offset: int, val: ir.Value
                            ) -> None:
                                if_nz = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, val, c0_f32))
                                with ir.InsertionPoint(if_nz.then_block):
                                    base_i32 = (
                                        g_flush
                                        if stride == 1
                                        else arith.muli(g_flush, arith.constant(i32, stride))
                                    )
                                    out_i32 = (
                                        base_i32
                                        if offset == 0
                                        else arith.addi(base_i32, arith.constant(i32, offset))
                                    )
                                    _emit_atomic_add_elem(t_ref, out_i32, val, True)
                                    scf.yield_([])

                            def _emit_nz_v2(t_ref: ir.Value, v0: ir.Value, v1: ir.Value) -> None:
                                if_nz2 = scf.IfOp(
                                    arith.ori(
                                        arith.cmpf(arith.CmpFPredicate.ONE, v0, c0_f32),
                                        arith.cmpf(arith.CmpFPredicate.ONE, v1, c0_f32),
                                    )
                                )
                                with ir.InsertionPoint(if_nz2.then_block):
                                    _emit_atomic_add_v2_f32(
                                        t_ref, arith.shli(g_flush, c1_i32), v0, v1
                                    )
                                    scf.yield_([])

                            def _flush_field(
                                t_ref: ir.Value, stride: int, offset: int, f_idx: int
                            ) -> None:
                                _emit_nz(t_ref, stride, offset, _take_field(f_idx))

                            if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                            with ir.InsertionPoint(if_w0.then_block):
                                gmx_f = _take_field(0)
                                gmy_f = _take_field(1)
                                _emit_nz_v2(g_m2d_ir, gmx_f, gmy_f)
                                _flush_field(g_opa_ir, 1, 0, 2)
                                if defer_den:
                                    _emit_nz_v2(g_den_ir, gmx_f, gmy_f)
                                else:
                                    _emit_nz_v2(
                                        g_den_ir, _take_field(dx_off), _take_field(dx_off + 1)
                                    )
                                scf.yield_([])

                            split_nor = (not defer_den) and has_normal_grad and cdim <= 4
                            if_w1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32))
                            with ir.InsertionPoint(if_w1.then_block):
                                if defer_den:
                                    rt06 = [_take_field(3 + m_i) for m_i in range(6)]
                                    for m_i in range(6):
                                        _emit_nz(g_rt_ir, 9, m_i, rt06[m_i])
                                    if use_aos:
                                        assert sb_fl is not None
                                        m20_f = _ptx_ld_shared_f32(sb_fl, 6 * 4)
                                        m21_f = _ptx_ld_shared_f32(sb_fl, 7 * 4)
                                        m22_f = _ptx_ld_shared_f32(sb_fl, 8 * 4)
                                    else:
                                        assert b_attr is not None
                                        sa_fl = _smem_addr_u32(b_attr, lane)
                                        m20_f = _ptx_ld_shared_f32(sa_fl, 6 * chunk_sz * 4)
                                        m21_f = _ptx_ld_shared_f32(sa_fl, 7 * chunk_sz * 4)
                                        m22_f = _ptx_ld_shared_f32(sa_fl, 8 * chunk_sz * 4)
                                    d3x = math_d.fma(
                                        rt06[2],
                                        m22_f,
                                        math_d.fma(rt06[0], m20_f, arith.mulf(rt06[1], m21_f)),
                                    )
                                    d3y = math_d.fma(
                                        rt06[5],
                                        m22_f,
                                        math_d.fma(rt06[3], m20_f, arith.mulf(rt06[4], m21_f)),
                                    )
                                    _emit_nz_v2(g_den_ir, d3x, d3y)
                                else:
                                    for m_i in range(5):
                                        _flush_field(g_rt_ir, 9, m_i, 3 + m_i)
                                scf.yield_([])

                            if_w2 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 2))
                            )
                            with ir.InsertionPoint(if_w2.then_block):
                                for m_i in range(6 if defer_den else 5, 9):
                                    _flush_field(g_rt_ir, 9, m_i, 3 + m_i)
                                if has_normal_grad:
                                    for n_i in range(1 if split_nor else 3):
                                        _flush_field(g_nor_ir, 3, n_i, nor_off + n_i)
                                scf.yield_([])

                            if_w3 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 3))
                            )
                            with ir.InsertionPoint(if_w3.then_block):
                                col_dim = cdim - 1 if dep_split else cdim
                                if col_dim % 2 == 0:
                                    g_col_base = arith.muli(g_flush, arith.constant(i32, col_dim))
                                    for c in range(0, col_dim, 2):
                                        vc0 = _take_field(col_off + c)
                                        vc1 = _take_field(col_off + c + 1)
                                        if_nzc = scf.IfOp(
                                            arith.ori(
                                                arith.cmpf(arith.CmpFPredicate.ONE, vc0, c0_f32),
                                                arith.cmpf(arith.CmpFPredicate.ONE, vc1, c0_f32),
                                            )
                                        )
                                        with ir.InsertionPoint(if_nzc.then_block):
                                            c_off = (
                                                g_col_base
                                                if c == 0
                                                else arith.addi(g_col_base, arith.constant(i32, c))
                                            )
                                            _emit_atomic_add_v2_f32(g_col_ir, c_off, vc0, vc1)
                                            scf.yield_([])
                                else:
                                    for c in range(col_dim):
                                        if mask_sh_grad and use_aos:
                                            assert sb_fl is not None
                                            val_c = _take_field(col_off + c)
                                            rgb_c = _ptx_ld_shared_f32(sb_fl, (15 + c) * 4)
                                            nz_c = arith.andi(
                                                arith.cmpf(arith.CmpFPredicate.ONE, val_c, c0_f32),
                                                arith.cmpf(arith.CmpFPredicate.OGT, rgb_c, c0_f32),
                                            )
                                            if_nzc = scf.IfOp(nz_c)
                                            with ir.InsertionPoint(if_nzc.then_block):
                                                base_c = arith.muli(
                                                    g_flush, arith.constant(i32, col_dim)
                                                )
                                                out_c = (
                                                    base_c
                                                    if c == 0
                                                    else arith.addi(base_c, arith.constant(i32, c))
                                                )
                                                _emit_atomic_add_elem(g_col_ir, out_c, val_c, True)
                                                scf.yield_([])
                                        else:
                                            _flush_field(g_col_ir, col_dim, c, col_off + c)
                                if dep_split:
                                    assert g_dep_ir is not None
                                    _flush_field(g_dep_ir, 1, 0, col_off + cdim - 1)
                                if split_nor:
                                    for n_i in range(1, 3):
                                        _flush_field(g_nor_ir, 3, n_i, nor_off + n_i)
                                scf.yield_([])
                            scf.yield_([])
                        scf.yield_([])

                # Carry: [base_step, (cur_buf if use_aos), T0, T1, bs0, bs1, *(dl)]
                # Collapses 2*(cdim + 3) color/normal back-accumulators into 2 scalar dots
                # since pix_vrs/pix_vns are loop-invariant (-12 live regs, ~3x fewer inner ops).
                n_dl_st = 6 if distloss else 0
                st_f_cnt = 4 + n_dl_st
                seg_top = (
                    arith.minsi(block_max_last, arith.subi(seg_end, c1_i32))
                    if use_split
                    else block_max_last
                )

                def _emit_bwd_loop() -> None:
                    if use_split:
                        assert out_rgb_ro_ir is not None and ckpt_buf_ro_ir is not None
                        is_int_seg = arith.cmpi(arith.CmpIPredicate.sge, ckpt_slot, c0_i32)
                        ch_want = [0, *range(1, 1 + cdim)]
                        if has_normal_grad:
                            ch_want.extend(range(1 + cdim, 4 + cdim))
                        if distloss:
                            ch_want.append(1 + cdim + (3 if ckpt_has_nor else 0))
                        wx_s = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
                        wy_s = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 8))
                        lx_loc = arith.addi(wx_s, arith.andi(lane, arith.constant(i32, 7)))
                        ly0_loc = arith.addi(
                            wy_s, arith.shli(arith.shrui(lane, arith.constant(i32, 3)), c1_i32)
                        )
                        lpix0 = arith.ori(arith.shli(ly0_loc, arith.constant(i32, 4)), lx_loc)
                        lpix1 = arith.addi(lpix0, arith.constant(i32, 16))
                        p_in_cnt = 2 + (3 if distloss else 0)
                        p_res: list[list[ir.Value]] = []
                        for p, (pix_p, lpix_p) in enumerate(((pix0_idx, lpix0), (pix1_idx, lpix1))):
                            need_ck = arith.andi(
                                is_int_seg,
                                arith.cmpi(arith.CmpIPredicate.sge, pix_lasts[p], seg_end),
                            )
                            if_cp = scf.IfOp(need_ck, [f32] * p_in_cnt, has_else=True)
                            with ir.InsertionPoint(if_cp.then_block):
                                loaded = _mlir_splitk_load_planes(
                                    ckpt_buf_ro_ir, ckpt_slot, lpix_p, n_ck_ch, ch_want
                                )
                                ck_t = loaded[0]
                                ck_acc = loaded[1 : 1 + cdim]
                                li = 1 + cdim
                                ck_nor = loaded[li : li + 3] if has_normal_grad else []
                                if has_normal_grad:
                                    li += 3
                                ck_dist = loaded[li] if distloss else c0_f32
                                base_c = (
                                    pix_p
                                    if cdim == 1
                                    else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                                )
                                bg_base_c = (
                                    arith.index_cast(
                                        idx_ty,
                                        img_id
                                        if cdim == 1
                                        else arith.muli(img_id, arith.constant(i32, cdim)),
                                    )
                                    if has_bg
                                    else arith.constant(idx_ty, 0)
                                )
                                ib_s = c0_f32
                                for c in range(cdim):
                                    out_c = memref_d.load(
                                        out_rgb_ro_ir,
                                        [
                                            base_c
                                            if c == 0
                                            else arith.addi(base_c, arith.constant(idx_ty, c))
                                        ],
                                    )
                                    if has_bg:
                                        assert bg_ir is not None
                                        bg_c = memref_d.load(
                                            bg_ir,
                                            [
                                                bg_base_c
                                                if c == 0
                                                else arith.addi(
                                                    bg_base_c, arith.constant(idx_ty, c)
                                                )
                                            ],
                                        )
                                        out_c = arith.subf(out_c, arith.mulf(pix_tfs[p], bg_c))
                                    ib_s = math_d.fma(
                                        arith.subf(out_c, ck_acc[c]), pix_vrs[p][c], ib_s
                                    )
                                if has_normal_grad:
                                    assert out_nor_ro_ir is not None
                                    p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                                    for j in range(3):
                                        on_j = memref_d.load(
                                            out_nor_ro_ir,
                                            [
                                                p3
                                                if j == 0
                                                else arith.addi(p3, arith.constant(idx_ty, j))
                                            ],
                                        )
                                        ib_s = math_d.fma(
                                            arith.subf(on_j, ck_nor[j]), pix_vns[p][j], ib_s
                                        )
                                idl: list[ir.Value] = []
                                if distloss:
                                    assert out_dist_ro_ir is not None
                                    isw = arith.subf(ck_t, pix_tfs[p])
                                    pwz = ck_acc[cdim - 1]
                                    iswz = arith.subf(pix_awz[p], pwz)
                                    pw = arith.subf(c1_f32, ck_t)
                                    cross = arith.subf(arith.mulf(pw, iswz), arith.mulf(pwz, isw))
                                    od = memref_d.load(out_dist_ro_ir, [pix_p])
                                    ibd = arith.mulf(
                                        c2_f32, arith.subf(arith.subf(od, ck_dist), cross)
                                    )
                                    idl = [isw, iswz, ibd]
                                scf.yield_([ck_t, ib_s, *idl])
                            with ir.InsertionPoint(if_cp.else_block):
                                scf.yield_([pix_tfs[p], *([c0_f32] * (p_in_cnt - 1))])
                            p_res.append(list(if_cp.results))
                        init_floats: list[ir.Value] = [
                            p_res[0][0],
                            p_res[1][0],
                            p_res[0][1],
                            p_res[1][1],
                        ]
                        if distloss:
                            init_floats.extend(
                                [
                                    p_res[0][2],
                                    p_res[1][2],
                                    p_res[0][3],
                                    p_res[1][3],
                                    p_res[0][4],
                                    p_res[1][4],
                                ]
                            )
                    else:
                        init_floats = [pix_tfs[0], pix_tfs[1], *([c0_f32] * (st_f_cnt - 2))]
                    if use_aos:
                        iter_types = [i32, i32, *([f32] * st_f_cnt)]
                        init_vals = [seg_top, c0_i32, *init_floats]
                    else:
                        iter_types = [i32, *([f32] * st_f_cnt)]
                        init_vals = [seg_top, *init_floats]
                    w_loop = scf.WhileOp(iter_types, init_vals)
                    w_before = w_loop.before.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_before):
                        seg_lo_b = (
                            _ptx_ld_shared_i32(b_smem, off_wmax + 5 * 4) if use_split else c0_i32
                        )
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.sge, w_before.arguments[0], seg_lo_b),
                            list(w_before.arguments),
                        )
                    w_after = w_loop.after.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_after):
                        base_step = w_after.arguments[0]
                        cur_buf = w_after.arguments[1] if use_aos else c0_i32
                        w_floats = list(w_after.arguments[2 if use_aos else 1 :])
                        seg_lo_w = (
                            _ptx_ld_shared_i32(b_smem, off_wmax + 5 * 4) if use_split else c0_i32
                        )

                        # 1. Stage prefetch: single _compute_cof_chunk call site at loop top
                        # (avoids LLVM tail-merging a pre-loop and end-of-loop copy across
                        # bar.sync), overlapping Warp 0 cofactors with previous flush's Warps 1..3.
                        if use_aos:
                            _compute_cof_chunk(cur_buf)
                            gpu_d.barrier()
                            next_step_0 = arith.subi(base_step, c32_i32)
                            if_issue = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.sge, next_step_0, seg_lo_w)
                            )
                            with ir.InsertionPoint(if_issue.then_block):
                                _issue_rev_aos_chunk(arith.subi(c1_i32, cur_buf), next_step_0)
                                scf.yield_([])
                        else:
                            assert (
                                b_attr is not None
                                and m2d_ir is not None
                                and rt_ir is not None
                                and col_ir is not None
                                and opa_ir is not None
                                and nor_ir is not None
                            )
                            start_w = _ptx_ld_shared_i32(b_smem, off_wmax + 4 * 4)
                            p_step = arith.subi(base_step, lane)
                            g_pos = arith.addi(start_w, p_step)
                            p_valid = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sge, p_step, c0_i32),
                                arith.cmpi(
                                    arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)
                                ),
                            )
                            if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
                            with ir.InsertionPoint(if_pvalid.then_block):
                                scf.yield_(
                                    [memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])]
                                )
                            with ir.InsertionPoint(if_pvalid.else_block):
                                scf.yield_([cm1_i32])
                            p_gid = if_pvalid.results[0]
                            p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                            p_gid_idx = arith.index_cast(idx_ty, p_gid)
                            sa_lane = _smem_addr_u32(b_attr, lane)

                            def _store_attr(row: int, val: ir.Value) -> None:
                                _ptx_st_shared_f32(val, sa_lane, row * chunk_sz * 4)

                            if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                            with ir.InsertionPoint(if_w0.then_block):
                                _ptx_st_shared_i32(p_gid, _smem_addr_u32(b_smem, lane), off_idx)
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
                                    _store_attr(j, if_ld0.results[j])
                                scf.yield_([])

                            if_w1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32))
                            with ir.InsertionPoint(if_w1.then_block):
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
                                    _store_attr(m_i, if_ld1.results[j])
                                _store_attr(11, if_ld1.results[4])
                                scf.yield_([])

                            if_w2 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 2))
                            )
                            with ir.InsertionPoint(if_w2.then_block):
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
                                _store_attr(9, if_ld2.results[0])
                                _store_attr(10, if_ld2.results[1])
                                _store_attr(12, if_ld2.results[2])
                                _store_attr(13, if_ld2.results[3])
                                _store_attr(14, if_ld2.results[4])
                                scf.yield_([])

                            if_w3 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 3))
                            )
                            with ir.InsertionPoint(if_w3.then_block):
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
                                    _store_attr(15 + c, if_ld3.results[c])
                                scf.yield_([])

                            gpu_d.barrier()
                            _compute_cof_chunk(c0_i32)
                            gpu_d.barrier()

                        # 2. Inner reverse loop using single-buffered SMEM cofactors + safe ctz bit-iteration
                        in_tys = [f32] * st_f_cnt
                        warp_max_w = _ptx_ld_shared_i32(_smem_addr_u32(b_smem, warp), off_wmax)
                        chunk_low = arith.maxsi(
                            arith.subi(base_step, arith.constant(i32, chunk_sz - 1)), seg_lo_w
                        )
                        if_active_w = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.sle, chunk_low, warp_max_w),
                            in_tys,
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_active_w.then_block):
                            # Hoist current AoS buffer base so k_loop indexes k_i32 directly.
                            cur_off_k = arith.muli(cur_buf, c32_i32) if use_aos else c0_i32
                            b_aos_c = (
                                _smem_addr_u32(
                                    b_aos,
                                    arith.muli(cur_off_k, arith.constant(i32, aos_stride)),
                                )
                                if use_aos
                                else None
                            )
                            slot_l = arith.addi(cur_off_k, lane) if use_aos else lane
                            g_l = _ptx_ld_shared_i32(_smem_addr_u32(b_smem, slot_l), off_idx)
                            step_l = arith.subi(base_step, lane)
                            in_rng_l = arith.andi(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sge, step_l, seg_lo_w),
                                    arith.cmpi(arith.CmpIPredicate.sle, step_l, warp_max_w),
                                ),
                                arith.cmpi(arith.CmpIPredicate.sge, g_l, c0_i32),
                            )
                            if _get_cull_2dgs():
                                if_cull_l = scf.IfOp(in_rng_l, [i1], has_else=True)
                                with ir.InsertionPoint(if_cull_l.then_block):
                                    cb_l = _smem_addr_u32(
                                        b_smem, arith.muli(lane, arith.constant(i32, cof_stride))
                                    )
                                    if use_aos:
                                        assert b_aos_c is not None
                                        sb_l = _smem_addr_u32(
                                            b_aos_c,
                                            arith.muli(lane, arith.constant(i32, aos_stride)),
                                        )
                                        mop_l = list(_ptx_ld_shared_v4_f32(sb_l, 32)[1:4])
                                    else:
                                        assert b_attr is not None
                                        sa_l = _smem_addr_u32(b_attr, lane)
                                        mop_l = [
                                            _ptx_ld_shared_f32(sa_l, r * chunk_sz * 4)
                                            for r in (9, 10, 11)
                                        ]
                                    c22_l, s2_hi_l = _ptx_ld_shared_v2_f32(cb_l, off_cof + 32)
                                    wx_c = arith.muli(
                                        arith.andi(warp, c1_i32), arith.constant(i32, 8)
                                    )
                                    wy_c = arith.muli(
                                        arith.shrui(warp, c1_i32), arith.constant(i32, 8)
                                    )
                                    w_cx_l = arith.sitofp(
                                        f32,
                                        arith.addi(
                                            arith.addi(
                                                _ptx_ld_shared_i32(b_smem, off_wmax + 6 * 4), wx_c
                                            ),
                                            arith.constant(i32, 4),
                                        ),
                                    )
                                    w_cy_l = arith.sitofp(
                                        f32,
                                        arith.addi(
                                            arith.addi(
                                                _ptx_ld_shared_i32(b_smem, off_wmax + 7 * 4), wy_c
                                            ),
                                            arith.constant(i32, 4),
                                        ),
                                    )
                                    scf.yield_(
                                        [
                                            _mlir_2dgs_reaches_rect(
                                                [
                                                    *_ptx_ld_shared_v4_f32(cb_l, off_cof),
                                                    *_ptx_ld_shared_v4_f32(cb_l, off_cof + 16),
                                                    c22_l,
                                                ],
                                                *mop_l,
                                                w_cx_l,
                                                w_cy_l,
                                                3.5,
                                                3.5,
                                                s2_hi=s2_hi_l,
                                            )
                                        ]
                                    )
                                with ir.InsertionPoint(if_cull_l.else_block):
                                    scf.yield_([c0_i1])
                                rem0 = _ptx_vote_ballot(if_cull_l.results[0])
                            else:
                                rem0 = _ptx_vote_ballot(in_rng_l)
                            k_tys = [i32, i32, *in_tys]
                            k_loop = scf.WhileOp(k_tys, [rem0, c0_i32, *w_floats])
                            k_before = k_loop.before.blocks.append(*k_tys)
                            with ir.InsertionPoint(k_before):
                                scf.condition(
                                    arith.cmpi(
                                        arith.CmpIPredicate.ne, k_before.arguments[0], c0_i32
                                    ),
                                    list(k_before.arguments),
                                )
                            k_after = k_loop.after.blocks.append(*k_tys)
                            with ir.InsertionPoint(k_after):
                                rem_v = k_after.arguments[0]
                                w_hm = k_after.arguments[1]
                                k_st = list(k_after.arguments[2:])
                                bit_k = arith.andi(rem_v, arith.subi(c0_i32, rem_v))
                                k_i32 = _ptx_clz(_ptx_brev(rem_v))
                                next_rem = arith.andi(rem_v, arith.subi(rem_v, c1_i32))
                                step_k = arith.subi(base_step, k_i32)
                                # Factored per-lane outputs:
                                # [any_p, any_u3d, *state, g_mx, g_my, g_opa,
                                #  *(abs_dx2d, abs_dy2d), v_z0(3), v_z1(3), fac0, fac1, *(dz_acc)]
                                n_fac_f = 11 + (2 if absgrad else 0) + (1 if distloss else 0)
                                pair_tys = [i1, i1, *in_tys, *([f32] * n_fac_f)]
                                my_pmax = arith.maxsi(pix_lasts[0], pix_lasts[1])
                                if_pair = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sle, step_k, my_pmax),
                                    pair_tys,
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_pair.then_block):
                                    if use_aos:
                                        assert b_aos_c is not None
                                        sb_k = _smem_addr_u32(
                                            b_aos_c,
                                            arith.muli(k_i32, arith.constant(i32, aos_stride)),
                                        )

                                        def _ld_attr(row: int) -> ir.Value:
                                            return _ptx_ld_shared_f32(sb_k, row * 4)
                                    else:
                                        assert b_attr is not None
                                        sa_k = _smem_addr_u32(b_attr, k_i32)

                                        def _ld_attr(row: int) -> ir.Value:
                                            return _ptx_ld_shared_f32(sa_k, row * chunk_sz * 4)

                                    t_pair = [k_st[0], k_st[1]]
                                    bs_pair = [k_st[2], k_st[3]]
                                    if distloss:
                                        sw_pair = [k_st[4], k_st[5]]
                                        swz_pair = [k_st[6], k_st[7]]
                                        bd_pair = [k_st[8], k_st[9]]
                                    else:
                                        sw_pair = [c0_f32, c0_f32]
                                        swz_pair = [c0_f32, c0_f32]
                                        bd_pair = [c0_f32, c0_f32]

                                    if use_aos:
                                        _, mx, my, op = _ptx_ld_shared_v4_f32(sb_k, 32)
                                    else:
                                        mx, my, op = _ld_attr(9), _ld_attr(10), _ld_attr(11)
                                    dx = arith.subf(mx, px_f)
                                    dx2 = arith.mulf(dx, dx)
                                    dy0 = arith.subf(my, py0_f)

                                    cb_k = _smem_addr_u32(
                                        b_smem, arith.muli(k_i32, arith.constant(i32, cof_stride))
                                    )
                                    neg_dy0 = arith.negf(dy0)
                                    c00, c01, c02, c10 = _ptx_ld_shared_v4_f32(cb_k, off_cof)
                                    c11, c12, c20, c21 = _ptx_ld_shared_v4_f32(cb_k, off_cof + 16)
                                    c22 = _ptx_ld_shared_f32(cb_k, off_cof + 32)
                                    zx0 = math_d.fma(dx, c10, math_d.fma(neg_dy0, c20, c00))
                                    zy0 = math_d.fma(dx, c11, math_d.fma(neg_dy0, c21, c01))
                                    zz0 = math_d.fma(dx, c12, math_d.fma(neg_dy0, c22, c02))
                                    z_ps = (
                                        (zx0, zy0, zz0),
                                        (
                                            arith.addf(zx0, c20),
                                            arith.addf(zy0, c21),
                                            arith.addf(zz0, c22),
                                        ),
                                    )

                                    n_pfac = 7 + (1 if distloss else 0)
                                    pix_state_tys = [
                                        i1,
                                        i1,
                                        f32,
                                        f32,
                                        *([f32] * ((3 if distloss else 0) + n_pfac)),
                                    ]

                                    any_p = c0_i1
                                    any_u3d = c0_i1
                                    g_mx_acc = c0_f32
                                    g_my_acc = c0_f32
                                    g_op_acc = c0_f32
                                    abs_dx2d = c0_f32
                                    abs_dy2d = c0_f32
                                    dz_acc = c0_f32
                                    v_zs: list[list[ir.Value]] = []
                                    facs: list[ir.Value] = []

                                    for p in range(2):
                                        cur_t = t_pair[p]
                                        cur_bs = bs_pair[p]
                                        cur_sw, cur_swz, cur_bd = (
                                            sw_pair[p],
                                            swz_pair[p],
                                            bd_pair[p],
                                        )
                                        zx, zy, zz = z_ps[p]
                                        dy = dy0 if p == 0 else arith.subf(dy0, c1_f32)
                                        zz_ok = arith.cmpf(
                                            arith.CmpFPredicate.OGT, _ptx_abs(zz), c_zz_eps
                                        )
                                        inv_zz = _ptx_rcp_approx(arith.select(zz_ok, zz, c1_f32))
                                        u = arith.mulf(zx, inv_zz)
                                        v = arith.mulf(zy, inv_zz)
                                        gw_3d = math_d.fma(u, u, arith.mulf(v, v))
                                        gw_2d = arith.mulf(c_flt_inv2, math_d.fma(dy, dy, dx2))
                                        use_3d = arith.cmpf(arith.CmpFPredicate.OLE, gw_3d, gw_2d)
                                        gw_sel = arith.select(use_3d, gw_3d, gw_2d)
                                        vis = _ptx_ex2_approx(arith.mulf(c_neg_half_log2e, gw_sel))
                                        raw_a = arith.mulf(op, vis)
                                        alpha = arith.minnumf(raw_a, c_max_alpha)
                                        hit_p = arith.andi(
                                            arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.sle,
                                                    step_k,
                                                    pix_lasts[p],
                                                ),
                                                zz_ok,
                                            ),
                                            arith.andi(
                                                arith.cmpf(arith.CmpFPredicate.OGE, gw_sel, c0_f32),
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGE, alpha, c_alpha_thr
                                                ),
                                            ),
                                        )
                                        if_hit = scf.IfOp(hit_p, pix_state_tys, has_else=True)
                                        with ir.InsertionPoint(if_hit.then_block):
                                            one_m_a = arith.subf(c1_f32, alpha)
                                            denom = arith.maxnumf(c_min_oma, one_m_a)
                                            ra = _ptx_rcp_approx(denom)
                                            t_b = arith.mulf(cur_t, ra)
                                            fac = arith.mulf(alpha, t_b)
                                            if use_aos:
                                                n0_v, n1_v, n2_v, c0_v = _ptx_ld_shared_v4_f32(
                                                    sb_k, 48
                                                )
                                                if cdim == 1:
                                                    col_vals = [c0_v]
                                                else:
                                                    c1_v, c2_v, c3_v, _ = _ptx_ld_shared_v4_f32(
                                                        sb_k, 64
                                                    )
                                                    col_vals = [c0_v, c1_v, c2_v, c3_v][:cdim]
                                                nor_vals = (n0_v, n1_v, n2_v)
                                            else:
                                                col_vals = [_ld_attr(15 + c) for c in range(cdim)]
                                                nor_vals = (
                                                    (_ld_attr(12), _ld_attr(13), _ld_attr(14))
                                                    if has_normal_grad
                                                    else ()
                                                )
                                            d_dot = c0_f32
                                            for c in range(cdim):
                                                d_dot = math_d.fma(
                                                    col_vals[c], pix_vrs[p][c], d_dot
                                                )
                                            if has_normal_grad:
                                                for j in range(3):
                                                    d_dot = math_d.fma(
                                                        nor_vals[j], pix_vns[p][j], d_dot
                                                    )
                                            z_g = col_vals[cdim - 1] if distloss else c0_f32
                                            va_base = (
                                                arith.mulf(arith.subf(_get_tfva(p), cur_bs), ra)
                                                if need_tf_vabg
                                                else arith.negf(arith.mulf(cur_bs, ra))
                                            )
                                            va_t = math_d.fma(t_b, d_dot, va_base)
                                            bs_new = math_d.fma(d_dot, fac, cur_bs)

                                            if distloss:
                                                awz_p = pix_awz[p]
                                                vd_p = pix_vd[p]
                                                pref_w = arith.subf(c1_f32, t_b)
                                                pref_wz = arith.subf(
                                                    arith.subf(awz_p, cur_swz),
                                                    arith.mulf(fac, z_g),
                                                )
                                                dD_dw = arith.mulf(
                                                    c2_f32,
                                                    arith.subf(
                                                        arith.addf(
                                                            arith.subf(
                                                                arith.mulf(z_g, pref_w),
                                                                pref_wz,
                                                            ),
                                                            cur_swz,
                                                        ),
                                                        arith.mulf(z_g, cur_sw),
                                                    ),
                                                )
                                                dD_dz = arith.mulf(
                                                    c2_f32,
                                                    arith.mulf(fac, arith.subf(pref_w, cur_sw)),
                                                )
                                                va_t = math_d.fma(
                                                    vd_p,
                                                    arith.subf(
                                                        arith.mulf(t_b, dD_dw),
                                                        arith.mulf(ra, cur_bd),
                                                    ),
                                                    va_t,
                                                )
                                                dz_out = [arith.mulf(vd_p, dD_dz)]
                                                dl_new = [
                                                    arith.addf(cur_sw, fac),
                                                    math_d.fma(fac, z_g, cur_swz),
                                                    math_d.fma(fac, dD_dw, cur_bd),
                                                ]
                                            else:
                                                dz_out = []
                                                dl_new = []

                                            unclamped = arith.cmpf(
                                                arith.CmpFPredicate.OLE, raw_a, c_max_alpha
                                            )
                                            va_m = arith.select(unclamped, va_t, c0_f32)
                                            gop_p = arith.mulf(vis, va_m)
                                            v_sigma = arith.negf(arith.mulf(raw_a, va_m))
                                            u3d_p = arith.andi(unclamped, use_3d)
                                            if_u3d = scf.IfOp(u3d_p, [f32] * 5, has_else=True)
                                            with ir.InsertionPoint(if_u3d.then_block):
                                                v_u = arith.mulf(v_sigma, u)
                                                v_v = arith.mulf(v_sigma, v)
                                                scf.yield_(
                                                    [
                                                        c0_f32,
                                                        c0_f32,
                                                        arith.mulf(v_u, inv_zz),
                                                        arith.mulf(v_v, inv_zz),
                                                        arith.mulf(
                                                            arith.negf(
                                                                math_d.fma(
                                                                    v_u, u, arith.mulf(v_v, v)
                                                                )
                                                            ),
                                                            inv_zz,
                                                        ),
                                                    ]
                                                )
                                            with ir.InsertionPoint(if_u3d.else_block):
                                                vs_flt = arith.mulf(v_sigma, c_flt_inv2)
                                                scf.yield_(
                                                    [
                                                        arith.mulf(vs_flt, dx),
                                                        arith.mulf(vs_flt, dy),
                                                        c0_f32,
                                                        c0_f32,
                                                        c0_f32,
                                                    ]
                                                )
                                            u3r = list(if_u3d.results)
                                            scf.yield_(
                                                [
                                                    c1_i1,
                                                    u3d_p,
                                                    t_b,
                                                    bs_new,
                                                    *dl_new,
                                                    u3r[0],
                                                    u3r[1],
                                                    gop_p,
                                                    u3r[2],
                                                    u3r[3],
                                                    u3r[4],
                                                    fac,
                                                    *dz_out,
                                                ]
                                            )
                                        with ir.InsertionPoint(if_hit.else_block):
                                            dl_v = [cur_sw, cur_swz, cur_bd] if distloss else []
                                            scf.yield_(
                                                [
                                                    c0_i1,
                                                    c0_i1,
                                                    cur_t,
                                                    cur_bs,
                                                    *dl_v,
                                                    *([c0_f32] * n_pfac),
                                                ]
                                            )
                                        pr = list(if_hit.results)
                                        any_p = pr[0] if p == 0 else arith.ori(any_p, pr[0])
                                        any_u3d = pr[1] if p == 0 else arith.ori(any_u3d, pr[1])
                                        t_pair[p] = pr[2]
                                        bs_pair[p] = pr[3]
                                        ri_p = 4
                                        if distloss:
                                            sw_pair[p] = pr[ri_p]
                                            swz_pair[p] = pr[ri_p + 1]
                                            bd_pair[p] = pr[ri_p + 2]
                                            ri_p += 3
                                        pmx_r, pmy_r, gop_r = pr[ri_p], pr[ri_p + 1], pr[ri_p + 2]
                                        g_mx_acc = pmx_r if p == 0 else arith.addf(g_mx_acc, pmx_r)
                                        g_my_acc = pmy_r if p == 0 else arith.addf(g_my_acc, pmy_r)
                                        g_op_acc = gop_r if p == 0 else arith.addf(g_op_acc, gop_r)
                                        if absgrad:
                                            ax_r = _ptx_abs(pmx_r)
                                            ay_r = _ptx_abs(pmy_r)
                                            abs_dx2d = (
                                                ax_r if p == 0 else arith.addf(abs_dx2d, ax_r)
                                            )
                                            abs_dy2d = (
                                                ay_r if p == 0 else arith.addf(abs_dy2d, ay_r)
                                            )
                                        v_zs.append(pr[ri_p + 3 : ri_p + 6])
                                        facs.append(pr[ri_p + 6])
                                        if distloss:
                                            dz_r = pr[ri_p + 7]
                                            dz_acc = dz_r if p == 0 else arith.addf(dz_acc, dz_r)

                                    dl_out = (
                                        [
                                            sw_pair[0],
                                            sw_pair[1],
                                            swz_pair[0],
                                            swz_pair[1],
                                            bd_pair[0],
                                            bd_pair[1],
                                        ]
                                        if distloss
                                        else []
                                    )
                                    scf.yield_(
                                        [
                                            any_p,
                                            any_u3d,
                                            t_pair[0],
                                            t_pair[1],
                                            bs_pair[0],
                                            bs_pair[1],
                                            *dl_out,
                                            g_mx_acc,
                                            g_my_acc,
                                            g_op_acc,
                                            *([abs_dx2d, abs_dy2d] if absgrad else []),
                                            *v_zs[0],
                                            *v_zs[1],
                                            facs[0],
                                            facs[1],
                                            *([dz_acc] if distloss else []),
                                        ]
                                    )
                                with ir.InsertionPoint(if_pair.else_block):
                                    scf.yield_([c0_i1, c0_i1, *k_st, *([c0_f32] * n_fac_f)])

                                p_out = list(if_pair.results)
                                any_p_w = p_out[0]
                                any_u3d_w = p_out[1]
                                k_st_out = p_out[2 : 2 + st_f_cnt]
                                f_off = 2 + st_f_cnt
                                g_mx_w, g_my_w, g_op_w = (
                                    p_out[f_off],
                                    p_out[f_off + 1],
                                    p_out[f_off + 2],
                                )
                                f_off += 3
                                if absgrad:
                                    abs_dx_w, abs_dy_w = p_out[f_off], p_out[f_off + 1]
                                    f_off += 2
                                else:
                                    abs_dx_w = abs_dy_w = c0_f32
                                vz0_w = p_out[f_off : f_off + 3]
                                vz1_w = p_out[f_off + 3 : f_off + 6]
                                fac0_w, fac1_w = p_out[f_off + 6], p_out[f_off + 7]
                                dz_w = p_out[f_off + 8] if distloss else c0_f32

                                warp_any = _ptx_vote_any(any_p_w)
                                if_wh = scf.IfOp(warp_any)
                                with ir.InsertionPoint(if_wh.then_block):
                                    wk_i32 = arith.addi(
                                        arith.muli(warp, arith.constant(i32, chunk_sz)), k_i32
                                    )
                                    row_u32 = _smem_addr_u32(
                                        b_smem,
                                        arith.muli(wk_i32, arith.constant(i32, grad_stride)),
                                        2,
                                    )

                                    def _reduce_store_group(
                                        vals_g: list[ir.Value], g_off: int
                                    ) -> None:
                                        final_v, shift_out = _mlir_butterfly_warp_sums(vals_g, lane)
                                        f_local = arith.shrui(lane, arith.constant(i32, shift_out))
                                        low_m = arith.constant(i32, (1 << shift_out) - 1)
                                        do_st = arith.andi(
                                            arith.cmpi(
                                                arith.CmpIPredicate.eq,
                                                arith.andi(lane, low_m),
                                                c0_i32,
                                            ),
                                            arith.cmpi(
                                                arith.CmpIPredicate.slt,
                                                f_local,
                                                arith.constant(i32, len(vals_g)),
                                            ),
                                        )
                                        if_st = scf.IfOp(do_st)
                                        with ir.InsertionPoint(if_st.then_block):
                                            _ptx_st_shared_f32(
                                                final_v,
                                                _smem_addr_u32(row_u32, f_local, 2),
                                                byte_off=off_grad + g_off * 4,
                                            )
                                            scf.yield_([])

                                    # Group 1: compute 3D ray_transform (+ absgrad den) ONCE inside warp_any.
                                    n_rt_res = 9 if defer_den else 11
                                    if_3d = scf.IfOp(any_u3d_w, [f32] * n_rt_res, has_else=True)
                                    with ir.InsertionPoint(if_3d.then_block):
                                        if use_aos:
                                            assert b_aos_c is not None
                                            sb_r = _smem_addr_u32(
                                                b_aos_c,
                                                arith.muli(k_i32, arith.constant(i32, aos_stride)),
                                            )
                                            m11, m12, m20, m21 = _ptx_ld_shared_v4_f32(sb_r, 16)
                                            m10 = _ptx_ld_shared_f32(sb_r, 12)
                                            m22 = _ptx_ld_shared_f32(sb_r, 32)
                                        else:
                                            assert b_attr is not None
                                            sa_r = _smem_addr_u32(b_attr, k_i32)

                                            def _ld_m(row: int) -> ir.Value:
                                                return _ptx_ld_shared_f32(sa_r, row * chunk_sz * 4)

                                            m10, m11, m12 = _ld_m(3), _ld_m(4), _ld_m(5)
                                            m20, m21, m22 = _ld_m(6), _ld_m(7), _ld_m(8)

                                        hv0_0 = math_d.fma(py0_f, m20, arith.negf(m10))
                                        hv1_0 = math_d.fma(py0_f, m21, arith.negf(m11))
                                        hv2_0 = math_d.fma(py0_f, m22, arith.negf(m12))
                                        if absgrad:
                                            vhu0_0 = math_d.fma(
                                                hv1_0,
                                                vz0_w[2],
                                                arith.negf(arith.mulf(hv2_0, vz0_w[1])),
                                            )
                                            vhu1_0 = math_d.fma(
                                                hv2_0,
                                                vz0_w[0],
                                                arith.negf(arith.mulf(hv0_0, vz0_w[2])),
                                            )
                                            vhu2_0 = math_d.fma(
                                                hv0_0,
                                                vz0_w[1],
                                                arith.negf(arith.mulf(hv1_0, vz0_w[0])),
                                            )
                                            hv0_1 = arith.addf(hv0_0, m20)
                                            hv1_1 = arith.addf(hv1_0, m21)
                                            hv2_1 = arith.addf(hv2_0, m22)
                                            vhu0_1 = math_d.fma(
                                                hv1_1,
                                                vz1_w[2],
                                                arith.negf(arith.mulf(hv2_1, vz1_w[1])),
                                            )
                                            vhu1_1 = math_d.fma(
                                                hv2_1,
                                                vz1_w[0],
                                                arith.negf(arith.mulf(hv0_1, vz1_w[2])),
                                            )
                                            vhu2_1 = math_d.fma(
                                                hv0_1,
                                                vz1_w[1],
                                                arith.negf(arith.mulf(hv1_1, vz1_w[0])),
                                            )
                                            vpx0 = math_d.fma(
                                                vhu2_0,
                                                m22,
                                                math_d.fma(vhu0_0, m20, arith.mulf(vhu1_0, m21)),
                                            )
                                            vpx1 = math_d.fma(
                                                vhu2_1,
                                                m22,
                                                math_d.fma(vhu0_1, m20, arith.mulf(vhu1_1, m21)),
                                            )
                                            adx_3d = arith.addf(_ptx_abs(vpx0), _ptx_abs(vpx1))
                                            vhu0_s = arith.addf(vhu0_0, vhu0_1)
                                            vhu1_s = arith.addf(vhu1_0, vhu1_1)
                                            vhu2_s = arith.addf(vhu2_0, vhu2_1)
                                            if use_aos:
                                                m00_k, m01_k, m02_k, _ = _ptx_ld_shared_v4_f32(
                                                    sb_r, 0
                                                )
                                            else:
                                                m00_k, m01_k, m02_k = (
                                                    _ld_m(0),
                                                    _ld_m(1),
                                                    _ld_m(2),
                                                )
                                            hu0 = math_d.fma(px_f, m20, arith.negf(m00_k))
                                            hu1 = math_d.fma(px_f, m21, arith.negf(m01_k))
                                            hu2 = math_d.fma(px_f, m22, arith.negf(m02_k))
                                            vhv0_0 = math_d.fma(
                                                vz0_w[1], hu2, arith.negf(arith.mulf(vz0_w[2], hu1))
                                            )
                                            vhv1_0 = math_d.fma(
                                                vz0_w[2], hu0, arith.negf(arith.mulf(vz0_w[0], hu2))
                                            )
                                            vhv2_0 = math_d.fma(
                                                vz0_w[0], hu1, arith.negf(arith.mulf(vz0_w[1], hu0))
                                            )
                                            vhv0_1 = math_d.fma(
                                                vz1_w[1], hu2, arith.negf(arith.mulf(vz1_w[2], hu1))
                                            )
                                            vhv1_1 = math_d.fma(
                                                vz1_w[2], hu0, arith.negf(arith.mulf(vz1_w[0], hu2))
                                            )
                                            vhv2_1 = math_d.fma(
                                                vz1_w[0], hu1, arith.negf(arith.mulf(vz1_w[1], hu0))
                                            )
                                            vpy0 = math_d.fma(
                                                vhv2_0,
                                                m22,
                                                math_d.fma(vhv0_0, m20, arith.mulf(vhv1_0, m21)),
                                            )
                                            vpy1 = math_d.fma(
                                                vhv2_1,
                                                m22,
                                                math_d.fma(vhv0_1, m20, arith.mulf(vhv1_1, m21)),
                                            )
                                            ady_3d = arith.addf(_ptx_abs(vpy0), _ptx_abs(vpy1))
                                            vhv0_s = arith.addf(vhv0_0, vhv0_1)
                                            vhv1_s = arith.addf(vhv1_0, vhv1_1)
                                            vhv2_s = arith.addf(vhv2_0, vhv2_1)
                                            d_abs_out = [adx_3d, ady_3d]
                                        else:
                                            # Sequence hv -> v_hu_s first so hv0..2 die before hu,
                                            # then compute each (vhv_s, vhv_1, grt[6+j]) sequentially
                                            # so vhv_1 dies immediately (-5 peak regs!).
                                            vzx_s = arith.addf(vz0_w[0], vz1_w[0])
                                            vzy_s = arith.addf(vz0_w[1], vz1_w[1])
                                            vzz_s = arith.addf(vz0_w[2], vz1_w[2])
                                            vhu0_s = math_d.fma(
                                                hv1_0,
                                                vzz_s,
                                                math_d.fma(
                                                    arith.negf(hv2_0),
                                                    vzy_s,
                                                    math_d.fma(
                                                        m21,
                                                        vz1_w[2],
                                                        arith.negf(arith.mulf(m22, vz1_w[1])),
                                                    ),
                                                ),
                                            )
                                            vhu1_s = math_d.fma(
                                                hv2_0,
                                                vzx_s,
                                                math_d.fma(
                                                    arith.negf(hv0_0),
                                                    vzz_s,
                                                    math_d.fma(
                                                        m22,
                                                        vz1_w[0],
                                                        arith.negf(arith.mulf(m20, vz1_w[2])),
                                                    ),
                                                ),
                                            )
                                            vhu2_s = math_d.fma(
                                                hv0_0,
                                                vzy_s,
                                                math_d.fma(
                                                    arith.negf(hv1_0),
                                                    vzx_s,
                                                    math_d.fma(
                                                        m20,
                                                        vz1_w[1],
                                                        arith.negf(arith.mulf(m21, vz1_w[0])),
                                                    ),
                                                ),
                                            )
                                            if use_aos:
                                                m00_k, m01_k, m02_k, _ = _ptx_ld_shared_v4_f32(
                                                    sb_r, 0
                                                )
                                            else:
                                                m00_k, m01_k, m02_k = (
                                                    _ld_m(0),
                                                    _ld_m(1),
                                                    _ld_m(2),
                                                )
                                            hu0 = math_d.fma(px_f, m20, arith.negf(m00_k))
                                            hu1 = math_d.fma(px_f, m21, arith.negf(m01_k))
                                            hu2 = math_d.fma(px_f, m22, arith.negf(m02_k))
                                            vhv0_s = math_d.fma(
                                                vzy_s, hu2, arith.negf(arith.mulf(vzz_s, hu1))
                                            )
                                            grt6 = math_d.fma(
                                                px_f,
                                                vhu0_s,
                                                math_d.fma(
                                                    py0_f,
                                                    vhv0_s,
                                                    math_d.fma(
                                                        vz1_w[1],
                                                        hu2,
                                                        arith.negf(arith.mulf(vz1_w[2], hu1)),
                                                    ),
                                                ),
                                            )
                                            vhv1_s = math_d.fma(
                                                vzz_s, hu0, arith.negf(arith.mulf(vzx_s, hu2))
                                            )
                                            grt7 = math_d.fma(
                                                px_f,
                                                vhu1_s,
                                                math_d.fma(
                                                    py0_f,
                                                    vhv1_s,
                                                    math_d.fma(
                                                        vz1_w[2],
                                                        hu0,
                                                        arith.negf(arith.mulf(vz1_w[0], hu2)),
                                                    ),
                                                ),
                                            )
                                            vhv2_s = math_d.fma(
                                                vzx_s, hu1, arith.negf(arith.mulf(vzy_s, hu0))
                                            )
                                            grt8 = math_d.fma(
                                                px_f,
                                                vhu2_s,
                                                math_d.fma(
                                                    py0_f,
                                                    vhv2_s,
                                                    math_d.fma(
                                                        vz1_w[0],
                                                        hu1,
                                                        arith.negf(arith.mulf(vz1_w[1], hu0)),
                                                    ),
                                                ),
                                            )
                                            scf.yield_(
                                                [
                                                    arith.negf(vhu0_s),
                                                    arith.negf(vhu1_s),
                                                    arith.negf(vhu2_s),
                                                    arith.negf(vhv0_s),
                                                    arith.negf(vhv1_s),
                                                    arith.negf(vhv2_s),
                                                    grt6,
                                                    grt7,
                                                    grt8,
                                                ]
                                            )
                                        if absgrad:
                                            scf.yield_(
                                                [
                                                    arith.negf(vhu0_s),
                                                    arith.negf(vhu1_s),
                                                    arith.negf(vhu2_s),
                                                    arith.negf(vhv0_s),
                                                    arith.negf(vhv1_s),
                                                    arith.negf(vhv2_s),
                                                    math_d.fma(
                                                        px_f,
                                                        vhu0_s,
                                                        math_d.fma(py0_f, vhv0_s, vhv0_1),
                                                    ),
                                                    math_d.fma(
                                                        px_f,
                                                        vhu1_s,
                                                        math_d.fma(py0_f, vhv1_s, vhv1_1),
                                                    ),
                                                    math_d.fma(
                                                        px_f,
                                                        vhu2_s,
                                                        math_d.fma(py0_f, vhv2_s, vhv2_1),
                                                    ),
                                                    *d_abs_out,
                                                ]
                                            )
                                    with ir.InsertionPoint(if_3d.else_block):
                                        scf.yield_([c0_f32] * n_rt_res)
                                    rt_r = list(if_3d.results)
                                    if defer_den:
                                        grp1 = [g_mx_w, g_my_w, g_op_w, *rt_r[:9]]
                                    else:
                                        grp1 = [
                                            g_mx_w,
                                            g_my_w,
                                            g_op_w,
                                            *rt_r[:9],
                                            arith.addf(abs_dx_w, rt_r[9]),
                                            arith.addf(abs_dy_w, rt_r[10]),
                                        ]
                                    _reduce_store_group(grp1, 0)

                                    # Group 2: materialize col & normal grads ONLY on hitting lanes!
                                    n_g2 = cdim + (3 if has_normal_grad else 0)
                                    if_g2 = scf.IfOp(any_p_w, [f32] * n_g2, has_else=True)
                                    with ir.InsertionPoint(if_g2.then_block):
                                        g2_v: list[ir.Value] = []
                                        for c in range(cdim):
                                            gc_v = math_d.fma(
                                                fac0_w,
                                                pix_vrs[0][c],
                                                arith.mulf(fac1_w, pix_vrs[1][c]),
                                            )
                                            if distloss and c == cdim - 1:
                                                gc_v = arith.addf(gc_v, dz_w)
                                            g2_v.append(gc_v)
                                        if has_normal_grad:
                                            for j in range(3):
                                                g2_v.append(
                                                    math_d.fma(
                                                        fac0_w,
                                                        pix_vns[0][j],
                                                        arith.mulf(fac1_w, pix_vns[1][j]),
                                                    )
                                                )
                                        scf.yield_(g2_v)
                                    with ir.InsertionPoint(if_g2.else_block):
                                        scf.yield_([c0_f32] * n_g2)
                                    grp2_all = list(if_g2.results)
                                    for g2_off in range(0, len(grp2_all), 16):
                                        _reduce_store_group(
                                            grp2_all[g2_off : g2_off + 16], col_off + g2_off
                                        )
                                    scf.yield_([])

                                next_hm = arith.select(
                                    warp_any,
                                    arith.ori(w_hm, bit_k),
                                    w_hm,
                                )
                                scf.yield_([next_rem, next_hm, *k_st_out])
                            if_l0_hm = scf.IfOp(is_l0)
                            with ir.InsertionPoint(if_l0_hm.then_block):
                                _ptx_st_shared_i32(
                                    k_loop.results[1], _smem_addr_u32(b_smem, warp), off_whit
                                )
                                scf.yield_([])
                            scf.yield_(list(k_loop.results[2:]))
                        with ir.InsertionPoint(if_active_w.else_block):
                            if_l0_hm0 = scf.IfOp(is_l0)
                            with ir.InsertionPoint(if_l0_hm0.then_block):
                                _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_smem, warp), off_whit)
                                scf.yield_([])
                            scf.yield_(w_floats)

                        # 3. 2-barrier flush (next chunk's cofactors run at top of next iter)
                        next_step = arith.subi(base_step, c32_i32)
                        if use_aos:
                            seg_lo_e = (
                                _ptx_ld_shared_i32(b_smem, off_wmax + 5 * 4)
                                if use_split
                                else c0_i32
                            )
                            has_next = arith.cmpi(arith.CmpIPredicate.sge, next_step, seg_lo_e)
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                scf.yield_([])
                        gpu_d.barrier()
                        _flush_2dgs_chunk(arith.muli(cur_buf, c32_i32) if use_aos else c0_i32)
                        kr = list(if_active_w.results)
                        if use_aos:
                            scf.yield_([next_step, arith.subi(c1_i32, cur_buf), *kr])
                        else:
                            gpu_d.barrier()
                            scf.yield_([next_step, *kr])

                if use_aos:
                    if_has_work = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, seg_top, seg_lo))
                    with ir.InsertionPoint(if_has_work.then_block):
                        _issue_rev_aos_chunk(c0_i32, seg_top)
                        _ptx_cp_async_wait_all()
                        gpu_d.barrier()
                        _emit_bwd_loop()
                        scf.yield_([])
                else:
                    _emit_bwd_loop()
            if use_split:
                _cta_ir_stack.close()

        _run_bwd_2dgs(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    scratch_list = [plgpu.SMEM((smem_total_words,), jnp.int32)]

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(grid_tiles,),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=tuple(scratch_list),
        pdl_wait=True,
        pdl_launch=True,
    )(*ro_arrays, *zero_bufs)
    gm, grt, gcol, gop, gnor, gden = res[:6]
    gbg = res[6] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    if dep_split:
        return gm, grt, gcol, gop, gnor, gden, gbg, res[n_grad_bufs - 1]
    return gm, grt, gcol, gop, gnor, gden, gbg
