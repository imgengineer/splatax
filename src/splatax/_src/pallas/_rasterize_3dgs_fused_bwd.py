# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused 3DGS backward rasterization kernel."""

from __future__ import annotations

import contextlib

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

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA
from ..numerics import _fixed_order_sum
from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _emit_atomic_add_v2_f32, _extract_splat
from ._mlir_math import _mlir_warp_sum_f32
from ._ptx import (
    _emit_atomic_add_elem,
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
    _ptx_rcp_approx,
    _ptx_redux_max_s32,
    _ptx_st_shared_f32,
    _ptx_st_shared_i32,
    _ptx_st_shared_v4_f32,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._rasterize_3dgs_aux import (
    _BWD_CHUNK,
    _BWD_SPLIT_STRIDE,
    _NEG_2LN2,
    _NEG_LN2,
    _NEG_LOG2E,
    DetPerm,
    _aos_cull_slot_3dgs,
    _det_reduce_rows_pallas,
    _mlir_reaches_rect,
    _mlir_subtile_hits,
    _store_rgb_warp_grads,
)
from ._splitk import (
    _mlir_flush_chunk_grads_packed,
    _mlir_splitk_dispatch_bwd,
    _mlir_splitk_load_planes,
    _mlir_warp_reduce_store_packed,
)
from ._worklist import mgpu_planar_snake_2d


def _backward_3dgs_pallas_fused(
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
    compute_absgrad: bool,
    has_alpha_grad: bool,
    use_aos: bool,
    aos_stride: int,
    deterministic: bool = False,
    det_perm: DetPerm | None = None,
    gid_slot: int | None = None,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    zero_radii_1d: Array | None = None,
    mask_sh_grad: bool = False,
) -> tuple[Array, Array, Array, Array, Array, Array]:
    """Fused MLIR 8x8 quadrant backward kernel with packed warp reduction & double-buffered cp.async.

    With ``deterministic`` the kernel adds no floats atomically. Each tile writes its background
    partial sum to its own slot, and with ``det_perm`` each flush writes the pair's gradients to
    row ``det_perm.rows[pos]`` and marks the row in a zero-initialized ``flags`` buffer. Both live
    at the end of ``zero_bufs`` (``[..., bg partials, flags]``). ``_fixed_order_sum`` and
    ``_det_reduce_rows_pallas`` then add them in an order that does not depend on scheduling.
    """
    det = det_perm is not None  # rows mode; needs pairs, so ``n_isects > 0``
    det_bg = deterministic and has_bg
    if det:
        assert deterministic and use_aos
    # Row layout = flush order: means2d (2), conic (3), opacity, colors (cdim)[, absgrad (2)].
    n_row = 6 + cdim + (2 if compute_absgrad else 0)
    n_extra_out = 1 if det else 0  # the uninitialized rows buffer
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _BWD_CHUNK
    n_attr = 6 + cdim
    n_fields = 6 + cdim + (2 if compute_absgrad else 0)
    grad_stride = n_fields | 1
    # 9..12 fields reduce cheaper as 8 + rest than padded to one 16-wide butterfly.
    red_group_sz = 8 if 9 <= n_fields <= 12 else 16
    n_grad_bufs = len(zero_sizes)
    last_isect = max(n_isects - 1, 0)
    n_vecs = aos_stride // 4
    cull_slot = _aos_cull_slot_3dgs(cdim, aos_stride) if use_aos else None

    # Pass ONLY live read-only buffers so unused 64-bit GMEM pointers never occupy kernel params/regs.
    ro_arrays: list[Array] = [off_1d, fid_1d, final_t_1d, last_local_1d, v_rgb_1d]
    if use_aos:
        ro_arrays.append(packed_1d)
    else:
        ro_arrays.extend((m2d_1d, con_1d, col_1d, opa_1d))
    if has_bg:
        ro_arrays.append(bg_1d)
    if has_mask:
        ro_arrays.append(msk_1d)
    if has_alpha_grad:
        ro_arrays.append(v_alpha_1d)
    if det:
        assert det_perm is not None
        ro_arrays.append(det_perm.rows)
    use_split = (not det) and split_state is not None and split_max_ckpts > 0
    # In the fused trainer's RGB pass the pixel cotangent g is constant throughout
    # traversal. Carry dot(g, back_rgb) instead of three running color sums. Keep
    # RGB checkpoints and color gradients, and the original order in deterministic mode.
    scalar_back = (
        zero_radii_1d is not None
        and use_aos
        and cdim == 3
        and not (deterministic or has_bg or has_alpha_grad or has_mask)
    )
    back_dim = 1 if scalar_back else cdim
    n_ck_ch = 1 + cdim
    if use_split:
        assert split_state is not None
        ro_arrays.extend(split_state)
    has_to = tile_order_1d is not None
    if tile_order_1d is not None:
        ro_arrays.append(tile_order_1d)
    n_ro = len(ro_arrays)
    grid_tiles = (split_max_ckpts + total_tiles) if use_split else total_tiles

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs + n_extra_out]
        scratch_refs = k_args[n_ro + 2 * n_grad_bufs + n_extra_out :]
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
            *((_REF_WO,) * n_extra_out),
            *((_REF_RW,) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_bwd(ctx, *ir_args):
            del ctx
            off_ir, fid_ir, ft_ir, ll_ir, vrgb_ir = ir_args[:5]
            ri = 5
            if use_aos:
                packed_ir = ir_args[ri]
                m2d_ir = con_ir = col_ir = opa_ir = None
                ri += 1
            else:
                m2d_ir, con_ir, col_ir, opa_ir = ir_args[ri : ri + 4]
                packed_ir = None
                ri += 4
            bg_ir = ir_args[ri] if has_bg else None
            if has_bg:
                ri += 1
            msk_ir = ir_args[ri] if has_mask else None
            if has_mask:
                ri += 1
            va_ir = ir_args[ri] if has_alpha_grad else None

            g_out = ir_args[n_ro : n_ro + n_grad_bufs]
            g_m2d_ir, g_con_ir, g_col_ir, g_opa_ir = g_out[:4]
            cur_o = 4
            g_bg_ir = g_out[cur_o] if has_bg else None
            if has_bg:
                cur_o += 1
            g_abs_ir = g_out[cur_o] if compute_absgrad else None
            # Deterministic mode: [..., bg partials (det_bg), flags (det)] + the rows output (det).
            flags_ir = g_out[n_grad_bufs - 1] if det else None
            bg_part_ir = g_out[n_grad_bufs - 1 - int(det)] if det_bg else None
            rows_ir = ir_args[n_ro + n_grad_bufs] if det else None
            to_ir = ir_args[n_ro - 1] if has_to else None
            split_base = n_ro - int(has_to) - (5 if use_split else 0)
            if use_split:
                (
                    out_rgb_ro_ir,
                    ckpt_cnt_ro_ir,
                    ckpt_meta_ro_ir,
                    ckpt_buf_ro_ir,
                    tile_lseg_ro_ir,
                ) = ir_args[split_base : split_base + 5]
            else:
                out_rgb_ro_ir = ckpt_cnt_ro_ir = ckpt_meta_ro_ir = None
                ckpt_buf_ro_ir = tile_lseg_ro_ir = None
            det_rows_ir = ir_args[split_base - 1] if det else None

            smem_ir = ir_args[n_ro + n_grad_bufs + n_extra_out : -1]
            if scalar_back:
                s_aos_ir, s_idx_ir, s_grad_ir, s_wmax_ir = smem_ir
                s_attr_ir = s_whit_ir = None
            elif use_aos:
                s_aos_ir, s_idx_ir, s_grad_ir, s_whit_ir, s_wmax_ir = smem_ir[:5]
                s_attr_ir = None
            else:
                s_idx_ir, s_attr_ir, s_grad_ir, s_whit_ir, s_wmax_ir = smem_ir[:5]
                s_aos_ir = None
            s_wbg_ir = smem_ir[5] if has_bg else None

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            cm1_i32 = arith.constant(i32, -1)
            raw_bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            if use_split:
                assert (
                    ckpt_cnt_ro_ir is not None
                    and ckpt_meta_ro_ir is not None
                    and tile_lseg_ro_ir is not None
                )
                if scalar_back and has_to and n_imgs == 1:
                    # Swap the lightest third of LPT tails with the first checkpoint slots.
                    # Short tiles can then finish behind the fixed-length segments. Swap
                    # equal ranges even when some slots are empty; no count load needed.
                    span = min(total_tiles // 3, split_max_ckpts)
                    width_i32 = arith.constant(i32, span)
                    pos = arith.subi(raw_bid_i32, arith.constant(i32, total_tiles - span))
                    swapped = arith.select(
                        arith.cmpi(arith.CmpIPredicate.ult, pos, width_i32),
                        arith.addi(raw_bid_i32, width_i32),
                        arith.subi(raw_bid_i32, width_i32),
                    )
                    raw_bid_i32 = arith.select(
                        arith.cmpi(arith.CmpIPredicate.ult, pos, arith.constant(i32, 2 * span)),
                        swapped,
                        raw_bid_i32,
                    )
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
                    allow_double_stride=True,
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

            # 32-bit SMEM base addresses (avoids 64-bit %rd address regs in inner reverse loop!).
            b_aos = _smem_base_u32(s_aos_ir) if s_aos_ir is not None else None
            b_attr = _smem_base_u32(s_attr_ir) if s_attr_ir is not None else None
            b_idx = _smem_base_u32(s_idx_ir)
            b_grad = _smem_base_u32(s_grad_ir)
            b_whit = _smem_base_u32(s_whit_ir) if s_whit_ir is not None else None
            b_wmax = _smem_base_u32(s_wmax_ir)
            b_wbg = _smem_base_u32(s_wbg_ir) if s_wbg_ir is not None else None

            c32_i32 = arith.constant(i32, chunk_sz)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            cm1_f32 = arith.constant(f32, -1.0)
            c_neg_log2e = arith.constant(f32, float(_NEG_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))

            c_ntpi = arith.constant(i32, num_tiles_per_img)
            img_id = arith.divui(tile_global, c_ntpi)
            tile_local = arith.subi(tile_global, arith.muli(img_id, c_ntpi))
            c_tw = arith.constant(i32, tw)
            ty = arith.divui(tile_local, c_tw)
            tx = arith.subi(tile_local, arith.muli(ty, c_tw))

            wx = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
            wy = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 8))
            wx_base = arith.addi(arith.muli(tx, arith.constant(i32, 16)), wx)
            wy_base = arith.addi(arith.muli(ty, arith.constant(i32, 16)), wy)
            w_cx = arith.addf(arith.sitofp(f32, wx_base), arith.constant(f32, 4.0))
            w_cy = arith.addf(arith.sitofp(f32, wy_base), arith.constant(f32, 4.0))
            # Split each 8x8 quadrant into contiguous top/bottom 8x4 halves for
            # coalesced 8-pixel loads and independent per-half warp culling.
            lx = arith.andi(lane, arith.constant(i32, 7))
            ly0 = arith.shrui(lane, arith.constant(i32, 3))
            px_i = arith.addi(wx_base, lx)
            py0_i = arith.addi(wy_base, ly0)
            py1_i = arith.addi(py0_i, arith.constant(i32, 4))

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
            pix1_idx = arith.addi(pix0_idx, arith.constant(idx_ty, 4 * width))
            px_f = arith.addf(arith.sitofp(f32, px_i), c05_f32)
            py0_f = arith.addf(arith.sitofp(f32, py0_i), c05_f32)

            tile_idx = arith.index_cast(idx_ty, tile_global)
            start = memref_d.load(off_ir, [tile_idx])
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
            pix_vrs: list[list[ir.Value]] = []
            pix_res_tys = [i32, f32, *([f32] if has_alpha_grad else []), *([f32] * cdim)]
            for in_p, pix_p in ((in0, pix0_idx), (in1, pix1_idx)):
                if_in = scf.IfOp(in_p, pix_res_tys, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    base_p = pix_p if cdim == 1 else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                    vr_p = [
                        memref_d.load(
                            vrgb_ir,
                            [base_p if c == 0 else arith.addi(base_p, arith.constant(idx_ty, c))],
                        )
                        for c in range(cdim)
                    ]
                    has_g_p = arith.cmpf(arith.CmpFPredicate.UNE, vr_p[0], c0_f32)
                    for c_g in range(1, cdim):
                        has_g_p = arith.ori(
                            has_g_p, arith.cmpf(arith.CmpFPredicate.UNE, vr_p[c_g], c0_f32)
                        )
                    if has_alpha_grad:
                        assert va_ir is not None
                        va_p = memref_d.load(va_ir, [pix_p])
                        has_g_p = arith.ori(
                            has_g_p, arith.cmpf(arith.CmpFPredicate.UNE, va_p, c0_f32)
                        )
                    if_hg = scf.IfOp(has_g_p, [i32, f32], has_else=True)
                    with ir.InsertionPoint(if_hg.then_block):
                        scf.yield_([memref_d.load(ll_ir, [pix_p]), memref_d.load(ft_ir, [pix_p])])
                    with ir.InsertionPoint(if_hg.else_block):
                        scf.yield_([cm1_i32, c1_f32])
                    ml_p, tf_p = if_hg.results[0], if_hg.results[1]
                    if has_alpha_grad:
                        scf.yield_([ml_p, tf_p, va_p, *vr_p])
                    else:
                        scf.yield_([ml_p, tf_p, *vr_p])
                with ir.InsertionPoint(if_in.else_block):
                    if has_alpha_grad:
                        scf.yield_([cm1_i32, c1_f32, c0_f32, *([c0_f32] * cdim)])
                    else:
                        scf.yield_([cm1_i32, c1_f32, *([c0_f32] * cdim)])
                vals = list(if_in.results)
                ml_masked = (
                    arith.select(msk_ok, vals[0], cm1_i32) if msk_ok is not None else vals[0]
                )
                pix_lasts.append(ml_masked)
                pix_tfs.append(vals[1])
                if has_alpha_grad:
                    pix_vas.append(vals[2])
                    pix_vrs.append(vals[3:])
                else:
                    pix_vas.append(c0_f32)
                    pix_vrs.append(vals[2:])

            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32)
            bg_dots = [c0_f32, c0_f32]
            bg_cs: list[ir.Value] = []
            if has_bg:
                assert bg_ir is not None and g_bg_ir is not None and b_wbg is not None
                bg_base_i32 = img_id if cdim == 1 else arith.muli(img_id, arith.constant(i32, cdim))
                bg_base_idx = arith.index_cast(idx_ty, bg_base_i32)
                wbg_w_addr = _smem_addr_u32(b_wbg, warp)
                for c in range(cdim):
                    bg_c = memref_d.load(
                        bg_ir,
                        [
                            bg_base_idx
                            if c == 0
                            else arith.addi(bg_base_idx, arith.constant(idx_ty, c))
                        ],
                    )
                    bg_cs.append(bg_c)
                    bg_dots[0] = math_d.fma(bg_c, pix_vrs[0][c], bg_dots[0])
                    bg_dots[1] = math_d.fma(bg_c, pix_vrs[1][c], bg_dots[1])
                    wbg = math_d.fma(
                        pix_tfs[0],
                        pix_vrs[0][c],
                        arith.mulf(pix_tfs[1], pix_vrs[1][c]),
                    )
                    wbg = _mlir_warp_sum_f32(wbg)
                    if_l0_bg = scf.IfOp(is_l0)
                    with ir.InsertionPoint(if_l0_bg.then_block):
                        _ptx_st_shared_f32(wbg, wbg_w_addr, c * 4 * 4)
                        scf.yield_([])

            if n_isects > 0:
                wm_top_v = _ptx_redux_max_s32(pix_lasts[0])
                wm_bot_v = _ptx_redux_max_s32(pix_lasts[1])
                warp_max = arith.maxsi(wm_top_v, wm_bot_v)
                if_l0_mx = scf.IfOp(is_l0)
                with ir.InsertionPoint(if_l0_mx.then_block):
                    _ptx_st_shared_i32(warp_max, _smem_addr_u32(b_wmax, warp))
                    _ptx_st_shared_f32(w_cx, _smem_addr_u32(b_wmax, warp), 16)
                    _ptx_st_shared_f32(w_cy, _smem_addr_u32(b_wmax, warp), 32)
                    _ptx_st_shared_i32(wm_top_v, _smem_addr_u32(b_wmax, warp), 56)
                    _ptx_st_shared_i32(wm_bot_v, _smem_addr_u32(b_wmax, warp), 72)
                    scf.yield_([])
                if_t0_st = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0_st.then_block):
                    _ptx_st_shared_i32(start, b_wmax, 48)
                    _ptx_st_shared_i32(seg_start, b_wmax, 52)
                    scf.yield_([])

            if has_bg or n_isects > 0:
                gpu_d.barrier()

            if has_bg:
                assert g_bg_ir is not None and b_wbg is not None
                is_final_seg = (
                    arith.cmpi(arith.CmpIPredicate.slt, ckpt_slot, c0_i32) if use_split else c1_i1
                )
                if_bg_ch = scf.IfOp(
                    arith.andi(
                        is_final_seg,
                        arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, cdim)),
                    )
                )
                with ir.InsertionPoint(if_bg_ch.then_block):
                    ch_addr = _smem_addr_u32(b_wbg, arith.shli(tid_i32, arith.constant(i32, 2)))
                    bg_sum = _ptx_ld_shared_f32(ch_addr, 0)
                    for w in range(1, 4):
                        bg_sum = arith.addf(bg_sum, _ptx_ld_shared_f32(ch_addr, w * 4))
                    if_nz_bg = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, bg_sum, c0_f32))
                    with ir.InsertionPoint(if_nz_bg.then_block):
                        if det_bg:
                            assert bg_part_ir is not None
                            slot_bg = arith.addi(
                                arith.muli(tile_global, arith.constant(i32, cdim)), tid_i32
                            )
                            memref_d.store(bg_sum, bg_part_ir, [arith.index_cast(idx_ty, slot_bg)])
                        else:
                            _emit_atomic_add_elem(
                                g_bg_ir, arith.addi(bg_base_i32, tid_i32), bg_sum, True
                            )
                        scf.yield_([])
                    scf.yield_([])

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

            if n_isects > 0:
                block_max_last = _ptx_ld_shared_i32(b_wmax, 0)
                for w in range(1, 4):
                    block_max_last = arith.maxsi(block_max_last, _ptx_ld_shared_i32(b_wmax, w * 4))

                flush_targets: list[tuple[bool, ir.Value, int, int]] = [
                    (False, g_m2d_ir, 2, 0),
                    (False, g_m2d_ir, 2, 1),
                    (False, g_con_ir, 3, 0),
                    (False, g_con_ir, 3, 1),
                    (False, g_con_ir, 3, 2),
                    (False, g_opa_ir, 1, 0),
                    *[(False, g_col_ir, cdim, c) for c in range(cdim)],
                ]
                if compute_absgrad:
                    assert g_abs_ir is not None
                    flush_targets.extend(((False, g_abs_ir, 2, 0), (False, g_abs_ir, 2, 1)))

                def _issue_rev_aos_chunk(buf_slot: ir.Value, b_step_v: ir.Value) -> None:
                    assert b_aos is not None and packed_ir is not None
                    buf_off = arith.muli(buf_slot, c32_i32)
                    if_vecs = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.slt, warp, arith.constant(i32, n_vecs))
                    )
                    with ir.InsertionPoint(if_vecs.then_block):
                        start_s = _ptx_ld_shared_i32(b_wmax, 48)
                        seg_st_s = _ptx_ld_shared_i32(b_wmax, 52)
                        p_step = arith.subi(b_step_v, lane)
                        g_pos = arith.addi(start_s, p_step)
                        p_valid = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sge, p_step, seg_st_s),
                            arith.cmpi(
                                arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)
                            ),
                        )
                        if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_pvalid.then_block):
                            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                        with ir.InsertionPoint(if_pvalid.else_block):
                            scf.yield_([cm1_i32])
                        p_gid = if_pvalid.results[0]
                        s_idx_i32 = arith.addi(buf_off, lane)
                        if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                        with ir.InsertionPoint(if_w0.then_block):
                            _ptx_st_shared_i32(p_gid, _smem_addr_u32(b_idx, s_idx_i32))
                            scf.yield_([])
                        if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32))
                        with ir.InsertionPoint(if_pg.then_block):
                            s_aos_u32 = _smem_addr_u32(
                                b_aos,
                                arith.addi(
                                    arith.muli(s_idx_i32, arith.constant(i32, aos_stride)),
                                    arith.shli(warp, arith.constant(i32, 2)),
                                ),
                            )
                            g_off_i64 = arith.addi(
                                arith.muli(
                                    arith.extsi(i64, p_gid), arith.constant(i64, aos_stride)
                                ),
                                arith.extsi(i64, arith.shli(warp, arith.constant(i32, 2))),
                            )
                            _ptx_cp_async_16_u32(s_aos_u32, packed_ir, g_off_i64)
                            scf.yield_([])
                        scf.yield_([])
                    _ptx_cp_async_commit()

                seg_top = (
                    arith.minsi(block_max_last, arith.subi(seg_end, c1_i32))
                    if use_split
                    else block_max_last
                )

                def _emit_bwd_loop() -> None:
                    def _dot_pixel_grad(pixel: int, rgb: list[ir.Value]) -> ir.Value:
                        dot = c0_f32
                        for c in range(cdim):
                            dot = math_d.fma(rgb[c], pix_vrs[pixel][c], dot)
                        return dot

                    if use_split:
                        assert out_rgb_ro_ir is not None and ckpt_buf_ro_ir is not None
                        is_int_seg = arith.cmpi(arith.CmpIPredicate.sge, ckpt_slot, c0_i32)
                        ch_want = list(range(n_ck_ch))
                        lpix0 = arith.ori(
                            arith.shli(arith.addi(wy, ly0), arith.constant(i32, 4)),
                            arith.addi(wx, lx),
                        )
                        lpix1 = arith.addi(lpix0, arith.constant(i32, 64))
                        p_res: list[list[ir.Value]] = []
                        for p, (in_p, pix_p, lpix_p) in enumerate(
                            ((in0, pix0_idx, lpix0), (in1, pix1_idx, lpix1))
                        ):
                            need_ck = arith.andi(
                                is_int_seg,
                                arith.andi(
                                    in_p, arith.cmpi(arith.CmpIPredicate.sge, pix_lasts[p], seg_end)
                                ),
                            )
                            if_cp = scf.IfOp(need_ck, [f32] * (1 + back_dim), has_else=True)
                            with ir.InsertionPoint(if_cp.then_block):
                                loaded = _mlir_splitk_load_planes(
                                    ckpt_buf_ro_ir, ckpt_slot, lpix_p, n_ck_ch, ch_want
                                )
                                p_base = (
                                    pix_p
                                    if cdim == 1
                                    else arith.muli(pix_p, arith.constant(idx_ty, cdim))
                                )
                                ib: list[ir.Value] = []
                                for c in range(cdim):
                                    orgb = memref_d.load(
                                        out_rgb_ro_ir,
                                        [
                                            p_base
                                            if c == 0
                                            else arith.addi(p_base, arith.constant(idx_ty, c))
                                        ],
                                    )
                                    nobg = (
                                        arith.subf(orgb, arith.mulf(pix_tfs[p], bg_cs[c]))
                                        if has_bg
                                        else orgb
                                    )
                                    ib.append(arith.subf(nobg, loaded[1 + c]))
                                if scalar_back:
                                    ib = [_dot_pixel_grad(p, ib)]
                                scf.yield_([loaded[0], *ib])
                            with ir.InsertionPoint(if_cp.else_block):
                                scf.yield_([pix_tfs[p], *([c0_f32] * back_dim)])
                            p_res.append(list(if_cp.results))
                        init_tb = [p_res[0][0], p_res[1][0], *p_res[0][1:], *p_res[1][1:]]
                    else:
                        init_tb = [pix_tfs[0], pix_tfs[1], *([c0_f32] * (2 * back_dim))]

                    in_tys = [f32] * (2 + 2 * back_dim)
                    if use_aos:
                        iter_types = [i32, i32, *in_tys]
                        init_vals = [seg_top, c0_i32, *init_tb]
                    else:
                        iter_types = [i32, *in_tys]
                        init_vals = [seg_top, *init_tb]
                    w_loop = scf.WhileOp(iter_types, init_vals)
                    w_before = w_loop.before.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_before):
                        b_step = w_before.arguments[0]
                        scf.condition(
                            arith.cmpi(
                                arith.CmpIPredicate.sge, b_step, _ptx_ld_shared_i32(b_wmax, 52)
                            ),
                            list(w_before.arguments),
                        )
                    w_after = w_loop.after.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_after):
                        base_step = w_after.arguments[0]
                        cur_buf = w_after.arguments[1] if use_aos else c0_i32
                        f_base = 2 if use_aos else 1
                        t0_w = w_after.arguments[f_base]
                        t1_w = w_after.arguments[f_base + 1]
                        b0_w = list(w_after.arguments[f_base + 2 : f_base + 2 + back_dim])
                        b1_w = list(w_after.arguments[f_base + 2 + back_dim :])

                        # 1. Stage prefetch (double-buffered cp.async or SoA)
                        next_step = arith.subi(base_step, c32_i32)
                        if use_aos:
                            has_next = arith.cmpi(
                                arith.CmpIPredicate.sge,
                                next_step,
                                _ptx_ld_shared_i32(b_wmax, 52),
                            )
                            nxt_buf = arith.subi(c1_i32, cur_buf)
                            if_issue = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_issue.then_block):
                                _issue_rev_aos_chunk(nxt_buf, next_step)
                                if not scalar_back:
                                    nxt_wh_i32 = arith.addi(
                                        arith.muli(nxt_buf, arith.constant(i32, 4 * chunk_sz)),
                                        tid_i32,
                                    )
                                    _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, nxt_wh_i32))
                                scf.yield_([])
                            cur_off_i32 = arith.muli(cur_buf, c32_i32)
                            cur_whit_base_i32: ir.Value | None = (
                                None
                                if scalar_back
                                else arith.muli(cur_buf, arith.constant(i32, 4 * chunk_sz))
                            )
                        else:
                            assert (
                                b_attr is not None
                                and m2d_ir is not None
                                and con_ir is not None
                                and col_ir is not None
                                and opa_ir is not None
                            )
                            _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, tid_i32))
                            has_next = c0_i1
                            nxt_buf = c0_i32
                            cur_off_i32 = c0_i32
                            cur_whit_base_i32 = None
                            p_step = arith.subi(base_step, lane)
                            g_pos = arith.addi(start, p_step)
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
                            s_attr_lane = _smem_addr_u32(b_attr, lane)

                            def _store_attr_row(row: int, val: ir.Value) -> None:
                                _ptx_st_shared_f32(val, s_attr_lane, row * chunk_sz * 4)

                            if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                            with ir.InsertionPoint(if_w0.then_block):
                                _ptx_st_shared_i32(p_gid, _smem_addr_u32(b_idx, lane))
                                if_ld0 = scf.IfOp(p_gid_ok, [f32, f32], has_else=True)
                                with ir.InsertionPoint(if_ld0.then_block):
                                    g2 = arith.muli(p_gid_idx, arith.constant(idx_ty, 2))
                                    scf.yield_(
                                        [
                                            memref_d.load(m2d_ir, [g2]),
                                            memref_d.load(
                                                m2d_ir, [arith.addi(g2, arith.constant(idx_ty, 1))]
                                            ),
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld0.else_block):
                                    scf.yield_([c0_f32, c0_f32])
                                _store_attr_row(0, if_ld0.results[0])
                                _store_attr_row(1, if_ld0.results[1])
                                scf.yield_([])

                            if_w1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32))
                            with ir.InsertionPoint(if_w1.then_block):
                                if_ld1 = scf.IfOp(p_gid_ok, [f32, f32, f32], has_else=True)
                                with ir.InsertionPoint(if_ld1.then_block):
                                    g3 = arith.muli(p_gid_idx, arith.constant(idx_ty, 3))
                                    scf.yield_(
                                        [
                                            memref_d.load(con_ir, [g3]),
                                            memref_d.load(
                                                con_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                            ),
                                            memref_d.load(
                                                con_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                            ),
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld1.else_block):
                                    scf.yield_([c0_f32, c0_f32, c0_f32])
                                _store_attr_row(2, if_ld1.results[0])
                                _store_attr_row(3, if_ld1.results[1])
                                _store_attr_row(4, if_ld1.results[2])
                                scf.yield_([])

                            w2_cols = [c for c in range(cdim) if c % 2 == 0]
                            w2_n = 1 + len(w2_cols)
                            if_w2 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 2))
                            )
                            with ir.InsertionPoint(if_w2.then_block):
                                if_ld2 = scf.IfOp(p_gid_ok, [f32] * w2_n, has_else=True)
                                with ir.InsertionPoint(if_ld2.then_block):
                                    lds2 = [memref_d.load(opa_ir, [p_gid_idx])]
                                    if w2_cols:
                                        gc_b = (
                                            p_gid_idx
                                            if cdim == 1
                                            else arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
                                        )
                                        for cc in w2_cols:
                                            lds2.append(
                                                memref_d.load(
                                                    col_ir,
                                                    [
                                                        gc_b
                                                        if cc == 0
                                                        else arith.addi(
                                                            gc_b, arith.constant(idx_ty, cc)
                                                        )
                                                    ],
                                                )
                                            )
                                    scf.yield_(lds2)
                                with ir.InsertionPoint(if_ld2.else_block):
                                    scf.yield_([c0_f32] * w2_n)
                                _store_attr_row(5, if_ld2.results[0])
                                for j, cc in enumerate(w2_cols):
                                    _store_attr_row(6 + cc, if_ld2.results[1 + j])
                                scf.yield_([])

                            w3_cols = [c for c in range(cdim) if c % 2 == 1]
                            if w3_cols:
                                if_w3 = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 3))
                                )
                                with ir.InsertionPoint(if_w3.then_block):
                                    if_ld3 = scf.IfOp(p_gid_ok, [f32] * len(w3_cols), has_else=True)
                                    with ir.InsertionPoint(if_ld3.then_block):
                                        gc_b = arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
                                        scf.yield_(
                                            [
                                                memref_d.load(
                                                    col_ir,
                                                    [arith.addi(gc_b, arith.constant(idx_ty, cc))],
                                                )
                                                for cc in w3_cols
                                            ]
                                        )
                                    with ir.InsertionPoint(if_ld3.else_block):
                                        scf.yield_([c0_f32] * len(w3_cols))
                                    for j, cc in enumerate(w3_cols):
                                        _store_attr_row(6 + cc, if_ld3.results[j])
                                    scf.yield_([])

                            gpu_d.barrier()

                        # 2. Inner 32-Gaussian reverse pass: 8x8 per-warp culling + deferred CTA flush
                        wm_c = _ptx_ld_shared_i32(_smem_addr_u32(b_wmax, warp))
                        chunk_low = arith.maxsi(
                            arith.subi(base_step, arith.constant(i32, chunk_sz - 1)), c0_i32
                        )
                        if_active_w = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.sle, chunk_low, wm_c),
                            in_tys,
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_active_w.then_block):
                            k_start = arith.maxsi(arith.subi(base_step, wm_c), c0_i32)
                            k_end = arith.minsi(arith.addi(base_step, c1_i32), c32_i32)

                            # Conservative 8x8 quadrant culling + top/bottom 8x4 half split!
                            w_cx_c = _ptx_ld_shared_f32(_smem_addr_u32(b_wmax, warp), 16)
                            w_cy_c = _ptx_ld_shared_f32(_smem_addr_u32(b_wmax, warp), 32)
                            in_k_rng = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sge, lane, k_start),
                                arith.cmpi(arith.CmpIPredicate.slt, lane, k_end),
                            )
                            if_cull = scf.IfOp(in_k_rng, [i1, i1], has_else=True)
                            with ir.InsertionPoint(if_cull.then_block):
                                slot_l = arith.addi(cur_off_i32, lane) if use_aos else lane
                                g_l = _ptx_ld_shared_i32(_smem_addr_u32(b_idx, slot_l))
                                if_gl = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sge, g_l, c0_i32),
                                    [i1, i1],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_gl.then_block):
                                    step_l = arith.subi(base_step, lane)
                                    wm_t_c = _ptx_ld_shared_i32(_smem_addr_u32(b_wmax, warp), 56)
                                    wm_b_c = _ptx_ld_shared_i32(_smem_addr_u32(b_wmax, warp), 72)
                                    top_step_ok = arith.cmpi(
                                        arith.CmpIPredicate.sle, step_l, wm_t_c
                                    )
                                    bot_step_ok = arith.cmpi(
                                        arith.CmpIPredicate.sle, step_l, wm_b_c
                                    )
                                    if cull_slot is not None:
                                        assert b_aos is not None
                                        sb_l = _smem_addr_u32(
                                            b_aos,
                                            arith.muli(slot_l, arith.constant(i32, aos_stride)),
                                        )
                                        top_hit, bot_hit = _mlir_subtile_hits(
                                            sb_l,
                                            cull_slot,
                                            w_cx_c,
                                            w_cy_c,
                                            split_x=False,
                                            scaled_conic=True,
                                        )
                                        rt_l = arith.andi(top_hit, top_step_ok)
                                        rb_l = arith.andi(bot_hit, bot_step_ok)
                                    elif use_aos:
                                        assert b_aos is not None
                                        sb_l = _smem_addr_u32(
                                            b_aos,
                                            arith.muli(slot_l, arith.constant(i32, aos_stride)),
                                        )
                                        mx_l, my_l, c0_l, c1_l = _ptx_ld_shared_v4_f32(sb_l, 0)
                                        c2_l, op_l = _ptx_ld_shared_v2_f32(sb_l, 16)
                                    else:
                                        assert b_attr is not None
                                        sa_l = _smem_addr_u32(b_attr, lane)
                                        mx_l = _ptx_ld_shared_f32(sa_l, 0)
                                        my_l = _ptx_ld_shared_f32(sa_l, chunk_sz * 4)
                                        c0_l = _ptx_ld_shared_f32(sa_l, 2 * chunk_sz * 4)
                                        c1_l = _ptx_ld_shared_f32(sa_l, 3 * chunk_sz * 4)
                                        c2_l = _ptx_ld_shared_f32(sa_l, 4 * chunk_sz * 4)
                                        op_l = _ptx_ld_shared_f32(sa_l, 5 * chunk_sz * 4)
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
                                            3.5,
                                        )
                                        rt_l = arith.andi(reach_l, top_step_ok)
                                        rb_l = arith.andi(reach_l, bot_step_ok)
                                    scf.yield_([rt_l, rb_l])
                                with ir.InsertionPoint(if_gl.else_block):
                                    scf.yield_([c0_i1, c0_i1])
                                scf.yield_([if_gl.results[0], if_gl.results[1]])
                            with ir.InsertionPoint(if_cull.else_block):
                                scf.yield_([c0_i1, c0_i1])
                            mask_top0 = _ptx_vote_ballot(if_cull.results[0])
                            mask_bot0 = _ptx_vote_ballot(if_cull.results[1])
                            b_aos_c = (
                                _smem_addr_u32(
                                    b_aos, arith.muli(cur_off_i32, arith.constant(i32, aos_stride))
                                )
                                if use_aos and b_aos is not None
                                else None
                            )
                            k_tys = [i32, i32, *in_tys]
                            k_loop = scf.WhileOp(
                                k_tys, [mask_top0, mask_bot0, t0_w, t1_w, *b0_w, *b1_w]
                            )
                            k_before = k_loop.before.blocks.append(*k_tys)
                            with ir.InsertionPoint(k_before):
                                scf.condition(
                                    arith.cmpi(
                                        arith.CmpIPredicate.ne,
                                        arith.ori(k_before.arguments[0], k_before.arguments[1]),
                                        c0_i32,
                                    ),
                                    list(k_before.arguments),
                                )
                            k_after = k_loop.after.blocks.append(*k_tys)
                            with ir.InsertionPoint(k_after):
                                m_top = k_after.arguments[0]
                                m_bot = k_after.arguments[1]
                                mask_v = arith.ori(m_top, m_bot)
                                k_i32 = _ptx_clz(_ptx_brev(mask_v))
                                bit_k = arith.xori(
                                    mask_v, arith.andi(mask_v, arith.subi(mask_v, c1_i32))
                                )
                                do_top = arith.cmpi(
                                    arith.CmpIPredicate.ne, arith.andi(m_top, bit_k), c0_i32
                                )
                                do_bot = arith.cmpi(
                                    arith.CmpIPredicate.ne, arith.andi(m_bot, bit_k), c0_i32
                                )
                                not_bit = arith.xori(bit_k, cm1_i32)
                                next_top = arith.andi(m_top, not_bit)
                                next_bot = arith.andi(m_bot, not_bit)
                                cur_ts = [k_after.arguments[2], k_after.arguments[3]]
                                cur_bufs = [
                                    list(k_after.arguments[4 : 4 + back_dim]),
                                    list(k_after.arguments[4 + back_dim :]),
                                ]
                                step_k = arith.subi(base_step, k_i32)

                                def _eval_pair():
                                    # Both pixels check their own last step below.
                                    if use_aos:
                                        assert b_aos_c is not None
                                        sb_k = _smem_addr_u32(
                                            b_aos_c,
                                            arith.muli(k_i32, arith.constant(i32, aos_stride)),
                                        )
                                        mx, my, c0_attr, c1_attr = _ptx_ld_shared_v4_f32(sb_k, 0)
                                        c2_attr, op_attr = _ptx_ld_shared_v2_f32(sb_k, 16)

                                        def _ld_cols() -> list[ir.Value]:
                                            if cdim == 3:
                                                r_c, g_c = _ptx_ld_shared_v2_f32(sb_k, 24)
                                                return [r_c, g_c, _ptx_ld_shared_f32(sb_k, 32)]
                                            return [
                                                _ptx_ld_shared_f32(sb_k, (6 + c) * 4)
                                                for c in range(cdim)
                                            ]
                                    else:
                                        assert b_attr is not None
                                        sa_k = _smem_addr_u32(b_attr, k_i32)

                                        def _ld_attr(row: int) -> ir.Value:
                                            return _ptx_ld_shared_f32(sa_k, row * chunk_sz * 4)

                                        mx = _ld_attr(0)
                                        my = _ld_attr(1)
                                        c0_attr = _ld_attr(2)
                                        c1_attr = _ld_attr(3)
                                        c2_attr = _ld_attr(4)
                                        op_attr = _ld_attr(5)

                                        def _ld_cols() -> list[ir.Value]:
                                            return [_ld_attr(6 + c) for c in range(cdim)]

                                    pair_rgb = _ld_cols() if scalar_back else None
                                    scaled_aos = use_aos and cull_slot is not None
                                    dx = arith.subf(mx, px_f)
                                    if not scaled_aos:
                                        half_c0 = arith.mulf(c05_f32, c0_attr)
                                        half_c2 = arith.mulf(c05_f32, c2_attr)
                                    dy0 = arith.subf(my, py0_f)

                                    any_p = c0_i1
                                    t_pair = [cur_ts[0], cur_ts[1]]
                                    b_pair = [list(cur_bufs[0]), list(cur_bufs[1])]
                                    grads = [c0_f32] * n_fields
                                    pix_state_tys = [i1, *([f32] * (1 + back_dim + n_fields))]

                                    for p in range(2):
                                        cur_t = t_pair[p]
                                        cur_b = b_pair[p]
                                        if_half = scf.IfOp(
                                            do_top if p == 0 else do_bot,
                                            pix_state_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_half.then_block):
                                            dy_p = (
                                                dy0
                                                if p == 0
                                                else arith.subf(dy0, arith.constant(f32, 4.0))
                                            )
                                            if scaled_aos:
                                                e_p = math_d.fma(
                                                    dx,
                                                    math_d.fma(
                                                        c0_attr, dx, arith.mulf(c1_attr, dy_p)
                                                    ),
                                                    arith.mulf(arith.mulf(c2_attr, dy_p), dy_p),
                                                )
                                                vis_p = _ptx_ex2_approx(e_p)
                                                sig_ok = arith.cmpf(
                                                    arith.CmpFPredicate.OLE, e_p, c0_f32
                                                )
                                            else:
                                                half_tyy = arith.mulf(
                                                    half_c2,
                                                    arith.mulf(dy_p, dy_p),
                                                )
                                                c1_dy = arith.mulf(c1_attr, dy_p)
                                                sig_p = math_d.fma(
                                                    math_d.fma(half_c0, dx, c1_dy), dx, half_tyy
                                                )
                                                vis_p = _ptx_ex2_approx(
                                                    arith.mulf(c_neg_log2e, sig_p)
                                                )
                                                sig_ok = arith.cmpf(
                                                    arith.CmpFPredicate.OGE, sig_p, c0_f32
                                                )
                                            ra_p = arith.mulf(op_attr, vis_p)
                                            a_p = arith.minnumf(ra_p, c_max_alpha)
                                            hit_p = arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.sle, step_k, pix_lasts[p]
                                                ),
                                                arith.andi(
                                                    sig_ok,
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.OGE, a_p, c_alpha_thr
                                                    ),
                                                ),
                                            )
                                            if_hit = scf.IfOp(hit_p, pix_state_tys, has_else=True)
                                            with ir.InsertionPoint(if_hit.then_block):
                                                cols = (
                                                    pair_rgb if pair_rgb is not None else _ld_cols()
                                                )
                                                one_minus_a = arith.subf(c1_f32, a_p)
                                                # MAX_ALPHA = 0.99 keeps this denominator well above MIN_ONE_MINUS_ALPHA.
                                                ra = _ptx_rcp_approx(one_minus_a)
                                                t_prev = arith.mulf(cur_t, ra)
                                                fac = arith.mulf(a_p, t_prev)
                                                if scalar_back:
                                                    d = _dot_pixel_grad(p, cols)
                                                    va_term = math_d.fma(
                                                        t_prev,
                                                        d,
                                                        arith.negf(arith.mulf(cur_b[0], ra)),
                                                    )
                                                    buf_new = [math_d.fma(d, fac, cur_b[0])]
                                                else:
                                                    va_term = (
                                                        arith.mulf(tf_vabgs[p], ra)
                                                        if need_tf_vabg
                                                        else c0_f32
                                                    )
                                                    buf_new = []
                                                    for c in range(cdim):
                                                        va_term = math_d.fma(
                                                            arith.subf(
                                                                arith.mulf(cols[c], t_prev),
                                                                arith.mulf(cur_b[c], ra),
                                                            ),
                                                            pix_vrs[p][c],
                                                            va_term,
                                                        )
                                                        buf_new.append(
                                                            math_d.fma(cols[c], fac, cur_b[c])
                                                        )
                                                unclamped = arith.cmpf(
                                                    arith.CmpFPredicate.OLE,
                                                    ra_p,
                                                    c_max_alpha,
                                                )
                                                va_m = arith.select(unclamped, va_term, c0_f32)
                                                v_sigma = arith.negf(arith.mulf(ra_p, va_m))
                                                vx = arith.mulf(v_sigma, dx)
                                                vy = arith.mulf(v_sigma, dy_p)
                                                if compute_absgrad:
                                                    if scaled_aos:
                                                        c_u2 = arith.constant(f32, float(_NEG_2LN2))
                                                        c_u1 = arith.constant(f32, float(_NEG_LN2))
                                                        c0_u = arith.mulf(c0_attr, c_u2)
                                                        c1_u = arith.mulf(c1_attr, c_u1)
                                                        c2_u = arith.mulf(c2_attr, c_u2)
                                                    else:
                                                        c0_u, c1_u, c2_u = (
                                                            c0_attr,
                                                            c1_attr,
                                                            c2_attr,
                                                        )
                                                    gmx_p = math_d.fma(
                                                        c0_u, vx, arith.mulf(c1_u, vy)
                                                    )
                                                    gmy_p = math_d.fma(
                                                        c1_u, vx, arith.mulf(c2_u, vy)
                                                    )
                                                    if p == 0:
                                                        new_grads: list[ir.Value] = [
                                                            gmx_p,
                                                            gmy_p,
                                                            arith.mulf(vx, dx)
                                                            if scalar_back
                                                            else arith.mulf(
                                                                c05_f32, arith.mulf(vx, dx)
                                                            ),
                                                            arith.mulf(vx, dy_p),
                                                            arith.mulf(vy, dy_p)
                                                            if scalar_back
                                                            else arith.mulf(
                                                                c05_f32, arith.mulf(vy, dy_p)
                                                            ),
                                                            arith.mulf(vis_p, va_m),
                                                            *(
                                                                arith.mulf(fac, g)
                                                                for g in pix_vrs[0]
                                                            ),
                                                            _ptx_abs(gmx_p),
                                                            _ptx_abs(gmy_p),
                                                        ]
                                                    else:
                                                        new_grads = [
                                                            arith.addf(grads[0], gmx_p),
                                                            arith.addf(grads[1], gmy_p),
                                                            math_d.fma(vx, dx, grads[2])
                                                            if scalar_back
                                                            else math_d.fma(
                                                                c05_f32,
                                                                arith.mulf(vx, dx),
                                                                grads[2],
                                                            ),
                                                            math_d.fma(vx, dy_p, grads[3]),
                                                            math_d.fma(vy, dy_p, grads[4])
                                                            if scalar_back
                                                            else math_d.fma(
                                                                c05_f32,
                                                                arith.mulf(vy, dy_p),
                                                                grads[4],
                                                            ),
                                                            math_d.fma(vis_p, va_m, grads[5]),
                                                            *(
                                                                math_d.fma(fac, g, grads[6 + c_i])
                                                                for c_i, g in enumerate(pix_vrs[1])
                                                            ),
                                                            arith.addf(
                                                                grads[6 + cdim], _ptx_abs(gmx_p)
                                                            ),
                                                            arith.addf(
                                                                grads[7 + cdim], _ptx_abs(gmy_p)
                                                            ),
                                                        ]
                                                else:
                                                    # Defer linear c0/c1/c2 & 0.5* to CTA flush!
                                                    if p == 0:
                                                        new_grads = [
                                                            vx,
                                                            vy,
                                                            arith.mulf(vx, dx),
                                                            arith.mulf(vx, dy_p),
                                                            arith.mulf(vy, dy_p),
                                                            arith.mulf(vis_p, va_m),
                                                            *(
                                                                arith.mulf(fac, g)
                                                                for g in pix_vrs[0]
                                                            ),
                                                        ]
                                                    else:
                                                        new_grads = [
                                                            arith.addf(grads[0], vx),
                                                            arith.addf(grads[1], vy),
                                                            math_d.fma(vx, dx, grads[2]),
                                                            math_d.fma(vx, dy_p, grads[3]),
                                                            math_d.fma(vy, dy_p, grads[4]),
                                                            math_d.fma(vis_p, va_m, grads[5]),
                                                            *(
                                                                math_d.fma(fac, g, grads[6 + c_i])
                                                                for c_i, g in enumerate(pix_vrs[1])
                                                            ),
                                                        ]
                                                scf.yield_([c1_i1, t_prev, *buf_new, *new_grads])
                                            with ir.InsertionPoint(if_hit.else_block):
                                                scf.yield_(
                                                    [
                                                        c0_i1 if p == 0 else any_p,
                                                        cur_t,
                                                        *cur_b,
                                                        *([c0_f32] * n_fields if p == 0 else grads),
                                                    ]
                                                )
                                            scf.yield_(list(if_hit.results))
                                        with ir.InsertionPoint(if_half.else_block):
                                            scf.yield_(
                                                [
                                                    c0_i1 if p == 0 else any_p,
                                                    cur_t,
                                                    *cur_b,
                                                    *([c0_f32] * n_fields if p == 0 else grads),
                                                ]
                                            )
                                        pr = list(if_half.results)
                                        any_p = pr[0]
                                        t_pair[p] = pr[1]
                                        b_pair[p] = pr[2 : 2 + back_dim]
                                        grads = pr[2 + back_dim :]
                                    return any_p, *t_pair, *b_pair, grads

                                any_p_w, t0_out, t1_out, b0_out, b1_out, grads_out = _eval_pair()

                                if scalar_back:
                                    row_base = _smem_addr_u32(
                                        b_grad,
                                        arith.muli(k_i32, arith.constant(i32, 4 * grad_stride)),
                                    )
                                    _store_rgb_warp_grads(grads_out, lane, row_base, warp)
                                else:
                                    _mlir_warp_reduce_store_packed(
                                        any_p_w,
                                        grads_out,
                                        s_grad_ir,
                                        s_whit_ir,
                                        warp,
                                        lane,
                                        k_i32,
                                        is_l0,
                                        chunk_sz,
                                        c1_i32,
                                        grad_stride,
                                        whit_base=cur_whit_base_i32,
                                        s_grad_u32=b_grad,
                                        s_whit_u32=b_whit,
                                        group_sz=red_group_sz,
                                    )
                                scf.yield_([next_top, next_bot, t0_out, t1_out, *b0_out, *b1_out])
                            scf.yield_(list(k_loop.results[2:]))
                        with ir.InsertionPoint(if_active_w.else_block):
                            scf.yield_([t0_w, t1_w, *b0_w, *b1_w])

                        # 3. Barrier + packed SMEM flush to global atomics
                        if compute_absgrad and not scalar_back:

                            def _det_row(b_step_v: ir.Value = base_step) -> ir.Value:
                                assert det_rows_ir is not None
                                pos = arith.addi(start, arith.subi(b_step_v, lane))
                                return memref_d.load(det_rows_ir, [arith.index_cast(idx_ty, pos)])

                            _mlir_flush_chunk_grads_packed(
                                s_idx_ir,
                                s_grad_ir,
                                s_whit_ir,
                                flush_targets,
                                warp,
                                lane,
                                chunk_sz,
                                grad_stride,
                                idx_slot_base=cur_off_i32 if use_aos else None,
                                whit_base=cur_whit_base_i32,
                                trailing_barrier=not use_aos,
                                s_idx_u32=b_idx,
                                s_grad_u32=b_grad,
                                s_whit_u32=b_whit,
                                det_rows=(rows_ir, flags_ir, _det_row) if det else None,
                                gid_slot=gid_slot,
                                s_aos_u32=b_aos,
                                aos_stride=aos_stride,
                                mask_sh_grad_ref=g_col_ir if mask_sh_grad else None,
                            )
                        else:
                            # CTA-level flush applies linear c0/c1/c2 & 0.5* once per Gaussian!
                            gpu_d.barrier()
                            slot_fl = arith.addi(cur_off_i32, lane) if use_aos else lane
                            g_fl = _ptx_ld_shared_i32(_smem_addr_u32(b_idx, slot_fl))
                            if_gfl = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_fl, c0_i32))
                            with ir.InsertionPoint(if_gfl.then_block):
                                if scalar_back:
                                    # Missing warp contributions are already zero.
                                    have_grad = c1_i1
                                else:
                                    wh_lane = (
                                        lane
                                        if cur_whit_base_i32 is None
                                        else arith.addi(cur_whit_base_i32, lane)
                                    )
                                    sw_lane = _smem_addr_u32(b_whit, wh_lane)
                                    whs = [
                                        _ptx_ld_shared_i32(sw_lane, w * chunk_sz * 4)
                                        for w in range(4)
                                    ]
                                    any_wh = arith.ori(
                                        arith.ori(whs[0], whs[1]), arith.ori(whs[2], whs[3])
                                    )
                                    have_grad = arith.cmpi(arith.CmpIPredicate.ne, any_wh, c0_i32)
                                if_any = scf.IfOp(have_grad)
                                with ir.InsertionPoint(if_any.then_block):
                                    if use_aos:
                                        assert b_aos is not None
                                        sb_fl = _smem_addr_u32(
                                            b_aos,
                                            arith.muli(slot_fl, arith.constant(i32, aos_stride)),
                                        )
                                        if gid_slot is not None and not det:
                                            g_fl = _ptx_ld_shared_i32(sb_fl, gid_slot * 4)
                                    sg_lane = _smem_addr_u32(
                                        b_grad,
                                        arith.muli(lane, arith.constant(i32, grad_stride)),
                                        elem_shift=4 if scalar_back else 2,
                                    )
                                    w_stride_b = chunk_sz * grad_stride * 4

                                    def _sum_4w(f_idx: int) -> ir.Value:
                                        if scalar_back:
                                            # One aligned load; retain the exact ((w0+w1)+w2)+w3
                                            # order (fields >= 8 rotate warp slots by +1 mod 4).
                                            v0, v1, v2, v3 = _ptx_ld_shared_v4_f32(
                                                sg_lane, f_idx * 16
                                            )
                                            _ptx_st_shared_v4_f32(
                                                c0_f32,
                                                c0_f32,
                                                c0_f32,
                                                c0_f32,
                                                sg_lane,
                                                f_idx * 16,
                                            )
                                            order = (
                                                (v1, v2, v3, v0) if f_idx >= 8 else (v0, v1, v2, v3)
                                            )
                                            acc = order[0]
                                            for v in order[1:]:
                                                acc = arith.addf(acc, v)
                                            return acc
                                        acc_v = arith.select(
                                            arith.cmpi(arith.CmpIPredicate.ne, whs[0], c0_i32),
                                            _ptx_ld_shared_f32(sg_lane, f_idx * 4),
                                            c0_f32,
                                        )
                                        for w_i in range(1, 4):
                                            wv = arith.select(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.ne, whs[w_i], c0_i32
                                                ),
                                                _ptx_ld_shared_f32(
                                                    sg_lane, w_i * w_stride_b + f_idx * 4
                                                ),
                                                c0_f32,
                                            )
                                            acc_v = arith.addf(acc_v, wv)
                                        return acc_v

                                    if det:
                                        # Every warp writes its fields of this pair's row.
                                        assert det_rows_ir is not None and rows_ir is not None
                                        g_pos_fl = arith.addi(start, arith.subi(base_step, lane))
                                        q_fl = memref_d.load(
                                            det_rows_ir, [arith.index_cast(idx_ty, g_pos_fl)]
                                        )
                                        q_row = arith.muli(q_fl, arith.constant(i32, n_row))

                                    def _put_row(f_row: int, val_r: ir.Value) -> None:
                                        memref_d.store(
                                            val_r,
                                            rows_ir,
                                            [
                                                arith.index_cast(
                                                    idx_ty,
                                                    arith.addi(q_row, arith.constant(i32, f_row)),
                                                )
                                            ],
                                        )

                                    def _emit_nz(
                                        g_ref: ir.Value, stride_g: int, off_g: int, val_g: ir.Value
                                    ) -> None:
                                        if det:
                                            base_f = (
                                                2
                                                if g_ref is g_con_ir
                                                else (5 if g_ref is g_opa_ir else 6)
                                            )
                                            _put_row(base_f + off_g, val_g)
                                            return
                                        nz = arith.cmpf(arith.CmpFPredicate.ONE, val_g, c0_f32)
                                        if mask_sh_grad and g_ref is g_col_ir:
                                            # All tiles see the same clamped SH color. Mask only
                                            # its gradient, never RGB in the alpha derivative.
                                            rgb = _ptx_ld_shared_f32(sb_fl, (6 + off_g) * 4)
                                            nz = arith.andi(
                                                nz, arith.cmpf(arith.CmpFPredicate.OGT, rgb, c0_f32)
                                            )
                                        if_nz = scf.IfOp(nz)
                                        with ir.InsertionPoint(if_nz.then_block):
                                            go = (
                                                g_fl
                                                if stride_g == 1
                                                else arith.muli(g_fl, arith.constant(i32, stride_g))
                                            )
                                            if off_g != 0:
                                                go = arith.addi(go, arith.constant(i32, off_g))
                                            _emit_atomic_add_elem(g_ref, go, val_g, True)
                                            scf.yield_([])

                                    if scalar_back:
                                        # Balance global atomics across all 4 warps (2 each for
                                        # RGB; 2/2/2/3 for RGB+absgrad) instead of 1/3/3/1.
                                        if_fw0 = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32)
                                        )
                                        with ir.InsertionPoint(if_fw0.then_block):
                                            vx_f = _sum_4w(0)
                                            vy_f = _sum_4w(1)
                                            if compute_absgrad:
                                                gmx, gmy = vx_f, vy_f
                                            else:
                                                c0_f, c1_f = _ptx_ld_shared_v2_f32(sb_fl, 8)
                                                c2_f = _ptx_ld_shared_f32(sb_fl, 16)
                                                if use_aos and cull_slot is not None:
                                                    c_u2 = arith.constant(f32, float(_NEG_2LN2))
                                                    c_u1 = arith.constant(f32, float(_NEG_LN2))
                                                    c0_f = arith.mulf(c0_f, c_u2)
                                                    c1_f = arith.mulf(c1_f, c_u1)
                                                    c2_f = arith.mulf(c2_f, c_u2)
                                                gmx = math_d.fma(c0_f, vx_f, arith.mulf(c1_f, vy_f))
                                                gmy = math_d.fma(c1_f, vx_f, arith.mulf(c2_f, vy_f))
                                            if_m2d = scf.IfOp(
                                                arith.ori(
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.ONE, gmx, c0_f32
                                                    ),
                                                    arith.cmpf(
                                                        arith.CmpFPredicate.ONE, gmy, c0_f32
                                                    ),
                                                )
                                            )
                                            with ir.InsertionPoint(if_m2d.then_block):
                                                _emit_atomic_add_v2_f32(
                                                    g_m2d_ir,
                                                    arith.shli(g_fl, c1_i32),
                                                    gmx,
                                                    gmy,
                                                )
                                                scf.yield_([])
                                            _emit_nz(g_opa_ir, 1, 0, _sum_4w(5))
                                            scf.yield_([])

                                        if_fw1 = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32)
                                        )
                                        with ir.InsertionPoint(if_fw1.then_block):
                                            _emit_nz(
                                                g_con_ir, 3, 0, arith.mulf(c05_f32, _sum_4w(2))
                                            )
                                            _emit_nz(g_con_ir, 3, 1, _sum_4w(3))
                                            scf.yield_([])

                                        if_fw2 = scf.IfOp(
                                            arith.cmpi(
                                                arith.CmpIPredicate.eq, warp, arith.constant(i32, 2)
                                            )
                                        )
                                        with ir.InsertionPoint(if_fw2.then_block):
                                            _emit_nz(
                                                g_con_ir, 3, 2, arith.mulf(c05_f32, _sum_4w(4))
                                            )
                                            _emit_nz(g_col_ir, 3, 0, _sum_4w(6))
                                            scf.yield_([])

                                        if_fw3 = scf.IfOp(
                                            arith.cmpi(
                                                arith.CmpIPredicate.eq, warp, arith.constant(i32, 3)
                                            )
                                        )
                                        with ir.InsertionPoint(if_fw3.then_block):
                                            _emit_nz(g_col_ir, 3, 1, _sum_4w(7))
                                            _emit_nz(g_col_ir, 3, 2, _sum_4w(8))
                                            if compute_absgrad:
                                                assert g_abs_ir is not None
                                                ax_f = _sum_4w(9)
                                                ay_f = _sum_4w(10)
                                                if_abs = scf.IfOp(
                                                    arith.ori(
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.ONE, ax_f, c0_f32
                                                        ),
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.ONE, ay_f, c0_f32
                                                        ),
                                                    )
                                                )
                                                with ir.InsertionPoint(if_abs.then_block):
                                                    _emit_atomic_add_v2_f32(
                                                        g_abs_ir,
                                                        arith.shli(g_fl, c1_i32),
                                                        ax_f,
                                                        ay_f,
                                                    )
                                                    scf.yield_([])
                                            scf.yield_([])
                                    else:
                                        if_fw0 = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32)
                                        )
                                        with ir.InsertionPoint(if_fw0.then_block):
                                            vx_f = _sum_4w(0)
                                            vy_f = _sum_4w(1)
                                            if use_aos:
                                                c0_f, c1_f = _ptx_ld_shared_v2_f32(sb_fl, 8)
                                                c2_f = _ptx_ld_shared_f32(sb_fl, 16)
                                                if cull_slot is not None:
                                                    c_u2 = arith.constant(f32, float(_NEG_2LN2))
                                                    c_u1 = arith.constant(f32, float(_NEG_LN2))
                                                    c0_f = arith.mulf(c0_f, c_u2)
                                                    c1_f = arith.mulf(c1_f, c_u1)
                                                    c2_f = arith.mulf(c2_f, c_u2)
                                            else:
                                                assert b_attr is not None
                                                sa_fl = _smem_addr_u32(b_attr, lane)
                                                c0_f = _ptx_ld_shared_f32(sa_fl, 2 * chunk_sz * 4)
                                                c1_f = _ptx_ld_shared_f32(sa_fl, 3 * chunk_sz * 4)
                                                c2_f = _ptx_ld_shared_f32(sa_fl, 4 * chunk_sz * 4)
                                            gmx = math_d.fma(c0_f, vx_f, arith.mulf(c1_f, vy_f))
                                            gmy = math_d.fma(c1_f, vx_f, arith.mulf(c2_f, vy_f))
                                            if det:
                                                assert flags_ir is not None
                                                _put_row(0, gmx)
                                                _put_row(1, gmy)
                                                memref_d.store(
                                                    arith.constant(f32, 1.0),
                                                    flags_ir,
                                                    [arith.index_cast(idx_ty, q_fl)],
                                                )
                                            else:
                                                if_m2d = scf.IfOp(
                                                    arith.ori(
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.ONE, gmx, c0_f32
                                                        ),
                                                        arith.cmpf(
                                                            arith.CmpFPredicate.ONE, gmy, c0_f32
                                                        ),
                                                    )
                                                )
                                                with ir.InsertionPoint(if_m2d.then_block):
                                                    _emit_atomic_add_v2_f32(
                                                        g_m2d_ir,
                                                        arith.shli(g_fl, c1_i32),
                                                        gmx,
                                                        gmy,
                                                    )
                                                    scf.yield_([])
                                            scf.yield_([])

                                        if_fw1 = scf.IfOp(
                                            arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32)
                                        )
                                        with ir.InsertionPoint(if_fw1.then_block):
                                            _emit_nz(
                                                g_con_ir, 3, 0, arith.mulf(c05_f32, _sum_4w(2))
                                            )
                                            _emit_nz(g_con_ir, 3, 1, _sum_4w(3))
                                            _emit_nz(
                                                g_con_ir, 3, 2, arith.mulf(c05_f32, _sum_4w(4))
                                            )
                                            scf.yield_([])

                                        if_fw2 = scf.IfOp(
                                            arith.cmpi(
                                                arith.CmpIPredicate.eq, warp, arith.constant(i32, 2)
                                            )
                                        )
                                        with ir.InsertionPoint(if_fw2.then_block):
                                            _emit_nz(g_opa_ir, 1, 0, _sum_4w(5))
                                            for c in range(0, cdim, 2):
                                                _emit_nz(g_col_ir, cdim, c, _sum_4w(6 + c))
                                            scf.yield_([])

                                        if cdim > 1:
                                            if_fw3 = scf.IfOp(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.eq,
                                                    warp,
                                                    arith.constant(i32, 3),
                                                )
                                            )
                                            with ir.InsertionPoint(if_fw3.then_block):
                                                for c in range(1, cdim, 2):
                                                    _emit_nz(g_col_ir, cdim, c, _sum_4w(6 + c))
                                                scf.yield_([])
                                    scf.yield_([])
                                scf.yield_([])
                            if not use_aos:
                                gpu_d.barrier()

                        kr = list(if_active_w.results)
                        if use_aos:
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                gpu_d.barrier()
                                scf.yield_([])
                            scf.yield_([next_step, nxt_buf, *kr])
                        else:
                            scf.yield_([next_step, *kr])

                if use_aos:
                    if_has_work = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, seg_top, seg_start))
                    with ir.InsertionPoint(if_has_work.then_block):
                        _issue_rev_aos_chunk(c0_i32, seg_top)
                        if scalar_back:
                            # Clear all 32 x grad_stride float4 partials once while chunk 0
                            # prefetches; each chunk's flush re-zeroes consumed slots in place.
                            assert chunk_sz == 32 and grad_stride in (9, 11)
                            addr_init = _smem_addr_u32(b_grad, tid_i32, elem_shift=4)
                            zeros = (c0_f32,) * 4
                            _ptx_st_shared_v4_f32(*zeros, addr_init)
                            _ptx_st_shared_v4_f32(*zeros, addr_init, 128 * 16)
                            rem_f4 = chunk_sz * grad_stride - 256
                            if_rem_init = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, rem_f4)
                                )
                            )
                            with ir.InsertionPoint(if_rem_init.then_block):
                                _ptx_st_shared_v4_f32(*zeros, addr_init, 256 * 16)
                                scf.yield_([])
                        else:
                            _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, tid_i32))
                        _ptx_cp_async_wait_all()
                        gpu_d.barrier()
                        _emit_bwd_loop()
                        scf.yield_([])
                else:
                    _emit_bwd_loop()
            if use_split:
                _cta_ir_stack.close()

        with contextlib.ExitStack() as _cta_ir_stack:
            _run_bwd(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    if use_aos:
        scratch_list = [
            plgpu.SMEM((2 * chunk_sz * aos_stride,), jnp.float32),
            plgpu.SMEM((2 * chunk_sz,), jnp.int32),
            plgpu.SMEM((4 * chunk_sz * grad_stride,), jnp.float32),
        ]
        if not scalar_back:
            scratch_list.append(plgpu.SMEM((2 * 4 * chunk_sz,), jnp.int32))
        scratch_list.append(plgpu.SMEM((24,), jnp.int32))
    else:
        scratch_list = [
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            plgpu.SMEM((4 * chunk_sz * grad_stride,), jnp.float32),
            plgpu.SMEM((4 * chunk_sz,), jnp.int32),
            plgpu.SMEM((24,), jnp.int32),
        ]
    if has_bg:
        scratch_list.append(plgpu.SMEM((4 * cdim,), jnp.float32))

    rows_shape = (jax.ShapeDtypeStruct((n_isects * n_row,), jnp.float32),) if det else ()
    res = mgpu_call(
        kernel,
        out_shape=(
            *(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
            *rows_shape,
        ),
        grid=(grid_tiles,),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=tuple(scratch_list),
        uninit_outputs=True,  # the rows buffer: the reduction reads only flagged rows
        pdl_wait=True,
        pdl_launch=True,
    )(*ro_arrays, *zero_bufs)
    gm, gc, gcol, gop = res[:4]
    cur_r = 4
    gbg = res[cur_r] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    if has_bg:
        cur_r += 1
    gabs = res[cur_r] if compute_absgrad else jnp.zeros((1,), dtype=jnp.float32)
    if det:
        assert det_perm is not None
        outs = [gm, gc, gcol, gop, *([gabs] if compute_absgrad else [])]
        cols = [(0, 2, 0), (0, 2, 1), (1, 3, 0), (1, 3, 1), (1, 3, 2), (3, 1, 0)]
        cols += [(2, cdim, c) for c in range(cdim)]
        if compute_absgrad:
            cols += [(4, 2, 0), (4, 2, 1)]
        outs = _det_reduce_rows_pallas(res[n_grad_bufs], res[n_grad_bufs - 1], det_perm, outs, cols)
        gm, gc, gcol, gop = outs[:4]
        if compute_absgrad:
            gabs = outs[4]
    if det_bg:
        bg_part = res[n_grad_bufs - 1 - int(det)].reshape(n_imgs, num_tiles_per_img, cdim)
        gbg = _fixed_order_sum(bg_part, axis=1).reshape(-1)
    return gm, gc, gcol, gop, gbg, gabs
