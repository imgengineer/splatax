# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused Eval3D backward rasterization kernel."""

from __future__ import annotations

import contextlib
import sys
from typing import Any

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import (
    cdiv,
    mosaic_gpu as plgpu,
)
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import (
    arith,
    gpu as gpu_d,
    math as math_d,
    memref as memref_d,
    scf,
)

from ..constants import ALPHA_THRESHOLD, MAX_ALPHA, MIN_ONE_MINUS_ALPHA
from ._mgpu import _is_blackwell, mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _emit_atomic_add_v4_f32, _extract_splat
from ._mlir_math import _mlir_warp_sum_f32
from ._ptx import (
    _emit_atomic_add_elem,
    _ptx_bar_warp_sync,
    _ptx_cp_async_wait_all,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v4_f32,
    _ptx_redux_max_s32,
    _ptx_rsqrt_approx,
    _ptx_st_shared_f32,
    _ptx_st_shared_i32,
    _ptx_vote_ballot,
    _shfl_bfly,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._rasterize_eval3d_aux import (
    _BWD_CHUNK_EVAL3D,
    _BWD_SPLIT_STRIDE,
    _NEG_HALF_LOG2E,
    _mlir_eval3d_reaches_box,
    _mlir_warp_box,
)
from ._rasterize_eval3d_fused_bwd_ops import (
    _build_eval_pair,
    _build_flush_eval3d_t8,
    _build_flush_eval3d_t16,
    _build_issue_rev_aos_chunk,
)
from ._splitk import (
    _mlir_reduce_bg_and_last,
    _mlir_splitk_dispatch_bwd,
    _mlir_splitk_load_planes,
    _mlir_warp_reduce_store_packed,
)
from ._worklist import mgpu_planar_snake_2d


def _get_cull_eval3d() -> bool:
    mod = sys.modules.get("splatax._src.pallas.rasterize_eval3d")
    return bool(getattr(mod, "_CULL_EVAL3D", True)) if mod is not None else True


def _backward_eval3d_pallas_fused(
    packed_fwd_1d: Array,
    packed_bwd_1d: Array,
    ro_1d: Array,
    rd_1d: Array,
    rv_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    zero_bufs: tuple[Array, ...],
    *,
    zero_sizes: list[int],
    n_imgs: int,
    C: int,
    N: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    use_hit_distance: bool,
    return_normals: bool,
    pinhole_inline: bool,
    compute_ray_grad: bool,
    fwd_stride: int,
    tile_size: int = 16,
    has_alpha_grad: bool = True,
    has_normal_grad: bool = True,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
) -> tuple[Array, Array, Array, Array, Array, Array, Array, Array]:
    """Fused MLIR Eval3D backward: fwd-only AoS cp.async, flush-deferred gm/gq/gs & split-16 reduce."""
    is_t8 = tile_size == 8
    pixels = n_imgs * height * width
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = 16 if is_t8 else _BWD_CHUNK_EVAL3D
    n_col_stored = cdim - 1 if use_hit_distance else cdim
    nor_off = 13 + n_col_stored
    sc_off = nor_off + (3 if return_normals else 0)
    eff_normal_grad = return_normals and has_normal_grad
    need_tf_vabg = has_alpha_grad or has_bg
    hd_off = 16 + n_col_stored
    vn_off = hd_off + (3 if use_hit_distance else 0)
    n_red_fields = vn_off + (3 if eff_normal_grad else 0)
    grad_stride = n_red_fields | 1
    n_vecs_fwd = fwd_stride // 4
    # An odd number of float4s per SMEM row spreads warp culling loads across banks.
    smem_stride = fwd_stride | 4
    n_alias = len(zero_sizes)
    direct_ray_out = compute_ray_grad and not pinhole_inline
    out_sizes = list(zero_sizes)
    if direct_ray_out:
        out_sizes.extend((pixels * 3, pixels * 3))
    n_out = len(out_sizes)
    last_isect = max(n_isects - 1, 0)
    use_split = (
        (not is_t8)
        and (not direct_ray_out)
        and split_state is not None
        and split_max_ckpts > 0
        and n_isects > 0
    )
    n_ck_ch = 1 + cdim + (3 if return_normals else 0)

    # Pass ONLY live read-only buffers to minimize kernel parameter & 64-bit pointer register pressure.
    ro_arrays: list[Array] = [
        packed_fwd_1d,
        packed_bwd_1d,
        ro_1d,
        off_1d,
        fid_1d,
        ft_1d,
        ll_1d,
        v_rgb_1d,
    ]
    if not pinhole_inline:
        ro_arrays.extend((rd_1d, rv_1d))
    if has_bg:
        ro_arrays.append(bg_1d)
    if has_mask:
        ro_arrays.append(msk_1d)
    if has_alpha_grad:
        ro_arrays.append(v_alpha_1d)
    if eff_normal_grad:
        ro_arrays.append(v_rnor_1d)
    if use_split:
        assert split_state is not None
        out_rgb_s, out_nor_s, ck_cnt_s, ck_meta_s, ck_buf_s, tile_lseg_s = split_state
        ro_arrays.extend((out_rgb_s, ck_cnt_s, ck_meta_s, ck_buf_s, tile_lseg_s))
        if eff_normal_grad:
            ro_arrays.append(out_nor_s)
    has_to = (not is_t8) and (tile_order_1d is not None)
    if has_to:
        assert tile_order_1d is not None
        ro_arrays.append(tile_order_1d)
    n_ro = len(ro_arrays)
    grid_tiles = (
        cdiv(total_tiles, 4)
        if is_t8
        else ((split_max_ckpts + total_tiles) if use_split else total_tiles)
    )

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_alias : n_ro + n_alias + n_out]
        scratch_refs = k_args[n_ro + n_alias + n_out :]
        raw_bid = mgpu_program_id(0)
        raw_tg = (
            jnp.maximum(raw_bid - jnp.int32(split_max_ckpts), jnp.int32(0))
            if use_split
            else raw_bid
        )
        if has_to:
            tile_global_arg = jnp.int32(0)
        elif is_t8:
            if tw % 4 == 0:
                gx = tw // 4
                if n_imgs == 1:
                    gy_s, gx_s = mgpu_planar_snake_2d(raw_tg, th, gx, tile_width=4)
                    tile_global_arg = gy_s * jnp.int32(gx) + gx_s
                else:
                    gpi_c = jnp.int32(th * gx)
                    img_s = raw_tg // gpi_c
                    gy_s, gx_s = mgpu_planar_snake_2d(raw_tg % gpi_c, th, gx, tile_width=4)
                    tile_global_arg = img_s * gpi_c + gy_s * jnp.int32(gx) + gx_s
            else:
                tile_global_arg = raw_tg
        elif n_imgs == 1:
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg, th, tw, tile_width=8)
            tile_global_arg = ty_s * jnp.int32(tw) + tx_s
        else:
            ntpi_c = jnp.int32(num_tiles_per_img)
            img_s = raw_tg // ntpi_c
            ty_s, tx_s = mgpu_planar_snake_2d(raw_tg % ntpi_c, th, tw, tile_width=8)
            tile_global_arg = img_s * ntpi_c + ty_s * jnp.int32(tw) + tx_s

        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *((_REF_RW,) * n_alias),
            *((_REF_WO,) * (n_out - n_alias)),
            *((_REF_RW,) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_bwd_eval3d(ctx, *ir_args):
            del ctx
            pf_ir, pb_ir, ro_ir, off_ir, fid_ir, ft_ir, ll_ir, vrgb_ir = ir_args[:8]
            ri_ro = 8
            if not pinhole_inline:
                rd_ir, rv_ir = ir_args[ri_ro], ir_args[ri_ro + 1]
                ri_ro += 2
            else:
                rd_ir = rv_ir = None
            bg_ir = ir_args[ri_ro] if has_bg else None
            if has_bg:
                ri_ro += 1
            msk_ir = ir_args[ri_ro] if has_mask else None
            if has_mask:
                ri_ro += 1
            va_ir = ir_args[ri_ro] if has_alpha_grad else None
            if has_alpha_grad:
                ri_ro += 1
            vnor_ir = ir_args[ri_ro] if eff_normal_grad else None
            if eff_normal_grad:
                ri_ro += 1
            if use_split:
                out_rgb_ro_ir, ckpt_cnt_ro_ir, ckpt_meta_ro_ir, ckpt_buf_ro_ir, tile_lseg_ro_ir = (
                    ir_args[ri_ro : ri_ro + 5]
                )
                ri_ro += 5
                out_nor_ro_ir = ir_args[ri_ro] if eff_normal_grad else None
            else:
                out_rgb_ro_ir = out_nor_ro_ir = None
                ckpt_cnt_ro_ir = ckpt_meta_ro_ir = ckpt_buf_ro_ir = tile_lseg_ro_ir = None

            g_out = ir_args[n_ro : n_ro + n_out]
            g_m_ir, g_q_ir, g_s_ir, g_col_ir, g_opa_ir = g_out[:5]
            cur_o = 5
            g_bg_ir = g_out[cur_o] if has_bg else None
            if has_bg:
                cur_o += 1
            g_ro_ir = g_out[cur_o] if compute_ray_grad else None
            if compute_ray_grad:
                cur_o += 1
            g_rd_ir = g_out[cur_o] if direct_ray_out else None

            smem_ir = ir_args[n_ro + n_out : -1]
            if is_t8:
                s_fwd_ir, s_idx_ir, s_grad_ir, s_whit_ir = smem_ir[:4]
                s_wmax_ir = s_wbg_ir = s_cam_ir = None
            else:
                s_fwd_ir, s_idx_ir, s_grad_ir, s_whit_ir, s_wmax_ir = smem_ir[:5]
                cur_s = 5
                s_wbg_ir = smem_ir[cur_s] if has_bg else None
                if has_bg:
                    cur_s += 1
                s_cam_ir = smem_ir[cur_s] if (compute_ray_grad and pinhole_inline) else None
            to_ir = ir_args[n_ro - 1] if has_to else None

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
                cta_active, bid_val, seg_start, seg_end, ckpt_slot = _mlir_splitk_dispatch_bwd(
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
                bid_val = (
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
            warp_idx = arith.index_cast(idx_ty, warp)

            # 32-bit SMEM base addresses: slashes 64-bit %rd address regs!
            b_fwd = _smem_base_u32(s_fwd_ir)
            b_sidx = _smem_base_u32(s_idx_ir)
            b_grad = _smem_base_u32(s_grad_ir)
            b_whit = _smem_base_u32(s_whit_ir)
            b_cam = _smem_base_u32(s_cam_ir) if s_cam_ir is not None else None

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
            cm1_f32 = arith.constant(f32, -1.0)
            c_neg_half_log2e = arith.constant(f32, float(_NEG_HALF_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_min_oma = arith.constant(f32, float(MIN_ONE_MINUS_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_s_eps = arith.constant(f32, 1e-8)
            c_hd_eps = arith.constant(f32, 1e-12)
            c_grd_eps = arith.constant(f32, 1e-16)

            if is_t8:
                raw_tile = arith.addi(arith.muli(bid_val, arith.constant(i32, 4)), warp)
                is_valid_tile = arith.cmpi(
                    arith.CmpIPredicate.slt, raw_tile, arith.constant(i32, total_tiles)
                )
                tile_global = arith.select(is_valid_tile, raw_tile, c0_i32)
            else:
                is_valid_tile = c1_i1
                tile_global = bid_val

            img_id = arith.divui(tile_global, arith.constant(i32, num_tiles_per_img))
            b_idx = arith.divui(img_id, arith.constant(i32, C))
            b_off_i32 = arith.muli(b_idx, arith.constant(i32, N))
            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            # Horizontal 2-pixel pairing inside 8x8 tile (1 warp/tile) or 4 8x8 quadrants (16x16)
            lx0 = arith.muli(arith.andi(lane, arith.constant(i32, 3)), arith.constant(i32, 2))
            ly = arith.shrui(lane, arith.constant(i32, 2))
            if is_t8:
                px0_i = arith.addi(arith.muli(tx, arith.constant(i32, 8)), lx0)
                py_i = arith.addi(arith.muli(ty, arith.constant(i32, 8)), ly)
            else:
                wx = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
                wy = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 8))
                px0_i = arith.addi(arith.addi(arith.muli(tx, arith.constant(i32, 16)), wx), lx0)
                py_i = arith.addi(arith.addi(arith.muli(ty, arith.constant(i32, 16)), wy), ly)
            px1_i = arith.addi(px0_i, c1_i32)

            in_y = arith.andi(
                is_valid_tile,
                arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
            )
            in0 = arith.andi(
                in_y, arith.cmpi(arith.CmpIPredicate.slt, px0_i, arith.constant(i32, width))
            )
            in1 = arith.andi(
                in_y, arith.cmpi(arith.CmpIPredicate.slt, px1_i, arith.constant(i32, width))
            )
            pix0_idx = arith.addi(
                arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_id), c_h_idx),
                        arith.index_cast(idx_ty, py_i),
                    ),
                    c_w_idx,
                ),
                arith.index_cast(idx_ty, px0_i),
            )
            pix1_idx = arith.addi(pix0_idx, arith.constant(idx_ty, 1))
            px0_f = arith.addf(arith.sitofp(f32, px0_i), c05_f32)
            px1_f = arith.addf(px0_f, c1_f32)
            py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)
            px_fs = (px0_f, px1_f)

            pin_ro: tuple[ir.Value, ir.Value, ir.Value] | None = None
            cr: list[ir.Value] = []
            inv_fx = inv_fy = cx_c = cy_c = c0_f32
            pix_ro: list[tuple[ir.Value, ir.Value, ir.Value]] = []
            pix_rd: list[tuple[ir.Value, ir.Value, ir.Value]] = []
            pix_rok: list[ir.Value] = []
            if pinhole_inline:
                cb_idx = arith.muli(arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, 16))

                def _ld_cam(off_c: int) -> ir.Value:
                    return memref_d.load(
                        ro_ir,
                        [
                            cb_idx
                            if off_c == 0
                            else arith.addi(cb_idx, arith.constant(idx_ty, off_c))
                        ],
                    )

                pin_ro = (_ld_cam(0), _ld_cam(1), _ld_cam(2))
                cr = [_ld_cam(3 + i) for i in range(9)]
                inv_fx, inv_fy = _ld_cam(12), _ld_cam(13)
                cx_c, cy_c = _ld_cam(14), _ld_cam(15)
                dc1_raw = arith.mulf(arith.subf(py_f, cy_c), inv_fy)
                dc1_sq_p1 = math_d.fma(dc1_raw, dc1_raw, c1_f32)
                for p, in_p in enumerate((in0, in1)):
                    dc0_raw = arith.mulf(arith.subf(px_fs[p], cx_c), inv_fx)
                    inv_d = _ptx_rsqrt_approx(math_d.fma(dc0_raw, dc0_raw, dc1_sq_p1))
                    dc0 = arith.mulf(dc0_raw, inv_d)
                    dc1 = arith.mulf(dc1_raw, inv_d)
                    dc2 = inv_d
                    rd0_p = math_d.fma(cr[0], dc0, math_d.fma(cr[1], dc1, arith.mulf(cr[2], dc2)))
                    rd1_p = math_d.fma(cr[3], dc0, math_d.fma(cr[4], dc1, arith.mulf(cr[5], dc2)))
                    rd2_p = math_d.fma(cr[6], dc0, math_d.fma(cr[7], dc1, arith.mulf(cr[8], dc2)))
                    pix_ro.append(pin_ro)
                    pix_rd.append((rd0_p, rd1_p, rd2_p))
                    pix_rok.append(in_p)
            else:
                for in_p, pix_p in ((in0, pix0_idx), (in1, pix1_idx)):
                    if_ray = scf.IfOp(in_p, [f32] * 6 + [i1], has_else=True)
                    with ir.InsertionPoint(if_ray.then_block):
                        p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                        rv_raw = memref_d.load(rv_ir, [pix_p])
                        if isinstance(rv_raw.type, ir.IntegerType) and rv_raw.type.width == 1:
                            rv_ok = rv_raw
                        else:
                            rv_ok = arith.cmpi(
                                arith.CmpIPredicate.ne, rv_raw, arith.constant(rv_raw.type, 0)
                            )
                        scf.yield_(
                            [
                                memref_d.load(ro_ir, [p3]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(ro_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                memref_d.load(rd_ir, [p3]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]),
                                memref_d.load(rd_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]),
                                rv_ok,
                            ]
                        )
                    with ir.InsertionPoint(if_ray.else_block):
                        scf.yield_([c0_f32, c0_f32, c0_f32, c0_f32, c0_f32, c1_f32, c0_i1])
                    rr = list(if_ray.results)
                    pix_ro.append((rr[0], rr[1], rr[2]))
                    pix_rd.append((rr[3], rr[4], rr[5]))
                    pix_rok.append(arith.andi(in_p, rr[6]))

            # Ray boxes of this warp's pixels for the per-warp culling.
            cull_rd_box = _mlir_warp_box(pix_rd, pix_rok) if _get_cull_eval3d() else None
            cull_ro_box = (
                _mlir_warp_box(pix_ro, pix_rok)
                if _get_cull_eval3d() and not pinhole_inline
                else None
            )

            tile_idx = arith.index_cast(idx_ty, tile_global)
            start = memref_d.load(off_ir, [tile_idx])
            if has_mask:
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
            n_va = 1 if has_alpha_grad else 0
            n_rn = 3 if eff_normal_grad else 0
            n_f_pix = n_va + n_rn + cdim
            pix_res_tys = [f32, *([f32] * n_f_pix)]
            for p, (in_p, pix_p) in enumerate(((in0, pix0_idx), (in1, pix1_idx))):
                if_ll = scf.IfOp(pix_rok[p], [i32], has_else=True)
                with ir.InsertionPoint(if_ll.then_block):
                    scf.yield_([memref_d.load(ll_ir, [pix_p])])
                with ir.InsertionPoint(if_ll.else_block):
                    scf.yield_([cm1_i32])
                ml_v = if_ll.results[0]
                if msk_ok is not None:
                    ml_v = arith.select(msk_ok, ml_v, cm1_i32)
                if_in = scf.IfOp(in_p, pix_res_tys, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    tf_p = memref_d.load(ft_ir, [pix_p])
                    va_list = [memref_d.load(va_ir, [pix_p])] if has_alpha_grad else []
                    if eff_normal_grad:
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
                    scf.yield_([tf_p, *va_list, *vn_p, *vr_p])
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c1_f32, *([c0_f32] * n_f_pix)])
                vals = list(if_in.results)
                # A zero cotangent cannot contribute to the VJP. Masking its last id
                # lets the existing warp and tile maxima skip inactive segments.
                has_grad = arith.cmpf(arith.CmpFPredicate.UNE, vals[1], c0_f32)
                for v in vals[2:]:
                    has_grad = arith.ori(has_grad, arith.cmpf(arith.CmpFPredicate.UNE, v, c0_f32))
                pix_lasts.append(arith.select(has_grad, ml_v, cm1_i32))
                pix_tfs.append(vals[0])
                ri_p = 1
                if has_alpha_grad:
                    pix_vas.append(vals[ri_p])
                    ri_p += 1
                if eff_normal_grad:
                    pix_vns.append(vals[ri_p : ri_p + 3])
                    ri_p += 3
                pix_vrs.append(vals[ri_p : ri_p + cdim])

            my_pair_max = arith.select(
                arith.cmpi(arith.CmpIPredicate.sgt, pix_lasts[0], pix_lasts[1]),
                pix_lasts[0],
                pix_lasts[1],
            )
            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32)
            if is_t8:
                bg_dots: list[ir.Value] = [c0_f32, c0_f32]
                if has_bg:
                    assert g_bg_ir is not None
                    bg_base_i32 = (
                        img_id if cdim == 1 else arith.muli(img_id, arith.constant(i32, cdim))
                    )
                    bg_base = arith.index_cast(idx_ty, bg_base_i32)
                    bg_vals = [
                        memref_d.load(
                            bg_ir,
                            [bg_base if c == 0 else arith.addi(bg_base, arith.constant(idx_ty, c))],
                        )
                        for c in range(cdim)
                    ]
                    bg_dots = []
                    for p in range(2):
                        d_b = arith.mulf(bg_vals[0], pix_vrs[p][0])
                        for c in range(1, cdim):
                            d_b = math_d.fma(bg_vals[c], pix_vrs[p][c], d_b)
                        bg_dots.append(d_b)
                    for c in range(cdim):
                        acc_bg = math_d.fma(
                            pix_tfs[0],
                            pix_vrs[0][c],
                            arith.mulf(pix_tfs[1], pix_vrs[1][c]),
                        )
                        acc_bg = _mlir_warp_sum_f32(acc_bg)
                        if_l0_bg = scf.IfOp(
                            arith.andi(is_l0, arith.cmpf(arith.CmpFPredicate.ONE, acc_bg, c0_f32))
                        )
                        with ir.InsertionPoint(if_l0_bg.then_block):
                            bg_dst = (
                                bg_base_i32
                                if c == 0
                                else arith.addi(bg_base_i32, arith.constant(i32, c))
                            )
                            _emit_atomic_add_elem(g_bg_ir, bg_dst, acc_bg, True)
                            scf.yield_([])
                if n_isects > 0:
                    wmax = _ptx_redux_max_s32(my_pair_max)
                    warp_max: ir.Value | None = wmax
                    block_max_last: ir.Value | None = wmax
                else:
                    warp_max = None
                    block_max_last = None
            else:
                bg_dots, warp_max, block_max_last = _mlir_reduce_bg_and_last(
                    pix_lasts=pix_lasts,
                    pix_tfs=pix_tfs,
                    pix_vrs=pix_vrs,
                    bg_ir=bg_ir,
                    g_bg_ir=g_bg_ir,
                    s_wbg_ir=s_wbg_ir,
                    s_wmax_ir=s_wmax_ir,
                    img_id=img_id,
                    tid=tid,
                    tid_i32=tid_i32,
                    warp_idx=warp_idx,
                    is_l0=is_l0,
                    cdim=cdim,
                    has_bg=has_bg,
                    n_isects=n_isects,
                    emit_bg_atomic=(
                        arith.cmpi(arith.CmpIPredicate.slt, ckpt_slot, c0_i32)
                        if use_split
                        else None
                    ),
                )

            tf_vabgs: list[ir.Value] = []
            if need_tf_vabg:
                for p in range(2):
                    if has_alpha_grad and has_bg:
                        tf_vabgs.append(arith.mulf(pix_tfs[p], arith.subf(pix_vas[p], bg_dots[p])))
                    elif has_alpha_grad:
                        tf_vabgs.append(arith.mulf(pix_tfs[p], pix_vas[p]))
                    else:
                        tf_vabgs.append(arith.negf(arith.mulf(pix_tfs[p], bg_dots[p])))

            rg_final: list[ir.Value] = [c0_f32] * (12 if compute_ray_grad else 0)
            if n_isects > 0:
                assert warp_max is not None and block_max_last is not None
                warp_slot_base_i32 = (
                    arith.muli(warp, arith.constant(i32, 2 * chunk_sz)) if is_t8 else c0_i32
                )
                idx2_off_t8 = 4 * 2 * chunk_sz

                _issue_rev_aos_chunk = _build_issue_rev_aos_chunk(
                    N=N,
                    b_fwd=b_fwd,
                    b_off_i32=b_off_i32,
                    b_sidx=b_sidx,
                    c0_i32=c0_i32,
                    c32_i32=c32_i32,
                    chunk_sz=chunk_sz,
                    cm1_i32=cm1_i32,
                    fid_ir=fid_ir,
                    fwd_stride=fwd_stride,
                    i32=i32,
                    i64=i64,
                    idx2_off_t8=idx2_off_t8,
                    idx_ty=idx_ty,
                    is_t8=is_t8,
                    lane=lane,
                    last_isect=last_isect,
                    n_vecs_fwd=n_vecs_fwd,
                    pf_ir=pf_ir,
                    seg_start=seg_start,
                    smem_stride=smem_stride,
                    start=start,
                    use_split=use_split,
                    warp=warp,
                    warp_slot_base_i32=warp_slot_base_i32,
                )

                def _emit_nz_g(
                    t_ref: ir.Value, g_id: ir.Value, stride: int, offset: int, val: ir.Value
                ) -> None:
                    if_nz = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, val, c0_f32))
                    with ir.InsertionPoint(if_nz.then_block):
                        base_i32 = (
                            g_id if stride == 1 else arith.muli(g_id, arith.constant(i32, stride))
                        )
                        out_i32 = (
                            base_i32
                            if offset == 0
                            else arith.addi(base_i32, arith.constant(i32, offset))
                        )
                        _emit_atomic_add_elem(t_ref, out_i32, val, True)
                        scf.yield_([])

                def _emit_nz_g_v4(
                    t_ref: ir.Value,
                    g_id: ir.Value,
                    v0: ir.Value,
                    v1: ir.Value,
                    v2: ir.Value,
                    v3: ir.Value,
                ) -> None:
                    nz01 = arith.ori(
                        arith.cmpf(arith.CmpFPredicate.ONE, v0, c0_f32),
                        arith.cmpf(arith.CmpFPredicate.ONE, v1, c0_f32),
                    )
                    nz23 = arith.ori(
                        arith.cmpf(arith.CmpFPredicate.ONE, v2, c0_f32),
                        arith.cmpf(arith.CmpFPredicate.ONE, v3, c0_f32),
                    )
                    if_nz4 = scf.IfOp(arith.ori(nz01, nz23))
                    with ir.InsertionPoint(if_nz4.then_block):
                        _emit_atomic_add_v4_f32(
                            t_ref, arith.shli(g_id, arith.constant(i32, 2)), v0, v1, v2, v3
                        )
                        scf.yield_([])

                use_bw_v8 = _is_blackwell()

                _flush_eval3d_t8 = _build_flush_eval3d_t8(
                    _emit_nz_g=_emit_nz_g,
                    _emit_nz_g_v4=_emit_nz_g_v4,
                    b_grad=b_grad,
                    b_sidx=b_sidx,
                    b_whit=b_whit,
                    c0_f32=c0_f32,
                    c0_i32=c0_i32,
                    c32_i32=c32_i32,
                    c_s_eps=c_s_eps,
                    cdim=cdim,
                    chunk_sz=chunk_sz,
                    eff_normal_grad=eff_normal_grad,
                    g_col_ir=g_col_ir,
                    g_m_ir=g_m_ir,
                    g_opa_ir=g_opa_ir,
                    g_q_ir=g_q_ir,
                    g_s_ir=g_s_ir,
                    grad_stride=grad_stride,
                    hd_off=hd_off,
                    i32=i32,
                    i64=i64,
                    idx2_off_t8=idx2_off_t8,
                    lane=lane,
                    n_col_stored=n_col_stored,
                    pb_ir=pb_ir,
                    pin_ro=pin_ro,
                    pinhole_inline=pinhole_inline,
                    use_bw_v8=use_bw_v8,
                    use_hit_distance=use_hit_distance,
                    vn_off=vn_off,
                    warp=warp,
                )

                _flush_eval3d_t16 = _build_flush_eval3d_t16(
                    _emit_nz_g=_emit_nz_g,
                    _emit_nz_g_v4=_emit_nz_g_v4,
                    b_grad=b_grad,
                    b_sidx=b_sidx,
                    b_whit=b_whit,
                    c0_f32=c0_f32,
                    c0_i32=c0_i32,
                    c1_i32=c1_i32,
                    c_s_eps=c_s_eps,
                    cdim=cdim,
                    chunk_sz=chunk_sz,
                    eff_normal_grad=eff_normal_grad,
                    g_col_ir=g_col_ir,
                    g_m_ir=g_m_ir,
                    g_opa_ir=g_opa_ir,
                    g_q_ir=g_q_ir,
                    g_s_ir=g_s_ir,
                    grad_stride=grad_stride,
                    hd_off=hd_off,
                    i32=i32,
                    i64=i64,
                    idx_ty=idx_ty,
                    lane=lane,
                    n_col_stored=n_col_stored,
                    pb_ir=pb_ir,
                    pin_ro=pin_ro,
                    pinhole_inline=pinhole_inline,
                    use_bw_v8=use_bw_v8,
                    use_hit_distance=use_hit_distance,
                    vn_off=vn_off,
                    warp=warp,
                )

                # Carry floats: [T0, T1, *buf0, *buf1, *(bn0..2 p0, p1), *(gro0..2, grd0..2 p0, p1)]
                n_bn_st = 6 if eff_normal_grad else 0
                n_rg_st = 12 if compute_ray_grad else 0
                st_f_cnt = 2 + 2 * cdim + n_bn_st + n_rg_st
                in_tys = [f32] * st_f_cnt
                seg_top = (
                    arith.minsi(block_max_last, arith.subi(seg_end, c1_i32))
                    if use_split
                    else block_max_last
                )
                seg_lo = seg_start if use_split else c0_i32

                if_has_work = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.sge, seg_top, seg_lo),
                    [f32] * n_rg_st if compute_ray_grad else [],
                    has_else=compute_ray_grad,
                )
                with ir.InsertionPoint(if_has_work.then_block):
                    if not is_t8:
                        _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, tid_i32))
                    _issue_rev_aos_chunk(c0_i32, seg_top)
                    _ptx_cp_async_wait_all()
                    if is_t8:
                        _ptx_bar_warp_sync()
                    else:
                        gpu_d.barrier()

                    if use_split:
                        assert out_rgb_ro_ir is not None and ckpt_buf_ro_ir is not None
                        is_int_seg = arith.cmpi(arith.CmpIPredicate.sge, ckpt_slot, c0_i32)
                        ch_want = [
                            0,
                            *range(1, 1 + cdim),
                            *(range(1 + cdim, 4 + cdim) if eff_normal_grad else ()),
                        ]
                        lpix0 = arith.ori(
                            arith.shli(arith.addi(wy, ly), arith.constant(i32, 4)),
                            arith.addi(wx, lx0),
                        )
                        lpix1 = arith.addi(lpix0, c1_i32)
                        p_in_cnt = len(ch_want)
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
                                ck_nor = loaded[1 + cdim :] if eff_normal_grad else []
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
                                ib: list[ir.Value] = []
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
                                    ib.append(arith.subf(out_c, ck_acc[c]))
                                ibn: list[ir.Value] = []
                                if eff_normal_grad:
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
                                        ibn.append(arith.subf(on_j, ck_nor[j]))
                                scf.yield_([ck_t, *ib, *ibn])
                            with ir.InsertionPoint(if_cp.else_block):
                                scf.yield_([pix_tfs[p], *([c0_f32] * (p_in_cnt - 1))])
                            p_res.append(list(if_cp.results))
                        init_floats: list[ir.Value] = [
                            p_res[0][0],
                            p_res[1][0],
                            *p_res[0][1 : 1 + cdim],
                            *p_res[1][1 : 1 + cdim],
                        ]
                        if eff_normal_grad:
                            init_floats.extend(p_res[0][1 + cdim : 4 + cdim])
                            init_floats.extend(p_res[1][1 + cdim : 4 + cdim])
                        if compute_ray_grad:
                            init_floats.extend([c0_f32] * n_rg_st)
                    else:
                        init_floats = [pix_tfs[0], pix_tfs[1], *([c0_f32] * (st_f_cnt - 2))]

                    iter_types = [i32, i32, *in_tys]
                    init_vals = [seg_top, c0_i32, *init_floats]
                    w_loop = scf.WhileOp(iter_types, init_vals)
                    w_before = w_loop.before.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_before):
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.sge, w_before.arguments[0], seg_lo),
                            list(w_before.arguments),
                        )
                    w_after = w_loop.after.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_after):
                        base_step = w_after.arguments[0]
                        cur_buf = w_after.arguments[1]
                        w_floats = list(w_after.arguments[2:])
                        next_step = arith.subi(base_step, c32_i32)
                        has_next = arith.cmpi(arith.CmpIPredicate.sge, next_step, seg_lo)
                        nxt_buf = arith.subi(c1_i32, cur_buf)

                        if is_t8:
                            if_zwh = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, lane, c32_i32))
                            with ir.InsertionPoint(if_zwh.then_block):
                                zwh_i32 = arith.addi(
                                    arith.muli(warp, arith.constant(i32, chunk_sz)), lane
                                )
                                _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, zwh_i32))
                                scf.yield_([])
                            _ptx_bar_warp_sync()

                        if_issue = scf.IfOp(has_next)
                        with ir.InsertionPoint(if_issue.then_block):
                            _issue_rev_aos_chunk(nxt_buf, next_step)
                            if not is_t8:
                                nxt_wh_i32 = arith.addi(
                                    arith.muli(nxt_buf, arith.constant(i32, 4 * chunk_sz)), tid_i32
                                )
                                _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_whit, nxt_wh_i32))
                            scf.yield_([])
                        cur_off_i32 = arith.addi(warp_slot_base_i32, arith.muli(cur_buf, c32_i32))
                        cur_whit_base_i32 = (
                            None
                            if is_t8
                            else arith.muli(cur_buf, arith.constant(i32, 4 * chunk_sz))
                        )

                        chunk_low = arith.maxsi(
                            arith.subi(base_step, arith.constant(i32, chunk_sz - 1)), seg_lo
                        )
                        if_active_w = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.sle, chunk_low, warp_max),
                            in_tys,
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_active_w.then_block):
                            k_start = arith.maxsi(arith.subi(base_step, warp_max), c0_i32)
                            k_end = arith.minsi(
                                arith.addi(arith.subi(base_step, seg_lo), c1_i32), c32_i32
                            )
                            # Each lane culls one Gaussian of the chunk against this warp's
                            # rays, and the loop skips the ones that cannot reach them. As in the
                            # 2DGS backward, the counter loop stays and the skip is a uniform test.
                            # Both halves must stay inside this warp's 16-entry buffer for t8.
                            lane_g = arith.andi(lane, arith.constant(i32, 15)) if is_t8 else lane
                            slot_l = arith.addi(cur_off_i32, lane_g)
                            g_l = _ptx_ld_shared_i32(_smem_addr_u32(b_sidx, slot_l))
                            if _get_cull_eval3d():
                                assert cull_rd_box is not None
                                sf_l = _smem_addr_u32(
                                    b_fwd, arith.muli(slot_l, arith.constant(i32, smem_stride))
                                )
                                cull_vals = [
                                    x
                                    for off in (0, 16, 32)
                                    for x in _ptx_ld_shared_v4_f32(sf_l, off)
                                ]
                                reach_l = _mlir_eval3d_reaches_box(
                                    cull_vals[:9],
                                    cull_vals[9:12],
                                    _ptx_ld_shared_f32(sf_l, 48),
                                    cull_ro_box,
                                    cull_rd_box,
                                )
                            else:
                                reach_l = c1_i1
                            k_mask = _ptx_vote_ballot(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sge, g_l, c0_i32), reach_l
                                )
                            )
                            k_loop = scf.ForOp(k_start, k_end, c1_i32, w_floats)
                            with ir.InsertionPoint(k_loop.body):
                                k_i32 = k_loop.induction_variable
                                slot_k = arith.addi(cur_off_i32, k_i32)
                                k_st = list(k_loop.inner_iter_args)
                                if_gk = scf.IfOp(
                                    arith.cmpi(
                                        arith.CmpIPredicate.ne,
                                        arith.andi(arith.shrui(k_mask, k_i32), c1_i32),
                                        c0_i32,
                                    ),
                                    in_tys,
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_gk.then_block):
                                    step_k = arith.subi(base_step, k_i32)
                                    sf_k = _smem_addr_u32(
                                        b_fwd,
                                        arith.muli(slot_k, arith.constant(i32, smem_stride)),
                                    )

                                    def _ld_f(off_f: int) -> ir.Value:
                                        return _ptx_ld_shared_f32(sf_k, off_f * 4)

                                    # Compact deferred accumulators across p=0,1:
                                    # summed: [v_gro(3), gs_raw_d(3), *(avr(9) if non-pinhole),
                                    #          g_op(1), *(gs_hd(3)), *(avn(3))]
                                    # per-pixel rank-1 factors: [fac, *(v_grdr(3) if pinhole)]
                                    n_sum_f = (
                                        7
                                        + (0 if pinhole_inline else 9)
                                        + (3 if use_hit_distance else 0)
                                        + (3 if eff_normal_grad else 0)
                                    )
                                    n_pfac = 4 if pinhole_inline else 1

                                    _eval_pair = _build_eval_pair(
                                        _ld_f=_ld_f,
                                        c0_f32=c0_f32,
                                        c0_i1=c0_i1,
                                        c1_f32=c1_f32,
                                        c1_i1=c1_i1,
                                        c_alpha_thr=c_alpha_thr,
                                        c_grd_eps=c_grd_eps,
                                        c_hd_eps=c_hd_eps,
                                        c_max_alpha=c_max_alpha,
                                        c_min_oma=c_min_oma,
                                        c_neg_half_log2e=c_neg_half_log2e,
                                        cdim=cdim,
                                        cm1_f32=cm1_f32,
                                        compute_ray_grad=compute_ray_grad,
                                        eff_normal_grad=eff_normal_grad,
                                        f32=f32,
                                        i1=i1,
                                        k_st=k_st,
                                        n_bn_st=n_bn_st,
                                        n_pfac=n_pfac,
                                        n_sum_f=n_sum_f,
                                        need_tf_vabg=need_tf_vabg,
                                        nor_off=nor_off,
                                        pinhole_inline=pinhole_inline,
                                        pix_lasts=pix_lasts,
                                        pix_rd=pix_rd,
                                        pix_ro=pix_ro,
                                        pix_vns=pix_vns,
                                        pix_vrs=pix_vrs,
                                        sc_off=sc_off,
                                        step_k=step_k,
                                        tf_vabgs=tf_vabgs,
                                        use_hit_distance=use_hit_distance,
                                    )

                                    any_w_p, st_next, s_out, pf0, pf1 = _eval_pair()
                                    vgro_o = s_out[0:3]
                                    gsd_o = s_out[3:6]
                                    cur_si = 6
                                    if pinhole_inline:
                                        gs_red: list[Any] = [
                                            (
                                                lambda j=j: math_d.fma(
                                                    _ld_f(9 + j), vgro_o[j], gsd_o[j]
                                                )
                                            )
                                            for j in range(3)
                                        ]
                                        avr_red: list[Any] = [
                                            (
                                                lambda i=i, j=j: math_d.fma(
                                                    pix_rd[0][i],
                                                    pf0[1 + j],
                                                    arith.mulf(pix_rd[1][i], pf1[1 + j]),
                                                )
                                            )
                                            for i in range(3)
                                            for j in range(3)
                                        ]
                                    else:
                                        gs_red = list(gsd_o)
                                        avr_red = list(s_out[cur_si : cur_si + 9])
                                        cur_si += 9
                                    gop_o = s_out[cur_si]
                                    cur_si += 1
                                    gshd_o = s_out[cur_si : cur_si + 3] if use_hit_distance else []
                                    if use_hit_distance:
                                        cur_si += 3
                                    avn_o = s_out[cur_si : cur_si + 3] if eff_normal_grad else []
                                    gcol_red: list[Any] = [
                                        (
                                            lambda c=c: math_d.fma(
                                                pf0[0],
                                                pix_vrs[0][c],
                                                arith.mulf(pf1[0], pix_vrs[1][c]),
                                            )
                                        )
                                        for c in range(n_col_stored)
                                    ]
                                    red_fields: list[Any] = [
                                        *vgro_o,
                                        *gs_red,
                                        *avr_red,
                                        gop_o,
                                        *gcol_red,
                                        *gshd_o,
                                        *avn_o,
                                    ]
                                    _mlir_warp_reduce_store_packed(
                                        any_w_p,
                                        red_fields,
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
                                        group_sz=8,
                                    )
                                    scf.yield_(st_next)
                                with ir.InsertionPoint(if_gk.else_block):
                                    scf.yield_(k_st)
                                scf.yield_(list(if_gk.results))
                            scf.yield_(list(k_loop.results))
                        with ir.InsertionPoint(if_active_w.else_block):
                            scf.yield_(w_floats)

                        if is_t8:
                            _flush_eval3d_t8(cur_off_i32)
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                _ptx_bar_warp_sync()
                                scf.yield_([])
                        else:
                            assert cur_whit_base_i32 is not None
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                scf.yield_([])
                            gpu_d.barrier()
                            _flush_eval3d_t16(cur_off_i32, cur_whit_base_i32)
                            if_b2 = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_b2.then_block):
                                gpu_d.barrier()
                                scf.yield_([])
                        scf.yield_([next_step, nxt_buf, *list(if_active_w.results)])

                    if compute_ray_grad:
                        w_end = list(w_loop.results[2:])
                        scf.yield_(w_end[st_f_cnt - 12 :])
                    else:
                        scf.yield_([])
                if compute_ray_grad:
                    with ir.InsertionPoint(if_has_work.else_block):
                        scf.yield_([c0_f32] * 12)
                    rg_final = list(if_has_work.results)

            # Epilogue: fused ray / pinhole camera gradients (ZERO 2nd pass!)
            if compute_ray_grad:
                assert g_ro_ir is not None
                if pinhole_inline:
                    gp = [c0_f32] * 16
                    dy_p = arith.subf(py_f, cy_c)
                    u1 = arith.mulf(dy_p, inv_fy)
                    u1_sq_p1 = math_d.fma(u1, u1, c1_f32)
                    for p in range(2):
                        if_ok = scf.IfOp(pix_rok[p], [f32] * 16, has_else=True)
                        with ir.InsertionPoint(if_ok.then_block):
                            gro_a0, gro_a1, gro_a2 = rg_final[p * 6 : p * 6 + 3]
                            grd_a0, grd_a1, grd_a2 = rg_final[p * 6 + 3 : p * 6 + 6]
                            dx_p = arith.subf(px_fs[p], cx_c)
                            u0 = arith.mulf(dx_p, inv_fx)
                            inv_d = _ptx_rsqrt_approx(math_d.fma(u0, u0, u1_sq_p1))
                            dc0 = arith.mulf(u0, inv_d)
                            dc1 = arith.mulf(u1, inv_d)
                            dc2 = inv_d
                            g_dc0 = math_d.fma(
                                cr[0], grd_a0, math_d.fma(cr[3], grd_a1, arith.mulf(cr[6], grd_a2))
                            )
                            g_dc1 = math_d.fma(
                                cr[1], grd_a0, math_d.fma(cr[4], grd_a1, arith.mulf(cr[7], grd_a2))
                            )
                            g_dc2 = math_d.fma(
                                cr[2], grd_a0, math_d.fma(cr[5], grd_a1, arith.mulf(cr[8], grd_a2))
                            )
                            dot_gdc = math_d.fma(
                                g_dc0, dc0, math_d.fma(g_dc1, dc1, arith.mulf(g_dc2, dc2))
                            )
                            neg_dgdc = arith.negf(dot_gdc)
                            g_u0 = arith.mulf(math_d.fma(neg_dgdc, dc0, g_dc0), inv_d)
                            g_u1 = arith.mulf(math_d.fma(neg_dgdc, dc1, g_dc1), inv_d)
                            d_gp = [
                                gro_a0,
                                gro_a1,
                                gro_a2,
                                arith.mulf(grd_a0, dc0),
                                arith.mulf(grd_a0, dc1),
                                arith.mulf(grd_a0, dc2),
                                arith.mulf(grd_a1, dc0),
                                arith.mulf(grd_a1, dc1),
                                arith.mulf(grd_a1, dc2),
                                arith.mulf(grd_a2, dc0),
                                arith.mulf(grd_a2, dc1),
                                arith.mulf(grd_a2, dc2),
                                arith.mulf(g_u0, dx_p),
                                arith.mulf(g_u1, dy_p),
                                arith.mulf(arith.negf(g_u0), inv_fx),
                                arith.mulf(arith.negf(g_u1), inv_fy),
                            ]
                            scf.yield_([arith.addf(gp[j], d_gp[j]) for j in range(16)])
                        with ir.InsertionPoint(if_ok.else_block):
                            scf.yield_(gp)
                        gp = list(if_ok.results)

                    # 16-shuffle butterfly-packed warp reduction
                    level: list[ir.Value] = list(gp)
                    for step in range(5):
                        bit = 4 - step
                        delta = 1 << bit
                        if step < 4:
                            half = len(level) // 2
                            shifted = (
                                lane if bit == 0 else arith.shrui(lane, arith.constant(i32, bit))
                            )
                            upper = arith.cmpi(
                                arith.CmpIPredicate.ne, arith.andi(shifted, c1_i32), c0_i32
                            )
                            merged: list[ir.Value] = []
                            for j in range(half):
                                a_v, b_v = level[j], level[j + half]
                                keep = arith.select(upper, b_v, a_v)
                                send = arith.select(upper, a_v, b_v)
                                merged.append(arith.addf(keep, _shfl_bfly(send, delta)))
                            level = merged
                        else:
                            level = [arith.addf(level[0], _shfl_bfly(level[0], delta))]
                    if is_t8:
                        if_cam_em = scf.IfOp(
                            arith.andi(
                                arith.cmpi(
                                    arith.CmpIPredicate.eq, arith.andi(lane, c1_i32), c0_i32
                                ),
                                arith.cmpf(arith.CmpFPredicate.ONE, level[0], c0_f32),
                            )
                        )
                        with ir.InsertionPoint(if_cam_em.then_block):
                            k_c_i32 = arith.shrui(lane, c1_i32)
                            cam_base_i32 = arith.muli(img_id, arith.constant(i32, 16))
                            _emit_atomic_add_elem(
                                g_ro_ir, arith.addi(cam_base_i32, k_c_i32), level[0], True
                            )
                            scf.yield_([])
                    else:
                        assert b_cam is not None
                        if_cam_st = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, arith.andi(lane, c1_i32), c0_i32)
                        )
                        with ir.InsertionPoint(if_cam_st.then_block):
                            k_c_i32 = arith.shrui(lane, c1_i32)
                            s_off_i32 = arith.addi(
                                arith.shli(warp, arith.constant(i32, 4)), k_c_i32
                            )
                            _ptx_st_shared_f32(level[0], _smem_addr_u32(b_cam, s_off_i32))
                            scf.yield_([])
                        gpu_d.barrier()
                        if_cam_fl = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, 16))
                        )
                        with ir.InsertionPoint(if_cam_fl.then_block):
                            c_u32 = _smem_addr_u32(b_cam, tid_i32)
                            acc_c = _ptx_ld_shared_f32(c_u32, 0)
                            for w in range(1, 4):
                                acc_c = arith.addf(acc_c, _ptx_ld_shared_f32(c_u32, w * 16 * 4))
                            if_nz_c = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, acc_c, c0_f32))
                            with ir.InsertionPoint(if_nz_c.then_block):
                                cam_base_i32 = arith.muli(img_id, arith.constant(i32, 16))
                                _emit_atomic_add_elem(
                                    g_ro_ir, arith.addi(cam_base_i32, tid_i32), acc_c, True
                                )
                                scf.yield_([])
                            scf.yield_([])
                else:
                    assert g_rd_ir is not None
                    for p, (in_p, pix_p) in enumerate(((in0, pix0_idx), (in1, pix1_idx))):
                        if_st_rg = scf.IfOp(in_p)
                        with ir.InsertionPoint(if_st_rg.then_block):
                            p3 = arith.muli(pix_p, arith.constant(idx_ty, 3))
                            for j in range(3):
                                v_ro = arith.select(pix_rok[p], rg_final[p * 6 + j], c0_f32)
                                v_rd = arith.select(pix_rok[p], rg_final[p * 6 + 3 + j], c0_f32)
                                off_j = p3 if j == 0 else arith.addi(p3, arith.constant(idx_ty, j))
                                memref_d.store(v_ro, g_ro_ir, [off_j])
                                memref_d.store(v_rd, g_rd_ir, [off_j])
                            scf.yield_([])
            if use_split:
                _cta_ir_stack.close()

        _run_bwd_eval3d(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    if is_t8:
        scratch_list = [
            plgpu.SMEM((4 * 2 * chunk_sz * smem_stride,), jnp.float32),
            plgpu.SMEM((4 * 4 * chunk_sz,), jnp.int32),
            plgpu.SMEM((4 * chunk_sz * grad_stride,), jnp.float32),
            plgpu.SMEM((4 * chunk_sz,), jnp.int32),
        ]
    else:
        scratch_list = [
            plgpu.SMEM((2 * chunk_sz * smem_stride,), jnp.float32),
            plgpu.SMEM((4 * chunk_sz,), jnp.int32),
            plgpu.SMEM((4 * chunk_sz * grad_stride,), jnp.float32),
            plgpu.SMEM((2 * 4 * chunk_sz,), jnp.int32),
            plgpu.SMEM((4,), jnp.int32),
        ]
        if has_bg:
            scratch_list.append(plgpu.SMEM((4 * cdim,), jnp.float32))
        if compute_ray_grad and pinhole_inline:
            scratch_list.append(plgpu.SMEM((4 * 16,), jnp.float32))

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in out_sizes),
        grid=(grid_tiles,),
        input_output_aliases={n_ro + i: i for i in range(n_alias)},
        scratch_types=tuple(scratch_list),
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(*ro_arrays, *zero_bufs)
    gm, gq, gs, gcol, gop = res[:5]
    cur_r = 5
    gbg = res[cur_r] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    if has_bg:
        cur_r += 1
    if compute_ray_grad:
        g_ro = res[cur_r]
        cur_r += 1
        g_rd = res[cur_r] if direct_ray_out else jnp.zeros_like(rd_1d)
    else:
        g_ro = jnp.zeros_like(ro_1d)
        g_rd = jnp.zeros_like(rd_1d)
    return gm, gq, gs, gcol, gop, gbg, g_ro, g_rd
