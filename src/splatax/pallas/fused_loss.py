# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU single-pass 2D SMEM fused 11x11 L1 + SSIM loss and gradient kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.pallas import cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, math as math_d, memref as memref_d, scf

from .._math import _fixed_order_sum
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _extract_splat,
    _ptx_abs,
    _ptx_bar_warp_sync,
    _ptx_cp_async_4_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ld_shared_f32,
    _ptx_rcp_approx,
    _ptx_st_shared_f32,
    _smem_addr_u32,
    _smem_base_u32,
    mgpu_call,
    mgpu_planar_snake_2d,
    mgpu_program_id,
)
from ._mlir_math import _mlir_warp_sum_f32

_GAUSS = (
    0.001028380123898387,
    0.0075987582094967365,
    0.036000773310661316,
    0.10936068743467331,
    0.21300552785396576,
    0.26601171493530273,
    0.21300552785396576,
    0.10936068743467331,
    0.036000773310661316,
    0.0075987582094967365,
    0.001028380123898387,
)
_RADIUS = 5
_TAPS = 2 * _RADIUS + 1  # 11
_TILE_W, _TILE_H = 32, 16
_STAT_W, _STAT_H = _TILE_W + 2 * _RADIUS, _TILE_H + 2 * _RADIUS  # 42, 26
_IMAGE_W, _IMAGE_H = _STAT_W + 2 * _RADIUS, _STAT_H + 2 * _RADIUS  # 52, 36
_BLUR_STRIDE = _TILE_W + 1  # 33 (bank-conflict padded)
_THREADS = 256
_WARPS = _THREADS // 32  # 8
_ROW_SUMS = 6
_COLUMN_SUMS = 5
_ROW_PARTIALS = 4
_COLUMN_PARTIALS = 2


def _single_pass_fused_loss_pallas(
    pred_1d: Array,
    tgt_1d: Array,
    height: int,
    width: int,
    uint8_target: bool,
) -> tuple[Array, Array]:
    """Single-pass 256-thread 32x16 SMEM-resident L1+SSIM forward loss and image gradient."""
    gx_tiles = cdiv(width, _TILE_W)
    gy_tiles = cdiv(height, _TILE_H)
    image_size = _IMAGE_H * _IMAGE_W  # 1872
    stat_pad_h = ((_STAT_H + _COLUMN_SUMS - 1) // _COLUMN_SUMS) * _COLUMN_SUMS  # 30
    stat_size = stat_pad_h * _STAT_W + 4  # 1264 (+4 floats lets tid 252..255 write branchlessly)
    rsum_size = _IMAGE_H * _STAT_W  # 1512
    blur_size = _STAT_H * _BLUR_STRIDE  # 858
    first_elems = max(2 * image_size, 3 * stat_size)  # 3792 (15.17 KB)
    second_elems = max(5 * rsum_size, 3 * blur_size)  # 7560 (30.24 KB)

    row_groups = _STAT_W // _ROW_SUMS  # 7
    n_rsum_tasks = _IMAGE_H * row_groups  # 252 <= 256
    blur_groups = _TILE_W // _ROW_PARTIALS  # 8
    n_blur_tasks = _STAT_H * blur_groups  # 208 <= 256
    copy_rows = _THREADS // _IMAGE_W  # 4
    copy_threads = copy_rows * _IMAGE_W  # 208

    weight_ssim_py = -0.2 / float(width * height * 3)
    l1_scale_py = 0.8 / float(width * height * 3)
    inv_size_py = 1.0 / float(width * height * 3)

    def kernel(p_ref, t_ref, loss_ref, grad_ref, first_sm, second_sm, wloss_sm):
        # 2D L2-friendly snake tiling across (gy_tiles, gx_tiles) maximizes 20-row halo reuse.
        by_arg, bx_arg = mgpu_planar_snake_2d(mgpu_program_id(0), gy_tiles, gx_tiles, tile_width=8)

        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RO,
                _REF_WO,
                _REF_WO,
                _REF_RW,
                _REF_RW,
                _REF_RW,
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_loss(ctx, pr, tr, loss_r, gr, s_first, s_second, s_wl, bx_fa, by_fa):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            bx = _extract_splat(bx_fa)
            by = _extract_splat(by_fa)
            tid_i32 = arith.index_cast(i32, tid)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))

            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c2_i32 = arith.constant(i32, 2)
            c3_i32 = arith.constant(i32, 3)
            c4_i32 = arith.constant(i32, 4)
            c_w = arith.constant(i32, width)
            c_h = arith.constant(i32, height)
            x0 = arith.muli(bx, arith.constant(i32, _TILE_W))
            y0 = arith.muli(by, arith.constant(i32, _TILE_H))

            c0_f32 = arith.constant(f32, 0.0)
            c1_f32 = arith.constant(f32, 1.0)
            cm1_f32 = arith.constant(f32, -1.0)
            c2_f32 = arith.constant(f32, 2.0)
            c02_f32 = arith.constant(f32, 0.2)
            c08_f32 = arith.constant(f32, 0.8)
            c_c1 = arith.constant(f32, 0.0001)
            c_c2 = arith.constant(f32, 0.0009)
            c_wt = arith.constant(f32, weight_ssim_py)
            c_l1s = arith.constant(f32, l1_scale_py)
            c_invs = arith.constant(f32, inv_size_py)
            c_u8s = arith.constant(f32, 1.0 / 255.0)
            gauss_c = [arith.constant(f32, g) for g in _GAUSS]

            # 32-bit SMEM base addresses: eliminates 64-bit %rd address regs & add.s64!
            b_first = _smem_base_u32(s_first)
            b_second = _smem_base_u32(s_second)
            b_wl = _smem_base_u32(s_wl)
            c_img_w = arith.constant(i32, _IMAGE_W)
            c_stat_w = arith.constant(i32, _STAT_W)
            c_bstride = arith.constant(i32, _BLUR_STRIDE)
            img_plane_b = image_size * 4
            rsum_plane_b = rsum_size * 4
            stat_plane_b = stat_size * 4
            blur_plane_b = blur_size * 4

            def _emit_copy_tiles(c_val: ir.Value) -> None:
                do_copy = arith.cmpi(
                    arith.CmpIPredicate.ult, tid_i32, arith.constant(i32, copy_threads)
                )
                if_cp = scf.IfOp(do_copy)
                with ir.InsertionPoint(if_cp.then_block):
                    r0_ld = arith.divui(tid_i32, c_img_w)
                    col_ld = arith.subi(tid_i32, arith.muli(r0_ld, c_img_w))
                    gx_ld = arith.addi(x0, arith.subi(col_ld, arith.constant(i32, 2 * _RADIUS)))
                    in_x_ld = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, gx_ld, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, gx_ld, c_w),
                    )
                    r_loop = scf.ForOp(
                        r0_ld, arith.constant(i32, _IMAGE_H), arith.constant(i32, copy_rows)
                    )
                    with ir.InsertionPoint(r_loop.body):
                        r_v = r_loop.induction_variable
                        gy_ld = arith.addi(y0, arith.subi(r_v, arith.constant(i32, 2 * _RADIUS)))
                        in_xy = arith.andi(
                            in_x_ld,
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sge, gy_ld, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.slt, gy_ld, c_h),
                            ),
                        )
                        p_valid = arith.addi(
                            arith.muli(arith.addi(arith.muli(gy_ld, c_w), gx_ld), c3_i32), c_val
                        )
                        p_safe = arith.select(in_xy, p_valid, c_val)
                        p_i64 = arith.extsi(i64, p_safe)
                        sz_i32 = arith.select(in_xy, c4_i32, c0_i32)
                        s_addr = _smem_addr_u32(
                            b_first, arith.addi(arith.muli(r_v, c_img_w), col_ld)
                        )
                        _ptx_cp_async_4_u32(s_addr, pr, p_i64, sz_i32)
                        if uint8_target:
                            if_u8 = scf.IfOp(in_xy, [f32], has_else=True)
                            with ir.InsertionPoint(if_u8.then_block):
                                u8v = memref_d.load(tr, [arith.index_cast(idx_ty, p_valid)])
                                scf.yield_(
                                    [arith.mulf(arith.uitofp(f32, arith.extui(i32, u8v)), c_u8s)]
                                )
                            with ir.InsertionPoint(if_u8.else_block):
                                scf.yield_([c0_f32])
                            _ptx_st_shared_f32(if_u8.results[0], s_addr, img_plane_b)
                        else:
                            _ptx_cp_async_4_u32(s_addr, tr, p_i64, sz_i32, img_plane_b)
                        scf.yield_([])
                    scf.yield_([])
                _ptx_cp_async_commit()

            # Prefetch channel 0 before entering the 3-channel loop.
            _emit_copy_tiles(c0_i32)

            ch_loop = scf.ForOp(c0_i32, c3_i32, c1_i32, [c0_f32])
            with ir.InsertionPoint(ch_loop.body):
                c_ch = ch_loop.induction_variable
                loss_acc = ch_loop.inner_iter_args[0]

                # 1. Wait for current channel's tile prefetch in s_first.
                _ptx_cp_async_wait_all()
                gpu_d.barrier()

                # 2. Horizontal sums (36 x 42): 252 tasks, single-pass with 32-bit SMEM imm offsets.
                do_252 = arith.cmpi(
                    arith.CmpIPredicate.ult, tid_i32, arith.constant(i32, n_rsum_tasks)
                )
                if_rsum = scf.IfOp(do_252)
                with ir.InsertionPoint(if_rsum.then_block):
                    c_rg = arith.constant(i32, row_groups)
                    sum_row = arith.divui(tid_i32, c_rg)
                    sum_col = arith.muli(
                        arith.subi(tid_i32, arith.muli(sum_row, c_rg)),
                        arith.constant(i32, _ROW_SUMS),
                    )
                    s_in = _smem_addr_u32(
                        b_first, arith.addi(arith.muli(sum_row, c_img_w), sum_col)
                    )
                    s_out = _smem_addr_u32(
                        b_second, arith.addi(arith.muli(sum_row, c_stat_w), sum_col)
                    )
                    rsums = [[c0_f32] * _ROW_SUMS for _ in range(5)]
                    for i in range(_ROW_SUMS + _TAPS - 1):
                        av = _ptx_ld_shared_f32(s_in, i * 4)
                        bv = _ptx_ld_shared_f32(s_in, img_plane_b + i * 4)
                        a2 = arith.mulf(av, av)
                        b2 = arith.mulf(bv, bv)
                        ab = arith.mulf(av, bv)
                        for o in range(_ROW_SUMS):
                            tap = i - o
                            if 0 <= tap < _TAPS:
                                w = gauss_c[tap]
                                rsums[0][o] = math_d.fma(av, w, rsums[0][o])
                                rsums[1][o] = math_d.fma(a2, w, rsums[1][o])
                                rsums[2][o] = math_d.fma(bv, w, rsums[2][o])
                                rsums[3][o] = math_d.fma(b2, w, rsums[3][o])
                                rsums[4][o] = math_d.fma(ab, w, rsums[4][o])
                    for o in range(_ROW_SUMS):
                        for q in range(5):
                            _ptx_st_shared_f32(rsums[q][o], s_out, q * rsum_plane_b + o * 4)
                    scf.yield_([])

                # 3. Save only output-tile pixels before s_first is overwritten by partials.
                out_col = lane_i32
                out_row = arith.muli(warp_i32, arith.constant(i32, _COLUMN_PARTIALS))
                s_pix = _smem_addr_u32(
                    b_first,
                    arith.addi(
                        arith.muli(arith.addi(out_row, arith.constant(i32, 2 * _RADIUS)), c_img_w),
                        arith.addi(out_col, arith.constant(i32, 2 * _RADIUS)),
                    ),
                )
                out_pix_a = [
                    _ptx_ld_shared_f32(s_pix, r * _IMAGE_W * 4) for r in range(_COLUMN_PARTIALS)
                ]
                out_pix_b = [
                    _ptx_ld_shared_f32(s_pix, img_plane_b + r * _IMAGE_W * 4)
                    for r in range(_COLUMN_PARTIALS)
                ]

                gpu_d.barrier()

                # 4. Vertical window stats + streaming SSIM partials & loss (100% branchless!).
                stat_rg = arith.divui(tid_i32, c_stat_w)
                stat_col = arith.subi(tid_i32, arith.muli(stat_rg, c_stat_w))
                stat_row = arith.muli(stat_rg, arith.constant(i32, _COLUMN_SUMS))
                st_off = arith.addi(arith.muli(stat_row, c_stat_w), stat_col)
                s_st_in_raw = _smem_addr_u32(b_second, st_off)
                s_st_in = arith.select(do_252, s_st_in_raw, b_second)
                s_st_in_hi = arith.select(
                    arith.andi(
                        do_252,
                        arith.cmpi(arith.CmpIPredicate.slt, stat_row, arith.constant(i32, 25)),
                    ),
                    s_st_in_raw,
                    b_second,
                )
                gx_st = arith.addi(x0, arith.subi(stat_col, arith.constant(i32, _RADIUS)))
                in_x_st = arith.andi(
                    do_252,
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, gx_st, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, gx_st, c_w),
                    ),
                )
                in_cx_st = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sge, stat_col, arith.constant(i32, _RADIUS)),
                    arith.cmpi(
                        arith.CmpIPredicate.slt,
                        stat_col,
                        arith.constant(i32, _RADIUS + _TILE_W),
                    ),
                )
                s_st_out = arith.select(
                    do_252,
                    _smem_addr_u32(b_first, st_off),
                    _smem_addr_u32(
                        b_first, arith.addi(arith.constant(i32, _STAT_H * _STAT_W), stat_col)
                    ),
                )
                sums = [[c0_f32] * _COLUMN_SUMS for _ in range(5)]
                loss_st = loss_acc
                for i in range(_COLUMN_SUMS + _TAPS - 1):
                    row_b_off = i * _STAT_W * 4
                    s_ptr_i = s_st_in if i < _TAPS else s_st_in_hi
                    for q in range(5):
                        val_q = _ptx_ld_shared_f32(s_ptr_i, q * rsum_plane_b + row_b_off)
                        for r in range(_COLUMN_SUMS):
                            tap = i - r
                            if 0 <= tap < _TAPS:
                                sums[q][r] = math_d.fma(val_q, gauss_c[tap], sums[q][r])
                    r_done = i - (_TAPS - 1)
                    if r_done >= 0:
                        r = r_done
                        row_r = arith.addi(stat_row, arith.constant(i32, r))
                        mx, xx, my, yy, xy = (
                            sums[0][r],
                            sums[1][r],
                            sums[2][r],
                            sums[3][r],
                            sums[4][r],
                        )
                        mx2 = arith.mulf(mx, mx)
                        my2 = arith.mulf(my, my)
                        mxmy = arith.mulf(mx, my)
                        a_d = arith.addf(arith.addf(mx2, my2), c_c1)
                        b_d = arith.addf(arith.addf(arith.subf(xx, mx2), arith.subf(yy, my2)), c_c2)
                        cc_n = math_d.fma(c2_f32, mxmy, c_c1)
                        dd_n = math_d.fma(c2_f32, arith.subf(xy, mxmy), c_c2)
                        inv_a = _ptx_rcp_approx(a_d)
                        inv_b = _ptx_rcp_approx(b_d)
                        inv_ab = arith.mulf(inv_a, inv_b)
                        ssim_v = arith.mulf(arith.mulf(cc_n, dd_n), inv_ab)
                        w_ab = arith.mulf(inv_ab, c_wt)
                        w_ssim = arith.mulf(ssim_v, c_wt)
                        p0_raw = math_d.fma(
                            arith.mulf(arith.mulf(c2_f32, my), arith.subf(dd_n, cc_n)),
                            w_ab,
                            arith.mulf(
                                arith.mulf(arith.mulf(c2_f32, mx), w_ssim),
                                arith.subf(inv_b, inv_a),
                            ),
                        )
                        p1_raw = arith.mulf(arith.subf(c0_f32, w_ssim), inv_b)
                        p2_raw = arith.mulf(arith.mulf(c2_f32, cc_n), w_ab)
                        gy_st = arith.addi(y0, arith.subi(row_r, arith.constant(i32, _RADIUS)))
                        in_im = arith.andi(
                            in_x_st,
                            arith.andi(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, row_r, arith.constant(i32, _STAT_H)
                                ),
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sge, gy_st, c0_i32),
                                    arith.cmpi(arith.CmpIPredicate.slt, gy_st, c_h),
                                ),
                            ),
                        )
                        in_center = arith.andi(
                            in_im,
                            arith.andi(
                                in_cx_st,
                                arith.andi(
                                    arith.cmpi(
                                        arith.CmpIPredicate.sge,
                                        row_r,
                                        arith.constant(i32, _RADIUS),
                                    ),
                                    arith.cmpi(
                                        arith.CmpIPredicate.slt,
                                        row_r,
                                        arith.constant(i32, _RADIUS + _TILE_H),
                                    ),
                                ),
                            ),
                        )
                        pix_loss = arith.mulf(c02_f32, arith.subf(c1_f32, ssim_v))
                        loss_st = arith.addf(loss_st, arith.select(in_center, pix_loss, c0_f32))
                        r_b_off = r * _STAT_W * 4
                        _ptx_st_shared_f32(arith.select(in_im, p0_raw, c0_f32), s_st_out, r_b_off)
                        _ptx_st_shared_f32(
                            arith.select(in_im, p1_raw, c0_f32),
                            s_st_out,
                            stat_plane_b + r_b_off,
                        )
                        _ptx_st_shared_f32(
                            arith.select(in_im, p2_raw, c0_f32),
                            s_st_out,
                            2 * stat_plane_b + r_b_off,
                        )
                loss_next = loss_st
                gpu_d.barrier()

                # 5. Horizontal blur of partials (26 x 32 -> 208 tasks in 1 wave).
                if_blur = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.ult, tid_i32, arith.constant(i32, n_blur_tasks))
                )
                with ir.InsertionPoint(if_blur.then_block):
                    c_bg = arith.constant(i32, blur_groups)
                    blur_row = arith.divui(tid_i32, c_bg)
                    blur_col = arith.muli(
                        arith.subi(tid_i32, arith.muli(blur_row, c_bg)),
                        arith.constant(i32, _ROW_PARTIALS),
                    )
                    s_p_in = _smem_addr_u32(
                        b_first, arith.addi(arith.muli(blur_row, c_stat_w), blur_col)
                    )
                    s_b_out = _smem_addr_u32(
                        b_second, arith.addi(arith.muli(blur_row, c_bstride), blur_col)
                    )
                    bsums = [[c0_f32] * _ROW_PARTIALS for _ in range(3)]
                    for i in range(_ROW_PARTIALS + _TAPS - 1):
                        p0_v = _ptx_ld_shared_f32(s_p_in, i * 4)
                        p1_v = _ptx_ld_shared_f32(s_p_in, stat_plane_b + i * 4)
                        p2_v = _ptx_ld_shared_f32(s_p_in, 2 * stat_plane_b + i * 4)
                        for o in range(_ROW_PARTIALS):
                            tap = i - o
                            if 0 <= tap < _TAPS:
                                w = gauss_c[tap]
                                bsums[0][o] = math_d.fma(p0_v, w, bsums[0][o])
                                bsums[1][o] = math_d.fma(p1_v, w, bsums[1][o])
                                bsums[2][o] = math_d.fma(p2_v, w, bsums[2][o])
                    for o in range(_ROW_PARTIALS):
                        _ptx_st_shared_f32(bsums[0][o], s_b_out, o * 4)
                        _ptx_st_shared_f32(bsums[1][o], s_b_out, blur_plane_b + o * 4)
                        _ptx_st_shared_f32(bsums[2][o], s_b_out, 2 * blur_plane_b + o * 4)
                    scf.yield_([])
                gpu_d.barrier()

                # Pipeline next channel's GMEM -> s_first prefetch concurrently with Stage 6!
                if_nxt = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, c_ch, c2_i32))
                with ir.InsertionPoint(if_nxt.then_block):
                    _emit_copy_tiles(arith.addi(c_ch, c1_i32))
                    scf.yield_([])

                # 6. Streaming vertical blur of partials (12 unique rows = 36 SMEM loads/thread).
                s0_a = [c0_f32] * _COLUMN_PARTIALS
                s1_a = [c0_f32] * _COLUMN_PARTIALS
                s2_a = [c0_f32] * _COLUMN_PARTIALS
                s_b_in = _smem_addr_u32(
                    b_second, arith.addi(arith.muli(out_row, c_bstride), out_col)
                )
                for i in range(_COLUMN_PARTIALS + _TAPS - 1):
                    rb_off = i * _BLUR_STRIDE * 4
                    b0 = _ptx_ld_shared_f32(s_b_in, rb_off)
                    b1 = _ptx_ld_shared_f32(s_b_in, blur_plane_b + rb_off)
                    b2 = _ptx_ld_shared_f32(s_b_in, 2 * blur_plane_b + rb_off)
                    for r in range(_COLUMN_PARTIALS):
                        tap = i - r
                        if 0 <= tap < _TAPS:
                            w = gauss_c[tap]
                            s0_a[r] = math_d.fma(b0, w, s0_a[r])
                            s1_a[r] = math_d.fma(b1, w, s1_a[r])
                            s2_a[r] = math_d.fma(b2, w, s2_a[r])

                px_out = arith.addi(x0, out_col)
                in_x_out = arith.cmpi(arith.CmpIPredicate.slt, px_out, c_w)
                loss_ch_end = loss_next
                for r in range(_COLUMN_PARTIALS):
                    py_out = arith.addi(y0, arith.addi(out_row, arith.constant(i32, r)))
                    in_out = arith.andi(in_x_out, arith.cmpi(arith.CmpIPredicate.slt, py_out, c_h))
                    if_wr = scf.IfOp(in_out, [f32], has_else=True)
                    with ir.InsertionPoint(if_wr.then_block):
                        av = out_pix_a[r]
                        bv = out_pix_b[r]
                        l1_v = _ptx_abs(arith.subf(av, bv))
                        gt_s = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, av, bv), c1_f32, c0_f32
                        )
                        sgn = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, av, bv), cm1_f32, gt_s
                        )
                        g_val = math_d.fma(
                            c_l1s,
                            sgn,
                            math_d.fma(
                                bv,
                                s2_a[r],
                                math_d.fma(arith.mulf(c2_f32, av), s1_a[r], s0_a[r]),
                            ),
                        )
                        g_off = arith.addi(
                            arith.muli(arith.addi(arith.muli(py_out, c_w), px_out), c3_i32), c_ch
                        )
                        # Keep image grad write-back cached in L2 for immediate rasterize_bwd read.
                        memref_d.store(g_val, gr, [arith.index_cast(idx_ty, g_off)])
                        scf.yield_([math_d.fma(c08_f32, l1_v, loss_ch_end)])
                    with ir.InsertionPoint(if_wr.else_block):
                        scf.yield_([loss_ch_end])
                    loss_ch_end = if_wr.results[0]

                scf.yield_([loss_ch_end])

            # 7. Reduce loss across 256 threads (8 warps) -> block_loss[by * gx + bx]
            loss_sum = ch_loop.results[0]
            loss_sum = _mlir_warp_sum_f32(loss_sum)
            if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32))
            with ir.InsertionPoint(if_l0.then_block):
                _ptx_st_shared_f32(loss_sum, _smem_addr_u32(b_wl, warp_i32))
                scf.yield_([])
            gpu_d.barrier()
            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                tot = _ptx_ld_shared_f32(b_wl, 0)
                for w in range(1, _WARPS):
                    tot = arith.addf(tot, _ptx_ld_shared_f32(b_wl, w * 4))
                # One slot per tile, summed in a fixed order by the caller (reproducible loss).
                tile_i = arith.addi(arith.muli(by, arith.constant(i32, gx_tiles)), bx)
                memref_d.store(
                    arith.mulf(tot, c_invs), loss_r, [arith.index_cast(ir.IndexType.get(), tile_i)]
                )
                scf.yield_([])

        _run_loss(p_ref, t_ref, loss_ref, grad_ref, first_sm, second_sm, wloss_sm, bx_arg, by_arg)

    loss_tiles, grad = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((gy_tiles * gx_tiles,), jnp.float32),
            jax.ShapeDtypeStruct((height * width * 3,), jnp.float32),
        ),
        grid=(gy_tiles * gx_tiles,),
        uninit_outputs=True,
        scratch_types=(
            plgpu.SMEM((first_elems,), jnp.float32),
            plgpu.SMEM((second_elems,), jnp.float32),
            plgpu.SMEM((_WARPS,), jnp.float32),
        ),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(pred_1d, tgt_1d)
    return _fixed_order_sum(loss_tiles, axis=0).reshape(1), grad


def fused_loss_and_grad_pallas(prediction: Array, target: Array) -> tuple[Array, Array]:
    """Mean 0.8 * L1 + 0.2 * (1 - SSIM) and its image gradient via single-pass Mosaic GPU."""
    height, width, channels = prediction.shape
    if channels != 3 or target.shape != prediction.shape:
        raise ValueError("L1+SSIM expects matching HWC RGB images")
    if height == 0 or width == 0:
        return jnp.float32(0.0), jnp.zeros_like(prediction, dtype=jnp.float32)
    uint8_target = target.dtype == jnp.uint8
    p_1d = prediction.astype(jnp.float32).reshape(-1)
    t_1d = target.reshape(-1) if uint8_target else target.astype(jnp.float32).reshape(-1)

    loss_1, grad = _single_pass_fused_loss_pallas(p_1d, t_1d, height, width, uint8_target)
    return loss_1[0], grad.reshape(prediction.shape)


def _fused_2dgs_geom_loss_impl(
    raw_colors_1d: Array,
    alphas_1d: Array,
    normals_1d: Array,
    distort_1d: Array,
    k_1d: Array,
    weights_1d: Array,
    *,
    height: int,
    width: int,
    color_stride: int,
) -> tuple[Array, Array]:
    """Single-pass 32x8 SMEM fused 2DGS camera-space normal consistency + distortion loss & grad."""
    tw_b, th_b = 32, 8
    d_w, d_h = tw_b + 2, th_b + 2  # 34, 10
    d_stride = d_w + 1  # 35 (odd stride: zero SMEM bank conflicts)
    d_elems = d_h * d_stride  # 350
    vn_elems = 256 * 3  # 768 (per-warp 96-f32 coalesced store staging)
    gx_tiles = cdiv(width, tw_b)
    gy_tiles = cdiv(height, th_b)
    n_tiles = gy_tiles * gx_tiles
    inv_hw = 1.0 / float(max(height * width, 1))

    def kernel(
        col_ref,
        alp_ref,
        nrm_ref,
        dst_ref,
        k_ref,
        w_ref,
        tile_loss_ref,
        vn_out_ref,
        s_d_ref,
        s_vn_ref,
        s_wl_ref,
    ):
        bx_arg, by_arg = mgpu_planar_snake_2d(mgpu_program_id(0), gx_tiles, gy_tiles)

        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 6,
                _REF_WO,
                _REF_WO,
                *(_REF_RW,) * 3,
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_geom(
            ctx,
            colr,
            alpr,
            nrmr,
            dstr,
            kr,
            wr,
            tlossr,
            vnoutr,
            sdr,
            svnr,
            swlr,
            bx_fa,
            by_fa,
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c2_i32 = arith.constant(i32, 2)
            c3_i32 = arith.constant(i32, 3)
            c32_i32 = arith.constant(i32, 32)
            c_dw = arith.constant(i32, d_w)
            c_ds = arith.constant(i32, d_stride)
            c_w = arith.constant(i32, width)
            c_h = arith.constant(i32, height)
            c_wm1 = arith.constant(i32, width - 1)
            c_hm1 = arith.constant(i32, height - 1)
            c_cs = arith.constant(i32, color_stride)
            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            c_eps_a = arith.constant(f32, 1e-10)
            c_eps_n = arith.constant(f32, 1e-12)
            c_inv_hw = arith.constant(f32, inv_hw)

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            bx = _extract_splat(bx_fa)
            by = _extract_splat(by_fa)
            x0 = arith.muli(bx, c32_i32)
            y0 = arith.muli(by, arith.constant(i32, th_b))

            b_sd = _smem_base_u32(sdr)
            b_svn = _smem_base_u32(svnr)
            b_swl = _smem_base_u32(swlr)

            # Camera intrinsics & positive-clamped loss weights (branchless NaN-safe).
            fx = memref_d.load(kr, [arith.constant(idx_ty, 0)])
            cx = memref_d.load(kr, [arith.constant(idx_ty, 2)])
            fy = memref_d.load(kr, [arith.constant(idx_ty, 4)])
            cy = memref_d.load(kr, [arith.constant(idx_ty, 5)])
            inv_fx = arith.divf(c1_f32, fx)
            inv_fy = arith.divf(c1_f32, fy)
            inv_fxfy = arith.mulf(inv_fx, inv_fy)

            w_n_raw = memref_d.load(wr, [arith.constant(idx_ty, 0)])
            w_d_raw = memref_d.load(wr, [arith.constant(idx_ty, 1)])
            wn_on = arith.cmpf(arith.CmpFPredicate.OGT, w_n_raw, c0_f32)
            wd_on = arith.cmpf(arith.CmpFPredicate.OGT, w_d_raw, c0_f32)
            wn_eff = arith.select(wn_on, w_n_raw, c0_f32)
            wd_eff = arith.select(wd_on, w_d_raw, c0_f32)
            wn_scale = arith.mulf(wn_eff, c_inv_hw)
            wd_scale = arith.mulf(wd_eff, c_inv_hw)
            neg_wn_scale = arith.negf(wn_scale)

            # Stage 34x10 depth tile (d = raw_colors[..., 3] / max(alpha, 1e-10)) into SMEM.
            def _load_halo(k_i32: ir.Value) -> None:
                sy = arith.divui(k_i32, c_dw)
                sx = arith.subi(k_i32, arith.muli(sy, c_dw))
                gy = arith.subi(arith.addi(y0, sy), c1_i32)
                gx = arith.subi(arith.addi(x0, sx), c1_i32)
                in_img = arith.andi(
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, gx, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, gx, c_w),
                    ),
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, gy, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, gy, c_h),
                    ),
                )
                if_h = scf.IfOp(in_img, [f32], has_else=True)
                with ir.InsertionPoint(if_h.then_block):
                    pix = arith.addi(arith.muli(gy, c_w), gx)
                    d_raw = memref_d.load(
                        colr, [arith.index_cast(idx_ty, arith.addi(arith.muli(pix, c_cs), c3_i32))]
                    )
                    a_v = memref_d.load(alpr, [arith.index_cast(idx_ty, pix)])
                    a_safe = arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, a_v, c_eps_a), a_v, c_eps_a
                    )
                    scf.yield_([arith.divf(d_raw, a_safe)])
                with ir.InsertionPoint(if_h.else_block):
                    scf.yield_([c0_f32])
                _ptx_st_shared_f32(
                    if_h.results[0], _smem_addr_u32(b_sd, arith.addi(arith.muli(sy, c_ds), sx), 2)
                )

            _load_halo(tid_i32)
            k_hi = arith.addi(tid_i32, arith.constant(i32, 256))
            if_hi = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, k_hi, arith.constant(i32, d_w * d_h))
            )
            with ir.InsertionPoint(if_hi.then_block):
                _load_halo(k_hi)
                scf.yield_([])
            gpu_d.barrier()

            # Each warp computes one contiguous row of 32 pixels.
            gx = arith.addi(x0, lane_i32)
            gy = arith.addi(y0, warp_i32)
            in_row = arith.cmpi(arith.CmpIPredicate.slt, gy, c_h)
            in_pix = arith.andi(in_row, arith.cmpi(arith.CmpIPredicate.slt, gx, c_w))
            w_vn_off = arith.muli(warp_i32, arith.constant(i32, 96))

            if_p = scf.IfOp(in_pix, [f32], has_else=True)
            with ir.InsertionPoint(if_p.then_block):
                pix = arith.addi(arith.muli(gy, c_w), gx)
                pix_idx = arith.index_cast(idx_ty, pix)
                a_v = memref_d.load(alpr, [pix_idx])
                dist_v = memref_d.load(dstr, [pix_idx])

                in_inner = arith.andi(
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sgt, gx, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, gx, c_wm1),
                    ),
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sgt, gy, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, gy, c_hm1),
                    ),
                )
                if_in = scf.IfOp(in_inner, [f32, f32, f32], has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    sx_c = arith.addi(lane_i32, c1_i32)
                    sy_c = arith.addi(warp_i32, c1_i32)
                    d_up = _ptx_ld_shared_f32(
                        _smem_addr_u32(b_sd, arith.addi(arith.muli(warp_i32, c_ds), sx_c), 2)
                    )
                    d_dn = _ptx_ld_shared_f32(
                        _smem_addr_u32(
                            b_sd,
                            arith.addi(arith.muli(arith.addi(warp_i32, c2_i32), c_ds), sx_c),
                            2,
                        )
                    )
                    row_c = arith.muli(sy_c, c_ds)
                    d_lt = _ptx_ld_shared_f32(_smem_addr_u32(b_sd, arith.addi(row_c, lane_i32), 2))
                    d_rt = _ptx_ld_shared_f32(
                        _smem_addr_u32(b_sd, arith.addi(row_c, arith.addi(lane_i32, c2_i32)), 2)
                    )
                    dd_y = arith.subf(d_dn, d_up)
                    s_y = arith.addf(d_dn, d_up)
                    dd_x = arith.subf(d_rt, d_lt)
                    s_x = arith.addf(d_rt, d_lt)
                    u_v = arith.mulf(
                        arith.subf(arith.addf(arith.sitofp(f32, gx), c05_f32), cx), inv_fx
                    )
                    v_v = arith.mulf(
                        arith.subf(arith.addf(arith.sitofp(f32, gy), c05_f32), cy), inv_fy
                    )
                    cx_n = arith.mulf(arith.mulf(inv_fy, s_y), dd_x)
                    cy_n = arith.mulf(arith.mulf(inv_fx, s_x), dd_y)
                    cz_n = arith.negf(
                        math_d.fma(
                            u_v,
                            cx_n,
                            math_d.fma(v_v, cy_n, arith.mulf(inv_fxfy, arith.mulf(s_x, s_y))),
                        )
                    )
                    n2 = math_d.fma(cz_n, cz_n, math_d.fma(cy_n, cy_n, arith.mulf(cx_n, cx_n)))
                    norm = math_d.sqrt(n2)
                    denom = arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, norm, c_eps_n), norm, c_eps_n
                    )
                    inv_n = arith.divf(a_v, denom)
                    scf.yield_(
                        [arith.mulf(cx_n, inv_n), arith.mulf(cy_n, inv_n), arith.mulf(cz_n, inv_n)]
                    )
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c0_f32, c0_f32, c0_f32])
                nwx, nwy, nwz = if_in.results[0], if_in.results[1], if_in.results[2]

                # Stage v_normals in warp SMEM for coalesced contiguous global flush.
                l3 = arith.addi(w_vn_off, arith.muli(lane_i32, c3_i32))
                _ptx_st_shared_f32(arith.mulf(neg_wn_scale, nwx), _smem_addr_u32(b_svn, l3, 2))
                _ptx_st_shared_f32(
                    arith.mulf(neg_wn_scale, nwy), _smem_addr_u32(b_svn, arith.addi(l3, c1_i32), 2)
                )
                _ptx_st_shared_f32(
                    arith.mulf(neg_wn_scale, nwz), _smem_addr_u32(b_svn, arith.addi(l3, c2_i32), 2)
                )

                p3 = arith.index_cast(idx_ty, arith.muli(pix, c3_i32))
                ncx = memref_d.load(nrmr, [p3])
                ncy = memref_d.load(nrmr, [arith.addi(p3, arith.constant(idx_ty, 1))])
                ncz = memref_d.load(nrmr, [arith.addi(p3, arith.constant(idx_ty, 2))])
                ndot = math_d.fma(ncz, nwz, math_d.fma(ncy, nwy, arith.mulf(ncx, nwx)))
                n_err = arith.subf(c1_f32, ndot)
                pix_loss = math_d.fma(
                    wn_scale,
                    arith.select(wn_on, n_err, c0_f32),
                    arith.mulf(wd_scale, arith.select(wd_on, dist_v, c0_f32)),
                )
                scf.yield_([pix_loss])
            with ir.InsertionPoint(if_p.else_block):
                scf.yield_([c0_f32])
            pix_loss = if_p.results[0]

            # Coalesced row flush of v_normals from warp SMEM to global memory.
            _ptx_bar_warp_sync()
            if_fl = scf.IfOp(in_row)
            with ir.InsertionPoint(if_fl.then_block):
                row_n = arith.minsi(c32_i32, arith.subi(c_w, x0))
                n_f32 = arith.muli(row_n, c3_i32)
                g_row_base = arith.muli(arith.addi(arith.muli(gy, c_w), x0), c3_i32)
                fl_for = scf.ForOp(lane_i32, n_f32, c32_i32)
                with ir.InsertionPoint(fl_for.body):
                    fv_i = fl_for.induction_variable
                    val_vn = _ptx_ld_shared_f32(
                        _smem_addr_u32(b_svn, arith.addi(w_vn_off, fv_i), 2)
                    )
                    memref_d.store(
                        val_vn, vnoutr, [arith.index_cast(idx_ty, arith.addi(g_row_base, fv_i))]
                    )
                    scf.yield_([])
                scf.yield_([])

            # Deterministic tile loss reduction (warp sum -> SMEM -> thread 0).
            w_sum = _mlir_warp_sum_f32(pix_loss)
            if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32))
            with ir.InsertionPoint(if_l0.then_block):
                _ptx_st_shared_f32(w_sum, _smem_addr_u32(b_swl, warp_i32, 2))
                scf.yield_([])
            gpu_d.barrier()
            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                tot = _ptx_ld_shared_f32(b_swl)
                for w_i in range(1, 8):
                    tot = arith.addf(
                        tot, _ptx_ld_shared_f32(_smem_addr_u32(b_swl, arith.constant(i32, w_i), 2))
                    )
                tile_i = arith.addi(arith.muli(by, arith.constant(i32, gx_tiles)), bx)
                memref_d.store(tot, tlossr, [arith.index_cast(idx_ty, tile_i)])
                scf.yield_([])

        _run_geom(
            col_ref,
            alp_ref,
            nrm_ref,
            dst_ref,
            k_ref,
            w_ref,
            tile_loss_ref,
            vn_out_ref,
            s_d_ref,
            s_vn_ref,
            s_wl_ref,
            bx_arg,
            by_arg,
        )

    tile_losses, vn_grad = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_tiles,), jnp.float32),
            jax.ShapeDtypeStruct((height * width * 3,), jnp.float32),
        ),
        grid=(n_tiles,),
        uninit_outputs=True,
        scratch_types=(
            plgpu.SMEM((d_elems,), jnp.float32),
            plgpu.SMEM((vn_elems,), jnp.float32),
            plgpu.SMEM((8,), jnp.float32),
        ),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(raw_colors_1d, alphas_1d, normals_1d, distort_1d, k_1d, weights_1d)
    return _fixed_order_sum(tile_losses, axis=0), vn_grad


@jax.custom_vjp
def fused_2dgs_geom_loss_pallas(
    raw_colors: Array,
    alphas: Array,
    normals_cam: Array,
    distort: Array,
    Ks: Array,
    w_norm: Array,
    w_dist: Array,
) -> Array:
    """Single-pass Pallas 2DGS camera-space normal consistency + distortion loss."""
    h, w = int(alphas.shape[-3]), int(alphas.shape[-2])
    c_stride = int(raw_colors.shape[-1])
    weights = jnp.stack([jnp.asarray(w_norm, jnp.float32), jnp.asarray(w_dist, jnp.float32)])
    loss, _ = _fused_2dgs_geom_loss_impl(
        jax.lax.stop_gradient(raw_colors).astype(jnp.float32).reshape(-1),
        jax.lax.stop_gradient(alphas).astype(jnp.float32).reshape(-1),
        normals_cam.astype(jnp.float32).reshape(-1),
        distort.astype(jnp.float32).reshape(-1),
        Ks.astype(jnp.float32).reshape(-1),
        weights,
        height=h,
        width=w,
        color_stride=c_stride,
    )
    return loss


def _fused_2dgs_geom_loss_fwd(
    raw_colors: Array,
    alphas: Array,
    normals_cam: Array,
    distort: Array,
    Ks: Array,
    w_norm: Array,
    w_dist: Array,
):
    h, w = int(alphas.shape[-3]), int(alphas.shape[-2])
    c_stride = int(raw_colors.shape[-1])
    weights = jnp.stack([jnp.asarray(w_norm, jnp.float32), jnp.asarray(w_dist, jnp.float32)])
    loss, vn_1d = _fused_2dgs_geom_loss_impl(
        jax.lax.stop_gradient(raw_colors).astype(jnp.float32).reshape(-1),
        jax.lax.stop_gradient(alphas).astype(jnp.float32).reshape(-1),
        normals_cam.astype(jnp.float32).reshape(-1),
        distort.astype(jnp.float32).reshape(-1),
        Ks.astype(jnp.float32).reshape(-1),
        weights,
        height=h,
        width=w,
        color_stride=c_stride,
    )
    inv_hw = jnp.float32(1.0 / float(max(h * w, 1)))
    wd_s = (
        jnp.where(
            jnp.asarray(w_dist, jnp.float32) > 0.0,
            jnp.asarray(w_dist, jnp.float32),
            jnp.float32(0.0),
        )
        * inv_hw
    )
    return loss, (
        vn_1d.reshape(normals_cam.shape),
        wd_s,
        distort.shape,
        raw_colors.shape,
        alphas.shape,
        Ks.shape,
    )


def _fused_2dgs_geom_loss_bwd(res, g_loss: Array):
    vn_grad, wd_s, dst_shape, col_shape, alp_shape, k_shape = res
    g_f = g_loss.astype(jnp.float32)
    g_n = vn_grad * g_f
    g_d = jnp.broadcast_to(wd_s * g_f, dst_shape)
    return (
        jnp.broadcast_to(jnp.float32(0.0), col_shape),
        jnp.broadcast_to(jnp.float32(0.0), alp_shape),
        g_n,
        g_d,
        jnp.broadcast_to(jnp.float32(0.0), k_shape),
        jnp.float32(0.0),
        jnp.float32(0.0),
    )


fused_2dgs_geom_loss_pallas.defvjp(_fused_2dgs_geom_loss_fwd, _fused_2dgs_geom_loss_bwd)


__all__ = ["fused_2dgs_geom_loss_pallas", "fused_loss_and_grad_pallas"]
