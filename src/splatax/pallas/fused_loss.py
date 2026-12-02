"""Pallas Mosaic GPU single-pass 2D SMEM fused 11x11 L1 + SSIM loss and gradient kernel."""

from __future__ import annotations

import jax
import jax.numpy as jnp
from jax import Array
from jax.experimental import pallas as pl
from jax.experimental.mosaic import gpu as mgpu
from jax.experimental.pallas import mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, scf
from jaxlib.mlir.dialects import gpu as gpu_d
from jaxlib.mlir.dialects import math as math_d
from jaxlib.mlir.dialects import memref as memref_d

from ._mgpu import (
    _extract_splat,
    _ptx_abs,
    _ptx_cp_async_4,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_rcp_approx,
    mgpu_call,
    mgpu_program_id,
)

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
    gx_tiles = pl.cdiv(width, _TILE_W)
    gy_tiles = pl.cdiv(height, _TILE_H)
    image_size = _IMAGE_H * _IMAGE_W  # 1872
    stat_size = _STAT_H * _STAT_W  # 1092
    rsum_size = _IMAGE_H * _STAT_W  # 1512
    blur_size = _STAT_H * _BLUR_STRIDE  # 858
    first_elems = max(2 * image_size, 3 * stat_size)  # 3744
    second_elems = max(5 * rsum_size, 3 * blur_size)  # 7560

    row_groups = _STAT_W // _ROW_SUMS  # 7
    n_rsum_tasks = _IMAGE_H * row_groups  # 252 <= 256
    col_groups = (_STAT_H + _COLUMN_SUMS - 1) // _COLUMN_SUMS  # 6
    n_stat_tasks = _STAT_W * col_groups  # 252 <= 256
    blur_groups = _TILE_W // _ROW_PARTIALS  # 8
    n_blur_tasks = _STAT_H * blur_groups  # 208 <= 256
    copy_rows = _THREADS // _IMAGE_W  # 4
    copy_threads = copy_rows * _IMAGE_W  # 208
    copy_iters = _IMAGE_H // copy_rows  # 9 (exact: 4 * 9 = 36)

    weight_ssim_py = -0.2 / float(width * height * 3)
    l1_scale_py = 0.8 / float(width * height * 3)

    def kernel(p_ref, t_ref, bloss_ref, grad_ref, first_sm, second_sm, wloss_sm):
        by_arg = mgpu_program_id(0)
        bx_arg = mgpu_program_id(1)

        @plgpu.inline_mgpu(
            arg_types=(
                plgpu.RefType(write=False),
                plgpu.RefType(write=False),
                plgpu.RefType(read=False),
                plgpu.RefType(read=False),
                plgpu.RefType(),
                plgpu.RefType(),
                plgpu.RefType(),
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_loss(ctx, pr, tr, bloss_r, gr, s_first, s_second, s_wl, bx_fa, by_fa):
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
            c_gx_tiles = arith.constant(i32, gx_tiles)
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
            c_u8s = arith.constant(f32, 1.0 / 255.0)
            gauss_c = [arith.constant(f32, g) for g in _GAUSS]

            # Keep only loop-carried / shared scalars outside ch_loop to minimize live registers.
            c_img_w = arith.constant(i32, _IMAGE_W)
            c_img_sz_idx = arith.constant(idx_ty, image_size)

            def _emit_copy_tiles(c_val: ir.Value) -> None:
                do_copy = arith.cmpi(
                    arith.CmpIPredicate.ult, tid_i32, arith.constant(i32, copy_threads)
                )
                if_cp = scf.IfOp(do_copy)
                with ir.InsertionPoint(if_cp.then_block):
                    col_ld = arith.remui(tid_i32, c_img_w)
                    r0_ld = arith.divui(tid_i32, c_img_w)
                    gx_ld = arith.addi(x0, arith.subi(col_ld, arith.constant(i32, 2 * _RADIUS)))
                    in_x_ld = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, gx_ld, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, gx_ld, c_w),
                    )
                    for step_r in range(copy_iters):
                        r_v = (
                            r0_ld
                            if step_r == 0
                            else arith.addi(r0_ld, arith.constant(i32, step_r * copy_rows))
                        )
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
                        s_off = arith.index_cast(
                            idx_ty, arith.addi(arith.muli(r_v, c_img_w), col_ld)
                        )
                        _ptx_cp_async_4(s_first, s_off, pr, p_i64, sz_i32)
                        s_off_t = arith.addi(c_img_sz_idx, s_off)
                        if uint8_target:
                            if_u8 = scf.IfOp(in_xy, [f32], has_else=True)
                            with ir.InsertionPoint(if_u8.then_block):
                                u8v = memref_d.load(tr, [arith.index_cast(idx_ty, p_valid)])
                                scf.yield_(
                                    [arith.mulf(arith.uitofp(f32, arith.extui(i32, u8v)), c_u8s)]
                                )
                            with ir.InsertionPoint(if_u8.else_block):
                                scf.yield_([c0_f32])
                            memref_d.store(if_u8.results[0], s_first, [s_off_t])
                        else:
                            _ptx_cp_async_4(s_first, s_off_t, tr, p_i64, sz_i32)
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

                # 2. Horizontal sums (36 x 42): 252 tasks in 1 wave; precompute a^2, b^2, a*b once!
                if_rsum = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.ult, tid_i32, arith.constant(i32, n_rsum_tasks))
                )
                with ir.InsertionPoint(if_rsum.then_block):
                    sum_row = arith.divui(tid_i32, arith.constant(i32, row_groups))
                    sum_col = arith.muli(
                        arith.remui(tid_i32, arith.constant(i32, row_groups)),
                        arith.constant(i32, _ROW_SUMS),
                    )
                    row_base = arith.muli(sum_row, c_img_w)
                    rsums = [[c0_f32] * _ROW_SUMS for _ in range(5)]
                    for i in range(_ROW_SUMS + _TAPS - 1):
                        col_i = arith.addi(sum_col, arith.constant(i32, i))
                        off_a = arith.index_cast(idx_ty, arith.addi(row_base, col_i))
                        av = memref_d.load(s_first, [off_a])
                        bv = memref_d.load(s_first, [arith.addi(c_img_sz_idx, off_a)])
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
                    rs_row_base = arith.muli(sum_row, arith.constant(i32, _STAT_W))
                    for o in range(_ROW_SUMS):
                        base_o = arith.index_cast(
                            idx_ty,
                            arith.addi(rs_row_base, arith.addi(sum_col, arith.constant(i32, o))),
                        )
                        for q in range(5):
                            q_off = (
                                base_o
                                if q == 0
                                else arith.addi(arith.constant(idx_ty, q * rsum_size), base_o)
                            )
                            memref_d.store(rsums[q][o], s_second, [q_off])
                    scf.yield_([])

                # 3. Save pixels needed after s_first is overwritten by partials.
                do_stat = arith.cmpi(
                    arith.CmpIPredicate.ult, tid_i32, arith.constant(i32, n_stat_tasks)
                )
                stat_col = arith.remui(tid_i32, arith.constant(i32, _STAT_W))
                stat_row = arith.muli(
                    arith.divui(tid_i32, arith.constant(i32, _STAT_W)),
                    arith.constant(i32, _COLUMN_SUMS),
                )
                if_spix = scf.IfOp(do_stat, [f32] * (2 * _COLUMN_SUMS), has_else=True)
                with ir.InsertionPoint(if_spix.then_block):
                    sp_vals: list[ir.Value] = []
                    col_sh = arith.addi(stat_col, arith.constant(i32, _RADIUS))
                    for r in range(_COLUMN_SUMS):
                        row_r = arith.addi(stat_row, arith.constant(i32, r))
                        if_r = scf.IfOp(
                            arith.cmpi(
                                arith.CmpIPredicate.slt, row_r, arith.constant(i32, _STAT_H)
                            ),
                            [f32, f32],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_r.then_block):
                            r_im = arith.addi(row_r, arith.constant(i32, _RADIUS))
                            off_im = arith.index_cast(
                                idx_ty, arith.addi(arith.muli(r_im, c_img_w), col_sh)
                            )
                            scf.yield_(
                                [
                                    memref_d.load(s_first, [off_im]),
                                    memref_d.load(s_first, [arith.addi(c_img_sz_idx, off_im)]),
                                ]
                            )
                        with ir.InsertionPoint(if_r.else_block):
                            scf.yield_([c0_f32, c0_f32])
                        sp_vals.extend(if_r.results)
                    scf.yield_(sp_vals)
                with ir.InsertionPoint(if_spix.else_block):
                    scf.yield_([c0_f32] * (2 * _COLUMN_SUMS))
                stat_pix = list(if_spix.results)

                out_col = lane_i32
                out_row = arith.muli(warp_i32, arith.constant(i32, _COLUMN_PARTIALS))
                out_pix_a: list[ir.Value] = []
                out_pix_b: list[ir.Value] = []
                out_col_im = arith.addi(out_col, arith.constant(i32, 2 * _RADIUS))
                for r in range(_COLUMN_PARTIALS):
                    r_im = arith.addi(out_row, arith.constant(i32, r + 2 * _RADIUS))
                    off_im = arith.index_cast(
                        idx_ty, arith.addi(arith.muli(r_im, c_img_w), out_col_im)
                    )
                    out_pix_a.append(memref_d.load(s_first, [off_im]))
                    out_pix_b.append(memref_d.load(s_first, [arith.addi(c_img_sz_idx, off_im)]))

                gpu_d.barrier()

                # 4. Vertical window stats + SSIM partials & loss (252 tasks in 1 wave).
                if_stat = scf.IfOp(do_stat, [f32], has_else=True)
                with ir.InsertionPoint(if_stat.then_block):
                    gx_st = arith.addi(x0, arith.subi(stat_col, arith.constant(i32, _RADIUS)))
                    in_x_st = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, gx_st, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, gx_st, c_w),
                    )
                    in_cx_st = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, stat_col, arith.constant(i32, _RADIUS)),
                        arith.cmpi(
                            arith.CmpIPredicate.slt,
                            stat_col,
                            arith.constant(i32, _RADIUS + _TILE_W),
                        ),
                    )
                    sums = [[c0_f32] * _COLUMN_SUMS for _ in range(5)]
                    for i in range(_COLUMN_SUMS + _TAPS - 1):
                        row_i = arith.addi(stat_row, arith.constant(i32, i))
                        if i < _TAPS:
                            # stat_row <= 25 guarantees row_i <= 35 < _IMAGE_H (36) statically!
                            base_ri = arith.index_cast(
                                idx_ty,
                                arith.addi(
                                    arith.muli(row_i, arith.constant(i32, _STAT_W)), stat_col
                                ),
                            )
                            for q in range(5):
                                q_off = (
                                    base_ri
                                    if q == 0
                                    else arith.addi(arith.constant(idx_ty, q * rsum_size), base_ri)
                                )
                                val_q = memref_d.load(s_second, [q_off])
                                for r in range(_COLUMN_SUMS):
                                    tap = i - r
                                    if 0 <= tap < _TAPS:
                                        sums[q][r] = math_d.fma(val_q, gauss_c[tap], sums[q][r])
                        else:
                            if_ri = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, row_i, arith.constant(i32, _IMAGE_H)
                                ),
                                [f32] * 5,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_ri.then_block):
                                base_ri = arith.index_cast(
                                    idx_ty,
                                    arith.addi(
                                        arith.muli(row_i, arith.constant(i32, _STAT_W)), stat_col
                                    ),
                                )
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            s_second,
                                            [
                                                base_ri
                                                if q == 0
                                                else arith.addi(
                                                    arith.constant(idx_ty, q * rsum_size), base_ri
                                                )
                                            ],
                                        )
                                        for q in range(5)
                                    ]
                                )
                            with ir.InsertionPoint(if_ri.else_block):
                                scf.yield_([c0_f32] * 5)
                            for q in range(5):
                                val_q = if_ri.results[q]
                                for r in range(_COLUMN_SUMS):
                                    tap = i - r
                                    if 0 <= tap < _TAPS:
                                        sums[q][r] = math_d.fma(val_q, gauss_c[tap], sums[q][r])

                    loss_st = loss_acc
                    for r in range(_COLUMN_SUMS):
                        row_r = arith.addi(stat_row, arith.constant(i32, r))
                        if_r = scf.IfOp(
                            arith.cmpi(
                                arith.CmpIPredicate.slt, row_r, arith.constant(i32, _STAT_H)
                            ),
                            [f32],
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_r.then_block):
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
                            b_d = arith.addf(
                                arith.addf(arith.subf(xx, mx2), arith.subf(yy, my2)), c_c2
                            )
                            cc_n = arith.addf(arith.mulf(c2_f32, mxmy), c_c1)
                            dd_n = arith.addf(arith.mulf(c2_f32, arith.subf(xy, mxmy)), c_c2)
                            gy_st = arith.addi(y0, arith.subi(row_r, arith.constant(i32, _RADIUS)))
                            in_im = arith.andi(
                                in_x_st,
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sge, gy_st, c0_i32),
                                    arith.cmpi(arith.CmpIPredicate.slt, gy_st, c_h),
                                ),
                            )
                            if_in = scf.IfOp(in_im, [f32, f32, f32, f32], has_else=True)
                            with ir.InsertionPoint(if_in.then_block):
                                inv_a = _ptx_rcp_approx(a_d)
                                inv_b = _ptx_rcp_approx(b_d)
                                inv_ab = arith.mulf(inv_a, inv_b)
                                ssim_v = arith.mulf(arith.mulf(cc_n, dd_n), inv_ab)
                                w_ab = arith.mulf(inv_ab, c_wt)
                                w_ssim = arith.mulf(ssim_v, c_wt)
                                p0 = arith.addf(
                                    arith.mulf(
                                        arith.mulf(arith.mulf(c2_f32, my), arith.subf(dd_n, cc_n)),
                                        w_ab,
                                    ),
                                    arith.mulf(
                                        arith.mulf(arith.mulf(c2_f32, mx), w_ssim),
                                        arith.subf(inv_b, inv_a),
                                    ),
                                )
                                p1 = arith.mulf(arith.subf(c0_f32, w_ssim), inv_b)
                                p2 = arith.mulf(arith.mulf(c2_f32, cc_n), w_ab)
                                in_center = arith.andi(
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
                                )
                                if_ctr = scf.IfOp(in_center, [f32], has_else=True)
                                with ir.InsertionPoint(if_ctr.then_block):
                                    l1_v = _ptx_abs(
                                        arith.subf(stat_pix[2 * r], stat_pix[2 * r + 1])
                                    )
                                    pix_loss = arith.addf(
                                        arith.mulf(c02_f32, arith.subf(c1_f32, ssim_v)),
                                        arith.mulf(c08_f32, l1_v),
                                    )
                                    scf.yield_([arith.addf(loss_st, pix_loss)])
                                with ir.InsertionPoint(if_ctr.else_block):
                                    scf.yield_([loss_st])
                                scf.yield_([p0, p1, p2, if_ctr.results[0]])
                            with ir.InsertionPoint(if_in.else_block):
                                scf.yield_([c0_f32, c0_f32, c0_f32, loss_st])

                            p_off = arith.index_cast(
                                idx_ty,
                                arith.addi(
                                    arith.muli(row_r, arith.constant(i32, _STAT_W)), stat_col
                                ),
                            )
                            memref_d.store(if_in.results[0], s_first, [p_off])
                            memref_d.store(
                                if_in.results[1],
                                s_first,
                                [arith.addi(arith.constant(idx_ty, stat_size), p_off)],
                            )
                            memref_d.store(
                                if_in.results[2],
                                s_first,
                                [arith.addi(arith.constant(idx_ty, 2 * stat_size), p_off)],
                            )
                            scf.yield_([if_in.results[3]])
                        with ir.InsertionPoint(if_r.else_block):
                            scf.yield_([loss_st])
                        loss_st = if_r.results[0]
                    scf.yield_([loss_st])
                with ir.InsertionPoint(if_stat.else_block):
                    scf.yield_([loss_acc])
                loss_next = if_stat.results[0]
                gpu_d.barrier()

                # 5. Horizontal blur of partials (26 x 32 -> 208 tasks in 1 wave).
                if_blur = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.ult, tid_i32, arith.constant(i32, n_blur_tasks))
                )
                with ir.InsertionPoint(if_blur.then_block):
                    blur_row = arith.divui(tid_i32, arith.constant(i32, blur_groups))
                    blur_col = arith.muli(
                        arith.remui(tid_i32, arith.constant(i32, blur_groups)),
                        arith.constant(i32, _ROW_PARTIALS),
                    )
                    bsums = [[c0_f32] * _ROW_PARTIALS for _ in range(3)]
                    p_row_base = arith.muli(blur_row, arith.constant(i32, _STAT_W))
                    for i in range(_ROW_PARTIALS + _TAPS - 1):
                        p_off = arith.index_cast(
                            idx_ty,
                            arith.addi(p_row_base, arith.addi(blur_col, arith.constant(i32, i))),
                        )
                        p0_v = memref_d.load(s_first, [p_off])
                        p1_v = memref_d.load(
                            s_first, [arith.addi(arith.constant(idx_ty, stat_size), p_off)]
                        )
                        p2_v = memref_d.load(
                            s_first, [arith.addi(arith.constant(idx_ty, 2 * stat_size), p_off)]
                        )
                        for o in range(_ROW_PARTIALS):
                            tap = i - o
                            if 0 <= tap < _TAPS:
                                w = gauss_c[tap]
                                bsums[0][o] = math_d.fma(p0_v, w, bsums[0][o])
                                bsums[1][o] = math_d.fma(p1_v, w, bsums[1][o])
                                bsums[2][o] = math_d.fma(p2_v, w, bsums[2][o])
                    bl_row_base = arith.muli(blur_row, arith.constant(i32, _BLUR_STRIDE))
                    for o in range(_ROW_PARTIALS):
                        b_off = arith.index_cast(
                            idx_ty,
                            arith.addi(bl_row_base, arith.addi(blur_col, arith.constant(i32, o))),
                        )
                        memref_d.store(bsums[0][o], s_second, [b_off])
                        memref_d.store(
                            bsums[1][o],
                            s_second,
                            [arith.addi(arith.constant(idx_ty, blur_size), b_off)],
                        )
                        memref_d.store(
                            bsums[2][o],
                            s_second,
                            [arith.addi(arith.constant(idx_ty, 2 * blur_size), b_off)],
                        )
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
                c_bstride = arith.constant(i32, _BLUR_STRIDE)
                for i in range(_COLUMN_PARTIALS + _TAPS - 1):
                    row_b = arith.addi(out_row, arith.constant(i32, i))
                    b_off = arith.index_cast(
                        idx_ty, arith.addi(arith.muli(row_b, c_bstride), out_col)
                    )
                    b0 = memref_d.load(s_second, [b_off])
                    b1 = memref_d.load(
                        s_second, [arith.addi(arith.constant(idx_ty, blur_size), b_off)]
                    )
                    b2 = memref_d.load(
                        s_second, [arith.addi(arith.constant(idx_ty, 2 * blur_size), b_off)]
                    )
                    for r in range(_COLUMN_PARTIALS):
                        tap = i - r
                        if 0 <= tap < _TAPS:
                            w = gauss_c[tap]
                            s0_a[r] = math_d.fma(b0, w, s0_a[r])
                            s1_a[r] = math_d.fma(b1, w, s1_a[r])
                            s2_a[r] = math_d.fma(b2, w, s2_a[r])

                px_out = arith.addi(x0, out_col)
                in_x_out = arith.cmpi(arith.CmpIPredicate.slt, px_out, c_w)
                for r in range(_COLUMN_PARTIALS):
                    py_out = arith.addi(y0, arith.addi(out_row, arith.constant(i32, r)))
                    in_out = arith.andi(in_x_out, arith.cmpi(arith.CmpIPredicate.slt, py_out, c_h))
                    if_wr = scf.IfOp(in_out)
                    with ir.InsertionPoint(if_wr.then_block):
                        av = out_pix_a[r]
                        bv = out_pix_b[r]
                        gt_s = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGT, av, bv), c1_f32, c0_f32
                        )
                        sgn = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, av, bv), cm1_f32, gt_s
                        )
                        g_val = arith.addf(
                            arith.addf(
                                arith.addf(s0_a[r], arith.mulf(arith.mulf(c2_f32, av), s1_a[r])),
                                arith.mulf(bv, s2_a[r]),
                            ),
                            arith.mulf(c_l1s, sgn),
                        )
                        g_off = arith.addi(
                            arith.muli(arith.addi(arith.muli(py_out, c_w), px_out), c3_i32), c_ch
                        )
                        memref_d.store(g_val, gr, [arith.index_cast(idx_ty, g_off)])
                        scf.yield_([])

                scf.yield_([loss_next])

            # 7. Reduce loss across 256 threads (8 warps) -> block_loss[by * gx + bx]
            loss_sum = ch_loop.results[0]
            for delta in (16, 8, 4, 2, 1):
                loss_sum = arith.addf(loss_sum, mgpu.utils.shfl_bfly(loss_sum, delta))
            if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32))
            with ir.InsertionPoint(if_l0.then_block):
                memref_d.store(loss_sum, s_wl, [arith.index_cast(idx_ty, warp_i32)])
                scf.yield_([])
            gpu_d.barrier()
            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                tot = memref_d.load(s_wl, [arith.constant(idx_ty, 0)])
                for w in range(1, _WARPS):
                    tot = arith.addf(tot, memref_d.load(s_wl, [arith.constant(idx_ty, w)]))
                blk_i = arith.index_cast(idx_ty, arith.addi(arith.muli(by, c_gx_tiles), bx))
                memref_d.store(tot, bloss_r, [blk_i])
                scf.yield_([])

        _run_loss(p_ref, t_ref, bloss_ref, grad_ref, first_sm, second_sm, wloss_sm, bx_arg, by_arg)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((gx_tiles * gy_tiles,), jnp.float32),
            jax.ShapeDtypeStruct((height * width * 3,), jnp.float32),
        ),
        grid=(gy_tiles, gx_tiles),
        scratch_types=(
            plgpu.SMEM((first_elems,), jnp.float32),
            plgpu.SMEM((second_elems,), jnp.float32),
            plgpu.SMEM((_WARPS,), jnp.float32),
        ),
        num_threads=2,
        compiler_params=plgpu.CompilerParams(reduction_scratch_bytes=0),
    )(pred_1d, tgt_1d)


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

    blk_loss, grad = _single_pass_fused_loss_pallas(p_1d, t_1d, height, width, uint8_target)
    return jnp.sum(blk_loss) / jnp.float32(prediction.size), grad.reshape(prediction.shape)


__all__ = ["fused_loss_and_grad_pallas"]
