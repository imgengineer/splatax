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
from jaxlib.mlir.dialects import memref as memref_d

from ._mgpu import _extract_splat, mgpu_call, mgpu_program_id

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
_THREADS = 128
_WARPS = _THREADS // 32  # 4
_ROW_SUMS = 6
_COLUMN_SUMS = 5
_ROW_PARTIALS = 4
_COLUMN_PARTIALS = 4


def _single_pass_fused_loss_pallas(
    pred_1d: Array,
    tgt_1d: Array,
    height: int,
    width: int,
    uint8_target: bool,
) -> tuple[Array, Array]:
    """Single-pass 32x16 SMEM-resident L1+SSIM forward loss and image gradient."""
    gx_tiles = pl.cdiv(width, _TILE_W)
    gy_tiles = pl.cdiv(height, _TILE_H)
    image_size = _IMAGE_H * _IMAGE_W  # 1872
    stat_size = _STAT_H * _STAT_W  # 1092
    rsum_size = _IMAGE_H * _STAT_W  # 1512
    blur_size = _STAT_H * _BLUR_STRIDE  # 858
    first_elems = max(2 * image_size, 3 * stat_size)  # 3744
    second_elems = max(5 * rsum_size, 3 * blur_size)  # 7560

    row_groups = _STAT_W // _ROW_SUMS  # 7
    n_rsum_tasks = _IMAGE_H * row_groups  # 252
    col_groups = (_STAT_H + _COLUMN_SUMS - 1) // _COLUMN_SUMS  # 6
    n_stat_tasks = _STAT_W * col_groups  # 252
    blur_groups = _TILE_W // _ROW_PARTIALS  # 8
    n_blur_tasks = _STAT_H * blur_groups  # 208

    weight_ssim_py = -0.2 / float(width * height * 3)
    l1_scale_py = 0.8 / float(width * height * 3)

    def kernel(p_ref, t_ref, bloss_ref, grad_ref, first_sm, second_sm, wloss_sm):
        bx_arg = mgpu_program_id(0)
        by_arg = mgpu_program_id(1)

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
            f32 = ir.F32Type.get()

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            bx = _extract_splat(bx_fa)
            by = _extract_splat(by_fa)
            tid_i32 = arith.index_cast(i32, tid)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))

            c0_i32 = arith.constant(i32, 0)
            c3_i32 = arith.constant(i32, 3)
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

            out_col_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            out_row_base_i32 = arith.muli(warp_i32, arith.constant(i32, _COLUMN_PARTIALS))

            ch_loop = scf.ForOp(c0_i32, c3_i32, arith.constant(i32, 1), [c0_f32])
            with ir.InsertionPoint(ch_loop.body):
                c_ch = ch_loop.induction_variable
                loss_acc = ch_loop.inner_iter_args[0]

                # 1. Load 36x52 channel tiles (with 0-padding outside image) into s_first
                ld_loop = scf.ForOp(
                    tid_i32, arith.constant(i32, image_size), arith.constant(i32, _THREADS)
                )
                with ir.InsertionPoint(ld_loop.body):
                    t_px = ld_loop.induction_variable
                    r_ld = arith.divui(t_px, arith.constant(i32, _IMAGE_W))
                    c_ld = arith.remui(t_px, arith.constant(i32, _IMAGE_W))
                    gx_ld = arith.addi(x0, arith.subi(c_ld, arith.constant(i32, 2 * _RADIUS)))
                    gy_ld = arith.addi(y0, arith.subi(r_ld, arith.constant(i32, 2 * _RADIUS)))
                    in_x = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, gx_ld, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, gx_ld, c_w),
                    )
                    in_y = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, gy_ld, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, gy_ld, c_h),
                    )
                    if_ok = scf.IfOp(arith.andi(in_x, in_y), [f32, f32], has_else=True)
                    with ir.InsertionPoint(if_ok.then_block):
                        p_off = arith.addi(
                            arith.muli(arith.addi(arith.muli(gy_ld, c_w), gx_ld), c3_i32), c_ch
                        )
                        p_idx = arith.index_cast(idx_ty, p_off)
                        xv = memref_d.load(pr, [p_idx])
                        if uint8_target:
                            yv = arith.mulf(
                                arith.uitofp(f32, arith.extui(i32, memref_d.load(tr, [p_idx]))),
                                c_u8s,
                            )
                        else:
                            yv = memref_d.load(tr, [p_idx])
                        scf.yield_([xv, yv])
                    with ir.InsertionPoint(if_ok.else_block):
                        scf.yield_([c0_f32, c0_f32])
                    t_idx = arith.index_cast(idx_ty, t_px)
                    memref_d.store(if_ok.results[0], s_first, [t_idx])
                    memref_d.store(
                        if_ok.results[1],
                        s_first,
                        [arith.addi(arith.constant(idx_ty, image_size), t_idx)],
                    )
                    scf.yield_([])
                gpu_d.barrier()

                # 2. Horizontal sums (36 x 42): 252 tasks in 2 waves of 128 threads
                for wave in range((n_rsum_tasks + _THREADS - 1) // _THREADS):
                    task = arith.addi(arith.constant(i32, wave * _THREADS), tid_i32)
                    in_tk = arith.cmpi(
                        arith.CmpIPredicate.slt, task, arith.constant(i32, n_rsum_tasks)
                    )
                    if_rs = scf.IfOp(in_tk)
                    with ir.InsertionPoint(if_rs.then_block):
                        s_row = arith.divui(task, arith.constant(i32, row_groups))
                        s_col = arith.muli(
                            arith.remui(task, arith.constant(i32, row_groups)),
                            arith.constant(i32, _ROW_SUMS),
                        )
                        base_src = arith.addi(
                            arith.muli(s_row, arith.constant(i32, _IMAGE_W)), s_col
                        )
                        xs_arr = []
                        ys_arr = []
                        for i in range(_ROW_SUMS + _TAPS - 1):
                            si = arith.index_cast(
                                idx_ty, arith.addi(base_src, arith.constant(i32, i))
                            )
                            xs_arr.append(memref_d.load(s_first, [si]))
                            ys_arr.append(
                                memref_d.load(
                                    s_first, [arith.addi(arith.constant(idx_ty, image_size), si)]
                                )
                            )
                        base_dst = arith.addi(
                            arith.muli(s_row, arith.constant(i32, _STAT_W)), s_col
                        )
                        for o in range(_ROW_SUMS):
                            sx = sx2 = sy = sy2 = sxy = c0_f32
                            for d in range(_TAPS):
                                gw = gauss_c[d]
                                ax = xs_arr[o + d]
                                byv = ys_arr[o + d]
                                sx = arith.addf(sx, arith.mulf(ax, gw))
                                sx2 = arith.addf(sx2, arith.mulf(arith.mulf(ax, ax), gw))
                                sy = arith.addf(sy, arith.mulf(byv, gw))
                                sy2 = arith.addf(sy2, arith.mulf(arith.mulf(byv, byv), gw))
                                sxy = arith.addf(sxy, arith.mulf(arith.mulf(ax, byv), gw))
                            d_idx = arith.index_cast(
                                idx_ty, arith.addi(base_dst, arith.constant(i32, o))
                            )
                            for q, val in enumerate((sx, sx2, sy, sy2, sxy)):
                                memref_d.store(
                                    val,
                                    s_second,
                                    [arith.addi(arith.constant(idx_ty, q * rsum_size), d_idx)],
                                )
                        scf.yield_([])

                # 3. Cache the 4 output tile pixels per thread before overwriting s_first
                out_xs: list[ir.Value] = []
                out_ys: list[ir.Value] = []
                for r in range(_COLUMN_PARTIALS):
                    r_off = arith.addi(out_row_base_i32, arith.constant(i32, r + 2 * _RADIUS))
                    c_off = arith.addi(out_col_i32, arith.constant(i32, 2 * _RADIUS))
                    p_idx = arith.index_cast(
                        idx_ty, arith.addi(arith.muli(r_off, arith.constant(i32, _IMAGE_W)), c_off)
                    )
                    out_xs.append(memref_d.load(s_first, [p_idx]))
                    out_ys.append(
                        memref_d.load(
                            s_first, [arith.addi(arith.constant(idx_ty, image_size), p_idx)]
                        )
                    )
                gpu_d.barrier()

                # 4. Vertical window sums & SSIM partials (26 x 42): 252 tasks in 2 waves
                for wave in range((n_stat_tasks + _THREADS - 1) // _THREADS):
                    task = arith.addi(arith.constant(i32, wave * _THREADS), tid_i32)
                    in_tk = arith.cmpi(
                        arith.CmpIPredicate.slt, task, arith.constant(i32, n_stat_tasks)
                    )
                    if_st = scf.IfOp(in_tk, [f32], has_else=True)
                    with ir.InsertionPoint(if_st.then_block):
                        st_col = arith.remui(task, arith.constant(i32, _STAT_W))
                        st_row = arith.muli(
                            arith.divui(task, arith.constant(i32, _STAT_W)),
                            arith.constant(i32, _COLUMN_SUMS),
                        )
                        sums = [[c0_f32 for _ in range(_COLUMN_SUMS)] for _ in range(5)]
                        for i in range(_COLUMN_SUMS + _TAPS - 1):
                            row_i = arith.addi(st_row, arith.constant(i32, i))
                            if_ri = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, row_i, arith.constant(i32, _IMAGE_H)
                                ),
                                [f32] * 5,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_ri.then_block):
                                rs_off = arith.index_cast(
                                    idx_ty,
                                    arith.addi(
                                        arith.muli(row_i, arith.constant(i32, _STAT_W)), st_col
                                    ),
                                )
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            s_second,
                                            [
                                                arith.addi(
                                                    arith.constant(idx_ty, q * rsum_size), rs_off
                                                )
                                            ],
                                        )
                                        for q in range(5)
                                    ]
                                )
                            with ir.InsertionPoint(if_ri.else_block):
                                scf.yield_([c0_f32] * 5)
                            rvals = if_ri.results
                            for r in range(_COLUMN_SUMS):
                                if 0 <= i - r < _TAPS:
                                    gw = gauss_c[i - r]
                                    for q in range(5):
                                        sums[q][r] = arith.addf(
                                            sums[q][r], arith.mulf(rvals[q], gw)
                                        )

                        gx_st = arith.addi(x0, arith.subi(st_col, arith.constant(i32, _RADIUS)))
                        in_gx = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sge, gx_st, c0_i32),
                            arith.cmpi(arith.CmpIPredicate.slt, gx_st, c_w),
                        )
                        in_tile_x = arith.andi(
                            arith.cmpi(
                                arith.CmpIPredicate.sge, st_col, arith.constant(i32, _RADIUS)
                            ),
                            arith.cmpi(
                                arith.CmpIPredicate.slt,
                                st_col,
                                arith.constant(i32, _RADIUS + _TILE_W),
                            ),
                        )

                        ssim_loss_w = loss_acc if wave == 0 else c0_f32
                        for r in range(_COLUMN_SUMS):
                            sr_r = arith.addi(st_row, arith.constant(i32, r))
                            if_sr = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.slt, sr_r, arith.constant(i32, _STAT_H)
                                ),
                                [f32],
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_sr.then_block):
                                mx, xx, my, yy, xy = (sums[q][r] for q in range(5))
                                gy_st = arith.addi(
                                    y0, arith.subi(sr_r, arith.constant(i32, _RADIUS))
                                )
                                in_gy = arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sge, gy_st, c0_i32),
                                    arith.cmpi(arith.CmpIPredicate.slt, gy_st, c_h),
                                )
                                if_img = scf.IfOp(
                                    arith.andi(in_gx, in_gy),
                                    [f32, f32, f32, f32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_img.then_block):
                                    mx2 = arith.mulf(mx, mx)
                                    my2 = arith.mulf(my, my)
                                    mxmy = arith.mulf(mx, my)
                                    a = arith.addf(arith.addf(mx2, my2), c_c1)
                                    b = arith.addf(
                                        arith.addf(arith.subf(xx, mx2), arith.subf(yy, my2)), c_c2
                                    )
                                    cc = arith.addf(arith.mulf(c2_f32, mxmy), c_c1)
                                    dd = arith.addf(arith.mulf(c2_f32, arith.subf(xy, mxmy)), c_c2)
                                    inv_a = mgpu.utils.inline_ptx(
                                        "rcp.approx.ftz.f32 $0, $1;", a, result_types=f32
                                    )
                                    inv_b = mgpu.utils.inline_ptx(
                                        "rcp.approx.ftz.f32 $0, $1;", b, result_types=f32
                                    )
                                    inv_ab = arith.mulf(inv_a, inv_b)
                                    ssim = arith.mulf(arith.mulf(cc, dd), inv_ab)
                                    t0 = arith.mulf(
                                        arith.mulf(c2_f32, my),
                                        arith.mulf(arith.subf(dd, cc), inv_ab),
                                    )
                                    t1 = arith.mulf(
                                        arith.mulf(c2_f32, mx),
                                        arith.mulf(ssim, arith.subf(inv_b, inv_a)),
                                    )
                                    p0 = arith.mulf(arith.addf(t0, t1), c_wt)
                                    p1 = arith.mulf(arith.negf(arith.mulf(ssim, inv_b)), c_wt)
                                    p2 = arith.mulf(
                                        arith.mulf(arith.mulf(c2_f32, cc), inv_ab), c_wt
                                    )
                                    in_tile_y = arith.andi(
                                        arith.cmpi(
                                            arith.CmpIPredicate.sge,
                                            sr_r,
                                            arith.constant(i32, _RADIUS),
                                        ),
                                        arith.cmpi(
                                            arith.CmpIPredicate.slt,
                                            sr_r,
                                            arith.constant(i32, _RADIUS + _TILE_H),
                                        ),
                                    )
                                    l_inc = arith.select(
                                        arith.andi(in_tile_x, in_tile_y),
                                        arith.mulf(c02_f32, arith.subf(c1_f32, ssim)),
                                        c0_f32,
                                    )
                                    scf.yield_([p0, p1, p2, l_inc])
                                with ir.InsertionPoint(if_img.else_block):
                                    scf.yield_([c0_f32, c0_f32, c0_f32, c0_f32])

                                pt_idx = arith.index_cast(
                                    idx_ty,
                                    arith.addi(
                                        arith.muli(sr_r, arith.constant(i32, _STAT_W)), st_col
                                    ),
                                )
                                for k in range(3):
                                    memref_d.store(
                                        if_img.results[k],
                                        s_first,
                                        [arith.addi(arith.constant(idx_ty, k * stat_size), pt_idx)],
                                    )
                                scf.yield_([arith.addf(ssim_loss_w, if_img.results[3])])
                            with ir.InsertionPoint(if_sr.else_block):
                                scf.yield_([ssim_loss_w])
                            ssim_loss_w = if_sr.results[0]
                        scf.yield_([ssim_loss_w])
                    with ir.InsertionPoint(if_st.else_block):
                        scf.yield_([loss_acc if wave == 0 else c0_f32])
                    loss_acc = (
                        if_st.results[0] if wave == 0 else arith.addf(loss_acc, if_st.results[0])
                    )
                gpu_d.barrier()

                # 5. Horizontal partial blur (26 x 32): 208 tasks in 2 waves
                for wave in range((n_blur_tasks + _THREADS - 1) // _THREADS):
                    task = arith.addi(arith.constant(i32, wave * _THREADS), tid_i32)
                    in_tk = arith.cmpi(
                        arith.CmpIPredicate.slt, task, arith.constant(i32, n_blur_tasks)
                    )
                    if_bl = scf.IfOp(in_tk)
                    with ir.InsertionPoint(if_bl.then_block):
                        b_row = arith.divui(task, arith.constant(i32, blur_groups))
                        b_col = arith.muli(
                            arith.remui(task, arith.constant(i32, blur_groups)),
                            arith.constant(i32, _ROW_PARTIALS),
                        )
                        p_src_base = arith.addi(
                            arith.muli(b_row, arith.constant(i32, _STAT_W)), b_col
                        )
                        p_dst_base = arith.addi(
                            arith.muli(b_row, arith.constant(i32, _BLUR_STRIDE)), b_col
                        )
                        for k in range(3):
                            k_src = arith.constant(idx_ty, k * stat_size)
                            k_dst = arith.constant(idx_ty, k * blur_size)
                            vals = [
                                memref_d.load(
                                    s_first,
                                    [
                                        arith.addi(
                                            k_src,
                                            arith.index_cast(
                                                idx_ty,
                                                arith.addi(p_src_base, arith.constant(i32, i)),
                                            ),
                                        )
                                    ],
                                )
                                for i in range(_ROW_PARTIALS + _TAPS - 1)
                            ]
                            for o in range(_ROW_PARTIALS):
                                v = c0_f32
                                for d in range(_TAPS):
                                    v = arith.addf(v, arith.mulf(vals[o + d], gauss_c[d]))
                                memref_d.store(
                                    v,
                                    s_second,
                                    [
                                        arith.addi(
                                            k_dst,
                                            arith.index_cast(
                                                idx_ty,
                                                arith.addi(p_dst_base, arith.constant(i32, o)),
                                            ),
                                        )
                                    ],
                                )
                        scf.yield_([])
                gpu_d.barrier()

                # 6. Vertical partial blur + L1 loss + image gradient store (4 pixels / thread)
                px_out = arith.addi(x0, out_col_i32)
                in_px = arith.cmpi(arith.CmpIPredicate.slt, px_out, c_w)
                for r in range(_COLUMN_PARTIALS):
                    py_local = arith.addi(out_row_base_i32, arith.constant(i32, r))
                    py_out = arith.addi(y0, py_local)
                    in_py = arith.cmpi(arith.CmpIPredicate.slt, py_out, c_h)
                    if_out = scf.IfOp(arith.andi(in_px, in_py), [f32], has_else=True)
                    with ir.InsertionPoint(if_out.then_block):
                        s0 = s1 = s2 = c0_f32
                        for d in range(_TAPS):
                            b_idx = arith.index_cast(
                                idx_ty,
                                arith.addi(
                                    arith.muli(
                                        arith.addi(py_local, arith.constant(i32, d)),
                                        arith.constant(i32, _BLUR_STRIDE),
                                    ),
                                    out_col_i32,
                                ),
                            )
                            gw = gauss_c[d]
                            s0 = arith.addf(
                                s0,
                                arith.mulf(memref_d.load(s_second, [b_idx]), gw),
                            )
                            s1 = arith.addf(
                                s1,
                                arith.mulf(
                                    memref_d.load(
                                        s_second,
                                        [arith.addi(arith.constant(idx_ty, blur_size), b_idx)],
                                    ),
                                    gw,
                                ),
                            )
                            s2 = arith.addf(
                                s2,
                                arith.mulf(
                                    memref_d.load(
                                        s_second,
                                        [arith.addi(arith.constant(idx_ty, 2 * blur_size), b_idx)],
                                    ),
                                    gw,
                                ),
                            )
                        ax_v, by_v = out_xs[r], out_ys[r]
                        diff = arith.subf(ax_v, by_v)
                        abs_d = mgpu.utils.inline_ptx("abs.f32 $0, $1;", diff, result_types=f32)
                        gt = arith.cmpf(arith.CmpFPredicate.OGT, ax_v, by_v)
                        lt = arith.cmpf(arith.CmpFPredicate.OLT, ax_v, by_v)
                        sgn = arith.select(gt, c1_f32, arith.select(lt, cm1_f32, c0_f32))
                        grad_v = arith.addf(
                            arith.addf(s0, arith.mulf(arith.mulf(c2_f32, ax_v), s1)),
                            arith.addf(arith.mulf(by_v, s2), arith.mulf(c_l1s, sgn)),
                        )
                        g_off = arith.addi(
                            arith.muli(arith.addi(arith.muli(py_out, c_w), px_out), c3_i32), c_ch
                        )
                        memref_d.store(grad_v, gr, [arith.index_cast(idx_ty, g_off)])
                        scf.yield_([arith.addf(loss_acc, arith.mulf(c08_f32, abs_d))])
                    with ir.InsertionPoint(if_out.else_block):
                        scf.yield_([loss_acc])
                    loss_acc = if_out.results[0]
                gpu_d.barrier()
                scf.yield_([loss_acc])

            # 7. Reduce per-tile loss across all 128 threads once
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
        grid=(gx_tiles, gy_tiles),
        scratch_types=(
            plgpu.SMEM((first_elems,), jnp.float32),
            plgpu.SMEM((second_elems,), jnp.float32),
            plgpu.SMEM((_WARPS,), jnp.float32),
        ),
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
