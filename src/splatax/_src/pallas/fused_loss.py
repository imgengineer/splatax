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

from ._mgpu import mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat
from ._mlir_math import _mlir_warp_sum_f32
from ._ptx import (
    _ptx_abs,
    _ptx_cp_async_4_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_v4_f32,
    _ptx_rcp_approx,
    _ptx_rcp_rn,
    _ptx_st_shared_f32,
    _ptx_st_shared_v4_f32,
    _smem_addr_u32,
    _smem_base_u32,
)
from ._worklist import mgpu_planar_snake_2d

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
_TILE_W = 32
_STEP_H = 16  # Steady-state vertical step (26-row rings = 47.2 KB <= 48 KB -> 2 CTAs/SM)
_RING_H = _STEP_H + 2 * _RADIUS  # 26
_STAT_W = _TILE_W + 2 * _RADIUS  # 42
_IMAGE_W = _STAT_W + 2 * _RADIUS  # 52
_IMAGE_STRIDE = 60  # 15 * 4 (16B aligned + odd float4 stride -> conflict-free LDS.128 in Stage 2!)
_STAT_STRIDE = _STAT_W + 1  # 43 (odd float4 stride -> conflict-free LDS.128/STS.128)
_XY_STRIDE = 44  # 11 * 4 (16B aligned -> STS.128 in Stage 2, conflict-free LDS.32 in Stage 4)
_BLUR_STRIDE = _TILE_W + 1  # 33 (odd float4 stride -> conflict-free LDS.128/STS.128)
_THREADS = 256
_WARPS = _THREADS // 32  # 8
_ROW_SUMS = 4  # 11 col-groups x 16 rows = 176 threads, 4 LDS.128 / 4 outputs (4x fewer MIO!)
_COLUMN_SUMS = 3  # 6 row-groups x 42 cols = 252 threads (98.4% active!), 13 LDS.128 / 3 outputs
_ROW_PARTIALS = 2  # 16 col-groups x 16 rows = 256 threads (100% active!), 12 LDS.128 / 2 outputs
_COLUMN_PARTIALS = 2  # 8 row-groups x 32 cols = 256 threads (100% active!), 12 LDS.128 / 2 outputs


def _fixed_order_sum_pallas(vals_1d: Array) -> Array:
    """Single-CTA bit-exact reproducible sum over a 1D FP32 tile-loss array."""
    n = int(vals_1d.shape[0])
    if n <= 1:
        return vals_1d.reshape(1) if n == 1 else jnp.zeros((1,), dtype=jnp.float32)

    def kernel(in_ref, out_ref, wsum_sm):
        @plgpu.inline_mgpu(arg_types=(_REF_RO, _REF_WO, _REF_RW), return_type=())
        def _run_sum(ctx, ir_in, ir_out, s_w):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, arith.constant(i32, 31))
            c0_i32 = arith.constant(i32, 0)
            c0_f32 = arith.constant(f32, 0.0)
            c_n = arith.constant(i32, n)
            c_step = arith.constant(i32, 256)
            b_sw = _smem_base_u32(s_w)

            loop = scf.ForOp(tid_i32, c_n, c_step, [c0_f32])
            with ir.InsertionPoint(loop.body):
                i_v = loop.induction_variable
                v = memref_d.load(ir_in, [arith.index_cast(idx_ty, i_v)])
                scf.yield_([arith.addf(loop.inner_iter_args[0], v)])
            w_acc = _mlir_warp_sum_f32(loop.results[0])
            if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32))
            with ir.InsertionPoint(if_l0.then_block):
                _ptx_st_shared_f32(w_acc, _smem_addr_u32(b_sw, warp_i32))
                scf.yield_([])
            gpu_d.barrier()
            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                tot = _ptx_ld_shared_f32(b_sw, 0)
                for w in range(1, 8):
                    tot = arith.addf(tot, _ptx_ld_shared_f32(b_sw, w * 4))
                memref_d.store(tot, ir_out, [arith.constant(idx_ty, 0)])
                scf.yield_([])

        _run_sum(in_ref, out_ref, wsum_sm)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((1,), jnp.float32),
        grid=(1,),
        uninit_outputs=True,
        scratch_types=(plgpu.SMEM((8,), jnp.float32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(vals_1d)


def _tile_height(height: int, num_columns: int) -> int:
    """Height of the tiles, a multiple of 16, with which the kernel should end first.

    The shared memory of an SM has room for two blocks, so the tiles run in waves of twice the
    number of SMs. The rows above a tile take about as long as 32 rows more.
    """
    wave = 2 * int(getattr(jax.devices()[0], "core_count", 0) or 128)
    steps = cdiv(height, _STEP_H)

    def duration(n: int) -> int:
        return cdiv(num_columns * cdiv(steps, n), wave) * (n + 2)

    return _STEP_H * min(range(1, steps + 1), key=duration)


def _single_pass_fused_loss_pallas(
    pred_1d: Array,
    tgt_1d: Array,
    height: int,
    width: int,
    uint8_target: bool,
    pred_stride: int = 3,
) -> tuple[Array, Array]:
    """Single-pass 256-thread multi-output sliding-register streaming L1+SSIM loss & grad.

    Streams ``32 x tile_h`` vertical strips in 16-row blocks through 26-row SMEM ring buffers
    (47.2 KB <= 48 KB -> 2 CTAs/SM) while preserving multi-output sliding-register reuse across
    all four 11-tap stages (3x / 4x / 2x / 2x), cutting vertical halo redundancy without
    increasing SMEM LDS pressure.
    """
    gx_tiles = cdiv(width, _TILE_W)
    tile_h = _tile_height(height, gx_tiles)
    n_blocks = tile_h // _STEP_H
    gy_tiles = cdiv(height, tile_h)

    # Single packed 47.2 KB SMEM workspace (47,200 B <= 49,152 B -> 2 CTAs/SM on 100 KB SMEM):
    # - s_rsum_f4: 26 * 43 * 4 f32 (17,888 B, 16B-aligned) ring of (x, x^2, y, y^2)
    # - s_rsum_xy: 26 * 44 f32     ( 4,576 B, 16B-aligned) ring of (xy)
    # - s_blur_f4: 26 * 33 * 4 f32 (13,728 B, 16B-aligned) ring of horizontally blurred partials
    # - s_scratch: max(16*60*2=1920, 16*43*4=2752) = 2,752 f32 (11,008 B, 16B-aligned)
    rsum_f4_floats = _RING_H * _STAT_STRIDE * 4  # 4472
    rsum_xy_floats = _RING_H * _XY_STRIDE  # 1144 (16B-aligned)
    blur_f4_floats = _RING_H * _BLUR_STRIDE * 4  # 3432
    img_plane_floats = _STEP_H * _IMAGE_STRIDE  # 960 (3840 B, 16B-aligned)
    part_floats = _STEP_H * _STAT_STRIDE * 4  # 2752
    scratch_floats = max(2 * img_plane_floats, part_floats)  # 2752
    total_smem_elems = (
        rsum_f4_floats + rsum_xy_floats + blur_f4_floats + scratch_floats
    )  # 11800 (47,200 B!)

    copy_rows = _THREADS // _IMAGE_W  # 4
    copy_threads = copy_rows * _IMAGE_W  # 208

    weight_ssim_py = -0.2 / float(width * height * 3)
    l1_scale_py = 0.8 / float(width * height * 3)
    inv_size_py = 1.0 / float(width * height * 3)

    def kernel(p_ref, t_ref, loss_ref, grad_ref, work_sm):
        by_arg, bx_arg = mgpu_planar_snake_2d(mgpu_program_id(0), gy_tiles, gx_tiles, tile_width=8)

        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RO,
                _REF_WO,
                _REF_WO,
                _REF_RW,
                plgpu.Layout.WG_SPLAT,
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run_loss(ctx, pr, tr, loss_r, gr, s_work, bx_fa, by_fa):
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
            c3_i32 = arith.constant(i32, 3)
            c4_i32 = arith.constant(i32, 4)
            c5_i32 = arith.constant(i32, _RADIUS)
            c10_i32 = arith.constant(i32, 2 * _RADIUS)
            c16_i32 = arith.constant(i32, _STEP_H)
            c26_i32 = arith.constant(i32, _RING_H)
            c_w = arith.constant(i32, width)
            c_h = arith.constant(i32, height)
            c_pstride = arith.constant(i32, pred_stride)
            c_nblocks = arith.constant(i32, n_blocks)
            x0 = arith.muli(bx, arith.constant(i32, _TILE_W))
            y0 = arith.muli(by, arith.constant(i32, tile_h))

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

            b_work = _smem_base_u32(s_work)
            off_rsum_xy_b = rsum_f4_floats * 4
            off_blur_f4_b = (rsum_f4_floats + rsum_xy_floats) * 4
            off_scratch_b = (rsum_f4_floats + rsum_xy_floats + blur_f4_floats) * 4
            img_plane_b = img_plane_floats * 4

            c_rsum_f4_row_b = arith.constant(i32, _STAT_STRIDE * 16)
            c_rsum_xy_row_b = arith.constant(i32, _XY_STRIDE * 4)
            c_blur_row_b = arith.constant(i32, _BLUR_STRIDE * 16)
            c2_i32 = arith.constant(i32, 2)
            # Bottom-row CTAs only run as many 16-row blocks as needed to cover height - y0.
            rem_h_cta = arith.maxsi(arith.subi(c_h, y0), c1_i32)
            cta_nblocks = arith.minsi(
                c_nblocks, arith.shrui(arith.addi(rem_h_cta, arith.constant(i32, 15)), c4_i32)
            )
            c_tot_b = arith.addi(cta_nblocks, c2_i32)

            def _mod26(val_i32: ir.Value) -> ir.Value:
                return arith.select(
                    arith.cmpi(arith.CmpIPredicate.sge, val_i32, c26_i32),
                    arith.subi(val_i32, c26_i32),
                    val_i32,
                )

            def _emit_copy_rows(r_img_base: ir.Value, n_rows_v: ir.Value, c_ch: ir.Value) -> None:
                if_cp = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.ult, tid_i32, arith.constant(i32, copy_threads))
                )
                with ir.InsertionPoint(if_cp.then_block):
                    b_scr = arith.addi(b_work, arith.constant(i32, off_scratch_b))
                    c_img_w = arith.constant(i32, _IMAGE_W)
                    c_img_s = arith.constant(i32, _IMAGE_STRIDE)
                    r0_ld = arith.divui(tid_i32, c_img_w)
                    col_ld = arith.subi(tid_i32, arith.muli(r0_ld, c_img_w))
                    gx_ld = arith.addi(x0, arith.subi(col_ld, c10_i32))
                    in_x_ld = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, gx_ld, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, gx_ld, c_w),
                    )
                    r_loop = scf.ForOp(r0_ld, n_rows_v, arith.constant(i32, copy_rows))
                    with ir.InsertionPoint(r_loop.body):
                        r_v = r_loop.induction_variable
                        gy_ld = arith.addi(y0, arith.subi(arith.addi(r_img_base, r_v), c10_i32))
                        in_xy = arith.andi(
                            in_x_ld,
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sge, gy_ld, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.slt, gy_ld, c_h),
                            ),
                        )
                        pix_ld = arith.addi(arith.muli(gy_ld, c_w), gx_ld)
                        p_valid = arith.addi(arith.muli(pix_ld, c_pstride), c_ch)
                        t_valid = (
                            p_valid
                            if pred_stride == 3
                            else arith.addi(arith.muli(pix_ld, c3_i32), c_ch)
                        )
                        p_i64 = arith.extsi(i64, arith.select(in_xy, p_valid, c_ch))
                        t_i64 = (
                            p_i64
                            if pred_stride == 3
                            else arith.extsi(i64, arith.select(in_xy, t_valid, c_ch))
                        )
                        sz_i32 = arith.select(in_xy, c4_i32, c0_i32)
                        s_addr = _smem_addr_u32(b_scr, arith.addi(arith.muli(r_v, c_img_s), col_ld))
                        _ptx_cp_async_4_u32(s_addr, pr, p_i64, sz_i32)
                        if uint8_target:
                            if_u8 = scf.IfOp(in_xy, [f32], has_else=True)
                            with ir.InsertionPoint(if_u8.then_block):
                                u8v = memref_d.load(tr, [arith.index_cast(idx_ty, t_valid)])
                                scf.yield_(
                                    [arith.mulf(arith.uitofp(f32, arith.extui(i32, u8v)), c_u8s)]
                                )
                            with ir.InsertionPoint(if_u8.else_block):
                                scf.yield_([c0_f32])
                            _ptx_st_shared_f32(if_u8.results[0], s_addr, img_plane_b)
                        else:
                            _ptx_cp_async_4_u32(s_addr, tr, t_i64, sz_i32, img_plane_b)
                        scf.yield_([])
                    scf.yield_([])
                _ptx_cp_async_commit()

            ch_loop = scf.ForOp(c0_i32, c3_i32, c1_i32, [c0_f32])
            with ir.InsertionPoint(ch_loop.body):
                c_ch = ch_loop.induction_variable
                loss_ch = ch_loop.inner_iter_args[0]

                # Prefetch iteration 0 (10 top halo rows, r_img = 0..9).
                _emit_copy_rows(c0_i32, c10_i32, c_ch)

                # Single unified loop (b = 0 .. n_blocks + 1) -> 1 copy of every stage!
                #   b == 0: n_r=10, Stage 2 only (fills s_rsum[0..9])
                #   b == 1: n_r=10, Stage 2 + Stage 4 + Stage 5 (fills s_rsum[10..19], s_blur[0..9])
                #   b >= 2: n_r=16, Stage 2 + Stage 4 + Stage 5 + Stage 6 (outputs 16 rows/iter!)
                b_loop = scf.ForOp(c0_i32, c_tot_b, c1_i32, [loss_ch, c0_i32, c0_i32])
                with ir.InsertionPoint(b_loop.body):
                    b_i = b_loop.induction_variable
                    loss_b, r_img_b, ring_rsum = b_loop.inner_iter_args
                    is_steady = arith.cmpi(arith.CmpIPredicate.sge, b_i, c2_i32)
                    n_r = arith.select(is_steady, c16_i32, c10_i32)

                    _ptx_cp_async_wait_all()
                    gpu_d.barrier()

                    # Stage 2: 11 col-groups (_ROW_SUMS=4) x 16 rows = 176 threads with LDS.128!
                    # 4 LDS.128 (pred) + 4 LDS.128 (tgt) -> 4 outputs (4x fewer SMEM MIO ops!).
                    s2_row = arith.andi(tid_i32, arith.constant(i32, 15))
                    if_s2 = scf.IfOp(
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.ult, tid_i32, arith.constant(i32, 176)),
                            arith.cmpi(arith.CmpIPredicate.ult, s2_row, n_r),
                        )
                    )
                    with ir.InsertionPoint(if_s2.then_block):
                        s2_cg = arith.shrui(tid_i32, c4_i32)  # 0..10
                        s2_col = arith.shli(s2_cg, c2_i32)  # 0, 4, ..., 40 (16B aligned!)
                        s2_in = _smem_addr_u32(
                            arith.addi(b_work, arith.constant(i32, off_scratch_b)),
                            arith.addi(
                                arith.muli(s2_row, arith.constant(i32, _IMAGE_STRIDE)), s2_col
                            ),
                        )
                        rsums = [[c0_f32] * _ROW_SUMS for _ in range(5)]
                        for k in range(4):  # 4 x 4 = 16 pixels (covers all 14 needed inputs 0..13)
                            av4 = _ptx_ld_shared_v4_f32(s2_in, k * 16)
                            bv4 = _ptx_ld_shared_v4_f32(s2_in, img_plane_b + k * 16)
                            for sub in range(4):
                                i = 4 * k + sub
                                if i < _ROW_SUMS + _TAPS - 1:
                                    av = av4[sub]
                                    bv = bv4[sub]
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
                        sl = _mod26(arith.addi(ring_rsum, s2_row))
                        f4_a = _smem_addr_u32(
                            b_work,
                            arith.addi(arith.muli(sl, arith.constant(i32, _STAT_STRIDE)), s2_col),
                            4,
                        )
                        xy_a = _smem_addr_u32(
                            arith.addi(b_work, arith.constant(i32, off_rsum_xy_b)),
                            arith.addi(arith.muli(sl, arith.constant(i32, _XY_STRIDE)), s2_col),
                        )
                        _ptx_st_shared_v4_f32(
                            rsums[4][0], rsums[4][1], rsums[4][2], rsums[4][3], xy_a, 0
                        )
                        for o in range(2):
                            _ptx_st_shared_v4_f32(
                                rsums[0][o],
                                rsums[1][o],
                                rsums[2][o],
                                rsums[3][o],
                                f4_a,
                                o * 16,
                            )
                        # Guard cols 42, 43 (cg == 10 only has valid cols 40, 41 in s_rsum_f4).
                        if_lt10 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, s2_cg, c10_i32))
                        with ir.InsertionPoint(if_lt10.then_block):
                            for o in (2, 3):
                                _ptx_st_shared_v4_f32(
                                    rsums[0][o],
                                    rsums[1][o],
                                    rsums[2][o],
                                    rsums[3][o],
                                    f4_a,
                                    o * 16,
                                )
                            scf.yield_([])
                        scf.yield_([])
                    gpu_d.barrier()

                    # Stage 4 + Stage 5 run for b >= 1.
                    if_ge1 = scf.IfOp(
                        arith.cmpi(arith.CmpIPredicate.sge, b_i, c1_i32), [f32], has_else=True
                    )
                    with ir.InsertionPoint(if_ge1.then_block):
                        r_st_b = arith.subi(r_img_b, c10_i32)
                        ring_st = _mod26(arith.addi(ring_rsum, c16_i32))
                        # Stage 4: 6 row-groups (_COLUMN_SUMS=3) x 42 cols = 252/256 threads (98.4% active!):
                        #   warps 0..5: lane 0..31 = cols 0..31, rg = warp
                        #   warps 6..7: lane 0..29 = cols 32..41 for rg (warp-6)*3 + lane//10
                        c6_i32 = arith.constant(i32, 6)
                        is_hi = arith.cmpi(arith.CmpIPredicate.uge, warp_i32, c6_i32)
                        sub_rg = arith.divui(lane_i32, c10_i32)
                        sub_col = arith.subi(lane_i32, arith.muli(sub_rg, c10_i32))
                        stat_rg = arith.select(
                            is_hi,
                            arith.addi(arith.muli(arith.subi(warp_i32, c6_i32), c3_i32), sub_rg),
                            warp_i32,
                        )
                        stat_col = arith.select(
                            is_hi, arith.addi(arith.constant(i32, 32), sub_col), lane_i32
                        )
                        n_rgs = arith.select(is_steady, c6_i32, c4_i32)
                        active_st = arith.select(
                            is_hi,
                            arith.andi(
                                arith.cmpi(arith.CmpIPredicate.ult, stat_rg, n_rgs),
                                arith.cmpi(
                                    arith.CmpIPredicate.ult, lane_i32, arith.constant(i32, 30)
                                ),
                            ),
                            arith.cmpi(arith.CmpIPredicate.ult, warp_i32, n_rgs),
                        )
                        if_s4 = scf.IfOp(active_st, [f32], has_else=True)
                        with ir.InsertionPoint(if_s4.then_block):
                            row0 = arith.muli(stat_rg, c3_i32)
                            b_f4_c = _smem_addr_u32(b_work, stat_col, 4)
                            b_xy_c = _smem_addr_u32(
                                arith.addi(b_work, arith.constant(i32, off_rsum_xy_b)), stat_col
                            )
                            sums = [[c0_f32] * _COLUMN_SUMS for _ in range(5)]
                            loss_st = loss_b
                            for i in range(_COLUMN_SUMS + _TAPS - 1):  # 13 loads -> 3 outputs!
                                sl_i = _mod26(
                                    arith.addi(
                                        ring_st,
                                        row0
                                        if i == 0
                                        else arith.addi(row0, arith.constant(i32, i)),
                                    )
                                )
                                v0, v1, v2, v3 = _ptx_ld_shared_v4_f32(
                                    arith.addi(b_f4_c, arith.muli(sl_i, c_rsum_f4_row_b)), 0
                                )
                                v4 = _ptx_ld_shared_f32(
                                    arith.addi(b_xy_c, arith.muli(sl_i, c_rsum_xy_row_b)), 0
                                )
                                vals = (v0, v1, v2, v3, v4)
                                for r in range(_COLUMN_SUMS):
                                    tap = i - r
                                    if 0 <= tap < _TAPS:
                                        w = gauss_c[tap]
                                        for q in range(5):
                                            sums[q][r] = math_d.fma(vals[q], w, sums[q][r])
                                r_done = i - (_TAPS - 1)
                                if r_done >= 0:
                                    r = r_done
                                    r_loc = (
                                        row0 if r == 0 else arith.addi(row0, arith.constant(i32, r))
                                    )
                                    in_row = arith.cmpi(arith.CmpIPredicate.slt, r_loc, n_r)
                                    if_wrp = scf.IfOp(in_row, [f32], has_else=True)
                                    with ir.InsertionPoint(if_wrp.then_block):
                                        r_st = arith.addi(r_st_b, r_loc)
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
                                            arith.addf(arith.subf(xx, mx2), arith.subf(yy, my2)),
                                            c_c2,
                                        )
                                        cc_n = math_d.fma(c2_f32, mxmy, c_c1)
                                        dd_n = math_d.fma(c2_f32, arith.subf(xy, mxmy), c_c2)
                                        inv_a = _ptx_rcp_approx(a_d)
                                        inv_b = _ptx_rcp_approx(b_d)
                                        inv_ab = arith.mulf(inv_a, inv_b)
                                        ssim_v = arith.mulf(arith.mulf(cc_n, dd_n), inv_ab)
                                        w_ab = arith.mulf(inv_ab, c_wt)
                                        w_ssim = arith.mulf(ssim_v, c_wt)
                                        p0_raw = math_d.fma(
                                            arith.mulf(
                                                arith.mulf(c2_f32, my), arith.subf(dd_n, cc_n)
                                            ),
                                            w_ab,
                                            arith.mulf(
                                                arith.mulf(arith.mulf(c2_f32, mx), w_ssim),
                                                arith.subf(inv_b, inv_a),
                                            ),
                                        )
                                        p1_raw = arith.mulf(arith.subf(c0_f32, w_ssim), inv_b)
                                        p2_raw = arith.mulf(arith.mulf(c2_f32, cc_n), w_ab)
                                        gx_st = arith.addi(x0, arith.subi(stat_col, c5_i32))
                                        gy_st = arith.addi(y0, arith.subi(r_st, c5_i32))
                                        in_im = arith.andi(
                                            arith.andi(
                                                arith.cmpi(arith.CmpIPredicate.sge, gx_st, c0_i32),
                                                arith.cmpi(arith.CmpIPredicate.slt, gx_st, c_w),
                                            ),
                                            arith.andi(
                                                arith.cmpi(arith.CmpIPredicate.sge, gy_st, c0_i32),
                                                arith.cmpi(arith.CmpIPredicate.slt, gy_st, c_h),
                                            ),
                                        )
                                        in_center = arith.andi(
                                            in_im,
                                            arith.andi(
                                                arith.andi(
                                                    arith.cmpi(
                                                        arith.CmpIPredicate.sge, stat_col, c5_i32
                                                    ),
                                                    arith.cmpi(
                                                        arith.CmpIPredicate.slt,
                                                        stat_col,
                                                        arith.constant(i32, _RADIUS + _TILE_W),
                                                    ),
                                                ),
                                                arith.andi(
                                                    arith.cmpi(
                                                        arith.CmpIPredicate.sge, r_st, c5_i32
                                                    ),
                                                    arith.cmpi(
                                                        arith.CmpIPredicate.slt,
                                                        r_st,
                                                        arith.constant(i32, _RADIUS + tile_h),
                                                    ),
                                                ),
                                            ),
                                        )
                                        pix_loss = arith.mulf(c02_f32, arith.subf(c1_f32, ssim_v))
                                        part_a = _smem_addr_u32(
                                            arith.addi(b_work, arith.constant(i32, off_scratch_b)),
                                            arith.addi(
                                                arith.muli(
                                                    r_loc, arith.constant(i32, _STAT_STRIDE)
                                                ),
                                                stat_col,
                                            ),
                                            4,
                                        )
                                        _ptx_st_shared_v4_f32(
                                            arith.select(in_im, p0_raw, c0_f32),
                                            arith.select(in_im, p1_raw, c0_f32),
                                            arith.select(in_im, p2_raw, c0_f32),
                                            c0_f32,
                                            part_a,
                                            0,
                                        )
                                        scf.yield_(
                                            [
                                                arith.addf(
                                                    loss_st,
                                                    arith.select(in_center, pix_loss, c0_f32),
                                                )
                                            ]
                                        )
                                    with ir.InsertionPoint(if_wrp.else_block):
                                        scf.yield_([loss_st])
                                    loss_st = if_wrp.results[0]
                            scf.yield_([loss_st])
                        with ir.InsertionPoint(if_s4.else_block):
                            scf.yield_([loss_b])
                        loss_s4 = if_s4.results[0]
                        gpu_d.barrier()

                        # Stage 5: 16 col-groups (_ROW_PARTIALS=2) x 16 rows = 256 threads (100% active!).
                        s5_row = arith.andi(tid_i32, arith.constant(i32, 15))
                        if_s5 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, s5_row, n_r))
                        with ir.InsertionPoint(if_s5.then_block):
                            s5_col = arith.shli(arith.shrui(tid_i32, c4_i32), c1_i32)
                            s5_in = _smem_addr_u32(
                                arith.addi(b_work, arith.constant(i32, off_scratch_b)),
                                arith.addi(
                                    arith.muli(s5_row, arith.constant(i32, _STAT_STRIDE)), s5_col
                                ),
                                4,
                            )
                            bsums = [[c0_f32] * _ROW_PARTIALS for _ in range(3)]
                            for i in range(_ROW_PARTIALS + _TAPS - 1):  # 12 LDS.128 -> 2 outputs
                                p0_v, p1_v, p2_v, _ = _ptx_ld_shared_v4_f32(s5_in, i * 16)
                                for o in range(_ROW_PARTIALS):
                                    tap = i - o
                                    if 0 <= tap < _TAPS:
                                        w = gauss_c[tap]
                                        bsums[0][o] = math_d.fma(p0_v, w, bsums[0][o])
                                        bsums[1][o] = math_d.fma(p1_v, w, bsums[1][o])
                                        bsums[2][o] = math_d.fma(p2_v, w, bsums[2][o])
                            sl = _mod26(arith.addi(ring_st, s5_row))
                            blur_a = _smem_addr_u32(
                                arith.addi(b_work, arith.constant(i32, off_blur_f4_b)),
                                arith.addi(
                                    arith.muli(sl, arith.constant(i32, _BLUR_STRIDE)), s5_col
                                ),
                                4,
                            )
                            for o in range(_ROW_PARTIALS):
                                _ptx_st_shared_v4_f32(
                                    bsums[0][o], bsums[1][o], bsums[2][o], c0_f32, blur_a, o * 16
                                )
                            scf.yield_([])
                        gpu_d.barrier()
                        scf.yield_([loss_s4])
                    with ir.InsertionPoint(if_ge1.else_block):
                        scf.yield_([loss_b])
                    loss_s5 = if_ge1.results[0]

                    # Overlap next iteration's cp.async into s_scratch with Stage 6!
                    nxt_b = arith.addi(b_i, c1_i32)
                    nxt_r_img = arith.addi(r_img_b, n_r)
                    if_nxt = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, nxt_b, c_tot_b))
                    with ir.InsertionPoint(if_nxt.then_block):
                        nxt_nr = arith.select(
                            arith.cmpi(arith.CmpIPredicate.sge, nxt_b, c2_i32), c16_i32, c10_i32
                        )
                        _emit_copy_rows(nxt_r_img, nxt_nr, c_ch)
                        scf.yield_([])

                    # Stage 6: 8 warps x 32 lanes = 256 threads (100% active!), 2 rows/warp (b >= 2).
                    # Hoist (av, bv) global loads BEFORE the 12 LDS.128 loop to hide L2/DRAM latency!
                    if_ge2 = scf.IfOp(is_steady, [f32], has_else=True)
                    with ir.InsertionPoint(if_ge2.then_block):
                        r_out_b = arith.subi(r_img_b, arith.constant(i32, 20))
                        ring_out = _mod26(arith.addi(ring_rsum, arith.constant(i32, 6)))
                        out_col = lane_i32
                        out_row = arith.shli(warp_i32, c1_i32)
                        px_out = arith.addi(x0, out_col)
                        in_x_out = arith.cmpi(arith.CmpIPredicate.slt, px_out, c_w)

                        in_outs: list[ir.Value] = []
                        pix_os: list[ir.Value] = []
                        p_offs: list[ir.Value] = []
                        avs: list[ir.Value] = []
                        bvs: list[ir.Value] = []
                        for r in range(_COLUMN_PARTIALS):
                            py_out = arith.addi(
                                y0,
                                arith.addi(
                                    r_out_b,
                                    out_row
                                    if r == 0
                                    else arith.addi(out_row, arith.constant(i32, r)),
                                ),
                            )
                            in_out = arith.andi(
                                in_x_out, arith.cmpi(arith.CmpIPredicate.slt, py_out, c_h)
                            )
                            pix_o = arith.addi(arith.muli(py_out, c_w), px_out)
                            p_off = arith.addi(arith.muli(pix_o, c_pstride), c_ch)
                            t_off = (
                                p_off
                                if pred_stride == 3
                                else arith.addi(arith.muli(pix_o, c3_i32), c_ch)
                            )
                            if_ld6 = scf.IfOp(in_out, [f32, f32], has_else=True)
                            with ir.InsertionPoint(if_ld6.then_block):
                                av = memref_d.load(pr, [arith.index_cast(idx_ty, p_off)])
                                if uint8_target:
                                    u8_o = memref_d.load(tr, [arith.index_cast(idx_ty, t_off)])
                                    bv = arith.mulf(
                                        arith.uitofp(f32, arith.extui(i32, u8_o)), c_u8s
                                    )
                                else:
                                    bv = memref_d.load(tr, [arith.index_cast(idx_ty, t_off)])
                                scf.yield_([av, bv])
                            with ir.InsertionPoint(if_ld6.else_block):
                                scf.yield_([c0_f32, c0_f32])
                            in_outs.append(in_out)
                            pix_os.append(pix_o)
                            p_offs.append(p_off)
                            avs.append(if_ld6.results[0])
                            bvs.append(if_ld6.results[1])

                        b_bl_c = _smem_addr_u32(
                            arith.addi(b_work, arith.constant(i32, off_blur_f4_b)), out_col, 4
                        )
                        s0_a = [c0_f32] * _COLUMN_PARTIALS
                        s1_a = [c0_f32] * _COLUMN_PARTIALS
                        s2_a = [c0_f32] * _COLUMN_PARTIALS
                        for i in range(_COLUMN_PARTIALS + _TAPS - 1):  # 12 LDS.128 -> 2 outputs
                            sl_i = _mod26(
                                arith.addi(
                                    ring_out,
                                    out_row
                                    if i == 0
                                    else arith.addi(out_row, arith.constant(i32, i)),
                                )
                            )
                            b0, b1, b2, _ = _ptx_ld_shared_v4_f32(
                                arith.addi(b_bl_c, arith.muli(sl_i, c_blur_row_b)), 0
                            )
                            for r in range(_COLUMN_PARTIALS):
                                tap = i - r
                                if 0 <= tap < _TAPS:
                                    w = gauss_c[tap]
                                    s0_a[r] = math_d.fma(b0, w, s0_a[r])
                                    s1_a[r] = math_d.fma(b1, w, s1_a[r])
                                    s2_a[r] = math_d.fma(b2, w, s2_a[r])

                        loss_cur = loss_s5
                        for r in range(_COLUMN_PARTIALS):
                            if_wr = scf.IfOp(in_outs[r], [f32], has_else=True)
                            with ir.InsertionPoint(if_wr.then_block):
                                av = avs[r]
                                bv = bvs[r]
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
                                memref_d.store(g_val, gr, [arith.index_cast(idx_ty, p_offs[r])])
                                if pred_stride == 4:
                                    if_c0 = scf.IfOp(
                                        arith.cmpi(arith.CmpIPredicate.eq, c_ch, c0_i32)
                                    )
                                    with ir.InsertionPoint(if_c0.then_block):
                                        memref_d.store(
                                            c0_f32,
                                            gr,
                                            [
                                                arith.index_cast(
                                                    idx_ty,
                                                    arith.addi(
                                                        arith.muli(pix_os[r], c4_i32), c3_i32
                                                    ),
                                                )
                                            ],
                                        )
                                        scf.yield_([])
                                scf.yield_([math_d.fma(c08_f32, l1_v, loss_cur)])
                            with ir.InsertionPoint(if_wr.else_block):
                                scf.yield_([loss_cur])
                            loss_cur = if_wr.results[0]
                        scf.yield_([loss_cur])
                    with ir.InsertionPoint(if_ge2.else_block):
                        scf.yield_([loss_s5])

                    scf.yield_([if_ge2.results[0], nxt_r_img, _mod26(arith.addi(ring_rsum, n_r))])

                gpu_d.barrier()
                scf.yield_([b_loop.results[0]])

            # Reduce loss across 256 threads (8 warps) -> block_loss[by * gx + bx]
            loss_sum = _mlir_warp_sum_f32(ch_loop.results[0])
            b_wl = arith.addi(b_work, arith.constant(i32, off_scratch_b))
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
                tile_i = arith.addi(arith.muli(by, arith.constant(i32, gx_tiles)), bx)
                memref_d.store(arith.mulf(tot, c_invs), loss_r, [arith.index_cast(idx_ty, tile_i)])
                scf.yield_([])

        _run_loss(p_ref, t_ref, loss_ref, grad_ref, work_sm, bx_arg, by_arg)

    loss_tiles, grad = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((gy_tiles * gx_tiles,), jnp.float32),
            jax.ShapeDtypeStruct((height * width * pred_stride,), jnp.float32),
        ),
        grid=(gy_tiles * gx_tiles,),
        uninit_outputs=True,
        scratch_types=(plgpu.SMEM((total_smem_elems,), jnp.float32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(pred_1d, tgt_1d)
    return _fixed_order_sum_pallas(loss_tiles), grad


def fused_loss_and_grad_pallas(prediction: Array, target: Array) -> tuple[Array, Array]:
    """Mean 0.8 * L1 + 0.2 * (1 - SSIM) and its image gradient via single-pass Mosaic GPU.

    Accepts ``prediction`` of shape ``(H, W, 3)`` (RGB) or ``(H, W, 4)`` (2DGS RGBD, where
    channel 3 is ignored in the loss and receives exact zero gradient) with RGB ``target``
    of shape ``(H, W, 3)``.
    """
    height, width, channels = prediction.shape
    if channels not in (3, 4) or target.shape != (height, width, 3):
        raise ValueError("L1+SSIM expects HWC RGB(D) prediction and matching HWC RGB target")
    if height == 0 or width == 0:
        return jnp.float32(0.0), jnp.zeros_like(prediction, dtype=jnp.float32)
    uint8_target = target.dtype == jnp.uint8
    p_1d = prediction.astype(jnp.float32).reshape(-1)
    t_1d = target.reshape(-1) if uint8_target else target.astype(jnp.float32).reshape(-1)

    loss_1, grad = _single_pass_fused_loss_pallas(
        p_1d, t_1d, height, width, uint8_target, pred_stride=channels
    )
    return loss_1[0], grad.reshape(prediction.shape)


def fused_2dgs_geom_loss_and_grad_pallas(
    raw_colors: Array,
    alphas: Array,
    normals_cam: Array,
    distort: Array,
    Ks: Array,
    weights: Array,
    *,
    expected: bool,
) -> tuple[Array, Array, Array, Array]:
    """Single-pass 32x8 SMEM fused 2DGS camera-space normal consistency + distortion loss & grad.

    Returns the loss and its flat gradients for ``normals_cam``, the depth in channel 3 of
    ``raw_colors``, and ``alphas`` (one unused element unless ``expected``). The gradient of
    ``distort`` is constant.

    The depth normal of a pixel reads the depth of its four neighbors. A block therefore stages
    depth with a 2-pixel halo, evaluates the normals of its pixels and of a 1-pixel halo, keeps the
    four partial derivatives of each in SMEM and gathers the depth gradient of its own pixels.
    """
    height, width = alphas.shape[-3:-1]
    color_stride = int(raw_colors.shape[-1])
    tw_b, th_b = 32, 8
    d_w, d_h = tw_b + 4, th_b + 4  # 36, 12
    d_stride = d_w + 1  # 37 (odd strides: zero SMEM bank conflicts)
    p_stride = tw_b + 3  # 35 (34x10 pixels, 4 partials each)
    n_ring = 2 * (tw_b + th_b)  # 80 halo pixels, the corners are not needed
    vn_elems = 256 * 3  # 768 (per-warp 96-f32 coalesced store staging)
    # Offsets inside one packed SMEM allocation. The partials come first (16B aligned).
    off_sd_b = (th_b + 2) * p_stride * 16
    off_svn_b = cdiv(off_sd_b + d_h * d_stride * 4, 16) * 16
    off_swl_b = off_svn_b + vn_elems * 4
    geom_smem_f32 = off_swl_b // 4 + 8
    gx_tiles = cdiv(width, tw_b)
    gy_tiles = cdiv(height, th_b)
    n_tiles = gy_tiles * gx_tiles
    n_pix = height * width
    inv_hw = 1.0 / float(max(n_pix, 1))

    def kernel(
        col_ref,
        alp_ref,
        nrm_ref,
        dst_ref,
        k_ref,
        w_ref,
        tile_loss_ref,
        vn_out_ref,
        vd_out_ref,
        va_out_ref,
        s_work_ref,
    ):
        bx_arg, by_arg = mgpu_planar_snake_2d(mgpu_program_id(0), gx_tiles, gy_tiles)

        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 6,
                *(_REF_WO,) * 4,
                _REF_RW,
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
            vdoutr,
            vaoutr,
            sworkr,
            bx_fa,
            by_fa,
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            fma = math_d.fma
            mul, add, sub, neg = arith.mulf, arith.addf, arith.subf, arith.negf
            c0_f32 = arith.constant(f32, 0.0)
            c1_f32 = arith.constant(f32, 1.0)
            c_eps_a = arith.constant(f32, 1e-10)
            c_eps_n = arith.constant(f32, 1e-12)
            c0_i32 = arith.constant(i32, 0)

            def _ci(v: int) -> ir.Value:
                return arith.constant(i32, v)

            def _lt(x: ir.Value, y: ir.Value) -> ir.Value:
                return arith.cmpi(arith.CmpIPredicate.slt, x, y)

            def _within(x: ir.Value, y: ir.Value, border: int) -> ir.Value:
                """Pixel (x, y) lies in the image and at least ``border`` pixels from its edge."""
                lo = _ci(border - 1)
                return arith.andi(
                    arith.andi(_lt(lo, x), _lt(x, _ci(width - border))),
                    arith.andi(_lt(lo, y), _lt(y, _ci(height - border))),
                )

            def _at(ref: ir.Value, i: ir.Value) -> ir.Value:
                return memref_d.load(ref, [arith.index_cast(idx_ty, i)])

            def _put(val: ir.Value, ref: ir.Value, i: ir.Value) -> None:
                memref_d.store(val, ref, [arith.index_cast(idx_ty, i)])

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            lane_i32 = arith.andi(tid_i32, _ci(31))
            warp_i32 = arith.shrui(tid_i32, _ci(5))
            bx = _extract_splat(bx_fa)
            by = _extract_splat(by_fa)
            x0 = arith.muli(bx, _ci(tw_b))
            y0 = arith.muli(by, _ci(th_b))

            b_sp = _smem_base_u32(sworkr)
            b_sd = arith.addi(b_sp, _ci(off_sd_b))
            b_svn = arith.addi(b_sp, _ci(off_svn_b))
            b_swl = arith.addi(b_sp, _ci(off_swl_b))

            # Camera intrinsics & positive-clamped loss weights (branchless NaN-safe).
            cx, cy = _at(kr, _ci(2)), _at(kr, _ci(5))
            inv_fx = _ptx_rcp_rn(_at(kr, _ci(0)))
            inv_fy = _ptx_rcp_rn(_at(kr, _ci(4)))
            inv_fxfy = mul(inv_fx, inv_fy)

            w_n_raw, w_d_raw = _at(wr, _ci(0)), _at(wr, _ci(1))
            wn_on = arith.cmpf(arith.CmpFPredicate.OGT, w_n_raw, c0_f32)
            wd_on = arith.cmpf(arith.CmpFPredicate.OGT, w_d_raw, c0_f32)
            c_inv_hw = arith.constant(f32, inv_hw)
            wn_scale = mul(arith.select(wn_on, w_n_raw, c0_f32), c_inv_hw)
            wd_scale = mul(arith.select(wd_on, w_d_raw, c0_f32), c_inv_hw)
            neg_wn_scale = neg(wn_scale)

            # Stage the 36x12 depth tile into SMEM, divided by max(alpha, 1e-10) for expected depth.
            def _load_halo(k_i32: ir.Value) -> None:
                sy = arith.divui(k_i32, _ci(d_w))
                sx = arith.subi(k_i32, arith.muli(sy, _ci(d_w)))
                gy = arith.subi(arith.addi(y0, sy), _ci(2))
                gx = arith.subi(arith.addi(x0, sx), _ci(2))
                if_h = scf.IfOp(_within(gx, gy, 0), [f32], has_else=True)
                with ir.InsertionPoint(if_h.then_block):
                    pix = arith.addi(arith.muli(gy, _ci(width)), gx)
                    d_v = _at(colr, arith.addi(arith.muli(pix, _ci(color_stride)), _ci(3)))
                    if expected:
                        d_v = arith.divf(d_v, arith.maxnumf(_at(alpr, pix), c_eps_a))
                    scf.yield_([d_v])
                with ir.InsertionPoint(if_h.else_block):
                    scf.yield_([c0_f32])
                s_off = arith.addi(arith.muli(sy, _ci(d_stride)), sx)
                _ptx_st_shared_f32(if_h.results[0], _smem_addr_u32(b_sd, s_off))

            _load_halo(tid_i32)
            k_hi = arith.addi(tid_i32, _ci(256))
            if_hi = scf.IfOp(_lt(k_hi, _ci(d_w * d_h)))
            with ir.InsertionPoint(if_hi.then_block):
                _load_halo(k_hi)
                scf.yield_([])
            gpu_d.barrier()

            def _eval_pixel(px: ir.Value, py: ir.Value) -> list[ir.Value]:
                """Weighted depth normal (3), its product with the rendered one; store partials."""
                gx, gy = arith.addi(x0, px), arith.addi(y0, py)
                if_in = scf.IfOp(arith.andi(wn_on, _within(gx, gy, 1)), [f32] * 8, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    pix = arith.addi(arith.muli(gy, _ci(width)), gx)
                    p3 = arith.muli(pix, _ci(3))
                    a_v = _at(alpr, pix)
                    ncx, ncy, ncz = (_at(nrmr, arith.addi(p3, _ci(j))) for j in range(3))
                    s_c = arith.addi(arith.muli(arith.addi(py, _ci(2)), _ci(d_stride)), px)
                    s_c = _smem_addr_u32(b_sd, s_c)
                    d_up = _ptx_ld_shared_f32(s_c, (2 - d_stride) * 4)
                    d_dn = _ptx_ld_shared_f32(s_c, (2 + d_stride) * 4)
                    d_lt = _ptx_ld_shared_f32(s_c, 1 * 4)
                    d_rt = _ptx_ld_shared_f32(s_c, 3 * 4)
                    dd_y, s_y = sub(d_dn, d_up), add(d_dn, d_up)
                    dd_x, s_x = sub(d_rt, d_lt), add(d_rt, d_lt)
                    c05 = arith.constant(f32, 0.5)
                    u_v = mul(sub(add(arith.sitofp(f32, gx), c05), cx), inv_fx)
                    v_v = mul(sub(add(arith.sitofp(f32, gy), c05), cy), inv_fy)
                    cx_n = mul(mul(inv_fy, s_y), dd_x)
                    cy_n = mul(mul(inv_fx, s_x), dd_y)
                    cz_n = neg(fma(u_v, cx_n, fma(v_v, cy_n, mul(inv_fxfy, mul(s_x, s_y)))))
                    norm = math_d.sqrt(fma(cz_n, cz_n, fma(cy_n, cy_n, mul(cx_n, cx_n))))
                    inv_n = arith.divf(c1_f32, arith.maxnumf(norm, c_eps_n))
                    ux, uy, uz = mul(cx_n, inv_n), mul(cy_n, inv_n), mul(cz_n, inv_n)
                    n_u = fma(ncz, uz, fma(ncy, uy, mul(ncx, ux)))
                    # dL/dN of the unnormalized normal N (zero where N vanishes), then the chain
                    # rule to the four neighbors.
                    g_s = arith.select(
                        arith.cmpf(arith.CmpFPredicate.OGT, norm, c_eps_n),
                        mul(mul(neg_wn_scale, a_v), inv_n),
                        c0_f32,
                    )
                    neg_nu = neg(n_u)
                    g_nx = mul(g_s, fma(neg_nu, ux, ncx))
                    g_ny = mul(g_s, fma(neg_nu, uy, ncy))
                    g_nz = mul(g_s, fma(neg_nu, uz, ncz))
                    neg_gnz = neg(g_nz)
                    g_cx = mul(fma(u_v, neg_gnz, g_nx), inv_fy)
                    g_cy = mul(fma(v_v, neg_gnz, g_ny), inv_fx)
                    g_ss = mul(inv_fxfy, neg_gnz)
                    g_sx = fma(g_cy, dd_y, mul(g_ss, s_y))
                    g_sy = fma(g_cx, dd_x, mul(g_ss, s_x))
                    g_dx, g_dy = mul(g_cx, s_y), mul(g_cy, s_x)
                    scf.yield_(
                        [
                            *(mul(a_v, x) for x in (ux, uy, uz, n_u)),
                            add(g_sx, g_dx),
                            sub(g_sx, g_dx),
                            add(g_sy, g_dy),
                            sub(g_sy, g_dy),
                        ]
                    )
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([c0_f32] * 8)
                out = list(if_in.results)
                _ptx_st_shared_v4_f32(*out[4:], _partials_addr(px, py))
                return out[:4]

            def _partials_addr(px: ir.Value, py: ir.Value) -> ir.Value:
                s_i = arith.addi(arith.muli(arith.addi(py, _ci(1)), _ci(p_stride)), px)
                return _smem_addr_u32(b_sp, arith.addi(s_i, _ci(1)), 4)

            # The 32x8 pixels of the block, one row per warp.
            gx, gy = arith.addi(x0, lane_i32), arith.addi(y0, warp_i32)
            nwx, nwy, nwz, ndot = _eval_pixel(lane_i32, warp_i32)
            w_vn_off = arith.muli(warp_i32, _ci(96))
            vn_addr = _smem_addr_u32(b_svn, arith.addi(w_vn_off, arith.muli(lane_i32, _ci(3))))
            for j, nw in enumerate((nwx, nwy, nwz)):
                _ptx_st_shared_f32(mul(neg_wn_scale, nw), vn_addr, j * 4)

            # The halo: rows -1 and 8, then columns -1 and 32.
            if_ring = scf.IfOp(_lt(tid_i32, _ci(n_ring)))
            with ir.InsertionPoint(if_ring.then_block):
                in_rows = _lt(tid_i32, _ci(64))
                col = arith.select(_lt(tid_i32, _ci(72)), _ci(-1), _ci(tw_b))
                row = arith.select(_lt(tid_i32, _ci(32)), _ci(-1), _ci(th_b))
                _eval_pixel(
                    arith.select(in_rows, lane_i32, col),
                    arith.select(in_rows, row, arith.andi(tid_i32, _ci(7))),
                )
                scf.yield_([])
            gpu_d.barrier()

            in_row = _lt(gy, _ci(height))
            if_p = scf.IfOp(arith.andi(in_row, _lt(gx, _ci(width))), [f32], has_else=True)
            with ir.InsertionPoint(if_p.then_block):
                pix = arith.addi(arith.muli(gy, _ci(width)), gx)
                s_i = _partials_addr(lane_i32, warp_i32)
                g_d = add(
                    add(
                        _ptx_ld_shared_f32(s_i, -16),
                        _ptx_ld_shared_f32(s_i, 16 + 4),
                    ),
                    add(
                        _ptx_ld_shared_f32(s_i, -16 * p_stride + 8),
                        _ptx_ld_shared_f32(s_i, 16 * p_stride + 12),
                    ),
                )
                if expected:
                    a_v = _at(alpr, pix)
                    g_d = arith.divf(g_d, arith.maxnumf(a_v, c_eps_a))
                    s_c = arith.addi(arith.muli(warp_i32, _ci(d_stride)), lane_i32)
                    d_v = _ptx_ld_shared_f32(_smem_addr_u32(b_sd, s_c), (2 * d_stride + 2) * 4)
                    a_on = arith.cmpf(arith.CmpFPredicate.OGT, a_v, c_eps_a)
                    _put(arith.select(a_on, neg(mul(g_d, d_v)), c0_f32), vaoutr, pix)
                _put(g_d, vdoutr, pix)
                l_n = mul(wn_scale, arith.select(wn_on, sub(c1_f32, ndot), c0_f32))
                l_d = arith.select(wd_on, _at(dstr, pix), c0_f32)
                scf.yield_([fma(wd_scale, l_d, l_n)])
            with ir.InsertionPoint(if_p.else_block):
                scf.yield_([c0_f32])

            # Coalesced row flush of v_normals from warp SMEM to global memory.
            if_fl = scf.IfOp(in_row)
            with ir.InsertionPoint(if_fl.then_block):
                row_n = arith.minsi(_ci(tw_b), arith.subi(_ci(width), x0))
                g_row_base = arith.muli(arith.addi(arith.muli(gy, _ci(width)), x0), _ci(3))
                fl_for = scf.ForOp(lane_i32, arith.muli(row_n, _ci(3)), _ci(32))
                with ir.InsertionPoint(fl_for.body):
                    fv_i = fl_for.induction_variable
                    val_vn = _ptx_ld_shared_f32(_smem_addr_u32(b_svn, arith.addi(w_vn_off, fv_i)))
                    _put(val_vn, vnoutr, arith.addi(g_row_base, fv_i))
                    scf.yield_([])
                scf.yield_([])

            # Deterministic tile loss reduction (warp sum -> SMEM -> thread 0).
            w_sum = _mlir_warp_sum_f32(if_p.results[0])
            if_l0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c0_i32))
            with ir.InsertionPoint(if_l0.then_block):
                _ptx_st_shared_f32(w_sum, _smem_addr_u32(b_swl, warp_i32))
                scf.yield_([])
            gpu_d.barrier()
            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
            with ir.InsertionPoint(if_t0.then_block):
                tot = _ptx_ld_shared_f32(b_swl)
                for w_i in range(1, 8):
                    tot = add(tot, _ptx_ld_shared_f32(b_swl, w_i * 4))
                _put(tot, tlossr, arith.addi(arith.muli(by, _ci(gx_tiles)), bx))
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
            vd_out_ref,
            va_out_ref,
            s_work_ref,
            bx_arg,
            by_arg,
        )

    tile_losses, g_normals, g_depth, g_alphas = mgpu_call(
        kernel,
        out_shape=tuple(
            jax.ShapeDtypeStruct((sz,), jnp.float32)
            for sz in (n_tiles, n_pix * 3, n_pix, n_pix if expected else 1)
        ),
        grid=(n_tiles,),
        uninit_outputs=True,
        scratch_types=(plgpu.SMEM((geom_smem_f32,), jnp.float32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        *(
            x.astype(jnp.float32).reshape(-1)
            for x in (raw_colors, alphas, normals_cam, distort, Ks, weights)
        )
    )
    return _fixed_order_sum_pallas(tile_losses)[0], g_normals, g_depth, g_alphas
