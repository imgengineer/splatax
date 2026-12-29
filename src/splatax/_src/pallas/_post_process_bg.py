# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU bilateral-grid forward/backward kernels."""

from __future__ import annotations

import functools

import jax
import jax.numpy as jnp
import numpy as np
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

from ..vma import vary_outputs, vma_bwd, vma_fwd
from ._mgpu import _is_blackwell, mgpu_call
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, inline_mgpu
from ._mlir_math import _mlir_warp_sum_f32
from ._post_process_common import (
    _BLOCK,
    _WARPS,
    _clamp_f32,
    _make_while,
    _ptx_ctz_b32,
    _ptx_red_shared_add_f32,
    _ptx_redux_or_b32,
)
from ._ptx import (
    _emit_atomic_add_elem,
    _ptx_ld_shared_f32,
    _ptx_st_bulk_shared_zero,
    _ptx_st_shared_f32,
    _smem_addr_u32,
    _smem_base_u32,
)

_LUMA_R = float(np.float32(0.299))


_LUMA_G = float(np.float32(0.587))


_LUMA_B = float(np.float32(0.114))


_BG_MAX_L = 64


_BG_MAX_XY = 4096


def _norm_grid_coord_f32(
    p_i32: ir.Value, size: int, grid_dim: int, f32: ir.Type, c0_f: ir.Value, c05_f: ir.Value
) -> tuple[ir.Value, ir.Value, ir.Value]:
    """Match ``_trilinear_grid_sample_border`` spatial coordinate calculation."""
    if grid_dim <= 1:
        return c0_f, c0_f, c0_f
    c1_f = arith.constant(f32, 1.0)
    c2_f = arith.constant(f32, 2.0)
    hi_f = arith.constant(f32, float(grid_dim - 1))
    pos = arith.divf(arith.addf(arith.sitofp(f32, p_i32), c05_f), arith.constant(f32, float(size)))
    norm = arith.mulf(arith.subf(pos, c05_f), c2_f)
    raw = arith.mulf(arith.mulf(arith.addf(norm, c1_f), c05_f), hi_f)
    return _clamp_f32(raw, c0_f, hi_f), raw, hi_f


def _bg_fwd_kernel_call(
    grids_1d: Array,
    rgb_1d: Array,
    idx_1d: Array,
    *,
    b_cnt: int,
    h_img: int,
    w_img: int,
    l_dim: int,
    y_dim: int,
    x_dim: int,
) -> Array:
    total_px = b_cnt * h_img * w_img
    hw = h_img * w_img
    yx = y_dim * x_dim
    lyx = l_dim * yx
    v_stride = 12 * lyx

    def kernel(g_ref, rgb_ref, idx_ref, out_ref):
        @inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RO,
                _REF_RO,
                _REF_WO,
            ),
            return_type=(),
        )
        def _run_bg_fwd(ctx, gr, rgbr, idxr, outr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            c0_i = arith.constant(i32, 0)
            c1_i = arith.constant(i32, 1)
            c2_i = arith.constant(i32, 2)
            c3_i = arith.constant(i32, 3)
            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c2_f = arith.constant(f32, 2.0)

            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            p = arith.addi(arith.muli(bid, arith.constant(i32, _BLOCK)), tid)
            if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, p, arith.constant(i32, total_px)))
            with ir.InsertionPoint(if_in.then_block):
                c_hw = arith.constant(i32, hw)
                c_w = arith.constant(i32, w_img)
                b_i = c0_i if b_cnt == 1 else arith.divui(p, c_hw)
                rem = p if b_cnt == 1 else arith.subi(p, arith.muli(b_i, c_hw))
                py = arith.divui(rem, c_w)
                px = arith.subi(rem, arith.muli(py, c_w))
                v_i = memref_d.load(idxr, [arith.index_cast(idx_ty, b_i)])

                p3 = arith.muli(p, c3_i)
                r = memref_d.load(rgbr, [arith.index_cast(idx_ty, p3)])
                g = memref_d.load(rgbr, [arith.index_cast(idx_ty, arith.addi(p3, c1_i))])
                b = memref_d.load(rgbr, [arith.index_cast(idx_ty, arith.addi(p3, c2_i))])

                ix, _, _ = _norm_grid_coord_f32(px, w_img, x_dim, f32, c0_f, c05_f)
                iy, _, _ = _norm_grid_coord_f32(py, h_img, y_dim, f32, c0_f, c05_f)
                if l_dim <= 1:
                    iz = c0_f
                else:
                    gray = math_d.fma(
                        r,
                        arith.constant(f32, _LUMA_R),
                        math_d.fma(
                            g,
                            arith.constant(f32, _LUMA_G),
                            arith.mulf(b, arith.constant(f32, _LUMA_B)),
                        ),
                    )
                    z_norm = arith.subf(arith.mulf(gray, c2_f), c1_f)
                    hi_z = arith.constant(f32, float(l_dim - 1))
                    z_raw = arith.mulf(arith.mulf(arith.addf(z_norm, c1_f), c05_f), hi_z)
                    iz = _clamp_f32(z_raw, c0_f, hi_z)

                ix0_f, iy0_f, iz0_f = math_d.floor(ix), math_d.floor(iy), math_d.floor(iz)
                ix0, iy0, iz0 = (
                    arith.fptosi(i32, ix0_f),
                    arith.fptosi(i32, iy0_f),
                    arith.fptosi(i32, iz0_f),
                )
                ix1 = arith.minsi(arith.addi(ix0, c1_i), arith.constant(i32, x_dim - 1))
                iy1 = arith.minsi(arith.addi(iy0, c1_i), arith.constant(i32, y_dim - 1))
                iz1 = arith.minsi(arith.addi(iz0, c1_i), arith.constant(i32, l_dim - 1))
                wx1, wy1, wz1 = arith.subf(ix, ix0_f), arith.subf(iy, iy0_f), arith.subf(iz, iz0_f)
                wx0, wy0, wz0 = arith.subf(c1_f, wx1), arith.subf(c1_f, wy1), arith.subf(c1_f, wz1)

                c_x = arith.constant(i32, x_dim)
                c_yx = arith.constant(i32, yx)
                v_base = arith.muli(v_i, arith.constant(i32, v_stride))
                y0_off, y1_off = arith.muli(iy0, c_x), arith.muli(iy1, c_x)
                z0_off, z1_off = arith.muli(iz0, c_yx), arith.muli(iz1, c_yx)
                o000 = arith.addi(v_base, arith.addi(z0_off, arith.addi(y0_off, ix0)))
                o001 = arith.addi(v_base, arith.addi(z0_off, arith.addi(y0_off, ix1)))
                o010 = arith.addi(v_base, arith.addi(z0_off, arith.addi(y1_off, ix0)))
                o011 = arith.addi(v_base, arith.addi(z0_off, arith.addi(y1_off, ix1)))
                o100 = arith.addi(v_base, arith.addi(z1_off, arith.addi(y0_off, ix0)))
                o101 = arith.addi(v_base, arith.addi(z1_off, arith.addi(y0_off, ix1)))
                o110 = arith.addi(v_base, arith.addi(z1_off, arith.addi(y1_off, ix0)))
                o111 = arith.addi(v_base, arith.addi(z1_off, arith.addi(y1_off, ix1)))

                w000, w001 = arith.mulf(wy0, wx0), arith.mulf(wy0, wx1)
                w010, w011 = arith.mulf(wy1, wx0), arith.mulf(wy1, wx1)

                def _sample(ch_i: int) -> ir.Value:
                    co = arith.constant(i32, ch_i * lyx)
                    s0 = math_d.fma(
                        w000,
                        memref_d.load(gr, [arith.index_cast(idx_ty, arith.addi(o000, co))]),
                        math_d.fma(
                            w001,
                            memref_d.load(gr, [arith.index_cast(idx_ty, arith.addi(o001, co))]),
                            math_d.fma(
                                w010,
                                memref_d.load(gr, [arith.index_cast(idx_ty, arith.addi(o010, co))]),
                                arith.mulf(
                                    w011,
                                    memref_d.load(
                                        gr, [arith.index_cast(idx_ty, arith.addi(o011, co))]
                                    ),
                                ),
                            ),
                        ),
                    )
                    s1 = math_d.fma(
                        w000,
                        memref_d.load(gr, [arith.index_cast(idx_ty, arith.addi(o100, co))]),
                        math_d.fma(
                            w001,
                            memref_d.load(gr, [arith.index_cast(idx_ty, arith.addi(o101, co))]),
                            math_d.fma(
                                w010,
                                memref_d.load(gr, [arith.index_cast(idx_ty, arith.addi(o110, co))]),
                                arith.mulf(
                                    w011,
                                    memref_d.load(
                                        gr, [arith.index_cast(idx_ty, arith.addi(o111, co))]
                                    ),
                                ),
                            ),
                        ),
                    )
                    return math_d.fma(s1, wz1, arith.mulf(s0, wz0))

                for row in range(3):
                    a0 = _sample(row * 4)
                    a1 = _sample(row * 4 + 1)
                    a2 = _sample(row * 4 + 2)
                    a3 = _sample(row * 4 + 3)
                    ov = math_d.fma(a0, r, math_d.fma(a1, g, math_d.fma(a2, b, a3)))
                    dst = p3 if row == 0 else arith.addi(p3, arith.constant(i32, row))
                    memref_d.store(ov, outr, [arith.index_cast(idx_ty, dst)])
                scf.yield_([])

        _run_bg_fwd(g_ref, rgb_ref, idx_ref, out_ref)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((total_px * 3,), jnp.float32),
        grid=(cdiv(total_px, _BLOCK),),
        num_threads=2,
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(grids_1d, rgb_1d, idx_1d)


def _bg_bwd_kernel_call(
    grids_1d: Array,
    rgb_1d: Array,
    idx_1d: Array,
    dout_1d: Array,
    *,
    b_cnt: int,
    h_img: int,
    w_img: int,
    l_dim: int,
    y_dim: int,
    x_dim: int,
) -> tuple[Array, Array]:
    total_px = b_cnt * h_img * w_img
    hw = h_img * w_img
    yx = y_dim * x_dim
    lyx = l_dim * yx
    v_stride = 12 * lyx
    cell_elems = 48 * l_dim  # [z in 0..L][corner in 0..3][coeff in 0..11]
    per_warp = l_dim <= 16
    use_warp_z = l_dim <= 32
    acc_elems = _WARPS * cell_elems if per_warp else cell_elems

    active_cells = max(x_dim - 1, 1) * max(y_dim - 1, 1)
    approx_h = h_img // max(y_dim - 1, 1)
    y_splits = 1
    if b_cnt * active_cells < 340 and approx_h >= 32:
        y_splits = 2
    if b_cnt * active_cells * y_splits < 340 and approx_h >= 64:
        y_splits = 4

    grad_sel_zero = jnp.zeros((b_cnt * v_stride,), dtype=jnp.float32)

    def kernel(
        g_ref, rgb_ref, idx_ref, dout_ref, gs_in_ref, drgb_ref, gs_out_ref, s_g_ref, s_a_ref
    ):
        del gs_in_ref

        @inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 4,
                _REF_WO,
                _REF_RW,
                _REF_RW,
                _REF_RW,
            ),
            return_type=(),
        )
        def _run_bg_bwd(ctx, gr, rgbr, idxr, doutr, drgbr, gsr, sg_sm, sa_sm):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            c0_i = arith.constant(i32, 0)
            c1_i = arith.constant(i32, 1)
            c2_i = arith.constant(i32, 2)
            c3_i = arith.constant(i32, 3)
            c12_i = arith.constant(i32, 12)
            c31_i = arith.constant(i32, 31)
            c48_i = arith.constant(i32, 48)
            c256_i = arith.constant(i32, _BLOCK)
            c_neg1_i = arith.constant(i32, -1)
            c_neg32_i = arith.constant(i32, -32)
            c0_f = arith.constant(f32, 0.0)
            c05_f = arith.constant(f32, 0.5)
            c1_f = arith.constant(f32, 1.0)
            c2_f = arith.constant(f32, 2.0)
            c_cell = arith.constant(i32, cell_elems)

            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            warp = arith.shrui(tid, arith.constant(i32, 5))
            lane = arith.andi(tid, c31_i)
            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i)
            lin_blk = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            blks_per_b = y_dim * x_dim * y_splits
            if b_cnt == 1:
                b_i = c0_i
                by_lin = lin_blk
            else:
                c_bpb = arith.constant(i32, blks_per_b)
                b_i = arith.divui(lin_blk, c_bpb)
                by_lin = arith.subi(lin_blk, arith.muli(b_i, c_bpb))
            if y_splits == 1:
                cell_lin = by_lin
                ys = c0_i
            else:
                c_ys = arith.constant(i32, y_splits)
                cell_lin = arith.divui(by_lin, c_ys)
                ys = arith.subi(by_lin, arith.muli(cell_lin, c_ys))
            c_x = arith.constant(i32, x_dim)
            cy = arith.divui(cell_lin, c_x)
            cx = arith.subi(cell_lin, arith.muli(cy, c_x))

            def _axis_range(cell_i: ir.Value, img_sz: int, g_dim: int) -> tuple[ir.Value, ir.Value]:
                c_sz = arith.constant(i32, img_sz)
                if g_dim <= 1:
                    return c0_i, c_sz
                inv_s = arith.constant(f32, float(img_sz) / float(g_dim - 1))
                cf = arith.sitofp(f32, cell_i)
                cf1 = arith.sitofp(f32, arith.addi(cell_i, c1_i))
                lo_est = arith.subi(
                    arith.fptosi(i32, math_d.floor(arith.subf(arith.mulf(cf, inv_s), c05_f))), c2_i
                )
                hi_est = arith.addi(
                    arith.fptosi(i32, math_d.ceil(arith.subf(arith.mulf(cf1, inv_s), c05_f))), c2_i
                )
                lo = arith.select(
                    arith.cmpi(arith.CmpIPredicate.eq, cell_i, c0_i),
                    c0_i,
                    arith.minsi(arith.maxsi(lo_est, c0_i), c_sz),
                )
                hi = arith.select(
                    arith.cmpi(arith.CmpIPredicate.eq, cell_i, arith.constant(i32, g_dim - 1)),
                    c_sz,
                    arith.minsi(arith.maxsi(hi_est, c0_i), c_sz),
                )
                return lo, hi

            px_lo, px_hi = _axis_range(cx, w_img, x_dim)
            py_lo_all, py_hi_all = _axis_range(cy, h_img, y_dim)
            if y_splits == 1:
                py_lo, py_hi = py_lo_all, py_hi_all
            else:
                span_y = arith.maxsi(arith.subi(py_hi_all, py_lo_all), c0_i)
                sub_h = arith.divui(
                    arith.addi(span_y, arith.constant(i32, y_splits - 1)),
                    arith.constant(i32, y_splits),
                )
                py_lo = arith.minsi(arith.addi(py_lo_all, arith.muli(ys, sub_h)), py_hi_all)
                py_hi = arith.minsi(arith.addi(py_lo, sub_h), py_hi_all)

            span_x = arith.subi(px_hi, px_lo)
            span_y_sub = arith.subi(py_hi, py_lo)
            n_cand = arith.muli(arith.maxsi(span_x, c0_i), arith.maxsi(span_y_sub, c0_i))
            if_nonempty = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sgt, n_cand, c0_i))
            with ir.InsertionPoint(if_nonempty.then_block):
                cx1 = arith.minsi(arith.addi(cx, c1_i), arith.constant(i32, x_dim - 1))
                cy1 = arith.minsi(arith.addi(cy, c1_i), arith.constant(i32, y_dim - 1))
                v_i = memref_d.load(idxr, [arith.index_cast(idx_ty, b_i)])
                v_base = arith.muli(v_i, arith.constant(i32, v_stride))
                b_gbase = arith.muli(b_i, arith.constant(i32, v_stride))
                c_lyx = arith.constant(i32, lyx)
                c_yx = arith.constant(i32, yx)

                sg_base = _smem_base_u32(sg_sm)
                sa_base = _smem_base_u32(sa_sm)

                # Load the cell's 4 * L * 12 affine coefficients into SMEM.
                ld_loop, ld_bef, ld_aft = _make_while([i32], [tid])
                with ir.InsertionPoint(ld_bef):
                    k_v = ld_bef.arguments[0]
                    scf.condition(arith.cmpi(arith.CmpIPredicate.slt, k_v, c_cell), [k_v])
                with ir.InsertionPoint(ld_aft):
                    k_v = ld_aft.arguments[0]
                    z_i = arith.divui(k_v, c48_i)
                    rem48 = arith.subi(k_v, arith.muli(z_i, c48_i))
                    crn = arith.divui(rem48, c12_i)
                    ch = arith.subi(rem48, arith.muli(crn, c12_i))
                    yy = arith.select(arith.cmpi(arith.CmpIPredicate.sge, crn, c2_i), cy1, cy)
                    xx = arith.select(
                        arith.cmpi(arith.CmpIPredicate.ne, arith.andi(crn, c1_i), c0_i), cx1, cx
                    )
                    g_off = arith.addi(
                        v_base,
                        arith.addi(
                            arith.muli(ch, c_lyx),
                            arith.addi(arith.muli(z_i, c_yx), arith.addi(arith.muli(yy, c_x), xx)),
                        ),
                    )
                    val = memref_d.load(gr, [arith.index_cast(idx_ty, g_off)])
                    _ptx_st_shared_f32(val, _smem_addr_u32(sg_base, k_v, 2))
                    scf.yield_([arith.addi(k_v, c256_i)])

                if _is_blackwell():
                    _ptx_st_bulk_shared_zero(tid, sa_base, acc_elems * 4)
                else:
                    c_acc = arith.constant(i32, acc_elems)
                    z_loop, z_bef, z_aft = _make_while([i32], [tid])
                    with ir.InsertionPoint(z_bef):
                        zv = z_bef.arguments[0]
                        scf.condition(arith.cmpi(arith.CmpIPredicate.slt, zv, c_acc), [zv])
                    with ir.InsertionPoint(z_aft):
                        zv = z_aft.arguments[0]
                        _ptx_st_shared_f32(c0_f, _smem_addr_u32(sa_base, zv, 2))
                        scf.yield_([arith.addi(zv, c256_i)])
                    del z_loop
                gpu_d.barrier()

                w_sa_base = (
                    _smem_addr_u32(sa_base, arith.muli(warp, c_cell), 2) if per_warp else sa_base
                )
                b_px_base = arith.muli(b_i, arith.constant(i32, hw))
                c_w_img = arith.constant(i32, w_img)
                hi_z_f = arith.constant(f32, float(max(l_dim - 1, 0)))

                loop_end = (
                    arith.andi(arith.addi(n_cand, c31_i), c_neg32_i) if use_warp_z else n_cand
                )
                own_tys = [i32, i32, i32, *(f32,) * 12] if use_warp_z else []
                px_loop, px_bef, px_aft = _make_while([i32], [tid])
                with ir.InsertionPoint(px_bef):
                    i_v = px_bef.arguments[0]
                    scf.condition(arith.cmpi(arith.CmpIPredicate.slt, i_v, loop_end), [i_v])
                with ir.InsertionPoint(px_aft):
                    i_v = px_aft.arguments[0]
                    in_cand = arith.cmpi(arith.CmpIPredicate.slt, i_v, n_cand)
                    i_safe = arith.select(in_cand, i_v, c0_i) if use_warp_z else i_v
                    dy = arith.divui(i_safe, span_x)
                    dx = arith.subi(i_safe, arith.muli(dy, span_x))
                    py = arith.addi(py_lo, dy)
                    px = arith.addi(px_lo, dx)
                    ix, _, _ = _norm_grid_coord_f32(px, w_img, x_dim, f32, c0_f, c05_f)
                    iy, _, _ = _norm_grid_coord_f32(py, h_img, y_dim, f32, c0_f, c05_f)
                    ix0_f, iy0_f = math_d.floor(ix), math_d.floor(iy)
                    ix0, iy0 = arith.fptosi(i32, ix0_f), arith.fptosi(i32, iy0_f)
                    owns = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.eq, ix0, cx),
                        arith.cmpi(arith.CmpIPredicate.eq, iy0, cy),
                    )
                    if use_warp_z:
                        owns = arith.andi(in_cand, owns)
                    if_own = scf.IfOp(owns, results_=own_tys, has_else=use_warp_z)
                    with ir.InsertionPoint(if_own.then_block):
                        p = arith.addi(b_px_base, arith.addi(arith.muli(py, c_w_img), px))
                        p3 = arith.muli(p, c3_i)
                        p3_1 = arith.addi(p3, c1_i)
                        p3_2 = arith.addi(p3, c2_i)
                        r = memref_d.load(rgbr, [arith.index_cast(idx_ty, p3)])
                        g = memref_d.load(rgbr, [arith.index_cast(idx_ty, p3_1)])
                        b = memref_d.load(rgbr, [arith.index_cast(idx_ty, p3_2)])
                        go0 = memref_d.load(doutr, [arith.index_cast(idx_ty, p3)])
                        go1 = memref_d.load(doutr, [arith.index_cast(idx_ty, p3_1)])
                        go2 = memref_d.load(doutr, [arith.index_cast(idx_ty, p3_2)])

                        if l_dim <= 1:
                            iz = c0_f
                            in_z = arith.constant(ir.IntegerType.get_signless(1), 0)
                        else:
                            gray = math_d.fma(
                                r,
                                arith.constant(f32, _LUMA_R),
                                math_d.fma(
                                    g,
                                    arith.constant(f32, _LUMA_G),
                                    arith.mulf(b, arith.constant(f32, _LUMA_B)),
                                ),
                            )
                            z_norm = arith.subf(arith.mulf(gray, c2_f), c1_f)
                            z_raw = arith.mulf(arith.mulf(arith.addf(z_norm, c1_f), c05_f), hi_z_f)
                            iz = _clamp_f32(z_raw, c0_f, hi_z_f)
                            in_z = arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OGT, z_raw, c0_f),
                                arith.cmpf(arith.CmpFPredicate.OLT, z_raw, hi_z_f),
                            )

                        iz0_f = math_d.floor(iz)
                        iz0 = arith.fptosi(i32, iz0_f)
                        iz1 = arith.minsi(arith.addi(iz0, c1_i), arith.constant(i32, l_dim - 1))
                        wx1, wy1, wz1 = (
                            arith.subf(ix, ix0_f),
                            arith.subf(iy, iy0_f),
                            arith.subf(iz, iz0_f),
                        )
                        wx0, wy0, wz0 = (
                            arith.subf(c1_f, wx1),
                            arith.subf(c1_f, wy1),
                            arith.subf(c1_f, wz1),
                        )
                        w00, w01 = arith.mulf(wy0, wx0), arith.mulf(wy0, wx1)
                        w10, w11 = arith.mulf(wy1, wx0), arith.mulf(wy1, wx1)

                        sg_z0 = _smem_addr_u32(sg_base, arith.muli(iz0, c48_i), 2)
                        sg_z1 = _smem_addr_u32(sg_base, arith.muli(iz1, c48_i), 2)
                        if not use_warp_z:
                            sa_z0 = _smem_addr_u32(w_sa_base, arith.muli(iz0, c48_i), 2)
                            sa_z1 = _smem_addr_u32(w_sa_base, arith.muli(iz1, c48_i), 2)

                        gos = (go0, go1, go2)
                        rgb1 = (r, g, b, c1_f)
                        d_rgb = [c0_f, c0_f, c0_f]
                        d_iz = c0_f
                        w_xy = (w00, w01, w10, w11)
                        for row in range(3):
                            go_r = gos[row]
                            for col in range(4):
                                ch = row * 4 + col
                                bo = ch * 4
                                s0 = math_d.fma(
                                    w00,
                                    _ptx_ld_shared_f32(sg_z0, bo),
                                    math_d.fma(
                                        w01,
                                        _ptx_ld_shared_f32(sg_z0, bo + 48),
                                        math_d.fma(
                                            w10,
                                            _ptx_ld_shared_f32(sg_z0, bo + 96),
                                            arith.mulf(w11, _ptx_ld_shared_f32(sg_z0, bo + 144)),
                                        ),
                                    ),
                                )
                                s1 = math_d.fma(
                                    w00,
                                    _ptx_ld_shared_f32(sg_z1, bo),
                                    math_d.fma(
                                        w01,
                                        _ptx_ld_shared_f32(sg_z1, bo + 48),
                                        math_d.fma(
                                            w10,
                                            _ptx_ld_shared_f32(sg_z1, bo + 96),
                                            arith.mulf(w11, _ptx_ld_shared_f32(sg_z1, bo + 144)),
                                        ),
                                    ),
                                )
                                a_val = math_d.fma(s1, wz1, arith.mulf(s0, wz0))
                                if col < 3:
                                    d_rgb[col] = math_d.fma(a_val, go_r, d_rgb[col])
                                gc = arith.mulf(go_r, rgb1[col])
                                d_iz = math_d.fma(arith.subf(s1, s0), gc, d_iz)
                                if not use_warp_z:
                                    gc_z0 = arith.mulf(gc, wz0)
                                    gc_z1 = arith.mulf(gc, wz1)
                                    for crn, wc in enumerate(w_xy):
                                        c_off = arith.constant(i32, (crn * 12 + ch) * 4)
                                        _ptx_red_shared_add_f32(
                                            arith.addi(sa_z0, c_off), arith.mulf(gc_z0, wc)
                                        )
                                        _ptx_red_shared_add_f32(
                                            arith.addi(sa_z1, c_off), arith.mulf(gc_z1, wc)
                                        )

                        d_gray = arith.select(in_z, arith.mulf(d_iz, hi_z_f), c0_f)
                        dr = math_d.fma(d_gray, arith.constant(f32, _LUMA_R), d_rgb[0])
                        dg = math_d.fma(d_gray, arith.constant(f32, _LUMA_G), d_rgb[1])
                        db = math_d.fma(d_gray, arith.constant(f32, _LUMA_B), d_rgb[2])
                        memref_d.store(dr, drgbr, [arith.index_cast(idx_ty, p3)])
                        memref_d.store(dg, drgbr, [arith.index_cast(idx_ty, p3_1)])
                        memref_d.store(db, drgbr, [arith.index_cast(idx_ty, p3_2)])
                        if use_warp_z:
                            lane_zmask = arith.ori(arith.shli(c1_i, iz0), arith.shli(c1_i, iz1))
                            scf.yield_(
                                [
                                    lane_zmask,
                                    iz0,
                                    iz1,
                                    w00,
                                    w01,
                                    w10,
                                    w11,
                                    wz0,
                                    wz1,
                                    go0,
                                    go1,
                                    go2,
                                    r,
                                    g,
                                    b,
                                ]
                            )
                        else:
                            scf.yield_([])
                    if use_warp_z:
                        with ir.InsertionPoint(if_own.else_block):
                            scf.yield_([c0_i, c_neg1_i, c_neg1_i, *(c0_f,) * 12])
                        (
                            lane_zmask,
                            iz0_r,
                            iz1_r,
                            w00_r,
                            w01_r,
                            w10_r,
                            w11_r,
                            wz0_r,
                            wz1_r,
                            go0_r,
                            go1_r,
                            go2_r,
                            r_r,
                            g_r,
                            b_r,
                        ) = if_own.results
                        # Convergent warp reduction over active luminance slices avoids
                        # 32-way SMEM atomic contention on smooth/uniform image regions.
                        active_z0 = _ptx_redux_or_b32(lane_zmask)
                        az_loop, az_bef, az_aft = _make_while([i32], [active_z0])
                        with ir.InsertionPoint(az_bef):
                            az = az_bef.arguments[0]
                            scf.condition(arith.cmpi(arith.CmpIPredicate.ne, az, c0_i), [az])
                        with ir.InsertionPoint(az_aft):
                            az = az_aft.arguments[0]
                            z_cur = _ptx_ctz_b32(az)
                            wz_eff = arith.addf(
                                arith.select(
                                    arith.cmpi(arith.CmpIPredicate.eq, iz0_r, z_cur), wz0_r, c0_f
                                ),
                                arith.select(
                                    arith.cmpi(arith.CmpIPredicate.eq, iz1_r, z_cur), wz1_r, c0_f
                                ),
                            )
                            sa_z = _smem_addr_u32(w_sa_base, arith.muli(z_cur, c48_i), 2)
                            gos_r = (go0_r, go1_r, go2_r)
                            rgb1_r = (r_r, g_r, b_r, c1_f)
                            w_xy_r = (w00_r, w01_r, w10_r, w11_r)
                            for row in range(3):
                                go_row = gos_r[row]
                                for col in range(4):
                                    ch = row * 4 + col
                                    gc_z = arith.mulf(arith.mulf(go_row, rgb1_r[col]), wz_eff)
                                    red_c = []
                                    for wc in w_xy_r:
                                        vk = arith.mulf(gc_z, wc)
                                        vk = _mlir_warp_sum_f32(vk)
                                        red_c.append(vk)
                                    if_l0 = scf.IfOp(is_l0)
                                    with ir.InsertionPoint(if_l0.then_block):
                                        for crn, vk in enumerate(red_c):
                                            bo = (crn * 12 + ch) * 4
                                            if per_warp:
                                                cur = _ptx_ld_shared_f32(sa_z, bo)
                                                _ptx_st_shared_f32(arith.addf(cur, vk), sa_z, bo)
                                            else:
                                                _ptx_red_shared_add_f32(
                                                    arith.addi(sa_z, arith.constant(i32, bo)), vk
                                                )
                                        scf.yield_([])
                            scf.yield_([arith.andi(az, arith.subi(az, c1_i))])
                        del az_loop
                    scf.yield_([arith.addi(i_v, c256_i)])

                gpu_d.barrier()
                # Collapse per-warp buffers (when enabled) and flush 4 * L * 12 floats to GMEM.
                fl_loop, fl_bef, fl_aft = _make_while([i32], [tid])
                with ir.InsertionPoint(fl_bef):
                    k_v = fl_bef.arguments[0]
                    scf.condition(arith.cmpi(arith.CmpIPredicate.slt, k_v, c_cell), [k_v])
                with ir.InsertionPoint(fl_aft):
                    k_v = fl_aft.arguments[0]
                    acc = _ptx_ld_shared_f32(_smem_addr_u32(sa_base, k_v, 2))
                    if per_warp:
                        for w_i in range(1, _WARPS):
                            acc = arith.addf(
                                acc,
                                _ptx_ld_shared_f32(
                                    _smem_addr_u32(sa_base, k_v, 2), w_i * cell_elems * 4
                                ),
                            )
                    if_nz = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, acc, c0_f))
                    with ir.InsertionPoint(if_nz.then_block):
                        z_i = arith.divui(k_v, c48_i)
                        rem48 = arith.subi(k_v, arith.muli(z_i, c48_i))
                        crn = arith.divui(rem48, c12_i)
                        ch = arith.subi(rem48, arith.muli(crn, c12_i))
                        yy = arith.select(arith.cmpi(arith.CmpIPredicate.sge, crn, c2_i), cy1, cy)
                        xx = arith.select(
                            arith.cmpi(arith.CmpIPredicate.ne, arith.andi(crn, c1_i), c0_i), cx1, cx
                        )
                        g_off = arith.addi(
                            b_gbase,
                            arith.addi(
                                arith.muli(ch, c_lyx),
                                arith.addi(
                                    arith.muli(z_i, c_yx), arith.addi(arith.muli(yy, c_x), xx)
                                ),
                            ),
                        )
                        _emit_atomic_add_elem(gsr, g_off, acc, True)
                        scf.yield_([])
                    scf.yield_([arith.addi(k_v, c256_i)])
                del px_loop, ld_loop, fl_loop, is_l0, c_neg1_i, c_neg32_i
                scf.yield_([])

        _run_bg_bwd(g_ref, rgb_ref, idx_ref, dout_ref, drgb_ref, gs_out_ref, s_g_ref, s_a_ref)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((total_px * 3,), jnp.float32),
            jax.ShapeDtypeStruct((b_cnt * v_stride,), jnp.float32),
        ),
        grid=(b_cnt * y_dim * x_dim * y_splits,),
        input_output_aliases={4: 1},
        uninit_outputs=True,
        scratch_types=(
            plgpu.SMEM((cell_elems,), jnp.float32),
            plgpu.SMEM((acc_elems,), jnp.float32),
        ),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(grids_1d, rgb_1d, idx_1d, dout_1d, grad_sel_zero)


@functools.partial(jax.custom_vjp, nondiff_argnums=(3, 4, 5, 6, 7, 8, 9))
@vary_outputs
def _bilateral_grid_pallas_op(
    grids: Array,
    rgb: Array,
    idx: Array,
    v_cnt: int,
    b_cnt: int,
    h_img: int,
    w_img: int,
    l_dim: int,
    y_dim: int,
    x_dim: int,
) -> Array:
    del v_cnt
    out_1d = _bg_fwd_kernel_call(
        grids.reshape(-1),
        rgb.reshape(-1),
        idx.reshape(-1),
        b_cnt=b_cnt,
        h_img=h_img,
        w_img=w_img,
        l_dim=l_dim,
        y_dim=y_dim,
        x_dim=x_dim,
    )
    return out_1d.reshape(b_cnt, h_img, w_img, 3)


def _bilateral_grid_pallas_fwd(
    grids: Array,
    rgb: Array,
    idx: Array,
    v_cnt: int,
    b_cnt: int,
    h_img: int,
    w_img: int,
    l_dim: int,
    y_dim: int,
    x_dim: int,
):
    out = _bg_fwd_kernel_call(
        grids.reshape(-1),
        rgb.reshape(-1),
        idx.reshape(-1),
        b_cnt=b_cnt,
        h_img=h_img,
        w_img=w_img,
        l_dim=l_dim,
        y_dim=y_dim,
        x_dim=x_dim,
    ).reshape(b_cnt, h_img, w_img, 3)
    del v_cnt
    return out, (grids, rgb, idx)


def _bilateral_grid_pallas_bwd(
    v_cnt: int,
    b_cnt: int,
    h_img: int,
    w_img: int,
    l_dim: int,
    y_dim: int,
    x_dim: int,
    res,
    g_out: Array,
):
    grids, rgb, idx = res
    drgb_1d, gsel_1d = _bg_bwd_kernel_call(
        grids.reshape(-1),
        rgb.reshape(-1),
        idx.reshape(-1),
        jnp.asarray(g_out, dtype=jnp.float32).reshape(-1),
        b_cnt=b_cnt,
        h_img=h_img,
        w_img=w_img,
        l_dim=l_dim,
        y_dim=y_dim,
        x_dim=x_dim,
    )
    gsel = gsel_1d.reshape(b_cnt, 12, l_dim, y_dim, x_dim)
    z_grids = jnp.zeros((v_cnt, 12, l_dim, y_dim, x_dim), dtype=grids.dtype)
    if b_cnt == 1:
        g_grids = z_grids.at[idx[0]].set(gsel[0].astype(grids.dtype))
    else:
        g_grids = z_grids.at[idx].add(gsel.astype(grids.dtype))
    return g_grids, drgb_1d.reshape(b_cnt, h_img, w_img, 3), None


_bilateral_grid_pallas_op.defvjp(
    vma_fwd(_bilateral_grid_pallas_fwd), vma_bwd(_bilateral_grid_pallas_bwd)
)


def bilateral_grid_pallas_supported(grids: Array, rgb: Array) -> bool:
    """Return whether ``apply_bilateral_grid_pallas`` covers ``(grids, rgb)``."""
    if grids.ndim != 5 or rgb.ndim != 4 or grids.dtype != jnp.float32:
        return False
    v_cnt, ch, l_dim, y_dim, x_dim = grids.shape
    b_cnt, h_img, w_img, rgb_c = rgb.shape
    return (
        v_cnt > 0
        and b_cnt > 0
        and h_img > 0
        and w_img > 0
        and ch == 12
        and rgb_c == 3
        and 1 <= l_dim <= _BG_MAX_L
        and 1 <= y_dim * x_dim <= _BG_MAX_XY
    )


def apply_bilateral_grid_pallas(grids: Array, rgb: Array, view_ids: Array) -> Array:
    """Fused Pallas Mosaic GPU bilateral grid slicing with SMEM-reduced grid gradients."""
    rgb_f = jnp.asarray(rgb, dtype=jnp.float32)
    v_cnt, _, l_dim, y_dim, x_dim = (int(d) for d in grids.shape)
    b_cnt, h_img, w_img, _ = (int(d) for d in rgb_f.shape)
    raw_idx = jnp.asarray(view_ids, dtype=jnp.int32).reshape(b_cnt)
    idx = jnp.clip(jnp.where(raw_idx < 0, raw_idx + v_cnt, raw_idx), 0, v_cnt - 1)
    return _bilateral_grid_pallas_op(
        grids, rgb_f, idx, v_cnt, b_cnt, h_img, w_img, l_dim, y_dim, x_dim
    )
