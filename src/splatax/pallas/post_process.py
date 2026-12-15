# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Fused Pallas Mosaic GPU kernels for BilateralGrid and PPISP post-processing."""

from __future__ import annotations

import functools
import math

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from jax.pallas import cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, llvm, math as math_d, memref as memref_d, scf

from .._math import _fixed_order_sum, _take_fixed_order
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _emit_atomic_add_elem,
    _is_blackwell,
    _ptx_ld_shared_f32,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_st_bulk_shared_zero,
    _ptx_st_shared_f32,
    _smem_addr_u32,
    _smem_base_u32,
    mgpu_call,
)
from ._mlir_math import _mlir_warp_sum_f32
from ._vma import vary_outputs, vma_bwd, vma_fwd

_BLOCK = 256
_WARPS = _BLOCK // 32
_LUMA_R = float(np.float32(0.299))
_LUMA_G = float(np.float32(0.587))
_LUMA_B = float(np.float32(0.114))
_BG_MAX_L = 64
_BG_MAX_XY = 4096
_PPISP_EPS = 1e-6
_PPISP_LOG_EPS = math.log(_PPISP_EPS)
_LN2 = math.log(2.0)


def _clamp_f32(val: ir.Value, lo: ir.Value, hi: ir.Value) -> ir.Value:
    """NaN-safe float32 clamp returning ``lo`` when ``val`` is NaN."""
    v = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, val, lo), val, lo)
    return arith.select(arith.cmpf(arith.CmpFPredicate.OLT, v, hi), v, hi)


def _make_while(tys: list[ir.Type], inits: list[ir.Value]):
    op = scf.WhileOp(tys, inits)
    return op, op.before.blocks.append(*tys), op.after.blocks.append(*tys)


def _ptx_red_shared_add_f32(s_addr_u32: ir.Value, val: ir.Value) -> None:
    """Emit CTA-scoped relaxed ``red.relaxed.cta.shared::cta.add.f32 [$0], $1;``."""
    llvm.inline_asm(
        ir.Type.parse("!llvm.void"),
        [s_addr_u32, val],
        "red.relaxed.cta.shared::cta.add.f32 [$0], $1;",
        "r,f",
        has_side_effects=True,
    )


def _ptx_redux_or_b32(val: ir.Value) -> ir.Value:
    """Full-warp bitwise OR reduction via Hopper/Blackwell ``redux.sync.or.b32``."""
    i32 = ir.IntegerType.get_signless(32)
    return llvm.inline_asm(
        i32,
        [val],
        "redux.sync.or.b32 $0, $1, 0xffffffff;",
        "=r,r",
        has_side_effects=True,
    )


def _ptx_ctz_b32(val: ir.Value) -> ir.Value:
    """Count trailing zero bits of a non-zero 32-bit integer."""
    i32 = ir.IntegerType.get_signless(32)
    return llvm.inline_asm(
        i32,
        [val],
        "brev.b32 $0, $1;\nclz.b32 $0, $0;",
        "=r,r",
        has_side_effects=False,
    )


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


# ---------------------------------------------------------------------------
# Bilateral Grid fused forward & SMEM-reduced backward
# ---------------------------------------------------------------------------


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
        @plgpu.inline_mgpu(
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

        @plgpu.inline_mgpu(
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


# ---------------------------------------------------------------------------
# PPISP fused single-pass forward & deterministic fixed-order backward
# ---------------------------------------------------------------------------


def _load_ppisp_params_ir(p19r: ir.Value, b_i: ir.Value, i32: ir.Type, f32: ir.Type):
    idx_ty = ir.IndexType.get()
    c1_f = arith.constant(f32, 1.0)
    base = arith.muli(b_i, arith.constant(i32, 19))
    vals = [
        memref_d.load(p19r, [arith.index_cast(idx_ty, arith.addi(base, arith.constant(i32, k)))])
        for k in range(19)
    ]
    exp_raw = vals[0]
    exp_cl = _clamp_f32(exp_raw, arith.constant(f32, -4.0), arith.constant(f32, 4.0))
    gain = math_d.exp2(exp_cl)
    in_exp = arith.andi(
        arith.cmpf(arith.CmpFPredicate.OGT, exp_raw, arith.constant(f32, -4.0)),
        arith.cmpf(arith.CmpFPredicate.OLT, exp_raw, arith.constant(f32, 4.0)),
    )
    vig_c = (vals[1], vals[2], vals[3])
    cm = [
        arith.addf(vals[4 + r * 3 + c], c1_f) if r == c else vals[4 + r * 3 + c]
        for r in range(3)
        for c in range(3)
    ]
    cb = (vals[13], vals[14], vals[15])
    gam_d = (vals[16], vals[17], vals[18])
    c_log_eps = arith.constant(f32, _PPISP_LOG_EPS)
    cm1_f = arith.constant(f32, -1.0)
    gam = []
    in_gam = []
    slopes = []
    for gd in gam_d:
        g_cl = _clamp_f32(gd, cm1_f, c1_f)
        gv = math_d.exp(g_cl)
        gam.append(gv)
        in_gam.append(
            arith.andi(
                arith.cmpf(arith.CmpFPredicate.OGT, gd, cm1_f),
                arith.cmpf(arith.CmpFPredicate.OLT, gd, c1_f),
            )
        )
        slopes.append(math_d.exp(arith.mulf(arith.subf(gv, c1_f), c_log_eps)))
    return gain, in_exp, vig_c, cm, cb, tuple(gam), tuple(in_gam), tuple(slopes)


def _ppisp_r246_ir(px: ir.Value, py: ir.Value, w_img: int, h_img: int, i32: ir.Type, f32: ir.Type):
    cm1_f = arith.constant(f32, -1.0)
    c1_f = arith.constant(f32, 1.0)
    if w_img <= 1:
        gx = cm1_f
    else:
        gx_lin = math_d.fma(
            arith.sitofp(f32, px), arith.constant(f32, 2.0 / float(w_img - 1)), cm1_f
        )
        gx = arith.select(
            arith.cmpi(arith.CmpIPredicate.eq, px, arith.constant(i32, w_img - 1)), c1_f, gx_lin
        )
    if h_img <= 1:
        gy = cm1_f
    else:
        gy_lin = math_d.fma(
            arith.sitofp(f32, py), arith.constant(f32, 2.0 / float(h_img - 1)), cm1_f
        )
        gy = arith.select(
            arith.cmpi(arith.CmpIPredicate.eq, py, arith.constant(i32, h_img - 1)), c1_f, gy_lin
        )
    r2 = math_d.fma(gx, gx, arith.mulf(gy, gy))
    r4 = arith.mulf(r2, r2)
    r6 = arith.mulf(r4, r2)
    return r2, r4, r6


def _ppisp_fwd_kernel_call(
    rgb_1d: Array, p19_1d: Array, b_cnt: int, h_img: int, w_img: int
) -> Array:
    hw = h_img * w_img
    total_px = b_cnt * hw

    def kernel(rgb_ref, p19_ref, out_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                _REF_RO,
                _REF_RO,
                _REF_WO,
            ),
            return_type=(),
        )
        def _run_ppisp_fwd(ctx, rgbr, p19r, outr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            c1_i, c2_i, c3_i = (
                arith.constant(i32, 1),
                arith.constant(i32, 2),
                arith.constant(i32, 3),
            )
            c0_f, c1_f = arith.constant(f32, 0.0), arith.constant(f32, 1.0)
            c_eps = arith.constant(f32, _PPISP_EPS)
            c_ten = arith.constant(f32, 10.0)
            c_vlo, c_vhi = arith.constant(f32, 0.1), arith.constant(f32, 2.0)

            lin_blk = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            blks_per_b = cdiv(hw, _BLOCK)
            if b_cnt == 1:
                b_i = arith.constant(i32, 0)
                bx = lin_blk
            else:
                c_bpb = arith.constant(i32, blks_per_b)
                b_i = arith.divui(lin_blk, c_bpb)
                bx = arith.subi(lin_blk, arith.muli(b_i, c_bpb))
            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            pix = arith.addi(arith.muli(bx, arith.constant(i32, _BLOCK)), tid)
            if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, pix, arith.constant(i32, hw)))
            with ir.InsertionPoint(if_in.then_block):
                gain, _, (v0, v1, v2), cm, cb, gam, _, slopes = _load_ppisp_params_ir(
                    p19r, b_i, i32, f32
                )
                c_w = arith.constant(i32, w_img)
                py = arith.divui(pix, c_w)
                px = arith.subi(pix, arith.muli(py, c_w))
                r2, r4, r6 = _ppisp_r246_ir(px, py, w_img, h_img, i32, f32)
                vig = _clamp_f32(
                    math_d.fma(v0, r2, math_d.fma(v1, r4, math_d.fma(v2, r6, c1_f))), c_vlo, c_vhi
                )
                scale = arith.mulf(gain, vig)

                g_pix = arith.addi(arith.muli(b_i, arith.constant(i32, hw)), pix)
                p3 = arith.muli(g_pix, c3_i)
                x2_0 = arith.mulf(memref_d.load(rgbr, [arith.index_cast(idx_ty, p3)]), scale)
                x2_1 = arith.mulf(
                    memref_d.load(rgbr, [arith.index_cast(idx_ty, arith.addi(p3, c1_i))]), scale
                )
                x2_2 = arith.mulf(
                    memref_d.load(rgbr, [arith.index_cast(idx_ty, arith.addi(p3, c2_i))]), scale
                )
                for ch in range(3):
                    x3 = math_d.fma(
                        cm[ch * 3],
                        x2_0,
                        math_d.fma(cm[ch * 3 + 1], x2_1, math_d.fma(cm[ch * 3 + 2], x2_2, cb[ch])),
                    )
                    x_pos = _clamp_f32(x3, c0_f, c_ten)
                    gt_eps = arith.cmpf(arith.CmpFPredicate.OGT, x_pos, c_eps)
                    x_safe = arith.select(gt_eps, x_pos, c_eps)
                    xp = arith.select(
                        gt_eps,
                        math_d.exp(arith.mulf(gam[ch], math_d.log(x_safe))),
                        arith.mulf(x_pos, slopes[ch]),
                    )
                    out_v = _clamp_f32(xp, c0_f, c1_f)
                    dst = p3 if ch == 0 else arith.addi(p3, arith.constant(i32, ch))
                    memref_d.store(out_v, outr, [arith.index_cast(idx_ty, dst)])
                scf.yield_([])

        _run_ppisp_fwd(rgb_ref, p19_ref, out_ref)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((total_px * 3,), jnp.float32),
        grid=(b_cnt * cdiv(hw, _BLOCK),),
        num_threads=2,
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(rgb_1d, p19_1d)


def _ppisp_bwd_kernel_call(
    rgb_1d: Array, p19_1d: Array, dout_1d: Array, b_cnt: int, h_img: int, w_img: int
) -> tuple[Array, Array]:
    hw = h_img * w_img
    total_px = b_cnt * hw
    n_ctas = max(min(cdiv(hw, _BLOCK), 256), 1)
    stride = n_ctas * _BLOCK

    def kernel(rgb_ref, p19_ref, dout_ref, drgb_ref, part_ref, s_red_ref):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 3,
                _REF_WO,
                _REF_WO,
                _REF_RW,
            ),
            return_type=(),
        )
        def _run_ppisp_bwd(ctx, rgbr, p19r, doutr, drgbr, partr, sred):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()
            c0_i, c1_i, c2_i, c3_i = (
                arith.constant(i32, 0),
                arith.constant(i32, 1),
                arith.constant(i32, 2),
                arith.constant(i32, 3),
            )
            c0_f, c1_f = arith.constant(f32, 0.0), arith.constant(f32, 1.0)
            c_eps = arith.constant(f32, _PPISP_EPS)
            c_log_eps = arith.constant(f32, _PPISP_LOG_EPS)
            c_ten = arith.constant(f32, 10.0)
            c_vlo, c_vhi = arith.constant(f32, 0.1), arith.constant(f32, 2.0)
            c_hw = arith.constant(i32, hw)
            c_w = arith.constant(i32, w_img)
            c_stride = arith.constant(i32, stride)

            lin_blk = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            if b_cnt == 1:
                b_i = c0_i
                bx = lin_blk
            else:
                c_nc = arith.constant(i32, n_ctas)
                b_i = arith.divui(lin_blk, c_nc)
                bx = arith.subi(lin_blk, arith.muli(b_i, c_nc))
            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            warp = arith.shrui(tid, arith.constant(i32, 5))
            lane = arith.andi(tid, arith.constant(i32, 31))

            gain, in_exp, (v0, v1, v2), cm, cb, gam, in_gam, slopes = _load_ppisp_params_ir(
                p19r, b_i, i32, f32
            )
            b_px_base = arith.muli(b_i, c_hw)
            start_pix = arith.addi(arith.muli(bx, arith.constant(i32, _BLOCK)), tid)

            loop_tys = [i32, *([f32] * 19)]
            loop, loop_bef, loop_aft = _make_while(loop_tys, [start_pix, *([c0_f] * 19)])
            with ir.InsertionPoint(loop_bef):
                args_b = list(loop_bef.arguments)
                scf.condition(arith.cmpi(arith.CmpIPredicate.slt, args_b[0], c_hw), args_b)
            with ir.InsertionPoint(loop_aft):
                args_a = list(loop_aft.arguments)
                pix = args_a[0]
                acc = args_a[1:]
                py = arith.divui(pix, c_w)
                px = arith.subi(pix, arith.muli(py, c_w))
                r2, r4, r6 = _ppisp_r246_ir(px, py, w_img, h_img, i32, f32)
                vig_raw = math_d.fma(v0, r2, math_d.fma(v1, r4, math_d.fma(v2, r6, c1_f)))
                vig = _clamp_f32(vig_raw, c_vlo, c_vhi)
                in_vig = arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OGT, vig_raw, c_vlo),
                    arith.cmpf(arith.CmpFPredicate.OLT, vig_raw, c_vhi),
                )

                p3 = arith.muli(arith.addi(b_px_base, pix), c3_i)
                p3_1, p3_2 = arith.addi(p3, c1_i), arith.addi(p3, c2_i)
                x1 = [
                    arith.mulf(memref_d.load(rgbr, [arith.index_cast(idx_ty, p3)]), gain),
                    arith.mulf(memref_d.load(rgbr, [arith.index_cast(idx_ty, p3_1)]), gain),
                    arith.mulf(memref_d.load(rgbr, [arith.index_cast(idx_ty, p3_2)]), gain),
                ]
                x2 = [arith.mulf(x1[0], vig), arith.mulf(x1[1], vig), arith.mulf(x1[2], vig)]
                go = [
                    memref_d.load(doutr, [arith.index_cast(idx_ty, p3)]),
                    memref_d.load(doutr, [arith.index_cast(idx_ty, p3_1)]),
                    memref_d.load(doutr, [arith.index_cast(idx_ty, p3_2)]),
                ]

                gx3 = []
                for ch in range(3):
                    x3 = math_d.fma(
                        cm[ch * 3],
                        x2[0],
                        math_d.fma(
                            cm[ch * 3 + 1], x2[1], math_d.fma(cm[ch * 3 + 2], x2[2], cb[ch])
                        ),
                    )
                    x_pos = _clamp_f32(x3, c0_f, c_ten)
                    in_xpos = arith.andi(
                        arith.cmpf(arith.CmpFPredicate.OGT, x3, c0_f),
                        arith.cmpf(arith.CmpFPredicate.OLT, x3, c_ten),
                    )
                    gt_eps = arith.cmpf(arith.CmpFPredicate.OGT, x_pos, c_eps)
                    x_safe = arith.select(gt_eps, x_pos, c_eps)
                    lx = math_d.log(x_safe)
                    gm1 = arith.subf(gam[ch], c1_f)
                    xp_hi = math_d.exp(arith.mulf(gam[ch], lx))
                    xp_lo = arith.mulf(x_pos, slopes[ch])
                    xp = arith.select(gt_eps, xp_hi, xp_lo)
                    dxp_dx = arith.select(
                        gt_eps, arith.mulf(gam[ch], math_d.exp(arith.mulf(gm1, lx))), slopes[ch]
                    )
                    dxp_dg = arith.select(
                        gt_eps, arith.mulf(xp_hi, lx), arith.mulf(xp_lo, c_log_eps)
                    )
                    in_out = arith.andi(
                        arith.cmpf(arith.CmpFPredicate.OGT, xp, c0_f),
                        arith.cmpf(arith.CmpFPredicate.OLT, xp, c1_f),
                    )
                    g_xp = arith.select(in_out, go[ch], c0_f)
                    acc[16 + ch] = arith.addf(
                        acc[16 + ch], arith.mulf(g_xp, arith.mulf(dxp_dg, gam[ch]))
                    )
                    g3 = arith.select(in_xpos, arith.mulf(g_xp, dxp_dx), c0_f)
                    gx3.append(g3)
                    acc[13 + ch] = arith.addf(acc[13 + ch], g3)
                    for col in range(3):
                        acc[4 + ch * 3 + col] = math_d.fma(g3, x2[col], acc[4 + ch * 3 + col])

                gx2 = [
                    math_d.fma(
                        cm[col],
                        gx3[0],
                        math_d.fma(cm[3 + col], gx3[1], arith.mulf(cm[6 + col], gx3[2])),
                    )
                    for col in range(3)
                ]
                g_vig_raw = math_d.fma(
                    gx2[0], x1[0], math_d.fma(gx2[1], x1[1], arith.mulf(gx2[2], x1[2]))
                )
                g_vig = arith.select(in_vig, g_vig_raw, c0_f)
                acc[1] = math_d.fma(g_vig, r2, acc[1])
                acc[2] = math_d.fma(g_vig, r4, acc[2])
                acc[3] = math_d.fma(g_vig, r6, acc[3])

                gx1_0, gx1_1, gx1_2 = (
                    arith.mulf(gx2[0], vig),
                    arith.mulf(gx2[1], vig),
                    arith.mulf(gx2[2], vig),
                )
                acc[0] = math_d.fma(
                    gx1_0, x1[0], math_d.fma(gx1_1, x1[1], math_d.fma(gx1_2, x1[2], acc[0]))
                )
                memref_d.store(arith.mulf(gx1_0, gain), drgbr, [arith.index_cast(idx_ty, p3)])
                memref_d.store(arith.mulf(gx1_1, gain), drgbr, [arith.index_cast(idx_ty, p3_1)])
                memref_d.store(arith.mulf(gx1_2, gain), drgbr, [arith.index_cast(idx_ty, p3_2)])
                scf.yield_([arith.addi(pix, c_stride), *acc])

            # Deterministic warp butterfly reduction + 8-warp SMEM reduction -> partials[b, bx, 19].
            s_base = _smem_base_u32(sred)
            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i)
            red_vals = list(loop.results[1:])
            for k in range(19):
                vk = red_vals[k]
                vk = _mlir_warp_sum_f32(vk)
                red_vals[k] = vk
            if_l0 = scf.IfOp(is_l0)
            with ir.InsertionPoint(if_l0.then_block):
                w_off = _smem_addr_u32(s_base, arith.muli(warp, arith.constant(i32, 19)), 2)
                for k in range(19):
                    _ptx_st_shared_f32(red_vals[k], w_off, k * 4)
                scf.yield_([])
            gpu_d.barrier()
            if_out = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid, arith.constant(i32, 19)))
            with ir.InsertionPoint(if_out.then_block):
                tot = _ptx_ld_shared_f32(_smem_addr_u32(s_base, tid, 2))
                for w_i in range(1, _WARPS):
                    tot = arith.addf(
                        tot, _ptx_ld_shared_f32(_smem_addr_u32(s_base, tid, 2), w_i * 19 * 4)
                    )
                tot = arith.select(
                    arith.cmpi(arith.CmpIPredicate.eq, tid, c0_i),
                    arith.select(in_exp, arith.mulf(tot, arith.constant(f32, _LN2)), c0_f),
                    tot,
                )
                for ch in range(3):
                    tot = arith.select(
                        arith.cmpi(arith.CmpIPredicate.eq, tid, arith.constant(i32, 16 + ch)),
                        arith.select(in_gam[ch], tot, c0_f),
                        tot,
                    )
                slot = arith.addi(
                    arith.muli(
                        arith.addi(arith.muli(b_i, arith.constant(i32, n_ctas)), bx),
                        arith.constant(i32, 19),
                    ),
                    tid,
                )
                memref_d.store(tot, partr, [arith.index_cast(idx_ty, slot)])
                scf.yield_([])

        _run_ppisp_bwd(rgb_ref, p19_ref, dout_ref, drgb_ref, part_ref, s_red_ref)

    drgb_1d, partials_1d = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((total_px * 3,), jnp.float32),
            jax.ShapeDtypeStruct((b_cnt * n_ctas * 19,), jnp.float32),
        ),
        grid=(b_cnt * n_ctas,),
        uninit_outputs=True,
        scratch_types=(plgpu.SMEM((_WARPS * 19,), jnp.float32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(rgb_1d, p19_1d, dout_1d)
    dp19 = _fixed_order_sum(partials_1d.reshape(b_cnt, n_ctas, 19), axis=1)
    return drgb_1d.reshape(b_cnt, h_img, w_img, 3), dp19


@functools.partial(jax.custom_vjp, nondiff_argnums=(2, 3, 4))
@vary_outputs
def _ppisp_pallas_op(rgb: Array, p19: Array, b_cnt: int, h_img: int, w_img: int) -> Array:
    return _ppisp_fwd_kernel_call(rgb.reshape(-1), p19.reshape(-1), b_cnt, h_img, w_img).reshape(
        b_cnt, h_img, w_img, 3
    )


def _ppisp_pallas_fwd(rgb: Array, p19: Array, b_cnt: int, h_img: int, w_img: int):
    out = _ppisp_fwd_kernel_call(rgb.reshape(-1), p19.reshape(-1), b_cnt, h_img, w_img).reshape(
        b_cnt, h_img, w_img, 3
    )
    return out, (rgb, p19)


def _ppisp_pallas_bwd(b_cnt: int, h_img: int, w_img: int, res, g_out: Array):
    rgb, p19 = res
    return _ppisp_bwd_kernel_call(
        rgb.reshape(-1),
        p19.reshape(-1),
        jnp.asarray(g_out, dtype=jnp.float32).reshape(-1),
        b_cnt,
        h_img,
        w_img,
    )


_ppisp_pallas_op.defvjp(vma_fwd(_ppisp_pallas_fwd), vma_bwd(_ppisp_pallas_bwd))


def apply_ppisp_pallas(
    params: dict[str, Array],
    rgb: Array,
    image_ids: Array,
    camera_ids: Array,
) -> Array:
    """Fused Pallas Mosaic GPU PPISP with bitwise-reproducible per-CTA fixed-order reduction."""
    x = jnp.asarray(rgb, dtype=jnp.float32)
    b_cnt, h_img, w_img, _ = (int(d) for d in x.shape)
    img_idx = jnp.asarray(image_ids, dtype=jnp.int32).reshape(b_cnt)
    cam_idx = jnp.asarray(camera_ids, dtype=jnp.int32).reshape(b_cnt)
    p19 = jnp.concatenate(
        [
            _take_fixed_order(params["exposure"], img_idx).astype(jnp.float32).reshape(b_cnt, 1),
            _take_fixed_order(params["vignetting"], cam_idx).astype(jnp.float32).reshape(b_cnt, 3),
            _take_fixed_order(params["color_matrix_delta"], img_idx)
            .astype(jnp.float32)
            .reshape(b_cnt, 9),
            _take_fixed_order(params["color_bias"], img_idx).astype(jnp.float32).reshape(b_cnt, 3),
            _take_fixed_order(params["crf_gamma_delta"], cam_idx)
            .astype(jnp.float32)
            .reshape(b_cnt, 3),
        ],
        axis=-1,
    )
    return _ppisp_pallas_op(x, p19, b_cnt, h_img, w_img)


def _depth_to_normal_fwd_kernel(
    depths_1d: Array,
    alphas_1d: Array,
    c2w_1d: Array,
    ks_1d: Array,
    *,
    b_cnt: int,
    h_img: int,
    w_img: int,
    div_alpha: bool,
) -> Array:
    """Single-pass Mosaic GPU central-difference depth-to-world-normal kernel."""
    gx = cdiv(w_img, 16)
    gy = cdiv(h_img, 16)
    n_tiles = gx * gy
    hw = h_img * w_img

    def kernel(d_ref, a_ref, c2w_ref, k_ref, out_ref):
        @plgpu.inline_mgpu(
            arg_types=(_REF_RO, _REF_RO, _REF_RO, _REF_RO, _REF_WO),
            return_type=(),
        )
        def _run_d2n(ctx, dr, ar, cr, kr, outr):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            f32 = ir.F32Type.get()

            tid = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))

            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            c3_idx = arith.constant(idx_ty, 3)
            c_gx = arith.constant(i32, gx)
            c_w = arith.constant(i32, w_img)
            c_h = arith.constant(i32, h_img)
            c_wm1 = arith.constant(i32, w_img - 1)
            c_hm1 = arith.constant(i32, h_img - 1)
            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            c_eps_a = arith.constant(f32, 1e-10)

            if b_cnt == 1:
                b_id = c0_i32
                tile_id = bid
            else:
                c_nt = arith.constant(i32, n_tiles)
                b_id = arith.divui(bid, c_nt)
                tile_id = arith.subi(bid, arith.muli(b_id, c_nt))

            by = arith.divui(tile_id, c_gx)
            bx = arith.subi(tile_id, arith.muli(by, c_gx))
            lx = arith.andi(tid, arith.constant(i32, 15))
            ly = arith.shrui(tid, arith.constant(i32, 4))
            px = arith.addi(arith.shli(bx, arith.constant(i32, 4)), lx)
            py = arith.addi(arith.shli(by, arith.constant(i32, 4)), ly)

            in_img = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, px, c_w),
                arith.cmpi(arith.CmpIPredicate.slt, py, c_h),
            )
            if_in = scf.IfOp(in_img)
            with ir.InsertionPoint(if_in.then_block):
                img_base = arith.muli(b_id, arith.constant(i32, hw))
                pix_off = arith.addi(img_base, arith.addi(arith.muli(py, c_w), px))
                out_base = arith.muli(arith.index_cast(idx_ty, pix_off), c3_idx)

                is_inner = arith.andi(
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sgt, px, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, px, c_wm1),
                    ),
                    arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sgt, py, c0_i32),
                        arith.cmpi(arith.CmpIPredicate.slt, py, c_hm1),
                    ),
                )
                if_inner = scf.IfOp(is_inner, [f32, f32, f32], has_else=True)
                with ir.InsertionPoint(if_inner.then_block):
                    k_base = arith.muli(b_id, arith.constant(i32, 9))
                    c_base = arith.muli(b_id, arith.constant(i32, 16))

                    def _ld_k(off: int) -> ir.Value:
                        return memref_d.load(
                            kr,
                            [
                                arith.index_cast(
                                    idx_ty, arith.addi(k_base, arith.constant(i32, off))
                                )
                            ],
                        )

                    def _ld_c(off: int) -> ir.Value:
                        return memref_d.load(
                            cr,
                            [
                                arith.index_cast(
                                    idx_ty, arith.addi(c_base, arith.constant(i32, off))
                                )
                            ],
                        )

                    inv_fx = _ptx_rcp_approx(_ld_k(0))
                    cx_v = _ld_k(2)
                    inv_fy = _ptx_rcp_approx(_ld_k(4))
                    cy_v = _ld_k(5)

                    r00, r01, r02 = _ld_c(0), _ld_c(1), _ld_c(2)
                    r10, r11, r12 = _ld_c(4), _ld_c(5), _ld_c(6)
                    r20, r21, r22 = _ld_c(8), _ld_c(9), _ld_c(10)

                    def _ld_d(off_i32: ir.Value) -> ir.Value:
                        oi = arith.index_cast(idx_ty, off_i32)
                        dv = memref_d.load(dr, [oi])
                        if div_alpha:
                            av = arith.maxnumf(memref_d.load(ar, [oi]), c_eps_a)
                            dv = arith.divf(dv, av)
                        return dv

                    d_up = _ld_d(arith.subi(pix_off, c_w))
                    d_dn = _ld_d(arith.addi(pix_off, c_w))
                    d_lt = _ld_d(arith.subi(pix_off, c1_i32))
                    d_rt = _ld_d(arith.addi(pix_off, c1_i32))

                    xf = arith.addf(arith.sitofp(f32, px), c05_f32)
                    yf = arith.addf(arith.sitofp(f32, py), c05_f32)
                    ux = arith.mulf(arith.subf(xf, cx_v), inv_fx)
                    uy = arith.mulf(arith.subf(yf, cy_v), inv_fy)
                    ux_rt = arith.addf(ux, inv_fx)
                    ux_lt = arith.subf(ux, inv_fx)
                    uy_dn = arith.addf(uy, inv_fy)
                    uy_up = arith.subf(uy, inv_fy)

                    # Central differences in camera space: dx = p(y+1,x) - p(y-1,x), dy = p(y,x+1) - p(y,x-1)
                    dd_y = arith.subf(d_dn, d_up)
                    dxc0 = arith.mulf(ux, dd_y)
                    dxc1 = math_d.fma(uy_dn, d_dn, arith.negf(arith.mulf(uy_up, d_up)))
                    dxc2 = dd_y

                    dd_x = arith.subf(d_rt, d_lt)
                    dyc0 = math_d.fma(ux_rt, d_rt, arith.negf(arith.mulf(ux_lt, d_lt)))
                    dyc1 = arith.mulf(uy, dd_x)
                    dyc2 = dd_x

                    # Rotate into world space in registers (matches depth_to_normal for any affine R)
                    dxw0 = math_d.fma(r00, dxc0, math_d.fma(r01, dxc1, arith.mulf(r02, dxc2)))
                    dxw1 = math_d.fma(r10, dxc0, math_d.fma(r11, dxc1, arith.mulf(r12, dxc2)))
                    dxw2 = math_d.fma(r20, dxc0, math_d.fma(r21, dxc1, arith.mulf(r22, dxc2)))

                    dyw0 = math_d.fma(r00, dyc0, math_d.fma(r01, dyc1, arith.mulf(r02, dyc2)))
                    dyw1 = math_d.fma(r10, dyc0, math_d.fma(r11, dyc1, arith.mulf(r12, dyc2)))
                    dyw2 = math_d.fma(r20, dyc0, math_d.fma(r21, dyc1, arith.mulf(r22, dyc2)))

                    nx = math_d.fma(dxw1, dyw2, arith.negf(arith.mulf(dxw2, dyw1)))
                    ny = math_d.fma(dxw2, dyw0, arith.negf(arith.mulf(dxw0, dyw2)))
                    nz = math_d.fma(dxw0, dyw1, arith.negf(arith.mulf(dxw1, dyw0)))

                    sq = math_d.fma(nz, nz, math_d.fma(ny, ny, arith.mulf(nx, nx)))
                    ok_n = arith.cmpf(arith.CmpFPredicate.OGT, sq, c0_f32)
                    inv_n = arith.select(
                        ok_n, _ptx_rsqrt_approx(arith.select(ok_n, sq, c1_f32)), c0_f32
                    )
                    scf.yield_(
                        [arith.mulf(nx, inv_n), arith.mulf(ny, inv_n), arith.mulf(nz, inv_n)]
                    )
                with ir.InsertionPoint(if_inner.else_block):
                    scf.yield_([c0_f32, c0_f32, c0_f32])

                memref_d.store(if_inner.results[0], outr, [out_base])
                memref_d.store(
                    if_inner.results[1], outr, [arith.addi(out_base, arith.constant(idx_ty, 1))]
                )
                memref_d.store(
                    if_inner.results[2], outr, [arith.addi(out_base, arith.constant(idx_ty, 2))]
                )
                scf.yield_([])

        _run_d2n(d_ref, a_ref, c2w_ref, k_ref, out_ref)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((b_cnt * hw * 3,), jnp.float32),
        grid=(b_cnt * n_tiles,),
        uninit_outputs=True,
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(depths_1d, alphas_1d, c2w_1d, ks_1d)


@functools.partial(jax.custom_vjp, nondiff_argnums=(4, 5, 6, 7))
@vary_outputs
def _depth_to_normal_pallas_op(
    depths: Array,
    alphas: Array,
    camtoworlds: Array,
    Ks: Array,
    b_cnt: int,
    h_img: int,
    w_img: int,
    div_alpha: bool,
) -> Array:
    out_1d = _depth_to_normal_fwd_kernel(
        depths.astype(jnp.float32).reshape(-1),
        alphas.astype(jnp.float32).reshape(-1),
        camtoworlds.astype(jnp.float32).reshape(-1),
        Ks.astype(jnp.float32).reshape(-1),
        b_cnt=b_cnt,
        h_img=h_img,
        w_img=w_img,
        div_alpha=div_alpha,
    )
    return out_1d.reshape(*depths.shape[:-1], 3)


def _depth_to_normal_pallas_fwd(
    depths: Array,
    alphas: Array,
    camtoworlds: Array,
    Ks: Array,
    b_cnt: int,
    h_img: int,
    w_img: int,
    div_alpha: bool,
):
    out = _depth_to_normal_pallas_op(
        depths, alphas, camtoworlds, Ks, b_cnt, h_img, w_img, div_alpha
    )
    return out, (depths, alphas, camtoworlds, Ks)


def _depth_to_normal_pallas_bwd(
    b_cnt: int, h_img: int, w_img: int, div_alpha: bool, res, g_out: Array
):
    del b_cnt, h_img, w_img
    from ..utils import depth_to_normal as _d2n_ref

    depths, alphas, camtoworlds, Ks = res

    def _ref(d, a, c2w, k):
        d_eff = d / jnp.maximum(a, 1e-10) if div_alpha else d
        return _d2n_ref(d_eff, c2w, k, z_depth=True)

    _, vjp_fn = jax.vjp(_ref, depths, alphas, camtoworlds, Ks)
    return vjp_fn(g_out)


_depth_to_normal_pallas_op.defvjp(
    vma_fwd(_depth_to_normal_pallas_fwd), vma_bwd(_depth_to_normal_pallas_bwd)
)


def depth_to_normal_pallas(
    depths: Array,
    camtoworlds: Array,
    Ks: Array,
    *,
    alphas: Array | None = None,
    div_alpha: bool = False,
) -> Array:
    """Single-pass Mosaic GPU depth-to-world-normal matching ``splatax.utils.depth_to_normal``."""
    h_img, w_img = int(depths.shape[-3]), int(depths.shape[-2])
    lead = depths.shape[:-3]
    b_cnt = int(math.prod(lead)) if lead else 1
    if h_img == 0 or w_img == 0 or b_cnt == 0:
        return jnp.zeros((*depths.shape[:-1], 3), dtype=jnp.float32)
    alpha_arg = (
        alphas.astype(jnp.float32)
        if (div_alpha and alphas is not None)
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    return _depth_to_normal_pallas_op(
        depths.astype(jnp.float32),
        alpha_arg,
        camtoworlds.astype(jnp.float32),
        Ks.astype(jnp.float32),
        b_cnt,
        h_img,
        w_img,
        bool(div_alpha and alphas is not None),
    )


__all__ = [
    "apply_bilateral_grid_pallas",
    "apply_ppisp_pallas",
    "bilateral_grid_pallas_supported",
    "depth_to_normal_pallas",
]
