# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU PPISP forward/backward kernels."""

from __future__ import annotations

import functools
import math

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

from .._math import (
    _fixed_order_sum,
    _take_fixed_order,
)
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _ptx_ld_shared_f32,
    _ptx_st_shared_f32,
    _smem_addr_u32,
    _smem_base_u32,
    mgpu_call,
)
from ._mlir_math import _mlir_warp_sum_f32
from ._post_process_common import (
    _BLOCK,
    _WARPS,
    _clamp_f32,
    _make_while,
)
from ._vma import (
    vary_outputs,
    vma_bwd,
    vma_fwd,
)

_PPISP_EPS = 1e-6


_PPISP_LOG_EPS = math.log(_PPISP_EPS)


_LN2 = math.log(2.0)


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
