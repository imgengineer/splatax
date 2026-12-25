# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Fused Pallas Mosaic GPU kernels for BilateralGrid and PPISP post-processing."""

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

from ..vma import vary_outputs, vma_bwd, vma_fwd
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_WO
from ._post_process_bg import (
    _BG_MAX_L as _BG_MAX_L,
    _BG_MAX_XY as _BG_MAX_XY,
    _LUMA_B as _LUMA_B,
    _LUMA_G as _LUMA_G,
    _LUMA_R as _LUMA_R,
    _bg_bwd_kernel_call as _bg_bwd_kernel_call,
    _bg_fwd_kernel_call as _bg_fwd_kernel_call,
    _bilateral_grid_pallas_bwd as _bilateral_grid_pallas_bwd,
    _bilateral_grid_pallas_fwd as _bilateral_grid_pallas_fwd,
    _bilateral_grid_pallas_op as _bilateral_grid_pallas_op,
    _norm_grid_coord_f32 as _norm_grid_coord_f32,
    apply_bilateral_grid_pallas as apply_bilateral_grid_pallas,
    bilateral_grid_pallas_supported as bilateral_grid_pallas_supported,
)
from ._post_process_common import (
    _BLOCK as _BLOCK,
    _WARPS as _WARPS,
    _clamp_f32 as _clamp_f32,
    _make_while as _make_while,
    _ptx_ctz_b32 as _ptx_ctz_b32,
    _ptx_red_shared_add_f32 as _ptx_red_shared_add_f32,
    _ptx_redux_or_b32 as _ptx_redux_or_b32,
)
from ._post_process_ppisp import (
    _LN2 as _LN2,
    _PPISP_EPS as _PPISP_EPS,
    _PPISP_LOG_EPS as _PPISP_LOG_EPS,
    _load_ppisp_params_ir as _load_ppisp_params_ir,
    _ppisp_bwd_kernel_call as _ppisp_bwd_kernel_call,
    _ppisp_fwd_kernel_call as _ppisp_fwd_kernel_call,
    _ppisp_pallas_bwd as _ppisp_pallas_bwd,
    _ppisp_pallas_fwd as _ppisp_pallas_fwd,
    _ppisp_pallas_op as _ppisp_pallas_op,
    _ppisp_r246_ir as _ppisp_r246_ir,
    apply_ppisp_pallas as apply_ppisp_pallas,
)
from ._ptx import _ptx_rcp_approx, _ptx_rsqrt_approx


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
    from ..ops.depth import depth_to_normal as _d2n_ref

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
    """Single-pass Mosaic GPU depth-to-world-normal matching ``splatax._src.ops.depth.depth_to_normal``."""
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
