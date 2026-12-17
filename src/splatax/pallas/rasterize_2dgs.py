# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU 2DGS surfel tile-sorted forward & analytical backward rasterizer."""

from __future__ import annotations

import contextlib
import functools
import math

import jax
import jax.numpy as jnp
from jax import Array, lax
from jax.pallas import align_to, cdiv, mosaic_gpu as plgpu
from jaxlib.mlir import ir
from jaxlib.mlir.dialects import arith, gpu as gpu_d, math as math_d, memref as memref_d, scf

from .._constants import (
    ALPHA_THRESHOLD,
    FILTER_INV_SQUARE_2DGS,
    MAX_ALPHA,
    MIN_ONE_MINUS_ALPHA,
    SH_C0,
    TRANSMITTANCE_THRESHOLD,
)
from .._math import _normalize_backgrounds, _normalize_tile_masks
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _emit_atomic_add_elem,
    _emit_atomic_add_v2_f32,
    _extract_splat,
    _inline_ptx,
    _is_blackwell,
    _mlir_butterfly_warp_sums,
    _mlir_splitk_dispatch_bwd,
    _mlir_splitk_load_planes,
    _mlir_splitk_store_planes,
    _ptx_abs,
    _ptx_bar_red_or_cta,
    _ptx_brev,
    _ptx_clz,
    _ptx_cp_async_16,
    _ptx_cp_async_16_u32,
    _ptx_cp_async_commit,
    _ptx_cp_async_wait_all,
    _ptx_ex2_approx,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v2_i32,
    _ptx_ld_shared_f32,
    _ptx_ld_shared_i32,
    _ptx_ld_shared_v2_f32,
    _ptx_ld_shared_v4_f32,
    _ptx_lg2_approx,
    _ptx_rcp_approx,
    _ptx_redux_max_s32,
    _ptx_sqrt_approx,
    _ptx_st_global_v2_i32,
    _ptx_st_global_v4_f32,
    _ptx_st_global_v8_f32,
    _ptx_st_shared_f32,
    _ptx_st_shared_i32,
    _ptx_st_shared_v2_f32,
    _ptx_st_shared_v4_f32,
    _ptx_vote_any,
    _ptx_vote_ballot,
    _smem_addr_u32,
    _smem_base_u32,
    mgpu_any_cta,
    mgpu_arange,
    mgpu_atomic_add,
    mgpu_build_tile_order_lpt,
    mgpu_call,
    mgpu_flush_smem_atomics,
    mgpu_full,
    mgpu_load,
    mgpu_planar_snake_2d,
    mgpu_prefetch_chunk_to_smem,
    mgpu_program_id,
    mgpu_smem_load_scalar,
    mgpu_store,
    mgpu_warp_reduce_store_pack,
    mgpu_zero_buffers,
    mgpu_zero_buffers_warp32,
    mgpu_zeros,
)
from ._mlir_math import (
    _mlir_warp_sum_f32,
    _subtile_shape,
)
from ._vma import vary_outputs, vma_bwd, vma_fwd
from .sh import _mlir_view_sh_bases

_NEG_LOG2E: float = -1.4426950408889634
_FWD_CHUNK_2DGS: int = 64
_FWD_FUSED_SOA_CHUNK_2DGS: int = 64
_BWD_CHUNK_2DGS: int = 32


def _mlir_compute_cofactors(
    m00: ir.Value,
    m01: ir.Value,
    m02: ir.Value,
    m10: ir.Value,
    m11: ir.Value,
    m12: ir.Value,
    m20: ir.Value,
    m21: ir.Value,
    m22: ir.Value,
    mx: ir.Value,
    my: ir.Value,
) -> tuple[ir.Value, ...]:
    """Compute (mx, my)-centered 2DGS cofactors so z(px,py) = c0 + dx*c1 - dy*c2."""
    hu0 = math_d.fma(mx, m20, arith.negf(m00))
    hu1 = math_d.fma(mx, m21, arith.negf(m01))
    hu2 = math_d.fma(mx, m22, arith.negf(m02))
    hv0 = math_d.fma(my, m20, arith.negf(m10))
    hv1 = math_d.fma(my, m21, arith.negf(m11))
    hv2 = math_d.fma(my, m22, arith.negf(m12))
    return (
        math_d.fma(hu1, hv2, arith.negf(arith.mulf(hu2, hv1))),
        math_d.fma(hu2, hv0, arith.negf(arith.mulf(hu0, hv2))),
        math_d.fma(hu0, hv1, arith.negf(arith.mulf(hu1, hv0))),
        math_d.fma(hv1, m22, arith.negf(arith.mulf(hv2, m21))),
        math_d.fma(hv2, m20, arith.negf(arith.mulf(hv0, m22))),
        math_d.fma(hv0, m21, arith.negf(arith.mulf(hv1, m20))),
        math_d.fma(hu1, m22, arith.negf(arith.mulf(hu2, m21))),
        math_d.fma(hu2, m20, arith.negf(arith.mulf(hu0, m22))),
        math_d.fma(hu0, m21, arith.negf(arith.mulf(hu1, m20))),
    )


# Slack keeping `_mlir_2dgs_reaches_rect` conservative against float32 rounding: relative slack on
# the range of each cofactor plane, and relative and absolute slack on the squared-radius threshold.
_CULL2D_Z_REL: float = 1.0e-5
_CULL2D_S2_REL: float = 1.0e-4
_CULL2D_S2_ABS: float = 2.0e-3
# Test hook: False makes the fused kernels visit every Gaussian of each chunk, as before culling.
_CULL_2DGS: bool = True


def _mlir_2dgs_reaches_rect(
    cof: list[ir.Value],
    mx: ir.Value,
    my: ir.Value,
    op: ir.Value,
    cx: ir.Value,
    cy: ir.Value,
    hx: float,
    hy: float,
    *,
    s2_hi: ir.Value | None = None,
) -> ir.Value:
    """Return ``i1``: False only if a surfel cannot reach ``alpha >= ALPHA_THRESHOLD`` at any pixel
    centre in ``(cx +- hx, cy +- hy)``.

    The kernels evaluate ``z_i = cof[i] + dx * cof[3 + i] - dy * cof[6 + i]`` with
    ``(dx, dy) = (mx - px, my - py)`` and reach the threshold only where
    ``min((z_0^2 + z_1^2) / z_2^2, FILTER_INV_SQUARE_2DGS * (dx^2 + dy^2))`` is at most
    ``2 ln(op / ALPHA_THRESHOLD)``. Each ``z_i`` is affine in ``(dx, dy)``, so over the rectangle
    it stays within ``z_i(centre) +- r_i``, which bounds ``(z_0^2 + z_1^2) / z_2^2`` from below.
    The slack covers the float32 rounding of the kernels and of this test, and NaN or infinite
    inputs never cull.
    """
    f32 = ir.F32Type.get()
    i1 = ir.IntegerType.get_signless(1)
    c0_f = arith.constant(f32, 0.0)
    hx_c = arith.constant(f32, float(hx))
    hy_c = arith.constant(f32, float(hy))
    z_rel = arith.constant(f32, _CULL2D_Z_REL)
    dx_c = arith.subf(mx, cx)
    dy_c = arith.subf(my, cy)
    neg_dy_c = arith.negf(dy_c)
    adx = _ptx_abs(dx_c)
    ady = _ptx_abs(dy_c)

    def _clamp0(v: ir.Value) -> ir.Value:
        # NaN maps to 0, which is always a valid lower bound.
        return arith.select(arith.cmpf(arith.CmpFPredicate.OGT, v, c0_f), v, c0_f)

    def _plane(i: int) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value, ir.Value]:
        """Return ``(z_c, |z_c|, half_range_with_slack, size, hx*k1_and_hy_k2_pack)``."""
        k0, k1, k2 = cof[i], cof[3 + i], cof[6 + i]
        a1 = _ptx_abs(k1)
        a2 = _ptx_abs(k2)
        z_c = math_d.fma(dx_c, k1, math_d.fma(neg_dy_c, k2, k0))
        r = math_d.fma(a1, hx_c, arith.mulf(a2, hy_c))
        size = arith.addf(math_d.fma(a1, adx, math_d.fma(a2, ady, _ptx_abs(k0))), r)
        return z_c, _ptx_abs(z_c), math_d.fma(z_rel, size, r), size, arith.mulf(k1, hx_c)

    zxc, zx_a, rx, sx_sz, hxx = _plane(0)
    zyc, zy_a, ry, sy_sz, hyx = _plane(1)
    zzc, zz_a, rz, sz_sz, hzx = _plane(2)
    lb_x = _clamp0(arith.subf(zx_a, rx))
    lb_y = _clamp0(arith.subf(zy_a, ry))
    ub_z = arith.addf(zz_a, rz)
    if s2_hi is None:
        s2 = arith.mulf(
            arith.constant(f32, float(2.0 * math.log(2.0))),
            _ptx_lg2_approx(arith.mulf(op, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD)))),
        )
        s2_hi = math_d.fma(
            s2,
            arith.constant(f32, float(1.0 + _CULL2D_S2_REL)),
            arith.constant(f32, float(_CULL2D_S2_ABS)),
        )
    miss_3d = arith.cmpf(
        arith.CmpFPredicate.OGT,
        math_d.fma(lb_x, lb_x, arith.mulf(lb_y, lb_y)),
        arith.mulf(s2_hi, arith.mulf(ub_z, ub_z)),
    )
    ddx = _clamp0(arith.subf(adx, math_d.fma(z_rel, arith.addf(adx, hx_c), hx_c)))
    ddy = _clamp0(arith.subf(ady, math_d.fma(z_rel, arith.addf(ady, hy_c), hy_c)))
    miss_2d = arith.cmpf(
        arith.CmpFPredicate.OGT,
        arith.mulf(
            arith.constant(f32, float(FILTER_INV_SQUARE_2DGS)),
            math_d.fma(ddx, ddx, arith.mulf(ddy, ddy)),
        ),
        s2_hi,
    )
    c1_i1 = arith.constant(i1, 1)
    hit_box = arith.xori(arith.andi(miss_3d, miss_2d), c1_i1)
    # When the rectangle avoids the horizon (z_2 well bounded away from 0) and excludes the surfel
    # origin (z_0, z_1) = (0, 0), its projective image in (u, v) = (z_0/z_2, z_1/z_2) is a convex
    # quad not containing the origin, so the minimum squared radius is attained on one of 4 edges.
    lb_z = arith.subf(zz_a, rz)
    z_floor = arith.mulf(arith.constant(f32, 0.01), ub_z)
    c_zmin = arith.constant(f32, 1e-12)
    z_req = arith.select(arith.cmpf(arith.CmpFPredicate.OGT, z_floor, c_zmin), z_floor, c_zmin)
    sxy_sz = arith.addf(sx_sz, sy_sz)
    can_ref = arith.andi(
        arith.andi(hit_box, miss_2d),
        arith.andi(
            arith.ori(
                arith.cmpf(arith.CmpFPredicate.OGT, lb_x, c0_f),
                arith.cmpf(arith.CmpFPredicate.OGT, lb_y, c0_f),
            ),
            arith.andi(
                arith.cmpf(arith.CmpFPredicate.OGT, lb_z, z_req),
                arith.cmpf(
                    arith.CmpFPredicate.OLT,
                    sxy_sz,
                    arith.mulf(arith.constant(f32, 1e12), lb_z),
                ),
            ),
        ),
    )
    if_ref = scf.IfOp(can_ref, [i1], has_else=True)
    with ir.InsertionPoint(if_ref.then_block):
        hxy = arith.mulf(cof[6], hy_c)
        hyy = arith.mulf(cof[7], hy_c)
        hzy = arith.mulf(cof[8], hy_c)
        inv_lb_z = _ptx_rcp_approx(lb_z)
        r_hi = _ptx_sqrt_approx(_clamp0(s2_hi))
        e_z = arith.mulf(z_rel, arith.mulf(sz_sz, inv_lb_z))
        e_xy = arith.mulf(arith.constant(f32, 3.0 * _CULL2D_Z_REL), arith.mulf(sxy_sz, inv_lb_z))
        r_scale = math_d.fma(arith.constant(f32, 6.0), e_z, arith.constant(f32, 1.0 + 1e-4))
        r_tot = math_d.fma(r_hi, r_scale, e_xy)
        thr2 = arith.mulf(r_tot, r_tot)
        c_eps_c = arith.constant(f32, 4e-6)

        def _corner(sx_pos: bool, sy_pos: bool) -> tuple[ir.Value, ir.Value, ir.Value]:
            add_sub_x = arith.addf if sx_pos else arith.subf
            # z = z_c + dx_off * k1 - dy_off * k2, so +hy subtracts hy * k2.
            add_sub_y = arith.subf if sy_pos else arith.addf
            z0 = add_sub_y(add_sub_x(zxc, hxx), hxy)
            z1 = add_sub_y(add_sub_x(zyc, hyx), hyy)
            z2 = add_sub_y(add_sub_x(zzc, hzx), hzy)
            iz2 = _ptx_rcp_approx(z2)
            ux = arith.mulf(z0, iz2)
            uy = arith.mulf(z1, iz2)
            return ux, uy, math_d.fma(ux, ux, arith.mulf(uy, uy))

        q00 = _corner(False, False)
        q10 = _corner(True, False)
        q11 = _corner(True, True)
        q01 = _corner(False, True)

        def _edge_misses(
            p: tuple[ir.Value, ir.Value, ir.Value], q: tuple[ir.Value, ir.Value, ir.Value]
        ) -> ir.Value:
            px_e, py_e, pp = p
            qx_e, qy_e, qq = q
            dx_e = arith.subf(qx_e, px_e)
            dy_e = arith.subf(qy_e, py_e)
            pd = math_d.fma(px_e, dx_e, arith.mulf(py_e, dy_e))
            qd = math_d.fma(qx_e, dx_e, arith.mulf(qy_e, dy_e))
            dd = math_d.fma(dx_e, dx_e, arith.mulf(dy_e, dy_e))
            cross = math_d.fma(px_e, dy_e, arith.negf(arith.mulf(py_e, dx_e)))
            cmag = math_d.fma(
                _ptx_abs(px_e), _ptx_abs(dy_e), arith.mulf(_ptx_abs(py_e), _ptx_abs(dx_e))
            )
            c_lo = _clamp0(arith.subf(_ptx_abs(cross), arith.mulf(c_eps_c, cmag)))
            miss_mid = arith.cmpf(
                arith.CmpFPredicate.OGT, arith.mulf(c_lo, c_lo), arith.mulf(thr2, dd)
            )
            return arith.select(
                arith.cmpf(arith.CmpFPredicate.OGE, pd, c0_f),
                arith.cmpf(arith.CmpFPredicate.OGT, pp, thr2),
                arith.select(
                    arith.cmpf(arith.CmpFPredicate.OLE, qd, c0_f),
                    arith.cmpf(arith.CmpFPredicate.OGT, qq, thr2),
                    miss_mid,
                ),
            )

        all_miss = arith.andi(
            arith.andi(_edge_misses(q00, q10), _edge_misses(q10, q11)),
            arith.andi(_edge_misses(q11, q01), _edge_misses(q01, q00)),
        )
        scf.yield_([arith.xori(all_miss, c1_i1)])
    with ir.InsertionPoint(if_ref.else_block):
        scf.yield_([hit_box])
    return if_ref.results[0]


_L2_RADII_SKIP_MAX_BYTES: int = 32_000_000
_L2_RADII_SKIP_MAX_BYTES_BLACKWELL: int = 96_000_000


def _aos_stride_2dgs(cdim: int) -> int:
    return 16 if cdim <= 1 else 20


def _aos_gid_slot_2dgs(cdim: int, aos_stride: int) -> int | None:
    """Free padding slot inside a 2DGS AoS record used to store the original surfel index."""
    return aos_stride - 1 if 15 + cdim < aos_stride else None


def _should_use_aos_2dgs(
    tile_size: int, cdim: int, m_count: int, n_isects: int, save_bwd_state: bool
) -> bool:
    """Gate AoS packing for 16x16 2DGS tiles with cdim <= 4 when reused or dense (>= 2x)."""
    return (
        tile_size == 16
        and cdim <= 4
        and m_count > 0
        and n_isects > 0
        and (save_bwd_state or n_isects >= 2 * m_count)
    )


def _pack_aos_2dgs_pallas(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    *,
    m_count: int,
    cdim: int,
    aos_stride: int,
    precompute_cofactors: bool = False,
    vis_order_1d: Array | None = None,
    vis_count_1d: Array | None = None,
    radii_1d: Array | None = None,
    gid_slot: int | None = None,
    dep_1d: Array | None = None,
    sh3: tuple[Array, Array, Array, Array] | None = None,
) -> Array:
    """Pack SoA 2DGS attributes into 16B-aligned AoS tuples (16 or 20 f32s) via v4/v8 stores.

    With ``dep_1d``, ``col_1d`` holds the first ``cdim - 1`` channels and ``dep_1d`` the last.
    With ``sh3 = (means_1d, viewmat_1d, shn_1d, act_deg_1)``, evaluates degree-<=3 SH inline
    from ``col_1d`` (SH0) without a separate dense SH kernel.
    """
    if m_count <= 0:
        return jnp.zeros((1,), dtype=jnp.float32)
    dep_split = dep_1d is not None
    col_dim = cdim - 1 if dep_split else cdim
    dep_arg = dep_1d if dep_split else jnp.zeros((1,), dtype=jnp.float32)

    use_compact = vis_order_1d is not None and vis_count_1d is not None
    use_radii = (not use_compact) and radii_1d is not None
    ord_arg = vis_order_1d if use_compact else jnp.zeros((1,), dtype=jnp.int32)
    cnt_arg = vis_count_1d if use_compact else jnp.zeros((1,), dtype=jnp.int32)
    rad_arg = radii_1d if use_radii else jnp.zeros((1,), dtype=jnp.int32)
    use_bw_v8 = bool(_is_blackwell() and aos_stride % 8 == 0)

    sh_args = () if sh3 is None else sh3
    n_inputs = 9 + len(sh_args)

    def kernel(*refs):
        block_id_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(*(_REF_RO,) * n_inputs, _REF_WO, plgpu.Layout.WG_SPLAT),
            return_type=(),
        )
        def _pack(
            ctx,
            m2d_ir,
            rt_ir,
            col_ir,
            opa_ir,
            nor_ir,
            ord_ir,
            cnt_ir,
            rad_ir,
            dep_ir,
            *rest,
        ):
            *sh_refs, out_ir, bid_fa = rest
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_i32 = arith.constant(i32, 0)
            c_m = arith.constant(i32, m_count)
            bid = _extract_splat(bid_fa)
            cta_base = arith.muli(bid, arith.constant(i32, 256))
            lim = (
                arith.minsi(
                    arith.maxsi(memref_d.load(cnt_ir, [arith.constant(idx_ty, 0)]), c0_i32), c_m
                )
                if use_compact
                else c_m
            )
            if_cta = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, cta_base, lim))
            with ir.InsertionPoint(if_cta.then_block):
                tid = gpu_d.thread_id(gpu_d.Dimension.x)
                out_i32 = arith.addi(cta_base, arith.index_cast(i32, tid))
                c0_f32 = arith.constant(f32, 0.0)
                if_in = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, out_i32, lim))
                with ir.InsertionPoint(if_in.then_block):
                    src_i32 = (
                        memref_d.load(ord_ir, [arith.index_cast(idx_ty, out_i32)])
                        if use_compact
                        else out_i32
                    )
                    g2_i64 = arith.shli(arith.extsi(i64, src_i32), arith.constant(i64, 1))

                    def _emit_pack() -> None:
                        gi = arith.index_cast(idx_ty, src_i32)
                        gb_i64 = arith.muli(
                            arith.extsi(i64, out_i32), arith.constant(i64, aos_stride)
                        )
                        g9 = arith.muli(gi, arith.constant(idx_ty, 9))
                        g3 = arith.muli(gi, arith.constant(idx_ty, 3))
                        gc = gi if col_dim == 1 else arith.muli(gi, arith.constant(idx_ty, col_dim))

                        if sh_refs and not precompute_cofactors and not use_bw_v8:
                            # Emit slots 0..11 (rt[0..8], m2d, opa) before SH3 evaluation so
                            # those 12 registers do not stay live across the 16 SH basis terms.
                            rt_vals = [
                                memref_d.load(
                                    rt_ir,
                                    [g9 if j == 0 else arith.addi(g9, arith.constant(idx_ty, j))],
                                )
                                for j in range(9)
                            ]
                            mx_v, my_v = _ptx_ld_global_v2_f32(m2d_ir, g2_i64)
                            opa_v = memref_d.load(opa_ir, [gi])
                            _ptx_st_global_v4_f32(
                                rt_vals[0], rt_vals[1], rt_vals[2], rt_vals[3], out_ir, gb_i64
                            )
                            _ptx_st_global_v4_f32(
                                rt_vals[4],
                                rt_vals[5],
                                rt_vals[6],
                                rt_vals[7],
                                out_ir,
                                arith.addi(gb_i64, arith.constant(i64, 4)),
                            )
                            _ptx_st_global_v4_f32(
                                rt_vals[8],
                                mx_v,
                                my_v,
                                opa_v,
                                out_ir,
                                arith.addi(gb_i64, arith.constant(i64, 8)),
                            )
                            vals_tail_only = True
                            vals: list[ir.Value] = []
                        else:
                            vals_tail_only = False
                            rt_vals = [
                                memref_d.load(
                                    rt_ir,
                                    [g9 if j == 0 else arith.addi(g9, arith.constant(idx_ty, j))],
                                )
                                for j in range(9)
                            ]
                            mx_v, my_v = _ptx_ld_global_v2_f32(m2d_ir, g2_i64)
                            vals = (
                                list(_mlir_compute_cofactors(*rt_vals, mx_v, my_v))
                                if precompute_cofactors
                                else rt_vals
                            )
                            vals.extend((mx_v, my_v, memref_d.load(opa_ir, [gi])))

                        cols = [
                            memref_d.load(
                                col_ir,
                                [gc if c == 0 else arith.addi(gc, arith.constant(idx_ty, c))],
                            )
                            for c in range(col_dim)
                        ]
                        if sh_refs:
                            means_ir, vm_ir, shn_ir, degree_ir = sh_refs
                            cols = [arith.mulf(arith.constant(f32, float(SH_C0)), v) for v in cols]
                            act_deg = memref_d.load(degree_ir, [arith.constant(idx_ty, 0)])
                            if_d1 = scf.IfOp(
                                arith.cmpi(
                                    arith.CmpIPredicate.sge, act_deg, arith.constant(i32, 1)
                                ),
                                [f32, f32, f32],
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_d1.then_block):
                                bases = _mlir_view_sh_bases(
                                    means_ir, g3, vm_ir, c0_i32, True, 3, None
                                )
                                shn_base = arith.muli(gi, arith.constant(idx_ty, 45))

                                def _accum_band(
                                    cur: list[ir.Value], k_lo: int, k_hi: int
                                ) -> list[ir.Value]:
                                    out_c = list(cur)
                                    for k in range(k_lo, k_hi):
                                        basis = bases[1 + k]
                                        for ch in range(3):
                                            off = arith.addi(
                                                shn_base, arith.constant(idx_ty, 3 * k + ch)
                                            )
                                            coeff = memref_d.load(shn_ir, [off])
                                            out_c[ch] = math_d.fma(basis, coeff, out_c[ch])
                                    return out_c

                                c_d1 = _accum_band(cols, 0, 3)
                                if_d2 = scf.IfOp(
                                    arith.cmpi(
                                        arith.CmpIPredicate.sge, act_deg, arith.constant(i32, 2)
                                    ),
                                    [f32, f32, f32],
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_d2.then_block):
                                    c_d2 = _accum_band(c_d1, 3, 8)
                                    if_d3 = scf.IfOp(
                                        arith.cmpi(
                                            arith.CmpIPredicate.sge, act_deg, arith.constant(i32, 3)
                                        ),
                                        [f32, f32, f32],
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_d3.then_block):
                                        scf.yield_(_accum_band(c_d2, 8, 15))
                                    with ir.InsertionPoint(if_d3.else_block):
                                        scf.yield_(c_d2)
                                    scf.yield_(list(if_d3.results))
                                with ir.InsertionPoint(if_d2.else_block):
                                    scf.yield_(c_d1)
                                scf.yield_(list(if_d2.results))
                            with ir.InsertionPoint(if_d1.else_block):
                                scf.yield_(cols)
                            cols = list(if_d1.results)
                            for ch, val in enumerate(cols):
                                shifted = arith.addf(val, arith.constant(f32, 0.5))
                                cols[ch] = arith.select(
                                    arith.cmpf(arith.CmpFPredicate.OGT, shifted, c0_f32),
                                    shifted,
                                    c0_f32,
                                )
                        vals.extend(
                            (
                                memref_d.load(nor_ir, [g3]),
                                memref_d.load(nor_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]),
                                memref_d.load(nor_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]),
                                *cols,
                            )
                        )
                        if dep_split:
                            vals.append(memref_d.load(dep_ir, [gi]))
                        base_slot = 12 if vals_tail_only else 0
                        while base_slot + len(vals) < aos_stride:
                            vals.append(c0_f32)
                        if use_compact and gid_slot is not None:
                            vals[gid_slot - base_slot] = arith.bitcast(f32, src_i32)
                        if use_bw_v8:
                            for v_i in range(aos_stride // 8):
                                off_i64 = (
                                    gb_i64
                                    if v_i == 0
                                    else arith.addi(gb_i64, arith.constant(i64, v_i * 8))
                                )
                                _ptx_st_global_v8_f32(*vals[v_i * 8 : v_i * 8 + 8], out_ir, off_i64)
                        else:
                            for v_i in range(len(vals) // 4):
                                s_off = base_slot + v_i * 4
                                off_i64 = (
                                    gb_i64
                                    if s_off == 0
                                    else arith.addi(gb_i64, arith.constant(i64, s_off))
                                )
                                _ptx_st_global_v4_f32(
                                    vals[v_i * 4],
                                    vals[v_i * 4 + 1],
                                    vals[v_i * 4 + 2],
                                    vals[v_i * 4 + 3],
                                    out_ir,
                                    off_i64,
                                )

                    if use_radii:
                        rx, ry = _ptx_ld_global_v2_i32(rad_ir, g2_i64)
                        vis = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                            arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                        )
                        if_vis = scf.IfOp(vis)
                        with ir.InsertionPoint(if_vis.then_block):
                            _emit_pack()
                            scf.yield_([])
                    else:
                        _emit_pack()
                    scf.yield_([])
                scf.yield_([])

        _pack(*refs, block_id_arg)

    return mgpu_call(
        kernel,
        out_shape=jax.ShapeDtypeStruct((m_count * aos_stride,), jnp.float32),
        grid=(cdiv(m_count, 256),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(m2d_1d, rt_1d, col_1d, opa_1d, nor_1d, ord_arg, cnt_arg, rad_arg, dep_arg, *sh_args)


# Length of the fixed Split-K segments (and of the forward split segments). On a 3M-surfel
# garden state, 256 beat 512 by 0.75% per step and 128 and 1024 were slower; a larger
# checkpoint cap did not help and costs memory.
_BWD_SPLIT_STRIDE: int = 256
_BWD_MAX_CKPTS_CAP: int = 16_384
_FWD_SPLIT_MIN_LEN_2DGS: int = 1536
_FWD_SPLIT_MAX_TILES_2DGS: int = 256
_FWD_SPLIT_MAX_TASKS_2DGS: int = 4096
_FWD_SPLIT_HI_MIN_LEN_2DGS: int = 3072
_FWD_SPLIT_HI_MAX_TILES_2DGS: int = 64
_FWD_SPLIT_HI_MAX_TASKS_2DGS: int = 1024


def _plan_fwd_split_2dgs(
    off_1d: Array,
    pc_1d: Array,
    to_1d: Array,
    *,
    total_tiles: int,
    n_isects: int,
    has_pair_count: bool,
    fwd_seg: int,
    min_len: int = _FWD_SPLIT_MIN_LEN_2DGS,
    max_tiles: int = _FWD_SPLIT_MAX_TILES_2DGS,
    max_tasks: int = _FWD_SPLIT_MAX_TASKS_2DGS,
) -> tuple[Array, Array, Array, Array]:
    """Single-CTA planner splitting only extreme-depth LPT prefix tiles into ``fwd_seg`` chunks.

    Uses an adaptive length threshold ``max(min_len, 1.5 * mean_tile_len)`` so balanced frames
    emit zero split tasks while outlier depth spikes parallelize across idle SMs.
    """
    eff_max_tiles = min(int(max_tiles), int(total_tiles), 256)
    eff_max_tasks = int(max_tasks)
    eff_seg = int(fwd_seg)
    eff_min = max(int(min_len), eff_seg * 2)

    def kernel(off_ref, pc_ref, to_ref, meta_ref, tinfo_ref, task_ref, flag_ref, s_wsum_ref):
        @plgpu.inline_mgpu(
            arg_types=(_REF_RO, _REF_RO, _REF_RO, _REF_WO, _REF_WO, _REF_WO, _REF_WO, _REF_RW),
            return_type=(),
        )
        def _plan(ctx, off_ir, pc_ir, to_ir, meta_ir, tinfo_ir, task_ir, flag_ir, sw_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            c0 = arith.constant(i32, 0)
            c1 = arith.constant(i32, 1)
            c3 = arith.constant(i32, 3)
            c7 = arith.constant(i32, 7)
            c8 = arith.constant(i32, 8)
            c31 = arith.constant(i32, 31)
            c256 = arith.constant(i32, 256)
            c0_i1 = arith.constant(i1, 0)
            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c8_idx = arith.constant(idx_ty, 8)
            c_tot = arith.constant(i32, int(total_tiles))
            c_nis = arith.constant(i32, int(n_isects))
            c_seg = arith.constant(i32, eff_seg)
            c_seg_m1 = arith.constant(i32, eff_seg - 1)
            c_mtiles = arith.constant(i32, eff_max_tiles)
            c_mtasks = arith.constant(i32, eff_max_tasks)

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            warp_i32 = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane_i32 = arith.andi(tid_i32, c31)
            warp_idx = arith.index_cast(idx_ty, warp_i32)
            lane_idx = arith.index_cast(idx_ty, lane_i32)

            if has_pair_count:
                raw_pc = memref_d.load(pc_ir, [c0_idx])
                end_cap = arith.minsi(arith.maxsi(raw_pc, c0), c_nis)
            else:
                end_cap = c_nis
            avg_len = arith.divui(end_cap, c_tot)
            rel_thr = arith.shrui(arith.muli(avg_len, c3), c1)
            thr_len = arith.maxsi(arith.constant(i32, eff_min), rel_thr)

            # Zero per-tile split membership flags.
            zl = scf.WhileOp([i32], [tid_i32])
            zl_b = zl.before.blocks.append(i32)
            with ir.InsertionPoint(zl_b):
                scf.condition(
                    arith.cmpi(arith.CmpIPredicate.slt, zl_b.arguments[0], c_tot),
                    [zl_b.arguments[0]],
                )
            zl_a = zl.after.blocks.append(i32)
            with ir.InsertionPoint(zl_a):
                pos = zl_a.arguments[0]
                memref_d.store(c0, flag_ir, [arith.index_cast(idx_ty, pos)])
                scf.yield_([arith.addi(pos, c256)])
            gpu_d.barrier()

            def _scan_256(val: ir.Value) -> tuple[ir.Value, ir.Value, ir.Value]:
                v = val
                for delta in (1, 2, 4, 8, 16):
                    up = _inline_ptx(
                        f"shfl.sync.up.b32 $0, $1, {delta}, 0x0, 0xffffffff;",
                        v,
                        result_types=i32,
                        has_side_effects=True,
                        convergent=True,
                    )
                    v = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta)),
                        arith.addi(v, up),
                        v,
                    )
                if_l31 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c31))
                with ir.InsertionPoint(if_l31.then_block):
                    memref_d.store(v, sw_ir, [warp_idx])
                    scf.yield_([])
                gpu_d.barrier()
                if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp_i32, c0))
                with ir.InsertionPoint(if_w0.then_block):
                    in8 = arith.cmpi(arith.CmpIPredicate.slt, lane_i32, c8)
                    if_r8 = scf.IfOp(in8, [i32], has_else=True)
                    with ir.InsertionPoint(if_r8.then_block):
                        scf.yield_([memref_d.load(sw_ir, [lane_idx])])
                    with ir.InsertionPoint(if_r8.else_block):
                        scf.yield_([c0])
                    wv = if_r8.results[0]
                    ws = wv
                    for delta in (1, 2, 4):
                        up8 = _inline_ptx(
                            f"shfl.sync.up.b32 $0, $1, {delta}, 0x0, 0xffffffff;",
                            ws,
                            result_types=i32,
                            has_side_effects=True,
                            convergent=True,
                        )
                        ws = arith.select(
                            arith.cmpi(
                                arith.CmpIPredicate.sge, lane_i32, arith.constant(i32, delta)
                            ),
                            arith.addi(ws, up8),
                            ws,
                        )
                    if_s8 = scf.IfOp(in8)
                    with ir.InsertionPoint(if_s8.then_block):
                        memref_d.store(arith.subi(ws, wv), sw_ir, [lane_idx])
                        scf.yield_([])
                    if_l7 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane_i32, c7))
                    with ir.InsertionPoint(if_l7.then_block):
                        memref_d.store(ws, sw_ir, [c8_idx])
                        scf.yield_([])
                    scf.yield_([])
                gpu_d.barrier()
                incl = arith.addi(v, memref_d.load(sw_ir, [warp_idx]))
                excl = arith.subi(incl, val)
                grand = memref_d.load(sw_ir, [c8_idx])
                gpu_d.barrier()
                return excl, incl, grand

            if_cand = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_mtiles),
                [i32, i1, i32],
                has_else=True,
            )
            with ir.InsertionPoint(if_cand.then_block):
                tg = memref_d.load(to_ir, [arith.index_cast(idx_ty, tid_i32)])
                st = arith.minsi(memref_d.load(off_ir, [arith.index_cast(idx_ty, tg)]), end_cap)
                tg1 = arith.addi(tg, c1)
                if_en = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.slt, tg1, c_tot), [i32], has_else=True
                )
                with ir.InsertionPoint(if_en.then_block):
                    scf.yield_(
                        [
                            arith.minsi(
                                memref_d.load(off_ir, [arith.index_cast(idx_ty, tg1)]), end_cap
                            )
                        ]
                    )
                with ir.InsertionPoint(if_en.else_block):
                    scf.yield_([end_cap])
                ln = arith.maxsi(arith.subi(if_en.results[0], st), c0)
                deep = arith.cmpi(arith.CmpIPredicate.sge, ln, thr_len)
                nseg_raw = arith.divui(arith.addi(ln, c_seg_m1), c_seg)
                nseg = arith.select(deep, nseg_raw, c0)
                scf.yield_([tg, deep, nseg])
            with ir.InsertionPoint(if_cand.else_block):
                scf.yield_([c0, c0_i1, c0])
            tg_v, deep_v, nseg_v = if_cand.results[0], if_cand.results[1], if_cand.results[2]

            first_t, end_t, _ = _scan_256(nseg_v)
            fits = arith.andi(deep_v, arith.cmpi(arith.CmpIPredicate.sle, end_t, c_mtasks))
            slot_v, _, n_split_tiles = _scan_256(arith.select(fits, c1, c0))

            if_fit = scf.IfOp(fits)
            with ir.InsertionPoint(if_fit.then_block):
                memref_d.store(c1, flag_ir, [arith.index_cast(idx_ty, tg_v)])
                tb = arith.index_cast(idx_ty, arith.muli(slot_v, c3))
                memref_d.store(tg_v, tinfo_ir, [tb])
                memref_d.store(first_t, tinfo_ir, [arith.addi(tb, c1_idx)])
                memref_d.store(nseg_v, tinfo_ir, [arith.addi(tb, c2_idx)])
                if_last = scf.IfOp(
                    arith.cmpi(arith.CmpIPredicate.eq, slot_v, arith.subi(n_split_tiles, c1))
                )
                with ir.InsertionPoint(if_last.then_block):
                    memref_d.store(end_t, meta_ir, [c1_idx])
                    scf.yield_([])
                tl = scf.WhileOp([i32], [c0])
                tl_b = tl.before.blocks.append(i32)
                with ir.InsertionPoint(tl_b):
                    scf.condition(
                        arith.cmpi(arith.CmpIPredicate.slt, tl_b.arguments[0], nseg_v),
                        [tl_b.arguments[0]],
                    )
                tl_a = tl.after.blocks.append(i32)
                with ir.InsertionPoint(tl_a):
                    si = tl_a.arguments[0]
                    t_i64 = arith.shli(
                        arith.extui(i64, arith.addi(first_t, si)), arith.constant(i64, 1)
                    )
                    _ptx_st_global_v2_i32(tg_v, arith.muli(si, c_seg), task_ir, t_i64)
                    scf.yield_([arith.addi(si, c1)])
                scf.yield_([])

            if_t0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0))
            with ir.InsertionPoint(if_t0.then_block):
                memref_d.store(n_split_tiles, meta_ir, [c0_idx])
                if_z = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, n_split_tiles, c0))
                with ir.InsertionPoint(if_z.then_block):
                    memref_d.store(c0, meta_ir, [c1_idx])
                    scf.yield_([])
                scf.yield_([])

        _plan(off_ref, pc_ref, to_ref, meta_ref, tinfo_ref, task_ref, flag_ref, s_wsum_ref)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((2,), jnp.int32),
            jax.ShapeDtypeStruct((eff_max_tiles * 3,), jnp.int32),
            jax.ShapeDtypeStruct((eff_max_tasks * 2,), jnp.int32),
            jax.ShapeDtypeStruct((int(total_tiles),), jnp.int32),
        ),
        grid=(1,),
        scratch_types=(plgpu.SMEM((9,), jnp.int32),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(off_1d, pc_1d, to_1d)


def _combine_fwd_split_2dgs(
    split_meta: Array,
    tile_info: Array,
    part_buf: Array,
    part_last: Array,
    bg_1d: Array,
    out_rgb: Array,
    out_alpha: Array,
    out_nor: Array,
    out_dist: Array,
    out_ft: Array,
    out_awz: Array,
    out_ll: Array,
    ckpt_cnt: Array,
    ckpt_meta: Array,
    ckpt_buf: Array,
    tile_lseg: Array,
    *,
    n_imgs: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    cdim: int,
    has_bg: bool,
    compute_aux: bool = False,
    distloss: bool = False,
    save_bwd_state: bool,
    use_split: bool,
    split_max_ckpts: int,
    fwd_seg: int,
    max_tiles: int,
) -> tuple[Array, ...]:
    """Associative front-to-back merge of sparse Split-K 2DGS forward partial tile segments."""
    num_tiles_per_img = tw * th
    n_nor = 3 if compute_aux else 0
    n_dl = 2 if distloss else 0
    nor_off_p = 1 + cdim
    dl_off_p = nor_off_p + n_nor
    n_pch = dl_off_p + n_dl
    n_ro = 5
    rw_in: tuple[Array, ...] = (
        out_rgb,
        out_alpha,
        out_nor,
        out_dist,
        out_ft,
        out_awz,
        out_ll,
        *((ckpt_cnt, ckpt_meta, ckpt_buf, tile_lseg) if use_split else ()),
    )
    n_rw = len(rw_in)
    out_specs = tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in rw_in)
    aliases = {n_ro + i: i for i in range(n_rw)}
    ch_all = list(range(n_pch))
    eff_max_tiles = min(int(max_tiles), int(n_imgs * num_tiles_per_img), 256)

    def kernel(*k_refs):
        ro_refs = k_refs[:n_ro]
        out_refs = k_refs[n_ro + n_rw : n_ro + 2 * n_rw]
        sc_refs = k_refs[n_ro + 2 * n_rw :]

        @plgpu.inline_mgpu(
            arg_types=(*((_REF_RO,) * n_ro), *((_REF_RW,) * n_rw), *(_REF_RW for _ in sc_refs)),
            return_type=(),
        )
        def _merge(ctx, *ir_args):
            del ctx
            meta_ir, tinfo_ir, pbuf_ir, plast_ir, bg_ir = ir_args[:n_ro]
            o_ir = ir_args[n_ro : n_ro + n_rw]
            rgb_ir, alp_ir, nor_ir, dist_ir, ft_ir, awz_ir, ll_ir = o_ir[:7]
            if use_split:
                ck_cnt_ir, ck_meta_ir, ck_buf_ir, tlseg_ir = o_ir[7:11]
                s_ckpt_ir = ir_args[n_ro + n_rw]
            else:
                ck_cnt_ir = ck_meta_ir = ck_buf_ir = tlseg_ir = s_ckpt_ir = None

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_idx = arith.constant(idx_ty, 0)
            c1_idx = arith.constant(idx_ty, 1)
            c2_idx = arith.constant(idx_ty, 2)
            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0 = arith.constant(i32, 0)
            c1 = arith.constant(i32, 1)
            c3 = arith.constant(i32, 3)
            cm1 = arith.constant(i32, -1)
            c_nohit = arith.constant(i32, 0x3FFFFFFF)
            c_killed = arith.constant(i32, 0x40000000)
            c_seg = arith.constant(i32, int(fwd_seg))
            c0_f = arith.constant(f32, 0.0)
            c1_f = arith.constant(f32, 1.0)
            c2_f = arith.constant(f32, 2.0)
            c_t_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))

            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            n_stiles = memref_d.load(meta_ir, [c0_idx])
            if_act = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ult, bid_i32, n_stiles))
            with ir.InsertionPoint(if_act.then_block):
                tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
                warp = arith.shrui(tid_i32, arith.constant(i32, 5))
                lane = arith.andi(tid_i32, arith.constant(i32, 31))
                tb = arith.index_cast(idx_ty, arith.muli(bid_i32, c3))
                tg = memref_d.load(tinfo_ir, [tb])
                first_t = memref_d.load(tinfo_ir, [arith.addi(tb, c1_idx)])
                n_tasks = memref_d.load(tinfo_ir, [arith.addi(tb, c2_idx)])

                img_id = arith.divui(tg, arith.constant(i32, num_tiles_per_img))
                tloc = arith.remui(tg, arith.constant(i32, num_tiles_per_img))
                ty = arith.divui(tloc, arith.constant(i32, tw))
                tx = arith.remui(tloc, arith.constant(i32, tw))
                lx_tile = arith.ori(
                    arith.shli(arith.andi(warp, c1), c3),
                    arith.andi(lane, arith.constant(i32, 7)),
                )
                ly_tile = arith.ori(
                    arith.shli(arith.shrui(warp, c1), arith.constant(i32, 2)),
                    arith.shrui(lane, c3),
                )
                lpix = arith.ori(arith.shli(ly_tile, arith.constant(i32, 4)), lx_tile)
                lpix64 = arith.extui(i64, lpix)
                px_i = arith.addi(arith.shli(tx, arith.constant(i32, 4)), lx_tile)
                py_i = arith.addi(arith.shli(ty, arith.constant(i32, 4)), ly_tile)
                in_p = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width)),
                    arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
                )
                pix_idx = arith.addi(
                    arith.muli(
                        arith.addi(
                            arith.muli(
                                arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, height)
                            ),
                            arith.index_cast(idx_ty, py_i),
                        ),
                        arith.constant(idx_ty, width),
                    ),
                    arith.index_cast(idx_ty, px_i),
                )
                if use_split:
                    assert s_ckpt_ir is not None
                    if_i0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0))
                    with ir.InsertionPoint(if_i0.then_block):
                        memref_d.store(c0, s_ckpt_ir, [c1_idx])
                        scf.yield_([])
                    gpu_d.barrier()

                nor_st_off = 5 + cdim
                dl_st_off = nor_st_off + n_nor
                n_f_st = cdim + n_nor + n_dl
                w_tys = [i32, i1, f32, i32, i1, *([f32] * n_f_st)]
                w_init = [c0, _ptx_bar_red_or_cta(in_p), c1_f, cm1, in_p, *([c0_f] * n_f_st)]
                wl = scf.WhileOp(w_tys, w_init)
                wb = wl.before.blocks.append(*w_tys)
                with ir.InsertionPoint(wb):
                    scf.condition(
                        arith.andi(
                            arith.cmpi(arith.CmpIPredicate.slt, wb.arguments[0], n_tasks),
                            wb.arguments[1],
                        ),
                        list(wb.arguments),
                    )
                wa = wl.after.blocks.append(*w_tys)
                with ir.InsertionPoint(wa):
                    si = wa.arguments[0]
                    t_cur, last_cur, alive_cur = wa.arguments[2], wa.arguments[3], wa.arguments[4]
                    acc_cur = list(wa.arguments[5:nor_st_off])
                    nor_cur = list(wa.arguments[nor_st_off:dl_st_off])
                    dl_cur = list(wa.arguments[dl_st_off:])
                    task_id = arith.addi(first_t, si)
                    loaded = _mlir_splitk_load_planes(pbuf_ir, task_id, lpix, n_pch, ch_all)
                    t_seg = loaded[0]
                    acc_seg = loaded[1:nor_off_p]
                    nor_seg = loaded[nor_off_p:dl_off_p]
                    dl_seg = loaded[dl_off_p:]
                    poff64 = arith.addi(
                        arith.shli(arith.extui(i64, task_id), arith.constant(i64, 8)), lpix64
                    )
                    l_enc = memref_d.load(plast_ir, [arith.index_cast(idx_ty, poff64)])
                    l_raw = arith.andi(l_enc, c_nohit)
                    has_hit = arith.cmpi(arith.CmpIPredicate.ne, l_raw, c_nohit)
                    seg_kill = arith.cmpi(arith.CmpIPredicate.ne, arith.andi(l_enc, c_killed), c0)
                    t_prod = arith.mulf(t_cur, t_seg)
                    t_nxt = arith.select(alive_cur, t_prod, t_cur)
                    acc_nxt = [
                        arith.select(
                            alive_cur, math_d.fma(t_cur, acc_seg[c], acc_cur[c]), acc_cur[c]
                        )
                        for c in range(cdim)
                    ]
                    nor_nxt = [
                        arith.select(
                            alive_cur, math_d.fma(t_cur, nor_seg[i], nor_cur[i]), nor_cur[i]
                        )
                        for i in range(n_nor)
                    ]
                    if distloss:
                        dist_cur, awz_cur = dl_cur[0], dl_cur[1]
                        dist_seg, awz_seg = dl_seg[0], dl_seg[1]
                        w_cur = arith.subf(c1_f, t_cur)
                        w_seg = arith.subf(c1_f, t_seg)
                        cross = math_d.fma(awz_seg, w_cur, arith.negf(arith.mulf(w_seg, awz_cur)))
                        dist_comb = math_d.fma(
                            arith.mulf(t_cur, t_cur),
                            dist_seg,
                            math_d.fma(arith.mulf(c2_f, t_cur), cross, dist_cur),
                        )
                        awz_comb = math_d.fma(t_cur, awz_seg, awz_cur)
                        dl_nxt = [
                            arith.select(alive_cur, dist_comb, dist_cur),
                            arith.select(alive_cur, awz_comb, awz_cur),
                        ]
                    else:
                        dl_nxt = []
                    rel_hit = arith.addi(arith.muli(si, c_seg), l_raw)
                    last_nxt = arith.select(arith.andi(alive_cur, has_hit), rel_hit, last_cur)
                    keep_al = arith.andi(
                        arith.xori(seg_kill, c1_i1),
                        arith.cmpf(arith.CmpFPredicate.OGT, t_prod, c_t_thr),
                    )
                    alive_nxt = arith.select(alive_cur, keep_al, c0_i1)
                    s_nxt = arith.addi(si, c1)
                    next_cta = _ptx_bar_red_or_cta(alive_nxt)
                    if use_split:
                        assert (
                            ck_cnt_ir is not None
                            and ck_meta_ir is not None
                            and ck_buf_ir is not None
                            and s_ckpt_ir is not None
                        )
                        want_ck = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.slt, s_nxt, n_tasks), next_cta
                        )
                        _mlir_splitk_store_planes(
                            want_ck,
                            tg,
                            arith.muli(s_nxt, c_seg),
                            [t_nxt, *acc_nxt, *nor_nxt, *(dl_nxt[:1] if distloss else ())],
                            ck_cnt_ir,
                            ck_meta_ir,
                            ck_buf_ir,
                            s_ckpt_ir,
                            tid_i32,
                            warp,
                            lane,
                            split_max_ckpts,
                        )
                        if_cb = scf.IfOp(want_ck)
                        with ir.InsertionPoint(if_cb.then_block):
                            gpu_d.barrier()
                            scf.yield_([])
                    scf.yield_(
                        [s_nxt, next_cta, t_nxt, last_nxt, alive_nxt, *acc_nxt, *nor_nxt, *dl_nxt]
                    )

                t_f, last_f = wl.results[2], wl.results[3]
                acc_f = list(wl.results[5:nor_st_off])
                nor_f = list(wl.results[nor_st_off:dl_st_off])
                dl_f = list(wl.results[dl_st_off:])
                if_st = scf.IfOp(in_p)
                with ir.InsertionPoint(if_st.then_block):
                    base_c = (
                        pix_idx if cdim == 1 else arith.muli(pix_idx, arith.constant(idx_ty, cdim))
                    )
                    bg_base = (
                        arith.index_cast(idx_ty, img_id)
                        if cdim == 1
                        else arith.muli(
                            arith.index_cast(idx_ty, img_id), arith.constant(idx_ty, cdim)
                        )
                    )
                    for c in range(cdim):
                        if has_bg:
                            bg_c = memref_d.load(
                                bg_ir,
                                [
                                    bg_base
                                    if c == 0
                                    else arith.addi(bg_base, arith.constant(idx_ty, c))
                                ],
                            )
                            val_c = math_d.fma(t_f, bg_c, acc_f[c])
                        else:
                            val_c = acc_f[c]
                        memref_d.store(
                            val_c,
                            rgb_ir,
                            [base_c if c == 0 else arith.addi(base_c, arith.constant(idx_ty, c))],
                        )
                    memref_d.store(arith.subf(c1_f, t_f), alp_ir, [pix_idx])
                    if compute_aux:
                        p3 = arith.muli(pix_idx, arith.constant(idx_ty, 3))
                        memref_d.store(nor_f[0], nor_ir, [p3])
                        memref_d.store(nor_f[1], nor_ir, [arith.addi(p3, c1_idx)])
                        memref_d.store(nor_f[2], nor_ir, [arith.addi(p3, c2_idx)])
                    memref_d.store(dl_f[0] if distloss else c0_f, dist_ir, [pix_idx])
                    if save_bwd_state:
                        memref_d.store(t_f, ft_ir, [pix_idx])
                        memref_d.store(dl_f[1] if distloss else c0_f, awz_ir, [pix_idx])
                        memref_d.store(last_f, ll_ir, [pix_idx])
                    scf.yield_([])
                if use_split:
                    assert tlseg_ir is not None and s_ckpt_ir is not None
                    if_ls = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0))
                    with ir.InsertionPoint(if_ls.then_block):
                        memref_d.store(
                            memref_d.load(s_ckpt_ir, [c1_idx]),
                            tlseg_ir,
                            [arith.index_cast(idx_ty, tg)],
                        )
                        scf.yield_([])
                scf.yield_([])

        _merge(*ro_refs, *out_refs, *sc_refs)

    return tuple(
        mgpu_call(
            kernel,
            out_shape=out_specs,
            grid=(eff_max_tiles,),
            input_output_aliases=aliases,
            scratch_types=(plgpu.SMEM((2,), jnp.int32),) if use_split else (),
            uninit_outputs=True,
            num_threads=2,
            pdl_wait=True,
            pdl_launch=True,
        )(split_meta, tile_info, part_buf, part_last, bg_1d, *rw_in)
    )


def _bwd_split_max_ckpts(tile_size: int, cdim: int, use_aos: bool, n_isects: int) -> int:
    """Return bounded interior checkpoint slot capacity for Split-K 2DGS backward (0 = disabled)."""
    stride = _BWD_SPLIT_STRIDE
    if stride <= 0 or (not use_aos) or tile_size != 16 or cdim > 4 or n_isects < 16 * stride:
        return 0
    return min(n_isects // stride, _BWD_MAX_CKPTS_CAP)


def _backward_2dgs_pallas_fused(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    awz_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    v_dist_1d: Array,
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
    distloss: bool,
    absgrad: bool,
    use_aos: bool,
    aos_stride: int,
    has_normal_grad: bool = True,
    has_alpha_grad: bool = True,
    gid_slot: int | None = None,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    ckpt_has_dist: bool = False,
    ckpt_has_nor: bool = True,
    dep_split: bool = False,
    mask_sh_grad: bool = False,
) -> tuple[Array, ...]:
    """Fused MLIR 8x8 quadrant 2DGS backward with SMEM cofactors, cp.async AoS & 2-barrier flush.

    With ``dep_split`` the last feature channel's gradient goes to its own buffer (the last of
    ``zero_bufs``, one float per row) and is returned eighth; the color buffer holds the other
    ``cdim - 1`` channels.
    """
    assert not dep_split or use_aos, "dep_split reads feature values from the AoS records"
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _BWD_CHUNK_2DGS
    n_attr = 15 + cdim
    need_tf_vabg = has_alpha_grad or has_bg
    # Group 1: m2d(2), opa(1), rt(9)[, abs_den(2) if absgrad].
    # When not absgrad, g_den = g_mx + g_rt[0..2].m2 / g_my + g_rt[3..5].m2 is linear
    # and deferred to _flush_2dgs_chunk (-2 fields, -10 inner FP32 ops, -1 KB SMEM).
    defer_den = not absgrad
    dx_off = 12
    col_off = 12 if defer_den else 14
    nor_off = col_off + cdim
    n_fields = nor_off + (3 if has_normal_grad else 0)
    grad_stride = n_fields | 1
    cof_stride = 12  # 16B-aligned (3 x float4) for 2x LDS.128 + 1x LDS in k_loop
    n_grad_bufs = len(zero_sizes)
    last_isect = max(n_isects - 1, 0)
    n_vecs = aos_stride // 4
    use_split = use_aos and split_state is not None and split_max_ckpts > 0 and n_isects > 0
    n_ck_ch = 1 + cdim + (3 if ckpt_has_nor else 0) + (1 if ckpt_has_dist else 0)

    # Pack ALL scratch buffers into ONE single plgpu.SMEM to eliminate per-buffer 1 KB Mosaic
    # alignment padding (-4 KB SMEM) and cut 6 SMEM base-pointer registers down to 1!
    # AoS (or SoA attr) sits at byte offset 0.
    smem_cur = 2 * chunk_sz * aos_stride * 4 if use_aos else n_attr * chunk_sz * 4
    off_cof = smem_cur
    smem_cur += chunk_sz * cof_stride * 4
    off_grad = smem_cur
    smem_cur += 4 * chunk_sz * grad_stride * 4
    off_idx = smem_cur
    smem_cur += (2 if use_aos else 1) * chunk_sz * 4
    off_whit = smem_cur
    smem_cur += 4 * 4
    off_wmax = smem_cur
    smem_cur += 8 * 4
    off_wbg = smem_cur
    if has_bg:
        smem_cur += 4 * cdim * 4
    # Stash loop-invariant tf_vabg (2 floats/thread = 1 KB) in SMEM inside the 19 KB
    # (5 CTAs/SM on Blackwell) ceiling to keep dist=False safely <= 95 regs across variants.
    spix_cap = 19456
    off_pix = smem_cur
    use_spix_tfva = bool(need_tf_vabg and smem_cur + 2 * 128 * 4 <= spix_cap)
    if use_spix_tfva:
        smem_cur += 2 * 128 * 4
    smem_total_words = (smem_cur + 3) // 4

    # Pass ONLY live read-only buffers to keep kernel parameter & 64-bit pointer pressure minimal.
    ro_arrays: list[Array] = [off_1d, fid_1d, ft_1d, ll_1d, v_rgb_1d]
    if use_aos:
        ro_arrays.append(packed_1d)
    else:
        ro_arrays.extend((m2d_1d, rt_1d, col_1d, opa_1d, nor_1d))
    if has_bg:
        ro_arrays.append(bg_1d)
    if has_mask:
        ro_arrays.append(msk_1d)
    if has_alpha_grad:
        ro_arrays.append(v_alpha_1d)
    if has_normal_grad:
        ro_arrays.append(v_rnor_1d)
    if distloss:
        ro_arrays.extend((awz_1d, v_dist_1d))
    if use_split:
        assert split_state is not None
        out_rgb_s, out_nor_s, out_dist_s, ck_cnt_s, ck_meta_s, ck_buf_s, tile_lseg_s = split_state
        ro_arrays.extend((out_rgb_s, ck_cnt_s, ck_meta_s, ck_buf_s, tile_lseg_s))
        if has_normal_grad:
            ro_arrays.append(out_nor_s)
        if distloss:
            ro_arrays.append(out_dist_s)
    has_to = tile_order_1d is not None
    if tile_order_1d is not None:
        ro_arrays.append(tile_order_1d)
    n_ro = len(ro_arrays)
    grid_tiles = (split_max_ckpts + total_tiles) if use_split else total_tiles

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        scratch_refs = k_args[n_ro + 2 * n_grad_bufs :]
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
            *((_REF_RW,) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_bwd_2dgs(ctx, *ir_args):
            del ctx
            off_ir, fid_ir, ft_ir, ll_ir, vrgb_ir = ir_args[:5]
            ri = 5
            if use_aos:
                packed_ir = ir_args[ri]
                m2d_ir = rt_ir = col_ir = opa_ir = nor_ir = None
                ri += 1
            else:
                m2d_ir, rt_ir, col_ir, opa_ir, nor_ir = ir_args[ri : ri + 5]
                packed_ir = None
                ri += 5
            bg_ir = ir_args[ri] if has_bg else None
            if has_bg:
                ri += 1
            msk_ir = ir_args[ri] if has_mask else None
            if has_mask:
                ri += 1
            va_ir = ir_args[ri] if has_alpha_grad else None
            if has_alpha_grad:
                ri += 1
            vnor_ir = ir_args[ri] if has_normal_grad else None
            if has_normal_grad:
                ri += 1
            if distloss:
                awz_ir, vdist_ir = ir_args[ri], ir_args[ri + 1]
                ri += 2
            else:
                awz_ir = vdist_ir = None
            if use_split:
                out_rgb_ro_ir, ckpt_cnt_ro_ir, ckpt_meta_ro_ir, ckpt_buf_ro_ir, tile_lseg_ro_ir = (
                    ir_args[ri : ri + 5]
                )
                ri += 5
                out_nor_ro_ir = ir_args[ri] if has_normal_grad else None
                if has_normal_grad:
                    ri += 1
                out_dist_ro_ir = ir_args[ri] if distloss else None
            else:
                out_rgb_ro_ir = out_nor_ro_ir = out_dist_ro_ir = None
                ckpt_cnt_ro_ir = ckpt_meta_ro_ir = ckpt_buf_ro_ir = tile_lseg_ro_ir = None

            to_ir = ir_args[n_ro - 1] if has_to else None
            g_out = ir_args[n_ro : n_ro + n_grad_bufs]
            g_m2d_ir, g_rt_ir, g_col_ir, g_opa_ir, g_nor_ir, g_den_ir = g_out[:6]
            g_bg_ir = g_out[6] if has_bg else None
            g_dep_ir = g_out[n_grad_bufs - 1] if dep_split else None

            smem_ir = ir_args[n_ro + n_grad_bufs]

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

            # Single 32-bit SMEM base pointer: every sub-buffer is a constant byte offset!
            b_smem = _smem_base_u32(smem_ir)
            b_aos = b_smem if use_aos else None
            b_attr = b_smem if not use_aos else None

            b_pix_t = (
                _smem_addr_u32(
                    b_smem if off_pix == 0 else arith.addi(b_smem, arith.constant(i32, off_pix)),
                    tid_i32,
                )
                if use_spix_tfva
                else None
            )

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
            c2_f32 = arith.constant(f32, 2.0)
            c_neg_half_log2e = arith.constant(f32, float(0.5 * _NEG_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_min_oma = arith.constant(f32, float(MIN_ONE_MINUS_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_flt_inv2 = arith.constant(f32, float(FILTER_INV_SQUARE_2DGS))
            c_zz_eps = arith.constant(f32, 1e-12)

            c_ntpi = arith.constant(i32, num_tiles_per_img)
            img_id = arith.divui(tile_global, c_ntpi)
            tile_local = arith.subi(tile_global, arith.muli(img_id, c_ntpi))
            c_tw = arith.constant(i32, tw)
            ty = arith.divui(tile_local, c_tw)
            tx = arith.subi(tile_local, arith.muli(ty, c_tw))

            # Vertical 2-pixel pairing per lane so cofactor z(p=1) = z(p=0) + c2 with 3 adds.
            wx0 = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
            wy0 = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 8))
            px_i = arith.addi(
                arith.addi(arith.muli(tx, arith.constant(i32, 16)), wx0),
                arith.andi(lane, arith.constant(i32, 7)),
            )
            py0_i = arith.addi(
                arith.addi(arith.muli(ty, arith.constant(i32, 16)), wy0),
                arith.muli(arith.shrui(lane, arith.constant(i32, 3)), arith.constant(i32, 2)),
            )
            py1_i = arith.addi(py0_i, c1_i32)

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
            pix1_idx = arith.addi(pix0_idx, c_w_idx)
            px_f = arith.addf(arith.sitofp(f32, px_i), c05_f32)
            py0_f = arith.addf(arith.sitofp(f32, py0_i), c05_f32)

            tile_idx = arith.index_cast(idx_ty, tile_global)
            start = memref_d.load(off_ir, [tile_idx])
            seg_lo = seg_start if use_split else c0_i32
            if n_isects > 0:
                # Stash loop-invariant CTA scalars in wmax[4..7]; synchronized by the
                # warp_max/bg CTA barrier below at zero extra cost.
                if_t0_m = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0_m.then_block):
                    _ptx_st_shared_i32(start, b_smem, off_wmax + 4 * 4)
                    _ptx_st_shared_i32(seg_lo, b_smem, off_wmax + 5 * 4)
                    _ptx_st_shared_i32(
                        arith.muli(tx, arith.constant(i32, 16)), b_smem, off_wmax + 6 * 4
                    )
                    _ptx_st_shared_i32(
                        arith.muli(ty, arith.constant(i32, 16)), b_smem, off_wmax + 7 * 4
                    )
                    scf.yield_([])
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
            pix_vns: list[list[ir.Value]] = []
            pix_vrs: list[list[ir.Value]] = []
            pix_awz: list[ir.Value] = []
            pix_vd: list[ir.Value] = []
            n_va = 1 if has_alpha_grad else 0
            n_vn = 3 if has_normal_grad else 0
            n_dl = 2 if distloss else 0
            n_f_pix = n_va + n_vn + cdim + n_dl
            pix_res_tys = [i32, f32, *([f32] * n_f_pix)]
            for in_p, pix_p in ((in0, pix0_idx), (in1, pix1_idx)):
                if_in = scf.IfOp(in_p, pix_res_tys, has_else=True)
                with ir.InsertionPoint(if_in.then_block):
                    ml_p = memref_d.load(ll_ir, [pix_p])
                    tf_p = memref_d.load(ft_ir, [pix_p])
                    if has_alpha_grad:
                        assert va_ir is not None
                        va_list = [memref_d.load(va_ir, [pix_p])]
                    else:
                        va_list = []
                    if has_normal_grad:
                        assert vnor_ir is not None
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
                    if distloss:
                        assert awz_ir is not None and vdist_ir is not None
                        extra_dl = [
                            memref_d.load(awz_ir, [pix_p]),
                            memref_d.load(vdist_ir, [pix_p]),
                        ]
                    else:
                        extra_dl = []
                    cot_vals = [*va_list, *vn_p, *vr_p, *(extra_dl[1:2] if distloss else [])]
                    has_g_p = arith.cmpf(arith.CmpFPredicate.UNE, cot_vals[0], c0_f32)
                    for cv in cot_vals[1:]:
                        has_g_p = arith.ori(
                            has_g_p, arith.cmpf(arith.CmpFPredicate.UNE, cv, c0_f32)
                        )
                    ml_p = arith.select(has_g_p, ml_p, cm1_i32)
                    scf.yield_([ml_p, tf_p, *va_list, *vn_p, *vr_p, *extra_dl])
                with ir.InsertionPoint(if_in.else_block):
                    scf.yield_([cm1_i32, c1_f32, *([c0_f32] * n_f_pix)])
                vals = list(if_in.results)
                ml_masked = (
                    arith.select(msk_ok, vals[0], cm1_i32) if msk_ok is not None else vals[0]
                )
                pix_lasts.append(ml_masked)
                pix_tfs.append(vals[1])
                ri_p = 2
                if has_alpha_grad:
                    pix_vas.append(vals[ri_p])
                    ri_p += 1
                if has_normal_grad:
                    pix_vns.append(vals[ri_p : ri_p + 3])
                    ri_p += 3
                pix_vrs.append(vals[ri_p : ri_p + cdim])
                ri_p += cdim
                if distloss:
                    pix_awz.append(vals[ri_p])
                    pix_vd.append(vals[ri_p + 1])

            is_l0 = arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32)

            # Inline bg_dot + g_bg + warp_max reduction directly in b_smem (zero extra SMEM buffers!).
            bg_dots = [c0_f32, c0_f32]
            bg_base_i32: ir.Value | None = None
            if has_bg:
                assert bg_ir is not None and g_bg_ir is not None
                bg_base_i32 = img_id if cdim == 1 else arith.muli(img_id, arith.constant(i32, cdim))
                bg_base_idx = arith.index_cast(idx_ty, bg_base_i32)
                for c in range(cdim):
                    bg_c = memref_d.load(
                        bg_ir,
                        [
                            bg_base_idx
                            if c == 0
                            else arith.addi(bg_base_idx, arith.constant(idx_ty, c))
                        ],
                    )
                    bg_dots[0] = arith.addf(bg_dots[0], arith.mulf(bg_c, pix_vrs[0][c]))
                    bg_dots[1] = arith.addf(bg_dots[1], arith.mulf(bg_c, pix_vrs[1][c]))
                    wbg = arith.addf(
                        arith.mulf(pix_tfs[0], pix_vrs[0][c]),
                        arith.mulf(pix_tfs[1], pix_vrs[1][c]),
                    )
                    wbg = _mlir_warp_sum_f32(wbg)
                    if_l0_bg = scf.IfOp(is_l0)
                    with ir.InsertionPoint(if_l0_bg.then_block):
                        _ptx_st_shared_f32(wbg, _smem_addr_u32(b_smem, warp), off_wbg + c * 4 * 4)
                        scf.yield_([])

            if n_isects > 0:
                my_max = _ptx_redux_max_s32(arith.maxsi(pix_lasts[0], pix_lasts[1]))
                if_l0_mx = scf.IfOp(is_l0)
                with ir.InsertionPoint(if_l0_mx.then_block):
                    _ptx_st_shared_i32(my_max, _smem_addr_u32(b_smem, warp), off_wmax)
                    scf.yield_([])

            if has_bg or n_isects > 0:
                gpu_d.barrier()

            if has_bg:
                assert g_bg_ir is not None and bg_base_i32 is not None
                bg_cond = arith.cmpi(arith.CmpIPredicate.slt, tid_i32, arith.constant(i32, cdim))
                if use_split:
                    bg_cond = arith.andi(
                        bg_cond, arith.cmpi(arith.CmpIPredicate.slt, ckpt_slot, c0_i32)
                    )
                if_bg_ch = scf.IfOp(bg_cond)
                with ir.InsertionPoint(if_bg_ch.then_block):
                    ch_addr = _smem_addr_u32(b_smem, arith.shli(tid_i32, arith.constant(i32, 2)))
                    bg_sum = _ptx_ld_shared_f32(ch_addr, off_wbg)
                    for w in range(1, 4):
                        bg_sum = arith.addf(bg_sum, _ptx_ld_shared_f32(ch_addr, off_wbg + w * 4))
                    if_nz_bg = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, bg_sum, c0_f32))
                    with ir.InsertionPoint(if_nz_bg.then_block):
                        _emit_atomic_add_elem(
                            g_bg_ir, arith.addi(bg_base_i32, tid_i32), bg_sum, True
                        )
                        scf.yield_([])
                    scf.yield_([])

            block_max_last: ir.Value | None = None
            if n_isects > 0:
                block_max_last = _ptx_ld_shared_i32(b_smem, off_wmax)
                for w in range(1, 4):
                    block_max_last = arith.maxsi(
                        block_max_last, _ptx_ld_shared_i32(b_smem, off_wmax + w * 4)
                    )

            tf_vabgs: list[ir.Value] = []
            if need_tf_vabg:
                for p in range(2):
                    if has_alpha_grad and has_bg:
                        tfv = arith.mulf(pix_tfs[p], arith.subf(pix_vas[p], bg_dots[p]))
                    elif has_alpha_grad:
                        tfv = arith.mulf(pix_tfs[p], pix_vas[p])
                    else:
                        tfv = arith.negf(arith.mulf(pix_tfs[p], bg_dots[p]))
                    if use_spix_tfva:
                        assert b_pix_t is not None
                        _ptx_st_shared_f32(tfv, b_pix_t, p * 128 * 4)
                    else:
                        tf_vabgs.append(tfv)

            def _get_tfva(p: int) -> ir.Value:
                if use_spix_tfva:
                    assert b_pix_t is not None
                    return _ptx_ld_shared_f32(b_pix_t, p * 128 * 4)
                return tf_vabgs[p]

            if n_isects > 0:
                assert block_max_last is not None

                def _issue_rev_aos_chunk(buf_slot: ir.Value, b_step_v: ir.Value) -> None:
                    assert b_aos is not None and packed_ir is not None
                    start_c = _ptx_ld_shared_i32(b_smem, off_wmax + 4 * 4)
                    seg_lo_c = _ptx_ld_shared_i32(b_smem, off_wmax + 5 * 4) if use_split else c0_i32
                    buf_off = arith.muli(buf_slot, c32_i32)
                    p_step = arith.subi(b_step_v, lane)
                    g_pos = arith.addi(start_c, p_step)
                    p_valid = arith.andi(
                        arith.cmpi(arith.CmpIPredicate.sge, p_step, seg_lo_c),
                        arith.cmpi(arith.CmpIPredicate.sle, g_pos, arith.constant(i32, last_isect)),
                    )
                    if_pvalid = scf.IfOp(p_valid, [i32], has_else=True)
                    with ir.InsertionPoint(if_pvalid.then_block):
                        scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                    with ir.InsertionPoint(if_pvalid.else_block):
                        scf.yield_([cm1_i32])
                    p_gid = if_pvalid.results[0]
                    s_idx_i32 = arith.addi(buf_off, lane)
                    is_w0 = arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32)
                    if_w0 = scf.IfOp(is_w0)
                    with ir.InsertionPoint(if_w0.then_block):
                        _ptx_st_shared_i32(p_gid, _smem_addr_u32(b_smem, s_idx_i32), off_idx)
                        scf.yield_([])
                    if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32))
                    with ir.InsertionPoint(if_pg.then_block):
                        s_base_u32 = _smem_addr_u32(
                            b_aos, arith.muli(s_idx_i32, arith.constant(i32, aos_stride))
                        )
                        g_base = arith.muli(
                            arith.extsi(i64, p_gid), arith.constant(i64, aos_stride)
                        )
                        w4_i32 = arith.shli(warp, arith.constant(i32, 2))
                        _ptx_cp_async_16_u32(
                            _smem_addr_u32(s_base_u32, w4_i32),
                            packed_ir,
                            arith.addi(g_base, arith.extsi(i64, w4_i32)),
                        )
                        if n_vecs > 4:
                            if_v4 = scf.IfOp(is_w0)
                            with ir.InsertionPoint(if_v4.then_block):
                                _ptx_cp_async_16_u32(
                                    s_base_u32,
                                    packed_ir,
                                    arith.addi(g_base, arith.constant(i64, 16)),
                                    16 * 4,
                                )
                                scf.yield_([])
                        scf.yield_([])
                    _ptx_cp_async_commit()

                def _compute_cof_chunk(buf_slot: ir.Value) -> None:
                    if_c = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c32_i32))
                    with ir.InsertionPoint(if_c.then_block):
                        cb_c = _smem_addr_u32(
                            b_smem, arith.muli(tid_i32, arith.constant(i32, cof_stride))
                        )
                        if use_aos:
                            assert b_aos is not None
                            slot_c = arith.addi(arith.muli(buf_slot, c32_i32), tid_i32)
                            g_c = _ptx_ld_shared_i32(_smem_addr_u32(b_smem, slot_c), off_idx)
                            if_gc = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_c, c0_i32))
                            with ir.InsertionPoint(if_gc.then_block):
                                sb_c = _smem_addr_u32(
                                    b_aos, arith.muli(slot_c, arith.constant(i32, aos_stride))
                                )
                                m22_c, mx_c, my_c, op_c = _ptx_ld_shared_v4_f32(sb_c, 32)
                                m_vals = [
                                    *_ptx_ld_shared_v4_f32(sb_c, 0),
                                    *_ptx_ld_shared_v4_f32(sb_c, 16),
                                    m22_c,
                                    mx_c,
                                    my_c,
                                ]
                                cofs = _mlir_compute_cofactors(*m_vals)
                                s2_c = arith.mulf(
                                    arith.constant(f32, float(2.0 * math.log(2.0))),
                                    _ptx_lg2_approx(
                                        arith.mulf(
                                            op_c, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
                                        )
                                    ),
                                )
                                s2_hi_c = math_d.fma(
                                    s2_c,
                                    arith.constant(f32, float(1.0 + _CULL2D_S2_REL)),
                                    arith.constant(f32, float(_CULL2D_S2_ABS)),
                                )
                                _ptx_st_shared_v4_f32(
                                    cofs[0], cofs[1], cofs[2], cofs[3], cb_c, off_cof
                                )
                                _ptx_st_shared_v4_f32(
                                    cofs[4], cofs[5], cofs[6], cofs[7], cb_c, off_cof + 16
                                )
                                _ptx_st_shared_v2_f32(cofs[8], s2_hi_c, cb_c, off_cof + 32)
                                scf.yield_([])
                        else:
                            assert b_attr is not None
                            g_c = _ptx_ld_shared_i32(_smem_addr_u32(b_smem, tid_i32), off_idx)
                            if_gc = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_c, c0_i32))
                            with ir.InsertionPoint(if_gc.then_block):
                                sa_c = _smem_addr_u32(b_attr, tid_i32)
                                m_vals = [
                                    _ptx_ld_shared_f32(sa_c, j * chunk_sz * 4) for j in range(11)
                                ]
                                op_c = _ptx_ld_shared_f32(sa_c, 11 * chunk_sz * 4)
                                cofs = _mlir_compute_cofactors(*m_vals)
                                s2_c = arith.mulf(
                                    arith.constant(f32, float(2.0 * math.log(2.0))),
                                    _ptx_lg2_approx(
                                        arith.mulf(
                                            op_c, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
                                        )
                                    ),
                                )
                                s2_hi_c = math_d.fma(
                                    s2_c,
                                    arith.constant(f32, float(1.0 + _CULL2D_S2_REL)),
                                    arith.constant(f32, float(_CULL2D_S2_ABS)),
                                )
                                _ptx_st_shared_v4_f32(
                                    cofs[0], cofs[1], cofs[2], cofs[3], cb_c, off_cof
                                )
                                _ptx_st_shared_v4_f32(
                                    cofs[4], cofs[5], cofs[6], cofs[7], cb_c, off_cof + 16
                                )
                                _ptx_st_shared_v2_f32(cofs[8], s2_hi_c, cb_c, off_cof + 32)
                                scf.yield_([])
                        scf.yield_([])

                def _flush_2dgs_chunk(cur_off_i32_v: ir.Value) -> None:
                    idx_slot = arith.addi(cur_off_i32_v, lane) if use_aos else lane
                    g_flush = _ptx_ld_shared_i32(_smem_addr_u32(b_smem, idx_slot), off_idx)
                    if_gfl = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_flush, c0_i32))
                    with ir.InsertionPoint(if_gfl.then_block):
                        bit_l = arith.shli(c1_i32, lane)
                        hs = [
                            arith.andi(_ptx_ld_shared_i32(b_smem, off_whit + w * 4), bit_l)
                            for w in range(4)
                        ]
                        any_h = arith.ori(arith.ori(hs[0], hs[1]), arith.ori(hs[2], hs[3]))
                        if_any_h = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, any_h, c0_i32))
                        with ir.InsertionPoint(if_any_h.then_block):
                            sb_fl = (
                                _smem_addr_u32(
                                    b_aos,
                                    arith.muli(idx_slot, arith.constant(i32, aos_stride)),
                                )
                                if use_aos and b_aos is not None
                                else None
                            )
                            if use_aos and gid_slot is not None:
                                assert sb_fl is not None
                                g_flush = _ptx_ld_shared_i32(sb_fl, gid_slot * 4)
                            h_bools = [
                                arith.cmpi(arith.CmpIPredicate.ne, h_w, c0_i32) for h_w in hs
                            ]
                            sg_lane = _smem_addr_u32(
                                b_smem, arith.muli(lane, arith.constant(i32, grad_stride))
                            )
                            w_stride_b = chunk_sz * grad_stride * 4

                            def _take_field(f_idx: int) -> ir.Value:
                                acc = arith.select(
                                    h_bools[0],
                                    _ptx_ld_shared_f32(sg_lane, off_grad + f_idx * 4),
                                    c0_f32,
                                )
                                for w_i in range(1, 4):
                                    wv = arith.select(
                                        h_bools[w_i],
                                        _ptx_ld_shared_f32(
                                            sg_lane, off_grad + w_i * w_stride_b + f_idx * 4
                                        ),
                                        c0_f32,
                                    )
                                    acc = arith.addf(acc, wv)
                                return acc

                            def _emit_nz(
                                t_ref: ir.Value, stride: int, offset: int, val: ir.Value
                            ) -> None:
                                if_nz = scf.IfOp(arith.cmpf(arith.CmpFPredicate.ONE, val, c0_f32))
                                with ir.InsertionPoint(if_nz.then_block):
                                    base_i32 = (
                                        g_flush
                                        if stride == 1
                                        else arith.muli(g_flush, arith.constant(i32, stride))
                                    )
                                    out_i32 = (
                                        base_i32
                                        if offset == 0
                                        else arith.addi(base_i32, arith.constant(i32, offset))
                                    )
                                    _emit_atomic_add_elem(t_ref, out_i32, val, True)
                                    scf.yield_([])

                            def _emit_nz_v2(t_ref: ir.Value, v0: ir.Value, v1: ir.Value) -> None:
                                if_nz2 = scf.IfOp(
                                    arith.ori(
                                        arith.cmpf(arith.CmpFPredicate.ONE, v0, c0_f32),
                                        arith.cmpf(arith.CmpFPredicate.ONE, v1, c0_f32),
                                    )
                                )
                                with ir.InsertionPoint(if_nz2.then_block):
                                    _emit_atomic_add_v2_f32(
                                        t_ref, arith.shli(g_flush, c1_i32), v0, v1
                                    )
                                    scf.yield_([])

                            def _flush_field(
                                t_ref: ir.Value, stride: int, offset: int, f_idx: int
                            ) -> None:
                                _emit_nz(t_ref, stride, offset, _take_field(f_idx))

                            if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                            with ir.InsertionPoint(if_w0.then_block):
                                gmx_f = _take_field(0)
                                gmy_f = _take_field(1)
                                _emit_nz_v2(g_m2d_ir, gmx_f, gmy_f)
                                _flush_field(g_opa_ir, 1, 0, 2)
                                if defer_den:
                                    _emit_nz_v2(g_den_ir, gmx_f, gmy_f)
                                else:
                                    _emit_nz_v2(
                                        g_den_ir, _take_field(dx_off), _take_field(dx_off + 1)
                                    )
                                scf.yield_([])

                            split_nor = (not defer_den) and has_normal_grad and cdim <= 4
                            if_w1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32))
                            with ir.InsertionPoint(if_w1.then_block):
                                if defer_den:
                                    rt06 = [_take_field(3 + m_i) for m_i in range(6)]
                                    for m_i in range(6):
                                        _emit_nz(g_rt_ir, 9, m_i, rt06[m_i])
                                    if use_aos:
                                        assert sb_fl is not None
                                        m20_f = _ptx_ld_shared_f32(sb_fl, 6 * 4)
                                        m21_f = _ptx_ld_shared_f32(sb_fl, 7 * 4)
                                        m22_f = _ptx_ld_shared_f32(sb_fl, 8 * 4)
                                    else:
                                        assert b_attr is not None
                                        sa_fl = _smem_addr_u32(b_attr, lane)
                                        m20_f = _ptx_ld_shared_f32(sa_fl, 6 * chunk_sz * 4)
                                        m21_f = _ptx_ld_shared_f32(sa_fl, 7 * chunk_sz * 4)
                                        m22_f = _ptx_ld_shared_f32(sa_fl, 8 * chunk_sz * 4)
                                    d3x = math_d.fma(
                                        rt06[2],
                                        m22_f,
                                        math_d.fma(rt06[0], m20_f, arith.mulf(rt06[1], m21_f)),
                                    )
                                    d3y = math_d.fma(
                                        rt06[5],
                                        m22_f,
                                        math_d.fma(rt06[3], m20_f, arith.mulf(rt06[4], m21_f)),
                                    )
                                    _emit_nz_v2(g_den_ir, d3x, d3y)
                                else:
                                    for m_i in range(5):
                                        _flush_field(g_rt_ir, 9, m_i, 3 + m_i)
                                scf.yield_([])

                            if_w2 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 2))
                            )
                            with ir.InsertionPoint(if_w2.then_block):
                                for m_i in range(6 if defer_den else 5, 9):
                                    _flush_field(g_rt_ir, 9, m_i, 3 + m_i)
                                if has_normal_grad:
                                    for n_i in range(1 if split_nor else 3):
                                        _flush_field(g_nor_ir, 3, n_i, nor_off + n_i)
                                scf.yield_([])

                            if_w3 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 3))
                            )
                            with ir.InsertionPoint(if_w3.then_block):
                                col_dim = cdim - 1 if dep_split else cdim
                                if col_dim % 2 == 0:
                                    g_col_base = arith.muli(g_flush, arith.constant(i32, col_dim))
                                    for c in range(0, col_dim, 2):
                                        vc0 = _take_field(col_off + c)
                                        vc1 = _take_field(col_off + c + 1)
                                        if_nzc = scf.IfOp(
                                            arith.ori(
                                                arith.cmpf(arith.CmpFPredicate.ONE, vc0, c0_f32),
                                                arith.cmpf(arith.CmpFPredicate.ONE, vc1, c0_f32),
                                            )
                                        )
                                        with ir.InsertionPoint(if_nzc.then_block):
                                            c_off = (
                                                g_col_base
                                                if c == 0
                                                else arith.addi(g_col_base, arith.constant(i32, c))
                                            )
                                            _emit_atomic_add_v2_f32(g_col_ir, c_off, vc0, vc1)
                                            scf.yield_([])
                                else:
                                    for c in range(col_dim):
                                        if mask_sh_grad and use_aos:
                                            assert sb_fl is not None
                                            val_c = _take_field(col_off + c)
                                            rgb_c = _ptx_ld_shared_f32(sb_fl, (15 + c) * 4)
                                            nz_c = arith.andi(
                                                arith.cmpf(arith.CmpFPredicate.ONE, val_c, c0_f32),
                                                arith.cmpf(arith.CmpFPredicate.OGT, rgb_c, c0_f32),
                                            )
                                            if_nzc = scf.IfOp(nz_c)
                                            with ir.InsertionPoint(if_nzc.then_block):
                                                base_c = arith.muli(
                                                    g_flush, arith.constant(i32, col_dim)
                                                )
                                                out_c = (
                                                    base_c
                                                    if c == 0
                                                    else arith.addi(base_c, arith.constant(i32, c))
                                                )
                                                _emit_atomic_add_elem(g_col_ir, out_c, val_c, True)
                                                scf.yield_([])
                                        else:
                                            _flush_field(g_col_ir, col_dim, c, col_off + c)
                                if dep_split:
                                    assert g_dep_ir is not None
                                    _flush_field(g_dep_ir, 1, 0, col_off + cdim - 1)
                                if split_nor:
                                    for n_i in range(1, 3):
                                        _flush_field(g_nor_ir, 3, n_i, nor_off + n_i)
                                scf.yield_([])
                            scf.yield_([])
                        scf.yield_([])

                # Carry: [base_step, (cur_buf if use_aos), T0, T1, bs0, bs1, *(dl)]
                # Collapses 2*(cdim + 3) color/normal back-accumulators into 2 scalar dots
                # since pix_vrs/pix_vns are loop-invariant (-12 live regs, ~3x fewer inner ops).
                n_dl_st = 6 if distloss else 0
                st_f_cnt = 4 + n_dl_st
                seg_top = (
                    arith.minsi(block_max_last, arith.subi(seg_end, c1_i32))
                    if use_split
                    else block_max_last
                )

                def _emit_bwd_loop() -> None:
                    if use_split:
                        assert out_rgb_ro_ir is not None and ckpt_buf_ro_ir is not None
                        is_int_seg = arith.cmpi(arith.CmpIPredicate.sge, ckpt_slot, c0_i32)
                        ch_want = [0, *range(1, 1 + cdim)]
                        if has_normal_grad:
                            ch_want.extend(range(1 + cdim, 4 + cdim))
                        if distloss:
                            ch_want.append(1 + cdim + (3 if ckpt_has_nor else 0))
                        wx_s = arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8))
                        wy_s = arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 8))
                        lx_loc = arith.addi(wx_s, arith.andi(lane, arith.constant(i32, 7)))
                        ly0_loc = arith.addi(
                            wy_s, arith.shli(arith.shrui(lane, arith.constant(i32, 3)), c1_i32)
                        )
                        lpix0 = arith.ori(arith.shli(ly0_loc, arith.constant(i32, 4)), lx_loc)
                        lpix1 = arith.addi(lpix0, arith.constant(i32, 16))
                        p_in_cnt = 2 + (3 if distloss else 0)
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
                                li = 1 + cdim
                                ck_nor = loaded[li : li + 3] if has_normal_grad else []
                                if has_normal_grad:
                                    li += 3
                                ck_dist = loaded[li] if distloss else c0_f32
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
                                ib_s = c0_f32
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
                                    ib_s = math_d.fma(
                                        arith.subf(out_c, ck_acc[c]), pix_vrs[p][c], ib_s
                                    )
                                if has_normal_grad:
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
                                        ib_s = math_d.fma(
                                            arith.subf(on_j, ck_nor[j]), pix_vns[p][j], ib_s
                                        )
                                idl: list[ir.Value] = []
                                if distloss:
                                    assert out_dist_ro_ir is not None
                                    isw = arith.subf(ck_t, pix_tfs[p])
                                    pwz = ck_acc[cdim - 1]
                                    iswz = arith.subf(pix_awz[p], pwz)
                                    pw = arith.subf(c1_f32, ck_t)
                                    cross = arith.subf(arith.mulf(pw, iswz), arith.mulf(pwz, isw))
                                    od = memref_d.load(out_dist_ro_ir, [pix_p])
                                    ibd = arith.mulf(
                                        c2_f32, arith.subf(arith.subf(od, ck_dist), cross)
                                    )
                                    idl = [isw, iswz, ibd]
                                scf.yield_([ck_t, ib_s, *idl])
                            with ir.InsertionPoint(if_cp.else_block):
                                scf.yield_([pix_tfs[p], *([c0_f32] * (p_in_cnt - 1))])
                            p_res.append(list(if_cp.results))
                        init_floats: list[ir.Value] = [
                            p_res[0][0],
                            p_res[1][0],
                            p_res[0][1],
                            p_res[1][1],
                        ]
                        if distloss:
                            init_floats.extend(
                                [
                                    p_res[0][2],
                                    p_res[1][2],
                                    p_res[0][3],
                                    p_res[1][3],
                                    p_res[0][4],
                                    p_res[1][4],
                                ]
                            )
                    else:
                        init_floats = [pix_tfs[0], pix_tfs[1], *([c0_f32] * (st_f_cnt - 2))]
                    if use_aos:
                        iter_types = [i32, i32, *([f32] * st_f_cnt)]
                        init_vals = [seg_top, c0_i32, *init_floats]
                    else:
                        iter_types = [i32, *([f32] * st_f_cnt)]
                        init_vals = [seg_top, *init_floats]
                    w_loop = scf.WhileOp(iter_types, init_vals)
                    w_before = w_loop.before.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_before):
                        seg_lo_b = (
                            _ptx_ld_shared_i32(b_smem, off_wmax + 5 * 4) if use_split else c0_i32
                        )
                        scf.condition(
                            arith.cmpi(arith.CmpIPredicate.sge, w_before.arguments[0], seg_lo_b),
                            list(w_before.arguments),
                        )
                    w_after = w_loop.after.blocks.append(*iter_types)
                    with ir.InsertionPoint(w_after):
                        base_step = w_after.arguments[0]
                        cur_buf = w_after.arguments[1] if use_aos else c0_i32
                        w_floats = list(w_after.arguments[2 if use_aos else 1 :])
                        seg_lo_w = (
                            _ptx_ld_shared_i32(b_smem, off_wmax + 5 * 4) if use_split else c0_i32
                        )

                        # 1. Stage prefetch: single _compute_cof_chunk call site at loop top
                        # (avoids LLVM tail-merging a pre-loop and end-of-loop copy across
                        # bar.sync), overlapping Warp 0 cofactors with previous flush's Warps 1..3.
                        if use_aos:
                            _compute_cof_chunk(cur_buf)
                            gpu_d.barrier()
                            next_step_0 = arith.subi(base_step, c32_i32)
                            if_issue = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.sge, next_step_0, seg_lo_w)
                            )
                            with ir.InsertionPoint(if_issue.then_block):
                                _issue_rev_aos_chunk(arith.subi(c1_i32, cur_buf), next_step_0)
                                scf.yield_([])
                        else:
                            assert (
                                b_attr is not None
                                and m2d_ir is not None
                                and rt_ir is not None
                                and col_ir is not None
                                and opa_ir is not None
                                and nor_ir is not None
                            )
                            start_w = _ptx_ld_shared_i32(b_smem, off_wmax + 4 * 4)
                            p_step = arith.subi(base_step, lane)
                            g_pos = arith.addi(start_w, p_step)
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
                            sa_lane = _smem_addr_u32(b_attr, lane)

                            def _store_attr(row: int, val: ir.Value) -> None:
                                _ptx_st_shared_f32(val, sa_lane, row * chunk_sz * 4)

                            if_w0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c0_i32))
                            with ir.InsertionPoint(if_w0.then_block):
                                _ptx_st_shared_i32(p_gid, _smem_addr_u32(b_smem, lane), off_idx)
                                if_ld0 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                                with ir.InsertionPoint(if_ld0.then_block):
                                    g9 = arith.muli(p_gid_idx, arith.constant(idx_ty, 9))
                                    scf.yield_(
                                        [
                                            memref_d.load(
                                                rt_ir,
                                                [
                                                    g9
                                                    if j == 0
                                                    else arith.addi(g9, arith.constant(idx_ty, j))
                                                ],
                                            )
                                            for j in range(5)
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld0.else_block):
                                    scf.yield_([c0_f32] * 5)
                                for j in range(5):
                                    _store_attr(j, if_ld0.results[j])
                                scf.yield_([])

                            if_w1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, warp, c1_i32))
                            with ir.InsertionPoint(if_w1.then_block):
                                if_ld1 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                                with ir.InsertionPoint(if_ld1.then_block):
                                    g9 = arith.muli(p_gid_idx, arith.constant(idx_ty, 9))
                                    lds1 = [
                                        memref_d.load(
                                            rt_ir, [arith.addi(g9, arith.constant(idx_ty, j))]
                                        )
                                        for j in range(5, 9)
                                    ]
                                    lds1.append(memref_d.load(opa_ir, [p_gid_idx]))
                                    scf.yield_(lds1)
                                with ir.InsertionPoint(if_ld1.else_block):
                                    scf.yield_([c0_f32] * 5)
                                for j, m_i in enumerate(range(5, 9)):
                                    _store_attr(m_i, if_ld1.results[j])
                                _store_attr(11, if_ld1.results[4])
                                scf.yield_([])

                            if_w2 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 2))
                            )
                            with ir.InsertionPoint(if_w2.then_block):
                                if_ld2 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                                with ir.InsertionPoint(if_ld2.then_block):
                                    g2 = arith.muli(p_gid_idx, arith.constant(idx_ty, 2))
                                    g3 = arith.muli(p_gid_idx, arith.constant(idx_ty, 3))
                                    scf.yield_(
                                        [
                                            memref_d.load(m2d_ir, [g2]),
                                            memref_d.load(
                                                m2d_ir, [arith.addi(g2, arith.constant(idx_ty, 1))]
                                            ),
                                            memref_d.load(nor_ir, [g3]),
                                            memref_d.load(
                                                nor_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                            ),
                                            memref_d.load(
                                                nor_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                            ),
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld2.else_block):
                                    scf.yield_([c0_f32] * 5)
                                _store_attr(9, if_ld2.results[0])
                                _store_attr(10, if_ld2.results[1])
                                _store_attr(12, if_ld2.results[2])
                                _store_attr(13, if_ld2.results[3])
                                _store_attr(14, if_ld2.results[4])
                                scf.yield_([])

                            if_w3 = scf.IfOp(
                                arith.cmpi(arith.CmpIPredicate.eq, warp, arith.constant(i32, 3))
                            )
                            with ir.InsertionPoint(if_w3.then_block):
                                if_ld3 = scf.IfOp(p_gid_ok, [f32] * cdim, has_else=True)
                                with ir.InsertionPoint(if_ld3.then_block):
                                    gc_b = (
                                        p_gid_idx
                                        if cdim == 1
                                        else arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
                                    )
                                    scf.yield_(
                                        [
                                            memref_d.load(
                                                col_ir,
                                                [
                                                    gc_b
                                                    if c == 0
                                                    else arith.addi(gc_b, arith.constant(idx_ty, c))
                                                ],
                                            )
                                            for c in range(cdim)
                                        ]
                                    )
                                with ir.InsertionPoint(if_ld3.else_block):
                                    scf.yield_([c0_f32] * cdim)
                                for c in range(cdim):
                                    _store_attr(15 + c, if_ld3.results[c])
                                scf.yield_([])

                            gpu_d.barrier()
                            _compute_cof_chunk(c0_i32)
                            gpu_d.barrier()

                        # 2. Inner reverse loop using single-buffered SMEM cofactors + safe ctz bit-iteration
                        in_tys = [f32] * st_f_cnt
                        warp_max_w = _ptx_ld_shared_i32(_smem_addr_u32(b_smem, warp), off_wmax)
                        chunk_low = arith.maxsi(
                            arith.subi(base_step, arith.constant(i32, chunk_sz - 1)), seg_lo_w
                        )
                        if_active_w = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.sle, chunk_low, warp_max_w),
                            in_tys,
                            has_else=True,
                        )
                        with ir.InsertionPoint(if_active_w.then_block):
                            # Hoist current AoS buffer base so k_loop indexes k_i32 directly.
                            cur_off_k = arith.muli(cur_buf, c32_i32) if use_aos else c0_i32
                            b_aos_c = (
                                _smem_addr_u32(
                                    b_aos,
                                    arith.muli(cur_off_k, arith.constant(i32, aos_stride)),
                                )
                                if use_aos
                                else None
                            )
                            slot_l = arith.addi(cur_off_k, lane) if use_aos else lane
                            g_l = _ptx_ld_shared_i32(_smem_addr_u32(b_smem, slot_l), off_idx)
                            step_l = arith.subi(base_step, lane)
                            in_rng_l = arith.andi(
                                arith.andi(
                                    arith.cmpi(arith.CmpIPredicate.sge, step_l, seg_lo_w),
                                    arith.cmpi(arith.CmpIPredicate.sle, step_l, warp_max_w),
                                ),
                                arith.cmpi(arith.CmpIPredicate.sge, g_l, c0_i32),
                            )
                            if _CULL_2DGS:
                                if_cull_l = scf.IfOp(in_rng_l, [i1], has_else=True)
                                with ir.InsertionPoint(if_cull_l.then_block):
                                    cb_l = _smem_addr_u32(
                                        b_smem, arith.muli(lane, arith.constant(i32, cof_stride))
                                    )
                                    if use_aos:
                                        assert b_aos_c is not None
                                        sb_l = _smem_addr_u32(
                                            b_aos_c,
                                            arith.muli(lane, arith.constant(i32, aos_stride)),
                                        )
                                        mop_l = list(_ptx_ld_shared_v4_f32(sb_l, 32)[1:4])
                                    else:
                                        assert b_attr is not None
                                        sa_l = _smem_addr_u32(b_attr, lane)
                                        mop_l = [
                                            _ptx_ld_shared_f32(sa_l, r * chunk_sz * 4)
                                            for r in (9, 10, 11)
                                        ]
                                    c22_l, s2_hi_l = _ptx_ld_shared_v2_f32(cb_l, off_cof + 32)
                                    wx_c = arith.muli(
                                        arith.andi(warp, c1_i32), arith.constant(i32, 8)
                                    )
                                    wy_c = arith.muli(
                                        arith.shrui(warp, c1_i32), arith.constant(i32, 8)
                                    )
                                    w_cx_l = arith.sitofp(
                                        f32,
                                        arith.addi(
                                            arith.addi(
                                                _ptx_ld_shared_i32(b_smem, off_wmax + 6 * 4), wx_c
                                            ),
                                            arith.constant(i32, 4),
                                        ),
                                    )
                                    w_cy_l = arith.sitofp(
                                        f32,
                                        arith.addi(
                                            arith.addi(
                                                _ptx_ld_shared_i32(b_smem, off_wmax + 7 * 4), wy_c
                                            ),
                                            arith.constant(i32, 4),
                                        ),
                                    )
                                    scf.yield_(
                                        [
                                            _mlir_2dgs_reaches_rect(
                                                [
                                                    *_ptx_ld_shared_v4_f32(cb_l, off_cof),
                                                    *_ptx_ld_shared_v4_f32(cb_l, off_cof + 16),
                                                    c22_l,
                                                ],
                                                *mop_l,
                                                w_cx_l,
                                                w_cy_l,
                                                3.5,
                                                3.5,
                                                s2_hi=s2_hi_l,
                                            )
                                        ]
                                    )
                                with ir.InsertionPoint(if_cull_l.else_block):
                                    scf.yield_([c0_i1])
                                rem0 = _ptx_vote_ballot(if_cull_l.results[0])
                            else:
                                rem0 = _ptx_vote_ballot(in_rng_l)
                            k_tys = [i32, i32, *in_tys]
                            k_loop = scf.WhileOp(k_tys, [rem0, c0_i32, *w_floats])
                            k_before = k_loop.before.blocks.append(*k_tys)
                            with ir.InsertionPoint(k_before):
                                scf.condition(
                                    arith.cmpi(
                                        arith.CmpIPredicate.ne, k_before.arguments[0], c0_i32
                                    ),
                                    list(k_before.arguments),
                                )
                            k_after = k_loop.after.blocks.append(*k_tys)
                            with ir.InsertionPoint(k_after):
                                rem_v = k_after.arguments[0]
                                w_hm = k_after.arguments[1]
                                k_st = list(k_after.arguments[2:])
                                bit_k = arith.andi(rem_v, arith.subi(c0_i32, rem_v))
                                k_i32 = _ptx_clz(_ptx_brev(rem_v))
                                next_rem = arith.andi(rem_v, arith.subi(rem_v, c1_i32))
                                step_k = arith.subi(base_step, k_i32)
                                # Factored per-lane outputs:
                                # [any_p, any_u3d, *state, g_mx, g_my, g_opa,
                                #  *(abs_dx2d, abs_dy2d), v_z0(3), v_z1(3), fac0, fac1, *(dz_acc)]
                                n_fac_f = 11 + (2 if absgrad else 0) + (1 if distloss else 0)
                                pair_tys = [i1, i1, *in_tys, *([f32] * n_fac_f)]
                                my_pmax = arith.maxsi(pix_lasts[0], pix_lasts[1])
                                if_pair = scf.IfOp(
                                    arith.cmpi(arith.CmpIPredicate.sle, step_k, my_pmax),
                                    pair_tys,
                                    has_else=True,
                                )
                                with ir.InsertionPoint(if_pair.then_block):
                                    if use_aos:
                                        assert b_aos_c is not None
                                        sb_k = _smem_addr_u32(
                                            b_aos_c,
                                            arith.muli(k_i32, arith.constant(i32, aos_stride)),
                                        )

                                        def _ld_attr(row: int) -> ir.Value:
                                            return _ptx_ld_shared_f32(sb_k, row * 4)
                                    else:
                                        assert b_attr is not None
                                        sa_k = _smem_addr_u32(b_attr, k_i32)

                                        def _ld_attr(row: int) -> ir.Value:
                                            return _ptx_ld_shared_f32(sa_k, row * chunk_sz * 4)

                                    t_pair = [k_st[0], k_st[1]]
                                    bs_pair = [k_st[2], k_st[3]]
                                    if distloss:
                                        sw_pair = [k_st[4], k_st[5]]
                                        swz_pair = [k_st[6], k_st[7]]
                                        bd_pair = [k_st[8], k_st[9]]
                                    else:
                                        sw_pair = [c0_f32, c0_f32]
                                        swz_pair = [c0_f32, c0_f32]
                                        bd_pair = [c0_f32, c0_f32]

                                    if use_aos:
                                        _, mx, my, op = _ptx_ld_shared_v4_f32(sb_k, 32)
                                    else:
                                        mx, my, op = _ld_attr(9), _ld_attr(10), _ld_attr(11)
                                    dx = arith.subf(mx, px_f)
                                    dx2 = arith.mulf(dx, dx)
                                    dy0 = arith.subf(my, py0_f)

                                    cb_k = _smem_addr_u32(
                                        b_smem, arith.muli(k_i32, arith.constant(i32, cof_stride))
                                    )
                                    neg_dy0 = arith.negf(dy0)
                                    c00, c01, c02, c10 = _ptx_ld_shared_v4_f32(cb_k, off_cof)
                                    c11, c12, c20, c21 = _ptx_ld_shared_v4_f32(cb_k, off_cof + 16)
                                    c22 = _ptx_ld_shared_f32(cb_k, off_cof + 32)
                                    zx0 = math_d.fma(dx, c10, math_d.fma(neg_dy0, c20, c00))
                                    zy0 = math_d.fma(dx, c11, math_d.fma(neg_dy0, c21, c01))
                                    zz0 = math_d.fma(dx, c12, math_d.fma(neg_dy0, c22, c02))
                                    z_ps = (
                                        (zx0, zy0, zz0),
                                        (
                                            arith.addf(zx0, c20),
                                            arith.addf(zy0, c21),
                                            arith.addf(zz0, c22),
                                        ),
                                    )

                                    n_pfac = 7 + (1 if distloss else 0)
                                    pix_state_tys = [
                                        i1,
                                        i1,
                                        f32,
                                        f32,
                                        *([f32] * ((3 if distloss else 0) + n_pfac)),
                                    ]

                                    any_p = c0_i1
                                    any_u3d = c0_i1
                                    g_mx_acc = c0_f32
                                    g_my_acc = c0_f32
                                    g_op_acc = c0_f32
                                    abs_dx2d = c0_f32
                                    abs_dy2d = c0_f32
                                    dz_acc = c0_f32
                                    v_zs: list[list[ir.Value]] = []
                                    facs: list[ir.Value] = []

                                    for p in range(2):
                                        cur_t = t_pair[p]
                                        cur_bs = bs_pair[p]
                                        cur_sw, cur_swz, cur_bd = (
                                            sw_pair[p],
                                            swz_pair[p],
                                            bd_pair[p],
                                        )
                                        zx, zy, zz = z_ps[p]
                                        dy = dy0 if p == 0 else arith.subf(dy0, c1_f32)
                                        zz_ok = arith.cmpf(
                                            arith.CmpFPredicate.OGT, _ptx_abs(zz), c_zz_eps
                                        )
                                        inv_zz = _ptx_rcp_approx(arith.select(zz_ok, zz, c1_f32))
                                        u = arith.mulf(zx, inv_zz)
                                        v = arith.mulf(zy, inv_zz)
                                        gw_3d = math_d.fma(u, u, arith.mulf(v, v))
                                        gw_2d = arith.mulf(c_flt_inv2, math_d.fma(dy, dy, dx2))
                                        use_3d = arith.cmpf(arith.CmpFPredicate.OLE, gw_3d, gw_2d)
                                        gw_sel = arith.select(use_3d, gw_3d, gw_2d)
                                        vis = _ptx_ex2_approx(arith.mulf(c_neg_half_log2e, gw_sel))
                                        raw_a = arith.mulf(op, vis)
                                        alpha = arith.minnumf(raw_a, c_max_alpha)
                                        hit_p = arith.andi(
                                            arith.andi(
                                                arith.cmpi(
                                                    arith.CmpIPredicate.sle,
                                                    step_k,
                                                    pix_lasts[p],
                                                ),
                                                zz_ok,
                                            ),
                                            arith.andi(
                                                arith.cmpf(arith.CmpFPredicate.OGE, gw_sel, c0_f32),
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGE, alpha, c_alpha_thr
                                                ),
                                            ),
                                        )
                                        if_hit = scf.IfOp(hit_p, pix_state_tys, has_else=True)
                                        with ir.InsertionPoint(if_hit.then_block):
                                            one_m_a = arith.subf(c1_f32, alpha)
                                            denom = arith.maxnumf(c_min_oma, one_m_a)
                                            ra = _ptx_rcp_approx(denom)
                                            t_b = arith.mulf(cur_t, ra)
                                            fac = arith.mulf(alpha, t_b)
                                            if use_aos:
                                                n0_v, n1_v, n2_v, c0_v = _ptx_ld_shared_v4_f32(
                                                    sb_k, 48
                                                )
                                                if cdim == 1:
                                                    col_vals = [c0_v]
                                                else:
                                                    c1_v, c2_v, c3_v, _ = _ptx_ld_shared_v4_f32(
                                                        sb_k, 64
                                                    )
                                                    col_vals = [c0_v, c1_v, c2_v, c3_v][:cdim]
                                                nor_vals = (n0_v, n1_v, n2_v)
                                            else:
                                                col_vals = [_ld_attr(15 + c) for c in range(cdim)]
                                                nor_vals = (
                                                    (_ld_attr(12), _ld_attr(13), _ld_attr(14))
                                                    if has_normal_grad
                                                    else ()
                                                )
                                            d_dot = c0_f32
                                            for c in range(cdim):
                                                d_dot = math_d.fma(
                                                    col_vals[c], pix_vrs[p][c], d_dot
                                                )
                                            if has_normal_grad:
                                                for j in range(3):
                                                    d_dot = math_d.fma(
                                                        nor_vals[j], pix_vns[p][j], d_dot
                                                    )
                                            z_g = col_vals[cdim - 1] if distloss else c0_f32
                                            va_base = (
                                                arith.mulf(arith.subf(_get_tfva(p), cur_bs), ra)
                                                if need_tf_vabg
                                                else arith.negf(arith.mulf(cur_bs, ra))
                                            )
                                            va_t = math_d.fma(t_b, d_dot, va_base)
                                            bs_new = math_d.fma(d_dot, fac, cur_bs)

                                            if distloss:
                                                awz_p = pix_awz[p]
                                                vd_p = pix_vd[p]
                                                pref_w = arith.subf(c1_f32, t_b)
                                                pref_wz = arith.subf(
                                                    arith.subf(awz_p, cur_swz),
                                                    arith.mulf(fac, z_g),
                                                )
                                                dD_dw = arith.mulf(
                                                    c2_f32,
                                                    arith.subf(
                                                        arith.addf(
                                                            arith.subf(
                                                                arith.mulf(z_g, pref_w),
                                                                pref_wz,
                                                            ),
                                                            cur_swz,
                                                        ),
                                                        arith.mulf(z_g, cur_sw),
                                                    ),
                                                )
                                                dD_dz = arith.mulf(
                                                    c2_f32,
                                                    arith.mulf(fac, arith.subf(pref_w, cur_sw)),
                                                )
                                                va_t = math_d.fma(
                                                    vd_p,
                                                    arith.subf(
                                                        arith.mulf(t_b, dD_dw),
                                                        arith.mulf(ra, cur_bd),
                                                    ),
                                                    va_t,
                                                )
                                                dz_out = [arith.mulf(vd_p, dD_dz)]
                                                dl_new = [
                                                    arith.addf(cur_sw, fac),
                                                    math_d.fma(fac, z_g, cur_swz),
                                                    math_d.fma(fac, dD_dw, cur_bd),
                                                ]
                                            else:
                                                dz_out = []
                                                dl_new = []

                                            unclamped = arith.cmpf(
                                                arith.CmpFPredicate.OLE, raw_a, c_max_alpha
                                            )
                                            va_m = arith.select(unclamped, va_t, c0_f32)
                                            gop_p = arith.mulf(vis, va_m)
                                            v_sigma = arith.negf(arith.mulf(raw_a, va_m))
                                            u3d_p = arith.andi(unclamped, use_3d)
                                            if_u3d = scf.IfOp(u3d_p, [f32] * 5, has_else=True)
                                            with ir.InsertionPoint(if_u3d.then_block):
                                                v_u = arith.mulf(v_sigma, u)
                                                v_v = arith.mulf(v_sigma, v)
                                                scf.yield_(
                                                    [
                                                        c0_f32,
                                                        c0_f32,
                                                        arith.mulf(v_u, inv_zz),
                                                        arith.mulf(v_v, inv_zz),
                                                        arith.mulf(
                                                            arith.negf(
                                                                math_d.fma(
                                                                    v_u, u, arith.mulf(v_v, v)
                                                                )
                                                            ),
                                                            inv_zz,
                                                        ),
                                                    ]
                                                )
                                            with ir.InsertionPoint(if_u3d.else_block):
                                                vs_flt = arith.mulf(v_sigma, c_flt_inv2)
                                                scf.yield_(
                                                    [
                                                        arith.mulf(vs_flt, dx),
                                                        arith.mulf(vs_flt, dy),
                                                        c0_f32,
                                                        c0_f32,
                                                        c0_f32,
                                                    ]
                                                )
                                            u3r = list(if_u3d.results)
                                            scf.yield_(
                                                [
                                                    c1_i1,
                                                    u3d_p,
                                                    t_b,
                                                    bs_new,
                                                    *dl_new,
                                                    u3r[0],
                                                    u3r[1],
                                                    gop_p,
                                                    u3r[2],
                                                    u3r[3],
                                                    u3r[4],
                                                    fac,
                                                    *dz_out,
                                                ]
                                            )
                                        with ir.InsertionPoint(if_hit.else_block):
                                            dl_v = [cur_sw, cur_swz, cur_bd] if distloss else []
                                            scf.yield_(
                                                [
                                                    c0_i1,
                                                    c0_i1,
                                                    cur_t,
                                                    cur_bs,
                                                    *dl_v,
                                                    *([c0_f32] * n_pfac),
                                                ]
                                            )
                                        pr = list(if_hit.results)
                                        any_p = pr[0] if p == 0 else arith.ori(any_p, pr[0])
                                        any_u3d = pr[1] if p == 0 else arith.ori(any_u3d, pr[1])
                                        t_pair[p] = pr[2]
                                        bs_pair[p] = pr[3]
                                        ri_p = 4
                                        if distloss:
                                            sw_pair[p] = pr[ri_p]
                                            swz_pair[p] = pr[ri_p + 1]
                                            bd_pair[p] = pr[ri_p + 2]
                                            ri_p += 3
                                        pmx_r, pmy_r, gop_r = pr[ri_p], pr[ri_p + 1], pr[ri_p + 2]
                                        g_mx_acc = pmx_r if p == 0 else arith.addf(g_mx_acc, pmx_r)
                                        g_my_acc = pmy_r if p == 0 else arith.addf(g_my_acc, pmy_r)
                                        g_op_acc = gop_r if p == 0 else arith.addf(g_op_acc, gop_r)
                                        if absgrad:
                                            ax_r = _ptx_abs(pmx_r)
                                            ay_r = _ptx_abs(pmy_r)
                                            abs_dx2d = (
                                                ax_r if p == 0 else arith.addf(abs_dx2d, ax_r)
                                            )
                                            abs_dy2d = (
                                                ay_r if p == 0 else arith.addf(abs_dy2d, ay_r)
                                            )
                                        v_zs.append(pr[ri_p + 3 : ri_p + 6])
                                        facs.append(pr[ri_p + 6])
                                        if distloss:
                                            dz_r = pr[ri_p + 7]
                                            dz_acc = dz_r if p == 0 else arith.addf(dz_acc, dz_r)

                                    dl_out = (
                                        [
                                            sw_pair[0],
                                            sw_pair[1],
                                            swz_pair[0],
                                            swz_pair[1],
                                            bd_pair[0],
                                            bd_pair[1],
                                        ]
                                        if distloss
                                        else []
                                    )
                                    scf.yield_(
                                        [
                                            any_p,
                                            any_u3d,
                                            t_pair[0],
                                            t_pair[1],
                                            bs_pair[0],
                                            bs_pair[1],
                                            *dl_out,
                                            g_mx_acc,
                                            g_my_acc,
                                            g_op_acc,
                                            *([abs_dx2d, abs_dy2d] if absgrad else []),
                                            *v_zs[0],
                                            *v_zs[1],
                                            facs[0],
                                            facs[1],
                                            *([dz_acc] if distloss else []),
                                        ]
                                    )
                                with ir.InsertionPoint(if_pair.else_block):
                                    scf.yield_([c0_i1, c0_i1, *k_st, *([c0_f32] * n_fac_f)])

                                p_out = list(if_pair.results)
                                any_p_w = p_out[0]
                                any_u3d_w = p_out[1]
                                k_st_out = p_out[2 : 2 + st_f_cnt]
                                f_off = 2 + st_f_cnt
                                g_mx_w, g_my_w, g_op_w = (
                                    p_out[f_off],
                                    p_out[f_off + 1],
                                    p_out[f_off + 2],
                                )
                                f_off += 3
                                if absgrad:
                                    abs_dx_w, abs_dy_w = p_out[f_off], p_out[f_off + 1]
                                    f_off += 2
                                else:
                                    abs_dx_w = abs_dy_w = c0_f32
                                vz0_w = p_out[f_off : f_off + 3]
                                vz1_w = p_out[f_off + 3 : f_off + 6]
                                fac0_w, fac1_w = p_out[f_off + 6], p_out[f_off + 7]
                                dz_w = p_out[f_off + 8] if distloss else c0_f32

                                warp_any = _ptx_vote_any(any_p_w)
                                if_wh = scf.IfOp(warp_any)
                                with ir.InsertionPoint(if_wh.then_block):
                                    wk_i32 = arith.addi(
                                        arith.muli(warp, arith.constant(i32, chunk_sz)), k_i32
                                    )
                                    row_u32 = _smem_addr_u32(
                                        b_smem,
                                        arith.muli(wk_i32, arith.constant(i32, grad_stride)),
                                        2,
                                    )

                                    def _reduce_store_group(
                                        vals_g: list[ir.Value], g_off: int
                                    ) -> None:
                                        final_v, shift_out = _mlir_butterfly_warp_sums(vals_g, lane)
                                        f_local = arith.shrui(lane, arith.constant(i32, shift_out))
                                        low_m = arith.constant(i32, (1 << shift_out) - 1)
                                        do_st = arith.andi(
                                            arith.cmpi(
                                                arith.CmpIPredicate.eq,
                                                arith.andi(lane, low_m),
                                                c0_i32,
                                            ),
                                            arith.cmpi(
                                                arith.CmpIPredicate.slt,
                                                f_local,
                                                arith.constant(i32, len(vals_g)),
                                            ),
                                        )
                                        if_st = scf.IfOp(do_st)
                                        with ir.InsertionPoint(if_st.then_block):
                                            _ptx_st_shared_f32(
                                                final_v,
                                                _smem_addr_u32(row_u32, f_local, 2),
                                                byte_off=off_grad + g_off * 4,
                                            )
                                            scf.yield_([])

                                    # Group 1: compute 3D ray_transform (+ absgrad den) ONCE inside warp_any.
                                    n_rt_res = 9 if defer_den else 11
                                    if_3d = scf.IfOp(any_u3d_w, [f32] * n_rt_res, has_else=True)
                                    with ir.InsertionPoint(if_3d.then_block):
                                        if use_aos:
                                            assert b_aos_c is not None
                                            sb_r = _smem_addr_u32(
                                                b_aos_c,
                                                arith.muli(k_i32, arith.constant(i32, aos_stride)),
                                            )
                                            m11, m12, m20, m21 = _ptx_ld_shared_v4_f32(sb_r, 16)
                                            m10 = _ptx_ld_shared_f32(sb_r, 12)
                                            m22 = _ptx_ld_shared_f32(sb_r, 32)
                                        else:
                                            assert b_attr is not None
                                            sa_r = _smem_addr_u32(b_attr, k_i32)

                                            def _ld_m(row: int) -> ir.Value:
                                                return _ptx_ld_shared_f32(sa_r, row * chunk_sz * 4)

                                            m10, m11, m12 = _ld_m(3), _ld_m(4), _ld_m(5)
                                            m20, m21, m22 = _ld_m(6), _ld_m(7), _ld_m(8)

                                        hv0_0 = math_d.fma(py0_f, m20, arith.negf(m10))
                                        hv1_0 = math_d.fma(py0_f, m21, arith.negf(m11))
                                        hv2_0 = math_d.fma(py0_f, m22, arith.negf(m12))
                                        if absgrad:
                                            vhu0_0 = math_d.fma(
                                                hv1_0,
                                                vz0_w[2],
                                                arith.negf(arith.mulf(hv2_0, vz0_w[1])),
                                            )
                                            vhu1_0 = math_d.fma(
                                                hv2_0,
                                                vz0_w[0],
                                                arith.negf(arith.mulf(hv0_0, vz0_w[2])),
                                            )
                                            vhu2_0 = math_d.fma(
                                                hv0_0,
                                                vz0_w[1],
                                                arith.negf(arith.mulf(hv1_0, vz0_w[0])),
                                            )
                                            hv0_1 = arith.addf(hv0_0, m20)
                                            hv1_1 = arith.addf(hv1_0, m21)
                                            hv2_1 = arith.addf(hv2_0, m22)
                                            vhu0_1 = math_d.fma(
                                                hv1_1,
                                                vz1_w[2],
                                                arith.negf(arith.mulf(hv2_1, vz1_w[1])),
                                            )
                                            vhu1_1 = math_d.fma(
                                                hv2_1,
                                                vz1_w[0],
                                                arith.negf(arith.mulf(hv0_1, vz1_w[2])),
                                            )
                                            vhu2_1 = math_d.fma(
                                                hv0_1,
                                                vz1_w[1],
                                                arith.negf(arith.mulf(hv1_1, vz1_w[0])),
                                            )
                                            vpx0 = math_d.fma(
                                                vhu2_0,
                                                m22,
                                                math_d.fma(vhu0_0, m20, arith.mulf(vhu1_0, m21)),
                                            )
                                            vpx1 = math_d.fma(
                                                vhu2_1,
                                                m22,
                                                math_d.fma(vhu0_1, m20, arith.mulf(vhu1_1, m21)),
                                            )
                                            adx_3d = arith.addf(_ptx_abs(vpx0), _ptx_abs(vpx1))
                                            vhu0_s = arith.addf(vhu0_0, vhu0_1)
                                            vhu1_s = arith.addf(vhu1_0, vhu1_1)
                                            vhu2_s = arith.addf(vhu2_0, vhu2_1)
                                            if use_aos:
                                                m00_k, m01_k, m02_k, _ = _ptx_ld_shared_v4_f32(
                                                    sb_r, 0
                                                )
                                            else:
                                                m00_k, m01_k, m02_k = (
                                                    _ld_m(0),
                                                    _ld_m(1),
                                                    _ld_m(2),
                                                )
                                            hu0 = math_d.fma(px_f, m20, arith.negf(m00_k))
                                            hu1 = math_d.fma(px_f, m21, arith.negf(m01_k))
                                            hu2 = math_d.fma(px_f, m22, arith.negf(m02_k))
                                            vhv0_0 = math_d.fma(
                                                vz0_w[1], hu2, arith.negf(arith.mulf(vz0_w[2], hu1))
                                            )
                                            vhv1_0 = math_d.fma(
                                                vz0_w[2], hu0, arith.negf(arith.mulf(vz0_w[0], hu2))
                                            )
                                            vhv2_0 = math_d.fma(
                                                vz0_w[0], hu1, arith.negf(arith.mulf(vz0_w[1], hu0))
                                            )
                                            vhv0_1 = math_d.fma(
                                                vz1_w[1], hu2, arith.negf(arith.mulf(vz1_w[2], hu1))
                                            )
                                            vhv1_1 = math_d.fma(
                                                vz1_w[2], hu0, arith.negf(arith.mulf(vz1_w[0], hu2))
                                            )
                                            vhv2_1 = math_d.fma(
                                                vz1_w[0], hu1, arith.negf(arith.mulf(vz1_w[1], hu0))
                                            )
                                            vpy0 = math_d.fma(
                                                vhv2_0,
                                                m22,
                                                math_d.fma(vhv0_0, m20, arith.mulf(vhv1_0, m21)),
                                            )
                                            vpy1 = math_d.fma(
                                                vhv2_1,
                                                m22,
                                                math_d.fma(vhv0_1, m20, arith.mulf(vhv1_1, m21)),
                                            )
                                            ady_3d = arith.addf(_ptx_abs(vpy0), _ptx_abs(vpy1))
                                            vhv0_s = arith.addf(vhv0_0, vhv0_1)
                                            vhv1_s = arith.addf(vhv1_0, vhv1_1)
                                            vhv2_s = arith.addf(vhv2_0, vhv2_1)
                                            d_abs_out = [adx_3d, ady_3d]
                                        else:
                                            # Sequence hv -> v_hu_s first so hv0..2 die before hu,
                                            # then compute each (vhv_s, vhv_1, grt[6+j]) sequentially
                                            # so vhv_1 dies immediately (-5 peak regs!).
                                            vzx_s = arith.addf(vz0_w[0], vz1_w[0])
                                            vzy_s = arith.addf(vz0_w[1], vz1_w[1])
                                            vzz_s = arith.addf(vz0_w[2], vz1_w[2])
                                            vhu0_s = math_d.fma(
                                                hv1_0,
                                                vzz_s,
                                                math_d.fma(
                                                    arith.negf(hv2_0),
                                                    vzy_s,
                                                    math_d.fma(
                                                        m21,
                                                        vz1_w[2],
                                                        arith.negf(arith.mulf(m22, vz1_w[1])),
                                                    ),
                                                ),
                                            )
                                            vhu1_s = math_d.fma(
                                                hv2_0,
                                                vzx_s,
                                                math_d.fma(
                                                    arith.negf(hv0_0),
                                                    vzz_s,
                                                    math_d.fma(
                                                        m22,
                                                        vz1_w[0],
                                                        arith.negf(arith.mulf(m20, vz1_w[2])),
                                                    ),
                                                ),
                                            )
                                            vhu2_s = math_d.fma(
                                                hv0_0,
                                                vzy_s,
                                                math_d.fma(
                                                    arith.negf(hv1_0),
                                                    vzx_s,
                                                    math_d.fma(
                                                        m20,
                                                        vz1_w[1],
                                                        arith.negf(arith.mulf(m21, vz1_w[0])),
                                                    ),
                                                ),
                                            )
                                            if use_aos:
                                                m00_k, m01_k, m02_k, _ = _ptx_ld_shared_v4_f32(
                                                    sb_r, 0
                                                )
                                            else:
                                                m00_k, m01_k, m02_k = (
                                                    _ld_m(0),
                                                    _ld_m(1),
                                                    _ld_m(2),
                                                )
                                            hu0 = math_d.fma(px_f, m20, arith.negf(m00_k))
                                            hu1 = math_d.fma(px_f, m21, arith.negf(m01_k))
                                            hu2 = math_d.fma(px_f, m22, arith.negf(m02_k))
                                            vhv0_s = math_d.fma(
                                                vzy_s, hu2, arith.negf(arith.mulf(vzz_s, hu1))
                                            )
                                            grt6 = math_d.fma(
                                                px_f,
                                                vhu0_s,
                                                math_d.fma(
                                                    py0_f,
                                                    vhv0_s,
                                                    math_d.fma(
                                                        vz1_w[1],
                                                        hu2,
                                                        arith.negf(arith.mulf(vz1_w[2], hu1)),
                                                    ),
                                                ),
                                            )
                                            vhv1_s = math_d.fma(
                                                vzz_s, hu0, arith.negf(arith.mulf(vzx_s, hu2))
                                            )
                                            grt7 = math_d.fma(
                                                px_f,
                                                vhu1_s,
                                                math_d.fma(
                                                    py0_f,
                                                    vhv1_s,
                                                    math_d.fma(
                                                        vz1_w[2],
                                                        hu0,
                                                        arith.negf(arith.mulf(vz1_w[0], hu2)),
                                                    ),
                                                ),
                                            )
                                            vhv2_s = math_d.fma(
                                                vzx_s, hu1, arith.negf(arith.mulf(vzy_s, hu0))
                                            )
                                            grt8 = math_d.fma(
                                                px_f,
                                                vhu2_s,
                                                math_d.fma(
                                                    py0_f,
                                                    vhv2_s,
                                                    math_d.fma(
                                                        vz1_w[0],
                                                        hu1,
                                                        arith.negf(arith.mulf(vz1_w[1], hu0)),
                                                    ),
                                                ),
                                            )
                                            scf.yield_(
                                                [
                                                    arith.negf(vhu0_s),
                                                    arith.negf(vhu1_s),
                                                    arith.negf(vhu2_s),
                                                    arith.negf(vhv0_s),
                                                    arith.negf(vhv1_s),
                                                    arith.negf(vhv2_s),
                                                    grt6,
                                                    grt7,
                                                    grt8,
                                                ]
                                            )
                                        if absgrad:
                                            scf.yield_(
                                                [
                                                    arith.negf(vhu0_s),
                                                    arith.negf(vhu1_s),
                                                    arith.negf(vhu2_s),
                                                    arith.negf(vhv0_s),
                                                    arith.negf(vhv1_s),
                                                    arith.negf(vhv2_s),
                                                    math_d.fma(
                                                        px_f,
                                                        vhu0_s,
                                                        math_d.fma(py0_f, vhv0_s, vhv0_1),
                                                    ),
                                                    math_d.fma(
                                                        px_f,
                                                        vhu1_s,
                                                        math_d.fma(py0_f, vhv1_s, vhv1_1),
                                                    ),
                                                    math_d.fma(
                                                        px_f,
                                                        vhu2_s,
                                                        math_d.fma(py0_f, vhv2_s, vhv2_1),
                                                    ),
                                                    *d_abs_out,
                                                ]
                                            )
                                    with ir.InsertionPoint(if_3d.else_block):
                                        scf.yield_([c0_f32] * n_rt_res)
                                    rt_r = list(if_3d.results)
                                    if defer_den:
                                        grp1 = [g_mx_w, g_my_w, g_op_w, *rt_r[:9]]
                                    else:
                                        grp1 = [
                                            g_mx_w,
                                            g_my_w,
                                            g_op_w,
                                            *rt_r[:9],
                                            arith.addf(abs_dx_w, rt_r[9]),
                                            arith.addf(abs_dy_w, rt_r[10]),
                                        ]
                                    _reduce_store_group(grp1, 0)

                                    # Group 2: materialize col & normal grads ONLY on hitting lanes!
                                    n_g2 = cdim + (3 if has_normal_grad else 0)
                                    if_g2 = scf.IfOp(any_p_w, [f32] * n_g2, has_else=True)
                                    with ir.InsertionPoint(if_g2.then_block):
                                        g2_v: list[ir.Value] = []
                                        for c in range(cdim):
                                            gc_v = math_d.fma(
                                                fac0_w,
                                                pix_vrs[0][c],
                                                arith.mulf(fac1_w, pix_vrs[1][c]),
                                            )
                                            if distloss and c == cdim - 1:
                                                gc_v = arith.addf(gc_v, dz_w)
                                            g2_v.append(gc_v)
                                        if has_normal_grad:
                                            for j in range(3):
                                                g2_v.append(
                                                    math_d.fma(
                                                        fac0_w,
                                                        pix_vns[0][j],
                                                        arith.mulf(fac1_w, pix_vns[1][j]),
                                                    )
                                                )
                                        scf.yield_(g2_v)
                                    with ir.InsertionPoint(if_g2.else_block):
                                        scf.yield_([c0_f32] * n_g2)
                                    grp2_all = list(if_g2.results)
                                    for g2_off in range(0, len(grp2_all), 16):
                                        _reduce_store_group(
                                            grp2_all[g2_off : g2_off + 16], col_off + g2_off
                                        )
                                    scf.yield_([])

                                next_hm = arith.select(
                                    warp_any,
                                    arith.ori(w_hm, bit_k),
                                    w_hm,
                                )
                                scf.yield_([next_rem, next_hm, *k_st_out])
                            if_l0_hm = scf.IfOp(is_l0)
                            with ir.InsertionPoint(if_l0_hm.then_block):
                                _ptx_st_shared_i32(
                                    k_loop.results[1], _smem_addr_u32(b_smem, warp), off_whit
                                )
                                scf.yield_([])
                            scf.yield_(list(k_loop.results[2:]))
                        with ir.InsertionPoint(if_active_w.else_block):
                            if_l0_hm0 = scf.IfOp(is_l0)
                            with ir.InsertionPoint(if_l0_hm0.then_block):
                                _ptx_st_shared_i32(c0_i32, _smem_addr_u32(b_smem, warp), off_whit)
                                scf.yield_([])
                            scf.yield_(w_floats)

                        # 3. 2-barrier flush (next chunk's cofactors run at top of next iter)
                        next_step = arith.subi(base_step, c32_i32)
                        if use_aos:
                            seg_lo_e = (
                                _ptx_ld_shared_i32(b_smem, off_wmax + 5 * 4)
                                if use_split
                                else c0_i32
                            )
                            has_next = arith.cmpi(arith.CmpIPredicate.sge, next_step, seg_lo_e)
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                scf.yield_([])
                        gpu_d.barrier()
                        _flush_2dgs_chunk(arith.muli(cur_buf, c32_i32) if use_aos else c0_i32)
                        kr = list(if_active_w.results)
                        if use_aos:
                            scf.yield_([next_step, arith.subi(c1_i32, cur_buf), *kr])
                        else:
                            gpu_d.barrier()
                            scf.yield_([next_step, *kr])

                if use_aos:
                    if_has_work = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, seg_top, seg_lo))
                    with ir.InsertionPoint(if_has_work.then_block):
                        _issue_rev_aos_chunk(c0_i32, seg_top)
                        _ptx_cp_async_wait_all()
                        gpu_d.barrier()
                        _emit_bwd_loop()
                        scf.yield_([])
                else:
                    _emit_bwd_loop()
            if use_split:
                _cta_ir_stack.close()

        _run_bwd_2dgs(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    scratch_list = [plgpu.SMEM((smem_total_words,), jnp.int32)]

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(grid_tiles,),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=tuple(scratch_list),
        pdl_wait=True,
        pdl_launch=True,
    )(*ro_arrays, *zero_bufs)
    gm, grt, gcol, gop, gnor, gden = res[:6]
    gbg = res[6] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    if dep_split:
        return gm, grt, gcol, gop, gnor, gden, gbg, res[n_grad_bufs - 1]
    return gm, grt, gcol, gop, gnor, gden, gbg


def _forward_2dgs_pallas_fused(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    packed_1d: Array,
    *,
    n_imgs: int,
    width: int,
    height: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    distloss: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    use_aos: bool,
    aos_stride: int,
    precomputed_cofactors: bool = False,
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    compute_aux: bool = True,
    skip_median: bool = False,
    fwd_split_plan: tuple[Array, Array, Array] | None = None,
    fwd_split_max_tasks: int = 0,
    fwd_split_seg: int = _BWD_SPLIT_STRIDE,
) -> tuple[Array, ...]:
    """Fused 256-thread (1 pix/thread, 8x4 warp tile) 2DGS forward with cofactors & 64-GS cp.async."""
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    aux_pixels = pixels if compute_aux else 1
    compute_median = compute_aux and (not skip_median)
    med_pixels = pixels if compute_median else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    chunk_sz = _FWD_CHUNK_2DGS if use_aos else _FWD_FUSED_SOA_CHUNK_2DGS
    use_split = split_max_ckpts > 0 and use_aos and save_bwd_state and n_isects > 0
    if use_split and (split_stride < chunk_sz or (split_stride & (split_stride - 1)) != 0):
        raise ValueError(f"split_stride must be a power of two >= {chunk_sz}, got {split_stride}")
    use_fwd_split = (
        fwd_split_plan is not None
        and fwd_split_max_tasks > 0
        and tile_order_1d is not None
        and use_aos
        and (not has_mask)
        and n_isects > 0
    )
    n_med_st = 1 if compute_median else 0
    n_nor_st = 3 if compute_aux else 0
    n_dl_p = 2 if distloss else 0
    n_pch = 1 + cdim + n_nor_st + n_dl_p
    n_ck_ch = 1 + cdim + n_nor_st + (1 if distloss else 0)
    n_attr = 15 + cdim
    n_vecs = aos_stride // 4
    has_to = tile_order_1d is not None
    n_ro = 11 + int(has_to) + (3 if use_fwd_split else 0)
    n_alias = 1 if use_split else 0
    n_out = 8 + (4 if use_split else 0) + (2 if use_fwd_split else 0)

    def kernel(*k_args):
        ro_refs = k_args[:n_ro]
        out_refs = k_args[n_ro + n_alias : n_ro + n_alias + n_out]
        scratch_refs = k_args[n_ro + n_alias + n_out :]
        if has_to:
            tile_global_arg = jnp.int32(0)
        else:
            raw_tg = mgpu_program_id(0)
            if n_imgs == 1:
                ty_s, tx_s = mgpu_planar_snake_2d(raw_tg, th, tw, tile_width=8)
                tile_global_arg = ty_s * jnp.int32(tw) + tx_s
            else:
                ntpi_c = jnp.int32(num_tiles_per_img)
                img_s = raw_tg // ntpi_c
                ty_s, tx_s = mgpu_planar_snake_2d(raw_tg % ntpi_c, th, tw, tile_width=8)
                tile_global_arg = img_s * ntpi_c + ty_s * jnp.int32(tw) + tx_s

        out_arg_types: tuple[object, ...] = (
            *((_REF_WO,) * 8),
            *((_REF_RW, _REF_WO, _REF_WO, _REF_WO) if use_split else ()),
            *((_REF_WO, _REF_WO) if use_fwd_split else ()),
        )
        arg_types: tuple[object, ...] = (
            *((_REF_RO,) * n_ro),
            *out_arg_types,
            *((_REF_RW,) * len(scratch_refs)),
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_fwd_2dgs(ctx, *ir_args):
            del ctx
            (
                m2d_ir,
                rt_ir,
                col_ir,
                opa_ir,
                nor_ir,
                off_ir,
                fid_ir,
                bg_ir,
                msk_ir,
                pc_ir,
                packed_ir,
            ) = ir_args[:11]
            to_ir = ir_args[11] if has_to else None
            if use_fwd_split:
                fs_base = 11 + int(has_to)
                fs_meta_ir, fs_task_ir, fs_flag_ir = ir_args[fs_base : fs_base + 3]
            else:
                fs_meta_ir = fs_task_ir = fs_flag_ir = None
            out_ir = ir_args[n_ro : n_ro + n_out]
            (
                out_rgb_ir,
                out_alpha_ir,
                out_nor_ir,
                out_dist_ir,
                out_med_ir,
                out_ft_ir,
                out_awz_ir,
                out_ll_ir,
            ) = out_ir[:8]
            out_cur = 8
            if use_split:
                ckpt_cnt_ir, ckpt_meta_ir, ckpt_buf_ir, tile_lseg_ir = out_ir[out_cur : out_cur + 4]
                out_cur += 4
            else:
                ckpt_cnt_ir = ckpt_meta_ir = ckpt_buf_ir = tile_lseg_ir = None
            if use_fwd_split:
                part_buf_ir, part_last_ir = out_ir[out_cur : out_cur + 2]
            else:
                part_buf_ir = part_last_ir = None
            smem_ir = ir_args[n_ro + n_out : -1]
            if n_isects > 0:
                if use_aos:
                    s_aos_ir, s_idx_ir, s_ckpt_ir = smem_ir
                    s_attr_ir = None
                else:
                    s_idx_ir, s_attr_ir, s_ckpt_ir = smem_ir
                    s_aos_ir = None
            else:
                s_aos_ir = None
                s_idx_ir = None
                s_attr_ir = None
                s_ckpt_ir = None
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            c0_i1 = arith.constant(i1, 0)
            c1_i1 = arith.constant(i1, 1)
            c0_i32 = arith.constant(i32, 0)
            c1_i32 = arith.constant(i32, 1)
            raw_bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            _cta_stack = contextlib.ExitStack()
            if use_fwd_split:
                assert (
                    fs_meta_ir is not None
                    and fs_task_ir is not None
                    and fs_flag_ir is not None
                    and to_ir is not None
                )
                c_max_ft = arith.constant(i32, int(fwd_split_max_tasks))
                is_split_task = arith.cmpi(arith.CmpIPredicate.slt, raw_bid_i32, c_max_ft)
                if_dsp = scf.IfOp(is_split_task, [i1, i32, i32], has_else=True)
                with ir.InsertionPoint(if_dsp.then_block):
                    nt_tot = memref_d.load(fs_meta_ir, [arith.constant(idx_ty, 1)])
                    t_ok = arith.cmpi(arith.CmpIPredicate.ult, raw_bid_i32, nt_tot)
                    if_tok = scf.IfOp(t_ok, [i32, i32], has_else=True)
                    with ir.InsertionPoint(if_tok.then_block):
                        t2_i64 = arith.shli(arith.extui(i64, raw_bid_i32), arith.constant(i64, 1))
                        tg_s, sr_s = _ptx_ld_global_v2_i32(fs_task_ir, t2_i64)
                        scf.yield_([tg_s, sr_s])
                    with ir.InsertionPoint(if_tok.else_block):
                        scf.yield_([c0_i32, c0_i32])
                    scf.yield_([t_ok, if_tok.results[0], if_tok.results[1]])
                with ir.InsertionPoint(if_dsp.else_block):
                    t_ord = arith.subi(raw_bid_i32, c_max_ft)
                    tg_n = memref_d.load(to_ir, [arith.index_cast(idx_ty, t_ord)])
                    is_norm = arith.cmpi(
                        arith.CmpIPredicate.eq,
                        memref_d.load(fs_flag_ir, [arith.index_cast(idx_ty, tg_n)]),
                        c0_i32,
                    )
                    scf.yield_([is_norm, tg_n, c0_i32])
                cta_ok, tile_global, fwd_seg_rel = (
                    if_dsp.results[0],
                    if_dsp.results[1],
                    if_dsp.results[2],
                )
                if_cta = scf.IfOp(cta_ok)
                _cta_stack.enter_context(ir.InsertionPoint(if_cta.then_block))
                _cta_stack.callback(scf.yield_, [])
            else:
                is_split_task = c0_i1
                fwd_seg_rel = c0_i32
                tile_global = (
                    memref_d.load(to_ir, [gpu_d.block_id(gpu_d.Dimension.x)])
                    if to_ir is not None
                    else _extract_splat(ir_args[-1])
                )

            tid = gpu_d.thread_id(gpu_d.Dimension.x)
            tid_i32 = arith.index_cast(i32, tid)
            warp = arith.shrui(tid_i32, arith.constant(i32, 5))
            lane = arith.andi(tid_i32, arith.constant(i32, 31))
            cm1_i32 = arith.constant(i32, -1)
            c_chunk_i32 = arith.constant(i32, chunk_sz)
            c_nisects_i32 = arith.constant(i32, n_isects)
            c_w_idx = arith.constant(idx_ty, width)
            c_h_idx = arith.constant(idx_ty, height)

            c0_f32 = arith.constant(f32, 0.0)
            c05_f32 = arith.constant(f32, 0.5)
            c1_f32 = arith.constant(f32, 1.0)
            c2_f32 = arith.constant(f32, 2.0)
            c_neg_half_log2e = arith.constant(f32, float(0.5 * _NEG_LOG2E))
            c_max_alpha = arith.constant(f32, float(MAX_ALPHA))
            c_alpha_thr = arith.constant(f32, float(ALPHA_THRESHOLD))
            c_trans_thr = arith.constant(f32, float(TRANSMITTANCE_THRESHOLD))
            c_flt_inv2 = arith.constant(f32, float(FILTER_INV_SQUARE_2DGS))
            c_zz_eps = arith.constant(f32, 1e-12)

            tile_local = arith.remui(tile_global, arith.constant(i32, num_tiles_per_img))
            ty = arith.divui(tile_local, arith.constant(i32, tw))
            tx = arith.remui(tile_local, arith.constant(i32, tw))

            # 8 warps of spatially coherent 8x4 pixel blocks across the 16x16 tile.
            px_i = arith.addi(
                arith.addi(
                    arith.muli(tx, arith.constant(i32, 16)),
                    arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8)),
                ),
                arith.andi(lane, arith.constant(i32, 7)),
            )
            py_i = arith.addi(
                arith.addi(
                    arith.muli(ty, arith.constant(i32, 16)),
                    arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 4)),
                ),
                arith.shrui(lane, arith.constant(i32, 3)),
            )
            in_p_init = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, px_i, arith.constant(i32, width)),
                arith.cmpi(arith.CmpIPredicate.slt, py_i, arith.constant(i32, height)),
            )
            px_f = arith.addf(arith.sitofp(f32, px_i), c05_f32)
            py_f = arith.addf(arith.sitofp(f32, py_i), c05_f32)
            # Centre of this warp's 8x4 block; left/right 4x4 halves are centred at w_cx +- 2.
            w_cx_init = arith.sitofp(
                f32,
                arith.addi(
                    arith.addi(
                        arith.muli(tx, arith.constant(i32, 16)),
                        arith.muli(arith.andi(warp, c1_i32), arith.constant(i32, 8)),
                    ),
                    arith.constant(i32, 4),
                ),
            )
            w_cy_init = arith.sitofp(
                f32,
                arith.addi(
                    arith.addi(
                        arith.muli(ty, arith.constant(i32, 16)),
                        arith.muli(arith.shrui(warp, c1_i32), arith.constant(i32, 4)),
                    ),
                    arith.constant(i32, 2),
                ),
            )

            tile_idx = arith.index_cast(idx_ty, tile_global)
            start = memref_d.load(off_ir, [tile_idx])
            next_tg = arith.addi(tile_global, c1_i32)
            if_next_off = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, next_tg, arith.constant(i32, total_tiles)),
                [i32],
                has_else=True,
            )
            with ir.InsertionPoint(if_next_off.then_block):
                scf.yield_([memref_d.load(off_ir, [arith.index_cast(idx_ty, next_tg)])])
            with ir.InsertionPoint(if_next_off.else_block):
                if has_pair_count:
                    pc_raw = memref_d.load(pc_ir, [arith.constant(idx_ty, 0)])
                    pc_hi = arith.select(
                        arith.cmpi(arith.CmpIPredicate.slt, pc_raw, c_nisects_i32),
                        pc_raw,
                        c_nisects_i32,
                    )
                    pc_clip = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sgt, pc_hi, c0_i32), pc_hi, c0_i32
                    )
                    scf.yield_([pc_clip])
                else:
                    scf.yield_([c_nisects_i32])
            end_raw = if_next_off.results[0]
            end = arith.select(
                arith.cmpi(arith.CmpIPredicate.slt, end_raw, c_nisects_i32), end_raw, c_nisects_i32
            )
            if use_fwd_split:
                seg_st = arith.addi(start, fwd_seg_rel)
                seg_en = arith.minsi(
                    arith.addi(seg_st, arith.constant(i32, int(fwd_split_seg))), end
                )
                start = arith.select(is_split_task, seg_st, start)
                end = arith.select(is_split_task, seg_en, end)
            if has_mask:
                msk_raw = memref_d.load(msk_ir, [tile_idx])
                if isinstance(msk_raw.type, ir.IntegerType) and msk_raw.type.width == 1:
                    msk_ok = msk_raw
                else:
                    msk_ok = arith.cmpi(
                        arith.CmpIPredicate.ne, msk_raw, arith.constant(msk_raw.type, 0)
                    )
                end = arith.select(msk_ok, end, start)
            end_rel_init = arith.subi(end, start)

            if n_isects > 0:
                assert s_ckpt_ir is not None
                if_t0_m = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                with ir.InsertionPoint(if_t0_m.then_block):
                    memref_d.store(c0_i32, s_ckpt_ir, [arith.constant(idx_ty, 1)])
                    memref_d.store(tile_global, s_ckpt_ir, [arith.constant(idx_ty, 2)])
                    memref_d.store(raw_bid_i32, s_ckpt_ir, [arith.constant(idx_ty, 3)])
                    memref_d.store(
                        arith.select(is_split_task, c1_i32, c0_i32),
                        s_ckpt_ir,
                        [arith.constant(idx_ty, 4)],
                    )
                    memref_d.store(start, s_ckpt_ir, [arith.constant(idx_ty, 5)])
                    memref_d.store(end_rel_init, s_ckpt_ir, [arith.constant(idx_ty, 6)])
                    scf.yield_([])
                if_l0_m = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, lane, c0_i32))
                with ir.InsertionPoint(if_l0_m.then_block):
                    w_idx = arith.index_cast(idx_ty, warp)
                    memref_d.store(
                        arith.bitcast(i32, w_cx_init),
                        s_ckpt_ir,
                        [arith.addi(arith.constant(idx_ty, 8), w_idx)],
                    )
                    memref_d.store(
                        arith.bitcast(i32, w_cy_init),
                        s_ckpt_ir,
                        [arith.addi(arith.constant(idx_ty, 16), w_idx)],
                    )
                    scf.yield_([])
                gpu_d.barrier()

            # Per-pixel state: [T, last, alive, *(med if compute_aux), *(dist, awz if distloss),
            # *(n0, n1, n2 if compute_aux), *acc]
            n_dl_st = 2 if distloss else 0
            n_zeros = n_med_st + n_dl_st + n_nor_st + cdim
            pix_state_tys = [f32, i32, i1, *([f32] * n_zeros)]
            init_p = [c1_f32, cm1_i32, in_p_init, *([c0_f32] * n_zeros)]
            dl_off_st = 3 + n_med_st
            nor_off_st = dl_off_st + n_dl_st
            acc_off_st = nor_off_st + n_nor_st

            if n_isects > 0:
                assert s_ckpt_ir is not None
                has_work = arith.cmpi(arith.CmpIPredicate.sgt, end_rel_init, c0_i32)
                if_work = scf.IfOp(has_work, pix_state_tys, has_else=True)
                with ir.InsertionPoint(if_work.then_block):

                    def _ld_meta(slot: int) -> ir.Value:
                        return memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, slot)])

                    def _issue_fwd_aos_chunk(buf_slot: ir.Value, rel_base: ir.Value) -> None:
                        assert s_aos_ir is not None and s_idx_ir is not None
                        buf_off = arith.muli(buf_slot, c_chunk_i32)
                        # All 8 warps cooperate across 64 Gaussians: 2 halves x 4 sub-warps.
                        half = arith.shrui(warp, arith.constant(i32, 2))
                        sub_w = arith.andi(warp, arith.constant(i32, 3))
                        sub_w_idx = arith.index_cast(idx_ty, sub_w)
                        slot_local = arith.addi(arith.muli(half, arith.constant(i32, 32)), lane)
                        rel_pos = arith.addi(rel_base, slot_local)
                        start_s = _ld_meta(5)
                        end_rel_s = _ld_meta(6)
                        p_valid = arith.cmpi(arith.CmpIPredicate.slt, rel_pos, end_rel_s)
                        if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_pv.then_block):
                            g_pos = arith.addi(start_s, rel_pos)
                            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                        with ir.InsertionPoint(if_pv.else_block):
                            scf.yield_([cm1_i32])
                        p_gid = if_pv.results[0]
                        s_idx_off = arith.index_cast(idx_ty, arith.addi(buf_off, slot_local))
                        is_sw0 = arith.cmpi(arith.CmpIPredicate.eq, sub_w, c0_i32)
                        if_sw0 = scf.IfOp(is_sw0)
                        with ir.InsertionPoint(if_sw0.then_block):
                            memref_d.store(p_gid, s_idx_ir, [s_idx_off])
                            scf.yield_([])
                        if_pg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32))
                        with ir.InsertionPoint(if_pg.then_block):
                            s_base = arith.muli(s_idx_off, arith.constant(idx_ty, aos_stride))
                            g_base = arith.muli(
                                arith.extsi(i64, p_gid), arith.constant(i64, aos_stride)
                            )
                            _ptx_cp_async_16(
                                s_aos_ir,
                                arith.addi(
                                    s_base, arith.muli(sub_w_idx, arith.constant(idx_ty, 4))
                                ),
                                packed_ir,
                                arith.addi(
                                    g_base,
                                    arith.muli(arith.extsi(i64, sub_w), arith.constant(i64, 4)),
                                ),
                            )
                            if n_vecs > 4:
                                if_v4 = scf.IfOp(is_sw0)
                                with ir.InsertionPoint(if_v4.then_block):
                                    _ptx_cp_async_16(
                                        s_aos_ir,
                                        arith.addi(s_base, arith.constant(idx_ty, 16)),
                                        packed_ir,
                                        arith.addi(g_base, arith.constant(i64, 16)),
                                    )
                                    scf.yield_([])
                            scf.yield_([])
                        _ptx_cp_async_commit()

                    b_aos_f = _smem_base_u32(s_aos_ir) if use_aos else None

                    def _convert_aos_cofactors(buf_slot: ir.Value) -> None:
                        assert b_aos_f is not None and s_idx_ir is not None
                        if_c = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_chunk_i32))
                        with ir.InsertionPoint(if_c.then_block):
                            slot_i32 = arith.addi(arith.muli(buf_slot, c_chunk_i32), tid_i32)
                            g_c = memref_d.load(s_idx_ir, [arith.index_cast(idx_ty, slot_i32)])
                            if_gc = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_c, c0_i32))
                            with ir.InsertionPoint(if_gc.then_block):
                                sb_c = _smem_addr_u32(
                                    b_aos_f, arith.muli(slot_i32, arith.constant(i32, aos_stride))
                                )
                                m_vals = [
                                    *_ptx_ld_shared_v4_f32(sb_c, 0),
                                    *_ptx_ld_shared_v4_f32(sb_c, 16),
                                    *_ptx_ld_shared_v4_f32(sb_c, 32)[:3],
                                ]
                                cofs = _mlir_compute_cofactors(*m_vals)
                                _ptx_st_shared_v4_f32(cofs[0], cofs[1], cofs[2], cofs[3], sb_c, 0)
                                _ptx_st_shared_v4_f32(cofs[4], cofs[5], cofs[6], cofs[7], sb_c, 16)
                                _ptx_st_shared_f32(cofs[8], sb_c, 32)
                                scf.yield_([])
                            scf.yield_([])

                    def _load_fwd_soa_chunk(rel_base: ir.Value) -> None:
                        assert s_idx_ir is not None and s_attr_ir is not None
                        k_off = arith.andi(tid_i32, arith.constant(i32, chunk_sz - 1))
                        k_off_idx = arith.index_cast(idx_ty, k_off)
                        grp = arith.shrui(tid_i32, arith.constant(i32, 6))
                        rel_pos = arith.addi(rel_base, k_off)
                        p_valid = arith.cmpi(arith.CmpIPredicate.slt, rel_pos, end_rel_init)
                        if_pv = scf.IfOp(p_valid, [i32], has_else=True)
                        with ir.InsertionPoint(if_pv.then_block):
                            g_pos = arith.addi(start, rel_pos)
                            scf.yield_([memref_d.load(fid_ir, [arith.index_cast(idx_ty, g_pos)])])
                        with ir.InsertionPoint(if_pv.else_block):
                            scf.yield_([cm1_i32])
                        p_gid = if_pv.results[0]
                        p_gid_ok = arith.cmpi(arith.CmpIPredicate.sge, p_gid, c0_i32)
                        p_gid_idx = arith.index_cast(idx_ty, p_gid)

                        def _st_attr(row: int, val: ir.Value) -> None:
                            s_off = (
                                k_off_idx
                                if row == 0
                                else arith.addi(arith.constant(idx_ty, row * chunk_sz), k_off_idx)
                            )
                            memref_d.store(val, s_attr_ir, [s_off])

                        if_g0 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c0_i32))
                        with ir.InsertionPoint(if_g0.then_block):
                            memref_d.store(p_gid, s_idx_ir, [k_off_idx])
                            if_ld0 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                            with ir.InsertionPoint(if_ld0.then_block):
                                g9 = arith.muli(p_gid_idx, arith.constant(idx_ty, 9))
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            rt_ir,
                                            [
                                                g9
                                                if j == 0
                                                else arith.addi(g9, arith.constant(idx_ty, j))
                                            ],
                                        )
                                        for j in range(5)
                                    ]
                                )
                            with ir.InsertionPoint(if_ld0.else_block):
                                scf.yield_([c0_f32] * 5)
                            for j in range(5):
                                _st_attr(j, if_ld0.results[j])
                            scf.yield_([])

                        if_g1 = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, grp, c1_i32))
                        with ir.InsertionPoint(if_g1.then_block):
                            if_ld1 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                            with ir.InsertionPoint(if_ld1.then_block):
                                g9 = arith.muli(p_gid_idx, arith.constant(idx_ty, 9))
                                lds1 = [
                                    memref_d.load(
                                        rt_ir, [arith.addi(g9, arith.constant(idx_ty, j))]
                                    )
                                    for j in range(5, 9)
                                ]
                                lds1.append(memref_d.load(opa_ir, [p_gid_idx]))
                                scf.yield_(lds1)
                            with ir.InsertionPoint(if_ld1.else_block):
                                scf.yield_([c0_f32] * 5)
                            for j, m_i in enumerate(range(5, 9)):
                                _st_attr(m_i, if_ld1.results[j])
                            _st_attr(11, if_ld1.results[4])
                            scf.yield_([])

                        if_g2 = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 2))
                        )
                        with ir.InsertionPoint(if_g2.then_block):
                            if_ld2 = scf.IfOp(p_gid_ok, [f32] * 5, has_else=True)
                            with ir.InsertionPoint(if_ld2.then_block):
                                g2 = arith.muli(p_gid_idx, arith.constant(idx_ty, 2))
                                g3 = arith.muli(p_gid_idx, arith.constant(idx_ty, 3))
                                scf.yield_(
                                    [
                                        memref_d.load(m2d_ir, [g2]),
                                        memref_d.load(
                                            m2d_ir, [arith.addi(g2, arith.constant(idx_ty, 1))]
                                        ),
                                        memref_d.load(nor_ir, [g3]),
                                        memref_d.load(
                                            nor_ir, [arith.addi(g3, arith.constant(idx_ty, 1))]
                                        ),
                                        memref_d.load(
                                            nor_ir, [arith.addi(g3, arith.constant(idx_ty, 2))]
                                        ),
                                    ]
                                )
                            with ir.InsertionPoint(if_ld2.else_block):
                                scf.yield_([c0_f32] * 5)
                            _st_attr(9, if_ld2.results[0])
                            _st_attr(10, if_ld2.results[1])
                            _st_attr(12, if_ld2.results[2])
                            _st_attr(13, if_ld2.results[3])
                            _st_attr(14, if_ld2.results[4])
                            scf.yield_([])

                        if_g3 = scf.IfOp(
                            arith.cmpi(arith.CmpIPredicate.eq, grp, arith.constant(i32, 3))
                        )
                        with ir.InsertionPoint(if_g3.then_block):
                            if_ld3 = scf.IfOp(p_gid_ok, [f32] * cdim, has_else=True)
                            with ir.InsertionPoint(if_ld3.then_block):
                                gc_b = (
                                    p_gid_idx
                                    if cdim == 1
                                    else arith.muli(p_gid_idx, arith.constant(idx_ty, cdim))
                                )
                                scf.yield_(
                                    [
                                        memref_d.load(
                                            col_ir,
                                            [
                                                gc_b
                                                if c == 0
                                                else arith.addi(gc_b, arith.constant(idx_ty, c))
                                            ],
                                        )
                                        for c in range(cdim)
                                    ]
                                )
                            with ir.InsertionPoint(if_ld3.else_block):
                                scf.yield_([c0_f32] * cdim)
                            for c in range(cdim):
                                _st_attr(15 + c, if_ld3.results[c])
                            scf.yield_([])
                        gpu_d.barrier()
                        if_cs = scf.IfOp(arith.cmpi(arith.CmpIPredicate.slt, tid_i32, c_chunk_i32))
                        with ir.InsertionPoint(if_cs.then_block):
                            g_cs = memref_d.load(s_idx_ir, [tid])
                            if_gcs = scf.IfOp(arith.cmpi(arith.CmpIPredicate.sge, g_cs, c0_i32))
                            with ir.InsertionPoint(if_gcs.then_block):
                                m_vals = [
                                    memref_d.load(
                                        s_attr_ir,
                                        [
                                            tid
                                            if j == 0
                                            else arith.addi(
                                                arith.constant(idx_ty, j * chunk_sz), tid
                                            )
                                        ],
                                    )
                                    for j in range(11)
                                ]
                                cofs = _mlir_compute_cofactors(*m_vals)
                                for j in range(9):
                                    memref_d.store(
                                        cofs[j],
                                        s_attr_ir,
                                        [
                                            tid
                                            if j == 0
                                            else arith.addi(
                                                arith.constant(idx_ty, j * chunk_sz), tid
                                            )
                                        ],
                                    )
                                scf.yield_([])
                            scf.yield_([])
                        gpu_d.barrier()

                    init_active = _ptx_bar_red_or_cta(in_p_init)
                    if use_aos:
                        _issue_fwd_aos_chunk(c0_i32, c0_i32)
                        _ptx_cp_async_wait_all()
                        gpu_d.barrier()
                        if not precomputed_cofactors:
                            _convert_aos_cofactors(c0_i32)
                            gpu_d.barrier()
                        w_types = [i32, i32, i1, *pix_state_tys]
                        w_init = [c0_i32, c0_i32, init_active, *init_p]
                    else:
                        w_types = [i32, i1, *pix_state_tys]
                        w_init = [c0_i32, init_active, *init_p]

                    w_loop = scf.WhileOp(w_types, w_init)
                    w_before = w_loop.before.blocks.append(*w_types)
                    with ir.InsertionPoint(w_before):
                        end_rel_b = _ld_meta(6)
                        w_cond = arith.andi(
                            arith.cmpi(arith.CmpIPredicate.slt, w_before.arguments[0], end_rel_b),
                            w_before.arguments[2 if use_aos else 1],
                        )
                        scf.condition(w_cond, list(w_before.arguments))

                    w_after = w_loop.after.blocks.append(*w_types)
                    with ir.InsertionPoint(w_after):
                        rel_w = w_after.arguments[0]
                        cur_buf = w_after.arguments[1] if use_aos else c0_i32
                        w_pix_init = list(w_after.arguments[3 if use_aos else 2 :])
                        next_rel = arith.addi(rel_w, c_chunk_i32)
                        end_rel_w = _ld_meta(6)

                        if use_aos:
                            has_next = arith.cmpi(arith.CmpIPredicate.slt, next_rel, end_rel_w)
                            nxt_buf = arith.subi(c1_i32, cur_buf)
                            if_issue = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_issue.then_block):
                                _issue_fwd_aos_chunk(nxt_buf, next_rel)
                                scf.yield_([])
                            cur_off_i32 = arith.muli(cur_buf, c_chunk_i32)
                        else:
                            _load_fwd_soa_chunk(rel_w)
                            has_next = c0_i1
                            nxt_buf = c0_i32
                            cur_off_i32 = c0_i32

                        rem = arith.subi(end_rel_w, rel_w)
                        batch_len = arith.select(
                            arith.cmpi(arith.CmpIPredicate.slt, rem, c_chunk_i32), rem, c_chunk_i32
                        )
                        w_idx_s = arith.index_cast(idx_ty, warp)
                        b_aos_c = (
                            _smem_addr_u32(
                                b_aos_f, arith.muli(cur_off_i32, arith.constant(i32, aos_stride))
                            )
                            if use_aos and b_aos_f is not None
                            else None
                        )
                        b_idx_c = _smem_addr_u32(_smem_base_u32(s_idx_ir), cur_off_i32)
                        # Process two 32-GS halves sequentially with zero warp collectives inside
                        # k_loop and early skip of half 1 when the warp finishes in half 0.
                        half_state = w_pix_init
                        for half_i in range(2):
                            any_h = _ptx_vote_any(half_state[2])
                            if_h = scf.IfOp(any_h, pix_state_tys, has_else=True)
                            with ir.InsertionPoint(if_h.then_block):
                                k_l = (
                                    lane
                                    if half_i == 0
                                    else arith.addi(lane, arith.constant(i32, 32))
                                )
                                in_lane = arith.cmpi(arith.CmpIPredicate.slt, k_l, batch_len)
                                if_inl = scf.IfOp(in_lane, [i1, i1], has_else=True)
                                with ir.InsertionPoint(if_inl.then_block):
                                    g_l = _ptx_ld_shared_i32(_smem_addr_u32(b_idx_c, k_l))
                                    is_neg = arith.cmpi(arith.CmpIPredicate.slt, g_l, c0_i32)
                                    if _CULL_2DGS:
                                        if_cull = scf.IfOp(is_neg, [i1], has_else=True)
                                        with ir.InsertionPoint(if_cull.then_block):
                                            scf.yield_([c0_i1])
                                        with ir.InsertionPoint(if_cull.else_block):
                                            if use_aos:
                                                assert b_aos_c is not None
                                                sb_l = _smem_addr_u32(
                                                    b_aos_c,
                                                    arith.muli(
                                                        k_l, arith.constant(i32, aos_stride)
                                                    ),
                                                )
                                                cull_vals = [
                                                    v
                                                    for off in (0, 16, 32)
                                                    for v in _ptx_ld_shared_v4_f32(sb_l, off)
                                                ]
                                            else:
                                                assert s_attr_ir is not None
                                                cull_vals = [
                                                    memref_d.load(
                                                        s_attr_ir,
                                                        [
                                                            arith.index_cast(
                                                                idx_ty,
                                                                arith.addi(
                                                                    k_l,
                                                                    arith.constant(
                                                                        i32, r * chunk_sz
                                                                    ),
                                                                ),
                                                            )
                                                        ],
                                                    )
                                                    for r in range(12)
                                                ]
                                            w_cx_c = arith.bitcast(
                                                f32,
                                                memref_d.load(
                                                    s_ckpt_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 8), w_idx_s
                                                        )
                                                    ],
                                                ),
                                            )
                                            w_cy_c = arith.bitcast(
                                                f32,
                                                memref_d.load(
                                                    s_ckpt_ir,
                                                    [
                                                        arith.addi(
                                                            arith.constant(idx_ty, 16), w_idx_s
                                                        )
                                                    ],
                                                ),
                                            )
                                            scf.yield_(
                                                [
                                                    _mlir_2dgs_reaches_rect(
                                                        cull_vals[:9],
                                                        *cull_vals[9:12],
                                                        w_cx_c,
                                                        w_cy_c,
                                                        3.5,
                                                        1.5,
                                                    )
                                                ]
                                            )
                                        scf.yield_([is_neg, if_cull.results[0]])
                                    else:
                                        scf.yield_([is_neg, arith.xori(is_neg, c1_i1)])
                                with ir.InsertionPoint(if_inl.else_block):
                                    scf.yield_([c0_i1, c0_i1])
                                neg_mask = _ptx_vote_ballot(if_inl.results[0])
                                live_m = _ptx_vote_ballot(if_inl.results[1])
                                has_neg = arith.cmpi(arith.CmpIPredicate.ne, neg_mask, c0_i32)
                                if_neg = scf.IfOp(has_neg, [i32], has_else=True)
                                with ir.InsertionPoint(if_neg.then_block):
                                    n_bef = _ptx_clz(_ptx_brev(neg_mask))
                                    pre_m = arith.subi(arith.shli(c1_i32, n_bef), c1_i32)
                                    scf.yield_([arith.andi(live_m, pre_m)])
                                with ir.InsertionPoint(if_neg.else_block):
                                    scf.yield_([live_m])
                                live0 = if_neg.results[0]

                                k_types = [i32, *pix_state_tys]
                                k_loop = scf.WhileOp(k_types, [live0, *half_state])
                                k_before = k_loop.before.blocks.append(*k_types)
                                with ir.InsertionPoint(k_before):
                                    scf.condition(
                                        arith.andi(
                                            arith.cmpi(
                                                arith.CmpIPredicate.ne,
                                                k_before.arguments[0],
                                                c0_i32,
                                            ),
                                            k_before.arguments[3],
                                        ),
                                        list(k_before.arguments),
                                    )

                                k_after = k_loop.after.blocks.append(*k_types)
                                with ir.InsertionPoint(k_after):
                                    m_cur = k_after.arguments[0]
                                    pst = list(k_after.arguments[1:])
                                    k_bit = _ptx_clz(_ptx_brev(m_cur))
                                    k_cur = (
                                        k_bit
                                        if half_i == 0
                                        else arith.addi(k_bit, arith.constant(i32, 32))
                                    )
                                    m_rest = arith.andi(m_cur, arith.subi(m_cur, c1_i32))
                                    cur_T, cur_last, _cur_alive = pst[:3]
                                    cur_med = pst[3:4] if compute_median else []
                                    cur_dl = pst[dl_off_st:nor_off_st]
                                    cur_n = pst[nor_off_st:acc_off_st]
                                    cur_acc = pst[acc_off_st:]

                                    if use_aos:
                                        assert b_aos_c is not None
                                        sb_k = _smem_addr_u32(
                                            b_aos_c,
                                            arith.muli(k_cur, arith.constant(i32, aos_stride)),
                                        )
                                        c00, c01, c02, c10 = _ptx_ld_shared_v4_f32(sb_k, 0)
                                        c11, c12, c20, c21 = _ptx_ld_shared_v4_f32(sb_k, 16)
                                        c22, mx, my, op_attr = _ptx_ld_shared_v4_f32(sb_k, 32)
                                    else:
                                        assert s_attr_ir is not None
                                        k_idx = arith.index_cast(idx_ty, k_cur)

                                        def _ld_attr(row: int) -> ir.Value:
                                            off = (
                                                k_idx
                                                if row == 0
                                                else arith.addi(
                                                    arith.constant(idx_ty, row * chunk_sz),
                                                    k_idx,
                                                )
                                            )
                                            return memref_d.load(s_attr_ir, [off])

                                        c00, c01, c02 = _ld_attr(0), _ld_attr(1), _ld_attr(2)
                                        c10, c11, c12 = _ld_attr(3), _ld_attr(4), _ld_attr(5)
                                        c20, c21, c22 = _ld_attr(6), _ld_attr(7), _ld_attr(8)
                                        mx, my, op_attr = _ld_attr(9), _ld_attr(10), _ld_attr(11)

                                    dx = arith.subf(mx, px_f)
                                    dy = arith.subf(my, py_f)
                                    neg_dy = arith.negf(dy)
                                    zx = math_d.fma(dx, c10, math_d.fma(neg_dy, c20, c00))
                                    zy = math_d.fma(dx, c11, math_d.fma(neg_dy, c21, c01))
                                    zz = math_d.fma(dx, c12, math_d.fma(neg_dy, c22, c02))
                                    if_zz = scf.IfOp(
                                        arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(zz), c_zz_eps),
                                        pix_state_tys,
                                        has_else=True,
                                    )
                                    with ir.InsertionPoint(if_zz.then_block):
                                        inv_zz = _ptx_rcp_approx(zz)
                                        u = arith.mulf(zx, inv_zz)
                                        v = arith.mulf(zy, inv_zz)
                                        gw_3d = math_d.fma(u, u, arith.mulf(v, v))
                                        gw_2d = arith.mulf(
                                            c_flt_inv2, math_d.fma(dx, dx, arith.mulf(dy, dy))
                                        )
                                        gw_min = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OLT, gw_3d, gw_2d),
                                            gw_3d,
                                            gw_2d,
                                        )
                                        raw_a = arith.mulf(
                                            op_attr,
                                            _ptx_ex2_approx(arith.mulf(c_neg_half_log2e, gw_min)),
                                        )
                                        # Ordered OGT keeps NaN as NaN so OGE against ALPHA_THRESHOLD drops it.
                                        alpha = arith.select(
                                            arith.cmpf(arith.CmpFPredicate.OGT, raw_a, c_max_alpha),
                                            c_max_alpha,
                                            raw_a,
                                        )
                                        if_alpha = scf.IfOp(
                                            arith.cmpf(arith.CmpFPredicate.OGE, alpha, c_alpha_thr),
                                            pix_state_tys,
                                            has_else=True,
                                        )
                                        with ir.InsertionPoint(if_alpha.then_block):
                                            fac = arith.mulf(alpha, cur_T)
                                            next_T = arith.subf(cur_T, fac)
                                            if_keep = scf.IfOp(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT,
                                                    next_T,
                                                    c_trans_thr,
                                                ),
                                                pix_state_tys,
                                                has_else=True,
                                            )
                                            with ir.InsertionPoint(if_keep.then_block):
                                                if use_aos:
                                                    sn0, sn1, sn2, sc0 = _ptx_ld_shared_v4_f32(
                                                        sb_k, 48
                                                    )
                                                    if cdim == 1:
                                                        c_vals = [sc0]
                                                    else:
                                                        sc1, sc2, sc3, _ = _ptx_ld_shared_v4_f32(
                                                            sb_k, 64
                                                        )
                                                        c_vals = [sc0, sc1, sc2, sc3][:cdim]
                                                    n_vals = (sn0, sn1, sn2)
                                                else:
                                                    c_vals = [_ld_attr(15 + c) for c in range(cdim)]
                                                    n_vals = (
                                                        (_ld_attr(12), _ld_attr(13), _ld_attr(14))
                                                        if compute_aux
                                                        else ()
                                                    )
                                                acc_new = [
                                                    math_d.fma(fac, c_vals[c], cur_acc[c])
                                                    for c in range(cdim)
                                                ]
                                                z_g = c_vals[cdim - 1]
                                                n_new = (
                                                    [
                                                        math_d.fma(fac, n_vals[i], cur_n[i])
                                                        for i in range(3)
                                                    ]
                                                    if compute_aux
                                                    else []
                                                )
                                                if distloss:
                                                    cur_dist, cur_awz = cur_dl
                                                    fz = arith.mulf(fac, z_g)
                                                    dist_n = math_d.fma(
                                                        c2_f32,
                                                        arith.subf(
                                                            arith.mulf(
                                                                fz, arith.subf(c1_f32, cur_T)
                                                            ),
                                                            arith.mulf(fac, cur_awz),
                                                        ),
                                                        cur_dist,
                                                    )
                                                    awz_n = arith.addf(cur_awz, fz)
                                                    dl_new = [dist_n, awz_n]
                                                else:
                                                    dl_new = []
                                                med_new = (
                                                    [
                                                        arith.select(
                                                            arith.cmpf(
                                                                arith.CmpFPredicate.OGT,
                                                                cur_T,
                                                                c05_f32,
                                                            ),
                                                            z_g,
                                                            cur_med[0],
                                                        )
                                                    ]
                                                    if compute_median
                                                    else []
                                                )
                                                scf.yield_(
                                                    [
                                                        next_T,
                                                        arith.addi(rel_w, k_cur),
                                                        c1_i1,
                                                        *med_new,
                                                        *dl_new,
                                                        *n_new,
                                                        *acc_new,
                                                    ]
                                                )
                                            with ir.InsertionPoint(if_keep.else_block):
                                                scf.yield_(
                                                    [
                                                        cur_T,
                                                        cur_last,
                                                        c0_i1,
                                                        *cur_med,
                                                        *cur_dl,
                                                        *cur_n,
                                                        *cur_acc,
                                                    ]
                                                )
                                            scf.yield_(list(if_keep.results))
                                        with ir.InsertionPoint(if_alpha.else_block):
                                            scf.yield_(pst)
                                        scf.yield_(list(if_alpha.results))
                                    with ir.InsertionPoint(if_zz.else_block):
                                        scf.yield_(pst)
                                    scf.yield_([m_rest, *list(if_zz.results)])

                                h_res = list(k_loop.results[1:])
                                h_res[2] = arith.select(has_neg, c0_i1, h_res[2])
                                scf.yield_(h_res)
                            with ir.InsertionPoint(if_h.else_block):
                                scf.yield_(half_state)
                            half_state = list(if_h.results)
                        k_res = half_state
                        if use_aos:
                            if_wait = scf.IfOp(has_next)
                            with ir.InsertionPoint(if_wait.then_block):
                                _ptx_cp_async_wait_all()
                                scf.yield_([])
                            next_active = _ptx_bar_red_or_cta(k_res[2])
                            if use_split:
                                assert (
                                    ckpt_cnt_ir is not None
                                    and ckpt_meta_ir is not None
                                    and ckpt_buf_ir is not None
                                    and s_ckpt_ir is not None
                                )
                                at_bnd = arith.cmpi(
                                    arith.CmpIPredicate.eq,
                                    arith.andi(next_rel, arith.constant(i32, split_stride - 1)),
                                    c0_i32,
                                )
                                not_sp_m = (
                                    arith.cmpi(arith.CmpIPredicate.eq, _ld_meta(4), c0_i32)
                                    if use_fwd_split
                                    else c1_i1
                                )
                                ck_planes = [
                                    k_res[0],
                                    *k_res[acc_off_st : acc_off_st + cdim],
                                    *(k_res[nor_off_st:acc_off_st] if compute_aux else ()),
                                    *([k_res[dl_off_st]] if distloss else []),
                                ]
                                _mlir_splitk_store_planes(
                                    arith.andi(
                                        not_sp_m,
                                        arith.andi(arith.andi(has_next, next_active), at_bnd),
                                    ),
                                    _ld_meta(2),
                                    next_rel,
                                    ck_planes,
                                    ckpt_cnt_ir,
                                    ckpt_meta_ir,
                                    ckpt_buf_ir,
                                    s_ckpt_ir,
                                    tid_i32,
                                    warp,
                                    lane,
                                    split_max_ckpts,
                                )
                            if not precomputed_cofactors:
                                if_conv = scf.IfOp(arith.andi(has_next, next_active))
                                with ir.InsertionPoint(if_conv.then_block):
                                    _convert_aos_cofactors(nxt_buf)
                                    gpu_d.barrier()
                                    scf.yield_([])
                            scf.yield_([next_rel, nxt_buf, next_active, *k_res])
                        else:
                            next_active = _ptx_bar_red_or_cta(k_res[2])
                            scf.yield_([next_rel, next_active, *k_res])

                    scf.yield_(list(w_loop.results[3 if use_aos else 2 :]))
                with ir.InsertionPoint(if_work.else_block):
                    scf.yield_(init_p)
                final_state = list(if_work.results)
            else:
                final_state = init_p

            # Recompute epilogue pixel coordinates & image index from (px_f, py_f) + SMEM tile_global
            # to keep them out of the inner k_loop live register set.
            tg_ep = (
                memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 2)])
                if n_isects > 0 and s_ckpt_ir is not None
                else tile_global
            )
            img_id_ep = arith.divui(tg_ep, arith.constant(i32, num_tiles_per_img))
            px_ep = arith.fptosi(i32, px_f)
            py_ep = arith.fptosi(i32, py_f)
            in_p = arith.andi(
                arith.cmpi(arith.CmpIPredicate.slt, px_ep, arith.constant(i32, width)),
                arith.cmpi(arith.CmpIPredicate.slt, py_ep, arith.constant(i32, height)),
            )
            pix_idx = arith.addi(
                arith.muli(
                    arith.addi(
                        arith.muli(arith.index_cast(idx_ty, img_id_ep), c_h_idx),
                        arith.index_cast(idx_ty, py_ep),
                    ),
                    c_w_idx,
                ),
                arith.index_cast(idx_ty, px_ep),
            )
            bg_vals: list[ir.Value] = []
            if has_bg:
                bg_base = (
                    arith.index_cast(idx_ty, img_id_ep)
                    if cdim == 1
                    else arith.muli(
                        arith.index_cast(idx_ty, img_id_ep), arith.constant(idx_ty, cdim)
                    )
                )
                bg_vals = [
                    memref_d.load(
                        bg_ir,
                        [bg_base if c == 0 else arith.addi(bg_base, arith.constant(idx_ty, c))],
                    )
                    for c in range(cdim)
                ]

            def _emit_normal_epilogue() -> None:
                if_st = scf.IfOp(in_p)
                with ir.InsertionPoint(if_st.then_block):
                    T_f, last_f, _ = final_state[:3]
                    dl_f = final_state[dl_off_st:nor_off_st]
                    acc_f = final_state[acc_off_st:]
                    base_c = (
                        pix_idx if cdim == 1 else arith.muli(pix_idx, arith.constant(idx_ty, cdim))
                    )
                    for c in range(cdim):
                        val_c = math_d.fma(T_f, bg_vals[c], acc_f[c]) if has_bg else acc_f[c]
                        memref_d.store(
                            val_c,
                            out_rgb_ir,
                            [base_c if c == 0 else arith.addi(base_c, arith.constant(idx_ty, c))],
                        )
                    memref_d.store(arith.subf(c1_f32, T_f), out_alpha_ir, [pix_idx])
                    if compute_aux:
                        n_f = final_state[nor_off_st:acc_off_st]
                        p3 = arith.muli(pix_idx, arith.constant(idx_ty, 3))
                        memref_d.store(n_f[0], out_nor_ir, [p3])
                        memref_d.store(
                            n_f[1], out_nor_ir, [arith.addi(p3, arith.constant(idx_ty, 1))]
                        )
                        memref_d.store(
                            n_f[2], out_nor_ir, [arith.addi(p3, arith.constant(idx_ty, 2))]
                        )
                    if compute_median:
                        memref_d.store(final_state[3], out_med_ir, [pix_idx])
                    memref_d.store(dl_f[0] if distloss else c0_f32, out_dist_ir, [pix_idx])
                    if save_bwd_state:
                        memref_d.store(T_f, out_ft_ir, [pix_idx])
                        memref_d.store(dl_f[1] if distloss else c0_f32, out_awz_ir, [pix_idx])
                        memref_d.store(last_f, out_ll_ir, [pix_idx])
                    scf.yield_([])
                if use_split:
                    assert tile_lseg_ir is not None and s_ckpt_ir is not None
                    if_lseg = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, tid_i32, c0_i32))
                    with ir.InsertionPoint(if_lseg.then_block):
                        memref_d.store(
                            memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 1)]),
                            tile_lseg_ir,
                            [arith.index_cast(idx_ty, tg_ep)],
                        )
                        scf.yield_([])

            if use_fwd_split:
                assert (
                    part_buf_ir is not None and part_last_ir is not None and s_ckpt_ir is not None
                )
                is_sp_ep = arith.cmpi(
                    arith.CmpIPredicate.ne,
                    memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 4)]),
                    c0_i32,
                )
                raw_bid_ep = memref_d.load(s_ckpt_ir, [arith.constant(idx_ty, 3)])
                if_sp_ep = scf.IfOp(is_sp_ep, has_else=True)
                with ir.InsertionPoint(if_sp_ep.then_block):
                    T_f, last_f, alive_f = final_state[:3]
                    acc_f = final_state[acc_off_st:]
                    lx_t = arith.ori(
                        arith.shli(arith.andi(warp, c1_i32), arith.constant(i32, 3)),
                        arith.andi(lane, arith.constant(i32, 7)),
                    )
                    ly_t = arith.ori(
                        arith.shli(arith.shrui(warp, c1_i32), arith.constant(i32, 2)),
                        arith.shrui(lane, arith.constant(i32, 3)),
                    )
                    lpix64 = arith.extui(
                        i64, arith.ori(arith.shli(ly_t, arith.constant(i32, 4)), lx_t)
                    )
                    tbase64 = arith.muli(arith.extui(i64, raw_bid_ep), arith.constant(i64, n_pch))
                    c8_i64 = arith.constant(i64, 8)
                    part_vals = (
                        T_f,
                        *acc_f,
                        *(final_state[nor_off_st:acc_off_st] if compute_aux else ()),
                        *(final_state[dl_off_st:nor_off_st] if distloss else ()),
                    )
                    for ch_i, val_ch in enumerate(part_vals):
                        s64 = (
                            tbase64 if ch_i == 0 else arith.addi(tbase64, arith.constant(i64, ch_i))
                        )
                        off64 = arith.addi(arith.shli(s64, c8_i64), lpix64)
                        memref_d.store(val_ch, part_buf_ir, [arith.index_cast(idx_ty, off64)])
                    c_nohit = arith.constant(i32, 0x3FFFFFFF)
                    c_killed = arith.constant(i32, 0x40000000)
                    base_l = arith.select(
                        arith.cmpi(arith.CmpIPredicate.sge, last_f, c0_i32), last_f, c_nohit
                    )
                    l_enc = arith.select(alive_f, base_l, arith.ori(base_l, c_killed))
                    poff64 = arith.addi(arith.shli(arith.extui(i64, raw_bid_ep), c8_i64), lpix64)
                    memref_d.store(l_enc, part_last_ir, [arith.index_cast(idx_ty, poff64)])
                    scf.yield_([])
                with ir.InsertionPoint(if_sp_ep.else_block):
                    _emit_normal_epilogue()
                    scf.yield_([])
            else:
                _emit_normal_epilogue()
            _cta_stack.close()

        _run_fwd_2dgs(*ro_refs, *out_refs, *scratch_refs, tile_global_arg)

    if n_isects > 0:
        if use_aos:
            scratch_types: tuple[object, ...] = (
                plgpu.SMEM((2 * chunk_sz * aos_stride,), jnp.float32),
                plgpu.SMEM((2 * chunk_sz,), jnp.int32),
                plgpu.SMEM((24,), jnp.int32),
            )
        else:
            scratch_types = (
                plgpu.SMEM((chunk_sz,), jnp.int32),
                plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
                plgpu.SMEM((24,), jnp.int32),
            )
    else:
        scratch_types = ()

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((aux_pixels * 3,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((med_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
            *(
                (
                    jax.ShapeDtypeStruct((1,), jnp.int32),
                    jax.ShapeDtypeStruct((split_max_ckpts * 2,), jnp.int32),
                    jax.ShapeDtypeStruct((split_max_ckpts * n_ck_ch * 256,), jnp.float32),
                    jax.ShapeDtypeStruct((total_tiles,), jnp.int32),
                )
                if use_split
                else ()
            ),
            *(
                (
                    jax.ShapeDtypeStruct((int(fwd_split_max_tasks) * n_pch * 256,), jnp.float32),
                    jax.ShapeDtypeStruct((int(fwd_split_max_tasks) * 256,), jnp.int32),
                )
                if use_fwd_split
                else ()
            ),
        ),
        grid=((int(fwd_split_max_tasks) + total_tiles) if use_fwd_split else total_tiles,),
        input_output_aliases={n_ro: 8} if use_split else {},
        scratch_types=scratch_types,
        uninit_outputs=use_split,
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        pc_1d,
        packed_1d,
        *([tile_order_1d] if tile_order_1d is not None else ()),
        *(fwd_split_plan if (use_fwd_split and fwd_split_plan is not None) else ()),
        *([lax.optimization_barrier(jnp.zeros((1,), dtype=jnp.int32))] if use_split else ()),
    )


def _forward_2dgs_pallas(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    pc_1d: Array,
    *,
    packed_1d: Array | None = None,
    use_aos: bool = False,
    aos_stride: int = 20,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    distloss: bool,
    has_pair_count: bool,
    save_bwd_state: bool,
    precomputed_cofactors: bool = False,
    tile_order_1d: Array | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    compute_aux: bool = True,
    skip_median: bool = False,
):
    if tile_size == 16 and cdim <= 4:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        total_tiles_f = n_imgs * tw * th
        use_split_f = split_max_ckpts > 0 and use_aos and save_bwd_state and n_isects > 0
        fwd_seg_f = split_stride if use_split_f else _BWD_SPLIT_STRIDE
        hi_res_fwd_split = total_tiles_f >= 1024
        fs_min_len = _FWD_SPLIT_HI_MIN_LEN_2DGS if hi_res_fwd_split else _FWD_SPLIT_MIN_LEN_2DGS
        fs_tiles_cap = (
            _FWD_SPLIT_HI_MAX_TILES_2DGS if hi_res_fwd_split else _FWD_SPLIT_MAX_TILES_2DGS
        )
        fs_tasks_cap = (
            _FWD_SPLIT_HI_MAX_TASKS_2DGS if hi_res_fwd_split else _FWD_SPLIT_MAX_TASKS_2DGS
        )
        use_fwd_split = (
            use_aos
            and tile_order_1d is not None
            and ((not compute_aux) or skip_median)
            and (not has_mask)
            and 256 <= total_tiles_f <= 8192
            and n_isects >= fs_min_len * 4
        )
        fs_max_tiles = min(fs_tiles_cap, total_tiles_f)
        fs_max_tasks = min(fs_tasks_cap, max(cdiv(n_isects, fwd_seg_f), 1))
        fs_meta = fs_tinfo = fs_task = fs_flag = None
        if use_fwd_split:
            assert tile_order_1d is not None
            fs_meta, fs_tinfo, fs_task, fs_flag = _plan_fwd_split_2dgs(
                off_1d,
                pc_1d,
                tile_order_1d,
                total_tiles=total_tiles_f,
                n_isects=n_isects,
                has_pair_count=has_pair_count,
                fwd_seg=fwd_seg_f,
                min_len=fs_min_len,
                max_tiles=fs_max_tiles,
                max_tasks=fs_max_tasks,
            )
        raw_out = _forward_2dgs_pallas_fused(
            m2d_1d,
            rt_1d,
            col_1d,
            opa_1d,
            nor_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            pc_1d,
            packed_arg,
            n_imgs=n_imgs,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            distloss=distloss,
            has_pair_count=has_pair_count,
            save_bwd_state=save_bwd_state,
            use_aos=use_aos,
            aos_stride=aos_stride,
            precomputed_cofactors=precomputed_cofactors,
            tile_order_1d=tile_order_1d,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
            compute_aux=compute_aux,
            skip_median=skip_median,
            fwd_split_plan=(fs_meta, fs_task, fs_flag) if use_fwd_split else None,  # type: ignore[arg-type]
            fwd_split_max_tasks=fs_max_tasks if use_fwd_split else 0,
            fwd_split_seg=fwd_seg_f,
        )
        if use_fwd_split:
            assert fs_meta is not None and fs_tinfo is not None
            rgb, alpha, rnor, distort, med, ft, awz, ll = raw_out[:8]
            if use_split_f:
                ck_cnt, ck_meta, ck_buf, tlseg = raw_out[8:12]
                part_buf, part_last = raw_out[12:14]
            else:
                d_i32 = jnp.zeros((1,), dtype=jnp.int32)
                d_f32 = jnp.zeros((1,), dtype=jnp.float32)
                ck_cnt = ck_meta = tlseg = d_i32
                ck_buf = d_f32
                part_buf, part_last = raw_out[8:10]
            merged = _combine_fwd_split_2dgs(
                fs_meta,
                fs_tinfo,
                part_buf,
                part_last,
                bg_1d,
                rgb,
                alpha,
                rnor,
                distort,
                ft,
                awz,
                ll,
                ck_cnt,
                ck_meta,
                ck_buf,
                tlseg,
                n_imgs=n_imgs,
                width=width,
                height=height,
                tw=tw,
                th=th,
                cdim=cdim,
                has_bg=has_bg,
                compute_aux=compute_aux,
                distloss=distloss,
                save_bwd_state=save_bwd_state,
                use_split=use_split_f,
                split_max_ckpts=split_max_ckpts,
                fwd_seg=fwd_seg_f,
                max_tiles=fs_max_tiles,
            )
            rgb, alpha, rnor, distort, ft, awz, ll = merged[:7]
            if use_split_f:
                ck_cnt, ck_meta, ck_buf, tlseg = merged[7:11]
                return (rgb, alpha, rnor, distort, med, ft, awz, ll, ck_cnt, ck_meta, ck_buf, tlseg)
            return (rgb, alpha, rnor, distort, med, ft, awz, ll)
        return raw_out
    pixels = n_imgs * height * width
    bwd_pixels = pixels if save_bwd_state else 1
    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    target_w = 16
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, target_w)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, align_to(n_pix, 128))
    chunk_sz = _FWD_CHUNK_2DGS
    prefetch_col = cdim <= 8
    n_attr = 15 + (cdim if prefetch_col else 0)

    def kernel(
        m2d_ref,
        rt_ref,
        col_ref,
        opa_ref,
        nor_ref,
        off_ref,
        fid_ref,
        bg_ref,
        msk_ref,
        pc_ref,
        out_rgb_ref,
        out_alpha_ref,
        out_nor_ref,
        out_dist_ref,
        out_med_ref,
        out_ft_ref,
        out_awz_ref,
        out_ll_ref,
        s_idx_ref,
        s_attr_ref,
    ):
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        start = off_ref[tile_global]
        next_t = jnp.minimum(tile_global + jnp.int32(1), jnp.int32(total_tiles - 1))
        next_off = off_ref[next_t]
        last_end = (
            jnp.clip(pc_ref[jnp.int32(0)], jnp.int32(0), jnp.int32(n_isects))
            if has_pair_count
            else jnp.int32(n_isects)
        )
        end = jnp.where(tile_global + jnp.int32(1) < jnp.int32(total_tiles), next_off, last_end)
        if has_mask:
            end = jnp.where(
                mgpu_load(msk_ref, tile_global, upcast_i8_to_i32=True) != jnp.int32(0),
                end,
                start,
            )

        idx_flat = mgpu_arange(vec_n, jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        tile_ly = sub_y * jnp.int32(sub_h) + ly
        tile_lx = sub_x * jnp.int32(sub_w) + lx
        ys = ty * jnp.int32(tile_size) + tile_ly
        xs = tx * jnp.int32(tile_size) + tile_lx
        in_img = (
            (idx_flat < jnp.int32(n_pix))
            & (tile_ly < jnp.int32(tile_size))
            & (tile_lx < jnp.int32(tile_size))
            & (ys < jnp.int32(height))
            & (xs < jnp.int32(width))
        )
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs
        px_f = xs.astype(jnp.float32) + jnp.float32(0.5)
        py_f = ys.astype(jnp.float32) + jnp.float32(0.5)

        z1d = mgpu_zeros(vec_n, jnp.float32)
        acc0 = tuple(z1d for _ in range(cdim))
        t0 = mgpu_full(vec_n, jnp.float32(1.0), jnp.float32)
        alive0 = in_img
        last0 = mgpu_full(vec_n, jnp.int32(-1), jnp.int32)
        dist0 = z1d if distloss else jnp.float32(0.0)
        awz0 = z1d if distloss else jnp.float32(0.0)

        fwd_fields: list[tuple[bool, object, int, int, float]] = [
            *((False, rt_ref, 9, m_i, 0.0) for m_i in range(9)),
            (False, m2d_ref, 2, 0, 0.0),
            (False, m2d_ref, 2, 1, 0.0),
            (False, opa_ref, 1, 0, 0.0),
            *((False, nor_ref, 3, n_i, 0.0) for n_i in range(3)),
        ]
        if prefetch_col:
            for c in range(cdim):
                fwd_fields.append((False, col_ref, cdim, c, 0.0))

        def cond(carry):
            idx = carry[0]
            alive = carry[9]
            return (idx < end) & mgpu_any_cta(alive)

        def body(carry):
            idx, acc, n0, n1, n2, T, distort, accum_wz, med_d, alive, last_local = carry
            mgpu_prefetch_chunk_to_smem(
                fid_ref,
                s_idx_ref,
                s_attr_ref,
                base_step=idx,
                start=start,
                end_or_last=end,
                chunk_sz=chunk_sz,
                reverse=False,
                field_specs=fwd_fields,
            )

            def step_k(k, st):
                acc_s, n0_s, n1_s, n2_s, T_s, dist_s, awz_s, med_s, alive_s, last_s = st
                cur = idx + jnp.int32(k)
                g = mgpu_smem_load_scalar(s_idx_ref, k)
                g_ok = g >= jnp.int32(0)
                gs = jnp.maximum(g, jnp.int32(0))
                k_i32 = jnp.int32(k)
                m00 = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                m01 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                m02 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                m10 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                m11 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                m12 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                m20 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                m21 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                m22 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)

                hu0 = px_f * m20 - m00
                hu1 = px_f * m21 - m01
                hu2 = px_f * m22 - m02
                hv0 = py_f * m20 - m10
                hv1 = py_f * m21 - m11
                hv2 = py_f * m22 - m12
                zx = hu1 * hv2 - hu2 * hv1
                zy = hu2 * hv0 - hu0 * hv2
                zz = hu0 * hv1 - hu1 * hv0
                zz_ok = jnp.abs(zz) > jnp.float32(1e-12)
                inv_zz = jnp.float32(1.0) / jnp.where(zz_ok, zz, jnp.float32(1.0))
                u = zx * inv_zz
                v = zy * inv_zz
                gw_3d = u * u + v * v

                mx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                dx = mx - px_f
                dy = my - py_f
                gw_2d = jnp.float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                sigma = jnp.float32(0.5) * jnp.minimum(gw_3d, gw_2d)

                op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(11 * chunk_sz) + k_i32)
                alpha = jnp.minimum(
                    jnp.float32(MAX_ALPHA),
                    op * jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0))),
                )
                hit = (
                    alive_s
                    & g_ok
                    & zz_ok
                    & (sigma >= jnp.float32(0.0))
                    & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                )
                next_T = T_s * (jnp.float32(1.0) - alpha)
                keep = next_T > jnp.float32(TRANSMITTANCE_THRESHOLD)
                contrib = hit & keep
                fac = jnp.where(contrib, alpha * T_s, jnp.float32(0.0))

                base_c = gs * jnp.int32(cdim)
                acc_list = []
                z_g = jnp.float32(0.0)
                for c in range(cdim):
                    cv = (
                        mgpu_smem_load_scalar(s_attr_ref, jnp.int32((15 + c) * chunk_sz) + k_i32)
                        if prefetch_col
                        else col_ref[base_c + jnp.int32(c)]
                    )
                    acc_list.append(acc_s[c] + fac * cv)
                    if c == cdim - 1:
                        z_g = cv
                nor0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(12 * chunk_sz) + k_i32)
                nor1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(13 * chunk_sz) + k_i32)
                nor2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(14 * chunk_sz) + k_i32)
                n0_n = n0_s + fac * nor0
                n1_n = n1_s + fac * nor1
                n2_n = n2_s + fac * nor2
                if distloss:
                    distort_n = dist_s + jnp.float32(2.0) * (
                        fac * z_g * (jnp.float32(1.0) - T_s) - fac * awz_s
                    )
                    accum_wz_n = awz_s + fac * z_g
                else:
                    distort_n = dist_s
                    accum_wz_n = awz_s
                med_n = jnp.where(contrib & (T_s > jnp.float32(0.5)), z_g, med_s)
                T_n = jnp.where(contrib, next_T, T_s)
                last_n = jnp.where(contrib, cur - start, last_s)
                alive_n = jnp.where(hit, keep, alive_s & g_ok)
                return (
                    tuple(acc_list),
                    n0_n,
                    n1_n,
                    n2_n,
                    T_n,
                    distort_n,
                    accum_wz_n,
                    med_n,
                    alive_n,
                    last_n,
                )

            st_n = lax.fori_loop(
                0,
                chunk_sz,
                step_k,
                (acc, n0, n1, n2, T, distort, accum_wz, med_d, alive, last_local),
            )
            return (idx + jnp.int32(chunk_sz), *st_n)

        if n_isects > 0:
            _, acc, n0, n1, n2, T, distort, accum_wz, med_d, _, last_local = lax.while_loop(
                cond, body, (start, acc0, z1d, z1d, z1d, t0, dist0, awz0, z1d, alive0, last0)
            )
        else:
            acc, n0, n1, n2, T, distort, accum_wz, med_d, last_local = (
                acc0,
                z1d,
                z1d,
                z1d,
                t0,
                dist0,
                awz0,
                z1d,
                last0,
            )

        for c in range(cdim):
            val = acc[c]
            if has_bg:
                val = val + T * bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
            mgpu_store(out_rgb_ref, pix_idx * jnp.int32(cdim) + jnp.int32(c), val, mask=in_img)
        mgpu_store(out_alpha_ref, pix_idx, jnp.float32(1.0) - T, mask=in_img)
        mgpu_store(out_nor_ref, pix_idx * jnp.int32(3), n0, mask=in_img)
        mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), n1, mask=in_img)
        mgpu_store(out_nor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), n2, mask=in_img)
        mgpu_store(out_dist_ref, pix_idx, distort if distloss else z1d, mask=in_img)
        mgpu_store(out_med_ref, pix_idx, med_d, mask=in_img)
        if save_bwd_state:
            mgpu_store(out_ft_ref, pix_idx, T, mask=in_img)
            mgpu_store(out_awz_ref, pix_idx, accum_wz if distloss else z1d, mask=in_img)
            mgpu_store(out_ll_ref, pix_idx, last_local, mask=in_img)

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((pixels * cdim,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels * 3,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.float32),
            jax.ShapeDtypeStruct((bwd_pixels,), jnp.int32),
        ),
        grid=(total_tiles, subs_per_tile),
        scratch_types=(
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
        ),
        compiler_params=None,
    )(m2d_1d, rt_1d, col_1d, opa_1d, nor_1d, off_1d, fid_1d, bg_1d, msk_1d, pc_1d)


def _backward_2dgs_pallas(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    off_1d: Array,
    fid_1d: Array,
    bg_1d: Array,
    msk_1d: Array,
    ft_1d: Array,
    awz_1d: Array,
    ll_1d: Array,
    v_rgb_1d: Array,
    v_alpha_1d: Array,
    v_rnor_1d: Array,
    v_dist_1d: Array,
    *,
    packed_1d: Array | None = None,
    use_aos: bool = False,
    aos_stride: int = 20,
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    distloss: bool,
    absgrad: bool,
    has_normal_grad: bool = True,
    has_alpha_grad: bool = True,
    gid_slot: int | None = None,
    tile_order_1d: Array | None = None,
    split_state: tuple[Array, Array, Array, Array, Array, Array, Array] | None = None,
    split_max_ckpts: int = 0,
    split_stride: int = _BWD_SPLIT_STRIDE,
    ckpt_has_dist: bool = False,
    ckpt_has_nor: bool = True,
    zero_radii_1d: Array | None = None,
    zero_words: bool = False,
    dep_split: bool = False,
    mask_sh_grad: bool = False,
):
    """2DGS backward. ``dep_split`` (fused 16x16 AoS path only) returns the last feature
    channel's gradient as an eighth output and the other channels in the color gradient.
    With ``zero_words``, ``zero_radii_1d`` holds visibility words (one per 32 rows)."""
    m_alloc = max(m_count, 1)
    bg_alloc = n_imgs * cdim if has_bg else 1
    fused_16 = tile_size == 16 and cdim <= 4
    assert not dep_split or (fused_16 and use_aos)
    col_dim = cdim - 1 if dep_split else cdim
    alloc_nor = has_normal_grad or not fused_16
    nor_alloc = m_alloc * 3 if alloc_nor else 1

    if n_isects == 0 and not has_bg:
        empty = (
            jnp.zeros((m_alloc * 2,), dtype=jnp.float32),
            jnp.zeros((m_alloc * 9,), dtype=jnp.float32),
            jnp.zeros((m_alloc * col_dim,), dtype=jnp.float32),
            jnp.zeros((m_alloc,), dtype=jnp.float32),
            jnp.zeros((m_alloc * 3,), dtype=jnp.float32),
            jnp.zeros((m_alloc * 2,), dtype=jnp.float32),
            jnp.zeros((bg_alloc,), dtype=jnp.float32),
        )
        return (*empty, jnp.zeros((m_alloc,), dtype=jnp.float32)) if dep_split else empty

    zero_sizes = [
        m_alloc * 2,
        m_alloc * 9,
        m_alloc * col_dim,
        m_alloc,
        nor_alloc,
        m_alloc * 2,
    ]
    row_mults = [2, 9, col_dim, -1, 3 if alloc_nor else 0, 2]
    if has_bg:
        zero_sizes.append(bg_alloc)
        row_mults.append(0)
    if dep_split:
        zero_sizes.append(m_alloc)
        row_mults.append(1)
    if mask_sh_grad and zero_radii_1d is not None:
        # Keep gradient buffers out of the forward sort/pack live set.
        zero_radii_1d, v_rgb_1d = jax.lax.optimization_barrier((zero_radii_1d, v_rgb_1d))
    zero_bufs = (
        mgpu_zero_buffers_warp32(
            zero_sizes, row_mults, zero_radii_1d, m_count, vis_words=zero_words
        )
        if zero_radii_1d is not None and m_count > 0
        else mgpu_zero_buffers(zero_sizes)
    )

    if tile_size == 16 and cdim <= 4:
        packed_arg = jnp.zeros((1,), dtype=jnp.float32) if packed_1d is None else packed_1d
        return _backward_2dgs_pallas_fused(
            m2d_1d,
            rt_1d,
            col_1d,
            opa_1d,
            nor_1d,
            off_1d,
            fid_1d,
            bg_1d,
            msk_1d,
            ft_1d,
            awz_1d,
            ll_1d,
            v_rgb_1d,
            v_alpha_1d,
            v_rnor_1d,
            v_dist_1d,
            packed_arg,
            zero_bufs,
            zero_sizes=zero_sizes,
            n_imgs=n_imgs,
            width=width,
            height=height,
            tw=tw,
            th=th,
            n_isects=n_isects,
            cdim=cdim,
            has_bg=has_bg,
            has_mask=has_mask,
            distloss=distloss,
            absgrad=absgrad,
            use_aos=use_aos,
            aos_stride=aos_stride,
            has_normal_grad=has_normal_grad,
            has_alpha_grad=has_alpha_grad,
            gid_slot=gid_slot,
            tile_order_1d=tile_order_1d,
            split_state=split_state,
            split_max_ckpts=split_max_ckpts,
            split_stride=split_stride,
            ckpt_has_dist=ckpt_has_dist,
            ckpt_has_nor=ckpt_has_nor,
            dep_split=dep_split,
            mask_sh_grad=mask_sh_grad,
        )

    num_tiles_per_img = tw * th
    total_tiles = n_imgs * num_tiles_per_img
    # 8x16 sub-tile activates all 128 threads in the warpgroup while keeping register pressure compact
    sub_h, sub_w, subs_y, subs_x = _subtile_shape(tile_size, 8, 16)
    subs_per_tile = subs_y * subs_x
    n_pix = sub_h * sub_w
    vec_n = max(128, align_to(n_pix, 128))
    chunk_sz = _BWD_CHUNK_2DGS
    prefetch_col = cdim <= 8
    batch_col = cdim <= 8
    n_attr = 15 + (cdim if prefetch_col else 0)
    n_grad = 17 + (cdim if batch_col else 0)
    n_ro = 16
    n_grad_bufs = len(zero_sizes)

    def kernel(*k_args):
        (
            m2d_ref,
            rt_ref,
            col_ref,
            opa_ref,
            nor_ref,
            off_ref,
            fid_ref,
            bg_ref,
            msk_ref,
            ft_ref,
            awz_ref,
            ll_ref,
            vrgb_ref,
            va_ref,
            vnor_ref,
            vdist_ref,
        ) = k_args[:n_ro]
        out_refs = k_args[n_ro + n_grad_bufs : n_ro + 2 * n_grad_bufs]
        s_idx_ref, s_attr_ref, s_grad_ref = k_args[n_ro + 2 * n_grad_bufs :]
        g_m2d_ref, g_rt_ref, g_col_ref, g_opa_ref, g_nor_ref, g_den_ref = out_refs[:6]
        g_bg_ref = out_refs[6] if has_bg else None
        tile_global = mgpu_program_id(0)
        sub_id = mgpu_program_id(1)
        sub_y = sub_id // jnp.int32(subs_x)
        sub_x = sub_id % jnp.int32(subs_x)
        img_id = tile_global // jnp.int32(num_tiles_per_img)
        tile_local = tile_global % jnp.int32(num_tiles_per_img)
        ty = tile_local // jnp.int32(tw)
        tx = tile_local % jnp.int32(tw)

        idx_flat = mgpu_arange(vec_n, jnp.int32)
        ly = idx_flat // jnp.int32(sub_w)
        lx = idx_flat % jnp.int32(sub_w)
        tile_ly = sub_y * jnp.int32(sub_h) + ly
        tile_lx = sub_x * jnp.int32(sub_w) + lx
        ys = ty * jnp.int32(tile_size) + tile_ly
        xs = tx * jnp.int32(tile_size) + tile_lx
        in_img = (
            (idx_flat < jnp.int32(n_pix))
            & (tile_ly < jnp.int32(tile_size))
            & (tile_lx < jnp.int32(tile_size))
            & (ys < jnp.int32(height))
            & (xs < jnp.int32(width))
        )
        pix_idx = (img_id * jnp.int32(height) + ys) * jnp.int32(width) + xs
        px_f = xs.astype(jnp.float32) + jnp.float32(0.5)
        py_f = ys.astype(jnp.float32) + jnp.float32(0.5)

        start = off_ref[tile_global]
        my_last = mgpu_load(ll_ref, pix_idx, mask=in_img, other=jnp.int32(-1))
        if has_mask:
            msk_ok = mgpu_load(msk_ref, tile_global, upcast_i8_to_i32=True) != jnp.int32(0)
            my_last = lax.cond(
                msk_ok,
                lambda x: x,
                lambda _: mgpu_full(vec_n, jnp.int32(-1), jnp.int32),
                my_last,
            )
        T_final = mgpu_load(ft_ref, pix_idx, mask=in_img, other=jnp.float32(1.0))
        v_a = mgpu_load(va_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
        if distloss:
            accum_wz = mgpu_load(awz_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
            v_d = mgpu_load(vdist_ref, pix_idx, mask=in_img, other=jnp.float32(0.0))
        else:
            accum_wz = jnp.float32(0.0)
            v_d = jnp.float32(0.0)
        vn0 = mgpu_load(vnor_ref, pix_idx * jnp.int32(3), mask=in_img, other=jnp.float32(0.0))
        vn1 = mgpu_load(
            vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(1), mask=in_img, other=jnp.float32(0.0)
        )
        vn2 = mgpu_load(
            vnor_ref, pix_idx * jnp.int32(3) + jnp.int32(2), mask=in_img, other=jnp.float32(0.0)
        )
        vr = tuple(
            mgpu_load(
                vrgb_ref,
                pix_idx * jnp.int32(cdim) + jnp.int32(c),
                mask=in_img,
                other=jnp.float32(0.0),
            )
            for c in range(cdim)
        )
        z1d = mgpu_zeros(vec_n, jnp.float32)
        bg_dot = z1d
        if has_bg:
            for c in range(cdim):
                bg_c = bg_ref[img_id * jnp.int32(cdim) + jnp.int32(c)]
                bg_dot = bg_dot + bg_c * vr[c]
                bg_grad = jnp.sum(jnp.where(in_img, T_final * vr[c], jnp.float32(0.0)))
                mgpu_atomic_add(
                    g_bg_ref,
                    img_id * jnp.int32(cdim) + jnp.int32(c),
                    bg_grad,
                    mask=(bg_grad != jnp.float32(0.0)),
                )
        tf_vabg = T_final * (v_a - bg_dot) if has_bg else T_final * v_a

        bwd_fields: list[tuple[bool, object, int, int, float]] = [
            *((False, rt_ref, 9, m_i, 0.0) for m_i in range(9)),
            (False, m2d_ref, 2, 0, 0.0),
            (False, m2d_ref, 2, 1, 0.0),
            (False, opa_ref, 1, 0, 0.0),
            *((False, nor_ref, 3, n_i, 0.0) for n_i in range(3)),
        ]
        if prefetch_col:
            for c in range(cdim):
                bwd_fields.append((False, col_ref, cdim, c, 0.0))

        flush_specs: list[tuple[int, bool, object, int, int]] = [
            (0, False, g_m2d_ref, 2, 0),
            (1, False, g_m2d_ref, 2, 1),
            *((2 + m_i, False, g_rt_ref, 9, m_i) for m_i in range(9)),
            (11, False, g_opa_ref, 1, 0),
            *((12 + n_i, False, g_nor_ref, 3, n_i) for n_i in range(3)),
            (15, False, g_den_ref, 2, 0),
            (16, False, g_den_ref, 2, 1),
        ]
        if batch_col:
            for c in range(cdim):
                flush_specs.append((17 + c, False, g_col_ref, cdim, c))

        if n_isects > 0:
            block_max_last = jnp.max(my_last)
            buf0 = tuple(z1d for _ in range(cdim))
            suf_w0 = z1d if distloss else jnp.float32(0.0)
            suf_wz0 = z1d if distloss else jnp.float32(0.0)
            buf_dist0 = z1d if distloss else jnp.float32(0.0)
            last_isect = max(n_isects - 1, 0)

            def cond(carry):
                return carry[0] >= jnp.int32(0)

            def body(carry):
                base_step, T, buf, bn0, bn1, bn2, suf_w, suf_wz, buf_dist = carry
                mgpu_prefetch_chunk_to_smem(
                    fid_ref,
                    s_idx_ref,
                    s_attr_ref,
                    base_step=base_step,
                    start=start,
                    end_or_last=jnp.int32(last_isect),
                    chunk_sz=chunk_sz,
                    reverse=True,
                    field_specs=bwd_fields,
                    s_grad=s_grad_ref,
                    n_grad_rows=n_grad,
                    grad_warps=4,
                )

                def inner(k, st):
                    T_s, buf_s, bn0_s, bn1_s, bn2_s, suf_w_s, suf_wz_s, buf_dist_s, any_c = st
                    step = base_step - jnp.int32(k)
                    k_i32 = jnp.int32(k)
                    g = mgpu_smem_load_scalar(s_idx_ref, k_i32)
                    gs = jnp.maximum(g, jnp.int32(0))
                    m00 = mgpu_smem_load_scalar(s_attr_ref, k_i32)
                    m01 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(chunk_sz) + k_i32)
                    m02 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(2 * chunk_sz) + k_i32)
                    m10 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(3 * chunk_sz) + k_i32)
                    m11 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(4 * chunk_sz) + k_i32)
                    m12 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(5 * chunk_sz) + k_i32)
                    m20 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(6 * chunk_sz) + k_i32)
                    m21 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(7 * chunk_sz) + k_i32)
                    m22 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(8 * chunk_sz) + k_i32)

                    hu0 = px_f * m20 - m00
                    hu1 = px_f * m21 - m01
                    hu2 = px_f * m22 - m02
                    hv0 = py_f * m20 - m10
                    hv1 = py_f * m21 - m11
                    hv2 = py_f * m22 - m12
                    zx = hu1 * hv2 - hu2 * hv1
                    zy = hu2 * hv0 - hu0 * hv2
                    zz = hu0 * hv1 - hu1 * hv0
                    zz_ok = jnp.abs(zz) > jnp.float32(1e-12)
                    inv_zz = jnp.float32(1.0) / jnp.where(zz_ok, zz, jnp.float32(1.0))
                    u = zx * inv_zz
                    v = zy * inv_zz
                    gw_3d = u * u + v * v

                    mx = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(9 * chunk_sz) + k_i32)
                    my = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(10 * chunk_sz) + k_i32)
                    dx = mx - px_f
                    dy = my - py_f
                    gw_2d = jnp.float32(FILTER_INV_SQUARE_2DGS) * (dx * dx + dy * dy)
                    use_3d = gw_3d <= gw_2d
                    sigma = jnp.float32(0.5) * jnp.where(use_3d, gw_3d, gw_2d)
                    vis = jnp.exp2(jnp.float32(_NEG_LOG2E) * jnp.maximum(sigma, jnp.float32(0.0)))
                    op = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(11 * chunk_sz) + k_i32)
                    raw_alpha = op * vis
                    alpha = jnp.minimum(jnp.float32(MAX_ALPHA), raw_alpha)
                    hit = (
                        (g >= jnp.int32(0))
                        & in_img
                        & (step <= my_last)
                        & zz_ok
                        & (sigma >= jnp.float32(0.0))
                        & (alpha >= jnp.float32(ALPHA_THRESHOLD))
                    )
                    any_hit = mgpu_any_cta(hit)

                    def _do_hit(_):
                        ra = jnp.float32(1.0) / jnp.maximum(
                            jnp.float32(MIN_ONE_MINUS_ALPHA), jnp.float32(1.0) - alpha
                        )
                        T_b = jnp.where(hit, T_s * ra, T_s)
                        fac = jnp.where(hit, alpha * T_b, jnp.float32(0.0))
                        va_term = tf_vabg * ra

                        base_c = gs * jnp.int32(cdim)
                        buf_list = []
                        col_grad_vecs = []
                        gc_last = z1d
                        z_g = jnp.float32(0.0)
                        for c in range(cdim):
                            col_c = (
                                mgpu_smem_load_scalar(
                                    s_attr_ref, jnp.int32((15 + c) * chunk_sz) + k_i32
                                )
                                if prefetch_col
                                else col_ref[base_c + jnp.int32(c)]
                            )
                            gc_pix = fac * vr[c]
                            if distloss and c == cdim - 1:
                                z_g = col_c
                                gc_last = gc_pix
                                if batch_col:
                                    col_grad_vecs.append(z1d)
                            else:
                                if batch_col:
                                    col_grad_vecs.append(gc_pix)
                                else:
                                    gc_sum = jnp.sum(gc_pix)
                                    mgpu_atomic_add(
                                        g_col_ref,
                                        base_c + jnp.int32(c),
                                        gc_sum,
                                        mask=(gc_sum != jnp.float32(0.0)),
                                    )
                            va_term = va_term + (col_c * T_b - buf_s[c] * ra) * vr[c]
                            buf_list.append(buf_s[c] + col_c * fac)

                        nor0 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(12 * chunk_sz) + k_i32)
                        nor1 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(13 * chunk_sz) + k_i32)
                        nor2 = mgpu_smem_load_scalar(s_attr_ref, jnp.int32(14 * chunk_sz) + k_i32)
                        gn0_p = fac * vn0
                        gn1_p = fac * vn1
                        gn2_p = fac * vn2
                        va_term = (
                            va_term
                            + (nor0 * T_b - bn0_s * ra) * vn0
                            + (nor1 * T_b - bn1_s * ra) * vn1
                            + (nor2 * T_b - bn2_s * ra) * vn2
                        )
                        bn0_n = bn0_s + nor0 * fac
                        bn1_n = bn1_s + nor1 * fac
                        bn2_n = bn2_s + nor2 * fac

                        if distloss:
                            pref_w = jnp.float32(1.0) - T_b
                            pref_wz = accum_wz - suf_wz_s - fac * z_g
                            dD_dw = jnp.float32(2.0) * (
                                z_g * pref_w - pref_wz + suf_wz_s - z_g * suf_w_s
                            )
                            dD_dz = jnp.float32(2.0) * fac * (pref_w - suf_w_s)
                            va_term = va_term + v_d * (T_b * dD_dw - ra * buf_dist_s)
                            gc_last = gc_last + v_d * dD_dz
                            if batch_col:
                                col_grad_vecs[cdim - 1] = gc_last
                            else:
                                gc_last_sum = jnp.sum(gc_last)
                                mgpu_atomic_add(
                                    g_col_ref,
                                    base_c + jnp.int32(cdim - 1),
                                    gc_last_sum,
                                    mask=(gc_last_sum != jnp.float32(0.0)),
                                )
                            suf_w_n = suf_w_s + fac
                            suf_wz_n = suf_wz_s + fac * z_g
                            buf_dist_n = buf_dist_s + fac * dD_dw
                        else:
                            suf_w_n, suf_wz_n, buf_dist_n = suf_w_s, suf_wz_s, buf_dist_s

                        unclamped = hit & (raw_alpha <= jnp.float32(MAX_ALPHA))
                        va_m = jnp.where(unclamped, va_term, jnp.float32(0.0))
                        gop_p = vis * va_m

                        v_sigma = jnp.float32(-1.0) * raw_alpha * va_m
                        v_sig_3d = jnp.where(use_3d, v_sigma, jnp.float32(0.0))
                        v_sig_2d = jnp.where(use_3d, jnp.float32(0.0), v_sigma)

                        v_u = v_sig_3d * u
                        v_v = v_sig_3d * v
                        v_zx = v_u * inv_zz
                        v_zy = v_v * inv_zz
                        v_zz = (jnp.float32(0.0) - (v_u * u + v_v * v)) * inv_zz
                        v_hu0 = hv1 * v_zz - hv2 * v_zy
                        v_hu1 = hv2 * v_zx - hv0 * v_zz
                        v_hu2 = hv0 * v_zy - hv1 * v_zx
                        v_hv0 = v_zy * hu2 - v_zz * hu1
                        v_hv1 = v_zz * hu0 - v_zx * hu2
                        v_hv2 = v_zx * hu1 - v_zy * hu0

                        grt0_p = jnp.float32(0.0) - v_hu0
                        grt1_p = jnp.float32(0.0) - v_hu1
                        grt2_p = jnp.float32(0.0) - v_hu2
                        grt3_p = jnp.float32(0.0) - v_hv0
                        grt4_p = jnp.float32(0.0) - v_hv1
                        grt5_p = jnp.float32(0.0) - v_hv2
                        grt6_p = px_f * v_hu0 + py_f * v_hv0
                        grt7_p = px_f * v_hu1 + py_f * v_hv1
                        grt8_p = px_f * v_hu2 + py_f * v_hv2

                        gmx_pix = v_sig_2d * jnp.float32(FILTER_INV_SQUARE_2DGS) * dx
                        gmy_pix = v_sig_2d * jnp.float32(FILTER_INV_SQUARE_2DGS) * dy

                        if absgrad:
                            v_px = v_hu0 * m20 + v_hu1 * m21 + v_hu2 * m22
                            v_py = v_hv0 * m20 + v_hv1 * m21 + v_hv2 * m22
                            gdx_p = jnp.abs(jnp.where(use_3d, jnp.float32(0.0) - v_px, gmx_pix))
                            gdy_p = jnp.abs(jnp.where(use_3d, jnp.float32(0.0) - v_py, gmy_pix))
                        else:
                            gdx_p = m20 * grt0_p + m21 * grt1_p + m22 * grt2_p + gmx_pix
                            gdy_p = m20 * grt3_p + m21 * grt4_p + m22 * grt5_p + gmy_pix

                        pack_vecs = [
                            gmx_pix,
                            gmy_pix,
                            grt0_p,
                            grt1_p,
                            grt2_p,
                            grt3_p,
                            grt4_p,
                            grt5_p,
                            grt6_p,
                            grt7_p,
                            grt8_p,
                            gop_p,
                            gn0_p,
                            gn1_p,
                            gn2_p,
                            gdx_p,
                            gdy_p,
                            *col_grad_vecs,
                        ]
                        mgpu_warp_reduce_store_pack(
                            s_grad_ref, k, chunk_sz, pack_vecs, active_mask=hit
                        )

                        return (
                            T_b,
                            tuple(buf_list),
                            bn0_n,
                            bn1_n,
                            bn2_n,
                            suf_w_n,
                            suf_wz_n,
                            buf_dist_n,
                            any_c | any_hit,
                        )

                    return lax.cond(any_hit, _do_hit, lambda _: st, None)

                init_st = (T, buf, bn0, bn1, bn2, suf_w, suf_wz, buf_dist, jnp.bool_(False))
                (
                    T_n,
                    buf_n,
                    bn0_n,
                    bn1_n,
                    bn2_n,
                    suf_w_n,
                    suf_wz_n,
                    buf_dist_n,
                    chunk_any,
                ) = lax.fori_loop(0, chunk_sz, inner, init_st)

                def _flush(_):
                    mgpu_flush_smem_atomics(
                        s_idx_ref,
                        s_grad_ref,
                        chunk_sz=chunk_sz,
                        flush_specs=flush_specs,
                        grad_warps=4,
                    )
                    return None

                lax.cond(chunk_any, _flush, lambda _: None, None)
                return (
                    base_step - jnp.int32(chunk_sz),
                    T_n,
                    buf_n,
                    bn0_n,
                    bn1_n,
                    bn2_n,
                    suf_w_n,
                    suf_wz_n,
                    buf_dist_n,
                )

            lax.while_loop(
                cond,
                body,
                (block_max_last, T_final, buf0, z1d, z1d, z1d, suf_w0, suf_wz0, buf_dist0),
            )

    res = mgpu_call(
        kernel,
        out_shape=tuple(jax.ShapeDtypeStruct((sz,), jnp.float32) for sz in zero_sizes),
        grid=(total_tiles, subs_per_tile),
        input_output_aliases={n_ro + i: i for i in range(n_grad_bufs)},
        scratch_types=(
            plgpu.SMEM((chunk_sz,), jnp.int32),
            plgpu.SMEM((n_attr * chunk_sz,), jnp.float32),
            plgpu.SMEM((4 * n_grad * chunk_sz,), jnp.float32),
        ),
        compiler_params=None,
    )(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
        off_1d,
        fid_1d,
        bg_1d,
        msk_1d,
        ft_1d,
        awz_1d,
        ll_1d,
        v_rgb_1d,
        v_alpha_1d,
        v_rnor_1d,
        v_dist_1d,
        *zero_bufs,
    )
    gm, grt, gcol, gop, gnor, gden = res[:6]
    gbg = res[6] if has_bg else jnp.zeros((1,), dtype=jnp.float32)
    return gm, grt, gcol, gop, gnor, gden, gbg


@functools.partial(
    jax.custom_vjp,
    nondiff_argnums=tuple(range(16, 39)),
)
@vary_outputs
def _rast2d_pallas_op(
    m2d,
    rt,
    col,
    dep,
    opa,
    nor,
    den,
    bg,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    vis_ord,
    vis_cnt,
    rad_a,
    compact_aos,
    m_count: int,
    n_imgs: int,
    width: int,
    height: int,
    tile_size: int,
    tw: int,
    th: int,
    n_isects: int,
    cdim: int,
    has_bg: bool,
    has_mask: bool,
    distloss: bool,
    absgrad: bool,
    has_pair_count: bool,
    has_compact_vis: bool,
    has_radii: bool,
    has_zero_radii: bool,
    compute_aux: bool,
    skip_median: bool,
    has_prepacked_aos: bool,
    mask_sh_grad: bool,
    dep_split: bool,
    zero_words: bool,
):
    del den, absgrad, has_zero_radii, zero_words, mask_sh_grad
    m2d_1d = m2d.reshape(-1)
    rt_1d = rt.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    nor_1d = nor.reshape(-1)
    aos_stride = _aos_stride_2dgs(cdim)
    use_aos = (
        has_compact_vis
        or has_prepacked_aos
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, False)
    )
    packed_1d = (
        compact_aos
        if has_prepacked_aos
        else (
            _pack_aos_2dgs_pallas(
                m2d_1d,
                rt_1d,
                col_1d,
                opa_1d,
                nor_1d,
                m_count=m_count,
                cdim=cdim,
                aos_stride=aos_stride,
                precompute_cofactors=True,
                vis_order_1d=vis_ord if has_compact_vis else None,
                vis_count_1d=vis_cnt if has_compact_vis else None,
                radii_1d=rad_a if has_radii else None,
                dep_1d=dep.reshape(-1) if dep_split else None,
            )
            if use_aos
            else jnp.zeros((1,), dtype=jnp.float32)
        )
    )
    total_tiles = n_imgs * tw * th
    use_lpt_fwd = (
        tile_size == 16
        and cdim <= 4
        and 256 <= total_tiles <= 32768
        and n_isects >= total_tiles * 64
    )
    tile_order_1d = (
        mgpu_build_tile_order_lpt(
            off_a,
            pc_a,
            n_imgs=n_imgs,
            th=th,
            tw=tw,
            n_isects=n_isects,
            has_pair_count=has_pair_count,
        )
        if use_lpt_fwd
        else None
    )
    rgb, alpha, rnor, distort, med, _, _, _ = _forward_2dgs_pallas(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        distloss=distloss,
        has_pair_count=has_pair_count,
        save_bwd_state=False,
        precomputed_cofactors=use_aos and not has_prepacked_aos,
        tile_order_1d=tile_order_1d,
        compute_aux=compute_aux,
        skip_median=skip_median,
    )
    eff_aux = compute_aux or not (tile_size == 16 and cdim <= 4)
    eff_med = (compute_aux and not skip_median) or not (tile_size == 16 and cdim <= 4)
    z0_f32 = jnp.zeros((), dtype=jnp.float32)
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3)
        if eff_aux
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 3)),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1)
        if eff_med
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 1)),
    )


def _rast2d_pallas_fwd(
    m2d,
    rt,
    col,
    dep,
    opa,
    nor,
    den,
    bg,
    off_a,
    fid_a,
    msk_a,
    pc_a,
    vis_ord,
    vis_cnt,
    rad_a,
    compact_aos,
    m_count,
    n_imgs,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    distloss,
    absgrad,
    has_pair_count,
    has_compact_vis,
    has_radii,
    has_zero_radii,
    compute_aux,
    skip_median,
    has_prepacked_aos,
    mask_sh_grad,
    dep_split,
    zero_words,
):
    del den, absgrad, zero_words
    m2d = m2d.value
    rt = rt.value
    col = col.value
    dep = dep.value
    opa = opa.value
    nor = nor.value
    bg = bg.value
    off_a = off_a.value
    fid_a = fid_a.value
    msk_a = msk_a.value
    pc_a = pc_a.value
    vis_ord_v = vis_ord.value
    vis_cnt_v = vis_cnt.value
    rad_v = rad_a.value
    m2d_1d = m2d.reshape(-1)
    rt_1d = rt.reshape(-1)
    col_1d = col.reshape(-1)
    opa_1d = opa.reshape(-1)
    nor_1d = nor.reshape(-1)
    aos_stride = _aos_stride_2dgs(cdim)
    use_aos = (
        has_compact_vis
        or has_prepacked_aos
        or mask_sh_grad
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    )
    gid_slot = _aos_gid_slot_2dgs(cdim, aos_stride) if has_compact_vis else None
    packed_1d = (
        compact_aos.value
        if has_prepacked_aos
        else (
            _pack_aos_2dgs_pallas(
                m2d_1d,
                rt_1d,
                col_1d,
                opa_1d,
                nor_1d,
                m_count=m_count,
                cdim=cdim,
                aos_stride=aos_stride,
                precompute_cofactors=False,
                vis_order_1d=vis_ord_v if has_compact_vis else None,
                vis_count_1d=vis_cnt_v if has_compact_vis else None,
                radii_1d=rad_v if has_radii else None,
                gid_slot=gid_slot,
                dep_1d=dep.reshape(-1) if dep_split else None,
            )
            if use_aos
            else jnp.zeros((1,), dtype=jnp.float32)
        )
    )
    total_tiles = n_imgs * tw * th
    use_lpt = (
        tile_size == 16
        and cdim <= 4
        and 256 <= total_tiles <= 32768
        and n_isects >= total_tiles * 64
    )
    tile_order_1d = (
        mgpu_build_tile_order_lpt(
            off_a,
            pc_a,
            n_imgs=n_imgs,
            th=th,
            tw=tw,
            n_isects=n_isects,
            has_pair_count=has_pair_count,
        )
        if use_lpt
        else None
    )
    split_max_ckpts = _bwd_split_max_ckpts(tile_size, cdim, use_aos, n_isects)
    fwd_out = _forward_2dgs_pallas(
        m2d_1d,
        rt_1d,
        col_1d,
        opa_1d,
        nor_1d,
        off_a,
        fid_a,
        bg,
        msk_a,
        pc_a,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        distloss=distloss,
        has_pair_count=has_pair_count,
        save_bwd_state=True,
        precomputed_cofactors=False,
        tile_order_1d=tile_order_1d,
        split_max_ckpts=split_max_ckpts,
        split_stride=_BWD_SPLIT_STRIDE,
        compute_aux=compute_aux,
        skip_median=skip_median,
    )
    rgb, alpha, rnor, distort, med, final_t, accum_wz, last_local = fwd_out[:8]
    eff_aux = compute_aux or not (tile_size == 16 and cdim <= 4)
    eff_med = (compute_aux and not skip_median) or not (tile_size == 16 and cdim <= 4)
    z0_f32 = jnp.zeros((), dtype=jnp.float32)
    placeholder = jnp.zeros((1,), dtype=jnp.float32)
    i32_dummy = jnp.zeros((1,), dtype=jnp.int32)
    to_res = tile_order_1d if tile_order_1d is not None else i32_dummy
    if split_max_ckpts > 0:
        ckpt_cnt, ckpt_meta, ckpt_buf, tile_lseg = fwd_out[8:12]
        split_res = (
            rgb,
            rnor,
            distort if distloss else placeholder,
            ckpt_cnt,
            ckpt_meta,
            ckpt_buf,
            tile_lseg,
        )
    else:
        split_res = (
            placeholder,
            placeholder,
            placeholder,
            i32_dummy,
            i32_dummy,
            placeholder,
            i32_dummy,
        )
    return (
        rgb.reshape(n_imgs, height, width, cdim),
        alpha.reshape(n_imgs, height, width, 1),
        rnor.reshape(n_imgs, height, width, 3)
        if eff_aux
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 3)),
        distort.reshape(n_imgs, height, width, 1),
        med.reshape(n_imgs, height, width, 1)
        if eff_med
        else jnp.broadcast_to(z0_f32, (n_imgs, height, width, 1)),
    ), (
        placeholder if use_aos else m2d,
        placeholder if use_aos else rt,
        placeholder if use_aos else col,
        placeholder if use_aos else opa,
        placeholder if use_aos else nor,
        packed_1d,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        vis_ord_v,
        vis_cnt_v,
        to_res,
        *split_res,
        rad_v if has_zero_radii else i32_dummy,
    )


def _rast2d_pallas_bwd(
    m_count,
    n_imgs,
    width,
    height,
    tile_size,
    tw,
    th,
    n_isects,
    cdim,
    has_bg,
    has_mask,
    distloss,
    absgrad,
    has_pair_count,
    has_compact_vis,
    has_radii,
    has_zero_radii,
    compute_aux,
    skip_median,
    has_prepacked_aos,
    mask_sh_grad,
    dep_split,
    zero_words,
    res,
    cotangents,
):
    del has_pair_count, has_radii, skip_median
    (
        m2d,
        rt,
        col,
        opa,
        nor,
        packed_1d,
        bg,
        off_a,
        fid_a,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        vis_ord_v,
        vis_cnt_v,
        to_v,
    ) = res[:16]
    split_res = res[16:23]
    zero_rad_v = res[23]
    del vis_ord_v, vis_cnt_v
    total_tiles = n_imgs * tw * th
    use_lpt = (
        tile_size == 16
        and cdim <= 4
        and 256 <= total_tiles <= 32768
        and n_isects >= total_tiles * 64
    )
    aos_stride = _aos_stride_2dgs(cdim)
    gid_slot = _aos_gid_slot_2dgs(cdim, aos_stride) if has_compact_vis else None
    use_aos = (
        has_compact_vis
        or has_prepacked_aos
        or mask_sh_grad
        or _should_use_aos_2dgs(tile_size, cdim, m_count, n_isects, True)
    )
    fused_16 = tile_size == 16 and cdim <= 4
    v_rgb, v_alpha, v_rnor, v_dist, _v_med = cotangents
    SymZero = jax.custom_derivatives.SymbolicZero
    has_normal_grad = not isinstance(v_rnor, SymZero)
    if fused_16 and (not compute_aux) and has_normal_grad:
        raise ValueError("skip_aux_outputs=True requires zero cotangent for rendered normals")
    has_alpha_grad = not isinstance(v_alpha, SymZero)
    eff_distloss = distloss and (not isinstance(v_dist, SymZero))
    n_pix = n_imgs * height * width
    v_rgb_arr = (
        jnp.zeros((n_pix * cdim,), dtype=jnp.float32)
        if isinstance(v_rgb, SymZero)
        else v_rgb.astype(jnp.float32).reshape(-1)
    )
    v_alpha_arr = (
        jnp.zeros((1 if fused_16 else n_pix,), dtype=jnp.float32)
        if not has_alpha_grad
        else v_alpha.astype(jnp.float32).reshape(-1)
    )
    v_rnor_arr = (
        jnp.zeros((1 if fused_16 else n_pix * 3,), dtype=jnp.float32)
        if not has_normal_grad
        else v_rnor.astype(jnp.float32).reshape(-1)
    )
    v_dist_arr = (
        jnp.zeros((1 if (fused_16 or not eff_distloss) else n_pix,), dtype=jnp.float32)
        if not eff_distloss
        else v_dist.astype(jnp.float32).reshape(-1)
    )
    m_alloc = max(m_count, 1)
    bwd_out = _backward_2dgs_pallas(
        m2d.reshape(-1),
        rt.reshape(-1),
        col.reshape(-1),
        opa.reshape(-1),
        nor.reshape(-1),
        off_a,
        fid_a,
        bg,
        msk_a,
        final_t,
        accum_wz,
        last_local,
        v_rgb_arr,
        v_alpha_arr,
        v_rnor_arr,
        v_dist_arr,
        packed_1d=packed_1d,
        use_aos=use_aos,
        aos_stride=aos_stride,
        m_count=m_count,
        n_imgs=n_imgs,
        width=width,
        height=height,
        tile_size=tile_size,
        tw=tw,
        th=th,
        n_isects=n_isects,
        cdim=cdim,
        has_bg=has_bg,
        has_mask=has_mask,
        distloss=eff_distloss,
        absgrad=absgrad,
        has_normal_grad=has_normal_grad,
        has_alpha_grad=has_alpha_grad,
        gid_slot=gid_slot,
        tile_order_1d=to_v if use_lpt else None,
        split_state=split_res
        if _bwd_split_max_ckpts(tile_size, cdim, use_aos, n_isects) > 0
        else None,
        split_max_ckpts=_bwd_split_max_ckpts(tile_size, cdim, use_aos, n_isects),
        split_stride=_BWD_SPLIT_STRIDE,
        ckpt_has_dist=distloss,
        ckpt_has_nor=compute_aux,
        zero_radii_1d=zero_rad_v if has_zero_radii else None,
        zero_words=zero_words,
        dep_split=dep_split,
        mask_sh_grad=mask_sh_grad and use_aos,
    )
    gm, grt, gcol, gop, gnor, gden, gbg = bwd_out[:7]
    col_dim = cdim - 1 if dep_split else cdim
    return (
        gm.reshape(m_alloc, 2),
        grt.reshape(m_alloc, 3, 3),
        gcol.reshape(m_alloc, col_dim),
        bwd_out[7].reshape(m_alloc) if dep_split else jnp.zeros((1,), dtype=jnp.float32),
        gop.reshape(m_alloc),
        gnor.reshape(m_alloc, 3)
        if (has_normal_grad or not fused_16)
        else jnp.broadcast_to(jnp.zeros((), dtype=jnp.float32), (m_alloc, 3)),
        gden.reshape(m_alloc, 2),
        gbg if has_bg else jnp.zeros_like(bg),
        *((None,) * 8),
    )


_rast2d_pallas_op.defvjp(
    vma_fwd(_rast2d_pallas_fwd), vma_bwd(_rast2d_pallas_bwd), symbolic_zeros=True
)


def rasterize_2dgs_pallas(
    means2d: Array,
    ray_transforms: Array,
    colors: Array,
    opacities: Array,
    normals: Array,
    densify: Array,
    image_width: int,
    image_height: int,
    tile_size: int,
    isect_offsets: Array,
    flatten_ids: Array,
    backgrounds: Array | None = None,
    masks: Array | None = None,
    absgrad: bool = False,
    distloss: bool = False,
    *,
    pair_count: Array | None = None,
    compact_vis: tuple[Array, Array] | None = None,
    radii: Array | None = None,
    skip_invisible_zero: bool = False,
    skip_aux_outputs: bool = False,
    skip_median: bool = False,
    depth_feature: Array | None = None,
    vis_words: Array | None = None,
    mask_sh_grad: bool = False,
    sh3: tuple[Array, Array, Array, Array] | None = None,
) -> tuple[Array, Array, Array, Array, Array]:
    """Pallas Mosaic GPU 2DGS surfel rasterizer with exact custom_vjp.

    ``depth_feature`` (one value per Gaussian) is rendered as one more channel after
    ``colors``, like ``concatenate([colors, depth_feature[..., None]], -1)``. On the compact
    16x16 AoS path it is packed from its own array and gets its own gradient buffer, which
    avoids materializing the concatenated features and slicing their gradient apart.
    ``vis_words`` (one bit per row of ``radii``, as returned by the projection) lets the
    backward zero fill read one word per 32 rows instead of the radii.
    """
    batch_img_shape = isect_offsets.shape[:-2]
    TH, TW = int(isect_offsets.shape[-2]), int(isect_offsets.shape[-1])
    n_imgs = int(math.prod(batch_img_shape)) if batch_img_shape else 1
    D = int(colors.shape[-1])
    M = int(opacities.size)
    n_isects = int(flatten_ids.shape[0])
    dep_split = bool(
        depth_feature is not None
        and compact_vis is not None
        and n_isects > 0
        and M > 0
        and tile_size == 16
        and 2 <= D + 1 <= 4
    )
    if depth_feature is not None and not dep_split:
        colors = jnp.concatenate([colors, depth_feature[..., None].astype(colors.dtype)], axis=-1)
        D = int(colors.shape[-1])
    D_tot = D + 1 if dep_split else D
    if n_imgs == 0 or image_width == 0 or image_height == 0 or TH == 0 or TW == 0:
        out_hw = (*batch_img_shape, image_height, image_width)
        return (
            jnp.zeros((*out_hw, D_tot), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 3), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
            jnp.zeros((*out_hw, 1), dtype=jnp.float32),
        )

    m2d_flat = means2d.astype(jnp.float32).reshape(-1, 2)
    rt_flat = ray_transforms.astype(jnp.float32).reshape(-1, 3, 3)
    col_flat = colors.astype(jnp.float32).reshape(-1, D)
    opa_flat = opacities.astype(jnp.float32).reshape(-1)
    nor_flat = normals.astype(jnp.float32).reshape(-1, 3)
    den_flat = densify.astype(jnp.float32).reshape(-1, 2)

    m2d_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else m2d_flat
    rt_safe = jnp.zeros((1, 3, 3), dtype=jnp.float32) if M == 0 else rt_flat
    col_safe = jnp.zeros((1, D), dtype=jnp.float32) if M == 0 else col_flat
    dep_arg = (
        depth_feature.astype(jnp.float32).reshape(-1)
        if dep_split and depth_feature is not None
        else jnp.zeros((1,), dtype=jnp.float32)
    )
    opa_safe = jnp.zeros((1,), dtype=jnp.float32) if M == 0 else opa_flat
    nor_safe = jnp.zeros((1, 3), dtype=jnp.float32) if M == 0 else nor_flat
    den_safe = jnp.zeros((1, 2), dtype=jnp.float32) if M == 0 else den_flat
    fids_safe = (
        jnp.zeros((1,), dtype=jnp.int32)
        if n_isects == 0
        else flatten_ids.astype(jnp.int32).reshape(-1)
    )
    offsets_1d = isect_offsets.astype(jnp.int32).reshape(-1)

    has_bg = backgrounds is not None
    bg_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_bg
        else _normalize_backgrounds(
            backgrounds, batch_img_shape, n_imgs, D_tot, jnp.float32
        ).reshape(-1)
    )
    has_mask = masks is not None
    mask_arg = (
        jnp.zeros((1,), dtype=jnp.int8)
        if not has_mask
        else _normalize_tile_masks(masks, batch_img_shape, n_imgs, TH, TW, jnp.int8).reshape(-1)
    )
    has_pc = pair_count is not None
    pc_arg = (
        jnp.asarray(pair_count, dtype=jnp.int32).reshape(1)
        if has_pc
        else jnp.zeros((1,), dtype=jnp.int32)
    )

    has_compact_vis = compact_vis is not None and n_isects > 0 and M > 0
    aos_stride_req = _aos_stride_2dgs(D_tot)
    if mask_sh_grad and (tile_size != 16 or D != 3):
        raise ValueError("mask_sh_grad for 2DGS requires tile_size=16 and 3 color channels")
    if sh3 is not None and not (has_compact_vis and mask_sh_grad and n_imgs == 1 and D == 3):
        raise ValueError(
            "SH3 packing for 2DGS requires compact single-camera RGB with mask_sh_grad"
        )
    if has_compact_vis:
        if tile_size != 16 or D_tot > 4 or _aos_gid_slot_2dgs(D_tot, aos_stride_req) is None:
            raise ValueError("compact_vis for 2DGS requires tile_size=16 and channels in {2, 3, 4}")
        assert compact_vis is not None
        vis_ord_arg = compact_vis[0].astype(jnp.int32).reshape(-1)
        vis_cnt_arg = jnp.asarray(compact_vis[1], dtype=jnp.int32).reshape(1)
    else:
        vis_ord_arg = jnp.zeros((1,), dtype=jnp.int32)
        vis_cnt_arg = jnp.zeros((1,), dtype=jnp.int32)
    has_prepacked_aos = sh3 is not None
    if has_prepacked_aos:
        compact_aos = _pack_aos_2dgs_pallas(
            lax.stop_gradient(m2d_flat.reshape(-1)),
            lax.stop_gradient(rt_flat.reshape(-1)),
            lax.stop_gradient(col_flat.reshape(-1)),
            lax.stop_gradient(opa_flat),
            lax.stop_gradient(nor_flat.reshape(-1)),
            m_count=M,
            cdim=D_tot,
            aos_stride=aos_stride_req,
            precompute_cofactors=False,
            vis_order_1d=vis_ord_arg,
            vis_count_1d=vis_cnt_arg,
            gid_slot=_aos_gid_slot_2dgs(D_tot, aos_stride_req),
            dep_1d=lax.stop_gradient(dep_arg) if dep_split else None,
            sh3=lax.stop_gradient(sh3),
        )
    else:
        compact_aos = jnp.zeros((1,), dtype=jnp.float32)
    l2_radii_max = (
        _L2_RADII_SKIP_MAX_BYTES_BLACKWELL if _is_blackwell() else _L2_RADII_SKIP_MAX_BYTES
    )
    has_radii = (
        (not has_compact_vis)
        and radii is not None
        and M > 0
        and M * aos_stride_req * 4 <= l2_radii_max
    )
    has_zero_radii = bool(
        skip_invisible_zero and radii is not None and M >= 65_536 and int(radii.size) == 2 * M
    )
    # The zero fill reads one visibility word per 32 rows when the words follow the flat row
    # order: one camera, or whole words per camera.
    zero_words = bool(
        has_zero_radii
        and (not has_radii)
        and vis_words is not None
        and vis_words.ndim >= 1
        and (
            int(vis_words.size) * 32 == M
            or int(vis_words.size) == int(vis_words.shape[-1]) == -(-M // 32)
        )
    )
    if zero_words:
        assert vis_words is not None
        rad_arg = vis_words.astype(jnp.int32).reshape(-1)
    elif has_radii or has_zero_radii:
        assert radii is not None
        rad_arg = radii.astype(jnp.int32).reshape(-1)
    else:
        rad_arg = jnp.zeros((1,), dtype=jnp.int32)

    rgb, alpha, rnor, distort, med = _rast2d_pallas_op(
        m2d_safe,
        rt_safe,
        col_safe,
        dep_arg,
        opa_safe,
        nor_safe,
        den_safe,
        bg_arg,
        offsets_1d,
        fids_safe,
        mask_arg,
        pc_arg,
        vis_ord_arg,
        vis_cnt_arg,
        rad_arg,
        compact_aos,
        M,
        n_imgs,
        image_width,
        image_height,
        tile_size,
        TW,
        TH,
        n_isects,
        D_tot,
        has_bg,
        has_mask,
        distloss,
        absgrad,
        has_pc,
        has_compact_vis,
        has_radii,
        has_zero_radii,
        not skip_aux_outputs,
        skip_median,
        has_prepacked_aos,
        mask_sh_grad,
        dep_split,
        zero_words,
    )
    return (
        rgb.reshape(*batch_img_shape, image_height, image_width, D_tot),
        alpha.reshape(*batch_img_shape, image_height, image_width, 1),
        rnor.reshape(*batch_img_shape, image_height, image_width, 3),
        distort.reshape(*batch_img_shape, image_height, image_width, 1),
        med.reshape(*batch_img_shape, image_height, image_width, 1),
    )


__all__ = ["rasterize_2dgs_pallas"]
