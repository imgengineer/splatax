# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared 2DGS Pallas culling, AoS packing, and Split-K planning helpers."""

from __future__ import annotations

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

from .._constants import (
    ALPHA_THRESHOLD,
    FILTER_INV_SQUARE_2DGS,
    REFERENCE_MARGIN_2DGS,
    SH_C0,
    TRANSMITTANCE_THRESHOLD,
)
from ._mgpu import (
    _REF_RO,
    _REF_RW,
    _REF_WO,
    _extract_splat,
    _inline_ptx,
    _is_blackwell,
    _mlir_splitk_load_planes,
    _mlir_splitk_store_planes,
    _ptx_abs,
    _ptx_bar_red_or_cta,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v2_i32,
    _ptx_lg2_approx,
    _ptx_rcp_approx,
    _ptx_sqrt_approx,
    _ptx_st_global_v2_i32,
    _ptx_st_global_v4_f32,
    _ptx_st_global_v8_f32,
    mgpu_call,
    mgpu_program_id,
)
from .sh import _mlir_view_sh_bases

_NEG_LOG2E: float = -1.4426950408889634


_FWD_CHUNK_2DGS: int = 64


_FWD_FUSED_SOA_CHUNK_2DGS: int = 64


_BWD_CHUNK_2DGS: int = 32


def _mlir_reference_point(
    mx: ir.Value, my: ir.Value, width: int, height: int
) -> tuple[ir.Value, ir.Value]:
    """The 2D mean of a surfel, or the nearest point at most ``REFERENCE_MARGIN_2DGS`` outside."""
    f32 = ir.F32Type.get()
    lowest = arith.constant(f32, -REFERENCE_MARGIN_2DGS)

    def clamped(x: ir.Value, size: int) -> ir.Value:
        highest = arith.constant(f32, size + REFERENCE_MARGIN_2DGS)
        return arith.minnumf(arith.maxnumf(x, lowest), highest)

    return clamped(mx, width), clamped(my, height)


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
    """Compute (mx, my)-centered 2DGS cofactors so z(px,py) = c0 + dx*c1 - dy*c2.

    The point (mx, my) is that of :func:`_mlir_reference_point`.
    """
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


def _pack_aos_2dgs_pallas(
    m2d_1d: Array,
    rt_1d: Array,
    col_1d: Array,
    opa_1d: Array,
    nor_1d: Array,
    *,
    m_count: int,
    width: int,
    height: int,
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

    The points of :func:`_mlir_reference_point` take the place of the 2D means.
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
                            mx_v, my_v = _mlir_reference_point(
                                *_ptx_ld_global_v2_f32(m2d_ir, g2_i64), width, height
                            )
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
                            mx_v, my_v = _mlir_reference_point(
                                *_ptx_ld_global_v2_f32(m2d_ir, g2_i64), width, height
                            )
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
