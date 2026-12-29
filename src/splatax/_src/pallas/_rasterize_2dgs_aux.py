# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Shared 2DGS Pallas culling, AoS packing, and Split-K planning helpers."""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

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

from ..constants import (
    ALPHA_THRESHOLD,
    ELLIPSE_PADDING_2DGS,
    FILTER_INV_SQUARE_2DGS,
    REFERENCE_MARGIN_2DGS,
    TRANSMITTANCE_THRESHOLD,
)
from ._mgpu import _is_blackwell, mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_RW, _REF_WO, _extract_splat
from ._mlir_flow import _compare, _float, _if, _int
from ._ptx import (
    _inline_ptx,
    _ptx_abs,
    _ptx_bar_red_or_cta,
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v2_i32,
    _ptx_lg2_approx,
    _ptx_rcp_approx,
    _ptx_rsqrt_approx,
    _ptx_sqrt_approx,
    _ptx_st_global_v2_i32,
    _ptx_st_global_v4_f32,
    _ptx_st_global_v8_f32,
)
from ._sh_common import _mlir_sh_color, _mlir_view_sh_bases
from ._splitk import _mlir_splitk_load_planes, _mlir_splitk_store_planes
from ._tile_blocks import _mlir_blocks_of_box, _mlir_blocks_of_ellipse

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
    *,
    width: int,
    height: int,
) -> tuple[ir.Value, ...]:
    """Compute 2DGS cofactors so z(px,py) = c0 + dx*c1 - dy*c2 with (dx,dy) = (mx-px,my-py).

    Returns c0, c1, and c2 (3 numbers each), and the point (mx, my) that belongs to them, which is
    that of :func:`_mlir_reference_point` for the given 2D mean. They take the place of the first 11
    numbers of the row of a surfel.
    """
    mx, my = _mlir_reference_point(mx, my, width, height)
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
        mx,
        my,
    )


# Test hook: False makes the fused kernels visit every Gaussian of each chunk, as before culling.
_CULL_2DGS: bool = True


# Slack keeping `_mlir_2dgs_reaches_rect` conservative against float32 rounding: relative slack on
# the range of each cofactor plane, and relative and absolute slack on the squared-radius threshold.
_CULL2D_Z_REL: float = 1.0e-5


_CULL2D_S2_REL: float = 1.0e-4


_CULL2D_S2_ABS: float = 2.0e-3


# Factor on the squared radii of the ellipse in `_mlir_blocks_of_surfel`, as in the tile lists.
_CULL2D_ELLIPSE: float = 1.005


def _mlir_2dgs_reaches_rect(
    cof: list[ir.Value],
    mx: ir.Value,
    my: ir.Value,
    op: ir.Value,
    cx: ir.Value,
    cy: ir.Value,
    hx: float,
    hy: float,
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


def _mlir_open_surfel_reaches_rect(
    cofactors: Sequence[ir.Value],
    mean: Sequence[ir.Value],
    t: ir.Value,
    corner: Sequence[ir.Value],
    size: Sequence[float],
) -> ir.Value:
    """Whether a rectangle sees a surfel whose disk ``u^2 + v^2 <= t`` crosses the camera plane.

    The image of such a disk has no end. If it reaches the rectangle, it therefore has a part of one
    of the sides. ``corner`` is the one with the smallest coordinates. Along a side, the form
    ``x^2 + y^2 - t w^2`` of the homogeneous coordinates of the intersection is a polynomial of the
    second degree, which is at most 0 where a pixel sees the surfel. ``t`` needs some slack for the
    rounding.
    """
    sub, mul, neg, fma = arith.subf, arith.mulf, arith.negf, math_d.fma
    c0, c1, c2 = cofactors[:3], cofactors[3:6], cofactors[6:9]

    def form(a: Sequence[ir.Value], b: Sequence[ir.Value]) -> ir.Value:
        return fma(a[0], b[0], fma(a[1], b[1], neg(mul(t, mul(a[2], b[2])))))

    dx, dy = (sub(m, x) for m, x in zip(mean, corner, strict=True))
    point = [fma(neg(dy), z, fma(dx, y, x)) for x, y, z in zip(c0, c1, c2, strict=True)]
    # Along x, the coordinates change by -c1 per pixel, and along y by c2.
    along_x = [mul(_float(-size[0]), x) for x in c1]
    along_y = [mul(_float(size[1]), x) for x in c2]
    squares = form(along_x, along_x), form(along_y, along_y)
    is_hit = arith.constant(ir.IntegerType.get_signless(1), 0)
    # Once around the rectangle
    for i in range(4):
        side, a = (along_x, along_y)[i % 2], squares[i % 2]
        start, b = form(point, point), form(point, side)
        b = b if i > 1 else neg(b)
        # The least value on this side is ``start - b^2 / a``, at ``b / a`` of its length.
        is_between = arith.andi(_compare("OGT", b, _float(0.0)), _compare("OLT", b, a))
        is_low = _compare("ULE", mul(start, a), mul(mul(b, _float(1.0 + 1e-5)), b))
        is_hit = arith.ori(is_hit, _compare("ULE", start, _float(0.0)))
        is_hit = arith.ori(is_hit, arith.andi(is_between, is_low))
        step = arith.addf if i < 2 else arith.subf
        point = [step(x, y) for x, y in zip(point, side, strict=True)]
    return is_hit


def _mlir_blocks_of_surfel(
    transform: Sequence[ir.Value],
    mean: Sequence[ir.Value],
    opacity: ir.Value,
    corner: Sequence[ir.Value],
    load_cofactors: Callable[[], Sequence[ir.Value]],
) -> ir.Value:
    """Which blocks of 4 x 4 pixels of a tile see a surfel: 16 bits, from left to right first.

    ``mean`` is the point that belongs to the cofactors, and ``corner`` the corner of the tile. The
    cofactors are rarely needed, so that they do not have to stay in registers.
    A pixel sees the surfel where ``u^2 + v^2 <= t`` for the intersection ``(u, v)`` of its ray, and
    around the mean because of the low-pass filter. The image of the disk ``u^2 + v^2 <= t`` is an
    ellipse, unless the disk crosses the plane of the camera.
    """
    add, sub, mul, neg, fma = arith.addf, arith.subf, arith.mulf, arith.negf, math_d.fma
    mx, my = mean
    m0, m1, m2 = transform[:3], transform[3:6], transform[6:9]
    t = mul(
        _float(2.0 * math.log(2.0)), _ptx_lg2_approx(mul(opacity, _float(1.0 / ALPHA_THRESHOLD)))
    )
    t = fma(t, _float(1.0 + _CULL2D_S2_REL), _float(_CULL2D_S2_ABS))

    def form(a: Sequence[ir.Value], b: Sequence[ir.Value]) -> ir.Value:
        return fma(t, fma(a[0], b[0], mul(a[1], b[1])), neg(mul(a[2], b[2])))

    d = form(m2, m2)
    is_other = _compare("UGE", d, mul(_float(-1e-4), mul(m2[2], m2[2])))
    inverse = _ptx_rcp_approx(d)
    # First relative to the mean, then to the center: large coordinates would lose the thickness of
    # a surfel that is seen almost edge-on.
    a = [fma(neg(mx), z, x) for x, z in zip(m0, m2, strict=True)]
    b = [fma(neg(my), z, y) for y, z in zip(m1, m2, strict=True)]
    ex, ey = mul(inverse, form(a, m2)), mul(inverse, form(b, m2))
    a = [fma(neg(ex), z, x) for x, z in zip(a, m2, strict=True)]
    b = [fma(neg(ey), z, y) for y, z in zip(b, m2, strict=True)]
    scale = mul(_float(-_CULL2D_ELLIPSE), inverse)
    s00, s01, s11 = (mul(scale, form(x, y)) for x, y in ((a, a), (a, b), (b, b)))
    pad = fma(_float(ELLIPSE_PADDING_2DGS), add(s00, s11), _float(1e-4))
    s00, s11 = add(s00, pad), add(s11, pad)
    inverse = _ptx_rcp_approx(s11)
    slope = neg(mul(s01, inverse))
    size = fma(slope, s01, s00)
    left, top = sub(mx, corner[0]), sub(my, corner[1])
    center = add(left, ex), add(top, ey)
    farthest = neg(mul(s01, _ptx_rsqrt_approx(s00)))
    blocks = _mlir_blocks_of_ellipse(center, slope, mul(size, inverse), size, farthest)

    def whole_tile() -> list[ir.Value]:
        first = [add(x, _float(0.5)) for x in corner]
        is_hit = _mlir_open_surfel_reaches_rect(load_cofactors(), mean, t, first, (15.0, 15.0))
        return [arith.select(is_hit, _int((1 << 16) - 1), _int(0))]

    (blocks,) = _if(is_other, whole_tile, [blocks], [blocks.type])

    # The box around the disk of the filter
    radius = _ptx_sqrt_approx(mul(t, _float(1.0 / FILTER_INV_SQUARE_2DGS)))
    blocks = arith.ori(blocks, _mlir_blocks_of_box((left, top), radius))
    return arith.select(_compare("OGT", t, _float(0.0)), blocks, _int(0))


_L2_RADII_SKIP_MAX_BYTES: int = 32_000_000


_L2_RADII_SKIP_MAX_BYTES_BLACKWELL: int = 96_000_000


def _aos_stride_2dgs(cdim: int) -> int:
    return 16 if cdim <= 1 else 20


def _aos_gid_slot_2dgs(cdim: int, aos_stride: int) -> int | None:
    """Free padding slot inside a 2DGS AoS record used to store the original surfel index."""
    return aos_stride - 1 if 15 + cdim < aos_stride else None


def _mlir_row_2dgs(
    transform: Sequence[ir.Value], mean: Sequence[ir.Value], opacity: ir.Value
) -> list[ir.Value]:
    """First 12 numbers of the row of a surfel for the rasterizers.

    They are the 9 of its ray transform (or of the cofactors of that), the 2D mean and the opacity.
    The others are those of :func:`_mlir_row_end_2dgs`.
    """
    return [*transform, *mean, opacity]


def _mlir_row_end_2dgs(normal: Sequence[ir.Value], features: Sequence[ir.Value]) -> list[ir.Value]:
    """Numbers from the 12th on of the row of a surfel: normal, colors or other features, zeros."""
    end = [*normal, *features]
    padding = _aos_stride_2dgs(len(features)) - 12 - len(end)
    return end + [arith.constant(ir.F32Type.get(), 0.0)] * padding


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

                        def _store(vals: list[ir.Value], first: int) -> None:
                            """Store consecutive numbers of the row from ``first`` on."""
                            size = 8 if use_bw_v8 else 4
                            write = _ptx_st_global_v8_f32 if use_bw_v8 else _ptx_st_global_v4_f32
                            for i in range(0, len(vals), size):
                                at = arith.addi(gb_i64, arith.constant(i64, first + i))
                                write(*vals[i : i + size], out_ir, at)

                        transform = [
                            memref_d.load(
                                rt_ir,
                                [g9 if j == 0 else arith.addi(g9, arith.constant(idx_ty, j))],
                            )
                            for j in range(9)
                        ]
                        mean = _ptx_ld_global_v2_f32(m2d_ir, g2_i64)
                        row = _mlir_row_2dgs(transform, mean, memref_d.load(opa_ir, [gi]))
                        # These numbers do not have to stay in registers while the basis functions
                        # of the spherical harmonics are evaluated.
                        stores_early = bool(sh_refs) and not use_bw_v8
                        if stores_early:
                            _store(row, 0)

                        cols = [
                            memref_d.load(
                                col_ir,
                                [gc if c == 0 else arith.addi(gc, arith.constant(idx_ty, c))],
                            )
                            for c in range(col_dim)
                        ]
                        if sh_refs:
                            means_ir, vm_ir, shn_ir, degree_ir = sh_refs
                            cols = _mlir_sh_color(
                                cols,
                                shn_ir,
                                gi,
                                lambda: _mlir_view_sh_bases(means_ir, g3, vm_ir, c0_i32, True, 3),
                                bands=15,
                                degree=memref_d.load(degree_ir, [arith.constant(idx_ty, 0)]),
                            )
                        if dep_split:
                            cols.append(memref_d.load(dep_ir, [gi]))
                        normal = [
                            memref_d.load(nor_ir, [arith.addi(g3, arith.constant(idx_ty, i))])
                            for i in range(3)
                        ]
                        end = _mlir_row_end_2dgs(normal, cols)
                        if use_compact and gid_slot is not None:
                            end[gid_slot - 12] = arith.bitcast(f32, src_i32)
                        if stores_early:
                            _store(end, 12)
                        else:
                            _store([*row, *end], 0)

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
) -> tuple[Array, Array, Array, Array, Array]:
    """Single-CTA planner splitting only extreme-depth LPT prefix tiles into ``fwd_seg`` chunks.

    Uses an adaptive length threshold ``max(min_len, 1.5 * mean_tile_len)`` so balanced frames
    emit zero split tasks while outlier depth spikes parallelize across idle SMs.

    The last output is a zero, from which the rasterizer counts its checkpoints. A kernel of XLA
    would take longer to provide it.
    """
    eff_max_tiles = min(int(max_tiles), int(total_tiles), 256)
    eff_max_tasks = int(max_tasks)
    eff_seg = int(fwd_seg)
    eff_min = max(int(min_len), eff_seg * 2)

    def kernel(
        off_ref, pc_ref, to_ref, meta_ref, tinfo_ref, task_ref, flag_ref, zero_ref, s_wsum_ref
    ):
        @plgpu.inline_mgpu(
            arg_types=(*(_REF_RO,) * 3, *(_REF_WO,) * 5, _REF_RW),
            return_type=(),
        )
        def _plan(ctx, off_ir, pc_ir, to_ir, meta_ir, tinfo_ir, task_ir, flag_ir, zero_ir, sw_ir):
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
                memref_d.store(c0, zero_ir, [c0_idx])
                memref_d.store(n_split_tiles, meta_ir, [c0_idx])
                if_z = scf.IfOp(arith.cmpi(arith.CmpIPredicate.eq, n_split_tiles, c0))
                with ir.InsertionPoint(if_z.then_block):
                    memref_d.store(c0, meta_ir, [c1_idx])
                    scf.yield_([])
                scf.yield_([])

        _plan(
            *(off_ref, pc_ref, to_ref, meta_ref, tinfo_ref, task_ref, flag_ref, zero_ref),
            s_wsum_ref,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((2,), jnp.int32),
            jax.ShapeDtypeStruct((eff_max_tiles * 3,), jnp.int32),
            jax.ShapeDtypeStruct((eff_max_tasks * 2,), jnp.int32),
            jax.ShapeDtypeStruct((int(total_tiles),), jnp.int32),
            jax.ShapeDtypeStruct((1,), jnp.int32),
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
