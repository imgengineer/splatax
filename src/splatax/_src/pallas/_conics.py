# SPDX-FileCopyrightText: Copyright 2025 the Regents of the University of California, Nerfstudio Team and contributors. All rights reserved.
# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU conic conversion kernels for 2DGS and 3DGUT pinhole."""

from __future__ import annotations

from collections.abc import Sequence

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

from ..constants import ALPHA_THRESHOLD, FILTER_INV_SQUARE_2DGS, GAUSSIAN_EXTEND
from ._isect_accutile import _mlir_accutile_count_2dgs
from ._mgpu import mgpu_call
from ._mgpu_mem import _REF_RO, _REF_WO
from ._ptx import (
    _ptx_ld_global_v2_f32,
    _ptx_ld_global_v2_i32,
    _ptx_ld_global_v4_f32,
    _ptx_sqrt_approx,
    _ptx_st_global_v2_f32,
)


def _mlir_eval_2dgs_ell_conic(
    mx: ir.Value,
    my: ir.Value,
    rx: ir.Value,
    ry: ir.Value,
    ms: Sequence[ir.Value],
    t: ir.Value,
    *,
    include_lp_pad: bool = True,
) -> tuple[ir.Value, ir.Value, ir.Value, ir.Value, ir.Value]:
    """Emit conservative opacity-aware enclosing ellipse ``(ex, ey, a, b, c)`` for a 2DGS surfel."""
    f32 = ir.F32Type.get()
    c0_f = arith.constant(f32, 0.0)
    c05_f = arith.constant(f32, 0.5)
    c1_f = arith.constant(f32, 1.0)
    c_inv_flt = arith.constant(f32, float(1.0 / FILTER_INV_SQUARE_2DGS))
    M00, M01, M02, M10, M11, M12, M20, M21, M22 = ms
    m2_sq = math_d.fma(M20, M20, arith.mulf(M21, M21))
    d_t = math_d.fma(t, m2_sq, arith.negf(arith.mulf(M22, M22)))
    d_ok = arith.cmpf(arith.CmpFPredicate.OLT, d_t, arith.constant(f32, -1e-5))
    safe_dt = arith.select(d_ok, d_t, arith.constant(f32, -1.0))
    inv_dt = arith.divf(c1_f, safe_dt)
    ex = arith.mulf(
        inv_dt,
        math_d.fma(t, math_d.fma(M00, M20, arith.mulf(M01, M21)), arith.negf(arith.mulf(M02, M22))),
    )
    ey = arith.mulf(
        inv_dt,
        math_d.fma(t, math_d.fma(M10, M20, arith.mulf(M11, M21)), arith.negf(arith.mulf(M12, M22))),
    )
    q00 = math_d.fma(
        t, math_d.fma(M00, M00, arith.mulf(M01, M01)), arith.negf(arith.mulf(M02, M02))
    )
    q01 = math_d.fma(
        t, math_d.fma(M00, M10, arith.mulf(M01, M11)), arith.negf(arith.mulf(M02, M12))
    )
    q11 = math_d.fma(
        t, math_d.fma(M10, M10, arith.mulf(M11, M11)), arith.negf(arith.mulf(M12, M12))
    )
    s00 = math_d.fma(ex, ex, arith.negf(arith.mulf(inv_dt, q00)))
    s01 = math_d.fma(ex, ey, arith.negf(arith.mulf(inv_dt, q01)))
    s11 = math_d.fma(ey, ey, arith.negf(arith.mulf(inv_dt, q11)))
    if include_lp_pad:
        ddx = arith.subf(ex, mx)
        ddy = arith.subf(ey, my)
        dm = _ptx_sqrt_approx(math_d.fma(ddx, ddx, arith.mulf(ddy, ddy)))
        r_lp = _ptx_sqrt_approx(arith.mulf(t, c_inv_flt))
        r2 = arith.addf(r_lp, dm)
        pad = math_d.fma(r2, r2, arith.constant(f32, 1e-4))
    else:
        pad = arith.constant(f32, 1e-4)
    inv_t = arith.divf(arith.constant(f32, 1.005), t)
    e00 = arith.addf(s00, pad)
    e11 = arith.addf(s11, pad)
    c00 = arith.mulf(e00, inv_t)
    c01 = arith.mulf(s01, inv_t)
    c11 = arith.mulf(e11, inv_t)
    det = math_d.fma(c00, c11, arith.negf(arith.mulf(c01, c01)))
    rx_f = arith.sitofp(f32, rx)
    ry_f = arith.sitofp(f32, ry)
    lim_x = arith.mulf(rx_f, arith.constant(f32, 1.25))
    lim_y = arith.mulf(ry_f, arith.constant(f32, 1.25))
    lim_x2 = arith.mulf(lim_x, lim_x)
    lim_y2 = arith.mulf(lim_y, lim_y)
    fin_ok = arith.andi(
        arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(det, det), c0_f),
        arith.andi(
            arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(ex, ex), c0_f),
            arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(ey, ey), c0_f),
        ),
    )
    use_ell = arith.andi(
        arith.andi(d_ok, fin_ok),
        arith.andi(
            arith.andi(
                arith.cmpf(arith.CmpFPredicate.OGT, s00, arith.constant(f32, -1e-4)),
                arith.cmpf(arith.CmpFPredicate.OGT, s11, arith.constant(f32, -1e-4)),
            ),
            arith.andi(
                arith.cmpf(arith.CmpFPredicate.OGT, det, arith.constant(f32, 1e-12)),
                arith.andi(
                    arith.cmpf(arith.CmpFPredicate.OLE, e00, lim_x2),
                    arith.cmpf(arith.CmpFPredicate.OLE, e11, lim_y2),
                ),
            ),
        ),
    )
    safe_det = arith.select(use_ell, det, c1_f)
    inv_det = arith.divf(c1_f, safe_det)
    rx_fb = arith.addf(rx_f, c1_f)
    ry_fb = arith.addf(ry_f, c1_f)
    t_half = arith.mulf(c05_f, t)
    fb_a = arith.divf(t_half, arith.mulf(rx_fb, rx_fb))
    fb_c = arith.divf(t_half, arith.mulf(ry_fb, ry_fb))
    return (
        arith.select(use_ell, ex, mx),
        arith.select(use_ell, ey, my),
        arith.select(use_ell, arith.mulf(c11, inv_det), fb_a),
        arith.select(use_ell, arith.negf(arith.mulf(c01, inv_det)), c0_f),
        arith.select(use_ell, arith.mulf(c00, inv_det), fb_c),
    )


def _mlir_store_2dgs_ell_conic(
    mx: ir.Value,
    my: ir.Value,
    rx: ir.Value,
    ry: ir.Value,
    ms: Sequence[ir.Value],
    opa: ir.Value,
    om2_ir: ir.Value,
    ocon_ir: ir.Value,
    g2_i64: ir.Value,
    g3_idx: ir.Value,
    *,
    include_lp_pad: bool = True,
    tile_count_spec: tuple[int, int, int, float] | tuple[int, int, int, float, bool] | None = None,
) -> ir.Value | None:
    """Compute and store ``(ell_m2d, ell_con)`` for a visible 2DGS surfel when above alpha cutoff.

    When ``tile_count_spec = (tile_size, tile_width, tile_height, lp_filter_inv_sq[, inline_meta])``
    is given, also returns the inline AccuTile + low-pass disk tile count (``i32``).
    """
    idx_ty = ir.IndexType.get()
    i32 = ir.IntegerType.get_signless(32)
    f32 = ir.F32Type.get()
    c0_i32 = arith.constant(i32, 0)
    c0_f = arith.constant(f32, 0.0)
    c2_f = arith.constant(f32, 2.0)
    c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
    c_inv_athr = arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
    c_ext2 = arith.constant(f32, float(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND))
    want_cnt = tile_count_spec is not None
    if_op = scf.IfOp(
        arith.cmpf(arith.CmpFPredicate.OGE, opa, c_athr),
        [i32] if want_cnt else [],
        has_else=want_cnt,
    )
    with ir.InsertionPoint(if_op.then_block):
        t_raw = arith.mulf(c2_f, math_d.log(arith.mulf(opa, c_inv_athr)))
        t = arith.select(arith.cmpf(arith.CmpFPredicate.OLT, t_raw, c_ext2), t_raw, c_ext2)
        if_t = scf.IfOp(
            arith.cmpf(arith.CmpFPredicate.OGT, t, c0_f),
            [i32] if want_cnt else [],
            has_else=want_cnt,
        )
        with ir.InsertionPoint(if_t.then_block):
            omx, omy, oa, ob, oc = _mlir_eval_2dgs_ell_conic(
                mx, my, rx, ry, ms, t, include_lp_pad=include_lp_pad
            )
            _ptx_st_global_v2_f32(omx, omy, om2_ir, g2_i64)
            memref_d.store(oa, ocon_ir, [g3_idx])
            memref_d.store(ob, ocon_ir, [arith.addi(g3_idx, arith.constant(idx_ty, 1))])
            memref_d.store(oc, ocon_ir, [arith.addi(g3_idx, arith.constant(idx_ty, 2))])
            if tile_count_spec is not None:
                tc_ts, tc_tw, tc_th, lp_inv_sq = tile_count_spec[:4]
                tc_inl = bool(tile_count_spec[4]) if len(tile_count_spec) > 4 else False
                cnt_v = _mlir_accutile_count_2dgs(
                    mx,
                    my,
                    rx,
                    ry,
                    omx,
                    omy,
                    oa,
                    ob,
                    oc,
                    opa,
                    tile_size=tc_ts,
                    tile_width=tc_tw,
                    tile_height=tc_th,
                    lp_filter_inv_sq=lp_inv_sq,
                    inline_meta=tc_inl,
                )
                scf.yield_([cnt_v])
            else:
                scf.yield_([])
        if want_cnt:
            with ir.InsertionPoint(if_t.else_block):
                scf.yield_([c0_i32])
            scf.yield_([if_t.results[0]])
        else:
            scf.yield_([])
    if want_cnt:
        with ir.InsertionPoint(if_op.else_block):
            scf.yield_([c0_i32])
        return if_op.results[0]
    return None


def conics_from_2dgs_pallas(
    means2d: Array,
    radii: Array,
    ray_transforms: Array,
    opacities: Array,
    *,
    include_lp_pad: bool = True,
) -> tuple[Array, Array]:
    """Build provably conservative opacity-aware enclosing AccuTile ellipses for 2DGS surfels.

    Returns ``(ell_means2d, ell_conics)`` matching ``means2d`` shape (and trailing dim 3 for
    conics), skipping writes for culled or below-threshold surfels. Intended to be paired with
    ``isect_tiles_pallas(means2d, radii, ..., conics=ell_conics, opacities=opacities,
    ell_means2d=ell_means2d)`` so tile bounds are intersected with the projected AABB.
    """
    orig_m2d_shape = means2d.shape
    n_entries = int(opacities.size)
    if n_entries == 0:
        return (
            means2d.astype(jnp.float32),
            jnp.zeros((*orig_m2d_shape[:-1], 3), dtype=jnp.float32),
        )
    m2d_1d = means2d.astype(jnp.float32).reshape(-1)
    rad_1d = radii.astype(jnp.int32).reshape(-1)
    rt_1d = ray_transforms.astype(jnp.float32).reshape(-1)
    opa_1d = opacities.astype(jnp.float32).reshape(-1)
    block = 256

    def kernel(m2r, radr, rtr, opar, om2r, oconr):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 4,
                *(_REF_WO,) * 2,
            ),
            return_type=(),
        )
        def _run(ctx, m2_ir, rad_ir, rt_ir, opa_ir, om2_ir, ocon_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            g_i32 = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)
            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, g_i32, arith.constant(i32, n_entries))
            )
            with ir.InsertionPoint(if_in.then_block):
                c0_i32 = arith.constant(i32, 0)
                c1_idx = arith.constant(idx_ty, 1)
                c2_idx = arith.constant(idx_ty, 2)
                c0_f = arith.constant(f32, 0.0)
                c2_f = arith.constant(f32, 2.0)
                c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
                c_inv_athr = arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
                c_ext2 = arith.constant(f32, float(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND))
                g_idx = arith.index_cast(idx_ty, g_i32)
                g2_i64 = arith.shli(arith.extsi(i64, g_i32), arith.constant(i64, 1))
                rx, ry = _ptx_ld_global_v2_i32(rad_ir, g2_i64)
                vis = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                )
                out_tys = [i32, i32, f32, f32, f32, f32, f32]
                if_vis = scf.IfOp(vis, out_tys, has_else=True)
                with ir.InsertionPoint(if_vis.then_block):
                    opa = memref_d.load(opa_ir, [g_idx])
                    ok_opa = arith.cmpf(arith.CmpFPredicate.OGE, opa, c_athr)
                    if_op = scf.IfOp(ok_opa, out_tys, has_else=True)
                    with ir.InsertionPoint(if_op.then_block):
                        t_raw = arith.mulf(c2_f, math_d.log(arith.mulf(opa, c_inv_athr)))
                        t = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OLT, t_raw, c_ext2), t_raw, c_ext2
                        )
                        ok_t = arith.cmpf(arith.CmpFPredicate.OGT, t, c0_f)
                        if_t = scf.IfOp(ok_t, out_tys, has_else=True)
                        with ir.InsertionPoint(if_t.then_block):
                            mx, my = _ptx_ld_global_v2_f32(m2_ir, g2_i64)
                            g9 = arith.muli(g_idx, arith.constant(idx_ty, 9))

                            def _lrt(j: int) -> ir.Value:
                                return memref_d.load(
                                    rt_ir,
                                    [g9 if j == 0 else arith.addi(g9, arith.constant(idx_ty, j))],
                                )

                            M00, M01, M02 = _lrt(0), _lrt(1), _lrt(2)
                            M10, M11, M12 = _lrt(3), _lrt(4), _lrt(5)
                            M20, M21, M22 = _lrt(6), _lrt(7), _lrt(8)
                            out_mx, out_my, out_a, out_b, out_c = _mlir_eval_2dgs_ell_conic(
                                mx,
                                my,
                                rx,
                                ry,
                                (M00, M01, M02, M10, M11, M12, M20, M21, M22),
                                t,
                                include_lp_pad=include_lp_pad,
                            )
                            scf.yield_([rx, ry, out_mx, out_my, out_a, out_b, out_c])
                        with ir.InsertionPoint(if_t.else_block):
                            scf.yield_([c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f])
                        scf.yield_(list(if_t.results))
                    with ir.InsertionPoint(if_op.else_block):
                        scf.yield_([c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f])
                    scf.yield_(list(if_op.results))
                with ir.InsertionPoint(if_vis.else_block):
                    scf.yield_([c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f])
                orx, _ory, omx, omy, oa, ob, oc = if_vis.results
                has_out = arith.cmpi(arith.CmpIPredicate.sgt, orx, c0_i32)
                if_st = scf.IfOp(has_out)
                with ir.InsertionPoint(if_st.then_block):
                    _ptx_st_global_v2_f32(omx, omy, om2_ir, g2_i64)
                    g3 = arith.muli(g_idx, arith.constant(idx_ty, 3))
                    memref_d.store(oa, ocon_ir, [g3])
                    memref_d.store(ob, ocon_ir, [arith.addi(g3, c1_idx)])
                    memref_d.store(oc, ocon_ir, [arith.addi(g3, c2_idx)])
                    scf.yield_([])
                scf.yield_([])

        _run(m2r, radr, rtr, opar, om2r, oconr)

    om2, ocon = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_entries * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_entries * 3,), jnp.float32),
        ),
        grid=(cdiv(n_entries, block),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(m2d_1d, rad_1d, rt_1d, opa_1d)
    return om2.reshape(orig_m2d_shape), ocon.reshape((*orig_m2d_shape[:-1], 3))


def conics_from_3dgut_pinhole_pallas(
    means: Array,
    quats: Array,
    scales: Array,
    viewmats: Array,
    Ks: Array,
    means2d: Array,
    radii: Array,
    opacities: Array,
) -> tuple[Array, Array]:
    """Build conservative opacity-aware silhouette ellipses for pinhole 3DGUT Gaussians.

    Computes the exact perspective projection dual conic of each 3D Mahalanobis ellipsoid
    ``{p : (p - mu)^T Sigma^-1 (p - mu) <= t}`` with ``t = 2 ln(opacity / ALPHA_THRESHOLD)`` in
    a mean-shifted normalized camera frame to avoid catastrophic cancellation, falling back to an
    AABB-covering diagonal ellipse for Gaussians near ``z = 0``, non-standard intrinsics, or
    degenerate scales/quaternions. Pair with ``isect_tiles_pallas(..., ell_means2d=ell_means2d)``
    so tile coverage is intersected with the projected AABB.
    """
    orig_m2d_shape = means2d.shape
    n_entries = int(opacities.size)
    if n_entries == 0:
        return (
            means2d.astype(jnp.float32),
            jnp.zeros((*orig_m2d_shape[:-1], 3), dtype=jnp.float32),
        )
    batch_shape = orig_m2d_shape[:-3]
    c_dim = int(orig_m2d_shape[-3])
    n_pts = int(orig_m2d_shape[-2])
    b_dim = n_entries // (c_dim * n_pts)
    cn = c_dim * n_pts
    means_1d = jnp.broadcast_to(means, (*batch_shape, n_pts, 3)).astype(jnp.float32).reshape(-1)
    quats_1d = jnp.broadcast_to(quats, (*batch_shape, n_pts, 4)).astype(jnp.float32).reshape(-1)
    scales_1d = jnp.broadcast_to(scales, (*batch_shape, n_pts, 3)).astype(jnp.float32).reshape(-1)
    vms_1d = (
        jnp.broadcast_to(viewmats, (*orig_m2d_shape[:-2], 4, 4)).astype(jnp.float32).reshape(-1)
    )
    ks_1d = jnp.broadcast_to(Ks, (*orig_m2d_shape[:-2], 3, 3)).astype(jnp.float32).reshape(-1)
    m2d_1d = means2d.astype(jnp.float32).reshape(-1)
    rad_1d = radii.astype(jnp.int32).reshape(-1)
    opa_1d = opacities.astype(jnp.float32).reshape(-1)
    block = 256

    def kernel(mr, qr, sr, vmr, kr, m2r, radr, opar, om2r, oconr):
        @plgpu.inline_mgpu(
            arg_types=(
                *(_REF_RO,) * 8,
                *(_REF_WO,) * 2,
            ),
            return_type=(),
        )
        def _run(ctx, m_ir, q_ir, s_ir, vm_ir, k_ir, m2_ir, rad_ir, opa_ir, om2_ir, ocon_ir):
            del ctx
            idx_ty = ir.IndexType.get()
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()
            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            bid_i32 = arith.index_cast(i32, gpu_d.block_id(gpu_d.Dimension.x))
            g_i32 = arith.addi(arith.muli(bid_i32, arith.constant(i32, block)), tid_i32)
            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, g_i32, arith.constant(i32, n_entries))
            )
            with ir.InsertionPoint(if_in.then_block):
                c0_i32 = arith.constant(i32, 0)
                c1_idx = arith.constant(idx_ty, 1)
                c2_idx = arith.constant(idx_ty, 2)
                c0_f = arith.constant(f32, 0.0)
                c05_f = arith.constant(f32, 0.5)
                c1_f = arith.constant(f32, 1.0)
                c2_f = arith.constant(f32, 2.0)
                cm2_f = arith.constant(f32, -2.0)
                c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
                c_inv_athr = arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
                c_ext2 = arith.constant(f32, float(GAUSSIAN_EXTEND * GAUSSIAN_EXTEND))
                g_idx = arith.index_cast(idx_ty, g_i32)
                g2_i64 = arith.shli(arith.extsi(i64, g_i32), arith.constant(i64, 1))
                rx, ry = _ptx_ld_global_v2_i32(rad_ir, g2_i64)
                vis = arith.andi(
                    arith.cmpi(arith.CmpIPredicate.sgt, rx, c0_i32),
                    arith.cmpi(arith.CmpIPredicate.sgt, ry, c0_i32),
                )
                if_vis = scf.IfOp(vis)
                with ir.InsertionPoint(if_vis.then_block):
                    opa = memref_d.load(opa_ir, [g_idx])
                    if_op = scf.IfOp(arith.cmpf(arith.CmpFPredicate.OGE, opa, c_athr))
                    with ir.InsertionPoint(if_op.then_block):
                        t_raw = arith.mulf(c2_f, math_d.log(arith.mulf(opa, c_inv_athr)))
                        t_in_range = arith.cmpf(arith.CmpFPredicate.OLE, t_raw, c_ext2)
                        t = arith.select(t_in_range, t_raw, c_ext2)
                        if_t = scf.IfOp(arith.cmpf(arith.CmpFPredicate.OGT, t, c0_f))
                        with ir.InsertionPoint(if_t.then_block):
                            if b_dim == 1:
                                b_i32 = c0_i32
                                rem_i32 = g_i32
                            else:
                                c_cn = arith.constant(i32, cn)
                                b_i32 = arith.divsi(g_i32, c_cn)
                                rem_i32 = arith.subi(g_i32, arith.muli(b_i32, c_cn))
                            if c_dim == 1:
                                c_i32 = c0_i32
                                n_i32 = rem_i32
                            else:
                                c_n = arith.constant(i32, n_pts)
                                c_i32 = arith.divsi(rem_i32, c_n)
                                n_i32 = arith.subi(rem_i32, arith.muli(c_i32, c_n))
                            g_bn_i32 = (
                                n_i32
                                if b_dim == 1
                                else arith.addi(
                                    arith.muli(b_i32, arith.constant(i32, n_pts)), n_i32
                                )
                            )
                            g_bc_i32 = (
                                c_i32
                                if b_dim == 1
                                else arith.addi(
                                    arith.muli(b_i32, arith.constant(i32, c_dim)), c_i32
                                )
                            )
                            bn3 = arith.muli(
                                arith.index_cast(idx_ty, g_bn_i32), arith.constant(idx_ty, 3)
                            )
                            bn4_i64 = arith.shli(arith.extsi(i64, g_bn_i32), arith.constant(i64, 2))
                            bc16_i64 = arith.shli(
                                arith.extsi(i64, g_bc_i32), arith.constant(i64, 4)
                            )
                            bc9 = arith.muli(
                                arith.index_cast(idx_ty, g_bc_i32), arith.constant(idx_ty, 9)
                            )

                            def _ld(ref: ir.Value, base: ir.Value, off: int) -> ir.Value:
                                return memref_d.load(
                                    ref,
                                    [
                                        base
                                        if off == 0
                                        else arith.addi(base, arith.constant(idx_ty, off))
                                    ],
                                )

                            px_w, py_w, pz_w = (
                                _ld(m_ir, bn3, 0),
                                _ld(m_ir, bn3, 1),
                                _ld(m_ir, bn3, 2),
                            )
                            sx, sy, sz = _ld(s_ir, bn3, 0), _ld(s_ir, bn3, 1), _ld(s_ir, bn3, 2)
                            qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, bn4_i64)
                            v00, v01, v02, v03 = _ptx_ld_global_v4_f32(vm_ir, bc16_i64)
                            v10, v11, v12, v13 = _ptx_ld_global_v4_f32(
                                vm_ir, arith.addi(bc16_i64, arith.constant(i64, 4))
                            )
                            v20, v21, v22, v23 = _ptx_ld_global_v4_f32(
                                vm_ir, arith.addi(bc16_i64, arith.constant(i64, 8))
                            )
                            k00, k01, k02 = _ld(k_ir, bc9, 0), _ld(k_ir, bc9, 1), _ld(k_ir, bc9, 2)
                            k10, k11, k12 = _ld(k_ir, bc9, 3), _ld(k_ir, bc9, 4), _ld(k_ir, bc9, 5)
                            k20, k21, k22 = _ld(k_ir, bc9, 6), _ld(k_ir, bc9, 7), _ld(k_ir, bc9, 8)
                            mx, my = _ptx_ld_global_v2_f32(m2_ir, g2_i64)

                            q_eps = arith.constant(f32, 1e-12)
                            q_n2 = math_d.fma(
                                qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz)))
                            )
                            q_ok = arith.cmpf(arith.CmpFPredicate.OGT, q_n2, q_eps)
                            q_inv = arith.divf(c1_f, math_d.sqrt(arith.select(q_ok, q_n2, c1_f)))
                            w, x = arith.mulf(qw, q_inv), arith.mulf(qx, q_inv)
                            y, z = arith.mulf(qy, q_inv), arith.mulf(qz, q_inv)
                            xx, yy, zz = arith.mulf(x, x), arith.mulf(y, y), arith.mulf(z, z)
                            xy, xz, yz = arith.mulf(x, y), arith.mulf(x, z), arith.mulf(y, z)
                            wx, wy, wz = arith.mulf(w, x), arith.mulf(w, y), arith.mulf(w, z)
                            aw00 = arith.mulf(math_d.fma(cm2_f, arith.addf(yy, zz), c1_f), sx)
                            aw01 = arith.mulf(arith.mulf(c2_f, arith.subf(xy, wz)), sy)
                            aw02 = arith.mulf(arith.mulf(c2_f, arith.addf(xz, wy)), sz)
                            aw10 = arith.mulf(arith.mulf(c2_f, arith.addf(xy, wz)), sx)
                            aw11 = arith.mulf(math_d.fma(cm2_f, arith.addf(xx, zz), c1_f), sy)
                            aw12 = arith.mulf(arith.mulf(c2_f, arith.subf(yz, wx)), sz)
                            aw20 = arith.mulf(arith.mulf(c2_f, arith.subf(xz, wy)), sx)
                            aw21 = arith.mulf(arith.mulf(c2_f, arith.addf(yz, wx)), sy)
                            aw22 = arith.mulf(math_d.fma(cm2_f, arith.addf(xx, yy), c1_f), sz)

                            def _dot3(a0, a1, a2, b0, b1, b2):
                                return math_d.fma(a0, b0, math_d.fma(a1, b1, arith.mulf(a2, b2)))

                            mx_c = arith.addf(_dot3(v00, v01, v02, px_w, py_w, pz_w), v03)
                            my_c = arith.addf(_dot3(v10, v11, v12, px_w, py_w, pz_w), v13)
                            mz_c = arith.addf(_dot3(v20, v21, v22, px_w, py_w, pz_w), v23)
                            ac00 = _dot3(v00, v01, v02, aw00, aw10, aw20)
                            ac01 = _dot3(v00, v01, v02, aw01, aw11, aw21)
                            ac02 = _dot3(v00, v01, v02, aw02, aw12, aw22)
                            ac10 = _dot3(v10, v11, v12, aw00, aw10, aw20)
                            ac11 = _dot3(v10, v11, v12, aw01, aw11, aw21)
                            ac12 = _dot3(v10, v11, v12, aw02, aw12, aw22)
                            ac20 = _dot3(v20, v21, v22, aw00, aw10, aw20)
                            ac21 = _dot3(v20, v21, v22, aw01, aw11, aw21)
                            ac22 = _dot3(v20, v21, v22, aw02, aw12, aw22)

                            mz_ok = arith.cmpf(
                                arith.CmpFPredicate.OGT, mz_c, arith.constant(f32, 1e-6)
                            )
                            safe_mz = arith.select(mz_ok, mz_c, c1_f)
                            inv_mz = arith.divf(c1_f, safe_mz)
                            ix, iy = arith.mulf(mx_c, inv_mz), arith.mulf(my_c, inv_mz)
                            b00 = math_d.fma(arith.negf(ix), ac20, ac00)
                            b01 = math_d.fma(arith.negf(ix), ac21, ac01)
                            b02 = math_d.fma(arith.negf(ix), ac22, ac02)
                            b10 = math_d.fma(arith.negf(iy), ac20, ac10)
                            b11 = math_d.fma(arith.negf(iy), ac21, ac11)
                            b12 = math_d.fma(arith.negf(iy), ac22, ac12)

                            mz2 = arith.mulf(mz_c, mz_c)
                            w_sq = _dot3(ac20, ac21, ac22, ac20, ac21, ac22)
                            d_neg = math_d.fma(arith.negf(t), w_sq, mz2)
                            d_ok = arith.andi(
                                mz_ok,
                                arith.cmpf(
                                    arith.CmpFPredicate.OGT,
                                    d_neg,
                                    arith.mulf(arith.constant(f32, 1e-4), mz2),
                                ),
                            )
                            safe_d = arith.select(d_ok, d_neg, c1_f)
                            t_inv_d = arith.divf(t, safe_d)
                            c0 = _dot3(b00, b01, b02, ac20, ac21, ac22)
                            c1 = _dot3(b10, b11, b12, ac20, ac21, ac22)
                            dx_n = arith.negf(arith.mulf(t_inv_d, c0))
                            dy_n = arith.negf(arith.mulf(t_inv_d, c1))
                            ex_n = arith.addf(ix, dx_n)
                            ey_n = arith.addf(iy, dy_n)
                            sn00 = math_d.fma(
                                t_inv_d, _dot3(b00, b01, b02, b00, b01, b02), arith.mulf(dx_n, dx_n)
                            )
                            sn01 = math_d.fma(
                                t_inv_d, _dot3(b00, b01, b02, b10, b11, b12), arith.mulf(dx_n, dy_n)
                            )
                            sn11 = math_d.fma(
                                t_inv_d, _dot3(b10, b11, b12, b10, b11, b12), arith.mulf(dy_n, dy_n)
                            )
                            ex = math_d.fma(k00, ex_n, k02)
                            ey = math_d.fma(k11, ey_n, k12)
                            s00 = arith.mulf(arith.mulf(k00, k00), sn00)
                            s01 = arith.mulf(arith.mulf(k00, k11), sn01)
                            s11 = arith.mulf(arith.mulf(k11, k11), sn11)
                            tr_s = arith.addf(s00, s11)
                            tr_cl = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, tr_s, c1_f), tr_s, c1_f
                            )
                            pad = math_d.fma(
                                arith.constant(f32, 1e-3), tr_cl, arith.constant(f32, 0.01)
                            )
                            e00 = arith.addf(s00, pad)
                            e11 = arith.addf(s11, pad)
                            inv_t = arith.divf(arith.constant(f32, 1.005), t)
                            c00 = arith.mulf(e00, inv_t)
                            c01 = arith.mulf(s01, inv_t)
                            c11 = arith.mulf(e11, inv_t)
                            det = math_d.fma(c00, c11, arith.negf(arith.mulf(c01, c01)))
                            rx_f = arith.sitofp(f32, rx)
                            ry_f = arith.sitofp(f32, ry)
                            lim_x = arith.mulf(rx_f, arith.constant(f32, 1.25))
                            lim_y = arith.mulf(ry_f, arith.constant(f32, 1.25))
                            k_ok = arith.andi(
                                arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OEQ, k01, c0_f),
                                    arith.cmpf(arith.CmpFPredicate.OEQ, k10, c0_f),
                                ),
                                arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OEQ, k20, c0_f),
                                    arith.andi(
                                        arith.cmpf(arith.CmpFPredicate.OEQ, k21, c0_f),
                                        arith.cmpf(arith.CmpFPredicate.OEQ, k22, c1_f),
                                    ),
                                ),
                            )
                            fin_ok = arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(det, det), c0_f),
                                arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(ex, ex), c0_f),
                                    arith.cmpf(arith.CmpFPredicate.OEQ, arith.subf(ey, ey), c0_f),
                                ),
                            )
                            use_ell = arith.andi(
                                arith.andi(arith.andi(d_ok, t_in_range), arith.andi(q_ok, k_ok)),
                                arith.andi(
                                    fin_ok,
                                    arith.andi(
                                        arith.cmpf(arith.CmpFPredicate.OGT, det, q_eps),
                                        arith.andi(
                                            arith.cmpf(
                                                arith.CmpFPredicate.OLE,
                                                e00,
                                                arith.mulf(lim_x, lim_x),
                                            ),
                                            arith.cmpf(
                                                arith.CmpFPredicate.OLE,
                                                e11,
                                                arith.mulf(lim_y, lim_y),
                                            ),
                                        ),
                                    ),
                                ),
                            )
                            inv_det = arith.divf(c1_f, arith.select(use_ell, det, c1_f))
                            rx_fb = arith.addf(rx_f, c1_f)
                            ry_fb = arith.addf(ry_f, c1_f)
                            t_half = arith.mulf(c05_f, t)
                            fb_a = arith.divf(t_half, arith.mulf(rx_fb, rx_fb))
                            fb_c = arith.divf(t_half, arith.mulf(ry_fb, ry_fb))
                            omx = arith.select(use_ell, ex, mx)
                            omy = arith.select(use_ell, ey, my)
                            oa = arith.select(use_ell, arith.mulf(c11, inv_det), fb_a)
                            ob = arith.select(use_ell, arith.negf(arith.mulf(c01, inv_det)), c0_f)
                            oc = arith.select(use_ell, arith.mulf(c00, inv_det), fb_c)
                            _ptx_st_global_v2_f32(omx, omy, om2_ir, g2_i64)
                            g3 = arith.muli(g_idx, arith.constant(idx_ty, 3))
                            memref_d.store(oa, ocon_ir, [g3])
                            memref_d.store(ob, ocon_ir, [arith.addi(g3, c1_idx)])
                            memref_d.store(oc, ocon_ir, [arith.addi(g3, c2_idx)])
                            scf.yield_([])
                        scf.yield_([])
                    scf.yield_([])
                scf.yield_([])

        _run(mr, qr, sr, vmr, kr, m2r, radr, opar, om2r, oconr)

    om2, ocon = mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_entries * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_entries * 3,), jnp.float32),
        ),
        grid=(cdiv(n_entries, block),),
        num_threads=2,
        pdl_wait=True,
        pdl_launch=True,
    )(means_1d, quats_1d, scales_1d, vms_1d, ks_1d, m2d_1d, rad_1d, opa_1d)
    return om2.reshape(orig_m2d_shape), ocon.reshape((*orig_m2d_shape[:-1], 3))
