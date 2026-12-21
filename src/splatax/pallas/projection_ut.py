# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused general Unscented Transform (3DGUT) projection kernel."""

from __future__ import annotations

import math
from typing import Any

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

from .._backend_utils import _pad_last
from .._cameras import (
    BivariateWindshieldModelParameters,
    CameraModel,
    ExternalDistortionModelParameters,
    ExternalDistortionReferencePolynomial,
    FThetaCameraDistortionParameters,
    FThetaPolynomialType,
    OpenCVFisheyeCameraModel,
    RollingShutterType,
    interpolate_pose7,
    ref_compute_order,
    viewmat_to_pose7,
)
from .._constants import (
    ALPHA_THRESHOLD,
    GAUSSIAN_EXTEND,
    MIN_COMPENSATION,
)
from .._lidar import (
    RowOffsetStructuredSpinningLidarModelParametersExt,
    SpinningDirection,
)
from ._mgpu import (
    _REF_RO,
    _REF_WO,
    _extract_splat,
    _ptx_abs,
    _ptx_ld_global_v4_f32,
    _ptx_st_global_v2_f32,
    _ptx_st_global_v2_i32,
    mgpu_call,
    mgpu_program_id,
)
from ._projection_ut_math import (
    _CAM_FISHEYE as _CAM_FISHEYE,
    _CAM_FTHETA as _CAM_FTHETA,
    _CAM_LIDAR as _CAM_LIDAR,
    _CAM_OPENCV_PINHOLE as _CAM_OPENCV_PINHOLE,
    _CAM_ORTHO as _CAM_ORTHO,
    _CAM_PINHOLE as _CAM_PINHOLE,
    _EPS_F32 as _EPS_F32,
    _INV_TWO_PI as _INV_TWO_PI,
    _LN2 as _LN2,
    _TWO_PI as _TWO_PI,
    _f32_clamp as _f32_clamp,
    _f32_max as _f32_max,
    _f32_min as _f32_min,
    _i32_max as _i32_max,
    _i32_min as _i32_min,
    _load_const_idx as _load_const_idx,
    _load_off as _load_off,
    _mlir_distort_ext_ray as _mlir_distort_ext_ray,
    _mlir_eval_bivariate_poly as _mlir_eval_bivariate_poly,
    _mlir_in_bounds as _mlir_in_bounds,
    _mlir_pos_mod_2pi as _mlir_pos_mod_2pi,
    _mlir_project_cam_pt as _mlir_project_cam_pt,
    _mlir_quat_rotate as _mlir_quat_rotate,
    _mlir_quat_slerp as _mlir_quat_slerp,
    _mlir_relative_time as _mlir_relative_time,
    _select_sigma_point as _select_sigma_point,
)
from ._projection_ut_pinhole import (
    fully_fused_projection_ut_pinhole_pallas as fully_fused_projection_ut_pinhole_pallas,
)


def _proj_ut_general_pallas(
    means_1d: Array,
    quats_1d: Array,
    scales_1d: Array,
    opacities_1d: Array,
    pose0_1d: Array,
    pose1_1d: Array,
    pose_mid_1d: Array,
    cam_params_1d: Array,
    extra_params_1d: Array,
    ext_coeffs_1d: Array,
    lidar_a2c_1d: Array,
    *,
    B: int,
    C: int,
    N: int,
    width: int,
    height: int,
    eps2d: float,
    near_plane: float,
    far_plane: float,
    radius_clip: float,
    w0_m: float,
    w0_c: float,
    wi: float,
    sqrt_d_lam: float,
    margin_factor: float,
    cam_mode: int,
    rs_mode: int,
    has_rs: bool,
    has_ext_dist: bool,
    ext_h_order: int,
    ext_v_order: int,
    ftheta_ref_poly: int,
    lidar_h_ccw: bool,
    lidar_v_ccw: bool,
    lidar_h_map: int,
    lidar_w_map: int,
    require_all_valid: bool,
    has_opacities: bool,
    calc_comp: bool,
    global_z_order: bool,
) -> tuple[Array, Array, Array, Array, Array]:
    n_total = B * C * N
    block = 256
    use_2d_grid = B * C <= 65535
    grid: tuple[int, ...] = (cdiv(N, block), B * C) if use_2d_grid else (cdiv(n_total, block),)
    use_radial_cull = (not global_z_order) and (cam_mode in (_CAM_LIDAR, _CAM_FTHETA))
    unroll_non_rs = (not has_rs) and (not has_ext_dist) and (cam_mode in (_CAM_PINHOLE, _CAM_ORTHO))

    def kernel(
        m_ref,
        q_ref,
        s_ref,
        op_ref,
        p0_ref,
        p1_ref,
        pm_ref,
        cp_ref,
        ep_ref,
        ec_ref,
        a2c_ref,
        o_rad,
        o_m2d,
        o_dep,
        o_con,
        o_cmp,
    ):
        g0_arg = mgpu_program_id(0)
        g1_arg = mgpu_program_id(1) if use_2d_grid else g0_arg

        arg_types: tuple[Any, ...] = (
            *((_REF_RO,) * 11),
            *((_REF_WO,) * 5),
            plgpu.Layout.WG_SPLAT,
            plgpu.Layout.WG_SPLAT,
        )

        @plgpu.inline_mgpu(arg_types=arg_types, return_type=())
        def _run_ut(
            ctx,
            m_ir,
            q_ir,
            s_ir,
            op_ir,
            p0_ir,
            p1_ir,
            pm_ir,
            cp_ir,
            ep_ir,
            ec_ir,
            a2c_ir,
            rad_o,
            m2d_o,
            dep_o,
            con_o,
            cmp_o,
            g0_fa,
            g1_fa,
        ):
            del ctx
            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            g0 = _extract_splat(g0_fa)

            if use_2d_grid:
                bc_i32 = _extract_splat(g1_fa)
                n_i32 = arith.addi(arith.muli(g0, arith.constant(i32, block)), tid_i32)
                in_b = arith.cmpi(arith.CmpIPredicate.slt, n_i32, arith.constant(i32, N))
            else:
                idx_i32_1d = arith.addi(arith.muli(g0, arith.constant(i32, block)), tid_i32)
                in_b = arith.cmpi(arith.CmpIPredicate.slt, idx_i32_1d, arith.constant(i32, n_total))

            if_in = scf.IfOp(in_b)
            with ir.InsertionPoint(if_in.then_block):
                c0_i1 = arith.constant(i1, 0)
                c1_i1 = arith.constant(i1, 1)
                c0_i32 = arith.constant(i32, 0)
                c1_i32 = arith.constant(i32, 1)
                c1_idx = arith.constant(idx_ty, 1)
                c2_idx = arith.constant(idx_ty, 2)
                c3_idx = arith.constant(idx_ty, 3)
                c0_f = arith.constant(f32, 0.0)
                c1_f = arith.constant(f32, 1.0)
                c2_f = arith.constant(f32, 2.0)
                c_eps = arith.constant(f32, _EPS_F32)

                if use_2d_grid:
                    c_N = arith.constant(i32, N)
                    b_i32 = c0_i32 if B == 1 else arith.divui(bc_i32, arith.constant(i32, C))
                    idx_i32 = arith.addi(arith.muli(bc_i32, c_N), n_i32)
                    bn_i32 = n_i32 if B == 1 else arith.addi(arith.muli(b_i32, c_N), n_i32)
                else:
                    c_N = arith.constant(i32, N)
                    idx_i32 = idx_i32_1d
                    bc_i32 = arith.divui(idx_i32, c_N)
                    n_i32 = arith.subi(idx_i32, arith.muli(bc_i32, c_N))
                    b_i32 = c0_i32 if B == 1 else arith.divui(bc_i32, arith.constant(i32, C))
                    bn_i32 = n_i32 if B == 1 else arith.addi(arith.muli(b_i32, c_N), n_i32)

                idx_i = arith.index_cast(idx_ty, idx_i32)
                bn_i = arith.index_cast(idx_ty, bn_i32)
                bc_i = arith.index_cast(idx_ty, bc_i32)

                bn3 = arith.muli(bn_i, c3_idx)
                mx = _load_off(m_ir, bn3, 0)
                my = _load_off(m_ir, bn3, 1)
                mz = _load_off(m_ir, bn3, 2)

                pb = arith.muli(bc_i, arith.constant(idx_ty, 7))
                mt0 = _load_off(pm_ir, pb, 0)
                mt1 = _load_off(pm_ir, pb, 1)
                mt2 = _load_off(pm_ir, pb, 2)
                mqw = _load_off(pm_ir, pb, 3)
                mqx = _load_off(pm_ir, pb, 4)
                mqy = _load_off(pm_ir, pb, 5)
                mqz = _load_off(pm_ir, pb, 6)
                rm0, rm1, rm2 = _mlir_quat_rotate(mqw, mqx, mqy, mqz, mx, my, mz)
                mc0 = arith.addf(rm0, mt0)
                mc1 = arith.addf(rm1, mt1)
                mc2 = arith.addf(rm2, mt2)

                need_radial = (not global_z_order) or use_radial_cull
                radial_dist = (
                    math_d.sqrt(
                        arith.addf(
                            arith.addf(arith.mulf(mc0, mc0), arith.mulf(mc1, mc1)),
                            arith.mulf(mc2, mc2),
                        )
                    )
                    if need_radial
                    else mc2
                )
                cull_depth = radial_dist if use_radial_cull else mc2
                depth_out = mc2 if global_z_order else radial_dist

                in_z = arith.andi(
                    arith.cmpf(
                        arith.CmpFPredicate.OGE, cull_depth, arith.constant(f32, float(near_plane))
                    ),
                    arith.cmpf(
                        arith.CmpFPredicate.OLE, cull_depth, arith.constant(f32, float(far_plane))
                    ),
                )

                # Results: [valid, rx, ry, mx2, my2, con0, con1, con2, comp]
                res_tys = [i1, i32, i32, f32, f32, f32, f32, f32, f32]
                if_z = scf.IfOp(in_z, res_tys, has_else=True)
                with ir.InsertionPoint(if_z.then_block):
                    bn4_i64 = arith.muli(arith.extsi(i64, bn_i32), arith.constant(i64, 4))
                    qw, qx, qy, qz = _ptx_ld_global_v4_f32(q_ir, bn4_i64)
                    q2 = arith.addf(
                        arith.addf(arith.mulf(qw, qw), arith.mulf(qx, qx)),
                        arith.addf(arith.mulf(qy, qy), arith.mulf(qz, qz)),
                    )
                    sx = _load_off(s_ir, bn3, 0)
                    sy = _load_off(s_ir, bn3, 1)
                    sz = _load_off(s_ir, bn3, 2)
                    geom_ok = arith.andi(
                        arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGT, q2, c_eps),
                            arith.cmpf(arith.CmpFPredicate.OGT, sx, c_eps),
                        ),
                        arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGT, sy, c_eps),
                            arith.cmpf(arith.CmpFPredicate.OGT, sz, c_eps),
                        ),
                    )
                    op_raw_z = memref_d.load(op_ir, [bn_i]) if has_opacities else c1_f
                    if has_opacities and not calc_comp:
                        geom_ok = arith.andi(
                            geom_ok,
                            arith.cmpf(
                                arith.CmpFPredicate.OGE,
                                op_raw_z,
                                arith.constant(f32, float(ALPHA_THRESHOLD)),
                            ),
                        )
                    if_g = scf.IfOp(geom_ok, res_tys, has_else=True)
                    with ir.InsertionPoint(if_g.then_block):
                        q_inv = math_d.rsqrt(q2)
                        w = arith.mulf(qw, q_inv)
                        x = arith.mulf(qx, q_inv)
                        y = arith.mulf(qy, q_inv)
                        z = arith.mulf(qz, q_inv)
                        c_sdl = arith.constant(f32, float(sqrt_d_lam))
                        s0 = arith.mulf(c_sdl, sx)
                        s1 = arith.mulf(c_sdl, sy)
                        s2 = arith.mulf(c_sdl, sz)

                        cam_base = arith.muli(bc_i, arith.constant(idx_ty, 16))
                        wf = arith.constant(f32, float(width))
                        hf = arith.constant(f32, float(height))
                        x_lo = arith.constant(f32, float(-margin_factor * width))
                        x_hi = arith.constant(f32, float((1.0 + margin_factor) * width))
                        y_lo = arith.constant(f32, float(-margin_factor * height))
                        y_hi = arith.constant(f32, float((1.0 + margin_factor) * height))

                        proj_kw = dict(
                            cam_mode=cam_mode,
                            has_ext_dist=has_ext_dist,
                            ext_h_order=ext_h_order,
                            ext_v_order=ext_v_order,
                            ftheta_ref_poly=ftheta_ref_poly,
                            lidar_h_ccw=lidar_h_ccw,
                            lidar_v_ccw=lidar_v_ccw,
                        )

                        if not has_rs:
                            # Compose q_cam = mq * q in 16 FLOPs
                            qcw = arith.subf(
                                arith.subf(
                                    arith.subf(arith.mulf(mqw, w), arith.mulf(mqx, x)),
                                    arith.mulf(mqy, y),
                                ),
                                arith.mulf(mqz, z),
                            )
                            qcx = arith.subf(
                                arith.addf(
                                    arith.addf(arith.mulf(mqw, x), arith.mulf(mqx, w)),
                                    arith.mulf(mqy, z),
                                ),
                                arith.mulf(mqz, y),
                            )
                            qcy = arith.addf(
                                arith.addf(
                                    arith.subf(arith.mulf(mqw, y), arith.mulf(mqx, z)),
                                    arith.mulf(mqy, w),
                                ),
                                arith.mulf(mqz, x),
                            )
                            qcz = arith.addf(
                                arith.subf(
                                    arith.addf(arith.mulf(mqw, z), arith.mulf(mqx, y)),
                                    arith.mulf(mqy, x),
                                ),
                                arith.mulf(mqz, w),
                            )

                            d0x = arith.mulf(
                                arith.subf(
                                    c1_f,
                                    arith.mulf(
                                        c2_f, arith.addf(arith.mulf(qcy, qcy), arith.mulf(qcz, qcz))
                                    ),
                                ),
                                s0,
                            )
                            d0y = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.addf(arith.mulf(qcx, qcy), arith.mulf(qcw, qcz))
                                ),
                                s0,
                            )
                            d0z = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.subf(arith.mulf(qcx, qcz), arith.mulf(qcw, qcy))
                                ),
                                s0,
                            )
                            d1x = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.subf(arith.mulf(qcx, qcy), arith.mulf(qcw, qcz))
                                ),
                                s1,
                            )
                            d1y = arith.mulf(
                                arith.subf(
                                    c1_f,
                                    arith.mulf(
                                        c2_f, arith.addf(arith.mulf(qcx, qcx), arith.mulf(qcz, qcz))
                                    ),
                                ),
                                s1,
                            )
                            d1z = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.addf(arith.mulf(qcy, qcz), arith.mulf(qcw, qcx))
                                ),
                                s1,
                            )
                            d2x = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.addf(arith.mulf(qcx, qcz), arith.mulf(qcw, qcy))
                                ),
                                s2,
                            )
                            d2y = arith.mulf(
                                arith.mulf(
                                    c2_f, arith.subf(arith.mulf(qcy, qcz), arith.mulf(qcw, qcx))
                                ),
                                s2,
                            )
                            d2z = arith.mulf(
                                arith.subf(
                                    c1_f,
                                    arith.mulf(
                                        c2_f, arith.addf(arith.mulf(qcx, qcx), arith.mulf(qcy, qcy))
                                    ),
                                ),
                                s2,
                            )

                            if unroll_non_rs:
                                pts_c = (
                                    (mc0, mc1, mc2),
                                    (
                                        arith.addf(mc0, d0x),
                                        arith.addf(mc1, d0y),
                                        arith.addf(mc2, d0z),
                                    ),
                                    (
                                        arith.addf(mc0, d1x),
                                        arith.addf(mc1, d1y),
                                        arith.addf(mc2, d1z),
                                    ),
                                    (
                                        arith.addf(mc0, d2x),
                                        arith.addf(mc1, d2y),
                                        arith.addf(mc2, d2z),
                                    ),
                                    (
                                        arith.subf(mc0, d0x),
                                        arith.subf(mc1, d0y),
                                        arith.subf(mc2, d0z),
                                    ),
                                    (
                                        arith.subf(mc0, d1x),
                                        arith.subf(mc1, d1y),
                                        arith.subf(mc2, d1z),
                                    ),
                                    (
                                        arith.subf(mc0, d2x),
                                        arith.subf(mc1, d2y),
                                        arith.subf(mc2, d2z),
                                    ),
                                )
                                pu: list[ir.Value] = []
                                pv: list[ir.Value] = []
                                n_valid_pts = c0_i32
                                for px_c, py_c, pz_c in pts_c:
                                    u_s, v_s, ok_s = _mlir_project_cam_pt(
                                        px_c,
                                        py_c,
                                        pz_c,
                                        cp_ir,
                                        cam_base,
                                        ep_ir,
                                        ec_ir,
                                        x_lo,
                                        x_hi,
                                        y_lo,
                                        y_hi,
                                        margin_factor,
                                        **proj_kw,
                                    )
                                    pu.append(arith.select(ok_s, u_s, c0_f))
                                    pv.append(arith.select(ok_s, v_s, c0_f))
                                    n_valid_pts = arith.addi(n_valid_pts, arith.extui(i32, ok_s))
                            else:
                                init_args = [c0_f] * 14 + [c0_i32]
                                for_s = scf.ForOp(
                                    arith.constant(idx_ty, 0),
                                    arith.constant(idx_ty, 7),
                                    c1_idx,
                                    init_args,
                                )
                                with ir.InsertionPoint(for_s.body):
                                    s_iv = for_s.induction_variable
                                    cur_pu = list(for_s.inner_iter_args[:7])
                                    cur_pv = list(for_s.inner_iter_args[7:14])
                                    cur_nv = for_s.inner_iter_args[14]
                                    px_c, py_c, pz_c = _select_sigma_point(
                                        s_iv,
                                        mc0,
                                        mc1,
                                        mc2,
                                        d0x,
                                        d0y,
                                        d0z,
                                        d1x,
                                        d1y,
                                        d1z,
                                        d2x,
                                        d2y,
                                        d2z,
                                    )
                                    u_s, v_s, ok_s = _mlir_project_cam_pt(
                                        px_c,
                                        py_c,
                                        pz_c,
                                        cp_ir,
                                        cam_base,
                                        ep_ir,
                                        ec_ir,
                                        x_lo,
                                        x_hi,
                                        y_lo,
                                        y_hi,
                                        margin_factor,
                                        **proj_kw,
                                    )
                                    u_v = arith.select(ok_s, u_s, c0_f)
                                    v_v = arith.select(ok_s, v_s, c0_f)
                                    nxt_pu: list[ir.Value] = []
                                    nxt_pv: list[ir.Value] = []
                                    for k_s in range(7):
                                        eq_k = arith.cmpi(
                                            arith.CmpIPredicate.eq,
                                            s_iv,
                                            arith.constant(idx_ty, k_s),
                                        )
                                        nxt_pu.append(arith.select(eq_k, u_v, cur_pu[k_s]))
                                        nxt_pv.append(arith.select(eq_k, v_v, cur_pv[k_s]))
                                    nxt_nv = arith.addi(cur_nv, arith.extui(i32, ok_s))
                                    scf.yield_([*nxt_pu, *nxt_pv, nxt_nv])
                                pu = list(for_s.results[:7])
                                pv = list(for_s.results[7:14])
                                n_valid_pts = for_s.results[14]
                        else:
                            # Rolling shutter: world-space sigma points + iterative pose refinement
                            r00 = arith.subf(
                                c1_f,
                                arith.mulf(c2_f, arith.addf(arith.mulf(y, y), arith.mulf(z, z))),
                            )
                            r01 = arith.mulf(c2_f, arith.subf(arith.mulf(x, y), arith.mulf(w, z)))
                            r02 = arith.mulf(c2_f, arith.addf(arith.mulf(x, z), arith.mulf(w, y)))
                            r10 = arith.mulf(c2_f, arith.addf(arith.mulf(x, y), arith.mulf(w, z)))
                            r11 = arith.subf(
                                c1_f,
                                arith.mulf(c2_f, arith.addf(arith.mulf(x, x), arith.mulf(z, z))),
                            )
                            r12 = arith.mulf(c2_f, arith.subf(arith.mulf(y, z), arith.mulf(w, x)))
                            r20 = arith.mulf(c2_f, arith.subf(arith.mulf(x, z), arith.mulf(w, y)))
                            r21 = arith.mulf(c2_f, arith.addf(arith.mulf(y, z), arith.mulf(w, x)))
                            r22 = arith.subf(
                                c1_f,
                                arith.mulf(c2_f, arith.addf(arith.mulf(x, x), arith.mulf(y, y))),
                            )

                            d0x, d0y, d0z = (
                                arith.mulf(r00, s0),
                                arith.mulf(r10, s0),
                                arith.mulf(r20, s0),
                            )
                            d1x, d1y, d1z = (
                                arith.mulf(r01, s1),
                                arith.mulf(r11, s1),
                                arith.mulf(r21, s1),
                            )
                            d2x, d2y, d2z = (
                                arith.mulf(r02, s2),
                                arith.mulf(r12, s2),
                                arith.mulf(r22, s2),
                            )

                            p0t0 = _load_off(p0_ir, pb, 0)
                            p0t1 = _load_off(p0_ir, pb, 1)
                            p0t2 = _load_off(p0_ir, pb, 2)
                            p0qw = _load_off(p0_ir, pb, 3)
                            p0qx = _load_off(p0_ir, pb, 4)
                            p0qy = _load_off(p0_ir, pb, 5)
                            p0qz = _load_off(p0_ir, pb, 6)

                            p1t0 = _load_off(p1_ir, pb, 0)
                            p1t1 = _load_off(p1_ir, pb, 1)
                            p1t2 = _load_off(p1_ir, pb, 2)
                            p1qw = _load_off(p1_ir, pb, 3)
                            p1qx = _load_off(p1_ir, pb, 4)
                            p1qy = _load_off(p1_ir, pb, 5)
                            p1qz = _load_off(p1_ir, pb, 6)

                            # Rotate each sigma point on demand by pose0 (and by pose1 ONLY on
                            # fallback) instead of holding 24 extra c0_*/c1_* floats across for_rs.
                            c10_i32 = arith.constant(i32, 10)
                            cm1_f = arith.constant(f32, -1.0)
                            c_tau_eps = arith.constant(f32, 1e-6)

                            use_online_rs = require_all_valid
                            init_args = (
                                ([c0_f] * 7 + [c0_i32])
                                if use_online_rs
                                else ([c0_f] * 14 + [c0_i32])
                            )
                            for_rs = scf.ForOp(
                                arith.constant(idx_ty, 0),
                                arith.constant(idx_ty, 7),
                                c1_idx,
                                init_args,
                            )
                            with ir.InsertionPoint(for_rs.body):
                                s_iv = for_rs.induction_variable
                                wx, wy, wz = _select_sigma_point(
                                    s_iv, mx, my, mz, d0x, d0y, d0z, d1x, d1y, d1z, d2x, d2y, d2z
                                )
                                r0x, r0y, r0z = _mlir_quat_rotate(
                                    p0qw, p0qx, p0qy, p0qz, wx, wy, wz
                                )
                                c0x = arith.addf(r0x, p0t0)
                                c0y = arith.addf(r0y, p0t1)
                                c0z = arith.addf(r0z, p0t2)

                                u0, v0, ok0 = _mlir_project_cam_pt(
                                    c0x,
                                    c0y,
                                    c0z,
                                    cp_ir,
                                    cam_base,
                                    ep_ir,
                                    ec_ir,
                                    x_lo,
                                    x_hi,
                                    y_lo,
                                    y_hi,
                                    margin_factor,
                                    **proj_kw,
                                )
                                # Only rotate & evaluate pose1 projection when pose0 failed.
                                if_fb = scf.IfOp(ok0, [f32, f32, i1], has_else=True)
                                with ir.InsertionPoint(if_fb.then_block):
                                    scf.yield_([u0, v0, c1_i1])
                                with ir.InsertionPoint(if_fb.else_block):
                                    r1x, r1y, r1z = _mlir_quat_rotate(
                                        p1qw, p1qx, p1qy, p1qz, wx, wy, wz
                                    )
                                    u1, v1, ok1 = _mlir_project_cam_pt(
                                        arith.addf(r1x, p1t0),
                                        arith.addf(r1y, p1t1),
                                        arith.addf(r1z, p1t2),
                                        cp_ir,
                                        cam_base,
                                        ep_ir,
                                        ec_ir,
                                        x_lo,
                                        x_hi,
                                        y_lo,
                                        y_hi,
                                        margin_factor,
                                        **proj_kw,
                                    )
                                    scf.yield_([u1, v1, ok1])

                                u_init, v_init, any_ok = (
                                    if_fb.results[0],
                                    if_fb.results[1],
                                    if_fb.results[2],
                                )

                                if_any = scf.IfOp(any_ok, [f32, f32, i1], has_else=True)
                                with ir.InsertionPoint(if_any.then_block):
                                    # State: [rs_it: i32, rs_done: i1, u: f32, v: f32, prev_tau: f32, last_ok: i1]
                                    wh_tys = [i32, i1, f32, f32, f32, i1]
                                    wh = scf.WhileOp(
                                        wh_tys, [c0_i32, c0_i1, u_init, v_init, cm1_f, c1_i1]
                                    )
                                    b_blk = wh.before.blocks.append(*wh_tys)
                                    with ir.InsertionPoint(b_blk):
                                        w_it, w_done = b_blk.arguments[0], b_blk.arguments[1]
                                        w_cond = arith.andi(
                                            arith.cmpi(arith.CmpIPredicate.slt, w_it, c10_i32),
                                            arith.xori(w_done, c1_i1),
                                        )
                                        scf.ConditionOp(w_cond, list(b_blk.arguments))

                                    a_blk = wh.after.blocks.append(*wh_tys)
                                    with ir.InsertionPoint(a_blk):
                                        w_it, _, w_u, w_v, w_ptau, w_lok = a_blk.arguments
                                        tau = _mlir_relative_time(
                                            w_u,
                                            w_v,
                                            width,
                                            height,
                                            ep_ir,
                                            a2c_ir,
                                            cam_mode=cam_mode,
                                            rs_mode=rs_mode,
                                            lidar_h_ccw=lidar_h_ccw,
                                            lidar_v_ccw=lidar_v_ccw,
                                            lidar_h_map=lidar_h_map,
                                            lidar_w_map=lidar_w_map,
                                        )
                                        conv_tau = arith.andi(
                                            arith.cmpi(arith.CmpIPredicate.sgt, w_it, c0_i32),
                                            arith.cmpf(
                                                arith.CmpFPredicate.OLT,
                                                _ptx_abs(arith.subf(tau, w_ptau)),
                                                c_tau_eps,
                                            ),
                                        )
                                        if_ct = scf.IfOp(
                                            conv_tau, [i1, f32, f32, f32, i1], has_else=True
                                        )
                                        with ir.InsertionPoint(if_ct.then_block):
                                            scf.yield_([c1_i1, w_u, w_v, w_ptau, w_lok])
                                        with ir.InsertionPoint(if_ct.else_block):
                                            omt = arith.subf(c1_f, tau)
                                            tt0 = arith.addf(
                                                arith.mulf(omt, p0t0), arith.mulf(tau, p1t0)
                                            )
                                            tt1 = arith.addf(
                                                arith.mulf(omt, p0t1), arith.mulf(tau, p1t1)
                                            )
                                            tt2 = arith.addf(
                                                arith.mulf(omt, p0t2), arith.mulf(tau, p1t2)
                                            )
                                            tqw, tqx, tqy, tqz = _mlir_quat_slerp(
                                                p0qw, p0qx, p0qy, p0qz, p1qw, p1qx, p1qy, p1qz, tau
                                            )
                                            ctx_r, cty_r, ctz_r = _mlir_quat_rotate(
                                                tqw, tqx, tqy, tqz, wx, wy, wz
                                            )
                                            un, vn, okn = _mlir_project_cam_pt(
                                                arith.addf(ctx_r, tt0),
                                                arith.addf(cty_r, tt1),
                                                arith.addf(ctz_r, tt2),
                                                cp_ir,
                                                cam_base,
                                                ep_ir,
                                                ec_ir,
                                                x_lo,
                                                x_hi,
                                                y_lo,
                                                y_hi,
                                                margin_factor,
                                                **proj_kw,
                                            )
                                            nu = arith.select(okn, un, w_u)
                                            nv = arith.select(okn, vn, w_v)
                                            ndone = arith.xori(okn, c1_i1)
                                            scf.yield_([ndone, nu, nv, tau, okn])
                                        scf.YieldOp(
                                            [
                                                arith.addi(w_it, c1_i32),
                                                if_ct.results[0],
                                                if_ct.results[1],
                                                if_ct.results[2],
                                                if_ct.results[3],
                                                if_ct.results[4],
                                            ]
                                        )
                                    ok_f = wh.results[5]
                                    scf.yield_(
                                        [
                                            arith.select(ok_f, wh.results[2], c0_f),
                                            arith.select(ok_f, wh.results[3], c0_f),
                                            ok_f,
                                        ]
                                    )
                                with ir.InsertionPoint(if_any.else_block):
                                    scf.yield_([c0_f, c0_f, c0_i1])

                                u_v, v_v, ok_s = (
                                    if_any.results[0],
                                    if_any.results[1],
                                    if_any.results[2],
                                )
                                if use_online_rs:
                                    cu0, cv0, csdu, csdv, csdu2, csduv, csdv2, cur_nv = (
                                        for_rs.inner_iter_args
                                    )
                                    is_s0 = arith.cmpi(
                                        arith.CmpIPredicate.eq, s_iv, arith.constant(idx_ty, 0)
                                    )
                                    nu0 = arith.select(is_s0, u_v, cu0)
                                    nv0 = arith.select(is_s0, v_v, cv0)
                                    du = arith.select(is_s0, c0_f, arith.subf(u_v, cu0))
                                    dv = arith.select(is_s0, c0_f, arith.subf(v_v, cv0))
                                    scf.yield_(
                                        [
                                            nu0,
                                            nv0,
                                            arith.addf(csdu, du),
                                            arith.addf(csdv, dv),
                                            math_d.fma(du, du, csdu2),
                                            math_d.fma(du, dv, csduv),
                                            math_d.fma(dv, dv, csdv2),
                                            arith.addi(cur_nv, arith.extui(i32, ok_s)),
                                        ]
                                    )
                                else:
                                    cur_pu = list(for_rs.inner_iter_args[:7])
                                    cur_pv = list(for_rs.inner_iter_args[7:14])
                                    cur_nv = for_rs.inner_iter_args[14]
                                    nxt_pu = []
                                    nxt_pv = []
                                    for k_s in range(7):
                                        eq_k = arith.cmpi(
                                            arith.CmpIPredicate.eq,
                                            s_iv,
                                            arith.constant(idx_ty, k_s),
                                        )
                                        nxt_pu.append(arith.select(eq_k, u_v, cur_pu[k_s]))
                                        nxt_pv.append(arith.select(eq_k, v_v, cur_pv[k_s]))
                                    nxt_nv = arith.addi(cur_nv, arith.extui(i32, ok_s))
                                    scf.yield_([*nxt_pu, *nxt_pv, nxt_nv])

                            if use_online_rs:
                                rs_u0, rs_v0, rs_sdu, rs_sdv, rs_sdu2, rs_sduv, rs_sdv2 = (
                                    for_rs.results[:7]
                                )
                                n_valid_pts = for_rs.results[7]
                                pu = []
                                pv = []
                            else:
                                pu = list(for_rs.results[:7])
                                pv = list(for_rs.results[7:14])
                                n_valid_pts = for_rs.results[14]

                        ut_ok = (
                            arith.cmpi(arith.CmpIPredicate.eq, n_valid_pts, arith.constant(i32, 7))
                            if require_all_valid
                            else arith.cmpi(arith.CmpIPredicate.sgt, n_valid_pts, c0_i32)
                        )
                        if_ut = scf.IfOp(ut_ok, res_tys, has_else=True)
                        with ir.InsertionPoint(if_ut.then_block):
                            c_w0m = arith.constant(f32, float(w0_m))
                            c_w0c = arith.constant(f32, float(w0_c))
                            c_wi = arith.constant(f32, float(wi))

                            if has_rs and require_all_valid:
                                c_dm_w = arith.constant(f32, float(w0_c + 6.0 * wi - 2.0))
                                dmu = arith.mulf(c_wi, rs_sdu)
                                dmv = arith.mulf(c_wi, rs_sdv)
                                mx2 = arith.addf(rs_u0, dmu)
                                my2 = arith.addf(rs_v0, dmv)
                                cov00 = math_d.fma(
                                    c_dm_w, arith.mulf(dmu, dmu), arith.mulf(c_wi, rs_sdu2)
                                )
                                cov01 = math_d.fma(
                                    c_dm_w, arith.mulf(dmu, dmv), arith.mulf(c_wi, rs_sduv)
                                )
                                cov11 = math_d.fma(
                                    c_dm_w, arith.mulf(dmv, dmv), arith.mulf(c_wi, rs_sdv2)
                                )
                            else:
                                sum_u = pu[1]
                                sum_v = pv[1]
                                for k_s in range(2, 7):
                                    sum_u = arith.addf(sum_u, pu[k_s])
                                    sum_v = arith.addf(sum_v, pv[k_s])
                                mx2 = math_d.fma(c_w0m, pu[0], arith.mulf(c_wi, sum_u))
                                my2 = math_d.fma(c_w0m, pv[0], arith.mulf(c_wi, sum_v))

                                du0 = arith.subf(pu[0], mx2)
                                dv0 = arith.subf(pv[0], my2)
                                cov00 = arith.mulf(arith.mulf(c_w0c, du0), du0)
                                cov01 = arith.mulf(arith.mulf(c_w0c, du0), dv0)
                                cov11 = arith.mulf(arith.mulf(c_w0c, dv0), dv0)
                                for k_s in range(1, 7):
                                    dus = arith.subf(pu[k_s], mx2)
                                    dvs = arith.subf(pv[k_s], my2)
                                    cov00 = math_d.fma(arith.mulf(c_wi, dus), dus, cov00)
                                    cov01 = math_d.fma(arith.mulf(c_wi, dus), dvs, cov01)
                                    cov11 = math_d.fma(arith.mulf(c_wi, dvs), dvs, cov11)

                            det_orig = arith.subf(
                                arith.mulf(cov00, cov11), arith.mulf(cov01, cov01)
                            )
                            c_eps2d = arith.constant(f32, float(eps2d))
                            c00 = arith.addf(cov00, c_eps2d)
                            c01 = cov01
                            c11 = arith.addf(cov11, c_eps2d)
                            det_blur = arith.subf(arith.mulf(c00, c11), arith.mulf(c01, c01))
                            cov_ok = arith.andi(
                                arith.cmpf(arith.CmpFPredicate.OGT, det_blur, c0_f),
                                arith.andi(
                                    arith.cmpf(arith.CmpFPredicate.OGT, c00, c0_f),
                                    arith.cmpf(arith.CmpFPredicate.OGT, c11, c0_f),
                                ),
                            )

                            if_cov = scf.IfOp(cov_ok, res_tys, has_else=True)
                            with ir.InsertionPoint(if_cov.then_block):
                                inv_det = arith.divf(c1_f, det_blur)
                                con0 = arith.mulf(c11, inv_det)
                                con1 = arith.mulf(arith.negf(c01), inv_det)
                                con2 = arith.mulf(c00, inv_det)
                                if calc_comp:
                                    c_mc2 = arith.constant(
                                        f32, float(MIN_COMPENSATION * MIN_COMPENSATION)
                                    )
                                    comp_val = math_d.sqrt(
                                        _f32_max(c_mc2, arith.mulf(det_orig, inv_det))
                                    )
                                else:
                                    comp_val = c0_f

                                c_ext = arith.constant(f32, float(GAUSSIAN_EXTEND))
                                if has_opacities:
                                    eff_op = (
                                        arith.mulf(op_raw_z, comp_val) if calc_comp else op_raw_z
                                    )
                                    c_athr = arith.constant(f32, float(ALPHA_THRESHOLD))
                                    op_ok = arith.cmpf(arith.CmpFPredicate.OGE, eff_op, c_athr)
                                    if_op = scf.IfOp(op_ok, [i1, f32], has_else=True)
                                    with ir.InsertionPoint(if_op.then_block):
                                        lg_term = arith.mulf(
                                            arith.constant(f32, float(2.0 * _LN2)),
                                            math_d.log2(
                                                arith.mulf(
                                                    eff_op,
                                                    arith.constant(
                                                        f32, float(1.0 / ALPHA_THRESHOLD)
                                                    ),
                                                )
                                            ),
                                        )
                                        ext_v = _f32_min(
                                            c_ext, math_d.sqrt(_f32_max(c0_f, lg_term))
                                        )
                                        scf.yield_([c1_i1, ext_v])
                                    with ir.InsertionPoint(if_op.else_block):
                                        scf.yield_([c0_i1, c_ext])
                                    val_op, extend = if_op.results[0], if_op.results[1]
                                else:
                                    val_op, extend = c1_i1, c_ext

                                if_rad = scf.IfOp(val_op, res_tys, has_else=True)
                                with ir.InsertionPoint(if_rad.then_block):
                                    rxf = math_d.ceil(
                                        arith.mulf(extend, math_d.sqrt(_f32_max(c0_f, c00)))
                                    )
                                    ryf = math_d.ceil(
                                        arith.mulf(extend, math_d.sqrt(_f32_max(c0_f, c11)))
                                    )
                                    r_ok = arith.cmpf(
                                        arith.CmpFPredicate.OGT,
                                        _f32_max(rxf, ryf),
                                        arith.constant(f32, float(radius_clip)),
                                    )
                                    if cam_mode != _CAM_LIDAR:
                                        in_scr = arith.andi(
                                            arith.andi(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT,
                                                    arith.addf(mx2, rxf),
                                                    c0_f,
                                                ),
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OLT,
                                                    arith.subf(mx2, rxf),
                                                    wf,
                                                ),
                                            ),
                                            arith.andi(
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OGT,
                                                    arith.addf(my2, ryf),
                                                    c0_f,
                                                ),
                                                arith.cmpf(
                                                    arith.CmpFPredicate.OLT,
                                                    arith.subf(my2, ryf),
                                                    hf,
                                                ),
                                            ),
                                        )
                                        r_ok = arith.andi(r_ok, in_scr)
                                    rx = arith.select(r_ok, arith.fptosi(i32, rxf), c0_i32)
                                    ry = arith.select(r_ok, arith.fptosi(i32, ryf), c0_i32)
                                    scf.yield_([r_ok, rx, ry, mx2, my2, con0, con1, con2, comp_val])
                                with ir.InsertionPoint(if_rad.else_block):
                                    scf.yield_(
                                        [c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f]
                                    )
                                scf.yield_(list(if_rad.results))
                            with ir.InsertionPoint(if_cov.else_block):
                                scf.yield_(
                                    [c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f]
                                )
                            scf.yield_(list(if_cov.results))
                        with ir.InsertionPoint(if_ut.else_block):
                            scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])
                        scf.yield_(list(if_ut.results))
                    with ir.InsertionPoint(if_g.else_block):
                        scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])
                    scf.yield_(list(if_g.results))
                with ir.InsertionPoint(if_z.else_block):
                    scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])

                rv = list(if_z.results)
                v_ok = rv[0]
                i2_i64 = arith.shli(arith.extsi(i64, idx_i32), arith.constant(i64, 1))
                idx3 = arith.muli(idx_i, c3_idx)
                _ptx_st_global_v2_i32(
                    arith.select(v_ok, rv[1], c0_i32),
                    arith.select(v_ok, rv[2], c0_i32),
                    rad_o,
                    i2_i64,
                )
                _ptx_st_global_v2_f32(
                    arith.select(v_ok, rv[3], c0_f),
                    arith.select(v_ok, rv[4], c0_f),
                    m2d_o,
                    i2_i64,
                )
                memref_d.store(arith.select(v_ok, depth_out, c0_f), dep_o, [idx_i])
                memref_d.store(arith.select(v_ok, rv[5], c0_f), con_o, [idx3])
                memref_d.store(arith.select(v_ok, rv[6], c0_f), con_o, [arith.addi(idx3, c1_idx)])
                memref_d.store(arith.select(v_ok, rv[7], c0_f), con_o, [arith.addi(idx3, c2_idx)])
                if calc_comp:
                    memref_d.store(arith.select(v_ok, rv[8], c0_f), cmp_o, [idx_i])
                scf.yield_([])

        _run_ut(
            m_ref,
            q_ref,
            s_ref,
            op_ref,
            p0_ref,
            p1_ref,
            pm_ref,
            cp_ref,
            ep_ref,
            ec_ref,
            a2c_ref,
            o_rad,
            o_m2d,
            o_dep,
            o_con,
            o_cmp,
            g0_arg,
            g1_arg,
        )

    return mgpu_call(
        kernel,
        out_shape=(
            jax.ShapeDtypeStruct((n_total * 2,), jnp.int32),
            jax.ShapeDtypeStruct((n_total * 2,), jnp.float32),
            jax.ShapeDtypeStruct((n_total,), jnp.float32),
            jax.ShapeDtypeStruct((n_total * 3,), jnp.float32),
            jax.ShapeDtypeStruct((n_total if calc_comp else 1,), jnp.float32),
        ),
        grid=grid,
        num_threads=2,
        uninit_outputs=True,
        pdl_wait=True,
        pdl_launch=True,
    )(
        means_1d,
        quats_1d,
        scales_1d,
        opacities_1d,
        pose0_1d,
        pose1_1d,
        pose_mid_1d,
        cam_params_1d,
        extra_params_1d,
        ext_coeffs_1d,
        lidar_a2c_1d,
    )


def fully_fused_projection_ut_pallas(
    means: Array,
    quats: Array,
    scales: Array,
    opacities: Array | None,
    viewmats: Array,
    Ks: Array,
    width: int,
    height: int,
    *,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    calc_compensations: bool = False,
    camera_model: CameraModel = "pinhole",
    radial_coeffs: Array | None = None,
    tangential_coeffs: Array | None = None,
    thin_prism_coeffs: Array | None = None,
    ftheta_coeffs: FThetaCameraDistortionParameters | None = None,
    lidar_coeffs: RowOffsetStructuredSpinningLidarModelParametersExt | None = None,
    external_distortion_coeffs: ExternalDistortionModelParameters | None = None,
    rolling_shutter: RollingShutterType = RollingShutterType.GLOBAL,
    viewmats_rs: Array | None = None,
    ut_alpha: float = 0.1,
    ut_beta: float = 2.0,
    ut_kappa: float = 0.0,
    margin_factor: float = 0.1,
    require_all_valid: bool = True,
    global_z_order: bool = True,
) -> tuple[Array, Array, Array, Array, Array | None]:
    """General non-differentiable Pallas Mosaic GPU UT projection for all camera models and LiDAR."""
    means = jnp.asarray(means)
    quats = jnp.asarray(quats)
    scales = jnp.asarray(scales)
    viewmats = jnp.asarray(viewmats)
    Ks = jnp.asarray(Ks)

    batch_shape = means.shape[:-2]
    B = int(math.prod(batch_shape)) if batch_shape else 1
    N = int(means.shape[-2])
    C = int(viewmats.shape[-3])
    out_prefix = (*batch_shape, C, N)
    n_total = B * C * N
    if n_total == 0:
        return (
            jnp.zeros((*out_prefix, 2), dtype=jnp.int32),
            jnp.zeros((*out_prefix, 2), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32),
            jnp.zeros((*out_prefix, 3), dtype=jnp.float32),
            jnp.zeros(out_prefix, dtype=jnp.float32) if calc_compensations else None,
        )

    D = 3.0
    lam = ut_alpha * ut_alpha * (D + ut_kappa) - D
    denom = D + lam
    w0_m = float(lam / denom)
    w0_c = float(lam / denom + (1.0 - ut_alpha * ut_alpha + ut_beta))
    wi = float(1.0 / (2.0 * denom))
    sqrt_d_lam = float(math.sqrt(denom))

    rs_enum = RollingShutterType(rolling_shutter)
    has_rs = rs_enum != RollingShutterType.GLOBAL and viewmats_rs is not None
    rs_mode = int(rs_enum)

    bc_shape = (*batch_shape, C)
    vm0 = jnp.broadcast_to(jnp.asarray(viewmats, dtype=jnp.float32), (*bc_shape, 4, 4))
    p0 = viewmat_to_pose7(vm0)
    if has_rs:
        vm1 = jnp.broadcast_to(jnp.asarray(viewmats_rs, dtype=jnp.float32), (*bc_shape, 4, 4))
        p1 = viewmat_to_pose7(vm1)
        p_mid = interpolate_pose7(p0, p1, jnp.full(bc_shape, 0.5, dtype=jnp.float32))
    else:
        p1 = jnp.zeros((1,), dtype=jnp.float32)
        p_mid = p0

    Ks_b = jnp.broadcast_to(jnp.asarray(Ks, dtype=jnp.float32), (*bc_shape, 3, 3))
    fx = Ks_b[..., 0, 0]
    fy = Ks_b[..., 1, 1]
    cx = Ks_b[..., 0, 2]
    cy = Ks_b[..., 1, 2]

    extra_arr = jnp.zeros((16,), dtype=jnp.float32)
    lidar_a2c = jnp.zeros((1,), dtype=jnp.int32)
    ftheta_ref_poly = 0
    lidar_h_ccw = True
    lidar_v_ccw = True
    lidar_h_map = 1
    lidar_w_map = 1

    if camera_model == "pinhole":
        if radial_coeffs is None and tangential_coeffs is None and thin_prism_coeffs is None:
            cam_mode = _CAM_PINHOLE
            cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
            cam_params = (
                cam_params.at[..., 0]
                .set(fx)
                .at[..., 1]
                .set(fy)
                .at[..., 2]
                .set(cx)
                .at[..., 3]
                .set(cy)
            )
        else:
            cam_mode = _CAM_OPENCV_PINHOLE
            rad6 = _pad_last(radial_coeffs, 6, bc_shape)
            tan2 = _pad_last(tangential_coeffs, 2, bc_shape)
            tp4 = _pad_last(thin_prism_coeffs, 4, bc_shape)
            cam_params = jnp.concatenate(
                [fx[..., None], fy[..., None], cx[..., None], cy[..., None], rad6, tan2, tp4],
                axis=-1,
            )
    elif camera_model == "ortho":
        cam_mode = _CAM_ORTHO
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        cam_params = (
            cam_params.at[..., 0].set(fx).at[..., 1].set(fy).at[..., 2].set(cx).at[..., 3].set(cy)
        )
    elif camera_model == "fisheye":
        cam_mode = _CAM_FISHEYE
        rad4 = _pad_last(radial_coeffs, 4, bc_shape)
        max_ang = OpenCVFisheyeCameraModel._compute_max_angle(Ks_b, rad4, width, height)
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        cam_params = (
            cam_params.at[..., 0]
            .set(fx)
            .at[..., 1]
            .set(fy)
            .at[..., 2]
            .set(cx)
            .at[..., 3]
            .set(cy)
            .at[..., 4:8]
            .set(rad4)
            .at[..., 8]
            .set(max_ang)
        )
    elif camera_model == "ftheta":
        if ftheta_coeffs is None:
            raise ValueError("camera_model='ftheta' requires ftheta_coeffs")
        cam_mode = _CAM_FTHETA
        ftheta_ref_poly = (
            1 if ftheta_coeffs.reference_poly == FThetaPolynomialType.ANGLE_TO_PIXELDIST else 0
        )
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        cam_params = cam_params.at[..., 2].set(cx + 0.5).at[..., 3].set(cy + 0.5)
        extra_arr = jnp.asarray(
            list(ftheta_coeffs.pixeldist_to_angle_poly)
            + list(ftheta_coeffs.angle_to_pixeldist_poly)
            + [float(ftheta_coeffs.max_angle)]
            + [float(v) for v in ftheta_coeffs.linear_cde],
            dtype=jnp.float32,
        )
    elif camera_model == "lidar":
        if lidar_coeffs is None:
            raise ValueError("camera_model='lidar' requires lidar_coeffs")
        cam_mode = _CAM_LIDAR
        cam_params = jnp.zeros((*bc_shape, 16), dtype=jnp.float32)
        lidar_h_ccw = lidar_coeffs.fov_horiz_rad.direction == SpinningDirection.COUNTER_CLOCKWISE
        lidar_v_ccw = lidar_coeffs.fov_vert_rad.direction == SpinningDirection.COUNTER_CLOCKWISE
        extra_arr = (
            jnp.zeros((16,), dtype=jnp.float32)
            .at[:5]
            .set(
                jnp.array(
                    [
                        float(lidar_coeffs.fov_horiz_rad.start),
                        float(lidar_coeffs.fov_horiz_rad.span),
                        float(lidar_coeffs.fov_vert_rad.start),
                        float(lidar_coeffs.fov_vert_rad.span),
                        float(lidar_coeffs.n_columns),
                    ],
                    dtype=jnp.float32,
                )
            )
        )
        if has_rs:
            a2c = jnp.asarray(lidar_coeffs.angles_to_columns_map, dtype=jnp.int32)
            lidar_h_map, lidar_w_map = int(a2c.shape[0]), int(a2c.shape[1])
            lidar_a2c = a2c.reshape(-1)
    else:
        raise ValueError(f"Unsupported camera_model: {camera_model!r}")

    has_ext_dist = external_distortion_coeffs is not None and camera_model != "lidar"
    ext_h_order = 0
    ext_v_order = 0
    ext_coeffs = jnp.zeros((1,), dtype=jnp.float32)
    if has_ext_dist:
        if not isinstance(external_distortion_coeffs, BivariateWindshieldModelParameters):
            raise TypeError(
                f"Unsupported external distortion type: {type(external_distortion_coeffs).__name__}"
            )
        if (
            external_distortion_coeffs.reference_poly
            == ExternalDistortionReferencePolynomial.BACKWARD
        ):
            hp = external_distortion_coeffs.horizontal_poly_inverse
            vp = external_distortion_coeffs.vertical_poly_inverse
        else:
            hp = external_distortion_coeffs.horizontal_poly
            vp = external_distortion_coeffs.vertical_poly
        ext_h_order = ref_compute_order(int(hp.shape[-1]))
        ext_v_order = ref_compute_order(int(vp.shape[-1]))
        hp_pad = jnp.pad(hp.astype(jnp.float32), (0, 21 - int(hp.shape[-1])))
        vp_pad = jnp.pad(vp.astype(jnp.float32), (0, 21 - int(vp.shape[-1])))
        ext_coeffs = jnp.concatenate([hp_pad, vp_pad], axis=0)

    has_op = opacities is not None
    op_arg = (
        jnp.zeros((1,), dtype=jnp.float32)
        if not has_op
        else jax.lax.stop_gradient(
            jnp.broadcast_to(jnp.asarray(opacities, dtype=jnp.float32), (*batch_shape, N)).reshape(
                -1
            )
        )
    )

    radii, m2d, depths, conics, comp = _proj_ut_general_pallas(
        jax.lax.stop_gradient(
            jnp.broadcast_to(means.astype(jnp.float32), (*batch_shape, N, 3)).reshape(-1)
        ),
        jax.lax.stop_gradient(
            jnp.broadcast_to(quats.astype(jnp.float32), (*batch_shape, N, 4)).reshape(-1)
        ),
        jax.lax.stop_gradient(
            jnp.broadcast_to(scales.astype(jnp.float32), (*batch_shape, N, 3)).reshape(-1)
        ),
        op_arg,
        jax.lax.stop_gradient(p0.reshape(-1)),
        jax.lax.stop_gradient(p1.reshape(-1)),
        jax.lax.stop_gradient(p_mid.reshape(-1)),
        jax.lax.stop_gradient(cam_params.reshape(-1)),
        jax.lax.stop_gradient(extra_arr),
        jax.lax.stop_gradient(ext_coeffs),
        lidar_a2c,
        B=B,
        C=C,
        N=N,
        width=int(width),
        height=int(height),
        eps2d=float(eps2d),
        near_plane=float(near_plane),
        far_plane=float(far_plane),
        radius_clip=float(radius_clip),
        w0_m=w0_m,
        w0_c=w0_c,
        wi=wi,
        sqrt_d_lam=sqrt_d_lam,
        margin_factor=float(margin_factor),
        cam_mode=cam_mode,
        rs_mode=rs_mode,
        has_rs=has_rs,
        has_ext_dist=has_ext_dist,
        ext_h_order=ext_h_order,
        ext_v_order=ext_v_order,
        ftheta_ref_poly=ftheta_ref_poly,
        lidar_h_ccw=lidar_h_ccw,
        lidar_v_ccw=lidar_v_ccw,
        lidar_h_map=lidar_h_map,
        lidar_w_map=lidar_w_map,
        require_all_valid=bool(require_all_valid),
        has_opacities=has_op,
        calc_comp=bool(calc_compensations),
        global_z_order=bool(global_z_order),
    )
    return (
        radii.reshape(*out_prefix, 2),
        m2d.reshape(*out_prefix, 2),
        depths.reshape(*out_prefix),
        conics.reshape(*out_prefix, 3),
        comp.reshape(*out_prefix) if calc_compensations else None,
    )


__all__ = [
    "fully_fused_projection_ut_pallas",
    "fully_fused_projection_ut_pinhole_pallas",
]
