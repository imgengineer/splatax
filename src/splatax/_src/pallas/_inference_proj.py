# SPDX-FileCopyrightText: Copyright (c) 2026 splatax contributors.
# SPDX-License-Identifier: Apache-2.0

"""Pallas Mosaic GPU fused inference projection/SH kernel and shared FP16 helpers."""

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

from ..constants import (
    ALPHA_THRESHOLD,
    GAUSSIAN_EXTEND,
    SH_C0,
    SH_C1 as _C1,
    SH_C2_0 as _C2_0,
    SH_C2_2 as _C2_2,
    SH_C2_2B as _C2_2B,
    SH_C2_4 as _C2_4,
    SH_C3_0 as _C3_0,
    SH_C3_1 as _C3_1,
    SH_C3_2A as _C3_2A,
    SH_C3_2B as _C3_2B,
    SH_C3_3A as _C3_3A,
    SH_C3_3B as _C3_3B,
)
from ._inference_common import (
    _CULL_EXTENT_ABS as _CULL_EXTENT_ABS,
    _CULL_EXTENT_REL as _CULL_EXTENT_REL,
    _CULL_Q_MAX as _CULL_Q_MAX,
    _CULL_SIGMA_ABS as _CULL_SIGMA_ABS,
    _CULL_SIGMA_REL as _CULL_SIGMA_REL,
    _LN2 as _LN2,
    _NEG_HALF_LOG2E as _NEG_HALF_LOG2E,
    _NEG_LOG2E as _NEG_LOG2E,
    _fmax as _fmax,
    _fmin as _fmin,
    _mlir_cull_limit_f16_safe as _mlir_cull_limit_f16_safe,
    _mlir_decode_ho_u as _mlir_decode_ho_u,
    _mlir_ellipse_min_sigma_le_pair_x as _mlir_ellipse_min_sigma_le_pair_x,
    _mlir_eval_pixel_step as _mlir_eval_pixel_step,
    _mlir_eval_sh_bases_0_to_3 as _mlir_eval_sh_bases_0_to_3,
    _mlir_reaches_rect as _mlir_reaches_rect,
    _mlir_tile_range as _mlir_tile_range,
    _ptx_half2_get as _ptx_half2_get,
    _ptx_half2_pack as _ptx_half2_pack,
    _ptx_ld_global_v2_f16_as_i32 as _ptx_ld_global_v2_f16_as_i32,
    _ptx_ld_global_v4_f16_as_i32 as _ptx_ld_global_v4_f16_as_i32,
    _ptx_st_global_u64_f16 as _ptx_st_global_u64_f16,
)
from ._mgpu import _is_blackwell, mgpu_call, mgpu_program_id
from ._mgpu_mem import _REF_RO, _REF_WO, _extract_splat
from ._ptx import (
    _ptx_abs,
    _ptx_ld_global_v4_f32,
    _ptx_ld_global_v4_i32,
    _ptx_rcp_rn,
    _ptx_rsqrt_approx,
    _ptx_st_global_cs_v8_f32,
    _ptx_st_global_v2_f32,
    _ptx_st_global_v2_i32,
    _ptx_st_global_v4_f32,
    _ptx_st_global_v8_f32,
)


def infer_proj_sh_pallas(
    means_planar: Array,
    qso_packed: Array,
    colors_packed: Array,
    viewmat: Array,
    K: Array,
    width: int,
    height: int,
    *,
    scene_sh_degree: int,
    eff_sh_degree: int,
    color_mode: int,
    eps2d: float = 0.3,
    near_plane: float = 0.01,
    far_plane: float = 1e10,
    radius_clip: float = 0.0,
    sh_compressed: tuple[Array, Array] | None = None,
    return_aos: bool = False,
    skip_culled_writes: bool = False,
    tile_count_spec: tuple[int, int, int, bool] | None = None,
    skip_soa_when_aos: bool = False,
    block_aabb: Array | None = None,
) -> tuple[Array, ...]:
    """Zero-unpack fused projection + SH evaluation for GaussianInferenceScene."""
    n_gauss = int(qso_packed.shape[0])
    has_tc = tile_count_spec is not None
    if n_gauss == 0:
        empty_res: tuple[Array, ...] = (
            jnp.zeros((1, 0, 2), dtype=jnp.int32),
            jnp.zeros((1, 0, 2), dtype=jnp.float32),
            jnp.zeros((1, 0), dtype=jnp.float32),
            jnp.zeros((1, 0, 3), dtype=jnp.float32),
            jnp.zeros((1, 0), dtype=jnp.float32),
            jnp.zeros((1, 0, 8 if return_aos else 3), dtype=jnp.float32),
        )
        if has_tc:
            return (*empty_res, jnp.zeros((1, 0), dtype=jnp.int32))
        return empty_res

    width_i = int(width)
    height_i = int(height)
    eps2d_f = float(eps2d)
    near_f = float(near_plane)
    far_f = float(far_plane)
    rclip_f = float(radius_clip)
    cmode = int(color_mode)
    write_aos = bool(return_aos)
    skip_culled = bool(skip_culled_writes)
    omit_soa = bool(write_aos and skip_soa_when_aos)
    omit_rad = bool(omit_soa and has_tc)
    n_out = 7 if has_tc else 6
    if has_tc:
        from ._isect_accutile import _mlir_accutile_count_3dgs

    means_1d = means_planar.astype(jnp.float32).reshape(-1)
    qso_1d = qso_packed.astype(jnp.float16).reshape(-1)
    vm_1d = viewmat.astype(jnp.float32).reshape(-1)
    k_1d = K.astype(jnp.float32).reshape(-1)

    extra_in: list[Array] = []
    if cmode == 0:
        extra_in.append(colors_packed.astype(jnp.float16).reshape(-1))
        k_stride = 1
        eff_deg = -1
    elif cmode == 1:
        extra_in.append(colors_packed.astype(jnp.float32).reshape(-1))
        k_stride = (int(scene_sh_degree) + 1) ** 2
        eff_deg = min(int(eff_sh_degree), int(scene_sh_degree))
    elif cmode == 2:
        extra_in.append(colors_packed.astype(jnp.float16).reshape(-1))
        k_stride = 16
        eff_deg = min(int(eff_sh_degree), 3)
    elif cmode in (3, 4):
        if sh_compressed is None:
            raise ValueError(f"sh_compressed must be provided for color_mode={cmode}")
        packed_bits, decode_scales = sh_compressed
        extra_in.append(packed_bits.astype(jnp.uint32).reshape(-1))
        extra_in.append(decode_scales.astype(jnp.float16).reshape(-1))
        k_stride = 16
        eff_deg = min(int(eff_sh_degree), 3)
    else:
        raise ValueError(f"Unsupported color_mode={cmode}")

    n_color_in = len(extra_in)
    has_aabb = block_aabb is not None
    if has_aabb:
        assert block_aabb is not None
        extra_in.append(block_aabb.astype(jnp.float32).reshape(-1))

    n_in = 4 + len(extra_in)
    num_bases = (eff_deg + 1) * (eff_deg + 1) if cmode != 0 else 0
    block = 128
    use_bw_v8 = _is_blackwell()
    stream_hint = ".L1::evict_first.L2::256B"

    def kernel(*k_refs):
        in_refs = k_refs[:n_in]
        out_refs = k_refs[n_in:]
        bid_arg = mgpu_program_id(0)

        @plgpu.inline_mgpu(
            arg_types=(
                *((_REF_RO,) * n_in),
                *((_REF_WO,) * n_out),
                plgpu.Layout.WG_SPLAT,
            ),
            return_type=(),
        )
        def _run(ctx, *ir_args):
            del ctx
            means_ir, qso_ir, vm_ir, k_ir = ir_args[:4]
            color_irs = ir_args[4 : 4 + n_color_in]
            aabb_ir = ir_args[4 + n_color_in] if has_aabb else None
            rad_o, m2d_o, dep_o, con_o, opa_o, last_o = ir_args[n_in : n_in + 6]
            tc_o = ir_args[n_in + 6] if has_tc else None
            bid = _extract_splat(ir_args[-1])

            idx_ty = ir.IndexType.get()
            i1 = ir.IntegerType.get_signless(1)
            i32 = ir.IntegerType.get_signless(32)
            i64 = ir.IntegerType.get_signless(64)
            f32 = ir.F32Type.get()

            tid_i32 = arith.index_cast(i32, gpu_d.thread_id(gpu_d.Dimension.x))
            i_i32 = arith.addi(arith.muli(bid, arith.constant(i32, block)), tid_i32)

            if_in = scf.IfOp(
                arith.cmpi(arith.CmpIPredicate.slt, i_i32, arith.constant(i32, n_gauss))
            )
            with ir.InsertionPoint(if_in.then_block):
                c0_i1 = arith.constant(i1, 0)
                c0_i32 = arith.constant(i32, 0)
                c1_idx = arith.constant(idx_ty, 1)
                c2_idx = arith.constant(idx_ty, 2)
                c3_idx = arith.constant(idx_ty, 3)
                c0_f = arith.constant(f32, 0.0)
                c1_f = arith.constant(f32, 1.0)
                c2_f = arith.constant(f32, 2.0)
                cm2_f = arith.constant(f32, -2.0)

                i_idx = arith.index_cast(idx_ty, i_i32)
                i_i64 = arith.extsi(i64, i_i32)

                i2_64 = arith.shli(i_i64, arith.constant(i64, 1))
                i3 = arith.muli(i_idx, c3_idx)

                def _emit_culled_writes() -> None:
                    if not omit_rad:
                        _ptx_st_global_v2_i32(c0_i32, c0_i32, rad_o, i2_64)
                    if has_tc:
                        assert tc_o is not None
                        memref_d.store(c0_i32, tc_o, [i_idx])
                    if not skip_culled:
                        if not omit_soa:
                            _ptx_st_global_v2_f32(c0_f, c0_f, m2d_o, i2_64)
                            memref_d.store(c0_f, con_o, [i3])
                            memref_d.store(c0_f, con_o, [arith.addi(i3, c1_idx)])
                            memref_d.store(c0_f, con_o, [arith.addi(i3, c2_idx)])
                            memref_d.store(c0_f, opa_o, [i_idx])
                        memref_d.store(c0_f, dep_o, [i_idx])
                        if write_aos:
                            aos_base = arith.muli(i_i64, arith.constant(i64, 8))
                            if use_bw_v8:
                                _ptx_st_global_cs_v8_f32(
                                    c0_f, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f, last_o, aos_base
                                )
                            else:
                                _ptx_st_global_v4_f32(c0_f, c0_f, c0_f, c0_f, last_o, aos_base)
                                _ptx_st_global_v4_f32(
                                    c0_f,
                                    c0_f,
                                    c0_f,
                                    c0_f,
                                    last_o,
                                    arith.addi(aos_base, arith.constant(i64, 4)),
                                )
                        else:
                            memref_d.store(c0_f, last_o, [i3])
                            memref_d.store(c0_f, last_o, [arith.addi(i3, c1_idx)])
                            memref_d.store(c0_f, last_o, [arith.addi(i3, c2_idx)])

                def _emit_per_gaussian() -> None:
                    # Load only viewmat row 2 for early depth culling (frees 8 live regs across cull).
                    R20 = memref_d.load(vm_ir, [arith.constant(idx_ty, 8)])
                    R21 = memref_d.load(vm_ir, [arith.constant(idx_ty, 9)])
                    R22 = memref_d.load(vm_ir, [arith.constant(idx_ty, 10)])
                    t2 = memref_d.load(vm_ir, [arith.constant(idx_ty, 11)])

                    # Coalesced planar means read
                    mx = memref_d.load(means_ir, [i_idx])
                    my = memref_d.load(
                        means_ir, [arith.addi(arith.constant(idx_ty, n_gauss), i_idx)]
                    )
                    mz = memref_d.load(
                        means_ir, [arith.addi(arith.constant(idx_ty, 2 * n_gauss), i_idx)]
                    )

                    tz = math_d.fma(R20, mx, math_d.fma(R21, my, math_d.fma(R22, mz, t2)))
                    valid_z = arith.andi(
                        arith.cmpf(arith.CmpFPredicate.OGT, tz, c0_f),
                        arith.andi(
                            arith.cmpf(arith.CmpFPredicate.OGE, tz, arith.constant(f32, near_f)),
                            arith.cmpf(arith.CmpFPredicate.OLE, tz, arith.constant(f32, far_f)),
                        ),
                    )

                    proj_tys = [i1, i32, i32, f32, f32, f32, f32, f32, f32]
                    if_vz = scf.IfOp(valid_z, proj_tys, has_else=True)
                    with ir.InsertionPoint(if_vz.then_block):
                        # 128-bit streaming load of 8 f16s: [qw, qx, qy, qz, sx, sy, sz, opac]
                        qb_i64 = arith.muli(i_i64, arith.constant(i64, 8))
                        qw0, qw1, qw2, qw3 = _ptx_ld_global_v4_f16_as_i32(
                            qso_ir, qb_i64, cache_hint=stream_hint
                        )
                        opac_v = _ptx_half2_get(qw3, True)
                        ok_op = arith.cmpf(
                            arith.CmpFPredicate.OGE,
                            opac_v,
                            arith.constant(f32, float(ALPHA_THRESHOLD)),
                        )

                        inner_tys = [i1, i32, i32, f32, f32, f32, f32, f32]
                        if_op = scf.IfOp(ok_op, inner_tys, has_else=True)
                        with ir.InsertionPoint(if_op.then_block):
                            R00 = memref_d.load(vm_ir, [arith.constant(idx_ty, 0)])
                            R01 = memref_d.load(vm_ir, [arith.constant(idx_ty, 1)])
                            R02 = memref_d.load(vm_ir, [arith.constant(idx_ty, 2)])
                            t0 = memref_d.load(vm_ir, [arith.constant(idx_ty, 3)])
                            R10 = memref_d.load(vm_ir, [arith.constant(idx_ty, 4)])
                            R11 = memref_d.load(vm_ir, [arith.constant(idx_ty, 5)])
                            R12 = memref_d.load(vm_ir, [arith.constant(idx_ty, 6)])
                            t1 = memref_d.load(vm_ir, [arith.constant(idx_ty, 7)])
                            tx = math_d.fma(R00, mx, math_d.fma(R01, my, math_d.fma(R02, mz, t0)))
                            ty = math_d.fma(R10, mx, math_d.fma(R11, my, math_d.fma(R12, mz, t1)))

                            qw = _ptx_half2_get(qw0, False)
                            qx = _ptx_half2_get(qw0, True)
                            qy = _ptx_half2_get(qw1, False)
                            qz = _ptx_half2_get(qw1, True)
                            sx = _ptx_half2_get(qw2, False)
                            sy = _ptx_half2_get(qw2, True)
                            sz = _ptx_half2_get(qw3, False)

                            q_n2 = math_d.fma(
                                qw, qw, math_d.fma(qx, qx, math_d.fma(qy, qy, arith.mulf(qz, qz)))
                            )
                            q_inv = _ptx_rsqrt_approx(_fmax(q_n2, arith.constant(f32, 1e-12)))
                            w = arith.mulf(qw, q_inv)
                            x = arith.mulf(qx, q_inv)
                            y = arith.mulf(qy, q_inv)
                            z = arith.mulf(qz, q_inv)

                            xx, yy, zz = arith.mulf(x, x), arith.mulf(y, y), arith.mulf(z, z)
                            xy, xz, yz = arith.mulf(x, y), arith.mulf(x, z), arith.mulf(y, z)
                            wx, wy, wz = arith.mulf(w, x), arith.mulf(w, y), arith.mulf(w, z)

                            m00 = arith.mulf(math_d.fma(cm2_f, arith.addf(yy, zz), c1_f), sx)
                            m01 = arith.mulf(arith.mulf(c2_f, arith.subf(xy, wz)), sy)
                            m02 = arith.mulf(arith.mulf(c2_f, arith.addf(xz, wy)), sz)
                            m10 = arith.mulf(arith.mulf(c2_f, arith.addf(xy, wz)), sx)
                            m11 = arith.mulf(math_d.fma(cm2_f, arith.addf(xx, zz), c1_f), sy)
                            m12 = arith.mulf(arith.mulf(c2_f, arith.subf(yz, wx)), sz)
                            m20 = arith.mulf(arith.mulf(c2_f, arith.subf(xz, wy)), sx)
                            m21 = arith.mulf(arith.mulf(c2_f, arith.addf(yz, wx)), sy)
                            m22 = arith.mulf(math_d.fma(cm2_f, arith.addf(xx, yy), c1_f), sz)

                            # T = R @ M (27 FMAs), then C = T @ T^T (18 FMAs) = 45 FMAs (-18 vs R@M@M^T@R^T).
                            t00 = math_d.fma(R00, m00, math_d.fma(R01, m10, arith.mulf(R02, m20)))
                            t01 = math_d.fma(R00, m01, math_d.fma(R01, m11, arith.mulf(R02, m21)))
                            t02 = math_d.fma(R00, m02, math_d.fma(R01, m12, arith.mulf(R02, m22)))
                            t10 = math_d.fma(R10, m00, math_d.fma(R11, m10, arith.mulf(R12, m20)))
                            t11 = math_d.fma(R10, m01, math_d.fma(R11, m11, arith.mulf(R12, m21)))
                            t12 = math_d.fma(R10, m02, math_d.fma(R11, m12, arith.mulf(R12, m22)))
                            t20 = math_d.fma(R20, m00, math_d.fma(R21, m10, arith.mulf(R22, m20)))
                            t21 = math_d.fma(R20, m01, math_d.fma(R21, m11, arith.mulf(R22, m21)))
                            t22 = math_d.fma(R20, m02, math_d.fma(R21, m12, arith.mulf(R22, m22)))

                            cc00 = math_d.fma(t00, t00, math_d.fma(t01, t01, arith.mulf(t02, t02)))
                            cc01 = math_d.fma(t00, t10, math_d.fma(t01, t11, arith.mulf(t02, t12)))
                            cc02 = math_d.fma(t00, t20, math_d.fma(t01, t21, arith.mulf(t02, t22)))
                            cc11 = math_d.fma(t10, t10, math_d.fma(t11, t11, arith.mulf(t12, t12)))
                            cc12 = math_d.fma(t10, t20, math_d.fma(t11, t21, arith.mulf(t12, t22)))
                            cc22 = math_d.fma(t20, t20, math_d.fma(t21, t21, arith.mulf(t22, t22)))

                            fx = memref_d.load(k_ir, [arith.constant(idx_ty, 0)])
                            fy = memref_d.load(k_ir, [arith.constant(idx_ty, 4)])
                            cx = memref_d.load(k_ir, [arith.constant(idx_ty, 2)])
                            cy = memref_d.load(k_ir, [arith.constant(idx_ty, 5)])

                            c_eps_tz = arith.constant(f32, 1e-8)
                            safe_tz = arith.select(
                                arith.cmpf(arith.CmpFPredicate.OGT, _ptx_abs(tz), c_eps_tz),
                                tz,
                                c_eps_tz,
                            )
                            rz = _ptx_rcp_rn(safe_tz)
                            rz2 = arith.mulf(rz, rz)
                            wf = arith.constant(f32, float(width_i))
                            hf = arith.constant(f32, float(height_i))
                            inv_fx = _ptx_rcp_rn(fx)
                            inv_fy = _ptx_rcp_rn(fy)
                            tan_fovx = arith.mulf(arith.constant(f32, 0.5 * width_i), inv_fx)
                            tan_fovy = arith.mulf(arith.constant(f32, 0.5 * height_i), inv_fy)
                            c03_f = arith.constant(f32, 0.3)
                            lim_xp = math_d.fma(
                                c03_f, tan_fovx, arith.mulf(arith.subf(wf, cx), inv_fx)
                            )
                            lim_xn = math_d.fma(c03_f, tan_fovx, arith.mulf(cx, inv_fx))
                            lim_yp = math_d.fma(
                                c03_f, tan_fovy, arith.mulf(arith.subf(hf, cy), inv_fy)
                            )
                            lim_yn = math_d.fma(c03_f, tan_fovy, arith.mulf(cy, inv_fy))
                            rx_r = arith.mulf(tx, rz)
                            ry_r = arith.mulf(ty, rz)
                            tx_c = arith.mulf(tz, _fmin(_fmax(rx_r, arith.negf(lim_xn)), lim_xp))
                            ty_c = arith.mulf(tz, _fmin(_fmax(ry_r, arith.negf(lim_yn)), lim_yp))

                            u2d = math_d.fma(fx, rx_r, cx)
                            v2d = math_d.fma(fy, ry_r, cy)
                            j00 = arith.mulf(fx, rz)
                            j02 = arith.negf(arith.mulf(arith.mulf(fx, tx_c), rz2))
                            j11 = arith.mulf(fy, rz)
                            j12 = arith.negf(arith.mulf(arith.mulf(fy, ty_c), rz2))

                            b00 = math_d.fma(j00, cc00, arith.mulf(j02, cc02))
                            b01 = math_d.fma(j00, cc01, arith.mulf(j02, cc12))
                            b02 = math_d.fma(j00, cc02, arith.mulf(j02, cc22))
                            b11 = math_d.fma(j11, cc11, arith.mulf(j12, cc12))
                            b12 = math_d.fma(j11, cc12, arith.mulf(j12, cc22))

                            c_eps2d = arith.constant(f32, eps2d_f)
                            c00 = arith.addf(math_d.fma(b00, j00, arith.mulf(b02, j02)), c_eps2d)
                            c01 = math_d.fma(b01, j11, arith.mulf(b02, j12))
                            c11 = arith.addf(math_d.fma(b11, j11, arith.mulf(b12, j12)), c_eps2d)
                            det_blur = math_d.fma(c00, c11, arith.negf(arith.mulf(c01, c01)))

                            det_tys = [i1, i32, i32, f32, f32, f32]
                            if_det = scf.IfOp(
                                arith.cmpf(arith.CmpFPredicate.OGT, det_blur, c0_f),
                                det_tys,
                                has_else=True,
                            )
                            with ir.InsertionPoint(if_det.then_block):
                                log_arg = _fmax(
                                    arith.mulf(
                                        opac_v, arith.constant(f32, float(1.0 / ALPHA_THRESHOLD))
                                    ),
                                    c1_f,
                                )
                                ext = _fmin(
                                    arith.constant(f32, float(GAUSSIAN_EXTEND)),
                                    math_d.sqrt(_fmax(arith.mulf(c2_f, math_d.log(log_arg)), c0_f)),
                                )
                                rxf = math_d.ceil(arith.mulf(ext, math_d.sqrt(_fmax(c00, c0_f))))
                                ryf = math_d.ceil(arith.mulf(ext, math_d.sqrt(_fmax(c11, c0_f))))
                                c_rc = arith.constant(f32, rclip_f)
                                in_frustum = arith.andi(
                                    arith.ori(
                                        arith.cmpf(arith.CmpFPredicate.OGT, rxf, c_rc),
                                        arith.cmpf(arith.CmpFPredicate.OGT, ryf, c_rc),
                                    ),
                                    arith.andi(
                                        arith.andi(
                                            arith.cmpf(
                                                arith.CmpFPredicate.OGT, arith.addf(u2d, rxf), c0_f
                                            ),
                                            arith.cmpf(
                                                arith.CmpFPredicate.OLT, arith.subf(u2d, rxf), wf
                                            ),
                                        ),
                                        arith.andi(
                                            arith.cmpf(
                                                arith.CmpFPredicate.OGT, arith.addf(v2d, ryf), c0_f
                                            ),
                                            arith.cmpf(
                                                arith.CmpFPredicate.OLT, arith.subf(v2d, ryf), hf
                                            ),
                                        ),
                                    ),
                                )
                                inv_det = _ptx_rcp_rn(det_blur)
                                con0 = arith.mulf(c11, inv_det)
                                con1 = arith.mulf(arith.negf(c01), inv_det)
                                con2 = arith.mulf(c00, inv_det)
                                rx_i = arith.fptosi(i32, rxf)
                                ry_i = arith.fptosi(i32, ryf)
                                scf.yield_([in_frustum, rx_i, ry_i, con0, con1, con2])
                            with ir.InsertionPoint(if_det.else_block):
                                scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f])

                            d_res = list(if_det.results)
                            scf.yield_(
                                [
                                    d_res[0],
                                    d_res[1],
                                    d_res[2],
                                    u2d,
                                    v2d,
                                    d_res[3],
                                    d_res[4],
                                    d_res[5],
                                ]
                            )
                        with ir.InsertionPoint(if_op.else_block):
                            scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f])

                        scf.yield_([*list(if_op.results), opac_v])
                    with ir.InsertionPoint(if_vz.else_block):
                        scf.yield_([c0_i1, c0_i32, c0_i32, c0_f, c0_f, c0_f, c0_f, c0_f, c0_f])

                    valid, rx_i, ry_i, u2d, v2d, con0, con1, con2, opac = list(if_vz.results)
                    if_st = scf.IfOp(valid, [], has_else=True)
                    with ir.InsertionPoint(if_st.else_block):
                        _emit_culled_writes()
                        scf.yield_([])

                    def _emit_dep_sh_out() -> None:
                        memref_d.store(tz, dep_o, [i_idx])

                        # Color / SH evaluation only for visible Gaussians
                        if cmode == 0:
                            c_f16_ir = color_irs[0]
                            cw0, cw1 = _ptx_ld_global_v2_f16_as_i32(
                                c_f16_ir, arith.muli(i_i64, arith.constant(i64, 4))
                            )
                            rgb_r = _ptx_half2_get(cw0, False)
                            rgb_g = _ptx_half2_get(cw0, True)
                            rgb_b = _ptx_half2_get(cw1, False)
                        else:
                            # Reload viewmat from L1 broadcast only for visible Gaussians so its
                            # 12 registers never stay live across the projection/culling stage.
                            sR00 = memref_d.load(vm_ir, [arith.constant(idx_ty, 0)])
                            sR01 = memref_d.load(vm_ir, [arith.constant(idx_ty, 1)])
                            sR02 = memref_d.load(vm_ir, [arith.constant(idx_ty, 2)])
                            st0 = memref_d.load(vm_ir, [arith.constant(idx_ty, 3)])
                            sR10 = memref_d.load(vm_ir, [arith.constant(idx_ty, 4)])
                            sR11 = memref_d.load(vm_ir, [arith.constant(idx_ty, 5)])
                            sR12 = memref_d.load(vm_ir, [arith.constant(idx_ty, 6)])
                            st1 = memref_d.load(vm_ir, [arith.constant(idx_ty, 7)])
                            c05_f = arith.constant(f32, 0.5)
                            if cmode in (3, 4) and eff_deg >= 1:
                                # On-demand SH basis evaluation from (sx, sy, sz) avoids holding
                                # 16 live bv floats alongside the 8 packed SH words (-12 regs!).
                                oc0 = arith.negf(
                                    math_d.fma(
                                        sR00, st0, math_d.fma(sR10, st1, arith.mulf(R20, t2))
                                    )
                                )
                                oc1 = arith.negf(
                                    math_d.fma(
                                        sR01, st0, math_d.fma(sR11, st1, arith.mulf(R21, t2))
                                    )
                                )
                                oc2 = arith.negf(
                                    math_d.fma(
                                        sR02, st0, math_d.fma(sR12, st1, arith.mulf(R22, t2))
                                    )
                                )
                                dx_s = arith.subf(mx, oc0)
                                dy_s = arith.subf(my, oc1)
                                dz_s = arith.subf(mz, oc2)
                                d2_s = math_d.fma(
                                    dx_s, dx_s, math_d.fma(dy_s, dy_s, arith.mulf(dz_s, dz_s))
                                )
                                d_inv_s = _ptx_rsqrt_approx(_fmax(d2_s, arith.constant(f32, 1e-12)))
                                sh_x = arith.mulf(dx_s, d_inv_s)
                                sh_y = arith.mulf(dy_s, d_inv_s)
                                sh_z = arith.mulf(dz_s, d_inv_s)

                                def _eval_bv(k_i: int) -> ir.Value:
                                    if k_i == 0:
                                        return arith.constant(f32, float(SH_C0))
                                    if k_i == 1:
                                        return arith.mulf(arith.constant(f32, float(-_C1)), sh_y)
                                    if k_i == 2:
                                        return arith.mulf(arith.constant(f32, float(_C1)), sh_z)
                                    if k_i == 3:
                                        return arith.mulf(arith.constant(f32, float(-_C1)), sh_x)
                                    if k_i == 4:
                                        return arith.mulf(
                                            arith.constant(f32, float(_C2_0)),
                                            arith.mulf(sh_x, sh_y),
                                        )
                                    if k_i == 5:
                                        return arith.mulf(
                                            arith.constant(f32, float(-_C2_0)),
                                            arith.mulf(sh_y, sh_z),
                                        )
                                    if k_i == 6:
                                        return math_d.fma(
                                            arith.constant(f32, float(_C2_2)),
                                            arith.mulf(sh_z, sh_z),
                                            arith.constant(f32, float(-_C2_2B)),
                                        )
                                    if k_i == 7:
                                        return arith.mulf(
                                            arith.constant(f32, float(-_C2_0)),
                                            arith.mulf(sh_x, sh_z),
                                        )
                                    if k_i == 8:
                                        return arith.mulf(
                                            arith.constant(f32, float(_C2_4)),
                                            arith.subf(
                                                arith.mulf(sh_x, sh_x), arith.mulf(sh_y, sh_y)
                                            ),
                                        )
                                    xx_l = arith.mulf(sh_x, sh_x)
                                    yy_l = arith.mulf(sh_y, sh_y)
                                    zz_l = arith.mulf(sh_z, sh_z)
                                    c1_l = arith.subf(xx_l, yy_l)
                                    if k_i == 9:
                                        s1_l = arith.mulf(c2_f, arith.mulf(sh_x, sh_y))
                                        s2_l = math_d.fma(sh_x, s1_l, arith.mulf(sh_y, c1_l))
                                        return arith.mulf(arith.constant(f32, float(_C3_0)), s2_l)
                                    if k_i == 10:
                                        s1_l = arith.mulf(c2_f, arith.mulf(sh_x, sh_y))
                                        return arith.mulf(
                                            arith.mulf(arith.constant(f32, float(_C3_1)), sh_z),
                                            s1_l,
                                        )
                                    if k_i == 11:
                                        q32_l = math_d.fma(
                                            arith.constant(f32, float(_C3_2A)),
                                            zz_l,
                                            arith.constant(f32, float(_C3_2B)),
                                        )
                                        return arith.mulf(q32_l, sh_y)
                                    if k_i == 12:
                                        return arith.mulf(
                                            sh_z,
                                            math_d.fma(
                                                arith.constant(f32, float(_C3_3A)),
                                                zz_l,
                                                arith.constant(f32, float(-_C3_3B)),
                                            ),
                                        )
                                    if k_i == 13:
                                        q32_l = math_d.fma(
                                            arith.constant(f32, float(_C3_2A)),
                                            zz_l,
                                            arith.constant(f32, float(_C3_2B)),
                                        )
                                        return arith.mulf(q32_l, sh_x)
                                    if k_i == 14:
                                        return arith.mulf(
                                            arith.mulf(arith.constant(f32, float(_C3_1)), sh_z),
                                            c1_l,
                                        )
                                    s1_l = arith.mulf(c2_f, arith.mulf(sh_x, sh_y))
                                    c2_l = arith.subf(
                                        arith.mulf(sh_x, c1_l), arith.mulf(sh_y, s1_l)
                                    )
                                    return arith.mulf(arith.constant(f32, float(_C3_0)), c2_l)

                                bv = []
                            else:
                                bv = _mlir_eval_sh_bases_0_to_3(
                                    mx,
                                    my,
                                    mz,
                                    sR00,
                                    sR01,
                                    sR02,
                                    st0,
                                    sR10,
                                    sR11,
                                    sR12,
                                    st1,
                                    R20,
                                    R21,
                                    R22,
                                    t2,
                                    eff_deg,
                                )

                                def _eval_bv(k_i: int) -> ir.Value:
                                    return bv[k_i]

                            if cmode == 1:
                                c_f32_ir = color_irs[0]
                                base_c = arith.muli(i_idx, arith.constant(idx_ty, k_stride * 3))
                                r_acc, g_acc, b_acc = c05_f, c05_f, c05_f
                                for k in range(num_bases):
                                    bk = bv[k]
                                    o0 = (
                                        base_c
                                        if k == 0
                                        else arith.addi(base_c, arith.constant(idx_ty, k * 3))
                                    )
                                    r_acc = math_d.fma(bk, memref_d.load(c_f32_ir, [o0]), r_acc)
                                    g_acc = math_d.fma(
                                        bk, memref_d.load(c_f32_ir, [arith.addi(o0, c1_idx)]), g_acc
                                    )
                                    b_acc = math_d.fma(
                                        bk, memref_d.load(c_f32_ir, [arith.addi(o0, c2_idx)]), b_acc
                                    )
                                rgb_r = _fmax(r_acc, c0_f)
                                rgb_g = _fmax(g_acc, c0_f)
                                rgb_b = _fmax(b_acc, c0_f)
                            elif cmode == 2:
                                c_f16_ir = color_irs[0]
                                base_c64 = arith.muli(i_i64, arith.constant(i64, 48))
                                n_elems = 3 * num_bases
                                vals: list[ir.Value] = []
                                off = 0
                                while off + 8 <= n_elems:
                                    o64 = (
                                        base_c64
                                        if off == 0
                                        else arith.addi(base_c64, arith.constant(i64, off))
                                    )
                                    v0, v1, v2, v3 = _ptx_ld_global_v4_f16_as_i32(c_f16_ir, o64)
                                    for wv in (v0, v1, v2, v3):
                                        vals.append(_ptx_half2_get(wv, False))
                                        vals.append(_ptx_half2_get(wv, True))
                                    off += 8
                                if off < n_elems:
                                    o64 = (
                                        base_c64
                                        if off == 0
                                        else arith.addi(base_c64, arith.constant(i64, off))
                                    )
                                    v0, v1 = _ptx_ld_global_v2_f16_as_i32(c_f16_ir, o64)
                                    for wv in (v0, v1):
                                        vals.append(_ptx_half2_get(wv, False))
                                        vals.append(_ptx_half2_get(wv, True))
                                r_acc, g_acc, b_acc = c05_f, c05_f, c05_f
                                for k in range(num_bases):
                                    bk = bv[k]
                                    r_acc = math_d.fma(bk, vals[k * 3], r_acc)
                                    g_acc = math_d.fma(bk, vals[k * 3 + 1], g_acc)
                                    b_acc = math_d.fma(bk, vals[k * 3 + 2], b_acc)
                                rgb_r = _fmax(r_acc, c0_f)
                                rgb_g = _fmax(g_acc, c0_f)
                                rgb_b = _fmax(b_acc, c0_f)
                            elif cmode == 3:
                                # In-register PACKED_32B YCoCg SH3 decode & eval (32B/Gaussian)
                                p_u32_ir, d_sc_ir = color_irs[0], color_irs[1]
                                base0_64 = arith.muli(i_i64, arith.constant(i64, 4))
                                base1_64 = arith.muli(
                                    arith.addi(i_i64, arith.constant(i64, n_gauss)),
                                    arith.constant(i64, 4),
                                )
                                if num_bases > 1:
                                    b0, b1, b2, b3 = _ptx_ld_global_v4_i32(
                                        p_u32_ir, base0_64, cache_hint=stream_hint
                                    )
                                    b4, b5, b6, b7 = _ptx_ld_global_v4_i32(
                                        p_u32_ir, base1_64, cache_hint=stream_hint
                                    )
                                else:
                                    b0 = memref_d.load(
                                        p_u32_ir, [arith.index_cast(idx_ty, base0_64)]
                                    )
                                    b4 = memref_d.load(
                                        p_u32_ir, [arith.index_cast(idx_ty, base1_64)]
                                    )
                                    b1 = b2 = b3 = b5 = b6 = b7 = c0_i32

                                acc_y = _ptx_half2_get(arith.andi(b0, arith.constant(i32, 0xFFFF)))
                                acc_co = _ptx_half2_get(
                                    arith.andi(
                                        arith.shrui(b0, arith.constant(i32, 15)),
                                        arith.constant(i32, 0xFFFE),
                                    )
                                )
                                cg_bits = arith.ori(
                                    arith.andi(
                                        arith.shrui(b0, arith.constant(i32, 16)),
                                        arith.constant(i32, 0x8000),
                                    ),
                                    arith.andi(
                                        arith.shrui(b4, arith.constant(i32, 15)),
                                        arith.constant(i32, 0x7FFE),
                                    ),
                                )
                                acc_cg = _ptx_half2_get(cg_bits)

                                if num_bases > 1:
                                    c_0x3f = arith.constant(i32, 0x3F)
                                    c_0xf = arith.constant(i32, 0xF)
                                    c_0xff = arith.constant(i32, 0xFF)

                                    def _ld_sc(s_idx: int) -> ir.Value:
                                        return arith.extf(
                                            f32,
                                            memref_d.load(d_sc_ir, [arith.constant(idx_ty, s_idx)]),
                                        )

                                    # k = 1
                                    k1_raw = arith.ori(
                                        arith.shrui(b4, arith.constant(i32, 30)),
                                        arith.shli(b5, arith.constant(i32, 2)),
                                    )
                                    uy1 = arith.andi(k1_raw, c_0x3f)
                                    uco1 = arith.andi(
                                        arith.shrui(k1_raw, arith.constant(i32, 6)), c_0xf
                                    )
                                    ucg1 = arith.andi(
                                        arith.shrui(k1_raw, arith.constant(i32, 10)), c_0xf
                                    )
                                    bv1 = _eval_bv(1)
                                    acc_y = math_d.fma(
                                        bv1,
                                        _mlir_decode_ho_u(
                                            uy1, _ld_sc(1), 4.0, 1.0 / 124.0, -32.0 / 31.0
                                        ),
                                        acc_y,
                                    )
                                    acc_co = math_d.fma(
                                        bv1,
                                        _mlir_decode_ho_u(
                                            uco1, _ld_sc(17), 16.0, 1.0 / 112.0, -8.0 / 7.0
                                        ),
                                        acc_co,
                                    )
                                    acc_cg = math_d.fma(
                                        bv1,
                                        _mlir_decode_ho_u(
                                            ucg1, _ld_sc(33), 16.0, 1.0 / 112.0, -8.0 / 7.0
                                        ),
                                        acc_cg,
                                    )

                                    # k = 2 .. num_bases - 1
                                    cocg_words = (b1, b2, b3, b4)
                                    y_words = (b5, b6, b7, c0_i32)
                                    for j in range(num_bases - 2):
                                        k_idx = j + 2
                                        w_cc = cocg_words[j // 4]
                                        sh_cc = (j % 4) * 8
                                        byte_v = arith.andi(
                                            w_cc
                                            if sh_cc == 0
                                            else arith.shrui(w_cc, arith.constant(i32, sh_cc)),
                                            c_0xff,
                                        )
                                        uco = arith.shrui(byte_v, arith.constant(i32, 4))
                                        ucg = arith.andi(byte_v, c_0xf)

                                        bit_off = 12 + j * 6
                                        wi = bit_off // 32
                                        sh = bit_off % 32
                                        w_cur = y_words[wi]
                                        w_nxt = y_words[wi + 1]
                                        if sh == 0:
                                            uy = arith.andi(w_cur, c_0x3f)
                                        elif sh <= 26:
                                            uy = arith.andi(
                                                arith.shrui(w_cur, arith.constant(i32, sh)), c_0x3f
                                            )
                                        else:
                                            uy = arith.andi(
                                                arith.ori(
                                                    arith.shrui(w_cur, arith.constant(i32, sh)),
                                                    arith.shli(w_nxt, arith.constant(i32, 32 - sh)),
                                                ),
                                                c_0x3f,
                                            )
                                        bvk = _eval_bv(k_idx)
                                        acc_y = math_d.fma(
                                            bvk,
                                            _mlir_decode_ho_u(
                                                uy, _ld_sc(k_idx), 4.0, 1.0 / 124.0, -32.0 / 31.0
                                            ),
                                            acc_y,
                                        )
                                        acc_co = math_d.fma(
                                            bvk,
                                            _mlir_decode_ho_u(
                                                uco,
                                                _ld_sc(16 + k_idx),
                                                16.0,
                                                1.0 / 112.0,
                                                -8.0 / 7.0,
                                            ),
                                            acc_co,
                                        )
                                        acc_cg = math_d.fma(
                                            bvk,
                                            _mlir_decode_ho_u(
                                                ucg,
                                                _ld_sc(32 + k_idx),
                                                16.0,
                                                1.0 / 112.0,
                                                -8.0 / 7.0,
                                            ),
                                            acc_cg,
                                        )

                                y_sub_cg = arith.subf(acc_y, acc_cg)
                                rgb_r = _fmax(arith.addf(y_sub_cg, acc_co), c0_f)
                                rgb_g = _fmax(arith.addf(acc_y, acc_cg), c0_f)
                                rgb_b = _fmax(arith.subf(y_sub_cg, acc_co), c0_f)
                            else:
                                # In-register PACKED_16B Y-only SH3 decode & eval (16B/Gaussian)
                                p_u32_ir, d_sc_ir = color_irs[0], color_irs[1]
                                base0_64 = arith.muli(i_i64, arith.constant(i64, 4))
                                if num_bases > 1:
                                    b0, b1, b2, b3 = _ptx_ld_global_v4_i32(
                                        p_u32_ir, base0_64, cache_hint=stream_hint
                                    )
                                else:
                                    b0_idx = arith.index_cast(idx_ty, base0_64)
                                    b0 = memref_d.load(p_u32_ir, [b0_idx])
                                    b1 = memref_d.load(p_u32_ir, [arith.addi(b0_idx, c1_idx)])
                                    b2 = b3 = c0_i32

                                c_0x3f = arith.constant(i32, 0x3F)
                                c_0x7ff = arith.constant(i32, 0x7FF)
                                c_5 = arith.constant(i32, 5)
                                acc_y = _ptx_half2_get(arith.andi(b0, arith.constant(i32, 0xFFFF)))
                                acc_co = _ptx_half2_get(
                                    arith.shli(
                                        arith.andi(
                                            arith.shrui(b0, arith.constant(i32, 16)), c_0x7ff
                                        ),
                                        c_5,
                                    )
                                )
                                cg11 = arith.ori(
                                    arith.shrui(b0, arith.constant(i32, 27)),
                                    arith.shli(arith.andi(b1, c_0x3f), c_5),
                                )
                                acc_cg = _ptx_half2_get(arith.shli(arith.andi(cg11, c_0x7ff), c_5))

                                if num_bases > 1:
                                    c_6 = arith.constant(i32, 6)
                                    c_26 = arith.constant(i32, 26)
                                    s0 = arith.ori(arith.shrui(b1, c_6), arith.shli(b2, c_26))
                                    s1 = arith.ori(arith.shrui(b2, c_6), arith.shli(b3, c_26))
                                    s2 = arith.shrui(b3, c_6)
                                    s_words = (s0, s1, s2, c0_i32)
                                    for j in range(num_bases - 1):
                                        k_idx = j + 1
                                        bit_off = j * 6
                                        wi = bit_off // 32
                                        sh = bit_off % 32
                                        w_cur = s_words[wi]
                                        w_nxt = s_words[wi + 1]
                                        if sh == 0:
                                            uy = arith.andi(w_cur, c_0x3f)
                                        elif sh <= 26:
                                            uy = arith.andi(
                                                arith.shrui(w_cur, arith.constant(i32, sh)), c_0x3f
                                            )
                                        else:
                                            uy = arith.andi(
                                                arith.ori(
                                                    arith.shrui(w_cur, arith.constant(i32, sh)),
                                                    arith.shli(w_nxt, arith.constant(i32, 32 - sh)),
                                                ),
                                                c_0x3f,
                                            )
                                        sc_k = arith.extf(
                                            f32,
                                            memref_d.load(d_sc_ir, [arith.constant(idx_ty, k_idx)]),
                                        )
                                        acc_y = math_d.fma(
                                            _eval_bv(k_idx),
                                            _mlir_decode_ho_u(
                                                uy, sc_k, 4.0, 1.0 / 124.0, -32.0 / 31.0
                                            ),
                                            acc_y,
                                        )

                                y_sub_cg = arith.subf(acc_y, acc_cg)
                                rgb_r = _fmax(arith.addf(y_sub_cg, acc_co), c0_f)
                                rgb_g = _fmax(arith.addf(acc_y, acc_cg), c0_f)
                                rgb_b = _fmax(arith.subf(y_sub_cg, acc_co), c0_f)

                        if write_aos:
                            aos_base = arith.muli(i_i64, arith.constant(i64, 8))
                            rg_f = arith.bitcast(f32, _ptx_half2_pack(rgb_r, rgb_g))
                            c_neg_half_l2e = arith.constant(f32, float(_NEG_HALF_LOG2E))
                            c_neg_l2e = arith.constant(f32, float(_NEG_LOG2E))
                            cull_lim = _mlir_cull_limit_f16_safe(con0, con1, con2, opac)
                            s0_aos = arith.mulf(con0, c_neg_half_l2e)
                            s1_aos = arith.mulf(con1, c_neg_l2e)
                            s2_aos = arith.mulf(con2, c_neg_half_l2e)
                            lim_e = arith.mulf(cull_lim, c_neg_l2e)
                            b0_f = arith.bitcast(f32, _ptx_half2_pack(rgb_b, lim_e))
                            if use_bw_v8:
                                _ptx_st_global_v8_f32(
                                    u2d,
                                    v2d,
                                    s0_aos,
                                    s1_aos,
                                    s2_aos,
                                    opac,
                                    rg_f,
                                    b0_f,
                                    last_o,
                                    aos_base,
                                )
                            else:
                                _ptx_st_global_v4_f32(u2d, v2d, s0_aos, s1_aos, last_o, aos_base)
                                _ptx_st_global_v4_f32(
                                    s2_aos,
                                    opac,
                                    rg_f,
                                    b0_f,
                                    last_o,
                                    arith.addi(aos_base, arith.constant(i64, 4)),
                                )
                        else:
                            memref_d.store(rgb_r, last_o, [i3])
                            memref_d.store(rgb_g, last_o, [arith.addi(i3, c1_idx)])
                            memref_d.store(rgb_b, last_o, [arith.addi(i3, c2_idx)])

                    with ir.InsertionPoint(if_st.then_block):
                        if not omit_rad:
                            _ptx_st_global_v2_i32(rx_i, ry_i, rad_o, i2_64)
                        if not omit_soa:
                            _ptx_st_global_v2_f32(u2d, v2d, m2d_o, i2_64)
                            memref_d.store(con0, con_o, [i3])
                            memref_d.store(con1, con_o, [arith.addi(i3, c1_idx)])
                            memref_d.store(con2, con_o, [arith.addi(i3, c2_idx)])
                            memref_d.store(opac, opa_o, [i_idx])
                        if has_tc:
                            assert tile_count_spec is not None and tc_o is not None
                            tc_ts, tc_tw, tc_th, tc_inl = tile_count_spec
                            tc_vis = arith.andi(
                                arith.cmpi(arith.CmpIPredicate.sgt, rx_i, c0_i32),
                                arith.cmpi(arith.CmpIPredicate.sgt, ry_i, c0_i32),
                            )
                            if_tc = scf.IfOp(tc_vis, [i32], has_else=True)
                            with ir.InsertionPoint(if_tc.then_block):
                                scf.yield_(
                                    [
                                        _mlir_accutile_count_3dgs(
                                            u2d,
                                            v2d,
                                            con0,
                                            con1,
                                            con2,
                                            opac,
                                            tile_size=tc_ts,
                                            tile_width=tc_tw,
                                            tile_height=tc_th,
                                            inline_meta=tc_inl,
                                        )
                                    ]
                                )
                            with ir.InsertionPoint(if_tc.else_block):
                                scf.yield_([c0_i32])
                            tc_val = if_tc.results[0]
                            memref_d.store(tc_val, tc_o, [i_idx])
                            if skip_culled:
                                if_ht = scf.IfOp(arith.cmpi(arith.CmpIPredicate.ne, tc_val, c0_i32))
                                with ir.InsertionPoint(if_ht.then_block):
                                    _emit_dep_sh_out()
                                    scf.yield_([])
                            else:
                                _emit_dep_sh_out()
                        else:
                            _emit_dep_sh_out()
                        scf.yield_([])

                if has_aabb:
                    assert aabb_ir is not None
                    b8_i64 = arith.muli(arith.extsi(i64, bid), arith.constant(i64, 8))
                    min_x, min_y, min_z, rmax = _ptx_ld_global_v4_f32(aabb_ir, b8_i64)
                    max_x, max_y, max_z, _aabb_pad = _ptx_ld_global_v4_f32(
                        aabb_ir, arith.addi(b8_i64, arith.constant(i64, 4))
                    )
                    is_empty_b = arith.cmpf(arith.CmpFPredicate.OLT, rmax, c0_f)
                    is_valid_b = arith.cmpf(
                        arith.CmpFPredicate.OLT, rmax, arith.constant(f32, 1.0e30)
                    )

                    def _p_max(nx: ir.Value, ny: ir.Value, nz: ir.Value) -> ir.Value:
                        px = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, nx, c0_f), max_x, min_x
                        )
                        py = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, ny, c0_f), max_y, min_y
                        )
                        pz = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, nz, c0_f), max_z, min_z
                        )
                        return math_d.fma(nx, px, math_d.fma(ny, py, arith.mulf(nz, pz)))

                    def _p_min(nx: ir.Value, ny: ir.Value, nz: ir.Value) -> ir.Value:
                        px = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, nx, c0_f), min_x, max_x
                        )
                        py = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, ny, c0_f), min_y, max_y
                        )
                        pz = arith.select(
                            arith.cmpf(arith.CmpFPredicate.OGE, nz, c0_f), min_z, max_z
                        )
                        return math_d.fma(nx, px, math_d.fma(ny, py, arith.mulf(nz, pz)))

                    bR00, bR01, bR02, bt0 = _ptx_ld_global_v4_f32(vm_ir, arith.constant(i64, 0))
                    bR10, bR11, bR12, bt1 = _ptx_ld_global_v4_f32(vm_ir, arith.constant(i64, 4))
                    bR20, bR21, bR22, bt2 = _ptx_ld_global_v4_f32(vm_ir, arith.constant(i64, 8))

                    tz_max_b = arith.addf(_p_max(bR20, bR21, bR22), bt2)
                    tz_min_b = arith.addf(_p_min(bR20, bR21, bR22), bt2)
                    cull_z_b = arith.ori(
                        arith.ori(
                            arith.cmpf(arith.CmpFPredicate.OLE, tz_max_b, c0_f),
                            arith.cmpf(
                                arith.CmpFPredicate.OLT,
                                tz_max_b,
                                arith.constant(f32, max(0.0, near_f)),
                            ),
                        ),
                        arith.cmpf(arith.CmpFPredicate.OGT, tz_min_b, arith.constant(f32, far_f)),
                    )

                    bfx = memref_d.load(k_ir, [arith.constant(idx_ty, 0)])
                    bfy = memref_d.load(k_ir, [arith.constant(idx_ty, 4)])
                    bcx = memref_d.load(k_ir, [arith.constant(idx_ty, 2)])
                    bcy = memref_d.load(k_ir, [arith.constant(idx_ty, 5)])
                    pos_f_b = arith.andi(
                        arith.cmpf(arith.CmpFPredicate.OGT, bfx, c0_f),
                        arith.cmpf(arith.CmpFPredicate.OGT, bfy, c0_f),
                    )

                    bwf = arith.constant(f32, float(width_i))
                    bhf = arith.constant(f32, float(height_i))
                    binv_fx = _ptx_rcp_rn(bfx)
                    binv_fy = _ptx_rcp_rn(bfy)
                    btan_x = arith.mulf(arith.constant(f32, 0.5 * width_i), binv_fx)
                    btan_y = arith.mulf(arith.constant(f32, 0.5 * height_i), binv_fy)
                    bc03 = arith.constant(f32, 0.3)
                    blim_x = _fmax(
                        _ptx_abs(
                            math_d.fma(bc03, btan_x, arith.mulf(arith.subf(bwf, bcx), binv_fx))
                        ),
                        _ptx_abs(math_d.fma(bc03, btan_x, arith.mulf(bcx, binv_fx))),
                    )
                    blim_y = _fmax(
                        _ptx_abs(
                            math_d.fma(bc03, btan_y, arith.mulf(arith.subf(bhf, bcy), binv_fy))
                        ),
                        _ptx_abs(math_d.fma(bc03, btan_y, arith.mulf(bcy, binv_fy))),
                    )
                    r0n = math_d.fma(bR00, bR00, math_d.fma(bR01, bR01, arith.mulf(bR02, bR02)))
                    r1n = math_d.fma(bR10, bR10, math_d.fma(bR11, bR11, arith.mulf(bR12, bR12)))
                    r2n = math_d.fma(bR20, bR20, math_d.fma(bR21, bR21, arith.mulf(bR22, bR22)))
                    r02 = _ptx_abs(
                        math_d.fma(bR00, bR20, math_d.fma(bR01, bR21, arith.mulf(bR02, bR22)))
                    )
                    r12 = _ptx_abs(
                        math_d.fma(bR10, bR20, math_d.fma(bR11, bR21, arith.mulf(bR12, bR22)))
                    )
                    bKx = math_d.sqrt(
                        math_d.fma(blim_x, math_d.fma(blim_x, r2n, arith.mulf(c2_f, r02)), r0n)
                    )
                    bKy = math_d.sqrt(
                        math_d.fma(blim_y, math_d.fma(blim_y, r2n, arith.mulf(c2_f, r12)), r1n)
                    )
                    e_pad = arith.constant(
                        f32, float(GAUSSIAN_EXTEND * math.sqrt(max(eps2d_f, 0.0)) + 1.01)
                    )
                    pad_x = arith.mulf(arith.mulf(bfx, bKx), rmax)
                    pad_y = arith.mulf(arith.mulf(bfy, bKy), rmax)

                    cL = arith.addf(bcx, e_pad)
                    nLx = math_d.fma(bfx, bR00, arith.mulf(cL, bR20))
                    nLy = math_d.fma(bfx, bR01, arith.mulf(cL, bR21))
                    nLz = math_d.fma(bfx, bR02, arith.mulf(cL, bR22))
                    dL = math_d.fma(bfx, bt0, arith.mulf(cL, bt2))
                    cull_L = arith.cmpf(
                        arith.CmpFPredicate.OLE,
                        arith.addf(arith.addf(_p_max(nLx, nLy, nLz), dL), pad_x),
                        c0_f,
                    )

                    cR = arith.subf(arith.subf(bcx, bwf), e_pad)
                    nRx = math_d.fma(bfx, bR00, arith.mulf(cR, bR20))
                    nRy = math_d.fma(bfx, bR01, arith.mulf(cR, bR21))
                    nRz = math_d.fma(bfx, bR02, arith.mulf(cR, bR22))
                    dR = math_d.fma(bfx, bt0, arith.mulf(cR, bt2))
                    cull_R = arith.cmpf(
                        arith.CmpFPredicate.OGE,
                        arith.subf(arith.addf(_p_min(nRx, nRy, nRz), dR), pad_x),
                        c0_f,
                    )

                    cT = arith.addf(bcy, e_pad)
                    nTx = math_d.fma(bfy, bR10, arith.mulf(cT, bR20))
                    nTy = math_d.fma(bfy, bR11, arith.mulf(cT, bR21))
                    nTz = math_d.fma(bfy, bR12, arith.mulf(cT, bR22))
                    dT = math_d.fma(bfy, bt1, arith.mulf(cT, bt2))
                    cull_T = arith.cmpf(
                        arith.CmpFPredicate.OLE,
                        arith.addf(arith.addf(_p_max(nTx, nTy, nTz), dT), pad_y),
                        c0_f,
                    )

                    cB = arith.subf(arith.subf(bcy, bhf), e_pad)
                    nBx = math_d.fma(bfy, bR10, arith.mulf(cB, bR20))
                    nBy = math_d.fma(bfy, bR11, arith.mulf(cB, bR21))
                    nBz = math_d.fma(bfy, bR12, arith.mulf(cB, bR22))
                    dB = math_d.fma(bfy, bt1, arith.mulf(cB, bt2))
                    cull_B = arith.cmpf(
                        arith.CmpFPredicate.OGE,
                        arith.subf(arith.addf(_p_min(nBx, nBy, nBz), dB), pad_y),
                        c0_f,
                    )

                    cull_fr = arith.ori(arith.ori(cull_L, cull_R), arith.ori(cull_T, cull_B))
                    cull_blk = arith.ori(
                        is_empty_b,
                        arith.andi(is_valid_b, arith.ori(cull_z_b, arith.andi(pos_f_b, cull_fr))),
                    )
                    block_alive = arith.xori(cull_blk, arith.constant(i1, 1))
                    if_blk = scf.IfOp(block_alive, [], has_else=True)
                    with ir.InsertionPoint(if_blk.then_block):
                        _emit_per_gaussian()
                        scf.yield_([])
                    with ir.InsertionPoint(if_blk.else_block):
                        _emit_culled_writes()
                        scf.yield_([])
                else:
                    _emit_per_gaussian()

                scf.yield_([])

        _run(*in_refs, *out_refs, bid_arg)

    out_shapes: list[jax.ShapeDtypeStruct] = [
        jax.ShapeDtypeStruct((1,) if omit_rad else (n_gauss * 2,), jnp.int32),
        jax.ShapeDtypeStruct((1,) if omit_soa else (n_gauss * 2,), jnp.float32),
        jax.ShapeDtypeStruct((n_gauss,), jnp.float32),
        jax.ShapeDtypeStruct((1,) if omit_soa else (n_gauss * 3,), jnp.float32),
        jax.ShapeDtypeStruct((1,) if omit_soa else (n_gauss,), jnp.float32),
        jax.ShapeDtypeStruct((n_gauss * (8 if write_aos else 3),), jnp.float32),
    ]
    if has_tc:
        out_shapes.append(jax.ShapeDtypeStruct((n_gauss,), jnp.int32))

    raw_outs = mgpu_call(
        kernel,
        out_shape=tuple(out_shapes),
        grid=(cdiv(n_gauss, block),),
        uninit_outputs=(skip_culled or omit_soa),
        num_threads=1,
        pdl_launch=True,
    )(means_1d, qso_1d, vm_1d, k_1d, *extra_in)

    radii, means2d, depths, conics, opacities, last_out = raw_outs[:6]
    base_res: tuple[Array, ...] = (
        radii if omit_rad else radii.reshape(1, n_gauss, 2),
        means2d if omit_soa else means2d.reshape(1, n_gauss, 2),
        depths.reshape(1, n_gauss),
        conics if omit_soa else conics.reshape(1, n_gauss, 3),
        opacities if omit_soa else opacities.reshape(1, n_gauss),
        last_out.reshape(1, n_gauss, 8 if write_aos else 3),
    )
    if has_tc:
        return (*base_res, raw_outs[6].reshape(1, n_gauss))
    return base_res
